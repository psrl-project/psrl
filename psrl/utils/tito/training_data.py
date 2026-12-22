"""Build RL training data from a TITO trajectory.

Converts accumulated_token_ids + per-turn records (from SMG GET /tito/sessions)
into the canonical prompt, response, mask, routed-experts, and log-probability fields.
"""

from __future__ import annotations

import base64
import io
import logging
import os

import numpy as np
import torch

from psrl.utils.routed_experts import validate_routed_experts_array
from psrl.utils.sampler_distribution import SamplerDistribution

psrl_logger = logging.getLogger(__name__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


def _assemble_routed_experts(
    records: list[dict],
    prompt_length: int,
    response_length: int,
) -> torch.Tensor | None:
    """Place per-turn routed-expert segments at their absolute prompt offsets."""
    sequence_length = prompt_length + response_length
    expected_shape: tuple[int, ...] | None = None
    expected_dtype: np.dtype | None = None
    segments: list[tuple[int, np.ndarray]] = []
    for turn_index, record in enumerate(records):
        routed_experts = record.get("routed_experts")
        if routed_experts is None:
            continue
        array = np.load(io.BytesIO(base64.b64decode(routed_experts["data"])))
        array = validate_routed_experts_array(array)

        metadata_shape = (int(routed_experts["num_layers"]), int(routed_experts["top_k"]))
        metadata_dtype = np.dtype(routed_experts["dtype"])
        if metadata_shape != array.shape[1:] or metadata_dtype != array.dtype:
            raise ValueError(
                f"routed_experts metadata mismatch at TITO turn {turn_index}, "
                f"metadata shape/dtype={metadata_shape!r}/{metadata_dtype!r}, "
                f"array shape/dtype={array.shape[1:]!r}/{array.dtype!r}."
            )
        if expected_shape is None:
            expected_shape = array.shape[1:]
            expected_dtype = array.dtype
        elif array.shape[1:] != expected_shape or array.dtype != expected_dtype:
            raise ValueError(
                f"routed_experts shape or dtype changed at TITO turn {turn_index}, "
                f"expected {expected_shape!r}/{expected_dtype!r}, "
                f"got {array.shape[1:]!r}/{array.dtype!r}."
            )
        start = int(routed_experts.get("prompt_start", 0))
        segments.append((start, array))

    if not segments or expected_shape is None:
        return None

    canonical = np.zeros((sequence_length, *expected_shape), dtype=np.int16)
    covered = np.zeros(sequence_length, dtype=bool)
    for start, array in segments:
        end = start + array.shape[0]
        if start < 0 or end > sequence_length:
            raise ValueError(
                "routed_experts segment is outside the canonical sequence: "
                f"start={start}, rows={array.shape[0]}, sequence_length={sequence_length}."
            )
        if covered[start:end].any():
            raise ValueError(
                f"routed_experts segments overlap in the canonical sequence: start={start}, rows={array.shape[0]}."
            )
        canonical[start:end] = array.astype(np.int16, copy=False)
        covered[start:end] = True
    if sequence_length > 1 and not bool(covered[: sequence_length - 1].all()):
        missing = int((~covered[: sequence_length - 1]).sum())
        raise ValueError(
            f"routed_experts segments leave {missing} uncovered position(s) "
            f"in canonical sequence of length {sequence_length}."
        )
    return torch.from_numpy(canonical)


def build_training_data(
    accumulated_token_ids: list[int],
    records: list[dict],
    max_trim_tokens: int = 0,
    prompt_ids_override: list[int] | None = None,
    strict_validation: bool = False,
    trainable_trajectory_id: int | None = None,
    shared_prefix: str = "owner",
    require_full_capture: bool = True,
) -> dict:
    """Convert one TITO trajectory into canonical training data.

    Args:
        accumulated_token_ids: Full token sequence from TITO store (prompt + all turns).
        records: Per-turn records, each with ``prompt_token_count``, ``output_token_ids``
            (or ``output_logprobs`` pairs), and optional ``finish_reason``.
        max_trim_tokens: Maximum number of trailing boundary tokens tolerated on non-last turns.
        prompt_ids_override: Optional initial prompt token ids rendered by the Python/verl path.
        strict_validation: Check sampler probability mass and sampled log probabilities.
        trainable_trajectory_id: When set, only turns owned by this trajectory are unmasked.
        shared_prefix: ``"owner"`` trains owned shared turns, ``"context"`` masks shared prefix turns.
        require_full_capture: Require ``capture == "full"`` and logprobs on trainable turns
            (set ``False`` for token-only validation trajectories).

    Returns:
        Dict with keys: prompt_ids, response_ids, response_mask, logprobs,
        routed_experts, sampler_distribution, num_turns, trainable_turns.

    Raises:
        ValueError: If a turn contributed tokens to ``accumulated_token_ids`` but its
            record cannot describe them, if trailing boundary trim exceeds allowance,
            or if the reconstructed stream does not match ``accumulated_token_ids``.
    """
    empty = {
        "prompt_ids": [],
        "response_ids": [],
        "response_mask": [],
        "logprobs": [],
        "routed_experts": None,
        "sampler_distribution": None,
        "num_turns": 0,
        "trainable_turns": 0,
    }
    if not records:
        return dict(empty)

    def _owner(rec: dict) -> int | None:
        raw = rec.get("owner_trajectory_id")
        return trainable_trajectory_id if raw is None else int(raw)

    first_record = 0
    if trainable_trajectory_id is not None:
        owned_indices = [i for i, rec in enumerate(records) if _owner(rec) == trainable_trajectory_id]
        if not owned_indices:
            return dict(empty)
        first_record = owned_indices[0]

    processed_records = records[first_record:]
    owned_turns = sum(1 for rec in processed_records if _owner(rec) == trainable_trajectory_id)
    trainable_turns = sum(
        1
        for rec in processed_records
        if _owner(rec) == trainable_trajectory_id and rec.get("contributes_to_session", True)
    )
    if trainable_trajectory_id is not None and trainable_turns == 0:
        return dict(empty)

    first_prompt_len = records[first_record]["prompt_token_count"]
    prompt_ids = (
        list(prompt_ids_override) if prompt_ids_override is not None else accumulated_token_ids[:first_prompt_len]
    )

    all_response_ids: list[int] = []
    all_response_mask: list[int] = []
    all_logprobs: list[float] = []
    capture_distribution = any(record.get("sampler_distribution") is not None for record in processed_records)
    distribution_segments: list[SamplerDistribution] = []

    cursor = first_prompt_len
    total_acc_len = len(accumulated_token_ids)
    accumulated_arr = np.asarray(accumulated_token_ids)
    for offset, record in enumerate(processed_records):
        turn_index = first_record + offset
        prompt_len = record["prompt_token_count"]
        is_owned = trainable_trajectory_id is None or _owner(record) == trainable_trajectory_id
        capture_ok = not require_full_capture or str(record.get("capture") or "full") == "full"
        train_here = (
            is_owned
            and bool(record.get("contributes_to_session", True))
            and capture_ok
            and (shared_prefix == "owner" or not bool(record.get("shared", False)))
        )
        if cursor > prompt_len:
            raise ValueError(f"TITO turn {turn_index} prompt length {prompt_len} is behind cursor {cursor}.")
        if prompt_len > cursor:
            env_ids = accumulated_token_ids[cursor:prompt_len]
            all_response_ids.extend(env_ids)
            all_response_mask.extend([0] * len(env_ids))
            all_logprobs.extend([0.0] * len(env_ids))
            if capture_distribution:
                distribution_segments.append(SamplerDistribution.empty(len(env_ids)))

        raw_lps = record.get("output_logprobs") or []
        raw_ids = record.get("output_token_ids")
        if raw_ids is not None:
            output_ids = raw_ids if not raw_ids or isinstance(raw_ids[0], int) else [int(t) for t in raw_ids]
        else:
            output_ids = [int(pair[1]) for pair in raw_lps]
        output_logprobs = [float(pair[0]) for pair in raw_lps]
        if output_ids and output_logprobs and len(output_ids) != len(output_logprobs):
            raise ValueError(
                f"TITO turn {turn_index} token and logprob counts differ: "
                f"{len(output_ids)} tokens, {len(output_logprobs)} logprobs."
            )
        if (
            capture_distribution
            and train_here
            and raw_ids is not None
            and output_ids != [int(pair[1]) for pair in raw_lps]
        ):
            raise ValueError(f"TITO turn {turn_index} output token IDs disagree with sampled logprob IDs.")
        is_last = turn_index == len(records) - 1
        if not output_ids and prompt_len < total_acc_len:
            raise ValueError(f"Missing output tokens at TITO turn {turn_index}.")

        matched = 0
        compare = min(len(output_ids), total_acc_len - prompt_len)
        if compare > 0:
            equal = np.asarray(output_ids[:compare]) == accumulated_arr[prompt_len : prompt_len + compare]
            matched = compare if bool(equal.all()) else int(np.argmin(equal))
        trim_count = len(output_ids) - matched
        allowed = 0 if is_last else max_trim_tokens
        if trim_count > allowed:
            raise ValueError(
                f"TITO output tokens diverge at turn {turn_index}: trim_count={trim_count} exceeds "
                f"allowed={allowed} (is_last={is_last}, max_trim_tokens={max_trim_tokens}). "
                f"output_ids[-3:]={output_ids[-3:]}, "
                f"accumulated[{prompt_len + matched}:{prompt_len + matched + 3}]="
                f"{accumulated_token_ids[prompt_len + matched : prompt_len + matched + 3]}"
            )
        if trim_count > 0:
            output_ids = output_ids[:matched]
            output_logprobs = output_logprobs[:matched]
            psrl_logger.debug(
                f"[TITO turn {turn_index}] Trimmed {trim_count} trailing boundary tokens, "
                f"remaining output_len={len(output_ids)}."
            )

        all_response_ids.extend(output_ids)
        if train_here:
            all_response_mask.extend([1] * len(output_ids))
            if output_ids and len(output_logprobs) != len(output_ids):
                if require_full_capture:
                    raise ValueError(
                        f"Missing output_logprobs at TITO turn {turn_index}: "
                        f"{len(output_logprobs)} logprobs for {len(output_ids)} trainable tokens."
                    )
                all_logprobs.extend([0.0] * len(output_ids))
            else:
                all_logprobs.extend(output_logprobs)
            if capture_distribution:
                payload = record.get("sampler_distribution")
                if payload is None:
                    raise ValueError(f"Missing sampler distribution at TITO turn {turn_index}.")
                distribution = SamplerDistribution.from_wire(payload, raw_lps, strict=strict_validation)
                distribution_segments.append(distribution.prefix(len(output_ids)))
        else:
            all_response_mask.extend([0] * len(output_ids))
            all_logprobs.extend([0.0] * len(output_ids))
            if capture_distribution:
                distribution_segments.append(SamplerDistribution.empty(len(output_ids)))

        cursor = prompt_len + len(output_ids)

    if cursor != total_acc_len:
        raise ValueError(
            "TITO reconstruction did not consume the accumulated token stream: "
            f"cursor={cursor}, accumulated_length={total_acc_len}."
        )

    has_routed_experts = any(record.get("routed_experts") is not None for record in records)
    if has_routed_experts and len(prompt_ids) != first_prompt_len:
        raise ValueError(
            "prompt_ids_override length must match TITO first_prompt_len when routed_experts are present, "
            f"got override={len(prompt_ids)} and first_prompt_len={first_prompt_len}."
        )
    routed_experts = _assemble_routed_experts(records, first_prompt_len, len(all_response_ids))

    if not (len(all_response_ids) == len(all_response_mask) == len(all_logprobs)):
        raise AssertionError(
            f"[TITO build_training_data] length drift over {len(records)} turns: "
            f"response_ids={len(all_response_ids)} response_mask={len(all_response_mask)} "
            f"logprobs={len(all_logprobs)}. These are appended in lockstep per turn, so a "
            "mismatch means one append site diverged from the others."
        )

    re_tokens = None if routed_experts is None else routed_experts.shape[0]
    psrl_logger.debug(
        f"[TITO build_training_data] prompt_len={len(prompt_ids)} tito_prompt_len={first_prompt_len} "
        f"response_len={len(all_response_ids)} mask_sum={sum(all_response_mask)} "
        f"logprobs_len={len(all_logprobs)} num_turns={len(records)} "
        f"total_acc_len={total_acc_len} re_tokens={re_tokens}."
    )

    sampler_distribution = SamplerDistribution.concatenate(distribution_segments) if capture_distribution else None

    return {
        "prompt_ids": prompt_ids,
        "response_ids": all_response_ids,
        "response_mask": all_response_mask,
        "logprobs": all_logprobs,
        "routed_experts": routed_experts,
        "sampler_distribution": sampler_distribution,
        "num_turns": owned_turns if trainable_trajectory_id is not None else len(records),
        "trainable_turns": trainable_turns if trainable_trajectory_id is not None else len(records),
    }
