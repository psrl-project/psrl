"""Convert captured `SamplerDistribution` rows into veRL score-centering tensors.

Provides three transport layouts aligned to prediction rows (`prompt_length - 1 + r`):

- `to_dense_topk`: fixed-width top-k head (`rollout_topk_ids`, `rollout_topk_log_probs`).
- `to_dense_support`: right-padded dense support head.
- `to_compact_support`: compact per-row lengths + flat support ids/log-probs (reconstructed
  on GPU in `score_centering_logits_processor` to cut TransferQueue/host memory).

Every adapter also emits `rollout_support_complete` so the trainer renormalizes only rows
whose captured head provably covers the realized sampling support.
"""

from __future__ import annotations

import numpy as np
import torch

from psrl.utils.sampler_distribution import SamplerDistribution


def _validate_support(distribution: SamplerDistribution, response_mask: list[int], width: int) -> np.ndarray:
    """Validate a support capture and return per-row entry counts."""
    rows = len(distribution)
    if rows != len(response_mask):
        raise ValueError(f"sampler distribution has {rows} rows but response_mask has {len(response_mask)}.")
    if width < 1:
        raise ValueError("support capture width must be positive.")
    counts = np.diff(distribution.offsets)
    if counts.size and int(counts.max()) > width:
        raise ValueError(f"sampler support width {int(counts.max())} exceeds the capture budget {width}.")
    active = np.asarray(response_mask, dtype=bool)
    if np.any(counts[~active] != 0):
        raise ValueError("environment/tool rows must have an empty sampler support.")
    return counts


def _pad_support(flat: np.ndarray, offsets: np.ndarray, counts: np.ndarray, width: int, *, fill, dtype) -> np.ndarray:
    """Vectorized scatter of a flat ragged support buffer into `[rows, width]`."""
    rows = len(counts)
    out = np.full((rows, width), fill, dtype=dtype)
    total = int(counts.sum())
    if total:
        row_idx = np.repeat(np.arange(rows, dtype=np.int32), counts)
        col_idx = np.arange(total, dtype=np.int32) - np.repeat(offsets[:-1].astype(np.int32), counts)
        out[row_idx, col_idx] = flat
    return out


def _support_complete_rows(complete: np.ndarray, active: np.ndarray, *, prompt_length: int, rows: int) -> torch.Tensor:
    """Lay per-response completeness receipts onto `prompt_length - 1 + r`."""
    if prompt_length < 1:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    seq = torch.ones(prompt_length + rows, dtype=torch.bool)
    active_rows = np.flatnonzero(active)
    if active_rows.size:
        dest = torch.as_tensor(active_rows, dtype=torch.long) + (prompt_length - 1)
        seq[dest] = torch.as_tensor(complete[active], dtype=torch.bool)
    return seq


def to_dense_topk(
    distribution: SamplerDistribution,
    response_mask: list[int],
    *,
    prompt_length: int,
) -> dict[str, torch.Tensor]:
    """Lay a fixed-width top-k head onto the full sequence as `rollout_topk_*`."""
    from verl.trainer.ppo.score_centering import dummy_rollout_topk

    rows = len(distribution)
    if rows != len(response_mask):
        raise ValueError(f"sampler distribution has {rows} rows but response_mask has {len(response_mask)}.")
    counts = np.diff(distribution.offsets)
    active = np.asarray(response_mask, dtype=bool)
    if np.any(counts[~active] != 0):
        raise ValueError("environment/tool rows must have an empty sampler head.")
    active_counts = counts[active]
    if active_counts.size == 0:
        raise ValueError("topk capture has no active row.")
    width = int(active_counts[0])
    if width < 1 or np.any(active_counts != width):
        raise ValueError(f"topk capture must be fixed width, got widths {np.unique(active_counts).tolist()}.")

    ids_active = torch.as_tensor(distribution.token_ids.reshape(-1, width), dtype=torch.int32)
    log_probs_active = torch.as_tensor(distribution.log_probs.reshape(-1, width), dtype=torch.float32)
    if ids_active.shape[0] != int(active.sum()):
        raise ValueError(
            f"sampler head covers {ids_active.shape[0]} rows but {int(active.sum())} response rows are active."
        )
    if prompt_length < 1:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    seq_ids, seq_log_probs = dummy_rollout_topk(prompt_length + rows, width)
    dest = torch.as_tensor(np.flatnonzero(active), dtype=torch.long) + (prompt_length - 1)
    seq_ids[dest] = ids_active
    seq_log_probs[dest] = log_probs_active
    complete = np.zeros(rows, dtype=np.bool_)
    return {
        "rollout_topk_ids": seq_ids,
        "rollout_topk_log_probs": seq_log_probs,
        "rollout_support_complete": _support_complete_rows(complete, active, prompt_length=prompt_length, rows=rows),
    }


def to_dense_support(
    distribution: SamplerDistribution,
    response_mask: list[int],
    *,
    width: int,
    prompt_length: int,
) -> dict[str, torch.Tensor]:
    """Lay compact support rows onto the full sequence as a dense right-padded head."""
    from verl.trainer.ppo.score_centering import HEAD_PADDING_ID, pad_rollout_topk

    if prompt_length < 1:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    counts = _validate_support(distribution, response_mask, width)
    ids = _pad_support(
        distribution.token_ids, distribution.offsets, counts, width, fill=HEAD_PADDING_ID, dtype=np.int32
    )
    log_probs = _pad_support(
        distribution.log_probs, distribution.offsets, counts, width, fill=-np.inf, dtype=np.float32
    )
    seq_ids, seq_log_probs = pad_rollout_topk(
        torch.from_numpy(ids), torch.from_numpy(log_probs), prompt_length=prompt_length
    )
    return {
        "rollout_topk_ids": seq_ids,
        "rollout_topk_log_probs": seq_log_probs,
        "rollout_support_complete": _support_complete_rows(
            distribution.complete,
            np.asarray(response_mask, dtype=bool),
            prompt_length=prompt_length,
            rows=len(distribution),
        ),
    }


def to_compact_support(
    distribution: SamplerDistribution,
    response_mask: list[int],
    *,
    width: int,
    prompt_length: int,
) -> dict[str, torch.Tensor]:
    """Emit compact support transport (`rollout_topk_lengths` + flat ids/log-probs)."""
    if prompt_length < 1:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    rows = len(distribution)
    counts = _validate_support(distribution, response_mask, width)
    seq_lengths = np.zeros(prompt_length + rows, dtype=np.int32)
    seq_lengths[prompt_length - 1 : prompt_length - 1 + rows] = counts
    return {
        "rollout_topk_lengths": torch.from_numpy(seq_lengths),
        "rollout_support_ids": torch.from_numpy(distribution.token_ids.astype(np.int32)),
        "rollout_support_log_probs": torch.from_numpy(distribution.log_probs.astype(np.float32)),
        "rollout_support_complete": _support_complete_rows(
            distribution.complete, np.asarray(response_mask, dtype=bool), prompt_length=prompt_length, rows=rows
        ),
    }
