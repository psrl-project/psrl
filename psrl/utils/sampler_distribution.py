"""Represent sampler distributions as compact response-aligned sparse rows."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

MAX_SAMPLER_CAPTURE_WIDTH = 1 << 20
RESPONSES_LOGPROBS_INCLUDE = "message.output_text.logprobs"


@dataclass(frozen=True)
class SamplerCapture:
    """Resolved capture configuration shared by rollout requests and training batches."""

    mode: str = "disabled"
    budget: int = 32
    compact_support: bool = True
    strict: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("disabled", "topk", "support"):
            raise ValueError(f"Unknown sampler_distribution mode {self.mode!r}.")
        if self.budget < 1 or self.width > MAX_SAMPLER_CAPTURE_WIDTH:
            raise ValueError(f"Invalid sampler_max_tokens budget {self.budget!r} for mode {self.mode!r}.")

    @property
    def enabled(self) -> bool:
        return self.mode != "disabled"

    @property
    def width(self) -> int:
        # Support capture needs one extra column to prove that no finite entry was dropped.
        return self.budget + (self.mode == "support") if self.enabled else 0

    def validate_sampling(self, params: Mapping) -> None:
        """Check the sampling policy against the requested head layout."""
        if not self.enabled:
            return
        if float(params.get("temperature", 1.0)) <= 0:
            raise ValueError("Sampler distribution capture requires positive temperature.")
        if float(params.get("min_p", 0.0)) > 0:
            raise ValueError("Sampler distribution capture requires min_p=0.")
        top_p = float(params.get("top_p", 1.0))
        top_k = int(params.get("top_k", -1))
        if self.mode == "topk" and (top_p < 1 or top_k > 0):
            raise ValueError("Truncated sampling requires sampler_distribution=support.")
        if self.mode == "support" and top_p == 1 and top_k > self.budget:
            raise ValueError(f"Sampling top_k={top_k} exceeds sampler_max_tokens={self.budget}.")

    @classmethod
    def from_rollout_config(cls, rollout_config) -> SamplerCapture:
        mode = rollout_config.get("sampler_distribution", "disabled")
        if mode == "auto":
            mode = "support" if rollout_config["top_p"] < 1 or rollout_config["top_k"] > 0 else "topk"
        return cls(
            mode=mode,
            budget=int(rollout_config.get("sampler_max_tokens", 32)),
            compact_support=bool(rollout_config.get("sampler_compact_support", True)),
            strict=bool(rollout_config.get("sampler_strict_validation", False)),
        )


DISABLED_CAPTURE = SamplerCapture()


def configure_capture(body: dict, capture: SamplerCapture, *, protocol: str) -> None:
    """Apply the sampler capture contract to a Chat, Responses, or Messages request body."""
    if protocol not in ("chat", "responses", "messages"):
        raise ValueError(f"Unknown request protocol {protocol!r}.")
    if protocol in ("chat", "responses"):
        if protocol == "chat":
            body["logprobs"] = True
        body.setdefault("top_logprobs", 0)
        if protocol == "responses":
            include = body.get("include")
            if include is None:
                items: list[str] = []
            elif isinstance(include, (list, tuple)):
                items = list(include)
            else:
                raise TypeError("include must be a list.")
            if RESPONSES_LOGPROBS_INCLUDE not in items:
                items.append(RESPONSES_LOGPROBS_INCLUDE)
            body["include"] = items
    if capture.enabled:
        capture.validate_sampling(body)
        body["sampler_top_logprobs"] = capture.width
    else:
        body.pop("sampler_top_logprobs", None)


@dataclass(frozen=True)
class SamplerDistribution:
    """Store sparse token IDs and log-probs with CSR offsets per response token.

    Empty rows represent masked environment tokens. ``complete`` witnesses whether
    the captured row covers the entire realized sampling support.
    """

    offsets: np.ndarray
    token_ids: np.ndarray
    log_probs: np.ndarray
    complete: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def prefix(self, length: int) -> SamplerDistribution:
        """Truncate response rows without copying entry buffers."""
        if not 0 <= length <= len(self):
            raise ValueError(f"Invalid sampler distribution prefix length {length!r}.")
        end = int(self.offsets[length])
        return SamplerDistribution(
            self.offsets[: length + 1],
            self.token_ids[:end],
            self.log_probs[:end],
            self.complete[:length],
        )

    @classmethod
    def empty(cls, rows: int) -> SamplerDistribution:
        """Construct empty rows for masked environment/tool tokens."""
        return cls(
            np.zeros(rows + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.zeros(rows, dtype=np.bool_),
        )

    @classmethod
    def from_wire(cls, payload: dict, sampled: list, *, strict: bool = False) -> SamplerDistribution:
        """Decode and validate a TITO wire distribution against its sampled tokens."""
        offsets = np.asarray(payload["offsets"], dtype=np.int64)
        ids = np.frombuffer(base64.b64decode(payload["token_ids"], validate=True), dtype="<i4")
        log_probs = np.frombuffer(base64.b64decode(payload["log_probs"], validate=True), dtype="<f4")
        complete = np.asarray(payload["complete"], dtype=np.bool_)
        rows = len(sampled)
        if (
            offsets.ndim != 1
            or len(offsets) != rows + 1
            or complete.shape != (rows,)
            or offsets[0] != 0
            or offsets[-1] != len(ids)
            or len(ids) != len(log_probs)
            or np.any(np.diff(offsets) <= 0)
        ):
            raise ValueError("Sampler distribution offsets do not align with sampled tokens.")
        if np.any(ids < 0) or not np.isfinite(log_probs).all() or np.any(log_probs > 1e-6):
            raise ValueError("Sampler distribution contains invalid IDs or log probabilities.")
        distribution = cls(offsets, ids, log_probs, complete)
        if strict:
            distribution._validate_sampled(sampled)
        return distribution

    def _validate_sampled(self, sampled: Iterable[tuple[float, int]]) -> None:
        """Validate per-row ID uniqueness, probability mass, and sampled-token agreement."""
        for row, (sample_logprob, sample_id) in zip(range(len(self)), sampled, strict=True):
            if not np.isfinite(sample_logprob) or sample_logprob > 1e-6 or sample_id < 0:
                raise ValueError(f"Invalid sampled token or log probability at row {row}.")
            start, end = self.offsets[row : row + 2]
            row_ids, row_lp = self.token_ids[start:end], self.log_probs[start:end]
            if len(np.unique(row_ids)) != len(row_ids):
                raise ValueError(f"Duplicate sampler token IDs at row {row}.")
            mass = np.exp(row_lp.astype(np.float64)).sum()
            if mass > 1 + 2e-5 or (self.complete[row] and abs(mass - 1) > 2e-5):
                raise ValueError(f"Invalid sampler probability mass {mass!r} at row {row}.")
            selected = row_ids == sample_id
            if self.complete[row] and not selected.any():
                raise ValueError(f"Complete sampler support omits the sampled token at row {row}.")
            if selected.any() and not np.isclose(row_lp[selected][0], sample_logprob, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Sampler head and sampled log probability disagree at row {row}.")

    @classmethod
    def from_topk_rows(
        cls,
        token_ids: np.ndarray,
        log_probs: np.ndarray,
        *,
        sampled: Iterable[tuple[float, int]] | None = None,
    ) -> SamplerDistribution:
        """Build a distribution from a fixed-width `/generate` head (`-inf` marks support completeness)."""
        ids = np.asarray(token_ids)
        logps = np.asarray(log_probs, dtype=np.float32)
        if ids.ndim != 2 or ids.shape != logps.shape or ids.shape[0] < 1 or ids.shape[1] < 1:
            raise ValueError(f"topk rows must be a shared [R, k] shape, got {ids.shape} and {logps.shape}.")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Sampler token IDs must be integers.")
        finite = np.isfinite(logps)
        sentinel = np.isneginf(logps)
        if np.any((~finite) & (~sentinel)):
            raise ValueError("Sampler rows contain NaN or positive infinity.")
        if np.any(np.maximum.accumulate(sentinel, axis=-1) & finite):
            raise ValueError("Finite sampler entries must precede the support sentinel.")
        flat_ids = ids[finite]
        flat_log_probs = logps[finite]
        if np.any(flat_log_probs > 1e-6) or np.any(flat_ids < 0) or np.any(flat_ids > np.iinfo(np.int32).max):
            raise ValueError("Sampler rows contain invalid IDs or log probabilities.")
        complete = sentinel.any(-1)
        counts = finite.sum(-1)
        offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        distribution = cls(
            offsets=offsets,
            token_ids=flat_ids.astype(np.int32, copy=False),
            log_probs=flat_log_probs,
            complete=complete,
        )
        if sampled is not None:
            distribution._validate_sampled(sampled)
        return distribution

    @classmethod
    def concatenate(cls, segments: list[SamplerDistribution]) -> SamplerDistribution:
        """Join turn and environment segments with one allocation per entry buffer."""
        if not segments:
            return cls.empty(0)
        if len(segments) == 1:
            return segments[0]
        counts = np.concatenate([np.diff(segment.offsets) for segment in segments])
        offsets = np.empty(len(counts) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        return cls(
            offsets,
            np.concatenate([segment.token_ids for segment in segments]),
            np.concatenate([segment.log_probs for segment in segments]),
            np.concatenate([segment.complete for segment in segments]),
        )

    def validate_capture(self, capture: SamplerCapture, response_mask: list[int]) -> np.ndarray:
        """Validate the final trajectory and return row lengths for transport."""
        active = np.asarray(response_mask, dtype=np.bool_)
        if active.shape != (len(self),):
            raise ValueError("Sampler distribution and response mask lengths differ.")
        if not capture.enabled:
            raise ValueError("Sampler distribution present while capture is disabled.")
        counts = np.diff(self.offsets)
        if not np.array_equal(counts > 0, active):
            raise ValueError("Sampler distribution rows do not match the response mask.")
        if capture.mode == "topk" and np.any(counts[active] != capture.budget):
            raise ValueError(f"Expected exactly {capture.budget} sampler entries per active topk row.")
        if capture.mode == "support" and (not self.complete[active].all() or np.any(counts > capture.budget)):
            raise ValueError("Sampler support exceeds the capture budget. Increase sampler_max_tokens.")
        return counts
