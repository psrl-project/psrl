"""Session normalization prepared before training rows are distributed to workers."""

import math
from collections.abc import Hashable, Sequence

import torch


def compute_session_loss_weights(
    response_mask: torch.Tensor,
    session_ids: Sequence[Hashable],
    row_weights: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return one FP32 weight per row for the full training window.

    Each valid token in row `r` of session `s` receives weight `w_r / (S * T_s)`,
    where `w_r` defaults to `1.0`, `T_s` counts unmasked tokens across all rows of
    that session, and `S` counts nonempty sessions. Compute after rejection masking
    and before worker splitting so micro-batch partitioning never changes the
    normalized loss.
    """
    if response_mask.ndim != 2 or len(session_ids) != response_mask.shape[0]:
        raise ValueError("Expected a two-dimensional response mask and one session ID per row.")
    if row_weights is None:
        weights = [1.0] * response_mask.shape[0]
    else:
        weights = [float(w) for w in torch.as_tensor(row_weights).reshape(-1).tolist()]
        if len(weights) != response_mask.shape[0]:
            raise ValueError(f"Expected {response_mask.shape[0]} row_weights, got {len(weights)}.")
        if any(not math.isfinite(w) or w < 0.0 for w in weights):
            raise ValueError("row_weights must be finite and non-negative.")
    counts = response_mask.sum(dim=-1).tolist()
    totals: dict[Hashable, float] = {}
    for session_id, count in zip(session_ids, counts, strict=True):
        if count > 0:
            totals[session_id] = totals.get(session_id, 0) + count
    num_sessions = len(totals)
    return torch.tensor(
        [
            weight / (num_sessions * totals[sid]) if count > 0 else 0.0
            for sid, count, weight in zip(session_ids, counts, weights, strict=True)
        ],
        dtype=torch.float32,
        device=response_mask.device,
    )
