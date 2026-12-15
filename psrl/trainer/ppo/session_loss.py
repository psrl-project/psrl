"""Session normalization prepared before training rows are distributed to workers."""

from collections.abc import Hashable, Sequence

import torch


def compute_session_loss_weights(
    response_mask: torch.Tensor,
    session_ids: Sequence[Hashable],
    row_weights: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return one FP32 weight per row for the full training window (`w_r / (S * T_s)`)."""
    if response_mask.ndim != 2 or len(session_ids) != response_mask.shape[0]:
        raise ValueError("Expected a two-dimensional response mask and one session ID per row.")
    if row_weights is None:
        weights = [1.0] * response_mask.shape[0]
    else:
        weights = [float(w) for w in torch.as_tensor(row_weights).reshape(-1).tolist()]
        if len(weights) != response_mask.shape[0]:
            raise ValueError(f"Expected {response_mask.shape[0]} row_weights, got {len(weights)}.")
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


def agg_session_loss(
    loss_mat: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg_mode: str,
    session_loss_weights: torch.Tensor | None = None,
    **agg_loss_kwargs,
) -> torch.Tensor:
    """Aggregate a loss matrix, honouring PSRL's `session-mean-token-mean` mode."""
    if session_loss_weights is None:
        from verl.trainer.ppo.core_algos import agg_loss

        return agg_loss(
            loss_mat=loss_mat,
            loss_mask=loss_mask,
            loss_agg_mode=loss_agg_mode,
            **agg_loss_kwargs,
        )

    row_sums = torch.sum(loss_mat * loss_mask, dim=-1)
    return torch.sum(row_sums * session_loss_weights.to(row_sums.dtype))
