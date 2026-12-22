"""Lay response sampler rows onto the preceding prediction positions for veRL."""

from __future__ import annotations

import numpy as np
import torch

from psrl.utils.sampler_distribution import SamplerCapture, SamplerDistribution


def build_sampler_fields(
    capture: SamplerCapture,
    distribution: SamplerDistribution | None,
    response_mask: list[int],
    *,
    prompt_length: int,
) -> dict[str, torch.Tensor]:
    """Validate the finalized trajectory once and materialize its training fields."""
    if distribution is None:
        if not capture.enabled:
            return {}
        if any(response_mask):
            raise ValueError("Sampler capture was requested but the trajectory has no distribution.")
        distribution = SamplerDistribution.empty(len(response_mask))
    if prompt_length < 1:
        raise ValueError(f"Expected a positive prompt length, got {prompt_length}.")
    counts = distribution.validate_capture(capture, response_mask)
    start = prompt_length - 1
    size = prompt_length + len(distribution)
    complete = torch.ones(size, dtype=torch.bool)
    if capture.mode == "support" and capture.compact_support:
        lengths = np.zeros(size, dtype=np.int32)
        lengths[start:-1] = counts
        # A single TITO turn can still point into immutable decoded bytes.
        return {
            "rollout_topk_lengths": torch.from_numpy(lengths),
            "rollout_support_ids": torch.from_numpy(np.require(distribution.token_ids, np.int32, "W")),
            "rollout_support_log_probs": torch.from_numpy(np.require(distribution.log_probs, np.float32, "W")),
            "rollout_support_complete": complete,
        }

    from verl.trainer.ppo.score_centering import HEAD_PADDING_ID, dummy_rollout_topk

    width = capture.budget
    ids, log_probs = dummy_rollout_topk(size, width)
    ids_view, log_probs_view = ids.numpy(), log_probs.numpy()
    active = np.flatnonzero(counts) + start
    if capture.mode == "topk":
        ids_view[active] = distribution.token_ids.reshape(-1, width)
        log_probs_view[active] = distribution.log_probs.reshape(-1, width)
        complete.numpy()[active] = False
    else:
        # Reuse the same scatter indices for both fields and retain dummy rows outside the loss.
        rows = np.repeat(np.arange(len(counts)), counts)
        cols = np.arange(len(distribution.token_ids)) - distribution.offsets[rows]
        rows += start
        ids_view[active] = HEAD_PADDING_ID
        log_probs_view[active] = -np.inf
        ids_view[rows, cols] = distribution.token_ids
        log_probs_view[rows, cols] = distribution.log_probs
    return {"rollout_topk_ids": ids, "rollout_topk_log_probs": log_probs, "rollout_support_complete": complete}
