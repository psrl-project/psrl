"""Check sampler transport against the patched veRL padding and logits processor."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from psrl.utils.sampler_adapter import build_sampler_fields
from psrl.utils.sampler_distribution import SamplerCapture, SamplerDistribution
from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.trainer.ppo.score_centering import score_centering_logits_processor

pytestmark = pytest.mark.cpu_test


def test_topk_prediction_rows():
    head = SamplerDistribution.from_topk_rows(np.array([[3, 5]]), np.array([[-0.7, -1.0]]))
    dist = SamplerDistribution.concatenate([head, SamplerDistribution.empty(1), head])
    fields = build_sampler_fields(SamplerCapture(mode="topk", budget=2), dist, [1, 0, 1], prompt_length=2)
    assert fields["rollout_topk_ids"][[1, 3]].tolist() == [[3, 5], [3, 5]], "Align with the preceding tokens."
    assert fields["rollout_support_complete"].tolist() == [True, False, True, False, True], (
        "Only active topk rows have unknown support."
    )


def _support_batch(compact, padding_only):
    dist = SamplerDistribution.from_topk_rows(
        np.array([[3, 5, 0], [4, 0, 0]]),
        np.array([[np.log(0.6), np.log(0.4), -np.inf], [0.0, -np.inf, -np.inf]]),
    )
    capture = SamplerCapture(mode="support", budget=2, compact_support=compact)
    fields = build_sampler_fields(capture, dist, [1, 1], prompt_length=2)
    source = dict(prompts=torch.tensor([1, 2]), responses=torch.tensor([3, 4]), response_mask=torch.ones(2), **fields)
    padding, _ = construct_minimal_padding_template(source, {}, 0, pad_uid=-1)
    assert padding["rollout_support_complete"].shape == padding["input_ids"].shape, "Resize padding receipts."
    if compact:
        assert padding["rollout_topk_lengths"].sum() == 0, "Padding must have empty support."
        assert padding["rollout_support_ids"].numel() == 0, "Do not transport padding entries."
    return {k: padding[k] if padding_only else torch.cat([v, padding[k]]) for k, v in fields.items()}


@pytest.mark.parametrize("padding_only", [False, True])
def test_compact_matches_dense_scores_and_gradients(padding_only):
    config = SimpleNamespace(policy_loss=SimpleNamespace(rollout_correction={"rollout_is": "token"}))
    labels = torch.tensor([0, 0] if padding_only else [2, 3, 4, 0, 0, 0])
    mask = torch.tensor([0, 0] if padding_only else [0, 1, 1, 0, 0, 0], dtype=torch.bool)
    logits = torch.randn(1, len(labels), 8, generator=torch.Generator().manual_seed(7), requires_grad=True)

    def evaluate(compact):
        data = _support_batch(compact, padding_only)
        output = score_centering_logits_processor(logits, data, config, sampled_token_ids=labels)
        scores = output["log_probs"] - output["sc_correction"]
        assert torch.isfinite(scores).all(), "Even masked rows need a finite normalization."
        loss = -scores[0, mask].sum()
        (gradient,) = torch.autograd.grad(loss, logits)
        assert torch.isfinite(gradient).all(), "Padding must not introduce invalid gradients."
        assert not gradient[0, ~mask].any(), "Masked positions must not receive gradients."
        return loss, gradient

    torch.testing.assert_close(evaluate(True), evaluate(False))
