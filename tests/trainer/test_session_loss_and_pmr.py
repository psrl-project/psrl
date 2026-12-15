"""Unit tests for session-mean-token-mean weights and prefix match rate math."""

import numpy as np
import pytest
import torch
from psrl.trainer.ppo.session_loss import compute_session_loss_weights
from psrl.utils.metrics.prefix_match_rate import compute_pmr_metrics

pytestmark = pytest.mark.cpu_test


def test_compute_session_loss_weights():
    response_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.float32)
    weights = compute_session_loss_weights(response_mask, ["a", "a", "b", "c"])
    assert torch.allclose(weights, torch.tensor([1 / 12, 1 / 12, 1 / 6, 0.0], dtype=torch.float32))
    assert torch.isclose((response_mask * weights.unsqueeze(-1)).sum(), torch.tensor(1.0))
    scaled = compute_session_loss_weights(response_mask, ["a", "a", "b", "c"], row_weights=[2.0, 0.5, 1.0, 3.0])
    assert torch.allclose(scaled, torch.tensor([2 / 12, 0.5 / 12, 1 / 6, 0.0], dtype=torch.float32))


def test_compute_pmr_metrics():
    seqs = [np.array([1, 2, 3, 4]), np.array([1, 2, 3, 5]), np.array([1, 2, 9])]
    metrics = compute_pmr_metrics(seqs, group_ids=[10, 10, 20])
    assert metrics["pmr/common_prefix_len"] == 2
    assert metrics["pmr/compression_ratio"] == pytest.approx(11 / 6)
    assert metrics["pmr/within_compression_ratio/max"] == pytest.approx(8 / 5)
    assert metrics["pmr/cross_compression_ratio/max"] == pytest.approx(8 / 6)
