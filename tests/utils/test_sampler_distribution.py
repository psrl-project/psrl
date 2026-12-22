from __future__ import annotations

import base64

import numpy as np
import pytest
from psrl.utils.sampler_adapter import build_sampler_fields
from psrl.utils.sampler_distribution import SamplerCapture, SamplerDistribution, configure_capture
from psrl.utils.tito.training_data import build_training_data
from psrl.workers.gen.utils import TokenOutput

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("top_p", "top_k", "mode", "width"), [(0.95, -1, "support", 33), (1.0, 16, "support", 33), (1.0, -1, "topk", 32)]
)
def test_auto_capture(top_p, top_k, mode, width):
    capture = SamplerCapture.from_rollout_config({"sampler_distribution": "auto", "top_p": top_p, "top_k": top_k})
    assert (capture.mode, capture.width) == (mode, width), "Truncated sampling needs a completeness sentinel."


def test_capture_rejects_impossible_budgets():
    with pytest.raises(ValueError, match="budget"):
        SamplerCapture(mode="support", budget=0)
    capture = SamplerCapture(mode="support", budget=4)
    with pytest.raises(ValueError, match="top_k"):
        capture.validate_sampling({"top_k": 5})
    capture.validate_sampling({"top_k": 5, "top_p": 0.8})


def test_capture_protocol_contract():
    capture = SamplerCapture(mode="support", budget=4, compact_support=True)
    responses_body = {"temperature": 1.0, "top_p": 0.9}
    configure_capture(responses_body, capture, protocol="responses")
    assert "logprobs" not in responses_body, "Responses uses include for sampled log probabilities."
    assert responses_body["top_logprobs"] == 0, "The public top logprob count defaults to zero."
    assert responses_body["sampler_top_logprobs"] == 5, "Capture needs its own sentinel column."
    assert "message.output_text.logprobs" in responses_body["include"], "Request output log probabilities."

    messages_body = {"temperature": 1.0}
    configure_capture(messages_body, capture, protocol="messages")
    assert messages_body == {"temperature": 1.0, "sampler_top_logprobs": 5}, "Keep Messages free of OpenAI fields."


@pytest.mark.parametrize("protocol", ["chat", "responses"])
def test_disabled_capture_preserves_public_logprobs(protocol):
    body = {"top_logprobs": 3, "sampler_top_logprobs": 42}
    configure_capture(body, SamplerCapture(), protocol=protocol)
    assert body["top_logprobs"] == 3, "Caller logprob requests must survive routing."
    assert "sampler_top_logprobs" not in body, "Only the router may enable internal capture."


def test_compact_support_adapter_and_tito_assembly():
    lp1 = np.log(0.6).astype(np.float32)
    lp2 = np.log(0.4).astype(np.float32)
    ids = np.array([[10, 11, 0], [20, 0, 0]], dtype=np.int32)
    lps = np.array([[lp1, lp2, -np.inf], [0.0, -np.inf, -np.inf]], dtype=np.float32)
    dist = SamplerDistribution.from_topk_rows(ids, lps, sampled=[(float(lp1), 10), (0.0, 20)])
    capture = SamplerCapture(mode="support", budget=2, compact_support=True)

    out = TokenOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[10, 20],
        response_mask=[1, 1],
        sampler_distribution=dist,
    ).as_dict(sampler_capture=capture)
    assert out["rollout_topk_lengths"].tolist() == [0, 0, 2, 1, 0], "Lengths must align with prediction rows."
    assert out["rollout_support_ids"].tolist() == [10, 11, 20], "Only finite entries belong in the support."
    assert out["rollout_support_complete"].all(), "Support mode requires complete rows."
    assert np.shares_memory(out["rollout_support_ids"].numpy(), dist.token_ids), "Share writable ID buffers."
    assert np.shares_memory(out["rollout_support_log_probs"].numpy(), dist.log_probs), "Share writable probabilities."

    wire_t1 = {
        "offsets": [0, 2],
        "token_ids": base64.b64encode(np.array([10, 11], dtype="<i4").tobytes()).decode(),
        "log_probs": base64.b64encode(np.array([lp1, lp2], dtype="<f4").tobytes()).decode(),
        "complete": [True],
    }
    wire_t2 = {
        "offsets": [0, 1],
        "token_ids": base64.b64encode(np.array([20], dtype="<i4").tobytes()).decode(),
        "log_probs": base64.b64encode(np.array([0.0], dtype="<f4").tobytes()).decode(),
        "complete": [True],
    }
    td = build_training_data(
        [1, 2, 10, 99, 20],
        [
            {
                "prompt_token_count": 2,
                "output_token_ids": [10],
                "output_logprobs": [[float(lp1), 10]],
                "sampler_distribution": wire_t1,
            },
            {
                "prompt_token_count": 4,
                "output_token_ids": [20],
                "output_logprobs": [[0.0, 20]],
                "sampler_distribution": wire_t2,
            },
        ],
        strict_validation=True,
    )
    assert td["response_mask"] == [1, 0, 1], "Mask the environment token."
    assert td["sampler_distribution"].offsets.tolist() == [0, 2, 2, 3], "Environment rows have no entries."
    td["sampler_distribution"].validate_capture(capture, td["response_mask"])


@pytest.mark.parametrize("strict", [False, True])
def test_tito_rejects_mismatched_training_token(strict):
    record = {
        "prompt_token_count": 1,
        "output_token_ids": [10],
        "output_logprobs": [[0.0, 11]],
        "sampler_distribution": {
            "offsets": [0, 1],
            "token_ids": base64.b64encode(np.array([11], dtype="<i4").tobytes()).decode(),
            "log_probs": base64.b64encode(np.zeros(1, dtype="<f4").tobytes()).decode(),
            "complete": [True],
        },
    }
    with pytest.raises(ValueError, match="disagree"):
        build_training_data([1, 10], [record], strict_validation=strict)


def test_capture_checks_only_retained_rows():
    capture = SamplerCapture(mode="support", budget=1)
    dist = SamplerDistribution.from_topk_rows(np.array([[2, 0], [3, 4]]), np.array([[0.0, -np.inf], [-0.7, -0.7]]))
    with pytest.raises(ValueError, match="budget"):
        build_sampler_fields(capture, dist, [1, 1], prompt_length=1)
    fields = build_sampler_fields(capture, dist.prefix(1), [1], prompt_length=1)
    assert fields["rollout_topk_lengths"].tolist() == [1, 0], "Ignore overflow outside the retained response."
    with pytest.raises(ValueError, match="no distribution"):
        build_sampler_fields(capture, None, [1], prompt_length=1)
    with pytest.raises(ValueError, match="exactly 2"):
        build_sampler_fields(SamplerCapture(mode="topk", budget=2), dist.prefix(1), [1], prompt_length=1)
    with pytest.raises(ValueError, match="response mask"):
        build_sampler_fields(capture, dist.prefix(1), [0], prompt_length=1)
