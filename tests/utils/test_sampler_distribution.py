from __future__ import annotations

import base64

import numpy as np
import pytest
from psrl.utils.sampler_distribution import (
    SamplerCapture,
    SamplerDistribution,
    capture_width,
    configure_capture,
    resolve_capture_mode,
)
from psrl.utils.tito.training_data import build_training_data
from psrl.workers.gen.utils import TokenOutput

pytestmark = pytest.mark.cpu_test


def test_capture_mode_width_and_protocol_contract():
    assert resolve_capture_mode("auto", top_p=0.95, top_k=-1) == "support"
    assert resolve_capture_mode("auto", top_p=1.0, top_k=16) == "support"
    assert resolve_capture_mode("auto", top_p=1.0, top_k=-1) == "topk"
    assert capture_width("topk", 32) == 32
    assert capture_width("support", 32) == 33

    capture = SamplerCapture(mode="support", budget=4, compact_support=True)
    responses_body = {"temperature": 1.0, "top_p": 0.9}
    configure_capture(responses_body, capture, protocol="responses")
    assert "logprobs" not in responses_body
    assert responses_body["top_logprobs"] == 0
    assert responses_body["sampler_top_logprobs"] == 5
    assert "message.output_text.logprobs" in responses_body["include"]

    messages_body = {"temperature": 1.0}
    configure_capture(messages_body, capture, protocol="messages")
    assert messages_body["sampler_top_logprobs"] == 5 and "logprobs" not in messages_body


def test_compact_support_adapter_and_tito_assembly():
    lp1 = np.log(0.6).astype(np.float32)
    lp2 = np.log(0.4).astype(np.float32)
    ids = np.array([[10, 11, 0], [20, 0, 0]], dtype=np.int32)
    lps = np.array([[lp1, lp2, -np.inf], [0.0, -np.inf, -np.inf]], dtype=np.float32)
    dist = SamplerDistribution.from_topk_rows(ids, lps, [(float(lp1), 10), (0.0, 20)], strict=True)
    capture = SamplerCapture(mode="support", budget=2, compact_support=True)

    out = TokenOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[10, 20],
        response_mask=[1, 1],
        sampler_distribution=dist,
        sampler_capture=capture,
    ).as_dict()
    assert out["rollout_topk_lengths"].tolist() == [0, 0, 2, 1, 0]
    assert out["rollout_support_ids"].tolist() == [10, 11, 20]
    assert out["rollout_support_complete"].tolist() == [True, True, True, True, True]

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
    assert td["response_mask"] == [1, 0, 1]
    assert td["sampler_distribution"].offsets.tolist() == [0, 2, 2, 3]
    td["sampler_distribution"].validate_capture(capture, td["response_mask"])
