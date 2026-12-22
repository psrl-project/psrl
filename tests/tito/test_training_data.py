"""Tests for TITO training data builder."""

import base64
import io

import numpy as np
import pytest
import torch
from psrl.utils.routed_experts import canonicalize_routed_experts
from psrl.utils.tito.snapshot import FORMAT_COMPACT, normalize_session_snapshot
from psrl.utils.tito.training_data import build_training_data

pytestmark = pytest.mark.cpu_test


def _npy_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode()


def test_single_turn_no_trim():
    """Single turn: no env tokens, no trim needed."""
    accumulated = [1, 2, 3, 10, 11, 12]
    records = [
        {
            "prompt_token_count": 3,
            "output_logprobs": [[-0.5, 10], [-0.3, 11], [-0.1, 12]],
            "finish_reason": "stop",
        }
    ]
    result = build_training_data(accumulated, records)
    assert result["prompt_ids"] == [1, 2, 3]
    assert result["response_ids"] == [10, 11, 12]
    assert result["response_mask"] == [1, 1, 1]
    assert result["logprobs"] == [-0.5, -0.3, -0.1]


def test_two_turns_with_env_tokens():
    """Two turns with environment response between them."""
    accumulated = [1, 2, 3, 10, 11, 20, 21, 30, 31]
    records = [
        {
            "prompt_token_count": 3,
            "output_logprobs": [[-0.5, 10], [-0.3, 11]],
            "finish_reason": "tool_calls",
        },
        {
            "prompt_token_count": 7,
            "output_logprobs": [[-0.2, 30], [-0.1, 31]],
            "finish_reason": "stop",
        },
    ]
    result = build_training_data(accumulated, records)
    assert result["prompt_ids"] == [1, 2, 3]
    assert result["response_ids"] == [10, 11, 20, 21, 30, 31]
    assert result["response_mask"] == [1, 1, 0, 0, 1, 1]
    assert result["logprobs"] == [-0.5, -0.3, 0.0, 0.0, -0.2, -0.1]


def _captured_turn(prompt_length, token):
    return {
        "prompt_token_count": prompt_length,
        "output_token_ids": [token],
        "output_logprobs": [[0.0, token]],
        "sampler_distribution": {
            "offsets": [0, 1],
            "token_ids": base64.b64encode(np.array([token], dtype="<i4")).decode(),
            "log_probs": base64.b64encode(np.zeros(1, dtype="<f4")).decode(),
            "complete": [True],
        },
    }


def test_sampler_support_skips_environment_tokens():
    records = [_captured_turn(1, 10), _captured_turn(3, 20)]
    dist = build_training_data([1, 10, 99, 20], records, strict_validation=True)["sampler_distribution"]
    assert dist.offsets.tolist() == [0, 1, 1, 2], "The tool token must have an empty support."
    assert dist.token_ids.tolist() == [10, 20], "Preserve both sampled tokens in order."


def test_sampler_rejects_mismatched_training_token():
    record = _captured_turn(1, 10)
    record["output_token_ids"] = [11]
    with pytest.raises(ValueError, match="disagree"):
        build_training_data([1, 11], [record])


def test_trailing_trim():
    """GLM47-style trailing stop token gets trimmed on non-last turn."""
    accumulated = [1, 2, 10, 11, 20, 30, 31]
    records = [
        {
            "prompt_token_count": 2,
            "output_logprobs": [[-0.5, 10], [-0.3, 11], [-0.9, 99]],
            "finish_reason": "tool_calls",
        },
        {
            "prompt_token_count": 5,
            "output_logprobs": [[-0.2, 30], [-0.1, 31]],
            "finish_reason": "stop",
        },
    ]
    result = build_training_data(accumulated, records, max_trim_tokens=1)
    assert result["response_ids"] == [10, 11, 20, 30, 31]
    assert result["response_mask"] == [1, 1, 0, 1, 1]
    assert result["logprobs"] == [-0.5, -0.3, 0.0, -0.2, -0.1]


def test_empty_records():
    result = build_training_data([], [])
    assert result["prompt_ids"] == []
    assert result["response_ids"] == []
    assert result["num_turns"] == 0


def test_missing_logprobs_raises():
    """Records missing logprobs for trainable tokens must fail fast instead of filling zeros."""
    accumulated = [1, 2, 3]
    records = [
        {
            "prompt_token_count": 2,
            "output_logprobs": None,
            "finish_reason": "stop",
        }
    ]
    with pytest.raises(ValueError, match="Missing output tokens"):
        build_training_data(accumulated, records)


def test_routed_experts_none_when_absent():
    """No routed_experts in records → None (backward compatible)."""
    accumulated = [1, 2, 3, 10, 11, 12]
    records = [
        {
            "prompt_token_count": 3,
            "output_logprobs": [[-0.5, 10], [-0.3, 11], [-0.1, 12]],
            "finish_reason": "stop",
        }
    ]
    assert build_training_data(accumulated, records)["routed_experts"] is None


def test_routed_experts_cross_turn_assembly():
    """Place per-turn routed-expert data at absolute positions without gaps."""
    accumulated = [1, 2, 3, 10, 11, 20, 21, 30, 31]
    num_layers, top_k = 2, 3
    t1 = np.arange(5 * num_layers * top_k, dtype=np.uint8).reshape(5, num_layers, top_k)
    t2 = np.arange(100, 100 + 3 * num_layers * top_k, dtype=np.uint8).reshape(3, num_layers, top_k)
    records = [
        {
            "prompt_token_count": 3,
            "output_logprobs": [[-0.5, 10], [-0.3, 11]],
            "finish_reason": "tool_calls",
            "routed_experts": {
                "data": _npy_b64(t1),
                "num_layers": num_layers,
                "top_k": top_k,
                "dtype": "uint8",
                "prompt_start": 0,
            },
        },
        {
            "prompt_token_count": 7,
            "output_logprobs": [[-0.2, 30], [-0.1, 31]],
            "finish_reason": "stop",
            "routed_experts": {
                "data": _npy_b64(t2),
                "num_layers": num_layers,
                "top_k": top_k,
                "dtype": "uint8",
                "prompt_start": 5,
            },
        },
    ]
    re = build_training_data(accumulated, records)["routed_experts"]
    # 9 tokens assembled in canonical int16 form: first 8 covered, final sampled token zero-filled.
    assert re.shape == (9, num_layers, top_k)
    assert re.dtype == torch.int16
    np.testing.assert_array_equal(re[0:5].numpy(), t1)
    np.testing.assert_array_equal(re[5:8].numpy(), t2)
    assert not bool(re[8].any())
    # Already-canonical int16 tensors must pass through without a second allocation.
    assert canonicalize_routed_experts(re, prompt_length=3, response_length=6).data_ptr() == re.data_ptr()


def test_compact_snapshot_expands_trimmed_boundary():
    compact = {
        "format": FORMAT_COMPACT,
        "nodes": [
            {"id": 1, "stored": True, "token_start": 0, "token_ids": [1, 2, 10, 99], "num_tokens": 4},
            {"id": 2, "stored": True, "token_start": 3, "token_ids": [20, 30], "num_tokens": 5},
        ],
        "leaves": [{"trajectory_id": 0, "node_id": 2, "path_node_ids": [1, 2]}],
    }
    expanded = normalize_session_snapshot(compact)
    assert expanded["trajectories"][0]["accumulated_token_ids"] == [1, 2, 10, 20, 30]


def test_subagent_selection_contribution_mask_and_validation_capture():
    from psrl.utils.subagent_training import SubagentTrainingPolicy
    from psrl.utils.tito.trajectory_selection import select_trainable_trajectories

    main_turn = {**_captured_turn(1, 10), "owner_trajectory_id": 0, "sequence": 2, "capture": "full"}
    sub_before = {**_captured_turn(1, 20), "owner_trajectory_id": 1, "sequence": 1, "capture": "full"}
    sub_after = {
        "prompt_token_count": 2,
        "output_token_ids": [30],
        "output_logprobs": [],
        "owner_trajectory_id": 1,
        "sequence": 3,
        "capture": "tokens",
    }
    session = {
        "session_id": "s1",
        "main_agent_id": "thread-main",
        "trajectories": [
            {
                "trajectory_id": 0,
                "thread_source": "main",
                "agent_id": "thread-main",
                "capture": "full",
                "accumulated_token_ids": [1, 10],
                "records": [main_turn],
            },
            {
                "trajectory_id": 1,
                "thread_source": "subagent",
                "agent_id": "worker-1",
                "capture": "full",
                "accumulated_token_ids": [1, 20, 30],
                "records": [sub_before, sub_after],
            },
        ],
    }
    policy = SubagentTrainingPolicy.from_mapping({"mode": "selected", "train_agents": ["worker-*"]})
    selections = select_trainable_trajectories(session, policy)
    assert [(s.trajectory["trajectory_id"], s.is_primary) for s in selections] == [(0, True), (1, False)]

    sub_data = build_training_data(
        selections[1].trajectory["accumulated_token_ids"],
        selections[1].trajectory["records"],
        trainable_trajectory_id=1,
        strict_validation=True,
    )
    assert sub_data["response_mask"] == [1, 0]
    assert sub_data["sampler_distribution"].offsets.tolist() == [0, 1, 1]

    # Validation token-only trajectories keep response_mask=1 on assistant turns without logprobs.
    val_data = build_training_data(
        [1, 10],
        [{"prompt_token_count": 1, "output_token_ids": [10], "output_logprobs": [], "capture": "tokens"}],
        trainable_trajectory_id=0,
        require_full_capture=False,
    )
    assert val_data["response_mask"] == [1] and val_data["logprobs"] == [0.0]

    # Pre- and post-compaction segments of the same agent are both kept and trained,
    # with only the latest main leaf marked session_primary.
    compacted = {
        "session_id": "s2",
        "main_agent_id": "thread-main",
        "trajectories": [
            {
                "trajectory_id": 0,
                "thread_source": "main",
                "agent_id": "thread-main",
                "capture": "full",
                "accumulated_token_ids": [1, 10],
                "records": [{**_captured_turn(1, 10), "owner_trajectory_id": 0, "sequence": 1, "capture": "full"}],
            },
            {
                "trajectory_id": 1,
                "thread_source": "subagent",
                "agent_id": "worker-1",
                "capture": "full",
                "accumulated_token_ids": [1, 20],
                "records": [{**_captured_turn(1, 20), "owner_trajectory_id": 1, "sequence": 2, "capture": "full"}],
            },
            {
                "trajectory_id": 2,
                "thread_source": "compaction",
                "agent_id": "worker-1",
                "capture": "full",
                "accumulated_token_ids": [1, 21],
                "records": [{**_captured_turn(1, 21), "owner_trajectory_id": 2, "sequence": 3, "capture": "full"}],
            },
            {
                "trajectory_id": 3,
                "thread_source": "compaction",
                "agent_id": "thread-main",
                "capture": "full",
                "accumulated_token_ids": [1, 11],
                "records": [{**_captured_turn(1, 11), "owner_trajectory_id": 3, "sequence": 4, "capture": "full"}],
            },
        ],
    }
    main_only = select_trainable_trajectories(compacted, SubagentTrainingPolicy())
    assert [(s.trajectory["trajectory_id"], s.is_primary) for s in main_only] == [(0, False), (3, True)]
    all_rows = select_trainable_trajectories(compacted, SubagentTrainingPolicy.from_mapping({"mode": "all"}))
    assert [(s.trajectory["trajectory_id"], s.is_primary) for s in all_rows] == [
        (0, False),
        (1, False),
        (2, False),
        (3, True),
    ]
