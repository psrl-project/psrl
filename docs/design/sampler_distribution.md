# Sampler distributions for score centering

This infrastructure captures the sampling distribution during rollout and exposes differentiable
sparse trainer log-probs, then feeds the score-centering correction into the actor loss through
veRL's `score_centering_ppo_loss`. Both the top-k head model (`top_p=1`) and the exact top-p support
model (`top_p<1`) are supported.

The algorithm, its two head models, and the end-to-end workflow are described in
[score_centering.md](score_centering.md). This page covers the capture wire contract.

## Capture

Use a session agent that sends completions through SessionRouter and TITO, and apply these
rollout overrides:

```yaml
gen_actor_rollout_ref:
  rollout:
    sampler_distribution: auto   # disabled | topk | support | auto
    sampler_max_tokens: 128      # topk head size, or the support budget
    sampler_compact_support: true
    sampler_strict_validation: false
    logprobs_mode: processed_logprobs
    temperature: 1.0
    top_p: 1.0                   # topk needs 1.0, support allows < 1
    top_k: -1
```

The vLLM engine receives a sufficient `max_logprobs` limit automatically, and an
explicit smaller engine limit is rejected. A missing capture in a training session
is an error. Validation sessions and non-trainable subagent turns disable capture.

For truncated sampling, compact capture can also hold a complete top-p support
(`sampler_distribution: support`, with `sampler_max_tokens` as the per-token budget and one extra
sentinel entry whose negative infinite log probability proves the finite support fits). Support mode
is trainable: the trainer renormalizes its log-probs over the recorded support, so the centering term
becomes the exact expected score with no tail model. Unused slots and masked environment/tool rows
carry the `HEAD_PADDING_ID` sentinel (`-1`, `-inf`) and are excluded by a head mask, so they never
contribute to the loss.

Capture requires positive temperature and non-speculative sampling. SessionRouter
buffers one non-streaming completion per turn. Chat, Responses, and Anthropic Messages paths all
capture (Messages and Responses lower to the canonical chat training IR inside SMG). The native
`/generate` path returns the head in its own response metadata instead of TITO. Multiple turns,
tool/environment tokens, branching TITO trajectories, and abort/continuation share the same row
alignment contract.

## Data contract

SMG accepts `sampler_top_logprobs` independently of the response's `top_logprobs`.
`sampler_top_logprobs` controls TITO capture while `top_logprobs` controls alternatives
returned to the agent. PSRL requests zero response alternatives to avoid sending
the captured head twice.

Each TITO turn contains `sampler_capture_width` and, when captured,
`sampler_distribution`:

| Field | Wire representation | Meaning |
|---|---|---|
| `offsets` | Integer array | Entry boundaries for each generated token |
| `token_ids` | Base64 little-endian int32 | Flattened vocabulary IDs |
| `log_probs` | Base64 little-endian float32 | Processed sampler log probabilities |
| `complete` | Boolean array | A masked sentinel proved complete support |

IDs and probabilities have equal entry counts. Rows cannot contain duplicate IDs,
invalid probabilities, or an inconsistent sampled-token probability. Complete
supports include the sampled token. Incomplete heads may omit it, so the sampled
token's own log probability remains a separate field.

The gateway preserves all rows across partial rollouts. A missing nonempty segment
invalidates the capture. An empty abort adds no rows. TITO tree copies share
immutable entry buffers, and only finite entries are serialized.

PSRL applies boundary trimming to tokens and distributions together. Tool, environment,
and masked non-contributing turns have empty rows. Entry buffers use int32/float32 and
stay compact on the wire until the adapter expands them. `sampler_distribution: auto`
resolves to `support` when `top_p < 1` or `top_k > 0`, and to `topk` otherwise.

## Training interface

`psrl.utils.sampler_adapter` converts the compact rows into the training contract over the full
prompt+response sequence. Response token `r` sits at prediction row `prompt_length - 1 + r`, while
prompt, padding, and masked environment/tool rows carry the `HEAD_PADDING_ID` sentinel (`-1`, `-inf`)
and are excluded by a head mask. Three producers match the trainable paths:

- `to_dense_topk`: fixed-width top-k head, consumed with the full-vocabulary normalizer.
- `to_dense_support`: right-pads each row to `sampler_max_tokens + 1` for the complete support.
- `to_compact_support` (`rollout.sampler_compact_support`): ships per-row lengths plus the flat
  support ids and log-probs instead of dense `[T, K]` heads, and the trainer reconstructs both
  dense arrays on device. It is the default and works under context parallelism, saving host and
  TransferQueue memory while keeping GPU memory unchanged.

The engine consumes the head through veRL's `score_centering_ppo_loss` on FSDP, or the Megatron
`_lm_head_logits_processor` branch that normalizes with the tensor-parallel group. FSDP gathers the
DTensor vocabulary shard before the logits processor, so it needs no process group. Megatron scales
the logits by temperature in the engine, passes the tensor-parallel group plus the unpadded
vocabulary size, and clones the logits before its destructive cross-entropy backward. Both paths
require materialized logits and reject fused logits/loss kernels. In support mode, the processor
renormalizes the trainer over each row's recorded support (`_SupportHeadLogProbs`) instead of the
full vocabulary.

`rollout.sampler_strict_validation` gates the per-row checks that sort each row (duplicate ids,
probability mass, sampled-token agreement). Structural checks always run so normal training stays
cheap and CI runs can enable the full check. The logits processor emits `sc_correction`,
`sc_sampler_head_mass`, `sc_train_head_mass`, and `sc_tail_ratio` per token, logged as `actor/sc_*`
(`sc_tail_ratio` is the top-k tail-mass ratio and is neutral in support mode).

## Verification

Run the focused CPU suite from the PSRL root:

```bash
python -m pytest -q \
  tests/trainer/test_score_centering.py \
  tests/tito/test_training_data.py \
  tests/tito/test_session_router.py \
  tests/tito/test_session_agent_loop.py
```

The compact representation bounds storage by the captured entries, though vLLM
still transfers its requested rectangular logprob buffer before the gateway compacts it.
