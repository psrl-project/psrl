# Session-mean-token-mean loss aggregation

Enable with `train_actor_rollout_ref.actor.loss_agg_mode=session-mean-token-mean`.
Keep `actor.policy_loss.loss_mode=vanilla` for standard PPO clipping.

For each session `s`, let `T_s` be the number of unmasked response tokens across
all of its training rows, let `w_r` be the per-row weight (default `1.0`,
configurable per role via `subagent_training.loss_weight`), and let `S` count
sessions with `T_s > 0`. The objective is

```text
L = (1 / S) * sum_s [sum_(row r, token in s) w_r * mask * token_loss / T_s].
```

PSRL's `uid` identifies the session, while `parent_id` groups independent
rollouts of the same prompt for advantage estimation and must not be used for
session aggregation.

The trainer computes one FP32 `session_loss_weights` scalar per row after rollout
rejection masking, over the entire advantage and training window. Each nonempty
row receives `w_r / (S * T_s)` and empty rows receive zero. TransferQueue carries
this dense row field alongside the nested response tensors. Row selection,
balancing, and micro-batch splitting preserve its association with the sample.

The engine passes the current micro-batch weights through `global_batch_info` to
veRL's `agg_loss`. That function multiplies the response mask by the per-row FP32
session weights and calls `masked_sum`, then multiplies by `dp_size` to compensate
for DP gradient averaging. The weighted mask keeps low-precision losses in FP32
during reduction, preserves FP64 inputs, and excludes masked nonfinite values.
Megatron micro-batch and context-parallel scaling remain unchanged. No extra
collective communication or token-sized advantage copy is needed: metadata uses
O(rows) space instead of O(response tokens), and computing session totals takes
O(rows) work after the existing mask reduction.

Normalization applies across the full training window. Optimizer mini-batches
contribute partial window losses and do not independently renormalize sessions.
Splitting or reordering rows within a window does not change their total
contribution.

Policy, entropy regularization, and KL regularization all share this aggregation.
Raw advantages and PPO clipping metrics remain unchanged. Old-policy entropy
diagnostics use session counts from their own mask, before rollout rejection runs.

## Constraints

- Empty windows produce zero aggregate loss and gradient.
- Missing or misaligned `session_loss_weights` fail explicitly rather than falling
  back to another objective.
- `pre_step` overlap is unsupported because it computes normalizers separately per
  chunk. Use `recompute` or disable overlap.
- `gspo`, `sapo`, and `geo_mean` fix their own aggregation and are rejected by
  the engine for this mode.
- Bypass rejection sampling is rejected because its mask is only known inside a
  worker micro-batch, too late to compute global session totals. Decoupled
  rejection sampling is supported.

## Verification

```bash
pytest tests/trainer/test_session_loss_and_pmr.py
```
