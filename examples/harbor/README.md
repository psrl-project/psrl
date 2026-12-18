# Harbor training and evaluation

Use a trusted, read-only tree of single-instruction Harbor tasks. Terminus 2
runs in P3B. The reward worker grades the same live sandbox through Harbor's
shared verifier. See the [design](../../docs/design/harbor_agent_loop.md).

## Prepare the workers

Run the commands from the repository root in a Python 3.12 PSRL environment
with the [P3B SDK](../../psrl/sandbox/README.md) installed. Make the checkout
available on each eligible node so Ray workers can import `examples.harbor`.
Create the worker environment at the same location on each node. This keeps
Harbor's web dependencies out of the model runtime.

```bash
python -m venv --without-pip --system-site-packages outputs/harbor-worker
export HARBOR_WORKER_PYTHON="$PWD/outputs/harbor-worker/bin/python"
python -m pip --python "$HARBOR_WORKER_PYTHON" install -r examples/harbor/requirements.txt
"$HARBOR_WORKER_PYTHON" -c 'import p3b, ray, examples.harbor.agent, examples.harbor.verifier'
```

Use a prebuilt Linux image with root as the default user. Include Bash, tar,
tmux with `new-session -e` support and the task's test dependencies.
Verify that P3B can pull the image and that the service allows the task's
required network access. The adapter rejects Compose services, separate
verifier environments, accelerators, restricted network policies, user
switching and multi-step tasks.

To check the handoff before training, set `PSRL_P3B_ENDPOINT` and
`HARBOR_TEST_IMAGE` to a service and image that meet these requirements.
The test uses a local CPU Ray cluster. It writes a file and starts tmux,
then runs the shared verifier in a different worker.

```bash
"$HARBOR_WORKER_PYTHON" -m pytest -q tests/integrations/harbor/test_live_sandbox.py
```

## Evaluate Terminal-Bench 2.0

Use the [official tasks](https://github.com/harbor-framework/terminal-bench-2)
only for evaluation. Keep them in a dedicated task root outside the training
tree. To prepare all 89 validation rows without a model, GPUs or P3B, use
the worker interpreter from the setup above.

```bash
git clone --no-checkout https://github.com/harbor-framework/terminal-bench-2.git outputs/terminal-bench-2
git -C outputs/terminal-bench-2 checkout --detach 2fd12b88aafdd04a52c298e3940bcb189f9766d6
export HARBOR_TASK_ROOT="$PWD/outputs/terminal-bench-2"
bash examples/harbor/run_terminal_bench.sh --prepare-only
```

Set `HF_MODEL_PATH` to a local chat checkpoint and `PSRL_P3B_ENDPOINT` to the
P3B service reachable from the workers. Make the task root available at the
same path on every worker. P3B needs the images named in each `task.toml`.
Ensure the sandbox can install terminal tools and verifier dependencies.
Missing packages can cause a failing grade even on a correct solution.

```bash
bash examples/harbor/run_terminal_bench.sh --task kv-store-grpc --cfg job --resolve
bash examples/harbor/run_terminal_bench.sh --task kv-store-grpc --task log-summary-date-ranges
```

Place repeated `--task` options before Hydra overrides. Omit them to select
the full dataset. Each invocation writes `val.parquet` under `OUTPUT_DIR`
(default `outputs/harbor/terminal_bench`). Use a separate directory for
concurrent runs.

The recipe reserves two GPUs and runs one validation pass with no training
split or optimizer updates. Each task receives one attempt by default.
Check `val-core/terminal-bench@2.0/acc/mean@1` and compare task coverage in
the `validation` directory against the selected tasks before reporting a
score. Infrastructure failures can leave tasks ungraded.

## Prepare the data

Set `HARBOR_TASK_ROOT` to the shared directory containing the tasks.
The recipe uses `harbor.task_root` for both the agent and the verifier.
Set `TRAIN_TASK` and `VAL_TASK` to different task directories relative to
that root. Each directory must contain `task.toml`, `instruction.md` and
the verifier tests. Use only tasks licensed for training in the training split.

```bash
"$HARBOR_WORKER_PYTHON" -m examples.harbor.prepare_data \
    --task-root "$HARBOR_TASK_ROOT" --task "$TRAIN_TASK" \
    --output outputs/harbor/train.parquet
"$HARBOR_WORKER_PYTHON" -m examples.harbor.prepare_data \
    --task-root "$HARBOR_TASK_ROOT" --task "$VAL_TASK" \
    --output outputs/harbor/val.parquet
```

Repeat `--task` to select more tasks. Omitting it includes every task below
the root. Use `--reward-key` to select a numeric verifier metric other than
`reward`. A missing or non-finite score fails grading. A zero is a valid score.

## Run GRPO

Set `HF_MODEL_PATH` to a local chat checkpoint and `PSRL_P3B_ENDPOINT` to
a P3B control service reachable from every agent, reward manager and
reward worker. Use a shared network address for multi-node runs. Make
the checkout and task root available at the same paths on all eligible
nodes. The [recipe](config/harbor_grpo.yaml) uses one training
GPU and one rollout GPU on a single node, with NIXL for weight transfer.
When multiple Ray clusters are available, set `RAY_ADDRESS` to the address
of the cluster reserved for this job. Check the resolved configuration,
then run one update with the single training task prepared above.

```bash
bash examples/harbor/run_grpo.sh --cfg job --resolve
bash examples/harbor/run_grpo.sh data.train_batch_size=1 trainer.total_training_steps=1
```

The launcher prints its timestamped log path and defaults W&B to offline.
Set `TRAIN_FILE` and `VAL_FILE` to override the Parquet paths. Set
`OUTPUT_DIR` to change the log and checkpoint directory.

The recipe uses `HARBOR_WORKER_PYTHON` for all three worker pools. To run
a pool in a separate environment, override its interpreter in the recipe
or on the command line. Set it to `null` to inherit the Ray job environment.

| Worker pool | Interpreter setting |
|---|---|
| Agent | `gen_actor_rollout_ref.rollout.agent.worker_python` |
| Training reward | `reward.reward_loop_worker.worker_python` |
| Validation reward | `reward.validation_reward_loop_worker.worker_python` |

Set the turn token limit and timeouts in the [agent configuration](config/harbor_agent_config.yaml).
Select a different file with `gen_actor_rollout_ref.rollout.agent.agent_loop_config_path`.
Size P3B for both active agents and sandboxes waiting for grading.
Increase `runtime.sandbox_grace_s` when verifier queues
can outlast the reserved grace time. Keep
`psrl.agentic_rl.batch_agg_mode=request` and
`psrl.rollout_gateway.trajectory_id_strategy=auto` when training all forks.
