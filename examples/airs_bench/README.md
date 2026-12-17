# AIRS-Bench RL recipe

Train Qwen3-4B with GRPO on 14 AIRS-Bench tasks and validate on 6 held-out tasks.
MLGym sends model requests to one TITO session. Setup, actions, validation and
grading run in one persistent sandbox per attempt. The default service is P3B.

## Prerequisites

Start from the PSRL repository root. The launcher uses one Ray node with eight
GPUs. The scripted check needs neither a model nor a GPU.

| Variable | Set it to |
|---|---|
| `PSRL_WORKSPACE` | Workspace containing `env/psrl.sh` |
| `PSRL_PATH` | This PSRL checkout |
| `AIRS_REPO` | AIRS-Bench checkout containing `airsbench/tasks` |
| `AIRS_DATA_ROOT` | Shared directory for prepared data, task configs and graders |
| `MLGYM_REPO` | MLGym checkout containing `mlgym`, `configs` and `tools` |
| `PSRL_P3B_ENDPOINT` | Control service address when using P3B |
| `HF_MODEL_PATH` | Qwen3-4B checkpoint for training |

Install the [selected sandbox adapter](../../psrl/sandbox/README.md) and MLGym
dependencies in the worker environment. Set the variables above before starting
Ray. Keep the shared directory at the same path on workers and sandbox nodes.
Allow read-only mounts from that directory in the sandbox service.

```bash
source "${PSRL_WORKSPACE}/env/psrl.sh"
export PSRL_PATH="$PWD"
export AIRS_DATA_ROOT="${AIRS_DATA_ROOT:-$PWD/examples/airs_bench/data}"
python -m pip install -e "${MLGYM_REPO}"
```

## Prepare the data

```bash
python -m examples.airs_bench.prepare.prepare_airs_data \
    --airs-repo "${AIRS_REPO}" \
    --data-root "${AIRS_DATA_ROOT}"
python -m examples.airs_bench.prepare.build_parquet \
    --airs-repo "${AIRS_REPO}" \
    --data-root "${AIRS_DATA_ROOT}" \
    --out-dir examples/airs_bench/data
```

Preparation writes per-task dataset configs under `airs_configs`. The parquet
rows contain the paths to prepared datasets. Repeat both commands if you move
the data root. The task split lives in [split.json](prepare/split.json).

## Check the sandbox

Make the image from [docker/Dockerfile](docker/Dockerfile) available on the
sandbox nodes. Set `SANDBOX_IMAGE` if its tag differs from
`psrl/airs-bench-agent:latest`. The image must provide the `mlgym_generic`
Conda environment and the task dependencies. MLGym needs a persistent Bash
shell to load its tools and keep variables across turns. For P3B, use the
shell configuration in the Dockerfile.

```bash
python -m examples.airs_bench.scripted_episode \
    --task-id TextualClassificationSickAccuracy
```

The check writes a sample submission and runs the same grader as training.
Look for `Scripted episode passed.` A low score is expected.
To compare services, [select the same adapter configuration](../../psrl/sandbox/README.md#select-a-service)
for this check and training.

## Train

```bash
bash examples/airs_bench/run_qwen3-4b.sh
```

| Setting | Default | Purpose |
|---|---|---|
| `N_RESP_PER_PROMPT` | `4` | Independent episodes per prompt |
| `MAX_TURNS` | `40` | Agent steps per episode |
| `TOTAL_EPOCHS` | `30` | Training epochs |
| `gen_actor_rollout_ref.rollout.agent.sandbox.options.resource_class` | `rollout` | P3B quota class |

By default MLGym reads the live shell state before the first model request.
To overlap that request with sandbox creation and shell initialization, run

```bash
bash examples/airs_bench/run_qwen3-4b.sh \
    gen_actor_rollout_ref.rollout.agent.overlap_sandbox_startup=true
```

Enable this only for tasks that start in the workspace root with no open file.
MLGym checks the actual state before executing the first action. A mismatch
fails the attempt. Admission failures can waste a model request. The scripted
check has no model turn and always waits for the sandbox.

Set CPU, memory in MiB and time limits in
[mlgym_agent_config.yaml](config/mlgym_agent_config.yaml).
Keep `history_processor: DefaultHistoryProcessor` in
[agent_config.yaml](agent_config.yaml). Rewriting earlier messages invalidates
the prefixes TITO uses for training data.

- **P3B refuses a mount.** Check the node's mount allowlist and visibility of
  both `airs_prepared` and `airs_configs/data`.
- **The grader cannot load labels.** Check the task's `test_with_labels`
  directory and the preparation logs before training.
- **Two attempts have different sandbox IDs.** Each retry starts with a fresh
  workspace. Keep files needed across turns inside the active episode.
