# Sandbox handles for agent loops

Create one sandbox per execution attempt. Terminate it after grading. Each
retry starts with a fresh workspace and shell.

## Select a service

Choose a YAML file from [the sandbox configuration group](../trainer/config/rollout/sandbox).
The [P3B configuration](../trainer/config/rollout/sandbox/p3b.yaml) is the default.
Set `P3B_REPO` to a [P3B checkout](https://github.com/psrl-project/p3b)
that provides `SandboxHandle.create` and `SandboxHandle.terminate`.
Install its SDK in the agent and reward environments. Set
`PSRL_P3B_ENDPOINT` to a control service address reachable by both.

```bash
python -m pip install -e "${P3B_REPO}/sdk"
python -c "from p3b import SandboxHandle; print(SandboxHandle.create, SandboxHandle.terminate)"
```

Use the same service configuration for a scripted check and training.
After [preparing AIRS-Bench](../../examples/airs_bench/README.md), run these
commands from the PSRL repository root. Set `service` to the selected YAML
filename without its extension.

```bash
service=p3b
python -m examples.airs_bench.scripted_episode \
    --task-id TextualClassificationSickAccuracy \
    --sandbox-config "psrl/trainer/config/rollout/sandbox/${service}.yaml"
bash examples/airs_bench/run_qwen3-4b.sh \
    "rollout/sandbox@gen_actor_rollout_ref.rollout.agent.sandbox=${service}"
```

Select the **whole configuration group** when changing services. Overriding
only `adapter` leaves the previous service options in place. Keep the
image, CPU and memory limits, mounts, timeouts and agent settings fixed when
comparing services.

## Write an agent loop

Bind the sandbox factory during agent initialization. Build a
[`SandboxSpec`](types.py) from the task requirements inside each attempt.
Use a unique `episode_id` for every attempt. [MLGym](../workers/agent_loop/loops/mlgym_agent_loop.py)
uses its TITO session ID, so trajectories within that session share the sandbox.

```python
from psrl.sandbox.config import build_sandbox_factory


class CommandAgent:
    def __init__(self, context):
        rollout = context.config.gen_actor_rollout_ref.rollout
        self.create_sandbox = build_sandbox_factory(rollout.agent.sandbox)

    async def run(self, spec, commands):
        handle = await self.create_sandbox(spec)
        try:
            return [await handle.exec(command, timeout_s=60) for command in commands]
        finally:
            await handle.terminate()
```

Use `handle.read_bytes()`, `handle.write_bytes()` and `handle.status()` inside
the same attempt. For a synchronous runner, use `async with SyncSandboxHandle(handle)`
inside it on the worker event loop. Pass the [synchronous view](sync.py) to
the runner thread. Exiting the synchronous view cancels pending I/O and rejects
late commands. Always await `terminate()` in the owning task during cleanup.

The agent loop decides when to start inference. [AIRS-Bench](../../examples/airs_bench/README.md#train)
supports `gen_actor_rollout_ref.rollout.agent.overlap_sandbox_startup=true`
when the initial state is known. Both handle types still require a live
sandbox for commands and file access.

## Transfer a sandbox for grading

Pass the handle to `compute_reward_score` as `reward_sandbox` when the
verifier needs the original workspace. Send it only to trusted workers.
Keep it out of trajectory dumps, training rows and logs.

The agent must terminate the sandbox if submission fails or the manager
rejects the request. After acceptance, leave termination to the reward
worker. The reward manager cleans up abandoned requests, including queued
work. See [AgentLoopBase.compute_reward_score](../workers/agent_loop/loops/base_agent_loop.py).

P3B transfers the service reference and connection settings. Each process
opens its own client on first use. All participants must be able to reach
the same control service and data plane. A Unix socket works only when
all workers can access the same socket.

## Add a service

1. Implement [`SandboxHandle`](handle.py). Define `create` as an asynchronous
   class method accepting service options as keyword arguments. Return a fresh
   instance wrapping the service handle. Make `terminate` idempotent. Reject
   unsupported requirements with `SandboxCapabilityError` before allocation.
2. Keep transport and lease management inside the implementation. For
   cross-worker grading, serialize only the state needed to use the same
   sandbox in another process. Finish release even on repeated cancellation.
   Translate operations and failures to
   [PSRL types](types.py). Return nonzero exit codes in `ExecResult` so the
   agent can inspect the output.
3. Raise `SandboxCommandTimeout` only after the command has stopped and the
   session can continue. Use `SandboxSessionLost` for an unusable sandbox.
   Preserve the sandbox ID, exit reason, exit code, finish time and runtime
   error when available. Use its subclass `SandboxOomError` only when the
   service confirms memory exhaustion. An exit code of 137 alone is ambiguous.
   Raise `SandboxTransportError` when the service cannot confirm the outcome.
4. Copy [p3b.yaml](../trainer/config/rollout/sandbox/p3b.yaml) under a new name.
   Set `adapter` to the importable class path and replace `options` with that
   service's arguments. Install the adapter and its dependencies in the agent
   environment.

See the [P3B backend](backends/p3b.py) for a complete implementation.
