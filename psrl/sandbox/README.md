# `psrl/sandbox`

Thin Python client layer binding PSRL agent loops and environments to the standalone [`p3b`](https://github.com/psrl-project/p3b) (`sandboxd`) gRPC sandbox service.

## Installation

Non-sandbox RL jobs do not need the SDK installed. For sandbox-backed agent loops, install the Python SDK from [`psrl-project/p3b`](https://github.com/psrl-project/p3b):

```bash
pip install "sandboxd @ git+https://github.com/psrl-project/p3b.git#subdirectory=sdk"
```

## Architecture

- **`psrl/sandbox/core.py`**: Portable contracts (`SandboxSpec`, `SandboxSession`, `SandboxBackend`, `ExecResult`, typed exceptions, `parse_memory_mb`).
- **`psrl/sandbox/manager.py` & `sync.py`**: Thin `SandboxManager` / `SandboxLease` and synchronous `SyncSandboxManager` facade for thread-based environments.
- **`psrl/sandbox/backends/p3b.py`**: `P3bBackend` adapter speaking gRPC through `sandboxd`.

All placement, quota admission, cgroup isolation, warm pools, and runtime backends (`docker`, `opensandbox`, `agentenv`) live in [`psrl-project/p3b`](https://github.com/psrl-project/p3b).

## Configuration

```yaml
gen_actor_rollout_ref:
  rollout:
    agent:
      sandbox:
        _target_: psrl.sandbox.config.SandboxManagerConfig
        _recursive_: false
        default_backend: p3b
        backends:
          p3b:
            _target_: psrl.sandbox.backends.P3bBackend
            endpoint: ${oc.env:PSRL_P3B_ENDPOINT,p3b-control:9000}
            resource_class: rollout
```

`PSRL_AgentLoopWorker` instantiates `SandboxManager` lazily on first access, so non-sandbox jobs pay zero overhead and do not require `sandboxd` to be installed or running.
