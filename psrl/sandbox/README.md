# `psrl/sandbox`

Thin Python client layer that binds PSRL agent loops and environments to the standalone `p3b` (`sandboxd`) gRPC sandbox service.

## Architecture

- **`psrl/sandbox/core.py`**: Portable contracts (`SandboxSpec`, `SandboxSession`, `SandboxBackend`, `ExecResult`, typed exceptions, `parse_memory_mb`).
- **`psrl/sandbox/manager.py` & `sync.py`**: `SandboxManager` / `SandboxLease` and synchronous `SyncSandboxManager` facade for thread-based environments.
- **`psrl/sandbox/backends/p3b.py`**: `P3bBackend` adapter speaking gRPC through `p3b/sdk/sandboxd`.

All placement, quota admission, cgroup isolation, warm pools, and runtime backends (`docker`, `opensandbox`, `agentenv`) live in `p3b/`. See `p3b/README.md` for deployment instructions.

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

`PSRL_AgentLoopWorker` instantiates `SandboxManager` lazily on first access, so non-sandbox RL jobs do not require `p3b/sdk` to be installed or running.
