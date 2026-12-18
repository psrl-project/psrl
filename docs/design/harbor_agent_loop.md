# Harbor AgentLoop

Each `harbor_agent` attempt uses one P3B sandbox and one [TITO session](router_tito.md).
PSRL schedules requests and retries. The reward manager runs the verifier
once per attempt and shares the score across the retained trajectories.

The agent and reward workers load the [task](../../examples/harbor/task.py)
and [P3B environment](../../examples/harbor/environment.py) adapters on demand.
The agent worker runs [Terminus 2](../../examples/harbor/agent.py) and the
reward worker runs the [shared verifier](../../examples/harbor/verifier.py).
The training driver can register both loops without the Harbor SDK.

```{mermaid}
sequenceDiagram
    participant A as HarborAgentLoop
    participant P as Sandbox service
    participant S as SessionRouter and TITO
    participant R as RewardLoopManager
    participant V as RewardLoopWorker
    A->>P: Create a sandbox for this attempt
    P-->>A: SandboxHandle
    A->>S: Open session with PSRL routing metadata
    loop Terminus 2 turns
        A->>S: Request a chat completion
        S-->>A: Return response and record tokens
        A->>P: Run terminal commands
    end
    A->>S: Fetch captured trajectories and close session
    A->>R: Submit one request with the handle
    R->>P: Check sandbox status
    R-->>A: Acknowledge the request
    A-->>A: Return trajectories to AgentLoopWorker
    R->>V: Dispatch the task and handle
    V->>P: Run the Harbor verifier in the same sandbox
    V->>P: Terminate the sandbox
    V-->>R: Return verifier metrics or an error
```

## Inference and training data

The dataset carries a relative `extra_info.task_path`, a `reward_key` and a
chat-form copy of the instruction for data loading. Both workers resolve the
path under the configured task root. Keep the tree read-only and identical
across workers. Harbor reads the actual instruction from the task.

The loop creates Terminus 2 through `AgentFactory`. All policy calls use
the session's OpenAI chat URL and PSRL sampling parameters. Automatic
summarization and terminal recording are disabled. The generation lease
covers the agent run. Verification consumes no inference lease.

TITO supplies the token IDs, observation masks, rollout log probabilities
and optional expert routes. `trajectory_id_strategy=auto` lets TITO identify
forks when the agent replays its history. The thinking template controls
which trajectories survive. Request-level aggregation keeps siblings in
the same optimizer step. Only the reward RPC carries the live handle.

## Sandbox handoff

The agent creates a [`SandboxHandle`](../../psrl/sandbox/handle.py) through
the configured implementation. It sends this handle directly to the reward
manager for grading. The manager checks that the sandbox is running before
queueing it. The verifier uses the original filesystem, tmux session and
running processes. Each phase keeps a private directory for Harbor logs.

The handle implementation manages serialization, connections and leases.
For [P3B](../../psrl/sandbox/backends/p3b.py), all three processes need
access to the same service. Only trusted workers may receive the handle.

Temporary capacity exhaustion retries the same attempt within the task's
build timeout. A permanent refusal fails immediately. The sandbox lifetime
covers setup, agent and verifier budgets plus `sandbox_grace_s`. Allow
enough grace for the longest expected wait for a reward worker.

| Event | Action |
|---|---|
| Setup fails, capture is empty or submission fails | The agent terminates the sandbox. A retry uses a fresh episode ID. |
| The agent reaches a turn, time or context limit | Submit any valid captured trajectories for grading. |
| The manager accepts the request | The agent leaves the sandbox running. Synchronous submissions wait for the result. |
| Scoring finishes or fails | The reward worker terminates the sandbox before publishing its result. |
| The verifier returns a finite metric | Use the configured metric, including an explicit zero. Keep additional metrics for reporting. |
| The verifier times out or the score is missing | Propagate the reward error to the training path. |
| Dispatch fails or a request is aborted, replaced or left at shutdown | The manager cleans up that attempt. A late result cannot release a replacement. |

The training path uses the component APIs directly. Invoking a Harbor job
or full trial would also run its scheduler and verifier inside the rollout
worker. See the [training recipe](../../examples/harbor/README.md) for task
requirements and configuration.
