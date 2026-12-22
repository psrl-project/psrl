# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
#
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#
# limitations under the License.
"""Define PSRL rollout configuration extensions."""

from dataclasses import dataclass, field

from omegaconf import MISSING
from verl.base_config import BaseConfig
from verl.workers.config.rollout import (
    AgentLoopConfig as _VeRLAgentLoopConfig,
)
from verl.workers.config.rollout import (
    MultiTurnConfig as _VeRLMultiTurnConfig,
)
from verl.workers.config.rollout import (
    PrometheusConfig,
    SamplingConfig,
    ServerConfig,
    TraceConfig,
)
from verl.workers.config.rollout import (
    RolloutConfig as _VeRLRolloutConfig,
)

from psrl.sandbox.config import SandboxConfig


@dataclass
class PoolingConfig(BaseConfig):
    """Configuration for vLLM pooling models (e.g., reward/embedding models)."""

    normalize: bool = True
    use_activation: bool = False
    task: str = "classify"


@dataclass
class CustomAsyncServerConfig(BaseConfig):
    path: str | None = None
    name: str | None = None


@dataclass
class EnvironmentConfig(BaseConfig):
    name: str | None = MISSING
    step_timeout: float | None = None


@dataclass
class AgentDataConfig(BaseConfig):
    name: str | None = MISSING


@dataclass
class MultiTurnConfig(_VeRLMultiTurnConfig):
    _mutable_fields = {"max_turns"}

    enable: bool = False
    max_turns: int | None = None
    tool_config_path: str | None = None
    function_tool_path: str | None = None
    max_parallel_calls: int = 1
    max_tool_response_length: int = 256
    tool_response_truncate_side: str = "middle"
    use_inference_chat_template: bool = False
    tokenization_sanity_check_mode: str = "strict"
    format: str = "hermes"


@dataclass
class AgentLoopConfig(_VeRLAgentLoopConfig):
    """Configure PSRL agent loops."""

    route_strategy: str = "round_robin"
    trajectory_timeout: float | None = 7200.0
    trajectory_timeout_action: str = "discard"
    grading_timeout: float | None = None
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    data: AgentDataConfig = field(default_factory=AgentDataConfig)
    sandbox: SandboxConfig | None = None
    overlap_sandbox_startup: bool = False
    retry_limit: int = 1
    raise_on_error: bool = True
    gamma: float = 0.0
    reward_bonus_coeff: float = 0.0
    traj_reward_mode: str = "traj"
    default_agent_loop: str = "generate_only_agent"
    # Limit agent workers to these node IPs. An empty list permits every live node, including nodes with broken Docker.
    node_ips: list[str] = field(default_factory=list)
    # Zero loss masks for truncated trajectories while retaining their rewards in the GRPO baseline.
    #
    # Off by default because it discards real rollout tokens, which is the right call
    # only for a workload whose truncation rate is high enough to distort the gradient.
    overlong_filtering: bool = False


@dataclass
class RolloutConfig(_VeRLRolloutConfig):
    """Extend veRL rollout configuration with PSRL settings."""

    name: str = "vllm"
    disable_attn: bool = False
    runner: str = "generate"
    task: str = "generate"
    reward_kwargs: PoolingConfig = field(default_factory=PoolingConfig)
    pooling_config: PoolingConfig = field(default_factory=PoolingConfig)
    enable_weights_cpu_backup: bool = False

    # Release idle NCCL communicator memory while sleeping. No-op on NCCL < 2.29.7.
    enable_nccl_comm_suspend: bool = False
    multi_turn: MultiTurnConfig = field(default_factory=MultiTurnConfig)
    agent: AgentLoopConfig = field(default_factory=AgentLoopConfig)
    # The SMG router uses this template to render TITO session prompts.
    chat_template: str | None = None
    sampler_distribution: str = "disabled"
    sampler_max_tokens: int = 32
    sampler_strict_validation: bool = False
    sampler_compact_support: bool = True
    skip_rollout: bool = False
    skip_dump_dir: str = "/tmp/rollout_dump"
    use_psrl_scheduler: bool = True
    disable_kv_cache: bool = False
    task: str = "generate"
    runner: str = "generate"

    def __post_init__(self):
        """
        Validate the supported backend and upstream rollout settings.
        """
        if self.name != "vllm":
            raise ValueError(f"PSRL supports only the vLLM rollout backend, got name={self.name!r}.")
        super().__post_init__()


__all__ = [
    "SamplingConfig",
    "MultiTurnConfig",
    "CustomAsyncServerConfig",
    "AgentLoopConfig",
    "TraceConfig",
    "ServerConfig",
    "PrometheusConfig",
    "RolloutConfig",
    "PoolingConfig",
    "EnvironmentConfig",
    "AgentDataConfig",
    "SandboxConfig",
]
