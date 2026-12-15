import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from psrl.utils.common.http_utils import delete, get, post
from psrl.utils.rollout.vision_utils import normalize_messages
from psrl.utils.subagent_training import SubagentTrainingPolicy
from psrl.utils.tito.snapshot import SUPPORTED_FORMATS, normalize_session_snapshot
from psrl.utils.tito.training_data import build_training_data
from psrl.utils.tito.trajectory_selection import select_trainable_trajectories
from psrl.workers.agent_loop.agent_data import AgentData
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.loops.base_agent_loop import AgentLoopBase
from psrl.workers.agent_loop.loops.utils import TerminateReason
from psrl.workers.gen.smg_adapter import get_trajectory_id_strategy
from psrl.workers.gen.utils import TokenOutput

psrl_logger = logging.getLogger(__name__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

_TRAJECTORY_METADATA_KEYS = (
    "thread_source",
    "agent_id",
    "parent_trajectory_id",
    "trainable",
    "capture",
    "session_primary",
    "loss_weight",
    "trainable_turns",
    "background_subagent_count",
)


@dataclass
class SessionAgentResult:
    """Business result returned by an agent using a session-scoped API URL."""

    extra_fields: dict = field(default_factory=dict)
    terminate_reason: TerminateReason = TerminateReason.FINISHED


@dataclass(slots=True)
class _SessionTracking:
    """Per-session lifecycle flags tracked by `SessionAgentLoop`."""

    validate: bool = False
    main_closed: bool = False
    background_subagents: int = 0


class SessionAgentLoop(AgentLoopBase):
    """Provide SessionRouter/TITO support and a URL-only external-agent contract."""

    def __init__(
        self,
        context: AgentLoopContext,
    ):
        super().__init__(context=context)
        self.session_router_url = context.session_router_url.rstrip("/")
        self.trajectory_id_strategy = get_trajectory_id_strategy(context.config)
        self.max_turns = context.config.gen_actor_rollout_ref.rollout.multi_turn.max_turns
        self.tito_snapshot_format = str(
            self.config.psrl.rollout_gateway.get("tito_snapshot_format", "compact")
        ).lower()
        if self.tito_snapshot_format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"psrl.rollout_gateway.tito_snapshot_format must be one of {SUPPORTED_FORMATS}, "
                f"got {self.tito_snapshot_format!r}."
            )
        self.subagent_training = SubagentTrainingPolicy.from_mapping(
            self.config.psrl.agentic_rl.get("subagent_training", {})
        )
        self.session_snapshot: dict | None = None
        self._sessions: dict[str, _SessionTracking] = {}

    def get_generate_fields(self) -> list[str]:
        fields = super().get_generate_fields()
        fields.extend(["env_class", "data_class", "seed"])
        return fields

    def reported_background_subagents(self) -> int | None:
        """Optionally report live background subagents observed by a subclass."""
        return None

    def build_session_headers(self, request: dict) -> dict[str, str]:
        """Build immutable routing metadata for one session."""
        request_id = request["uid"]
        headers = {
            "x-request-id": str(request_id),
            "x-prompt-id": str(request.get("parent_id", request_id)),
            "x-version-tag": str(request.get("version_tag", 0)),
            "x-is-validate": str(request.get("validate", False)).lower(),
            "x-is-sticky": str(
                bool(self.config.psrl.rollout_coordination.routing_strategy.enable_trajectory_sticky)
            ).lower(),
        }
        rollout_instance_id = request.get("rollout_instance_id")
        if rollout_instance_id is not None:
            headers["x-base-worker-id"] = str(rollout_instance_id[0])
            headers["x-target-dp-rank"] = str(rollout_instance_id[1])
        return headers

    async def create_session(self, request: dict) -> str:
        """Create one TITO session and bind its routing metadata."""
        response = await post(
            f"{self.session_router_url}/sessions",
            payload={"subagent_training": self.session_policy_for_request(request).to_dict()},
            headers=self.build_session_headers(request),
        )
        session_id = response["session_id"]
        self._sessions[session_id] = _SessionTracking(validate=bool(request.get("validate", False)))
        psrl_logger.debug("Created TITO session %r.", session_id)
        return session_id

    async def delete_session(self, session_id: str) -> None:
        """Delete one TITO session after its requests have drained."""
        self._sessions.pop(session_id, None)
        response = await delete(f"{self.session_router_url}/sessions/{session_id}")
        psrl_logger.debug("Deleted TITO session %r with status %r.", session_id, response.status)

    async def get_session_data(self, session_id: str, *, format: str | None = None) -> dict:
        """Fetch one TITO session snapshot in the requested wire format."""
        return await get(
            f"{self.session_router_url}/sessions/{session_id}",
            params={"format": format or self.tito_snapshot_format},
        )

    @asynccontextmanager
    async def session_scope(self, request: dict) -> AsyncIterator[str]:
        """Create and reliably clean up one session for an external agent."""
        session_id = await self.create_session(request)
        try:
            yield session_id
        finally:
            await self.delete_session(session_id)

    def session_root_url(self, session_id: str, base_url: str | None = None) -> str:
        """Return the protocol-neutral root for one session."""
        root = (base_url or self.session_router_url).rstrip("/")
        return f"{root}/sessions/{session_id}"

    def session_api_url(self, session_id: str) -> str:
        """Return the OpenAI-compatible API base for one session."""
        return f"{self.session_root_url(session_id)}/v1"

    def attach_tito_tree_metadata(self, training_data: list[dict], outputs: list[TokenOutput]) -> None:
        """Attach SMG TITO tree/leaf metadata to each generated output."""
        payload = self.session_snapshot or {}
        tree = payload.get("tree") if isinstance(payload, dict) else None
        if not tree:
            return
        nodes = {str(n.get("id")): n for n in tree.get("nodes", []) or []}
        leaves = {str(leaf.get("trajectory_id")): leaf for leaf in tree.get("leaves", []) or []}
        for item, output in zip(training_data, outputs):
            leaf = leaves.get(str(item.get("trajectory_id")))
            if leaf:
                leaf = dict(leaf)
                node = nodes.get(str(leaf.get("node_id"))) or {}
                leaf.setdefault("finish_reason", node.get("finish_reason"))
                leaf.setdefault("truncated", bool(node.get("truncated")))
                leaf.setdefault("num_tokens", node.get("num_tokens"))
            output.extra_fields.setdefault("tito_leaf", leaf)
            output.extra_fields.setdefault("tito_tree", tree)

    @staticmethod
    def primary_trajectory_index(training_data: list[dict]) -> int | None:
        """Return the index of the session primary trajectory, if marked."""
        return next((i for i, item in enumerate(training_data) if item.get("session_primary")), None)

    async def run_session(
        self,
        request: dict,
        api_base_url: str,
    ) -> SessionAgentResult:
        """Run an external agent after replacing its normal API base URL."""
        raise NotImplementedError(f"{type(self).__name__} must implement run_session().")

    async def run(
        self,
        request: dict,
    ) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        """Run a URL-configured agent and collect its TITO trajectories."""
        async with self.session_scope(request) as session_id:
            async with self.generation_lease(bool(request.get("validate", False))):
                result = await self.run_session(request, self.session_api_url(session_id))
            training_data = await self.get_training_data(session_id)
            if not training_data or any(item["num_turns"] == 0 or not item["response_ids"] for item in training_data):
                return None, TerminateReason.ROLLOUT_ERROR

            outputs = [self.build_token_output(item, extra_fields=result.extra_fields) for item in training_data]
            self.attach_tito_tree_metadata(training_data, outputs)
            output: TokenOutput | list[TokenOutput] = outputs[0] if len(outputs) == 1 else outputs
            scored_output = await self.compute_reward_score(
                output,
                primary_index=self.primary_trajectory_index(training_data),
                **request,
            )
            if scored_output is None:
                return None, TerminateReason.ABORTED
            return scored_output, result.terminate_reason

    def get_session_sampling_params(self, request: dict) -> dict:
        """Build per-turn sampling parameters and the TITO training contract."""
        config = self.rollout_config
        if request.get("validate", False):
            config = self.config.train_actor_rollout_ref.rollout.val_kwargs
        params = {
            "temperature": float(config.temperature),
            "top_p": float(config.top_p),
            "top_k": int(config.top_k),
            "repetition_penalty": float(self.rollout_config.get("repetition_penalty", 1.0)),
            "ignore_eos": self.rollout_config.get("ignore_eos", False),
            "max_tokens": int(self.rollout_config.response_length),
            "stream": False,
        }
        if request.get("seed") is not None:
            params["seed"] = int(request["seed"])
        return params

    async def chat_completion(
        self,
        session_id: str,
        messages: list[dict],
        sampling_params: dict,
        *,
        tools: list[dict] | None = None,
        chat_template_kwargs: dict | None = None,
        multi_modal_data: dict | None = None,
        trajectory_id: int | str | None = None,
    ) -> dict:
        """Send one chat completion request through a session."""
        messages = await normalize_messages(
            messages,
            mm_data=multi_modal_data,
        )
        payload = {
            "model": self.model_config.path,
            "messages": messages,
            **sampling_params,
        }
        if tools:
            payload["tools"] = tools
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        headers = None
        if self.trajectory_id_strategy == "manual" and trajectory_id is not None:
            headers = {"x-smg-tito-trajectory-id": str(trajectory_id)}
        with self.timer.generation():
            return await post(
                f"{self.session_api_url(session_id)}/chat/completions",
                payload=payload,
                headers=headers,
            )

    def session_policy_for_request(self, request: dict) -> SubagentTrainingPolicy:
        """Resolve the subagent training policy for one request, applying any row override."""
        extra_info = request.get("extra_info") or {}
        override = extra_info.get("subagent_training") if isinstance(extra_info, dict) else None
        return self.subagent_training.overrides(override)

    async def mark_main_close(self, session_id: str) -> int:
        """Notify SessionRouter of main close and return the live background subagent count."""
        tracking = self._sessions.get(session_id)
        if tracking is None:
            return 0
        if tracking.main_closed:
            return tracking.background_subagents
        reported = self.reported_background_subagents()
        payload = {} if reported is None else {"background_subagents": int(reported)}
        response = await post(f"{self.session_router_url}/sessions/{session_id}/main-close", payload=payload)
        tracking.background_subagents = int((response or {}).get("background_live_count", 0))
        tracking.main_closed = True
        return tracking.background_subagents

    async def get_training_data(self, session_id: str, *, validate: bool | None = None) -> list[dict]:
        """Fetch, normalize, select, and convert trainable trajectories from a TITO snapshot."""
        background_count = await self.mark_main_close(session_id)
        session_data = normalize_session_snapshot(await self.get_session_data(session_id))
        self.session_snapshot = session_data
        raw_policy = session_data.get("subagent_training")
        policy = SubagentTrainingPolicy.from_mapping(raw_policy) if raw_policy else self.subagent_training
        tracking = self._sessions.get(session_id)
        is_validate = (tracking.validate if tracking is not None else False) if validate is None else validate
        selections = select_trainable_trajectories(session_data, policy, validate=is_validate)
        training_data: list[dict] = []
        for selection in selections:
            item = self.build_training_data_from_trajectory(
                selection.trajectory,
                session_data,
                trainable_trajectory_id=selection.trainable_trajectory_id,
                shared_prefix=policy.shared_prefix,
                require_full_capture=not is_validate,
            )
            item.update(
                {
                    "thread_source": selection.thread_source,
                    "agent_id": selection.agent_id,
                    "parent_trajectory_id": selection.parent_trajectory_id,
                    "trainable": True,
                    "capture": selection.capture,
                    "session_primary": selection.is_primary,
                    "loss_weight": selection.loss_weight,
                    "trainable_turns": item.get("trainable_turns", item["num_turns"]),
                    "background_subagent_count": background_count,
                }
            )
            training_data.append(item)
        return training_data

    async def get_primary_training_data(self, session_id: str) -> dict:
        """Collect the session primary trajectory."""
        training_data = await self.get_training_data(session_id)
        primary_index = self.primary_trajectory_index(training_data)
        if primary_index is not None:
            return training_data[primary_index]
        if len(training_data) == 1:
            return training_data[0]
        raise RuntimeError(
            f"TITO session {session_id!r} produced {len(training_data)} trajectories without a primary trajectory."
        )

    @staticmethod
    def _annotate_shared_records(trajectory: dict, session_data: dict) -> None:
        tree = session_data.get("tree")
        if not isinstance(tree, dict):
            return
        nodes = {node.get("id"): node for node in tree.get("nodes") or []}
        leaf = next(
            (lf for lf in (tree.get("leaves") or []) if lf.get("trajectory_id") == trajectory.get("trajectory_id")),
            None,
        )
        if leaf is None:
            return
        stored_nodes = [
            nodes[nid] for nid in (leaf.get("path_node_ids") or []) if nid in nodes and nodes[nid].get("stored")
        ]
        records = trajectory.get("records") or []
        if len(stored_nodes) == len(records):
            for record, node in zip(records, stored_nodes):
                record["shared"] = len(node.get("trajectory_ids") or []) > 1

    def build_training_data_from_trajectory(
        self,
        trajectory: dict,
        session_data: dict,
        *,
        trainable_trajectory_id: int | None = None,
        shared_prefix: str = "owner",
        require_full_capture: bool = True,
    ) -> dict:
        """Convert one trajectory from an already-fetched session snapshot."""
        records = trajectory.get("records", [])
        if shared_prefix == "context":
            self._annotate_shared_records(trajectory, session_data)
        if self.config.psrl.rollout_gateway.get("tito_debug", False):
            self._validate_records(records)
        training_data = build_training_data(
            trajectory.get("accumulated_token_ids", []),
            records,
            max_trim_tokens=session_data.get("max_trim_tokens", 0),
            strict_validation=self.sampler_capture.strict,
            trainable_trajectory_id=trainable_trajectory_id,
            shared_prefix=shared_prefix,
            require_full_capture=require_full_capture,
        )
        training_data["trajectory_id"] = trajectory["trajectory_id"]
        header_info = session_data.get("header_info", {})
        if header_info.get("base_worker_id") is not None and header_info.get("target_dp_rank") is not None:
            training_data["rollout_instance_id"] = (
                header_info["base_worker_id"],
                int(header_info["target_dp_rank"]),
            )
        training_data["finish_reason"] = records[-1].get("finish_reason") if records else None
        return training_data

    def build_token_output(self, training_data: dict, *, extra_fields: dict | None = None) -> TokenOutput:
        """Convert one TITO trajectory into the canonical rollout output.

        Clamps response tokens to the trainable context budget left after the prompt
        rather than `rollout.response_length` alone.
        """
        prompt_ids = training_data["prompt_ids"]
        response_budget = max(0, self.rollout_budget - len(prompt_ids))
        response_ids = training_data["response_ids"][:response_budget]
        response_mask = training_data["response_mask"][:response_budget]
        logprobs = training_data["logprobs"]
        response_log_probs = logprobs[:response_budget] if logprobs else None
        routed_experts = training_data["routed_experts"]
        if routed_experts is not None:
            routed_experts = routed_experts[: len(prompt_ids) + response_budget] if response_ids else None

        trajectory_fields = dict(extra_fields or {})
        trajectory_fields["trajectory_id"] = training_data["trajectory_id"]
        for key in _TRAJECTORY_METADATA_KEYS:
            if key in training_data:
                trajectory_fields[key] = training_data[key]
        distribution = training_data.get("sampler_distribution")
        return TokenOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_log_probs=response_log_probs,
            routed_experts=routed_experts,
            sampler_distribution=distribution.prefix(len(response_ids)) if distribution is not None else None,
            stop_reason=training_data.get("finish_reason"),
            num_turns=training_data["num_turns"],
            rollout_instance_id=training_data.get("rollout_instance_id"),
            extra_fields=trajectory_fields,
        )

    @staticmethod
    def attach_training_data(
        agent_data: AgentData,
        training_data: dict,
        *,
        update_turn_counts: bool = False,
    ) -> None:
        """Attach canonical TITO training data and optional turn counts."""
        trajectory = agent_data.session_data.trajectories[-1]
        trajectory.prompt_ids = training_data["prompt_ids"]
        trajectory.response_ids = training_data["response_ids"]
        trajectory.response_mask = training_data["response_mask"]
        trajectory.response_logprobs = training_data["logprobs"]
        distribution = training_data.get("sampler_distribution")
        trajectory.sampler_segments = [distribution] if distribution is not None else []
        trajectory.response_length = len(trajectory.response_ids)
        if update_turn_counts:
            trajectory.assistant_turns = training_data["num_turns"]
            trajectory.user_turns = max(0, training_data["num_turns"] - 1)
        if training_data["routed_experts"] is not None:
            trajectory.routed_experts = training_data["routed_experts"]

        agent_data.session_data.response_length = trajectory.response_length
        if update_turn_counts:
            agent_data.session_data.assistant_turns = trajectory.assistant_turns
            agent_data.session_data.user_turns = trajectory.user_turns
        agent_data.session_data.curr_rollout_instance_id = training_data.get("rollout_instance_id")

    @staticmethod
    def _validate_records(records: list[dict]) -> None:
        for turn, record in enumerate(records):
            for mismatch in record.get("mismatch_report", []):
                # Re-tokenization comparator is a debug diagnostic. Warn without aborting.
                psrl_logger.warning(f"TITO token mismatch at turn {turn}: {mismatch!r}.")
