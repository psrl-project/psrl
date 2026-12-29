from dataclasses import fields as dataclass_fields

from omegaconf import DictConfig, OmegaConf, open_dict
from verl.utils.config import omega_conf_to_dataclass

from psrl.trainer.ppo.batch_schedule import (
    REQUEST_AGG_MODE,
    SUPPORTED_BATCH_AGG_MODES,
    TRAJECTORY_AGG_MODE,
)
from psrl.utils.agent.thinking import (
    MULTI_TRAJ,
    requires_accumulating_template,
    template_prefills_assistant_think,
    validate_thinking_template,
    wants_thinking_disabled,
)
from psrl.utils.common.chat_template import resolve_chat_template_value
from psrl.utils.config.deployment_mode import resolve_deployment_mode, validate_trainer_sleep_optimizer_offload
from psrl.utils.ps_mode import has_ps_data_plane, uses_nixl
from psrl.utils.quantization import resolve_quantization_plan
from psrl.utils.sampler_distribution import SamplerCapture


def resolve_train_model_dtype(config: DictConfig) -> str:
    """Return the dtype the trainer actually stores parameters in."""
    strategy = config.train_actor_rollout_ref.actor.strategy
    if strategy == "megatron":
        return "bf16"
    engine = config.train_actor_rollout_ref.actor.get("engine", {}) or {}
    return str(engine.get("model_dtype", "fp32"))


def validate_direct_supply_constraints(config: DictConfig) -> None:
    """Reject deployments that sleep the train ranks `nixl_direct` rollouts read."""
    if has_ps_data_plane(config.psrl.ps_mode):
        return
    assert not config.psrl.get("lmcache", {}).get("enable_p2p", False), (
        "psrl.lmcache.enable_p2p requires a parameter server and cannot be used with ps_mode=nixl_direct."
    )
    assert not config.psrl.colocate_validate_and_train, (
        "psrl.ps_mode=nixl_direct requires psrl.colocate_validate_and_train=False. "
        "Colocated validation sleeps the train ranks that rollouts read."
    )


def _reject_qat_for_direct_supply(config: DictConfig) -> None:
    """Reject mixing veRL's trainer-side QAT rollout.quantization with direct-supply wire quantization."""
    for name in ("gen_actor_rollout_ref", "train_actor_rollout_ref"):
        section = config.get(name)
        rollout = section.get("rollout") if section is not None else None
        if rollout is None:
            continue
        quantization = rollout.get("quantization") or {}
        if quantization.get("linear") or quantization.get("moe") or quantization.get("config_file"):
            raise ValueError(
                f"{name}.rollout.quantization is the trainer-side QAT path. Direct supply "
                "publishes its own blocks, so set psrl.nixl.weight_quantization.scheme=fp8 "
                "for an FP8 rollout instead."
            )


def resolve_direct_supply_config(config: DictConfig) -> None:
    """Record publish dtypes, resolve transport quantization, and resolve the write gate for `nixl_direct`."""
    nixl = config.psrl.nixl
    if config.psrl.ps_mode != "nixl_direct":
        if uses_nixl(config.psrl.ps_mode):
            quantization = resolve_quantization_plan(nixl.get("weight_quantization"))
            assert not quantization.is_quantized, (
                "psrl.nixl.weight_quantization is a direct-supply format. The PS data plane "
                "stores one wire format that every rollout role loads, so it currently supports "
                "scheme=none only."
            )
            if bool(nixl.get("reader_quantization", False)):
                raise ValueError(
                    "psrl.nixl.reader_quantization=true requires direct supply "
                    f"(ps_mode=nixl_direct); got ps_mode={config.psrl.ps_mode!r}."
                )
        return
    _reject_qat_for_direct_supply(config)
    quantization = resolve_quantization_plan(nixl.get("weight_quantization"))
    reader_quantization = bool(nixl.get("reader_quantization", False))
    if reader_quantization:
        if quantization.scheme != "fp8":
            raise ValueError("psrl.nixl.reader_quantization=true requires psrl.nixl.weight_quantization.scheme=fp8.")
        if str(config.train_actor_rollout_ref.actor.strategy) != "megatron":
            raise ValueError(
                "psrl.nixl.reader_quantization=true is implemented for Megatron only; "
                f"got actor.strategy={config.train_actor_rollout_ref.actor.strategy!r}."
            )
    with open_dict(nixl):
        nixl.publish_train_dtype = resolve_train_model_dtype(config)
        nixl.publish_rollout_dtype = str(config.gen_actor_rollout_ref.rollout.dtype)
        nixl.publish_quantization = quantization.to_config()
        nixl.reader_quantization = reader_quantization
        decided = nixl.get("await_write_gate", "auto")
        if not isinstance(decided, bool):
            aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
            train_dtype = aliases.get(nixl.publish_train_dtype, nixl.publish_train_dtype)
            rollout_dtype = aliases.get(nixl.publish_rollout_dtype, nixl.publish_rollout_dtype)
            matched = train_dtype == rollout_dtype
            # Reader-side quantization reads the trainer's live BF16 bytes, so it needs the
            # same write gate as matched precision. Publisher-side FP8 reads a separate copy.
            nixl.await_write_gate = bool(
                (matched and not quantization.is_quantized) or (reader_quantization and quantization.is_quantized)
            )


def resolve_fine_grain_chunk_size(config, dp_size: int) -> tuple[str, int]:
    """
    Resolve the effective granularity and chunk size (in prompt-groups) for `fine_grain_overlap`.

    A "prompt-group" is one prompt with all its `rollout_n` trajectories.
    `chunk_groups` = number of prompt-groups per chunk.

    Clamping rules:
    - `micro_batch * multiplier > mini_batch` => clamp to `mini_batch`.
    - `mini_batch * multiplier > full_batch` => clamp to `none` (full batch).

    Args:
        config: OmegaConf DictConfig with `psrl`, `data`, `gen_actor_rollout_ref`,
            and `train_actor_rollout_ref` keys.
        dp_size (int): Data-parallel size for the training actor.

    Returns:
        tuple[str, int]: Effective granularity string and `chunk_groups` count.

    Raises:
        ValueError: If `multiplier < 1`, granularity is unknown, required fields are
            missing, or the resolved chunk is not divisible by `rollout_n` or `dp_size`.
    """
    fgo = config.psrl.get("fine_grain_overlap", None)
    if fgo is None:
        granularity = "none"
    else:
        granularity = str(fgo.get("granularity", "none"))
    multiplier = int(fgo.get("multiplier", 1)) if fgo is not None else 1

    if multiplier < 1:
        raise ValueError(f"psrl.fine_grain_overlap.multiplier must be >= 1, got {multiplier}")

    rollout_n = config.gen_actor_rollout_ref.rollout.n
    full_batch_samples = config.data.train_batch_size * rollout_n
    full_batch_groups = config.data.train_batch_size  # train_batch_size is already in prompts

    if granularity == "none":
        return "none", full_batch_groups

    mini_samples = config.train_actor_rollout_ref.actor.ppo_mini_batch_size * rollout_n

    if granularity == "micro_batch":
        if config.train_actor_rollout_ref.actor.get("use_dynamic_bsz", False):
            raise ValueError(
                "psrl.fine_grain_overlap.granularity=micro_batch is not compatible with "
                "use_dynamic_bsz=True (micro_batch granularity requires a static "
                "ppo_micro_batch_size_per_gpu)."
            )
        micro_per_gpu = config.train_actor_rollout_ref.actor.get("ppo_micro_batch_size_per_gpu")
        if micro_per_gpu is None:
            raise ValueError(
                "psrl.fine_grain_overlap.granularity=micro_batch requires "
                "train_actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu to be set"
            )
        base_samples = micro_per_gpu * dp_size
        chunk_samples = base_samples * multiplier
        if chunk_samples > mini_samples:
            granularity = "mini_batch"
            chunk_samples = mini_samples
    elif granularity == "mini_batch":
        chunk_samples = mini_samples * multiplier
    else:
        raise ValueError(
            f"psrl.fine_grain_overlap.granularity must be one of "
            f"'none', 'mini_batch', 'micro_batch'; got '{granularity}'"
        )

    if chunk_samples > full_batch_samples:
        granularity = "none"
        chunk_samples = full_batch_samples

    if chunk_samples % rollout_n != 0:
        raise ValueError(
            f"Resolved chunk_samples ({chunk_samples}) is not divisible by rollout_n ({rollout_n}). "
            "Chunks must be prompt-group-aligned. Adjust ppo_mini_batch_size or multiplier."
        )

    chunk_groups = chunk_samples // rollout_n

    if chunk_groups % dp_size != 0:
        raise ValueError(
            f"chunk_groups ({chunk_groups}) must be divisible by dp_size ({dp_size}) "
            "for balance packing. Adjust ppo_mini_batch_size, multiplier, or dp_size."
        )

    return granularity, chunk_groups


def validate_fine_grain_elastic(config) -> None:
    """
    Reject chunked training overlap with executor owned trainer storage.

    Args:
        config: OmegaConf tree with `psrl.fine_grain_overlap` and
            `psrl.deployment.elastic`.
    """
    fgo = config.psrl.get("fine_grain_overlap", None)
    if fgo is None or str(fgo.get("granularity", "none")) == "none":
        return
    deployment = config.psrl.get("deployment", None)
    elastic = None if deployment is None else deployment.get("elastic", None)
    if elastic is None or (not bool(elastic.get("enable", False)) and deployment.get("mode") != "trainer_pool_only"):
        return
    raise ValueError(
        "psrl.fine_grain_overlap.granularity cannot be combined with "
        "psrl.deployment.elastic.enable=True. "
        f"Got granularity={str(fgo.get('granularity', 'none'))!r}."
    )


def validate_nixl_actor_offload(config: DictConfig) -> None:
    """
    Keep FSDP actor storage stable while NIXL holds registered parameter views.
    """
    if not uses_nixl(config.psrl.ps_mode):
        return
    actor = config.train_actor_rollout_ref.actor
    if actor.strategy not in ("fsdp", "fsdp2"):
        return
    for option in ("param_offload", "offload_policy"):
        if actor.fsdp_config.get(option, False):
            raise ValueError(
                f"NIXL requires train_actor_rollout_ref.actor.fsdp_config.{option}=False. "
                "FSDP parameter offloading invalidates registered GPU parameter views. "
                "PSRL manages actor storage through its NIXL sleep and wake lifecycle."
            )


# TODO(zyf): After refactoring, elastic rl's configuration check should be considered.
def validate_reward_loops(config: DictConfig) -> None:
    """
    Require explicit model identity and checkpoint paths for active model reward loops.
    """
    reward_config = config.get("reward")
    if reward_config is None or not reward_config.get("active_loops", []):
        return
    from psrl.workers.config.reward_model import resolve_active_loops

    for name, loop in zip(reward_config.active_loops, resolve_active_loops(reward_config), strict=True):
        if loop.get("reward_loop_type") not in ("gen", "opd"):
            continue
        model = loop.get("model") or {}
        for field, value in (
            ("reward_model_name", loop.get("reward_model_name")),
            ("model.path", model.get("path")),
        ):
            if not isinstance(value, str) or not value.strip() or value == "???":
                raise ValueError(f"Active reward loop {name!r} requires a nonempty {field}.")


def validate_opd_config(config: DictConfig) -> None:
    """Check teacher service registration and explicit dataset routing before GPU allocation."""
    if not config.get("distillation", {}).get("enabled", False):
        return
    from psrl.utils.dataset.utils import normalize_reward_model_dicts
    from psrl.workers.config.reward_model import resolve_active_loops
    from psrl.workers.reward.reward_protocol import resolve_reward_function_name

    teachers = [item for item in resolve_active_loops(config.reward) if item.reward_loop_type == "opd"]
    if not teachers:
        raise ValueError("Distillation requires at least one active OPD reward loop.")
    names = [teacher.get("reward_model_name") for teacher in teachers]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("OPD teachers require unique, nonempty reward_model_name values.")
    signatures = []
    for teacher in teachers:
        if teacher.reward_loop.name != "opd" or teacher.rollout.name != "vllm":
            raise ValueError("OPD requires an OPD reward loop and a vLLM reward service.")
        for function in teacher.reward_fn:
            signatures.append((teacher.reward_model_name, function.name))
    if len(set(signatures)) != len(signatures):
        raise ValueError("Active OPD teacher specifications must be unique.")
    if config.gen_actor_rollout_ref.rollout.agent.get("traj_reward_mode", "traj") != "traj":
        raise ValueError("OPD requires traj_reward_mode=traj to score every final training trajectory.")
    for dataset in config.data.get("train_datas", []):
        if "reward_model_dicts" not in dataset:
            continue
        routes = [
            spec
            for spec in normalize_reward_model_dicts(dataset.reward_model_dicts)
            if spec.get("reward_loop_type") == "opd"
        ]
        if len(routes) != 1:
            raise ValueError("Each OPD training dataset must select exactly one teacher.")
        route = routes[0]
        if (
            route.get("reward_model_name"),
            resolve_reward_function_name(route.get("reward_fn", "default")),
        ) not in signatures:
            raise ValueError("Dataset OPD teacher does not exactly match an active reward loop.")


def mirror_bypass_config_to_actor(config: DictConfig) -> None:
    """Mirror `algorithm.rollout_correction` into actor static `policy_loss` before worker init."""
    rollout_correction = config.algorithm.get("rollout_correction", None) or {}
    if not rollout_correction.get("bypass_mode", False):
        return
    actor_policy_loss = config.train_actor_rollout_ref.actor.policy_loss
    configured_loss_mode = actor_policy_loss.get("loss_mode", "vanilla")
    if configured_loss_mode not in ("vanilla", "bypass_mode"):
        raise ValueError(
            "algorithm.rollout_correction.bypass_mode=True requires "
            "train_actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode, "
            f"got {configured_loss_mode!r}."
        )
    with open_dict(actor_policy_loss):
        actor_policy_loss["rollout_correction"] = OmegaConf.create(OmegaConf.to_container(rollout_correction))
        actor_policy_loss["loss_mode"] = "bypass_mode"


def validate_score_centering_config(config: DictConfig) -> None:
    """Resolve `sampler_distribution=auto`, mirror bypass config, and validate score centering."""
    rollout_config = config.gen_actor_rollout_ref.rollout
    capture = SamplerCapture.from_rollout_config(rollout_config)
    if capture.enabled:
        rollout_config.sampler_distribution = capture.mode
        capture.validate_sampling(rollout_config)
        if rollout_config.logprobs_mode != "processed_logprobs":
            raise ValueError("Sampler capture requires rollout.logprobs_mode=processed_logprobs.")
        if OmegaConf.select(rollout_config, "mtp.enable", default=False) or OmegaConf.select(
            rollout_config, "engine_kwargs.vllm.speculative_config", default=None
        ):
            raise ValueError("Sampler capture requires a non-speculative rollout sampler.")

    mirror_bypass_config_to_actor(config)
    rollout_correction = config.algorithm.get("rollout_correction", None) or {}
    if rollout_correction.get("score_centering", False):
        from verl.trainer.config.algorithm import RolloutCorrectionConfig

        known_fields = {f.name for f in dataclass_fields(RolloutCorrectionConfig)}
        RolloutCorrectionConfig(**{k: v for k, v in rollout_correction.items() if k in known_fields})
        if not capture.enabled:
            raise ValueError(
                "algorithm.rollout_correction.score_centering requires "
                "gen_actor_rollout_ref.rollout.sampler_distribution=topk, support, or auto."
            )
        if (config.get("distillation") or {}).get("enabled", False):
            raise ValueError("score centering cannot be combined with distillation.")


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """Validate an OmegaConf DictConfig.

    Args:
        config (DictConfig): The OmegaConf DictConfig to validate.
        use_reference_policy (bool): is ref policy needed
        use_critic (bool): is critic needed
    """

    resolve_deployment_mode(config)
    resolve_direct_supply_config(config)
    validate_nixl_actor_offload(config)
    validate_reward_loops(config)
    validate_opd_config(config)
    validate_score_centering_config(config)

    train_n_gpus = config.psrl.deployment.train_ngpus_per_node * config.psrl.deployment.train_nnodes
    if not config.train_actor_rollout_ref.actor.use_dynamic_bsz:
        if config.train_actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.train_actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.train_actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                train_n_gpus
                % (model_parallel_size * config.train_actor_rollout_ref.actor.megatron.context_parallel_size)
                == 0
            ), (
                f"n_gpus ({train_n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.train_actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = train_n_gpus // (
                model_parallel_size * config.train_actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.train_actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = train_n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.train_actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

    def check_micro_batch_size_per_gpu(mbs_per_gpu, name: str):
        """Validate that the per-GPU log-prob micro batch size is configured.

        Args:
            mbs_per_gpu: Micro batch size per GPU parameter value.
            name (str): Configuration section name for error messages.

        Raises:
            ValueError: If the per-GPU parameter is not set.
        """
        if mbs_per_gpu is None:
            raise ValueError(f"[{name}] Please set '{name}.log_prob_micro_batch_size_per_gpu'.")

    actor_config = omega_conf_to_dataclass(config.train_actor_rollout_ref.actor)
    actor_config.validate(train_n_gpus, config.data.train_batch_size, config.train_actor_rollout_ref.model)

    if not config.train_actor_rollout_ref.actor.use_dynamic_bsz:
        if use_reference_policy:
            check_micro_batch_size_per_gpu(
                config.train_actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "train_actor_rollout_ref.ref",
            )

        check_micro_batch_size_per_gpu(
            config.train_actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "train_actor_rollout_ref.rollout",
        )

    if config.algorithm.use_kl_in_reward and config.train_actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    # critic
    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(train_n_gpus, config.data.train_batch_size)

    # check eval config
    if config.train_actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.train_actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # check LoRA rank in vLLM
    lora_config = config.train_actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.train_actor_rollout_ref.model.get("lora_rank", 0)
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.train_actor_rollout_ref.rollout.name == "vllm":
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        get_vllm_max_lora_rank(lora_rank)

    # --- PSRL Validation ---

    thinking_template = config.psrl.agentic_rl.get("thinking_template", MULTI_TRAJ)
    validate_thinking_template(thinking_template)
    chat_template = config.gen_actor_rollout_ref.rollout.get("chat_template", None)
    if requires_accumulating_template(thinking_template) and not chat_template:
        raise ValueError(
            "psrl.agentic_rl.thinking_template='multi_thinking' requires "
            "gen_actor_rollout_ref.rollout.chat_template to point at an accumulating "
            "template that replays prior-turn <think> blocks (for example "
            "examples/sciaccel_rl/config/qwen35_acc_thinking.jinja2 for Qwen3.5). "
            "The stock Qwen3/Qwen3.5 templates strip them and would fork the session "
            "into one trajectory per turn."
        )
    if wants_thinking_disabled(thinking_template) and chat_template:
        # Reject only templates that actually prefill an unclosed `<think>` on history.
        template_source = resolve_chat_template_value(chat_template)
        if template_source and template_prefills_assistant_think(template_source):
            raise ValueError(
                f"psrl.agentic_rl.thinking_template={thinking_template!r} turns thinking off, but "
                f"gen_actor_rollout_ref.rollout.chat_template={chat_template!r} opens a <think> on "
                "historical assistant turns and relies on the generated text to close it. With "
                "thinking off there is no closing tag, so every historical turn renders an "
                "unterminated <think>. Use a template whose assistant branch emits a bare content "
                "(examples/sciaccel_rl/config/qwen3_acc_thinking.jinja2), or unset the override to "
                "use the model's own template, which emits a balanced empty <think> block."
            )

    batch_agg_mode = config.psrl.agentic_rl.get("batch_agg_mode", TRAJECTORY_AGG_MODE)
    from psrl.utils.subagent_training import SubagentTrainingPolicy

    subagent_policy = SubagentTrainingPolicy.from_mapping(config.psrl.agentic_rl.get("subagent_training", {}))
    if {subagent_policy.mode, subagent_policy.val_mode} & {"all", "selected"}:
        assert batch_agg_mode == REQUEST_AGG_MODE, (
            "psrl.agentic_rl.subagent_training mode/val_mode 'all' or 'selected' requires "
            "psrl.agentic_rl.batch_agg_mode='request'."
        )
    assert batch_agg_mode in SUPPORTED_BATCH_AGG_MODES, (
        f"psrl.agentic_rl.batch_agg_mode must be one of {sorted(SUPPORTED_BATCH_AGG_MODES)}, got {batch_agg_mode!r}."
    )
    if batch_agg_mode == REQUEST_AGG_MODE and not config.psrl.rollout_coordination.redundant_rollout.enable:
        rollout_n = config.gen_actor_rollout_ref.rollout.n
        requests_per_buffer = config.psrl.staleness_buffer_entries * rollout_n
        actor_entries_per_update = config.train_actor_rollout_ref.actor.ppo_mini_batch_size * rollout_n
        assert requests_per_buffer % actor_entries_per_update == 0, (
            "With psrl.agentic_rl.batch_agg_mode='request', "
            f"requests_per_buffer={requests_per_buffer} must be divisible by "
            f"actor_entries_per_update={actor_entries_per_update}. "
            "Adjust psrl.staleness_buffer_entries or "
            "train_actor_rollout_ref.actor.ppo_mini_batch_size."
        )
        if use_critic:
            critic_entries_per_update = config.critic.ppo_mini_batch_size * rollout_n
            assert requests_per_buffer % critic_entries_per_update == 0, (
                "With psrl.agentic_rl.batch_agg_mode='request', "
                f"requests_per_buffer={requests_per_buffer} must be divisible by "
                f"critic_entries_per_update={critic_entries_per_update}. "
                "Adjust psrl.staleness_buffer_entries or critic.ppo_mini_batch_size."
            )

    # Check NIXL compatibility
    if uses_nixl(config.psrl.ps_mode):
        assert config.psrl.nixl.server_ip == config.psrl.ps_manager_ip, (
            "PSManager IP and NIXL server IP must be the same."
        )
        assert config.train_actor_rollout_ref.actor.strategy != "fsdp", (
            "FSDP1 is not supported for NIXL because it uses flat_param."
        )
        validate_direct_supply_constraints(config)
        print(f"NOTICE: NIXL is enabled. Actor strategy used is {config.train_actor_rollout_ref.actor.strategy}.")

    # Check validate mode
    if not config.psrl.colocate_validate_and_train:
        assert config.psrl.fuse_rollout_with_validate, (
            "fuse_rollout_with_validate must be enabled when not colocate_validate_and_train"
        )

    # Check routing strategy
    routing_method = config.psrl.rollout_coordination.routing_strategy.method
    allowed_routing_methods = {
        "random",
        "round_robin",
        "request_num_balance",
        "throughput_optimal",
        "throughput_optimal_with_budget",
        "throughput_balance",
        "cache_aware",
        "cache_aware_v1",
    }
    assert routing_method in allowed_routing_methods, (
        f"psrl.rollout_coordination.routing_strategy.method must be one of {sorted(allowed_routing_methods)}, "
        f"got '{routing_method}'. Use 'cache_aware' instead of deprecated 'kv_cache_aware'."
    )

    if routing_method in ("request_num_balance", "throughput_balance"):
        assert config.psrl.status_collection.enable, (
            "status collection must be enabled when using request num balance or throughput balance routing strategy"
        )

    # Check TMS configuration
    if config.psrl.tms.enable_cuda_graph:
        assert config.psrl.tms.range == "all", "TMS CUDA graph can only be enabled when TMS range is 'all'"
    validate_trainer_sleep_optimizer_offload(config)

    # Check LMCache and KV transfer configuration
    lmcache_cfg = config.psrl.get("lmcache", {})
    kv_transfer_cfg = config.psrl.rollout_coordination.routing_strategy.get("kv_transfer", {})

    if kv_transfer_cfg.get("enable", False):
        kv_transfer_required = (
            "must be True when psrl.rollout_coordination.routing_strategy.kv_transfer.enable is True."
        )
        assert lmcache_cfg.get("enable", False), f"psrl.lmcache.enable {kv_transfer_required}"
        assert lmcache_cfg.get("enable_p2p", False), f"psrl.lmcache.enable_p2p {kv_transfer_required}"
        assert config.psrl.rollout_coordination.partial_rollout.enable, (
            f"psrl.rollout_coordination.partial_rollout.enable {kv_transfer_required}"
        )

    if lmcache_cfg.get("enable_p2p", False):
        assert lmcache_cfg.get("enable", False), (
            "psrl.lmcache.enable must be True when psrl.lmcache.enable_p2p is True."
        )
        assert config.psrl.ps_mode in ("nixl_cpu", "nixl_gpu"), (
            "psrl.ps_mode must be nixl_cpu or nixl_gpu when psrl.lmcache.enable_p2p is True "
            "(NIXL infrastructure is required for P2P transfer)."
        )
        assert not lmcache_cfg.get("clear_on_weight_update", True), (
            "psrl.lmcache.clear_on_weight_update must be False when psrl.lmcache.enable_p2p is True "
            "(the LMCache MP P2P tier cannot be flushed on weight update)."
        )
        assert lmcache_cfg.get("multi_version_kv", False), (
            "psrl.lmcache.multi_version_kv must be True when psrl.lmcache.enable_p2p is True "
            "(version tagging is required because P2P KV cannot be cleared on weight sync)."
        )

    if lmcache_cfg.get("enable", False):
        assert config.gen_actor_rollout_ref.rollout.enable_prefix_caching, (
            "gen_actor_rollout_ref.rollout.enable_prefix_caching must be True "
            "when psrl.lmcache.enable is True (LMCache requires prefix caching)."
        )

    # Session hang/continue (ThunderAgent) switches.
    thunder_agent_cfg = config.psrl.rollout_coordination.session_strategy.get("thunder_agent", {})
    if thunder_agent_cfg.get("enable", False):
        continue_scope = str(thunder_agent_cfg.get("continue_scope", "bucketed"))
        assert continue_scope in ("bucketed", "global"), (
            f"psrl.rollout_coordination.session_strategy.thunder_agent.continue_scope must be "
            f"'bucketed' or 'global', got {continue_scope!r}."
        )
        # Trajectory-sticky routing pins sessions to their current instance.
        sticky_enabled = bool(config.psrl.rollout_coordination.routing_strategy.enable_trajectory_sticky)
        assert not (sticky_enabled and continue_scope == "global"), (
            "psrl.rollout_coordination.session_strategy.thunder_agent.continue_scope must be "
            "'bucketed' when psrl.rollout_coordination.routing_strategy.enable_trajectory_sticky "
            "is True (sticky sessions re-route to their current instance. Global continue would "
            "mismatch)."
        )

    # ---- fine_grain_overlap validation ----
    validate_fine_grain_elastic(config)
    fgo = config.psrl.get("fine_grain_overlap", None)
    if fgo is not None and str(fgo.get("granularity", "none")) != "none":
        train_n_gpus_fgo = config.psrl.deployment.train_ngpus_per_node * config.psrl.deployment.train_nnodes
        actor_strategy = config.train_actor_rollout_ref.actor.strategy
        dp_size_fgo = train_n_gpus_fgo  # FSDP dp_size == train_n_gpus (no model parallelism for FSDP)
        if actor_strategy == "megatron":
            mp = (
                config.train_actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.train_actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            dp_size_fgo = train_n_gpus_fgo // (
                mp * config.train_actor_rollout_ref.actor.megatron.context_parallel_size
            )

        overlap_scope = str(fgo.get("overlap_scope", "recompute"))
        granularity = str(fgo.get("granularity", "none"))
        multiplier = int(fgo.get("multiplier", 1))

        if multiplier < 1:
            raise ValueError("psrl.fine_grain_overlap.multiplier must be >= 1.")

        effective_gran, chunk_groups = resolve_fine_grain_chunk_size(config, dp_size_fgo)

        if batch_agg_mode == REQUEST_AGG_MODE and overlap_scope == "pre_step":
            if config.psrl.rollout_coordination.redundant_rollout.enable:
                selected_requests_per_group = config.psrl.rollout_coordination.redundant_rollout.alg_rollout_n
            else:
                selected_requests_per_group = config.gen_actor_rollout_ref.rollout.n
            requests_per_window = chunk_groups * selected_requests_per_group
            actor_requests_per_update = (
                config.train_actor_rollout_ref.actor.ppo_mini_batch_size * selected_requests_per_group
            )
            assert requests_per_window % actor_requests_per_update == 0, (
                "Request-aggregated pre_step windows must contain a whole number of actor updates. "
                f"requests_per_window={requests_per_window}, "
                f"actor_requests_per_update={actor_requests_per_update}."
            )
            if use_critic:
                critic_requests_per_update = config.critic.ppo_mini_batch_size * selected_requests_per_group
                assert requests_per_window % critic_requests_per_update == 0, (
                    "Request-aggregated pre_step windows must contain a whole number of critic updates. "
                    f"requests_per_window={requests_per_window}, "
                    f"critic_requests_per_update={critic_requests_per_update}."
                )

        ppo_epochs = config.train_actor_rollout_ref.actor.get("ppo_epochs", 1)
        if overlap_scope == "pre_step" and ppo_epochs > 1:
            raise ValueError(
                "psrl.fine_grain_overlap.overlap_scope=pre_step is not compatible with "
                f"ppo_epochs={ppo_epochs} > 1 (streaming accumulation cannot revisit chunks). "
                "Set ppo_epochs=1 or use overlap_scope=recompute."
            )

        loss_agg_mode = config.train_actor_rollout_ref.actor.get("loss_agg_mode", "token-mean")
        if overlap_scope == "pre_step" and loss_agg_mode == "session-mean-token-mean":
            raise ValueError(
                "psrl.fine_grain_overlap.overlap_scope=pre_step is not compatible with "
                "train_actor_rollout_ref.actor.loss_agg_mode=session-mean-token-mean: pre_step "
                "computes session weights per chunk instead of over the full training window. "
                "Set overlap_scope=recompute or granularity=none."
            )

        min_graded_ratio = float(config.algorithm.get("min_graded_ratio", 0.0) or 0.0)
        if overlap_scope == "pre_step" and min_graded_ratio > 0:
            raise ValueError(
                "psrl.fine_grain_overlap.overlap_scope=pre_step is not compatible with "
                "algorithm.min_graded_ratio > 0: pre_step updates chunks before the full batch's "
                "graded ratio is known. Set overlap_scope=recompute or granularity=none."
            )

        if granularity == "micro_batch" and overlap_scope == "pre_step":
            if actor_strategy == "megatron":
                raise ValueError(
                    "micro_batch + pre_step is not supported for actor.strategy=megatron. "
                    "Use fsdp2 or set overlap_scope=recompute."
                )

        adv_estimator = str(config.algorithm.get("adv_estimator", "gae"))
        if overlap_scope == "pre_step" and adv_estimator not in ("grpo", "grpo_vectorized", "grpo_passk"):
            print(
                f"WARNING: psrl.fine_grain_overlap.overlap_scope=pre_step with "
                f"adv_estimator={adv_estimator}: per-chunk advantage normalization "
                "differs from full-batch normalization (masked_whiten scope changes). "
                "Use adv_estimator=grpo for exact equivalence."
            )

        reward_norm_mode = config.psrl.get("reward_normalization", "group")
        if str(reward_norm_mode) == "batch" and str(fgo.get("granularity", "none")) != "none":
            print(
                "WARNING: psrl.fine_grain_overlap with reward_normalization='batch': "
                "per-chunk reward normalization uses chunk-level statistics, not full-batch statistics. "
                "Use reward_normalization='group' for exact equivalence with the full-batch path."
            )

    print("[validate_config] All configuration checks passed successfully!")
