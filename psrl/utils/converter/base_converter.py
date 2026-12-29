import logging
import math
import os
from abc import ABC, abstractmethod
from collections import OrderedDict

import torch
from torch.nn import Parameter

from psrl.utils.converter.model_mappings import (
    ParameterMapping,
    is_q_weight,
    is_qkv_weight,
    make_slice_parameter,
    reshape_q_to_5d,
    reshape_qkv_to_3d,
)
from psrl.utils.nixl.moe_grouping import group_expert_tensors
from psrl.utils.nixl.nixl_spec import NIXLSharding

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))


def reshape_qkv_for_canonical(
    param_name: str,
    param: torch.Tensor,
    sharding: NIXLSharding,
    model_info: dict,
    *,
    as_parameter: bool = False,
) -> tuple[torch.Tensor, NIXLSharding]:
    """
    Reshape a QKV parameter to the canonical 3D layout and update its sharding.

    Args:
        param_name (str): Fully-qualified parameter name.
        param (torch.Tensor): The 1D or 2D parameter tensor.
        sharding (NIXLSharding): Existing sharding descriptor for this param.
        model_info (dict): Model dimensions including heads and head size.
        as_parameter (bool): Legacy compatibility flag that wraps reshaped
            tensors as Parameters, matching the previous converter behavior.

    Returns:
        tuple[torch.Tensor, NIXLSharding]: Reshaped param or view and updated sharding.
    """
    num_heads = model_info.get("num_heads")
    if num_heads is None or not is_qkv_weight(param_name) or param.ndim not in (1, 2):
        return param, sharding
    if model_info.get("uses_mla_attention") and is_q_weight(param_name):
        return param, sharding

    num_kv_heads = model_info["num_kv_heads"]
    head_size = model_info["head_size"]
    G_global = math.gcd(num_heads, num_kv_heads)
    shard_dim_2d = next(iter(sharding.shard_mesh.keys()))
    ws = next(iter(sharding.shard_mesh.values()))
    rank = sharding.shard_indices[0][0]
    rows = param.shape[0]
    H = param.shape[1] if param.ndim == 2 else 1
    attn_output_gate = model_info.get("attn_output_gate", False)

    if shard_dim_2d == 0:
        num_heads_local = num_heads // ws
        num_kv_heads_local = num_kv_heads // ws
    else:
        num_heads_local = num_heads
        num_kv_heads_local = num_kv_heads

    def _wrap(data: torch.Tensor) -> torch.Tensor:
        if as_parameter or isinstance(param, Parameter):
            return make_slice_parameter(data, param)
        return data

    if shard_dim_2d == 1:
        reshaped = reshape_qkv_to_3d(
            _wrap(param.data),
            num_heads_local=num_heads_local,
            num_kv_heads_local=num_kv_heads_local,
            head_size=head_size,
        )
        new_sharding = NIXLSharding(
            shard_mesh=OrderedDict([(2, ws)]),
            shard_indices=[(rank,)],
        )
        if attn_output_gate and is_q_weight(param_name):
            reshaped = reshape_q_to_5d(
                reshaped,
                num_heads_local=num_heads_local,
                head_size=head_size,
            )
            new_sharding = NIXLSharding(
                shard_mesh=OrderedDict([(4, ws)]),
                shard_indices=[(rank,)],
            )
    elif ws <= G_global:
        reshaped = reshape_qkv_to_3d(
            _wrap(param.data),
            num_heads_local=num_heads_local,
            num_kv_heads_local=num_kv_heads_local,
            head_size=head_size,
        )
        new_sharding = sharding
        if attn_output_gate and is_q_weight(param_name):
            reshaped = reshape_q_to_5d(
                reshaped,
                num_heads_local=num_heads_local,
                head_size=head_size,
            )
    else:
        assert ws % G_global == 0, f"FSDP world size ({ws}) is not divisible by G_global={G_global} for {param_name}."
        steps = ws // G_global
        if attn_output_gate and is_q_weight(param_name):
            assert rows % (2 * head_size) == 0, (
                f"rows={rows} must be divisible by 2*head_size={2 * head_size} "
                f"for attn_output_gate 5D reshape in Case C for {param_name}."
            )
            q_heads_per_group_local = rows // (2 * head_size)
            reshaped = _wrap(param.data.reshape(1, q_heads_per_group_local, 2, head_size, H))
            new_sharding = NIXLSharding(
                shard_mesh=OrderedDict([(0, G_global), (1, steps)]),
                shard_indices=[(rank // steps, rank % steps)],
            )
        else:
            reshaped = _wrap(param.data.reshape(1, rows, H))
            new_sharding = NIXLSharding(
                shard_mesh=OrderedDict([(0, G_global), (1, steps)]),
                shard_indices=[(rank // steps, rank % steps)],
            )

    return reshaped, new_sharding


class BaseConverter(ABC):
    """Base class for state dict and sharding converter."""

    def __init__(self, parameter_mapping: ParameterMapping | None):
        """
        Initialize the converter with model info from the given parameter mapping.

        Args:
            parameter_mapping (ParameterMapping | None): Parameter mapping for the model.
                When None (e.g. for models implementing SupportsWeightLayout),
                model_info is populated lazily by the subclass during conversion.
        """
        self.model_info = parameter_mapping.get_model_info() if parameter_mapping is not None else {}

    def maybe_group_experts(
        self,
        state_dict: dict[str, torch.Tensor],
        sharding_dict: dict[str, NIXLSharding],
    ) -> tuple[dict, dict[str, NIXLSharding]]:
        """Collapse per-expert keys into grouped keys after canonical conversion."""
        num_experts = self.model_info.get("num_experts")
        if not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0:
            return state_dict, sharding_dict

        grouping = group_expert_tensors(state_dict, sharding_dict, num_experts=num_experts)
        if grouping.num_groups:
            keys_before = len(state_dict)
            keys_after = len(grouping.state_dict)
            psrl_logger.info(
                "MoE grouping reduced %s keys to %s (%.1fx) across %s expert groups.",
                keys_before,
                keys_after,
                (keys_before / keys_after) if keys_after else 1.0,
                grouping.num_groups,
            )
        return grouping.state_dict, grouping.sharding_dict

    def maybe_reshape_qkv_to_3d(
        self,
        param_name: str,
        param: torch.Tensor,
        sharding: NIXLSharding,
    ) -> tuple[torch.Tensor, NIXLSharding]:
        """
        Reshape a QKV parameter and update its sharding descriptor.

        The returned descriptor preserves physical shard ownership after the tensor
        rank changes.

        Args:
            param_name (str): Fully-qualified parameter name.
            param (torch.Tensor): The 1D or 2D parameter tensor.
            sharding (NIXLSharding): Existing sharding descriptor for this param.

        Returns:
            tuple[torch.Tensor, NIXLSharding]: Reshaped param and updated sharding.
        """
        return reshape_qkv_for_canonical(param_name, param, sharding, self.model_info, as_parameter=True)

    @abstractmethod
    def convert_state_and_sharding_dict(self, model) -> tuple[dict[str, torch.Tensor], dict[str, NIXLSharding]]:
        pass
