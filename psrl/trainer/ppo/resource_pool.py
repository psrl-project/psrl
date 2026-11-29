"""Resource pools with fractional GPU bundles owned by PSRL."""

from __future__ import annotations

import logging

import ray
from ray.util.placement_group import placement_group
from verl.plugin.platform import get_platform
from verl.single_controller.ray import RayResourcePool, SubRayResourcePool
from verl.single_controller.ray.base import sort_placement_group_by_node_ip

logger = logging.getLogger(__name__)


class PSRL_RayResourcePool(RayResourcePool):
    """A ``RayResourcePool`` whose bundles may request a fraction of a GPU.

    Args:
        resource_num_per_bundle: GPUs requested per bundle. ``1.0`` matches
            upstream veRL behavior, while fractional values enable colocation.
    """

    def __init__(self, *args, resource_num_per_bundle: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.resource_num_per_bundle = resource_num_per_bundle

    def get_placement_groups(self, strategy="STRICT_PACK", name=None, device_name="cuda"):
        """Allocate placement groups requesting ``resource_num_per_bundle`` devices per bundle."""
        if self.pgs is not None:
            return self.pgs

        pg_name_prefix = name or (f"{self.name_prefix}verl_group_{'_'.join([str(count) for count in self._store])}:")

        current_platform = get_platform()
        if device_name != current_platform.device_name:
            logger.warning(
                f"Requested device {device_name} does not match current platform device {current_platform.device_name}"
            )
        device_name = current_platform.ray_resource_name()

        bundle = {"CPU": self.max_colocate_count}
        if self.use_gpu:
            bundle[device_name] = self.resource_num_per_bundle
            if self.accelerator_type is not None:
                bundle[self.accelerator_type] = 1e-4
        pg_scheme = [[bundle.copy() for _ in range(process_count)] for process_count in self._store]

        lifetime = "detached" if self.detached else None

        pgs = [
            placement_group(
                bundles=bundles,
                strategy=strategy,
                name=pg_name_prefix + str(idx),
                lifetime=lifetime,
            )
            for idx, bundles in enumerate(pg_scheme)
        ]

        ray.get([pg.ready() for pg in pgs])

        self.pgs = sort_placement_group_by_node_ip(pgs)
        return pgs


class PSRL_SubRayResourcePool(SubRayResourcePool):
    """Sub-pool that preserves ``resource_num_per_bundle`` from its parent pool."""

    def __init__(self, *args, resource_num_per_bundle: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.resource_num_per_bundle = resource_num_per_bundle
