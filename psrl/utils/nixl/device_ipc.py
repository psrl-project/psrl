"""Same-device and intra-node CUDA IPC region export and lazy mapping."""

from __future__ import annotations

import logging

import torch
from torch.multiprocessing.reductions import reduce_tensor

psrl_logger = logging.getLogger("psrl")


def device_uuid(device: torch.device) -> str:
    """Return a cross-process GPU identity unaffected by `CUDA_VISIBLE_DEVICES`."""
    if device.type != "cuda":
        return ""
    props = torch.cuda.get_device_properties(device)
    return str(getattr(props, "uuid", None) or props.pci_bus_id)


def local_device(uuid: str) -> torch.device | None:
    """Return this process's CUDA device matching ``uuid``, or None if not visible."""
    if not uuid:
        return None
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        if device_uuid(device) == uuid:
            return device
    return None


def export_region(tensor: torch.Tensor) -> tuple[object | None, str | None]:
    """Export one CUDA IPC handle covering ``tensor``'s full storage, returning ``(handle, error)``."""
    if tensor.device.type != "cuda":
        return None, "not a CUDA tensor"
    try:
        storage = tensor.untyped_storage()
        whole = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        whole.set_(storage, 0, (storage.nbytes(),), (1,))
        return reduce_tensor(whole), None
    except Exception as exc:
        psrl_logger.debug(f"CUDA IPC export failed for a region on {tensor.device}: {exc!r}")
        return None, repr(exc)


class RegionMapper:
    """Lazily map CUDA IPC regions from same-node sources addressed by source pointers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.uuid = device_uuid(device)
        self._regions: dict[str, dict[int, tuple[object, int]]] = {}
        self._devices: dict[str, torch.device | None] = {}
        self._mapped: dict[str, dict[int, torch.Tensor]] = {}

    def adopt(self, source: str, regions: dict[int, tuple[object, int]], device: torch.device | None = None) -> bool:
        """Record ``source``'s exported regions and local peer device without mapping yet."""
        catalog = {base: (handle, int(nbytes)) for base, (handle, nbytes) in regions.items()}
        if not catalog:
            return False
        self._regions[source] = catalog
        self._devices[source] = device
        self._mapped.pop(source, None)
        return True

    def forget(self, source: str) -> None:
        self._regions.pop(source, None)
        self._devices.pop(source, None)
        self._mapped.pop(source, None)

    def resolve(self, source: str, address: int, length: int) -> tuple[torch.Tensor, int] | None:
        """Return ``(mapped_region_tensor, byte_offset)`` for ``[address, address + length)``, or None."""
        catalog = self._regions.get(source)
        if not catalog or length < 0:
            return None
        base = next(
            (b for b, (_, nbytes) in catalog.items() if b <= address and address + length <= b + nbytes),
            None,
        )
        if base is None:
            return None

        mapped = self._mapped.setdefault(source, {})
        if base not in mapped:
            handle, _ = catalog[base]
            peer_device = self._devices.get(source)
            try:
                rebuild, args = handle
                if peer_device is not None and peer_device.type == "cuda":
                    args = (*args[:6], peer_device.index or 0, *args[7:])
                imported = rebuild(*args)
            except Exception as exc:
                psrl_logger.debug(f"CUDA IPC import failed: {exc!r}")
                if not mapped:
                    self._mapped.pop(source, None)
                return None
            mapped[base] = imported
        return mapped[base], address - base
