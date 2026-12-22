"""Single-source semantic predicates for `psrl.ps_mode`."""

from __future__ import annotations

ALL_MODES: frozenset[str] = frozenset({"cpu", "cpu_ref", "nixl_cpu", "nixl_gpu", "nixl_direct"})


def _check(mode: str) -> str:
    if mode not in ALL_MODES:
        raise ValueError(f"unknown ps_mode {mode!r}, expected one of {sorted(ALL_MODES)}")
    return mode


def uses_nixl(mode: str) -> bool:
    """Whether weights move over NIXL RDMA rather than Ray object transfer."""
    return _check(mode) in ("nixl_cpu", "nixl_gpu", "nixl_direct")


def has_ps_data_plane(mode: str) -> bool:
    """Whether PS workers hold weights (False for `nixl_direct`)."""
    return _check(mode) != "nixl_direct"


def requires_ps_workers(mode: str) -> bool:
    """Whether NIXL PS worker actors must be created."""
    return _check(mode) in ("nixl_cpu", "nixl_gpu")
