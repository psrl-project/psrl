"""Vectorized byte geometry and strided-descriptor layout for NIXL weight transfers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

# Row count above which contiguous staging beats per-row descriptor overhead.
STRIDED_ROW_BUDGET = 64


@dataclass(frozen=True)
class RunList:
    """Equal-length contiguous byte runs covering a view in row-major element order."""

    starts: np.ndarray  # int64 byte addresses
    run_bytes: int

    @property
    def count(self) -> int:
        return int(self.starts.shape[0])

    @property
    def total_bytes(self) -> int:
        return self.count * self.run_bytes


@dataclass(frozen=True)
class StridedLayout:
    """A shard expressible as ``row_count`` equal blocks at a constant byte stride."""

    address: int
    row_bytes: int
    device_id: int
    stride_bytes: int
    row_count: int

    @property
    def total_bytes(self) -> int:
        return self.row_bytes * self.row_count

    @property
    def span_bytes(self) -> int:
        return 0 if self.row_count == 0 else (self.row_count - 1) * self.stride_bytes + self.row_bytes

    @property
    def is_contiguous(self) -> bool:
        return self.stride_bytes == self.row_bytes

    def to_nx3_rows(self) -> list[tuple[int, int, int]]:
        """Expand into plain ``(address, length, device_id)`` descriptors, one per row."""
        return [(self.address + i * self.stride_bytes, self.row_bytes, self.device_id) for i in range(self.row_count)]


def _trim_contiguous(shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[list[tuple[int, int]], int]:
    dims = [(int(n), int(s)) for n, s in zip(shape, strides) if n != 1]
    if any(n == 0 for n, _ in dims):
        return [], 0
    run_elems = 1
    while dims and dims[-1][1] == run_elems:
        run_elems *= dims.pop()[0]
    return dims, run_elems


def view_runs(address: int, shape: tuple[int, ...], strides: tuple[int, ...], itemsize: int) -> RunList:
    """Decompose a strided view into its contiguous byte runs."""
    assert len(shape) == len(strides), f"Shape {shape} and strides {strides} disagree in rank."
    dims, run_elems = _trim_contiguous(shape, strides)
    if run_elems == 0:
        return RunList(np.zeros(0, dtype=np.int64), 0)
    starts = np.array([address], dtype=np.int64)
    for extent, stride in dims:
        offsets = np.arange(extent, dtype=np.int64) * (stride * itemsize)
        starts = (starts[:, None] + offsets[None, :]).reshape(-1)
    return RunList(starts, run_elems * itemsize)


def pair_runs(local: RunList, remote: RunList) -> tuple[np.ndarray, np.ndarray, int]:
    """Pair two run lists covering the same bytes in element order."""
    assert local.total_bytes == remote.total_bytes, (
        f"Local covers {local.total_bytes} bytes but remote covers {remote.total_bytes}."
    )
    if local.count == 0:
        return local.starts, remote.starts, 0
    piece = min(local.run_bytes, remote.run_bytes)
    paired = []
    for runs in (local, remote):
        if runs.run_bytes == piece:
            paired.append(runs.starts)
        else:
            assert runs.run_bytes % piece == 0, f"Piece of {piece} bytes does not divide {runs.run_bytes}."
            offsets = np.arange(runs.run_bytes // piece, dtype=np.int64) * piece
            paired.append((runs.starts[:, None] + offsets[None, :]).reshape(-1))
    return paired[0], paired[1], piece


def coalesce(
    local: np.ndarray,
    remote: np.ndarray,
    lengths: np.ndarray,
    regions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge segments that are adjacent on both sides within the same registered region label."""
    if local.shape[0] <= 1:
        return local, remote, lengths
    order = np.lexsort((remote, local))
    local, remote, lengths = local[order], remote[order], lengths[order]
    joins = ((local[:-1] + lengths[:-1]) == local[1:]) & ((remote[:-1] + lengths[:-1]) == remote[1:])
    if regions is not None:
        regions = regions[order]
        joins &= regions[:-1] == regions[1:]
    head_index = np.flatnonzero(np.concatenate(([True], ~joins)))
    return local[head_index], remote[head_index], np.add.reduceat(lengths, head_index)


def run_count(shape: tuple[int, ...], strides: tuple[int, ...]) -> int:
    """Return the number of contiguous runs `view_runs` would emit without building arrays."""
    dims, run_elems = _trim_contiguous(shape, strides)
    return 0 if run_elems == 0 else math.prod(extent for extent, _ in dims)


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return row-major element strides for a dense tensor of ``shape``."""
    strides = []
    acc = 1
    for extent in reversed(shape):
        strides.append(acc)
        acc *= int(extent)
    return tuple(reversed(strides))


def describe_shard(tensor: torch.Tensor) -> StridedLayout | None:
    """Describe ``tensor`` as a single-gap strided layout, or None if staging is required."""
    if tensor.numel() == 0 or tensor.device.type == "meta":
        return None
    shape = tuple(tensor.shape)
    strides = tuple(tensor.stride())
    if any(stride <= 0 for size, stride in zip(shape, strides) if size > 1):
        return None
    dims, run_elems = _trim_contiguous(shape, strides)
    if run_elems == 0 or len(dims) > 1:
        return None
    itemsize = tensor.element_size()
    row_bytes = run_elems * itemsize
    device_id = tensor.device.index or 0
    if not dims:
        return StridedLayout(tensor.data_ptr(), row_bytes, device_id, row_bytes, 1)
    extent, stride = dims[0]
    return StridedLayout(tensor.data_ptr(), row_bytes, device_id, stride * itemsize, extent)


def strided_is_cheaper_than_staging(layout: StridedLayout | None, *, must_be_readable: bool = False) -> bool:
    """Whether to register ``layout`` in place rather than stage it contiguously."""
    return layout is not None and (must_be_readable or layout.row_count <= STRIDED_ROW_BUDGET)
