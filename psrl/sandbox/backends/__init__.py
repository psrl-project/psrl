"""Sandbox backends exposed for Hydra `_target_` resolution.

`P3bBackend` is imported lazily so non-sandbox RL jobs do not require the
standalone `sandboxd` SDK to be installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psrl.sandbox.backends.p3b import P3bBackend

__all__ = ["P3bBackend"]


def __getattr__(name: str):
    if name == "P3bBackend":
        from psrl.sandbox.backends.p3b import P3bBackend

        return P3bBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
