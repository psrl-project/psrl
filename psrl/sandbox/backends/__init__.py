"""Sandbox backends exposed for Hydra `_target_` resolution.

`P3bBackend` is imported lazily so non-sandbox RL jobs do not require the
standalone `sandboxd` SDK (`https://github.com/psrl-project/p3b`) to be
installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psrl.sandbox.backends.p3b import P3bBackend

__all__ = ["P3bBackend"]


def __getattr__(name: str):
    if name == "P3bBackend":
        try:
            from psrl.sandbox.backends.p3b import P3bBackend
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] == "sandboxd":
                raise ModuleNotFoundError(
                    "P3bBackend requires the standalone sandboxd SDK. Install it with: "
                    'pip install "sandboxd @ git+https://github.com/psrl-project/p3b.git#subdirectory=sdk"'
                ) from exc
            raise
        return P3bBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
