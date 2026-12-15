"""Read-only harness runtime trees mounted into task sandboxes.

Each harness ships as a self-contained runtime tree on the worker's shared
filesystem under ``<root>/<kind>/bin/<executable>`` and is bound read-only so
the harness never mutates the task image's toolchain.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath

from psrl.sandbox import MountSpec

RUNTIME_ROOT_ENV = "PSRL_HARNESS_RUNTIME_ROOT"
_EXECUTABLE_SUBDIR = "bin"


def host_runtime_dir(kind: str) -> str:
    """Return the host runtime-tree directory for one harness kind."""
    root = os.environ.get(RUNTIME_ROOT_ENV, "").strip()
    if not root:
        raise RuntimeError(
            f"{RUNTIME_ROOT_ENV} is not set. Point it at the directory holding per-harness runtime trees "
            f"(expected layout: <root>/{kind}/{_EXECUTABLE_SUBDIR}/...)."
        )
    path = os.path.join(os.path.expanduser(root), kind)
    if not os.path.isdir(path):
        raise RuntimeError(f"Harness runtime tree for {kind!r} is missing on this worker: {path!r}.")
    return path


def executable_path(runtime_mount: str, executable: str) -> str:
    """Return the in-sandbox path of one harness executable."""
    return str(PurePosixPath(runtime_mount) / _EXECUTABLE_SUBDIR / executable)


def runtime_mount_spec(kind: str, runtime_mount: str) -> MountSpec:
    """Bind one harness runtime tree read-only into the sandbox."""
    return MountSpec(host_runtime_dir(kind), runtime_mount, read_only=True)
