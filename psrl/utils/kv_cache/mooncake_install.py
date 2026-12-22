"""
Resolve the Mooncake wheel and its bundled Master in the rollout environment.
"""

import ctypes
import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

MOONCAKE_VERSION = "0.3.14"
CUDA_WHEELS = {"12": "mooncake-transfer-engine", "13": "mooncake-transfer-engine-cuda13"}
_STORE_METHODS = (
    "setup",
    "batch_is_exist",
    "batch_get_replica_desc",
    "batch_put_from_multi_buffers",
    "batch_get_into_multi_buffers",
    "register_buffer",
    "unregister_buffer",
    "remove_all",
    "close",
)


def cuda_environment() -> dict[str, str]:
    """
    Check the actual CUDA runtime linked to PyTorch without allocating GPU memory.
    """
    import torch

    cuda = torch.version.cuda
    major = (cuda or "").split(".")[0]
    if major not in CUDA_WHEELS:
        raise RuntimeError(f"Install a CUDA 12 or 13 build of PyTorch. Found torch.version.cuda={cuda!r}.")
    image = os.environ.get("CUDA_VERSION")
    if image and image.split(".")[0] != major:
        raise RuntimeError(f"Container CUDA_VERSION={image!r} conflicts with PyTorch CUDA {cuda!r}.")
    try:
        runtime = ctypes.CDLL(f"libcudart.so.{major}")
    except OSError as exc:
        raise RuntimeError(f"Cannot load libcudart for PyTorch CUDA {cuda!r}. Check the library search path.") from exc
    value = ctypes.c_int()
    status = runtime.cudaRuntimeGetVersion(ctypes.byref(value))
    if status != 0 or value.value // 1000 != int(major):
        raise RuntimeError(f"Expected CUDA {major} from libcudart. Received {value.value!r} with status {status!r}.")
    return {
        "torch_cuda": cuda,
        "libcudart": f"{value.value // 1000}.{value.value % 1000 // 10}",
        "architecture": platform.machine(),
        "python_abi": sys.implementation.cache_tag,
    }


def mooncake_wheel(torch_cuda: str) -> str:
    """
    Select one supported wheel and reject other distributions sharing the Python package.
    """
    from packaging.tags import Tag, sys_tags
    from packaging.utils import canonicalize_name

    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tag = Tag(abi, abi, f"manylinux_2_28_{platform.machine()}")
    if (
        not (3, 10) <= sys.version_info[:2] <= (3, 14)
        or platform.machine() not in {"x86_64", "aarch64"}
        or tag not in sys_tags()
    ):
        raise RuntimeError(f"Mooncake {MOONCAKE_VERSION} requires a supported CPython and Linux wheel. Got {tag!r}.")
    package = CUDA_WHEELS[torch_cuda.split(".")[0]]
    installed = [
        canonicalize_name(dist.name)
        for dist in metadata.distributions()
        if dist.name and canonicalize_name(dist.name).startswith("mooncake-transfer-engine")
    ]
    if installed and installed != [package]:
        raise RuntimeError(
            f"Found conflicting Mooncake distributions {installed!r}. Use a clean environment with only {package!r}."
        )
    return package


def check_mooncake_installation() -> dict[str, str]:
    """
    Verify the version, Master path and C++ Store API used by the vLLM worker.
    """
    if os.environ.get("MOONCAKE_ENABLE_EMBEDDED_MASTER", "0").lower() not in ("0", "false"):
        raise RuntimeError("Unset MOONCAKE_ENABLE_EMBEDDED_MASTER so the worker uses the actor's dedicated Master.")
    if os.environ.get("MOONCAKE_PREFERRED_SEGMENT") or "MOONCAKE_CONFIG_PATH" in os.environ:
        raise RuntimeError("Unset MOONCAKE_PREFERRED_SEGMENT and MOONCAKE_CONFIG_PATH before starting PSRL.")
    env = cuda_environment()
    package = mooncake_wheel(env["torch_cuda"])
    try:
        dist = metadata.distribution(package)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"Missing {package!r}. Run scripts/install_mooncake.sh in the rollout environment."
        ) from exc
    if dist.version != MOONCAKE_VERSION:
        raise RuntimeError(
            f"Expected {package}=={MOONCAKE_VERSION}, got {dist.version!r}. Run scripts/install_mooncake.sh."
        )
    root = Path(dist.locate_file("mooncake")).resolve()
    master = root / "mooncake_master"
    if not master.is_file() or not os.access(master, os.X_OK):
        raise RuntimeError(
            f"Reinstall {package!r}. Its Master binary at {str(master)!r} is missing or not executable."
        )
    if shutil.which("setpriv") is None:
        raise RuntimeError("Install util-linux to provide setpriv for supervised Master startup.")
    if os.environ.get("MOONCAKE_STORE_BACKEND", "cpp") != "cpp":
        raise RuntimeError("Set MOONCAKE_STORE_BACKEND=cpp to use the bundled Mooncake Master.")
    try:
        from mooncake import _store
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Cannot import the native Store from {package!r}. Check its shared libraries.") from exc

    if (
        Path(_store.__file__).resolve().parent != root
        or MooncakeDistributedStore is not _store.MooncakeDistributedStore
    ):
        raise RuntimeError("The Mooncake client and Master must come from the same C++ wheel. Check PYTHONPATH.")
    missing = [name for name in _STORE_METHODS if not callable(getattr(MooncakeDistributedStore, name, None))]
    if missing or not callable(ReplicateConfig):
        raise RuntimeError(
            f"Mooncake must provide ReplicateConfig and the required Store methods. Missing {missing!r}."
        )
    return {**env, "package": package, "version": dist.version, "master": str(master), "store": _store.__file__}


def main() -> None:
    """
    Install the wheel for the active CUDA runtime and verify its native Store.
    """
    import argparse
    import json
    import shlex
    import subprocess

    parser = argparse.ArgumentParser(prog="scripts/install_mooncake.sh", description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show the install commands without loading CUDA.")
    args = parser.parse_args()

    def install_command(package: str) -> list[str]:
        return [sys.executable, "-m", "pip", "install", "--only-binary=:all:", f"{package}=={MOONCAKE_VERSION}"]

    if args.dry_run:
        result = {"command": "bash scripts/install_mooncake.sh"}
        result.update({f"CUDA {major}": shlex.join(install_command(pkg)) for major, pkg in CUDA_WHEELS.items()})
    else:
        try:
            package = mooncake_wheel(cuda_environment()["torch_cuda"])
            subprocess.run(install_command(package), check=True)
            result = check_mooncake_installation()
        except (ImportError, OSError, AttributeError, RuntimeError, subprocess.CalledProcessError) as exc:
            parser.error(f"Mooncake installation failed. {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
