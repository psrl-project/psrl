"""Start and reap subprocesses owned by a cache service."""

import logging
import os
import subprocess

psrl_logger = logging.getLogger(__file__)

_TERMINATE_GRACE_S = 10.0


class CacheRuntimeError(RuntimeError):
    """Raised when a cache service fails to start or become ready."""


def allocate_node_ports(count: int) -> tuple[str, list[int]]:
    """Allocate distinct ports across rollout actors through the node's serial Ray scanner."""
    import ray

    from psrl.utils.common.http_utils import get_host_info
    from psrl.utils.nixl.port_scanner import get_port_scanner

    _, node_ip = get_host_info()
    scanner = get_port_scanner(node_ip)
    return node_ip, ray.get([scanner.find_free_port.remote() for _ in range(count)])


def spawn_process(
    argv: list[str],
    log_path: str,
    what: str,
    *,
    error_type: type[CacheRuntimeError] = CacheRuntimeError,
    env: dict[str, str] | None = None,
) -> subprocess.Popen:
    """
    Launch a detached cache process with its output redirected to a file.

    Args:
        argv (list[str]): Full command line.
        log_path (str): File to append stdout/stderr to.
        what (str): Human-readable process name for logging.
        error_type: Runtime exception reported to the service owner.
        env: Child environment. Inherit the parent environment when omitted.

    Returns:
        subprocess.Popen: The running process handle.

    Raises:
        CacheRuntimeError: If the process could not be spawned.
    """
    log_dir = os.path.dirname(log_path)
    psrl_logger.info(f"[KVCache] Starting {what}: {' '.join(argv)} (log: {log_path})")
    try:
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_path, "ab") as log_file:
            return subprocess.Popen(
                argv,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as e:
        raise error_type(f"Failed to start {what}: {e}") from e


def stop_process(process: subprocess.Popen, what: str) -> None:
    """
    Terminate a child process, escalating to SIGKILL after a grace period.

    Args:
        process (subprocess.Popen): The process to stop.
        what (str): Human-readable process name for logging.
    """
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_TERMINATE_GRACE_S)
    except subprocess.TimeoutExpired:
        psrl_logger.warning(f"[KVCache] {what} ignored SIGTERM. Killing it.")
        process.kill()
        process.wait()
