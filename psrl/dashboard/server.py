import asyncio
import logging
import os
import time
from contextlib import suppress
from pathlib import Path

import ray
from aiohttp import web

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))


async def index(request: web.Request) -> web.FileResponse:
    """
    Serve the dashboard page.
    """
    return web.FileResponse(Path(__file__).with_name("index.html"))


@ray.remote(num_cpus=0, resources={"node:__internal_head__": 0.001})
class DashboardServer:
    """
    Host the training dashboard on the Ray head node.
    """

    def __init__(self):
        self.runner: web.AppRunner | None = None
        self.workers: list[ray.actor.ActorHandle] = []
        self.poll_task: asyncio.Task | None = None
        self.snapshot = {"trajectories": [], "sampled_at": None, "unavailable_workers": []}

    async def set_workers(self, workers: list[ray.actor.ActorHandle]) -> None:
        """
        Poll the run's agent workers independently of connected browsers.
        """
        self.workers = workers
        if self.poll_task is None:
            self.poll_task = asyncio.create_task(self._poll_workers())

    async def _fetch_worker(self, worker: ray.actor.ActorHandle) -> list[dict]:
        """
        Bound telemetry latency so a stalled worker cannot stop refreshes.
        """
        return await asyncio.wait_for(worker.get_running_trajectories.remote(), timeout=2.5)

    async def _poll_once(self) -> None:
        """
        Replace the displayed state with fresh responses from every worker.
        """
        results = await asyncio.gather(
            *(self._fetch_worker(worker) for worker in self.workers),
            return_exceptions=True,
        )
        trajectories = []
        unavailable = []
        for worker_index, result in enumerate(results):
            if isinstance(result, BaseException):
                unavailable.append(worker_index)
                if worker_index not in self.snapshot["unavailable_workers"]:
                    psrl_logger.warning(f"Dashboard could not poll agent worker {worker_index}: {result!r}.")
                continue
            trajectories.extend({**trajectory, "worker_index": worker_index} for trajectory in result)
        self.snapshot = {
            "trajectories": trajectories,
            "sampled_at": time.time(),
            "unavailable_workers": unavailable,
        }

    async def _poll_workers(self) -> None:
        """
        Refresh all worker snapshots every three seconds without overlapping polls.
        """
        while True:
            started = asyncio.get_running_loop().time()
            await self._poll_once()
            await asyncio.sleep(max(0, 3 - (asyncio.get_running_loop().time() - started)))

    async def trajectories(self, request: web.Request) -> web.Response:
        """
        Serve the latest collected trajectories without triggering extra worker RPCs.
        """
        return web.json_response(self.snapshot, headers={"Cache-Control": "no-store"})

    async def start(self) -> str:
        """
        Start serving on port 8080 and return the dashboard URL.
        """
        app = web.Application()
        app.router.add_get("/", index)
        app.router.add_get("/api/trajectories", self.trajectories)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        host = ray.util.get_node_ip_address().strip("[]")
        site = web.TCPSite(self.runner, host, 8080)
        await site.start()
        port = self.runner.addresses[0][1]
        url_host = f"[{host}]" if ":" in host else host
        url = f"http://{url_host}:{port}"
        psrl_logger.info(f"Dashboard available at {url}.")
        return url

    async def stop(self) -> None:
        """
        Close the HTTP listener and active connections.
        """
        if self.poll_task is not None:
            self.poll_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.poll_task
            self.poll_task = None
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
