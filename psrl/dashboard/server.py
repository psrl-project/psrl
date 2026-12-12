import logging
import os

import ray
from aiohttp import web

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))


async def index(request: web.Request) -> web.Response:
    """
    Serve the dashboard page.
    """
    return web.Response(
        text="<!doctype html><html><body>hello world</body></html>",
        content_type="text/html",
    )


@ray.remote(num_cpus=0)
class DashboardServer:
    """
    Host the training dashboard in an asynchronous Ray actor.
    """

    def __init__(self):
        self.runner: web.AppRunner | None = None

    async def start(self) -> str:
        """
        Start serving on an available port and return the dashboard URL.
        """
        app = web.Application()
        app.router.add_get("/", index)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        host = ray.util.get_node_ip_address().strip("[]")
        site = web.TCPSite(self.runner, host, 0)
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
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
