import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from psrl.dashboard.server import DashboardServer


class DashboardServerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = DashboardServer.__ray_metadata__.modified_class()

    async def test_workers_are_polled_concurrently_and_finished_requests_disappear(self):
        first = asyncio.get_running_loop().create_future()
        second = asyncio.get_running_loop().create_future()
        first_worker = SimpleNamespace(get_running_trajectories=SimpleNamespace(remote=Mock(return_value=first)))
        second_worker = SimpleNamespace(get_running_trajectories=SimpleNamespace(remote=Mock(return_value=second)))
        self.server.workers = [first_worker, second_worker]
        poll = asyncio.create_task(self.server._poll_once())

        async def wait_for_submissions():
            while not second_worker.get_running_trajectories.remote.called:
                await asyncio.sleep(0)

        try:
            await asyncio.wait_for(wait_for_submissions(), timeout=1)
            self.assertTrue(first_worker.get_running_trajectories.remote.called)
            first.set_result([{"request_id": "a", "initial_prompt": "original", "latest_output": "literal <text>"}])
            second.set_result([{"request_id": "b"}])
            await poll
        finally:
            if not first.done():
                first.cancel()
            if not second.done():
                second.cancel()
            await asyncio.gather(poll, return_exceptions=True)
        self.assertEqual([item["request_id"] for item in self.server.snapshot["trajectories"]], ["a", "b"])
        self.assertEqual([item["worker_index"] for item in self.server.snapshot["trajectories"]], [0, 1])
        self.assertEqual(self.server.snapshot["unavailable_workers"], [])

        first_worker.get_running_trajectories.remote = AsyncMock(return_value=[])
        second_worker.get_running_trajectories.remote = AsyncMock(return_value=[])
        await self.server._poll_once()
        self.assertEqual(self.server.snapshot["trajectories"], [])

    async def test_failed_worker_does_not_hide_healthy_workers_or_preserve_stale_data(self):
        failed = SimpleNamespace(
            get_running_trajectories=SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError()))
        )
        healthy = SimpleNamespace(
            get_running_trajectories=SimpleNamespace(remote=AsyncMock(return_value=[{"request_id": "healthy"}]))
        )
        self.server.workers = [failed, healthy]
        self.server.snapshot["trajectories"] = [{"request_id": "stale"}]
        await self.server._poll_once()
        self.assertEqual(self.server.snapshot["unavailable_workers"], [0])
        self.assertEqual([item["request_id"] for item in self.server.snapshot["trajectories"]], ["healthy"])

        failed.get_running_trajectories.remote = AsyncMock(return_value=[{"request_id": "recovered"}])
        await self.server._poll_once()
        self.assertEqual(self.server.snapshot["unavailable_workers"], [])
        self.assertEqual(self.server.snapshot["trajectories"][0]["request_id"], "recovered")

    async def test_rpc_timeout_is_bounded(self):
        pending = asyncio.get_running_loop().create_future()
        worker = SimpleNamespace(get_running_trajectories=SimpleNamespace(remote=Mock(return_value=pending)))

        async def wait_for_timeout(awaitable, timeout):
            self.assertIs(awaitable, pending)
            self.assertEqual(timeout, 2.5)
            raise TimeoutError()

        with patch("psrl.dashboard.server.asyncio.wait_for", side_effect=wait_for_timeout):
            with self.assertRaises(TimeoutError):
                await self.server._fetch_worker(worker)
        pending.cancel()

    async def test_polling_has_three_second_cadence_and_stops_with_server(self):
        polled = asyncio.Event()

        async def poll_once():
            polled.set()

        self.server._poll_once = AsyncMock(side_effect=poll_once)
        sleep = AsyncMock(side_effect=asyncio.CancelledError())
        with patch("psrl.dashboard.server.asyncio.sleep", sleep):
            await self.server.set_workers([])
            task = self.server.poll_task
            await polled.wait()
            await self.server.stop()
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.server.poll_task)
        self.assertAlmostEqual(sleep.call_args.args[0], 3, delta=0.1)
        self.server._poll_once.assert_awaited_once()

    async def test_api_reads_cached_data_without_polling(self):
        self.server._poll_once = AsyncMock()
        self.server.snapshot["trajectories"] = [{"request_id": "a", "latest_output": "<script>literal</script>"}]
        response = await self.server.trajectories(None)
        self.assertEqual(json.loads(response.text), self.server.snapshot)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.server._poll_once.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
