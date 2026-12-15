import json
import unittest
from unittest.mock import patch

from psrl.workers.agent_loop.progress import TrajectoryProgress, model_output_text


class TrajectoryProgressTests(unittest.TestCase):
    def test_active_status_tracks_rollout_lifecycle(self):
        progress = TrajectoryProgress()
        self.assertFalse(progress.is_active())
        self.assertEqual(progress.active_snapshot(), (False, {}))
        progress.start("request")
        self.assertTrue(progress.is_active())
        active, snapshot = progress.active_snapshot()
        self.assertTrue(active)
        self.assertEqual(snapshot["request_id"], "request")
        progress.finish()
        self.assertFalse(progress.is_active())
        self.assertEqual(progress.active_snapshot(), (False, {}))

    def test_turns_keep_their_serving_identity_and_only_latest_output(self):
        progress = TrajectoryProgress()
        with patch("psrl.workers.agent_loop.progress.time.time", side_effect=[10, 11, 12, 13, 14]):
            progress.start("request")
            first = progress.begin_turn()
            progress.end_turn(first, "old output", ("replica-a", 0))
            second = progress.begin_turn()
            pending = progress.snapshot()
            self.assertIsNone(pending["latest_output"])
            self.assertIsNone(pending["turns"][1]["ended_at"])
            self.assertIsNone(pending["turns"][1]["rollout_instance_id"])
            progress.end_turn(second, "new output", ("replica-b", 2))
        snapshot = progress.snapshot()
        self.assertEqual(snapshot["started_at"], 10)
        self.assertEqual(snapshot["latest_output"], "new output")
        self.assertEqual(
            snapshot["turns"],
            [
                {"started_at": 11, "ended_at": 12, "rollout_instance_id": ["replica-a", 0]},
                {"started_at": 13, "ended_at": 14, "rollout_instance_id": ["replica-b", 2]},
            ],
        )
        snapshot["turns"][0]["rollout_instance_id"][0] = "changed"
        self.assertEqual(progress.snapshot()["turns"][0]["rollout_instance_id"][0], "replica-a")
        self.assertNotIn("old output", json.dumps(progress.snapshot()))

    def test_finished_trajectory_cannot_reappear_after_a_late_response(self):
        progress = TrajectoryProgress()
        progress.start("request")
        turn = progress.begin_turn()
        progress.finish()
        progress.end_turn(turn, "late response", ("replica-a", 0))
        self.assertIsNone(progress.snapshot())

    def test_concurrent_earlier_response_cannot_replace_latest_output(self):
        progress = TrajectoryProgress()
        progress.start("request")
        first = progress.begin_turn()
        second = progress.begin_turn()
        progress.end_turn(second, "latest response", ("replica-b", 0))
        progress.end_turn(first, "earlier response", ("replica-a", 0))
        self.assertEqual(progress.snapshot()["latest_output"], "latest response")

    def test_retry_clears_the_previous_attempt_and_session(self):
        progress = TrajectoryProgress()
        progress.start("request")
        progress.session_id = "old-session"
        progress.end_turn(progress.begin_turn(), "old output", ("replica-a", 0))
        progress.finish()
        progress.start("request")
        self.assertIsNone(progress.session_id)
        self.assertEqual(progress.snapshot()["turns"], [])

    def test_initial_prompt_and_existing_identifiers_are_preserved(self):
        progress = TrajectoryProgress()
        prompt = [{"role": "user", "content": "long prompt\n" * 10000}]
        progress.start("request-1", initial_prompt=prompt, trajectory_id=17)
        progress.capture_prompt("later turn prompt")
        snapshot = progress.snapshot()
        self.assertEqual(json.loads(snapshot["initial_prompt"]), prompt)
        self.assertEqual(snapshot["request_id"], "request-1")
        self.assertEqual(snapshot["trajectory_id"], "17")

    def test_first_session_prompt_and_caller_trajectory_id_are_captured(self):
        progress = TrajectoryProgress()
        progress.start("request")
        progress.capture_prompt([{"role": "user", "content": "initial"}])
        progress.begin_turn(trajectory_id=4)
        progress.capture_prompt([{"role": "user", "content": "later"}])
        self.assertEqual(json.loads(progress.snapshot()["initial_prompt"])[0]["content"], "initial")
        self.assertEqual(progress.snapshot()["turns"][0]["trajectory_id"], 4)

    def test_model_output_preserves_plaintext_and_structured_messages(self):
        content = "<think>inspect input</think>\n```bash\nls\n```\n<script>example</script>"
        self.assertEqual(
            model_output_text({"choices": [{"message": {"role": "assistant", "content": content}}]}),
            content,
        )
        message = {"content": None, "reasoning_content": "inspect input", "tool_calls": [{"id": "call-1"}]}
        self.assertEqual(json.loads(model_output_text({"choices": [{"message": message}]})), message)
        self.assertIsNone(model_output_text({"choices": []}))

    def test_model_output_uses_only_first_choice(self):
        response = {
            "choices": [
                {"message": {"content": "chosen response"}},
                {"message": {"content": "unused alternative"}},
            ]
        }
        self.assertEqual(model_output_text(response), "chosen response")
        response["choices"][0]["message"]["content"] = ""
        self.assertEqual(model_output_text(response), "")
        response["choices"][0]["message"]["content"] = None
        self.assertIsNone(model_output_text(response))


if __name__ == "__main__":
    unittest.main()
