import copy
import json
import threading
import time


class TrajectoryProgress:
    """
    Keep inference timings and only the latest output of an active trajectory.

    Timestamps are Unix seconds measured at the inference client boundary.
    Serving identity is taken from the final response's routing metadata.
    Runner threads may mark generation finished before grading starts.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._active = False
        self.session_id: str | None = None
        self._data: dict = {}

    def start(
        self,
        request_id: str,
        initial_prompt: object = None,
        trajectory_id: str | int | None = None,
    ) -> None:
        """
        Start a fresh rollout attempt.
        """
        with self._lock:
            self._active = True
            self.session_id = None
            self._data = {
                "request_id": str(request_id),
                "trajectory_id": str(trajectory_id) if trajectory_id is not None else None,
                "initial_prompt": plaintext(initial_prompt),
                "started_at": time.time(),
                "turns": [],
                "latest_output": None,
            }

    def capture_prompt(self, prompt: object) -> None:
        """
        Keep the first model prompt when the dataset did not provide one.
        """
        with self._lock:
            if self._active and self._data["initial_prompt"] is None:
                self._data["initial_prompt"] = plaintext(prompt)

    def begin_turn(self, trajectory_id: int | None = None) -> int | None:
        """
        Record an inference request before awaiting its response.
        """
        with self._lock:
            if not self._active:
                return None
            turns = self._data["turns"]
            record = {"started_at": time.time(), "ended_at": None, "rollout_instance_id": None}
            if trajectory_id is not None:
                record["trajectory_id"] = trajectory_id
            turns.append(record)
            self._data["latest_output"] = None
            return len(turns) - 1

    def end_turn(
        self,
        turn: int | None,
        output: str | None = None,
        rollout_instance_id: tuple[str, int] | None = None,
    ) -> None:
        """
        Close a request with its actual serving identity when reported.

        Concurrent earlier responses never overwrite the latest turn's output.
        """
        if turn is None:
            return
        with self._lock:
            if not self._active:
                return
            record = self._data["turns"][turn]
            record["ended_at"] = time.time()
            record["rollout_instance_id"] = (
                list(rollout_instance_id)
                if rollout_instance_id is not None and rollout_instance_id[0] is not None
                else None
            )
            if turn == len(self._data["turns"]) - 1:
                self._data["latest_output"] = output

    def finish(self) -> None:
        """
        Hide the trajectory before scoring or after termination.
        """
        with self._lock:
            self._active = False
            self._data = {}

    def snapshot(self) -> dict | None:
        """
        Return an independent JSON-compatible snapshot while generation is active.
        """
        with self._lock:
            if not self._active:
                return None
            return {**copy.deepcopy(self._data), "session_id": self.session_id}

    def active_snapshot(self) -> tuple[bool, dict]:
        """
        Return active status and its snapshot under one lock.
        """
        with self._lock:
            if not self._active:
                return False, {}
            return True, {**copy.deepcopy(self._data), "session_id": self.session_id}

    def is_active(self) -> bool:
        """
        Return whether the trajectory is still in its rollout stage.
        """
        with self._lock:
            return self._active


def plaintext(value: object) -> str | None:
    """
    Preserve text or serialize structured content for literal display.
    """
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def model_output_text(response: dict) -> str | None:
    """
    Preserve the first choice's assistant output as plaintext.
    """
    choices = response.get("choices", [])
    if not choices:
        return None
    choice = choices[0]
    message = choice.get("message", choice.get("text"))
    if isinstance(message, dict) and set(message) <= {"role", "content"}:
        message = message.get("content")
    return plaintext(message)
