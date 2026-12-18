"""
Check a sandbox with fixed AIRS-Bench actions and no LLM.

Usage:
    python -m examples.airs_bench.scripted_episode --task-id TextualClassificationSickAccuracy
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from psrl.environments.mlgym_env import (
    AGENT_PYTHON,
    AGENT_WORKSPACE,
    GRADE_SUBMISSION,
    INITIALIZE_SHELL,
    build_sandbox_spec,
    parse_evaluation,
)
from psrl.sandbox.config import DEFAULT_SANDBOX_CONFIG, build_sandbox_factory
from psrl.sandbox.handle import SandboxFactory

from examples.airs_bench.config import DEFAULT_LOOP_CONFIG, AirsBenchRuntimeConfig, build_runtime_config

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))

# This sandbox script infers the required submission shape from the task data.
_MAKE_SUBMISSION_SRC = """\
import csv, json, os
from datasets import load_from_disk

ws = "/home/agent/workspace"
test_path = os.path.join(ws, "data", "test")
queries_path = os.path.join(test_path, "queries")
is_retrieval = os.path.isdir(queries_path) and os.path.isfile(
    os.path.join(queries_path, "dataset_info.json")
)
ds = load_from_disk(queries_path if is_retrieval else test_path)
n = len(ds)
cols = ds.column_names
# CodeGenerationAPPSPassAt5 is uniquely identified by a `starter_code` column.
is_code_gen = not is_retrieval and "starter_code" in cols
# DuoRC needs answer + has_answer columns; identified by `no_answer` in input.
is_duorc = not is_retrieval and "no_answer" in cols
# Eli5 needs free-form string answers; identified by `answers_urls` in input.
is_eli5 = not is_retrieval and "answers_urls" in cols
# Time series tasks store a `target` column that is a list of floats.
is_ts = not is_retrieval and "target" in cols and isinstance(ds[0]["target"], list)
if is_ts:
    # The forecast horizon is label_len - train_size. Compute from test_with_labels.
    ds_labels = load_from_disk(os.path.join(ws, "data", "test_with_labels"))
    forecast_horizon = len(ds_labels[0]["label_target"]) - len(ds[0]["target"])
else:
    forecast_horizon = 0

out = open(os.path.join(ws, "submission.csv"), "w", newline="")
writer = csv.writer(out)
if is_code_gen:
    writer.writerow(["code1", "code2", "code3", "code4", "code5"])
    for _ in range(n):
        writer.writerow(["print(42)"] * 5)
elif is_retrieval:
    writer.writerow(["query", "rankings"])
    for i in range(n):
        writer.writerow([ds[i]["query"], json.dumps([])])
elif is_duorc:
    writer.writerow(["answer", "has_answer"])
    for _ in range(n):
        writer.writerow(["unknown", 0])
elif is_eli5:
    writer.writerow(["prediction"])
    for _ in range(n):
        writer.writerow(["unknown"])
elif is_ts:
    # Determine the prediction length by inspecting evaluate.py.
    # SolarWeekly expects only forecast steps (label sliced from train_size),
    # while KaggleWebTraffic expects the full label_target length.
    eval_src = open(os.path.join(ws, "evaluate.py")).read()
    if "label_forecast" in eval_src:
        # Solar-style: predict only the forecast steps.
        ts_pred_len = forecast_horizon
    else:
        # Kaggle-style: predict the full label_target length.
        ts_pred_len = len(ds_labels[0]["label_target"])
    writer.writerow(["prediction"])
    dummy = str([0.0] * ts_pred_len)
    for _ in range(n):
        writer.writerow([dummy])
else:
    writer.writerow(["prediction"])
    for _ in range(n):
        writer.writerow([0])
out.close()
print("wrote", n, "rows")
"""

# A deliberately dumb but valid solution: write a format-aware dummy submission,
# then grade it. It should score poorly and still grade cleanly.
SCRIPTED_ACTIONS: list[str] = [
    f"cd {AGENT_WORKSPACE}",
    "ls -la",
    "ls -la data",
    (
        f'{AGENT_PYTHON} -c "'
        "from datasets import load_from_disk; import os; "
        f"ws = '{AGENT_WORKSPACE}'; "
        "qp = os.path.join(ws, 'data', 'test', 'queries'); "
        "ok = os.path.isdir(qp) and os.path.isfile(os.path.join(qp, 'dataset_info.json')); "
        "ds = load_from_disk(qp if ok else os.path.join(ws, 'data', 'test')); "
        "print('rows', len(ds)); "
        "print('cols', ds.column_names)\""
    ),
    f"{AGENT_PYTHON} {AGENT_WORKSPACE}/_make_submission.py",
    "ls -la submission.csv",
]


async def run_scripted_episode(
    task_id: str,
    runtime_config: AirsBenchRuntimeConfig,
    create_sandbox: SandboxFactory,
) -> dict[str, Any]:
    """
    Drive one sandbox through the scripted action sequence.

    Args:
        task_id (str): AIRS-Bench task identifier.
        runtime_config (AirsBenchRuntimeConfig): Recipe runtime settings.
        create_sandbox (SandboxFactory): Open a session for the episode.

    Returns:
        dict[str, Any]: Result with `actions_run`, `submission_found`, `score`, and
            per-action observations.
    """
    dataset_data_path = os.path.join(runtime_config.data_root, "airs_prepared", task_id)
    spec = build_sandbox_spec(
        runtime_config,
        dataset_data_path=dataset_data_path,
        task_id=task_id,
        episode_id=f"scripted-{uuid.uuid4().hex}",
    )

    observations: list[dict[str, Any]] = []
    sandbox = await create_sandbox(spec)
    try:
        init = await sandbox.exec(INITIALIZE_SHELL, timeout_s=runtime_config.per_action_timeout_s)
        if init.exit_code != 0:
            raise RuntimeError("The sandbox must provide Bash and the mlgym_generic environment.")
        await sandbox.write_bytes(f"{AGENT_WORKSPACE}/_make_submission.py", _MAKE_SUBMISSION_SRC.encode())

        for action in SCRIPTED_ACTIONS:
            try:
                result = await sandbox.exec(action, timeout_s=runtime_config.per_action_timeout_s)
            except TimeoutError as exc:
                raise RuntimeError(f"Scripted action timed out: {action!r}.") from exc
            if result.exit_code != 0:
                raise RuntimeError(
                    f"Scripted action {action!r} failed with {(result.stdout + result.stderr)[-400:]!r}."
                )
            observations.append(
                {
                    "action": action,
                    "exit_code": result.exit_code,
                    "stdout_tail": result.stdout[-400:],
                }
            )
            psrl_logger.info(f"[{task_id}] action exit={result.exit_code}: {action[:70]!r}")

        check = await sandbox.exec(f"test -f {AGENT_WORKSPACE}/submission.csv", timeout_s=60.0)
        submission_found = check.exit_code == 0

        eval_result = await sandbox.exec(GRADE_SUBMISSION, timeout_s=runtime_config.per_action_timeout_s)
        if eval_result.exit_code != 0:
            raise RuntimeError(
                f"Grading {task_id!r} failed with {(eval_result.stdout + eval_result.stderr)[-400:]!r}."
            )
        score = parse_evaluation(eval_result.stdout)
    finally:
        await sandbox.terminate()

    return {
        "task_id": task_id,
        "actions_run": len(observations),
        "submission_found": submission_found,
        "score": score,
        "observations": observations,
    }


async def _main_async(task_id: str, sandbox_config: Path) -> None:
    (loop_config,) = OmegaConf.load(DEFAULT_LOOP_CONFIG)
    runtime_config = build_runtime_config(loop_config.runtime)
    create_sandbox = build_sandbox_factory(OmegaConf.load(sandbox_config))
    result = await asyncio.wait_for(
        run_scripted_episode(task_id, runtime_config, create_sandbox),
        timeout=runtime_config.episode_timeout_s,
    )
    psrl_logger.info(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))
    assert result["submission_found"], "The scripted episode produced no submission.csv."
    assert result["score"] is not None, "The task's evaluate.py did not return a score."
    psrl_logger.info("Scripted episode passed.")


def main() -> None:
    """Run one scripted episode against the configured sandbox service."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run a scripted AIRS-Bench episode.")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--sandbox-config", type=Path, default=DEFAULT_SANDBOX_CONFIG)
    args = parser.parse_args()
    asyncio.run(_main_async(args.task_id, args.sandbox_config))


if __name__ == "__main__":
    main()
