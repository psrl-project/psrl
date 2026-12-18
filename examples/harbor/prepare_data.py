"""Validate a split of Harbor tasks and write the PSRL prompt rows."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from examples.harbor.task import load_task


def build_rows(root: Path, tasks: list[str], reward_key: str) -> list[dict]:
    """Use relative paths so agent and reward workers share the same task layout."""
    if not reward_key.strip():
        raise ValueError("The verifier reward key must be nonempty.")
    rows = []
    for index, relative in enumerate(tasks):
        task = load_task(root, relative)
        rows.append(
            {
                "data_source": "harbor",
                "agent_name": "harbor_agent",
                "prompt": [{"role": "user", "content": task.instruction}],
                "reward_model": {"style": "rule", "ground_truth": task.name},
                "extra_info": {"index": index, "task_path": relative, "reward_key": reward_key},
            }
        )
    if not rows:
        raise ValueError("No Harbor tasks were selected.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--task", action="append", help="Select a relative task path. Repeat to include more tasks.")
    parser.add_argument("--reward-key", default="reward")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.task_root.resolve(strict=True)
    tasks = args.task or sorted(path.parent.relative_to(root).as_posix() for path in root.rglob("task.toml"))
    rows = build_rows(root, tasks, args.reward_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output)


if __name__ == "__main__":
    main()
