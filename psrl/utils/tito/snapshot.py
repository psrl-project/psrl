"""Normalize TITO session snapshots from SMG.

The expanded form is the per-trajectory view. The compact form stores each tree
node once, and this module reconstructs the expanded view for downstream consumers.
"""

from __future__ import annotations

FORMAT_EXPANDED = "expanded"
FORMAT_COMPACT = "compact"
SUPPORTED_FORMATS = (FORMAT_EXPANDED, FORMAT_COMPACT)


def _expand_compact(session_data: dict) -> dict:
    """Reconstruct trajectories and tree metadata from compact nodes/leaves."""
    raw_nodes = session_data.get("nodes")
    raw_leaves = session_data.get("leaves")
    if not isinstance(raw_nodes, list) or not isinstance(raw_leaves, list):
        raise ValueError("TITO compact snapshot requires list fields 'nodes' and 'leaves'.")

    nodes: dict[int, dict] = {}
    for node in raw_nodes:
        if not isinstance(node, dict):
            raise ValueError("TITO compact snapshot node must be an object.")
        node_id = int(node["id"])
        if node_id in nodes:
            raise ValueError(f"TITO compact snapshot repeats node id {node_id}.")
        nodes[node_id] = node

    trajectories: list[dict] = []
    for leaf in raw_leaves:
        if not isinstance(leaf, dict):
            raise ValueError("TITO compact snapshot leaf must be an object.")
        accumulated: list[int] = []
        records: list[dict] = []
        for raw_node_id in leaf.get("path_node_ids", []):
            node_id = int(raw_node_id)
            node = nodes.get(node_id)
            if node is None:
                raise ValueError(f"TITO compact leaf path references unknown node {node_id}.")
            if not node.get("stored"):
                continue
            start = int(node.get("token_start", 0))
            if start > len(accumulated):
                raise ValueError(
                    f"TITO compact node {node_id} starts at token {start}, but its path has {len(accumulated)} tokens."
                )
            # Drop any divergent parent suffix at a trimmed boundary before appending
            # this node's segment from its common prefix start.
            if start < len(accumulated):
                del accumulated[start:]
            segment = node.get("token_ids")
            if segment:
                accumulated.extend(segment if isinstance(segment[0], int) else (int(t) for t in segment))
            turn_record = node.get("turn_record")
            if turn_record is not None:
                records.append(dict(turn_record))
        leaf_id = leaf.get("node_id")
        if leaf_id is not None:
            expected = nodes.get(int(leaf_id), {}).get("num_tokens")
            if expected is not None and len(accumulated) != int(expected):
                raise ValueError(
                    f"TITO compact leaf {leaf.get('trajectory_id')} reconstructs "
                    f"{len(accumulated)} tokens but its leaf node declares {expected}."
                )
        trajectories.append(
            {
                "trajectory_id": int(leaf["trajectory_id"]),
                "accumulated_token_ids": accumulated,
                "records": records,
                "thread_source": leaf.get("thread_source", "main"),
                "agent_id": leaf.get("agent_id"),
                "parent_trajectory_id": leaf.get("parent_trajectory_id"),
                "parent_agent_id": leaf.get("parent_agent_id"),
                "capture": leaf.get("capture", "full"),
            }
        )

    tree_nodes = [
        {
            key: nodes[node_id].get(key)
            for key in (
                "id",
                "hash",
                "stored",
                "parent",
                "finish_reason",
                "truncated",
                "num_tokens",
                "trajectory_ids",
                "owner_trajectory_id",
                "capture",
                "sequence",
            )
        }
        for node_id in sorted(nodes)
    ]
    tree_leaves = [
        {
            key: leaf.get(key)
            for key in (
                "trajectory_id",
                "node_id",
                "parent",
                "path_node_ids",
                "thread_source",
                "agent_id",
                "parent_trajectory_id",
                "parent_agent_id",
                "capture",
            )
        }
        for leaf in raw_leaves
    ]

    expanded = dict(session_data)
    expanded.update(
        {
            "format": FORMAT_EXPANDED,
            "source_format": FORMAT_COMPACT,
            "trajectories": trajectories,
            "tree": {"nodes": tree_nodes, "leaves": tree_leaves},
        }
    )
    expanded.pop("nodes", None)
    expanded.pop("leaves", None)
    return expanded


def normalize_session_snapshot(session_data: dict) -> dict:
    """Return one expanded snapshot shape, rejecting unknown formats."""
    if not isinstance(session_data, dict):
        raise ValueError("TITO session snapshot must be an object.")
    snapshot_format = str(session_data.get("format") or FORMAT_EXPANDED).strip().lower()
    if snapshot_format == FORMAT_COMPACT:
        return _expand_compact(session_data)
    if snapshot_format != FORMAT_EXPANDED:
        raise ValueError(f"Unsupported TITO snapshot format {snapshot_format!r}. Expected one of {SUPPORTED_FORMATS}.")
    expanded = dict(session_data)
    expanded["format"] = FORMAT_EXPANDED
    if not isinstance(expanded.get("trajectories"), list):
        raise ValueError("TITO session snapshot has no trajectories list.")
    if not isinstance(expanded.get("tree"), dict):
        expanded["tree"] = {"nodes": [], "leaves": []}
    return expanded
