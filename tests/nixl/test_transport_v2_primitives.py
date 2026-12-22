"""Concise CPU regression checks for NIXL v1.5.2 transport v2 and PS write-gate primitives."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from psrl.utils.nixl.device_ipc import RegionMapper
from psrl.utils.nixl.membership import JoinVerdict, Membership, MembershipEvent, classify_join
from psrl.utils.nixl.moe_grouping import group_expert_tensors, local_shards_of
from psrl.utils.nixl.nixl_spec import NIXLClientType, NIXLSharding
from psrl.utils.nixl.notifications import (
    ChunkCompletionPublisher,
    ChunkCompletionWaiter,
    NotifKind,
    RevokeOutcome,
    decode,
    encode,
    encode_leave_ack,
    encode_member_leave,
)
from psrl.utils.nixl.read_geometry import (
    coalesce,
    describe_shard,
    pair_runs,
    run_count,
    strided_is_cheaper_than_staging,
    view_runs,
)
from psrl.utils.nixl.registration_policy import all_sources_copyable, needs_rdma_registration
from psrl.utils.ps_mode import has_ps_data_plane, requires_ps_workers, uses_nixl
from psrl.workers.ps.write_state import WriteState

pytestmark = pytest.mark.cpu_test


def test_ps_mode_and_write_state():
    assert uses_nixl("nixl_direct") and not has_ps_data_plane("nixl_direct") and not requires_ps_workers("nixl_direct")
    assert requires_ps_workers("nixl_cpu") and not uses_nixl("cpu")

    ws = WriteState(version=1)
    assert ws.begin_pull((0, 0), version=1).admitted
    batch = ws.begin_write()
    assert batch.readers == ((0, 0),) and ws.ack((0, 0), batch.epoch)
    ws.start_writing()
    ws.publish(version=2)
    assert ws.finish_pull((0, 0), repaired=True).accepted


def test_nixl_notifications_membership_geometry_grouping_and_ipc():
    parsed = decode(encode(NotifKind.SHARDING, {"c1": {"k": 1}}))
    assert parsed is not None and parsed.kind is NotifKind.SHARDING
    assert decode(encode_member_leave("c2", "agent-2")).kind is NotifKind.MEMBER_LEAVE
    assert decode(encode_leave_ack("c2", held=True)).kind is NotifKind.LEAVE_ACK
    assert RevokeOutcome("c2", frozenset({"a1"}), frozenset({"a1"})).complete

    inbox: list[tuple[str, bytes]] = []
    foreign: list[bytes] = []
    pub = ChunkCompletionPublisher("des", lambda _dst, p: inbox.append(("des", p)))
    assert pub.publish(version=3, chunk=0, followers=["f1"]) == 1
    inbox.append(("other", b"foreign-msg"))
    waiter = ChunkCompletionWaiter(lambda: {"des": [p for _, p in inbox]}, lambda _a, p: foreign.append(p))
    waiter.wait_for(version=3, chunk=0, sources=["des"], timeout=1.0)
    assert foreign == [b"foreign-msg"]

    assert classify_join({0: 4}, {0: 2}, {"w": (8, 8)}).verdict is JoinVerdict.FAST_PATH
    assert classify_join({0: 4}, {0: 3}, {"w": (16, 8)}).verdict is JoinVerdict.REJECT
    mem = Membership(admit=lambda _c: (True, False, "ok"))
    assert mem.join("a").event is MembershipEvent.JOINED and mem.join("b").event is MembershipEvent.JOINED
    mem.begin_leave("a")
    mem.record_revocation("a", "b")
    assert mem.complete_leave("a", in_flight=0).event is MembershipEvent.LEFT

    r_loc = view_runs(100, (4, 3), (6, 1), 2)
    r_rem = view_runs(200, (4, 3), (3, 1), 2)
    ls, rs, seg = pair_runs(r_loc, r_rem)
    assert seg == 6 and run_count((4, 3), (6, 1)) == 4 and len(coalesce(ls, rs, np.full(len(ls), seg))[0]) == 4
    t = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, :3]
    layout = describe_shard(t)
    assert layout is not None and layout.row_count == 4 and strided_is_cheaper_than_staging(layout)

    sd = {f"layers.0.mlp.experts.{i}.gate_proj.weight": torch.zeros(4, 4) for i in range(2)}
    sh = {k: NIXLSharding(shard_mesh=OrderedDict([(0, 1)]), shard_indices=[(0,)]) for k in sd}
    grouped = group_expert_tensors(sd, sh, num_experts=2)
    gkey = "layers.0.mlp.experts.gate_proj.weight"
    assert gkey in grouped.state_dict
    assert len(local_shards_of(grouped.state_dict[gkey], grouped.sharding_dict[gkey])) == 2

    mapper = RegionMapper(torch.device("cpu"))
    assert mapper.adopt("s1", {100: ("bad-handle", 64)})
    assert mapper.resolve("s1", 100, -1) is None and mapper.resolve("s1", 100, 8) is None

    plan = SimpleNamespace(
        push_to_ps_plan={},
        rollout_pull_from_ps_plan={"r1": {"k": {"s1": [(0,)]}}},
        train_pull_from_ps_plan={},
        peer_groups={},
    )
    infos = {
        "s1": SimpleNamespace(
            node_ip="10.0.0.1",
            type=NIXLClientType.PUSH_SIDE,
            tensor_infos={
                "k": SimpleNamespace(
                    sharding=NIXLSharding(shard_mesh=OrderedDict([(0, 1)]), shard_indices=[(0,)]),
                    read_bases=(100,),
                )
            },
            ipc_regions={100: ("h", 64)},
        ),
        "r1": SimpleNamespace(node_ip="10.0.0.1", type=NIXLClientType.PULL_SIDE),
    }
    assert not needs_rdma_registration(plan, infos, "s1")
    assert all_sources_copyable(plan, infos, "r1") == (True, "")
