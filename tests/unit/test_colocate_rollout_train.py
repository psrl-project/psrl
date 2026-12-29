"""Unit tests for spatial rollout-train GPU colocation, direct-supply switch ordering, and stage offload policy."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from psrl.trainer.ppo.colocate_switch import Step, check_order, to_rollout_steps
from psrl.utils.config.deployment_mode import colocate_bundle_fractions
from psrl.utils.config.validation import validate_colocate_rollout_and_train, validate_direct_supply_constraints
from psrl.utils.nixl.stage_offload import stage_policy
from psrl.workers.elastic.cluster_topology import InstanceStatus
from psrl.workers.global_coordination.lifecycle import ReplicaLifecycle
from psrl.workers.global_coordination.model_state import ROLLOUT_SCOPE, ModelState


def test_colocate_bundle_fractions() -> None:
    assert colocate_bundle_fractions({"colocate_validate_and_train": False}) == (1.0, 1.0, 0.0)
    assert colocate_bundle_fractions({"colocate_validate_and_train": True}) == pytest.approx((0.9, 1.0, 0.1))

    train, rollout, val = colocate_bundle_fractions(
        {"colocate_validate_and_train": True, "colocate_rollout_and_train": True}
    )
    assert (train, rollout, val) == pytest.approx((0.6, 0.3, 0.09))
    assert train + rollout + val <= 1.0
    assert 2 * train > 1.0
    assert train + 2 * rollout > 1.0
    assert train + rollout + 2 * val > 1.0

    with pytest.raises(ValueError, match="colocate_validate_and_train"):
        colocate_bundle_fractions({"colocate_validate_and_train": False, "colocate_rollout_and_train": True})

    with pytest.raises(ValueError, match="at most 1 GPU"):
        colocate_bundle_fractions(
            {
                "colocate_validate_and_train": True,
                "colocate_rollout_and_train": True,
                "colocate_train_fraction": 0.6,
                "colocate_rollout_fraction": 0.4,
                "colocate_validate_fraction": 0.1,
            }
        )


def test_validation_allows_direct_supply_colocation_and_rejects_elastic_spatial_mix() -> None:
    cfg = OmegaConf.create(
        {
            "psrl": {
                "ps_mode": "nixl_direct",
                "colocate_validate_and_train": True,
                "colocate_rollout_and_train": True,
                "lmcache": {"enable_p2p": False},
                "deployment": {"elastic": {"enable": False}},
            }
        }
    )
    validate_direct_supply_constraints(cfg)
    validate_colocate_rollout_and_train(cfg)

    cfg.psrl.deployment.elastic.enable = True
    with pytest.raises(ValueError, match="elastic"):
        validate_colocate_rollout_and_train(cfg)


def test_colocate_switch_order_invariants() -> None:
    direct = to_rollout_steps(has_ps_data_plane=False)
    check_order(direct, trainer_is_source=True)
    assert direct.index(Step.VALIDATE_WAKE_WEIGHTS) < direct.index(Step.VALIDATE_PUBLISH)
    assert direct.index(Step.VALIDATE_PUBLISH) < direct.index(Step.VALIDATE_PULL)
    assert direct.index(Step.VALIDATE_PULL) < direct.index(Step.TRAINER_OFFLOAD)
    assert direct.index(Step.TRAINER_OFFLOAD) < direct.index(Step.VALIDATE_WAKE_KV)
    assert direct.index(Step.VALIDATE_WAKE_KV) < direct.index(Step.VALIDATE_RESUME)

    ps = to_rollout_steps(has_ps_data_plane=True)
    check_order(ps, trainer_is_source=False)
    assert ps.index(Step.TRAINER_OFFLOAD) < ps.index(Step.VALIDATE_WAKE_ALL)

    # Reading the trainer after offloading it must fail under direct supply.
    with pytest.raises(ValueError, match="reads the trainer after"):
        check_order(ps, trainer_is_source=True)

    # Allocating KV cache while the trainer still occupies the GPU must fail.
    bad_kv = [
        Step.VALIDATE_WAKE_WEIGHTS,
        Step.VALIDATE_PUBLISH,
        Step.VALIDATE_PULL,
        Step.VALIDATE_WAKE_KV,
        Step.TRAINER_OFFLOAD,
        Step.VALIDATE_RESUME,
    ]
    with pytest.raises(ValueError, match="KV cache"):
        check_order(bad_kv, trainer_is_source=True)

    # Pulling before publishing addresses must fail.
    bad_pub = [
        Step.VALIDATE_WAKE_WEIGHTS,
        Step.VALIDATE_PULL,
        Step.VALIDATE_PUBLISH,
        Step.TRAINER_OFFLOAD,
        Step.VALIDATE_WAKE_KV,
        Step.VALIDATE_RESUME,
    ]
    with pytest.raises(ValueError, match="before its new addresses"):
        check_order(bad_pub, trainer_is_source=True)


def test_stage_policy_rules() -> None:
    direct = stage_policy(has_ps_data_plane=False, offload_optimizer=True, tms_pause=False)
    assert direct.preserve_weights is True
    assert direct.offload_optimizer is True
    assert direct.tms_pause is False

    ps = stage_policy(has_ps_data_plane=True, offload_optimizer=False, tms_pause=False)
    assert ps.preserve_weights is False
    assert ps.offload_optimizer is False

    # TMS pause must override offload_optimizer=False so fp32 masters are not discarded.
    tms = stage_policy(has_ps_data_plane=True, offload_optimizer=False, tms_pause=True)
    assert tms.preserve_weights is False
    assert tms.offload_optimizer is True
    assert tms.tms_pause is True


def test_replica_lifecycle_direct_supply_partial_wake() -> None:
    events: list[tuple] = []

    class _RemoteMethod:
        def __init__(self, fn):
            self._fn = fn

        async def remote(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    class _FakeServer:
        def __init__(self) -> None:
            self.asleep_tags = {"weights", "kv_cache"}
            self.nixl_wake_up = _RemoteMethod(self._nixl_wake_up)
            self.wake_up = _RemoteMethod(self._wake_up)
            self.weights_resident = _RemoteMethod(lambda: "weights" not in self.asleep_tags)
            self.pull_model_for_sync = _RemoteMethod(self._pull)

        def _nixl_wake_up(self, tags=None):
            woken = tags or ["weights", "kv_cache"]
            self.asleep_tags -= set(woken)
            events.append(("nixl_wake_up", tuple(woken)))

        def _wake_up(self, tags=None):
            woken = tags or ["weights", "kv_cache"]
            self.asleep_tags -= set(woken)
            events.append(("wake_up", tuple(woken)))

        def _pull(self, target_version, epoch=None, participants=None):
            events.append(("pull", target_version, epoch, tuple(participants or ())))
            return target_version

    class _FakeGateway:
        async def pause_replicas(self, model, replica_ids):
            events.append(("pause", tuple(replica_ids)))

        async def publish_versions(self, model, updates):
            events.append(("publish_versions", len(updates)))

        async def eligibility(self, model, replica_ids, active):
            events.append(("eligibility", tuple(replica_ids), active))

    server = _FakeServer()
    model = ModelState(ROLLOUT_SCOPE, "http://127.0.0.1:8000", True, "tcp://127.0.0.1:28000", None)
    model.ps_version = 7
    replica = SimpleNamespace(
        replica_rank=0,
        gateway_replica_id="val_0",
        tag="validate",
        data_parallel_size=1,
        world_size=1,
        _server_handle=server,
    )
    model.add_worker(replica, server, "val_0", 1, is_validate=True)
    model.replicas["val_0"].status = InstanceStatus.ASLEEP

    lifecycle = ReplicaLifecycle(_FakeGateway(), use_nixl=True, ps_mode="nixl_direct")

    async def _run():
        await lifecycle.wake_weights(model, model.instances("validate"))
        assert model.replicas["val_0"].status is InstanceStatus.UNKNOWN
        await lifecycle.pull_weights(model, model.instances("validate"))
        assert model.versions[("val_0", 0)] == 7
        await lifecycle.wake_kv_and_resume(model, model.instances("validate"))
        assert model.replicas["val_0"].status is InstanceStatus.AWAKEN

    asyncio.run(_run())
    assert events == [
        ("pause", ("val_0",)),
        ("nixl_wake_up", ("weights",)),
        ("pull", 7, 1, (0,)),
        ("publish_versions", 1),
        ("wake_up", ("kv_cache",)),
        ("eligibility", ("val_0",), True),
    ]
