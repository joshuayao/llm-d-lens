"""Guarded execution endpoints: plan/token checks, heartbeat and legacy behavior."""

from __future__ import annotations

import base64
import importlib
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.auth import routes as auth_routes
from llm_d_lens.auth.contracts import Principal
from llm_d_lens.auth.records import UserRecord
from llm_d_lens.cluster import execution, guard, registry
from llm_d_lens.cluster.evaluator import CapabilityReport, OperationReport
from llm_d_lens.cluster.operations import (
    ApplyOptions,
    Operation,
    OperationApply,
    OperationRequirement,
    OperationWait,
    SecretCopy,
)
from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.db.dao.user import UserDao
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.model_service.gateway_contracts import GatewayOperation
from llm_d_lens.model_service.gateway_ops import GatewayOpsService

_ORIGINAL_EXECUTE_LENS_OPERATION = execution.execute_lens_operation
_ORIGINAL_ENSURE_GATEWAYCLASS = execution._ensure_gatewayclass_ownership
LENS_NAMESPACE = "lens-system-test"
cluster_router = importlib.import_module("llm_d_lens.cluster.router")


def _cluster(name: str = "execution-api-cluster") -> registry.Cluster:
    return registry.create_cluster(name, "", "kubeconfig: {}", draft=True)


def _plan_data(**overrides) -> dict:
    data = {
        "lensNamespace": LENS_NAMESPACE,
        "gateway": {"provider": "gke", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
        "accelerators": [],
        "storage": {"kind": "none"},
        "hfTokenSecret": {"tokenSource": "create-secret", "secretNamespace": "lens-gateway"},
        "modelCache": {"enabled": False},
        "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
        "runtime": {"inotifyEnabled": False},
        "spec": {"replicas": 1},
    }
    data.update(overrides)
    return data


def _store_plan(client: TestClient, cluster: registry.Cluster, **overrides) -> dict:
    response = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=_plan_data(**overrides))
    assert response.status_code == 200, response.text
    return response.json()


def _report(**overrides) -> CapabilityReport:
    values = {
        "plan_hash": "plan-hash",
        "status": "sufficient",
        "sufficient": True,
        "identity": None,
        "checked_at": datetime(2026, 1, 1, tzinfo=UTC),
        "missing": [],
        "skipped": [],
    }
    values.update(overrides)
    return CapabilityReport(**values)


def _sufficient(monkeypatch) -> None:
    async def fake(_cluster_id, _plan, **kwargs):
        return _report(plan_hash=kwargs["plan_hash"])

    monkeypatch.setattr(guard, "evaluate_capabilities", fake)


def _store_plan_state(cluster: registry.Cluster, **overrides) -> guard.PlanState:
    from llm_d_lens.cluster.plan import normalize_plan, plan_hashes
    from llm_d_lens.db.dao.cluster import ClusterDao

    plan = normalize_plan(_plan_data(**overrides), cluster_id=cluster.id)
    hashes = plan_hashes(plan)
    assert ClusterDao().set_provisioning_plan(cluster.id, plan.model_dump(mode="json", by_alias=True)) is True
    return guard.PlanState(
        plan=plan,
        plan_hash=hashes.plan_hash,
        plan_version=hashes.plan_version,
        requires_resave=False,
    )


def _stored_state(cluster_id: str) -> guard.PlanState:
    state = guard.load_plan(cluster_id)
    assert state is not None
    return state


def _headers(plan_hash: str, token: str | None = None) -> dict[str, str]:
    headers = {"X-Lens-Plan-Hash": plan_hash}
    if token is not None:
        headers["X-Lens-Execution-Token"] = token
    return headers


def _operation_report(
    state,
    *,
    status: str = "ready",
    user_ids: tuple[str, ...] = (),
    admin_ids: tuple[str, ...] = (),
    blocked_ids: tuple[str, ...] = (),
    lens_ids: tuple[str, ...] = (),
    marker: dict | None = None,
) -> OperationReport:
    return OperationReport(
        plan_hash=state.plan_hash,
        plan_version=state.plan_version,
        status=status,
        sufficient=not admin_ids and not blocked_ids,
        checked_at=datetime.now(UTC),
        user_operations=[{"id": operation_id, "executor": "user"} for operation_id in user_ids],
        admin_operations=[{"id": operation_id, "executor": "admin"} for operation_id in admin_ids],
        lens_operations=[{"id": operation_id, "executor": "lens"} for operation_id in lens_ids],
        blocked_operations=[{"id": operation_id, "executor": "user"} for operation_id in blocked_ids],
        missing=[],
        marker=marker or {"namespace": "default", "name": "marker", "status": "missing", "verified": False},
    )


def _mock_plan_evaluation(monkeypatch, report: OperationReport) -> None:
    async def fake(_cluster, state, **_kwargs):
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=_cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, _cluster.id),
        )
        return operations, report

    monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", fake)


@pytest.fixture(autouse=True)
def _noop_lens_operations(monkeypatch):
    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_lens_operation", noop)


@pytest.fixture(autouse=True)
def _stub_gatewayclass_ownership(monkeypatch):
    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "_ensure_gatewayclass_ownership", noop)


@pytest.fixture(autouse=True)
def _absent_component_detections(monkeypatch):
    """Unit tests do not have a live cluster; treat components as not yet installed."""

    class _AbsentDetections(dict):
        def get(self, key, default=None):
            return super().get(key, {"state": "absent"})

    async def fake(_cluster, _state, **_kwargs):
        return _AbsentDetections()

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake)


@pytest.fixture(autouse=True)
def _isolate_draft_hf_token_storage(monkeypatch, tmp_path):
    from llm_d_lens.auth import master_key
    from llm_d_lens.cluster.settings import ClusterSettings

    monkeypatch.setattr(
        registry,
        "cluster_settings",
        ClusterSettings(
            session_directory=tmp_path / "clusters" / "cluster_sessions",
            namespace_prefix=registry.cluster_settings.namespace_prefix,
            data_directory=tmp_path / "clusters",
        ),
    )
    monkeypatch.setattr(master_key, "master_key_path", lambda: tmp_path / "master_key.json")


def test_cancel_endpoint_releases_the_run_for_an_immediate_restart():
    cluster = _cluster("cancel-release-cluster")

    with TestClient(app) as client:
        _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        cancelled = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/cancel",
            json={"token": token},
        )
        state = execution.state(cluster.id)
        again = client.post(f"/api/cluster/clusters/{cluster.id}/execution/cancel", json={})

    assert cancelled.status_code == 204, cancelled.text
    # The lock is fully cleared, not merely flagged, so the next run does not
    # wait for the five-minute heartbeat expiry.
    assert state == {
        "token": None,
        "started_at": None,
        "heartbeat_at": None,
        "cancel_requested": False,
    }
    assert again.status_code == 409, again.text
    assert again.json()["code"] == "execution_not_running"

    restart_token = execution.acquire(cluster.id)
    assert restart_token and restart_token != token
    execution.release(cluster.id, restart_token)


def test_cluster_detail_exposes_the_execution_ledger(monkeypatch):
    cluster = _cluster("detail-ledger-cluster")

    async def not_ready(_cluster):
        return False

    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        before = client.get(f"/api/cluster/clusters/{cluster.id}").json()

        token = execution.acquire(cluster.id)
        execution.mark_operation(cluster.id, token, "gateway.manifests", "user_done")
        mid = client.get(f"/api/cluster/clusters/{cluster.id}").json()

        assert execution.complete(cluster.id, token, plan_hash=stored["planHash"]) is True
        done = client.get(f"/api/cluster/clusters/{cluster.id}").json()

    assert before["executionOperations"] == {}
    assert before["executionCompletedAt"] is None
    assert before["executionCompletedPlanHash"] is None
    assert mid["executionOperations"] == {"gateway.manifests": "user_done"}
    assert mid["executionCompletedAt"] is None
    assert mid["executionCompletedPlanHash"] is None
    assert done["executionOperations"]["gateway.manifests"] == "user_done"
    assert isinstance(done["executionCompletedAt"], str)
    assert done["executionCompletedPlanHash"] == stored["planHash"]


def test_complete_requires_every_non_lens_operation_and_finalizes_atomically(monkeypatch):
    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    events: list[str] = []

    original_execute_lens = execution.execute_lens_operation

    async def _lens(*args, **kwargs):
        events.append("lens")
        return await original_execute_lens(*args, **kwargs)

    async def _reconcile(*_args, **_kwargs):
        events.append("reconcile")
        return

    monkeypatch.setattr(execution, "execute_lens_operation", _lens)
    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", _reconcile)
    cluster = _cluster("complete-cluster")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        lens = [operation for operation in operations if operation.executor == "lens"]
        token = execution.acquire(cluster.id)
        headers = _headers(stored["planHash"], token)

        missing_hash = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={"X-Lens-Execution-Token": token},
        )
        assert missing_hash.status_code == 409, missing_hash.text
        assert missing_hash.json()["code"] == "plan_missing"

        bad_token = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], "wrong-token"),
        )
        assert bad_token.status_code == 409, bad_token.text
        assert bad_token.json()["code"] == "execution_token_invalid"

        incomplete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=headers,
        )
        assert incomplete.status_code == 409, incomplete.text
        assert incomplete.json()["code"] == "execution_incomplete"
        assert set(incomplete.json()["missing_operations"]) == {operation.id for operation in non_lens}

        for operation in non_lens[:-1]:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        still_incomplete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=headers,
        )
        assert still_incomplete.status_code == 409, still_incomplete.text
        assert still_incomplete.json()["missing_operations"] == [non_lens[-1].id]

        assert execution.mark_operation(cluster.id, token, non_lens[-1].id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=headers,
        )

    assert completed.status_code == 204, completed.text
    assert execution.state(cluster.id)["token"] is None
    assert execution.is_completed(cluster.id, stored["planHash"]) is True
    assert registry.get_cluster(cluster.id).draft is False
    # Reconcile runs before the lens operations and once more after they
    # persist the discovered NodePort host, so the record keeps a reachable
    # host instead of the first (possibly unreachable) node IP.
    assert events.count("reconcile") >= 2
    assert events[-1] == "reconcile"
    recorded = execution.operations(cluster.id)
    assert all(recorded[operation.id] == "user_done" for operation in non_lens)
    assert all(recorded[operation.id] == "lens_done" for operation in lens)


def test_new_run_cannot_reuse_the_previous_operation_ledger(monkeypatch):
    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    cluster = _cluster("new-run-ledger-cluster")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        token = execution.acquire(cluster.id)
        for operation in non_lens:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        first = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )
        assert first.status_code == 204, first.text
        assert registry.get_cluster(cluster.id).draft is False

        new_token = execution.acquire(cluster.id)
        assert execution.operations(cluster.id) == {}
        second = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], new_token),
        )

    assert second.status_code == 409, second.text
    assert second.json()["code"] == "cluster_not_draft"
    assert execution.operations(cluster.id) == {}


def test_create_and_patch_do_not_install_gateway_or_apply_inotify(monkeypatch, tmp_path):
    from llm_d_lens.cluster import sessions
    from llm_d_lens.cluster.settings import ClusterSettings

    settings = ClusterSettings(tmp_path / "sessions", "llm-d-bench-", tmp_path)
    monkeypatch.setattr("llm_d_lens.cluster.registry.cluster_settings", settings)
    monkeypatch.setattr(sessions, "_SESSION_DIRECTORY", settings.session_directory)

    async def not_ready(_cluster):
        return False

    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)
    calls: list[str] = []

    async def install(_service, *_args, **_kwargs):
        calls.append("install")
        return GatewayOperation(kind="install-gateway", cluster_id="x", status="succeeded")

    async def apply_inotify(_service, *_args, **_kwargs):
        calls.append("inotify")
        return GatewayOperation(kind="node-sysctl", cluster_id="x", status="succeeded")

    monkeypatch.setattr(GatewayOpsService, "install_inference_gateway", install)
    monkeypatch.setattr(GatewayOpsService, "apply_node_inotify_limit", apply_inotify)

    with TestClient(app) as client:
        created = client.post(
            "/api/cluster/clusters",
            data={
                "name": "no-side-effects-cluster",
                "draft": "true",
                "gatewayProvider": "istio",
                "inotifyMaxUserInstances": "4096",
            },
            files={
                "file": (
                    "kubeconfig.yaml",
                    b"apiVersion: v1\nkind: Config\nclusters:\n- name: target\n  cluster:\n    server: https://10.0.0.1:6443\n",
                    "application/yaml",
                )
            },
        )
        assert created.status_code == 201, created.text
        cluster_id = created.json()["cluster"]["id"]
        patched = client.patch(
            f"/api/cluster/clusters/{cluster_id}",
            json={"inotifyMaxUserInstances": 8192, "description": "edited"},
        )

    assert patched.status_code == 200, patched.text
    assert calls == []


def test_patch_never_finalizes_and_complete_sets_draft_false(monkeypatch):
    cluster = _cluster("finalize-cluster")

    async def not_ready(_cluster):
        return False

    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        blocked = client.patch(f"/api/cluster/clusters/{cluster.id}", json={"draft": False})
        assert blocked.status_code == 400, blocked.text
        assert blocked.json()["code"] == "draft_update_forbidden"
        assert registry.get_cluster(cluster.id).draft is True

        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        finalized = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert finalized.status_code == 204, finalized.text
    assert registry.get_cluster(cluster.id).draft is False


def test_active_cluster_rejects_plan_change(monkeypatch):
    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    cluster = _cluster("plan-change-cluster")

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        token = execution.acquire(cluster.id)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )
        changed = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 2}),
        )

    assert completed.status_code == 204, completed.text
    assert changed.status_code == 409, changed.text
    assert changed.json()["code"] == "cluster_not_draft"
    assert registry.get_cluster(cluster.id).draft is False


def test_patch_rejects_draft_without_a_plan(monkeypatch):
    cluster = _cluster("finalize-legacy-cluster")

    async def not_ready(_cluster):
        return False

    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)

    with TestClient(app) as client:
        finalized = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"draft": False},
        )

    assert finalized.status_code == 400, finalized.text
    assert finalized.json()["code"] == "draft_update_forbidden"
    assert registry.get_cluster(cluster.id).draft is True


def test_route_registry_covers_the_new_execution_routes():
    assert auth_routes.validate_route_registry(app) == []


def test_post_creation_always_starts_as_draft():
    with TestClient(app) as client:
        created = client.post(
            "/api/cluster/clusters",
            data={"name": "always-draft-cluster"},
            files={
                "file": (
                    "kubeconfig.yaml",
                    b"apiVersion: v1\nkind: Config\nclusters:\n- name: target\n  cluster:\n    server: https://10.0.0.1:6443\n",
                    "application/yaml",
                )
            },
        )
        rejected = client.post(
            "/api/cluster/clusters",
            data={"name": "reject-active-cluster", "draft": "false"},
            files={
                "file": (
                    "kubeconfig.yaml",
                    b"apiVersion: v1\nkind: Config\nclusters:\n- name: target\n  cluster:\n    server: https://10.0.0.1:6443\n",
                    "application/yaml",
                )
            },
        )

    assert created.status_code == 201, created.text
    assert created.json()["cluster"]["draft"] is True
    assert rejected.status_code == 400, rejected.text
    assert rejected.json()["code"] == "draft_creation_forbidden"


def test_execute_user_operation_returns_token_and_records_user_done(monkeypatch):
    cluster = _cluster("execute-user-cluster")
    calls: list[tuple[str, dict]] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        calls.append((operation.id, dict(secret_values or {})))
        return

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "gateway.manifests"
    assert body["status"] == "user_done"
    assert body["token"]
    assert response.headers["X-Lens-Execution-Token"] == body["token"]
    assert execution.operations(cluster.id) == {"gateway.manifests": "user_done"}
    assert calls == [("gateway.manifests", {})]


def test_async_execute_returns_202_and_progress_carries_the_result(monkeypatch):
    cluster = _cluster("execute-async-cluster")

    async def fake_execute(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"]),
        )

    assert started.status_code == 202, started.text
    assert started.json()["status"] == "running"
    body = progress.json()
    assert body["status"] == "succeeded"
    assert body["error"] is None
    assert body["result"]["operationId"] == "gateway.manifests"
    assert body["result"]["status"] == "user_done"
    assert body["result"]["token"]
    assert body["operations"][0]["state"] == "done"
    assert execution.operations(cluster.id) == {"gateway.manifests": "user_done"}
    assert cluster.id not in cluster_router._busy_clusters


def test_async_execute_holds_the_busy_flag_until_the_terminal_record(monkeypatch):
    cluster = _cluster("execute-async-busy-order-cluster")
    seen: dict[str, bool] = {}
    original_update = cluster_router._completion_progress_update

    def observed_update(cluster_id, *, status=None, **kwargs):
        if status == "succeeded":
            seen["busy_at_terminal"] = cluster_id in cluster_router._busy_clusters
        return original_update(cluster_id, status=status, **kwargs)

    async def fake_execute(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    monkeypatch.setattr(cluster_router, "_completion_progress_update", observed_update)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )

    assert seen["busy_at_terminal"] is True
    assert cluster.id not in cluster_router._busy_clusters


def test_async_execute_failure_surfaces_the_error_and_releases_the_busy_flag(monkeypatch):
    cluster = _cluster("execute-async-failure-cluster")

    async def fail_execute(*_args, **_kwargs):
        raise execution.OperationExecutionError(
            "pull failed",
            status_code=504,
            code="operation_failed",
        )

    monkeypatch.setattr(execution, "execute_user_operation", fail_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"]),
        )

    assert started.status_code == 202, started.text
    body = progress.json()
    assert body["status"] == "failed"
    assert body["error"]["code"] == "operation_failed"
    assert body["error"]["status"] == 504
    assert body["result"] is None
    assert execution.operations(cluster.id) == {"gateway.manifests": "failed"}
    assert cluster.id not in cluster_router._busy_clusters


def test_async_execute_resets_a_stale_terminal_progress_record(monkeypatch):
    cluster = _cluster("execute-async-reset-cluster")
    observed: dict[str, object] = {}

    async def observe_execute(*_args, **_kwargs):
        record = cluster_router._COMPLETION_PROGRESS[cluster.id]
        observed["status"] = record["status"]
        observed["error"] = record["error"]

    monkeypatch.setattr(execution, "execute_user_operation", observe_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        cluster_router._COMPLETION_PROGRESS[cluster.id] = {
            "status": "failed",
            "phase": "done",
            "detail": "old failure",
            "operations": [],
            "startedAt": "2026-01-01T00:00:00+00:00",
            "updatedAt": "2026-01-01T00:00:00+00:00",
            "error": {"code": "old_failure"},
            "result": {"operationId": "old"},
        }
        client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"]),
        )

    assert observed == {"status": "running", "error": None}
    body = progress.json()
    assert body["status"] == "succeeded"
    assert body["error"] is None
    assert body["result"]["operationId"] == "gateway.manifests"


def test_progress_run_token_is_owner_only_and_read_once(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster("progress-owner-cluster")
    cluster_router._COMPLETION_PROGRESS[cluster.id] = {
        "status": "succeeded",
        "phase": "done",
        "detail": "Operation complete",
        "operations": [{"id": "gateway.manifests", "title": "Gateway", "state": "done"}],
        "startedAt": datetime.now(UTC).isoformat(),
        "updatedAt": datetime.now(UTC).isoformat(),
        "error": None,
        "result": {"operationId": "gateway.manifests", "status": "user_done", "token": "run-token", "result": {}},
        "ownerUserId": "user-a",
    }
    monkeypatch.setattr(cluster_router, "require_cluster_or_owner_access", lambda *_args, **_kwargs: None)
    try:
        with TestClient(app) as client:
            monkeypatch.setattr(
                cluster_router,
                "current_principal",
                lambda _request: SimpleNamespace(user_id="user-b"),
            )
            other = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
            monkeypatch.setattr(
                cluster_router,
                "current_principal",
                lambda _request: SimpleNamespace(user_id="user-a"),
            )
            first = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
            second = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
    finally:
        cluster_router._COMPLETION_PROGRESS.pop(cluster.id, None)

    assert other.status_code == 200, other.text
    assert other.json()["result"]["token"] is None
    assert first.json()["result"]["token"] == "run-token"  # noqa: S105  # noqa: S105
    assert second.json()["result"]["token"] is None


def _terminal_progress_record(  # noqa: S107 - test run token
    cluster_id: str,
    *,
    owner_user_id: str | None,
    token: str = "run-token",  # noqa: S107 - test run token
) -> None:
    now = datetime.now(UTC).isoformat()
    cluster_router._COMPLETION_PROGRESS[cluster_id] = {
        "status": "succeeded",
        "phase": "done",
        "detail": "Operation complete",
        "operations": [{"id": "gateway.manifests", "title": "Gateway", "state": "done"}],
        "startedAt": now,
        "updatedAt": now,
        "error": None,
        "result": {"operationId": "gateway.manifests", "status": "user_done", "token": token, "result": {}},
        "ownerUserId": owner_user_id,
    }


def test_progress_token_is_readable_once_without_auth(monkeypatch):
    cluster = _cluster("progress-no-auth-cluster")
    _terminal_progress_record(cluster.id, owner_user_id=None)
    monkeypatch.setattr(cluster_router, "require_cluster_or_owner_access", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cluster_router, "current_principal", lambda _request: None)
    try:
        with TestClient(app) as client:
            first = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
            second = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
    finally:
        cluster_router._COMPLETION_PROGRESS.pop(cluster.id, None)

    assert first.json()["result"]["token"] == "run-token"  # noqa: S105
    assert second.json()["result"]["token"] is None


def test_authenticated_user_cannot_read_a_none_owner_token(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster("progress-none-owner-authenticated-cluster")
    _terminal_progress_record(cluster.id, owner_user_id=None)
    monkeypatch.setattr(cluster_router, "require_cluster_or_owner_access", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: SimpleNamespace(user_id="user-b"),
    )
    try:
        with TestClient(app) as client:
            response = client.get(
                f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
                headers=_headers("plan-hash"),
            )
    finally:
        cluster_router._COMPLETION_PROGRESS.pop(cluster.id, None)

    assert response.json()["result"]["token"] is None


def test_new_run_resets_a_stale_progress_owner():
    cluster = _cluster("progress-stale-owner-cluster")
    _terminal_progress_record(cluster.id, owner_user_id="old-user", token="old-token")  # noqa: S106
    try:
        record = cluster_router._completion_progress_update(
            cluster.id,
            status="running",
            owner_user_id=None,
        )
        assert record["ownerUserId"] is None
    finally:
        cluster_router._COMPLETION_PROGRESS.pop(cluster.id, None)


def test_terminal_progress_record_expires_after_the_ttl():
    cluster = _cluster("progress-expiry-cluster")
    old = (datetime.now(UTC) - timedelta(seconds=cluster_router._PROGRESS_TERMINAL_TTL_SECONDS + 1)).isoformat()
    cluster_router._COMPLETION_PROGRESS[cluster.id] = {
        "status": "succeeded",
        "phase": "done",
        "detail": "Operation complete",
        "operations": [],
        "startedAt": old,
        "updatedAt": old,
        "error": None,
        "result": {"operationId": "gateway.manifests", "status": "user_done", "token": "run-token"},
        "ownerUserId": "user-a",
    }

    assert cluster_router._completion_progress_snapshot(cluster.id) is None
    assert cluster.id not in cluster_router._COMPLETION_PROGRESS


def test_user_owned_secret_403_is_blocked_not_admin(monkeypatch):
    cluster = _cluster("execute-secret-403")

    async def forbidden(*_args, **_kwargs):
        raise execution.OperationPermissionError("cache.hf-secret")

    monkeypatch.setattr(execution, "execute_user_operation", forbidden)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("cache.hf-secret",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
            json={"secretValues": {"HF_TOKEN": "secret"}},  # noqa: S105 - test fixture
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "operation_blocked"
    assert "adminOperations" not in response.json()
    assert response.json()["blockedOperations"][0]["id"] == "cache.hf-secret"
    assert response.json()["missing"]
    assert response.headers["X-Lens-Execution-Token"]
    assert execution.operations(cluster.id) == {"cache.hf-secret": "failed"}


def test_execute_reuses_token_and_rejects_stale_plan(monkeypatch):
    cluster = _cluster("execute-token-cluster")

    async def fake_execute(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))

        missing_plan = client.post(f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute")
        assert missing_plan.status_code == 409, missing_plan.text
        assert missing_plan.json()["code"] == "plan_missing"

        first = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        token = first.json()["token"]
        second = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"], token),
        )
        stale = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers("different-plan-hash", token),
        )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.json()["token"] == token
    assert stale.status_code == 409, stale.text
    assert stale.json()["code"] == "permission_check_stale"


def test_execute_admin_blocked_and_lens_operations_are_rejected(monkeypatch):
    cluster = _cluster("execute-classification-cluster")
    cases = [
        ({"admin_ids": ("gateway.manifests",)}, "admin_operation_required"),
        ({"blocked_ids": ("gateway.manifests",)}, "operation_blocked"),
        ({"lens_ids": ("gateway.manifests",)}, "admin_operation_required"),
    ]

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        for overrides, code in cases:
            status = "blocked" if overrides.get("blocked_ids") else "admin_required"
            _mock_plan_evaluation(monkeypatch, _operation_report(state, status=status, **overrides))
            response = client.post(
                f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
                headers=_headers(stored["planHash"]),
            )
            assert response.status_code == 409, response.text
            assert response.json()["code"] == code
            assert execution.state(cluster.id)["token"] is None


def test_execute_waits_for_admin_handoff_before_user_operation(monkeypatch):
    cluster = _cluster("execute-admin-gate-cluster")

    async def fake_execute(*_args, **_kwargs):
        raise AssertionError("user operation must not run before admin handoff")

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
            ),
        )
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_handoff_incomplete"
    assert response.json()["remainingOperations"] == ["hf-secret.namespace", "cache.hf-secret"]
    assert execution.state(cluster.id)["token"] is None


def test_execute_rejects_and_injects_secret_values(monkeypatch):
    cluster = _cluster("execute-secret-cluster")
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        captured.append(dict(secret_values or {}))

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        rejected = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
            json={"secretValues": {"HF_TOKEN": "top-secret"}},
        )
        assert rejected.status_code == 400, rejected.text
        assert rejected.json()["code"] == "user_secret_not_allowed"

        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("cache.hf-secret",)))
        accepted = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
            json={"secretValues": {"HF_TOKEN": "top-secret"}},
        )

    assert accepted.status_code == 200, accepted.text
    assert captured == [{"HF_TOKEN": "top-secret"}]
    assert execution.operations(cluster.id) == {"cache.hf-secret": "user_done"}


def test_execute_maps_permission_401_and_wait_failures(monkeypatch):
    cluster = _cluster("execute-errors-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))

        async def forbidden(*_args, **_kwargs):
            raise execution.OperationPermissionError("gateway.manifests")

        monkeypatch.setattr(execution, "execute_user_operation", forbidden)
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["code"] == "kubernetes_permission_denied"
        assert denied.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
        assert "forbidden" not in (denied.json()["detail"] or "").lower()
        denied_token = denied.headers["X-Lens-Execution-Token"]
        execution.release(cluster.id, denied_token)
        ClusterDao().set_execution_operations(cluster.id, {})

        async def unauthorized(*_args, **_kwargs):
            raise execution.OperationUnauthorizedError("gateway.manifests")

        monkeypatch.setattr(execution, "execute_user_operation", unauthorized)
        unauthorized_response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        assert unauthorized_response.status_code == 401, unauthorized_response.text
        assert unauthorized_response.json()["code"] == "kubeconfig_unauthorized"

        async def wait_failed(*_args, **_kwargs):
            raise execution.OperationWaitFailedError("gateway.manifests", "rollout")

        monkeypatch.setattr(execution, "execute_user_operation", wait_failed)
        wait_response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        assert wait_response.status_code == 504, wait_response.text
        assert wait_response.json()["code"] == "operation_wait_failed"


def test_execute_permission_denied_survives_a_failing_fresh_replan(monkeypatch):
    """The 403 body still renders when the fresh replan raises.

    The replan after a denied operation is best effort. Its fallback branch used
    to leave ``fresh_statuses`` unbound, turning the intended permission error
    into an ``UnboundLocalError`` 500.
    """
    cluster = _cluster("execute-denied-fresh-replan")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        report = _operation_report(state, user_ids=("gateway.manifests",))
        calls = {"count": 0}

        async def barely_works(_cluster, _state, **_kwargs):
            calls["count"] += 1
            if calls["count"] > 1:
                raise RuntimeError("fresh evaluation unavailable")
            operations = cluster_router.build_operations(
                _state.plan,
                cluster_id=_cluster.id,
                storage_volume=cluster_router._plan_storage_volume(_state.plan, _cluster.id),
            )
            return operations, report

        monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", barely_works)

        async def forbidden(*_args, **_kwargs):
            raise execution.OperationPermissionError("gateway.manifests")

        monkeypatch.setattr(execution, "execute_user_operation", forbidden)
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert calls["count"] == 2, "the denied path must replan exactly once"
    assert denied.status_code == 403, denied.text
    body = denied.json()
    assert body["code"] == "kubernetes_permission_denied"
    assert "gateway.manifests" in body["adminOperations"]


def test_complete_lens_failure_keeps_token_and_does_not_finalize(monkeypatch):
    cluster = _cluster("complete-lens-failure-cluster")

    async def failing_lens(*_args, **_kwargs):
        raise execution.OperationExecutionError("lens failed")

    monkeypatch.setattr(execution, "execute_lens_operation", failing_lens)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 504, response.text
    assert response.json()["code"] == "lens_operation_failed"
    assert execution.state(cluster.id)["token"] == token
    assert registry.get_cluster(cluster.id).draft is True


def test_complete_lens_permission_error_returns_403_clears_cache_and_keeps_token(monkeypatch):
    cluster = _cluster("complete-lens-403-cluster")
    cache_clears: list[bool] = []
    original_clear = cluster_router.clear_capability_cache

    def spy_clear() -> None:
        cache_clears.append(True)
        original_clear()

    async def forbidden_lens(_cluster_id, _plan, operation, **_kwargs):
        if operation.id == "cluster.pool":
            return
        raise execution.OperationPermissionError("gateway.exposure")

    monkeypatch.setattr(cluster_router, "clear_capability_cache", spy_clear)
    monkeypatch.setattr(execution, "execute_lens_operation", forbidden_lens)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "kubernetes_permission_denied"
    assert response.json()["operationId"] == "gateway.exposure"
    assert response.json()["planHash"] == stored["planHash"]
    assert cache_clears == [True]
    assert execution.state(cluster.id)["token"] == token
    assert registry.get_cluster(cluster.id).draft is True


def test_complete_lens_unauthorized_returns_401(monkeypatch):
    cluster = _cluster("complete-lens-401-cluster")

    async def unauthorized_lens(_cluster_id, _plan, operation, **_kwargs):
        if operation.id == "cluster.pool":
            return
        raise execution.OperationUnauthorizedError("gateway.exposure")

    monkeypatch.setattr(execution, "execute_lens_operation", unauthorized_lens)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 401, response.text
    assert response.json()["code"] == "kubeconfig_unauthorized"


@pytest.mark.parametrize(
    ("message", "expected_exc"),
    [
        ("pods is forbidden: User cannot create resource", execution.OperationPermissionError),
        ("Unauthorized", execution.OperationUnauthorizedError),
        ("error: You must be logged in to the server (Unauthorized)", execution.OperationUnauthorizedError),
        ("connection refused", execution.OperationExecutionError),
    ],
)
def test_execute_lens_gateway_exposure_maps_auth_and_other_errors(monkeypatch, message, expected_exc):
    import asyncio

    from llm_d_lens.model_service.gateway_ops import GatewayOpsError

    cluster = _cluster(f"lens-exposure-map-{expected_exc.__name__}")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "gke", "namespace": LENS_NAMESPACE, "name": "lens-gateway", "port": 30080},
    )
    operation = next(
        op
        for op in cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        if op.id == "gateway.exposure"
    )
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    async def fail(*_args, **_kwargs):
        raise GatewayOpsError(message)

    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", fail)
    with pytest.raises(expected_exc) as exc_info:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, operation))
    assert exc_info.value.operation_id == "gateway.exposure"


def test_execute_lens_rejects_removed_gateway_authz_action(monkeypatch):
    import asyncio

    cluster = _cluster("lens-removed-authz")
    state = _store_plan_state(cluster)
    removed = _custom_operation(
        "gateway.authz",
        apply=OperationApply(kind="lens", namespace=LENS_NAMESPACE),
    )
    removed = removed.__class__(**{**removed.__dict__, "executor": "lens", "lens_action": "gateway-authz"})
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    with pytest.raises(execution.OperationExecutionError) as exc_info:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, removed))
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "operation_invalid"


def test_execute_lens_applies_gateway_authz_with_runtime_gateway_uid(monkeypatch):
    import asyncio

    from llm_d_lens.infrastructure.network import hostinfo

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    cluster = _cluster("lens-gateway-authz")
    state = _store_plan_state(
        cluster,
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
    )
    operations = cluster_router.build_operations(
        state.plan,
        cluster_id=cluster.id,
        storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
    )
    authz = next(operation for operation in operations if operation.id == "gateway.authz")
    assert authz.lens_action is None
    assert authz.lens_fallback is True

    class _Runner:
        def __init__(self):
            self.calls = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            self.calls.append({"argv": tuple(argv), "input": input})
            if tuple(argv[:3]) == ("kubectl", "get", "gateway"):
                return CommandResult(tuple(argv), 0, "gateway-uid-123", "")
            return CommandResult(tuple(argv), 0, "", "")

    runner = _Runner()
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)
    asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, authz, runner=runner))

    applies = [call for call in runner.calls if call["argv"][:2] == ("kubectl", "apply")]
    assert applies
    assert "gateway-uid-123" in applies[-1]["input"]
    assert "__LENS_GATEWAY_UID__" not in applies[-1]["input"]


def test_execute_lens_names_the_operation_when_no_handler_is_registered(monkeypatch):
    import asyncio

    cluster = _cluster("lens-no-handler")
    state = _store_plan_state(cluster)
    operation = _custom_operation(
        "gateway.authz",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "x"}},),
        ),
    )
    operation = operation.__class__(**{**operation.__dict__, "executor": "lens", "lens_action": None})
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    with pytest.raises(execution.OperationExecutionError) as exc_info:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, operation))
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "operation_invalid"
    assert "gateway.authz" in exc_info.value.message
    assert "no implementation" in exc_info.value.message


def test_execute_lens_model_cache_jobs_maps_not_found_and_job_errors(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.model_cache import jobs as model_cache_jobs
    from llm_d_lens.model_cache import service as model_cache_service
    from llm_d_lens.storage import service as storage_service

    cluster = _cluster("lens-model-cache-errors")
    state = _store_plan_state(
        cluster,
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        modelCache={
            "enabled": True,
            "entryId": "entry-1",
            "repoId": "org/model",
            "revision": "main",
            "storageVolumeRef": "local-cache",
        },
    )
    op = _custom_operation("model-cache.job", apply=OperationApply(kind="lens", namespace="llm-d-bench-storage"))
    op = op.__class__(**{**op.__dict__, "executor": "lens", "lens_action": "model-cache-jobs"})
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    class _MissingCache:
        async def get(self, entry_id):
            raise model_cache_service.ModelCacheNotFoundError(f"missing {entry_id}")

    monkeypatch.setattr(model_cache_service, "default_service", lambda: _MissingCache())
    with pytest.raises(execution.OperationExecutionError) as missing_exc:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))
    assert missing_exc.value.status_code == 409
    assert missing_exc.value.code == "operation_invalid"
    assert missing_exc.value.operation_id == "model-cache.job"

    class _PresentCache:
        async def get(self, _entry_id):
            return SimpleNamespace(storage_volume_id="vol-1")

    monkeypatch.setattr(model_cache_service, "default_service", lambda: _PresentCache())
    monkeypatch.setattr(storage_service, "default_service", lambda: SimpleNamespace(get=lambda _vid: SimpleNamespace()))

    for err_msg, exc_cls in [
        ("secrets is forbidden", execution.OperationPermissionError),
        ("Unauthorized", execution.OperationUnauthorizedError),
        ("must be logged in", execution.OperationUnauthorizedError),
        ("kubectl apply failed", execution.OperationExecutionError),
    ]:

        async def fail_start(_entry, *, volume, _msg=err_msg):
            raise model_cache_jobs.ModelCacheJobError(_msg)

        monkeypatch.setattr(model_cache_jobs, "start_download", fail_start)
        with pytest.raises(exc_cls) as job_exc:
            asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))
        assert job_exc.value.operation_id == "model-cache.job"


class _OperationRunner:
    """Fake command runner that records argv/stdin and answers selected probes."""

    def __init__(self, *, namespace_exists=False, secret_value="secret-token"):  # noqa: S107 - test fixture
        self.calls: list[dict] = []
        self.namespace_exists = namespace_exists
        self.secret_value = secret_value

    async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
        self.calls.append({"argv": tuple(argv), "input": input, "timeout": timeout})
        if tuple(argv[:3]) == ("kubectl", "get", "namespace"):
            return CommandResult(tuple(argv), 0 if self.namespace_exists else 1, "", "")
        if tuple(argv[:3]) == ("kubectl", "get", "secret"):
            payload = {"data": {"HF_TOKEN": base64.b64encode(self.secret_value.encode()).decode()}}
            return CommandResult(tuple(argv), 0, json.dumps(payload), "")
        return CommandResult(tuple(argv), 0, "", "")


def _custom_operation(operation_id: str, *, apply: OperationApply) -> Operation:
    return Operation(
        id=operation_id,
        step="custom",
        title=operation_id,
        scope="namespace",
        namespace=apply.namespace,
        apply=apply,
        requirement=OperationRequirement(checks=()),
    )


def test_executor_create_if_absent_skips_existing_namespace(monkeypatch):
    import yaml

    cluster = _cluster("executor-existing-namespace")
    manifest = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "team-a"}}
    operation = _custom_operation(
        "namespace.op",
        apply=OperationApply(kind="manifests", manifests=(manifest,), namespace="team-a", create_if_absent=True),
    )
    runner = _OperationRunner(namespace_exists=True)

    import asyncio

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=runner))

    assert [call["argv"][:3] for call in runner.calls] == [("kubectl", "get", "namespace")]
    assert yaml.safe_load(manifest["metadata"]["name"]) == "team-a"
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["namespaces"]["team-a"]["createdByLens"] is False


def test_executor_skips_detected_existing_namespace_and_records_reuse():
    import asyncio
    from dataclasses import replace

    cluster = _cluster("executor-detected-existing-namespace")
    manifest = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "team-b"}}
    operation = _custom_operation(
        "namespace.op",
        apply=OperationApply(kind="manifests", manifests=(manifest,), namespace="team-b", create_if_absent=True),
    )
    operation = replace(operation, component_key="namespace:team-b")
    runner = _OperationRunner(namespace_exists=True)

    asyncio.run(
        execution.execute_user_operation(
            cluster.id,
            operation,
            runner=runner,
            detections={"namespace:team-b": {"state": "skipped-existing"}},
        )
    )

    assert runner.calls == []
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["namespaces"]["team-b"]["createdByLens"] is False


def test_executor_create_if_absent_applies_when_namespace_is_missing():
    import asyncio

    cluster = _cluster("executor-missing-namespace")
    manifest = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "team-a"}}
    operation = _custom_operation(
        "namespace.op",
        apply=OperationApply(kind="manifests", manifests=(manifest,), namespace="team-a", create_if_absent=True),
    )
    runner = _OperationRunner(namespace_exists=False)

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=runner))

    assert len(runner.calls) == 2
    assert runner.calls[0]["argv"][:3] == ("kubectl", "get", "namespace")
    assert runner.calls[1]["argv"][:2] == ("kubectl", "apply")


def test_executor_records_only_crds_absent_before_the_install_step():
    import asyncio
    from dataclasses import replace

    cluster = _cluster("executor-crd-creation-record")
    crd = {
        "apiVersion": "apiextensions.k8s.io/v1",
        "kind": "CustomResourceDefinition",
        "metadata": {"name": "widgets.example.com"},
        "spec": {"group": "example.com", "names": {"kind": "Widget", "plural": "widgets"}, "scope": "Namespaced"},
    }
    operation = replace(
        _custom_operation(
            "crd.install",
            apply=OperationApply(kind="manifests", manifests=(crd,)),
        ),
        component_key="gateway:test",
    )

    class _Runner:
        def __init__(self):
            self.crd_reads = 0

        async def run(self, argv, *, input=None, timeout=None):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "crd"]:
                self.crd_reads += 1
                if self.crd_reads == 1:
                    return CommandResult(tuple(cmd), 0, "", "")
                return CommandResult(
                    tuple(cmd),
                    0,
                    "customresourcedefinition.apiextensions.k8s.io/widgets.example.com\n",
                    "",
                )
            return CommandResult(tuple(cmd), 0, "", "")

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=_Runner()))

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["crdsCreated"]["gateway:test"] == ["widgets.example.com"]
    assert stored["authoritative"]["gateway:test"]["state"] == "installed"


def test_crd_creation_is_recorded_before_a_later_wait_fails():
    import asyncio
    from dataclasses import replace

    cluster = _cluster("executor-crd-wait-failure")
    operation = replace(
        _custom_operation(
            "accelerator.nfd",
            apply=OperationApply(
                kind="command",
                argv=("bash", "-s"),
                wait=(OperationWait(kind="crd-established", target="crd/widgets.example.com", timeout_seconds=1),),
            ),
        ),
        component_key="nfd",
    )

    class _Runner:
        def __init__(self):
            self.crd_reads = 0

        async def run(self, argv, *, input=None, timeout=None):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "crd"]:
                self.crd_reads += 1
                if self.crd_reads == 1:
                    return CommandResult(tuple(cmd), 0, "", "")
                return CommandResult(
                    tuple(cmd),
                    0,
                    "customresourcedefinition.apiextensions.k8s.io/widgets.example.com\n",
                    "",
                )
            if cmd[:2] == ["kubectl", "wait"]:
                return CommandResult(tuple(cmd), 1, "", "timed out")
            return CommandResult(tuple(cmd), 0, "", "")

    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=_Runner()))

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["crdsCreated"]["nfd"] == ["widgets.example.com"]


def test_declared_crd_set_excludes_an_unrelated_concurrent_crd():
    import asyncio
    from dataclasses import replace

    cluster = _cluster("executor-crd-declared-filter")
    crd = {
        "apiVersion": "apiextensions.k8s.io/v1",
        "kind": "CustomResourceDefinition",
        "metadata": {"name": "widgets.example.com"},
        "spec": {"group": "example.com", "names": {"kind": "Widget", "plural": "widgets"}, "scope": "Namespaced"},
    }
    operation = replace(
        _custom_operation("crd.install", apply=OperationApply(kind="manifests", manifests=(crd,))),
        component_key="gateway:test",
    )

    class _Runner:
        def __init__(self):
            self.crd_reads = 0

        async def run(self, argv, *, input=None, timeout=None):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "crd"]:
                self.crd_reads += 1
                if self.crd_reads == 1:
                    return CommandResult(tuple(cmd), 0, "", "")
                return CommandResult(
                    tuple(cmd),
                    0,
                    "customresourcedefinition.apiextensions.k8s.io/widgets.example.com\n"
                    "customresourcedefinition.apiextensions.k8s.io/other.example.com\n",
                    "",
                )
            return CommandResult(tuple(cmd), 0, "", "")

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=_Runner()))

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["crdsCreated"]["gateway:test"] == ["widgets.example.com"]
    assert "other.example.com" not in stored["crdsCreated"]["gateway:test"]


def test_crd_recording_does_not_mark_a_non_final_component_installed():
    from types import SimpleNamespace

    cluster = _cluster("executor-crd-non-final")
    operation = SimpleNamespace(
        id="lws.crds",
        component_key="lws",
        namespace=None,
    )

    execution._record_created_crds(
        cluster.id,
        operation,
        {"leaderworkersets.leaderworkerset.x-k8s.io"},
    )

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert stored["crdsCreated"]["lws"] == ["leaderworkersets.leaderworkerset.x-k8s.io"]
    assert "lws" not in stored.get("authoritative", {})


@pytest.mark.asyncio
async def test_execute_user_operation_applies_outdated_crds_and_records_verified_metadata():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-outdated-crds")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-inference-gateway"},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.crds"
    )
    spec = next(
        spec
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "gateway.crds"
    )
    pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
    first_pinned = next(str(version) for _, version in spec.crd_versions if version is not None)
    bundles = {
        bundle: {
            "version": "v1.0.0",
            "requiredVersion": pinned[next(name for name in names if name in pinned)],
            "status": "older",
        }
        for bundle, names in spec.crd_bundles
    }
    outdated = {
        "state": component_detection.COMPONENT_STATE_OUTDATED,
        "action": "upgrade",
        "version": "v1.0.0",
        "namespace": LENS_NAMESPACE,
        "metadata": {
            "versionVerified": False,
            "versionSource": "crd-annotation",
            "crdVersions": dict.fromkeys(pinned, "v1.0.0"),
            "requiredCrdVersions": pinned,
            "bundles": bundles,
        },
    }
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _stored: {
            "cache": {
                "planHash": state.plan_hash,
                "components": {"gateway.crds": outdated},
            }
        },
    )

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"gateway.crds": outdated})

    apply_call = next(call for call in runner.calls if call[:2] == ("kubectl", "apply"))
    assert list(apply_call) == list(operation.apply.argv)
    wait_calls = [call for call in runner.calls if call[:2] == ("kubectl", "wait")]
    assert [call[3] for call in wait_calls] == [wait.target for wait in operation.apply.wait]
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert "cache" not in stored
    authoritative = stored["authoritative"]["gateway.crds"]
    assert authoritative["state"] == "installed"
    assert authoritative["version"] == first_pinned
    metadata = authoritative["metadata"]
    assert metadata["versionVerified"] is True
    assert metadata["versionSource"] == "lens-apply"
    assert metadata["crdVersions"] == pinned
    assert metadata["requiredCrdVersions"] == pinned
    assert metadata["bundles"]
    assert all(bundle["status"] == "match" for bundle in metadata["bundles"].values())
    assert all(bundle["version"] == bundle["requiredVersion"] for bundle in metadata["bundles"].values())


@pytest.mark.asyncio
async def test_execute_user_operation_skips_unverified_existing_crds_and_rejects_version_mismatch():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-crds-states")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-inference-gateway"},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.crds"
    )

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            return CommandResult(command, 0, "", "")

    skipped = {
        "state": component_detection.COMPONENT_STATE_SKIPPED,
        "action": "skip",
        "metadata": {"versionVerified": False, "versionSource": "api-discovery"},
    }
    runner = _Runner()
    await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"gateway.crds": skipped})
    assert runner.calls == []

    mismatch = {
        "state": component_detection.COMPONENT_STATE_VERSION_MISMATCH,
        "action": "error",
        "detail": "The CRD declares bundle version newer than Lens requires",
    }
    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation(
            cluster.id, operation, runner=_Runner(), detections={"gateway.crds": mismatch}
        )
    assert error.value.code == "component_detection_failed"
    assert "newer than Lens requires" in error.value.message


def test_record_component_installed_derives_crd_metadata_from_the_plan():
    from types import SimpleNamespace

    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-crd-record-derived")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-inference-gateway"},
    )
    operation = SimpleNamespace(id="gateway.crds", component_key="gateway.crds", namespace=None)
    spec = next(
        spec
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "gateway.crds"
    )
    pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
    first_pinned = next(str(version) for _, version in spec.crd_versions if version is not None)

    execution._record_component_installed(cluster.id, operation, {})

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    entry = stored["authoritative"]["gateway.crds"]
    assert entry["version"] == first_pinned
    assert entry["metadata"]["versionVerified"] is True
    assert entry["metadata"]["versionSource"] == "lens-apply"
    assert entry["metadata"]["crdVersions"] == pinned
    assert entry["metadata"]["requiredCrdVersions"] == pinned
    assert all(bundle["status"] == "match" for bundle in entry["metadata"]["bundles"].values())


def test_record_component_installed_does_not_verify_crds_without_required_versions():
    from types import SimpleNamespace

    cluster = _cluster("executor-crd-record-missing")
    operation = SimpleNamespace(id="gateway.crds", component_key="gateway.crds", namespace=None)
    execution._record_component_installed(cluster.id, operation, {"state": "outdated"})
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    entry = stored["authoritative"]["gateway.crds"]
    assert "metadata" not in entry
    assert entry["version"] is None


def test_record_component_installed_records_versioned_lws_metadata_and_clears_cache():
    from types import SimpleNamespace

    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-record")
    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    assert required
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _stored: {
            "cache": {"planHash": "old", "components": {"lws": {"state": "outdated"}}},
            "authoritative": {"lws": {"state": "outdated", "namespace": LENS_NAMESPACE}},
        },
    )
    operation = SimpleNamespace(id="lws.controller", component_key="lws", namespace="lws-system")
    execution._record_component_installed(cluster.id, operation, {})

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert "cache" not in stored
    entry = stored["authoritative"]["lws"]
    assert entry["namespace"] == "lws-system"
    assert entry["version"] == required
    assert entry["requiredVersion"] == required
    assert entry["metadata"] == {"versionVerified": True, "versionSource": "lens-apply"}


@pytest.mark.asyncio
async def test_execute_user_operation_upgrades_outdated_lws_in_lws_system_and_records_metadata():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-legacy-namespace")
    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "lws.controller"
    )
    assert operation.apply.owned_namespaces == ("lws-system",)
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    assert required
    outdated = {
        "state": component_detection.COMPONENT_STATE_OUTDATED,
        "action": "upgrade",
        "namespace": "lws-system",
        "version": "1.0.0",
        "requiredVersion": required,
        "metadata": {"versionVerified": False, "versionSource": "lws-deployment-label"},
    }
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _stored: {
            "cache": {
                "planHash": state.plan_hash,
                "components": {"lws": outdated},
            }
        },
    )

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"lws": outdated})

    guard = ("helm", "status", "lws", "--namespace", "lws-system")
    guard_index = runner.calls.index(guard)
    upgrade_index = next(index for index, call in enumerate(runner.calls) if call[:2] == ("helm", "upgrade"))
    assert guard_index < upgrade_index
    upgrade = runner.calls[upgrade_index]
    assert upgrade[upgrade.index("--namespace") + 1] == "lws-system"
    assert LENS_NAMESPACE not in upgrade
    assert guard in runner.calls[upgrade_index + 1 :]
    assert ("helm", "status", "lws", "--namespace", "lws-system", "-o", "json") in runner.calls

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert "cache" not in stored
    authoritative = stored["authoritative"]["lws"]
    assert authoritative["namespace"] == "lws-system"
    assert authoritative["version"] == required
    assert authoritative["requiredVersion"] == required
    assert authoritative["metadata"] == {"versionVerified": True, "versionSource": "lens-apply"}


@pytest.mark.asyncio
async def test_execute_outdated_lws_refuses_without_helm_release_before_upgrade():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-missing-release")
    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "lws.controller"
    )
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    outdated = {
        "state": component_detection.COMPONENT_STATE_OUTDATED,
        "action": "upgrade",
        "namespace": "lws-system",
        "version": "1.0.0",
        "requiredVersion": required,
    }

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            if command[:2] == ("helm", "status"):
                return CommandResult(command, 1, "", "Error: release: not found")
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"lws": outdated})
    assert error.value.code == "component_detection_failed"
    assert "namespace 'lws-system'" in error.value.message
    assert "named 'lws'" in error.value.message
    assert "refuses to create a duplicate" in error.value.message
    assert not any(call[:2] == ("helm", "upgrade") for call in runner.calls)
    assert ("helm", "status", "lws", "--namespace", "lws-system") in runner.calls


@pytest.mark.asyncio
async def test_execute_outdated_lws_rejects_external_namespace_before_running_commands():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-external-reject")
    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "lws.controller"
    )
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    outdated = {
        "state": component_detection.COMPONENT_STATE_OUTDATED,
        "action": "upgrade",
        "namespace": "other-ns",
        "version": "1.0.0",
        "requiredVersion": required,
    }

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"lws": outdated})
    assert error.value.code == "component_detection_failed"
    assert "other-ns" in error.value.message
    assert "not a Lens-owned namespace" in error.value.message
    assert runner.calls == []


@pytest.mark.asyncio
async def test_execute_absent_lws_installs_in_plan_namespace_without_release_guard():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-fresh-install")
    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "lws.controller"
    )
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    absent = {
        "state": component_detection.COMPONENT_STATE_ABSENT,
        "namespace": LENS_NAMESPACE,
    }

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"lws": absent})

    upgrade_index = next(index for index, call in enumerate(runner.calls) if call[:2] == ("helm", "upgrade"))
    upgrade = runner.calls[upgrade_index]
    assert upgrade[upgrade.index("--namespace") + 1] == LENS_NAMESPACE
    assert ("helm", "status", "lws", "--namespace", LENS_NAMESPACE) not in runner.calls[:upgrade_index]
    assert ("helm", "status", "lws", "--namespace", LENS_NAMESPACE, "-o", "json") in runner.calls[:upgrade_index]
    assert ("helm", "status", "lws", "--namespace", LENS_NAMESPACE) in runner.calls[upgrade_index + 1 :]

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    authoritative = stored["authoritative"]["lws"]
    assert authoritative["namespace"] == LENS_NAMESPACE
    assert authoritative["version"] == required
    assert authoritative["requiredVersion"] == required
    assert authoritative["metadata"] == {"versionVerified": True, "versionSource": "lens-apply"}


def test_executor_does_not_record_crds_when_the_before_snapshot_fails():
    import asyncio
    from dataclasses import replace

    cluster = _cluster("executor-crd-creation-unreadable")
    crd = {
        "apiVersion": "apiextensions.k8s.io/v1",
        "kind": "CustomResourceDefinition",
        "metadata": {"name": "widgets.example.com"},
        "spec": {"group": "example.com", "names": {"kind": "Widget", "plural": "widgets"}, "scope": "Namespaced"},
    }
    operation = replace(
        _custom_operation(
            "crd.install",
            apply=OperationApply(kind="manifests", manifests=(crd,)),
        ),
        component_key="gateway:test",
    )

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "crd"]:
                return CommandResult(tuple(cmd), 1, "", "Forbidden")
            return CommandResult(tuple(cmd), 0, "", "")

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=_Runner()))

    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert not stored.get("crdsCreated", {}).get("gateway:test")


def test_executor_delete_before_apply_and_apply_options():
    import asyncio

    cluster = _cluster("executor-apply-options")
    operation = _custom_operation(
        "cache.job",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {"name": "cache", "namespace": "team-a"},
                    "spec": {"template": {"spec": {"containers": [{"name": "cache", "image": "busybox"}]}}},
                },
            ),
            namespace="team-a",
            apply_options=ApplyOptions(
                server_side=True,
                force_conflicts=True,
                timeout_seconds=30,
                delete_before_apply=True,
            ),
        ),
    )
    runner = _OperationRunner()

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=runner))

    assert runner.calls[0]["argv"][:3] == ("kubectl", "delete", "--ignore-not-found")
    apply_call = runner.calls[1]
    assert apply_call["argv"][:2] == ("kubectl", "apply")
    assert "--server-side" in apply_call["argv"]
    assert "--force-conflicts" in apply_call["argv"]
    assert "--timeout=30s" in apply_call["argv"]
    assert ("--namespace", "team-a") in [
        (apply_call["argv"][index], apply_call["argv"][index + 1]) for index in range(len(apply_call["argv"]) - 1)
    ]


def test_executor_injects_secret_copy_and_proxy_env(monkeypatch):
    import asyncio

    import yaml

    cluster = _cluster("executor-injection")
    registry.update_cluster(
        cluster.id,
        proxy_mode="custom",
        http_proxy="http://proxy.example:3128",
        https_proxy="http://proxy.example:3128",
        no_proxy="localhost",
    )
    operation = _custom_operation(
        "secret.copy",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "v1",
                    "kind": "Secret",
                    "metadata": {"name": "target", "namespace": "team-a"},
                    "stringData": {"HF_TOKEN": "__placeholder__"},
                },
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {"name": "cache", "namespace": "team-a"},
                    "spec": {
                        "template": {
                            "spec": {
                                "containers": [
                                    {
                                        "name": "cache",
                                        "image": "busybox",
                                        "env": [{"name": "HTTP_PROXY", "value": "http://old.example:3128"}],
                                    }
                                ]
                            }
                        }
                    },
                },
            ),
            namespace="team-a",
            inject_proxy_env=True,
            secret_copy=SecretCopy(
                source_namespace="source-ns",
                source_name="source",
                target_namespace="team-a",
                target_name="target",
                key="HF_TOKEN",
            ),
        ),
    )
    runner = _OperationRunner(secret_value="copied-token")  # noqa: S106 - test fixture

    asyncio.run(execution.execute_user_operation(cluster.id, operation, runner=runner))

    apply_call = runner.calls[-1]
    documents = list(yaml.safe_load_all(apply_call["input"]))
    secret = next(document for document in documents if document["kind"] == "Secret")
    assert secret["stringData"]["HF_TOKEN"] == "copied-token"  # noqa: S105 - test fixture
    job = next(document for document in documents if document["kind"] == "Job")
    env = job["spec"]["template"]["spec"]["containers"][0]["env"]
    assert [item["value"] for item in env if item["name"] == "HTTP_PROXY"] == ["http://proxy.example:3128"]
    assert {"name": "NO_PROXY", "value": "localhost"} in env


def test_executor_helm_and_command_use_exact_argv_and_stdin():
    import asyncio

    cluster = _cluster("executor-helm-command")
    helm = _custom_operation(
        "helm.op",
        apply=OperationApply(
            kind="helm",
            argv=("helm", "upgrade", "--install", "release", "chart", "--values", "-"),
            stdin="replicas: 1\n",
        ),
    )
    command = _custom_operation(
        "command.op",
        apply=OperationApply(kind="command", argv=("printf", "%s", "hello"), stdin="ignored"),
    )
    runner = _OperationRunner()

    asyncio.run(execution.execute_user_operation(cluster.id, helm, runner=runner))
    asyncio.run(execution.execute_user_operation(cluster.id, command, runner=runner))

    assert runner.calls[0]["argv"] == ("kubectl", "get", "nodes", "-o", "json")
    assert runner.calls[1]["argv"] == ("helm", "status", "release", "--namespace", "default", "-o", "json")
    assert runner.calls[2]["argv"] == helm.apply.argv
    assert runner.calls[2]["input"] == "replicas: 1\n"
    assert runner.calls[3]["argv"] == command.apply.argv
    assert runner.calls[3]["input"] == "ignored"


def test_execute_recovers_token_after_admin_handoff_completed(monkeypatch):
    cluster = _cluster("execute-admin-token-cluster")
    executed: list[str] = []

    async def fake_execute(_cluster_id, operation, **_kwargs):
        executed.append(operation.id)

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert (
            execution.mark_operations(
                cluster.id,
                token,
                {"cache.hf-secret": "admin_done", "hf-secret.namespace": "admin_done"},
            )
            is True
        )
        assert execution.release(cluster.id, token) is True
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
                marker={
                    "namespace": "default",
                    "name": "marker",
                    "status": "complete",
                    "verified": True,
                    "operations": ["cache.hf-secret", "hf-secret.namespace"],
                },
            ),
        )
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        assert response.status_code == 200, response.text
        recovered = response.json()["token"]
        assert recovered
        assert executed == ["gateway.manifests"]
        assert execution.operations(cluster.id) == {
            "cache.hf-secret": "admin_done",
            "hf-secret.namespace": "admin_done",
            "gateway.manifests": "user_done",
        }
        assert execution.release(cluster.id, recovered) is True

        # A live run whose token the browser lost is reused, not replaced.
        executed.clear()
        live = execution.acquire(cluster.id)
        assert (
            execution.mark_operations(
                cluster.id,
                live,
                {"cache.hf-secret": "admin_done", "hf-secret.namespace": "admin_done"},
            )
            is True
        )
        live_without_header = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        assert live_without_header.status_code == 200, live_without_header.text
        assert live_without_header.json()["token"] == live
        assert execution.state(cluster.id)["token"] == live
        assert executed == ["gateway.manifests"]
        assert execution.operations(cluster.id) == {
            "cache.hf-secret": "admin_done",
            "hf-secret.namespace": "admin_done",
            "gateway.manifests": "user_done",
        }


def test_execute_reconciles_live_prometheus_before_token_recovery(monkeypatch):
    cluster = _cluster("execute-reconcile-recovery-cluster")
    executed: list[str] = []

    async def fake_execute(_cluster_id, operation, **_kwargs):
        executed.append(operation.id)

    async def fake_reconcile(_cluster, _plan, marker, admin_ids):
        return {
            **marker,
            "status": "complete",
            "verified": True,
            "operations": [*admin_ids, "hf-secret.namespace"],
        }

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", fake_reconcile)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert execution.mark_operations(
            cluster.id,
            token,
            {"cache.hf-secret": "admin_done", "hf-secret.namespace": "admin_done"},
        )
        assert execution.release(cluster.id, token) is True
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
                marker={"namespace": "default", "name": "marker", "status": "partial", "verified": False},
            ),
        )

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

        assert response.status_code == 200, response.text
        assert executed == ["gateway.manifests"]
        execution.release(cluster.id, response.json()["token"])


def test_execute_rejects_a_concurrent_operation_in_the_same_worker(monkeypatch):
    cluster = _cluster("execute-busy-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(state, status="ready", user_ids=("gateway.manifests",)),
        )
        cluster_router._busy_clusters.add(cluster.id)
        try:
            response = client.post(
                f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
                headers=_headers(stored["planHash"]),
            )
        finally:
            cluster_router._busy_clusters.discard(cluster.id)

        assert response.status_code == 409, response.text
        assert response.json()["code"] == "execution_in_progress"


def test_admin_operation_rejection_does_not_acquire_a_recovery_token(monkeypatch):
    cluster = _cluster("execute-admin-rejected-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert execution.mark_operations(
            cluster.id,
            token,
            {"cache.hf-secret": "admin_done", "hf-secret.namespace": "admin_done"},
        )
        assert execution.release(cluster.id, token) is True
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
                marker={"namespace": "default", "name": "marker", "status": "complete", "verified": True},
            ),
        )

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )

        assert response.status_code == 409, response.text
        assert response.json()["code"] == "admin_operation_required"
        assert execution.state(cluster.id)["token"] in (None, "")


def test_stale_recovery_restores_user_done_entries(monkeypatch):
    from datetime import timedelta

    cluster = _cluster("execute-stale-recovery-cluster")
    executed: list[str] = []

    async def fake_execute(_cluster_id, operation, **_kwargs):
        executed.append(operation.id)

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert execution.mark_operations(
            cluster.id,
            token,
            {
                "cache.hf-secret": "admin_done",
                "hf-secret.namespace": "user_done",
            },
        )
        # Force the existing run to be stale so recovery has to acquire anew.
        assert ClusterDao().refresh_execution_heartbeat(
            cluster.id,
            token,
            datetime.now(UTC) - timedelta(hours=1),
        )
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
                marker={
                    "namespace": "default",
                    "name": "marker",
                    "status": "complete",
                    "verified": True,
                    "operations": ["cache.hf-secret"],
                },
            ),
        )

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

        assert response.status_code == 200, response.text
        recovered = response.json()["token"]
        assert recovered != token
        assert executed == ["gateway.manifests"]
        operations = execution.operations(cluster.id)
        assert operations["cache.hf-secret"] == "admin_done"
        assert operations["hf-secret.namespace"] == "user_done"
        assert operations["gateway.manifests"] == "user_done"
        execution.release(cluster.id, recovered)


def test_execute_without_token_requires_a_verified_marker_even_when_admin_done(monkeypatch):
    cluster = _cluster("execute-admin-unverified-marker-cluster")

    async def fake_execute(*_args, **_kwargs):
        raise AssertionError("user operation must not run without a verified marker")

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert (
            execution.mark_operations(
                cluster.id,
                token,
                {"cache.hf-secret": "admin_done", "hf-secret.namespace": "admin_done"},
            )
            is True
        )
        assert execution.release(cluster.id, token) is True
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                user_ids=("gateway.manifests",),
                admin_ids=("cache.hf-secret",),
            ),
        )
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_handoff_incomplete"
    assert execution.state(cluster.id)["token"] is None


def test_execute_maps_a_live_token_without_header_to_409(monkeypatch):
    cluster = _cluster("execute-live-token-cluster")

    async def fake_execute(*_args, **_kwargs):
        raise AssertionError("must not execute without the owning token")

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        live = execution.acquire(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_in_progress"
    assert execution.state(cluster.id)["token"] == live


def test_execute_and_complete_reject_active_cluster(monkeypatch):
    cluster = _cluster("active-cluster-execute")
    stored = None
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        registry.update_cluster(cluster.id, draft=False)
        execute = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        complete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], "token"),
        )

    assert execute.status_code == 409, execute.text
    assert execute.json()["code"] == "cluster_not_draft"
    assert complete.status_code == 409, complete.text
    assert complete.json()["code"] == "cluster_not_draft"


def test_patch_cluster_allows_owner_and_rejects_non_owner(monkeypatch):
    async def not_ready(_cluster):
        return False

    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)
    owner = UserDao().create(UserRecord(username="patch-owner"))
    cluster = registry.create_cluster(
        "patch-owner-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )
    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id=owner.id, username="patch-owner"),
    )
    with TestClient(app) as client:
        allowed = client.patch(f"/api/cluster/clusters/{cluster.id}", json={"description": "owned"})
    assert allowed.status_code == 200, allowed.text

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id="other", username="other"),
    )
    with TestClient(app) as client:
        denied = client.patch(f"/api/cluster/clusters/{cluster.id}", json={"description": "not mine"})
    assert denied.status_code == 403, denied.text


def test_lens_gateway_exposure_uses_only_the_current_cluster_and_raises(monkeypatch):
    import asyncio

    from llm_d_lens.model_service.gateway_ops import GatewayOpsError

    cluster = _cluster("exposure-cluster")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "gke", "namespace": LENS_NAMESPACE, "name": "lens-gateway", "port": 30080},
    )
    assert state.plan.gateway.port == 30080
    operation = next(
        operation
        for operation in cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        if operation.id == "gateway.exposure"
    )
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)
    calls: list[tuple] = []

    async def fail(*args, **_kwargs):
        calls.append(args)
        raise GatewayOpsError("exposure failed")

    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", fail)
    with pytest.raises(execution.OperationExecutionError):
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, operation))

    assert calls
    assert calls[0][1] == cluster.id
    assert calls[0][2] == state.plan.gateway.provider
    assert calls[0][3] == state.plan.gateway.namespace
    assert calls[0][4] == state.plan.gateway.name


def test_execute_403_preserves_prior_user_done_and_token(monkeypatch):
    cluster = _cluster("execute-resplit-ledger")

    async def forbidden(*_args, **_kwargs):
        raise execution.OperationPermissionError("gateway.manifests")

    monkeypatch.setattr(execution, "execute_user_operation", forbidden)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "inotify.daemonset", "user_done") is True
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 403, response.text
    assert execution.state(cluster.id)["token"] == token
    assert execution.operations(cluster.id) == {
        "inotify.daemonset": "user_done",
        "gateway.manifests": "failed_permission",
    }


def test_first_user_operation_403_returns_token_and_verify_preserves_user_done(monkeypatch):
    cluster = _cluster("execute-first-403-cluster")

    async def forbidden(*_args, **_kwargs):
        raise execution.OperationPermissionError("gateway.manifests")

    monkeypatch.setattr(execution, "execute_user_operation", forbidden)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        token = denied.headers["X-Lens-Execution-Token"]
        assert execution.mark_operation(cluster.id, token, "inotify.daemonset", "user_done") is True

        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests"],
        }
        _mock_plan_evaluation(
            monkeypatch, _operation_report(state, user_ids=("gateway.manifests",), admin_ids=(), marker=marker)
        )
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert denied.status_code == 403, denied.text
    assert token
    assert execution.state(cluster.id)["token"] == token
    assert verified.status_code == 200, verified.text
    assert execution.operations(cluster.id) == {
        "inotify.daemonset": "user_done",
        "gateway.namespace": "admin_done",
        "gateway.manifests": "admin_done",
    }


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        (execution.OperationUnauthorizedError("gateway.manifests"), 401),
        (execution.OperationWaitFailedError("gateway.manifests", "rollout"), 504),
        (execution.OperationExecutionError("gateway.manifests"), 502),
    ],
)
def test_non_permission_failures_are_not_reclassified(monkeypatch, exception, expected_status):
    cluster = _cluster(f"non-reclass-{expected_status}")

    async def fail(*_args, **_kwargs):
        raise exception

    monkeypatch.setattr(execution, "execute_user_operation", fail)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == expected_status, response.text
    assert execution.operations(cluster.id) == {"gateway.manifests": "failed"}
    assert remediation.status_code == 409, remediation.text
    assert remediation.json()["code"] == "admin_operations_not_required"


def test_wait_success_and_failure_are_real():
    import asyncio

    success = _custom_operation(
        "wait.success",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "x"}},),
            wait=(OperationWait(kind="pvc-bound", target="pvc/cache", timeout_seconds=1),),
        ),
    )
    failing = _custom_operation(
        "wait.failure",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "x"}},),
            wait=(OperationWait(kind="pvc-bound", target="pvc/cache", timeout_seconds=1),),
        ),
    )

    class WaitRunner(_OperationRunner):
        def __init__(self, *, fail_wait: bool):
            super().__init__()
            self.fail_wait = fail_wait

        async def run(self, argv, **kwargs):  # noqa: ANN001, ANN003
            if tuple(argv[:2]) == ("kubectl", "wait"):
                return CommandResult(tuple(argv), 1 if self.fail_wait else 0, "", "")
            return await super().run(argv, **kwargs)

    cluster = _cluster("executor-waits")
    asyncio.run(execution.execute_user_operation(cluster.id, success, runner=WaitRunner(fail_wait=False)))
    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution.execute_user_operation(cluster.id, failing, runner=WaitRunner(fail_wait=True)))


def test_skip_if_driver_ready_and_driver_status_match_canary_daemonset():
    import asyncio
    import json

    skipped = _custom_operation(
        "accelerator.intel.dra.0",
        apply=OperationApply(
            kind="helm",
            argv=("helm", "upgrade", "--install", "intel-gpu-resource-driver", "chart", "--values", "-"),
            stdin="kubeletPlugin:\n  privileged: true\n",
            wait=(OperationWait(kind="rollout", target="daemonset/intel-gpu-resource-driver-kubelet-plugin"),),
            skip_if_driver_ready="name_contains=intel-gpu-resource-driver;namespace=intel-gpu-resource-driver",
        ),
    )
    waited = _custom_operation(
        "accelerator.intel.plugin.0",
        apply=OperationApply(
            kind="command",
            argv=("kubectl", "apply", "-k", "https://example.invalid/plugin"),
            wait=(
                OperationWait(
                    kind="driver-status",
                    target="name_contains=intel-gpu-plugin;label=app=intel-gpu-plugin",
                    timeout_seconds=1,
                ),
            ),
        ),
    )

    class DriverRunner(_OperationRunner):
        def __init__(self, daemonsets: list[dict]):
            super().__init__()
            self.daemonsets = daemonsets

        async def run(self, argv, **kwargs):  # noqa: ANN001, ANN003
            if tuple(argv[:3]) == ("kubectl", "get", "daemonsets"):
                self.calls.append({"argv": tuple(argv)})
                return CommandResult(tuple(argv), 0, json.dumps({"items": self.daemonsets}), "")
            return await super().run(argv, **kwargs)

    cluster = _cluster("executor-driver-reuse")
    canary_runner = DriverRunner(
        [
            {
                "metadata": {
                    "name": "intel-gpu-resource-driver-kubelet-plugin",
                    "namespace": "intel-gpu-resource-driver-canary",
                },
                "status": {"desiredNumberScheduled": 4, "numberReady": 4},
            }
        ]
    )
    asyncio.run(execution.execute_user_operation(cluster.id, skipped, runner=canary_runner))
    assert not any(call["argv"][0] == "helm" for call in canary_runner.calls)

    plugin_runner = DriverRunner(
        [
            {
                "metadata": {"name": "custom-plugin", "namespace": "gpu-ns", "labels": {"app": "intel-gpu-plugin"}},
                "status": {"desiredNumberScheduled": 2, "numberReady": 2},
            }
        ]
    )
    asyncio.run(execution.execute_user_operation(cluster.id, waited, runner=plugin_runner))
    assert any(call["argv"][0] == "kubectl" and call["argv"][1] == "apply" for call in plugin_runner.calls)


@pytest.mark.parametrize(
    ("path", "status_code"),
    [
        ("/prepare", 404),
        ("/gateway", 404),
        ("/images/prepull", 405),
        ("/crds", 405),
        ("/lws", 405),
        ("/hf-token-secrets", 404),
    ],
)
def test_removed_step_mutation_routes_are_not_registered(path, status_code):
    cluster = _cluster(f"removed-{path.strip('/').replace('/', '-')}")

    with TestClient(app) as client:
        response = client.post(f"/api/cluster/clusters/{cluster.id}{path}", json={})

    assert response.status_code == status_code, response.text


def test_execute_auto_injects_draft_hf_token_and_preserves_overrides(monkeypatch):
    from llm_d_lens.cluster.evaluator import _operation_entry

    cluster = _cluster("execute-draft-hf-cluster")
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        captured.append(dict(secret_values or {}))

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        hf_op = next(op for op in operations if op.id == "cache.hf-secret")
        assert _operation_entry(hf_op, "user")["secretCopy"] is False

        # Before saving draft token, omitting secretValues returns 400 user_secret_required.
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("cache.hf-secret",)))
        missing = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert missing.status_code == 400, missing.text
        assert missing.json()["code"] == "user_secret_required"

        # Save draft HF token; execute without secretValues auto-injects in memory.
        assert (
            client.put(
                f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
                json={"token": "hf_saved_draft_token"},
            ).status_code
            == 204
        )
        auto_injected = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert auto_injected.status_code == 200, auto_injected.text
        exec_token = auto_injected.json()["token"]
        assert captured[-1] == {"HF_TOKEN": "hf_saved_draft_token"}

        # Explicit caller override wins and is trimmed.
        overridden = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"], exec_token),
            json={"secretValues": {"HF_TOKEN": "  hf_caller_override  "}},
        )
        assert overridden.status_code == 200, overridden.text
        assert captured[-1] == {"HF_TOKEN": "hf_caller_override"}

        # Explicit blank secretValues["HF_TOKEN"] returns 400 user_secret_required (does not fall back).
        blank = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"], exec_token),
            json={"secretValues": {"HF_TOKEN": "   "}},
        )
        assert blank.status_code == 400, blank.text
        assert blank.json()["code"] == "user_secret_required"

        # Invalid caller-supplied secretValues["HF_TOKEN"] returns 422 invalid_secret_token before acquiring run lock.
        execution.release(cluster.id, exec_token)
        for bad_secret in ("hf_bad\nline", "hf_bad\rline", "hf_bad\x00nul"):
            invalid = client.post(
                f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
                headers=_headers(stored["planHash"]),
                json={"secretValues": {"HF_TOKEN": bad_secret}},
            )
            assert invalid.status_code == 422, invalid.text
            assert invalid.json()["code"] == "invalid_secret_token"
            assert execution.state(cluster.id)["token"] is None

        # Non-secret operation still rejects secretValues even when draft token exists.
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        rejected = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
            json={"secretValues": {"HF_TOKEN": "top-secret"}},
        )
        assert rejected.status_code == 400, rejected.text
        assert rejected.json()["code"] == "user_secret_not_allowed"


def test_execute_secret_copy_operation_does_not_inject_draft_hf_token(monkeypatch):
    from llm_d_lens.cluster.evaluator import _operation_entry

    cluster = _cluster("execute-secret-copy-cluster")
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        captured.append(dict(secret_values or {}))

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)

    secret_copy_op = Operation(
        id="model-cache.token-secret",
        step="model-cache",
        title="Copy HF token Secret",
        scope="namespace",
        namespace="cache-ns",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "hf-secret", "namespace": "cache-ns"}},
            ),
            namespace="cache-ns",
            secret_refs=("hf-secret",),
            secret_copy=SecretCopy(
                source_namespace=LENS_NAMESPACE,
                source_name="hf-token-source",
                target_namespace="cache-ns",
                target_name="hf-secret",
                key="HF_TOKEN",
            ),
        ),
        requirement=OperationRequirement(checks=()),
        user_owned_secrets=("hf-secret",),
        user_secret_fields=("HF_TOKEN",),
    )
    assert _operation_entry(secret_copy_op, "user")["secretCopy"] is True

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        assert (
            client.put(
                f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
                json={"token": "hf_saved_should_not_inject"},
            ).status_code
            == 204
        )
        _stored_state(cluster.id)

        async def fake_eval(_cluster, _state, **_kwargs):
            return [secret_copy_op], _operation_report(_state, user_ids=("model-cache.token-secret",))

        monkeypatch.setattr(cluster_router, "build_operations", lambda *_args, **_kwargs: [secret_copy_op])
        monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", fake_eval)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/model-cache.token-secret/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    assert captured == [{}]


def test_execute_cross_user_isolation_blocks_auto_inject(monkeypatch, tmp_path):
    from llm_d_lens.auth.contracts import global_binding

    user_a = UserDao().create(UserRecord(username="exec-owner-a"))
    user_b = UserDao().create(UserRecord(username="exec-admin-b"))
    cluster = registry.create_cluster(
        "exec-isolation-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=user_a.id,
    )
    principal_a = Principal(user_id=user_a.id, username="exec-owner-a")
    principal_b = Principal(
        user_id=user_b.id,
        username="exec-admin-b",
        bindings=(global_binding("admin"),),
    )
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        captured.append(dict(secret_values or {}))

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)

    with TestClient(app) as client:
        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_a)
        stored = _store_plan(client, cluster)
        assert (
            client.put(
                f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
                json={"token": "hf_owner_a_secret"},
            ).status_code
            == 204
        )
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("cache.hf-secret",)))

        # User B cannot auto-inject User A's draft token.
        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_b)
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert denied.status_code == 400, denied.text
        assert denied.json()["code"] == "user_secret_required"
        assert (tmp_path / "clusters" / "draft_hf_tokens" / f"{cluster.id}.enc").exists()

        # User A can still auto-inject their own saved token.
        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_a)
        allowed = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert allowed.status_code == 200, allowed.text
        assert captured == [{"HF_TOKEN": "hf_owner_a_secret"}]


def test_draft_hf_token_retained_on_cancel_and_deleted_on_complete(monkeypatch, tmp_path):
    async def not_ready(_cluster):
        return False

    monkeypatch.setattr(cluster_router.service, "cluster_is_ready", not_ready)
    cluster = _cluster("cancel-complete-hf-cluster")
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        secret_values=None,
        runner=None,
        plan=None,
        detections=None,
        record_component_installed=None,
        on_progress=None,
        on_progress_items=None,
    ):
        captured.append(dict(secret_values or {}))

    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    token_file = tmp_path / "clusters" / "draft_hf_tokens" / f"{cluster.id}.enc"

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        assert (
            client.put(
                f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
                json={"token": "hf_retry_complete_token"},
            ).status_code
            == 204
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [op for op in operations if op.executor != "lens"]
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(state, user_ids=tuple(op.id for op in non_lens)),
        )

        first = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert first.status_code == 200, first.text
        exec_token = first.json()["token"]

        # Cancel retains the encrypted draft token so retry works without re-entering.
        cancelled = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/cancel",
            json={"token": exec_token},
        )
        assert cancelled.status_code == 204, cancelled.text
        assert token_file.exists()
        assert client.get(f"/api/cluster/clusters/{cluster.id}").json()["draftHfTokenSaved"] is True

        # Retry execution auto-injects again, then execution/complete deletes the draft token.
        retry = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )
        assert retry.status_code == 200, retry.text
        retry_token = retry.json()["token"]
        for op in non_lens:
            if op.id != "cache.hf-secret":
                assert execution.mark_operation(cluster.id, retry_token, op.id, "user_done") is True

        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], retry_token),
        )
        assert completed.status_code == 204, completed.text
        assert not token_file.exists()
        assert client.get(f"/api/cluster/clusters/{cluster.id}").json()["draftHfTokenSaved"] is False
        assert captured == [{"HF_TOKEN": "hf_retry_complete_token"}, {"HF_TOKEN": "hf_retry_complete_token"}]


def test_execute_operation_apply_respects_configured_timeout():
    import asyncio

    runner = _OperationRunner()
    op = _custom_operation(
        "monitoring.accelerator.nvidia_gpu",
        apply=OperationApply(
            kind="command",
            argv=("bash", "-s"),
            stdin="echo exporter\n",
            apply_options=ApplyOptions(timeout_seconds=600),
        ),
    )
    asyncio.run(execution.execute_user_operation("cluster-timeout", op, runner=runner))
    assert len(runner.calls) == 1
    assert runner.calls[0]["timeout"] == 600


def test_execute_lens_monitoring_verify_error_codes(monkeypatch):
    import asyncio

    from llm_d_lens.monitoring import prometheus as prom_mod

    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    class _EmptyRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    verify_op = _custom_operation(
        "monitoring.verify",
        apply=OperationApply(kind="lens", namespace="llm-d-monitoring"),
    )
    verify_op = verify_op.__class__(**{**verify_op.__dict__, "executor": "lens", "lens_action": "monitoring-verify"})

    # 1. Existing mode without prometheusUrl -> 400 monitoring_prometheus_url_missing
    c_existing = _cluster("mon-verify-existing-missing")
    state_existing = _store_plan_state(
        c_existing,
        monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
    )
    monkeypatch.setattr(
        registry,
        "get_cluster_monitoring_settings",
        lambda _cid: {"monitoring_mode": "existing", "prometheus_url": None},
    )
    with pytest.raises(execution.OperationExecutionError) as exc_missing:
        asyncio.run(
            execution.execute_lens_operation(c_existing.id, state_existing.plan, verify_op, runner=_EmptyRunner())
        )
    assert exc_missing.value.status_code == 400
    assert exc_missing.value.code == "monitoring_prometheus_url_missing"
    assert "No Prometheus Service was found in namespace" in str(exc_missing.value)
    assert "no Prometheus URL is configured for existing monitoring mode" in str(exc_missing.value)

    # 2. Managed mode with no discoverable endpoints -> 502 monitoring_discovery_failed
    c_managed = _cluster("mon-verify-managed-empty")
    state_managed = _store_plan_state(c_managed, monitoring={"mode": "managed", "namespace": "llm-d-monitoring"})
    with pytest.raises(execution.OperationExecutionError) as exc_disc:
        asyncio.run(
            execution.execute_lens_operation(c_managed.id, state_managed.plan, verify_op, runner=_EmptyRunner())
        )
    assert exc_disc.value.status_code == 502
    assert exc_disc.value.code == "monitoring_discovery_failed"

    # 3. Unhealthy Prometheus -> 502 monitoring_unhealthy (retries 3x in managed mode)
    monkeypatch.setattr(
        registry,
        "get_cluster_monitoring_settings",
        lambda _cid: {"monitoring_mode": "managed", "prometheus_url": "http://10.0.0.5:30900"},
    )
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async def always_unhealthy(*_args, **_kwargs):
        return False

    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(prom_mod, "check_prometheus_health", always_unhealthy)
    with pytest.raises(execution.OperationExecutionError) as exc_unhealthy:
        asyncio.run(
            execution.execute_lens_operation(c_managed.id, state_managed.plan, verify_op, runner=_EmptyRunner())
        )
    assert exc_unhealthy.value.status_code == 502
    assert exc_unhealthy.value.code == "monitoring_unhealthy"
    assert sleeps == [2, 2]


def test_execute_lens_monitoring_verify_discovers_nodeports_and_checks_health(monkeypatch):
    import asyncio

    from llm_d_lens.monitoring import prometheus as prom_mod

    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    cluster = registry.create_cluster(
        "mon-verify-discover",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.99:6443\n",
        draft=True,
    )
    state = _store_plan_state(cluster, monitoring={"mode": "managed", "namespace": "obs-ns"})
    verify_op = _custom_operation("monitoring.verify", apply=OperationApply(kind="lens", namespace="obs-ns"))
    verify_op = verify_op.__class__(**{**verify_op.__dict__, "executor": "lens", "lens_action": "monitoring-verify"})

    class _DiscoveryRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "svc"]:
                return CommandResult(
                    tuple(cmd),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "llmd-kube-prometheus-stack-prometheus"},
                                    "spec": {"ports": [{"port": 9090, "nodePort": 30901}]},
                                },
                                {
                                    "metadata": {"name": "llmd-kube-prometheus-stack-grafana"},
                                    "spec": {"ports": [{"port": 80, "nodePort": 30301}]},
                                },
                            ]
                        }
                    ),
                    "",
                )
            if cmd[:3] == ["kubectl", "get", "nodes"]:
                return CommandResult(
                    tuple(cmd),
                    0,
                    json.dumps(
                        {"items": [{"status": {"addresses": [{"type": "InternalIP", "address": "10.0.0.22"}]}}]}
                    ),
                    "",
                )
            return CommandResult(tuple(cmd), 1, "", "unexpected")

    health_calls: list[str] = []

    async def flaky_then_healthy(url, **_kwargs):
        health_calls.append(url)
        return len(health_calls) >= 2

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(execution.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(prom_mod, "check_prometheus_health", flaky_then_healthy)

    original_hash = state.plan_hash
    asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, verify_op, runner=_DiscoveryRunner()))
    assert health_calls == ["http://10.0.0.22:30901", "http://10.0.0.22:30901"]
    settings = registry.get_cluster_monitoring_settings(cluster.id)
    assert settings["prometheus_url"] == "http://10.0.0.22:30901"
    assert settings["grafana_url"] == "http://10.0.0.22:30301"
    # plan_hash remains invariant across runtime endpoint discovery.
    assert _stored_state(cluster.id).plan_hash == original_hash


def test_execute_lens_monitoring_verify_resolves_clusterip_prometheus_via_port_forward(monkeypatch):
    import asyncio

    from llm_d_lens.monitoring import prometheus as prom_mod

    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    cluster = registry.create_cluster(
        "mon-verify-clusterip",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.98:6443\n",
        draft=True,
    )
    state = _store_plan_state(
        cluster,
        monitoring={"mode": "managed", "namespace": "monitoring"},
    )
    verify_op = _custom_operation("monitoring.verify", apply=OperationApply(kind="lens", namespace="monitoring"))
    verify_op = verify_op.__class__(**{**verify_op.__dict__, "executor": "lens", "lens_action": "monitoring-verify"})

    class _ClusterIPRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = [str(x) for x in argv]
            if cmd[:3] == ["kubectl", "get", "svc"]:
                return CommandResult(
                    tuple(cmd),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "monitoring-kube-prometheus-prometheus"},
                                    "spec": {
                                        "clusterIP": "10.96.0.20",
                                        "ports": [{"name": "web", "port": 9090}],
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            if cmd[:3] == ["kubectl", "get", "nodes"]:
                return CommandResult(tuple(cmd), 0, json.dumps({"items": []}), "")
            return CommandResult(tuple(cmd), 1, "", "unexpected")

    resolve_calls: list[dict] = []
    health_targets: list[object] = []

    async def fake_resolve(_cluster_id, **kwargs):
        resolve_calls.append(kwargs)
        return prom_mod.PrometheusEndpoint(
            base_url="http://127.0.0.1:49123",
            source="port_forward",
            namespace="monitoring",
            local_port=49123,
        )

    async def healthy(target, **_kwargs):
        health_targets.append(target)
        return True

    monkeypatch.setattr(prom_mod, "resolve_prometheus_endpoint", fake_resolve)
    monkeypatch.setattr(prom_mod, "check_prometheus_health", healthy)

    original_hash = state.plan_hash
    asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, verify_op, runner=_ClusterIPRunner()))

    assert len(resolve_calls) == 1
    resolve_call = resolve_calls[0]
    assert resolve_call["namespace"] == "monitoring"
    assert resolve_call["allow_port_forward"] is True
    assert resolve_call["use_cache"] is False
    assert resolve_call["skip_direct_url"] is True
    assert callable(resolve_call["kubectl_fn"])
    assert isinstance(health_targets[0], prom_mod.PrometheusEndpoint)
    assert health_targets[0].local_port == 49123
    # A loopback port-forward URL must never be persisted as the Prometheus endpoint.
    settings = registry.get_cluster_monitoring_settings(cluster.id)
    assert not (settings or {}).get("prometheus_url")
    assert _stored_state(cluster.id).plan_hash == original_hash


@pytest.mark.parametrize(
    ("status_code", "code"),
    [(502, "monitoring_unhealthy"), (400, "monitoring_prometheus_url_missing")],
)
def test_complete_preserves_monitoring_error_codes_and_keeps_token(monkeypatch, status_code, code):
    cluster = _cluster(f"complete-mon-{code}")

    async def failing_monitoring(*_args, **_kwargs):
        raise execution.OperationExecutionError(
            "monitoring failed",
            status_code=status_code,
            code=code,
            operation_id="monitoring.verify",
        )

    monkeypatch.setattr(execution, "execute_lens_operation", failing_monitoring)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" or operation.id == "cluster.pool":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == status_code, response.text
    body = response.json()
    assert body["code"] == code
    assert body["title"] == "Monitoring verification failed"
    assert execution.state(cluster.id)["token"] == token
    assert registry.get_cluster(cluster.id).draft is True


def test_complete_execution_registers_planned_storage_and_model_cache(monkeypatch):
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.cluster.capabilities import CheckRule
    from llm_d_lens.cluster.evaluator import _resource_key
    from llm_d_lens.model_cache.contracts import TokenSourceMode
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumePurpose, StorageVolumeStatus
    from llm_d_lens.storage.store import default_store as default_storage_store

    owner = UserDao().create(UserRecord(username="plan-owner"))
    cluster = registry.create_cluster(
        "planned-storage-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )
    assert isinstance(owner, UserRecord)

    async def _healthy(*_args, **_kwargs):
        return True

    async def _no_scan(_volume):
        raise AssertionError("scan job must not spawn when SSAR denies")

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(
        "llm_d_lens.cluster.evaluator._run_checks",
        lambda keys, **_kwargs: _async_return(dict.fromkeys(keys, False)),
    )
    monkeypatch.setattr("llm_d_lens.storage.service.import_existing_models_for_volume", _no_scan)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "nfs",
                "volumeId": f"storage-{cluster.id}",
                "capacity": "200Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "nfsServer": "10.0.0.50",
                "nfsPath": "/exports/models",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": "lens-gateway",
            },
            modelCache={
                "enabled": True,
                "entryId": f"model-cache-{cluster.id}",
                "repoId": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "main",
                "storageVolumeRef": "Shared Cluster Cache",
            },
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        token = execution.acquire(cluster.id)
        for operation in non_lens:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    storage_store = default_storage_store()
    vol = storage_store.get(f"storage-{cluster.id}")
    assert vol is not None
    assert vol.name == "Shared Cluster Cache"
    assert vol.kind == StorageVolumeKind.NFS
    assert vol.status == StorageVolumeStatus.READY
    assert vol.purposes == [StorageVolumePurpose.MODEL_CACHE]
    assert vol.pvc_name == f"lens-storage-{cluster.id}"
    assert vol.pv_name == f"lens-storage-{cluster.id}"
    assert storage_store.get_owner(vol.id) == owner.id

    mc_entry = default_mc_store().get(f"model-cache-{cluster.id}")
    assert mc_entry is not None
    assert mc_entry.storage_volume_id == vol.id
    assert mc_entry.source.huggingface.repo_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert mc_entry.token_source.mode == TokenSourceMode.EXISTING_SECRET
    assert mc_entry.token_source.name == "hf-tok"
    assert mc_entry.token_source.namespace == "lens-gateway"
    # Keep CheckRule/_resource_key referenced for sanity
    assert _resource_key(CheckRule(verb="get", api_group="", resource="pods", scope="namespace"), "ns")[0] == "resource"


def test_incomplete_complete_does_not_register_planned_storage(monkeypatch):
    """A 409 complete must not create the storage record (or pre-create satellites)."""
    from llm_d_lens.storage.store import default_store as default_storage_store

    monkeypatch.setattr(
        "llm_d_lens.cluster.evaluator._run_checks",
        lambda keys, **_kwargs: _async_return(dict.fromkeys(keys, False)),
    )
    cluster = _cluster("incomplete-storage-cluster")

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "nfs",
                "capacity": "50Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "nfsServer": "10.0.0.50",
                "nfsPath": "/exports/models",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": LENS_NAMESPACE,
            },
        )
        token = execution.acquire(cluster.id)
        incomplete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert incomplete.status_code == 409, incomplete.text
    assert incomplete.json()["code"] == "execution_incomplete"
    assert incomplete.json()["missing_operations"]
    assert not [volume for volume in default_storage_store().list() if volume.cluster_id == cluster.id]


def test_execute_lens_model_cache_jobs_passes_plan_hash_and_saves_updated_entry(monkeypatch):
    import asyncio

    from llm_d_lens.cluster.plan import plan_hash16
    from llm_d_lens.model_cache import jobs as model_cache_jobs
    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelSource,
        ModelSourceKind,
        NodeDownloadStatus,
        TokenSource,
        TokenSourceMode,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumePurpose,
        StorageVolumeStatus,
    )

    cluster = _cluster("lens-mc-plan-hash")
    state = _store_plan_state(
        cluster,
        storage={
            "kind": "local-disk",
            "namespace": "lens-edit",
            "namespaceMode": "existing",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        modelCache={
            "enabled": True,
            "entryId": f"model-cache-{cluster.id}",
            "repoId": "org/model",
            "revision": "main",
            "storageVolumeRef": "local-cache",
        },
    )
    volume = storage_service.default_store().create(
        StorageVolume(
            id=f"storage-{cluster.id}",
            clusterId=cluster.id,
            name="local-cache",
            kind=StorageVolumeKind.LOCAL_DISK,
            status=StorageVolumeStatus.READY,
            capacity="50Gi",
            readOnly=False,
            purposes=[StorageVolumePurpose.MODEL_CACHE],
            localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-edit"),
            pvcName=f"prism-storage-storage-{cluster.id}",
            pvName=f"prism-storage-storage-{cluster.id}",
        )
    )
    entry = default_mc_store().create(
        ModelCacheEntry(
            id=f"model-cache-{cluster.id}",
            clusterId=cluster.id,
            storageVolumeId=volume.id,
            source=ModelSource(
                kind=ModelSourceKind.HUGGINGFACE,
                huggingface=HuggingFaceSource(repoId="org/model", revision="main"),
            ),
            tokenSource=TokenSource(mode=TokenSourceMode.EXISTING_SECRET, namespace="lens-edit", name="llm-d-hf-token"),
            cachePath="hub/models--org--model",
        )
    )
    op = _custom_operation("model-cache.job", apply=OperationApply(kind="lens", namespace="lens-edit"))
    op = op.__class__(**{**op.__dict__, "executor": "lens", "lens_action": "model-cache-jobs"})
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    seen_calls: list[tuple[str, str | None]] = []

    async def _fake_start_download(target_entry, *, volume, plan_hash=None):
        seen_calls.append((volume.local_disk.namespace, plan_hash))
        return target_entry.model_copy(
            update={
                "status": ModelCacheEntryStatus.READY,
                "node_progress": [
                    NodeDownloadStatus(
                        node="worker-1",
                        status="downloading",
                    )
                ],
            }
        )

    monkeypatch.setattr(model_cache_jobs, "start_download", _fake_start_download)
    asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))

    assert seen_calls == [("lens-edit", plan_hash16(state.plan))]
    reloaded = default_mc_store().get(entry.id)
    assert reloaded is not None
    assert reloaded.status == ModelCacheEntryStatus.DOWNLOADING
    assert [progress.node for progress in reloaded.node_progress] == ["worker-1"]


def test_complete_execution_pre_syncs_local_disk_model_cache_and_schedules_scan(monkeypatch):
    from llm_d_lens.cluster.plan import plan_hash16
    from llm_d_lens.model_cache import jobs as model_cache_jobs
    from llm_d_lens.model_cache.contracts import ModelCacheEntryStatus
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import StorageVolumeKind
    from llm_d_lens.storage.store import default_store as default_storage_store

    owner = UserDao().create(UserRecord(username="local-disk-complete-owner"))
    cluster = registry.create_cluster(
        "local-disk-complete",
        "",
        "apiVersion: v1\nkind: Config\ncurrent-context: edit\ncontexts:\n- name: edit\n  context:\n    cluster: c\n    user: u\n    namespace: lens-edit\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\nusers:\n- name: u\n  user: {}\n",
        draft=True,
        owner_user_id=owner.id,
    )

    async def _healthy(*_args, **_kwargs):
        return True

    scan_targets: list[tuple[str, str | None]] = []
    start_calls: list[tuple[str, str | None, str | None]] = []

    async def _allow_scan(_cluster_id, ns):
        return ns == LENS_NAMESPACE

    async def _fake_scan(volume):
        scan_targets.append((volume.id, volume.local_disk.namespace if volume.local_disk else None))

    async def _fake_start(entry, *, volume, plan_hash=None):
        start_calls.append((entry.id, volume.local_disk.namespace if volume.local_disk else None, plan_hash))
        return entry.model_copy(update={"status": ModelCacheEntryStatus.DOWNLOADING})

    async def _no_wait(*_args, **_kwargs):
        return None

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)
    monkeypatch.setattr(execution, "_wait_for_operation", _no_wait)
    monkeypatch.setattr(model_cache_jobs, "start_download", _fake_start)
    monkeypatch.setattr(storage_service, "can_run_storage_scan_jobs", _allow_scan)
    monkeypatch.setattr(storage_service, "import_existing_models_for_volume", _fake_scan)
    monkeypatch.setattr(
        storage_service,
        "_ready_schedulable_node_names",
        lambda _cid: _async_return(["worker-1"]),
    )

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "namespace": "lens-edit",
                "namespaceMode": "existing",
                "volumeId": f"storage-{cluster.id}",
                "capacity": "100Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": "/data/models",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": "lens-edit",
                "secretNamespaceMode": "existing",
            },
            modelCache={
                "enabled": True,
                "entryId": f"model-cache-{cluster.id}",
                "repoId": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "main",
                "storageVolumeRef": "Local Cache",
            },
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        token = execution.acquire(cluster.id)
        for operation in non_lens:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    assert start_calls == [(f"model-cache-{cluster.id}", LENS_NAMESPACE, plan_hash16(state.plan))]
    vol = default_storage_store().get(f"storage-{cluster.id}")
    assert vol is not None
    assert vol.kind == StorageVolumeKind.LOCAL_DISK
    assert vol.pvc_name == f"lens-storage-{cluster.id}"
    assert vol.pv_name == f"lens-storage-{cluster.id}"
    assert vol.local_disk is not None and vol.local_disk.namespace == LENS_NAMESPACE
    mc_entry = default_mc_store().get(f"model-cache-{cluster.id}")
    assert mc_entry is not None
    assert mc_entry.status == ModelCacheEntryStatus.DOWNLOADING
    assert scan_targets == [(f"storage-{cluster.id}", LENS_NAMESPACE)]


def test_complete_execution_reuses_existing_volume_record_and_scans_once(monkeypatch):
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumePurpose,
        StorageVolumeStatus,
    )

    cluster = _cluster("reuse-existing-volume-scan")
    volume_id = f"storage-{cluster.id}"
    existing = storage_service.default_store().create(
        StorageVolume(
            id=volume_id,
            clusterId=cluster.id,
            name="reused-cache",
            kind=StorageVolumeKind.LOCAL_DISK,
            status=StorageVolumeStatus.READY,
            capacity="100Gi",
            readOnly=False,
            purposes=[StorageVolumePurpose.MODEL_CACHE],
            localDisk=LocalDiskSpec(hostPath="/data/models", namespace=LENS_NAMESPACE),
            pvcName=f"prism-storage-storage-{cluster.id}",
            pvName=f"prism-storage-storage-{cluster.id}",
        )
    )

    async def _healthy(*_args, **_kwargs):
        return True

    scan_targets: list[tuple[str, str | None]] = []
    ssar_calls: list[tuple[str, str]] = []

    async def _allow_scan(cid, namespace):
        ssar_calls.append((cid, namespace))
        return True

    async def _fake_scan(volume):
        scan_targets.append((volume.id, volume.local_disk.namespace if volume.local_disk else None))

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(storage_service, "can_run_storage_scan_jobs", _allow_scan)
    monkeypatch.setattr(storage_service, "import_existing_models_for_volume", _fake_scan)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "volumeId": volume_id,
                "namespace": LENS_NAMESPACE,
                "namespaceMode": "existing",
                "capacity": "100Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": "/data/models",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": LENS_NAMESPACE,
                "secretNamespaceMode": "existing",
            },
            modelCache={"enabled": False},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        token = execution.acquire(cluster.id)
        for operation in non_lens:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )
        assert completed.status_code == 204, completed.text
        new_token = execution.acquire(cluster.id)
        second = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], new_token),
        )

    assert second.status_code == 409, second.text
    assert second.json()["code"] == "cluster_not_draft"
    assert storage_service.default_store().get(volume_id).pvc_name == f"prism-storage-storage-{cluster.id}"
    assert [volume.id for volume in storage_service.default_store().list() if volume.cluster_id == cluster.id] == [
        existing.id
    ]
    assert ssar_calls == [(cluster.id, LENS_NAMESPACE)]
    assert scan_targets == [(existing.id, LENS_NAMESPACE)]


def test_complete_execution_skips_existing_volume_scan_when_ssar_denies(monkeypatch):
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumePurpose,
        StorageVolumeStatus,
    )

    cluster = _cluster("denied-existing-volume-scan")
    volume_id = f"storage-{cluster.id}"
    existing = storage_service.default_store().create(
        StorageVolume(
            id=volume_id,
            clusterId=cluster.id,
            name="denied-cache",
            kind=StorageVolumeKind.LOCAL_DISK,
            status=StorageVolumeStatus.READY,
            capacity="100Gi",
            readOnly=False,
            purposes=[StorageVolumePurpose.MODEL_CACHE],
            localDisk=LocalDiskSpec(hostPath="/data/models", namespace=LENS_NAMESPACE),
            pvcName=f"prism-storage-storage-{cluster.id}",
            pvName=f"prism-storage-storage-{cluster.id}",
        )
    )

    async def _healthy(*_args, **_kwargs):
        return True

    ssar_calls: list[tuple[str, str]] = []
    scan_calls: list[str] = []

    async def _deny_scan(cid, namespace):
        ssar_calls.append((cid, namespace))
        return False

    async def _fake_scan(volume):
        scan_calls.append(volume.id)

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    monkeypatch.setattr(storage_service, "can_run_storage_scan_jobs", _deny_scan)
    monkeypatch.setattr(storage_service, "import_existing_models_for_volume", _fake_scan)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "volumeId": volume_id,
                "namespace": LENS_NAMESPACE,
                "namespaceMode": "existing",
                "capacity": "100Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": "/data/models",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": LENS_NAMESPACE,
                "secretNamespaceMode": "existing",
            },
            modelCache={"enabled": False},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        non_lens = [operation for operation in operations if operation.executor != "lens"]
        token = execution.acquire(cluster.id)
        for operation in non_lens:
            assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    assert storage_service.default_store().get(volume_id) is not None
    assert existing.id == volume_id
    assert ssar_calls == [(cluster.id, LENS_NAMESPACE)]
    assert scan_calls == []


def test_execute_lens_model_cache_jobs_rejects_cross_cluster_entry_and_volume(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.model_cache import jobs as model_cache_jobs
    from llm_d_lens.model_cache import service as model_cache_service
    from llm_d_lens.storage import service as storage_service

    cluster = _cluster("lens-mc-cross-cluster")
    state = _store_plan_state(
        cluster,
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
        },
        modelCache={
            "enabled": True,
            "entryId": "entry-foreign",
            "repoId": "org/model",
            "revision": "main",
            "storageVolumeRef": "local-cache",
        },
    )
    op = _custom_operation("model-cache.job", apply=OperationApply(kind="lens", namespace="llm-d-bench-storage"))
    op = op.__class__(**{**op.__dict__, "executor": "lens", "lens_action": "model-cache-jobs"})
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    start_calls = []
    save_calls = []

    async def _forbid_start(*_args, **_kwargs):
        start_calls.append(True)
        raise AssertionError("jobs.start_download must not be called on cross-cluster mismatch")

    monkeypatch.setattr(model_cache_jobs, "start_download", _forbid_start)

    class _FakeStore:
        def save(self, entry):
            save_calls.append(entry)
            return entry

    # 1. entry.cluster_id != cluster_id -> 409 operation_invalid
    class _ForeignEntryCache:
        _store = _FakeStore()

        async def get(self, _entry_id):
            return SimpleNamespace(cluster_id="other-cluster", storage_volume_id=f"storage-{cluster.id}")

    monkeypatch.setattr(model_cache_service, "default_service", lambda: _ForeignEntryCache())
    monkeypatch.setattr(
        storage_service,
        "default_service",
        lambda: SimpleNamespace(get=lambda _vid: SimpleNamespace(cluster_id=cluster.id)),
    )
    with pytest.raises(execution.OperationExecutionError) as entry_exc:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))
    assert entry_exc.value.status_code == 409
    assert entry_exc.value.code == "operation_invalid"
    assert start_calls == []
    assert save_calls == []

    # 2. volume.cluster_id != cluster_id -> 409 operation_invalid
    class _OwnEntryCache:
        _store = _FakeStore()

        async def get(self, _entry_id):
            return SimpleNamespace(cluster_id=cluster.id, storage_volume_id=f"storage-{cluster.id}")

    monkeypatch.setattr(model_cache_service, "default_service", lambda: _OwnEntryCache())
    monkeypatch.setattr(
        storage_service,
        "default_service",
        lambda: SimpleNamespace(get=lambda _vid: SimpleNamespace(cluster_id="other-cluster")),
    )
    with pytest.raises(execution.OperationExecutionError) as vol_exc:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))
    assert vol_exc.value.status_code == 409
    assert vol_exc.value.code == "operation_invalid"
    assert start_calls == []
    assert save_calls == []

    # 3. entry.storage_volume_id != plan.storage.volume_id -> 409 operation_invalid
    class _WrongVolEntryCache:
        _store = _FakeStore()

        async def get(self, _entry_id):
            return SimpleNamespace(cluster_id=cluster.id, storage_volume_id="storage-other-vol")

    monkeypatch.setattr(model_cache_service, "default_service", lambda: _WrongVolEntryCache())
    monkeypatch.setattr(
        storage_service,
        "default_service",
        lambda: SimpleNamespace(get=lambda _vid: SimpleNamespace(cluster_id=cluster.id)),
    )
    with pytest.raises(execution.OperationExecutionError) as ref_exc:
        asyncio.run(execution.execute_lens_operation(cluster.id, state.plan, op))
    assert ref_exc.value.status_code == 409
    assert ref_exc.value.code == "operation_invalid"
    assert start_calls == []
    assert save_calls == []


async def _async_return(value):
    return value


def test_executor_manifests_from_chart_happy_path_flags_waits_and_discovery_invalidation(monkeypatch):
    import asyncio
    import threading

    from llm_d_lens.cluster.remediation import ResolvedChartCRDs

    cluster = _cluster("executor-lws-crds-happy")
    crd_yaml = (
        "apiVersion: apiextensions.k8s.io/v1\n"
        "kind: CustomResourceDefinition\n"
        "metadata:\n"
        "  name: leaderworkersets.leaderworkerset.x-k8s.io\n"
    )
    event_order: list[str] = []
    resolver_threads: list[int] = []

    def fake_resolve(source):
        resolver_threads.append(threading.get_ident())
        event_order.append(f"resolve:{source.oci_ref}@{source.version}")
        return ResolvedChartCRDs(yaml=crd_yaml, digest="sha256:" + "a" * 64)

    class _OrderedRunner(_OperationRunner):
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            if tuple(argv[:2]) == ("kubectl", "apply"):
                event_order.append("apply")
            elif tuple(argv[:2]) == ("kubectl", "wait"):
                event_order.append(f"wait:{argv[3]}")
            return await super().run(argv, input=input, timeout=timeout, env=env, **_kwargs)

    monkeypatch.setattr(execution, "resolve_chart_crds", fake_resolve)
    monkeypatch.setattr(
        execution,
        "invalidate_cluster_discovery_cache",
        lambda cid: event_order.append(f"invalidate:{cid}"),
    )

    state = _store_plan_state(
        cluster,
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operations = cluster_router.build_operations(state.plan, cluster_id=cluster.id)
    lws_crds = next(op for op in operations if op.id == "lws.crds")
    runner = _OrderedRunner()
    main_thread = threading.get_ident()

    asyncio.run(execution.execute_user_operation(cluster.id, lws_crds, runner=runner))

    assert resolver_threads and resolver_threads[0] != main_thread
    apply_call = next(call for call in runner.calls if call["argv"][:2] == ("kubectl", "apply"))
    assert apply_call["argv"] == (
        "kubectl",
        "apply",
        "--server-side",
        "--force-conflicts",
        "--field-manager=lens",
        "--timeout=300s",
        "-f",
        "-",
    )
    assert apply_call["input"] == crd_yaml
    assert apply_call["timeout"] == 300
    wait_calls = [call["argv"] for call in runner.calls if call["argv"][:2] == ("kubectl", "wait")]
    assert len(wait_calls) == 3
    assert all(call[:3] == ("kubectl", "wait", "--for=condition=Established") for call in wait_calls)
    # Discovery cache invalidation happens strictly AFTER all crd-established waits finish.
    assert event_order[0].startswith("resolve:")
    assert event_order[1] == "apply"
    assert all(entry.startswith("wait:") for entry in event_order[2:-1])
    assert event_order[-1] == f"invalidate:{cluster.id}"


def test_execute_endpoint_manifests_from_chart_maps_200_503_400_and_403(monkeypatch):
    from llm_d_lens.cluster.operations import ChartCRDSource
    from llm_d_lens.cluster.remediation import AdminScriptSourceUnavailableError, ResolvedChartCRDs

    cluster = _cluster("execute-api-lws-crds")
    valid_crd_yaml = (
        "apiVersion: apiextensions.k8s.io/v1\n"
        "kind: CustomResourceDefinition\n"
        "metadata:\n"
        "  name: leaderworkersets.leaderworkerset.x-k8s.io\n"
    )
    invalidated: list[str] = []
    monkeypatch.setattr(execution, "invalidate_cluster_discovery_cache", lambda cid: invalidated.append(cid))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("lws.crds",)))

        # 1. Source unavailable -> 503 admin_script_source_unavailable, zero kubectl calls.
        runner_503 = _OperationRunner()
        monkeypatch.setattr(execution, "_operation_runner", lambda _cid: runner_503)

        def fail_source(_source):
            raise AdminScriptSourceUnavailableError("registry unreachable")

        monkeypatch.setattr(execution, "resolve_chart_crds", fail_source)
        unavailable = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/lws.crds/execute",
            headers=_headers(stored["planHash"]),
        )
        assert unavailable.status_code == 503, unavailable.text
        assert unavailable.json()["code"] == "admin_script_source_unavailable"
        assert runner_503.calls == []

        # 2. Non-CRD or List in resolved chart YAML -> 503 admin_script_source_unavailable, zero kubectl calls.
        for bad_yaml in (
            "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: sneaky\n",
            (
                "apiVersion: v1\nkind: List\nitems:\n"
                "  - apiVersion: apiextensions.k8s.io/v1\n"
                "    kind: CustomResourceDefinition\n"
                "    metadata:\n      name: nested.io\n"
            ),
            "apiVersion: v1\nkind: Secret\nmetadata:\n  name: token\n",
        ):
            monkeypatch.setattr(
                execution,
                "resolve_chart_crds",
                lambda _source, _y=bad_yaml: ResolvedChartCRDs(yaml=_y, digest="sha256:" + "b" * 64),
            )
            bad_chart = client.post(
                f"/api/cluster/clusters/{cluster.id}/operations/lws.crds/execute",
                headers=_headers(stored["planHash"]),
            )
            assert bad_chart.status_code == 503, bad_chart.text
            assert bad_chart.json()["code"] == "admin_script_source_unavailable"
            assert runner_503.calls == []

        # 3. 403 Forbidden during kubectl apply -> 403 kubernetes_permission_denied + token retained.
        monkeypatch.setattr(
            execution,
            "resolve_chart_crds",
            lambda _source: ResolvedChartCRDs(yaml=valid_crd_yaml, digest="sha256:" + "c" * 64),
        )

        class _ForbiddenApplyRunner(_OperationRunner):
            async def run(self, argv, **kwargs):  # noqa: ANN001, ANN003
                if tuple(argv[:2]) == ("kubectl", "apply"):
                    self.calls.append({"argv": tuple(argv)})
                    return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): customresourcedefinitions")
                return await super().run(argv, **kwargs)

        monkeypatch.setattr(execution, "_operation_runner", lambda _cid: _ForbiddenApplyRunner())
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/lws.crds/execute",
            headers=_headers(stored["planHash"]),
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["code"] == "kubernetes_permission_denied"
        denied_token = denied.headers["X-Lens-Execution-Token"]
        assert denied_token
        execution.release(cluster.id, denied_token)
        ClusterDao().set_execution_operations(cluster.id, {})

        # 4. Happy path -> 200 user_done.
        runner_ok = _OperationRunner()
        monkeypatch.setattr(execution, "_operation_runner", lambda _cid: runner_ok)
        ok = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/lws.crds/execute",
            headers=_headers(stored["planHash"]),
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["status"] == "user_done"
        assert execution.operations(cluster.id) == {"lws.crds": "user_done"}
        assert cluster.id in invalidated

    # 5. Missing manifests_source and invalid field_manager -> 400 operation_invalid without resolving chart.
    import asyncio

    resolve_called = []
    monkeypatch.setattr(execution, "resolve_chart_crds", lambda _src: resolve_called.append(True))
    runner_400 = _OperationRunner()

    missing_source_op = _custom_operation(
        "chart.missing",
        apply=OperationApply(kind="manifests_from_chart", manifests_source=None),
    )
    with pytest.raises(execution.OperationExecutionError) as missing_exc:
        asyncio.run(execution.execute_user_operation(cluster.id, missing_source_op, runner=runner_400))
    assert missing_exc.value.status_code == 400
    assert missing_exc.value.code == "operation_invalid"
    assert missing_exc.value.operation_id == "chart.missing"

    for bad_fm in ("--kubeconfig=/tmp/evil", "-f", "bad space", "a=b", "line\nbreak"):
        bad_fm_op = _custom_operation(
            "chart.bad-fm",
            apply=OperationApply(
                kind="manifests_from_chart",
                manifests_source=ChartCRDSource(
                    oci_ref="oci://registry.k8s.io/lws/charts/lws",
                    version="0.8.0",
                    field_manager=bad_fm,
                ),
            ),
        )
        with pytest.raises(execution.OperationExecutionError) as fm_exc:
            asyncio.run(execution.execute_user_operation(cluster.id, bad_fm_op, runner=runner_400))
        assert fm_exc.value.status_code == 400
        assert fm_exc.value.code == "operation_invalid"
        assert fm_exc.value.operation_id == "chart.bad-fm"

    assert resolve_called == []
    assert runner_400.calls == []


def test_executor_manifests_from_chart_skip_if_driver_ready_skips_resolve_apply_and_invalidation(monkeypatch):
    import asyncio

    from llm_d_lens.cluster.operations import ChartCRDSource

    cluster = _cluster("executor-chart-skip-driver")
    invalidated: list[str] = []
    resolved_calls: list[bool] = []
    monkeypatch.setattr(execution, "invalidate_cluster_discovery_cache", lambda cid: invalidated.append(cid))
    monkeypatch.setattr(execution, "resolve_chart_crds", lambda _src: resolved_calls.append(True))

    skipped_op = _custom_operation(
        "chart.driver-crds",
        apply=OperationApply(
            kind="manifests_from_chart",
            manifests_source=ChartCRDSource(oci_ref="oci://registry.k8s.io/lws/charts/lws", version="0.8.0"),
            wait=(OperationWait(kind="crd-established", target="crd/widgets.example.io", timeout_seconds=5),),
            skip_if_driver_ready="name_contains=custom-driver",
        ),
    )

    class _ReadyDriverRunner(_OperationRunner):
        async def run(self, argv, **kwargs):  # noqa: ANN001, ANN003
            if tuple(argv[:3]) == ("kubectl", "get", "daemonsets"):
                self.calls.append({"argv": tuple(argv)})
                payload = {
                    "items": [
                        {
                            "metadata": {"name": "custom-driver-ds", "namespace": "kube-system"},
                            "status": {"desiredNumberScheduled": 2, "numberReady": 2},
                        }
                    ]
                }
                return CommandResult(tuple(argv), 0, json.dumps(payload), "")
            return await super().run(argv, **kwargs)

    runner = _ReadyDriverRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, skipped_op, runner=runner))

    assert resolved_calls == []
    assert invalidated == []
    assert [call["argv"][:3] for call in runner.calls] == [("kubectl", "get", "daemonsets")]


def test_executor_crd_established_invalidates_discovery_cache_on_success_and_partial_failure(monkeypatch):
    import asyncio

    cluster = _cluster("executor-nfd-cache-invalidation")
    state = _store_plan_state(cluster, accelerators=[{"vendor": "intel", "mode": "plugin"}])
    operations = cluster_router.build_operations(state.plan, cluster_id=cluster.id)
    nfd_op = next(op for op in operations if op.id == "accelerator.nfd")
    assert any(wait.kind == "crd-established" for wait in nfd_op.apply.wait)

    events: list[str] = []
    monkeypatch.setattr(execution, "invalidate_cluster_discovery_cache", lambda cid: events.append(f"invalidate:{cid}"))

    # 1. Happy path: apply -k + crd-established wait -> invalidates after wait.
    ok_runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, nfd_op, runner=ok_runner))
    ok_calls = [call for call in ok_runner.calls if call["argv"][:3] != ("kubectl", "get", "crd")]
    assert ok_calls[0]["argv"][:2] == ("bash", "-s")
    assert ok_calls[1]["argv"][:3] == ("kubectl", "wait", "--for=condition=Established")
    assert events == [f"invalidate:{cluster.id}"]

    # 2. Partial apply failure: invalidates discovery cache and preserves OperationExecutionError.
    events.clear()

    class _FailingApplyRunner(_OperationRunner):
        async def run(self, argv, **_kwargs):  # noqa: ANN001, ANN003
            return CommandResult(tuple(argv), 1, "", "apply failed halfway")

    with pytest.raises(execution.OperationExecutionError) as apply_exc:
        asyncio.run(execution.execute_user_operation(cluster.id, nfd_op, runner=_FailingApplyRunner()))
    assert apply_exc.value.status_code == 502
    assert events == [f"invalidate:{cluster.id}"]

    # 3. Wait failure + invalidator raising an unexpected error: original OperationWaitFailedError is NOT masked.
    short_nfd = _custom_operation(
        "accelerator.nfd",
        apply=OperationApply(
            kind="command",
            argv=nfd_op.apply.argv,
            wait=(
                OperationWait(kind="crd-established", target="crd/nodefeaturerules.nfd.k8s-sigs.io", timeout_seconds=1),
            ),
        ),
    )

    class _FailingWaitRunner(_OperationRunner):
        async def run(self, argv, **kwargs):  # noqa: ANN001, ANN003
            if tuple(argv[:2]) == ("kubectl", "wait"):
                return CommandResult(tuple(argv), 1, "", "timed out")
            return await super().run(argv, **kwargs)

    def broken_invalidator(cid):
        events.append(f"broken:{cid}")
        raise RuntimeError("cache dir busy")

    events.clear()
    monkeypatch.setattr(execution, "invalidate_cluster_discovery_cache", broken_invalidator)
    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution.execute_user_operation(cluster.id, short_nfd, runner=_FailingWaitRunner()))
    assert events == [f"broken:{cluster.id}"]


def test_executor_create_if_absent_omits_namespace_flag_for_cluster_scoped_namespace_manifests():
    import asyncio

    cluster = _cluster("executor-ns-no-flag")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "gke", "namespace": LENS_NAMESPACE, "namespaceMode": "create", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operations = cluster_router.build_operations(state.plan, cluster_id=cluster.id)

    for op_id, expected_ns in (
        ("gateway.namespace", state.plan.gateway.namespace),
        ("lws.namespace", LENS_NAMESPACE),
    ):
        op = next(item for item in operations if item.id == op_id)
        runner = _OperationRunner(namespace_exists=False)
        asyncio.run(execution.execute_user_operation(cluster.id, op, runner=runner))
        assert runner.calls[0]["argv"] == ("kubectl", "get", "namespace", expected_ns)
        assert runner.calls[1]["argv"] == ("kubectl", "apply", "-f", "-")
        assert "--namespace" not in runner.calls[1]["argv"]

    # Even when a synthetic Namespace operation sets apply.namespace, cluster-scoped Namespace omits --namespace.
    synthetic_ns = _custom_operation(
        "synthetic.namespace",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "team-x"}},),
            namespace="team-x",
            create_if_absent=True,
        ),
    )
    synth_runner = _OperationRunner(namespace_exists=False)
    asyncio.run(execution.execute_user_operation(cluster.id, synthetic_ns, runner=synth_runner))
    assert synth_runner.calls[0]["argv"] == ("kubectl", "get", "namespace", "team-x")
    assert synth_runner.calls[1]["argv"] == ("kubectl", "apply", "-f", "-")

    # Namespaced non-Namespace manifests continue to pass --namespace.
    cm_op = _custom_operation(
        "namespaced.cm",
        apply=OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "cfg"}},),
            namespace="team-x",
        ),
    )
    cm_runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, cm_op, runner=cm_runner))
    assert cm_runner.calls[0]["argv"] == ("kubectl", "apply", "--namespace", "team-x", "-f", "-")


def test_wait_for_operation_slices_kubectl_timeout_with_subprocess_grace_buffer(monkeypatch):
    import asyncio

    now = [1000.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(execution.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    # 1. Standard kubectl wait / rollout slices to 60s with +10s grace; gateway-programmed slices to 15s + 10s; helm uses 30s + 10s.
    cases = [
        (
            OperationWait(kind="rollout", target="deployment/istiod", namespace="istio-system", timeout_seconds=300),
            "--timeout=60s",
            70,
        ),
        (
            OperationWait(
                kind="gateway-programmed",
                target="gateway/lens-gateway",
                namespace=LENS_NAMESPACE,
                timeout_seconds=300,
            ),
            "--timeout=15s",
            25,
        ),
        (
            OperationWait(kind="pvc-bound", target="pvc/cache", namespace="cache-ns", timeout_seconds=7),
            "--timeout=7s",
            17,
        ),
        (
            OperationWait(kind="helm", target="envoy-gateway", namespace=LENS_NAMESPACE, timeout_seconds=900),
            None,
            40,
        ),
    ]
    op = _custom_operation(
        "wait.slice",
        apply=OperationApply(kind="command", argv=("true",)),
    )
    for wait, expected_flag, expected_runner_timeout in cases:
        runner = _OperationRunner()
        asyncio.run(execution._wait_for_operation(runner, op, wait))
        assert len(runner.calls) == 1
        call = runner.calls[0]
        assert call["timeout"] == expected_runner_timeout
        if expected_flag is not None:
            assert call["argv"][-1] == expected_flag
            kubectl_seconds = int(expected_flag.removeprefix("--timeout=").removesuffix("s"))
            assert call["timeout"] > kubectl_seconds

    # 2. Repeated slice timeouts cleanly raise OperationWaitFailedError (504), not 502 subprocess TimeoutError.
    class _ExpiringWaitRunner(_OperationRunner):
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            self.calls.append({"argv": tuple(argv), "input": input, "timeout": timeout})
            flag = argv[-1]
            assert flag.startswith("--timeout=")
            slice_sec = int(flag.removeprefix("--timeout=").removesuffix("s"))
            assert timeout == slice_sec + 10
            now[0] += slice_sec
            return CommandResult(tuple(argv), 1, "", "error: timed out waiting for the condition")

    sleeps.clear()
    expiring_runner = _ExpiringWaitRunner()
    with pytest.raises(execution.OperationWaitFailedError) as wait_exc:
        asyncio.run(
            execution._wait_for_operation(
                expiring_runner,
                op,
                OperationWait(kind="rollout", target="deployment/app", namespace="team-a", timeout_seconds=130),
            )
        )
    assert wait_exc.value.status_code == 504
    assert [c["argv"][-1] for c in expiring_runner.calls] == ["--timeout=60s", "--timeout=60s", "--timeout=8s"]
    assert [c["timeout"] for c in expiring_runner.calls] == [70, 70, 18]
    assert sleeps == [1, 1]


def _address_not_assigned_gateway_json(
    *,
    name: str = "lens-gateway",
    namespace: str = "lens-gateway",
    gateway_class_name: str = "istio",
    list_envelope: bool = False,
) -> str:
    gateway_obj = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "Gateway",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {"gatewayClassName": gateway_class_name},
        "status": {
            "conditions": [
                {"type": "Accepted", "status": "True", "reason": "Accepted"},
                {"type": "Programmed", "status": "False", "reason": "AddressNotAssigned"},
            ]
        },
    }
    if list_envelope:
        return json.dumps({"apiVersion": "v1", "kind": "List", "items": [gateway_obj]})
    return json.dumps(gateway_obj)


def test_istio_gateway_manifests_falls_back_to_nodeport_on_address_not_assigned(monkeypatch):
    import asyncio

    import yaml

    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    class _IstioBareMetalRunner(_OperationRunner):
        def __init__(self, *, gateway_json: str):
            super().__init__()
            self.gateway_json = gateway_json
            self.wait_attempts = 0
            self.patched = False

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:3] == ("kubectl", "wait", "--for=condition=Programmed"):
                self.wait_attempts += 1
                if self.patched:
                    return CommandResult(cmd, 0, "gateway.gateway.networking.k8s.io/lens-gateway condition met", "")
                return CommandResult(cmd, 1, "", "error: timed out waiting for the condition on gateways/lens-gateway")
            if cmd[:3] == ("kubectl", "get", "gateway/lens-gateway"):
                return CommandResult(cmd, 0, self.gateway_json, "")
            if cmd[:2] == ("kubectl", "patch"):
                self.patched = True
                return CommandResult(cmd, 0, "gateway.gateway.networking.k8s.io/lens-gateway patched", "")
            return CommandResult(cmd, 0, "", "")

    # 1. Default Istio gateway.manifests (no explicit NodePort): switches to type: NodePort without ports block.
    cluster = _cluster("istio-fallback-default")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )
    runner = _IstioBareMetalRunner(gateway_json=_address_not_assigned_gateway_json())
    asyncio.run(execution.execute_user_operation(cluster.id, gw_op, runner=runner))

    assert sleeps == []
    assert [call["argv"][:2] for call in runner.calls] == [
        ("kubectl", "apply"),
        ("kubectl", "wait"),
        ("kubectl", "get"),
        ("kubectl", "apply"),
        ("kubectl", "patch"),
        ("kubectl", "wait"),
    ]
    assert runner.calls[1]["argv"][-1] == "--timeout=15s"
    assert runner.calls[1]["timeout"] == 25
    assert runner.calls[2]["argv"] == (
        "kubectl",
        "get",
        "gateway/lens-gateway",
        "--namespace",
        LENS_NAMESPACE,
        "-o",
        "json",
    )
    assert runner.calls[2]["timeout"] == 25

    cm_apply = runner.calls[3]
    assert cm_apply["argv"] == ("kubectl", "apply", "--namespace", LENS_NAMESPACE, "-f", "-")
    cm_doc = yaml.safe_load(cm_apply["input"])
    assert cm_doc == {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "lens-gateway-config", "namespace": LENS_NAMESPACE},
        "data": {"service": "spec:\n  type: NodePort\n"},
    }

    gw_patch = runner.calls[4]
    assert gw_patch["argv"][:6] == (
        "kubectl",
        "patch",
        "gateway/lens-gateway",
        "--namespace",
        LENS_NAMESPACE,
        "--type=merge",
    )
    assert gw_patch["argv"][6] == "-p"
    assert json.loads(gw_patch["argv"][7]) == {
        "spec": {
            "infrastructure": {
                "parametersRef": {
                    "group": "",
                    "kind": "ConfigMap",
                    "name": "lens-gateway-config",
                }
            }
        }
    }

    # 2. Explicit nodePort in manifest ConfigMap (e.g. LoadBalancer + port=30080): preserves nodePort on fallback.
    monkeypatch.setenv("LENS_GATEWAY_SERVICE_TYPE", "LoadBalancer")
    cluster_np = _cluster("istio-fallback-nodeport")
    state_np = _store_plan_state(
        cluster_np,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway", "port": 30080},
    )
    gw_op_np = next(
        op
        for op in cluster_router.build_operations(state_np.plan, cluster_id=cluster_np.id)
        if op.id == "gateway.manifests"
    )
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)

    runner_np = _IstioBareMetalRunner(gateway_json=_address_not_assigned_gateway_json())
    asyncio.run(execution.execute_user_operation(cluster_np.id, gw_op_np, runner=runner_np))
    cm_np_doc = yaml.safe_load(runner_np.calls[3]["input"])
    assert yaml.safe_load(cm_np_doc["data"]["service"]) == {
        "spec": {
            "type": "NodePort",
            "ports": [{"name": "http", "port": 80, "nodePort": 30080}],
        }
    }

    # 3. Pre-existing Istio GatewayClass (GatewayClass omitted from manifests, detected via Gateway / live JSON).
    gw_without_class = _custom_operation(
        "gateway.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "gateway.networking.k8s.io/v1",
                    "kind": "Gateway",
                    "metadata": {"name": "lens-gateway", "namespace": LENS_NAMESPACE},
                    "spec": {"listeners": [{"name": "http", "protocol": "HTTP", "port": 80}]},
                },
            ),
            namespace=LENS_NAMESPACE,
            wait=(
                OperationWait(
                    kind="gateway-programmed",
                    target="gateway/lens-gateway",
                    namespace=LENS_NAMESPACE,
                    timeout_seconds=60,
                ),
            ),
        ),
    )
    runner_live = _IstioBareMetalRunner(
        gateway_json=_address_not_assigned_gateway_json(gateway_class_name="istio", list_envelope=True)
    )
    asyncio.run(execution.execute_user_operation(cluster.id, gw_without_class, runner=runner_live))
    assert runner_live.patched is True
    assert runner_live.wait_attempts == 2


def test_istio_gateway_manifests_nodeport_fallback_retries_only_once_then_times_out(monkeypatch):
    import asyncio

    now = [500.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(execution.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    cluster = _cluster("istio-fallback-once")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )

    class _AlwaysPendingRunner(_OperationRunner):
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:3] == ("kubectl", "wait", "--for=condition=Programmed"):
                slice_sec = int(cmd[-1].removeprefix("--timeout=").removesuffix("s"))
                now[0] += slice_sec
                return CommandResult(cmd, 1, "", "timed out")
            if cmd[:3] == ("kubectl", "get", "gateway/lens-gateway"):
                return CommandResult(cmd, 0, _address_not_assigned_gateway_json(), "")
            return CommandResult(cmd, 0, "", "")

    runner = _AlwaysPendingRunner()
    short_wait = OperationWait(
        kind="gateway-programmed",
        target="gateway/lens-gateway",
        namespace=LENS_NAMESPACE,
        timeout_seconds=40,
    )
    with pytest.raises(execution.OperationWaitFailedError) as exc_info:
        asyncio.run(execution._wait_for_operation(runner, gw_op, short_wait))
    assert exc_info.value.operation_id == "gateway.manifests"
    assert exc_info.value.status_code == 504

    get_calls = [c for c in runner.calls if c["argv"][:2] == ("kubectl", "get")]
    apply_calls = [c for c in runner.calls if c["argv"][:2] == ("kubectl", "apply")]
    patch_calls = [c for c in runner.calls if c["argv"][:2] == ("kubectl", "patch")]
    wait_calls = [c for c in runner.calls if c["argv"][:2] == ("kubectl", "wait")]
    assert len(get_calls) == 1
    assert len(apply_calls) == 1
    assert len(patch_calls) == 1
    assert len(wait_calls) >= 2

    # When deadline already expired during the initial wait, do NOT apply/patch after deadline.
    expired_runner = _AlwaysPendingRunner()
    tiny_wait = OperationWait(
        kind="gateway-programmed",
        target="gateway/lens-gateway",
        namespace=LENS_NAMESPACE,
        timeout_seconds=10,
    )
    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution._wait_for_operation(expired_runner, gw_op, tiny_wait))
    assert [c["argv"][:2] for c in expired_runner.calls] == [("kubectl", "wait")]


def test_istio_gateway_manifests_working_loadbalancer_skips_nodeport_fallback():
    import asyncio

    cluster = _cluster("istio-working-lb")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )
    runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, gw_op, runner=runner))

    assert [call["argv"][:2] for call in runner.calls] == [
        ("kubectl", "apply"),
        ("kubectl", "wait"),
    ]


@pytest.mark.parametrize("provider", ["gke"])
def test_non_istio_gateways_and_malformed_inputs_never_trigger_istio_nodeport_fallback(monkeypatch, provider):
    import asyncio

    now = [2000.0]

    def fake_monotonic() -> float:
        return now[0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(execution.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    cluster = _cluster(f"non-istio-{provider}")
    state = _store_plan_state(
        cluster,
        gateway={"provider": provider, "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )

    class _NonIstioWaitFailRunner(_OperationRunner):
        def __init__(self, *, stdout: str):
            super().__init__()
            self.stdout = stdout

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:2] == ("kubectl", "wait"):
                slice_sec = int(cmd[-1].removeprefix("--timeout=").removesuffix("s"))
                now[0] += slice_sec
                return CommandResult(cmd, 1, "", "timed out")
            if cmd[:2] == ("kubectl", "get"):
                return CommandResult(cmd, 0, self.stdout, "")
            return CommandResult(cmd, 0, "", "")

    runner = _NonIstioWaitFailRunner(
        stdout=_address_not_assigned_gateway_json(gateway_class_name=provider),
    )
    wait = OperationWait(
        kind="gateway-programmed",
        target="gateway/lens-gateway",
        namespace=LENS_NAMESPACE,
        timeout_seconds=20,
    )
    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution._wait_for_operation(runner, gw_op, wait))

    assert all(call["argv"][:2] == ("kubectl", "wait") for call in runner.calls)

    # Malformed JSON, missing gateway/ prefix, and missing namespace also fail safely without mutating.
    istio_op = _custom_operation(
        "gateway.manifests",
        apply=OperationApply(
            kind="manifests",
            manifests=(
                {
                    "apiVersion": "gateway.networking.k8s.io/v1",
                    "kind": "GatewayClass",
                    "metadata": {"name": "istio"},
                    "spec": {"controllerName": "istio.io/gateway-controller"},
                },
            ),
            namespace=LENS_NAMESPACE,
        ),
    )
    for bad_wait, bad_stdout in (
        (
            OperationWait(
                kind="gateway-programmed",
                target="gateway/lens-gateway",
                namespace=LENS_NAMESPACE,
                timeout_seconds=20,
            ),
            "{not-valid-json",
        ),
        (
            OperationWait(
                kind="gateway-programmed",
                target="lens-gateway",
                namespace=LENS_NAMESPACE,
                timeout_seconds=20,
            ),
            _address_not_assigned_gateway_json(),
        ),
        (
            OperationWait(
                kind="gateway-programmed",
                target="gateway/lens-gateway",
                namespace=None,
                timeout_seconds=20,
            ),
            _address_not_assigned_gateway_json(),
        ),
        (
            OperationWait(
                kind="gateway-programmed",
                target=f"gateway/{'a' * 64}",
                namespace=LENS_NAMESPACE,
                timeout_seconds=20,
            ),
            _address_not_assigned_gateway_json(),
        ),
        (
            OperationWait(
                kind="gateway-programmed",
                target=f"gateway/{'a' * 60}",
                namespace=LENS_NAMESPACE,
                timeout_seconds=20,
            ),
            _address_not_assigned_gateway_json(),
        ),
    ):
        bad_runner = _NonIstioWaitFailRunner(stdout=bad_stdout)
        with pytest.raises(execution.OperationWaitFailedError):
            asyncio.run(execution._wait_for_operation(bad_runner, istio_op, bad_wait))
        assert not any(call["argv"][:2] in {("kubectl", "apply"), ("kubectl", "patch")} for call in bad_runner.calls)


def test_envoy_and_agentgateway_manifests_fall_back_to_nodeport_and_preserve_port(monkeypatch):
    import asyncio

    import yaml

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    class _ProviderFallbackRunner(_OperationRunner):
        def __init__(self, *, gateway_json: str):
            super().__init__()
            self.gateway_json = gateway_json
            self.patched = False

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:3] == ("kubectl", "wait", "--for=condition=Programmed"):
                if self.patched:
                    return CommandResult(cmd, 0, "condition met", "")
                return CommandResult(cmd, 1, "", "timed out")
            if cmd[:3] == ("kubectl", "get", "gateway/lens-gateway"):
                return CommandResult(cmd, 0, self.gateway_json, "")
            if cmd[:2] == ("kubectl", "patch"):
                self.patched = True
                return CommandResult(cmd, 0, "patched", "")
            return CommandResult(cmd, 0, "", "")

    # 1. Envoy AI Gateway default + LoadBalancer with port=30080
    cluster_envoy = _cluster("envoy-fallback-default")
    state_envoy = _store_plan_state(
        cluster_envoy,
        gateway={"provider": "envoy-ai-gateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    op_envoy = next(
        op
        for op in cluster_router.build_operations(state_envoy.plan, cluster_id=cluster_envoy.id)
        if op.id == "gateway.manifests"
    )
    runner_envoy = _ProviderFallbackRunner(
        gateway_json=_address_not_assigned_gateway_json(gateway_class_name="envoy-ai-gateway")
    )
    asyncio.run(execution.execute_user_operation(cluster_envoy.id, op_envoy, runner=runner_envoy))
    envoy_doc = yaml.safe_load(runner_envoy.calls[3]["input"])
    assert envoy_doc == {
        "apiVersion": "gateway.envoyproxy.io/v1alpha1",
        "kind": "EnvoyProxy",
        "metadata": {"name": "lens-gateway-proxy", "namespace": LENS_NAMESPACE},
        "spec": {"provider": {"type": "Kubernetes", "kubernetes": {"envoyService": {"type": "NodePort"}}}},
    }
    assert json.loads(runner_envoy.calls[4]["argv"][7]) == {
        "spec": {
            "infrastructure": {
                "parametersRef": {
                    "group": "gateway.envoyproxy.io",
                    "kind": "EnvoyProxy",
                    "name": "lens-gateway-proxy",
                }
            }
        }
    }

    monkeypatch.setenv("LENS_GATEWAY_SERVICE_TYPE", "LoadBalancer")
    cluster_envoy_np = _cluster("envoy-fallback-nodeport")
    state_envoy_np = _store_plan_state(
        cluster_envoy_np,
        gateway={"provider": "envoy-ai-gateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway", "port": 30080},
    )
    op_envoy_np = next(
        op
        for op in cluster_router.build_operations(state_envoy_np.plan, cluster_id=cluster_envoy_np.id)
        if op.id == "gateway.manifests"
    )
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)
    runner_envoy_np = _ProviderFallbackRunner(
        gateway_json=_address_not_assigned_gateway_json(gateway_class_name="envoy-ai-gateway")
    )
    asyncio.run(execution.execute_user_operation(cluster_envoy_np.id, op_envoy_np, runner=runner_envoy_np))
    envoy_np_doc = yaml.safe_load(runner_envoy_np.calls[3]["input"])
    assert envoy_np_doc["spec"]["provider"]["kubernetes"]["envoyService"] == {
        "type": "NodePort",
        "patch": {"type": "StrategicMerge", "value": {"spec": {"ports": [{"port": 80, "nodePort": 30080}]}}},
    }

    # 2. Agentgateway default + LoadBalancer with port=30081
    cluster_agw = _cluster("agw-fallback-default")
    state_agw = _store_plan_state(
        cluster_agw,
        gateway={"provider": "agentgateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    op_agw = next(
        op
        for op in cluster_router.build_operations(state_agw.plan, cluster_id=cluster_agw.id)
        if op.id == "gateway.manifests"
    )
    runner_agw = _ProviderFallbackRunner(
        gateway_json=_address_not_assigned_gateway_json(gateway_class_name="agentgateway")
    )
    asyncio.run(execution.execute_user_operation(cluster_agw.id, op_agw, runner=runner_agw))
    agw_doc = yaml.safe_load(runner_agw.calls[3]["input"])
    assert agw_doc == {
        "apiVersion": "agentgateway.dev/v1alpha1",
        "kind": "AgentgatewayParameters",
        "metadata": {"name": "lens-gateway-params", "namespace": LENS_NAMESPACE},
        "spec": {"service": {"spec": {"type": "NodePort"}}},
    }
    assert json.loads(runner_agw.calls[4]["argv"][7]) == {
        "spec": {
            "infrastructure": {
                "parametersRef": {
                    "group": "agentgateway.dev",
                    "kind": "AgentgatewayParameters",
                    "name": "lens-gateway-params",
                }
            }
        }
    }

    monkeypatch.setenv("LENS_GATEWAY_SERVICE_TYPE", "LoadBalancer")
    cluster_agw_np = _cluster("agw-fallback-nodeport")
    state_agw_np = _store_plan_state(
        cluster_agw_np,
        gateway={"provider": "agentgateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway", "port": 30081},
    )
    op_agw_np = next(
        op
        for op in cluster_router.build_operations(state_agw_np.plan, cluster_id=cluster_agw_np.id)
        if op.id == "gateway.manifests"
    )
    monkeypatch.delenv("LENS_GATEWAY_SERVICE_TYPE", raising=False)
    runner_agw_np = _ProviderFallbackRunner(
        gateway_json=_address_not_assigned_gateway_json(gateway_class_name="agentgateway")
    )
    asyncio.run(execution.execute_user_operation(cluster_agw_np.id, op_agw_np, runner=runner_agw_np))
    agw_np_doc = yaml.safe_load(runner_agw_np.calls[3]["input"])
    assert agw_np_doc["spec"]["service"]["spec"] == {
        "type": "NodePort",
        "ports": [{"name": "http", "port": 80, "nodePort": 30081}],
    }


@pytest.mark.parametrize(
    ("provider", "expected_svc_ns"),
    [
        ("istio", LENS_NAMESPACE),
        ("envoy-ai-gateway", LENS_NAMESPACE),
        ("agentgateway", LENS_NAMESPACE),
    ],
)
def test_gateway_manifests_backing_lb_pending_falls_back_after_two_slices(monkeypatch, provider, expected_svc_ns):
    import asyncio

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    cluster = _cluster(f"pending-lb-{provider}")
    state = _store_plan_state(
        cluster,
        gateway={"provider": provider, "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )

    pending_gateway = json.dumps(
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "Gateway",
            "metadata": {"name": "lens-gateway", "namespace": LENS_NAMESPACE},
            "spec": {"gatewayClassName": provider},
            "status": {
                "conditions": [
                    {"type": "Accepted", "status": "True", "reason": "Accepted"},
                    {"type": "Programmed", "status": "False", "reason": "Pending"},
                ]
            },
        }
    )
    pending_svc = json.dumps(
        {
            "apiVersion": "v1",
            "kind": "List",
            "items": [{"spec": {"type": "LoadBalancer"}, "status": {"loadBalancer": {}}}],
        }
    )

    class _PendingLbRunner(_OperationRunner):
        def __init__(self):
            super().__init__()
            self.patched = False

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:2] == ("kubectl", "wait"):
                if self.patched:
                    return CommandResult(cmd, 0, "condition met", "")
                return CommandResult(cmd, 1, "", "timed out")
            if cmd[:3] == ("kubectl", "get", "gateway/lens-gateway"):
                return CommandResult(cmd, 0, pending_gateway, "")
            if cmd[:3] == ("kubectl", "get", "svc"):
                assert expected_svc_ns in cmd
                return CommandResult(cmd, 0, pending_svc, "")
            if cmd[:2] == ("kubectl", "patch"):
                self.patched = True
                return CommandResult(cmd, 0, "patched", "")
            return CommandResult(cmd, 0, "", "")

    runner = _PendingLbRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, gw_op, runner=runner))
    assert runner.patched is True
    assert len([c for c in runner.calls if c["argv"][:2] == ("kubectl", "wait")]) == 3
    assert len([c for c in runner.calls if c["argv"][:3] == ("kubectl", "get", "svc")]) == 1


@pytest.mark.parametrize("provider", ["istio", "envoy-ai-gateway", "agentgateway"])
@pytest.mark.parametrize("service_type", ["NodePort", "ClusterIP"])
def test_gateway_manifests_explicit_nodeport_or_clusterip_skips_fallback(monkeypatch, provider, service_type):
    import asyncio

    now = [3000.0]

    def fake_monotonic() -> float:
        return now[0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(execution.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(execution.asyncio, "sleep", fake_sleep)

    cluster = _cluster(f"explicit-{provider}-{service_type}")
    state = _store_plan_state(
        cluster,
        gateway={
            "provider": provider,
            "namespace": LENS_NAMESPACE,
            "name": "lens-gateway",
            "serviceType": service_type,
        },
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )

    class _TimeoutOnlyRunner(_OperationRunner):
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:2] == ("kubectl", "wait"):
                slice_sec = int(cmd[-1].removeprefix("--timeout=").removesuffix("s"))
                now[0] += slice_sec
                return CommandResult(cmd, 1, "", "timed out")
            return CommandResult(cmd, 0, "", "")

    runner = _TimeoutOnlyRunner()
    wait = OperationWait(
        kind="gateway-programmed",
        target="gateway/lens-gateway",
        namespace=LENS_NAMESPACE,
        timeout_seconds=20,
    )
    with pytest.raises(execution.OperationWaitFailedError):
        asyncio.run(execution._wait_for_operation(runner, gw_op, wait))
    assert all(call["argv"][:2] == ("kubectl", "wait") for call in runner.calls)


@pytest.mark.parametrize(
    ("stage", "stderr", "expected_exc"),
    [
        (
            "get",
            "Error from server (Forbidden): gateways.gateway.networking.k8s.io is forbidden",
            execution.OperationPermissionError,
        ),
        ("get", "error: You must be logged in to the server (Unauthorized)", execution.OperationUnauthorizedError),
        ("apply", "Error from server (Forbidden): configmaps is forbidden", execution.OperationPermissionError),
        ("apply", "Error from server (Unauthorized): Unauthorized", execution.OperationUnauthorizedError),
        (
            "patch",
            "Error from server (Forbidden): gateways.gateway.networking.k8s.io is forbidden",
            execution.OperationPermissionError,
        ),
        ("patch", "error: You must be logged in to the server (Unauthorized)", execution.OperationUnauthorizedError),
    ],
)
def test_istio_gateway_nodeport_fallback_propagates_401_and_403_errors(stage, stderr, expected_exc):
    import asyncio

    cluster = _cluster(f"istio-auth-{stage}-{expected_exc.__name__}")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    gw_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.manifests"
    )

    class _AuthFailureRunner(_OperationRunner):
        def __init__(self):
            super().__init__()
            self.initial_applied = False

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            self.calls.append({"argv": cmd, "input": input, "timeout": timeout})
            if cmd[:2] == ("kubectl", "apply"):
                if not self.initial_applied:
                    self.initial_applied = True
                    return CommandResult(cmd, 0, "", "")
                if stage == "apply":
                    return CommandResult(cmd, 1, "", stderr)
                return CommandResult(cmd, 0, "", "")
            if cmd[:2] == ("kubectl", "wait"):
                return CommandResult(cmd, 1, "", "timed out")
            if cmd[:2] == ("kubectl", "get"):
                if stage == "get":
                    return CommandResult(cmd, 1, "", stderr)
                return CommandResult(cmd, 0, _address_not_assigned_gateway_json(), "")
            if cmd[:2] == ("kubectl", "patch"):
                if stage == "patch":
                    return CommandResult(cmd, 1, "", stderr)
                return CommandResult(cmd, 0, "", "")
            return CommandResult(cmd, 0, "", "")

    with pytest.raises(expected_exc) as exc_info:
        asyncio.run(execution.execute_user_operation(cluster.id, gw_op, runner=_AuthFailureRunner()))
    assert exc_info.value.operation_id == "gateway.manifests"


def _make_istioctl_tar_gz(entries: list[tuple[str, bytes, int, str]]) -> bytes:
    """Build an in-memory ``.tar.gz`` from ``(name, data, tar_type, linkname)`` tuples."""
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data, tar_type, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.type = tar_type
            info.size = len(data) if tar_type == tarfile.REGTYPE else 0
            info.linkname = linkname
            info.mode = 0o755 if tar_type == tarfile.DIRTYPE else 0o644
            tar.addfile(info, io.BytesIO(data) if tar_type == tarfile.REGTYPE else None)
    return buf.getvalue()


def _install_fake_httpx(monkeypatch, handler):
    import httpx

    class _FakeResponse:
        def __init__(self, content: bytes, status_code: int = 200):
            self.content = content
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                request = httpx.Request("GET", "https://example.invalid/istioctl.tar.gz")
                response = httpx.Response(self.status_code, request=request)
                raise httpx.HTTPStatusError("http error", request=request, response=response)

    class _FakeClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, url: str):
            payload = handler(url)
            if isinstance(payload, int):
                return _FakeResponse(b"", status_code=payload)
            return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "Client", _FakeClient)


def test_executor_istio_provider_resolves_istioctl_in_worker_thread_and_executes_api(monkeypatch, tmp_path):
    import asyncio
    import threading

    from llm_d_lens.model_service import gateway_providers
    from llm_d_lens.versions import gateway_provider_version

    expected_version = gateway_provider_version("istio")
    assert expected_version
    resolved_bin = tmp_path / "istioctl-bin"
    resolved_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    main_thread = threading.get_ident()
    resolver_calls: list[tuple[str, int]] = []

    def fake_ensure_istioctl(version: str):
        resolver_calls.append((version, threading.get_ident()))
        return resolved_bin

    monkeypatch.setattr(execution, "ensure_istioctl", fake_ensure_istioctl)

    cluster = _cluster("istio-provider-unit")
    state = _store_plan_state(
        cluster,
        gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
    )
    provider_op = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "gateway.provider.0"
    )
    assert provider_op.apply.kind == "command"
    assert provider_op.apply.tool == "istioctl"
    assert provider_op.apply.tool_version == expected_version

    runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, provider_op, runner=runner))

    assert resolver_calls == [(expected_version, resolver_calls[0][1])]
    assert resolver_calls[0][1] != main_thread
    assert len(runner.calls) == 3
    nodes_call, install_call, rollout_call = runner.calls
    assert nodes_call["argv"] == ("kubectl", "get", "nodes", "-o", "json")
    assert install_call["argv"] == (str(resolved_bin), *provider_op.apply.argv[1:])
    assert install_call["timeout"] == 900
    assert rollout_call["argv"][:4] == ("kubectl", "rollout", "status", "deployment/istiod")

    # Explicit apply_options.timeout_seconds overrides the 900s default.
    override_op = _custom_operation(
        "gateway.provider.override",
        apply=OperationApply(
            kind="command",
            argv=("istioctl", "install", "-y"),
            tool="istioctl",
            tool_version=expected_version,
            apply_options=ApplyOptions(timeout_seconds=120),
        ),
    )
    override_runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, override_op, runner=override_runner))
    assert override_runner.calls[1]["timeout"] == 120

    # Patching gateway_providers.ensure_istioctl directly also works when execution.ensure_istioctl is default.
    monkeypatch.setattr(execution, "ensure_istioctl", execution._DEFAULT_ENSURE_ISTIOCTL)
    gw_calls: list[str] = []
    gw_bin = tmp_path / "istioctl-gw-seam"
    gw_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def fake_gw_ensure(version: str):
        gw_calls.append(version)
        return gw_bin

    monkeypatch.setattr(gateway_providers, "ensure_istioctl", fake_gw_ensure)
    seam_runner = _OperationRunner()
    asyncio.run(execution.execute_user_operation(cluster.id, provider_op, runner=seam_runner))
    assert gw_calls == [expected_version]
    assert seam_runner.calls[1]["argv"][0] == str(gw_bin)

    # Full /operations/gateway.provider.0/execute API happy path.
    api_cluster = _cluster("istio-provider-api")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            api_cluster,
            gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
        )
        api_state = _stored_state(api_cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(api_state, user_ids=("gateway.provider.0",)))
        api_runner = _OperationRunner()
        monkeypatch.setattr(execution, "_operation_runner", lambda _cid: api_runner)

        resp = client.post(
            f"/api/cluster/clusters/{api_cluster.id}/operations/gateway.provider.0/execute",
            headers=_headers(stored["planHash"]),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "user_done"
        assert api_runner.calls[0]["argv"] == ("kubectl", "get", "nodes", "-o", "json")
        assert api_runner.calls[1]["argv"][0] == str(gw_bin)
        assert api_runner.calls[1]["timeout"] == 900


def test_executor_tool_validation_fails_closed_without_invoking_resolver_or_runner(monkeypatch):
    import asyncio

    cluster = _cluster("executor-tool-validation")
    resolver_calls: list[str] = []
    monkeypatch.setattr(execution, "ensure_istioctl", lambda v: resolver_calls.append(v) or "/tmp/istioctl")
    runner = _OperationRunner()

    invalid_applies = [
        # Unknown / empty / non-str tool on command
        OperationApply(kind="command", argv=("istioctl", "install"), tool="foo", tool_version="1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install"), tool="", tool_version="1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install"), tool=123, tool_version="1.29.10"),  # type: ignore[arg-type]
        # tool="istioctl" with missing or invalid tool_version
        OperationApply(kind="command", argv=("istioctl", "install"), tool="istioctl", tool_version=None),
        OperationApply(kind="command", argv=("istioctl", "install"), tool="istioctl", tool_version=""),
        OperationApply(kind="command", argv=("istioctl", "install"), tool="istioctl", tool_version="v1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install"), tool="istioctl", tool_version="../1.29.10"),
        OperationApply(kind="command", argv=("istioctl", "install"), tool="istioctl", tool_version="1.29.10\n"),
        # tool="istioctl" with mismatched argv[0]
        OperationApply(kind="command", argv=("kubectl", "get", "pods"), tool="istioctl", tool_version="1.29.10"),
        # tool=None with unexpected tool_version
        OperationApply(kind="command", argv=("kubectl", "get", "pods"), tool=None, tool_version="1.29.10"),
        # Empty / invalid argv on command and helm
        OperationApply(kind="command", argv=()),
        OperationApply(kind="command", argv=("   ",)),
        OperationApply(kind="command", argv=("istioctl", 123)),  # type: ignore[arg-type]
        OperationApply(kind="helm", argv=()),
        OperationApply(kind="helm", argv=("",)),
        # tool or tool_version set on non-command kinds
        OperationApply(kind="helm", argv=("helm", "list"), tool="istioctl"),
        OperationApply(kind="helm", argv=("helm", "list"), tool_version="1.29.10"),
        OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "x"}},),
            tool="istioctl",
        ),
        OperationApply(
            kind="manifests",
            manifests=({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "x"}},),
            tool_version="1.29.10",
        ),
        OperationApply(kind="manifests_from_chart", tool="istioctl"),
        OperationApply(kind="manifests_from_chart", tool_version="1.29.10"),
    ]

    for index, bad_apply in enumerate(invalid_applies):
        op = _custom_operation(f"invalid.tool.{index}", apply=bad_apply)
        with pytest.raises(execution.OperationExecutionError) as exc_info:
            asyncio.run(execution.execute_user_operation(cluster.id, op, runner=runner))
        assert exc_info.value.status_code == 400, f"case {index} failed: {bad_apply}"
        assert exc_info.value.code == "operation_invalid"
        assert exc_info.value.operation_id == op.id

    # Unsupported kind="lens" preserves 409 operation_invalid.
    lens_op = _custom_operation("unsupported.lens", apply=OperationApply(kind="lens", tool="istioctl"))
    with pytest.raises(execution.OperationExecutionError) as lens_exc:
        asyncio.run(execution.execute_user_operation(cluster.id, lens_op, runner=runner))
    assert lens_exc.value.status_code == 409
    assert lens_exc.value.code == "operation_invalid"

    assert resolver_calls == []
    assert runner.calls == []


def test_executor_istioctl_resolution_runtime_failures_return_502(monkeypatch):
    import asyncio

    cluster = _cluster("executor-istioctl-502")
    runner = _OperationRunner()
    op = _custom_operation(
        "gateway.provider.0",
        apply=OperationApply(
            kind="command",
            argv=("istioctl", "install", "-y"),
            tool="istioctl",
            tool_version="1.29.10",
        ),
    )

    def fail_download(_version: str):
        raise RuntimeError("github unreachable")

    monkeypatch.setattr(execution, "ensure_istioctl", fail_download)
    with pytest.raises(execution.OperationExecutionError) as fail_exc:
        asyncio.run(execution.execute_user_operation(cluster.id, op, runner=runner))
    assert fail_exc.value.status_code == 502
    assert fail_exc.value.code == "operation_failed"
    assert fail_exc.value.operation_id == "gateway.provider.0"
    assert "could not obtain istioctl 1.29.10" in fail_exc.value.message
    assert runner.calls == []

    for bad_return in (None, "", "   ", 123, b"/tmp/istioctl"):
        monkeypatch.setattr(execution, "ensure_istioctl", lambda _v, _r=bad_return: _r)
        with pytest.raises(execution.OperationExecutionError) as bad_exc:
            asyncio.run(execution.execute_user_operation(cluster.id, op, runner=runner))
        assert bad_exc.value.status_code == 502
        assert bad_exc.value.code == "operation_failed"
        assert runner.calls == []

    # Direct OperationExecutionError from resolver is preserved rather than wrapped.
    def fail_exec(_version: str):
        raise execution.OperationExecutionError(
            "custom error",
            status_code=503,
            code="admin_script_source_unavailable",
            operation_id="gateway.provider.0",
        )

    monkeypatch.setattr(execution, "ensure_istioctl", fail_exec)
    with pytest.raises(execution.OperationExecutionError) as direct_exc:
        asyncio.run(execution.execute_user_operation(cluster.id, op, runner=runner))
    assert direct_exc.value.status_code == 503
    assert direct_exc.value.code == "admin_script_source_unavailable"

    # /execute API endpoint maps resolver runtime failure to 502 operation_failed.
    monkeypatch.setattr(execution, "ensure_istioctl", fail_download)
    api_cluster = _cluster("istio-provider-502-api")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            api_cluster,
            gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
        )
        api_state = _stored_state(api_cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(api_state, user_ids=("gateway.provider.0",)))
        api_runner = _OperationRunner()
        monkeypatch.setattr(execution, "_operation_runner", lambda _cid: api_runner)

        resp = client.post(
            f"/api/cluster/clusters/{api_cluster.id}/operations/gateway.provider.0/execute",
            headers=_headers(stored["planHash"]),
        )
        assert resp.status_code == 502, resp.text
        assert resp.json()["code"] == "operation_failed"
        assert api_runner.calls == []


def test_validate_istioctl_version_and_ensure_istioctl_rejects_bad_versions_before_http(monkeypatch, tmp_path):
    from llm_d_lens.model_service.gateway_providers import ensure_istioctl, validate_istioctl_version

    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    http_calls: list[str] = []
    _install_fake_httpx(monkeypatch, lambda url: http_calls.append(url) or b"")

    for valid in ("1.29.10", "1.29.0-alpha.0", "1.29.0-rc1", "1.29.0-beta.1.2"):
        assert validate_istioctl_version(valid) == valid

    for invalid in (
        None,
        123,
        "",
        "   ",
        "v1.29.10",
        "1.29",
        "1.29.10\n",
        "../1.29.10",
        "1.29.10/foo",
        "1.29.10\\foo",
        "1.29.10?a=1",
        "1.29.10#frag",
        "1.29.10%20",
        "1.29.10-",
        "1.29.10-rc..1",
        "1.29." + "0" * 60,
    ):
        with pytest.raises(ValueError, match="invalid istioctl version"):
            validate_istioctl_version(invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="invalid istioctl version"):
            ensure_istioctl(invalid)  # type: ignore[arg-type]

    assert http_calls == []


def test_ensure_istioctl_extracts_single_binary_caches_and_rejects_symlinks(monkeypatch, tmp_path):
    import os
    import tarfile

    from llm_d_lens.infrastructure.hostos import current_host
    from llm_d_lens.model_service.gateway_providers import ensure_istioctl

    exe_suffix = current_host().tool_platform("go").exe_suffix
    expected_name = f"istioctl{exe_suffix}"

    for index, archive_entry_name in enumerate((expected_name, f"./{expected_name}")):
        cache_dir = tmp_path / f"cache-{index}"
        monkeypatch.setenv("LENS_CACHE_DIR", str(cache_dir))
        payload = f"binary-content-{index}".encode()
        archive_bytes = _make_istioctl_tar_gz(
            [
                ("README.md", b"ignored extra file", tarfile.REGTYPE, ""),
                (archive_entry_name, payload, tarfile.REGTYPE, ""),
            ]
        )
        http_calls: list[str] = []
        _install_fake_httpx(monkeypatch, lambda url, _b=archive_bytes, _c=http_calls: _c.append(url) or _b)

        binary_path = ensure_istioctl("1.29.10")
        assert binary_path.is_file()
        assert binary_path.read_bytes() == payload
        assert os.access(binary_path, os.X_OK)
        assert [p.name for p in binary_path.parent.iterdir()] == [expected_name]
        assert len(http_calls) == 1

        # Cache hit skips HTTP download.
        cached_path = ensure_istioctl("1.29.10")
        assert cached_path == binary_path
        assert len(http_calls) == 1

    # Symlinked binary (broken or valid) and symlinked cache root are rejected.
    sym_cache = tmp_path / "sym-cache"
    monkeypatch.setenv("LENS_CACHE_DIR", str(sym_cache))
    root = sym_cache / "tools" / "istioctl" / "1.29.10"
    root.mkdir(parents=True)
    target = tmp_path / "outside"
    target.write_text("evil", encoding="utf-8")
    (root / expected_name).symlink_to(target)
    with pytest.raises(RuntimeError, match="symlink"):
        ensure_istioctl("1.29.10")

    sym_root_cache = tmp_path / "sym-root-cache"
    monkeypatch.setenv("LENS_CACHE_DIR", str(sym_root_cache))
    parent = sym_root_cache / "tools" / "istioctl"
    parent.mkdir(parents=True)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    symlink_root = parent / "1.29.10"
    symlink_root.symlink_to(outside_dir)
    with pytest.raises(ValueError, match="escapes its root"):
        ensure_istioctl("1.29.10")

    from llm_d_lens.infrastructure.storage import paths as storage_paths

    monkeypatch.setattr(storage_paths, "storage_path", lambda *_args: symlink_root)
    with pytest.raises(RuntimeError, match="symlink"):
        ensure_istioctl("1.29.10")


def test_ensure_istioctl_rejects_malicious_and_malformed_archives(monkeypatch, tmp_path):
    import gzip
    import tarfile

    from llm_d_lens.infrastructure.hostos import current_host
    from llm_d_lens.model_service.gateway_providers import ensure_istioctl

    exe_suffix = current_host().tool_platform("go").exe_suffix
    expected_name = f"istioctl{exe_suffix}"

    bad_archives: list[bytes] = [
        _make_istioctl_tar_gz([("../evil", b"x", tarfile.REGTYPE, ""), (expected_name, b"ok", tarfile.REGTYPE, "")]),
        _make_istioctl_tar_gz(
            [("sub/../../evil", b"x", tarfile.REGTYPE, ""), (expected_name, b"ok", tarfile.REGTYPE, "")]
        ),
        _make_istioctl_tar_gz([("/abs/path", b"x", tarfile.REGTYPE, ""), (expected_name, b"ok", tarfile.REGTYPE, "")]),
        _make_istioctl_tar_gz([(r"bad\name", b"x", tarfile.REGTYPE, ""), (expected_name, b"ok", tarfile.REGTYPE, "")]),
        _make_istioctl_tar_gz([(expected_name, b"", tarfile.SYMTYPE, "/bin/sh")]),
        _make_istioctl_tar_gz([(expected_name, b"", tarfile.LNKTYPE, "/bin/sh")]),
        _make_istioctl_tar_gz([("README.md", b"no binary", tarfile.REGTYPE, "")]),
        _make_istioctl_tar_gz(
            [
                (expected_name, b"one", tarfile.REGTYPE, ""),
                (f"./{expected_name}", b"two", tarfile.REGTYPE, ""),
            ]
        ),
        _make_istioctl_tar_gz([(expected_name, b"", tarfile.DIRTYPE, "")]),
        _make_istioctl_tar_gz([(expected_name, b"", tarfile.REGTYPE, "")]),
    ]

    # Add an archive whose TarInfo header claims >512 MiB without allocating 512 MiB.
    oversized_info = tarfile.TarInfo(name=expected_name)
    oversized_info.type = tarfile.REGTYPE
    oversized_info.size = 512 * 1024 * 1024 + 1
    bad_archives.append(gzip.compress(oversized_info.tobuf() + b"\x00" * 1024))

    for index, archive_bytes in enumerate(bad_archives):
        cache_dir = tmp_path / f"bad-cache-{index}"
        monkeypatch.setenv("LENS_CACHE_DIR", str(cache_dir))
        _install_fake_httpx(monkeypatch, lambda _url, _b=archive_bytes: _b)
        with pytest.raises((RuntimeError, tarfile.TarError, EOFError)):
            ensure_istioctl("1.29.10")
        version_dir = cache_dir / "tools" / "istioctl" / "1.29.10"
        assert not version_dir.exists()

    # Truncated compressed stream after valid tar header leaves no binary and no leftover .tmp files.
    valid_bytes = _make_istioctl_tar_gz([(expected_name, b"A" * 4096, tarfile.REGTYPE, "")])
    truncated_bytes = valid_bytes[: len(valid_bytes) // 2]
    trunc_cache = tmp_path / "trunc-cache"
    monkeypatch.setenv("LENS_CACHE_DIR", str(trunc_cache))
    _install_fake_httpx(monkeypatch, lambda _url: truncated_bytes)
    with pytest.raises((RuntimeError, tarfile.TarError, EOFError, OSError)):
        ensure_istioctl("1.29.10")
    version_dir = trunc_cache / "tools" / "istioctl" / "1.29.10"
    if version_dir.exists():
        assert list(version_dir.iterdir()) == []


def test_ensure_istioctl_concurrent_downloads_succeed_cleanly(monkeypatch, tmp_path):
    import os
    import tarfile
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from llm_d_lens.infrastructure.hostos import current_host
    from llm_d_lens.model_service.gateway_providers import ensure_istioctl

    exe_suffix = current_host().tool_platform("go").exe_suffix
    expected_name = f"istioctl{exe_suffix}"
    payload = b"concurrent-istioctl-binary"
    archive_bytes = _make_istioctl_tar_gz([(expected_name, payload, tarfile.REGTYPE, "")])

    cache_dir = tmp_path / "concurrent-cache"
    monkeypatch.setenv("LENS_CACHE_DIR", str(cache_dir))

    barrier = threading.Barrier(2, timeout=5)

    def concurrent_get(_url: str) -> bytes:
        barrier.wait()
        return archive_bytes

    _install_fake_httpx(monkeypatch, concurrent_get)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(ensure_istioctl, ["1.29.10", "1.29.10"]))

    assert first == second
    assert first.is_file()
    assert first.read_bytes() == payload
    assert os.access(first, os.X_OK)
    assert [entry.name for entry in first.parent.iterdir()] == [expected_name]


@pytest.mark.asyncio
async def test_execute_user_operation_nfd_coexistence_scenarios():
    import yaml

    from llm_d_lens.cluster.operations import build_operations
    from llm_d_lens.cluster.plan import normalize_plan

    cluster = _cluster("executor-nfd-coexistence")
    plan = normalize_plan(
        {
            "gateway": {"provider": "gke", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
            "accelerators": [{"vendor": "nvidia", "mode": "plugin"}],
            "storage": {"kind": "none"},
            "hfTokenSecret": {"tokenSource": "existing-secret:hf", "secretNamespace": "lens-gateway"},
            "modelCache": {"enabled": False},
            "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
            "runtime": {"inotifyEnabled": False},
        },
        cluster_id=cluster.id,
    )
    nvidia_op = next(
        op for op in build_operations(plan, cluster_id=cluster.id) if op.id == "accelerator.nvidia.plugin.0"
    )

    class _NfdExecRunner:
        def __init__(self, *, deployments=None, daemonsets=None, crd_present=True, scan_error=None):
            self.deployments = list(deployments or [])
            self.daemonsets = list(daemonsets or [])
            self.crd_present = crd_present
            self.scan_error = scan_error
            self.calls: list[dict] = []

        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            self.calls.append({"argv": tuple(argv), "input": input, "timeout": timeout})
            if tuple(argv[:3]) == ("kubectl", "get", "deployments"):
                if self.scan_error is not None:
                    return self.scan_error
                return CommandResult(tuple(argv), 0, json.dumps({"items": self.deployments}), "")
            if tuple(argv[:3]) == ("kubectl", "get", "daemonsets"):
                if self.scan_error is not None:
                    return self.scan_error
                return CommandResult(tuple(argv), 0, json.dumps({"items": self.daemonsets}), "")
            if tuple(argv[:3]) == ("kubectl", "get", "customresourcedefinitions.apiextensions.k8s.io"):
                stdout = (
                    "customresourcedefinition.apiextensions.k8s.io/nodefeaturerules.nfd.k8s-sigs.io\n"
                    if self.crd_present
                    else ""
                )
                return CommandResult(tuple(argv), 0, stdout, "")
            return CommandResult(tuple(argv), 0, "", "")

    # (a) Bare cluster: keeps nfd.enabled: true and never applies NodeFeatureRule.
    bare_runner = _NfdExecRunner()
    await execution.execute_user_operation(cluster.id, nvidia_op, runner=bare_runner)
    assert not any(call["argv"][:2] == ("kubectl", "apply") for call in bare_runner.calls)
    bare_helm = next(call for call in bare_runner.calls if call["argv"][:3] == ("helm", "upgrade", "--install"))
    assert yaml.safe_load(bare_helm["input"]) == {
        "tolerations": [{"operator": "Exists", "effect": "NoSchedule"}],
        "nfd": {
            "enabled": True,
            "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
        },
        "gfd": {"enabled": True},
        "runtimeClassName": "nvidia",
    }

    # (b) Standalone NFD: applies rule and merges nfd.enabled: false while preserving gfd/runtimeClassName.
    ext_runner = _NfdExecRunner(
        deployments=[
            {"metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}}}
        ]
    )
    await execution.execute_user_operation(cluster.id, nvidia_op, runner=ext_runner)
    apply_calls = [call for call in ext_runner.calls if call["argv"][:2] == ("kubectl", "apply")]
    assert len(apply_calls) == 1
    assert "lens-nvidia-pci-present" in (apply_calls[0]["input"] or "")
    ext_helm = next(call for call in ext_runner.calls if call["argv"][:3] == ("helm", "upgrade", "--install"))
    assert yaml.safe_load(ext_helm["input"]) == {
        "tolerations": [{"operator": "Exists", "effect": "NoSchedule"}],
        "nfd": {
            "enabled": False,
            "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
        },
        "gfd": {"enabled": True},
        "runtimeClassName": "nvidia",
    }

    # (c) Dual-NFD with ready plugin DaemonSet: bypasses skip_if_driver_ready to reconcile!
    dual_runner = _NfdExecRunner(
        deployments=[
            {"metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}}},
            {
                "metadata": {
                    "name": "nvidia-device-plugin-node-feature-discovery-master",
                    "namespace": plan.lens_namespace,
                    "annotations": {"meta.helm.sh/release-name": "nvidia-device-plugin"},
                }
            },
        ],
        daemonsets=[
            {
                "metadata": {"name": "nvidia-device-plugin", "namespace": plan.lens_namespace},
                "status": {"desiredNumberScheduled": 1, "numberReady": 1},
            }
        ],
    )
    await execution.execute_user_operation(cluster.id, nvidia_op, runner=dual_runner)
    assert any(call["argv"][:2] == ("kubectl", "apply") for call in dual_runner.calls)
    dual_helm = next(call for call in dual_runner.calls if call["argv"][:3] == ("helm", "upgrade", "--install"))
    assert yaml.safe_load(dual_helm["input"])["nfd"] == {
        "enabled": False,
        "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
    }

    # (d) Bundled-only NFD with ready plugin DaemonSet skips cleanly; unready keeps nfd.enabled: true.
    bundled_ready_runner = _NfdExecRunner(
        deployments=[
            {
                "metadata": {
                    "name": "nvidia-device-plugin-node-feature-discovery-master",
                    "namespace": plan.lens_namespace,
                    "annotations": {"meta.helm.sh/release-name": "nvidia-device-plugin"},
                }
            }
        ],
        daemonsets=[
            {
                "metadata": {"name": "nvidia-device-plugin", "namespace": plan.lens_namespace},
                "status": {"desiredNumberScheduled": 1, "numberReady": 1},
            }
        ],
    )
    await execution.execute_user_operation(cluster.id, nvidia_op, runner=bundled_ready_runner)
    assert not any(call["argv"][0] == "helm" for call in bundled_ready_runner.calls)

    bundled_unready_runner = _NfdExecRunner(
        deployments=[
            {
                "metadata": {
                    "name": "nvidia-device-plugin-node-feature-discovery-master",
                    "namespace": plan.lens_namespace,
                    "annotations": {"meta.helm.sh/release-name": "nvidia-device-plugin"},
                }
            }
        ],
    )
    await execution.execute_user_operation(cluster.id, nvidia_op, runner=bundled_unready_runner)
    bundled_helm = next(
        call for call in bundled_unready_runner.calls if call["argv"][:3] == ("helm", "upgrade", "--install")
    )
    assert yaml.safe_load(bundled_helm["input"])["nfd"] == {
        "enabled": True,
        "worker": {"tolerations": [{"operator": "Exists", "effect": "NoSchedule"}]},
    }

    # (e) 403 Forbidden during NFD scan fails closed as OperationPermissionError.
    forbidden_runner = _NfdExecRunner(
        scan_error=CommandResult(
            ("kubectl", "get", "deployments"), 1, "", "Kubernetes get failed (Forbidden, HTTP 403)"
        ),
    )
    with pytest.raises(execution.OperationPermissionError):
        await execution.execute_user_operation(cluster.id, nvidia_op, runner=forbidden_runner)


@pytest.mark.asyncio
async def test_extract_helm_upgrade_target_and_recover_pending_helm_release():
    from llm_d_lens.infrastructure.kubernetes import extract_helm_upgrade_target, recover_pending_helm_release

    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "rel", "chart"]) == ("rel", "default")
    assert extract_helm_upgrade_target(
        ["helm", "upgrade", "--install", "-n", "ns1", "--values", "v.yaml", "rel", "chart"]
    ) == ("rel", "ns1")
    assert extract_helm_upgrade_target(
        ["helm", "upgrade", "--install", "--namespace=ns2", "--version", "1.0.0", "rel", "chart"]
    ) == ("rel", "ns2")
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "-n=ns3", "rel", "chart"]) == ("rel", "ns3")
    assert extract_helm_upgrade_target(
        ["helm", "upgrade", "--install", "--kube-tls-server-name", "api.internal", "rel", "chart"]
    ) == ("rel", "default")
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "--", "rel", "chart"]) == ("rel", "default")
    assert extract_helm_upgrade_target(["helm", "install", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "--namespace", "ns1"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "-n", "", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "--namespace=", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "-n", "   ", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "-n=--bad", "rel", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "--", "-bad", "chart"]) is None
    assert extract_helm_upgrade_target(["helm", "upgrade", "--install", "rel,extra", "chart"]) is None

    class _HelmStubRunner:
        def __init__(
            self,
            *,
            status_rc: int = 0,
            status_stdout: str = "",
            history_rc: int = 0,
            history_stdout: str | None = None,
            history: list[dict] | None = None,
            rollback_rc: int = 0,
            uninstall_rc: int = 0,
        ) -> None:
            self.status_rc = status_rc
            self.status_stdout = status_stdout
            self.history_rc = history_rc
            self.history_stdout = history_stdout
            self.history = history if history is not None else []
            self.rollback_rc = rollback_rc
            self.uninstall_rc = uninstall_rc
            self.calls: list[list[str]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            del input, timeout
            self.calls.append(list(argv))
            if argv[:2] == ["helm", "status"]:
                return CommandResult(tuple(argv), self.status_rc, self.status_stdout, "")
            if argv[:2] == ["helm", "history"]:
                body = self.history_stdout if self.history_stdout is not None else json.dumps(self.history)
                return CommandResult(tuple(argv), self.history_rc, body, "")
            if argv[:2] == ["helm", "rollback"]:
                return CommandResult(tuple(argv), self.rollback_rc, "", "")
            if argv[:2] == ["helm", "uninstall"]:
                return CommandResult(tuple(argv), self.uninstall_rc, "", "")
            return CommandResult(tuple(argv), 0, "", "")

    # Invalid / empty release or namespace never invokes helm or kubectl
    invalid_runner = _HelmStubRunner(status_stdout=json.dumps({"info": {"status": "pending-install"}}))
    for bad_rel, bad_ns in (
        ("", "ns"),
        ("-A", "ns"),
        ("rel,extra", "ns"),
        ("rel", ""),
        ("rel", "   "),
        ("rel", "Bad_NS"),
    ):
        assert await recover_pending_helm_release(invalid_runner, bad_rel, bad_ns) is None
    assert invalid_runner.calls == []

    # Healthy / absent / invalid JSON -> None
    assert await recover_pending_helm_release(_HelmStubRunner(status_rc=1), "rel", "ns") is None
    assert await recover_pending_helm_release(_HelmStubRunner(status_stdout="not-json"), "rel", "ns") is None
    assert (
        await recover_pending_helm_release(
            _HelmStubRunner(status_stdout=json.dumps({"info": {"status": "deployed"}})), "rel", "ns"
        )
        is None
    )

    # pending-upgrade with deployed history -> rolls back to highest deployed revision
    rb_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-upgrade"}}),
        history=[
            {"revision": 1, "status": "superseded"},
            {"revision": 2, "status": "deployed"},
            {"revision": 3, "status": "pending-upgrade"},
        ],
    )
    assert await recover_pending_helm_release(rb_runner, "rel", "ns") == "rolled_back"
    assert rb_runner.calls[2] == ["helm", "rollback", "rel", "2", "--namespace", "ns", "--cleanup-on-fail"]

    # pending-rollback with superseded fallback -> rolls back to highest superseded revision
    sup_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-rollback"}}),
        history=[{"revision": 1, "status": "superseded"}, {"revision": 2, "status": "pending-rollback"}],
    )
    assert await recover_pending_helm_release(sup_runner, "rel", "ns") == "rolled_back"
    assert sup_runner.calls[2] == ["helm", "rollback", "rel", "1", "--namespace", "ns", "--cleanup-on-fail"]

    # rollback failure -> deletes ONLY pending secrets
    rb_fail_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-upgrade"}}),
        history=[{"revision": 2, "status": "deployed"}],
        rollback_rc=1,
    )
    assert await recover_pending_helm_release(rb_fail_runner, "rel", "ns") == "deleted_pending_secrets"
    assert rb_fail_runner.calls[3] == [
        "kubectl",
        "delete",
        "secret",
        "--namespace",
        "ns",
        "-l",
        "owner=helm,name=rel,status in (pending-install,pending-upgrade,pending-rollback)",
        "--ignore-not-found",
    ]

    # helm history failure or invalid JSON on pending-upgrade falls back to pending-secret cleanup, NEVER helm uninstall
    hist_fail_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-upgrade"}}),
        history_rc=1,
    )
    assert await recover_pending_helm_release(hist_fail_runner, "rel", "ns") == "deleted_pending_secrets"
    assert not any(cmd[:2] == ["helm", "uninstall"] for cmd in hist_fail_runner.calls)
    assert hist_fail_runner.calls[2][0] == "kubectl"

    hist_bad_json_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-rollback"}}),
        history_stdout="{not-json",
    )
    assert await recover_pending_helm_release(hist_bad_json_runner, "rel", "ns") == "deleted_pending_secrets"
    assert not any(cmd[:2] == ["helm", "uninstall"] for cmd in hist_bad_json_runner.calls)

    # pending-upgrade with no prior deployed/superseded revision -> uninstalls
    empty_hist_runner = _HelmStubRunner(
        status_stdout=json.dumps({"info": {"status": "pending-upgrade"}}),
        history=[{"revision": 1, "status": "pending-upgrade"}],
    )
    assert await recover_pending_helm_release(empty_hist_runner, "rel", "ns") == "uninstalled"
    assert empty_hist_runner.calls[2] == ["helm", "uninstall", "rel", "--namespace", "ns"]

    # pending-install -> uninstalls, or deletes ONLY pending secrets on uninstall failure
    pi_runner = _HelmStubRunner(status_stdout=json.dumps({"info": {"status": "pending-install"}}))
    assert await recover_pending_helm_release(pi_runner, "rel", "ns") == "uninstalled"
    assert pi_runner.calls[1] == ["helm", "uninstall", "rel", "--namespace", "ns"]

    pi_fail_runner = _HelmStubRunner(status_stdout=json.dumps({"info": {"status": "pending-install"}}), uninstall_rc=1)
    assert await recover_pending_helm_release(pi_fail_runner, "rel", "ns") == "deleted_pending_secrets"
    assert pi_fail_runner.calls[2] == [
        "kubectl",
        "delete",
        "secret",
        "--namespace",
        "ns",
        "-l",
        "owner=helm,name=rel,status in (pending-install,pending-upgrade,pending-rollback)",
        "--ignore-not-found",
    ]

    # Integration with execute_user_operation for both kind="helm" and kind="command"
    cluster = _cluster("exec-helm-recovery")
    for kind in ("helm", "command"):
        op_runner = _HelmStubRunner(
            status_stdout=json.dumps({"info": {"status": "pending-upgrade"}}),
            history=[{"revision": 4, "status": "deployed"}],
        )
        op = _custom_operation(
            f"{kind}.recovery",
            apply=OperationApply(
                kind=kind,
                argv=("helm", "upgrade", "--install", "rel", "chart", "--namespace", "ns", "--values", "-"),
                stdin="replicas: 1\n",
            ),
        )
        await execution.execute_user_operation(cluster.id, op, runner=op_runner)
        rb_idx = next(i for i, cmd in enumerate(op_runner.calls) if cmd[:2] == ["helm", "rollback"])
        up_idx = next(i for i, cmd in enumerate(op_runner.calls) if cmd[:3] == ["helm", "upgrade", "--install"])
        assert rb_idx < up_idx


@pytest.mark.asyncio
async def test_execute_user_operation_fails_fast_422_when_cluster_unschedulable(monkeypatch):
    monkeypatch.setattr(execution, "ensure_istioctl", lambda _v: "/usr/local/bin/istioctl")

    unhealthy_nodes = {
        "items": [
            {
                "metadata": {"name": "worker-1"},
                "spec": {"taints": [{"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"}]},
                "status": {
                    "conditions": [
                        {"type": "Ready", "status": "True"},
                        {"type": "DiskPressure", "status": "True"},
                    ]
                },
            }
        ]
    }

    class _UnschedulableRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, **_kwargs):
            self.calls.append(tuple(argv))
            if tuple(argv) == ("kubectl", "get", "nodes", "-o", "json"):
                return CommandResult(tuple(argv), 0, json.dumps(unhealthy_nodes), "")
            if "--raw" in argv and "/proxy/stats/summary" in argv[-1]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "node": {
                                "fs": {"availableBytes": 536870912, "capacityBytes": 10737418240},
                            }
                        }
                    ),
                    "",
                )
            if "--raw" in argv and "/proxy/configz" in argv[-1]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"kubeletconfig": {"evictionHard": {"nodefs.available": "10%"}}}),
                    "",
                )
            raise AssertionError(f"unexpected execution after schedulability gate: {argv}")

    cluster = _cluster("exec-unschedulable")
    for op in (
        _custom_operation(
            "helm.blocked",
            apply=OperationApply(
                kind="helm",
                argv=("helm", "upgrade", "--install", "rel", "chart", "--namespace", "ns", "--values", "-"),
                stdin="a: 1\n",
            ),
        ),
        _custom_operation(
            "cmd.helm.blocked",
            apply=OperationApply(
                kind="command",
                argv=("helm", "upgrade", "--install", "rel", "chart", "--namespace", "ns", "--values", "-"),
                stdin="a: 1\n",
            ),
        ),
        _custom_operation(
            "istio.blocked",
            apply=OperationApply(
                kind="command",
                argv=("istioctl", "install", "-y"),
                tool="istioctl",
                tool_version="1.29.10",
            ),
        ),
    ):
        runner = _UnschedulableRunner()
        with pytest.raises(execution.OperationExecutionError) as exc:
            await execution.execute_user_operation(cluster.id, op, runner=runner)
        assert exc.value.status_code == 422
        assert exc.value.code == "cluster_unschedulable"
        assert exc.value.operation_id == op.id
        assert "0/1 schedulable healthy nodes" in exc.value.message
        assert "DiskPressure=True" in exc.value.message
        assert not any(cmd[0] in {"helm", "istioctl"} for cmd in runner.calls)


@pytest.mark.asyncio
async def test_run_component_decision_is_captured_once_for_all_operations(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster("component-decision")
    calls: list[int] = []

    async def absent(_cluster, _state, **_kwargs):
        calls.append(1)
        return {"gateway:envoy-ai-gateway": {"state": "absent"}}

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", absent)
    state = SimpleNamespace(plan=None, plan_hash="hash")
    first = await cluster_router._run_component_decision(cluster, state, "run-token", "gateway:envoy-ai-gateway")

    async def installed(_cluster, _state, **_kwargs):
        calls.append(1)
        return {"gateway:envoy-ai-gateway": {"state": "installed"}}

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", installed)
    second = await cluster_router._run_component_decision(cluster, state, "run-token", "gateway:envoy-ai-gateway")
    assert first == second == {"state": "absent"}
    assert len(calls) == 1

    operations = [
        SimpleNamespace(id="gateway.provider.0", component_key="gateway:envoy-ai-gateway"),
        SimpleNamespace(id="gateway.provider.1", component_key="gateway:envoy-ai-gateway"),
        SimpleNamespace(id="gateway.provider.2", component_key="gateway:envoy-ai-gateway"),
    ]
    assert (
        cluster_router._component_group_last_operation_id(operations, "gateway:envoy-ai-gateway")
        == "gateway.provider.2"
    )


@pytest.mark.asyncio
async def test_gatewayclass_ownership_reuses_matching_and_rejects_conflicts():
    document = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "GatewayClass",
        "metadata": {"name": "envoy-ai-gateway"},
        "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
    }

    class _Runner:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, **_kwargs):
            self.calls.append(tuple(argv))
            return self.responses.pop(0)

    matching = _Runner([CommandResult(("kubectl",), 0, json.dumps({"spec": document["spec"]}), "")])
    await _ORIGINAL_ENSURE_GATEWAYCLASS(matching, "gateway.manifests", document)
    assert len(matching.calls) == 1

    conflict = _Runner(
        [CommandResult(("kubectl",), 0, json.dumps({"spec": {"controllerName": "other.example/controller"}}), "")]
    )
    with pytest.raises(execution.OperationExecutionError) as error:
        await _ORIGINAL_ENSURE_GATEWAYCLASS(conflict, "gateway.manifests", document)
    assert error.value.code == "gatewayclass_conflict"

    created = _Runner(
        [
            CommandResult(
                ("kubectl",), 1, "", "Error from server (NotFound): gatewayclasses.gateway.networking.k8s.io not found"
            ),
            CommandResult(("kubectl",), 0, "", ""),
        ]
    )
    await _ORIGINAL_ENSURE_GATEWAYCLASS(created, "gateway.manifests", document)
    assert len(created.calls) == 2
    assert created.calls[1][:3] == ("kubectl", "apply", "-f")


@pytest.mark.asyncio
async def test_persist_marker_gateway_port_updates_cluster(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster()
    plan = SimpleNamespace(handoff=SimpleNamespace(namespace="lens-edit"))
    calls: list[tuple[str, dict]] = []

    async def fake_read_marker(**_kwargs):
        return {"status": "complete", "gatewayPort": 31234, "gatewayNodeAddress": "10.0.0.5"}

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._read_marker", fake_read_marker)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())
    monkeypatch.setattr(registry, "get_cluster", lambda _cid: cluster)
    monkeypatch.setattr(
        registry,
        "update_cluster",
        lambda cluster_id, **kwargs: calls.append((cluster_id, kwargs)) or cluster,
    )

    port = await execution.persist_marker_gateway_port(cluster.id, plan, "h" * 64)

    assert port == 31234
    assert calls == [
        (
            cluster.id,
            {"gateway_port": 31234, "gateway_public_url": "http://10.0.0.5:31234"},
        )
    ]


@pytest.mark.asyncio
async def test_persist_marker_gateway_port_ignores_stale_or_invalid_marker(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster()
    plan = SimpleNamespace(handoff=SimpleNamespace(namespace="lens-edit"))
    calls: list[str] = []
    markers = [
        {"status": "stale", "gatewayPort": 31234},
        {"status": "complete", "gatewayPort": 80},
    ]

    async def fake_read_marker(**_kwargs):
        return markers.pop(0)

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._read_marker", fake_read_marker)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())
    monkeypatch.setattr(registry, "get_cluster", lambda _cid: cluster)
    monkeypatch.setattr(registry, "update_cluster", lambda cluster_id, **_kw: calls.append(cluster_id) or cluster)

    assert await execution.persist_marker_gateway_port(cluster.id, plan, "h" * 64) is None
    assert await execution.persist_marker_gateway_port(cluster.id, plan, "h" * 64) is None
    assert calls == []


@pytest.mark.asyncio
async def test_gateway_exposure_discovers_and_persists_node_port(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster(name="gateway-exposure-port")
    exposures: list[tuple] = []

    class FakeGatewayOpsService:
        async def _gateway_node_port(self, cluster_id, namespace, name, provider):
            return 31234

        async def ensure_cluster_exposure(self, cluster_id, provider, namespace, name, port):
            exposures.append((cluster_id, provider, namespace, name, port))

    monkeypatch.setattr(
        "llm_d_lens.model_service.gateway_ops.GatewayOpsService",
        FakeGatewayOpsService,
    )
    plan = SimpleNamespace(
        gateway=SimpleNamespace(
            port=None,
            provider="envoy-ai-gateway",
            namespace="lens-system-test",
            name="lens-inference-gateway",
        )
    )
    operation = SimpleNamespace(
        id="gateway.exposure",
        lens_action="gateway-exposure",
        apply=SimpleNamespace(wait=()),
    )

    await _ORIGINAL_EXECUTE_LENS_OPERATION(cluster.id, plan, operation)

    assert exposures == [(cluster.id, "envoy-ai-gateway", "lens-system-test", "lens-inference-gateway", 31234)]
    assert registry.get_cluster(cluster.id).gateway_port == 31234


@pytest.mark.asyncio
async def test_gateway_exposure_waits_for_async_service_and_persists_derived_url(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster(name="gateway-exposure-async")
    registry.update_cluster(cluster.id, gateway_port=None, gateway_public_url=None)
    attempts = 0
    exposures: list[tuple] = []
    monkeypatch.setattr(execution, "GATEWAY_SERVICE_DISCOVERY_INTERVAL_SECONDS", 0)

    class FakeGatewayOpsService:
        async def _gateway_node_port(self, cluster_id, namespace, name, provider):
            nonlocal attempts
            attempts += 1
            # Envoy Gateway creates the data-plane Service asynchronously.
            return None if attempts < 3 else 30303

        async def _preferred_node_address(self, cluster_id, namespace, name, provider):
            return "10.112.228.229"

        async def ensure_cluster_exposure(self, cluster_id, provider, namespace, name, port):
            exposures.append((cluster_id, provider, namespace, name, port))

    monkeypatch.setattr(
        "llm_d_lens.model_service.gateway_ops.GatewayOpsService",
        FakeGatewayOpsService,
    )
    plan = SimpleNamespace(
        gateway=SimpleNamespace(
            port=None,
            provider="envoy-ai-gateway",
            namespace="lens-system-test",
            name="lens-inference-gateway",
        )
    )
    operation = SimpleNamespace(
        id="gateway.exposure",
        lens_action="gateway-exposure",
        apply=SimpleNamespace(wait=()),
    )

    await _ORIGINAL_EXECUTE_LENS_OPERATION(cluster.id, plan, operation)

    stored = registry.get_cluster(cluster.id)
    assert attempts == 3
    assert stored.gateway_port == 30303
    assert stored.gateway_public_url == "http://10.112.228.229:30303"
    assert exposures == [(cluster.id, "envoy-ai-gateway", "lens-system-test", "lens-inference-gateway", 30303)]


@pytest.mark.asyncio
async def test_gateway_exposure_succeeds_with_marker_port_when_service_unreadable(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster(name="gateway-marker-exposure")
    registry.update_cluster(
        cluster.id,
        gateway_port=32617,
        gateway_public_url="http://10.0.0.9:32617",
    )
    probes: list[str] = []

    async def fake_gateway_service(_self, *_args, **_kwargs):
        return None

    async def fake_probe(_self, url, **_kwargs):
        probes.append(url)
        return True, 200

    orig_ensure = GatewayOpsService.ensure_cluster_exposure

    async def spy_ensure(self, *args, **kwargs):
        print("DBG_ENSURE", args)
        return await orig_ensure(self, *args, **kwargs)

    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", spy_ensure)
    monkeypatch.setattr(GatewayOpsService, "_gateway_service", fake_gateway_service)
    monkeypatch.setattr(GatewayOpsService, "_probe_gateway_http", fake_probe)
    plan = SimpleNamespace(
        gateway=SimpleNamespace(
            port=None,
            provider="envoy-ai-gateway",
            namespace="lens-system-test",
            name="lens-inference-gateway",
        )
    )
    operation = SimpleNamespace(
        id="gateway.exposure",
        lens_action="gateway-exposure",
        apply=SimpleNamespace(wait=()),
    )

    await _ORIGINAL_EXECUTE_LENS_OPERATION(cluster.id, plan, operation)

    assert probes


@pytest.mark.asyncio
async def test_gateway_exposure_reports_precise_unreachable_error(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster(name="gateway-marker-unreachable")
    registry.update_cluster(
        cluster.id,
        gateway_port=32617,
        gateway_public_url="http://10.0.0.9:32617",
    )

    async def fake_gateway_service(_self, *_args, **_kwargs):
        return None

    async def fake_probe(_self, _url, **_kwargs):
        return False, 503

    orig_ensure = GatewayOpsService.ensure_cluster_exposure

    async def spy_ensure(self, *args, **kwargs):
        print("DBG_ENSURE", args)
        return await orig_ensure(self, *args, **kwargs)

    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", spy_ensure)
    monkeypatch.setattr(GatewayOpsService, "_gateway_service", fake_gateway_service)
    monkeypatch.setattr(GatewayOpsService, "_probe_gateway_http", fake_probe)
    plan = SimpleNamespace(
        gateway=SimpleNamespace(
            port=None,
            provider="envoy-ai-gateway",
            namespace="lens-system-test",
            name="lens-inference-gateway",
        )
    )
    operation = SimpleNamespace(
        id="gateway.exposure",
        lens_action="gateway-exposure",
        apply=SimpleNamespace(wait=()),
    )

    with pytest.raises(execution.OperationExecutionError) as excinfo:
        await _ORIGINAL_EXECUTE_LENS_OPERATION(cluster.id, plan, operation)

    assert "not reachable on port 32617" in str(excinfo.value)


def test_complete_non_admin_marker_gateway_port_succeeds_with_unreadable_service(monkeypatch):
    cluster = _cluster("marker-complete")
    probes: list[str] = []

    async def fake_read_marker(**_kwargs):
        return {"status": "complete", "gatewayPort": 32617, "gatewayNodeAddress": "10.0.0.9"}

    async def fake_gateway_service(_self, *_args, **_kwargs):
        return None

    async def fake_probe(_self, url, **_kwargs):
        probes.append(url)
        return True, 200

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._read_marker", fake_read_marker)
    monkeypatch.setattr(GatewayOpsService, "_gateway_service", fake_gateway_service)
    monkeypatch.setattr(GatewayOpsService, "_probe_gateway_http", fake_probe)
    monkeypatch.setenv("LENS_MODEL_GATEWAY_PUBLIC_URL", "http://10.0.0.9:32617")
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)
    detection = _mutable_detection(monkeypatch)
    detection["value"] = "skipped-existing"

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "envoy-ai-gateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.id == "gateway.exposure":
                continue
            status = "lens_done" if operation.executor == "lens" else "user_done"
            assert execution.mark_operation(cluster.id, token, operation.id, status) is True

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 204, response.text
    assert registry.get_cluster(cluster.id).gateway_port == 32617
    assert probes


def test_execute_gate_uses_detection_filtered_admin_operations(monkeypatch):
    cluster = _cluster("filtered-gate")

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "envoy-ai-gateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
            accelerators=[{"vendor": "intel", "mode": "dra"}],
            monitoring={"mode": "managed", "namespace": LENS_NAMESPACE},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        filtered = cluster_router._filter_skipped_component_operations(
            operations,
            {"monitoring": {"state": "skipped-existing"}},
        )
        assert "monitoring.stack" not in {operation.id for operation in filtered}
        report = _operation_report(
            state,
            status="admin_required",
            admin_ids=("monitoring.accelerator.intel_gpu",),
            user_ids=("cache.hf-secret",),
            lens_ids=("gateway.exposure",),
        )

        async def fake_evaluate(_cluster, _state, **_kwargs):
            return filtered, report

        monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", fake_evaluate)

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["code"] == "admin_handoff_incomplete"
    assert body["remainingOperations"] == ["monitoring.accelerator.intel_gpu"]
    assert "monitoring.stack" not in body["remainingOperations"]
    for operation_id in body["adminOperations"]:
        assert operation_id in {operation.id for operation in filtered}


@pytest.mark.asyncio
async def test_persist_marker_gateway_port_replaces_previous_marker_derived_url(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("marker-node-change")
    registry.update_cluster(cluster.id, gateway_public_url="http://10.0.0.5:31234")
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda current: {**current, "gatewayPublicUrlDerived": "http://10.0.0.5:31234"},
    )
    plan = SimpleNamespace(handoff=SimpleNamespace(namespace="lens-edit"))

    async def fake_read_marker(**_kwargs):
        return {"status": "complete", "gatewayPort": 31234, "gatewayNodeAddress": "10.0.0.9"}

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._read_marker", fake_read_marker)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())

    await execution.persist_marker_gateway_port(cluster.id, plan, "h" * 64)

    assert registry.get_cluster(cluster.id).gateway_public_url == "http://10.0.0.9:31234"
    assert ClusterDao().get_component_detections(cluster.id)["gatewayNodeAddress"] == "10.0.0.9"


@pytest.mark.asyncio
async def test_persist_marker_gateway_port_keeps_user_configured_url(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("marker-user-url")
    registry.update_cluster(cluster.id, gateway_public_url="https://gateway.example.com")
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda current: {**current, "gatewayPublicUrlDerived": "http://10.0.0.5:31234"},
    )
    plan = SimpleNamespace(handoff=SimpleNamespace(namespace="lens-edit"))

    async def fake_read_marker(**_kwargs):
        return {"status": "complete", "gatewayPort": 31234, "gatewayNodeAddress": "10.0.0.9"}

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._read_marker", fake_read_marker)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())

    await execution.persist_marker_gateway_port(cluster.id, plan, "h" * 64)

    assert registry.get_cluster(cluster.id).gateway_public_url == "https://gateway.example.com"


@pytest.mark.asyncio
async def test_gateway_exposure_derives_public_url_when_reused(monkeypatch):
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("gateway-exposure-reuse")

    async def fake_port(_self, *_args, **_kwargs):
        return 32317

    async def fake_node(_self, *_args, **_kwargs):
        return "10.239.11.222"

    async def fake_exposure(_self, *_args, **_kwargs):
        return None

    monkeypatch.setattr(GatewayOpsService, "_gateway_node_port", fake_port)
    monkeypatch.setattr(GatewayOpsService, "_preferred_node_address", fake_node)
    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", fake_exposure)
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={"provider": "envoy-ai-gateway", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
        )
        state = _stored_state(cluster.id)

    operations = cluster_router.build_operations(
        state.plan,
        cluster_id=cluster.id,
        storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
    )
    exposure = next(operation for operation in operations if operation.id == "gateway.exposure")

    await execution.execute_lens_operation(cluster.id, state.plan, exposure)

    updated = registry.get_cluster(cluster.id)
    assert updated.gateway_port == 32317
    assert updated.gateway_public_url == "http://10.239.11.222:32317"
    stored = ClusterDao().get_component_detections(cluster.id)
    assert stored["gatewayNodeAddress"] == "10.239.11.222"
    assert stored["gatewayPublicUrlDerived"] == "http://10.239.11.222:32317"


@pytest.mark.asyncio
async def test_gateway_exposure_keeps_user_configured_url(monkeypatch):
    cluster = _cluster("gateway-exposure-user-url")
    discovery_calls: list[str] = []

    async def fake_port(_self, *_args, **_kwargs):
        return 32317

    async def fake_node(_self, *_args, **_kwargs):
        discovery_calls.append("node")
        return "10.239.11.222"

    async def fake_exposure(_self, *_args, **_kwargs):
        return None

    monkeypatch.setattr(GatewayOpsService, "_gateway_node_port", fake_port)
    monkeypatch.setattr(GatewayOpsService, "_preferred_node_address", fake_node)
    monkeypatch.setattr(GatewayOpsService, "ensure_cluster_exposure", fake_exposure)
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "envoy-ai-gateway",
                "namespace": LENS_NAMESPACE,
                "name": "lens-gateway",
                "publicUrl": "https://gateway.example.com",
            },
        )
        state = _stored_state(cluster.id)

    operations = cluster_router.build_operations(
        state.plan,
        cluster_id=cluster.id,
        storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
    )
    exposure = next(operation for operation in operations if operation.id == "gateway.exposure")

    await execution.execute_lens_operation(cluster.id, state.plan, exposure)

    assert registry.get_cluster(cluster.id).gateway_public_url == "https://gateway.example.com"
    assert discovery_calls == []


def _rich_plan() -> dict:
    return {
        "stack": {"lwsEnabled": True, "crdsEnabled": True, "imagePrepullEnabled": True},
        "runtime": {"inotifyEnabled": True},
    }


def _mutable_detection(monkeypatch):
    """Component detection whose state the test can flip from absent to existing."""
    from llm_d_lens.cluster import component_detection

    mode = {"value": "absent"}

    async def fake(_cluster, state, **_kwargs):
        requirements = component_detection.versioned_component_requirements(state.plan)
        results = {}
        for spec in component_detection.component_specs(state.plan):
            entry = {"state": mode["value"]}
            requirement = requirements.get(spec.key)
            if requirement is not None and mode["value"] in {"skipped-existing", "running", "installed"}:
                metadata = {"versionVerified": True, "versionSource": "test"}
                if requirement.kind == "crds" or requirement.required_crd_versions:
                    pinned = {name: str(version) for name, version in requirement.required_crd_versions.items()}
                    metadata["crdVersions"] = pinned
                    metadata["requiredCrdVersions"] = pinned
                else:
                    entry["version"] = requirement.required_version
                    entry["requiredVersion"] = requirement.required_version
                entry["metadata"] = metadata
            results[spec.key] = entry
        return results

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake)
    return mode


def _detection_aware_report(monkeypatch, state, *, admin_ids, user_ids, marker_holder):
    """Evaluate only the operations detection left, like the real evaluator does."""
    admin = set(admin_ids)
    user = set(user_ids)

    async def fake(_cluster_id, operations, **_kwargs):
        return _operation_report(
            state,
            status="admin_required" if any(op.id in admin for op in operations) else "ready",
            user_ids=tuple(op.id for op in operations if op.id in user),
            admin_ids=tuple(op.id for op in operations if op.id in admin),
            lens_ids=tuple(op.id for op in operations if op.executor == "lens"),
            marker=marker_holder or None,
        )

    monkeypatch.setattr(cluster_router, "evaluate_operations", fake)


def _spy_remediation_script(monkeypatch, state):
    from types import SimpleNamespace

    captured: dict[str, list[str]] = {}

    def fake(**kwargs):
        admin_ids = list(kwargs.get("admin_operation_ids") or ())
        captured["admin_ids"] = admin_ids
        return SimpleNamespace(
            filename="admin-script.sh",
            script="# administrator script",
            instructions="",
            plan_hash=state.plan_hash,
            admin_operations=admin_ids,
            marker={"namespace": "default", "name": "marker"},
            warnings=[],
            source_digests={},
        )

    monkeypatch.setattr(cluster_router, "render_admin_operations_script", fake)
    return captured


async def _keep_marker(_cluster, _plan, marker, _admin_ids):
    return marker


def _marker_for(state, operations) -> dict:
    return {
        "namespace": state.plan.handoff.namespace or "default",
        "name": f"lens-admin-handoff-{state.plan_hash[:16]}",
        "status": "complete",
        "verified": True,
        "operations": [operation.id for operation in operations],
    }


def _async_marker(marker_holder):
    async def fake(_cluster, _state):
        return marker_holder

    return fake


def test_fresh_namespace_marker_proven_operations_complete_after_detection_skips(monkeypatch):
    cluster = _cluster("fresh-namespace-satisfaction")

    async def noop_execute(*_args, **_kwargs):
        return None

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(execution, "execute_user_operation", noop_execute)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", _keep_marker)
    detection = _mutable_detection(monkeypatch)
    marker_holder: dict = {}
    monkeypatch.setattr(cluster_router, "_read_handoff_marker", _async_marker(marker_holder))

    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_rich_plan())
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        admin_operations = [
            operation for operation in operations if operation.executor != "lens" and operation.id != "cache.hf-secret"
        ]
        admin_ids = {operation.id for operation in admin_operations}
        _detection_aware_report(
            monkeypatch,
            state,
            admin_ids=admin_ids,
            user_ids={"cache.hf-secret"},
            marker_holder=marker_holder,
        )
        captured = _spy_remediation_script(monkeypatch, state)

        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert check.status_code == 200, check.text
        assert check.json()["status"] == "admin_required"

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        assert set(captured["admin_ids"]) == admin_ids

        # The administrator ran every operation in the fresh namespace and wrote
        # the marker. Detection now finds the components existing, so they are
        # filtered out of the live evaluation.
        marker_holder.update(_marker_for(state, admin_operations))
        detection["value"] = "skipped-existing"

        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        token = verified.json()["token"]
        assert token
        recorded = execution.operations(cluster.id)
        assert {operation.id for operation in admin_operations} <= set(recorded)
        assert all(recorded[operation.id] == "admin_done" for operation in admin_operations)

        executed = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"], token),
            json={"secretValues": {"HF_TOKEN": "secret"}},  # noqa: S105 - test fixture
        )
        assert executed.status_code == 200, executed.text

        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    final = execution.operations(cluster.id)
    assert all(final[operation.id] in {"admin_done", "lens_done"} for operation in admin_operations)


def test_reused_namespace_detection_satisfied_operations_complete(monkeypatch):
    cluster = _cluster("reused-namespace-detection")

    async def noop_execute(*_args, **_kwargs):
        return None

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(execution, "execute_user_operation", noop_execute)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", _keep_marker)
    detection = _mutable_detection(monkeypatch)
    detection["value"] = "skipped-existing"
    marker_holder: dict = {}
    monkeypatch.setattr(cluster_router, "_read_handoff_marker", _async_marker(marker_holder))

    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_rich_plan())
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        # The image pre-pull namespace/DaemonSet now have detection specs, so a
        # reused namespace that already has them is detection-satisfied rather
        # than cluster-wide admin work.
        cluster_wide_admin = [
            operation
            for operation in operations
            if operation.executor != "lens" and operation.id in {"gateway.manifests", "gateway.ipp"}
        ]
        admin_ids = {operation.id for operation in cluster_wide_admin}
        _detection_aware_report(
            monkeypatch,
            state,
            admin_ids=admin_ids,
            user_ids={"cache.hf-secret"},
            marker_holder=marker_holder,
        )
        captured = _spy_remediation_script(monkeypatch, state)

        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert check.status_code == 200, check.text
        assert check.json()["status"] == "admin_required"

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        # Detection already found every component, so only cluster-wide operations remain.
        assert set(captured["admin_ids"]) == admin_ids

        marker_holder.update(_marker_for(state, cluster_wide_admin))
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        token = verified.json()["token"]

        executed = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/cache.hf-secret/execute",
            headers=_headers(stored["planHash"], token),
            json={"secretValues": {"HF_TOKEN": "secret"}},  # noqa: S105 - test fixture
        )
        assert executed.status_code == 200, executed.text

        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    final = execution.operations(cluster.id)
    detected_ids = {
        operation.id
        for operation in operations
        if operation.executor != "lens" and operation.id not in admin_ids and operation.id != "cache.hf-secret"
    }
    assert detected_ids <= set(final)
    assert all(final[operation_id] == "satisfied_detection" for operation_id in detected_ids)


def test_complete_ignores_a_marker_listing_a_user_owned_secret_operation(monkeypatch):
    cluster = _cluster("marker-user-operation")

    async def noop_execute(*_args, **_kwargs):
        return None

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(execution, "execute_user_operation", noop_execute)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", _keep_marker)
    detection = _mutable_detection(monkeypatch)
    marker_holder: dict = {}
    monkeypatch.setattr(cluster_router, "_read_handoff_marker", _async_marker(marker_holder))

    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_rich_plan())
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        admin_operations = [
            operation for operation in operations if operation.executor != "lens" and operation.id != "cache.hf-secret"
        ]
        _detection_aware_report(
            monkeypatch,
            state,
            admin_ids={operation.id for operation in admin_operations},
            user_ids={"cache.hf-secret"},
            marker_holder=marker_holder,
        )
        # A marker that lists a user-owned Secret operation must not make it a
        # completed administrator operation.
        detection["value"] = "skipped-existing"
        marker_holder.update(_marker_for(state, admin_operations))
        marker_holder["operations"].append("cache.hf-secret")

        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        token = verified.json()["token"]
        assert execution.operations(cluster.id).get("cache.hf-secret") != "admin_done"

        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 409, completed.text
    assert completed.json()["code"] == "execution_incomplete"
    assert "cache.hf-secret" in completed.json()["missing_operations"]
    assert execution.operations(cluster.id).get("cache.hf-secret") != "admin_done"


def test_plan_operation_gates_share_the_satisfaction_pending_set(monkeypatch):
    cluster = _cluster("satisfaction-property")

    with TestClient(app) as client:
        _store_plan(client, cluster, **_rich_plan())
        state = _stored_state(cluster.id)
        all_operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        by_id = {operation.id: operation for operation in all_operations}
        selected_ids = [
            "gateway.namespace",
            "gateway.manifests",
            "cache.hf-secret",
            "images.prepull",
            "inotify.daemonset",
            "monitoring.stack",
            "gateway.exposure",
        ]
        operations = [by_id[operation_id] for operation_id in selected_ids]
        report = _operation_report(
            state,
            status="admin_required",
            user_ids=("cache.hf-secret",),
            admin_ids=("gateway.namespace", "gateway.manifests"),
            blocked_ids=("images.prepull",),
            lens_ids=("gateway.exposure",),
        )
        ledger = {"inotify.daemonset": "user_done"}
        marker = {
            "namespace": "default",
            "name": "marker",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.manifests"],
        }
        states = {"monitoring": {"state": "skipped-existing"}}
        record_states = {"gateway.namespace": "done", "gateway.manifests": "done"}

        # The permission and execute gates do not trust a marker the run has not recorded.
        statuses = cluster_router._operation_satisfaction(
            operations,
            states=states,
            ledger=ledger,
            marker=marker,
            report=report,
            trust_marker=False,
            record_states=record_states,
        )
        pending_admin = {operation_id for operation_id, status in statuses.items() if status == "pending-admin"}
        pending_user = {operation_id for operation_id, status in statuses.items() if status == "pending-user"}
        blocked = {operation_id for operation_id, status in statuses.items() if status == "blocked"}
        lens = {operation_id for operation_id, status in statuses.items() if status == "lens"}
        done = {
            operation_id
            for operation_id, status in statuses.items()
            if status in cluster_router._DONE_OPERATION_STATUSES
        }

        # The function splits every operation into exactly one satisfaction state.
        assert pending_admin | pending_user | blocked | lens | done == set(statuses)
        assert not (pending_admin & pending_user or pending_user & blocked or blocked & lens)
        assert statuses["cache.hf-secret"] == "pending-user"
        assert statuses["images.prepull"] == "blocked"
        assert statuses["inotify.daemonset"] == "done-ledger"
        assert statuses["monitoring.stack"] == "satisfied-detection"
        assert statuses["gateway.exposure"] == "lens"
        assert statuses["gateway.namespace"] == "satisfied-record"
        # Per-cluster/plan-identity ops (the Gateway manifests) stay admin even
        # when an old record says they ran.
        assert statuses["gateway.manifests"] == "pending-admin"

        # Permission-check exposes exactly the pending set after pruning.
        pruned = cluster_router._prune_satisfied_report(report, statuses)
        assert {entry["id"] for entry in pruned.admin_operations} == pending_admin
        assert {entry["id"] for entry in pruned.user_operations} == pending_user
        assert {entry["id"] for entry in pruned.blocked_operations} == blocked
        assert {entry["id"] for entry in pruned.lens_operations} == lens

        # The execute gate requires exactly those pending admin operations.
        effective_admin, _reclassified, _completed = cluster_router._effective_admin_operation_ids(
            cluster.id,
            operations,
            current_admin_ids=sorted(pending_admin),
            satisfied_ids=(
                operation_id
                for operation_id, status in statuses.items()
                if status in cluster_router._DONE_OPERATION_STATUSES
            ),
        )
        assert set(effective_admin) == pending_admin

        # Completion requires exactly the non-lens pending operations.
        missing = [
            operation.id
            for operation in operations
            if operation.executor != "lens" and statuses[operation.id] not in cluster_router._DONE_OPERATION_STATUSES
        ]
        assert set(missing) == pending_admin | pending_user | blocked

        # Verification trusts the marker and therefore requires only marker-omitted admin work.
        verify_statuses = cluster_router._operation_satisfaction(
            operations,
            states=states,
            ledger=ledger,
            marker=marker,
            report=report,
            trust_marker=True,
            record_states=record_states,
        )
        verify_pending_admin = {
            operation_id for operation_id, status in verify_statuses.items() if status == "pending-admin"
        }
        assert verify_statuses["gateway.manifests"] == "done-marker"
        assert verify_pending_admin == pending_admin - {"gateway.manifests"}
        remaining = cluster_router._remaining_admin_operations(marker, sorted(verify_pending_admin))
        assert set(remaining) == verify_pending_admin


def test_permission_check_requires_the_ledger_while_verification_trusts_the_marker(monkeypatch):
    cluster = _cluster("satisfaction-marker-trust")

    with TestClient(app) as client:
        _store_plan(client, cluster, **_rich_plan())
        state = _stored_state(cluster.id)
        all_operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        by_id = {operation.id: operation for operation in all_operations}
        operations = [by_id[operation_id] for operation_id in ("gateway.namespace", "gateway.manifests")]
        report = _operation_report(
            state,
            status="admin_required",
            admin_ids=("gateway.namespace", "gateway.manifests"),
        )
        marker = {
            "namespace": "default",
            "name": "marker",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests"],
        }

        permission_statuses = cluster_router._operation_satisfaction(
            operations,
            states={},
            ledger={},
            marker=marker,
            report=report,
        )
        verify_statuses = cluster_router._operation_satisfaction(
            operations,
            states={},
            ledger={},
            marker=marker,
            report=report,
            trust_marker=True,
        )

    # A verified marker alone does not satisfy the permission gate until verify records it.
    assert permission_statuses == {"gateway.namespace": "pending-admin", "gateway.manifests": "pending-admin"}
    # Verification and completion treat the marker itself as proof.
    assert verify_statuses == {"gateway.namespace": "done-marker", "gateway.manifests": "done-marker"}


def test_missing_operation_dependencies_require_ledger_or_detection(monkeypatch):
    from types import SimpleNamespace

    operation = SimpleNamespace(id="cache.hf-secret", depends_on=("hf-secret.namespace",))
    dependency = SimpleNamespace(id="hf-secret.namespace", component_key="namespace:lens-system-test")
    monkeypatch.setattr(guard, "load_plan", lambda _cid: SimpleNamespace(plan=object()))
    monkeypatch.setattr(
        "llm_d_lens.cluster.operations.build_operations",
        lambda *_args, **_kwargs: [dependency],
    )

    ledger: dict[str, str] = {}
    detections: dict[str, dict] = {}
    monkeypatch.setattr(ClusterDao, "get_execution_operations", lambda _self, _cid: ledger)
    monkeypatch.setattr(ClusterDao, "get_component_detections", lambda _self, _cid: detections)

    assert execution._missing_operation_dependencies("cluster-a", operation) == ["hf-secret.namespace"]

    detections["namespace:lens-system-test"] = {"state": "skipped-existing"}
    assert execution._missing_operation_dependencies("cluster-a", operation) == []

    detections.clear()
    ledger["hf-secret.namespace"] = "user_done"
    assert execution._missing_operation_dependencies("cluster-a", operation) == []


@pytest.mark.asyncio
async def test_execute_user_operation_rejects_unmet_dependencies_with_409(monkeypatch):
    from types import SimpleNamespace

    operation = SimpleNamespace(
        id="cache.hf-secret",
        depends_on=("hf-secret.namespace",),
        component_key=None,
        apply=SimpleNamespace(
            kind="manifests",
            manifests=(),
            wait=(),
            skip_if_driver_ready=None,
            nfd_coexistence=None,
        ),
    )
    monkeypatch.setattr(
        execution,
        "_execute_operation_apply",
        AsyncMock(
            side_effect=execution.OperationExecutionError(
                "operation 'cache.hf-secret' failed",
                status_code=502,
                code="operation_failed",
                operation_id="cache.hf-secret",
            )
        ),
    )
    monkeypatch.setattr(
        execution,
        "_missing_operation_dependencies",
        lambda _cid, _op: ["hf-secret.namespace"],
    )

    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation("cluster-a", operation, runner=SimpleNamespace())

    assert error.value.status_code == 409
    assert error.value.code == "operation_dependency_missing"
    assert "hf-secret.namespace" in error.value.message


@pytest.mark.asyncio
async def test_monitoring_dashboards_apply_failure_returns_visible_warning(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster import execution
    from llm_d_lens.monitoring.cluster_stack import service as stack_service

    async def fail_apply(*_args, **_kwargs):
        raise RuntimeError(
            "unable to decode STDIN: json: cannot unmarshal number into Go struct field "
            "ObjectMeta.metadata.labels of type string"
        )

    monkeypatch.setattr(stack_service, "apply_cluster_dashboards", fail_apply)
    monkeypatch.setattr(execution, "execute_lens_operation", _ORIGINAL_EXECUTE_LENS_OPERATION)
    operation = SimpleNamespace(
        id="monitoring.dashboards",
        lens_action="monitoring-dashboards",
        apply=SimpleNamespace(wait=()),
    )
    plan = SimpleNamespace(
        monitoring=SimpleNamespace(namespace="monitoring", grafana_namespace="monitoring"),
        lens_namespace="lens-x",
    )

    warning = await execution.execute_lens_operation(
        "c-dashboard-warning",
        plan,
        operation,
        runner=SimpleNamespace(),
    )

    assert warning is not None
    assert "Grafana dashboards were not applied" in warning
    assert "cannot unmarshal number" in warning


def test_async_complete_returns_a_progress_record_and_finalizes(monkeypatch):
    async def _lens(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_lens_operation", _lens)
    cluster = _cluster("async-complete-cluster")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={**_headers(stored["planHash"], token), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"], token),
        )

    assert started.status_code == 202, started.text
    assert started.json()["status"] == "running"
    assert progress.status_code == 200, progress.text
    body = progress.json()
    assert body["status"] == "succeeded"
    assert body["phase"] == "done"
    assert all(item["state"] == "done" for item in body["operations"])
    assert registry.get_cluster(cluster.id).draft is False
    assert execution.is_completed(cluster.id, stored["planHash"]) is True


def test_async_complete_progress_records_a_lens_failure(monkeypatch):
    async def _lens(*_args, **_kwargs):
        raise execution.OperationExecutionError(
            "lens operation failed",
            status_code=504,
            code="lens_operation_failed",
        )

    monkeypatch.setattr(execution, "execute_lens_operation", _lens)
    cluster = _cluster("async-complete-failure-cluster")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={**_headers(stored["planHash"], token), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"], token),
        )

    assert started.status_code == 202, started.text
    body = progress.json()
    assert body["status"] == "failed"
    assert body["error"]["code"] == "lens_operation_failed"
    assert body["error"]["status"] == 504
    assert execution.state(cluster.id)["token"] == token
    assert registry.get_cluster(cluster.id).draft is True


def test_self_acquired_async_complete_releases_the_lock_on_failure(monkeypatch):
    async def fake_lens(*_args, **_kwargs):
        raise execution.OperationExecutionError(
            "lens operation failed",
            status_code=504,
            code="lens_operation_failed",
        )

    async def fake_marker(*_args, **_kwargs):
        return {"verified": False, "status": "missing", "operations": []}

    async def fake_record(*_args, **_kwargs):
        return {}

    async def fake_fresh(*_args, **_kwargs):
        return {}

    async def fake_persist(*_args, **_kwargs):
        return None

    async def fake_reconcile(*_args, **_kwargs):
        return None

    cluster = _cluster("async-self-release")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": LENS_NAMESPACE,
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": LENS_NAMESPACE,
                "secretNamespaceMode": "existing",
            },
            stack={"lwsEnabled": False, "crdsEnabled": True, "imagePrepullEnabled": False},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        report = _operation_report(state, status="ready", user_ids=(), admin_ids=())

        async def fake_evaluate(*_args, **_kwargs):
            return [], report

        monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", fake_evaluate)
        monkeypatch.setattr(cluster_router, "_plan_component_states", _skip_every_component)
        monkeypatch.setattr(cluster_router, "_read_handoff_marker", fake_marker)
        monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", fake_record)
        monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake_fresh)
        monkeypatch.setattr(execution, "execute_lens_operation", fake_lens)
        monkeypatch.setattr(execution, "persist_marker_gateway_port", fake_persist)
        monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", fake_reconcile)

        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"]),
        )

    assert started.status_code == 202, started.text
    assert progress.json()["status"] == "failed"
    # The client never received the self-acquired token, so a failed run must
    # release it instead of blocking a retry for the stale-timeout window.
    assert not execution.state(cluster.id).get("token")
    assert registry.get_cluster(cluster.id).draft is True


def test_async_complete_with_pending_user_operations_reports_the_user_phase(monkeypatch):
    cluster = _cluster("async-incomplete-phase-cluster")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        first_pending = next(operation.id for operation in operations if operation.executor != "lens")
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={**_headers(stored["planHash"], token), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"], token),
        )

    assert started.status_code == 202, started.text
    body = progress.json()
    assert body["status"] == "failed"
    assert body["phase"] == "user-operations"
    assert first_pending in body["detail"]
    assert "Run the remaining user operations first" in body["error"]["detail"]
    assert first_pending in body["error"]["missing_operations"]


def test_record_satisfied_monitor_operation_clears_permission_check_and_completes(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("record-satisfied-complete")
    monitor_id = "monitoring.accelerator.intel_gpu.monitor"

    async def fake_detections(_cluster, state, **_kwargs):
        return {
            spec.key: {"state": component_detection.COMPONENT_STATE_SKIPPED, "namespace": spec.namespace}
            for spec in component_detection.component_specs(state.plan)
        }

    async def fake_lens(*_args, **_kwargs):
        return None

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake_detections)
    monkeypatch.setattr(execution, "execute_lens_operation", fake_lens)

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            accelerators=[{"vendor": "intel", "mode": "dra"}],
            monitoring={"mode": "managed", "namespace": LENS_NAMESPACE},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        assert monitor_id in {operation.id for operation in operations}
        ClusterDao().mutate_component_detections(
            cluster.id,
            lambda current: {
                **current,
                "recordClusterId": cluster.id,
                "recordOperationStates": {monitor_id: "done"},
            },
        )

        async def fake_evaluate(_cluster_id, evaluated, **_kwargs):
            return _operation_report(
                state,
                status="ready",
                user_ids=tuple(operation.id for operation in evaluated if operation.executor != "lens"),
                lens_ids=tuple(operation.id for operation in evaluated if operation.executor == "lens"),
            )

        monkeypatch.setattr(cluster_router, "evaluate_operations", fake_evaluate)

        permission = client.post(
            f"/api/cluster/clusters/{cluster.id}/permission-check",
        )
        assert permission.status_code == 200, permission.text
        assert permission.json()["adminOperations"] == []

        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens" and operation.id != monitor_id:
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        completed = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert completed.status_code == 204, completed.text
    assert execution.operations(cluster.id)[monitor_id] == "satisfied_detection"


def test_execute_optional_operation_that_disappeared_returns_not_required(monkeypatch):
    cluster = _cluster("execute-not-required")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        monkeypatch.setattr(cluster_router, "build_operations", lambda *_args, **_kwargs: [])
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )
    assert response.status_code == 409, response.text
    body = response.json()
    assert body["code"] == "operation_not_required"
    assert body["operationId"] == "hf-secret.namespace"
    assert "No longer needed" in body["detail"]


def test_execute_namespace_operation_satisfied_by_detection_replays(monkeypatch):
    cluster = _cluster("execute-detected-not-required")

    async def _same_marker(_cluster, _plan, marker, _ids):
        return marker

    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", _same_marker)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        report = _operation_report(state)

        async def fake_eval(_cluster, _state, **_kwargs):
            # The namespace exists, so the evaluator drops the satisfied op from
            # the report; the catalog still builds it. The fifth element is the
            # administrator record states the caller reuses; no record exists here.
            return (
                list(operations),
                list(operations),
                report,
                {"namespace:lens-system-test": {"state": "skipped-existing"}},
                {},
            )

        monkeypatch.setattr(cluster_router, "_plan_evaluation", fake_eval)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "hf-secret.namespace"
    assert body["status"] == "satisfied_detection"
    assert body["result"] == {}
    assert body["executionOperations"] == {}
    assert body["token"] is None
    assert "X-Lens-Execution-Token" not in response.headers


def test_reexecuting_a_done_operation_replays_the_live_run(monkeypatch):
    cluster = _cluster("execute-done-replay")
    executed: list[str] = []

    async def fake_execute(_cluster_id, operation, **_kwargs):
        executed.append(operation.id)

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "hf-secret.namespace", "user_done")
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )
        # A client-supplied matching token resumes instead of conflicting.
        resumed = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"], token),
        )

    for result in (response, resumed):
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["operationId"] == "hf-secret.namespace"
        assert body["status"] == "user_done"
        assert body["token"] == token
        assert body["executionOperations"]["hf-secret.namespace"] == "user_done"
        assert result.headers["X-Lens-Execution-Token"] == token
    assert executed == []


def test_reexecuting_a_done_operation_replays_without_a_live_token(monkeypatch):
    cluster = _cluster("execute-done-no-live-run")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "hf-secret.namespace", "user_done")
        execution.release(cluster.id, token)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "hf-secret.namespace"
    assert body["status"] == "user_done"
    assert body["executionOperations"] == {"hf-secret.namespace": "user_done"}
    assert body["token"] is None
    assert "X-Lens-Execution-Token" not in response.headers


def test_a_done_operation_outside_the_optional_set_also_replays(monkeypatch):
    cluster = _cluster("execute-done-non-optional")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "istio", "namespace": LENS_NAMESPACE, "name": "lens-gateway"},
        )
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.provider.0", "user_done")
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.provider.0/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "gateway.provider.0"
    assert body["status"] == "user_done"
    assert body["executionOperations"] == {"gateway.provider.0": "user_done"}


def test_admin_done_gateway_authz_replays_without_running_the_lens_apply(monkeypatch):
    async def fail_lens(*_args, **_kwargs):
        raise AssertionError("gateway.authz must not run its Lens apply once the ledger proves it done")

    monkeypatch.setattr(execution, "execute_lens_operation", fail_lens)
    cluster = _cluster("gateway-authz-admin-done")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": LENS_NAMESPACE,
                "name": "lens-gateway",
                "authzHost": "10.0.0.9",
            },
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        assert "gateway.authz" in {operation.id for operation in operations}
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.authz", "admin_done")
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.authz/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "gateway.authz"
    assert body["status"] == "admin_done"
    assert body["executionOperations"] == {"gateway.authz": "admin_done"}


def test_record_satisfied_gateway_authz_replays_without_running_the_lens_apply(monkeypatch):
    async def fail_lens(*_args, **_kwargs):
        raise AssertionError("gateway.authz must not run its Lens apply once the admin record proves it done")

    async def fake_record(_cluster, _state):
        return {"gateway.authz": "done"}

    async def fake_states(_cluster, _state, *, force=False):
        return {}

    monkeypatch.setattr(execution, "execute_lens_operation", fail_lens)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", fake_record)
    monkeypatch.setattr(cluster_router, "_plan_component_states", fake_states)
    cluster = _cluster("gateway-authz-record-satisfied")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": LENS_NAMESPACE,
                "name": "lens-gateway",
                "authzHost": "10.0.0.9",
            },
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        assert "gateway.authz" in {operation.id for operation in operations}
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.authz/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["operationId"] == "gateway.authz"
    assert body["status"] == "satisfied_detection"
    assert body["executionOperations"] == {}


def test_reexecuting_a_done_operation_does_not_refresh_the_heartbeat(monkeypatch):
    cluster = _cluster("execute-done-heartbeat")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, status="ready"))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "hf-secret.namespace", "user_done")
        before = execution.state(cluster.id)["heartbeat_at"]
        first = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )
        second = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )
        after = execution.state(cluster.id)["heartbeat_at"]

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert before == after


def test_a_non_owner_recovery_gets_no_execution_token(monkeypatch):
    owner = UserDao().create(UserRecord(username="execute-recovery-owner"))
    cluster = registry.create_cluster(
        "execute-non-owner-recovery",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )
    monkeypatch.setattr(cluster_router, "require_cluster_or_owner_access", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id="other-user", username="other-user"),
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "hf-secret.namespace", "user_done")

        done = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/hf-secret.namespace/execute",
            headers=_headers(stored["planHash"]),
        )
        in_progress = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert done.status_code == 200, done.text
    assert done.json()["status"] == "user_done"
    assert done.json()["executionOperations"] == {"hf-secret.namespace": "user_done"}
    assert done.json()["token"] is None
    assert "X-Lens-Execution-Token" not in done.headers
    assert in_progress.status_code == 409, in_progress.text
    assert in_progress.json()["code"] == "execution_in_progress"
    assert "X-Lens-Execution-Token" not in in_progress.headers
    assert execution.state(cluster.id)["token"] == token


def test_owner_execution_in_progress_exposes_the_live_token(monkeypatch):
    owner = UserDao().create(UserRecord(username="execute-live-owner"))
    cluster = registry.create_cluster(
        "execute-owner-recovery",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )
    monkeypatch.setattr(cluster_router, "require_cluster_or_owner_access", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id=owner.id, username="execute-live-owner"),
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("gateway.manifests",)))
        token = execution.acquire(cluster.id)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_in_progress"
    assert response.headers["X-Lens-Execution-Token"] == token
    assert execution.state(cluster.id)["token"] == token


def test_repeated_replays_and_409s_do_not_extend_the_run_heartbeat(monkeypatch):
    owner = UserDao().create(UserRecord(username="execute-heartbeat-owner"))
    cluster = registry.create_cluster(
        "execute-heartbeat-audit",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )
    principal = Principal(user_id=owner.id, username="execute-heartbeat-owner")
    token = execution.acquire(cluster.id)
    refresh_calls: list[tuple] = []
    original_refresh = execution.refresh

    def tracked_refresh(*args, **kwargs):
        refresh_calls.append((args, kwargs))
        return original_refresh(*args, **kwargs)

    monkeypatch.setattr(execution, "refresh", tracked_refresh)
    try:
        before = execution.state(cluster.id)["heartbeat_at"]
        for _ in range(2):
            blocked = cluster_router._execution_in_progress_response(cluster, principal, "busy")
            replay = cluster_router._idempotent_done_operation_response(
                cluster,
                principal,
                "gateway.manifests",
                ledger={"gateway.manifests": "user_done"},
            )
            assert blocked.status_code == 409
            assert replay is not None and replay.status_code == 200
        after = execution.state(cluster.id)["heartbeat_at"]
    finally:
        execution.release(cluster.id, token)

    assert refresh_calls == []
    assert before == after


def test_record_does_not_satisfy_an_accelerator_monitor_that_live_detection_found_absent(monkeypatch):
    cluster = _cluster("record-monitor-absent")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            accelerators=[{"vendor": "intel", "mode": "dra"}],
            monitoring={"mode": "managed", "namespace": LENS_NAMESPACE},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        monitor = next(
            operation for operation in operations if operation.id == "monitoring.accelerator.intel_gpu.monitor"
        )
        report = _operation_report(state, status="admin_required", admin_ids=(monitor.id,))
        statuses = cluster_router._operation_satisfaction(
            [monitor],
            states={"monitor:intel_gpu": {"state": "absent"}},
            ledger={},
            marker={},
            report=report,
            record_states={monitor.id: "done"},
        )
    assert statuses[monitor.id] == "pending-admin"


def test_complete_refreshes_detection_to_record_the_verification(monkeypatch):
    """Completion must run a full-visibility detection after the Lens
    operations so the admin verification record is persisted then, not only on
    a later component-detection refresh."""

    async def _healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.check_prometheus_health", _healthy)
    events: list[str] = []
    original_execute_lens = execution.execute_lens_operation

    async def _lens(*args, **kwargs):
        events.append("lens")
        return await original_execute_lens(*args, **kwargs)

    async def _reconcile(*_args, **_kwargs):
        return None

    async def detection(_cluster, state, **kwargs):
        events.append("detect-force" if kwargs.get("force") else "detect-cached")
        from llm_d_lens.cluster import component_detection

        return {spec.key: {"state": "absent"} for spec in component_detection.component_specs(state.plan)}

    monkeypatch.setattr(execution, "execute_lens_operation", _lens)
    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", _reconcile)
    monkeypatch.setattr(cluster_router, "_fresh_component_detections", detection)

    cluster = _cluster("complete-record-detection")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        token = execution.acquire(cluster.id)
        for operation in operations:
            if operation.executor != "lens":
                assert execution.mark_operation(cluster.id, token, operation.id, "user_done") is True
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"], token),
        )

    assert response.status_code == 204, response.text
    assert "lens" in events
    last_detection = max(index for index, event in enumerate(events) if event.startswith("detect"))
    assert last_detection > events.index("lens")
    assert events[last_detection] == "detect-force"


async def _skip_every_component(_cluster, state, **_kwargs):
    from llm_d_lens.cluster import component_detection

    return {
        spec.key: {"state": component_detection.COMPONENT_STATE_SKIPPED}
        for spec in component_detection.component_specs(state.plan)
    }


def test_complete_acquires_its_own_token_when_the_plan_has_no_pending_operations(monkeypatch):
    """A fully reusable plan has no admin/user operation that could issue a
    token, so completion must take the run lock itself and finalize the draft."""

    async def fake_evaluate(*_args, **_kwargs):
        return [], report

    async def fake_marker(*_args, **_kwargs):
        return {"verified": False, "status": "missing", "operations": []}

    async def fake_lens(*_args, **_kwargs):
        return None

    async def fake_record(*_args, **_kwargs):
        return {}

    async def fake_fresh(*_args, **_kwargs):
        return {}

    async def fake_persist(*_args, **_kwargs):
        return None

    async def fake_reconcile(*_args, **_kwargs):
        return None

    cluster = _cluster("complete-self-acquire")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": LENS_NAMESPACE,
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-tok",
                "secretName": "hf-tok",
                "secretNamespace": LENS_NAMESPACE,
                "secretNamespaceMode": "existing",
            },
            stack={"lwsEnabled": False, "crdsEnabled": True, "imagePrepullEnabled": False},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        report = _operation_report(state, status="ready", user_ids=(), admin_ids=())
        monkeypatch.setattr(cluster_router, "_evaluate_plan_operations", fake_evaluate)
        monkeypatch.setattr(cluster_router, "_plan_component_states", _skip_every_component)
        monkeypatch.setattr(cluster_router, "_read_handoff_marker", fake_marker)
        monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", fake_record)
        monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake_fresh)
        monkeypatch.setattr(execution, "execute_lens_operation", fake_lens)
        monkeypatch.setattr(execution, "persist_marker_gateway_port", fake_persist)
        monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", fake_reconcile)

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 204, response.text
    assert execution.completed_plan_hash(cluster.id) == stored["planHash"]
    assert registry.get_cluster(cluster.id).draft is False


def test_complete_without_a_token_allows_a_prior_satisfied_detection_ledger(monkeypatch):
    """A prior partial completion records detection-satisfied ops without
    running them; a retry must not be mistaken for a token-run bypass."""

    async def fake_lens(*_args, **_kwargs):
        return None

    async def fake_fresh(*_args, **_kwargs):
        return {}

    async def fake_persist(*_args, **_kwargs):
        return None

    async def fake_reconcile(*_args, **_kwargs):
        return None

    cluster = _cluster("complete-partial-retry")
    with TestClient(app) as client:
        stored = _zero_op_stored(client, cluster)
        _patch_zero_op_gate(monkeypatch)
        token = execution.acquire(cluster.id)
        assert (
            execution.mark_operation(
                cluster.id,
                token,
                "gateway.manifests",
                cluster_router.SATISFIED_DETECTION_STATUS,
            )
            is True
        )
        execution.release(cluster.id, token)

        monkeypatch.setattr(execution, "execute_lens_operation", fake_lens)
        monkeypatch.setattr(execution, "persist_marker_gateway_port", fake_persist)
        monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", fake_reconcile)
        monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake_fresh)

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 204, response.text
    assert registry.get_cluster(cluster.id).draft is False


def test_complete_without_a_token_rejects_a_live_concurrent_run(monkeypatch):
    cluster = _cluster("complete-live-lock")
    with TestClient(app) as client:
        stored = _zero_op_stored(client, cluster)
        _patch_zero_op_gate(monkeypatch)
        live_token = execution.acquire(cluster.id)
        try:
            response = client.post(
                f"/api/cluster/clusters/{cluster.id}/execution/complete",
                headers=_headers(stored["planHash"]),
            )
        finally:
            execution.release(cluster.id, live_token)

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_in_progress"


def _zero_op_stored(client, cluster):
    return _store_plan(
        client,
        cluster,
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:hf-tok",
            "secretName": "hf-tok",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        stack={"lwsEnabled": False, "crdsEnabled": True, "imagePrepullEnabled": False},
        monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
    )


async def _no_marker(*_args, **_kwargs):
    return {"verified": False, "status": "missing", "operations": []}


async def _no_record(*_args, **_kwargs):
    return {}


def _patch_zero_op_gate(monkeypatch):
    monkeypatch.setattr(cluster_router, "_plan_component_states", _skip_every_component)
    monkeypatch.setattr(cluster_router, "_read_handoff_marker", _no_marker)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", _no_record)


def test_complete_without_a_token_attaches_to_a_running_async_completion(monkeypatch):
    cluster = _cluster("complete-attach")
    with TestClient(app) as client:
        stored = _zero_op_stored(client, cluster)
        _patch_zero_op_gate(monkeypatch)
        monkeypatch.setattr(
            cluster_router,
            "_completion_progress_snapshot",
            lambda _cluster_id: {"status": "running", "phase": "operations"},
        )
        live_token = execution.acquire(cluster.id)
        try:
            response = client.post(
                f"/api/cluster/clusters/{cluster.id}/execution/complete",
                headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
            )
        finally:
            execution.release(cluster.id, live_token)

    assert response.status_code == 202, response.text
    assert response.json()["phase"] == "operations"


def test_complete_without_a_token_sync_caller_is_rejected_when_a_run_is_live(monkeypatch):
    cluster = _cluster("complete-sync-live")
    with TestClient(app) as client:
        stored = _zero_op_stored(client, cluster)
        _patch_zero_op_gate(monkeypatch)
        monkeypatch.setattr(
            cluster_router,
            "_completion_progress_snapshot",
            lambda _cluster_id: {"status": "running", "phase": "operations"},
        )
        live_token = execution.acquire(cluster.id)
        try:
            response = client.post(
                f"/api/cluster/clusters/{cluster.id}/execution/complete",
                headers=_headers(stored["planHash"]),
            )
        finally:
            execution.release(cluster.id, live_token)

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_in_progress"


def test_complete_without_a_token_does_not_bypass_a_ledger_only_user_operation(monkeypatch):
    """A user operation already recorded in the ledger means a token was
    issued; an expired/lost token must not be bypassed by calling complete."""

    cluster = _cluster("complete-ledger-only")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": LENS_NAMESPACE,
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={"tokenSource": "create-secret", "secretNamespace": LENS_NAMESPACE},
            stack={"lwsEnabled": False, "crdsEnabled": True, "imagePrepullEnabled": False},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        user_operation = next(operation for operation in operations if operation.id == "cache.hf-secret")
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, user_operation.id, "user_done") is True
        execution.release(cluster.id, token)

        _patch_zero_op_gate(monkeypatch)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_token_invalid"
    assert registry.get_cluster(cluster.id).draft is True


def _adopted_model_cache_stored(client, cluster):
    return _store_plan(
        client,
        cluster,
        gateway={
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:hf-tok",
            "secretName": "hf-tok",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        storage={
            "kind": "local-disk",
            "namespaceMode": "existing",
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "hostPath": "/data/models",
            "adoptExisting": {
                "pvcName": "prism-storage-storage-old",
                "pvName": "prism-storage-storage-old",
                "ownerId": "storage-old",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        },
        stack={"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
        monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
    )


def _patch_completion_mocks(monkeypatch, executed: list[str]):
    async def fake_lens(_cluster_id, _plan, operation, **_kwargs):
        executed.append(operation.id)
        return

    async def fake_marker(*_args, **_kwargs):
        return {"verified": False, "status": "missing", "operations": []}

    async def fake_record(*_args, **_kwargs):
        return {}

    async def fake_fresh(*_args, **_kwargs):
        return {}

    async def fake_persist(*_args, **_kwargs):
        return None

    async def fake_reconcile(*_args, **_kwargs):
        return None

    monkeypatch.setattr(execution, "execute_lens_operation", fake_lens)
    monkeypatch.setattr(cluster_router, "_read_handoff_marker", fake_marker)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", fake_record)
    monkeypatch.setattr(cluster_router, "_fresh_component_detections", fake_fresh)
    monkeypatch.setattr(execution, "persist_marker_gateway_port", fake_persist)
    monkeypatch.setattr("llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host", fake_reconcile)


def test_model_cache_storage_operations_omit_satellites_and_keep_home_storage(monkeypatch):
    from llm_d_lens.infrastructure.network import hostinfo

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    cluster = _cluster("storage-ops-no-satellites")
    gateway = {
        "provider": "istio",
        "namespace": LENS_NAMESPACE,
        "namespaceMode": "existing",
        "name": "lens-gateway",
    }
    hf_token_secret = {
        "tokenSource": "existing-secret:hf-tok",
        "secretName": "hf-tok",
        "secretNamespace": LENS_NAMESPACE,
        "secretNamespaceMode": "existing",
    }
    cases = [
        (
            "planned-local-disk",
            {
                "kind": "local-disk",
                "namespaceMode": "existing",
                "namespace": LENS_NAMESPACE,
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "readOnly": False,
                "hostPath": "/data/models",
            },
        ),
        (
            "adopted-local-disk",
            {
                "kind": "local-disk",
                "namespaceMode": "existing",
                "namespace": LENS_NAMESPACE,
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "readOnly": False,
                "hostPath": "/data/models",
                "adoptExisting": {
                    "pvcName": "prism-storage-storage-old",
                    "pvName": "prism-storage-storage-old",
                    "ownerId": "storage-old",
                    "capacity": "50Gi",
                    "accessMode": "ReadWriteMany",
                },
            },
        ),
        (
            "planned-nfs",
            {
                "kind": "nfs",
                "namespaceMode": "existing",
                "namespace": LENS_NAMESPACE,
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "readOnly": False,
                "nfsServer": "10.0.0.50",
                "nfsPath": "/exports/models",
            },
        ),
        (
            "adopted-nfs",
            {
                "kind": "nfs",
                "namespaceMode": "existing",
                "namespace": LENS_NAMESPACE,
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "readOnly": False,
                "nfsServer": "10.0.0.50",
                "nfsPath": "/exports/models",
                "adoptExisting": {
                    "pvcName": "prism-storage-storage-old",
                    "pvName": "prism-storage-storage-old",
                    "ownerId": "storage-old",
                    "capacity": "50Gi",
                    "accessMode": "ReadWriteMany",
                },
            },
        ),
    ]
    with TestClient(app) as client:
        for name, storage in cases:
            _store_plan(
                client,
                cluster,
                gateway=gateway,
                hfTokenSecret=hf_token_secret,
                storage=storage,
                stack={"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
                monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
            )
            state = _stored_state(cluster.id)
            operations = {
                operation.id: operation
                for operation in cluster_router.build_operations(
                    state.plan,
                    cluster_id=cluster.id,
                    storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
                )
            }
            assert "storage.satellites" not in operations, name
            if name.startswith("planned-"):
                assert {"storage.namespace", "storage.pv", "storage.pvc"} <= set(operations), name
                assert operations["storage.pv"].apply.manifests[0]["kind"] == "PersistentVolume"
                assert operations["storage.pvc"].apply.manifests[0]["kind"] == "PersistentVolumeClaim"


def test_tokenless_complete_ignores_legacy_satellite_operation_detection_and_marker(monkeypatch):
    cluster = _cluster("legacy-satellite-recompute")
    executed: list[str] = []
    with TestClient(app) as client:
        stored = _adopted_model_cache_stored(client, cluster)
        state = _stored_state(cluster.id)
        operations = cluster_router.build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=cluster_router._plan_storage_volume(state.plan, cluster.id),
        )
        assert not any(operation.id == "storage.satellites" for operation in operations)

        legacy_token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, legacy_token, "storage.satellites", "admin_done") is True
        execution.release(cluster.id, legacy_token)
        ClusterDao().mutate_component_detections(
            cluster.id,
            lambda current: {
                **current,
                "recordClusterId": cluster.id,
                "recordOperationStates": {"storage.satellites": "done"},
                "cache": {
                    "planHash": state.plan_hash,
                    "computedAt": datetime.now(UTC).isoformat(),
                    "components": {"storage-satellites:storage-old": {"state": "absent"}},
                },
            },
        )
        legacy_marker = {
            "namespace": state.plan.handoff.namespace or "default",
            "name": f"lens-admin-handoff-{state.plan_hash[:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["storage.satellites"],
        }

        async def legacy_record_states(*_args, **_kwargs):
            return {"storage.satellites": "done"}

        _patch_completion_mocks(monkeypatch, executed)
        monkeypatch.setattr(cluster_router, "_plan_component_states", _skip_every_component)
        monkeypatch.setattr(cluster_router, "_read_handoff_marker", _async_marker(legacy_marker))
        monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", legacy_record_states)

        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 204, response.text
    assert execution.is_completed(cluster.id, stored["planHash"]) is True
    assert registry.get_cluster(cluster.id).draft is False
    assert "storage.satellites" not in executed


def _mock_pool_verification(monkeypatch, *, verified: bool) -> None:
    from llm_d_lens.deploy import namespace_pool

    monkeypatch.setattr(namespace_pool, "pool_status", AsyncMock(return_value={"adminRequired": False}))
    monkeypatch.setattr(namespace_pool, "verify_pool", AsyncMock(return_value={"verified": verified}))
    monkeypatch.setattr(
        "llm_d_lens.monitoring.prometheus.reconcile_monitoring_nodeport_host",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "llm_d_lens.monitoring.prometheus.check_prometheus_health",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(cluster_router, "_resolve_marker_prometheus_endpoint", AsyncMock(return_value=None))


def _pool_admin_marker(state) -> dict:
    from llm_d_lens.deploy.namespace_pool import POOL_ADMIN_OPERATION_ID

    return {
        "namespace": "default",
        "name": f"lens-admin-handoff-{state.plan_hash[:16]}",
        "status": "complete",
        "verified": True,
        "operations": ["monitoring.stack", POOL_ADMIN_OPERATION_ID],
    }


def test_verify_admin_handoff_pool_failure_persists_nothing(monkeypatch):
    from llm_d_lens.deploy.namespace_pool import POOL_ADMIN_OPERATION_ID

    cluster = _cluster("verify-pool-failure")
    _mock_pool_verification(monkeypatch, verified=False)
    audit_calls: list[tuple] = []

    class _Auth:
        def audit(self, *args, **kwargs):
            audit_calls.append((args, kwargs))

    monkeypatch.setattr("llm_d_lens.auth.service.default_service", lambda: _Auth())
    persisted: list[tuple] = []
    monkeypatch.setattr(
        registry,
        "persist_discovered_monitoring_endpoints",
        lambda *args, **kwargs: persisted.append((args, kwargs)),
    )

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                admin_ids=("monitoring.stack", POOL_ADMIN_OPERATION_ID),
                marker=_pool_admin_marker(state),
            ),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_handoff_incomplete"
    assert execution.operations(cluster.id) == {}
    assert execution.state(cluster.id)["token"] is None
    assert audit_calls == []
    assert persisted == []


def test_verify_admin_handoff_pool_success_marks_and_audits_both(monkeypatch):
    from llm_d_lens.deploy.namespace_pool import POOL_ADMIN_OPERATION_ID

    cluster = _cluster("verify-pool-success")
    _mock_pool_verification(monkeypatch, verified=True)
    audit_calls: list[tuple] = []

    class _Auth:
        def audit(self, *args, **kwargs):
            audit_calls.append((args, kwargs))

    monkeypatch.setattr("llm_d_lens.auth.service.default_service", lambda: _Auth())
    persisted: list[tuple] = []
    monkeypatch.setattr(
        registry,
        "persist_discovered_monitoring_endpoints",
        lambda *args, **kwargs: persisted.append((args, kwargs)),
    )

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                admin_ids=("monitoring.stack", POOL_ADMIN_OPERATION_ID),
                marker=_pool_admin_marker(state),
            ),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["adminOperations"]) == {"monitoring.stack", POOL_ADMIN_OPERATION_ID}
    assert execution.operations(cluster.id) == {
        "monitoring.stack": "admin_done",
        POOL_ADMIN_OPERATION_ID: "admin_done",
    }
    assert execution.state(cluster.id)["token"] == body["token"]
    assert len(audit_calls) == 1
    assert set(audit_calls[0][1]["detail"]["adminOperations"]) == {
        "monitoring.stack",
        POOL_ADMIN_OPERATION_ID,
    }
    assert persisted


def test_image_prepull_timeout_names_still_pulling_images(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.cluster import images as images_module

    operation = SimpleNamespace(id="images.prepull", title="Apply the image pre-pull DaemonSet")
    wait = OperationWait(
        kind="rollout",
        target="daemonset/lens-image-puller",
        namespace="lens-images",
        timeout_seconds=1,
    )

    async def fake_status(_cluster_id, *, images=None, runner=None):
        return {
            "state": "pulling",
            "desired": 2,
            "images": [
                {"name": "ghcr.io/llm-d/router:v1", "ready": 2, "desired": 2, "state": "ready"},
                {"name": "vllm/vllm-openai:v0.30.0", "ready": 1, "desired": 2, "state": "pulling"},
            ],
        }

    clock = {"now": 1000.0}

    async def fake_wait_command(runner, argv, *, operation_id, timeout):
        clock["now"] += 10  # one slice elapses without the rollout finishing
        return CommandResult(tuple(argv), 1, "", "timed out")

    monkeypatch.setattr(images_module, "image_prepull_status", fake_status)
    monkeypatch.setattr(execution, "_run_wait_command", fake_wait_command)
    monkeypatch.setattr(execution, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    progress: list[str] = []
    progress_items: list[list[dict[str, str]]] = []

    async def on_progress(message: str) -> None:
        progress.append(message)

    async def on_progress_items(items: list[dict[str, str]]) -> None:
        progress_items.append(items)

    with pytest.raises(execution.OperationWaitFailedError) as excinfo:
        asyncio.run(
            execution._wait_for_image_prepull(
                "cid-prepull-timeout",
                operation,
                wait,
                object(),
                on_progress,
                on_progress_items,
            )
        )

    error = str(excinfo.value)
    assert "vllm/vllm-openai:v0.30.0" in error
    assert "ghcr.io/llm-d/router:v1" not in error
    assert "Retry" in error
    assert progress
    assert progress[0] == "Pulling images · 1 of 2 ready"
    assert progress_items
    assert progress_items[0] == [
        {"label": "llm-d/router:v1", "state": "ready"},
        {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
    ]


def test_completion_progress_update_merges_progress_items_and_keeps_detail():
    cluster = _cluster("progress-items-merge")
    try:
        cluster_router._completion_progress_update(
            cluster.id,
            operations=[
                {
                    "id": "images.prepull",
                    "title": "Apply the image pre-pull DaemonSet",
                    "state": "running",
                    "detail": "Pulling images · 1 of 2 ready",
                }
            ],
        )
        record = cluster_router._completion_progress_update(
            cluster.id,
            operation_id="images.prepull",
            operation_items=[
                {"label": "llm-d/router:v1", "state": "ready"},
                {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
            ],
        )
        row = record["operations"][0]
        assert row["title"] == "Apply the image pre-pull DaemonSet"
        assert row["state"] == "running"
        assert row["detail"] == "Pulling images · 1 of 2 ready"
        assert row["progressItems"] == [
            {"label": "llm-d/router:v1", "state": "ready"},
            {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
        ]

        cluster_router._completion_progress_update(
            cluster.id,
            operations=[{"id": "gateway.manifests", "title": "Gateway", "state": "running"}],
        )
        assert "progressItems" not in cluster_router._COMPLETION_PROGRESS[cluster.id]["operations"][0]
    finally:
        cluster_router._COMPLETION_PROGRESS.pop(cluster.id, None)


def _prepull_plan_overrides() -> dict:
    return {
        "stack": {
            "lwsEnabled": False,
            "crdsEnabled": False,
            "imagePrepullEnabled": True,
            "images": ["vllm/vllm-openai:v0.30.0", "ghcr.io/llm-d/llm-d-cuda:v0.9.0"],
        }
    }


def test_sync_operation_progress_row_carries_progress_items(monkeypatch):
    cluster = _cluster("execute-progress-items-sync")
    captured: list[dict] = []

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        on_progress=None,
        on_progress_items=None,
        **_kwargs,
    ):
        assert operation.id == "images.prepull"
        await on_progress("Pulling images · 1 of 2 ready")
        await on_progress_items(
            [
                {"label": "llm-d/router:v1", "state": "ready", "message": "ignored"},
                {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
                {"label": "org/vllm:v0.8.5", "state": "failed", "message": "ImagePullBackOff"},
            ]
        )
        captured.append(cluster_router._completion_progress_snapshot(cluster.id)["operations"][0])

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_prepull_plan_overrides())
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("images.prepull",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/images.prepull/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    row = captured[0]
    assert row["id"] == "images.prepull"
    assert row["state"] == "running"
    assert row["detail"] == "Pulling images · 1 of 2 ready"
    assert row["progressItems"] == [
        {"label": "llm-d/router:v1", "state": "ready"},
        {"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"},
        {"label": "org/vllm:v0.8.5", "state": "failed", "message": "ImagePullBackOff"},
    ]


def test_sync_operation_progress_row_omits_progress_items_when_unpublished(monkeypatch):
    cluster = _cluster("execute-progress-items-sync-none")
    captured: list[dict] = []

    async def fake_execute(_cluster_id, operation, *, on_progress=None, **_kwargs):
        await on_progress("Running the image pre-pull DaemonSet")
        captured.append(cluster_router._completion_progress_snapshot(cluster.id)["operations"][0])

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_prepull_plan_overrides())
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("images.prepull",)))
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/images.prepull/execute",
            headers=_headers(stored["planHash"]),
        )

    assert response.status_code == 200, response.text
    assert "progressItems" not in captured[0]
    assert captured[0]["detail"] == "Running the image pre-pull DaemonSet"


def test_async_operation_progress_row_survives_the_client_copy(monkeypatch):
    cluster = _cluster("execute-progress-items-async")

    async def fake_execute(
        _cluster_id,
        operation,
        *,
        on_progress=None,
        on_progress_items=None,
        **_kwargs,
    ):
        await on_progress("Pulling images · 0 of 1 ready")
        await on_progress_items([{"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"}])

    monkeypatch.setattr(execution, "execute_user_operation", fake_execute)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster, **_prepull_plan_overrides())
        state = _stored_state(cluster.id)
        _mock_plan_evaluation(monkeypatch, _operation_report(state, user_ids=("images.prepull",)))
        started = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/images.prepull/execute",
            headers={**_headers(stored["planHash"]), "X-Lens-Async-Completion": "1"},
        )
        progress = client.get(
            f"/api/cluster/clusters/{cluster.id}/execution/complete/progress",
            headers=_headers(stored["planHash"]),
        )

    assert started.status_code == 202, started.text
    body = progress.json()
    row = next(item for item in body["operations"] if item["id"] == "images.prepull")
    assert row["progressItems"] == [{"label": "vllm/vllm-openai:v0.30.0", "state": "pulling"}]
    assert row["detail"] == "Pulling images · 0 of 1 ready"


def test_admin_handoff_verify_invalidates_the_fresh_component_detection_cache(monkeypatch):
    cluster = _cluster("verify-invalidates-detection-cache")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        state = _stored_state(cluster.id)
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests"],
        }
        _mock_plan_evaluation(
            monkeypatch,
            _operation_report(
                state,
                status="admin_required",
                admin_ids=("gateway.namespace", "gateway.manifests"),
                marker=marker,
            ),
        )
        ClusterDao().mutate_component_detections(
            cluster.id,
            lambda _current: {
                "cache": {
                    "planHash": state.plan_hash,
                    "computedAt": datetime.now(UTC).isoformat(),
                    "components": {},
                },
                "authoritative": {"gateway.crds": {"state": "installed", "versionVerified": True}},
            },
        )
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert verified.status_code == 200, verified.text
    stored_detections = ClusterDao().get_component_detections(cluster.id) or {}
    assert "cache" not in stored_detections
    assert stored_detections["authoritative"]["gateway.crds"] == {
        "state": "installed",
        "versionVerified": True,
    }


@pytest.mark.asyncio
async def test_execute_outdated_lws_plan_namespace_lws_system_refuses_missing_release():
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("executor-lws-plan-lws-system")
    state = _store_plan_state(
        cluster,
        lensNamespace="lws-system",
        gateway={"provider": "gke", "namespace": "lws-system", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
    )
    operation = next(
        op for op in cluster_router.build_operations(state.plan, cluster_id=cluster.id) if op.id == "lws.controller"
    )
    assert operation.namespace == "lws-system"
    assert operation.apply.namespace == "lws-system"
    assert operation.apply.owned_namespaces == ("lws-system",)
    required = next(
        spec.required_version
        for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
        if spec.key == "lws"
    )
    outdated = {
        "state": component_detection.COMPONENT_STATE_OUTDATED,
        "action": "upgrade",
        "namespace": "lws-system",
        "version": "1.0.0",
        "requiredVersion": required,
    }

    class _Runner:
        def __init__(self):
            self.calls: list[tuple[str, ...]] = []

        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = tuple(str(item) for item in argv)
            self.calls.append(command)
            if command[:2] == ("helm", "status"):
                return CommandResult(command, 1, "", "Error: release: not found")
            return CommandResult(command, 0, "", "")

    runner = _Runner()
    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation(cluster.id, operation, runner=runner, detections={"lws": outdated})
    assert error.value.code == "component_detection_failed"
    assert "namespace 'lws-system'" in error.value.message
    assert "named 'lws'" in error.value.message
    assert "refuses to create a duplicate" in error.value.message
    assert not any(call[:2] == ("helm", "upgrade") for call in runner.calls)
    assert ("helm", "status", "lws", "--namespace", "lws-system") in runner.calls
