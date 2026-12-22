"""API behavior for the cluster provisioning-plan and permission-check routes."""

from __future__ import annotations

import importlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.auth.contracts import Principal
from llm_d_lens.auth.records import UserRecord
from llm_d_lens.cluster import execution, guard, registry, service
from llm_d_lens.cluster.capabilities import unit_namespaces
from llm_d_lens.cluster.evaluator import CapabilityCheckUnavailable, CapabilityReport, OperationReport
from llm_d_lens.cluster.remediation import AdminScriptSourceUnavailableError
from llm_d_lens.db.dao.audit_log import AuditLogDao
from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.db.dao.user import UserDao
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.storage.contracts import (
    DynamicPvcSpec,
    LocalDiskSpec,
    NfsSpec,
    StorageVolume,
    StorageVolumeKind,
    StorageVolumePurpose,
    StorageVolumeStatus,
)
from llm_d_lens.storage.store import default_store

cluster_router = importlib.import_module("llm_d_lens.cluster.router")

_real_cluster_is_ready = service.cluster_is_ready

CLUSTER_ID = "01234567"


@pytest.fixture(autouse=True)
def _cluster_not_ready(monkeypatch):
    async def _not_ready(_cluster) -> bool:
        return False

    monkeypatch.setattr(service, "cluster_is_ready", _not_ready)


@pytest.fixture(autouse=True)
def _lens_operator_allowed(monkeypatch):
    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)


@pytest.fixture(autouse=True)
def _no_component_detection(monkeypatch):
    """These tests exercise permission/handoff logic without a live cluster."""

    async def _none(_cluster, _state, **_kwargs):
        return {}

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", _none)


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


def _cluster(name: str = "plan-api-cluster") -> registry.Cluster:
    return registry.create_cluster(name, "", "kubeconfig: {}", draft=True)


def _plan_data(**overrides) -> dict:
    data = {
        "gateway": {"provider": "gke", "name": "lens-gateway"},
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


class _MarkerRunner:
    """Answer SSAR requests and a mutable admin marker without a cluster."""

    def __init__(self) -> None:
        self.marker: dict = {}

    async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
        if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker}), "")
        body = json.loads(input)
        answered = [
            {
                "apiVersion": "authorization.k8s.io/v1",
                "kind": "SelfSubjectAccessReview",
                "spec": item["spec"],
                "status": {"allowed": False},
            }
            for item in body["items"]
        ]
        return CommandResult(tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), "")


def _operation_report(
    state: dict,
    *,
    status: str = "admin_required",
    user_ids: tuple[str, ...] = (),
    admin_ids: tuple[str, ...] = ("gateway.namespace", "gateway.manifests"),
    advisory_ids: tuple[str, ...] = (),
    blocked_ids: tuple[str, ...] = (),
    marker: dict | None = None,
) -> OperationReport:
    return OperationReport(
        plan_hash=state["planHash"],
        plan_version=state["planVersion"],
        status=status,
        sufficient=status == "ready" and not blocked_ids,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[{"id": operation_id, "executor": "user"} for operation_id in user_ids],
        admin_operations=[{"id": operation_id, "executor": "admin"} for operation_id in admin_ids],
        lens_operations=[],
        advisory_operations=[{"id": operation_id, "executor": "admin"} for operation_id in advisory_ids],
        blocked_operations=[{"id": operation_id, "executor": "user"} for operation_id in blocked_ids],
        missing=[],
        marker=marker or {"namespace": "default", "name": "marker", "status": "missing", "verified": False},
    )


def _mock_operation_report(monkeypatch, report: OperationReport) -> None:
    async def fake(_cluster_id, _operations, **_kwargs):
        return report

    monkeypatch.setattr(cluster_router, "evaluate_operations", fake)


def test_get_cluster_returns_plan_null_for_a_draft():
    cluster = _cluster()

    with TestClient(app) as client:
        response = client.get(f"/api/cluster/clusters/{cluster.id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["cluster"]["id"] == cluster.id
    assert body["cluster"]["draft"] is True
    assert body["plan"] is None
    assert body["planHash"] is None
    assert body["planVersion"] is None


@pytest.mark.parametrize(
    "mode,success,installs",
    [("present", True, False), ("absent", True, True), ("partial", False, False), ("wrong-context", False, False)],
)
def test_keda_script_only_installs_on_verified_absence(monkeypatch, mode, success, installs):
    import subprocess

    cluster = _cluster()
    with TestClient(app) as client:
        plan = _store_plan(client, cluster)
        monkeypatch.setattr(registry, "read_kubeconfig", lambda _: "clusters: [{cluster: {server: https://target}}]")
        response = client.post(f"/api/cluster/clusters/{cluster.id}/keda-install-script")
        assert response.status_code == 200, response.text
        assert client.get(f"/api/cluster/clusters/{cluster.id}/plan").json()["planHash"] == plan["planHash"]
    mocks = """
installed=no
kubectl() {
    case "$1 $2" in
        'config current-context') echo test ;;
        'config view') if [[ $mode == wrong-context ]]; then echo wrong; else echo https://target; fi ;;
        'get crd') if [[ $mode == present ]]; then echo crd; fi ;;
        'get deployment') if [[ $mode == present || $installed == yes ]]; then echo keda/keda-operator; fi ;;
        'get apiservice') if [[ $mode == partial ]]; then echo api; fi ;;
        'wait '*|'rollout status') return 0 ;;
        *) return 1 ;;
    esac
}
helm() { installed=yes; echo install-called; }
"""
    result = subprocess.run(
        ["bash", "-s"],
        input=mocks + response.json()["script"],
        env={"mode": mode},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert (result.returncode == 0) is success, result.stderr
    assert ("install-called" in result.stdout) is installs


def test_put_plan_round_trips_and_rejects_a_stale_if_match():
    cluster = _cluster()

    with TestClient(app) as client:
        first = _store_plan(client, cluster)
        assert first["plan"]["gateway"]["provider"] == "gke"
        assert first["plan"]["planVersion"] == 6
        assert first["plan"]["hfTokenSecret"]["secretName"] == "lens-hf-token"
        assert first["planHash"]

        reloaded = client.get(f"/api/cluster/clusters/{cluster.id}/plan")
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json() == first

        stale = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 2}),
            headers={"If-Match": "not-the-current-hash"},
        )
        assert stale.status_code == 409, stale.text
        assert stale.headers["content-type"].startswith("application/problem+json")
        assert stale.json()["code"] == "plan_conflict"
        assert stale.json()["plan_hash"] == first["planHash"]

        updated = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 2}),
            headers={"If-Match": first["planHash"]},
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["planHash"] != first["planHash"]

        detail = client.get(f"/api/cluster/clusters/{cluster.id}").json()
        assert detail["planHash"] == updated.json()["planHash"]
        assert detail["plan"]["spec"] == {"replicas": 2}


def test_put_plan_mirrors_legacy_columns():
    cluster = _cluster()
    gateway = {
        "provider": "gke",
        "name": "lens-gateway",
        "publicUrl": "https://gateway.example.test",
        "port": 30080,
        "authzHost": "authz.example.test",
    }
    stack = {
        "routerVersion": "v1.0.0",
        "gieVersion": "v2.0.0",
        "ippVersion": "v3.0.0",
        "lwsEnabled": False,
        "crdsEnabled": False,
        "imagePrepullEnabled": False,
    }

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway=gateway,
            stack=stack,
            runtime={"inotifyEnabled": False, "inotifyLimit": 4096},
        )

    reloaded = registry.get_cluster(cluster.id)
    assert reloaded is not None
    assert reloaded.gateway_provider == "gke"
    assert reloaded.gateway_namespace == registry.get_cluster(cluster.id).lens_namespace
    assert reloaded.gateway_name == "lens-gateway"
    assert reloaded.gateway_public_url == "https://gateway.example.test"
    assert reloaded.gateway_port == 30080
    assert reloaded.gateway_authz_host == "authz.example.test"
    assert reloaded.inotify_max_user_instances == 4096
    assert reloaded.router_version == "v1.0.0"
    assert reloaded.gie_version == "v2.0.0"
    assert reloaded.ipp_version == "v3.0.0"
    assert reloaded.hf_token_secret_namespace == registry.get_cluster(cluster.id).lens_namespace  # noqa: S105
    assert reloaded.hf_token_secret_name == "lens-hf-token"  # noqa: S105 - a Kubernetes Secret name


def test_put_plan_stores_the_effective_gateway_namespace(monkeypatch):
    cluster = _cluster("effective-namespace-cluster")

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "gke", "name": "lens-gateway"},
        )
        _mock_operation_report(monkeypatch, _operation_report(stored))
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    effective = registry.gateway_namespace_for(cluster.id)
    assert effective == registry.get_cluster(cluster.id).lens_namespace
    assert stored["plan"]["gateway"]["namespace"] == effective
    state = guard.load_plan(cluster.id)
    assert state is not None
    assert state.plan.gateway.namespace == effective
    assert unit_namespaces(state.plan)["gateway.gke"] == (effective,)
    assert registry.get_cluster(cluster.id).gateway_namespace == effective
    # The remediation script hashes the same effective plan.
    assert remediation.status_code == 200, remediation.text
    assert remediation.json()["planHash"] == stored["planHash"]
    assert remediation.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]


def test_model_secrets_endpoint_returns_partial_and_keeps_items(monkeypatch):
    import asyncio

    cluster = registry.create_cluster("model-secrets-endpoint", "", "apiVersion: v1\nkind: Config", draft=False)
    items = [{"namespace": "lens-ns", "name": "hf", "createdAt": ""}]
    warnings = ["Cluster-wide Secret listing is not permitted; only Lens namespaces were scanned."]

    async def fake_list(_cluster):
        return items, warnings

    monkeypatch.setattr(service, "list_model_secrets", fake_list)

    result = asyncio.run(cluster_router.model_secrets(cluster_id=cluster.id))

    assert result["items"] == items
    assert result["partial"] is True
    assert result["warnings"] == warnings


def test_plan_routes_return_plan_missing_without_a_stored_plan():
    cluster = _cluster()

    with TestClient(app) as client:
        plan = client.get(f"/api/cluster/clusters/{cluster.id}/plan")
        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        put = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(),
            headers={"If-Match": "no-plan-yet"},
        )

    assert plan.status_code == 409
    assert plan.json()["code"] == "plan_missing"
    assert check.status_code == 409
    assert check.json()["code"] == "plan_missing"
    assert put.status_code == 409
    assert put.json()["code"] == "plan_conflict"


def test_put_plan_is_blocked_while_an_execution_run_is_active():
    cluster = _cluster()
    token = execution.acquire(cluster.id)
    try:
        with TestClient(app) as client:
            blocked = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=_plan_data())
    finally:
        execution.release(cluster.id, token)

    assert blocked.status_code == 409, blocked.text
    assert blocked.json()["code"] == "execution_in_progress"


def test_cancel_requires_an_active_run_and_releases_the_run_token():
    cluster = _cluster()

    with TestClient(app) as client:
        idle = client.post(f"/api/cluster/clusters/{cluster.id}/execution/cancel", json={})
        assert idle.status_code == 409, idle.text
        assert idle.json()["code"] == "execution_not_running"

        token = execution.acquire(cluster.id)
        canceled = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/cancel",
            json={"token": token},
        )
        assert canceled.status_code == 204, canceled.text
        # Cancelling sets the flag and then releases the lock, so the next run
        # can start immediately instead of waiting for the stale heartbeat.
        state = execution.state(cluster.id)
        assert state == {
            "token": None,
            "started_at": None,
            "heartbeat_at": None,
            "cancel_requested": False,
        }

        restart_token = execution.acquire(cluster.id)
        assert restart_token and restart_token != token
        execution.release(cluster.id, restart_token)


def _report(**overrides) -> CapabilityReport:
    values = {
        "plan_hash": "plan-hash",
        "status": "sufficient",
        "sufficient": True,
        "identity": {"username": "alice"},
        "checked_at": datetime(2026, 1, 1, tzinfo=UTC),
        "missing": [],
        "skipped": [],
    }
    values.update(overrides)
    return CapabilityReport(**values)


def test_permission_check_reports_ready_admin_required_and_unavailable(monkeypatch):
    cluster = _cluster()
    missing = [
        {
            "operationId": "gateway.namespace",
            "verb": "create",
            "apiGroup": "",
            "resource": "namespaces",
            "scope": "cluster",
        }
    ]

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)

        async def ready(_cluster_id, _operations, **kwargs):
            return OperationReport(
                plan_hash=kwargs["plan_hash"],
                plan_version=kwargs["plan_version"],
                status="ready",
                sufficient=True,
                checked_at=datetime(2026, 1, 1, tzinfo=UTC),
                user_operations=[{"id": "inotify.daemonset", "executor": "user"}],
                admin_operations=[],
                lens_operations=[{"id": "gateway.exposure", "executor": "lens"}],
                missing=[],
                marker={"namespace": "default", "name": "marker", "status": "missing", "verified": False},
            )

        monkeypatch.setattr(cluster_router, "evaluate_operations", ready)
        ok = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert ok.status_code == 200, ok.text
        body = ok.json()
        assert body["planHash"] == stored["planHash"]
        assert body["status"] == "ready"
        assert body["sufficient"] is True
        assert body["userOperations"] == [{"id": "inotify.daemonset", "executor": "user"}]
        assert body["lensOperations"] == [{"id": "gateway.exposure", "executor": "lens"}]
        assert body["missing"] == []
        assert body["remediation"] == {"path": f"/api/cluster/clusters/{cluster.id}/permission-remediation"}

        async def admin_required(_cluster_id, _operations, **kwargs):
            return OperationReport(
                plan_hash=kwargs["plan_hash"],
                plan_version=kwargs["plan_version"],
                status="admin_required",
                sufficient=False,
                checked_at=datetime(2026, 1, 1, tzinfo=UTC),
                user_operations=[],
                admin_operations=[{"id": "gateway.namespace", "executor": "admin", "missing": missing}],
                lens_operations=[],
                missing=missing,
                marker={"namespace": "default", "name": "marker", "status": "missing", "verified": False},
            )

        monkeypatch.setattr(cluster_router, "evaluate_operations", admin_required)
        denied_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert denied_response.status_code == 200, denied_response.text
        assert denied_response.json()["status"] == "admin_required"
        assert denied_response.json()["sufficient"] is False
        assert denied_response.json()["adminOperations"][0]["id"] == "gateway.namespace"
        assert denied_response.json()["missing"] == missing

        async def unavailable(_cluster_id, _operations, **_kwargs):
            raise CapabilityCheckUnavailable("kubectl could not run")

        monkeypatch.setattr(cluster_router, "evaluate_operations", unavailable)
        unavailable_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert unavailable_response.status_code == 503, unavailable_response.text
        assert unavailable_response.headers["content-type"].startswith("application/problem+json")
        assert unavailable_response.json()["code"] == "capability_check_unavailable"


def test_permission_remediation_returns_the_admin_operation_script(monkeypatch):
    cluster = _cluster()
    audit = AuditLogDao()

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["filename"] == f"lens-admin-operations-{cluster.id[:8]}.sh"
    assert body["planHash"] == stored["planHash"]
    assert body["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert body["advisoryIncluded"] is True
    assert body["marker"] == {
        "namespace": stored["plan"]["lensNamespace"],
        "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
    }
    assert body["warnings"] == []
    assert "set -euo pipefail" in body["script"]
    assert "umask 077" in body["script"]
    assert "base64 -d" in body["script"]
    assert "kubectl apply --namespace " in body["script"]
    assert "write_marker complete" in body["script"]
    assert "clusterrole" not in body["script"].lower()
    events = audit.list(event_type="cluster_permission_remediation_rendered", cluster_id=cluster.id, limit=10)
    assert events
    assert events[0].detail["planHash"] == stored["planHash"]
    assert events[0].detail["adminOperations"] == ["gateway.namespace", "gateway.manifests"]


def test_permission_remediation_omits_advisory_operations_when_excluded(monkeypatch):
    cluster = _cluster("remediation-opt-out-advisory")
    audit = AuditLogDao()

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, admin_ids=("gateway.namespace",), advisory_ids=("gateway.manifests",)),
        )
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/permission-remediation",
            json={"includeAdvisory": False},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["adminOperations"] == ["gateway.namespace"]
    assert body["advisoryIncluded"] is False
    assert "append_done gateway.manifests" not in body["script"]
    advisory_headers = [
        line.rstrip() for line in body["script"].splitlines() if line.startswith("# advisoryOperations:")
    ]
    assert advisory_headers == ["# advisoryOperations:"]
    events = audit.list(event_type="cluster_permission_remediation_rendered", cluster_id=cluster.id, limit=10)
    assert events
    assert events[0].detail["advisoryIncluded"] is False
    assert events[0].detail["adminOperations"] == ["gateway.namespace"]


def test_permission_remediation_registers_cluster_update_permission():
    from llm_d_lens.auth.routes import ROUTE_PERMISSIONS

    entries = {
        (entry.method, entry.path, entry.permission)
        for entry in ROUTE_PERMISSIONS
        if entry.path == "/api/cluster/clusters/{cluster_id}/permission-remediation"
    }
    assert entries == {("POST", "/api/cluster/clusters/{cluster_id}/permission-remediation", "cluster:cluster:update")}


def test_permission_remediation_requires_a_stored_plan():
    cluster = _cluster()

    with TestClient(app) as client:
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "plan_missing"


def test_permission_remediation_rejects_a_ready_plan(monkeypatch):
    cluster = _cluster()

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, status="ready", admin_ids=()))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_operations_not_required"
    assert response.json()["status"] == "ready"


def test_permission_remediation_rejects_unknown_payload_fields():
    cluster = _cluster()

    with TestClient(app) as client:
        _store_plan(client, cluster)
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/permission-remediation",
            json={"includeAdvisory": False, "skip": True},
        )

    assert response.status_code == 422, response.text


def test_permission_remediation_maps_chart_source_failure_to_503(monkeypatch):
    cluster = _cluster("chart-source-cluster")

    def unavailable(_source, **_kwargs):
        raise AdminScriptSourceUnavailableError("chart pull failed")

    monkeypatch.setattr("llm_d_lens.cluster.remediation.resolve_chart_crds", unavailable)
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        _mock_operation_report(monkeypatch, _operation_report(stored, admin_ids=("lws.namespace", "lws.crds")))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 503, response.text
    assert response.json()["code"] == "admin_script_source_unavailable"


def test_permission_remediation_warns_about_blocked_user_operations(monkeypatch):
    cluster = _cluster("blocked-warning-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, status="blocked", blocked_ids=("cache.hf-secret",)),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == ["1 user-owned operation(s) are blocked and are not in this script"]
    assert "cache.hf-secret" not in response.json()["script"]


def test_permission_remediation_rejects_a_plan_that_needs_resave():
    from llm_d_lens.cluster.plan import normalize_plan

    cluster = _cluster("resave-remediation-plan")
    plan = normalize_plan(_plan_data(), cluster_id=cluster.id)
    raw = plan.model_dump(mode="json", by_alias=True)
    raw["gateway"].pop("serviceType", None)
    assert ClusterDao().set_provisioning_plan(cluster.id, raw) is True

    with TestClient(app) as client:
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "plan_resave_required"


def test_permission_remediation_allows_the_owner_and_rejects_others(monkeypatch):
    owner = UserDao().create(UserRecord(username="remediation-owner"))
    cluster = registry.create_cluster(
        "owner-remediation-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id=owner.id, username="remediation-owner"),
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored))
        allowed = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert allowed.status_code == 200, allowed.text

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id="not-the-owner", username="not-the-owner"),
    )
    with TestClient(app) as client:
        denied = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert denied.status_code == 403, denied.text
    assert denied.json()["code"] == "forbidden"


def test_cluster_or_owner_access_allows_the_owner_and_rejects_others(monkeypatch):
    owner = UserDao().create(UserRecord(username="plan-owner"))
    cluster = registry.create_cluster(
        "owner-plan-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id=owner.id, username="plan-owner"),
    )
    with TestClient(app) as client:
        allowed = client.get(f"/api/cluster/clusters/{cluster.id}")
    assert allowed.status_code == 200, allowed.text

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id="not-the-owner", username="not-the-owner"),
    )
    with TestClient(app) as client:
        denied = client.get(f"/api/cluster/clusters/{cluster.id}")
    assert denied.status_code == 403, denied.text
    assert denied.json()["code"] == "forbidden"


def _storage_record(cluster: registry.Cluster, **overrides) -> StorageVolume:
    values = {
        "id": "storage-old1234",
        "clusterId": cluster.id,
        "name": "team-models",
        "kind": StorageVolumeKind.LOCAL_DISK,
        "status": StorageVolumeStatus.READY,
        "capacity": "50Gi",
        "readOnly": False,
        "purposes": [StorageVolumePurpose.MODEL_CACHE],
        "localDisk": LocalDiskSpec(hostPath="/data/models", namespace=f"lens-system-{cluster.id}"),
    }
    values.update(overrides)
    return StorageVolume(**values)


def _local_storage_plan(**overrides) -> dict:
    storage = {
        "kind": "local-disk",
        "hostPath": "/data/models",
        "capacity": "50Gi",
        "readOnly": False,
        "purposes": ["model-cache"],
    }
    storage.update(overrides)
    return storage


def test_put_plan_reuses_an_existing_storage_volume_by_id():
    cluster = _cluster("storage-plan-id")
    store = default_store()
    record = store.create(_storage_record(cluster))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(volumeId=record.id),
            modelCache={"enabled": False, "storageVolumeRef": "some-other-display-name"},
        )

    assert stored["plan"]["storage"]["volumeId"] == record.id
    assert len(store.list()) == 1
    reloaded = store.get(record.id)
    assert reloaded is not None
    assert reloaded.name == "team-models"


def test_put_plan_reuses_an_existing_storage_volume_by_display_name_and_spec():
    cluster = _cluster("storage-plan-name")
    store = default_store()
    record = store.create(_storage_record(cluster))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(),
            modelCache={"enabled": False, "storageVolumeRef": "team-models"},
        )

    assert stored["plan"]["storage"]["volumeId"] == record.id
    assert len(store.list()) == 1
    assert store.get(record.id).name == "team-models"


def test_put_plan_keeps_the_default_volume_id_when_no_record_matches():
    cluster = _cluster("storage-plan-default")
    store = default_store()
    record = store.create(_storage_record(cluster, capacity="999Gi"))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(),
            modelCache={"enabled": False, "storageVolumeRef": "team-models"},
        )

    assert stored["plan"]["storage"]["volumeId"] == f"storage-{cluster.id}"
    assert len(store.list()) == 1
    assert store.get(record.id).id == record.id
    assert store.get(record.id).capacity == "999Gi"


def test_put_plan_does_not_create_a_storage_record():
    cluster = _cluster("storage-plan-no-create")

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(),
            modelCache={"enabled": False, "storageVolumeRef": "team-models"},
        )

    assert stored["plan"]["storage"]["volumeId"] == f"storage-{cluster.id}"
    assert default_store().list() == []


@pytest.mark.parametrize(
    "record_overrides",
    [
        {"capacity": "60Gi"},
        {"localDisk": LocalDiskSpec(hostPath="/data/other")},
        {"status": StorageVolumeStatus.FAILED},
        {
            "kind": StorageVolumeKind.NFS,
            "localDisk": None,
            "nfs": NfsSpec(server="nfs.example.test", path="/exports/models"),
        },
        {
            "kind": StorageVolumeKind.DYNAMIC_PVC,
            "localDisk": None,
            "dynamicPvc": DynamicPvcSpec(storageClass="standard", namespace="lens-storage"),
        },
    ],
)
def test_put_plan_rejects_an_explicit_volume_id_with_a_different_spec(record_overrides):
    cluster = _cluster("storage-plan-id-conflict")
    record = default_store().create(_storage_record(cluster, **record_overrides))

    with TestClient(app) as client:
        response = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                storage=_local_storage_plan(volumeId=record.id),
                modelCache={"enabled": False, "storageVolumeRef": "team-models"},
            ),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "storage_volume_id_conflict"
    assert response.json()["volume_id"] == record.id


def test_put_plan_reuses_an_old_volume_when_the_plan_has_no_display_name():
    cluster = _cluster("storage-plan-no-display")
    store = default_store()
    record = store.create(_storage_record(cluster))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(),
            modelCache={"enabled": False},
        )

    assert stored["plan"]["storage"]["volumeId"] == record.id


def test_put_plan_keeps_the_default_id_when_a_display_name_less_spec_is_ambiguous():
    cluster = _cluster("storage-plan-ambiguous")
    store = default_store()
    first = store.create(_storage_record(cluster, name="first-cache"))
    second = store.create(_storage_record(cluster, id="storage-second2", name="second-cache"))

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            storage=_local_storage_plan(),
            modelCache={"enabled": False},
        )

    assert {first.id, second.id}.isdisjoint({stored["plan"]["storage"]["volumeId"]})
    assert stored["plan"]["storage"]["volumeId"] == f"storage-{cluster.id}"


def test_put_plan_backfills_the_existing_gateway_service_type(monkeypatch):
    from llm_d_lens.model_service.gateway_ops import GatewayOpsService

    cluster = _cluster("gateway-service-type")

    async def fake_service_type(_self, _cluster_id, _namespace, _name, _provider):
        return "LoadBalancer"

    monkeypatch.setattr(GatewayOpsService, "existing_gateway_service_type", fake_service_type)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "envoy-ai-gateway",
                "namespaceMode": "create",
                "name": "lens-gateway",
            },
        )

    assert stored["plan"]["gateway"]["serviceType"] == "LoadBalancer"
    assert guard.load_plan(cluster.id).plan.gateway.service_type == "LoadBalancer"


def test_get_plan_returns_plan_invalid_for_a_malformed_stored_plan():
    cluster = _cluster("malformed-plan")

    assert (
        ClusterDao().set_provisioning_plan(
            cluster.id,
            {"gateway": {"provider": "istio", "namespace": "g", "name": "g"}, "unexpected": True},
        )
        is True
    )

    with TestClient(app) as client:
        response = client.get(f"/api/cluster/clusters/{cluster.id}/plan")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "plan_invalid"


def test_stale_if_match_does_not_read_the_existing_service_type(monkeypatch):
    from llm_d_lens.model_service.gateway_ops import GatewayOpsService

    cluster = _cluster("stale-service-type")
    calls: list[str] = []

    async def fake_service_type(_self, _cluster_id, _namespace, _name, _provider):
        calls.append("read")
        return "NodePort"

    monkeypatch.setattr(GatewayOpsService, "existing_gateway_service_type", fake_service_type)
    with TestClient(app) as client:
        first = _store_plan(client, cluster)
        calls.clear()
        stale = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 9}),
            headers={"If-Match": "stale-hash"},
        )

    assert stale.status_code == 409, stale.text
    assert stale.json()["code"] == "plan_conflict"
    assert first["planHash"]
    assert calls == []


def test_service_type_discovery_failure_does_not_block_saving(monkeypatch):
    from llm_d_lens.model_service.gateway_ops import GatewayOpsService

    cluster = _cluster("service-type-unreachable")

    async def failing_service_type(_self, *_args, **_kwargs):
        raise RuntimeError("cluster unreachable")

    monkeypatch.setattr(GatewayOpsService, "existing_gateway_service_type", failing_service_type)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)

    assert stored["plan"]["gateway"]["serviceType"] is None


def test_put_plan_can_repair_an_invalid_stored_plan():
    cluster = _cluster("repair-invalid-plan")
    assert (
        ClusterDao().set_provisioning_plan(
            cluster.id,
            {"gateway": {"provider": "istio", "namespace": "g", "name": "g"}, "unexpected": True},
        )
        is True
    )

    with TestClient(app) as client:
        broken = client.get(f"/api/cluster/clusters/{cluster.id}/plan")
        repaired = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=_plan_data())
        after = client.get(f"/api/cluster/clusters/{cluster.id}/plan")

    assert broken.status_code == 409, broken.text
    assert broken.json()["code"] == "plan_invalid"
    assert repaired.status_code == 200, repaired.text
    assert after.status_code == 200, after.text


def test_put_plan_with_if_match_and_no_valid_current_plan_is_a_conflict():
    cluster = _cluster("repair-invalid-if-match")
    assert (
        ClusterDao().set_provisioning_plan(
            cluster.id,
            {"gateway": {"provider": "istio", "namespace": "g", "name": "g"}, "unexpected": True},
        )
        is True
    )

    with TestClient(app) as client:
        response = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(),
            headers={"If-Match": "stale-hash"},
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "plan_conflict"


def test_permission_check_and_remediation_reject_plans_that_need_resave():
    from llm_d_lens.cluster.plan import normalize_plan

    cluster = _cluster("resave-plan")
    plan = normalize_plan(_plan_data(), cluster_id=cluster.id)
    raw = plan.model_dump(mode="json", by_alias=True)
    raw["gateway"].pop("serviceType", None)
    assert ClusterDao().set_provisioning_plan(cluster.id, raw) is True

    with TestClient(app) as client:
        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert check.status_code == 409, check.text
    assert check.json()["code"] == "plan_resave_required"
    assert remediation.status_code == 409, remediation.text
    assert remediation.json()["code"] == "plan_resave_required"


def test_put_plan_rejects_an_unknown_gateway_service_type():
    cluster = _cluster("invalid-service-type")

    with TestClient(app) as client:
        response = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                gateway={
                    "provider": "envoy-ai-gateway",
                    "name": "lens-gateway",
                    "serviceType": "ExternalName",
                }
            ),
        )

    assert response.status_code == 422, response.text


def test_permission_check_maps_catalog_errors(monkeypatch):
    from llm_d_lens.cluster.operations import OperationDependencyError

    cluster = _cluster("catalog-error")
    with TestClient(app) as client:
        _store_plan(client, cluster)

        def broken(_plan, **_kwargs):
            raise OperationDependencyError("admin depends on user")

        monkeypatch.setattr(cluster_router, "build_operations", broken)
        dependency = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

        assert dependency.status_code == 400, dependency.text
        assert dependency.json()["code"] == "operation_dependency_invalid"

        def invalid(_plan, **_kwargs):
            raise ValueError("bad catalog")

        monkeypatch.setattr(cluster_router, "build_operations", invalid)
        catalog = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

        assert catalog.status_code == 400, catalog.text
        assert catalog.json()["code"] == "operation_invalid"


def _verified_marker(state: dict, admin_ids: tuple[str, ...] = ("gateway.namespace", "gateway.manifests")) -> dict:
    return {
        "namespace": "default",
        "name": f"lens-admin-handoff-{state['planHash'][:16]}",
        "status": "complete",
        "verified": True,
        "operations": list(admin_ids),
    }


def test_admin_handoff_status_downgrades_complete_when_operations_remain(monkeypatch):
    cluster = _cluster("handoff-remaining-status")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": [],
        }
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=marker))
        response = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "partial"
    assert response.json()["remainingOperations"] == ["gateway.namespace", "gateway.manifests"]


def test_permission_check_includes_a_reclassified_failed_operation(monkeypatch):
    cluster = _cluster("resplit-permission-check")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.manifests", "failed_permission") is True
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, user_ids=("gateway.manifests",), admin_ids=(), status="ready"),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "admin_required"
    assert response.json()["userOperations"] == []
    assert response.json()["adminOperations"] == [
        {"id": "gateway.namespace", "executor": "admin"},
        {"id": "gateway.manifests", "executor": "admin"},
    ]


def test_resplit_failed_operation_is_preserved_and_becomes_admin(monkeypatch):
    cluster = _cluster("resplit-verify-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "inotify.daemonset", "user_done") is True
        assert execution.mark_operation(cluster.id, token, "gateway.manifests", "failed_permission") is True
        marker = _verified_marker(stored, ("gateway.namespace", "gateway.manifests"))
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, user_ids=("gateway.manifests",), admin_ids=(), marker=marker),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        status_response = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert response.json()["token"] == token
    assert execution.operations(cluster.id) == {
        "inotify.daemonset": "user_done",
        "gateway.namespace": "admin_done",
        "gateway.manifests": "admin_done",
    }
    assert status_response.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert remediation.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]


def test_admin_handoff_status_includes_a_reclassified_failed_operation(monkeypatch):
    cluster = _cluster("resplit-status-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.manifests", "failed_permission") is True
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, user_ids=("gateway.manifests",), admin_ids=()),
        )
        response = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")

    assert response.status_code == 200, response.text
    assert response.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert response.json()["remainingOperations"] == ["gateway.namespace", "gateway.manifests"]


def test_reclassified_handoff_requires_the_existing_run_token(monkeypatch):
    cluster = _cluster("resplit-stale-token-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.manifests", "failed_permission") is True
        assert execution.release(cluster.id, token) is True
        marker = _verified_marker(stored, ("gateway.namespace", "gateway.manifests"))
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, user_ids=("gateway.manifests",), admin_ids=(), marker=marker),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_token_invalid"


def test_permission_remediation_includes_a_reclassified_failed_operation(monkeypatch):
    cluster = _cluster("resplit-remediation-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert execution.mark_operation(cluster.id, token, "gateway.manifests", "failed_permission") is True
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, user_ids=("gateway.manifests",), admin_ids=()),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert response.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert "gateway.manifests" in response.json()["script"]


def test_admin_handoff_status_reads_marker_and_does_not_write(monkeypatch):
    cluster = _cluster("handoff-status-cluster")
    audit = AuditLogDao()

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "partial",
            "verified": False,
            "operations": ["gateway.namespace"],
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, admin_ids=("gateway.namespace", "gateway.manifests"), marker=marker),
        )
        response = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "partial"
    assert body["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert body["remainingOperations"] == ["gateway.manifests"]
    assert body["token"] is None
    assert execution.state(cluster.id)["token"] is None
    assert audit.list(event_type="cluster_admin_handoff_verified", cluster_id=cluster.id) == []


def test_admin_handoff_verify_returns_token_marks_admin_done_and_is_idempotent(monkeypatch):
    cluster = _cluster("handoff-verify-cluster")
    cleared: list[bool] = []
    monkeypatch.setattr(cluster_router, "clear_capability_cache", lambda: cleared.append(True))

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        first = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

        assert first.status_code == 200, first.text
        first_body = first.json()
        token = first_body["token"]
        assert token
        assert first_body["status"] == "complete"
        assert first_body["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
        assert first_body["remainingOperations"] == []
        assert execution.operations(cluster.id) == {
            "gateway.namespace": "admin_done",
            "gateway.manifests": "admin_done",
        }
        assert execution.state(cluster.id)["token"] == token

        # A user operation reuses the token; a second verify must not acquire
        # again or clear this ledger.
        assert execution.mark_operation(cluster.id, token, "inotify.daemonset", "user_done") is True
        second = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert second.status_code == 200, second.text
    assert second.json()["token"] == token
    assert execution.state(cluster.id)["token"] == token
    assert execution.operations(cluster.id) == {
        "gateway.namespace": "admin_done",
        "gateway.manifests": "admin_done",
        "inotify.daemonset": "user_done",
    }
    assert cleared == [True, True]
    events = AuditLogDao().list(event_type="cluster_admin_handoff_verified", cluster_id=cluster.id, limit=10)
    assert len(events) == 2
    assert events[0].detail["planHash"] == stored["planHash"]


def test_admin_handoff_verify_rejects_incomplete_stale_and_unconfirmed_markers(monkeypatch):
    cluster = _cluster("handoff-error-cluster")
    cases = [
        ("missing", "admin_handoff_incomplete"),
        ("partial", "admin_handoff_incomplete"),
        ("stale", "admin_handoff_stale"),
        ("unconfirmed", "admin_handoff_unconfirmed"),
        ("unknown", "admin_handoff_unconfirmed"),
    ]

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        for marker_status, code in cases:
            marker = {
                "namespace": "default",
                "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
                "status": marker_status,
                "verified": False,
                "operations": [],
            }
            _mock_operation_report(monkeypatch, _operation_report(stored, marker=marker))
            response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
            assert response.status_code == 409, response.text
            assert response.json()["code"] == code
            assert response.json()["remainingOperations"] == ["gateway.namespace", "gateway.manifests"]
            assert execution.state(cluster.id)["token"] is None
            assert execution.operations(cluster.id) == {}


def test_admin_handoff_verify_releases_token_when_ledger_write_fails(monkeypatch):
    cluster = _cluster("handoff-release-cluster")

    def fail_mark(*_args, **_kwargs):
        return False

    monkeypatch.setattr("llm_d_lens.cluster.execution.mark_operations", fail_mark)
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "execution_in_progress"
    assert execution.state(cluster.id)["token"] is None


def test_admin_handoff_verify_rejects_a_ready_plan(monkeypatch):
    cluster = _cluster("handoff-ready-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, status="ready", admin_ids=(), marker=_verified_marker(stored, ())),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_operations_not_required"
    assert execution.state(cluster.id)["token"] is None


def test_admin_handoff_routes_register_read_and_update_permissions():
    from llm_d_lens.auth.routes import ROUTE_PERMISSIONS

    entries = {
        (entry.method, entry.path, entry.permission)
        for entry in ROUTE_PERMISSIONS
        if entry.path.startswith("/api/cluster/") and "admin-handoff" in entry.path
    }
    assert entries == {
        ("POST", "/api/cluster/clusters/{cluster_id}/admin-handoff/verify", "cluster:cluster:update"),
        ("GET", "/api/cluster/clusters/{cluster_id}/admin-handoff/status", "cluster:cluster:read"),
    }


def test_admin_handoff_verify_and_status_bypass_a_cached_missing_marker(monkeypatch):
    cluster = _cluster("handoff-cache-cluster")
    runner = _MarkerRunner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cluster_id: runner)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cluster_id: None)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert check.status_code == 200, check.text
        assert check.json()["marker"]["status"] == "missing"

        admin_ids = [entry["id"] for entry in check.json()["adminOperations"]]
        runner.marker = {
            "planHash": stored["planHash"],
            "status": "complete",
            "operations": ",".join(admin_ids),
            "completedAt": "2026-01-01T00:00:00Z",
        }

        status = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "complete"

        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert verified.status_code == 200, verified.text
    assert verified.json()["status"] == "complete"
    assert verified.json()["token"]
    assert set(execution.operations(cluster.id)) == set(admin_ids)


def test_permission_check_treats_verified_admin_done_operations_as_completed(monkeypatch):
    cluster = _cluster("handoff-completed-check")
    allowed_namespace = ""

    class _SplitRunner(_MarkerRunner):
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker}), "")
            body = json.loads(input)
            answered = []
            for item in body["items"]:
                attributes = (item.get("spec") or {}).get("resourceAttributes") or {}
                allowed = attributes.get("resource") == "secrets" and attributes.get("namespace") == allowed_namespace
                answered.append(
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": allowed},
                    }
                )
            return CommandResult(
                tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), ""
            )

    runner = _SplitRunner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cluster_id: runner)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cluster_id: None)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        allowed_namespace = stored["plan"]["lensNamespace"]
        before = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert before.status_code == 200, before.text
        before_body = before.json()
        admin_ids = [entry["id"] for entry in before_body["adminOperations"]]
        assert admin_ids
        assert "cache.hf-secret" in {entry["id"] for entry in before_body["userOperations"]}

        runner.marker = {
            "planHash": stored["planHash"],
            "status": "complete",
            "operations": ",".join(admin_ids),
        }
        # The verified marker alone is not enough: the run must have recorded
        # admin_done before the operations count as completed.
        before_verify = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert before_verify.status_code == 200, before_verify.text
        assert before_verify.json()["marker"]["verified"] is True
        assert before_verify.json()["status"] == "admin_required"

        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        assert execution.release(cluster.id, verified.json()["token"]) is True

        after = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert after.status_code == 200, after.text
        after_body = after.json()
        assert after_body["status"] == "ready"
        assert after_body["sufficient"] is True
        assert after_body["adminOperations"] == []
        assert "cache.hf-secret" in {entry["id"] for entry in after_body["userOperations"]}
        assert all(rule.get("operationId") not in admin_ids for rule in after_body["missing"])

        # A changed plan hash no longer matches the old verified marker, so the
        # administrator operations become required again.
        updated = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 2}),
            headers={"If-Match": stored["planHash"]},
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["planHash"] != stored["planHash"]
        again = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert again.status_code == 200, again.text
        again_body = again.json()
        assert again_body["marker"]["status"] == "stale"
        assert again_body["status"] == "admin_required"
        assert again_body["sufficient"] is False
        assert {entry["id"] for entry in again_body["adminOperations"]} == set(admin_ids)


def test_verify_reacquires_after_release_and_complete_and_rewrites_admin_done(monkeypatch):
    cluster = _cluster("handoff-reacquire-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        first = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        first_token = first.json()["token"]
        assert execution.release(cluster.id, first_token) is True

        second = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        second_token = second.json()["token"]
        assert second_token != first_token
        assert execution.operations(cluster.id) == {
            "gateway.namespace": "admin_done",
            "gateway.manifests": "admin_done",
        }

        assert execution.complete(cluster.id, second_token) is True
        third = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert third.status_code == 200, third.text
    third_token = third.json()["token"]
    assert third_token != second_token
    assert execution.operations(cluster.id) == {"gateway.namespace": "admin_done", "gateway.manifests": "admin_done"}


def test_verify_takes_over_a_stale_token_and_rewrites_admin_done(monkeypatch):
    cluster = _cluster("handoff-stale-token-cluster")
    old_now = datetime.now(UTC) - timedelta(seconds=1000)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        old_token = execution.acquire(cluster.id, now=old_now)
        assert execution.mark_operations(cluster.id, old_token, {"gateway.manifests": "admin_done"}) is True
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 200, response.text
    new_token = response.json()["token"]
    assert new_token != old_token
    assert execution.state(cluster.id)["token"] == new_token
    assert execution.operations(cluster.id) == {"gateway.namespace": "admin_done", "gateway.manifests": "admin_done"}


def test_verify_releases_token_when_mark_operations_raises(monkeypatch):
    cluster = _cluster("handoff-mark-exception-cluster")

    def fail_mark(*_args, **_kwargs):
        raise RuntimeError("ledger write failed")

    monkeypatch.setattr("llm_d_lens.cluster.execution.mark_operations", fail_mark)
    with TestClient(app, raise_server_exceptions=False) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 500, response.text
    assert execution.state(cluster.id)["token"] is None


def test_verify_keeps_the_token_and_ledger_when_audit_fails(monkeypatch):
    cluster = _cluster("handoff-audit-failure-cluster")

    class BrokenAudit:
        def audit(self, *_args, **_kwargs):
            raise RuntimeError("audit database unavailable")

    monkeypatch.setattr("llm_d_lens.auth.service.default_service", lambda: BrokenAudit())
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 200, response.text
    token = response.json()["token"]
    assert token
    assert execution.state(cluster.id)["token"] == token
    assert execution.operations(cluster.id) == {"gateway.namespace": "admin_done", "gateway.manifests": "admin_done"}


def test_verify_treats_an_unknown_marker_as_unconfirmed(monkeypatch):
    cluster = _cluster("handoff-unknown-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "unknown",
            "verified": False,
            "operations": [],
        }
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=marker))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_handoff_unconfirmed"


def test_admin_handoff_allows_the_owner_and_rejects_others(monkeypatch):
    owner = UserDao().create(UserRecord(username="handoff-owner"))
    cluster = registry.create_cluster(
        "owner-handoff-cluster",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=owner.id,
    )

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id=owner.id, username="handoff-owner"),
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=_verified_marker(stored)))
        status = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
    assert status.status_code == 200, status.text
    assert verified.status_code == 200, verified.text

    monkeypatch.setattr(
        cluster_router,
        "current_principal",
        lambda _request: Principal(user_id="not-the-owner", username="not-the-owner"),
    )
    with TestClient(app) as client:
        denied_status = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        denied_verify = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
    assert denied_status.status_code == 403, denied_status.text
    assert denied_verify.status_code == 403, denied_verify.text


def test_put_plan_defaults_handoff_namespace_from_existing_secret_or_kubeconfig_hint(monkeypatch):
    import base64

    claims = base64.urlsafe_b64encode(b'{"sub":"system:serviceaccount:lens-sa:lens-sa"}').decode("ascii").rstrip("=")
    sa_kubeconfig = "\n".join(
        [
            "apiVersion: v1",
            "kind: Config",
            "clusters:",
            "- name: target",
            "  cluster:",
            "    server: https://10.0.0.9:6443",
            "contexts:",
            "- name: edit-ctx",
            "  context:",
            "    cluster: target",
            "    user: edit-sa",
            'current-context: "edit-ctx"',
            "users:",
            "- name: edit-sa",
            "  user:",
            f"    token: eyJhbGciOiJSUzI1NiJ9.{claims}.sig",
        ]
    )
    sa_cluster = registry.create_cluster("sa-plan-cluster", "", sa_kubeconfig, draft=True)
    plain_cluster = _cluster("plain-plan-cluster")

    with TestClient(app) as client:
        # 1. Explicit existing secretNamespaceMode substitutes handoff.namespace when "default".
        from_secret = _store_plan(
            client,
            plain_cluster,
            hfTokenSecret={
                "tokenSource": "existing-secret:shared-hf-token",
                "secretNamespace": "team-existing",
                "secretNamespaceMode": "existing",
            },
        )
        assert from_secret["plan"]["handoff"]["namespace"] == "team-existing"

        _mock_operation_report(
            monkeypatch,
            _operation_report(
                from_secret,
                marker={"namespace": "team-existing", "name": "marker", "status": "missing", "verified": False},
            ),
        )
        remediation = client.post(f"/api/cluster/clusters/{plain_cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        assert remediation.json()["marker"]["namespace"] == "team-existing"

        # 2. SA kubeconfig hint substitutes handoff.namespace when secretNamespaceMode is "create".
        from_kubeconfig = _store_plan(
            client,
            sa_cluster,
            hfTokenSecret={
                "tokenSource": "create-secret",
                "secretNamespace": f"llm-d-bench-storage-{sa_cluster.id}",
                "secretNamespaceMode": "create",
            },
        )
        assert from_kubeconfig["plan"]["handoff"]["namespace"] == "lens-sa"

        # 3. Explicit non-"default" handoff.namespace is preserved verbatim.
        explicit = _store_plan(
            client,
            sa_cluster,
            hfTokenSecret={
                "tokenSource": "create-secret",
                "secretNamespace": "team-existing",
                "secretNamespaceMode": "existing",
            },
            handoff={"namespace": "custom-handoff"},
        )
        assert explicit["plan"]["handoff"]["namespace"] == "custom-handoff"


def test_verify_marks_only_admin_done_while_blocked_secret_keeps_complete_gated(monkeypatch):
    cluster = _cluster("verify-while-blocked-cluster")

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        marker = {
            "namespace": "lens-edit",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests"],
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="blocked",
                admin_ids=("gateway.namespace", "gateway.manifests"),
                blocked_ids=("cache.hf-secret",),
                marker=marker,
            ),
        )
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        token = verified.json()["token"]
        assert token
        assert execution.operations(cluster.id) == {
            "gateway.namespace": "admin_done",
            "gateway.manifests": "admin_done",
        }

        complete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={"X-Lens-Plan-Hash": stored["planHash"], "X-Lens-Execution-Token": token},
        )

    assert complete.status_code == 409, complete.text
    assert complete.json()["code"] == "execution_incomplete"
    assert "cache.hf-secret" in complete.json()["missing_operations"]


def test_unconfirmed_marker_messages_guide_namespace_remediation_by_marker_namespace(monkeypatch):
    kubeconfig_text = "\n".join(
        [
            "apiVersion: v1",
            "kind: Config",
            "clusters:",
            "- name: target",
            "  cluster:",
            "    server: https://10.0.0.9:6443",
            "contexts:",
            "- name: edit-ctx",
            "  context:",
            "    cluster: target",
            "    user: edit-sa",
            "    namespace: lens-edit",
            'current-context: "edit-ctx"',
            "users:",
            "- name: edit-sa",
            "  user: {}",
        ]
    )
    cluster = registry.create_cluster("unconfirmed-handoff-cluster", "", kubeconfig_text, draft=True)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        default_marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "unconfirmed",
            "verified": False,
            "operations": [],
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, blocked_ids=("cache.hf-secret",), marker=default_marker),
        )

        marker_name = default_marker["name"]
        status_resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status_resp.status_code == 200, status_resp.text
        status_warnings = status_resp.json()["warnings"]
        assert len(status_warnings) == 1
        assert "'default'" in status_warnings[0]
        assert f"ConfigMaps/{marker_name}" in status_warnings[0]
        assert "lens-marker-reader-" in status_warnings[0]
        assert "Run the latest script" in status_warnings[0]
        assert "readable namespace" not in status_warnings[0]

        verify_default = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verify_default.status_code == 409, verify_default.text
        assert verify_default.json()["code"] == "admin_handoff_unconfirmed"
        assert "'default'" in verify_default.json()["detail"]
        assert f"ConfigMaps/{marker_name}" in verify_default.json()["detail"]
        assert "readable namespace" not in verify_default.json()["detail"]

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        remediation_warnings = remediation.json()["warnings"]
        assert any("blocked" in warning for warning in remediation_warnings)
        assert any(
            "'default'" in warning and f"ConfigMaps/{marker_name}" in warning for warning in remediation_warnings
        )

        other_marker = {
            "namespace": "other-ns",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "unconfirmed",
            "verified": False,
            "operations": [],
        }
        _mock_operation_report(monkeypatch, _operation_report(stored, marker=other_marker))

        verify_other = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verify_other.status_code == 409, verify_other.text
        assert verify_other.json()["code"] == "admin_handoff_unconfirmed"
        other_detail = verify_other.json()["detail"]
        assert "'other-ns'" in other_detail
        assert f"ConfigMaps/{marker_name}" in other_detail
        assert "switch the handoff namespace" not in other_detail


def test_draft_hf_token_save_restore_permissions_and_zero_leakage(monkeypatch, tmp_path):
    cluster = _cluster("draft-hf-save")
    secret_value = "hf_test_secret_token_987654"  # noqa: S105 - test fixture

    # Before any write (and before app startup ensures master_key.json), read helpers short-circuit cleanly.
    assert registry.has_draft_hf_token(cluster, actor_user_id=None) is False
    assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
    assert not (tmp_path / "clusters" / "draft_hf_tokens").exists()
    assert not (tmp_path / "master_key.json").exists()

    with TestClient(app) as client:
        before = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert before.status_code == 200, before.text
        assert before.json()["draftHfTokenSaved"] is False
        assert not (tmp_path / "clusters" / "draft_hf_tokens").exists()

        saved = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            json={"token": f"  {secret_value}  "},
        )
        assert saved.status_code == 204, saved.text
        assert saved.headers.get("cache-control") == "no-store"

        after = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert after.status_code == 200, after.text
        assert after.json()["draftHfTokenSaved"] is True
        assert secret_value not in after.text

        stored_plan = _store_plan(client, cluster)
        assert secret_value not in json.dumps(stored_plan)
        plan_get = client.get(f"/api/cluster/clusters/{cluster.id}/plan")
        assert plan_get.status_code == 200, plan_get.text
        assert secret_value not in plan_get.text

        _mock_operation_report(
            monkeypatch,
            _operation_report(stored_plan, status="admin_required", admin_ids=("gateway.manifests",)),
        )
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        assert secret_value not in remediation.text

    token_dir = tmp_path / "clusters" / "draft_hf_tokens"
    token_file = token_dir / f"{cluster.id}.enc"
    assert token_dir.stat().st_mode & 0o777 == 0o700
    assert token_file.stat().st_mode & 0o777 == 0o600
    assert secret_value not in token_file.read_text(encoding="utf-8")


def test_draft_hf_token_storage_rotation_corruption_reset_and_symlinks(monkeypatch, tmp_path, caplog):
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing

    cluster = _cluster("draft-hf-hardening")
    secret_value = "hf_rotated_secret_value"  # noqa: S105 - test fixture
    token_dir = tmp_path / "clusters" / "draft_hf_tokens"
    token_file = token_dir / f"{cluster.id}.enc"

    try:
        # Write under old key, then rotate to new primary with old in fallback list.
        set_settings_for_testing(AuthSettings(auth_mode="disabled", secret_key="old-key-1"))  # noqa: S106 - test fixture
        registry.write_draft_hf_token(cluster, secret_value, actor_user_id=None)
        set_settings_for_testing(
            AuthSettings(
                auth_mode="disabled",
                secret_key="new-key-2",  # noqa: S106 - test fixture
                old_secret_keys=("old-key-1",),
            )
        )
        assert registry.has_draft_hf_token(cluster, actor_user_id=None) is True
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) == secret_value

        # Missing primary master key on read returns None/False without overwriting master_key.json or unlinking .enc.
        set_settings_for_testing(AuthSettings(auth_mode="disabled", secret_key=""))
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        assert registry.has_draft_hf_token(cluster, actor_user_id=None) is False
        assert not (tmp_path / "master_key.json").exists()
        assert token_file.exists()

        # Undecryptable ciphertext logs cluster.id only and unlinks .enc.
        set_settings_for_testing(
            AuthSettings(auth_mode="disabled", secret_key="unrelated-key")  # noqa: S106 - test fixture
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        assert not token_file.exists()
        assert any(cluster.id in rec.message for rec in caplog.records)
        assert all(secret_value not in rec.message for rec in caplog.records)

        # Malformed JSON / wrong version / DB-reset created_at mismatch unlink .enc cleanly.
        set_settings_for_testing(AuthSettings(auth_mode="disabled", secret_key="new-key-2"))  # noqa: S106 - test fixture
        registry.write_draft_hf_token(cluster, secret_value, actor_user_id=None)
        reset_cluster = registry.Cluster(
            id=cluster.id,
            name=cluster.name,
            description="",
            created_at="2099-01-01T00:00:00Z",
            draft=True,
        )
        assert registry.read_draft_hf_token(reset_cluster, actor_user_id=None) is None
        assert not token_file.exists()

        # Corrupt / oversized file is unlinked cleanly.
        token_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        token_file.write_text("not-valid-fernet", encoding="utf-8")
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        assert not token_file.exists()

        token_file.write_text("x" * 65_537, encoding="utf-8")
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        assert not token_file.exists()

        # Unreadable (0o000) draft_hf_tokens directory returns None/False and does not crash delete.
        registry.write_draft_hf_token(cluster, secret_value, actor_user_id=None)
        token_dir.chmod(0o000)
        try:
            assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
            assert registry.has_draft_hf_token(cluster, actor_user_id=None) is False
            registry.delete_draft_hf_token(cluster.id)
        finally:
            token_dir.chmod(0o700)
        token_file.unlink(missing_ok=True)

        # Symlinked .enc and symlinked directory are rejected.
        outside = tmp_path / "outside.enc"
        outside.write_text("dummy", encoding="utf-8")
        token_file.symlink_to(outside)
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        with pytest.raises(OSError):
            registry.write_draft_hf_token(cluster, secret_value, actor_user_id=None)
        token_file.unlink()
        token_dir.rmdir()
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        token_dir.symlink_to(outside_dir)
        assert registry.read_draft_hf_token(cluster, actor_user_id=None) is None
        with pytest.raises(OSError):
            registry.write_draft_hf_token(cluster, secret_value, actor_user_id=None)
    finally:
        reset_settings_override()


def test_draft_hf_token_cross_user_isolation(monkeypatch, tmp_path):
    from llm_d_lens.auth.contracts import global_binding

    user_a = UserDao().create(UserRecord(username="draft-owner-a"))
    user_b = UserDao().create(UserRecord(username="draft-admin-b"))
    cluster = registry.create_cluster(
        "draft-hf-isolation",
        "",
        "kubeconfig: {}",
        draft=True,
        owner_user_id=user_a.id,
    )
    principal_a = Principal(user_id=user_a.id, username="draft-owner-a")
    principal_b = Principal(
        user_id=user_b.id,
        username="draft-admin-b",
        bindings=(global_binding("admin"),),
    )

    with TestClient(app) as client:
        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_a)
        put_resp = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            json={"token": "hf_user_a_only"},
        )
        assert put_resp.status_code == 204, put_resp.text

        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_b)
        get_b = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert get_b.status_code == 200, get_b.text
        assert get_b.json()["draftHfTokenSaved"] is False

        # User B's read must NOT unlink User A's draft token.
        assert (tmp_path / "clusters" / "draft_hf_tokens" / f"{cluster.id}.enc").exists()
        monkeypatch.setattr(cluster_router, "current_principal", lambda _req: principal_a)
        get_a = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert get_a.status_code == 200, get_a.text
        assert get_a.json()["draftHfTokenSaved"] is True


def test_draft_hf_token_validation_and_guards(monkeypatch):
    cluster = _cluster("draft-hf-guards")

    with TestClient(app) as client:
        for bad_token in ("   ", "hf_a\nb", "hf_a\rb", "hf_a\x00b"):
            bad = client.put(
                f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
                json={"token": bad_token},
            )
            assert bad.status_code == 422, bad.text
            assert bad.json()["code"] == "invalid_secret_token"

        empty = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            json={"token": ""},
        )
        assert empty.status_code == 422, empty.text

        # Active execution run blocks unauthenticated write, but matching X-Lens-Execution-Token succeeds.
        _store_plan(client, cluster)
        token = execution.acquire(cluster.id)
        assert token
        blocked = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            json={"token": "hf_blocked"},
        )
        assert blocked.status_code == 409, blocked.text
        assert blocked.json()["code"] == "execution_in_progress"

        wrong_tok = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            headers={"X-Lens-Execution-Token": "wrong-token"},
            json={"token": "hf_blocked"},
        )
        assert wrong_tok.status_code == 409, wrong_tok.text
        assert wrong_tok.json()["code"] == "execution_in_progress"

        matching_tok = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            headers={"X-Lens-Execution-Token": token},
            json={"token": "hf_with_exec_token"},
        )
        assert matching_tok.status_code == 204, matching_tok.text
        execution.release(cluster.id, token)

        # Finalized (non-draft) cluster rejects write and reports draftHfTokenSaved=False.
        registry.update_cluster(cluster.id, draft=False)
        not_draft = client.put(
            f"/api/cluster/clusters/{cluster.id}/draft-hf-token",
            json={"token": "hf_finalized"},
        )
        assert not_draft.status_code == 409, not_draft.text
        assert not_draft.json()["code"] == "cluster_not_draft"
        detail = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["draftHfTokenSaved"] is False


def test_draft_hf_token_cleanup_paths(tmp_path):
    token_dir = tmp_path / "clusters" / "draft_hf_tokens"

    # 1. PUT /plan switching to existing-secret: deletes the draft token.
    c1 = _cluster("draft-cleanup-plan")
    with TestClient(app) as client:
        assert client.put(f"/api/cluster/clusters/{c1.id}/draft-hf-token", json={"token": "hf_one"}).status_code == 204
        assert (token_dir / f"{c1.id}.enc").exists()
        _store_plan(
            client,
            c1,
            hfTokenSecret={
                "tokenSource": "existing-secret:team-hf",
                "secretNamespace": "lens-gateway",
                "secretNamespaceMode": "existing",
            },
        )
        assert not (token_dir / f"{c1.id}.enc").exists()

    # 2. update_cluster(..., draft=False) deletes the draft token.
    c2 = _cluster("draft-cleanup-finalize")
    registry.write_draft_hf_token(c2, "hf_two", actor_user_id=None)
    assert (token_dir / f"{c2.id}.enc").exists()
    registry.update_cluster(c2.id, draft=False)
    assert not (token_dir / f"{c2.id}.enc").exists()

    # 3. delete_cluster deletes the draft token.
    c3 = _cluster("draft-cleanup-delete")
    registry.write_draft_hf_token(c3, "hf_three", actor_user_id=None)
    assert (token_dir / f"{c3.id}.enc").exists()
    assert registry.delete_cluster(c3.id) is True
    assert not (token_dir / f"{c3.id}.enc").exists()


def _kubeconfig_with_namespace(namespace: str) -> str:
    return "\n".join(
        [
            "apiVersion: v1",
            "kind: Config",
            "clusters:",
            "- name: target",
            "  cluster:",
            "    server: https://10.0.0.9:6443",
            "contexts:",
            "- name: edit-ctx",
            "  context:",
            "    cluster: target",
            "    user: edit-sa",
            f"    namespace: {namespace}",
            'current-context: "edit-ctx"',
            "users:",
            "- name: edit-sa",
            "  user: {}",
        ]
    )


class _NamespaceScopedRunner:
    """Answer SSAR + configmap marker checks for a single writable user namespace."""

    def __init__(
        self,
        *,
        writable_ns: str,
        deny_admin: bool = True,
        deny_verbs: set[str] | None = None,
        writable_resources: tuple[str, ...] = ("secrets",),
    ) -> None:
        self.writable_ns = writable_ns
        self.deny_admin = deny_admin
        self.deny_verbs = deny_verbs or set()
        self.writable_resources = set(writable_resources)
        self.marker: dict = {}

    async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
        if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker}), "")
        body = json.loads(input)
        answered = []
        for item in body["items"]:
            spec = item["spec"]
            attrs = spec.get("resourceAttributes") or {}
            ns = attrs.get("namespace") or ""
            resource = attrs.get("resource") or ""
            verb = attrs.get("verb") or ""
            allowed = ns == self.writable_ns and (
                (resource in self.writable_resources and verb not in self.deny_verbs) or not self.deny_admin
            )
            answered.append(
                {
                    "apiVersion": "authorization.k8s.io/v1",
                    "kind": "SelfSubjectAccessReview",
                    "spec": spec,
                    "status": {"allowed": allowed},
                }
            )
        return CommandResult(tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), "")


def test_get_cluster_legacy_monitoring_only_exposes_monitoring_fields_and_null_plan():
    cluster = registry.create_cluster("legacy-mon-api", "", "kubeconfig: {}", draft=False)
    registry.update_cluster_monitoring(
        cluster.id,
        {
            "mode": "existing",
            "namespace": "obs",
            "prometheusUrl": "http://10.0.0.9:9090",
            "grafanaUrl": "https://grafana.example.com",
            "prometheusNodePort": 30090,
            "grafanaNodePort": 30300,
        },
    )

    with TestClient(app) as client:
        response = client.get(f"/api/cluster/clusters/{cluster.id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["plan"] is None
    assert body["planHash"] is None
    assert body["cluster"]["monitoringMode"] == "existing"
    assert body["cluster"]["monitoringNamespace"] == "obs"
    assert body["cluster"]["prometheusUrl"] == "http://10.0.0.9:9090"
    assert body["cluster"]["grafanaUrl"] == "https://grafana.example.com"
    assert body["cluster"]["prometheusNodePort"] == 30090
    assert body["cluster"]["grafanaNodePort"] == 30300


def test_put_plan_preserves_existing_monitoring_when_omitted_and_invalidates_caches(monkeypatch):
    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = _cluster("put-plan-mon-preserve")
    registry.update_cluster_monitoring(
        cluster.id,
        {
            "mode": "existing",
            "namespace": "custom-obs",
            "prometheusUrl": "http://10.0.0.12:9090",
            "installAcceleratorExporters": False,
        },
    )
    invalidated_monitoring: list[str] = []
    invalidated_prom: list[str] = []
    monkeypatch.setattr(service, "invalidate_monitoring_cache", invalidated_monitoring.append, raising=False)
    monkeypatch.setattr(prom_mod, "invalidate_prometheus_endpoint_cache", invalidated_prom.append, raising=False)

    with TestClient(app) as client:
        saved = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=_plan_data())
        assert saved.status_code == 200, saved.text
        mon = saved.json()["plan"]["monitoring"]
        assert mon["mode"] == "existing"
        assert mon["namespace"] == "custom-obs"
        assert mon["prometheusUrl"] == "http://10.0.0.12:9090"
        assert mon["installAcceleratorExporters"] is False

        # Explicit monitoring in PUT /plan overrides stored monitoring.
        replaced = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(monitoring={"mode": "managed", "namespace": "llm-d-monitoring"}),
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["plan"]["monitoring"]["mode"] == "managed"
        assert replaced.json()["plan"]["monitoring"]["namespace"] == "llm-d-monitoring"
        assert replaced.json()["plan"]["monitoring"]["prometheusUrl"] is None

    assert invalidated_monitoring == [cluster.id, cluster.id]
    assert invalidated_prom == [cluster.id, cluster.id]


def test_put_plan_defaults_monitoring_namespace_for_new_cluster_and_preserves_legacy_omitted_namespace():
    fresh_cluster = _cluster("put-plan-mon-fresh")
    legacy_cluster = _cluster("put-plan-mon-legacy")
    # Simulate a legacy monitoring-only record stored without an explicit namespace key.
    from llm_d_lens.db.dao.cluster import ClusterDao

    ClusterDao().update_monitoring_plan(legacy_cluster.id, {"mode": "managed"})

    with TestClient(app) as client:
        fresh_saved = client.put(f"/api/cluster/clusters/{fresh_cluster.id}/plan", json=_plan_data())
        assert fresh_saved.status_code == 200, fresh_saved.text
        assert fresh_saved.json()["plan"]["monitoring"]["namespace"] == f"lens-system-{fresh_cluster.id}"

        omitted_ns_saved = client.put(
            f"/api/cluster/clusters/{fresh_cluster.id}/plan",
            json=_plan_data(monitoring={"mode": "managed"}),
        )
        assert omitted_ns_saved.status_code == 200, omitted_ns_saved.text
        assert omitted_ns_saved.json()["plan"]["monitoring"]["namespace"] == f"lens-system-{fresh_cluster.id}"

        legacy_saved = client.put(f"/api/cluster/clusters/{legacy_cluster.id}/plan", json=_plan_data())
        assert legacy_saved.status_code == 200, legacy_saved.text
        assert (
            legacy_saved.json()["plan"]["monitoring"]["namespace"]
            == registry.get_cluster(legacy_cluster.id).lens_namespace
        )


def test_patch_cluster_checks_draft_execution_lock_and_forwards_monitoring_updates(monkeypatch):
    draft_cluster = _cluster("patch-mon-draft")
    token = execution.acquire(draft_cluster.id)
    try:
        with TestClient(app) as client:
            blocked = client.patch(
                f"/api/cluster/clusters/{draft_cluster.id}",
                json={"prometheusUrl": "http://10.0.0.5:9090"},
            )
        assert blocked.status_code == 409, blocked.text
        assert blocked.json()["code"] == "execution_in_progress"
    finally:
        execution.release(draft_cluster.id, token)

    captured_calls: list[dict] = []

    def _fake_update_cluster_settings(cluster_id, **kwargs):
        captured_calls.append({"cluster_id": cluster_id, **kwargs})
        return registry.require_cluster(cluster_id)

    monkeypatch.setattr(service, "update_cluster_settings", _fake_update_cluster_settings)
    with TestClient(app) as client:
        resp = client.patch(
            f"/api/cluster/clusters/{draft_cluster.id}",
            json={"prometheusUrl": "", "monitoringMode": "existing", "monitoringHost": "10.0.0.8"},
        )
    assert resp.status_code == 200, resp.text
    assert len(captured_calls) == 1
    assert captured_calls[0]["invalidate_execution_on_monitoring_change"] is True
    assert captured_calls[0]["monitoring_updates"] == {
        "mode": "existing",
        "prometheus_url": "",
        "host": "10.0.0.8",
    }

    active_cluster = registry.create_cluster("patch-mon-active", "", "kubeconfig: {}", draft=False)
    with TestClient(app) as client:
        active_resp = client.patch(
            f"/api/cluster/clusters/{active_cluster.id}",
            json={"name": "renamed-only"},
        )
    assert active_resp.status_code == 200, active_resp.text
    assert captured_calls[-1]["monitoring_updates"] is None
    assert captured_calls[-1]["invalidate_execution_on_monitoring_change"] is False


def test_delete_cluster_invalidates_monitoring_caches(monkeypatch):
    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = _cluster("delete-mon-cache")
    invalidated_monitoring: list[str] = []
    invalidated_prom: list[str] = []
    monkeypatch.setattr(service, "invalidate_monitoring_cache", invalidated_monitoring.append, raising=False)
    monkeypatch.setattr(prom_mod, "invalidate_prometheus_endpoint_cache", invalidated_prom.append, raising=False)

    async def _fake_delete(*_args, **_kwargs):
        return None

    monkeypatch.setattr(service, "delete_cluster", _fake_delete)
    with TestClient(app) as client:
        resp = client.delete(f"/api/cluster/clusters/{cluster.id}")
    assert resp.status_code == 204, resp.text
    assert invalidated_monitoring == [cluster.id]
    assert invalidated_prom == [cluster.id]


def test_admin_handoff_status_previews_marker_monitoring_without_mutating_db(monkeypatch):
    cluster = registry.create_cluster(
        "handoff-mon-preview",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )
    persisted_calls: list[dict] = []
    monkeypatch.setattr(
        registry,
        "persist_discovered_monitoring_endpoints",
        lambda *_a, **kw: persisted_calls.append(kw),
        raising=False,
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster, monitoring={"mode": "managed", "namespace": "obs-mon"})
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests", "monitoring.stack"],
            "monitoring": {
                "prometheusNodePort": 30900,
                "grafanaNodePort": 30300,
                "monitoringHost": "10.0.0.55",
            },
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                admin_ids=("gateway.namespace", "gateway.manifests", "monitoring.stack"),
                marker=marker,
            ),
        )
        resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert persisted_calls == []
    assert body["monitoring"] == {
        "prometheusUrl": "http://10.0.0.55:30900",
        "grafanaUrl": "http://10.0.0.55:30300",
        "prometheusNodePort": 30900,
        "grafanaNodePort": 30300,
        "host": "10.0.0.55",
        "checked": False,
        "healthy": None,
    }


def test_admin_handoff_verify_persists_discovered_endpoints_and_soft_warns(monkeypatch):
    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = registry.create_cluster(
        "handoff-mon-verify",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )

    with TestClient(app) as client:
        stored = _store_plan(client, cluster, monitoring={"mode": "managed", "namespace": "obs-mon"})
        original_hash = stored["planHash"]
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{original_hash[:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests", "monitoring.stack"],
            "monitoring": {
                "prometheusNodePort": 30905,
                "grafanaNodePort": 30305,
                "monitoringHost": "10.0.0.66",
            },
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                admin_ids=("gateway.namespace", "gateway.manifests", "monitoring.stack"),
                marker=marker,
            ),
        )

        # Unreachable Prometheus -> 200 with token + persisted endpoints + healthy=False + warning
        async def _unhealthy(*_a, **_kw):
            return False

        monkeypatch.setattr(prom_mod, "check_prometheus_health", _unhealthy)
        first = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert first.status_code == 200, first.text
        first_body = first.json()
        assert first_body["token"]
        assert first_body["monitoring"] == {
            "prometheusUrl": "http://10.0.0.66:30905",
            "grafanaUrl": "http://10.0.0.66:30305",
            "prometheusNodePort": 30905,
            "grafanaNodePort": 30305,
            "host": "10.0.0.66",
            "checked": True,
            "healthy": False,
        }
        assert len(first_body["warnings"]) == 1
        assert "http://10.0.0.66:30905" in first_body["warnings"][0]
        assert guard.load_plan(cluster.id).plan_hash == original_hash

        # Re-check after connectivity recovers -> healthy=True, warnings=[]
        async def _healthy(*_a, **_kw):
            return True

        monkeypatch.setattr(prom_mod, "check_prometheus_health", _healthy)
        second = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert second.status_code == 200, second.text
        second_body = second.json()
        assert second_body["token"] == first_body["token"]
        assert second_body["monitoring"]["healthy"] is True
        assert second_body["warnings"] == []


def test_put_cluster_plan_strips_forged_auto_discovered_and_preserves_verified_round_trip():
    cluster = registry.create_cluster(
        "plan-auto-disc-prov",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )
    with TestClient(app) as client:
        base_saved = _store_plan(client, cluster, monitoring={"mode": "managed", "namespace": "obs-mon"})
        base_hash = base_saved["planHash"]

        # Client-forged autoDiscovered is stripped and new fields change planHash.
        forged = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                monitoring={
                    "mode": "managed",
                    "namespace": "obs-mon",
                    "prometheusNodePort": 30999,
                    "prometheusUrl": "http://10.0.0.77:30999",
                    "host": "10.0.0.77",
                    "autoDiscovered": ["prometheusNodePort", "prometheusUrl", "host"],
                }
            ),
        )
        assert forged.status_code == 200, forged.text
        forged_body = forged.json()
        assert forged_body["plan"]["monitoring"]["autoDiscovered"] == []
        assert forged_body["planHash"] != base_hash

        # Server-persisted autoDiscovered survives an identical GET -> PUT round-trip,
        # while changing a value strips that key and updates planHash.
        reset = _store_plan(
            client,
            cluster,
            handoff={"namespace": "lens-edit"},
            monitoring={"mode": "managed", "namespace": "obs-mon"},
        )
        state = guard.load_plan(cluster.id)
        assert state is not None
        registry.persist_discovered_monitoring_endpoints(
            registry.require_cluster(cluster.id),
            state.plan,
            prometheus_node_port=30911,
            grafana_node_port=30311,
            host="10.0.0.88",
        )
        fetched = client.get(f"/api/cluster/clusters/{cluster.id}/plan")
        assert fetched.status_code == 200, fetched.text
        fetched_plan = fetched.json()["plan"]
        assert set(fetched_plan["monitoring"]["autoDiscovered"]) == {
            "prometheusNodePort",
            "grafanaNodePort",
            "prometheusUrl",
            "grafanaUrl",
            "host",
        }
        round_trip = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=fetched_plan)
        assert round_trip.status_code == 200, round_trip.text
        assert round_trip.json()["planHash"] == reset["planHash"]
        assert set(round_trip.json()["plan"]["monitoring"]["autoDiscovered"]) == set(
            fetched_plan["monitoring"]["autoDiscovered"]
        )

        # Modifying a field while keeping autoDiscovered strips that modified key.
        tampered_mon = dict(fetched_plan["monitoring"])
        tampered_mon["prometheusNodePort"] = 30912
        tampered = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json={**fetched_plan, "monitoring": tampered_mon},
        )
        assert tampered.status_code == 200, tampered.text
        assert "prometheusNodePort" not in tampered.json()["plan"]["monitoring"]["autoDiscovered"]
        assert tampered.json()["planHash"] != reset["planHash"]


def test_admin_handoff_status_preview_filters_colliding_ports(monkeypatch):
    cluster = registry.create_cluster(
        "handoff-mon-collision",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "gke", "name": "lens-gateway", "port": 30900},
            monitoring={"mode": "managed", "namespace": "obs-mon"},
        )
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "complete",
            "verified": True,
            "operations": ["gateway.namespace", "gateway.manifests", "monitoring.stack"],
            "monitoring": {
                "prometheusNodePort": 30900,
                "grafanaNodePort": 30300,
                "monitoringHost": "10.0.0.55",
            },
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                admin_ids=("gateway.namespace", "gateway.manifests", "monitoring.stack"),
                marker=marker,
            ),
        )
        resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")

    assert resp.status_code == 200, resp.text
    mon = resp.json()["monitoring"]
    assert mon["prometheusNodePort"] is None
    assert mon["prometheusUrl"] is None
    assert mon["grafanaNodePort"] == 30300
    assert mon["grafanaUrl"] == "http://10.0.0.55:30300"


def test_live_prometheus_satisfaction_e2e_managed_mode_permission_check_status_and_verify(monkeypatch):
    import httpx

    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = registry.create_cluster(
        "handoff-live-prom-managed",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )
    persisted_calls: list[dict] = []
    real_persist = registry.persist_discovered_monitoring_endpoints

    def spy_persist(*args, **kwargs):
        persisted_calls.append(kwargs)
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(registry, "persist_discovered_monitoring_endpoints", spy_persist)

    def prom_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/-/ready":
            return httpx.Response(200, text="Prometheus Server is Ready.\n")
        q = request.url.params.get("query", "")
        if q == "count(hw_gpu_utilization_ratio)":
            return httpx.Response(200, json={"status": "success", "data": {"result": [{"value": [0, "4"]}]}})
        return httpx.Response(200, json={"status": "success", "data": {"result": []}})

    monkeypatch.setattr(
        prom_mod,
        "create_prometheus_client",
        lambda endpoint, *, timeout=5.0: httpx.AsyncClient(
            base_url=str(endpoint),
            timeout=timeout,
            transport=httpx.MockTransport(prom_handler),
        ),
    )

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            accelerators=[{"vendor": "intel", "mode": "plugin"}],
            monitoring={"mode": "managed", "namespace": "obs-mon"},
        )
        partial_marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "partial",
            "verified": False,
            "operations": ["monitoring.stack"],
            "monitoring": {
                "prometheusNodePort": 30905,
                "grafanaNodePort": 30305,
                "monitoringHost": "10.0.0.66",
            },
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="admin_required",
                admin_ids=("monitoring.stack", "monitoring.accelerator.intel_gpu"),
                marker=partial_marker,
            ),
        )
        # A verified marker only satisfies the handoff together with the run
        # ledger; seed the admin completions a previous verify would record.
        token = execution.acquire(cluster.id)
        assert execution.mark_operations(
            cluster.id,
            token,
            {
                "monitoring.stack": "admin_done",
                "monitoring.accelerator.intel_gpu": "admin_done",
            },
        )
        assert execution.release(cluster.id, token) is True

        # 1. POST /permission-check reconciles live Prometheus first, so the
        #    report and the marker agree on the satisfied admin operations.
        perm_resp = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert perm_resp.status_code == 200, perm_resp.text
        perm_body = perm_resp.json()
        assert perm_body["status"] == "ready"
        assert perm_body["sufficient"] is True
        assert perm_body["adminOperations"] == []
        assert perm_body["marker"]["status"] == "complete"
        assert perm_body["marker"]["verified"] is True
        assert set(perm_body["marker"]["operations"]) == {
            "monitoring.stack",
            "monitoring.accelerator.intel_gpu",
        }
        assert persisted_calls == []

        # 2. GET /admin-handoff/status reports complete without DB mutation or audit event
        status_resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status_resp.status_code == 200, status_resp.text
        status_body = status_resp.json()
        assert status_body["status"] == "complete"
        assert status_body["remainingOperations"] == []
        assert status_body["marker"]["verified"] is True
        assert status_body["warnings"] == []
        assert status_body["token"] is None
        assert persisted_calls == []
        assert execution.state(cluster.id)["token"] is None
        assert AuditLogDao().list(event_type="cluster_admin_handoff_verified", cluster_id=cluster.id) == []

        # 3. POST /admin-handoff/verify persists endpoints, checks health, marks admin_done, issues token
        verify_resp = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verify_resp.status_code == 200, verify_resp.text
        verify_body = verify_resp.json()
        assert verify_body["token"]
        assert verify_body["status"] == "complete"
        assert verify_body["remainingOperations"] == []
        assert verify_body["warnings"] == []
        assert verify_body["monitoring"] == {
            "prometheusUrl": "http://10.0.0.66:30905",
            "grafanaUrl": "http://10.0.0.66:30305",
            "prometheusNodePort": 30905,
            "grafanaNodePort": 30305,
            "host": "10.0.0.66",
            "checked": True,
            "healthy": True,
        }
        assert len(persisted_calls) == 1
        assert persisted_calls[0]["prometheus_node_port"] == 30905
        assert persisted_calls[0]["host"] == "10.0.0.66"
        assert execution.operations(cluster.id) == {
            "monitoring.stack": "admin_done",
            "monitoring.accelerator.intel_gpu": "admin_done",
        }


@pytest.mark.parametrize(
    ("marker_status", "expected_code"),
    [
        ("missing", "admin_handoff_incomplete"),
        ("stale", "admin_handoff_stale"),
    ],
)
def test_live_prometheus_satisfaction_ignores_missing_and_stale_markers(
    monkeypatch,
    marker_status: str,
    expected_code: str,
):
    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = registry.create_cluster(
        f"handoff-ignore-{marker_status}",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )

    def fail_client(*_args, **_kwargs):
        raise AssertionError("create_prometheus_client should not be called for missing/stale markers")

    monkeypatch.setattr(prom_mod, "create_prometheus_client", fail_client)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            accelerators=[{"vendor": "intel", "mode": "plugin"}],
            monitoring={"mode": "managed", "namespace": "obs-mon", "prometheusUrl": "http://10.0.0.99:9090"},
        )
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": marker_status,
            "verified": False,
            "operations": [],
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                admin_ids=("monitoring.stack", "monitoring.accelerator.intel_gpu"),
                marker=marker,
            ),
        )
        status_resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status_resp.status_code == 200, status_resp.text
        assert status_resp.json()["status"] == marker_status

        verify_resp = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verify_resp.status_code == 409, verify_resp.text
        assert verify_resp.json()["code"] == expected_code


def test_live_prometheus_satisfaction_unreachable_or_empty_series_stays_partial(monkeypatch):
    import httpx

    from llm_d_lens.monitoring import prometheus as prom_mod

    cluster = registry.create_cluster(
        "handoff-unreachable-prom",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=True,
    )

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        prom_mod,
        "create_prometheus_client",
        lambda endpoint, *, timeout=5.0: httpx.AsyncClient(
            base_url=str(endpoint),
            timeout=timeout,
            transport=httpx.MockTransport(failing_handler),
        ),
    )

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            accelerators=[{"vendor": "intel", "mode": "plugin"}],
            monitoring={"mode": "managed", "namespace": "obs-mon"},
        )
        marker = {
            "namespace": "default",
            "name": f"lens-admin-handoff-{stored['planHash'][:16]}",
            "status": "partial",
            "verified": False,
            "operations": ["monitoring.stack"],
            "monitoring": {
                "prometheusNodePort": 30905,
                "monitoringHost": "10.0.0.66",
            },
        }
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                admin_ids=("monitoring.stack", "monitoring.accelerator.intel_gpu"),
                marker=marker,
            ),
        )
        perm_resp = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert perm_resp.status_code == 200, perm_resp.text
        assert perm_resp.json()["marker"]["status"] == "partial"
        assert perm_resp.json()["marker"]["verified"] is False

        status_resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status_resp.status_code == 200, status_resp.text
        assert status_resp.json()["status"] == "partial"
        assert status_resp.json()["remainingOperations"] == ["monitoring.accelerator.intel_gpu"]

        verify_resp = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verify_resp.status_code == 409, verify_resp.text
        assert verify_resp.json()["code"] == "admin_handoff_incomplete"


def test_resolve_handoff_prometheus_url_survives_synthetic_cluster_errors(monkeypatch):
    from llm_d_lens.cluster.plan import ProvisioningPlan

    synthetic = registry.Cluster(
        id="synthetic-unmaterialized",
        name="synthetic",
        description="",
        created_at="2026-01-01T00:00:00Z",
    )
    plan = ProvisioningPlan.model_validate(_plan_data())

    def raise_err(_cluster_id: str):
        raise RuntimeError("unmaterialized cluster")

    monkeypatch.setattr(registry, "read_kubeconfig", raise_err)
    monkeypatch.setattr(registry, "get_cluster_monitoring_settings", raise_err)

    assert cluster_router._resolve_handoff_prometheus_url(synthetic, plan, {}) is None

    plan_with_nodeport = ProvisioningPlan.model_validate(
        _plan_data(monitoring={"mode": "managed", "prometheusNodePort": 30090, "host": "10.0.0.42"})
    )
    assert cluster_router._resolve_handoff_prometheus_url(synthetic, plan_with_nodeport, {}) == "http://10.0.0.42:30090"


def test_list_clusters_exposes_kubeconfig_namespace():
    c_ns = registry.create_cluster(
        "list-with-ns",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=False,
    )
    c_no_ns = registry.create_cluster(
        "list-without-ns",
        "",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://10.0.0.10:6443\n",
        draft=False,
    )

    with TestClient(app) as client:
        response = client.get("/api/cluster/clusters")

    assert response.status_code == 200, response.text
    by_id = {item["id"]: item for item in response.json()["items"]}
    assert by_id[c_ns.id]["kubeconfigNamespace"] == "lens-edit"
    assert by_id[c_no_ns.id]["kubeconfigNamespace"] is None


def test_list_clusters_reports_unloadable_kubeconfig_cluster_as_not_ready(monkeypatch):
    from kubernetes.aio.config.config_exception import ConfigException

    monkeypatch.setattr(service, "cluster_is_ready", _real_cluster_is_ready)
    malformed = registry.create_cluster(
        "list-malformed",
        "",
        "apiVersion: v1\nkind: Config\nclusters: []\ncontexts: []\nusers: []\n",
        draft=False,
    )
    healthy = registry.create_cluster(
        "list-healthy",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=False,
    )

    async def fake_kubectl(args, *, cluster_id=None, **_kwargs):
        if cluster_id == malformed.id:
            raise ConfigException("Kubernetes configuration or authentication failed")
        return CommandResult(tuple(args), 0, "ok\n", "")

    monkeypatch.setattr(service, "run_kubectl", fake_kubectl)

    with TestClient(app) as client:
        response = client.get("/api/cluster/clusters")

    assert response.status_code == 200, response.text
    by_id = {item["id"]: item for item in response.json()["items"]}
    assert by_id[malformed.id]["ready"] is False
    assert by_id[healthy.id]["ready"] is True


def test_put_plan_defaults_storage_to_lens_storage_cluster_id_without_auto_aligning(monkeypatch):
    cluster = registry.create_cluster(
        "put-storage-no-auto-align",
        "",
        _kubeconfig_with_namespace("team-inference"),
        draft=True,
    )
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr(
        "llm_d_lens.cluster.evaluator._default_runner",
        lambda _cid: _NamespaceScopedRunner(
            writable_ns="team-inference",
            writable_resources=("secrets", "persistentvolumeclaims"),
        ),
    )
    expected_storage_ns = f"lens-system-{cluster.id}"

    with TestClient(app) as client:
        # 1. Default local-disk storage stays in lens-storage-<cluster.id> (create), while handoff uses kubeconfig hint.
        stored = _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:team-hf",
                "secretNamespace": "team-inference",
                "secretNamespaceMode": "existing",
            },
            handoff={"namespace": "default"},
        )
        assert stored["plan"]["storage"]["namespace"] == expected_storage_ns
        assert stored["plan"]["storage"]["namespaceMode"] == "create"
        assert stored["plan"]["handoff"]["namespace"] == "team-inference"

        # 2. Custom explicit storage.namespace is preserved.
        custom = _store_plan(
            client,
            cluster,
            storage={
                "kind": "nfs",
                "namespace": "team-cache",
                "namespaceMode": "create",
                "nfsServer": "nfs.example.test",
                "nfsPath": "/exports/models",
                "capacity": "50Gi",
            },
        )
        assert custom["plan"]["storage"]["namespace"] == registry.get_cluster(cluster.id).lens_namespace
        assert custom["plan"]["storage"]["namespaceMode"] == "create"

        # 3. A plan without explicit namespaces still uses the lens namespace.
        offline = _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
            },
            hfTokenSecret={"tokenSource": "create-secret", "secretNamespace": ""},
        )
        assert offline["plan"]["storage"]["namespace"] == expected_storage_ns
        assert offline["plan"]["storage"]["namespaceMode"] == "create"
        assert offline["plan"]["hfTokenSecret"]["secretNamespace"] == registry.get_cluster(cluster.id).lens_namespace

    # 4. Existing storage-{cluster_id} record in lens-storage-{cluster_id} is matched and reused cleanly.
    reuse_cluster = registry.create_cluster(
        "put-storage-existing-default",
        "",
        _kubeconfig_with_namespace("team-inference"),
        draft=True,
    )
    existing_default = default_store().create(
        _storage_record(
            reuse_cluster,
            id=f"storage-{reuse_cluster.id}",
            localDisk=LocalDiskSpec(hostPath="/data/models", namespace=f"lens-system-{reuse_cluster.id}"),
        )
    )
    with TestClient(app) as client:
        reused_default = _store_plan(
            client,
            reuse_cluster,
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
            },
            modelCache={"enabled": False, "storageVolumeRef": "team-models"},
        )
    assert reused_default["plan"]["storage"]["volumeId"] == existing_default.id
    assert reused_default["plan"]["storage"]["namespace"] == f"lens-system-{reuse_cluster.id}"


def test_post_and_put_plan_keep_the_user_chosen_lens_namespace(monkeypatch):
    monkeypatch.setattr(service, "validate_kubeconfig_egress", lambda *_a, **_kw: None)

    with TestClient(app) as client:
        created = client.post(
            "/api/cluster/clusters",
            files={"file": ("kubeconfig.yaml", b"apiVersion: v1\nclusters: []\n", "text/yaml")},
            data={"name": "custom-lens-namespace", "lensNamespace": "my-lens", "draft": "true"},
        )
        assert created.status_code == 201, created.text
        cluster_id = created.json()["cluster"]["id"]
        assert created.json()["cluster"]["lensNamespace"] == "my-lens"
        assert registry.require_cluster(cluster_id).lens_namespace == "my-lens"

        # Legacy per-component namespaces (and the plan-level value) all resolve
        # to the namespace chosen in Step 1.
        saved = client.put(
            f"/api/cluster/clusters/{cluster_id}/plan",
            json=_plan_data(
                lensNamespace="my-lens",
                gateway={"provider": "gke", "name": "lens-gateway"},
                storage={
                    "kind": "local-disk",
                    "namespace": "old-storage",
                    "namespaceMode": "existing",
                    "hostPath": "/data/models",
                    "capacity": "50Gi",
                    "purposes": ["model-cache"],
                },
                hfTokenSecret={
                    "tokenSource": "create-secret",
                    "secretName": "lens-hf-token",
                    "secretNamespace": "old-secret",
                    "secretNamespaceMode": "existing",
                },
                monitoring={"enabled": True, "mode": "managed", "namespace": "old-monitoring"},
                stack={
                    "lwsEnabled": False,
                    "crdsEnabled": False,
                    "imagePrepullEnabled": True,
                    "images": ["ghcr.io/example/router:v1"],
                    "imagesNamespace": "old-images",
                },
            ),
        )
        assert saved.status_code == 200, saved.text
        plan = saved.json()["plan"]
        assert plan["lensNamespace"] == "my-lens"
        assert plan["gateway"]["namespace"] == "my-lens"
        assert plan["storage"]["namespace"] == "my-lens"
        assert plan["hfTokenSecret"]["secretNamespace"] == "my-lens"
        assert plan["monitoring"]["namespace"] == "old-monitoring"
        assert plan["stack"]["imagesNamespace"] == "my-lens"
        assert registry.require_cluster(cluster_id).lens_namespace == "my-lens"

        # A later save that omits lensNamespace must reuse the draft's chosen
        # namespace instead of resetting to lens-system-<cluster id>.
        omitted = client.put(
            f"/api/cluster/clusters/{cluster_id}/plan",
            json=_plan_data(
                gateway={"provider": "gke", "name": "lens-gateway"},
                storage={
                    "kind": "local-disk",
                    "hostPath": "/data/models",
                    "capacity": "50Gi",
                    "purposes": ["model-cache"],
                },
            ),
        )
        assert omitted.status_code == 200, omitted.text
        omitted_plan = omitted.json()["plan"]
        assert omitted_plan["lensNamespace"] == "my-lens"
        assert omitted_plan["gateway"]["namespace"] == "my-lens"
        assert omitted_plan["storage"]["namespace"] == "my-lens"
        assert omitted_plan["hfTokenSecret"]["secretNamespace"] == "my-lens"
        assert omitted_plan["monitoring"]["namespace"] == "old-monitoring"
        assert registry.require_cluster(cluster_id).lens_namespace == "my-lens"


def test_create_and_put_plan_reject_protected_or_pool_lens_namespaces(monkeypatch):
    monkeypatch.setattr(service, "validate_kubeconfig_egress", lambda *_a, **_kw: None)

    with TestClient(app) as client:
        for bad_namespace in ("kube-system", "lens-deploy-01"):
            rejected = client.post(
                "/api/cluster/clusters",
                files={"file": ("kubeconfig.yaml", b"apiVersion: v1\nclusters: []\n", "text/yaml")},
                data={"name": f"bad-lens-{bad_namespace}", "lensNamespace": bad_namespace, "draft": "true"},
            )
            assert rejected.status_code == 422, rejected.text
            assert rejected.json()["code"] == "invalid_lens_namespace"

        # The kubeconfig's own namespace is allowed even when protected.
        allowed = client.post(
            "/api/cluster/clusters",
            files={"file": ("kubeconfig.yaml", _kubeconfig_with_namespace("kube-system"), "text/yaml")},
            data={"name": "kubeconfig-owned-lens", "lensNamespace": "kube-system", "draft": "true"},
        )
        assert allowed.status_code == 201, allowed.text
        assert allowed.json()["cluster"]["lensNamespace"] == "kube-system"

        cluster = registry.create_cluster("protected-plan-lens", "", "kubeconfig: {}", draft=True)
        plan_rejected = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(lensNamespace="lens-deploy-02"),
        )
        assert plan_rejected.status_code == 400, plan_rejected.text
        assert plan_rejected.json()["code"] == "plan_invalid"


def test_put_plan_rejects_a_custom_create_secret_name_but_keeps_an_existing_secret_name(monkeypatch):
    monkeypatch.setattr(service, "validate_kubeconfig_egress", lambda *_a, **_kw: None)
    cluster = registry.create_cluster("hf-name-plan", "", "kubeconfig: {}", draft=True)

    with TestClient(app) as client:
        rejected = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(hfTokenSecret={"tokenSource": "create-secret", "secretName": "hf-token-custom"}),
        )
        assert rejected.status_code == 422, rejected.text
        body = rejected.json()
        assert body["code"] == "invalid_hf_secret_name"
        assert "lens-hf-token" in body["detail"]

        # The fixed name is accepted and stored as-is.
        fixed = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(hfTokenSecret={"tokenSource": "create-secret", "secretName": "lens-hf-token"}),
        )
        assert fixed.status_code == 200, fixed.text
        assert fixed.json()["plan"]["hfTokenSecret"]["secretName"] == "lens-hf-token"

        # An externally managed Secret keeps the user-chosen name.
        existing = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(hfTokenSecret={"tokenSource": "existing-secret:my-token", "secretName": "my-token"}),
        )
        assert existing.status_code == 200, existing.text
        assert existing.json()["plan"]["hfTokenSecret"]["secretName"] == "my-token"


def test_patch_lens_namespace_only_on_pristine_draft_and_syncs_the_stored_plan(monkeypatch):
    monkeypatch.setattr(service, "validate_kubeconfig_egress", lambda *_a, **_kw: None)

    with TestClient(app) as client:
        created = client.post(
            "/api/cluster/clusters",
            files={"file": ("kubeconfig.yaml", b"apiVersion: v1\nclusters: []\n", "text/yaml")},
            data={"name": "patch-lens-namespace", "lensNamespace": "my-lens", "draft": "true"},
        )
        assert created.status_code == 201, created.text
        cluster_id = created.json()["cluster"]["id"]
        cluster = registry.require_cluster(cluster_id)
        _store_plan(
            client,
            cluster,
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
            },
        )

        # A pristine draft may still change it; the stored plan moves with it.
        patched = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"lensNamespace": "my-lens-2"})
        assert patched.status_code == 200, patched.text
        assert patched.json()["cluster"]["lensNamespace"] == "my-lens-2"
        assert patched.json()["cluster"]["gatewayNamespace"] == "my-lens-2"
        # The PATCH response returns the rewritten plan so the wizard does not
        # have to trust a second read for its If-Match hash.
        assert patched.json()["plan"]["lensNamespace"] == "my-lens-2"
        assert patched.json()["planHash"]
        assert patched.json()["planVersion"]
        plan = client.get(f"/api/cluster/clusters/{cluster_id}/plan").json()["plan"]
        assert plan["lensNamespace"] == "my-lens-2"
        assert plan["gateway"]["namespace"] == "my-lens-2"
        assert plan["storage"]["namespace"] == "my-lens-2"
        assert plan["hfTokenSecret"]["secretNamespace"] == "my-lens-2"
        assert plan["monitoring"]["namespace"] == "my-lens-2"

        # An active run wins the guard.
        token = execution.acquire(cluster_id)
        try:
            active = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"lensNamespace": "my-lens-3"})
            assert active.status_code == 409, active.text
            assert active.json()["code"] == "execution_in_progress"
        finally:
            execution.release(cluster_id, token)

        # A plan that has already run an operation is immutable while still a draft.
        assert client.get(f"/api/cluster/clusters/{cluster_id}").json()["lensNamespaceImmutable"] is False
        assert ClusterDao().set_execution_operations(cluster_id, {"gateway.namespace": "admin_done"})
        assert client.get(f"/api/cluster/clusters/{cluster_id}").json()["lensNamespaceImmutable"] is True
        started = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"lensNamespace": "my-lens-3"})
        assert started.status_code == 409, started.text
        assert started.json()["code"] == "lens_namespace_immutable"

        # PUT /plan cannot bypass the same immutability rule.
        plan_changed = client.put(
            f"/api/cluster/clusters/{cluster_id}/plan",
            json=_plan_data(lensNamespace="my-lens-3"),
        )
        assert plan_changed.status_code == 409, plan_changed.text
        assert plan_changed.json()["code"] == "lens_namespace_immutable"

        finalized = registry.create_cluster(
            "finalized-lens-namespace",
            "",
            "kubeconfig: {}",
            lens_namespace="final-lens",
            draft=False,
        )
        rejected = client.patch(f"/api/cluster/clusters/{finalized.id}", json={"lensNamespace": "other-lens"})
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["code"] == "lens_namespace_immutable"
        assert registry.require_cluster(finalized.id).lens_namespace == "final-lens"


def test_non_admin_storage_rbac_remediation_verify_handoff_and_cluster_admin_zero_script_e2e(monkeypatch):
    import base64
    import re

    import yaml

    cluster = registry.create_cluster(
        "e2e-storage-rbac",
        "",
        _kubeconfig_with_namespace("team-inference"),
        draft=True,
    )
    storage_ns = f"lens-system-{cluster.id}"

    from llm_d_lens.deploy import namespace_pool

    async def _skip_pool_refresh(*_args, **_kwargs):
        return None

    async def _empty_pool_status(*_args, **_kwargs):
        return {}

    monkeypatch.setattr(namespace_pool, "refresh_pool", _skip_pool_refresh)
    monkeypatch.setattr(namespace_pool, "pool_status", _empty_pool_status)

    async def lens_rbac(_cluster_id, namespace, _checks, **_kwargs):
        # The edit identity can read its own namespace but not the lens one;
        # a cluster-admin identity passes every namespace check.
        return dyn_runner.cluster_admin or namespace == "team-inference"

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", lens_rbac)

    class _DynamicRbacRunner:
        def __init__(self) -> None:
            self.rbac_granted = False
            self.cluster_admin = False
            self.marker: dict = {}

        async def run(self, argv, *, input=None, **_kwargs):  # noqa: A002
            if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
                if not self.marker:
                    return CommandResult(tuple(argv), 1, "", "Error from server (NotFound): configmaps not found")
                return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker}), "")
            if tuple(argv[:3]) == ("kubectl", "auth", "whoami"):
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {"status": {"userInfo": {"username": "system:serviceaccount:team-inference:runner-sa"}}}
                    ),
                    "",
                )
            body = json.loads(input or "{}")
            if body.get("kind") == "SelfSubjectReview":
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {"status": {"userInfo": {"username": "system:serviceaccount:team-inference:runner-sa"}}}
                    ),
                    "",
                )
            answered = []
            for item in body.get("items", []):
                attrs = item.get("spec", {}).get("resourceAttributes") or {}
                ns = attrs.get("namespace", "")
                res = attrs.get("resource", "")
                if self.cluster_admin:
                    allowed = True
                elif ns == "team-inference":
                    allowed = res in {"secrets", "configmaps", "gateways", "httproutes", "pods", "services"}
                elif ns == storage_ns and self.rbac_granted:
                    allowed = res in {
                        "persistentvolumeclaims",
                        "pods",
                        "secrets",
                        "configmaps",
                        "events",
                        "serviceaccounts",
                        "jobs",
                    }
                else:
                    allowed = False
                answered.append(
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": allowed},
                    }
                )
            return CommandResult(
                tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), ""
            )

    dyn_runner = _DynamicRbacRunner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cid: None)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cid: dyn_runner)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={"provider": "gke", "namespace": "team-inference", "namespaceMode": "existing", "name": "gw"},
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
            },
            hfTokenSecret={
                "tokenSource": "create-secret",
                "secretNamespace": "team-inference",
                "secretNamespaceMode": "existing",
            },
            modelCache={
                "enabled": True,
                "repoId": "org/model",
                "revision": "main",
                "storageVolumeRef": "team-models",
            },
            handoff={"namespace": "team-inference"},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.10:9090"},
        )
        assert stored["plan"]["storage"]["namespace"] == storage_ns

        # 1. Pre-handoff permission-check: the user secret in the inaccessible lens
        # namespace waits for the administrator grant instead of blocking. The
        # generated script creates the namespace and the lens-namespace-operator
        # Role, and can bind it because the kubeconfig subject is detectable.
        pre_check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert pre_check.status_code == 200, pre_check.text
        pre_body = pre_check.json()
        assert pre_body["status"] == "admin_required"
        assert pre_body["blockedOperations"] == []
        awaiting_ids = [entry["id"] for entry in pre_body["userOperations"] if entry.get("awaitingAdmin")]
        assert set(awaiting_ids) == {"cache.hf-secret", "model-cache.token-secret", "model-cache.job"}
        pre_admin_ids = [e["id"] for e in pre_body["adminOperations"]]
        assert {"storage.namespace", "storage.pv", "storage.pvc"} <= set(pre_admin_ids)

        # 2. Permission remediation includes Role + RoleBinding lens-storage-operator in lens-storage-<id>
        rem = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert rem.status_code == 200, rem.text
        rem_body = rem.json()
        assert rem_body["warnings"] == []
        from llm_d_lens.cluster.evaluator import storage_operator_role_name

        storage_role = storage_operator_role_name(cluster.id)
        assert f"# storage RBAC: {storage_role} in {storage_ns}" in rem_body["script"]
        b64_blocks = re.findall(
            r"base64 -d >\"[^\"]+\" <<'LENS_BASE64_[0-9A-F]+'\n(.*?)\nLENS_BASE64_[0-9A-F]+",
            rem_body["script"],
            flags=re.DOTALL,
        )
        decoded_docs = [
            doc for block in b64_blocks for doc in yaml.safe_load_all(base64.b64decode(block).decode("utf-8")) if doc
        ]
        rbac_kinds = [(d["kind"], d["metadata"]["name"], d["metadata"].get("namespace")) for d in decoded_docs]
        assert ("Role", storage_role, storage_ns) in rbac_kinds
        assert ("RoleBinding", storage_role, storage_ns) in rbac_kinds
        lens_namespace = stored["plan"]["lensNamespace"]
        lens_role = next(
            doc
            for doc in decoded_docs
            if doc.get("kind") == "Role"
            and doc["metadata"]["name"].startswith("lens-namespace-operator")
            and doc["metadata"]["namespace"] == lens_namespace
        )
        hf_secret_name = "lens-hf-token"  # noqa: S105 - a Kubernetes Secret name
        assert any(
            "secrets" in rule["resources"] and hf_secret_name in (rule.get("resourceNames") or [])
            for rule in lens_role["rules"]
        )

        # 3. Simulate Orchestration administrator running the script (RBAC granted + marker written)
        dyn_runner.rbac_granted = True
        dyn_runner.marker = {
            "planHash": stored["planHash"],
            "status": "complete",
            "operations": ",".join(pre_admin_ids),
        }

        # 4. verify_admin_handoff marks storage.pvc as admin_done even though post-RBAC SSAR allows PVC!
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        verified_body = verified.json()
        assert "storage.pvc" in verified_body["adminOperations"]
        ledger = execution.operations(cluster.id)
        assert ledger["storage.namespace"] == "admin_done"
        assert ledger["storage.pv"] == "admin_done"
        assert ledger["storage.pvc"] == "admin_done"

        # 5. Post-verify permission-check treats the verified, admin_done storage
        # operations as completed instead of administrator work, so cache ops unblock.
        post_check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert post_check.status_code == 200, post_check.text
        post_body = post_check.json()
        assert post_body["blockedOperations"] == []
        assert post_body["status"] == "ready"
        assert post_body["sufficient"] is True
        assert post_body["adminOperations"] == []
        assert "storage.pvc" not in {e["id"] for e in post_body["userOperations"]}
        assert "storage.pvc" not in {rule.get("operationId") for rule in post_body["missing"]}
        assert "model-cache.token-secret" in {e["id"] for e in post_body["userOperations"]}
        assert "model-cache.job" in {e["id"] for e in post_body["lensOperations"]}

        # 6. cluster-admin kubeconfig on a fresh cluster gets status="ready" with 100% zero script!
        admin_cluster = registry.create_cluster(
            "e2e-cluster-admin-zero-script",
            "",
            _kubeconfig_with_namespace("default"),
            draft=True,
        )
        dyn_runner.cluster_admin = True
        dyn_runner.marker = {}
        _store_plan(
            client,
            admin_cluster,
            gateway={"provider": "gke", "namespace": "team-gateway", "namespaceMode": "existing", "name": "gw"},
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
            },
            hfTokenSecret={
                "tokenSource": "create-secret",
                "secretNamespace": "team-inference",
                "secretNamespaceMode": "existing",
            },
            modelCache={
                "enabled": True,
                "repoId": "org/model",
                "revision": "main",
                "storageVolumeRef": "team-models",
            },
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.10:9090"},
        )
        admin_check = client.post(f"/api/cluster/clusters/{admin_cluster.id}/permission-check")
        assert admin_check.status_code == 200, admin_check.text
        assert admin_check.json()["status"] == "ready"
        assert admin_check.json()["adminOperations"] == []
        admin_rem = client.post(f"/api/cluster/clusters/{admin_cluster.id}/permission-remediation")
        assert admin_rem.status_code == 409, admin_rem.text
        assert admin_rem.json()["code"] == "admin_operations_not_required"


def test_put_plan_rejects_cross_cluster_model_cache_entry_id():
    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelSource,
        ModelSourceKind,
        TokenSource,
        TokenSourceMode,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store

    foreign_cluster = _cluster("mc-foreign-owner")
    target_cluster = _cluster("mc-target-cluster")
    default_mc_store().create(
        ModelCacheEntry(
            id="model-cache-shared-id",
            clusterId=foreign_cluster.id,
            storageVolumeId=f"storage-{foreign_cluster.id}",
            source=ModelSource(
                kind=ModelSourceKind.HUGGINGFACE,
                huggingface=HuggingFaceSource(repoId="org/model", revision="main"),
            ),
            tokenSource=TokenSource(mode=TokenSourceMode.NONE),
            cachePath="hub/models--org--model",
        )
    )

    with TestClient(app) as client:
        response = client.put(
            f"/api/cluster/clusters/{target_cluster.id}/plan",
            json=_plan_data(
                storage=_local_storage_plan(),
                modelCache={
                    "enabled": True,
                    "entryId": "model-cache-shared-id",
                    "repoId": "org/model",
                    "revision": "main",
                    "storageVolumeRef": "team-models",
                },
            ),
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "model_cache_entry_id_conflict"


def test_runtime_403_promotes_unfinished_upstream_dependencies_across_all_handoff_routes(monkeypatch):
    cluster = _cluster("runtime-403-closure-cluster")

    async def forbidden(*_args, **_kwargs):
        raise execution.OperationPermissionError("gateway.manifests")

    monkeypatch.setattr(execution, "execute_user_operation", forbidden)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "gke",
                "namespaceMode": "create",
                "name": "lens-gateway",
            },
            hfTokenSecret={"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "default"},
        )
        # Simulate a plan that initially had monitoring.stack verified in its marker while gateway.* were user ops.
        stale_complete_marker = _verified_marker(stored, ("monitoring.stack",))
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="admin_required",
                user_ids=("gateway.namespace", "gateway.manifests"),
                admin_ids=("monitoring.stack",),
                marker=stale_complete_marker,
            ),
        )
        first_verify = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert first_verify.status_code == 200, first_verify.text
        token = first_verify.json()["token"]

        # Runtime 403 on gateway.manifests (with gateway.namespace still unfinished) must promote gateway.namespace.
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={"X-Lens-Plan-Hash": stored["planHash"], "X-Lens-Execution-Token": token},
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["code"] == "kubernetes_permission_denied"
        assert denied.json()["adminOperations"] == ["gateway.namespace", "gateway.manifests", "monitoring.stack"]

        # POST /permission-check emits closed adminOperations in topological order and downgrades marker.verified=False.
        perm_resp = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert perm_resp.status_code == 200, perm_resp.text
        perm_body = perm_resp.json()
        assert perm_body["status"] == "admin_required"
        assert perm_body["userOperations"] == []
        assert [entry["id"] for entry in perm_body["adminOperations"]] == [
            "gateway.namespace",
            "gateway.manifests",
            "monitoring.stack",
        ]
        assert perm_body["marker"]["status"] == "partial"
        assert perm_body["marker"]["verified"] is False

        # GET /admin-handoff/status also normalizes marker.status="partial" and marker.verified=False.
        status_resp = client.get(f"/api/cluster/clusters/{cluster.id}/admin-handoff/status")
        assert status_resp.status_code == 200, status_resp.text
        status_body = status_resp.json()
        assert status_body["status"] == "partial"
        assert status_body["marker"]["status"] == "partial"
        assert status_body["marker"]["verified"] is False
        assert status_body["adminOperations"] == ["gateway.namespace", "gateway.manifests", "monitoring.stack"]
        assert status_body["remainingOperations"] == ["gateway.namespace", "gateway.manifests"]

        # POST /admin-handoff/verify rejects marker omitting the promoted upstream dependency.
        partial_marker = _verified_marker(stored, ("gateway.manifests", "monitoring.stack"))
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="admin_required",
                user_ids=("gateway.namespace", "gateway.manifests"),
                admin_ids=("monitoring.stack",),
                marker=partial_marker,
            ),
        )
        incomplete_verify = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert incomplete_verify.status_code == 409, incomplete_verify.text
        assert incomplete_verify.json()["code"] == "admin_handoff_incomplete"
        assert incomplete_verify.json()["remainingOperations"] == ["gateway.namespace"]
        assert incomplete_verify.json()["marker"]["status"] == "partial"
        assert incomplete_verify.json()["marker"]["verified"] is False

        # POST /permission-remediation renders gateway.namespace before gateway.manifests without dependency errors.
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        rem_body = remediation.json()
        assert rem_body["adminOperations"] == ["gateway.namespace", "gateway.manifests", "monitoring.stack"]
        assert rem_body["script"].index("# operation: gateway.namespace") < rem_body["script"].index(
            "# operation: gateway.manifests"
        )

        # Once marker covers the full closed set, verify succeeds and marks all closed admin ops admin_done.
        complete_marker = _verified_marker(
            stored,
            ("gateway.namespace", "gateway.manifests", "monitoring.stack"),
        )
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="admin_required",
                user_ids=("gateway.namespace", "gateway.manifests"),
                admin_ids=("monitoring.stack",),
                marker=complete_marker,
            ),
        )
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        assert verified.json()["token"] == token
        assert execution.operations(cluster.id) == {
            "gateway.namespace": "admin_done",
            "gateway.manifests": "admin_done",
            "monitoring.stack": "admin_done",
        }

        # Pre-exec guard rejects re-executing already-admin_done operations with 409 admin_operation_required.
        for admin_done_op in ("gateway.namespace", "gateway.manifests"):
            rejected = client.post(
                f"/api/cluster/clusters/{cluster.id}/operations/{admin_done_op}/execute",
                headers={"X-Lens-Plan-Hash": stored["planHash"], "X-Lens-Execution-Token": token},
            )
            assert rejected.status_code == 409, rejected.text
            assert rejected.json()["code"] == "admin_operation_required"


def test_runtime_403_preserves_completed_upstream_user_done_and_passes_completed_ids(monkeypatch):
    from dataclasses import replace as dc_replace

    from llm_d_lens.cluster import remediation as remediation_mod

    cluster = _cluster("runtime-403-user-done-cluster")

    async def selective_execute(_cluster_id, operation, **_kwargs):
        if operation.id == "gateway.manifests":
            raise execution.OperationPermissionError("gateway.manifests")
        return {}

    monkeypatch.setattr(execution, "execute_user_operation", selective_execute)

    captured_completed: list[set[str]] = []
    real_render = remediation_mod.render_admin_operations_script

    def spy_render(*, completed_operation_ids=(), operations, **kwargs):
        completed_set = set(completed_operation_ids)
        captured_completed.append(completed_set)
        import inspect as _inspect

        if "completed_operation_ids" in _inspect.signature(real_render).parameters:
            return real_render(
                operations=operations,
                completed_operation_ids=completed_set,
                **kwargs,
            )
        filtered_ops = [
            dc_replace(op, depends_on=tuple(dep for dep in op.depends_on if dep not in completed_set))
            for op in operations
        ]
        return real_render(operations=filtered_ops, **kwargs)

    monkeypatch.setattr(cluster_router, "render_admin_operations_script", spy_render)

    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "gke",
                "namespaceMode": "create",
                "name": "lens-gateway",
            },
            hfTokenSecret={"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "default"},
        )
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="ready",
                user_ids=("gateway.namespace", "gateway.manifests"),
                admin_ids=(),
            ),
        )
        # 1. User executes gateway.namespace -> user_done.
        ns_exec = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.namespace/execute",
            headers={"X-Lens-Plan-Hash": stored["planHash"]},
        )
        assert ns_exec.status_code == 200, ns_exec.text
        token = ns_exec.json()["token"]

        # 2. gateway.manifests fails with 403 -> gateway.namespace stays user_done (NOT promoted).
        denied = client.post(
            f"/api/cluster/clusters/{cluster.id}/operations/gateway.manifests/execute",
            headers={"X-Lens-Plan-Hash": stored["planHash"], "X-Lens-Execution-Token": token},
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["adminOperations"] == ["gateway.manifests"]

        perm_resp = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert perm_resp.status_code == 200, perm_resp.text
        assert [e["id"] for e in perm_resp.json()["adminOperations"]] == ["gateway.manifests"]
        assert [e["id"] for e in perm_resp.json()["userOperations"]] == ["gateway.namespace"]

        # 3. Remediation receives completed_operation_ids={"gateway.namespace"} and renders only gateway.manifests.
        rem_resp = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert rem_resp.status_code == 200, rem_resp.text
        assert rem_resp.json()["adminOperations"] == ["gateway.manifests"]
        assert captured_completed == [{"gateway.namespace"}]

        # 4. Verify accepts marker with ["gateway.manifests"] and preserves gateway.namespace="user_done".
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="ready",
                user_ids=("gateway.namespace", "gateway.manifests"),
                admin_ids=(),
                marker=_verified_marker(stored, ("gateway.namespace", "gateway.manifests")),
            ),
        )
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        assert execution.operations(cluster.id) == {
            "gateway.namespace": "admin_done",
            "gateway.manifests": "admin_done",
        }


def test_patch_cluster_gateway_fields_triggers_best_effort_probe_and_cache_invalidation(monkeypatch):
    from llm_d_lens.dashboard import collector as collector_mod
    from llm_d_lens.model_service import gateway_ops as gw_ops_mod

    cluster = registry.create_cluster("patch-gw-probe", "", "kubeconfig: {}", draft=False)
    probe_calls: list[tuple[str | None, bool]] = []
    invalidated: list[str | None] = []

    async def fake_probe_members(self, *, cluster_id=None, allow_mutations=True):
        probe_calls.append((cluster_id, allow_mutations))
        return 1

    monkeypatch.setattr(gw_ops_mod.GatewayOpsService, "probe_members", fake_probe_members)
    monkeypatch.setattr(gw_ops_mod, "invalidate_gateway_capability_cache", lambda cid=None: invalidated.append(cid))

    collector = collector_mod.default_collector()
    collector._gateway = collector_mod.CacheEntry(value="stale-status")

    with TestClient(app) as client:
        probe_calls.clear()
        invalidated.clear()
        # 1. Non-gateway field PATCH does NOT trigger probe_members or clear gateway cache
        resp_name = client.patch(f"/api/cluster/clusters/{cluster.id}", json={"name": "patch-gw-probe-renamed"})
        assert resp_name.status_code == 200, resp_name.text
        assert probe_calls == []
        assert collector._gateway is not None

        # 2. Gateway field PATCH clears dashboard gateway cache, invalidates cap cache, and probes health-only
        resp_gw = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayPublicUrl": "10.112.228.229"},
        )
        assert resp_gw.status_code == 200, resp_gw.text
        assert resp_gw.json()["cluster"]["gatewayPublicUrl"] == "10.112.228.229"
        assert probe_calls == [(cluster.id, False)]
        assert invalidated == [cluster.id]
        assert collector._gateway is None

        # 3. Best-effort: exception or TimeoutError inside probe_members does not fail PATCH
        async def failing_probe(self, *, cluster_id=None, allow_mutations=True):
            raise RuntimeError("transient probe failure")

        monkeypatch.setattr(gw_ops_mod.GatewayOpsService, "probe_members", failing_probe)
        resp_err = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayPublicUrl": "10.112.228.230"},
        )
        assert resp_err.status_code == 200, resp_err.text
        assert resp_err.json()["cluster"]["gatewayPublicUrl"] == "10.112.228.230"

        async def timeout_probe(self, *, cluster_id=None, allow_mutations=True):
            raise TimeoutError("timed out")

        monkeypatch.setattr(gw_ops_mod.GatewayOpsService, "probe_members", timeout_probe)
        resp_to = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayPublicUrl": "10.112.228.231"},
        )
        assert resp_to.status_code == 200, resp_to.text
        assert resp_to.json()["cluster"]["gatewayPublicUrl"] == "10.112.228.231"


def test_cluster_vllm_image_post_put_patch_lifecycle_and_validation(monkeypatch):
    monkeypatch.setattr(service, "validate_kubeconfig_egress", lambda *_a, **_kw: None)

    custom_vllm = "registry.internal:5000/org/vllm:v0.8.5"
    updated_vllm = "quay.io/org/vllm:v0.9.0"

    with TestClient(app) as client:
        # 1. Invalid vllmImage on POST /clusters -> 422 invalid_vllm_image
        bad_post = client.post(
            "/api/cluster/clusters",
            files={"file": ("kubeconfig.yaml", b"apiVersion: v1\nclusters: []\n", "text/yaml")},
            data={"name": "vllm-bad-post", "vllmImage": "vllm/vllm-openai:v1; rm -rf /"},
        )
        assert bad_post.status_code == 422, bad_post.text
        assert bad_post.json()["code"] == "invalid_vllm_image"

        # 2. Valid vllmImage on POST /clusters -> persisted in DB and returned in DTO
        created = client.post(
            "/api/cluster/clusters",
            files={"file": ("kubeconfig.yaml", b"apiVersion: v1\nclusters: []\n", "text/yaml")},
            data={"name": "vllm-post-ok", "vllmImage": custom_vllm},
        )
        assert created.status_code == 201, created.text
        cluster_id = created.json()["cluster"]["id"]
        assert created.json()["cluster"]["vllmImage"] == custom_vllm
        assert registry.require_cluster(cluster_id).vllm_image == custom_vllm
        # Partial-plan safety: guard.load_plan treats partial stack.vllmImage plan as absent (not plan_invalid).
        assert guard.load_plan(cluster_id) is None

        # 3. PUT /plan omitting stack.vllmImage preserves custom_vllm
        put_omitted = client.put(f"/api/cluster/clusters/{cluster_id}/plan", json=_plan_data())
        assert put_omitted.status_code == 200, put_omitted.text
        assert put_omitted.json()["plan"]["stack"]["vllmImage"] == custom_vllm
        assert registry.require_cluster(cluster_id).vllm_image == custom_vllm

        # 4. PATCH omitting vllmImage leaves it untouched; invalid vllmImage -> 422
        patch_omitted = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"description": "keep vllm"})
        assert patch_omitted.status_code == 200, patch_omitted.text
        assert patch_omitted.json()["cluster"]["vllmImage"] == custom_vllm

        patch_bad = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"vllmImage": "untagged/repo"})
        assert patch_bad.status_code == 422, patch_bad.text
        assert patch_bad.json()["code"] == "invalid_vllm_image"

        # 5. Active execution guard blocks vllmImage PATCH with 409 execution_in_progress
        token = execution.acquire(cluster_id)
        assert token is not None
        try:
            patch_busy = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"vllmImage": updated_vllm})
            assert patch_busy.status_code == 409, patch_busy.text
            assert patch_busy.json()["code"] == "execution_in_progress"
        finally:
            execution.release(cluster_id, token)

        # 6. PATCH changing vllmImage preserves unrelated stack keys and invalidates draft execution
        ClusterDao().set_execution_operations(cluster_id, {"gateway.namespace": "lens_done"})
        patch_update = client.patch(
            f"/api/cluster/clusters/{cluster_id}",
            json={"vllmImage": updated_vllm},
        )
        assert patch_update.status_code == 200, patch_update.text
        assert patch_update.json()["cluster"]["vllmImage"] == updated_vllm
        assert execution.operations(cluster_id) == {}
        stored_raw = ClusterDao().get_provisioning_plan(cluster_id)
        assert stored_raw is not None
        assert stored_raw["stack"]["lwsEnabled"] is False
        assert stored_raw["stack"]["vllmImage"] == updated_vllm

        # 7. PATCH explicit null resets vllmImage back to None
        patch_reset = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"vllmImage": None})
        assert patch_reset.status_code == 200, patch_reset.text
        assert patch_reset.json()["cluster"]["vllmImage"] is None
        assert registry.require_cluster(cluster_id).vllm_image is None

        # 8. PUT /plan explicit vllmImage -> then explicit "" clears back to None
        plan_with_vllm = _plan_data()
        plan_with_vllm["stack"]["vllmImage"] = custom_vllm
        put_set = client.put(f"/api/cluster/clusters/{cluster_id}/plan", json=plan_with_vllm)
        assert put_set.status_code == 200, put_set.text
        assert put_set.json()["plan"]["stack"]["vllmImage"] == custom_vllm

        plan_clear = _plan_data()
        plan_clear["stack"]["vllmImage"] = ""
        put_clear = client.put(f"/api/cluster/clusters/{cluster_id}/plan", json=plan_clear)
        assert put_clear.status_code == 200, put_clear.text
        assert put_clear.json()["plan"]["stack"]["vllmImage"] is None
        assert registry.require_cluster(cluster_id).vllm_image is None

        # 9. Non-draft (finalized) cluster can still update/reset vllmImage via PATCH
        registry.update_cluster(cluster_id, draft=False)
        patch_finalized = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"vllmImage": custom_vllm})
        assert patch_finalized.status_code == 200, patch_finalized.text
        assert patch_finalized.json()["cluster"]["vllmImage"] == custom_vllm

        patch_finalized_clear = client.patch(f"/api/cluster/clusters/{cluster_id}", json={"vllmImage": ""})
        assert patch_finalized_clear.status_code == 200, patch_finalized_clear.text
        assert patch_finalized_clear.json()["cluster"]["vllmImage"] is None


def test_patch_cluster_vllm_image_atomic_execution_lock_prevents_toctou_race(monkeypatch):
    from llm_d_lens.model_service import gateway_ops as gw_ops_mod

    cluster = _cluster("vllm-toctou-race")
    initial_vllm = "registry.internal:5000/org/vllm:v0.8.5"
    raced_vllm = "quay.io/org/vllm:v0.9.9"
    registry.update_cluster(cluster.id, update_vllm_image=True, vllm_image=initial_vllm)

    acquired_tokens: list[str] = []

    async def racing_node_port_owner(self, cid, port):
        # Simulate an execution run acquiring the lock after router.py's pre-check.
        if not acquired_tokens:
            token = execution.acquire(cid)
            assert token is not None
            acquired_tokens.append(token)

    async def noop_release(self, cid, port):
        pass

    monkeypatch.setattr(gw_ops_mod.GatewayOpsService, "node_port_owner", racing_node_port_owner)
    monkeypatch.setattr(gw_ops_mod.GatewayOpsService, "release_gateway_port", noop_release)

    with TestClient(app) as client:
        try:
            resp = client.patch(
                f"/api/cluster/clusters/{cluster.id}",
                json={"vllmImage": raced_vllm, "gatewayPort": 30088},
            )
            assert resp.status_code == 409, resp.text
            assert resp.json()["code"] == "execution_in_progress"
            unchanged = registry.require_cluster(cluster.id)
            assert unchanged.vllm_image == initial_vllm
            assert unchanged.gateway_port is None
        finally:
            if acquired_tokens:
                execution.release(cluster.id, acquired_tokens[0])


def test_permission_check_reports_pool_admin_and_remediation_renders_the_pool_script(monkeypatch):
    from llm_d_lens.deploy import namespace_pool

    cluster = _cluster("pool-admin-cluster")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster, gateway={"provider": "gke", "name": "lens-gateway"})
        _mock_operation_report(
            monkeypatch,
            _operation_report(stored, status="ready", user_ids=("inotify.daemonset",), admin_ids=()),
        )

        async def pool_pending(_cluster_id: str) -> bool:
            return True

        async def fake_refresh(_cluster_id: str, **_kwargs):
            return []

        async def fake_status(_cluster_id: str, **_kwargs):
            return {
                "adminRequired": True,
                "adminScript": {"script": "#!/usr/bin/env bash\nset -euo pipefail\necho pool-admin\n"},
            }

        monkeypatch.setattr(cluster_router, "_pool_admin_pending", pool_pending)
        monkeypatch.setattr(namespace_pool, "refresh_pool", fake_refresh)
        monkeypatch.setattr(namespace_pool, "pool_status", fake_status)

        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert check.status_code == 200, check.text
        body = check.json()
        assert body["status"] == "admin_required"
        assert body["sufficient"] is False
        assert any(entry["id"] == "namespace-pool.admin" for entry in body["adminOperations"])

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        script = remediation.json()["script"]
        assert "echo pool-admin" in script
        assert "namespace-pool.admin" not in script


def test_permission_check_model_cache_storage_needs_no_satellite_operation(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.deploy import namespace_pool

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound): configmaps not found")
            if tuple(argv[:3]) == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            body = json.loads(input)
            answered = []
            for item in body["items"]:
                attrs = item["spec"]["resourceAttributes"]
                # The edit identity may not manage cluster-scoped PVs.
                allowed = not (
                    attrs["resource"] == "persistentvolumes" and attrs["verb"] in {"create", "patch", "delete"}
                )
                answered.append(
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": allowed},
                    }
                )
            return CommandResult(
                tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), ""
            )

    runner = _Runner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cluster_id: runner)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cluster_id: None)

    async def fake_states(_cluster, state, **_kwargs):
        return {
            spec.key: {"state": component_detection.COMPONENT_STATE_SKIPPED}
            for spec in component_detection.component_specs(state.plan, cluster_id=_cluster.id)
        }

    async def no_record(*_args, **_kwargs):
        return {}

    async def keep_marker(_cluster, _plan, marker, _ids):
        return dict(marker)

    async def pool_pending(_cluster_id):
        return True

    async def fake_refresh(_cluster_id, **_kwargs):
        return []

    async def fake_status(_cluster_id, **_kwargs):
        return {
            "adminRequired": True,
            "adminScript": {"script": "#!/usr/bin/env bash\nset -euo pipefail\necho POOL_INIT\n"},
        }

    monkeypatch.setattr(cluster_router, "_plan_component_states", fake_states)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", keep_marker)
    monkeypatch.setattr(cluster_router, "_pool_admin_pending", pool_pending)
    monkeypatch.setattr(namespace_pool, "refresh_pool", fake_refresh)
    monkeypatch.setattr(namespace_pool, "pool_status", fake_status)

    cluster = _cluster("storage-satellites-removed")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={"provider": "gke", "name": "lens-gateway"},
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "namespaceMode": "existing",
                "purposes": ["model-cache"],
                "readOnly": False,
            },
            hfTokenSecret={"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "lens-gateway"},
            stack={"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert check.status_code == 200, check.text
        admin_ids = [entry["id"] for entry in check.json()["adminOperations"]]
        assert "storage.satellites" not in admin_ids

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        script = remediation.json()["script"]
        assert "echo POOL_INIT" in script
        assert "Pre-creating Model Cache satellites" not in script
        import subprocess

        syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
        assert syntax.returncode == 0, syntax.stderr


def test_admin_handoff_verify_accepts_pool_only_administrator_work(monkeypatch):
    from llm_d_lens.deploy import namespace_pool

    cluster = _cluster("pool-only-verify")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)

        async def pool_pending(_cluster_id: str) -> bool:
            return True

        async def verify_pool(_cluster_id: str, **_kwargs):
            return {"verified": True, "available": 20}

        monkeypatch.setattr(cluster_router, "_pool_admin_pending", pool_pending)
        monkeypatch.setattr(namespace_pool, "verify_pool", verify_pool)
        _mock_operation_report(
            monkeypatch,
            _operation_report(
                stored,
                status="ready",
                admin_ids=(),
                marker=_verified_marker(stored, admin_ids=()),
            ),
        )

        response = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["token"]
        assert body["adminOperations"] == ["namespace-pool.admin"]
        assert execution.operations(cluster.id) == {"namespace-pool.admin": "admin_done"}


@pytest.mark.asyncio
async def test_lens_namespace_rbac_skips_revalidation_for_detection_only_reads(monkeypatch):
    from types import SimpleNamespace

    plan = SimpleNamespace(
        lens_namespace="lens-system-a",
        gateway=SimpleNamespace(namespace=""),
    )
    report = OperationReport(
        plan_hash="hash",
        plan_version=1,
        status="ready",
        sufficient=True,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[],
        missing=[],
    )

    async def unexpected(*_args, **_kwargs):
        raise AssertionError("detection-only reads must not trigger a namespace revalidation")

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", unexpected)
    updated = await cluster_router._reclassify_lens_namespace_rbac(
        report,
        cluster=SimpleNamespace(id="cluster-a"),
        state=SimpleNamespace(plan=plan),
        operations=[],
    )

    assert updated is report


def test_permission_check_revalidates_route_writes_when_reusing_a_lens_namespace(monkeypatch):
    cluster = _cluster("lens-rbac-reuse-routes")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, status="ready", admin_ids=()))

        async def allow_except_route_writes(_cluster_id, _namespace, checks, **_kwargs):
            return not any(
                check.resource == "httproutes" and check.verb in {"create", "update", "patch", "delete"}
                for check in checks
            )

        async def missing(**_kwargs):
            return [{"reason": "route writes denied"}]

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allow_except_route_writes)
        monkeypatch.setattr(cluster_router, "namespace_operator_missing_permissions", missing)

        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "admin_required"
        assert [entry["id"] for entry in body["adminOperations"]] == [cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID]


def test_permission_remediation_omits_lens_operator_rbac_when_already_allowed(monkeypatch):
    cluster = _cluster("lens-rbac-allowed")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored))

        async def allowed(*_args, **_kwargs):
            return True

        async def subject(_cluster_id):
            return {
                "kind": "ServiceAccount",
                "name": "lens-edit",
                "namespace": "lens-edit",
                "subject": "system:serviceaccount:lens-edit:lens-edit",
                "source": "self_subject_review",
                "overrideRequired": False,
            }

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
        monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
        allowed_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert allowed_response.status_code == 200, allowed_response.text
        assert "lens-namespace-operator" not in allowed_response.json()["script"]

        async def denied(*_args, **_kwargs):
            return False

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
        denied_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert denied_response.status_code == 200, denied_response.text
        assert "lens-namespace-operator" in denied_response.json()["script"]


def _store_full_subject_rbac_plan(client: TestClient, cluster: registry.Cluster) -> dict:
    """A plan whose storage, lens, gateway and marker RBAC are all separate.

    Every one of the five route branches that needs the detected kubeconfig
    subject (storage, lens, gateway, monitoring, marker) is reachable, so a
    per-branch detection is observable.
    """
    return _store_plan(
        client,
        cluster,
        lensNamespace="lens-control",
        gateway={
            "provider": "gke",
            "namespace": "gateway-data",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "namespaceMode": "existing",
            "purposes": ["model-cache"],
            "readOnly": False,
        },
        handoff={"namespace": "lens-edit"},
    )


def _stub_pool(monkeypatch) -> None:
    from llm_d_lens.deploy import namespace_pool

    async def _pending(_cluster_id: str) -> bool:
        return False

    async def _refresh(*_args, **_kwargs):
        return []

    async def _status(*_args, **_kwargs):
        return {}

    monkeypatch.setattr(cluster_router, "_pool_admin_pending", _pending)
    monkeypatch.setattr(namespace_pool, "refresh_pool", _refresh)
    monkeypatch.setattr(namespace_pool, "pool_status", _status)


def test_permission_remediation_shares_one_subject_detection_across_rbac_branches(monkeypatch):
    """The five subject-consuming RBAC branches share one detection.

    Storage, lens, gateway, monitoring and marker RBAC are all denied, so each
    branch needs the detected kubeconfig subject. The single-flight helper must
    call the detector exactly once, and every branch's rendered RoleBinding must
    carry that ServiceAccount.

    Scope: plan evaluation may detect the subject once more for blocked
    user-owned Secret operations (``_reclassify_admin_granted_secret_operations``).
    This plan has no such operation, so exactly one detection happens here; see
    ``test_permission_remediation_plan_evaluation_detects_the_subject_for_blocked_user_secrets``
    for the two-detection case.
    """
    cluster = registry.create_cluster(
        "subject-detected-once",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    calls = {"count": 0}

    async def subject(_cluster_id):
        calls["count"] += 1
        return {
            "kind": "ServiceAccount",
            "name": "lens-edit",
            "namespace": "lens-edit",
            "subject": "system:serviceaccount:lens-edit:lens-edit",
            "source": "self_subject_review",
            "overrideRequired": False,
        }

    async def denied(*_args, **_kwargs):
        return False

    async def no_record(*_args, **_kwargs):
        return {}

    _stub_pool(monkeypatch)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "check_storage_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)

    with TestClient(app) as client:
        stored = _store_full_subject_rbac_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, admin_ids=("gateway.manifests",)))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert calls["count"] == 1
    script = response.json()["script"]
    assert "lens-namespace-operator" in script
    assert "lens-gateway-operator" in script
    assert "lens-storage-operator" in script
    assert "lens-marker-reader-" in script
    # Role names alone survive a degraded subject: the renderer still emits each
    # Role and only warns when there is no binding to build. Assert the bindings
    # instead, so a subject that degrades to "unknown" for any awaiter after the
    # first fails here rather than shipping Roles the user cannot use.
    expected_subjects = [{"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}]
    documents = _decoded_script_documents(script)
    for role_prefix in (
        "lens-namespace-operator",
        "lens-gateway-operator-",
        "lens-storage-operator",
        "lens-marker-reader-",
    ):
        bindings = [
            document
            for document in documents
            if document.get("kind") == "RoleBinding" and document["metadata"]["name"].startswith(role_prefix)
        ]
        assert len(bindings) == 1, (role_prefix, bindings)
        assert bindings[0]["subjects"] == expected_subjects, (role_prefix, bindings[0]["subjects"])


def test_permission_remediation_plan_evaluation_detects_the_subject_for_blocked_user_secrets(monkeypatch):
    """A blocked user-owned Secret adds one detection inside plan evaluation.

    ``_reclassify_admin_granted_secret_operations`` reads the kubeconfig subject
    to decide whether the administrator's lens role can cover the blocked Secret
    (``evaluator.user_secret_awaiting_admin``); that read happens before the
    route's single-flight helper exists, so such a request detects the subject
    twice: once in plan evaluation and once for the five RBAC branches. Pinning
    the total keeps both reads honest instead of claiming a single detection the
    route cannot deliver.
    """
    cluster = registry.create_cluster(
        "subject-blocked-user-secret",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    calls = {"count": 0}

    async def subject(_cluster_id):
        calls["count"] += 1
        return {
            "kind": "ServiceAccount",
            "name": "lens-edit",
            "namespace": "lens-edit",
            "subject": "system:serviceaccount:lens-edit:lens-edit",
            "source": "self_subject_review",
            "overrideRequired": False,
        }

    async def denied(*_args, **_kwargs):
        return False

    async def no_record(*_args, **_kwargs):
        return {}

    _stub_pool(monkeypatch)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "check_storage_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)

    with TestClient(app) as client:
        stored = _store_full_subject_rbac_plan(client, cluster)
        lens_namespace = stored["plan"]["lensNamespace"]
        report = _operation_report(stored, admin_ids=("gateway.manifests",))
        blocked_secret = {
            "id": "cache.hf-secret",
            "executor": "user",
            "userOwnedSecrets": [{"name": "hf-token", "namespace": lens_namespace}],
            "missing": [
                {
                    "verb": "get",
                    "apiGroups": [""],
                    "resources": ["secrets"],
                    "scope": "namespace",
                    "namespace": lens_namespace,
                }
            ],
        }
        _mock_operation_report(
            monkeypatch,
            report.model_copy(update={"blocked_operations": [blocked_secret]}),
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert calls["count"] == 2
    documents = _decoded_script_documents(response.json()["script"])
    lens_binding = next(
        document
        for document in documents
        if document.get("kind") == "RoleBinding" and document["metadata"]["name"].startswith("lens-namespace-operator")
    )
    assert lens_binding["subjects"] == [{"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}]


def test_permission_remediation_subject_failure_keeps_each_site_fallback(monkeypatch):
    """A failed shared detection still degrades every branch identically.

    Pins two things: the failed task is awaited once (single-flight even on
    failure) and every later awaiter receives the re-raised exception, so it
    reaches its own literal unknown-subject fallback. The resulting script is
    byte-identical to one built from an explicitly unknown subject.
    """
    cluster = registry.create_cluster(
        "subject-failure-fallback",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    calls = {"count": 0}

    async def raising(_cluster_id):
        calls["count"] += 1
        raise RuntimeError("whoami unavailable")

    async def explicit_unknown(_cluster_id):
        return {
            "kind": "unknown",
            "name": None,
            "namespace": None,
            "subject": None,
            "source": "none",
            "overrideRequired": True,
        }

    async def denied(*_args, **_kwargs):
        return False

    async def no_record(*_args, **_kwargs):
        return {}

    _stub_pool(monkeypatch)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "check_storage_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", raising)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)

    with TestClient(app) as client:
        stored = _store_full_subject_rbac_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored, admin_ids=("gateway.manifests",)))
        failing = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert failing.status_code == 200, failing.text

        monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", explicit_unknown)
        explicit = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert explicit.status_code == 200, explicit.text

    assert calls["count"] == 1
    assert failing.json()["script"] == explicit.json()["script"]


def test_permission_remediation_reads_the_admin_record_once(monkeypatch):
    """The route reuses the record states ``_plan_evaluation`` already loaded.

    Before this optimisation the endpoint read the live record a second time.
    Counting the loader pins one read per request and the response is unchanged.
    """
    cluster = _cluster("record-single-read")
    calls = {"count": 0}

    async def counting_record(*_args, **_kwargs):
        calls["count"] += 1
        return {}

    _stub_pool(monkeypatch)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", counting_record)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        _mock_operation_report(monkeypatch, _operation_report(stored))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")

    assert response.status_code == 200, response.text
    assert calls["count"] == 1
    body = response.json()
    assert body["adminOperations"] == ["gateway.namespace", "gateway.manifests"]
    assert "write_marker complete" in body["script"]


@pytest.mark.asyncio
async def test_plan_evaluation_returns_the_record_states_it_loaded(monkeypatch):
    """Pins the five-value contract every caller unpacks.

    Callers unpack ``record_states`` instead of reading the record again; a
    four-value return (or a non-dict fifth value) must fail here loudly rather
    than silently re-reading or degrading.
    """
    cluster = _cluster("plan-evaluation-shape")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
    state = guard.load_plan(cluster.id)
    assert state is not None
    _mock_operation_report(monkeypatch, _operation_report(stored))

    async def record(*_args, **_kwargs):
        return {"gateway.manifests": "done"}

    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", record)

    result = await cluster_router._plan_evaluation(cluster, state, force=True)
    assert len(result) == 5
    assert result[-1] == {"gateway.manifests": "done"}


def test_monitoring_rbac_reclassifies_denied_lens_ops_and_renders_namespaced_roles(monkeypatch):
    from llm_d_lens.cluster.remediation import monitoring_operator_role_name

    cluster = _cluster("monitoring-rbac-reclass")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            monitoring={
                "mode": "managed",
                "namespace": "monitoring",
                "grafanaNamespace": "grafana-obs",
            },
        )
        lens_namespace = stored["plan"]["lensNamespace"]
        monitoring_missing = [
            {
                "verb": "get",
                "apiGroup": "",
                "resource": "services",
                "scope": "namespace",
                "namespace": "monitoring",
                "operationId": "monitoring.verify",
            },
            {
                "verb": "create",
                "apiGroup": "",
                "resource": "pods",
                "subresource": "portforward",
                "scope": "namespace",
                "namespace": "monitoring",
                "operationId": "monitoring.verify",
            },
            {
                "verb": "create",
                "apiGroup": "",
                "resource": "configmaps",
                "scope": "namespace",
                "namespace": lens_namespace,
                "operationId": "monitoring.dashboards",
            },
        ]
        _mock_operation_report(
            monkeypatch,
            OperationReport(
                plan_hash=stored["planHash"],
                plan_version=stored["planVersion"],
                status="blocked",
                sufficient=False,
                checked_at=datetime(2026, 1, 1, tzinfo=UTC),
                user_operations=[],
                admin_operations=[],
                lens_operations=[],
                blocked_operations=[
                    {
                        "id": "monitoring.verify",
                        "executor": "lens",
                        "missing": monitoring_missing[:2],
                    },
                    {
                        "id": "monitoring.dashboards",
                        "executor": "lens",
                        "missing": monitoring_missing[2:],
                    },
                ],
                missing=monitoring_missing,
                marker={"namespace": "default", "name": "marker", "status": "missing", "verified": False},
            ),
        )

        checked = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert checked.status_code == 200, checked.text
        body = checked.json()
        assert body["status"] == "admin_required"
        assert body["blockedOperations"] == []
        admin_ids = {entry["id"] for entry in body["adminOperations"]}
        assert {"monitoring.rbac", "lens-namespace.rbac"} <= admin_ids
        lens_ids = {entry["id"] for entry in body["lensOperations"]}
        assert {"monitoring.verify", "monitoring.dashboards"} <= lens_ids

        async def denied(*_args, **_kwargs):
            return False

        async def subject(_cluster_id):
            return {
                "kind": "ServiceAccount",
                "name": "lens-edit",
                "namespace": "lens-edit",
                "subject": "system:serviceaccount:lens-edit:lens-edit",
                "source": "self_subject_review",
                "overrideRequired": False,
            }

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
        monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        script = remediation.json()["script"]
        role_name = monitoring_operator_role_name(cluster.id, lens_namespace=lens_namespace)
        assert "lens-monitoring-operator" in script
        assert f"lens namespace RBAC: {role_name} in monitoring" in script
        assert f"lens namespace RBAC: {role_name} in grafana-obs" in script
        assert "append_done monitoring.rbac" in script
        assert "append_done lens-namespace.rbac" in script


def test_permission_check_classifies_cache_hf_secret_as_user_when_lens_role_allows(monkeypatch):
    class _AllowedRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound): configmaps not found")
            if tuple(argv[:3]) == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            body = json.loads(input)
            answered = [
                {
                    "apiVersion": "authorization.k8s.io/v1",
                    "kind": "SelfSubjectAccessReview",
                    "spec": item["spec"],
                    "status": {"allowed": True},
                }
                for item in body["items"]
            ]
            return CommandResult(
                tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), ""
            )

    runner = _AllowedRunner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cluster_id: runner)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cluster_id: None)
    cluster = _cluster("lens-role-allows")
    with TestClient(app) as client:
        _store_plan(client, cluster)
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
    assert response.status_code == 200, response.text
    body = response.json()
    user_ids = [entry["id"] for entry in body["userOperations"]]
    blocked_ids = [entry["id"] for entry in body["blockedOperations"]]
    assert "cache.hf-secret" in user_ids
    assert "cache.hf-secret" not in blocked_ids


def _decoded_script_documents(script: str) -> list[dict]:
    import base64
    import re

    import yaml

    documents = []
    for block in re.findall(r"LENS_BASE64_[A-Z0-9]+'\n(.+?)\nLENS_BASE64_", script, re.S):
        documents.extend(doc for doc in yaml.safe_load_all(base64.b64decode(block).decode()) if doc)
    return documents


def test_permission_remediation_grants_read_on_the_handoff_marker_in_the_lens_namespace(monkeypatch):
    cluster = _cluster("marker-read-grant")
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        lens_namespace = stored["plan"]["lensNamespace"]
        marker_name = f"lens-admin-handoff-{stored['planHash'][:16]}"
        _mock_operation_report(monkeypatch, _operation_report(stored, admin_ids=("gateway.manifests",)))

        async def denied(*_args, **_kwargs):
            return False

        async def subject(_cluster_id):
            return {
                "kind": "ServiceAccount",
                "name": "lens-edit",
                "namespace": "lens-edit",
                "subject": "system:serviceaccount:lens-edit:lens-edit",
                "source": "self_subject_review",
                "overrideRequired": False,
            }

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
        monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)

        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["marker"]["namespace"] == lens_namespace
        documents = _decoded_script_documents(body["script"])
        role = next(
            doc
            for doc in documents
            if doc.get("kind") == "Role"
            and doc["metadata"]["name"].startswith("lens-namespace-operator")
            and doc["metadata"]["namespace"] == lens_namespace
        )
        marker_rule = next(
            rule
            for rule in role["rules"]
            if rule["resources"] == ["configmaps"] and "lens-admin-verification" in (rule.get("resourceNames") or [])
        )
        assert marker_rule["verbs"] == ["get"]
        assert "lens-admin-verification" in marker_rule["resourceNames"]
        binding = next(
            doc
            for doc in documents
            if doc.get("kind") == "RoleBinding"
            and doc["metadata"]["name"].startswith("lens-namespace-operator")
            and doc["metadata"]["namespace"] == lens_namespace
        )
        assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "lens-edit", "namespace": "lens-edit"}]

        # A plan change regenerates the marker name and its name-scoped grant.
        updated = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(spec={"replicas": 2}),
            headers={"If-Match": stored["planHash"]},
        )
        assert updated.status_code == 200, updated.text
        updated_body = updated.json()
        new_marker = f"lens-admin-handoff-{updated_body['planHash'][:16]}"
        assert new_marker != marker_name
        _mock_operation_report(monkeypatch, _operation_report(updated_body))
        new_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert new_response.status_code == 200, new_response.text
        new_documents = _decoded_script_documents(new_response.json()["script"])
        new_role = next(
            doc
            for doc in new_documents
            if doc.get("kind") == "Role" and doc["metadata"]["name"].startswith("lens-namespace-operator")
        )
        # The namespace Role grants the stable verification record, not the
        # per-plan marker, so a plan change does not require a new Role.
        new_marker_rule = next(
            rule
            for rule in new_role["rules"]
            if rule["resources"] == ["configmaps"] and "lens-admin-verification" in (rule.get("resourceNames") or [])
        )
        assert "lens-admin-verification" in new_marker_rule["resourceNames"]


@pytest.mark.asyncio
async def test_handoff_marker_read_denied_until_the_granted_role_is_applied():
    from llm_d_lens.cluster import evaluator

    class _MarkerReadRunner:
        def __init__(self) -> None:
            self.granted = False
            self.marker = {
                "planHash": "plan-hash",
                "status": "complete",
                "operations": "gateway.namespace,gateway.manifests",
            }

        async def run(self, argv, *, input=None, **_kwargs):  # noqa: A002
            if tuple(argv[:3]) == ("kubectl", "get", "configmap"):
                if not self.granted:
                    return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): configmaps is forbidden")
                return CommandResult(tuple(argv), 0, json.dumps({"data": self.marker}), "")
            raise AssertionError(f"unexpected command: {argv}")

    runner = _MarkerReadRunner()
    denied = await evaluator._read_marker(
        runner=runner,
        cluster_id=CLUSTER_ID,
        handoff_namespace="lens-system-marker",
        plan_hash="plan-hash",
        kubeconfig_path=None,
        required_operation_ids=("gateway.namespace", "gateway.manifests"),
    )
    assert denied["status"] == "unconfirmed"
    assert denied["verified"] is False

    runner.granted = True
    allowed = await evaluator._read_marker(
        runner=runner,
        cluster_id=CLUSTER_ID,
        handoff_namespace="lens-system-marker",
        plan_hash="plan-hash",
        kubeconfig_path=None,
        required_operation_ids=("gateway.namespace", "gateway.manifests"),
    )
    assert allowed["status"] == "complete"
    assert allowed["verified"] is True


def test_marker_reader_roles_are_per_cluster_and_only_in_the_marker_namespace(monkeypatch):
    async def denied(*_args, **_kwargs):
        return False

    async def subject(_cluster_id):
        return {
            "kind": "ServiceAccount",
            "name": "lens-edit",
            "namespace": "lens-edit",
            "subject": "system:serviceaccount:lens-edit:lens-edit",
            "source": "self_subject_review",
            "overrideRequired": False,
        }

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)

    clusters = [
        registry.create_cluster(
            name,
            "",
            _kubeconfig_with_namespace("lens-edit"),
            draft=True,
        )
        for name in ("marker-shared-a", "marker-shared-b")
    ]
    with TestClient(app) as client:
        roles: list[tuple[str, str, list[str]]] = []
        for cluster in clusters:
            stored = _store_plan(client, cluster, handoff={"namespace": "lens-edit"})
            marker = f"lens-admin-handoff-{stored['planHash'][:16]}"
            _mock_operation_report(monkeypatch, _operation_report(stored))
            response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
            assert response.status_code == 200, response.text
            documents = _decoded_script_documents(response.json()["script"])
            marker_role = next(
                doc
                for doc in documents
                if doc.get("kind") == "Role" and doc["metadata"]["name"].startswith("lens-marker-reader-")
            )
            assert marker_role["metadata"]["namespace"] == "lens-edit"
            marker_rule = next(
                rule
                for rule in marker_role["rules"]
                if rule["resources"] == ["configmaps"] and rule.get("resourceNames")
            )
            assert marker in marker_rule["resourceNames"]
            lens_role = next(
                doc
                for doc in documents
                if doc.get("kind") == "Role"
                and doc["metadata"]["name"].startswith("lens-namespace-operator")
                and doc["metadata"]["namespace"] == stored["plan"]["lensNamespace"]
            )
            assert not any(marker in (rule.get("resourceNames") or []) for rule in lens_role["rules"])
            roles.append((marker_role["metadata"]["name"], marker, marker_rule["resourceNames"]))
        assert roles[0][0] != roles[1][0]
        assert roles[0][0].endswith(clusters[0].id[:8].lower())
        assert roles[1][0].endswith(clusters[1].id[:8].lower())


def test_marker_in_the_lens_namespace_uses_a_marker_reader_role(monkeypatch):
    async def denied(*_args, **_kwargs):
        return False

    async def subject(_cluster_id):
        return {
            "kind": "ServiceAccount",
            "name": "lens-edit",
            "namespace": "lens-edit",
            "subject": "system:serviceaccount:lens-edit:lens-edit",
            "source": "self_subject_review",
            "overrideRequired": False,
        }

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
    cluster = registry.create_cluster(
        "marker-same-ns",
        "",
        _kubeconfig_with_namespace("lens-same"),
        draft=True,
        lens_namespace="lens-same",
    )
    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        marker = f"lens-admin-handoff-{stored['planHash'][:16]}"
        _mock_operation_report(monkeypatch, _operation_report(stored))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert response.status_code == 200, response.text
    documents = _decoded_script_documents(response.json()["script"])
    marker_reader = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"].startswith("lens-marker-reader-")
        and doc["metadata"]["namespace"] == "lens-same"
    )
    marker_rule = next(
        rule
        for rule in marker_reader["rules"]
        if rule["resources"] == ["configmaps"] and marker in (rule.get("resourceNames") or [])
    )
    assert marker in marker_rule["resourceNames"]
    lens_role = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"].startswith("lens-namespace-operator")
        and doc["metadata"]["namespace"] == "lens-same"
    )
    assert not any(marker in (rule.get("resourceNames") or []) for rule in lens_role["rules"])
    assert any(
        rule["resources"] == ["configmaps"] and "lens-admin-verification" in (rule.get("resourceNames") or [])
        for rule in lens_role["rules"]
    )


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_awaiting_admin_secret_does_not_add_the_rbac_step_without_an_ssar_failure(monkeypatch):
    from types import SimpleNamespace

    cluster = _cluster("no-admin-grant")
    state = SimpleNamespace(plan=SimpleNamespace(lens_namespace="lens-no-admin"))
    report = OperationReport(
        plan_hash="plan-hash",
        plan_version=1,
        status="blocked",
        sufficient=False,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[
            {
                "id": "cache.hf-secret",
                "executor": "user",
                "userOwnedSecrets": ["hf-token-1"],
                "missing": [
                    {
                        "verb": "create",
                        "apiGroup": "",
                        "resource": "secrets",
                        "scope": "namespace",
                        "namespace": "lens-no-admin",
                    }
                ],
            }
        ],
        missing=[],
        marker={},
    )

    async def subject(_cluster_id):
        return {
            "kind": "ServiceAccount",
            "name": "lens-edit",
            "namespace": "lens-edit",
            "subject": "system:serviceaccount:lens-edit:lens-edit",
            "source": "self_subject_review",
            "overrideRequired": False,
        }

    monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)
    updated = await cluster_router._reclassify_admin_granted_secret_operations(cluster, state, report)
    assert updated.status == "admin_required"
    assert updated.blocked_operations == []
    assert updated.user_operations[0]["id"] == "cache.hf-secret"
    assert updated.user_operations[0]["awaitingAdmin"] is True
    assert updated.admin_operations == []


def test_verified_marker_without_the_grant_blocks_an_awaiting_admin_operation():
    report = OperationReport(
        plan_hash="plan-hash",
        plan_version=1,
        status="ready",
        sufficient=True,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[
            {
                "id": "cache.hf-secret",
                "executor": "user",
                "awaitingAdmin": True,
                "userOwnedSecrets": ["hf-token-1"],
                "missing": [{"verb": "create", "resource": "secrets", "scope": "namespace", "namespace": "lens-x"}],
            }
        ],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[],
        missing=[],
        marker={"verified": True, "status": "complete", "operations": []},
    )
    updated = cluster_router._block_awaiting_admin_after_verified_marker(report)
    assert updated.status == "blocked"
    assert updated.sufficient is False
    assert updated.user_operations == []
    assert updated.blocked_operations[0]["id"] == "cache.hf-secret"
    assert updated.blocked_operations[0]["blockedReason"] == "admin_grant_missing"
    with pytest.raises(guard.GuardError) as excinfo:
        guard.require_operation(report, "cache.hf-secret")
    assert excinfo.value.code == "operation_blocked"
    assert "administrator grant" in excinfo.value.message


def test_reuse_existing_lens_namespace_rbac_only_handoff_makes_hf_secret_runnable(monkeypatch):
    lens_namespace = "lens-reuse"
    cluster = registry.create_cluster(
        "reuse-rbac-only",
        "",
        _kubeconfig_with_namespace(lens_namespace),
        draft=True,
        lens_namespace=lens_namespace,
    )
    hf_name = "lens-hf-token"

    class _Runner:
        def __init__(self) -> None:
            self.rbac = False
            self.marker: dict = {}

        async def run(self, argv, *, input=None, **_kwargs):  # noqa: A002
            cmd = tuple(argv)
            if cmd[:3] == ("kubectl", "get", "configmap"):
                if not self.rbac:
                    return CommandResult(cmd, 1, "", "Error from server (Forbidden): configmaps is forbidden")
                return CommandResult(cmd, 0, json.dumps({"data": self.marker}), "")
            username = "system:serviceaccount:lens-edit:lens-edit"
            if cmd[:3] == ("kubectl", "auth", "whoami"):
                return CommandResult(cmd, 0, json.dumps({"status": {"userInfo": {"username": username}}}), "")
            body = json.loads(input or "{}")
            if body.get("kind") == "SelfSubjectReview":
                return CommandResult(cmd, 0, json.dumps({"status": {"userInfo": {"username": username}}}), "")
            answered = []
            for item in body.get("items", []):
                attrs = item.get("spec", {}).get("resourceAttributes") or {}
                allowed = not (
                    not self.rbac
                    and attrs.get("namespace") == lens_namespace
                    and attrs.get("resource") == "secrets"
                    and attrs.get("name") == hf_name
                )
                answered.append(
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": allowed},
                    }
                )
            return CommandResult(cmd, 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answered}), "")

    runner = _Runner()
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cid: runner)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator.validate_stored_cluster_egress", lambda _cid: None)

    async def lens_allowed(*_args, **_kwargs):
        return runner.rbac

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", lens_allowed)

    with TestClient(app) as client:
        stored = _store_plan(client, cluster)
        runner.marker = {
            "planHash": stored["planHash"],
            "status": "complete",
            "operations": "lens-namespace.rbac",
        }

        pre = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert pre.status_code == 200, pre.text
        pre_body = pre.json()
        assert pre_body["status"] == "admin_required"
        assert pre_body["blockedOperations"] == []
        awaiting = [entry for entry in pre_body["userOperations"] if entry.get("awaitingAdmin")]
        assert [entry["id"] for entry in awaiting] == ["cache.hf-secret"]
        assert [entry["id"] for entry in pre_body["adminOperations"]] == [
            cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID
        ]

        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation.status_code == 200, remediation.text
        script = remediation.json()["script"]
        assert "append_done lens-namespace.rbac" in script
        documents = _decoded_script_documents(script)
        lens_role = next(
            doc
            for doc in documents
            if doc.get("kind") == "Role"
            and doc["metadata"]["name"].startswith("lens-namespace-operator")
            and doc["metadata"]["namespace"] == lens_namespace
        )
        secret_rule = next(
            rule for rule in lens_role["rules"] if rule["resources"] == ["secrets"] and rule.get("resourceNames")
        )
        assert hf_name in secret_rule["resourceNames"]
        marker_rule = next(
            rule
            for rule in lens_role["rules"]
            if rule["resources"] == ["configmaps"] and "lens-admin-verification" in (rule.get("resourceNames") or [])
        )
        assert "lens-admin-verification" in marker_rule["resourceNames"]

        runner.rbac = True
        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        assert cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID in verified.json()["adminOperations"]
        assert execution.operations(cluster.id)[cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID] == "admin_done"

        post = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert post.status_code == 200, post.text
        post_body = post.json()
        assert post_body["status"] == "ready"
        assert post_body["blockedOperations"] == []
        assert post_body["adminOperations"] == []
        assert "cache.hf-secret" in {entry["id"] for entry in post_body["userOperations"]}
        assert all(not entry.get("awaitingAdmin") for entry in post_body["userOperations"])


def test_lens_namespace_is_unique_per_live_cluster_on_the_same_api_server():
    kubeconfig = _kubeconfig_with_namespace("lens-edit")
    other_server = kubeconfig.replace("https://10.0.0.9:6443", "https://10.0.0.10:6443")

    with TestClient(app) as client:
        owner = client.post(
            "/api/cluster/clusters",
            data={"name": "namespace-owner", "lensNamespace": "lens-shared"},
            files={"file": ("kubeconfig.yaml", kubeconfig, "application/yaml")},
        )
        assert owner.status_code == 201, owner.text

        conflict = client.post(
            "/api/cluster/clusters",
            data={"name": "namespace-claim", "lensNamespace": "lens-shared"},
            files={"file": ("kubeconfig.yaml", kubeconfig, "application/yaml")},
        )
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["code"] == "lens_namespace_in_use"
        assert "namespace-owner" in conflict.json()["detail"]

        different_server = client.post(
            "/api/cluster/clusters",
            data={"name": "namespace-other-server", "lensNamespace": "lens-shared"},
            files={"file": ("kubeconfig.yaml", other_server, "application/yaml")},
        )
        assert different_server.status_code == 201, different_server.text

        patched = client.post(
            "/api/cluster/clusters",
            data={"name": "namespace-patch", "lensNamespace": "lens-other"},
            files={"file": ("kubeconfig.yaml", kubeconfig, "application/yaml")},
        )
        assert patched.status_code == 201, patched.text
        cluster_id = patched.json()["cluster"]["id"]

        patch_conflict = client.patch(
            f"/api/cluster/clusters/{cluster_id}",
            json={"lensNamespace": "lens-shared"},
        )
        assert patch_conflict.status_code == 409, patch_conflict.text
        assert patch_conflict.json()["code"] == "lens_namespace_in_use"

        plan_conflict = client.put(
            f"/api/cluster/clusters/{cluster_id}/plan",
            json=_plan_data(lensNamespace="lens-shared"),
        )
        assert plan_conflict.status_code == 409, plan_conflict.text
        assert plan_conflict.json()["code"] == "lens_namespace_in_use"

        deleted = client.delete(f"/api/cluster/clusters/{owner.json()['cluster']['id']}")
        assert deleted.status_code == 204, deleted.text
        reused = client.post(
            "/api/cluster/clusters",
            data={"name": "namespace-reused", "lensNamespace": "lens-shared"},
            files={"file": ("kubeconfig.yaml", kubeconfig, "application/yaml")},
        )
        assert reused.status_code == 201, reused.text


def test_component_detection_uses_authoritative_marker_results_for_unknown_live_detection(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.infrastructure import kubernetes as kubernetes_module

    cluster = _cluster("detection-marker-merge")
    with TestClient(app) as client:
        _store_plan(client, cluster, stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False})
        ClusterDao().mutate_component_detections(
            cluster.id,
            lambda _current: {
                "authoritative": {
                    "lws": {
                        "state": "skipped-existing",
                        "namespace": "lws-system",
                        "version": "v1.0.0",
                        "requiredVersion": "v1.0.0",
                        "source": "admin",
                    }
                }
            },
        )

        async def unknown(_runner, plan, **_kwargs):
            return {
                spec.key: component_detection.ComponentDetection(
                    key=spec.key,
                    title=spec.title,
                    state=component_detection.COMPONENT_STATE_UNKNOWN,
                )
                for spec in component_detection.component_specs(plan)
            }

        async def no_pool(*_args, **_kwargs):
            return None

        monkeypatch.setattr(component_detection, "detect_components", unknown)
        monkeypatch.setattr(kubernetes_module, "scoped_runner", lambda _cluster_id: object())
        monkeypatch.setattr(namespace_pool, "pool_status", no_pool)
        response = client.get(f"/api/cluster/clusters/{cluster.id}/component-detection")

    assert response.status_code == 200, response.text
    lws = next(component for component in response.json()["components"] if component["key"] == "lws")
    assert lws["state"] == component_detection.COMPONENT_STATE_SKIPPED
    assert lws["namespace"] == "lws-system"
    assert lws["version"] == "v1.0.0"


def test_component_detection_reports_outdated_upgrade_and_unverified_skip(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.infrastructure import kubernetes as kubernetes_module

    cluster = _cluster("detection-outdated")
    pinned = {
        "gateways.gateway.networking.k8s.io": "v1.7.0",
        "httproutes.gateway.networking.k8s.io": "v1.7.0",
        "inferencepools.inference.networking.k8s.io": "v1.6.2",
        "inferencemodelrewrites.llm-d.ai": "v1.1.0",
    }
    bundles = {
        "gateway_api": {"version": "v1.6.2", "requiredVersion": "v1.7.0", "status": "older"},
        "gateway_api_inference_extension": {
            "version": "v1.6.2",
            "requiredVersion": "v1.6.2",
            "status": "match",
        },
        "llm_d_router": {"version": "v1.1.0", "requiredVersion": "v1.1.0", "status": "match"},
    }

    async def fake_detect(_runner, _plan, **_kwargs):
        return {
            "gateway.crds": component_detection.ComponentDetection(
                key="gateway.crds",
                title="Pinned Gateway API CRDs",
                state=component_detection.COMPONENT_STATE_OUTDATED,
                namespace="lens-gateway",
                version="v1.6.2",
                metadata={
                    "versionVerified": False,
                    "versionSource": "crd-annotation",
                    "crdVersions": {"gateways.gateway.networking.k8s.io": "v1.6.2"},
                    "requiredCrdVersions": pinned,
                    "bundles": bundles,
                },
            ),
            "stack.crds": component_detection.ComponentDetection(
                key="stack.crds",
                title="Pinned llm-d stack CRDs",
                state=component_detection.COMPONENT_STATE_SKIPPED,
                namespace="lens-gateway",
                metadata={
                    "versionVerified": False,
                    "versionSource": "api-discovery",
                    "requiredCrdVersions": pinned,
                    "bundles": {name: {**info, "status": "unverified"} for name, info in bundles.items()},
                },
            ),
        }

    async def no_pool(*_args, **_kwargs):
        return None

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record", fake_detect)
    monkeypatch.setattr(kubernetes_module, "scoped_runner", lambda _cluster_id: object())
    monkeypatch.setattr(namespace_pool, "pool_status", no_pool)
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={"provider": "istio", "name": "lens-gateway"},
            stack={"lwsEnabled": False, "crdsEnabled": True, "imagePrepullEnabled": False},
        )
        response = client.get(f"/api/cluster/clusters/{cluster.id}/component-detection")

    assert response.status_code == 200, response.text
    body = response.json()
    components = {component["key"]: component for component in body["components"]}
    outdated = components["gateway.crds"]
    assert outdated["state"] == "outdated"
    assert outdated["action"] == "upgrade"
    assert outdated["metadata"]["versionVerified"] is False
    assert outdated["metadata"]["requiredCrdVersions"] == pinned
    assert outdated["metadata"]["bundles"]["gateway_api"]["status"] == "older"
    assert "gateway.crds" in body["install"]
    unverified = components["stack.crds"]
    assert unverified["state"] == "skipped-existing"
    assert unverified["action"] == "skip"
    assert unverified["metadata"]["versionVerified"] is False
    assert unverified["metadata"]["versionSource"] == "api-discovery"
    assert "stack.crds" in body["skipped"]
    assert body["errors"] == []
    assert body["adminRequired"] == []


def test_cluster_crds_endpoint_is_unchanged(monkeypatch):
    from llm_d_lens.cluster import gateway_crds

    expected = {
        "gateway_api": "ready",
        "gateway_api_inference_extension": "unknown",
        "llm_d_router": "missing",
    }

    async def fake_status(_cluster_id):
        return dict(expected)

    monkeypatch.setattr(gateway_crds, "gateway_crds_status", fake_status)
    cluster = _cluster("crds-endpoint")
    with TestClient(app) as client:
        response = client.get(f"/api/cluster/clusters/{cluster.id}/crds")

    assert response.status_code == 200, response.text
    assert response.json() == expected


def test_inspect_lens_namespace_suggests_reuse_defaults(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-josh-1"
    cluster = _cluster("inspect-reuse")
    marker_data = {
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
        f"namespace.{namespace.replace('-', '_')}.name": namespace,
        "component.gateway.crds.key": "gateway.crds",
        "component.gateway.crds.namespace": namespace,
        "component.gateway.crds.state": "skipped-existing",
        "component.accelerator-intel-dra.key": "accelerator:intel:dra",
        "component.accelerator-intel-dra.namespace": "intel-gpu-resource-driver-canary",
        "component.accelerator-intel-dra.state": "skipped-existing",
        "component.monitoring.key": "monitoring",
        "component.monitoring.namespace": "monitoring",
        "component.monitoring.state": "skipped-existing",
        "component.monitoring.grafana.key": "monitoring.grafana",
        "component.monitoring.grafana.namespace": "monitoring",
        "component.monitoring.grafana.state": "skipped-existing",
        "component.lws.key": "lws",
        "component.lws.namespace": "lws-system",
        "component.lws.state": "skipped-existing",
        "component.lws.crds.key": "lws.crds",
        "component.lws.crds.namespace": namespace,
        "component.lws.crds.state": "skipped-existing",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:2] == ["kubectl", "get"]:
                resource = argv[2]
                if resource == "namespace":
                    return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
                if resource.startswith("gateways.gateway.networking.k8s.io"):
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps(
                            {
                                "items": [
                                    {
                                        "metadata": {"name": "lens-inference-gateway", "namespace": namespace},
                                        "spec": {"gatewayClassName": "istio"},
                                        "status": {"conditions": [{"type": "Programmed", "status": "True"}]},
                                    }
                                ]
                            }
                        ),
                        "",
                    )
                if resource == "gatewayclass":
                    return CommandResult(
                        tuple(argv), 0, json.dumps({"spec": {"controllerName": "istio.io/gateway-controller"}}), ""
                    )
                if resource == "persistentvolumeclaims":
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps(
                            {
                                "items": [
                                    {
                                        "metadata": {
                                            "name": "prism-storage-storage-07754e68",
                                            "labels": {"prism.ai/storage-volume-id": "storage-07754e68"},
                                        },
                                        "spec": {
                                            "volumeName": "prism-storage-storage-07754e68",
                                            "accessModes": ["ReadWriteMany"],
                                            "resources": {"requests": {"storage": "50Gi"}},
                                        },
                                        "status": {"capacity": {"storage": "50Gi"}},
                                    }
                                ]
                            }
                        ),
                        "",
                    )
                if resource == "pv":
                    return CommandResult(tuple(argv), 1, "", "Forbidden")
                if resource == "secrets":
                    return CommandResult(tuple(argv), 1, "", "Forbidden")
                if resource == "secret":
                    name = argv[3] if len(argv) > 3 else ""
                    if name == "hf-token-2651f5a3":
                        return CommandResult(tuple(argv), 0, json.dumps({"data": {"HF_TOKEN": "aGVsbG8="}}), "")
                    return CommandResult(tuple(argv), 1, "", "NotFound")
                if resource == "configmaps":
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps(
                            {
                                "items": [
                                    {
                                        "metadata": {"name": "lens-admin-handoff-5b45111ca5dc6e9b"},
                                        "data": marker_data,
                                    }
                                ]
                            }
                        ),
                        "",
                    )
                if resource == "configmap":
                    return CommandResult(tuple(argv), 1, "", "NotFound")
            if argv[:2] == ["kubectl", "create"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "status": {
                                "resourceRules": [
                                    {
                                        "verbs": ["get", "patch"],
                                        "resources": ["secrets"],
                                        "apiGroups": [""],
                                        "resourceNames": ["hf-token-2651f5a3"],
                                    }
                                ]
                            }
                        }
                    ),
                    "",
                )
            return CommandResult(tuple(argv), 1, "", "NotFound")

    runner = Runner()
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: runner)

    async def fake_detect(_runner, _plan, **_kwargs):
        return (
            {
                "gateway.crds": component_detection.ComponentDetection(
                    key="gateway.crds",
                    title="Pinned Gateway API CRDs",
                    state=component_detection.COMPONENT_STATE_SKIPPED,
                    namespace=namespace,
                    metadata={
                        "source": "legacy-marker",
                        "verifiedAt": "2026-02-01T00:00:00Z",
                        "versionVerified": False,
                        "versionSource": "api-discovery",
                        "requiredCrdVersions": {"gateways.gateway.networking.k8s.io": "v1.7.0"},
                        "bundles": {
                            "gateway_api": {
                                "version": None,
                                "requiredVersion": "v1.7.0",
                                "status": "unverified",
                            }
                        },
                    },
                ),
                "monitoring": component_detection.ComponentDetection(
                    key="monitoring",
                    title="Cluster monitoring stack",
                    state=component_detection.COMPONENT_STATE_SKIPPED,
                    namespace="monitoring",
                    metadata={"source": "legacy-marker", "verifiedAt": "2026-02-01T00:00:00Z"},
                ),
            },
            marker_data,
        )

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["exists"] is True
    assert body["evidenceSource"] == "legacy-marker"
    assert body["verifiedAt"] == "2026-02-01T00:00:00Z"
    assert body["suggestions"]["gateway"]["provider"] == "istio"
    assert body["suggestions"]["gateway"]["name"] == "lens-inference-gateway"
    assert body["suggestions"]["storage"]["adoptExisting"]["pvcName"] == "prism-storage-storage-07754e68"
    # The suggestion reports only the claim's own 50Gi; a claim that reports no
    # size now leaves this key null instead of asserting the nominal 100Gi.
    assert body["suggestions"]["storage"]["adoptExisting"]["capacity"] == "50Gi"
    assert body["suggestions"]["hfTokenSecret"]["tokenSource"] == "existing-secret:hf-token-2651f5a3"
    assert body["suggestions"]["accelerators"] == [{"vendor": "intel", "mode": "dra"}]
    # Monitoring is suggested only because detection proved the stack exists.
    assert body["suggestions"]["monitoring"] == {
        "mode": "existing",
        "namespace": "monitoring",
        "grafanaNamespace": "monitoring",
    }
    assert body["monitoring"] == body["suggestions"]["monitoring"]
    # Exporter management stays enabled so the accelerator inventory keeps
    # its Prometheus-derived metrics.
    assert body["suggestions"]["installAcceleratorExporters"] is True
    # The namespace has neither ext_authz nor the image puller, so the reuse
    # plan must not reintroduce those administrator-only installs.
    assert body["suggestions"]["gateway"]["authzPresent"] is False
    assert "authzHost" not in body["suggestions"]["gateway"]
    assert body["suggestions"]["imagePrepullEnabled"] is False
    assert body["components"][0]["source"] == "legacy-marker"
    gateway_crds_component = next(component for component in body["components"] if component["key"] == "gateway.crds")
    assert gateway_crds_component["action"] == "skip"
    assert gateway_crds_component["source"] == "legacy-marker"
    assert gateway_crds_component["metadata"]["source"] == "legacy-marker"
    assert gateway_crds_component["metadata"]["versionVerified"] is False
    assert gateway_crds_component["metadata"]["versionSource"] == "api-discovery"
    assert gateway_crds_component["metadata"]["bundles"]["gateway_api"]["status"] == "unverified"


def test_inspect_suggestion_keeps_an_unreported_capacity_out_of_the_adopt_block(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-no-capacity"
    cluster = _cluster("inspect-no-capacity")
    pvc_name = "prism-storage-storage-07754e68"

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": pvc_name,
                                        "labels": {"prism.ai/storage-volume-id": "storage-07754e68"},
                                        "annotations": {
                                            "prism.ai/storage-source-kind": "local-disk",
                                            "prism.ai/storage-source-host-path": "/mnt/data/huggingface-cache",
                                        },
                                    },
                                    "spec": {
                                        "volumeName": pvc_name,
                                        "accessModes": ["ReadWriteMany"],
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, None)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["storage"]["capacity"] is None
    adopt = body["suggestions"]["storage"]["adoptExisting"]
    # The claim reports no size, so the adopt block reports none. The probe
    # plan still carries the nominal 100Gi as its applied ``storage.capacity``
    # because normalization requires a size for every non-``none`` kind, so
    # the endpoint keeps returning 200.
    assert adopt["capacity"] is None


def test_inspect_without_monitoring_evidence_suggests_no_existing_stack(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-no-monitoring"
    cluster = _cluster("inspect-no-monitoring")

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, plan, **_kwargs):
        # Live detection found no stack in the candidate namespace and there is
        # no administrator record proving one.
        return (
            {
                "monitoring": component_detection.ComponentDetection(
                    key="monitoring",
                    title="Cluster monitoring stack",
                    state=component_detection.COMPONENT_STATE_ABSENT,
                    namespace=plan.monitoring.namespace,
                )
            },
            None,
        )

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["exists"] is True
    assert "monitoring" not in body["suggestions"]
    assert body["monitoring"] is None


def test_inspect_detects_authz_and_image_prepull_presence(monkeypatch):
    import importlib

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    namespace = "lens-system-present"
    cluster = _cluster("inspect-present")
    monkeypatch.setattr(cluster_router, "local_host_addresses", lambda: ["10.0.0.5"])

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "service"] and argv[3] == "lens-authz":
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": "lens-authz"}}), "")
            if argv[:3] == ["kubectl", "get", "daemonset"] and argv[3] == "lens-image-puller":
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": "lens-image-puller"}}), "")
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, None)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    suggestions = response.json()["suggestions"]
    assert suggestions["gateway"]["authzPresent"] is True
    assert suggestions["gateway"]["authzHost"] == "10.0.0.5"
    assert suggestions["imagePrepullEnabled"] is True


def _unverifiable_presence_runner(namespace):
    from llm_d_lens.infrastructure.process import CommandResult

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "serviceaccount"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": "default"}}), "")
            # The edit identity cannot read the namespace or the objects under
            # test; this is neither evidence of presence nor of absence.
            return CommandResult(tuple(argv), 1, "", "Forbidden")

    return Runner()


def test_inspect_marks_unreadable_authz_and_prepull_as_unverifiable(monkeypatch):
    import importlib

    from llm_d_lens.cluster import component_detection

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    namespace = "lens-system-unreadable"
    cluster = _cluster("inspect-unreadable")
    monkeypatch.setattr(cluster_router, "local_host_addresses", lambda: ["10.0.0.5"])

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, None)

    monkeypatch.setattr(
        "llm_d_lens.infrastructure.kubernetes.scoped_runner",
        lambda _cid: _unverifiable_presence_runner(namespace),
    )
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    suggestions = body["suggestions"]
    assert suggestions["gateway"]["authzPresent"] is None
    assert "authzHost" not in suggestions["gateway"]
    assert suggestions["imagePrepullEnabled"] is None
    assert any("cannot verify" in warning for warning in body["warnings"])


def test_inspect_falls_back_to_the_admin_record_when_live_reads_are_forbidden(monkeypatch):
    import importlib

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    namespace = "lens-system-record-fallback"
    cluster = _cluster("inspect-record-fallback")
    monkeypatch.setattr(cluster_router, "local_host_addresses", lambda: ["10.0.0.5"])
    record = {
        "status": "complete",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "skipped-existing",
        "component.images.prepull.key": "images.prepull",
        "component.images.prepull.state": "skipped-existing",
        f"namespace.{namespace}.name": namespace,
        f"namespace.{namespace}.createdByLens": "true",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "serviceaccount"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": "default"}}), "")
            if argv[:4] == ["kubectl", "get", "configmap", "lens-admin-verification"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            return CommandResult(tuple(argv), 1, "", "Forbidden")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, record)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    suggestions = response.json()["suggestions"]
    assert suggestions["gateway"]["authzPresent"] is True
    assert suggestions["imagePrepullEnabled"] is True


def test_inspect_reads_storage_source_from_pvc_annotations(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-annotated"
    cluster = _cluster("inspect-annotated")
    pvc_name = "prism-storage-storage-07754e68"
    annotations = {
        "prism.ai/storage-source-kind": "local-disk",
        "prism.ai/storage-source-host-path": "/mnt/data/huggingface-cache",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": pvc_name,
                                        "labels": {"prism.ai/storage-volume-id": "storage-07754e68"},
                                        "annotations": annotations,
                                    },
                                    "spec": {
                                        "volumeName": "prism-storage-storage-07754e68",
                                        "accessModes": ["ReadWriteMany"],
                                        "resources": {"requests": {"storage": "50Gi"}},
                                    },
                                    "status": {"capacity": {"storage": "50Gi"}},
                                }
                            ]
                        }
                    ),
                    "",
                )
            # The edit identity may not read cluster-scoped PVs.
            if argv[:3] == ["kubectl", "get", "pv"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, None)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["storage"]["pvcName"] == pvc_name
    assert body["storage"]["kind"] == "local-disk"
    assert body["storage"]["hostPath"] == "/mnt/data/huggingface-cache"
    assert body["storage"]["source"] == "pvc-annotation"
    assert body["storage"]["sourceVerified"] is False
    assert body["suggestions"]["storage"]["adoptExisting"]["pvcName"] == pvc_name
    assert body["suggestions"]["storage"]["adoptExisting"]["sourceOrigin"] == "pvc-annotation"
    assert body["suggestions"]["storage"]["adoptExisting"]["sourceVerified"] is False


def test_inspect_reads_storage_source_from_the_admin_record(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-record-source"
    cluster = _cluster("inspect-record-source")
    pvc_name = "prism-storage-storage-record"
    record = {
        "status": "complete",
        "clusterId": cluster.id,
        f"storage.{pvc_name}.pvcName": pvc_name,
        f"storage.{pvc_name}.ownerId": "storage-record",
        f"storage.{pvc_name}.sourceKind": "nfs",
        f"storage.{pvc_name}.nfsServer": "nfs.example.test",
        f"storage.{pvc_name}.nfsPath": "/exports/models",
        f"namespace.{namespace}.name": namespace,
        f"namespace.{namespace}.createdByLens": "true",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": pvc_name,
                                        "labels": {"prism.ai/storage-volume-id": "storage-record"},
                                    },
                                    "spec": {
                                        "volumeName": "prism-storage-storage-record",
                                        "accessModes": ["ReadWriteMany"],
                                        "resources": {"requests": {"storage": "50Gi"}},
                                    },
                                    "status": {"capacity": {"storage": "50Gi"}},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:4] == ["kubectl", "get", "configmap", "lens-admin-verification"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            if argv[:3] == ["kubectl", "get", "pv"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, record)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["evidenceSource"] == "admin-record"
    assert body["storage"]["kind"] == "nfs"
    assert body["storage"]["nfsServer"] == "nfs.example.test"
    assert body["storage"]["nfsPath"] == "/exports/models"
    assert body["storage"]["source"] == "admin-record"


def test_inspect_prefers_the_admin_record_over_a_conflicting_pvc_annotation(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-record-precedence"
    cluster = _cluster("inspect-record-precedence")
    pvc_name = "prism-storage-storage-precedence"
    record = {
        "status": "complete",
        "clusterId": cluster.id,
        f"storage.{pvc_name}.pvcName": pvc_name,
        f"storage.{pvc_name}.ownerId": "storage-precedence",
        f"storage.{pvc_name}.sourceKind": "nfs",
        f"storage.{pvc_name}.nfsServer": "nfs.example.test",
        f"storage.{pvc_name}.nfsPath": "/exports/models",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": pvc_name,
                                        "labels": {"prism.ai/storage-volume-id": "storage-precedence"},
                                        "annotations": {
                                            "prism.ai/storage-source-kind": "local-disk",
                                            "prism.ai/storage-source-host-path": "/spoofed",
                                        },
                                    },
                                    "spec": {"volumeName": "prism-storage-storage-precedence"},
                                    "status": {"capacity": {"storage": "50Gi"}},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:4] == ["kubectl", "get", "configmap", "lens-admin-verification"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            if argv[:3] == ["kubectl", "get", "pv"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, record)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    storage = body["storage"]
    assert storage["source"] == "admin-record"
    assert storage["sourceVerified"] is True
    assert storage["kind"] == "nfs"
    assert storage["nfsServer"] == "nfs.example.test"
    assert "spoofed" not in json.dumps(storage)
    assert body["suggestions"]["storage"]["adoptExisting"]["sourceOrigin"] == "admin-record"
    assert body["suggestions"]["storage"]["adoptExisting"]["sourceVerified"] is True


@pytest.mark.parametrize(
    ("cluster_id_override", "storage_owner"),
    [
        ("other-cluster-id", "storage-precedence"),
        (None, "storage-someone-else"),
    ],
)
def test_inspect_rejects_admin_storage_source_without_matching_identity(
    monkeypatch,
    cluster_id_override,
    storage_owner,
):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-system-record-identity"
    cluster = _cluster("inspect-record-identity")
    pvc_name = "prism-storage-storage-precedence"
    record = {
        "status": "complete",
        "clusterId": cluster_id_override or cluster.id,
        f"storage.{pvc_name}.pvcName": pvc_name,
        f"storage.{pvc_name}.ownerId": storage_owner,
        f"storage.{pvc_name}.sourceKind": "nfs",
        f"storage.{pvc_name}.nfsServer": "nfs.example.test",
        f"storage.{pvc_name}.nfsPath": "/exports/models",
    }

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": pvc_name,
                                        "labels": {"prism.ai/storage-volume-id": "storage-precedence"},
                                        "annotations": {
                                            "prism.ai/storage-source-kind": "local-disk",
                                            "prism.ai/storage-source-host-path": "/fallback",
                                        },
                                    },
                                    "spec": {"volumeName": "prism-storage-storage-precedence"},
                                    "status": {"capacity": {"storage": "50Gi"}},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:4] == ["kubectl", "get", "configmap", "lens-admin-verification"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            if argv[:3] == ["kubectl", "get", "pv"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    async def fake_detect(_runner, _plan, **_kwargs):
        return ({}, record)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Runner())
    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    storage = response.json()["storage"]
    assert storage["source"] == "pvc-annotation"
    assert storage["sourceVerified"] is False
    assert storage["kind"] == "local-disk"
    assert "nfs.example.test" not in json.dumps(storage)


def test_inspect_hf_secret_uses_the_recorded_cluster_name_when_listing_is_forbidden(monkeypatch):
    import asyncio

    from llm_d_lens.cluster.router import _inspect_hf_secret
    from llm_d_lens.infrastructure.process import CommandResult

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secret"] and argv[3] == "previous-name":
                return CommandResult(tuple(argv), 0, json.dumps({"data": {"HF_TOKEN": "aGVsbG8="}}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    secret = asyncio.run(_inspect_hf_secret(Runner(), "lens-system-hf", "cluster-hf", recorded_name="previous-name"))
    assert secret == {"name": "previous-name", "namespace": "lens-system-hf", "candidates": ["previous-name"]}


def test_inspect_hf_secret_checks_reused_recorded_names_when_listing_is_forbidden():
    import asyncio

    from llm_d_lens.cluster.router import _inspect_hf_secret
    from llm_d_lens.infrastructure.process import CommandResult

    class Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secret"] and argv[3] == "old-cluster-token":
                return CommandResult(tuple(argv), 0, json.dumps({"data": {"HF_TOKEN": "aGVsbG8="}}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    secret = asyncio.run(
        _inspect_hf_secret(
            Runner(),
            "lens-system-hf",
            "new-cluster",
            recorded_names=["old-cluster-token"],
        )
    )
    assert secret == {
        "name": "old-cluster-token",
        "namespace": "lens-system-hf",
        "candidates": ["old-cluster-token"],
    }


def test_reused_complete_namespace_plan_needs_no_admin_operations(monkeypatch):
    """The target scenario: completed legacy namespace, adopted volume, readable
    HF secret, healthy Gateway/authz and a matching legacy marker -> 0 admin."""
    import importlib
    from datetime import UTC, datetime

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.evaluator import OperationReport

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    monkeypatch.setattr("llm_d_lens.infrastructure.network.hostinfo.current_serving_port", lambda: 3003)
    cluster = _cluster("reuse-zero-admin")

    async def _all_reused(_cluster, state, **_kwargs):
        return {
            spec.key: {"state": component_detection.COMPONENT_STATE_SKIPPED}
            for spec in component_detection.component_specs(state.plan)
        }

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", _all_reused)

    async def _ready_eval(_cluster_id, operations, *, plan_hash, plan_version, **_kwargs):
        lens_ids = tuple(operation.id for operation in operations if operation.executor == "lens")
        return OperationReport(
            plan_hash=plan_hash,
            plan_version=plan_version,
            status="ready",
            sufficient=True,
            checked_at=datetime.now(UTC),
            user_operations=[],
            admin_operations=[],
            lens_operations=[{"id": operation_id, "executor": "lens"} for operation_id in lens_ids],
            blocked_operations=[],
            missing=[],
            marker={"namespace": "lens-edit", "name": "marker", "status": "missing", "verified": False},
        )

    monkeypatch.setattr(cluster_router, "evaluate_operations", _ready_eval)

    lens_namespace = f"lens-system-{cluster.id}"
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": lens_namespace,
                "namespaceMode": "existing",
                "name": "lens-inference-gateway",
                "authzHost": "10.112.228.229:3003",
            },
            accelerators=[{"vendor": "intel", "mode": "dra"}],
            storage={
                "kind": "local-disk",
                "namespaceMode": "existing",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "adoptExisting": {
                    "pvcName": "prism-storage-storage-07754e68",
                    "pvName": "prism-storage-storage-07754e68",
                    "ownerId": "storage-07754e68",
                    "capacity": "50Gi",
                    "accessMode": "ReadWriteMany",
                },
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token-926f1a64",
                "secretName": "hf-token-926f1a64",
                "secretNamespace": lens_namespace,
                "secretNamespaceMode": "existing",
            },
            modelCache={
                "enabled": True,
                "repoId": "org/model",
                "revision": "main",
                "storageVolumeRef": "lens-models",
            },
            stack={"lwsEnabled": True, "crdsEnabled": True, "imagePrepullEnabled": False},
            monitoring={"mode": "existing", "namespace": "monitoring", "grafanaNamespace": "monitoring"},
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert body["sufficient"] is True
    assert body["adminOperations"] == []
    assert body["blockedOperations"] == []
    user_ids = {entry["id"] for entry in body["userOperations"]}
    assert "cache.hf-secret" not in user_ids
    assert not {operation_id for operation_id in user_ids if operation_id.startswith("storage.")}
    assert "gateway.authz" not in user_ids
    lens_ids = {entry["id"] for entry in body["lensOperations"]}
    assert {"cluster.pool", "gateway.exposure", "monitoring.dashboards", "monitoring.verify"} <= lens_ids


def test_record_satisfaction_allows_exporter_install_but_not_the_monitor():
    import importlib

    from llm_d_lens.cluster.operations import Operation, OperationApply, OperationRequirement

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    def _op(operation_id, component_key):
        return Operation(
            id=operation_id,
            step="monitoring",
            title=operation_id,
            scope="cluster",
            namespace=None,
            apply=OperationApply(kind="command", argv=("bash", "-s")),
            requirement=OperationRequirement(checks=()),
            component_key=component_key,
        )

    assert cluster_router._record_may_satisfy(_op("monitoring.accelerator.intel_gpu", "exporter:intel_gpu"))
    assert not cluster_router._record_may_satisfy(_op("monitoring.accelerator.intel_gpu.monitor", "monitor:intel_gpu"))


def test_outdated_component_is_not_satisfied_by_an_old_admin_record():
    import importlib

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.operations import Operation, OperationApply, OperationRequirement
    from llm_d_lens.cluster.plan import normalize_plan

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    plan = normalize_plan(
        _plan_data(gateway={"provider": "istio", "name": "lens-gateway"}),
        cluster_id=CLUSTER_ID,
    )
    requirement = component_detection.versioned_component_requirements(plan)["gateway.crds"]
    pinned = {name: str(version) for name, version in requirement.required_crd_versions.items()}
    operation = Operation(
        id="gateway.crds",
        step="gateway",
        title="gateway.crds",
        scope="cluster",
        namespace=None,
        apply=OperationApply(kind="command", argv=("kubectl", "apply")),
        requirement=OperationRequirement(checks=()),
        component_key="gateway.crds",
    )
    record_states = {"gateway.crds": "done"}
    outdated = {"gateway.crds": {"state": "outdated", "action": "upgrade"}}
    skipped_unproven = {"gateway.crds": {"state": "skipped-existing"}}
    skipped_proven = {
        "gateway.crds": {
            "state": "skipped-existing",
            "metadata": {
                "crdVersions": pinned,
                "requiredCrdVersions": pinned,
                "versionVerified": True,
                "versionSource": "lens-apply",
            },
        }
    }

    assert [
        item.id
        for item in cluster_router._filter_record_satisfied_operations([operation], record_states, outdated, plan=plan)
    ] == ["gateway.crds"]
    assert [
        item.id
        for item in cluster_router._filter_record_satisfied_operations(
            [operation], record_states, skipped_unproven, plan=plan
        )
    ] == ["gateway.crds"]
    assert (
        cluster_router._filter_record_satisfied_operations([operation], record_states, skipped_proven, plan=plan) == []
    )
    assert (
        cluster_router._operation_satisfaction(
            [operation],
            states=outdated,
            ledger={},
            marker=None,
            report=None,
            record_states=record_states,
            plan=plan,
        )["gateway.crds"]
        != "satisfied-record"
    )
    assert (
        cluster_router._operation_satisfaction(
            [operation],
            states=skipped_unproven,
            ledger={},
            marker=None,
            report=None,
            record_states=record_states,
            plan=plan,
        )["gateway.crds"]
        == "advisory"
    )
    assert (
        cluster_router._operation_satisfaction(
            [operation],
            states=skipped_proven,
            ledger={},
            marker=None,
            report=None,
            record_states=record_states,
            plan=plan,
        )["gateway.crds"]
        == "satisfied-record"
    )


def test_reused_namespace_monitor_is_the_only_admin_operation_when_unverifiable(monkeypatch):
    """The exporter install is record-provable; the Lens-owned ServiceMonitor
    stays live-detected, so an unreadable/absent monitor is genuine admin work."""
    import importlib
    from datetime import UTC, datetime

    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.evaluator import OperationReport

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    cluster = _cluster("reuse-monitor-admin")
    lens_namespace = f"lens-system-{cluster.id}"

    async def _states(_cluster, state, **_kwargs):
        return {
            spec.key: {
                "state": (
                    component_detection.COMPONENT_STATE_UNKNOWN
                    if spec.key == "monitor:intel_gpu"
                    else component_detection.COMPONENT_STATE_SKIPPED
                )
            }
            for spec in component_detection.component_specs(state.plan)
        }

    monkeypatch.setattr(cluster_router, "_fresh_component_detections", _states)

    async def _eval(_cluster_id, operations, *, plan_hash, plan_version, **_kwargs):
        lens_ids = tuple(operation.id for operation in operations if operation.executor == "lens")
        return OperationReport(
            plan_hash=plan_hash,
            plan_version=plan_version,
            status="ready",
            sufficient=True,
            checked_at=datetime.now(UTC),
            user_operations=[],
            admin_operations=[],
            lens_operations=[{"id": operation_id, "executor": "lens"} for operation_id in lens_ids],
            blocked_operations=[],
            missing=[],
            marker={"namespace": "lens-edit", "name": "marker", "status": "missing", "verified": False},
        )

    monkeypatch.setattr(cluster_router, "evaluate_operations", _eval)

    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespace": lens_namespace,
                "namespaceMode": "existing",
                "name": "lens-inference-gateway",
            },
            accelerators=[{"vendor": "intel", "mode": "dra"}],
            storage={"kind": "none"},
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token-926f1a64",
                "secretName": "hf-token-926f1a64",
                "secretNamespace": lens_namespace,
                "secretNamespaceMode": "existing",
            },
            modelCache={"enabled": False},
            stack={"lwsEnabled": True, "crdsEnabled": True, "imagePrepullEnabled": False},
            monitoring={"mode": "existing", "namespace": "monitoring", "grafanaNamespace": "monitoring"},
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    admin_ids = [entry["id"] for entry in body["adminOperations"]]
    assert admin_ids == ["monitoring.accelerator.intel_gpu.monitor"]
    user_ids = {entry["id"] for entry in body["userOperations"]}
    assert "monitoring.accelerator.intel_gpu" not in user_ids
    assert "monitoring.accelerator.intel_gpu" not in admin_ids


def _mock_denied_permission_evaluation(monkeypatch, states_factory) -> None:
    """Deny every SSAR and use a fixed component-state map for permission checks."""
    from llm_d_lens.cluster import component_detection, evaluator

    class _DeniedRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            command = tuple(argv[:3])
            if command == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if command == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound)")
            if command in {("kubectl", "create", "-f"), ("kubectl", "create", "-o")}:
                body = json.loads(input)
                items = [
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": False},
                    }
                    for item in body["items"]
                ]
                return CommandResult(
                    tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}), ""
                )
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden)")

    async def fake_states(_cluster, state, **_kwargs):
        return {
            spec.key: states_factory(spec)
            for spec in component_detection.component_specs(state.plan, cluster_id=_cluster.id)
        }

    async def no_record(*_args, **_kwargs):
        return {}

    async def keep_marker(_cluster, _plan, marker, _ids):
        return dict(marker)

    async def no_pool_admin(_cluster_id):
        return False

    monkeypatch.setattr(evaluator, "_default_runner", lambda _cluster_id: _DeniedRunner())
    monkeypatch.setattr(evaluator, "validate_stored_cluster_egress", lambda _cluster_id: None)
    monkeypatch.setattr(cluster_router, "_plan_component_states", fake_states)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", keep_marker)
    monkeypatch.setattr(cluster_router, "_pool_admin_pending", no_pool_admin)


def test_permission_check_allows_admin_downstream_of_a_version_mismatched_component(monkeypatch):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        if spec.key == "gateway.crds":
            return {
                "state": component_detection.COMPONENT_STATE_VERSION_MISMATCH,
                "detail": "Pinned Gateway API CRD version differs",
            }
        return {"state": component_detection.COMPONENT_STATE_ABSENT}

    _mock_denied_permission_evaluation(monkeypatch, states)
    cluster = _cluster("blocked-upstream-crds")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespaceMode": "create",
                "name": "lens-gateway",
            },
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "blocked"
    blocked = {entry["id"]: entry for entry in body["blockedOperations"]}
    assert "gateway.crds" in blocked
    assert blocked["gateway.crds"]["missing"][0]["reason"] == "Pinned Gateway API CRD version differs"
    assert "gateway.manifests" in {entry["id"] for entry in body["adminOperations"]}


def test_permission_check_allows_outdated_crds_upgrade_instead_of_blocking(monkeypatch):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        if spec.key == "gateway.crds":
            return {
                "state": component_detection.COMPONENT_STATE_OUTDATED,
                "detail": "CRD bundle is older; Lens will apply the pinned bundle",
                "action": "upgrade",
                "metadata": {
                    "versionVerified": False,
                    "requiredCrdVersions": {"gateways.gateway.networking.k8s.io": "v1.7.0"},
                },
            }
        return {"state": component_detection.COMPONENT_STATE_ABSENT}

    _mock_denied_permission_evaluation(monkeypatch, states)
    cluster = _cluster("outdated-upstream-crds")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token",
                "secretName": "hf-token",
                "secretNamespace": "lens-gateway",
                "secretNamespaceMode": "existing",
            },
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    blocked_ids = {entry["id"] for entry in body["blockedOperations"]}
    assert "gateway.crds" not in blocked_ids
    assert "gateway.crds" in {entry["id"] for entry in body["adminOperations"]}
    assert body["status"] != "blocked", body["blockedOperations"]


def test_permission_check_allows_admin_downstream_of_unhealthy_monitoring(monkeypatch):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        if spec.key == "monitoring":
            return {
                "state": component_detection.COMPONENT_STATE_UNHEALTHY,
                "detail": "Prometheus has no query Service",
            }
        return {"state": component_detection.COMPONENT_STATE_ABSENT}

    _mock_denied_permission_evaluation(monkeypatch, states)
    cluster = _cluster("blocked-upstream-monitoring")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={"provider": "gke", "name": "lens-gateway"},
            monitoring={"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "blocked"
    blocked = {entry["id"]: entry for entry in body["blockedOperations"]}
    assert "monitoring.stack" in blocked
    assert blocked["monitoring.stack"]["missing"][0]["reason"] == "Prometheus has no query Service"
    assert "monitoring.grafana" in {entry["id"] for entry in body["adminOperations"]}


def _versioned_plan(provider: str = "istio", *, lws_enabled: bool = False, crds_enabled: bool = False):
    from llm_d_lens.cluster.plan import normalize_plan

    return normalize_plan(
        _plan_data(
            gateway={"provider": provider, "name": "lens-gateway"},
            stack={"lwsEnabled": lws_enabled, "crdsEnabled": crds_enabled, "imagePrepullEnabled": False},
        ),
        cluster_id=CLUSTER_ID,
    )


def _versioned_states(plan, overrides: dict[str, dict] | None = None) -> dict[str, dict]:
    from llm_d_lens.cluster import component_detection

    states = {
        spec.key: {"state": component_detection.COMPONENT_STATE_SKIPPED}
        for spec in component_detection.component_specs(plan)
    }
    states.update(overrides or {})
    return states


def test_classify_advisory_operations_moves_only_unproven_versioned_operations():
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.evaluator import OperationReport
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan()
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    unverified = {
        "gateway.crds": {
            "state": component_detection.COMPONENT_STATE_SKIPPED,
            "metadata": {"versionVerified": False},
        }
    }
    states = _versioned_states(plan, unverified)

    def report_with_admin(operation_id: str) -> OperationReport:
        return OperationReport(
            plan_hash="plan-hash",
            plan_version="7",
            status="admin_required",
            sufficient=False,
            checked_at=datetime(2026, 1, 1, tzinfo=UTC),
            user_operations=[],
            admin_operations=[{"id": operation_id, "executor": "admin", "title": "CRDs", "step": "gateway"}],
            lens_operations=[],
            missing=[],
            marker={"namespace": "default", "name": "marker", "status": "missing", "verified": False},
        )

    advisory = cluster_router._classify_advisory_operations(
        operations,
        report_with_admin("gateway.crds"),
        states,
        plan,
    )
    assert advisory.status == "ready"
    assert advisory.sufficient is True
    assert advisory.admin_operations == []
    assert advisory.advisory_operations == [
        {
            "id": "gateway.crds",
            "executor": "admin",
            "title": "CRDs",
            "step": "gateway",
            "missing": [],
            "advisoryReason": "version-unverified",
            "adminActionable": True,
        }
    ]

    outdated = _versioned_states(
        plan,
        {
            "gateway.crds": {
                "state": component_detection.COMPONENT_STATE_OUTDATED,
                "action": "upgrade",
                "metadata": {"versionVerified": False},
            }
        },
    )
    blocking = cluster_router._classify_advisory_operations(
        operations,
        report_with_admin("gateway.crds"),
        outdated,
        plan,
    )
    assert blocking.status == "admin_required"
    assert blocking.sufficient is False
    assert [entry["id"] for entry in blocking.admin_operations] == ["gateway.crds"]
    assert blocking.advisory_operations == []


def test_classify_advisory_operations_marks_healthy_unversioned_lws_non_actionable():
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.evaluator import OperationReport
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan("gke", lws_enabled=True)
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    states = _versioned_states(
        plan,
        {
            "lws": {"state": component_detection.COMPONENT_STATE_INSTALLED},
            "lws.crds": {"state": component_detection.COMPONENT_STATE_ABSENT},
        },
    )
    report = OperationReport(
        plan_hash="plan-hash",
        plan_version="7",
        status="admin_required",
        sufficient=False,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        admin_operations=[{"id": "lws.controller", "executor": "admin"}],
    )
    advisory = cluster_router._classify_advisory_operations(operations, report, states, plan)
    assert advisory.status == "ready"
    assert advisory.sufficient is True
    assert advisory.admin_operations == []
    [entry] = advisory.advisory_operations
    assert entry["id"] == "lws.controller"
    assert entry["advisoryReason"] == "version-unverified-no-admin-action"
    assert entry["adminActionable"] is False


def test_advisory_candidate_in_a_blocking_admin_dependency_closure_stays_blocking():
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.evaluator import OperationReport
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan()
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    states = _versioned_states(
        plan,
        {"gateway.crds": {"state": component_detection.COMPONENT_STATE_SKIPPED}},
    )
    report = OperationReport(
        plan_hash="plan-hash",
        plan_version="7",
        status="admin_required",
        sufficient=False,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        admin_operations=[
            {"id": "gateway.crds", "executor": "admin"},
            {"id": "gateway.manifests", "executor": "admin"},
        ],
    )
    result = cluster_router._classify_advisory_operations(operations, report, states, plan)
    assert result.status == "admin_required"
    assert result.sufficient is False
    assert [entry["id"] for entry in result.admin_operations] == ["gateway.crds", "gateway.manifests"]
    assert result.advisory_operations == []


def test_sanitize_versioned_marker_drops_unproven_operations_and_recomputes_marker_status():
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan()
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    marker = {
        "namespace": "default",
        "name": "marker",
        "status": "complete",
        "verified": True,
        "operations": ["gateway.crds", "gateway.manifests"],
        "operationStates": {"gateway.crds": "skipped-existing", "gateway.manifests": "done"},
        "components": {"gateway.crds": {"state": "skipped-existing", "metadata": {"versionVerified": False}}},
    }
    sanitized = cluster_router._sanitize_versioned_marker(
        marker,
        plan,
        operations=operations,
        admin_ids=["gateway.crds", "gateway.manifests"],
    )
    assert sanitized["operations"] == ["gateway.manifests"]
    assert sanitized["operationStates"] == {"gateway.manifests": "done"}
    assert sanitized["status"] == "partial"
    assert sanitized["verified"] is False

    requirement = component_detection.versioned_component_requirements(plan)["gateway.crds"]
    pinned = {name: str(version) for name, version in requirement.required_crd_versions.items()}
    proven_marker = {
        **marker,
        "components": {
            "gateway.crds": {
                "state": "skipped-existing",
                "metadata": {
                    "crdVersions": pinned,
                    "requiredCrdVersions": pinned,
                    "versionVerified": True,
                    "versionSource": "lens-apply",
                },
            }
        },
    }
    kept = cluster_router._sanitize_versioned_marker(
        proven_marker,
        plan,
        operations=operations,
        admin_ids=["gateway.crds", "gateway.manifests"],
    )
    assert kept["operations"] == ["gateway.crds", "gateway.manifests"]
    assert kept["status"] == "complete"
    assert kept["verified"] is True


def test_plan_advisory_remediation_promotes_dependencies_and_drops_blocked_ones():
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan("gke", lws_enabled=True)
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    advisory = [{"id": "lws.controller", "advisoryReason": "version-unverified", "adminActionable": True}]
    admin_ids, advisory_ids = cluster_router._plan_advisory_remediation(
        operations,
        [],
        advisory,
        {"lws.namespace": "pending-user", "lws.crds": "pending-user", "lws.controller": "advisory"},
        (),
        (),
    )
    assert admin_ids == ["lws.namespace", "lws.crds"]
    assert advisory_ids == ["lws.controller"]

    # A blocking admin operation keeps its promoted dependency before it.
    admin_ids, advisory_ids = cluster_router._plan_advisory_remediation(
        operations,
        ["lws.crds"],
        advisory,
        {"lws.namespace": "pending-user", "lws.crds": "pending-admin", "lws.controller": "advisory"},
        (),
        (),
    )
    assert admin_ids == ["lws.namespace", "lws.crds"]
    assert advisory_ids == ["lws.controller"]

    admin_ids, advisory_ids = cluster_router._plan_advisory_remediation(
        operations,
        [],
        advisory,
        {
            "lws.namespace": "satisfied-detection",
            "lws.crds": "satisfied-detection",
            "lws.controller": "advisory",
        },
        ("lws.namespace", "lws.crds"),
        (),
    )
    assert admin_ids == []
    assert advisory_ids == ["lws.controller"]

    admin_ids, advisory_ids = cluster_router._plan_advisory_remediation(
        operations,
        [],
        advisory,
        {"lws.namespace": "pending-user", "lws.crds": "blocked", "lws.controller": "advisory"},
        (),
        ("lws.crds",),
    )
    assert admin_ids == []
    assert advisory_ids == []

    admin_ids, advisory_ids = cluster_router._plan_advisory_remediation(
        operations,
        [],
        [
            {
                "id": "lws.controller",
                "advisoryReason": "version-unverified-no-admin-action",
                "adminActionable": False,
            }
        ],
        {"lws.controller": "advisory"},
        (),
        (),
    )
    assert admin_ids == []
    assert advisory_ids == []


def test_permission_check_reports_unverified_versioned_component_as_advisory(monkeypatch):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        return {"state": component_detection.COMPONENT_STATE_SKIPPED}

    async def allowed(*_args, **_kwargs):
        return True

    class _AdvisoryRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            command = tuple(argv[:3])
            if command == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if command == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound)")
            if command in {("kubectl", "create", "-f"), ("kubectl", "create", "-o")}:
                body = json.loads(input)
                items = []
                for item in body["items"]:
                    attrs = item["spec"]["resourceAttributes"]
                    denied = attrs.get("group") == "apiextensions.k8s.io" and attrs.get("resource") == (
                        "customresourcedefinitions"
                    )
                    items.append(
                        {
                            "apiVersion": "authorization.k8s.io/v1",
                            "kind": "SelfSubjectAccessReview",
                            "spec": item["spec"],
                            "status": {"allowed": not denied},
                        }
                    )
                return CommandResult(
                    tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}), ""
                )
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden)")

    from llm_d_lens.cluster import evaluator

    _mock_denied_permission_evaluation(monkeypatch, states)
    monkeypatch.setattr(evaluator, "_default_runner", lambda _cluster_id: _AdvisoryRunner())
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    cluster = _cluster("advisory-unverified-crds")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token",
                "secretName": "hf-token",
                "secretNamespace": "lens-gateway",
                "secretNamespaceMode": "existing",
            },
        )
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready", body
    assert body["sufficient"] is True
    assert body["adminOperations"] == []
    advisory = {entry["id"]: entry for entry in body["advisoryOperations"]}
    assert "gateway.crds" in advisory
    entry = advisory["gateway.crds"]
    assert entry["executor"] == "admin"
    assert entry["step"]
    assert entry["title"]
    assert entry["advisoryReason"] == "version-unverified"
    assert entry["adminActionable"] is True
    assert isinstance(entry["missing"], list)

    with TestClient(app) as client:
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["adminOperations"] == ["gateway.crds"]
    assert "# advisoryOperations: gateway.crds" in body["script"]
    assert "# adminOperations: " in body["script"]
    assert f"MARKER_NAME=lens-admin-handoff-{stored['planHash'][:16]}" in body["script"]
    assert "append_done gateway.crds" in body["script"]


def test_permission_remediation_excludes_advisory_only_plan_and_returns_409(monkeypatch):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        return {"state": component_detection.COMPONENT_STATE_SKIPPED}

    async def allowed(*_args, **_kwargs):
        return True

    class _AdvisoryRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            command = tuple(argv[:3])
            if command == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if command == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound)")
            if command in {("kubectl", "create", "-f"), ("kubectl", "create", "-o")}:
                body = json.loads(input)
                items = []
                for item in body["items"]:
                    attrs = item["spec"]["resourceAttributes"]
                    denied = attrs.get("group") == "apiextensions.k8s.io" and attrs.get("resource") == (
                        "customresourcedefinitions"
                    )
                    items.append(
                        {
                            "apiVersion": "authorization.k8s.io/v1",
                            "kind": "SelfSubjectAccessReview",
                            "spec": item["spec"],
                            "status": {"allowed": not denied},
                        }
                    )
                return CommandResult(
                    tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}), ""
                )
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden)")

    from llm_d_lens.cluster import evaluator

    _mock_denied_permission_evaluation(monkeypatch, states)
    monkeypatch.setattr(evaluator, "_default_runner", lambda _cluster_id: _AdvisoryRunner())
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    cluster = _cluster("advisory-unverified-crds-opt-out")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            gateway={
                "provider": "istio",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token",
                "secretName": "hf-token",
                "secretNamespace": "lens-gateway",
                "secretNamespaceMode": "existing",
            },
        )
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/permission-remediation",
            json={"includeAdvisory": False},
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "admin_operations_not_required"


def test_operation_satisfaction_requires_current_pin_proof_for_versioned_operations():
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.cluster.operations import build_operations

    plan = _versioned_plan()
    operations = build_operations(plan, cluster_id=CLUSTER_ID)
    operation = next(item for item in operations if item.id == "gateway.crds")
    requirement = component_detection.versioned_component_requirements(plan)["gateway.crds"]
    pinned = {name: str(version) for name, version in requirement.required_crd_versions.items()}
    unproven = {"gateway.crds": {"state": component_detection.COMPONENT_STATE_SKIPPED}}
    proven = {
        "gateway.crds": {
            "state": component_detection.COMPONENT_STATE_SKIPPED,
            "metadata": {
                "crdVersions": pinned,
                "requiredCrdVersions": pinned,
                "versionVerified": True,
                "versionSource": "lens-apply",
            },
        }
    }
    unproven_marker = {
        "verified": True,
        "operations": ["gateway.crds"],
        "components": {"gateway.crds": {"state": "skipped-existing", "metadata": {"versionVerified": False}}},
    }
    proven_marker = {
        "verified": True,
        "operations": ["gateway.crds"],
        "components": {
            "gateway.crds": {
                "state": "skipped-existing",
                "metadata": {
                    "crdVersions": pinned,
                    "requiredCrdVersions": pinned,
                    "versionVerified": True,
                    "versionSource": "lens-apply",
                },
            }
        },
    }

    def status(*, states, ledger=None, marker=None, record_states=None):
        return cluster_router._operation_satisfaction(
            [operation],
            states=states,
            ledger=ledger or {},
            marker=marker,
            report=None,
            record_states=record_states or {},
            plan=plan,
        )["gateway.crds"]

    assert status(states=unproven, ledger={"gateway.crds": "user_done"}) == "advisory"
    assert status(states=unproven, ledger={"gateway.crds": "advisory"}) == "advisory"
    assert status(states=unproven, marker=unproven_marker) == "advisory"
    assert status(states=unproven, record_states={"gateway.crds": "done"}) == "advisory"
    assert status(states=proven) == "satisfied-detection"
    assert status(states=proven, ledger={"gateway.crds": "admin_done"}) == "done-ledger"
    assert status(states=unproven, marker=proven_marker) == "done-marker"
    assert status(states=proven, record_states={"gateway.crds": "done"}) == "satisfied-record"


@pytest.mark.asyncio
async def test_load_admin_record_operation_states_prefers_live_and_clears_stale_cache(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("record-live-first")
    with TestClient(app) as client:
        _store_plan(client, cluster)
    state = guard.load_plan(cluster.id)
    assert state is not None
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _current: {
            "recordOperationStates": {"gateway.manifests": "done", "gateway.crds": "done"},
            "recordClusterId": cluster.id,
        },
    )

    monkeypatch.setattr(
        "llm_d_lens.infrastructure.kubernetes.scoped_runner",
        lambda _cluster_id: object(),
    )

    async def live_evidence(*_args, **_kwargs):
        return (
            {
                "status": "complete",
                "clusterId": cluster.id,
                "op.gateway.manifests.state": "done",
                "op.cache.hf-secret.state": "running",
            },
            "lens-admin-verification",
        )

    monkeypatch.setattr(component_detection, "read_admin_evidence", live_evidence)
    live = await cluster_router._load_admin_record_operation_states(cluster, state)
    assert live == {"gateway.manifests": "done", "cache.hf-secret": "running"}

    async def missing_evidence(*_args, **_kwargs):
        return {}, None

    monkeypatch.setattr(component_detection, "read_admin_evidence", missing_evidence)
    assert await cluster_router._load_admin_record_operation_states(cluster, state) == {}
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert "recordOperationStates" not in stored
    assert "recordClusterId" not in stored


def test_cached_record_states_filter_versioned_entries_and_foreign_cluster_cache():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("record-cache-filter")
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _current: {
            "recordOperationStates": {
                "gateway.crds": "done",
                "gateway.manifests": "done",
                "cache.hf-secret": "running",
            },
            "recordClusterId": cluster.id,
        },
    )
    cached = cluster_router._stored_admin_record_operation_states(cluster.id)
    assert cached == {"gateway.manifests": "done", "cache.hf-secret": "running"}

    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda current: {**current, "recordClusterId": "another-cluster"},
    )
    assert cluster_router._stored_admin_record_operation_states(cluster.id) == {}


def test_invalidate_fresh_component_cache_removes_only_cache():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = _cluster("detection-cache-invalidate")
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda _current: {
            "cache": {"planHash": "old", "components": {}},
            "authoritative": {"gateway.crds": {"state": "installed"}},
        },
    )
    cluster_router._invalidate_fresh_component_cache(cluster.id)
    stored = ClusterDao().get_component_detections(cluster.id) or {}
    assert "cache" not in stored
    assert stored["authoritative"]["gateway.crds"] == {"state": "installed"}


def test_component_detection_reuses_restricted_lws_marker_proof_in_lws_system(monkeypatch):
    from llm_d_lens.cluster import component_detection
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.infrastructure import kubernetes as kubernetes_module

    async def unknown(_runner, plan, **_kwargs):
        return {
            spec.key: component_detection.ComponentDetection(
                key=spec.key,
                title=spec.title,
                state=component_detection.COMPONENT_STATE_UNKNOWN,
            )
            for spec in component_detection.component_specs(plan)
        }

    async def no_pool(*_args, **_kwargs):
        return None

    marker_data = {"data": {}}

    async def evidence(_runner, _plan, **_kwargs):
        return marker_data["data"], component_detection.LEGACY_MARKER_SOURCE

    monkeypatch.setattr(component_detection, "detect_components", unknown)
    monkeypatch.setattr(component_detection, "read_admin_evidence", evidence)
    monkeypatch.setattr(kubernetes_module, "scoped_runner", lambda _cluster_id: object())
    monkeypatch.setattr(namespace_pool, "pool_status", no_pool)

    cluster = _cluster("lws-marker-proof-current")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        state = guard.load_plan(cluster.id)
        assert state is not None
        required = next(
            spec.required_version
            for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
            if spec.key == "lws"
        )
        marker_data["data"] = {
            "status": "complete",
            "completedAt": "2026-02-01T00:00:00Z",
            "component.lws.key": "lws",
            "component.lws.state": "skipped-existing",
            "component.lws.namespace": "lws-system",
            "component.lws.version": required,
            "component.lws.requiredVersion": required,
            "component.lws.versionVerified": "true",
            "component.lws.versionSource": "lws-deployment-label",
        }
        current = client.get(f"/api/cluster/clusters/{cluster.id}/component-detection")
    assert current.status_code == 200, current.text
    current_lws = next(component for component in current.json()["components"] if component["key"] == "lws")
    assert current_lws["state"] == component_detection.COMPONENT_STATE_SKIPPED
    assert current_lws["namespace"] == "lws-system"
    assert current_lws["version"] == required
    assert current_lws["requiredVersion"] == required
    assert current_lws["metadata"]["versionVerified"] is True
    assert current_lws["metadata"]["versionSource"] == "lws-deployment-label"
    assert "Reused from the earlier admin handoff" in (current_lws["detail"] or "")

    stale_cluster = _cluster("lws-marker-proof-stale")
    with TestClient(app) as client:
        _store_plan(
            client,
            stale_cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        marker_data["data"] = {
            "status": "complete",
            "completedAt": "2026-02-01T00:00:00Z",
            "component.lws.key": "lws",
            "component.lws.state": "skipped-existing",
            "component.lws.namespace": "lws-system",
            "component.lws.version": "0.1.0",
            "component.lws.requiredVersion": required,
            "component.lws.versionVerified": "true",
            "component.lws.versionSource": "lws-deployment-label",
        }
        stale = client.get(f"/api/cluster/clusters/{stale_cluster.id}/component-detection")
    assert stale.status_code == 200, stale.text
    stale_lws = next(component for component in stale.json()["components"] if component["key"] == "lws")
    assert stale_lws["state"] == component_detection.COMPONENT_STATE_SKIPPED
    assert stale_lws["metadata"]["versionVerified"] is False
    assert "does not verify the currently pinned version" in (stale_lws["detail"] or "")


def _lws_permission_states(plan, *, lws_state: dict):
    from llm_d_lens.cluster import component_detection

    def states(spec):
        if spec.key == "lws":
            return lws_state
        if spec.key == "lws.crds":
            pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
            return {
                "state": component_detection.COMPONENT_STATE_SKIPPED,
                "namespace": spec.namespace,
                "version": next(iter(pinned.values()), None),
                "requiredVersion": spec.required_version,
                "metadata": {
                    "versionVerified": True,
                    "versionSource": "lens-apply",
                    "crdVersions": pinned,
                    "requiredCrdVersions": pinned,
                },
            }
        return {"state": component_detection.COMPONENT_STATE_SKIPPED}

    return states


def _mock_allowed_permission_evaluation(monkeypatch, states_factory) -> None:
    from llm_d_lens.cluster import component_detection, evaluator

    class _AllowedRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            command = tuple(argv[:3])
            if command == ("kubectl", "get", "--raw"):
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if command == ("kubectl", "get", "configmap"):
                return CommandResult(tuple(argv), 1, "", "Error from server (NotFound)")
            if command in {("kubectl", "create", "-f"), ("kubectl", "create", "-o")}:
                body = json.loads(input)
                items = [
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": True},
                    }
                    for item in body["items"]
                ]
                return CommandResult(
                    tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}), ""
                )
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden)")

    async def fake_states(_cluster, state, **_kwargs):
        return {
            spec.key: states_factory(spec)
            for spec in component_detection.component_specs(state.plan, cluster_id=_cluster.id)
        }

    async def no_record(*_args, **_kwargs):
        return {}

    async def keep_marker(_cluster, _plan, marker, _ids):
        return dict(marker)

    async def no_pool_admin(_cluster_id):
        return False

    monkeypatch.setattr(evaluator, "_default_runner", lambda _cluster_id: _AllowedRunner())
    monkeypatch.setattr(evaluator, "validate_stored_cluster_egress", lambda _cluster_id: None)
    monkeypatch.setattr(cluster_router, "_plan_component_states", fake_states)
    monkeypatch.setattr(cluster_router, "_load_admin_record_operation_states", no_record)
    monkeypatch.setattr(cluster_router, "_reconcile_marker_live_prometheus", keep_marker)
    monkeypatch.setattr(cluster_router, "_pool_admin_pending", no_pool_admin)


def test_permission_check_marks_proven_lws_in_lws_system_reused_and_stale_advisory(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("lws-proven-reused")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        state = guard.load_plan(cluster.id)
        assert state is not None
        required = next(
            spec.required_version
            for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
            if spec.key == "lws"
        )
        current = {
            "state": component_detection.COMPONENT_STATE_SKIPPED,
            "namespace": "lws-system",
            "version": required,
            "requiredVersion": required,
            "metadata": {"versionVerified": True, "versionSource": "lws-deployment-label"},
        }
        _mock_denied_permission_evaluation(monkeypatch, _lws_permission_states(state.plan, lws_state=current))
        current_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
    assert current_response.status_code == 200, current_response.text
    current_body = current_response.json()
    excluded = {
        entry["id"]
        for field in ("adminOperations", "advisoryOperations", "blockedOperations")
        for entry in current_body.get(field, [])
    }
    assert "lws.controller" not in excluded
    assert "lws.crds" not in excluded

    stale_cluster = _cluster("lws-stale-advisory")
    with TestClient(app) as client:
        _store_plan(
            client,
            stale_cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        stale_state = guard.load_plan(stale_cluster.id)
        assert stale_state is not None
        stale = {
            "state": component_detection.COMPONENT_STATE_SKIPPED,
            "namespace": "lws-system",
            "version": "0.1.0",
            "requiredVersion": required,
            "metadata": {"versionVerified": True, "versionSource": "lws-deployment-label"},
        }
        _mock_denied_permission_evaluation(monkeypatch, _lws_permission_states(stale_state.plan, lws_state=stale))
        stale_response = client.post(f"/api/cluster/clusters/{stale_cluster.id}/permission-check")
    assert stale_response.status_code == 200, stale_response.text
    stale_body = stale_response.json()
    advisory_ids = [entry["id"] for entry in stale_body.get("advisoryOperations", [])]
    admin_ids = [entry["id"] for entry in stale_body.get("adminOperations", [])]
    assert "lws.controller" in advisory_ids
    assert "lws.controller" not in admin_ids


def test_old_lws_in_lws_system_is_user_work_when_fully_privileged(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("lws-fully-privileged")
    with TestClient(app) as client:
        _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        state = guard.load_plan(cluster.id)
        assert state is not None
        required = next(
            spec.required_version
            for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
            if spec.key == "lws"
        )
        outdated = {
            "state": component_detection.COMPONENT_STATE_OUTDATED,
            "action": "upgrade",
            "namespace": "lws-system",
            "version": "0.1.0",
            "requiredVersion": required,
            "metadata": {"versionVerified": False, "versionSource": "lws-deployment-label"},
        }
        _mock_allowed_permission_evaluation(monkeypatch, _lws_permission_states(state.plan, lws_state=outdated))
        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
    assert response.status_code == 200, response.text
    body = response.json()
    user_ids = [entry["id"] for entry in body.get("userOperations", [])]
    assert "lws.controller" in user_ids
    assert "lws.controller" not in {entry["id"] for entry in body.get("adminOperations", [])}
    assert "lws.controller" not in {entry["id"] for entry in body.get("advisoryOperations", [])}
    assert "lws.controller" not in {entry["id"] for entry in body.get("blockedOperations", [])}


def test_old_lws_in_lws_system_admin_remediation_uses_dynamic_lws_target(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = _cluster("lws-admin-remediation")
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            stack={"lwsEnabled": True, "crdsEnabled": False, "imagePrepullEnabled": False},
        )
        state = guard.load_plan(cluster.id)
        assert state is not None
        required = next(
            spec.required_version
            for spec in component_detection.component_specs(state.plan, cluster_id=cluster.id)
            if spec.key == "lws"
        )
        outdated = {
            "state": component_detection.COMPONENT_STATE_OUTDATED,
            "action": "upgrade",
            "namespace": "lws-system",
            "version": "0.1.0",
            "requiredVersion": required,
            "metadata": {"versionVerified": False, "versionSource": "lws-deployment-label"},
        }
        _mock_denied_permission_evaluation(monkeypatch, _lws_permission_states(state.plan, lws_state=outdated))
        check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        remediation = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert check.status_code == 200, check.text
    body = check.json()
    admin_ids = [entry["id"] for entry in body.get("adminOperations", [])]
    advisory_ids = [entry["id"] for entry in body.get("advisoryOperations", [])]
    assert "lws.controller" in admin_ids
    assert "lws.controller" not in advisory_ids
    assert remediation.status_code == 200, remediation.text
    remediation_body = remediation.json()
    assert "lws.controller" in remediation_body["adminOperations"]
    script = remediation_body["script"]
    import re

    assert re.search(r"LENS_TARGET_NS_[0-9A-F]{12}=", script)
    assert re.search(r'case "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}" in', script)
    assert "  lws-system) ;;" in script.splitlines()
    assert "Refusing to target namespace" in script
    assert "not a Lens-owned namespace" in script
    assert "Existing LWS controller was found in namespace" in script
    assert "Lens refuses to create a duplicate" in script
    lws_upgrade = next(line for line in script.splitlines() if line.startswith("helm upgrade --install lws "))
    assert re.search(r'--namespace "\$\{LENS_TARGET_NS_[0-9A-F]{12}\}"', lws_upgrade)
    assert f"--namespace {stored['plan']['lensNamespace']}" not in lws_upgrade


def test_put_plan_and_patch_round_trip_a_distinct_gateway_namespace_and_validate_it():
    cluster = registry.create_cluster(
        "distinct-gateway-plan",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            lensNamespace="lens-control",
            gateway={
                "provider": "gke",
                "namespace": "gateway-data",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
        )
        assert stored["plan"]["lensNamespace"] == "lens-control"
        assert stored["plan"]["gateway"]["namespace"] == "gateway-data"
        detail = client.get(f"/api/cluster/clusters/{cluster.id}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["cluster"]["lensNamespace"] == "lens-control"
        assert detail.json()["cluster"]["gatewayNamespace"] == "gateway-data"

        patched = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "gateway-data-2"},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["cluster"]["lensNamespace"] == "lens-control"
        assert patched.json()["cluster"]["gatewayNamespace"] == "gateway-data-2"
        assert patched.json()["plan"]["gateway"]["namespace"] == "gateway-data-2"

        invalid = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "Bad_NS"},
        )
        assert invalid.status_code == 422, invalid.text
        assert invalid.json()["code"] == "invalid_gateway_namespace"

        reserved = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "lens-deploy-01"},
        )
        assert reserved.status_code == 422, reserved.text
        assert reserved.json()["code"] == "invalid_gateway_namespace"


def test_gateway_namespace_is_unique_per_live_cluster_on_the_same_api_server():
    kubeconfig = _kubeconfig_with_namespace("lens-edit")
    with TestClient(app) as client:
        owner = registry.create_cluster("gateway-owner", "", kubeconfig, draft=True)
        _store_plan(
            client,
            owner,
            lensNamespace="lens-owner",
            gateway={
                "provider": "gke",
                "namespace": "gateway-shared",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
        )
        claimant = registry.create_cluster("gateway-claimant", "", kubeconfig, draft=True)
        _store_plan(client, claimant, lensNamespace="lens-claimant")

        patch_conflict = client.patch(
            f"/api/cluster/clusters/{claimant.id}",
            json={"gatewayNamespace": "gateway-shared"},
        )
        assert patch_conflict.status_code == 409, patch_conflict.text
        assert patch_conflict.json()["code"] == "gateway_namespace_in_use"

        plan_conflict = client.put(
            f"/api/cluster/clusters/{claimant.id}/plan",
            json=_plan_data(
                lensNamespace="lens-claimant",
                gateway={
                    "provider": "gke",
                    "namespace": "gateway-shared",
                    "namespaceMode": "existing",
                    "name": "lens-gateway",
                },
            ),
        )
        assert plan_conflict.status_code == 409, plan_conflict.text
        assert plan_conflict.json()["code"] == "gateway_namespace_in_use"


def test_gateway_namespace_is_immutable_after_execution_starts():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = registry.create_cluster(
        "immutable-gateway-ns",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            lensNamespace="lens-control",
            gateway={
                "provider": "gke",
                "namespace": "gateway-one",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
        )
        ClusterDao().set_execution_operations(cluster.id, {"gateway.namespace": "admin_done"})

        patch = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "gateway-two"},
        )
        assert patch.status_code == 409, patch.text
        assert patch.json()["code"] == "gateway_namespace_immutable"

        put = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                lensNamespace="lens-control",
                gateway={
                    "provider": "gke",
                    "namespace": "gateway-two",
                    "namespaceMode": "existing",
                    "name": "lens-gateway",
                },
            ),
            headers={"If-Match": stored["planHash"]},
        )
        assert put.status_code == 409, put.text
        assert put.json()["code"] == "gateway_namespace_immutable"

        same = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "gateway-one"},
        )
        assert same.status_code == 200, same.text


@pytest.mark.asyncio
async def test_inspect_lens_namespace_uses_separate_gateway_namespace(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = registry.create_cluster(
        "inspect-separated-gateway",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    existing = {"lens-control", "gateway-data"}
    commands: list[list[str]] = []

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = [str(item) for item in argv]
            commands.append(command)
            if command[:3] == ["kubectl", "get", "namespace"]:
                name = command[3]
                if name in existing:
                    return CommandResult(tuple(command), 0, json.dumps({"metadata": {"name": name}}), "")
                return CommandResult(tuple(command), 1, "", "Error from server (NotFound): namespaces not found")
            if command[:3] == ["kubectl", "get", "gateways.gateway.networking.k8s.io"]:
                namespace = command[command.index("-n") + 1]
                if namespace == "gateway-data":
                    return CommandResult(
                        tuple(command),
                        0,
                        json.dumps(
                            {
                                "items": [
                                    {
                                        "metadata": {
                                            "name": "lens-inference-gateway",
                                            "namespace": namespace,
                                            "uid": "uid-1",
                                        },
                                        "spec": {"gatewayClassName": "istio"},
                                        "status": {"conditions": [{"type": "Programmed", "status": "True"}]},
                                    }
                                ]
                            }
                        ),
                        "",
                    )
                return CommandResult(tuple(command), 0, json.dumps({"items": []}), "")
            if command[:3] == ["kubectl", "get", "gatewayclass"]:
                return CommandResult(
                    tuple(command),
                    0,
                    json.dumps({"spec": {"controllerName": "istio.io/gateway-controller"}}),
                    "",
                )
            if command[:3] == ["kubectl", "get", "service"] and command[3] == "lens-authz":
                namespace = command[command.index("-n") + 1]
                if namespace == "gateway-data":
                    return CommandResult(tuple(command), 0, json.dumps({"metadata": {"name": "lens-authz"}}), "")
                return CommandResult(tuple(command), 1, "", "Error from server (NotFound): services not found")
            return CommandResult(tuple(command), 1, "", "Error from server (NotFound): not found")

    runner = _Runner()
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: runner)

    async def read_admin_evidence(*_args, **_kwargs):
        return None, component_detection.LIVE_SOURCE

    monkeypatch.setattr(component_detection, "read_admin_evidence", read_admin_evidence)

    captured_plan = {}

    async def fake_detect(_runner, plan, **_kwargs):
        captured_plan["plan"] = plan
        return {}, None

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    scoped_calls: list[tuple[str, str]] = []

    async def fake_storage(_runner, namespace, **_kwargs):
        scoped_calls.append(("storage", namespace))
        return []

    async def fake_hf(_runner, namespace, *_args, **_kwargs):
        scoped_calls.append(("hf", namespace))

    async def fake_image_prepull(_runner, namespace):
        scoped_calls.append(("image_prepull", namespace))
        return False

    async def fake_monitoring_candidates(_runner):
        return []

    async def fake_live_components(_runner):
        return {}

    monkeypatch.setattr(cluster_router, "_inspect_storage", fake_storage)
    monkeypatch.setattr(cluster_router, "_inspect_hf_secret", fake_hf)
    monkeypatch.setattr(cluster_router, "_inspect_image_prepull", fake_image_prepull)
    monkeypatch.setattr(cluster_router, "_inspect_monitoring_candidates", fake_monitoring_candidates)
    monkeypatch.setattr(cluster_router, "_inspect_live_components", fake_live_components)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": "lens-control", "gatewayNamespace": "gateway-data"},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["lensNamespace"] == "lens-control"
    assert body["gatewayNamespace"] == "gateway-data"
    assert body["exists"] is True
    assert body["gatewayExists"] is True
    assert body["gateway"]["namespace"] == "gateway-data"
    assert body["suggestions"]["gateway"]["namespace"] == "gateway-data"
    assert body["suggestions"]["gateway"]["authzPresent"] is True
    assert ("storage", "lens-control") in scoped_calls
    assert ("hf", "lens-control") in scoped_calls
    assert ("image_prepull", "lens-control") in scoped_calls
    plan = captured_plan["plan"]
    assert plan.lens_namespace == "lens-control"
    assert plan.gateway.namespace == "gateway-data"
    assert "gateway-data" in [command[command.index("-n") + 1] for command in commands if "-n" in command]


@pytest.mark.asyncio
async def test_inspect_lens_namespace_keeps_authz_null_when_gateway_namespace_is_absent(monkeypatch):
    from llm_d_lens.cluster import component_detection

    cluster = registry.create_cluster(
        "inspect-absent-gateway",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            command = [str(item) for item in argv]
            return CommandResult(tuple(command), 1, "", "Error from server (NotFound): not found")

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: _Runner())

    async def read_admin_evidence(*_args, **_kwargs):
        return None, component_detection.LIVE_SOURCE

    monkeypatch.setattr(component_detection, "read_admin_evidence", read_admin_evidence)

    async def fake_detect(_runner, plan, **_kwargs):
        return {}, None

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": "lens-absent"},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["gatewayNamespace"] == "lens-absent"
    assert body["exists"] is False
    assert body["gatewayExists"] is False
    assert body["suggestions"]["gateway"]["authzPresent"] is None


def test_permission_remediation_renders_a_separate_gateway_operator_role(monkeypatch):
    cluster = registry.create_cluster(
        "separated-remediation",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    with TestClient(app) as client:
        stored = _store_plan(
            client,
            cluster,
            lensNamespace="lens-control",
            gateway={
                "provider": "gke",
                "namespace": "gateway-data",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
        )
        _mock_operation_report(monkeypatch, _operation_report(stored, admin_ids=("gateway.manifests",)))

        async def denied(*_args, **_kwargs):
            return False

        async def subject(_cluster_id):
            return {
                "kind": "ServiceAccount",
                "name": "lens-edit",
                "namespace": "lens-edit",
                "subject": "system:serviceaccount:lens-edit:lens-edit",
                "source": "self_subject_review",
                "overrideRequired": False,
            }

        monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
        monkeypatch.setattr(cluster_router, "detect_kubeconfig_subject", subject)

        response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
    assert response.status_code == 200, response.text
    script = response.json()["script"]
    documents = _decoded_script_documents(script)
    gateway_role = next(
        doc
        for doc in documents
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"].startswith("lens-gateway-operator-")
        and doc["metadata"]["namespace"] == "gateway-data"
    )
    assert gateway_role["metadata"]["name"] == f"lens-gateway-operator-{cluster.id[:8]}"
    assert not any("lens-admin-verification" in (rule.get("resourceNames") or []) for rule in gateway_role["rules"])
    assert "append_done gateway-namespace.rbac" in script
    assert "lens-gateway-operator" in script

    # The equal-namespace layout keeps a single Lens operator Role.
    equal_cluster = registry.create_cluster(
        "equal-remediation",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    with TestClient(app) as client:
        equal_stored = _store_plan(client, equal_cluster, lensNamespace="lens-same")
        _mock_operation_report(monkeypatch, _operation_report(equal_stored, admin_ids=("gateway.manifests",)))
        equal_response = client.post(f"/api/cluster/clusters/{equal_cluster.id}/permission-remediation")
    assert equal_response.status_code == 200, equal_response.text
    equal_script = equal_response.json()["script"]
    equal_documents = _decoded_script_documents(equal_script)
    assert any(
        doc.get("kind") == "Role" and doc["metadata"]["name"].startswith("lens-namespace-operator")
        for doc in equal_documents
    )
    assert not any(
        doc.get("kind") == "Role" and doc["metadata"]["name"].startswith("lens-gateway-operator-")
        for doc in equal_documents
    )
    assert "gateway-namespace.rbac" not in equal_script


def test_changing_lens_namespace_preserves_a_distinct_gateway_namespace_and_moves_a_shared_one():
    distinct = registry.create_cluster(
        "lens-change-distinct-gateway",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    shared = registry.create_cluster(
        "lens-change-shared-gateway",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
    )
    with TestClient(app) as client:
        _store_plan(
            client,
            distinct,
            lensNamespace="lens-distinct-old",
            gateway={
                "provider": "gke",
                "namespace": "gateway-distinct",
                "namespaceMode": "existing",
                "name": "lens-gateway",
            },
        )
        patched = client.patch(
            f"/api/cluster/clusters/{distinct.id}",
            json={"lensNamespace": "lens-distinct-new"},
        )
        assert patched.status_code == 200, patched.text
        body = patched.json()
        assert body["cluster"]["lensNamespace"] == "lens-distinct-new"
        assert body["cluster"]["gatewayNamespace"] == "gateway-distinct"
        assert body["plan"]["lensNamespace"] == "lens-distinct-new"
        assert body["plan"]["gateway"]["namespace"] == "gateway-distinct"

        _store_plan(client, shared, lensNamespace="lens-shared-old")
        moved = client.patch(
            f"/api/cluster/clusters/{shared.id}",
            json={"lensNamespace": "lens-shared-new"},
        )
        assert moved.status_code == 200, moved.text
        moved_body = moved.json()
        assert moved_body["cluster"]["lensNamespace"] == "lens-shared-new"
        assert moved_body["cluster"]["gatewayNamespace"] == "lens-shared-new"
        assert moved_body["plan"]["gateway"]["namespace"] == "lens-shared-new"


def test_patch_gateway_namespace_from_legacy_equal_existing_plan_preserves_lens_namespace_ownership():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = registry.create_cluster(
        "legacy-equal-gateway-patch",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
        lens_namespace="lens-control",
        gateway_namespace="lens-control",
    )
    raw = _plan_data(
        lensNamespace="lens-control",
        gateway={
            "provider": "gke",
            "namespace": "lens-control",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
    )
    assert "lensNamespaceMode" not in raw
    assert ClusterDao().set_provisioning_plan(cluster.id, raw) is True

    with TestClient(app) as client:
        patched = client.patch(
            f"/api/cluster/clusters/{cluster.id}",
            json={"gatewayNamespace": "gateway-data"},
        )
        assert patched.status_code == 200, patched.text
        body = patched.json()
        assert body["cluster"]["lensNamespace"] == "lens-control"
        assert body["cluster"]["gatewayNamespace"] == "gateway-data"
        assert body["plan"]["gateway"]["namespace"] == "gateway-data"
        assert service._namespace_created_by_lens(cluster.id, "lens-control") is False


def test_put_plan_splitting_legacy_equal_existing_plan_preserves_lens_namespace_ownership():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = registry.create_cluster(
        "legacy-equal-gateway-put",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
        lens_namespace="lens-control",
        gateway_namespace="lens-control",
    )
    raw = _plan_data(
        lensNamespace="lens-control",
        gateway={
            "provider": "gke",
            "namespace": "lens-control",
            "namespaceMode": "existing",
            "name": "lens-gateway",
        },
    )
    assert "lensNamespaceMode" not in raw
    assert ClusterDao().set_provisioning_plan(cluster.id, raw) is True

    with TestClient(app) as client:
        saved = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                lensNamespace="lens-control",
                gateway={
                    "provider": "gke",
                    "namespace": "gateway-data",
                    "namespaceMode": "existing",
                    "name": "lens-gateway",
                },
            ),
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["plan"]["gateway"]["namespace"] == "gateway-data"
        assert service._namespace_created_by_lens(cluster.id, "lens-control") is False


def test_put_plan_rejects_gateway_namespace_change_with_malformed_stored_plan_after_execution_started():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = registry.create_cluster(
        "malformed-gateway-immutable",
        "",
        _kubeconfig_with_namespace("lens-edit"),
        draft=True,
        lens_namespace="lens-control",
        gateway_namespace="gateway-one",
    )
    assert (
        ClusterDao().set_provisioning_plan(
            cluster.id,
            {"gateway": {"provider": "istio", "namespace": "g", "name": "g"}, "unexpected": True},
        )
        is True
    )
    ClusterDao().set_execution_operations(cluster.id, {"gateway.namespace": "admin_done"})

    with TestClient(app) as client:
        put = client.put(
            f"/api/cluster/clusters/{cluster.id}/plan",
            json=_plan_data(
                lensNamespace="lens-control",
                gateway={
                    "provider": "gke",
                    "namespace": "gateway-two",
                    "namespaceMode": "existing",
                    "name": "lens-gateway",
                },
            ),
        )
        assert put.status_code == 409, put.text
        assert put.json()["code"] == "gateway_namespace_immutable"
