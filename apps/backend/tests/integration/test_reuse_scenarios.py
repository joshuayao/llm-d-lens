"""User-facing scenarios for reusing one kept Lens namespace across cluster records.

Each test reproduces a failure real users hit while onboarding successive
cluster registrations (A -> B -> C) against the same physical cluster and the
same kept Lens namespace. The scenarios intentionally exercise the same public
seams permission-check, deploy, storage and the delete dialog use, so an
internal regression shows up here even when the focused unit tests still pass.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.cluster import component_detection, registry
from llm_d_lens.cluster.evaluator import (
    LENS_NAMESPACE_OPERATOR_ROLE_NAME,
    OperationReport,
    namespace_operator_role_manifest,
)
from llm_d_lens.cluster.operations import build_operations
from llm_d_lens.cluster.plan import normalize_plan
from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.deploy import capabilities as deploy_capabilities
from llm_d_lens.deploy import namespace_pool
from llm_d_lens.deploy.providers.configuration_manifest import ConfigurationManifestAdapter
from llm_d_lens.infrastructure.network import hostinfo
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.model_service.contracts import ModelServiceGroup, ModelServiceMember
from llm_d_lens.model_service.gateway_ops import ClusterGatewayCapabilities, GatewayOpsService

cluster_router = importlib.import_module("llm_d_lens.cluster.router")

LENS_NAMESPACE = "lens-kept"
CLUSTER_A = "cluster-a"
CLUSTER_B = "cluster-b"
CLUSTER_C = "cluster-c"
POOL_NAMESPACE = "lens-deploy-07"


def _plan_payload(**overrides) -> dict:
    data = {
        "lensNamespace": LENS_NAMESPACE,
        "gateway": {
            "provider": "istio",
            "namespace": LENS_NAMESPACE,
            "namespaceMode": "existing",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
        "accelerators": [{"vendor": "intel", "mode": "dra"}],
        "storage": {
            "kind": "local-disk",
            "namespaceMode": "existing",
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "hostPath": "/data/models",
            "volumeId": "storage-new",
        },
        "hfTokenSecret": {
            "tokenSource": "existing-secret:hf-token-kept",
            "secretName": "hf-token-kept",
            "secretNamespace": LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        "modelCache": {"enabled": False},
        "stack": {
            "lwsEnabled": True,
            "lwsVersion": "v1.0.0",
            "crdsEnabled": True,
            "imagePrepullEnabled": False,
        },
        "runtime": {"inotifyEnabled": False},
        "monitoring": {"enabled": True, "mode": "existing", "namespace": "monitoring"},
        "spec": {"replicas": 1},
    }
    data.update(overrides)
    return data


def _plan(cluster_id: str, **overrides):
    return normalize_plan(_plan_payload(**overrides), cluster_id=cluster_id)


def _entry(
    key: str,
    state: str,
    *,
    namespace: str | None = LENS_NAMESPACE,
    version: str | None = None,
    required_version: str | None = None,
) -> dict:
    entry: dict = {"key": key, "state": state}
    if namespace:
        entry["namespace"] = namespace
    if version:
        entry["version"] = version
    if required_version:
        entry["requiredVersion"] = required_version
    return entry


def _record_data(
    cluster_id: str,
    components: dict[str, dict],
    *,
    operation_states: dict[str, str] | None = None,
    storage_sources: dict[str, dict] | None = None,
) -> dict[str, str]:
    data = {
        "status": "complete",
        "clusterId": cluster_id,
        "completedAt": "2026-01-01T00:00:00Z",
    }
    for key, entry in components.items():
        safe = component_detection._marker_key(key)
        data[f"component.{safe}.key"] = key
        data[f"component.{safe}.state"] = str(entry["state"])
        for field in ("namespace", "version", "requiredVersion", "controllerNamespace", "clusterId"):
            value = entry.get(field)
            if value:
                data[f"component.{safe}.{field}"] = str(value)
    for operation_id, state in (operation_states or {}).items():
        data[f"op.{operation_id}.state"] = state
    for pvc_name, source in (storage_sources or {}).items():
        data[f"storage.{pvc_name}.pvcName"] = pvc_name
        data[f"storage.{pvc_name}.sourceKind"] = str(source["kind"])
        for field in ("hostPath", "nfsServer", "nfsPath"):
            if source.get(field):
                data[f"storage.{pvc_name}.{field}"] = str(source[field])
    return data


class _AllForbiddenRunner:
    """Live detection is unreadable; only the administrator record is evidence."""

    def __init__(self, record: dict) -> None:
        self.record = record
        self.calls: list[list[str]] = []

    async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
        argv = [str(item) for item in argv]
        self.calls.append(argv)
        if argv[:3] == ["kubectl", "get", "configmap"] and argv[3] == component_detection.ADMIN_VERIFICATION_CONFIGMAP:
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.record}), "")
        if argv[:3] == ["kubectl", "get", "--raw"]:
            return CommandResult(tuple(argv), 1, "", "Forbidden")
        if argv[:2] == ["helm", "list"]:
            return CommandResult(tuple(argv), 0, "[]", "")
        return CommandResult(tuple(argv), 1, "", "Forbidden")


def _ready_report(state) -> OperationReport:
    return OperationReport(
        plan_hash=state.plan_hash,
        plan_version=state.plan_version,
        status="ready",
        sufficient=True,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[],
        missing=[],
        marker={"namespace": "lens-edit", "name": "marker", "status": "missing", "verified": False},
    )


# ---------------------------------------------------------------------------
# (a) gateway.authz: the policy path and record op state belong to one record
# ---------------------------------------------------------------------------


def _authz_runner(path_prefix: str):
    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"groups": [{"name": "networking.istio.io"}, {"name": "gateway.networking.k8s.io"}]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "envoyfilters.networking.istio.io"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-inference-gateway-authz", "namespace": LENS_NAMESPACE},
                                    "spec": {
                                        "configPatches": [
                                            {
                                                "patch": {
                                                    "value": {
                                                        "typed_config": {"http_service": {"path_prefix": path_prefix}}
                                                    }
                                                }
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [{"metadata": {"name": "lens-authz", "namespace": LENS_NAMESPACE}}]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": LENS_NAMESPACE},
                                    "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:2] == ["helm", "list"]:
                return CommandResult(tuple(argv), 0, "[]", "")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    return _Runner()


@pytest.mark.asyncio
async def test_reused_namespace_gateway_authz_policy_path_must_belong_to_the_current_record():
    plan = _plan(CLUSTER_C)

    stale = await component_detection.detect_components(
        _authz_runner(f"/api/v1/internal/model-gateway/authorize/cluster/{CLUSTER_A}"),
        plan,
        cluster_id=CLUSTER_C,
    )
    current = await component_detection.detect_components(
        _authz_runner(f"/api/v1/internal/model-gateway/authorize/cluster/{CLUSTER_C}"),
        plan,
        cluster_id=CLUSTER_C,
    )

    # An authz policy rendered for an older record points every request at the
    # wrong cluster id; it must be reapplied for C.
    assert not stale["gateway.authz"].is_skipped
    assert current["gateway.authz"].is_skipped


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record_cluster", "satisfied"),
    [(CLUSTER_A, False), (CLUSTER_B, False), (CLUSTER_C, True)],
)
async def test_reused_namespace_gateway_authz_record_state_is_scoped_to_the_current_record(
    monkeypatch, record_cluster, satisfied
):
    plan = _plan(CLUSTER_C)
    state = SimpleNamespace(plan=plan, plan_hash="h" * 64, plan_version=plan.plan_version)
    record = _record_data(
        record_cluster,
        {"gateway.authz": _entry("gateway.authz", "skipped-existing")},
        operation_states={"gateway.authz": "done"},
    )

    async def fake_evidence(*_args, **_kwargs):
        return record, component_detection.ADMIN_VERIFICATION_SOURCE

    async def fake_component_states(_cluster, current_state, **_kwargs):
        return {
            spec.key: {
                "state": (
                    component_detection.COMPONENT_STATE_UNKNOWN
                    if spec.key == "gateway.authz"
                    else component_detection.COMPONENT_STATE_SKIPPED
                )
            }
            for spec in component_detection.component_specs(current_state.plan, cluster_id=_cluster.id)
        }

    async def fake_evaluate(*_args, **_kwargs):
        return _ready_report(state)

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(component_detection, "read_admin_evidence", fake_evidence)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())
    monkeypatch.setattr(cluster_router, "_plan_component_states", fake_component_states)
    monkeypatch.setattr(cluster_router, "evaluate_operations", fake_evaluate)
    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)

    _operations, report = await cluster_router._evaluate_plan_operations(
        SimpleNamespace(id=CLUSTER_C), state, use_cache=False
    )

    admin_ids = {entry["id"] for entry in report.admin_operations}
    assert ("gateway.authz" in admin_ids) is (not satisfied)


# ---------------------------------------------------------------------------
# (b) cluster-wide components stay satisfied from any earlier record
# ---------------------------------------------------------------------------


def test_reused_namespace_keeps_cluster_wide_components_satisfied_from_older_records():
    plan = _plan(CLUSTER_C)
    specs = {spec.key: spec for spec in component_detection.component_specs(plan, cluster_id=CLUSTER_C)}
    cluster_wide = [
        key for key in ("gateway.crds", "stack.crds", "lws.crds", "lws", "nfd", "accelerator:intel:dra") if key in specs
    ]
    assert {"gateway.crds", "stack.crds", "lws.crds", "lws", "nfd", "accelerator:intel:dra"} <= set(cluster_wide)

    components = {}
    for key in cluster_wide:
        spec = specs[key]
        components[key] = _entry(
            key,
            "skipped-existing",
            namespace=spec.namespace,
            version=spec.required_version,
            required_version=spec.required_version,
        )

    unknown = {
        spec.key: component_detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=component_detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
        for spec in specs.values()
    }
    components["gateway.authz"] = {
        **_entry("gateway.authz", "installed", namespace=LENS_NAMESPACE),
        "clusterId": CLUSTER_A,
    }
    merged = component_detection.merge_admin_record_results(
        unknown,
        _record_data(CLUSTER_A, components),
        list(specs.values()),
        cluster_id=CLUSTER_C,
    )

    for key in cluster_wide:
        assert merged[key].is_skipped, key
    # The shared Gateway's authz stays per-record: an entry written for record A
    # must not prove record C even though the top-level record clusterId matches.
    assert merged["gateway.authz"].state == component_detection.COMPONENT_STATE_UNKNOWN


# ---------------------------------------------------------------------------
# (c) a pool bootstrap marker written by record A still authorizes deploy C
# ---------------------------------------------------------------------------


def _pool_marker() -> dict:
    return {
        "present": True,
        "status": "completed",
        "clusterId": CLUSTER_A,
        "namespace": POOL_NAMESPACE,
        "eppAuthDelegator": "applied",
        "eppSubjectScope": "namespace_serviceaccounts",
        "eppServiceAccounts": ["optimized-baseline-epp"],
        "subjectKind": "ServiceAccount",
        "subjectName": "system:serviceaccount:lens-edit:lens-edit",
    }


@pytest.mark.asyncio
async def test_pool_marker_from_an_old_identity_still_covers_epp_for_a_scoped_edit_identity():
    marker = {**_pool_marker(), "subjectName": "system:serviceaccount:lens-edit:old-sa"}
    current = "system:serviceaccount:lens-edit:new-sa"

    specs = deploy_capabilities._ssar_operation_specs(
        namespace=POOL_NAMESPACE,
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker=marker,
        epp_service_accounts=["optimized-baseline-epp"],
        satellite_storage=None,
        epp_coverage=None,
    )

    assert next(op for op in specs if op["id"] == "deploy.epp_auth_delegator")["required"] is False
    # The same marker does not prove the new identity's own operator RBAC.
    assert not deploy_capabilities.bootstrap_marker_authorizes(
        marker,
        namespace=POOL_NAMESPACE,
        cluster_id=CLUSTER_C,
        subject=current,
    )


@pytest.mark.asyncio
async def test_pool_bootstrap_marker_from_an_older_cluster_record_authorizes_deploy_under_c():
    marker = _pool_marker()
    subject = "system:serviceaccount:lens-edit:lens-edit"
    assert deploy_capabilities.bootstrap_marker_authorizes(
        marker,
        namespace=POOL_NAMESPACE,
        cluster_id=CLUSTER_C,
        subject=subject,
        require_epp=True,
    )
    # The permission preflight sees no administrator work: EPP coverage is
    # proven by the marker when the edit identity cannot read CRBs.
    specs = deploy_capabilities._ssar_operation_specs(
        namespace=POOL_NAMESPACE,
        uses_storage=False,
        uses_router=True,
        uses_lws=False,
        namespace_exists=True,
        marker=marker,
        epp_service_accounts=["optimized-baseline-epp"],
        satellite_storage=None,
        epp_coverage=None,
    )
    assert next(op for op in specs if op["id"] == "deploy.epp_auth_delegator")["required"] is False
    # The deploy-time router-RBAC 403 fallback accepts the same marker.
    assert (
        ConfigurationManifestAdapter._marker_matches_target(
            marker,
            namespace=POOL_NAMESPACE,
            cluster_id=CLUSTER_C,
            subject=subject,
            epp_service_accounts=["optimized-baseline-epp"],
            require_epp=True,
        )
        is True
    )
    # A non-pool namespace still rejects the foreign registration id.
    assert not deploy_capabilities.bootstrap_marker_authorizes(
        {**marker, "namespace": "lens-team"},
        namespace="lens-team",
        cluster_id=CLUSTER_C,
        subject=subject,
        require_epp=True,
    )

    class _MarkerRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            return CommandResult(tuple(str(item) for item in argv), 0, json.dumps({"data": marker}), "")

    assert await namespace_pool._marker_grants_epp(_MarkerRunner(), POOL_NAMESPACE, CLUSTER_C) is True


# ---------------------------------------------------------------------------
# (d) satellites labelled with the retained volume's older id are accepted
# ---------------------------------------------------------------------------


def test_satellite_storage_labelled_with_an_older_volume_id_is_accepted_via_owner_aliases():
    cluster = registry.create_cluster("satellite-alias", "", "kubeconfig: {}", draft=True)
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda stored: {
            **stored,
            "storageOwnerAliases": {"storage-new": ["storage-old"]},
        },
    )
    plan = _plan(cluster.id)
    spec = next(
        item
        for item in component_detection.component_specs(plan, cluster_id=cluster.id)
        if item.key == "storage-satellites:storage-new"
    )
    assert "storage-old" in spec.storage_owner_ids

    class _SatelliteRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            namespace = str(argv[argv.index("--namespace") + 1])
            return CommandResult(
                tuple(str(item) for item in argv),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {
                                    "name": spec.storage_pvc_name,
                                    "namespace": namespace,
                                    "labels": {"prism.ai/storage-volume-id": "storage-old"},
                                },
                                "status": {"phase": "Bound"},
                            }
                        ]
                    }
                ),
                "",
            )

    result = asyncio.run(
        component_detection.detect_component(
            component_detection._Inventory(_SatelliteRunner()),
            spec,
        )
    )
    assert result.state == component_detection.COMPONENT_STATE_SKIPPED


# ---------------------------------------------------------------------------
# (e) storage source: admin record resolves it; a PVC annotation is a prefill
# ---------------------------------------------------------------------------


class _InspectRunner:
    def __init__(self, namespace: str, *, record: dict | None = None, annotations: dict | None = None) -> None:
        self.namespace = namespace
        self.record = record
        self.annotations = annotations or {}

    async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
        argv = [str(item) for item in argv]
        if argv[:3] == ["kubectl", "get", "namespace"] and argv[3] == self.namespace:
            return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": self.namespace}}), "")
        if argv[:3] == ["kubectl", "get", "serviceaccount"] and argv[3] == "default":
            return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": "default"}}), "")
        if argv[:3] == ["kubectl", "get", "persistentvolumeclaims"]:
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {
                                    "name": "prism-storage-storage-record",
                                    "labels": {"prism.ai/storage-volume-id": "storage-record"},
                                    "annotations": self.annotations,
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
        if argv[:4] == ["kubectl", "get", "configmap", component_detection.ADMIN_VERIFICATION_CONFIGMAP]:
            if self.record is None:
                return CommandResult(tuple(argv), 1, "", "NotFound")
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.record}), "")
        if argv[:3] == ["kubectl", "get", "pv"]:
            return CommandResult(tuple(argv), 1, "", "Forbidden")
        if argv[:3] == ["kubectl", "get", "secrets"] or argv[:3] == ["kubectl", "get", "secret"]:
            return CommandResult(tuple(argv), 1, "", "Forbidden")
        return CommandResult(tuple(argv), 1, "", "NotFound")


def _inspect_cluster(name: str) -> registry.Cluster:
    return registry.create_cluster(name, "", "kubeconfig: {}", draft=True)


def _inspect(monkeypatch, cluster, runner, record, namespace: str):
    async def fake_detect(_runner, _plan, **_kwargs):
        return {}, record

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: runner)
    monkeypatch.setattr(cluster_router, "local_host_addresses", lambda: ["10.0.0.9"])
    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )
    assert response.status_code == 200, response.text
    return response.json()


def test_inspect_does_not_record_a_gateway_uid_for_a_draft(monkeypatch):
    namespace = "lens-inspect-draft"
    cluster = _inspect_cluster("inspect-draft-gateway-uid")

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "namespace"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"name": namespace}}), "")
            if argv[:2] == ["kubectl", "get"] and argv[2] in {"gateways", "gateway"}:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "name": "lens-inference-gateway",
                                        "namespace": namespace,
                                        "uid": "gw-uid",
                                    },
                                    "spec": {"gatewayClassName": "istio"},
                                    "status": {"conditions": [{"type": "Programmed", "status": "True"}]},
                                }
                            ]
                        }
                    ),
                    "",
                )
            return CommandResult(tuple(argv), 1, "", "NotFound")

    recorded: list[tuple[str, str]] = []

    def reject(cluster_id, uid):
        recorded.append((cluster_id, uid))
        raise AssertionError("a draft must never record a Gateway UID")

    async def fake_detect(_runner, _plan, **_kwargs):
        return {}, {}

    monkeypatch.setattr(component_detection, "detect_components_with_admin_record_and_record", fake_detect)
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: _Runner())
    monkeypatch.setattr(cluster_router, "local_host_addresses", lambda: [])
    monkeypatch.setattr(registry, "record_gateway_uid", reject)

    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": namespace},
        )

    assert response.status_code == 200, response.text
    assert recorded == []


def test_inspect_suggests_an_unlabelled_model_cache_pvc_by_default(monkeypatch):
    namespace = "lens-admin-storage"
    cluster = _inspect_cluster("inspect-unlabelled-storage")

    def _pvc(name: str, access: str, capacity: str) -> dict:
        return {
            "metadata": {"name": name, "namespace": namespace},
            "spec": {"volumeName": f"{name}-pv", "accessModes": [access]},
            "status": {"phase": "Bound", "capacity": {"storage": capacity}},
        }

    class _Runner:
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
                                _pvc("small-rwo", "ReadWriteOnce", "10Gi"),
                                _pvc("big-rwx", "ReadWriteMany", "100Gi"),
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "pv"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    body = _inspect(monkeypatch, cluster, _Runner(), {}, namespace)

    adopt = body["suggestions"]["storage"]["adoptExisting"]
    assert adopt["pvcName"] == "big-rwx"
    assert adopt["storageName"] == "big-rwx"
    assert adopt["accessMode"] == "ReadWriteMany"
    assert body["storage"]["pvcName"] == "big-rwx"
    assert {candidate["pvcName"] for candidate in body["storageCandidates"]} == {"small-rwo", "big-rwx"}


def _legacy_authz_runner(namespace: str, old_id: str, *, policy_readable: bool = True):
    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if argv[:3] == ["kubectl", "get", "envoyfilters.networking.istio.io"]:
                if not policy_readable:
                    return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-inference-gateway-authz", "namespace": namespace},
                                    "spec": {
                                        "workloadSelector": {
                                            "labels": {
                                                "gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"
                                            }
                                        },
                                        "configPatches": [
                                            {
                                                "patch": {
                                                    "value": {
                                                        "typed_config": {
                                                            "http_service": {
                                                                "path_prefix": (
                                                                    "/api/v1/internal/model-gateway/authorize/"
                                                                    f"cluster/{old_id}"
                                                                )
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        ],
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "destinationrules.networking.istio.io"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": namespace},
                                    "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "gateway"]:
                return CommandResult(tuple(argv), 0, json.dumps({"metadata": {"uid": "gateway-uid"}}), "")
            if argv[:2] == ["helm", "list"]:
                return CommandResult(tuple(argv), 0, "[]", "")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    return _Runner()


@pytest.mark.asyncio
async def test_draft_reusing_a_uid_keyed_authz_policy_needs_no_admin_op(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    namespace = LENS_NAMESPACE
    draft = registry.create_cluster("uid-draft", "", "kubeconfig: {}", draft=True)
    plan = _plan(draft.id)
    live_uid = str(uuid.uuid4())

    class _Runner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if argv[:3] == ["kubectl", "get", "gateway"] and "jsonpath={.metadata.uid}" in argv:
                return CommandResult(tuple(argv), 0, live_uid, "")
            if argv[:3] == ["kubectl", "get", "envoyfilters.networking.istio.io"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-inference-gateway-authz", "namespace": namespace},
                                    "spec": {
                                        "workloadSelector": {
                                            "labels": {
                                                "gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"
                                            }
                                        },
                                        "configPatches": [
                                            {
                                                "patch": {
                                                    "value": {
                                                        "typed_config": {
                                                            "http_service": {
                                                                "path_prefix": (
                                                                    "/api/v1/internal/model-gateway/authorize/"
                                                                    f"gateway/{live_uid}"
                                                                )
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        ],
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "destinationrules.networking.istio.io"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": namespace},
                                    "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:2] == ["helm", "list"]:
                return CommandResult(tuple(argv), 0, "[]", "")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    results = await component_detection.detect_components(_Runner(), plan, cluster_id=draft.id)

    assert results["gateway.authz"].is_skipped
    assert registry.gateway_uid_for_cluster(draft.id) is None

    states = {key: {"state": result.state} for key, result in results.items()}
    operations = build_operations(plan, cluster_id=draft.id)
    filtered = cluster_router._filter_skipped_component_operations(operations, states)
    assert "gateway.authz" not in {operation.id for operation in filtered}


@pytest.mark.asyncio
async def test_reused_namespace_with_legacy_authz_policy_needs_no_admin_op(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    namespace = LENS_NAMESPACE
    new = registry.create_cluster("legacy-scenario", "", "kubeconfig: {}", draft=False)
    old = registry.create_cluster("legacy-scenario-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    registry.invalidate_legacy_authz_index()
    plan = _plan(new.id)

    results = await component_detection.detect_components(
        _legacy_authz_runner(namespace, old_id), plan, cluster_id=new.id
    )

    assert results["gateway.authz"].is_skipped
    assert registry.legacy_authz_cluster_ids(new.id) == (old_id,)

    operations = build_operations(plan, cluster_id=new.id)
    state = SimpleNamespace(plan=plan, plan_hash="h" * 64, plan_version=plan.plan_version)

    async def allowed(*_args, **_kwargs):
        return True

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", allowed)
    updated = await cluster_router._reclassify_lens_namespace_rbac(
        _report_without_admin(),
        cluster=SimpleNamespace(id=new.id),
        state=state,
        operations=operations,
    )

    assert updated.admin_operations == []


@pytest.mark.asyncio
async def test_unreadable_legacy_authz_policy_is_proven_by_the_admin_record(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    namespace = LENS_NAMESPACE
    new = registry.create_cluster("legacy-scenario-record", "", "kubeconfig: {}", draft=False)
    old = registry.create_cluster("legacy-scenario-record-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    registry.invalidate_legacy_authz_index()
    live_uid = str(uuid.uuid4())
    registry.record_gateway_uid(new.id, live_uid)
    record_data = {
        "clusterId": old_id,
        "completedAt": "2026-01-01T00:00:00Z",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "installed",
        "component.gateway.authz.clusterId": old_id,
        "component.gateway.authz.gatewayUid": live_uid,
    }
    plan = _plan(new.id)

    class _Runner(_legacy_authz_runner(namespace, old_id, policy_readable=False).__class__):
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "configmap"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record_data}), "")
            return await super().run(argv, input=input, timeout=timeout, **_kwargs)

    results, _evidence = await component_detection.detect_components_with_admin_record_and_record(
        _Runner(), plan, cluster_id=new.id, persist_record=False
    )

    assert results["gateway.authz"].is_skipped
    assert registry.legacy_authz_cluster_ids(new.id) == (old_id,)


def test_gateway_authz_operation_is_a_permission_driven_lens_fallback(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    plan = _plan(CLUSTER_C)
    operations = {operation.id: operation for operation in build_operations(plan, cluster_id=CLUSTER_C)}

    authz = operations["gateway.authz"]

    assert authz.lens_fallback is True
    rendered = "\n".join(json.dumps(document) for document in authz.apply.manifests)
    assert "__LENS_GATEWAY_UID__" in rendered


def test_storage_source_resolves_from_the_admin_record_when_the_pv_is_unreadable(monkeypatch):
    namespace = "lens-system-record-source"
    cluster = _inspect_cluster("inspect-record-source")
    record = _record_data(
        CLUSTER_A,
        {},
        storage_sources={
            "prism-storage-storage-record": {
                "kind": "nfs",
                "nfsServer": "nfs.example.test",
                "nfsPath": "/exports/models",
            }
        },
    )

    body = _inspect(
        monkeypatch,
        cluster,
        _InspectRunner(namespace, record=record),
        record,
        namespace,
    )

    storage = body["storage"]
    assert storage["kind"] == "nfs"
    assert storage["nfsServer"] == "nfs.example.test"
    assert storage["source"] == "admin-record"
    assert storage["sourceVerified"] is True
    adopt = body["suggestions"]["storage"]["adoptExisting"]
    assert adopt["sourceOrigin"] == "admin-record"
    assert adopt["sourceVerified"] is True


def test_storage_source_from_a_pvc_annotation_is_a_prefill_and_unverified(monkeypatch):
    namespace = "lens-system-annotation-source"
    cluster = _inspect_cluster("inspect-annotation-source")
    annotations = {
        "prism.ai/storage-source-kind": "local-disk",
        "prism.ai/storage-source-host-path": "/mnt/data/huggingface-cache",
    }

    body = _inspect(
        monkeypatch,
        cluster,
        _InspectRunner(namespace, annotations=annotations),
        {},
        namespace,
    )

    storage = body["storage"]
    assert storage["kind"] == "local-disk"
    assert storage["hostPath"] == "/mnt/data/huggingface-cache"
    assert storage["source"] == "pvc-annotation"
    assert storage["sourceVerified"] is False
    adopt = body["suggestions"]["storage"]["adoptExisting"]
    assert adopt["sourceOrigin"] == "pvc-annotation"
    assert adopt["sourceVerified"] is False


# ---------------------------------------------------------------------------
# (f) an existing HF Secret means no token is needed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_existing_hf_secret_is_reused_without_a_token():
    class _SecretRunner:
        async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "secrets"]:
                return CommandResult(tuple(argv), 1, "", "Forbidden")
            if argv[:3] == ["kubectl", "get", "secret"] and argv[3] == "shared-hf-token":
                return CommandResult(tuple(argv), 0, json.dumps({"data": {"HF_TOKEN": "aGVsbG8="}}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    secret = await cluster_router._inspect_hf_secret(
        _SecretRunner(),
        LENS_NAMESPACE,
        CLUSTER_C,
        recorded_name="shared-hf-token",
    )
    assert secret == {
        "name": "shared-hf-token",
        "namespace": LENS_NAMESPACE,
        "candidates": ["shared-hf-token"],
    }


# ---------------------------------------------------------------------------
# gateway attach by an edit identity without route writes (RBAC handoff)
# ---------------------------------------------------------------------------


def _report_without_admin() -> OperationReport:
    return OperationReport(
        plan_hash="h" * 64,
        plan_version=1,
        status="ready",
        sufficient=True,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_operations=[],
        admin_operations=[],
        lens_operations=[],
        blocked_operations=[],
        missing=[],
        marker={"namespace": "lens-edit", "name": "marker", "status": "missing", "verified": False},
    )


def test_lens_namespace_operator_role_grants_model_service_route_writes():
    plan = _plan(CLUSTER_C)
    checks = cluster_router._lens_namespace_operator_checks([], LENS_NAMESPACE, [], plan=plan)
    role = namespace_operator_role_manifest(LENS_NAMESPACE, checks, role_name=LENS_NAMESPACE_OPERATOR_ROLE_NAME)

    def granted(api_group: str, resource: str) -> set[str]:
        return {
            verb
            for rule in role["rules"]
            if api_group in (rule.get("apiGroups") or []) and resource in (rule.get("resources") or [])
            for verb in (rule.get("verbs") or [])
        }

    assert {"get", "list", "create", "update", "patch", "delete"} <= granted("gateway.networking.k8s.io", "httproutes")
    assert {"get", "list", "create", "update", "patch", "delete"} <= granted("", "configmaps")


def test_lens_namespace_operator_checks_produce_unique_review_keys(monkeypatch):
    from llm_d_lens.cluster import evaluator

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    plan = _plan(CLUSTER_C)
    operations = build_operations(plan, cluster_id=CLUSTER_C)
    checks = cluster_router._lens_namespace_operator_checks(operations, LENS_NAMESPACE, [], plan=plan)

    keys = [evaluator._resource_key(check, LENS_NAMESPACE) for check in checks if check.scope == "namespace"]
    assert keys
    assert len(keys) == len(set(keys))


@pytest.mark.asyncio
async def test_allow_all_ssar_runner_does_not_add_lens_namespace_rbac(monkeypatch):
    from llm_d_lens.cluster import evaluator

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    plan = _plan(CLUSTER_C)
    operations = build_operations(plan, cluster_id=CLUSTER_C)
    state = SimpleNamespace(plan=plan, plan_hash="h" * 64, plan_version=plan.plan_version)

    class _AllowAllRunner:
        async def run(self, argv, *, input=None, timeout=None, env=None, **_kwargs):  # noqa: A002
            if list(argv[:3]) == ["kubectl", "create", "-o"]:
                body = json.loads(input)
                answers = [
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectAccessReview",
                        "spec": item["spec"],
                        "status": {"allowed": True},
                    }
                    for item in body["items"]
                ]
                return CommandResult(
                    tuple(argv), 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": answers}), ""
                )
            return CommandResult(tuple(argv), 0, "{}", "")

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: _AllowAllRunner())
    monkeypatch.setattr(evaluator, "_validate_egress", lambda *_a, **_k: None)

    updated = await cluster_router._reclassify_lens_namespace_rbac(
        _report_without_admin(),
        cluster=SimpleNamespace(id=CLUSTER_C),
        state=state,
        operations=operations,
    )

    assert not any(entry["id"] == cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID for entry in updated.admin_operations)


@pytest.mark.asyncio
async def test_reused_namespace_gateway_attach_surfaces_lens_namespace_rbac_for_an_edit_identity(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    plan = _plan(CLUSTER_C)
    state = SimpleNamespace(plan=plan, plan_hash="h" * 64, plan_version=plan.plan_version)
    operations = build_operations(plan, cluster_id=CLUSTER_C)

    async def denied(*_args, **_kwargs):
        return False

    async def missing(*_args, **_kwargs):
        return [{"reason": "missing httproutes write"}]

    monkeypatch.setattr(cluster_router, "check_namespace_operator_permissions", denied)
    monkeypatch.setattr(cluster_router, "namespace_operator_missing_permissions", missing)

    updated = await cluster_router._reclassify_lens_namespace_rbac(
        _report_without_admin(),
        cluster=SimpleNamespace(id=CLUSTER_C),
        state=state,
        operations=operations,
    )

    rbac = next(
        entry for entry in updated.admin_operations if entry["id"] == cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID
    )
    assert rbac["missing"] == [{"reason": "missing httproutes write"}]
    assert updated.sufficient is False
    assert {entry["id"] for entry in updated.admin_operations} == {cluster_router.LENS_NAMESPACE_RBAC_OPERATION_ID}


def _seed_model_service(cluster_id: str) -> None:
    from llm_d_lens.db.dao.model_service_group import ModelServiceGroupDao
    from llm_d_lens.db.dao.model_service_member import ModelServiceMemberDao

    group = ModelServiceGroupDao().create(
        ModelServiceGroup(
            name=f"public-model-{cluster_id}",
            model_ref="org/model",
            base_model="public-model",
            cluster_id=cluster_id,
        )
    )
    ModelServiceMemberDao().create(
        ModelServiceMember(
            group_id=group.id,
            execution_id=f"exec-{cluster_id}",
            cluster_id=cluster_id,
            target_namespace="lens-deploy-01",
            target_service="public-model-epp",
            target_port=8000,
            pool_name="lens-deploy-01/public-model",
            epp_ref="public-model-epp",
            endpoint_kind="llm-d-epp",
        )
    )


def _gateway_cluster() -> SimpleNamespace:
    return SimpleNamespace(
        id=CLUSTER_C,
        gateway_provider="istio",
        gateway_namespace=LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_port=None,
        gateway_authz_host=None,
        hf_token_secret_namespace="lens-edit",  # noqa: S106 - namespace fixture
        gateway_public_url=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("permitted", "has_pending_grant"), [(True, False), (False, True)])
async def test_reference_grant_applied_through_the_permitted_path_is_not_a_pending_operation(
    permitted, has_pending_grant
):
    _seed_model_service(CLUSTER_C)
    service = GatewayOpsService()
    caps = ClusterGatewayCapabilities(
        can_manage_gateway_config=True,
        can_reconcile_routes=True,
        access_mode="admin",
        can_read_gateway_namespace=False,
        can_port_forward_gateway=True,
        permitted_member_namespaces=frozenset({"lens-deploy-01"}) if permitted else frozenset(),
    )

    payload, _state, _names, _deletes = await service._build_remediation_plan(
        CLUSTER_C,
        _gateway_cluster(),
        mode="routes",
        marker_namespace="lens-edit",
        caps=caps,
    )

    reference_grants = [op for op in payload.pending_operations if op.kind == "ReferenceGrant"]
    assert bool(reference_grants) is has_pending_grant


# ---------------------------------------------------------------------------
# delete a deployment in a pool namespace
# ---------------------------------------------------------------------------


def test_pool_deployment_api_namespace_pool_and_delete_keep_the_namespace(tmp_path, monkeypatch):
    from llm_d_lens.deploy import executions
    from llm_d_lens.deploy.executions import DeploymentExecutionContext
    from llm_d_lens.deploy.runtime.composition import RestrictedKubectlRunner

    context = DeploymentExecutionContext(
        execution_id="exec-pool",
        run_id="run-pool",
        case_id="case-pool",
        status="ready",
        cluster_id=CLUSTER_C,
        cluster_session_id="session-pool",
        namespace=POOL_NAMESPACE,
        name="pool-model",
        display_name="",
        description="",
        model="org/model",
        backend="vllm",
        guide="optimized-baseline",
        endpoint=None,
        forwarded_endpoint=None,
        replicas=1,
        tensor_parallel_size=1,
        image="image",
        preserve_deployment=False,
        created_at=datetime.now(UTC),
    )
    assert context.api_payload()["namespace_pool"] is True

    cleaned: list[str] = []

    async def clean_resources(_runner, namespace):
        cleaned.append(str(namespace))
        return {"cleaned_up": True, "output": "cleaned", "error": None}

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.clean_namespace_resources", clean_resources)
    runner = RestrictedKubectlRunner(Path("/bin/true"), "qwen", 30)
    status, _stdout, _stderr = asyncio.run(
        runner._pool_namespace_command(["kubectl", "delete", "namespace", POOL_NAMESPACE])
    )
    assert status == 0
    assert cleaned == [POOL_NAMESPACE]

    cleanup_flags: list[bool] = []

    class _Worker:
        async def delete_case_execution(self, run_id, case_id, *, delete_namespace):
            assert (run_id, case_id) == ("run-pool", "case-pool")
            cleanup_flags.append(delete_namespace)

    class _Manager:
        def worker_for_run(self, _run_id):
            return _Worker()

    class _Store:
        def delete_execution(self, _execution_id):  # pragma: no cover - run_id path is used
            raise AssertionError("the run/case path should delete the execution")

    monkeypatch.setattr(executions, "_get_run_manager", lambda: _Manager())
    monkeypatch.setattr(executions, "_stop_execution_port_forward", AsyncMock())
    asyncio.run(
        executions._delete_execution_records(
            SimpleNamespace(
                execution_id="exec-pool",
                run_id="run-pool",
                case_id="case-pool",
                namespace=POOL_NAMESPACE,
                status="succeeded",
            ),
            delete_namespace=False,
            store=_Store(),
        )
    )
    assert cleanup_flags == [True]


# ---------------------------------------------------------------------------
# (g) an administrator prepared the namespace with plain llm-d, no Lens record
# ---------------------------------------------------------------------------


class TestAdminPreparedPlainLlmDNamespace:
    """An edit identity reuses an administrator-prepared namespace.

    The namespace has no Lens labels, the Gateway uses a custom GatewayClass
    (same Istio controller), CRDs are readable only through API discovery and
    there is no administrator verification record. Lens must still complete
    every flow without applying, patching or deleting an administrator object.
    """

    NAMESPACE = "llm-d-admin"

    @classmethod
    def _runner(cls):
        class _Runner:
            def __init__(self) -> None:
                self.calls: list[tuple[list[str], str | None]] = []

            @property
            def mutations(self) -> list[list[str]]:
                return [
                    cmd
                    for cmd, _input in self.calls
                    if cmd[:2] in (["kubectl", "apply"], ["kubectl", "patch"])
                    or (cmd[:1] == ["kubectl"] and "delete" in cmd[:4])
                    or (cmd[:1] == ["helm"] and {"install", "upgrade", "uninstall"} & set(cmd))
                ]

            async def run(self, argv, *, input=None, timeout=None, **_kwargs):  # noqa: A002
                cmd = [str(item) for item in argv]
                self.calls.append((cmd, input))
                if cmd[:3] == ["kubectl", "get", "namespace"] and cmd[3] == cls.NAMESPACE:
                    return CommandResult(tuple(cmd), 0, json.dumps({"metadata": {"name": cls.NAMESPACE}}), "")
                if cmd[:3] == ["kubectl", "get", "serviceaccount"] and cmd[3] == "default":
                    return CommandResult(tuple(cmd), 0, json.dumps({"metadata": {"name": "default"}}), "")
                if cmd[:2] == ["kubectl", "get"] and cmd[2] in {"gateways", "gateway"}:
                    return CommandResult(
                        tuple(cmd),
                        0,
                        json.dumps(
                            {
                                "items": [
                                    {
                                        "metadata": {"name": "admin-gw", "namespace": cls.NAMESPACE},
                                        "spec": {"gatewayClassName": "admin-istio"},
                                        "status": {
                                            "conditions": [
                                                {"type": "Accepted", "status": "True"},
                                                {"type": "Programmed", "status": "True"},
                                            ],
                                            "addresses": [{"value": "admin.example.test"}],
                                        },
                                    }
                                ]
                            }
                        ),
                        "",
                    )
                if cmd[:4] == ["kubectl", "get", "gatewayclass", "admin-istio"]:
                    return CommandResult(
                        tuple(cmd),
                        0,
                        json.dumps({"spec": {"controllerName": "istio.io/gateway-controller"}}),
                        "",
                    )
                if cmd[:3] == ["kubectl", "get", "customresourcedefinitions"]:
                    return CommandResult(tuple(cmd), 1, "", "Error from server (Forbidden): forbidden")
                if len(cmd) > 3 and cmd[:3] == ["kubectl", "get", "--raw"] and str(cmd[3]).startswith("/apis/"):
                    served = {
                        "/apis/gateway.networking.k8s.io/v1": ["gateways", "httproutes"],
                        "/apis/inference.networking.k8s.io/v1": ["inferencepools"],
                        "/apis/llm-d.ai/v1alpha2": ["inferencemodelrewrites"],
                    }.get(str(cmd[3]), [])
                    return CommandResult(
                        tuple(cmd),
                        0,
                        json.dumps({"resources": [{"name": name} for name in served]}),
                        "",
                    )
                if cmd[:4] == ["kubectl", "get", "--raw", "/apis"]:
                    return CommandResult(
                        tuple(cmd),
                        0,
                        json.dumps(
                            {
                                "groups": [
                                    {"name": "gateway.networking.k8s.io"},
                                    {"name": "networking.istio.io"},
                                ]
                            }
                        ),
                        "",
                    )
                if cmd[:2] == ["helm", "list"]:
                    return CommandResult(tuple(cmd), 0, "[]", "")
                if cmd[:3] == ["kubectl", "get", "secret"] and cmd[3] == "hf-token":
                    return CommandResult(tuple(cmd), 0, json.dumps({"data": {"HF_TOKEN": "aGVsbG8="}}), "")
                if cmd[:3] == ["kubectl", "get", "secrets"]:
                    return CommandResult(tuple(cmd), 1, "", "Error from server (Forbidden): forbidden")
                if cmd[:3] == ["kubectl", "get", "configmap"]:
                    return CommandResult(tuple(cmd), 1, "", "NotFound")
                return CommandResult(tuple(cmd), 0, json.dumps({"items": []}), "")

        return _Runner()

    @classmethod
    def _admin_plan(cls, cluster_id: str):
        return _plan(
            cluster_id,
            lensNamespace=cls.NAMESPACE,
            gateway={
                "provider": "istio",
                "namespace": cls.NAMESPACE,
                "namespaceMode": "existing",
                "name": "admin-gw",
            },
            hfTokenSecret={
                "tokenSource": "existing-secret:hf-token",
                "secretName": "hf-token",
                "secretNamespace": cls.NAMESPACE,
                "secretNamespaceMode": "existing",
            },
            monitoring={"enabled": True, "mode": "existing", "namespace": cls.NAMESPACE},
        )

    @pytest.mark.asyncio
    async def test_detection_reuses_the_custom_class_gateway_and_discovered_crds(self):
        runner = self._runner()
        plan = self._admin_plan(CLUSTER_C)

        results = await component_detection.detect_components(runner, plan, cluster_id=CLUSTER_C)

        assert results["gateway.manifests"].is_skipped
        assert results["gateway.crds"].is_skipped
        assert "API discovery" in (results["gateway.crds"].detail or "")
        assert runner.mutations == []

    @pytest.mark.asyncio
    async def test_hf_secret_is_reused_without_a_token(self):
        runner = self._runner()

        secret = await cluster_router._inspect_hf_secret(runner, self.NAMESPACE, CLUSTER_C)

        assert secret is not None
        assert secret["name"] == "hf-token"
        assert runner.mutations == []

    def test_delete_lens_namespace_keeps_the_administrator_namespace(self, monkeypatch):
        from llm_d_lens.cluster import service as cluster_service

        cluster = SimpleNamespace(
            id=CLUSTER_C,
            lens_namespace=self.NAMESPACE,
            gateway_provider="istio",
            gateway_namespace=self.NAMESPACE,
            gateway_name="admin-gw",
            gateway_port=None,
            gateway_authz_host=None,
            hf_token_secret_namespace=None,
            hf_token_secret_name=None,
        )
        plan = self._admin_plan(CLUSTER_C)
        monkeypatch.setattr(cluster_service, "_safe_load_plan", lambda _cid: (plan, "h" * 64))
        monkeypatch.setattr(cluster_service, "_safe_load_raw_plan", lambda _cid: None)
        monkeypatch.setattr(cluster_service, "_safe_kubeconfig_namespace", lambda _cid: "lens-edit")
        monkeypatch.setattr(cluster_service, "_cleanup_component_locations", lambda _cid: {})
        monkeypatch.setattr(cluster_service, "_namespace_created_by_lens", lambda _cid, _ns: None)

        inventory = cluster_service._build_cleanup_inventory(cluster)

        assert "gateway.namespace" not in {op.id for op in inventory.gateway_ops}
        assert "namespace" not in {op.kind for op in inventory.gateway_ops}

    def test_inspect_synthetic_plan_keeps_an_unknown_provider_unset(self):
        plan, suggestions = cluster_router._inspect_synthetic_plan(
            cluster_id=CLUSTER_C,
            namespace=self.NAMESPACE,
            gateway={"provider": None, "name": "admin-gw", "gatewayClassName": "admin-istio"},
            components={},
            storage=None,
            hf_secret=None,
            handoff_namespace="lens-edit",
            authz_present=False,
            authz_host=None,
            image_prepull=False,
        )

        assert suggestions["gateway"]["provider"] is None
        assert suggestions["gateway"]["providerKnown"] is False
        assert suggestions["gateway"]["gatewayClassName"] == "admin-istio"
        assert plan.gateway.gateway_class_name == "admin-istio"
        assert plan.gateway.namespace_mode == "existing"

    @pytest.mark.asyncio
    async def test_gateway_attach_with_a_recorded_uid_never_applies_a_gateway(self, monkeypatch):
        _seed_model_service(CLUSTER_C)
        monkeypatch.setattr(
            GatewayOpsService,
            "_live_gateway_uid",
            AsyncMock(return_value="11111111-1111-1111-1111-111111111111"),
        )
        cluster = SimpleNamespace(
            id=CLUSTER_C,
            gateway_provider="istio",
            gateway_namespace=self.NAMESPACE,
            gateway_name="admin-gw",
            gateway_port=None,
            gateway_authz_host="10.0.0.9",
            hf_token_secret_namespace="lens-edit",  # noqa: S106 - namespace fixture
            gateway_public_url=None,
        )
        caps = ClusterGatewayCapabilities(
            can_manage_gateway_config=False,
            can_reconcile_routes=True,
            access_mode="non_admin",
            can_read_gateway_namespace=False,
            can_port_forward_gateway=False,
            permitted_member_namespaces=frozenset({"lens-deploy-01"}),
        )

        payload, _state, _names, _deletes = await GatewayOpsService()._build_remediation_plan(
            CLUSTER_C,
            cluster,
            mode="gateway_repair",
            marker_namespace="lens-edit",
            caps=caps,
        )

        kinds = {op.kind for op in payload.pending_operations if op.action == "apply"}
        assert "Gateway" not in kinds
        assert "GatewayClass" not in kinds
        assert "Namespace" not in kinds
