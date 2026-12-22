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
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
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
from llm_d_lens.model_service import gateway_ops as gateway_ops_module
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
    metadata: dict | None = None,
) -> dict:
    entry: dict = {"key": key, "state": state}
    if namespace:
        entry["namespace"] = namespace
    if version:
        entry["version"] = version
    if required_version:
        entry["requiredVersion"] = required_version
    if metadata:
        entry["metadata"] = dict(metadata)
    return entry


def _crd_metadata(
    spec,
    *,
    verified: bool = True,
    versions: dict[str, str] | None = None,
) -> dict:
    pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
    return {
        "crdVersions": dict(versions) if versions is not None else pinned,
        "requiredCrdVersions": pinned,
        "versionVerified": verified,
        "versionSource": "admin-record" if verified else "crd-annotation",
    }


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
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        for field in ("crdVersions", "requiredCrdVersions"):
            if metadata.get(field):
                data[f"component.{safe}.{field}"] = component_detection._encode_crd_version_map(metadata[field])
        if "versionVerified" in metadata:
            data[f"component.{safe}.versionVerified"] = "true" if metadata["versionVerified"] is True else "false"
        if metadata.get("versionSource"):
            data[f"component.{safe}.versionSource"] = str(metadata["versionSource"])
    for operation_id, state in (operation_states or {}).items():
        data[f"op.{operation_id}.state"] = state
    for pvc_name, source in (storage_sources or {}).items():
        data[f"storage.{pvc_name}.pvcName"] = pvc_name
        data[f"storage.{pvc_name}.sourceKind"] = str(source["kind"])
        if source.get("ownerId"):
            data[f"storage.{pvc_name}.ownerId"] = str(source["ownerId"])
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
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": LENS_NAMESPACE},
                                    "spec": {
                                        "ports": [
                                            {
                                                "name": "http",
                                                "port": 8081,
                                                "targetPort": 8084,
                                                "protocol": "TCP",
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ),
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
                                    "subsets": [
                                        {
                                            "addresses": [{"ip": "10.0.0.9"}],
                                            "ports": [{"name": "http", "port": 8084, "protocol": "TCP"}],
                                        }
                                    ],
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
async def test_reused_namespace_gateway_authz_policy_path_must_belong_to_the_current_record(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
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
        metadata = _crd_metadata(spec) if spec.crd_version_required else None
        components[key] = _entry(
            key,
            "skipped-existing",
            namespace=spec.namespace,
            version=spec.required_version,
            required_version=spec.required_version,
            metadata=metadata,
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
    assert merged["gateway.crds"].metadata["versionVerified"] is True
    assert merged["stack.crds"].metadata["versionVerified"] is True
    # The shared Gateway's authz stays per-record: an entry written for record A
    # must not prove record C even though the top-level record clusterId matches.
    assert merged["gateway.authz"].state == component_detection.COMPONENT_STATE_UNKNOWN


@pytest.mark.parametrize("record_kind", ["versionless", "old-pin"])
def test_crd_record_without_current_pin_proof_is_unverified_skip_not_admin(record_kind):
    plan = _plan(CLUSTER_C)
    specs = {spec.key: spec for spec in component_detection.component_specs(plan, cluster_id=CLUSTER_C)}
    spec = specs["gateway.crds"]
    pinned = {name: str(version) for name, version in spec.crd_versions if version is not None}
    if record_kind == "versionless":
        entry = _entry("gateway.crds", "skipped-existing", namespace=LENS_NAMESPACE)
    else:
        old_versions = dict.fromkeys(pinned, "v1.0.0")
        entry = _entry(
            "gateway.crds",
            "skipped-existing",
            namespace=LENS_NAMESPACE,
            metadata=_crd_metadata(spec, versions=old_versions),
        )
    unknown = {
        spec.key: component_detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=component_detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
        )
    }
    merged = component_detection.merge_admin_record_results(
        unknown,
        _record_data(CLUSTER_A, {"gateway.crds": entry}),
        [spec],
        cluster_id=CLUSTER_C,
    )
    result = merged["gateway.crds"]
    assert result.state == component_detection.COMPONENT_STATE_SKIPPED
    assert result.is_skipped
    assert result.metadata["versionVerified"] is False
    assert result.metadata["requiredCrdVersions"] == pinned
    assert result.action() == "skip"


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
# (d) legacy satellites are tolerated but no longer created or detected
# ---------------------------------------------------------------------------


def test_legacy_satellite_owner_aliases_are_tolerated_without_active_satellites(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    cluster = registry.create_cluster("satellite-alias", "", "kubeconfig: {}", draft=True)
    ClusterDao().mutate_component_detections(
        cluster.id,
        lambda stored: {
            **stored,
            "storageOwnerAliases": {"storage-new": ["storage-old"]},
        },
    )
    plan = _plan(cluster.id)
    specs = component_detection.component_specs(plan, cluster_id=cluster.id)
    assert not any(spec.key.startswith("storage-satellites:") for spec in specs)
    assert not any(spec.kind == "satellite-storage" for spec in specs)
    operations = {operation.id: operation for operation in build_operations(plan, cluster_id=cluster.id)}
    assert "storage.satellites" not in operations
    legacy_record = {
        "status": "complete",
        "clusterId": cluster.id,
        "component.storage-satellites-storage-old.state": "installed",
        "op.storage.satellites.state": "done",
        "satelliteStorage": "applied",
    }
    merged = component_detection.merge_admin_record_results({}, legacy_record, specs)
    assert not any(key.startswith("storage-satellites:") for key in merged)


def test_model_cache_storage_generates_lens_names_without_satellite_operations(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 8084)
    cluster = registry.create_cluster("satellite-legacy-name", "", "kubeconfig: {}", draft=True)
    plan = _plan(cluster.id)
    specs = component_detection.component_specs(plan, cluster_id=cluster.id)
    assert not any(spec.key.startswith("storage-satellites:") for spec in specs)

    operations = {operation.id: operation for operation in build_operations(plan, cluster_id=cluster.id)}
    assert operations["storage.pv"].apply.manifests[0]["metadata"]["name"] == "lens-storage-new"
    assert operations["storage.pvc"].apply.manifests[0]["metadata"]["name"] == "lens-storage-new"
    assert "storage.satellites" not in operations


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


@pytest.mark.parametrize("draft", [True, False])
def test_inspect_does_not_record_a_gateway_uid(monkeypatch, draft):
    namespace = "lens-inspect-draft"
    cluster = registry.create_cluster("inspect-gateway-uid", "", "kubeconfig: {}", draft=draft)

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
        raise AssertionError("inspection must never record a Gateway UID")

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
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": namespace},
                                    "spec": {
                                        "ports": [
                                            {
                                                "name": "http",
                                                "port": 8081,
                                                "targetPort": 8084,
                                                "protocol": "TCP",
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ),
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
                                    "subsets": [
                                        {
                                            "addresses": [{"ip": "10.0.0.9"}],
                                            "ports": [{"name": "http", "port": 8084, "protocol": "TCP"}],
                                        }
                                    ],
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
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": namespace},
                                    "spec": {
                                        "ports": [
                                            {
                                                "name": "http",
                                                "port": 8081,
                                                "targetPort": 8084,
                                                "protocol": "TCP",
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ),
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
                                    "subsets": [
                                        {
                                            "addresses": [{"ip": "10.0.0.9"}],
                                            "ports": [{"name": "http", "port": 8084, "protocol": "TCP"}],
                                        }
                                    ],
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
async def test_scoped_identity_rewrite_gc_does_not_handoff_after_routes_apply(monkeypatch):
    _seed_model_service(CLUSTER_C)
    cluster = SimpleNamespace(
        id=CLUSTER_C,
        gateway_provider="istio",
        gateway_namespace=LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_port=None,
        gateway_authz_host=None,
        gateway_public_url=None,
        hf_token_secret_namespace="lens-edit",  # noqa: S106 - namespace fixture
    )
    monkeypatch.setattr(gateway_ops_module, "get_cluster", lambda _cid: cluster)
    service = GatewayOpsService()
    caps = ClusterGatewayCapabilities(
        can_manage_gateway_infra=False,
        can_manage_gateway_config=True,
        can_reconcile_routes=True,
        can_read_gateway_namespace=True,
        can_read_authz_policy=True,
        access_mode="non_admin",
        permitted_member_namespaces=frozenset({"lens-deploy-01"}),
        probe_conclusive=True,
    )
    monkeypatch.setattr(service, "probe_capabilities", AsyncMock(return_value=caps))
    monkeypatch.setattr(service, "_model_rewrite_available", AsyncMock(return_value=True))
    monkeypatch.setattr(service, "_heal_member_epps", AsyncMock(return_value={}))
    monkeypatch.setattr(service, "_managed_route_names", AsyncMock(return_value=set()))
    monkeypatch.setattr(service, "_gateway_authz_state_for_cluster", AsyncMock(return_value="matches"))
    monkeypatch.setattr(service, "_kubectl", AsyncMock(return_value=CommandResult((), 0, "", "")))

    async def apply_documents(_cluster_id, _documents):
        return CommandResult((), 0, "applied", "")

    monkeypatch.setattr(service, "_apply_documents", apply_documents)

    async def rewrite_list(_cluster_id, argv, **_kwargs):
        argv = [str(item) for item in argv]
        if "-A" in argv:
            return CommandResult((), 1, "", "Error from server (Forbidden): forbidden")
        if "-n" in argv:
            return CommandResult(
                (),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {
                                    "name": "stale-rewrite",
                                    "namespace": "lens-deploy-01",
                                    "labels": {
                                        "lens.llm-d.ai/rewrite-managed": "true",
                                        "llm-d.ai/cluster": CLUSTER_C,
                                    },
                                }
                            }
                        ]
                    }
                ),
                "",
            )
        return CommandResult((), 0, "{}", "")

    service._kubectl = rewrite_list

    operation = await service.reconcile_cluster_gateway(CLUSTER_C, actor=None)

    assert operation.status == "succeeded"
    assert service.handoff_from_operation(operation) is None


@pytest.mark.asyncio
async def test_scoped_edit_identity_publishes_and_reconciles_without_cluster_scope_permissions(monkeypatch):
    """A deployment published with Lens RBAC converges using only namespace-scoped reads.

    The seeded group+member is the persisted outcome of the deploy and publish
    steps: the deployment exists in ``lens-deploy-01`` and the model is
    published. Reconcile must not require a cluster-scoped read, and a refused
    cluster-wide rewrite list must not become an administrator handoff.
    """
    _seed_model_service(CLUSTER_C)
    cluster = SimpleNamespace(
        id=CLUSTER_C,
        gateway_provider="istio",
        gateway_namespace=LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_port=None,
        gateway_authz_host=None,
        gateway_public_url=None,
        hf_token_secret_namespace="lens-edit",  # noqa: S106 - namespace fixture
    )
    monkeypatch.setattr(gateway_ops_module, "get_cluster", lambda _cid: cluster)
    service = GatewayOpsService()
    caps = ClusterGatewayCapabilities(
        can_manage_gateway_infra=False,
        can_manage_gateway_config=True,
        can_reconcile_routes=True,
        can_read_gateway_namespace=True,
        can_read_authz_policy=True,
        access_mode="non_admin",
        permitted_member_namespaces=frozenset({"lens-deploy-01"}),
        probe_conclusive=True,
    )
    monkeypatch.setattr(service, "probe_capabilities", AsyncMock(return_value=caps))
    monkeypatch.setattr(service, "_model_rewrite_available", AsyncMock(return_value=True))
    monkeypatch.setattr(service, "_heal_member_epps", AsyncMock(return_value={}))
    monkeypatch.setattr(service, "_managed_route_names", AsyncMock(return_value=set()))
    monkeypatch.setattr(service, "_gateway_authz_state_for_cluster", AsyncMock(return_value="matches"))
    cluster_scoped_attempts: list[list[str]] = []

    async def kubectl(_cluster_id, argv, **_kwargs):
        argv = [str(item) for item in argv]
        namespaced = "-n" in argv or "--namespace" in argv
        if "-A" in argv or "--all-namespaces" in argv:
            cluster_scoped_attempts.append(argv)
            return CommandResult((), 1, "", "Error from server (Forbidden): forbidden")
        if not namespaced:
            cluster_scoped_attempts.append(argv)
            return CommandResult((), 1, "", "Error from server (Forbidden): forbidden")
        if argv[:2] == ["get", "inferencemodelrewrite"]:
            return CommandResult(
                (),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {
                                    "name": "stale-rewrite",
                                    "namespace": "lens-deploy-01",
                                    "labels": {
                                        "lens.llm-d.ai/rewrite-managed": "true",
                                        "llm-d.ai/cluster": CLUSTER_C,
                                    },
                                }
                            }
                        ]
                    }
                ),
                "",
            )
        return CommandResult((), 0, "", "")

    service._kubectl = kubectl

    async def apply_documents(_cluster_id, _documents):
        return CommandResult((), 0, "applied", "")

    monkeypatch.setattr(service, "_apply_documents", apply_documents)

    operation = await service.reconcile_cluster_gateway(CLUSTER_C, actor=None)

    assert operation.status == "succeeded"
    assert service.handoff_from_operation(operation) is None
    # The only cluster-wide try was the optional rewrite fast path, and it was
    # refused; the namespace fallback carried the reconcile.
    assert cluster_scoped_attempts
    assert all("-A" in call or "--all-namespaces" in call for call in cluster_scoped_attempts)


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


def _drifted_authz_runner(
    cluster_id: str,
    *,
    stale_port: int = 3003,
    authz_host: str = "10.0.0.9",
    live_uid: str = "11111111-1111-1111-1111-111111111111",
):
    """Live authz policy matches the record but its Service/Endpoints point at an old port."""
    namespace = LENS_NAMESPACE
    policy = {
        "metadata": {"name": "lens-inference-gateway-authz", "namespace": namespace},
        "spec": {
            "workloadSelector": {"labels": {"gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"}},
            "configPatches": [
                {
                    "patch": {
                        "value": {
                            "typed_config": {
                                "http_service": {
                                    "path_prefix": f"/api/v1/internal/model-gateway/authorize/cluster/{cluster_id}"
                                }
                            }
                        }
                    }
                }
            ],
        },
    }
    service = {
        "metadata": {"name": "lens-authz", "namespace": namespace},
        "spec": {"ports": [{"name": "http", "port": 8081, "targetPort": stale_port, "protocol": "TCP"}]},
    }
    endpoints = {
        "metadata": {"name": "lens-authz", "namespace": namespace},
        "subsets": [
            {
                "addresses": [{"ip": authz_host}],
                "ports": [{"name": "http", "port": stale_port, "protocol": "TCP"}],
            }
        ],
    }
    destination_rule = {
        "metadata": {"name": "lens-authz-tls", "namespace": namespace},
        "spec": {"host": f"lens-authz.{namespace}.svc.cluster.local", "trafficPolicy": {}},
    }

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
                return CommandResult(tuple(argv), 0, json.dumps({"items": [policy]}), "")
            if argv[:4] == ["kubectl", "get", "destinationrule.networking.istio.io", "lens-authz-tls"]:
                return CommandResult(tuple(argv), 0, json.dumps(destination_rule), "")
            if argv[:3] == ["kubectl", "get", "destinationrules.networking.istio.io"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[:4] == ["kubectl", "get", "service", "lens-authz"]:
                return CommandResult(tuple(argv), 0, json.dumps(service), "")
            if argv[:4] == ["kubectl", "get", "endpoints", "lens-authz"]:
                return CommandResult(tuple(argv), 0, json.dumps(endpoints), "")
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": [service]}), "")
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": [endpoints]}), "")
            if argv[:3] == ["kubectl", "get", "gateway"]:
                if any("metadata.uid" in item for item in argv):
                    return CommandResult(tuple(argv), 0, live_uid, "")
                if any(".status.conditions" in item for item in argv):
                    return CommandResult(tuple(argv), 0, "True|True", "")
                if any(".status.addresses" in item for item in argv):
                    return CommandResult(tuple(argv), 0, "", "")
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[:2] == ["helm", "list"]:
                return CommandResult(tuple(argv), 0, "[]", "")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    return _Runner()


@pytest.mark.asyncio
async def test_drifted_authz_backend_detection_and_admin_script_apply_live_serving_port(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3001)
    monkeypatch.setattr(hostinfo, "current_serving_tls", lambda: False)
    plan = _plan(CLUSTER_C)
    runner = _drifted_authz_runner(CLUSTER_C, stale_port=3003)

    results = await component_detection.detect_components(runner, plan, cluster_id=CLUSTER_C)

    authz = results["gateway.authz"]
    assert not authz.is_skipped
    assert authz.state == component_detection.COMPONENT_STATE_ABSENT
    assert "Service targetPort" in (authz.detail or "")
    assert "Endpoints host/port" in (authz.detail or "")

    operations = {operation.id: operation for operation in build_operations(plan, cluster_id=CLUSTER_C)}
    manifests = operations["gateway.authz"].apply.manifests
    by_kind = {document["kind"]: document for document in manifests}
    assert by_kind["Service"]["spec"]["ports"][0]["port"] == 8081
    assert by_kind["Service"]["spec"]["ports"][0]["targetPort"] == 3001
    assert by_kind["Endpoints"]["subsets"][0]["addresses"] == [{"ip": "10.0.0.9"}]
    assert by_kind["Endpoints"]["subsets"][0]["ports"][0]["port"] == 3001

    import base64

    from llm_d_lens.cluster.remediation import _heredoc_name, render_admin_operations_script

    generated = render_admin_operations_script(
        cluster_id=CLUSTER_C,
        plan=plan,
        operations=list(operations.values()),
        admin_operation_ids=["gateway.authz"],
        completed_operation_ids=("gateway.crds", "gateway.provider.0", "gateway.manifests"),
    )
    delimiter = _heredoc_name("LENS_BASE64", "gateway.authz")
    match = re.search(rf"<<'{delimiter}'\n([A-Za-z0-9+/=\n]+)\n{delimiter}", generated.script)
    assert match is not None
    decoded = base64.b64decode(match.group(1)).decode("utf-8")
    assert "targetPort: 3001" in decoded
    assert "kind: Endpoints" in decoded
    assert "ip: 10.0.0.9" in decoded
    assert "port: 3001" in decoded


@pytest.mark.asyncio
async def test_drifted_authz_backend_reconcile_and_status_require_gateway_repair(monkeypatch):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3001)
    monkeypatch.setattr(hostinfo, "current_serving_tls", lambda: False)
    cluster = registry.create_cluster(
        "drifted-authz-repair",
        "",
        "apiVersion: v1\nkind: Config\nclusters: [{name: c, cluster: {server: https://10.0.0.80:6443}}]\n",
        draft=False,
        lens_namespace=LENS_NAMESPACE,
        gateway_provider="istio",
        gateway_namespace=LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_authz_host="10.0.0.9",
    )
    _seed_model_service(cluster.id)
    monkeypatch.setattr(gateway_ops_module, "get_cluster", lambda _cid: cluster)
    monkeypatch.setattr(gateway_ops_module, "read_kubeconfig", lambda _cid: None)
    monkeypatch.setattr(gateway_ops_module, "cluster_kubeconfig_namespace", lambda _cid: None)
    runner = _drifted_authz_runner(cluster.id, stale_port=3003)
    service = GatewayOpsService(runner_factory=lambda _cid: runner)
    caps = ClusterGatewayCapabilities(
        can_manage_gateway_infra=False,
        can_manage_gateway_config=False,
        can_reconcile_routes=False,
        access_mode="non_admin",
        can_read_gateway_namespace=False,
        can_read_authz_policy=True,
        permitted_member_namespaces=frozenset(),
        probe_conclusive=True,
    )
    monkeypatch.setattr(service, "probe_capabilities", AsyncMock(return_value=caps))

    operation = await service.reconcile_cluster_gateway(cluster.id, actor=None)

    assert operation.status == "succeeded", operation.message
    assert operation.detail_json["authzState"] == "stale"
    assert operation.detail_json["mode"] == "gateway_repair"
    handoff = service.handoff_from_operation(operation)
    assert handoff is not None
    assert handoff["mode"] == "gateway_repair"
    script = handoff["adminScript"]
    assert "kind: Service" in script
    assert "targetPort: 3001" in script
    assert "kind: Endpoints" in script
    assert "ip: 10.0.0.9" in script
    assert "port: 3001" in script

    status = await service.status(cluster_id=cluster.id)
    cluster_status = status.clusters[0]
    assert cluster_status.authz_state == "stale"
    assert cluster_status.gateway_repair_required is True
    assert cluster_status.handoff_mode == "gateway_repair"


def test_storage_source_resolves_from_the_admin_record_when_the_pv_is_unreadable(monkeypatch):
    namespace = "lens-system-record-source"
    cluster = _inspect_cluster("inspect-record-source")
    record = _record_data(
        cluster.id,
        {},
        storage_sources={
            "prism-storage-storage-record": {
                "kind": "nfs",
                "ownerId": "storage-record",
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
        crds = results["gateway.crds"]
        assert crds.state == component_detection.COMPONENT_STATE_SKIPPED
        assert crds.metadata["versionVerified"] is False
        assert crds.metadata["versionSource"] == "api-discovery"
        assert crds.action() == "skip"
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


# ---------------------------------------------------------------------------
# Strict namespace-scoped identity fake
# ---------------------------------------------------------------------------

_KIND_RESOURCES = {
    "AuthorizationPolicy": "authorizationpolicies",
    "ClusterRole": "clusterroles",
    "ClusterRoleBinding": "clusterrolebindings",
    "ConfigMap": "configmaps",
    "CustomResourceDefinition": "customresourcedefinitions",
    "Deployment": "deployments",
    "DestinationRule": "destinationrules",
    "DeviceClass": "deviceclasses",
    "EnvoyFilter": "envoyfilters",
    "Gateway": "gateways",
    "GatewayClass": "gatewayclasses",
    "HTTPRoute": "httproutes",
    "InferenceModelRewrite": "inferencemodelrewrites",
    "InferencePool": "inferencepools",
    "LeaderWorkerSet": "leaderworkersets",
    "DisaggregatedSet": "disaggregatedsets",
    "DisaggregatedSetRoleScaler": "disaggregatedsetrolescalers",
    "Job": "jobs",
    "Lease": "leases",
    "Namespace": "namespaces",
    "PersistentVolume": "persistentvolumes",
    "PersistentVolumeClaim": "persistentvolumeclaims",
    "Pod": "pods",
    "Prometheus": "prometheuses",
    "ReferenceGrant": "referencegrants",
    "ResourceSlice": "resourceslices",
    "Secret": "secrets",
    "SelfSubjectAccessReview": "selfsubjectaccessreviews",
    "StatefulSet": "statefulsets",
    "DaemonSet": "daemonsets",
    "Service": "services",
    "ServiceAccount": "serviceaccounts",
    "StorageClass": "storageclasses",
}

_RESOURCE_ALIASES = {
    "cm": "configmaps",
    "configmap": "configmaps",
    "crd": "customresourcedefinitions",
    "crds": "customresourcedefinitions",
    "deploy": "deployments",
    "deployment": "deployments",
    "customresourcedefinition": "customresourcedefinitions",
    "ep": "endpoints",
    "gateway": "gateways",
    "gatewayclass": "gatewayclasses",
    "httproute": "httproutes",
    "inferencemodelrewrite": "inferencemodelrewrites",
    "inferencepool": "inferencepools",
    "leaderworkerset": "leaderworkersets",
    "leaderworkersets": "leaderworkersets",
    "disaggregatedset": "disaggregatedsets",
    "disaggregatedsets": "disaggregatedsets",
    "disaggregatedsetrolescaler": "disaggregatedsetrolescalers",
    "disaggregatedsetrolescalers": "disaggregatedsetrolescalers",
    "namespace": "namespaces",
    "node": "nodes",
    "persistentvolume": "persistentvolumes",
    "pod": "pods",
    "po": "pods",
    "pv": "persistentvolumes",
    "pvc": "persistentvolumeclaims",
    "referencegrant": "referencegrants",
    "resource": "resources",
    "resourceslice": "resourceslices",
    "sa": "serviceaccounts",
    "secret": "secrets",
    "service": "services",
    "serviceaccount": "serviceaccounts",
    "storageclass": "storageclasses",
    "svc": "services",
    "validatingwebhookconfiguration": "validatingwebhookconfigurations",
    "mutatingwebhookconfiguration": "mutatingwebhookconfigurations",
}

_CLUSTER_SCOPED_RESOURCES = frozenset(
    {
        "apiservices",
        "clusterrolebindings",
        "clusterroles",
        "csidrivers",
        "csinodes",
        "customresourcedefinitions",
        "deviceclasses",
        "gatewayclasses",
        "ingressclasses",
        "mutatingwebhookconfigurations",
        "namespaces",
        "nodes",
        "persistentvolumes",
        "priorityclasses",
        "resourceslices",
        "runtimeclasses",
        "storageclasses",
        "validatingwebhookconfigurations",
        "volumeattachments",
    }
)

_DISCOVERY_KINDS = {
    "gatewayclasses": "GatewayClass",
    "gateways": "Gateway",
    "httproutes": "HTTPRoute",
    "referencegrants": "ReferenceGrant",
    "inferencepools": "InferencePool",
    "inferencemodelrewrites": "InferenceModelRewrite",
    "leaderworkersets": "LeaderWorkerSet",
    "disaggregatedsets": "DisaggregatedSet",
    "disaggregatedsetrolescalers": "DisaggregatedSetRoleScaler",
    "prometheuses": "Prometheus",
    "servicemonitors": "ServiceMonitor",
}

_DISCOVERY_RESOURCES = {
    "gateway.networking.k8s.io/v1": ["gatewayclasses", "gateways", "httproutes", "referencegrants"],
    "gateway.networking.k8s.io/v1beta1": ["referencegrants"],
    "inference.networking.k8s.io/v1": ["inferencepools"],
    "llm-d.ai/v1alpha2": ["inferencemodelrewrites"],
    "leaderworkerset.x-k8s.io/v1": ["leaderworkersets"],
    "disaggregatedset.x-k8s.io/v1": ["disaggregatedsets", "disaggregatedsetrolescalers"],
    "monitoring.coreos.com/v1": ["prometheuses", "servicemonitors"],
}

_VALUE_FLAGS = frozenset(
    {
        "-c",
        "--cascade",
        "--container",
        "--context",
        "--current-replicas",
        "--field-manager",
        "--field-selector",
        "--filename",
        "--for",
        "--grace-period",
        "--kubeconfig",
        "--label-columns",
        "--namespace",
        "--output",
        "--patch",
        "--patch-file",
        "--raw",
        "--replicas",
        "--resource-version",
        "--selector",
        "--since",
        "--sort-by",
        "--tail",
        "--template",
        "--timeout",
        "--type",
        "-f",
        "-l",
        "-n",
        "-o",
    }
)


def _canonical_resource(name: str) -> str:
    base = str(name).split(".")[0].lower()
    if base in _RESOURCE_ALIASES:
        return _RESOURCE_ALIASES[base]
    if base.endswith("s"):
        return base
    return f"{base}s"


def _resource_for_kind(kind: str) -> str:
    return _KIND_RESOURCES.get(str(kind), _canonical_resource(kind))


def _parse_kubectl_args(argv: list[str]) -> tuple[list[str], dict[str, list]]:
    positionals: list[str] = []
    flags: dict[str, list] = {}
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument.startswith("-") and argument != "-":
            if "=" in argument:
                key, value = argument.split("=", 1)
                flags.setdefault(key, []).append(value)
            elif argument in _VALUE_FLAGS and index + 1 < len(argv):
                flags.setdefault(argument, []).append(argv[index + 1])
                index += 1
            else:
                flags.setdefault(argument, []).append(True)
        else:
            positionals.append(argument)
        index += 1
    return positionals, flags


def _flag(flags: dict[str, list], *names: str):
    for name in names:
        values = flags.get(name)
        if values:
            return values[-1]
    return None


def _jsonpath_value(document, expression: str):
    expression = str(expression or "").strip().strip("'").strip('"')
    if expression.startswith("jsonpath="):
        expression = expression[len("jsonpath=") :]
    expression = arrow = expression.strip()
    if arrow.startswith("{") and arrow.endswith("}"):
        arrow = arrow[1:-1]
    documents = (
        document.get("items") if isinstance(document, dict) and isinstance(document.get("items"), list) else None
    )
    items = documents if documents is not None else [document]
    if ".metadata.uid" in arrow:
        return next(
            (
                str(item["metadata"]["uid"])
                for item in items
                if isinstance(item, dict) and item.get("metadata", {}).get("uid")
            ),
            "",
        )
    if ".metadata.name" in arrow:
        names = [
            str(item["metadata"]["name"])
            for item in items
            if isinstance(item, dict) and item.get("metadata", {}).get("name")
        ]
        return "\n".join(names)
    if ".status.phase" in arrow:
        return next(
            (
                str(item["status"]["phase"])
                for item in items
                if isinstance(item, dict) and item.get("status", {}).get("phase")
            ),
            "",
        )
    for condition in ("Programmed", "Established", "Ready"):
        if condition in arrow and ".status.conditions" in arrow:
            for item in items:
                for entry in (item.get("status", {}) or {}).get("conditions", []) or []:
                    if entry.get("type") == condition:
                        return str(entry.get("status") or "")
            return ""
    if ".served" in arrow:
        match = re.search(r'@\.name=="([^"]+)"', arrow)
        wanted = match.group(1) if match else ""
        for item in items:
            for version in (item.get("spec", {}) or {}).get("versions", []) or []:
                if not wanted or version.get("name") == wanted:
                    return str(version.get("served", "")).lower()
        return ""
    if ".data." in arrow:
        key_match = re.search(r"\.data\.([A-Za-z0-9_.-]+)", arrow)
        if key_match:
            for item in items:
                data = (item.get("data") if isinstance(item, dict) else None) or {}
                if key_match.group(1) in data:
                    return str(data[key_match.group(1)])
        return ""
    return ""


class _StrictScopedKubectl:
    """A fake Kubernetes API for a namespace-scoped identity.

    Namespaced reads/writes in the allowed namespaces succeed and keep state.
    ``-A`` and cluster-scoped resource access return a realistic 403. Any
    command that is not recognised raises, so a new cluster-scoped call cannot
    be silently covered by a generic success response.
    """

    def __init__(self, *, allowed_namespaces=()) -> None:
        self.allowed_namespaces = set(allowed_namespaces)
        self.objects: dict[tuple[str, str, str], dict] = {}
        self.calls: list[list[str]] = []
        self.forbidden: list[dict] = []
        self.unknown: list[list[str]] = []
        self.denied_ssars: list[dict] = []
        self.helm_releases: dict[str, dict] = {}

    # -- state -------------------------------------------------------------
    def seed(self, manifest: dict) -> None:
        kind = str(manifest.get("kind") or "")
        metadata = manifest.get("metadata") or {}
        name = str(metadata.get("name") or "")
        namespace = str(metadata.get("namespace") or "")
        self.objects[(_resource_for_kind(kind), namespace, name)] = manifest

    def seed_many(self, manifests) -> None:
        for manifest in manifests:
            if isinstance(manifest, dict):
                self.seed(manifest)

    def get_object(self, resource: str, namespace: str, name: str) -> dict | None:
        return self.objects.get((_canonical_resource(resource), namespace, name))

    def objects_of(self, resource: str, namespace: str | None = None) -> list[dict]:
        resource = _canonical_resource(resource)
        return [
            item
            for (kind, ns, _name), item in self.objects.items()
            if kind == resource and (namespace is None or ns == namespace)
        ]

    def present_namespaces(self) -> set[str]:
        return {namespace for (_resource, namespace, _name) in self.objects if namespace}

    # -- helpers -----------------------------------------------------------
    def _record_calls(self, argv: list[str]) -> None:
        self.calls.append(argv)

    def _forbid(self, argv: list[str], reason: str) -> CommandResult:
        self.forbidden.append({"argv": list(argv), "reason": reason})
        return CommandResult(tuple(argv), 1, "", f"Error from server (Forbidden): {reason}")

    def _not_found(self, argv: list[str], name: str) -> CommandResult:
        return CommandResult(tuple(argv), 1, "", f"Error from server (NotFound): {name} not found")

    def _ok(self, argv: list[str], stdout: str = "ok") -> CommandResult:
        return CommandResult(tuple(argv), 0, stdout, "")

    def _namespace(self, flags: dict[str, list]) -> str | None:
        return _flag(flags, "-n", "--namespace")

    def _is_all_namespaces(self, flags: dict[str, list]) -> bool:
        return bool(flags.get("-A") or flags.get("--all-namespaces"))

    def _selector(self, flags: dict[str, list]) -> str | None:
        return _flag(flags, "-l", "--selector")

    def _render(self, argv, resource: str, items: list[dict], flags: dict[str, list], *, name: str | None):
        output = str(_flag(flags, "-o", "--output") or "")
        if not output:
            return self._ok(argv, "\n".join(item.get("metadata", {}).get("name", "") for item in items))
        if output.startswith("jsonpath="):
            document = items[0] if len(items) == 1 else {"items": items}
            return self._ok(argv, _jsonpath_value(document, output))
        if output in {"name", "=name"}:
            return self._ok(argv, "\n".join(f"{resource}/{item.get('metadata', {}).get('name', '')}" for item in items))
        if output in {"yaml", "=yaml"}:
            if name is not None:
                return self._ok(argv, yaml.safe_dump(items[0], sort_keys=False) if items else "")
            return self._ok(argv, yaml.safe_dump({"items": items}, sort_keys=False))
        if output in {"json", "=json"}:
            if name is not None:
                return self._ok(argv, json.dumps(items[0])) if items else self._ok(argv, "")
            return self._ok(argv, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
        return self._ok(argv, "")

    def _matches_selector(self, item: dict, selector: str | None) -> bool:
        if not selector:
            return True
        labels = (item.get("metadata") or {}).get("labels") or {}
        for clause in str(selector).split(","):
            clause = clause.strip()
            if not clause:
                continue
            if "!=" in clause:
                key, value = clause.split("!=", 1)
                if str(labels.get(key, "")) == value:
                    return False
            elif "=" in clause:
                key, value = clause.split("=", 1)
                if str(labels.get(key, "")) != value:
                    return False
            elif clause.startswith("!"):
                if clause[1:] in labels:
                    return False
            elif clause not in labels:
                return False
        return True

    # -- SSAR --------------------------------------------------------------
    def _ssar_allowed(self, attributes: dict) -> bool:
        resource = _canonical_resource(attributes.get("resource") or "")
        namespace = str(attributes.get("namespace") or "")
        if resource in _CLUSTER_SCOPED_RESOURCES:
            return False
        if not namespace:
            # Cluster-scoped resource or non-resource URL; a namespace-scoped
            # Role cannot grant either cluster-scoped resources or arbitrary
            # non-resource paths.
            return False
        return namespace in self.allowed_namespaces

    def _ssar_documents(self, payload) -> dict | None:
        documents = []
        if isinstance(payload, dict) and payload.get("kind") == "List":
            documents = list(payload.get("items") or [])
        elif isinstance(payload, list):
            documents = payload
        elif isinstance(payload, dict):
            documents = [payload]
        reviews = [doc for doc in documents if isinstance(doc, dict) and doc.get("kind") == "SelfSubjectAccessReview"]
        if not reviews:
            return None
        answers = []
        for review in reviews:
            attributes = ((review.get("spec") or {}).get("resourceAttributes")) or {}
            allowed = self._ssar_allowed(attributes)
            if not allowed:
                self.denied_ssars.append(attributes)
            answers.append(
                {
                    "apiVersion": "authorization.k8s.io/v1",
                    "kind": "SelfSubjectAccessReview",
                    "metadata": review.get("metadata") or {},
                    "spec": review.get("spec") or {},
                    "status": {"allowed": allowed},
                }
            )
        return {"apiVersion": "v1", "kind": "List", "items": answers}

    # -- command handling --------------------------------------------------
    async def run(self, argv, *, input=None, timeout=None, env=None, cwd=None, **_kwargs):  # noqa: A002
        argv = [str(item) for item in argv]
        self._record_calls(argv)
        if not argv:
            self.unknown.append(argv)
            raise AssertionError("empty command")
        if argv[0] == "kubectl":
            return self._kubectl(argv, input)
        if argv[0] == "helm":
            return self._helm(argv, input)
        self.unknown.append(argv)
        raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")

    def _helm(self, argv: list[str], input) -> CommandResult:  # noqa: A002
        if len(argv) < 2:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        command = argv[1]
        _, flags = _parse_kubectl_args(argv[1:])
        namespace = self._namespace(flags)
        if namespace is not None and namespace not in self.allowed_namespaces:
            return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
        cluster_commands = {"list", "status", "history", "get", "upgrade", "install", "uninstall"}
        if command in cluster_commands and namespace is None and "default" not in self.allowed_namespaces:
            return self._forbid(argv, "helm defaults to namespace 'default', which is outside the identity's set")
        if command == "list":
            if "-A" in argv or "--all-namespaces" in argv:
                return self._forbid(argv, "helm list across all namespaces requires cluster-scoped access")
            return self._ok(argv, json.dumps(list(self.helm_releases.values())))
        if command in {"status", "history", "get"}:
            return self._ok(argv, "{}")
        if command in {"upgrade", "install", "uninstall", "repo", "pull", "show", "version", "template", "lint"}:
            return self._ok(argv, "ok")
        self.unknown.append(argv)
        raise AssertionError(f"strict scoped fake does not recognise helm command: {argv!r}")

    def _kubectl(self, argv: list[str], input) -> CommandResult:  # noqa: A002
        positionals, flags = _parse_kubectl_args(argv[1:])
        if not positionals:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        verb = positionals[0]
        if verb == "get":
            return self._get(argv, positionals, flags)
        if verb in {"apply", "create"}:
            return self._apply_or_create(argv, verb, positionals, flags, input)
        if verb == "delete":
            return self._delete(argv, positionals, flags, input)
        if verb in {"patch", "label", "annotate", "scale", "set"}:
            return self._mutate(argv, verb, positionals, flags)
        if verb in {"rollout", "wait", "logs", "exec", "port-forward", "attach", "cp"}:
            return self._scoped_operation(argv, verb, positionals, flags)
        if verb == "api-resources":
            return self._ok(
                argv,
                "\n".join(
                    [
                        "pods",
                        "deployments.apps",
                        "services",
                        "configmaps",
                        "secrets",
                        "persistentvolumeclaims",
                        "httproutes.gateway.networking.k8s.io",
                        "inferencepools.inference.networking.x-k8s.io",
                        "inferencemodelrewrites.llm-d.ai",
                        "jobs.batch",
                        "leases.coordination.k8s.io",
                        "envoyfilters.networking.istio.io",
                        "authorizationpolicies.security.istio.io",
                    ]
                ),
            )
        if verb in {"version", "cluster-info", "config", "explain", "completion", "convert", "options"}:
            return self._ok(argv, "{}")
        if verb == "auth":
            return self._auth(argv, positionals, flags)
        self.unknown.append(argv)
        raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")

    def _get(self, argv, positionals, flags):
        raw_path = _flag(flags, "--raw")
        if raw_path is not None:
            return self._raw(argv, str(raw_path))
        if self._is_all_namespaces(flags):
            return self._forbid(argv, "resource list across all namespaces (-A)")
        if len(positionals) < 2:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        resource = _canonical_resource(positionals[1])
        if resource in _CLUSTER_SCOPED_RESOURCES:
            return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
        namespace = self._namespace(flags) or "default"
        if namespace not in self.allowed_namespaces:
            return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
        name = positionals[2] if len(positionals) > 2 else None
        selector = self._selector(flags)
        candidates = self.objects_of(resource, namespace)
        if name is not None:
            items = [item for item in candidates if item.get("metadata", {}).get("name") == name]
        else:
            items = [item for item in candidates if self._matches_selector(item, selector)]
        if name is not None and not items and not flags.get("--ignore-not-found"):
            return self._not_found(argv, f"{resource}/{name}")
        return self._render(argv, resource, items, flags, name=name)

    def _raw(self, argv, path: str):
        if path in {"/api", "/apis", "/version"}:
            return self._ok(argv, json.dumps({"groups": []}))
        if not (path.startswith("/api/") or path.startswith("/apis/")):
            return self._forbid(argv, "raw Kubernetes API read")
        parts = path.strip("/").split("/")
        if parts[0] == "api":
            group, version, rest = "", parts[1], parts[2:]
            key = f"v1/{version}"
        else:
            if len(parts) <= 2:
                # Discovery of the API groups under /apis.
                return self._ok(argv, json.dumps({"groups": []}))
            group = parts[1]
            key = f"{group}/{parts[2]}"
            rest = parts[3:]
        if not rest:
            resources = _DISCOVERY_RESOURCES.get(key, [])
            return self._ok(
                argv,
                json.dumps(
                    {
                        "resources": [
                            {"name": name, "kind": _DISCOVERY_KINDS.get(name, name.title())} for name in resources
                        ]
                    }
                ),
            )
        if rest[:1] == ["namespaces"]:
            if len(rest) < 3:
                return self._forbid(argv, "namespace resource reads are cluster-scoped")
            if rest[1] not in self.allowed_namespaces:
                return self._forbid(argv, f"namespace {rest[1]!r} is outside the identity's namespace set")
            return self._ok(argv, json.dumps({"items": []}))
        return self._forbid(argv, "cluster-scoped raw resource read")

    def _apply_or_create(self, argv, verb, positionals, flags, input):  # noqa: A002
        filename = _flag(flags, "-f", "--filename")
        if filename is None:
            # create <resource> <name>
            if len(positionals) >= 3:
                resource = _canonical_resource(positionals[1])
                if resource in _CLUSTER_SCOPED_RESOURCES:
                    return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
                namespace = self._namespace(flags) or "default"
                if namespace not in self.allowed_namespaces:
                    return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
                return self._ok(argv, "created")
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        payload = None
        if filename == "-":
            try:
                payload = json.loads(input or "{}")
            except (TypeError, ValueError):
                try:
                    payload = list(yaml.safe_load_all(input or ""))
                except yaml.YAMLError:
                    payload = []
        else:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not read files: {argv!r}")
        if isinstance(payload, list) and len(payload) == 1:
            payload = payload[0]
        ssar = self._ssar_documents(payload)
        if ssar is not None:
            return self._ok(argv, json.dumps(ssar))
        rules_payload = payload[0] if isinstance(payload, list) and len(payload) == 1 else payload
        if isinstance(rules_payload, dict) and rules_payload.get("kind") == "SelfSubjectRulesReview":
            namespace = str((rules_payload.get("spec") or {}).get("namespace") or "")
            if namespace and namespace not in self.allowed_namespaces:
                return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
            return self._ok(
                argv,
                json.dumps(
                    {
                        "apiVersion": "authorization.k8s.io/v1",
                        "kind": "SelfSubjectRulesReview",
                        "spec": rules_payload.get("spec") or {},
                        "status": {"resourceRules": []},
                    }
                ),
            )
        documents = payload if isinstance(payload, list) else [payload]
        created = []
        for document in documents:
            if not isinstance(document, dict):
                continue
            kind = str(document.get("kind") or "")
            metadata = document.get("metadata") or {}
            namespace = str(metadata.get("namespace") or self._namespace(flags) or "default")
            resource = _resource_for_kind(kind)
            if resource in _CLUSTER_SCOPED_RESOURCES or not namespace:
                return self._forbid(argv, f"write of cluster-scoped {kind or 'resource'} is forbidden")
            if namespace not in self.allowed_namespaces:
                return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
            self.objects[(resource, namespace, str(metadata.get("name") or ""))] = document
            created.append(f"{kind}/{metadata.get('name')}")
        return self._ok(argv, "\n".join(f"{item} created" for item in created) or "created")

    def _delete(self, argv, positionals, flags, input):  # noqa: A002
        if self._is_all_namespaces(flags):
            return self._forbid(argv, "delete across all namespaces (-A)")
        filename = _flag(flags, "-f", "--filename")
        if filename == "-":
            try:
                documents = list(yaml.safe_load_all(input or ""))
            except yaml.YAMLError as error:
                self.unknown.append(argv)
                raise AssertionError(f"strict scoped fake cannot parse delete input: {error}") from error
            for document in documents:
                if not isinstance(document, dict):
                    continue
                metadata = document.get("metadata") or {}
                resource = _resource_for_kind(str(document.get("kind") or ""))
                if resource in _CLUSTER_SCOPED_RESOURCES:
                    return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
                namespace = str(metadata.get("namespace") or self._namespace(flags) or "default")
                if namespace not in self.allowed_namespaces:
                    return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
                self.objects.pop((resource, namespace, str(metadata.get("name") or "")), None)
            return self._ok(argv, "deleted")
        if len(positionals) < 2:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        resource = _canonical_resource(positionals[1])
        if resource in _CLUSTER_SCOPED_RESOURCES:
            return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
        namespace = self._namespace(flags) or "default"
        if namespace not in self.allowed_namespaces:
            return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
        names = set(positionals[2:])
        selector = self._selector(flags)
        for key, item in list(self.objects.items()):
            kind, ns, name = key
            if kind != resource or ns != namespace:
                continue
            if (names and name in names) or (selector and self._matches_selector(item, selector)):
                self.objects.pop(key, None)
        return self._ok(argv, "deleted")

    def _mutate(self, argv, verb, positionals, flags):
        if len(positionals) < 2:
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        resource = _canonical_resource(positionals[1])
        if resource in _CLUSTER_SCOPED_RESOURCES:
            return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
        namespace = self._namespace(flags) or "default"
        if namespace not in self.allowed_namespaces:
            return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
        name = positionals[2] if len(positionals) > 2 else None
        item = self.get_object(resource, namespace, name or "")
        if item is None:
            if flags.get("--ignore-not-found"):
                return self._ok(argv, "")
            return self._not_found(argv, f"{resource}/{name}")
        return self._ok(argv, json.dumps(item))

    def _scoped_operation(self, argv, verb, positionals, flags):
        resource = _canonical_resource(positionals[1]) if len(positionals) > 1 else ""
        if resource in _CLUSTER_SCOPED_RESOURCES:
            return self._forbid(argv, f"resource {resource!r} is cluster-scoped")
        namespace = self._namespace(flags) or "default"
        if namespace not in self.allowed_namespaces:
            return self._forbid(argv, f"namespace {namespace!r} is outside the identity's namespace set")
        return self._ok(argv, "")

    def _auth(self, argv, positionals, flags):
        if len(positionals) >= 2 and positionals[1] == "whoami":
            return self._ok(
                argv,
                json.dumps(
                    {
                        "apiVersion": "authentication.k8s.io/v1",
                        "kind": "WhoAmI",
                        "status": {
                            "userInfo": {
                                "username": "system:serviceaccount:lens-edit:lens-edit",
                            }
                        },
                    }
                ),
            )
        if len(positionals) < 4 or positionals[1] != "can-i":
            self.unknown.append(argv)
            raise AssertionError(f"strict scoped fake does not recognise command: {argv!r}")
        resource = _canonical_resource(positionals[3])
        namespace = self._namespace(flags)
        allowed = resource not in _CLUSTER_SCOPED_RESOURCES and namespace in self.allowed_namespaces
        return self._ok(argv, "yes" if allowed else "no")


# ---------------------------------------------------------------------------
# (strict) full scoped-identity lifecycle
# ---------------------------------------------------------------------------

STRICT_LENS_NAMESPACE = "lens-kept"
STRICT_POOL_NAMESPACE = "lens-deploy-01"
STRICT_MONITORING_NAMESPACE = "monitoring"
STRICT_KUBECONFIG_NAMESPACE = "lens-edit"


def _strict_runner() -> _StrictScopedKubectl:
    return _StrictScopedKubectl(
        allowed_namespaces={
            STRICT_LENS_NAMESPACE,
            STRICT_POOL_NAMESPACE,
            STRICT_MONITORING_NAMESPACE,
            STRICT_KUBECONFIG_NAMESPACE,
        }
    )


def _strict_plan_payload() -> dict:
    return _plan_payload(
        lensNamespace=STRICT_LENS_NAMESPACE,
        gateway={
            "provider": "istio",
            "namespace": STRICT_LENS_NAMESPACE,
            "namespaceMode": "existing",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
        accelerators=[],
        storage={"kind": "none"},
        hfTokenSecret={
            "tokenSource": "existing-secret:hf-token-kept",
            "secretName": "hf-token-kept",
            "secretNamespace": STRICT_LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        monitoring={"enabled": True, "mode": "existing", "namespace": STRICT_MONITORING_NAMESPACE},
        stack={"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
    )


def _seed_strict_live_objects(runner: _StrictScopedKubectl, gateway_uid: str, legacy_cluster_id: str) -> None:
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {"name": "default", "namespace": STRICT_LENS_NAMESPACE},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": "hf-token-kept", "namespace": STRICT_LENS_NAMESPACE},
            "data": {"HF_TOKEN": "aGVsbG8="},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "lens-authz", "namespace": STRICT_LENS_NAMESPACE},
            "spec": {"ports": [{"name": "http", "port": 8081, "targetPort": 3003, "protocol": "TCP"}]},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Endpoints",
            "metadata": {"name": "lens-authz", "namespace": STRICT_LENS_NAMESPACE},
            "subsets": [
                {
                    "addresses": [{"ip": "10.0.0.9"}],
                    "ports": [{"name": "http", "port": 3003, "protocol": "TCP"}],
                }
            ],
        }
    )
    runner.seed(
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "Gateway",
            "metadata": {
                "name": "lens-inference-gateway",
                "namespace": STRICT_LENS_NAMESPACE,
                "uid": gateway_uid,
            },
            "spec": {"gatewayClassName": "istio"},
            "status": {"conditions": [{"type": "Programmed", "status": "True"}]},
        }
    )
    runner.seed(
        {
            "apiVersion": "networking.istio.io/v1",
            "kind": "EnvoyFilter",
            "metadata": {"name": "lens-inference-gateway-authz", "namespace": STRICT_LENS_NAMESPACE},
            "spec": {
                "workloadSelector": {"labels": {"gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"}},
                "configPatches": [
                    {
                        "patch": {
                            "value": {
                                "typed_config": {
                                    "http_service": {
                                        "path_prefix": (
                                            f"/api/v1/internal/model-gateway/authorize/cluster/{legacy_cluster_id}"
                                        )
                                    }
                                }
                            }
                        }
                    }
                ],
            },
        }
    )
    runner.seed(
        {
            "apiVersion": "monitoring.coreos.com/v1",
            "kind": "Prometheus",
            "metadata": {"name": "prometheus", "namespace": STRICT_MONITORING_NAMESPACE},
            "spec": {"replicas": 1},
            "status": {"availableReplicas": 1},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "prometheus-operated", "namespace": STRICT_MONITORING_NAMESPACE},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Endpoints",
            "metadata": {"name": "prometheus-operated", "namespace": STRICT_MONITORING_NAMESPACE},
            "subsets": [{"addresses": [{"ip": "10.0.0.20"}], "ports": [{"port": 9090}]}],
        }
    )
    runner.seed(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
            "spec": {"replicas": 1},
            "status": {"readyReplicas": 1},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
        }
    )
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "Endpoints",
            "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
            "subsets": [{"addresses": [{"ip": "10.0.0.21"}], "ports": [{"port": 3000}]}],
        }
    )
    runner.seed(
        {
            "apiVersion": "inference.networking.x-k8s.io/v1alpha2",
            "kind": "InferencePool",
            "metadata": {"name": "public-pool", "namespace": STRICT_POOL_NAMESPACE},
        }
    )
    runner.seed(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "public-epp", "namespace": STRICT_POOL_NAMESPACE},
            "spec": {"template": {"spec": {"containers": [{"name": "epp", "args": ["--pool-name", "public"]}]}}},
        }
    )


def _assert_only_known_cluster_scope_fallbacks(forbidden: list[dict]) -> None:
    """Every refused read is an optional fast path with a namespace-scoped fallback."""

    def known(argv: list[str]) -> bool:
        words = " ".join(argv)
        if argv[:3] == ["kubectl", "get", "namespace"]:
            # Inspecting a namespace object falls back to a ServiceAccount GET.
            return True
        if argv[:2] == ["kubectl", "get"] and "gatewayclass" in argv[2]:
            # GatewayClass provider detection falls back to the recorded plan.
            return True
        if argv[:2] == ["kubectl", "get"] and "nodes" in argv[2]:
            # Static toleration discovery is best-effort.
            return True
        if argv[:2] == ["kubectl", "get"] and ("customresourcedefinitions" in argv[2] or argv[2] == "crd"):
            # CRD detection falls back to API discovery plus the admin record.
            return True
        if argv[:2] == ["kubectl", "get"] and argv[2].startswith("prometheuses"):
            return "--all-namespaces" in argv or "-A" in argv  # monitoring discovery fallback
        if argv[:2] == ["kubectl", "get"] and "statefulsets,deployments" in argv[2]:
            return "--all-namespaces" in argv or "-A" in argv  # monitoring discovery fallback
        if argv[:2] == ["kubectl", "get"] and argv[2] in {
            "validatingwebhookconfigurations",
            "mutatingwebhookconfigurations",
        }:
            # Optional stale-Istio-webhook probe; unreadable means say nothing.
            return True
        if argv[:2] == ["kubectl", "get"] and argv[2] == "configmap" and "lens-admin-handoff-" in words:
            # Legacy handoff marker probe; the admin verification ConfigMap is
            # still read in the handoff namespaces.
            return True
        if argv[:2] == ["kubectl", "get"] and argv[2] == "inferencemodelrewrite":
            # Optional cluster-wide rewrite fast path; per-namespace reads follow.
            return "-A" in argv or "--all-namespaces" in argv
        return False

    unexpected = [entry["argv"] for entry in forbidden if not known(entry["argv"])]
    assert unexpected == [], f"unexpected cluster-scoped command: {unexpected}"


@pytest.mark.asyncio
async def test_scoped_identity_full_lifecycle_never_needs_cluster_scope(monkeypatch):
    from llm_d_lens.db.dao.model_service_group import ModelServiceGroupDao
    from llm_d_lens.db.dao.model_service_member import ModelServiceMemberDao

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3003)
    runner = _strict_runner()
    old = registry.create_cluster("strict-scoped-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    registry.invalidate_legacy_authz_index()

    cluster = registry.create_cluster(
        "strict-scoped",
        "",
        "apiVersion: v1\nkind: Config\nclusters: [{name: c, cluster: {server: https://10.0.0.80:6443}}]\n",
        draft=True,
        lens_namespace=STRICT_LENS_NAMESPACE,
        gateway_provider="istio",
        gateway_namespace=STRICT_LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_authz_host="10.0.0.9",
    )
    plan = normalize_plan(_strict_plan_payload(), cluster_id=cluster.id)
    _seed_strict_live_objects(runner, "strict-gateway-uid", old_id)
    specs = component_detection.component_specs(plan, cluster_id=cluster.id)
    components = {
        spec.key: _entry(
            spec.key,
            "skipped-existing",
            namespace=spec.namespace,
            version=spec.required_version,
            required_version=spec.required_version,
            metadata=_crd_metadata(spec) if spec.crd_version_required else None,
        )
        for spec in specs
    }
    components["gateway.authz"] = {
        **_entry("gateway.authz", "skipped-existing", namespace=STRICT_LENS_NAMESPACE),
        "clusterId": cluster.id,
    }
    runner.seed(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": component_detection.ADMIN_VERIFICATION_CONFIGMAP,
                "namespace": STRICT_LENS_NAMESPACE,
            },
            "data": _record_data(cluster.id, components),
        }
    )
    monkeypatch.setattr(
        "llm_d_lens.infrastructure.kubernetes.scoped_runner",
        lambda _cid: runner,
    )

    # 1. Inspect the reused Lens namespace through the strict identity.
    with TestClient(app) as client:
        response = client.post(
            f"/api/cluster/clusters/{cluster.id}/inspect-lens-namespace",
            json={"lensNamespace": STRICT_LENS_NAMESPACE},
        )
    assert response.status_code == 200, response.text
    inspected = response.json()
    assert all(component.get("action") != "admin" for component in inspected["components"])
    assert "handoff" not in inspected and "adminRequired" not in inspected

    # The legacy authz policy is recognised, not turned into administrator work.
    detections = await component_detection.detect_components(runner, plan, cluster_id=cluster.id)
    assert registry.legacy_authz_cluster_ids(cluster.id) == (old_id,)
    assert detections["gateway.authz"].is_skipped

    # 2. Permission check: every install operation is already satisfied.
    registry.update_cluster(cluster.id, draft=False)
    state = SimpleNamespace(plan=plan, plan_hash="h" * 64, plan_version=plan.plan_version)
    _operations, report = await cluster_router._evaluate_plan_operations(cluster, state, use_cache=False)
    assert report.admin_operations == []
    assert report.status == "ready"

    # 3. Publish the model service and reconcile the Gateway.
    group = ModelServiceGroupDao().create(
        ModelServiceGroup(
            name="public-model",
            model_ref="org/model",
            base_model="public-model",
            served_name="org/model",
            cluster_id=cluster.id,
        )
    )
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentArtifact,
        DeploymentEndpoint,
        DeploymentExecution,
        DeploymentStatus,
        VersionedPayload,
    )
    from llm_d_lens.deploy.executions import _get_store

    execution = _get_store().save_execution(
        DeploymentExecution(
            execution_id="strict-exec",
            request_id="strict-request",
            status=DeploymentStatus.READY,
            artifact=DeploymentArtifact(
                artifact_hash="strict-hash",
                configuration_artifact_ids=["strict-artifact"],
                manifest_ref="vllm/manifest.yaml",
                rendered_payload=VersionedPayload(schema_version="v1"),
            ),
            endpoint=DeploymentEndpoint(url="http://public-epp.lens-deploy-01.svc:8000"),
            namespace=STRICT_POOL_NAMESPACE,
            configuration_artifacts=[
                ConfigurationArtifact(
                    schema_version="v1",
                    kind="helm-values",
                    provider_ref="strict",
                    checksum="strict-checksum",
                    content="{}",
                )
            ],
            provenance={"cluster_server_id": cluster.id},
        )
    )
    member = ModelServiceMemberDao().create(
        ModelServiceMember(
            group_id=group.id,
            execution_id=execution.execution_id,
            cluster_id=cluster.id,
            target_namespace=STRICT_POOL_NAMESPACE,
            target_service="public-epp",
            target_port=8000,
            pool_name=f"{STRICT_POOL_NAMESPACE}/public-pool",
            epp_ref="public-epp",
            endpoint_kind="llm-d-epp",
        )
    )
    service = GatewayOpsService(runner_factory=lambda _cid: runner)
    operation = await service.reconcile_cluster_gateway(cluster.id, actor=None)
    assert operation.status == "succeeded", operation.message
    assert service.handoff_from_operation(operation) is None
    assert "administrator" not in (operation.message or "").lower()

    # 4. Simulation and evaluation traffic preflight see a ready Gateway.
    assert await service.traffic_blocker(cluster.id) is None

    # 5. Remove the member, then the deployment and the model: routes and
    # rewrites are cleaned up without needing cluster-scoped reads.
    ModelServiceMemberDao().delete(member.id)
    await service.remove_model_route(group)
    _get_store().delete_execution(execution.execution_id)
    assert runner.get_object("httproutes", STRICT_LENS_NAMESPACE, f"public-model-{group.id}") is None
    assert runner.objects_of("inferencemodelrewrites", STRICT_POOL_NAMESPACE) == []

    # 6. Delete the cluster but keep the reused namespace.
    deleted = await cluster_router.service.delete_cluster(
        cluster.id,
        runner=runner,
        clean_deployments=False,
        delete_lens_namespace=False,
        delete_crds=False,
    )
    assert deleted is None or deleted.get("discarded") is not True
    assert runner.get_object("gateways", STRICT_LENS_NAMESPACE, "lens-inference-gateway") is not None

    # Nothing that would need cluster-scoped access ran without a fallback, and
    # every forbidden call in the log was a deliberate optional probe. No
    # cluster-scoped write was attempted at all.
    assert runner.unknown == []
    _assert_only_known_cluster_scope_fallbacks(runner.forbidden)


# ---------------------------------------------------------------------------
# (strict) administrator handoff lifecycle for a namespace-scoped identity
# ---------------------------------------------------------------------------

_STRICT_ALL_POOL_NAMESPACES = tuple(f"lens-deploy-{number:02d}" for number in range(1, 21))


def _strict_admin_chain_plan_payload() -> dict:
    return _plan_payload(
        lensNamespace=STRICT_LENS_NAMESPACE,
        gateway={
            "provider": "istio",
            "namespace": STRICT_LENS_NAMESPACE,
            "namespaceMode": "existing",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
        accelerators=[],
        storage={
            "kind": "local-disk",
            "namespaceMode": "existing",
            "namespace": STRICT_LENS_NAMESPACE,
            "capacity": "50Gi",
            "accessMode": "ReadWriteMany",
            "purposes": ["model-cache"],
            "readOnly": False,
            "hostPath": "/data/models",
            "volumeId": "storage-80b3b205",
            "adoptExisting": {
                "pvcName": "prism-storage-storage-c37cec8b",
                "pvName": "prism-storage-storage-c37cec8b",
                "ownerId": "storage-c37cec8b",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            },
        },
        hfTokenSecret={
            "tokenSource": "existing-secret:hf-token-kept",
            "secretName": "hf-token-kept",
            "secretNamespace": STRICT_LENS_NAMESPACE,
            "secretNamespaceMode": "existing",
        },
        modelCache={"enabled": False},
        monitoring={"enabled": True, "mode": "existing", "namespace": STRICT_MONITORING_NAMESPACE},
        stack={"lwsEnabled": True, "lwsVersion": "v1.1.0", "crdsEnabled": True, "imagePrepullEnabled": False},
        runtime={"inotifyEnabled": False},
        spec={"replicas": 1},
    )


def _strict_admin_chain_state(plan, old_cluster_id: str):
    from llm_d_lens.deploy.capabilities import BOOTSTRAP_CONTRACT_VERSION, pool_bootstrap_digest
    from tests.unit.cluster import test_remediation as remediation_suite

    state, url_crds, lws_crd_yaml = remediation_suite._admin_chain_state(
        plan,
        pool_namespaces=[STRICT_POOL_NAMESPACE],
    )
    pvc_name = "prism-storage-storage-c37cec8b"
    pv_name = f"{pvc_name}-mnt-{STRICT_POOL_NAMESPACE}"
    # Cluster A left a legacy satellite PV behind without a PVC and with a
    # stale claimRef; cluster B adopts the old home PV/PVC label while the
    # legacy satellite resources stay untouched as baseline.
    state["pvcs"].pop(f"{STRICT_POOL_NAMESPACE}/{pvc_name}", None)
    satellite_pv = state["pvs"][pv_name]
    satellite_pv["status"] = {"phase": "Released"}
    satellite_pv["spec"]["claimRef"] = {
        "namespace": STRICT_POOL_NAMESPACE,
        "name": pvc_name,
        "uid": "stale-satellite-uid",
    }
    for namespace in (STRICT_MONITORING_NAMESPACE, STRICT_KUBECONFIG_NAMESPACE, *_STRICT_ALL_POOL_NAMESPACES):
        state["namespaces"].setdefault(
            namespace,
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {"name": namespace},
                "status": {"phase": "Active"},
            },
        )
    state.setdefault("serviceaccounts", {})
    for namespace in (
        STRICT_LENS_NAMESPACE,
        STRICT_MONITORING_NAMESPACE,
        STRICT_KUBECONFIG_NAMESPACE,
        *_STRICT_ALL_POOL_NAMESPACES,
    ):
        state["serviceaccounts"][f"{namespace}/default"] = {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {"name": "default", "namespace": namespace},
        }

    def bootstrap_marker(namespace: str) -> dict:
        return {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "lens-deployment-bootstrap", "namespace": namespace},
            "data": {
                "clusterId": old_cluster_id,
                "namespace": namespace,
                "status": "completed",
                "bootstrapContract": BOOTSTRAP_CONTRACT_VERSION,
                "poolBootstrapDigest": pool_bootstrap_digest(namespace),
                "eppAuthDelegator": "applied",
                "eppSubjectScope": "namespace_serviceaccounts",
                "eppServiceAccounts": "",
                "managedNamespaceLabels": "{}",
            },
        }

    extra = {
        "serviceaccounts": dict(state["serviceaccounts"]),
        "gateways": {
            f"{STRICT_LENS_NAMESPACE}/lens-inference-gateway": {
                "apiVersion": "gateway.networking.k8s.io/v1",
                "kind": "Gateway",
                "metadata": {
                    "name": "lens-inference-gateway",
                    "namespace": STRICT_LENS_NAMESPACE,
                    "uid": "strict-gateway-uid",
                },
                "spec": {"gatewayClassName": "istio"},
                "status": {
                    "conditions": [
                        {"type": "Accepted", "status": "True"},
                        {"type": "Programmed", "status": "True"},
                    ]
                },
            }
        },
        "envoyfilters": {
            f"{STRICT_LENS_NAMESPACE}/lens-inference-gateway-authz": {
                "apiVersion": "networking.istio.io/v1",
                "kind": "EnvoyFilter",
                "metadata": {
                    "name": "lens-inference-gateway-authz",
                    "namespace": STRICT_LENS_NAMESPACE,
                },
                "spec": {
                    "workloadSelector": {
                        "labels": {"gateway.networking.k8s.io/gateway-name": "lens-inference-gateway"}
                    },
                    "configPatches": [
                        {
                            "patch": {
                                "value": {
                                    "typed_config": {
                                        "http_service": {
                                            "path_prefix": (
                                                f"/api/v1/internal/model-gateway/authorize/cluster/{old_cluster_id}"
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    ],
                },
            }
        },
        "services": {
            f"{STRICT_LENS_NAMESPACE}/lens-authz": {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "lens-authz", "namespace": STRICT_LENS_NAMESPACE},
                "spec": {"ports": [{"name": "http", "port": 8081, "targetPort": 3003, "protocol": "TCP"}]},
            },
            f"{STRICT_MONITORING_NAMESPACE}/prometheus-operated": {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "prometheus-operated", "namespace": STRICT_MONITORING_NAMESPACE},
                "spec": {"ports": [{"name": "web", "port": 9090, "targetPort": 9090, "nodePort": 30900}]},
            },
            f"{STRICT_MONITORING_NAMESPACE}/grafana": {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
                "spec": {"ports": [{"name": "http", "port": 3000, "targetPort": 3000, "nodePort": 30300}]},
            },
        },
        "endpoints": {
            f"{STRICT_LENS_NAMESPACE}/lens-authz": {
                "apiVersion": "v1",
                "kind": "Endpoints",
                "metadata": {"name": "lens-authz", "namespace": STRICT_LENS_NAMESPACE},
                "subsets": [
                    {
                        "addresses": [{"ip": "10.0.0.9"}],
                        "ports": [{"name": "http", "port": 3003, "protocol": "TCP"}],
                    }
                ],
            },
            f"{STRICT_MONITORING_NAMESPACE}/prometheus-operated": {
                "apiVersion": "v1",
                "kind": "Endpoints",
                "metadata": {"name": "prometheus-operated", "namespace": STRICT_MONITORING_NAMESPACE},
                "subsets": [{"addresses": [{"ip": "10.0.0.20"}], "ports": [{"port": 9090}]}],
            },
            f"{STRICT_MONITORING_NAMESPACE}/grafana": {
                "apiVersion": "v1",
                "kind": "Endpoints",
                "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
                "subsets": [{"addresses": [{"ip": "10.0.0.21"}], "ports": [{"port": 3000}]}],
            },
        },
        "prometheuses": {
            f"{STRICT_MONITORING_NAMESPACE}/prometheus": {
                "apiVersion": "monitoring.coreos.com/v1",
                "kind": "Prometheus",
                "metadata": {"name": "prometheus", "namespace": STRICT_MONITORING_NAMESPACE},
                "spec": {"replicas": 1},
                "status": {"availableReplicas": 1},
            }
        },
        "deployments": {
            f"{STRICT_LENS_NAMESPACE}/lens-ipp": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "lens-ipp", "namespace": STRICT_LENS_NAMESPACE},
                "spec": {
                    "replicas": 1,
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "ipp",
                                    "image": "ghcr.io/llm-d/inference-payload-processor:v1.0.0",
                                }
                            ]
                        }
                    },
                },
                "status": {"readyReplicas": 1},
            },
            f"{STRICT_MONITORING_NAMESPACE}/grafana": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "grafana", "namespace": STRICT_MONITORING_NAMESPACE},
                "spec": {"replicas": 1},
                "status": {"readyReplicas": 1},
            },
        },
        "configmaps": {
            f"{namespace}/lens-deployment-bootstrap": bootstrap_marker(namespace)
            for namespace in _STRICT_ALL_POOL_NAMESPACES
        },
    }
    return state, extra, url_crds, lws_crd_yaml, pvc_name, pv_name


def _strict_admin_chain_runner(state, extra) -> _StrictScopedKubectl:
    runner = _StrictScopedKubectl(
        allowed_namespaces={
            STRICT_LENS_NAMESPACE,
            STRICT_MONITORING_NAMESPACE,
            STRICT_KUBECONFIG_NAMESPACE,
            *_STRICT_ALL_POOL_NAMESPACES,
        }
    )
    for section in (
        "deployments",
        "services",
        "endpoints",
        "crds",
        "pvcs",
        "pvs",
        "configmaps",
        "namespaces",
        "serviceaccounts",
        "objects",
    ):
        for manifest in (state.get(section) or {}).values():
            if isinstance(manifest, dict) and manifest.get("kind"):
                runner.seed(manifest)
    for manifests in extra.values():
        for manifest in manifests.values():
            if isinstance(manifest, dict) and manifest.get("kind"):
                runner.seed(manifest)
    return runner


def _run_strict_admin_script(tmp_path, script_text: str, state: dict, url_crds: dict) -> dict:
    import os
    import subprocess
    import sys

    from tests.unit.cluster import test_remediation as remediation_suite

    scenario = tmp_path / "strict-admin-chain"
    bindir = scenario / "bin"
    bindir.mkdir(parents=True)
    state_file = scenario / "state.json"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    kubectl_log = scenario / "kubectl.log"
    helm_log = scenario / "helm.log"
    mutation_log = scenario / "mutations.log"
    kubectl = bindir / "kubectl"
    kubectl.write_text(remediation_suite._ADMIN_CHAIN_KUBECTL.replace("__PY__", sys.executable), encoding="utf-8")
    kubectl.chmod(0o755)
    helm = bindir / "helm"
    helm.write_text(remediation_suite._ADMIN_CHAIN_HELM.replace("__PY__", sys.executable), encoding="utf-8")
    helm.chmod(0o755)
    script = scenario / "admin.sh"
    script.write_text(script_text, encoding="utf-8")
    script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "STATE_FILE": str(state_file),
        "KUBECTL_LOG": str(kubectl_log),
        "HELM_LOG": str(helm_log),
        "MUTATION_LOG": str(mutation_log),
        "URL_CRDS": json.dumps(url_crds),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=180)
    return {
        "result": result,
        "state": json.loads(state_file.read_text(encoding="utf-8")),
        "kubectl_log": kubectl_log.read_text(encoding="utf-8") if kubectl_log.exists() else "",
        "helm_log": helm_log.read_text(encoding="utf-8") if helm_log.exists() else "",
        "mutation_log": mutation_log.read_text(encoding="utf-8") if mutation_log.exists() else "",
    }


def test_scoped_identity_admin_handoff_reuses_verified_lws_and_adopted_storage(tmp_path, monkeypatch):
    from llm_d_lens.cluster import execution, guard, remediation
    from llm_d_lens.monitoring import prometheus as prometheus_module
    from llm_d_lens.storage import service as storage_service

    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: 3003)
    monkeypatch.setattr(
        namespace_pool,
        "standard_pool_namespaces",
        lambda _cluster_id: [STRICT_POOL_NAMESPACE],
    )

    async def healthy(*_args, **_kwargs):
        return True

    monkeypatch.setattr(prometheus_module, "check_prometheus_health", healthy)

    old = registry.create_cluster("strict-admin-chain-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    registry.invalidate_legacy_authz_index()

    cluster = registry.create_cluster(
        "strict-admin-chain",
        "",
        "apiVersion: v1\nkind: Config\nclusters: [{name: c, cluster: {server: https://10.0.0.80:6443}}]\n",
        draft=True,
        lens_namespace=STRICT_LENS_NAMESPACE,
        gateway_provider="istio",
        gateway_namespace=STRICT_LENS_NAMESPACE,
        gateway_name="lens-inference-gateway",
        gateway_authz_host="10.0.0.9",
    )
    payload = _strict_admin_chain_plan_payload()
    plan = normalize_plan(payload, cluster_id=cluster.id)
    state, extra, url_crds, lws_crd_yaml, pvc_name, pv_name = _strict_admin_chain_state(plan, old_id)
    runner_holder = {"runner": _strict_admin_chain_runner(state, extra)}

    def current_runner(_cluster_id: str | None = None):
        return runner_holder["runner"]

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", current_runner)
    for module_name in (
        "llm_d_lens.cluster.router",
        "llm_d_lens.cluster.execution",
        "llm_d_lens.cluster.images",
        "llm_d_lens.cluster.gateway_crds",
        "llm_d_lens.cluster.service",
        "llm_d_lens.deploy.capabilities",
        "llm_d_lens.deploy.namespace_pool",
        "llm_d_lens.storage.service",
    ):
        module = importlib.import_module(module_name)
        if hasattr(module, "scoped_runner"):
            monkeypatch.setattr(module, "scoped_runner", current_runner)
    monkeypatch.setattr(
        remediation,
        "resolve_chart_crds",
        lambda _source: remediation.ResolvedChartCRDs(yaml=lws_crd_yaml, digest="sha256:" + "a" * 64),
    )

    with TestClient(app) as client:
        saved = client.put(f"/api/cluster/clusters/{cluster.id}/plan", json=payload)
        assert saved.status_code == 200, saved.text
        stored = saved.json()
        plan_state = guard.load_plan(cluster.id)
        assert plan_state is not None
        plan = plan_state.plan
        assert plan.handoff.namespace == STRICT_LENS_NAMESPACE

        # Initial live detection through the restricted identity: CRDs and LWS
        # are unverifiable (advisory), never reused from a record yet.
        detected = asyncio.run(component_detection.detect_components(current_runner(), plan, cluster_id=cluster.id))
        assert detected["lws"].state == component_detection.COMPONENT_STATE_UNKNOWN
        assert detected["lws"].metadata["versionVerified"] is False
        assert "Reused" not in (detected["lws"].detail or "")
        for key in ("gateway.crds", "stack.crds", "lws.crds"):
            assert detected[key].state == component_detection.COMPONENT_STATE_SKIPPED
            assert detected[key].metadata["versionVerified"] is False
        assert "storage-satellites:storage-80b3b205" not in detected
        assert detected["gateway.authz"].is_skipped
        assert registry.legacy_authz_cluster_ids(cluster.id) == (old_id,)

        initial_check = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert initial_check.status_code == 200, initial_check.text
        body = initial_check.json()
        assert body["status"] == "ready"
        assert body["sufficient"] is True
        assert body["adminOperations"] == []
        advisory = {entry["id"]: entry for entry in body["advisoryOperations"]}
        assert {"gateway.crds", "stack.crds", "lws.crds", "lws.controller"} <= set(advisory)
        assert all(entry["advisoryReason"] == "version-unverified" for entry in advisory.values())
        assert all(entry["adminActionable"] is True for entry in advisory.values())
        assert body["userOperations"] == []
        assert {entry["id"] for entry in body["lensOperations"]} >= {
            "cluster.pool",
            "gateway.exposure",
            "monitoring.dashboards",
            "monitoring.verify",
        }

        remediation_response = client.post(f"/api/cluster/clusters/{cluster.id}/permission-remediation")
        assert remediation_response.status_code == 200, remediation_response.text
        generated = remediation_response.json()
        assert generated["marker"]["namespace"] == STRICT_LENS_NAMESPACE
        assert set(generated["adminOperations"]) == {
            "gateway.crds",
            "stack.crds",
            "lws.crds",
            "lws.controller",
        }
        script = generated["script"]
        for operation_id in (
            "gateway.crds",
            "stack.crds",
            "lws.crds",
            "lws.controller",
        ):
            assert f"# operation: {operation_id} -" in script
        assert "storage.satellites" not in script
        assert "ACCEPTED_STORAGE_VOLUME_IDS" not in script
        assert f"PVC_NAME={pvc_name}" not in script
        assert "helm upgrade --install lws " in script
        assert "--version v1.1.0" in script
        assert "--skip-crds" in script and "--wait" in script

        chain = _run_strict_admin_script(tmp_path, script, state, url_crds)
        result = chain["result"]
        assert result.returncode == 0, result.stderr
        assert "Refusing to" not in (result.stdout + result.stderr)
        final_state = chain["state"]

        helm_log = chain["helm_log"]
        assert "helm status lws --namespace lws-system" in helm_log
        upgrades = [line for line in helm_log.splitlines() if line.startswith("helm upgrade")]
        assert len(upgrades) == 1
        assert upgrades[0].startswith("helm upgrade --install lws ")
        assert "--namespace lws-system" in upgrades[0]
        assert "--version v1.1.0" in upgrades[0]
        assert "--skip-crds" in upgrades[0] and "--wait" in upgrades[0]
        assert (
            final_state["deployments"]["lws-system/lws-controller-manager"]["metadata"]["labels"][
                "app.kubernetes.io/version"
            ]
            == "v1.1.0"
        )
        assert final_state["helm"]["lws-system/lws"]["app_version"] == "v1.1.0"

        specs = {spec.key: spec for spec in component_detection.component_specs(plan, cluster_id=cluster.id)}
        for name, _version in specs["lws.crds"].crd_versions:
            crd = final_state["crds"][name]
            assert any(
                item.get("type") == "Established" and item.get("status") == "True"
                for item in crd["status"]["conditions"]
            )
        for name, version in specs["gateway.crds"].crd_versions:
            crd = final_state["crds"][name]
            assert version in (crd["metadata"].get("annotations") or {}).values()

        # The legacy satellite PV/PVC is tolerated as baseline: no PVC is
        # recreated and the released PV keeps its stale claimRef.
        assert f"{STRICT_POOL_NAMESPACE}/{pvc_name}" not in final_state["pvcs"]
        legacy_pv = final_state["pvs"][pv_name]
        assert legacy_pv["status"]["phase"] == "Released"
        assert legacy_pv["spec"]["claimRef"]["uid"] == "stale-satellite-uid"
        mutations = chain["mutation_log"]
        for verb_kind in (
            "apply PersistentVolume ",
            "apply PersistentVolumeClaim ",
            "patch PersistentVolume ",
            "delete PersistentVolume ",
            "delete PersistentVolumeClaim ",
        ):
            assert verb_kind not in mutations

        marker_name = generated["marker"]["name"]
        marker_data = final_state["configmaps"][f"{STRICT_LENS_NAMESPACE}/{marker_name}"]["data"]
        assert marker_data["status"] == "complete"
        assert set(generated["adminOperations"]) <= set(marker_data["operations"].split(","))
        assert "op.storage.satellites.state" not in marker_data
        assert "component.storage-satellites-storage-80b3b205.state" not in marker_data
        assert marker_data["component.lws.state"] == "installed"
        assert marker_data["component.lws.namespace"] == "lws-system"
        assert marker_data["component.lws.version"] == "v1.1.0"
        assert marker_data["component.lws.versionVerified"] == "true"
        assert marker_data["component.lws.versionSource"] == "lens-apply"
        record_data = final_state["configmaps"][f"{STRICT_LENS_NAMESPACE}/lens-admin-verification"]["data"]
        assert record_data["status"] == "complete"
        assert "op.storage.satellites.state" not in record_data
        assert "component.storage-satellites-storage-80b3b205.state" not in record_data
        assert record_data["component.lws.versionVerified"] == "true"
        assert record_data["component.lws.versionSource"] == "lens-apply"
        assert record_data["component.lws.namespace"] == "lws-system"

        # The post-script live state goes back through the restricted identity.
        final_runner = _strict_admin_chain_runner(final_state, extra)
        runner_holder["runner"] = final_runner
        merged, evidence = asyncio.run(
            component_detection.detect_components_with_admin_record_and_record(
                final_runner,
                plan,
                cluster_id=cluster.id,
                handoff_namespaces=(STRICT_LENS_NAMESPACE, STRICT_KUBECONFIG_NAMESPACE),
            )
        )
        assert evidence is not None
        lws = merged["lws"]
        assert lws.state == component_detection.COMPONENT_STATE_SKIPPED
        assert lws.version == "v1.1.0"
        assert lws.metadata["versionVerified"] is True
        assert lws.metadata["versionSource"] == "lens-apply"
        assert "Reused from the administrator verification" in (lws.detail or "")
        for key in ("gateway.crds", "stack.crds", "lws.crds"):
            assert merged[key].metadata["versionVerified"] is True
        assert "storage-satellites:storage-80b3b205" not in merged

        verified = client.post(f"/api/cluster/clusters/{cluster.id}/admin-handoff/verify")
        assert verified.status_code == 200, verified.text
        verification = verified.json()
        assert verification["status"] == "complete"
        assert verification["marker"]["verified"] is True
        assert set(generated["adminOperations"]) <= set(verification["adminOperations"])
        token = verification["token"]
        assert token
        recorded = execution.operations(cluster.id)
        assert "storage.satellites" not in recorded
        assert recorded["lws.controller"] == "admin_done"

        recheck = client.post(f"/api/cluster/clusters/{cluster.id}/permission-check")
        assert recheck.status_code == 200, recheck.text
        recheck_body = recheck.json()
        assert recheck_body["status"] == "ready"
        assert recheck_body["sufficient"] is True
        assert recheck_body["adminOperations"] == []
        assert recheck_body["advisoryOperations"] == []
        assert recheck_body["userOperations"] == []
        assert recheck_body["missing"] == []
        assert {entry["id"] for entry in recheck_body["lensOperations"]} >= {
            "cluster.pool",
            "gateway.exposure",
            "monitoring.verify",
        }
        assert all(
            entry["id"] != "storage.satellites"
            for entry in recheck_body["lensOperations"] + recheck_body["adminOperations"]
        )

        complete = client.post(
            f"/api/cluster/clusters/{cluster.id}/execution/complete",
            headers={"X-Lens-Plan-Hash": stored["planHash"], "X-Lens-Execution-Token": token},
        )
        assert complete.status_code == 204, complete.text

        stored_detections = ClusterDao().get_component_detections(cluster.id) or {}
        assert stored_detections.get("storageOwnerAliases", {}).get("storage-80b3b205") == ["storage-c37cec8b"]
        volume = storage_service.default_store().get("storage-80b3b205")
        assert volume is not None
        assert volume.cluster_id == cluster.id
        assert volume.pvc_name == pvc_name
        assert storage_service._storage_owner_aliases(cluster.id, "storage-80b3b205") == ["storage-c37cec8b"]
        merged_after, _evidence = asyncio.run(
            component_detection.detect_components_with_admin_record_and_record(
                final_runner,
                plan,
                cluster_id=cluster.id,
                handoff_namespaces=(STRICT_LENS_NAMESPACE, STRICT_KUBECONFIG_NAMESPACE),
            )
        )
        assert "storage-satellites:storage-80b3b205" not in merged_after

        deploy_check = client.post(
            "/api/v1/deployments/permission-check",
            json={
                "clusterId": cluster.id,
                "namespace": STRICT_POOL_NAMESPACE,
                "usesStorage": True,
                "storageVolumeId": "storage-80b3b205",
                "usesRouter": True,
            },
        )
        assert deploy_check.status_code == 200, deploy_check.text
        deploy_body = deploy_check.json()
        assert deploy_body["status"] == "sufficient"
        assert deploy_body["sufficient"] is True
        assert deploy_body["adminOperations"] == []
        assert deploy_body["usesStorage"] is True
        assert deploy_body["usesPvcResources"] is False
        assert deploy_body["storageVolumeId"] == "storage-80b3b205"
        assert "satelliteStorage" not in deploy_body
        assert all(entry["id"] != "deploy.satellite_storage" for entry in deploy_body["adminOperations"])
        assert deploy_body["marker"]["namespace"] == STRICT_POOL_NAMESPACE
        assert deploy_body["marker"]["verified"] is True

    assert final_runner.unknown == []
