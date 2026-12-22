"""HTTP routes for cluster management (kubeconfig upload) and overview."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import inspect
import json
import logging
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any

import yaml
from fastapi import APIRouter, BackgroundTasks, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from llm_d_lens.api.problems import problem
from llm_d_lens.auth.access import (
    current_principal,
    filter_by_cluster,
    owner_for_create,
    require_cluster_access,
    require_cluster_or_owner_access,
)
from llm_d_lens.auth.contracts import Principal
from llm_d_lens.auth.policy import authorize
from llm_d_lens.auth.settings import get_settings as get_auth_settings
from llm_d_lens.cluster import component_detection, gateway_crds, images, registry, repo_downloads, service, sessions
from llm_d_lens.cluster.deployment_source import resolve_cluster_benchmark_source, resolve_cluster_deployment_source
from llm_d_lens.cluster.egress import (
    EgressBlockedError,
    validate_kubeconfig_egress,
)
from llm_d_lens.cluster.errors import ClusterOverviewError
from llm_d_lens.cluster.evaluator import (
    LENS_NAMESPACE_OPERATOR_ROLE_NAME,
    CapabilityCheckUnavailable,
    OperationReport,
    _is_promotable_to_admin,
    apply_live_prometheus_satisfaction,
    check_namespace_operator_permissions,
    check_storage_operator_permissions,
    detect_kubeconfig_subject,
    evaluate_operations,
    namespace_operator_missing_permissions,
    namespace_operator_role_binding_manifest,
    promote_admin_dependencies,
    reclassify_admin_granted_user_secrets,
    user_secret_awaiting_admin,
    validate_operation_split,
)
from llm_d_lens.cluster.evaluator import (
    clear_cache as clear_capability_cache,
)
from llm_d_lens.cluster.models import (
    AdminHandoffStatusResponse,
    ClusterDeletionPreviewResponse,
    ClusterDetailResponse,
    ClusterRecord,
    ClusterSessionResponse,
    ClusterSettingsUpdateRequest,
    ClustersResponse,
    ComponentDetectionResponse,
    CreateClusterResponse,
    DraftHfTokenRequest,
    ExecutionCancelRequest,
    HfTokenSecretRef,
    HfTokenSecretUpdateRequest,
    InspectLensNamespaceRequest,
    InspectLensNamespaceResponse,
    KubeconfigReplaceResponse,
    KubernetesSummary,
    NodeMaintenanceRequest,
    NodeMaintenanceResponse,
    OperationExecuteRequest,
    OperationExecuteResponse,
    OverviewResponse,
    PermissionRemediationRequest,
    PlacementProbeRequest,
    PlacementProbeResponse,
    PlanResponse,
    ProxyConfigDTO,
    RemediationResponse,
    RepoDownloadStatus,
    SoftwareDownloadRequest,
    SoftwareDownloadStatusResponse,
    TopologyResponse,
)
from llm_d_lens.cluster.operations import OperationDependencyError, _topological_order, build_operations
from llm_d_lens.cluster.plan import (
    _MONITORING_AUTO_DISCOVERED_FIELDS,
    DNS1123_LABEL,
    GATEWAY_SERVICE_TYPES,
    LENS_HF_SECRET_NAME,
    PlanValidationError,
    ProvisioningPlan,
    normalize_monitoring_plan,
    normalize_plan,
    plan_hash,
    plan_hash16,
    validate_gateway_namespace,
)
from llm_d_lens.cluster.remediation import (
    AdminScriptSourceUnavailableError,
    AdminScriptValidationError,
    gateway_operator_role_name,
    lens_namespace_operator_role_name,
    marker_reader_role_name,
    render_admin_operations_script,
)
from llm_d_lens.core.exceptions import ForbiddenError
from llm_d_lens.deploy.namespace_pool import POOL_ADMIN_OPERATION_ID

if TYPE_CHECKING:
    from llm_d_lens.cluster import guard
from llm_d_lens.cluster.sdk_discovery import router as planning_discovery_router
from llm_d_lens.infrastructure.kubernetes import command_output_is_unauthorized
from llm_d_lens.infrastructure.network.hostinfo import local_host_addresses
from llm_d_lens.infrastructure.process import CommandResult, ScopedCommandRunner
from llm_d_lens.versions import stack as stack_profile

router = APIRouter(prefix="/api/cluster", tags=["cluster"])
router.include_router(planning_discovery_router)
legacy_router = APIRouter(prefix="/api/cluster-overview", tags=["cluster-overview"])

logger = logging.getLogger(__name__)
# Uvicorn's handler is the only INFO sink configured for this service.
timing_logger = logging.getLogger("uvicorn.error").getChild("cluster_remediation")

#: Synthetic admin operation for a handoff that only needs the Lens namespace
#: RBAC (and marker read). Mirrors ``namespace-pool.admin`` so permission-check
#: reports it, remediation renders a script, verify marks it admin_done, and the
#: execution ledger records it.
LENS_NAMESPACE_RBAC_OPERATION_ID = "lens-namespace.rbac"
#: Synthetic admin operation granting the edit identity the namespaced checks
#: Lens needs in a separate Gateway/data-plane namespace.
GATEWAY_NAMESPACE_RBAC_OPERATION_ID = "gateway-namespace.rbac"
#: Synthetic admin operation granting the edit identity the namespaced checks
#: Lens needs in a reused monitoring (or Grafana) namespace. The monitoring stack
#: itself is never modified: only the per-cluster operator Role is created.
MONITORING_RBAC_OPERATION_ID = "monitoring.rbac"
_SYNTHETIC_RBAC_OPERATION_IDS = frozenset(
    {
        LENS_NAMESPACE_RBAC_OPERATION_ID,
        GATEWAY_NAMESPACE_RBAC_OPERATION_ID,
        MONITORING_RBAC_OPERATION_ID,
    }
)
_OPERATIONS_THAT_MAY_BECOME_UNNECESSARY = frozenset(
    {
        "gateway.namespace",
        "inotify.daemonset",
        "gateway.manifests",
        "gateway.ipp",
        "hf-secret.namespace",
        "cache.hf-secret",
        "lws.namespace",
        "lws.controller",
        "images.namespace",
        "images.prepull",
        "storage.namespace",
        "storage.pv",
        "storage.pvc",
        "cluster.pool",
    }
)
_SYNTHETIC_RBAC_TITLES = {
    LENS_NAMESPACE_RBAC_OPERATION_ID: "Grant Lens namespace permissions",
    GATEWAY_NAMESPACE_RBAC_OPERATION_ID: "Grant Gateway namespace permissions",
    MONITORING_RBAC_OPERATION_ID: "Grant Lens access to the reused monitoring namespace",
}


@router.get(
    "/lens-hosts",
    summary="Candidate Lens host addresses a cluster can use for Gateway ext_authz.",
    description=(
        "Returns this Lens host's candidate IP addresses/hostnames so the cluster create/edit form can offer and "
        "auto-fill a reachable address for per-request identity injection. The port is Lens' own live serving "
        "port, added automatically."
    ),
    operation_id="list_lens_hosts",
)
async def list_lens_hosts() -> dict:
    """Candidate host/IP for the cluster's Lens address setting."""
    return {"items": local_host_addresses()}


def _default_lens_host() -> str | None:
    """The first reachable host/IP for this Lens backend, auto-filled into the
    per-cluster "Lens address" when the create/edit form (or an API caller)
    leaves it empty. The authz port is added by Lens from its own serving port."""
    hosts = local_host_addresses()
    return hosts[0] if hosts else None


@router.get(
    "/clusters/{cluster_id}/gateway-port-check",
    summary="Check a Gateway exposed port (NodePort) is free.",
    operation_id="check_gateway_port",
)
async def check_gateway_port(cluster_id: str, port: int = Query(ge=0, le=65535)) -> dict:
    """Whether ``port`` can be used as the cluster Gateway's NodePort."""
    if not (30000 <= port <= 32767):
        return {"available": False, "owner": None, "reason": "port must be between 30000 and 32767"}
    from llm_d_lens.model_service.gateway_ops import GatewayOpsService  # noqa: PLC0415

    owner = await GatewayOpsService().node_port_owner(cluster_id, port)
    return {"available": owner is None, "owner": f"{owner[0]}/{owner[1]}" if owner else None}


def _record(
    cluster: registry.Cluster,
    *,
    ready: bool = False,
    kubeconfig_namespace: str | None = None,
) -> ClusterRecord:
    try:
        source = resolve_cluster_deployment_source(cluster)
    except ValueError as error:
        source = {"resolved_from": "unavailable", "error": str(error)}
    try:
        benchmark_source = resolve_cluster_benchmark_source(cluster)
    except ValueError as error:
        benchmark_source = {"resolved_from": "unavailable", "error": str(error)}
    return ClusterRecord(
        id=cluster.id,
        name=cluster.name,
        description=cluster.description,
        created_at=cluster.created_at,
        ready=ready,
        proxy=ProxyConfigDTO(
            mode=cluster.proxy_mode,
            httpProxy=cluster.http_proxy,
            httpsProxy=cluster.https_proxy,
            noProxy=cluster.no_proxy,
        ),
        llmDRef=cluster.llm_d_ref,
        llmDBenchmarkRef=cluster.llm_d_lensmark_ref,
        llmDRepoPath=cluster.llm_d_repo_path,
        llmDBenchmarkRepoPath=cluster.llm_d_lensmark_repo_path,
        lensNamespace=cluster.lens_namespace,
        gatewayProvider=cluster.gateway_provider,
        gatewayNamespace=cluster.gateway_namespace,
        gatewayName=cluster.gateway_name,
        gatewayPublicUrl=cluster.gateway_public_url,
        gatewayPort=cluster.gateway_port,
        gatewayAuthzHost=cluster.gateway_authz_host,
        inotifyMaxUserInstances=cluster.inotify_max_user_instances,
        routerVersion=cluster.router_version,
        gieVersion=cluster.gie_version,
        ippVersion=cluster.ipp_version,
        vllmImage=cluster.vllm_image,
        hfTokenSecret=(
            HfTokenSecretRef(namespace=cluster.hf_token_secret_namespace, name=cluster.hf_token_secret_name)
            if cluster.hf_token_secret_namespace and cluster.hf_token_secret_name
            else None
        ),
        kubeconfigNamespace=kubeconfig_namespace,
        draft=cluster.draft,
        monitoringMode=cluster.monitoring_mode,
        monitoringNamespace=cluster.monitoring_namespace,
        prometheusUrl=cluster.prometheus_url,
        grafanaUrl=cluster.grafana_url,
        prometheusNodePort=cluster.prometheus_node_port,
        grafanaNodePort=cluster.grafana_node_port,
        deploymentSource=source,
        benchmarkSource=benchmark_source,
    )


def _invalidate_cluster_monitoring_caches(cluster_id: str) -> None:
    invalidate_monitoring = getattr(service, "invalidate_monitoring_cache", None)
    if callable(invalidate_monitoring):
        invalidate_monitoring(cluster_id)
    from llm_d_lens.monitoring import prometheus as prom_mod  # noqa: PLC0415

    invalidate_prom = getattr(prom_mod, "invalidate_prometheus_endpoint_cache", None)
    if callable(invalidate_prom):
        invalidate_prom(cluster_id)


def _inactive() -> ClusterOverviewError:
    return ClusterOverviewError("Cluster session is no longer active", status_code=404, code="cluster_session_inactive")


@router.get(
    "/clusters",
    response_model=ClustersResponse,
    summary=("List Lens-managed clusters, optionally including draft records that have not yet been finalized."),
    description=(
        "List Lens-managed clusters, optionally including draft records that have not yet been finalized. "
        "Use this to discover cluster ids before other cluster-scoped calls."
    ),
    operation_id="list_clusters",
)
async def list_clusters(
    request: Request, include_drafts: bool = Query(default=False, alias="includeDrafts")
) -> ClustersResponse:
    clusters = service.list_clusters(include_drafts=include_drafts)
    clusters = filter_by_cluster(clusters, lambda cluster: cluster.id, current_principal(request))
    ready_flags = await asyncio.gather(*(service.cluster_is_ready(cluster) for cluster in clusters))
    return ClustersResponse(
        items=[
            _record(
                cluster,
                ready=is_ready,
                kubeconfig_namespace=registry.cluster_kubeconfig_namespace(cluster.id),
            )
            for cluster, is_ready in zip(clusters, ready_flags, strict=False)
        ],
    )


def _guard():
    # Imported lazily: guard -> execution -> db.dao.cluster -> db.models.cluster
    # participates in the cluster<->db import cycle at module load time.
    from llm_d_lens.cluster import guard  # noqa: PLC0415

    return guard


def _execution():
    from llm_d_lens.cluster import execution  # noqa: PLC0415

    return execution


def _plan_payload(plan: ProvisioningPlan) -> dict:
    return plan.model_dump(mode="json", by_alias=True)


def _storage_request_from_plan(plan: ProvisioningPlan, cluster_id: str):
    """Build the Storage API request that matches the plan's volume spec."""

    from llm_d_lens.storage.contracts import (  # noqa: PLC0415 - keeps the router import light
        DynamicPvcSpec,
        LocalDiskSpec,
        NfsSpec,
        StorageVolumeCreateRequest,
    )

    storage = plan.storage
    if storage.kind == "none":
        return None
    request: dict[str, Any] = {
        "clusterId": cluster_id,
        "name": (plan.model_cache.storage_volume_ref or "").strip(),
        "kind": storage.kind,
        "capacity": storage.capacity,
        "readOnly": storage.read_only,
        "purposes": storage.purposes,
    }
    if storage.kind == "local-disk":
        request["localDisk"] = LocalDiskSpec(hostPath=storage.host_path or "", namespace=storage.namespace)
    elif storage.kind == "nfs":
        request["nfs"] = NfsSpec(
            server=storage.nfs_server or "",
            path=storage.nfs_path or "",
            namespace=storage.namespace,
        )
    elif storage.kind == "dynamic-pvc":
        request["dynamicPvc"] = DynamicPvcSpec(
            storageClass=storage.storage_class or "",
            namespace=storage.namespace or "",
            accessMode=storage.access_mode or "ReadWriteOnce",
        )
    return StorageVolumeCreateRequest(**request)


def _storage_volume_id_conflict(volume_id: str) -> ClusterOverviewError:
    return ClusterOverviewError(
        f"Storage volume id {volume_id!r} already exists with a different spec or status",
        status_code=409,
        code="storage_volume_id_conflict",
        title="Storage volume id conflict",
        extra={"volume_id": volume_id},
    )


def _model_cache_entry_id_conflict(entry_id: str) -> ClusterOverviewError:
    return ClusterOverviewError(
        f"Model cache entry id {entry_id!r} already exists for another cluster",
        status_code=409,
        code="model_cache_entry_id_conflict",
        title="Model cache entry id conflict",
        extra={"entry_id": entry_id},
    )


def _matching_storage_volume(plan: ProvisioningPlan, cluster_id: str):
    """An existing volume record this plan may reuse, by id or display name/spec."""

    if plan.storage.kind == "none":
        return None
    if plan.storage.adopt_existing is not None:
        # An adopted PV may be unreadable, so there is no full spec to compare;
        # only an existing record with the same id is reused.
        if not plan.storage.volume_id:
            return None
        from llm_d_lens.storage.service import default_store  # noqa: PLC0415

        existing = default_store().get(plan.storage.volume_id)
        return existing if existing is not None and existing.cluster_id == cluster_id else None
    request = _storage_request_from_plan(plan, cluster_id)
    if request is None:
        return None

    from llm_d_lens.storage.service import default_store, reusable_volume  # noqa: PLC0415

    store = default_store()
    if plan.storage.volume_id:
        existing = store.get(plan.storage.volume_id)
        if existing is not None:
            if existing.cluster_id != cluster_id or not reusable_volume(existing, request):
                raise _storage_volume_id_conflict(plan.storage.volume_id)
            return existing

    candidates = [
        volume for volume in store.list() if volume.cluster_id == cluster_id and reusable_volume(volume, request)
    ]
    display_name = request.name.strip().lower()
    if display_name:
        for volume in candidates:
            if volume.name.strip().lower() == display_name:
                return volume
        return None
    # An old plan may have no display reference. Reuse only when exactly one
    # existing volume matches the spec; ambiguity keeps the plan's default id.
    return candidates[0] if len(candidates) == 1 else None


def _plan_storage_volume(plan: ProvisioningPlan, cluster_id: str):
    """The matching StorageVolume record for operation construction, if any."""

    from llm_d_lens.storage.service import default_store  # noqa: PLC0415

    if not plan.storage.volume_id:
        return None
    candidate = default_store().get(plan.storage.volume_id)
    return candidate if candidate is not None and candidate.cluster_id == cluster_id else None


def _plan_response(state: guard.PlanState) -> PlanResponse:
    return PlanResponse(
        plan=_plan_payload(state.plan),
        plan_hash=state.plan_hash,
        plan_version=state.plan_version,
    )


def _plan_missing() -> ClusterOverviewError:
    return ClusterOverviewError(
        "No provisioning plan is stored for this cluster",
        status_code=409,
        code="plan_missing",
        title="Provisioning plan missing",
    )


def _plan_resave_required() -> ClusterOverviewError:
    return ClusterOverviewError(
        "The stored provisioning plan predates the current plan format; save the plan and re-check permissions",
        status_code=409,
        code="plan_resave_required",
        title="Provisioning plan must be re-saved",
    )


def _execution_is_active(state: dict | None) -> bool:
    """A run is active while its token exists and its heartbeat has not expired."""
    if not state or not state.get("token"):
        return False
    heartbeat = state.get("heartbeat_at")
    if heartbeat is None:
        return False
    execution_module = _execution()
    return heartbeat >= execution_module.now_utc() - timedelta(seconds=execution_module.EXECUTION_STALE_SECONDS)


_GUARD_TITLES = {
    "plan_missing": "Provisioning plan missing",
    "permission_check_stale": "Permission check is stale",
    "execution_in_progress": "Execution in progress",
    "execution_token_invalid": "Execution token invalid",
    "execution_cancelled": "Execution cancelled",
    "kubernetes_permission_denied": "Kubernetes permission denied",
    "capability_check_unavailable": "Permission check unavailable",
}


def _guard_problem(error: guard.GuardError) -> ClusterOverviewError:
    return ClusterOverviewError(
        error.message,
        status_code=error.status_code,
        code=error.code,
        title=_GUARD_TITLES.get(error.code),
        extra=error.extra,
    )


#: Clusters with an operation executing in this backend process. The supported
#: runtime starts one uvicorn process (hack/run-backend.sh has no --workers and
#: the container entry point passes through to it), so an in-process guard is
#: sufficient; a multi-worker deployment would need a DB-level busy flag.
_busy_clusters: set[str] = set()

#: In-process progress for an asynchronous ``execution/complete`` run. The same
#: single-process assumption as ``_busy_clusters`` applies; the wizard polls it
#: while the request has already returned. A restart loses the transient record,
#: but the cluster becomes non-draft only after finalize, so the status endpoint
#: can still report success from the cluster record.
_COMPLETION_PROGRESS: dict[str, dict[str, Any]] = {}
_ASYNC_COMPLETION_HEADER = "X-Lens-Async-Completion"
#: A terminal progress record is transient; drop it after a few minutes so a
#: run token cannot remain readable indefinitely when nobody polls it.
_PROGRESS_TERMINAL_TTL_SECONDS = 300
_TERMINAL_PROGRESS_STATUSES = frozenset({"succeeded", "failed"})


def _completion_operation_entry(operation: Any, state: str = "pending", detail: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": operation.id,
        "title": getattr(operation, "title", None) or operation.id,
        "state": state,
    }
    if detail:
        entry["detail"] = detail
    return entry


#: Longest failure message kept in one progress item.
_PROGRESS_ITEM_MESSAGE_MAX_LENGTH = 160


def _progress_item_payload(item: Mapping[str, Any]) -> dict[str, str]:
    """One small progress item; a failed item may carry a bounded message."""
    entry = {
        "label": str(item.get("label") or ""),
        "state": str(item.get("state") or "waiting"),
    }
    message = str(item.get("message") or "").strip()
    if entry["state"] == "failed" and message:
        entry["message"] = message[:_PROGRESS_ITEM_MESSAGE_MAX_LENGTH]
    return entry


def _completion_progress_update(
    cluster_id: str,
    *,
    phase: str | None = None,
    detail: str | None = None,
    operations: list[dict[str, Any]] | None = None,
    operation_id: str | None = None,
    operation_state: str | None = None,
    operation_detail: str | None = None,
    operation_items: Sequence[Mapping[str, Any]] | None = None,
    status: str | None = None,
    error: Mapping[str, Any] | None = None,
    clear_error: bool = False,
    result: Mapping[str, Any] | None = None,
    clear_result: bool = False,
    owner_user_id: str | None = None,
) -> dict[str, Any]:
    """Update the polled completion record in place and return it."""

    now = datetime.now(UTC).isoformat()
    record = _COMPLETION_PROGRESS.get(cluster_id)
    if record is not None and _progress_is_expired(record):
        _COMPLETION_PROGRESS.pop(cluster_id, None)
        record = None
    if record is None:
        record = {
            "status": "running",
            "phase": "starting",
            "detail": None,
            "operations": [],
            "startedAt": now,
            "updatedAt": now,
            "error": None,
            "result": None,
            "ownerUserId": owner_user_id,
        }
        _COMPLETION_PROGRESS[cluster_id] = record
    elif status == "running":
        # A new run always replaces any owner from an earlier run, including
        # auth-disabled mode where the current owner is None.
        record["ownerUserId"] = owner_user_id
    if phase is not None:
        record["phase"] = phase
    if detail is not None:
        record["detail"] = detail
    if status is not None:
        record["status"] = status
    if operations is not None:
        record["operations"] = operations
    if operation_id is not None:
        row = next((item for item in record["operations"] if item.get("id") == operation_id), None)
        if row is None:
            row = {"id": operation_id, "title": operation_id, "state": "pending"}
            record["operations"].append(row)
        if operation_state is not None:
            row["state"] = operation_state
        if operation_detail:
            row["detail"] = operation_detail
        if operation_items is not None:
            # One item per plan image; keep only the fields the view needs so
            # the polled record cannot grow with node-level detail. A failed
            # item keeps a bounded message; other states do not.
            row["progressItems"] = [
                _progress_item_payload(item) for item in operation_items if isinstance(item, Mapping)
            ]
    if clear_error:
        record["error"] = None
    if error is not None:
        record["error"] = dict(error)
    if clear_result:
        record["result"] = None
    if result is not None:
        record["result"] = dict(result)
    record["updatedAt"] = now
    return record


def _progress_is_expired(record: Mapping[str, Any] | None, now: datetime | None = None) -> bool:
    if not record or record.get("status") not in _TERMINAL_PROGRESS_STATUSES:
        return False
    updated = str(record.get("updatedAt") or "")
    if not updated:
        return False
    try:
        stamp = datetime.fromisoformat(updated)
    except ValueError:
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return (now or datetime.now(UTC)) - stamp >= timedelta(seconds=_PROGRESS_TERMINAL_TTL_SECONDS)


def _completion_progress_snapshot(cluster_id: str) -> dict[str, Any] | None:
    record = _COMPLETION_PROGRESS.get(cluster_id)
    if record is not None and _progress_is_expired(record):
        _COMPLETION_PROGRESS.pop(cluster_id, None)
        return None
    return dict(record) if record is not None else None


def _clear_progress_tokens(cluster_id: str) -> None:
    """Drop a terminal run token after the initiator read it once."""
    record = _COMPLETION_PROGRESS.get(cluster_id)
    if record is None:
        return
    result = record.get("result")
    if isinstance(result, dict) and result.get("token"):
        result["token"] = None
    error = record.get("error")
    if isinstance(error, dict) and error.get("executionToken"):
        error["executionToken"] = None


def _progress_for_principal(record: Mapping[str, Any], *, is_owner: bool) -> dict[str, Any]:
    """A shallow copy with run tokens visible only to the initiating principal."""
    payload = dict(record)
    result = record.get("result")
    if isinstance(result, dict):
        result = dict(result)
        if not is_owner:
            result["token"] = None
        payload["result"] = result
    error = record.get("error")
    if isinstance(error, dict):
        error = dict(error)
        if not is_owner:
            error["executionToken"] = None
        payload["error"] = error
    return payload


def _ensure_cluster_idle(cluster_id: str) -> None:
    if cluster_id in _busy_clusters:
        raise ClusterOverviewError(
            "Another operation is already executing for this cluster",
            status_code=409,
            code="execution_in_progress",
            title="Execution in progress",
        )


@contextlib.asynccontextmanager
async def _execution_heartbeat(cluster_id: str, token: str | None):
    """Refresh the run lock while an operation executes."""
    if not token:
        yield
        return
    async with _execution().heartbeat(cluster_id, token):
        yield


@router.get(
    "/clusters/{cluster_id}",
    response_model=ClusterDetailResponse,
)
async def read_cluster(cluster_id: str, request: Request) -> ClusterDetailResponse:
    """Return a cluster record, its stored provisioning plan and the plan hashes."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    try:
        ready = await service.cluster_is_ready(cluster)
    except Exception:  # noqa: BLE001 - a failed probe means "not ready", not an API error
        ready = False
    state = _guard().load_plan(cluster.id)
    actor_user_id = owner_for_create(principal)
    return ClusterDetailResponse(
        cluster=_record(
            cluster,
            ready=ready,
            kubeconfig_namespace=registry.cluster_kubeconfig_namespace(cluster.id),
        ),
        plan=_plan_payload(state.plan) if state is not None else None,
        plan_hash=state.plan_hash if state is not None else None,
        plan_version=state.plan_version if state is not None else None,
        execution_operations=_execution().operations(cluster.id),
        execution_completed_at=_execution().completed_at(cluster.id),
        execution_completed_plan_hash=_execution().completed_plan_hash(cluster.id),
        draft_hf_token_saved=bool(cluster.draft and registry.has_draft_hf_token(cluster, actor_user_id=actor_user_id)),
        lens_namespace_immutable=service.lens_namespace_is_immutable(cluster),
    )


_MAX_SECRET_TOKEN_LEN = 16_384


def _validate_secret_token_format(raw: str) -> str:
    if any(ch in raw for ch in ("\r", "\n", "\x00")) or len(raw) > _MAX_SECRET_TOKEN_LEN:
        raise ClusterOverviewError(
            "Hugging Face token must be a single line of at most 16384 characters without NUL characters",
            status_code=422,
            code="invalid_secret_token",
            title="Invalid secret token",
        )
    trimmed = raw.strip()
    if not trimmed:
        raise ClusterOverviewError(
            "Hugging Face token cannot be blank",
            status_code=422,
            code="invalid_secret_token",
            title="Invalid secret token",
        )
    return trimmed


@router.put(
    "/clusters/{cluster_id}/draft-hf-token",
    status_code=204,
    summary="Save a temporary Hugging Face token for a draft cluster.",
    description=(
        "Encrypt and store a temporary HF_TOKEN for an in-progress draft cluster so wizard resume and "
        "execution can create the Kubernetes Secret without returning the token over any read API."
    ),
    operation_id="save_draft_hf_token",
)
async def put_draft_hf_token(
    cluster_id: str,
    payload: DraftHfTokenRequest,
    request: Request,
    execution_token: str | None = Header(default=None, alias="X-Lens-Execution-Token"),
) -> Response:
    """Store an encrypted temporary HF token for a draft cluster."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    if not cluster.draft:
        raise ClusterOverviewError(
            "An active cluster cannot store a draft Hugging Face token",
            status_code=409,
            code="cluster_not_draft",
            title="Cluster is not a draft",
        )
    execution_state = _execution().state(cluster.id)
    if _execution_is_active(execution_state):
        active_token = (execution_state or {}).get("token")
        token_matches = bool(execution_token and active_token) and hmac.compare_digest(
            execution_token.encode("utf-8"),
            str(active_token).encode("utf-8"),
        )
        if not token_matches:
            raise ClusterOverviewError(
                "A cluster execution run is in progress; wait for it to finish or cancel it",
                status_code=409,
                code="execution_in_progress",
                title="Execution in progress",
            )
    token = _validate_secret_token_format(payload.token.get_secret_value())
    registry.write_draft_hf_token(cluster, token, actor_user_id=owner_for_create(principal))
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@router.get(
    "/clusters/{cluster_id}/plan",
    response_model=PlanResponse,
)
async def read_cluster_plan(cluster_id: str, request: Request) -> PlanResponse:
    """Return the stored provisioning plan and its hashes."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    return _plan_response(state)


def _validated_dns1123_namespace(value: Any) -> str | None:
    if not isinstance(value, str) or not value or "\n" in value or "\r" in value:
        return None
    if value != value.strip() or len(value) > 63:
        return None
    return value if DNS1123_LABEL.fullmatch(value) else None


def _reject_shared_lens_namespace(
    cluster_id: str | None,
    lens_namespace: str,
    kubeconfig_text: str | None,
    *,
    gateway_namespace: str | None = None,
) -> None:
    """Reject Lens/Gateway namespaces already owned by another cluster on the same API server."""
    identity = registry.kubeconfig_server_identity(kubeconfig_text)
    if (not lens_namespace and not gateway_namespace) or not identity:
        return
    for other in registry.list_clusters(include_drafts=True):
        if other.id == cluster_id:
            continue
        other_lens = other.lens_namespace or ""
        other_gateway = getattr(other, "gateway_namespace", None) or other_lens
        lens_conflict = bool(lens_namespace) and lens_namespace in {other_lens, other_gateway}
        gateway_conflict = bool(gateway_namespace) and gateway_namespace in {other_lens, other_gateway}
        if not lens_conflict and not gateway_conflict:
            continue
        other_identity = registry.kubeconfig_server_identity(registry.read_kubeconfig(other.id))
        if other_identity != identity:
            continue
        other_draft = bool(getattr(other, "draft", False))
        other_created = str(getattr(other, "created_at", "") or "")
        if lens_conflict:
            namespace = lens_namespace
            label = "Lens"
            code = "lens_namespace_in_use"
            title = "Lens namespace already in use"
            extra_key = "lensNamespace"
        else:
            namespace = gateway_namespace or ""
            label = "Gateway"
            code = "gateway_namespace_in_use"
            title = "Gateway namespace already in use"
            extra_key = "gatewayNamespace"
        message = (
            f"{label} namespace '{namespace}' is already used by cluster '{other.name}' ({other.id}) "
            "on this Kubernetes API server."
        )
        if other_draft:
            created = other_created[:10] or "an unknown date"
            message += (
                f" It is an unfinished draft created on {created}; discard that draft or continue it "
                "before reusing the namespace."
            )
        else:
            message += " Delete that cluster before reusing its namespace."
        raise ClusterOverviewError(
            message,
            status_code=409,
            code=code,
            title=title,
            extra={
                extra_key: namespace,
                "clusterId": other.id,
                "clusterName": other.name,
                "draft": other_draft,
                "createdAt": other_created or None,
                "action": "discard-draft" if other_draft else None,
            },
        )


def _mirrored_plan_columns(plan: ProvisioningPlan) -> dict[str, Any]:
    return {
        "lens_namespace": plan.lens_namespace,
        "gateway_provider": plan.gateway.provider,
        "gateway_namespace": plan.gateway.namespace,
        "gateway_name": plan.gateway.name,
        "gateway_public_url": plan.gateway.public_url,
        "gateway_port": plan.gateway.port,
        "gateway_authz_host": plan.gateway.authz_host,
        "inotify_max_user_instances": plan.runtime.inotify_limit,
        "router_version": plan.stack.router_version,
        "gie_version": plan.stack.gie_version,
        "ipp_version": plan.stack.ipp_version,
        "hf_token_secret_namespace": plan.hf_token_secret.secret_namespace,
        "hf_token_secret_name": plan.hf_token_secret.secret_name,
    }


def _plan_hasher_for_cluster(cluster_id: str) -> Callable[[dict[str, Any]], str | None]:
    cluster = registry.get_cluster(cluster_id)
    fallback_lens_namespace = cluster.lens_namespace if cluster is not None else None
    kubeconfig_namespace = registry.cluster_kubeconfig_namespace(cluster_id)

    def _hash_raw_plan(raw_plan: dict[str, Any]) -> str | None:
        # Match guard.load_plan: a legacy plan without lensNamespace hashes with
        # the namespace chosen on the draft, not the cluster-id default.
        if (
            fallback_lens_namespace
            and isinstance(raw_plan, Mapping)
            and "lensNamespace" not in raw_plan
            and "lens_namespace" not in raw_plan
        ):
            raw_plan = {**raw_plan, "lensNamespace": fallback_lens_namespace}
        try:
            return plan_hash(
                normalize_plan(
                    raw_plan,
                    cluster_id=cluster_id,
                    kubeconfig_namespace=kubeconfig_namespace,
                )
            )
        except (PlanValidationError, ValidationError, TypeError, ValueError):
            return None

    return _hash_raw_plan


async def _fresh_component_detections(
    cluster: registry.Cluster, state: Any, *, runner: Any | None = None, force: bool = False
) -> dict[str, dict[str, Any]]:
    """Fresh per-component detection for this plan, running it when the cache is stale."""
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    specs = component_detection.component_specs(state.plan)
    stored = ClusterDao().get_component_detections(cluster.id)
    if not force:
        fresh = component_detection.fresh_components(stored, state.plan_hash, specs=specs)
        if fresh is not None:
            return fresh
    active = runner or scoped_runner(cluster.id)
    try:
        kubeconfig_namespace = registry.cluster_kubeconfig_namespace(cluster.id)
    except Exception:  # noqa: BLE001 - the handoff namespace alone is enough evidence
        kubeconfig_namespace = None
    results, record = await component_detection.detect_components_with_admin_record_and_record(
        active,
        state.plan,
        plan_hash=state.plan_hash,
        cluster_id=cluster.id,
        persist_record=True,
        handoff_namespaces=(state.plan.handoff.namespace, kubeconfig_namespace),
    )
    # A verified Lens install can upgrade an unverified skip from a restricted
    # identity whose kubeconfig cannot read the CRD annotations.
    results = component_detection.merge_authoritative_results(results, stored, specs)

    def _persist(current: dict) -> dict:
        updated = component_detection.detection_payload(results, state.plan_hash, existing=current)
        operation_states = component_detection.read_record_operation_states(
            record,
            cluster_id=cluster.id,
            gateway_uid=_cluster_gateway_uid(cluster.id),
        )
        if record is not None:
            # The reader ignores op states for another cluster id; store the id
            # the states were filtered for so the DB shortcut cannot resurrect
            # a reused namespace's previous record.
            updated["recordOperationStates"] = operation_states
            updated["recordClusterId"] = cluster.id
        else:
            # The live record is gone or empty; a stale DB shortcut would keep
            # claiming operations completed by a record that no longer exists.
            updated.pop("recordOperationStates", None)
            updated.pop("recordClusterId", None)
        return updated

    ClusterDao().mutate_component_detections(cluster.id, _persist)
    return {key: result.to_dict() for key, result in results.items()}


def _invalidate_fresh_component_cache(cluster_id: str) -> None:
    """Force the next non-forced detection to re-run against the live cluster."""
    try:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        def _drop(current: Mapping[str, Any]) -> dict[str, Any]:
            if not isinstance(current, Mapping):
                return {}
            updated = dict(current)
            updated.pop("cache", None)
            return updated

        ClusterDao().mutate_component_detections(cluster_id, _drop)
    except Exception:  # noqa: BLE001 - cache invalidation is best effort
        logger.debug("Could not invalidate the fresh component cache for %s", cluster_id, exc_info=True)


def _cluster_gateway_uid(cluster_id: str) -> str | None:
    try:
        return registry.gateway_uid_for_cluster(cluster_id)
    except Exception:  # noqa: BLE001 - UID reuse is an optimisation
        return None


def _gateway_route_write_checks(plan: Any | None, namespace: str) -> tuple[Any, ...]:
    """Model-service route writes when the shared Gateway lives in ``namespace``."""
    if plan is None or not namespace:
        return ()
    gateway = getattr(plan, "gateway", None)
    if str(getattr(gateway, "namespace", "") or "") != namespace:
        return ()
    from llm_d_lens.cluster.capabilities import CheckRule  # noqa: PLC0415
    from llm_d_lens.model_service.gateway_ops import gateway_route_ssar_checks  # noqa: PLC0415

    return tuple(
        CheckRule(
            verb=verb,
            api_group=api_group,
            resource=resource,
            scope="namespace",
            subresource=subresource or None,
            namespace=namespace,
        )
        for verb, api_group, resource, subresource, _namespace in gateway_route_ssar_checks(namespace)
    )


def _lens_namespace_route_write_checks(plan: Any | None, lens_namespace: str) -> tuple[Any, ...]:
    """Model-service route writes when the shared Gateway lives in the Lens namespace."""
    return _gateway_route_write_checks(plan, lens_namespace)


def _namespace_operator_checks(
    operations: Sequence[Any],
    namespace: str,
    admin_ids: Sequence[str],
    *,
    record_name: str | None = None,
    plan: Any | None = None,
) -> tuple[Any, ...]:
    """Namespaced checks the non-admin operations need in one plan namespace.

    Component detection specs whose namespace matches contribute namespace-
    scoped reads, so Lens-owned components are detected without a cluster-wide
    list the edit identity cannot make. The shared Gateway's route writes are
    included when the Gateway lives in this namespace.
    """
    from llm_d_lens.cluster.capabilities import CheckRule  # noqa: PLC0415
    from llm_d_lens.cluster.component_detection import (  # noqa: PLC0415
        namespace_read_resources,
    )

    if not namespace:
        return ()
    admin_set = set(admin_ids)
    checks = set()
    if plan is not None:
        for api_group, resource in namespace_read_resources(plan, namespace):
            for verb in ("get", "list"):
                checks.add(
                    CheckRule(
                        verb=verb,
                        api_group=api_group,
                        resource=resource,
                        scope="namespace",
                        namespace=namespace,
                    )
                )
    # The shared Gateway's model-service routes and model maps are written by
    # the edit identity, so the namespace Role must cover them even when the
    # cluster plan itself has no operation for those objects.
    checks.update(_gateway_route_write_checks(plan, namespace))
    for operation in operations:
        operation_id = str(getattr(operation, "id", ""))
        if operation_id in admin_set or bool(getattr(operation, "admin_only", False)):
            continue
        operation_namespace = str(getattr(operation, "namespace", "") or "")
        requirement = getattr(operation, "requirement", None)
        for check in getattr(requirement, "checks", ()) or ():
            check_namespace = str(getattr(check, "namespace", "") or operation_namespace)
            if getattr(check, "scope", None) == "namespace" and check_namespace == namespace:
                # Normalize inherited namespace: CheckRule equality includes
                # ``namespace``, so a rule with namespace=None would otherwise
                # add the same review key twice.
                checks.add(replace(check, namespace=check_namespace))
    # The verification record is an optimisation, never a required grant: an
    # identity that can read live components must not need an administrator just
    # to read it. The admin script still adds the name-scoped get to the Role so
    # a later restricted cluster can reuse the record.
    del record_name
    return tuple(
        sorted(
            checks,
            key=lambda check: (
                check.api_group,
                check.resource,
                check.subresource or "",
                check.verb,
                check.name or "",
            ),
        )
    )


def _lens_namespace_operator_checks(
    operations: Sequence[Any],
    lens_namespace: str,
    admin_ids: Sequence[str],
    *,
    record_name: str | None = None,
    plan: Any | None = None,
) -> tuple[Any, ...]:
    """Backward-compatible wrapper for the Lens namespace checks."""
    return _namespace_operator_checks(
        operations,
        lens_namespace,
        admin_ids,
        record_name=record_name,
        plan=plan,
    )


def _monitoring_operator_checks(
    operations: Sequence[Any],
    lens_namespace: str,
    admin_ids: Sequence[str],
) -> dict[str, tuple[Any, ...]]:
    """Namespaced checks Lens needs in reused monitoring/Grafana namespaces.

    Only Lens-executed ``monitoring.*`` operations contribute. The returned
    checks are the exact SSAR requirements of those operations, grouped by the
    namespace they target, so the administrator script can grant one narrow Role
    per reused namespace.
    """
    admin_set = set(admin_ids)
    by_namespace: dict[str, set[Any]] = {}
    for operation in operations:
        operation_id = str(getattr(operation, "id", "") or "")
        if operation_id in admin_set or bool(getattr(operation, "admin_only", False)):
            continue
        if not operation_id.startswith("monitoring."):
            continue
        is_lens = (
            getattr(operation, "executor", None) == "lens"
            or getattr(getattr(operation, "apply", None), "kind", None) == "lens"
        )
        if not is_lens:
            continue
        operation_namespace = str(getattr(operation, "namespace", "") or "")
        requirement = getattr(operation, "requirement", None)
        for check in getattr(requirement, "checks", ()) or ():
            namespace = str(getattr(check, "namespace", "") or operation_namespace)
            if getattr(check, "scope", None) != "namespace" or not namespace or namespace == lens_namespace:
                continue
            by_namespace.setdefault(namespace, set()).add(check)
    return {namespace: tuple(sorted(checks, key=_check_sort_tuple)) for namespace, checks in by_namespace.items()}


def _check_sort_tuple(check: Any) -> tuple[str, str, str, str, str]:
    return (
        str(getattr(check, "api_group", "") or ""),
        str(getattr(check, "resource", "") or ""),
        str(getattr(check, "subresource", "") or ""),
        str(getattr(check, "verb", "") or ""),
        str(getattr(check, "name", "") or ""),
    )


def _monitoring_rbac_grantable_namespaces(cluster_id: str, plan: Any) -> set[str]:
    """Namespaces the administrator script can grant a namespaced Lens Role in."""
    from llm_d_lens.monitoring.service_links import grafana_dashboard_placement  # noqa: PLC0415

    lens_namespace = str(getattr(plan, "lens_namespace", "") or "")
    monitoring = getattr(plan, "monitoring", None)
    monitoring_namespace = str(getattr(monitoring, "namespace", "") or "") or lens_namespace
    grafana_namespace = str(getattr(monitoring, "grafana_namespace", "") or "") or monitoring_namespace
    placement = grafana_dashboard_placement(
        cluster_id,
        default_namespace=grafana_namespace,
        lens_namespace=lens_namespace,
    )
    return {
        namespace
        for namespace in (lens_namespace, monitoring_namespace, grafana_namespace, placement.namespace)
        if namespace
    }


def _reclassify_monitoring_rbac_operations(
    report: OperationReport,
    *,
    cluster_id: str,
    plan: Any,
) -> OperationReport:
    """Report denied Lens monitoring operations as waiting for the RBAC script.

    A Lens-executed operation whose missing rules are all namespace-scoped and
    covered by the generated per-namespace Role is grantable by the administrator
    (``lens-namespace.rbac`` or ``monitoring.rbac``). Moving it out of
    ``blocked`` makes permission-check actionable instead of claiming readiness
    and then failing with a runtime 403.
    """
    grantable = _monitoring_rbac_grantable_namespaces(cluster_id, plan)
    lens_namespace = str(getattr(plan, "lens_namespace", "") or "")
    moved: list[dict[str, Any]] = []
    synthetic: set[str] = set()
    for entry in report.blocked_operations:
        operation_id = str(entry.get("id") or "")
        if not operation_id.startswith("monitoring.") or entry.get("executor") != "lens":
            continue
        missing = entry.get("missing") or []
        if not isinstance(missing, Sequence) or not missing:
            continue
        namespaces: set[str] = set()
        grantable_entry = True
        for rule in missing:
            if not isinstance(rule, Mapping) or rule.get("scope") != "namespace":
                grantable_entry = False
                break
            namespace = str(rule.get("namespace") or "")
            if not namespace or namespace not in grantable:
                grantable_entry = False
                break
            namespaces.add(namespace)
        if not grantable_entry:
            continue
        moved.append(entry)
        if any(namespace != lens_namespace for namespace in namespaces):
            synthetic.add(MONITORING_RBAC_OPERATION_ID)
        if lens_namespace in namespaces:
            synthetic.add(LENS_NAMESPACE_RBAC_OPERATION_ID)
    if not moved:
        return report
    moved_ids = {str(entry.get("id") or "") for entry in moved}
    blocked = [entry for entry in report.blocked_operations if str(entry.get("id") or "") not in moved_ids]
    report = report.model_copy(
        update={
            "blocked_operations": blocked,
            "lens_operations": [*report.lens_operations, *moved],
            "status": "admin_required" if not blocked else "blocked",
            "sufficient": False,
        }
    )
    return _with_rbac_admin_required(report, sorted(synthetic))


async def _reclassify_lens_namespace_rbac(
    report: OperationReport,
    *,
    cluster: registry.Cluster,
    state: Any,
    operations: Sequence[Any],
) -> OperationReport:
    """Add ``lens-namespace.rbac`` when the per-cluster Lens Role is missing.

    Permission-check, remediation, verify and execution all consume this report,
    so a stale Role left by another cluster (different hf-token/marker
    resourceNames) is surfaced as the same RBAC-only administrator operation.
    """
    lens_namespace = state.plan.lens_namespace
    if not lens_namespace:
        return report
    gateway_namespace = str(getattr(state.plan.gateway, "namespace", "") or "") or lens_namespace
    separated_gateway = gateway_namespace != lens_namespace
    lens_route_checks = _gateway_route_write_checks(state.plan, lens_namespace)
    gateway_route_checks = _gateway_route_write_checks(state.plan, gateway_namespace) if separated_gateway else ()
    awaiting_admin = any(entry.get("awaitingAdmin") for entry in report.user_operations)
    if (
        not lens_route_checks
        and not gateway_route_checks
        and not report.admin_operations
        and not report.blocked_operations
        and not awaiting_admin
    ):
        # Nothing else needs an administrator. Detection-only reads can stay
        # unvalidated here: they never make an operation fail at runtime.
        return report
    admin_ids = [
        str(entry.get("id") or "")
        for entry in report.admin_operations
        if str(entry.get("id") or "") not in _SYNTHETIC_RBAC_OPERATION_IDS
    ]
    lens_checks = _namespace_operator_checks(
        operations,
        lens_namespace,
        admin_ids,
        plan=state.plan,
    )
    gateway_checks = (
        _namespace_operator_checks(
            operations,
            gateway_namespace,
            admin_ids,
            plan=state.plan,
        )
        if separated_gateway
        else ()
    )
    failures: list[tuple[str, list[dict[str, Any]]]] = []

    async def _record_if_denied(namespace: str, checks: Sequence[Any], operation_id: str) -> None:
        if not checks:
            return
        try:
            allowed = await check_namespace_operator_permissions(
                cluster.id,
                namespace,
                checks,
                timeout_seconds=10.0,
            )
        except Exception:  # noqa: BLE001 - an unreadable SSAR must keep the admin step
            allowed = False
        if allowed:
            return
        try:
            missing = await namespace_operator_missing_permissions(
                cluster.id,
                namespace,
                checks,
                timeout_seconds=10.0,
            )
        except Exception as error:  # noqa: BLE001 - an unreadable SSAR must keep the admin step
            missing = [{"reason": f"permission check unavailable: {error}"}]
        if not missing:
            missing = [{"reason": "namespace operator permission check failed"}]
        failures.append((operation_id, missing))

    await _record_if_denied(lens_namespace, lens_checks, LENS_NAMESPACE_RBAC_OPERATION_ID)
    if separated_gateway:
        await _record_if_denied(gateway_namespace, gateway_checks, GATEWAY_NAMESPACE_RBAC_OPERATION_ID)
    if not failures:
        return report
    updated = _with_rbac_admin_required(report, tuple(operation_id for operation_id, _ in failures))
    missing_by_id = dict(failures)
    return updated.model_copy(
        update={
            "admin_operations": [
                {**entry, "missing": missing_by_id[str(entry.get("id") or "")]}
                if str(entry.get("id") or "") in missing_by_id
                else entry
                for entry in updated.admin_operations
            ]
        }
    )


def _advisory_operation_entry(
    entry: Mapping[str, Any],
    operation: Any,
    component_key: str,
    state_info: Mapping[str, Any],
) -> dict[str, Any]:
    state = str(state_info.get("state") or "")
    metadata = state_info.get("metadata") if isinstance(state_info.get("metadata"), Mapping) else {}
    version = state_info.get("version")
    version_source = str(metadata.get("versionSource") or state_info.get("versionSource") or "").strip()
    admin_actionable = not (
        component_key == "lws" and state in _HEALTHY_COMPONENT_STATES and not version and not version_source
    )
    return {
        **dict(entry),
        "id": str(entry.get("id") or operation.id),
        "step": entry.get("step", getattr(operation, "step", "")),
        "title": entry.get("title", getattr(operation, "title", "")),
        "executor": "admin",
        "missing": list(entry.get("missing") or []),
        "advisoryReason": "version-unverified" if admin_actionable else "version-unverified-no-admin-action",
        "adminActionable": admin_actionable,
    }


def _classify_advisory_operations(
    operations: Sequence[Any],
    report: OperationReport,
    states: Mapping[str, Mapping[str, Any]],
    plan: Any | None,
) -> OperationReport:
    """Move unverifiable versioned operations out of blocking admin/user work.

    Only healthy or unknown versioned components whose current pin cannot be
    proven become advisory. A candidate that is in the dependency closure of a
    remaining blocking administrator operation stays blocking so the admin
    script can order it; outdated components apply their pinned bundle normally.
    """
    candidate_ids = _advisory_candidate_operation_ids(operations, states, plan)
    if not candidate_ids:
        return report
    by_id = {str(operation.id): operation for operation in operations}
    blocking_admin_ids = [
        str(entry.get("id") or "")
        for entry in report.admin_operations
        if str(entry.get("id") or "") and str(entry.get("id") or "") not in candidate_ids
    ]
    protected: set[str] = set()
    stack = list(blocking_admin_ids)
    seen: set[str] = set()
    while stack:
        operation_id = stack.pop()
        if operation_id in seen:
            continue
        seen.add(operation_id)
        operation = by_id.get(operation_id)
        if operation is None:
            continue
        for dependency in operation.depends_on:
            dependency_id = str(dependency)
            if dependency_id in candidate_ids:
                protected.add(dependency_id)
            if dependency_id in by_id and dependency_id not in seen:
                stack.append(dependency_id)
    moved_ids = candidate_ids - protected
    if not moved_ids:
        return report
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    for entry in [*report.admin_operations, *report.user_operations]:
        entry_id = str(entry.get("id") or "")
        if entry_id and entry_id not in entries_by_id:
            entries_by_id[entry_id] = entry
    admin_operations: list[dict[str, Any]] = []
    user_operations: list[dict[str, Any]] = []
    advisory_operations = list(report.advisory_operations)
    existing_advisory_ids = {str(entry.get("id") or "") for entry in advisory_operations}
    moved_in_operations_order: set[str] = set()
    for operation in operations:
        operation_id = str(operation.id)
        if operation_id not in moved_ids:
            continue
        component_key = _versioned_operation_key(operation, plan)
        if component_key is None:
            continue
        state_info = states.get(component_key) or {}
        entry = entries_by_id.get(operation_id) or _component_report_entry(operation, "admin")
        advisory_entry = _advisory_operation_entry(entry, operation, component_key, state_info)
        if operation_id not in existing_advisory_ids:
            advisory_operations.append(advisory_entry)
            existing_advisory_ids.add(operation_id)
        moved_in_operations_order.add(operation_id)
    for entry in report.admin_operations:
        if str(entry.get("id") or "") not in moved_in_operations_order:
            admin_operations.append(entry)
    for entry in report.user_operations:
        if str(entry.get("id") or "") not in moved_in_operations_order:
            user_operations.append(entry)
    missing = [rule for rule in report.missing if str(rule.get("operationId") or "") not in moved_in_operations_order]
    blocked = list(report.blocked_operations)
    awaiting_admin = any(entry.get("awaitingAdmin") for entry in user_operations)
    if blocked:
        status = "blocked"
    elif admin_operations or awaiting_admin:
        status = "admin_required"
    else:
        status = "ready"
    return report.model_copy(
        update={
            "status": status,
            "sufficient": not admin_operations and not blocked and not awaiting_admin,
            "user_operations": user_operations,
            "admin_operations": admin_operations,
            "advisory_operations": advisory_operations,
            "missing": missing,
        }
    )


def _component_group_last_operation_id(operations: Sequence[Any], component_key: str) -> str | None:
    """The final operation that installs one component (record installed only after it)."""
    ids = [operation.id for operation in operations if getattr(operation, "component_key", None) == component_key]
    return ids[-1] if ids else None


async def _run_component_decision(
    cluster: registry.Cluster,
    state: Any,
    token: str,
    component_key: str,
) -> dict[str, Any]:
    """Return the pre-install decision captured for this component during this run.

    Re-detecting between the operations that install one component would see the
    half-installed result (for example an Envoy Gateway without the AI Gateway
    CRDs) and could skip the remaining operations. The first decision is reused
    for every operation of the component in the run.
    """
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    dao = ClusterDao()
    stored = dao.get_component_detections(cluster.id)
    cached = component_detection.run_component_decision(stored, token, component_key)
    if cached is not None:
        return cached
    try:
        detections = await _fresh_component_detections(cluster, state)
    except Exception as error:  # noqa: BLE001 - undeterminable -> admin, never a blind install
        detections = {
            component_key: {
                "state": "unknown",
                "detail": f"Component detection failed: {error}",
            }
        }
    entry = dict(detections.get(component_key) or {"state": "unknown", "detail": "component was not detected"})

    def _apply_decision(current: dict[str, Any]) -> dict[str, Any] | None:
        if component_detection.run_component_decision(current, token, component_key) is not None:
            return None
        return component_detection.with_run_component_decision(current, token, component_key, entry)

    updated = dao.mutate_component_detections(cluster.id, _apply_decision) or {}
    return component_detection.run_component_decision(updated, token, component_key) or entry


def _execution_stale_before() -> datetime:
    execution_mod = _execution()
    return execution_mod.now_utc() - timedelta(seconds=execution_mod.EXECUTION_STALE_SECONDS)


@router.put(
    "/clusters/{cluster_id}/plan",
    response_model=PlanResponse,
)
async def put_cluster_plan(
    cluster_id: str,
    payload: ProvisioningPlan,
    request: Request,
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> PlanResponse:
    """Validate, normalize and store the plan, then mirror its legacy columns."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    if not cluster.draft:
        raise ClusterOverviewError(
            "An active cluster's provisioning plan is frozen",
            status_code=409,
            code="cluster_not_draft",
            title="Cluster is not a draft",
        )
    hf_secret = payload.hf_token_secret
    if (
        hf_secret.token_source == "create-secret"  # noqa: S105 - token source value, not a credential
        and hf_secret.secret_name is not None
        and hf_secret.secret_name != LENS_HF_SECRET_NAME
    ):
        raise ClusterOverviewError(
            f"HF token Secret name is fixed to '{LENS_HF_SECRET_NAME}' when Lens creates it; "
            "use an existing-secret token source to keep a custom Secret name",
            status_code=422,
            code="invalid_hf_secret_name",
            title="Invalid HF token Secret name",
        )
    try:
        current = _guard().load_plan(cluster.id)
    except ClusterOverviewError as error:
        if error.code != "plan_invalid":
            raise
        # A malformed stored plan must not block saving a valid replacement.
        current = None
    execution_state = _execution().state(cluster.id)
    if _execution_is_active(execution_state):
        raise ClusterOverviewError(
            "A cluster execution run is in progress; wait for it to finish or cancel it",
            status_code=409,
            code="execution_in_progress",
            title="Execution in progress",
            extra={"plan_hash": current.plan_hash} if current is not None else None,
        )
    need_existing_stack_vllm = (
        "stack" not in payload.model_fields_set or "vllm_image" not in payload.stack.model_fields_set
    )
    existing_raw: dict[str, Any] | None = None
    if "monitoring" not in payload.model_fields_set or need_existing_stack_vllm:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415 - keeps the router import light

        existing_raw = ClusterDao().get_provisioning_plan(cluster.id)
    if need_existing_stack_vllm:
        existing_vllm_image = registry.resolve_vllm_image(existing_raw)
        if existing_vllm_image is not None:
            payload = payload.model_copy(
                update={"stack": payload.stack.model_copy(update={"vllm_image": existing_vllm_image})}
            )
    if "monitoring" not in payload.model_fields_set:
        existing_monitoring = existing_raw.get("monitoring") if isinstance(existing_raw, dict) else None
        if isinstance(existing_monitoring, dict):
            try:
                preserved_monitoring = normalize_monitoring_plan(
                    existing_monitoring,
                    cluster_id=cluster.id,
                    lens_namespace=cluster.lens_namespace,
                )
            except PlanValidationError:
                preserved_monitoring = None
            if preserved_monitoring is not None:
                payload = payload.model_copy(update={"monitoring": preserved_monitoring})
    else:
        prior_mon = current.plan.monitoring if current is not None else None
        prior_auto = set(prior_mon.auto_discovered) if prior_mon is not None else set()
        try:
            cand_mon = normalize_monitoring_plan(
                payload.monitoring,
                cluster_id=cluster.id,
                lens_namespace=cluster.lens_namespace,
            )
        except PlanValidationError as error:
            raise ClusterOverviewError(
                str(error),
                status_code=400,
                code="plan_invalid",
                title="Provisioning plan is invalid",
            ) from error
        allowed_auto = (
            [
                key
                for key, snake in _MONITORING_AUTO_DISCOVERED_FIELDS.items()
                if key in prior_auto
                and cand_mon.mode == prior_mon.mode
                and getattr(cand_mon, snake) == getattr(prior_mon, snake)
            ]
            if prior_mon is not None
            else []
        )
        payload = payload.model_copy(
            update={"monitoring": payload.monitoring.model_copy(update={"auto_discovered": allowed_auto})}
        )
    # A save that omits lensNamespace keeps the namespace chosen when the draft
    # was registered; a plan save must never reset it to the cluster-id default.
    if "lens_namespace" not in payload.model_fields_set and cluster.lens_namespace:
        payload = payload.model_copy(update={"lens_namespace": cluster.lens_namespace})
    if (
        "lens_namespace_mode" not in payload.model_fields_set
        and current is not None
        and current.plan.lens_namespace
        and current.plan.lens_namespace == current.plan.gateway.namespace
        and payload.lens_namespace == current.plan.lens_namespace
    ):
        # Splitting a legacy equal-namespace plan must not turn a reused Lens
        # namespace into a Lens-created one just because lensNamespaceMode was
        # omitted from the payload.
        prior_lens_mode = current.plan.lens_namespace_mode or current.plan.gateway.namespace_mode
        if prior_lens_mode:
            payload = payload.model_copy(update={"lens_namespace_mode": prior_lens_mode})
    try:
        normalized = normalize_plan(
            payload,
            cluster_id=cluster.id,
            kubeconfig_namespace=registry.cluster_kubeconfig_namespace(cluster.id),
        )
    except PlanValidationError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="plan_invalid",
            title="Provisioning plan is invalid",
        ) from error
    if (
        cluster.lens_namespace
        and normalized.lens_namespace != cluster.lens_namespace
        and service.lens_namespace_is_immutable(cluster)
    ):
        raise ClusterOverviewError(
            "The Lens namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="lens_namespace_immutable",
            title="Lens namespace is immutable",
        )
    prior_gateway_namespace = (
        current.plan.gateway.namespace if current is not None else (cluster.gateway_namespace or cluster.lens_namespace)
    )
    if (
        prior_gateway_namespace
        and normalized.gateway.namespace != prior_gateway_namespace
        and service.lens_namespace_is_immutable(cluster)
    ):
        raise ClusterOverviewError(
            "The Gateway namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="gateway_namespace_immutable",
            title="Gateway namespace is immutable",
        )
    if (
        current is not None
        and current.plan.monitoring.namespace
        and normalized.monitoring.namespace != current.plan.monitoring.namespace
        and service.lens_namespace_is_immutable(cluster)
    ):
        raise ClusterOverviewError(
            "The monitoring namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="monitoring_namespace_immutable",
            title="Monitoring namespace is immutable",
        )
    if (
        current is not None
        and current.plan.monitoring.grafana_namespace
        and normalized.monitoring.grafana_namespace != current.plan.monitoring.grafana_namespace
        and service.lens_namespace_is_immutable(cluster)
    ):
        raise ClusterOverviewError(
            "The Grafana namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="grafana_namespace_immutable",
            title="Grafana namespace is immutable",
        )
    _reject_shared_lens_namespace(
        cluster.id,
        normalized.lens_namespace,
        registry.read_kubeconfig(cluster.id),
        gateway_namespace=normalized.gateway.namespace,
    )
    # The unified lens namespace is user-chosen and cluster-global; it is never
    # suffixed or scoped per registration. Plan hash, unit_namespaces, preflight,
    # execution and the remediation script all use the same namespace.
    if normalized.handoff.namespace == "default":
        explicit_existing_secret = (
            "secret_namespace_mode" in payload.hf_token_secret.model_fields_set
            and normalized.hf_token_secret.secret_namespace_mode == "existing"  # noqa: S105 - namespace mode value
        ) or normalized.hf_token_secret.token_source.startswith("existing-secret:")
        hint_ns = normalized.hf_token_secret.secret_namespace if explicit_existing_secret else None
        fallback_ns = hint_ns or _validated_dns1123_namespace(registry.cluster_kubeconfig_namespace(cluster.id))
        # Lens writes the completion marker itself. Fall back to the lens
        # namespace when the kubeconfig has no readable namespace hint: the
        # admin script creates it and grants the edit identity get on exactly
        # this plan's marker ConfigMap.
        if not fallback_ns or fallback_ns == "default":
            fallback_ns = normalized.lens_namespace
        if fallback_ns and fallback_ns != "default":
            normalized = normalized.model_copy(
                update={"handoff": normalized.handoff.model_copy(update={"namespace": fallback_ns})}
            )
    if if_match is not None and (current is None or current.plan_hash != if_match):
        raise ClusterOverviewError(
            "The stored provisioning plan changed; reload it and retry",
            status_code=409,
            code="plan_conflict",
            title="Provisioning plan conflict",
            extra={"plan_hash": current.plan_hash} if current is not None else None,
        )
    existing_volume = _matching_storage_volume(normalized, cluster.id)
    if existing_volume is not None:
        # Reuse the old record without renaming or recreating its PV/PVC.
        normalized = normalized.model_copy(
            update={"storage": normalized.storage.model_copy(update={"volume_id": existing_volume.id})}
        )
    if normalized.model_cache.enabled and normalized.model_cache.entry_id:
        from llm_d_lens.model_cache.store import default_store as default_mc_store  # noqa: PLC0415

        existing_entry = default_mc_store().get(normalized.model_cache.entry_id)
        if existing_entry is not None and existing_entry.cluster_id != cluster.id:
            raise _model_cache_entry_id_conflict(normalized.model_cache.entry_id)
    if normalized.gateway.service_type is None:
        from llm_d_lens.model_service.gateway_ops import GatewayOpsService  # noqa: PLC0415

        try:
            existing_service_type = await GatewayOpsService().existing_gateway_service_type(
                cluster.id,
                normalized.gateway.namespace,
                normalized.gateway.name,
                normalized.gateway.provider,
            )
        except Exception:  # noqa: BLE001 - discovery is best-effort and must not block saving
            existing_service_type = None
        if existing_service_type in GATEWAY_SERVICE_TYPES:
            normalized = normalized.model_copy(
                update={"gateway": normalized.gateway.model_copy(update={"service_type": existing_service_type})}
            )
    if _execution_is_active(_execution().state(cluster.id)):
        raise ClusterOverviewError(
            "A cluster execution run is in progress; wait for it to finish or cancel it",
            status_code=409,
            code="execution_in_progress",
            title="Execution in progress",
            extra={"plan_hash": current.plan_hash} if current is not None else None,
        )
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415 - keeps the router import light

    cas_status = ClusterDao().compare_and_set_draft_provisioning_plan(
        cluster.id,
        _plan_payload(normalized),
        stale_before=_execution_stale_before(),
        expected_plan_hash=if_match,
        new_plan_hash=plan_hash(normalized),
        plan_hasher=_plan_hasher_for_cluster(cluster.id),
        mirrored_columns=_mirrored_plan_columns(normalized),
        invalidate_execution=True,
    )
    if cas_status == "not_found":
        raise ClusterOverviewError("Unknown cluster", status_code=404, code="cluster_not_found")
    if cas_status == "not_draft":
        raise ClusterOverviewError(
            "An active cluster's provisioning plan is frozen",
            status_code=409,
            code="cluster_not_draft",
            title="Cluster is not a draft",
        )
    if cas_status in {"execution_in_progress", "plan_conflict"}:
        latest_plan = None
        with contextlib.suppress(ClusterOverviewError):
            latest_plan = _guard().load_plan(cluster.id)
        if cas_status == "execution_in_progress":
            raise ClusterOverviewError(
                "A cluster execution run is in progress; wait for it to finish or cancel it",
                status_code=409,
                code="execution_in_progress",
                title="Execution in progress",
                extra={"plan_hash": latest_plan.plan_hash} if latest_plan is not None else None,
            )
        raise ClusterOverviewError(
            "The stored provisioning plan changed; reload it and retry",
            status_code=409,
            code="plan_conflict",
            title="Provisioning plan conflict",
            extra={"plan_hash": latest_plan.plan_hash} if latest_plan is not None else None,
        )
    if normalized.hf_token_secret.token_source.startswith("existing-secret:"):
        registry.delete_draft_hf_token(cluster.id)
    _invalidate_cluster_monitoring_caches(cluster.id)
    stored = _guard().load_plan(cluster.id)
    if stored is None:  # pragma: no cover - the row was just written above
        raise _plan_missing()
    return _plan_response(stored)


def _component_report_entry(operation: Any, executor: str, detail: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": operation.id,
        "step": operation.step,
        "title": operation.title,
        "executor": executor,
        "dependsOn": list(operation.depends_on),
        "userOwnedSecrets": list(operation.user_owned_secrets),
        "userSecretFields": list(operation.user_secret_fields),
        "secretCopy": operation.apply.secret_copy is not None,
    }
    if detail:
        entry["missing"] = [{"operationId": operation.id, "reason": detail, "scope": "namespace"}]
    return entry


async def _plan_component_states(
    cluster: registry.Cluster, state: Any, *, force: bool = False
) -> dict[str, dict[str, Any]]:
    """Detection states for this plan; a detection failure marks every component unknown."""
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415

    specs = component_detection.component_specs(state.plan)
    try:
        detected = await _fresh_component_detections(cluster, state, force=force)
    except Exception as error:  # noqa: BLE001 - undeterminable components must go to the admin script
        logger.warning("Component detection for plan evaluation failed for %s: %s", cluster.id, error)
        return {
            spec.key: {
                "state": component_detection.COMPONENT_STATE_UNKNOWN,
                "detail": f"Component detection failed: {error}",
            }
            for spec in specs
        }
    return {spec.key: detected.get(spec.key, {}) for spec in specs}


def _component_key_for(operation: Any) -> str | None:
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415

    return getattr(operation, "component_key", None) or component_detection.operation_component_key(operation)


def _component_state(states: Mapping[str, Mapping[str, Any]], key: str) -> str:
    return str((states.get(key) or {}).get("state") or "")


_VERSIONED_OPERATION_COMPONENT_KEYS = {
    "gateway.crds": "gateway.crds",
    "stack.crds": "stack.crds",
    "lws.crds": "lws.crds",
    "lws.controller": "lws",
}
_ADVISORY_CANDIDATE_STATES = frozenset(
    {
        component_detection.COMPONENT_STATE_SKIPPED,
        component_detection.COMPONENT_STATE_RUNNING,
        component_detection.COMPONENT_STATE_INSTALLED,
        component_detection.COMPONENT_STATE_UNKNOWN,
    }
)
_HEALTHY_COMPONENT_STATES = frozenset(
    {
        component_detection.COMPONENT_STATE_SKIPPED,
        component_detection.COMPONENT_STATE_RUNNING,
        component_detection.COMPONENT_STATE_INSTALLED,
    }
)


def _versioned_keys_for_plan(plan: Any | None) -> set[str]:
    if plan is None:
        return set(component_detection.versioned_component_keys())
    try:
        return set(component_detection.versioned_component_requirements(plan))
    except Exception:  # noqa: BLE001 - malformed plans cannot prove a version
        return set(component_detection.versioned_component_keys())


def _versioned_operation_key(operation: Any, plan: Any | None = None) -> str | None:
    key = _component_key_for(operation)
    if key is None:
        return None
    return key if key in _versioned_keys_for_plan(plan) else None


def _component_proof_current(
    plan: Any | None,
    states: Mapping[str, Mapping[str, Any]] | None,
    key: str | None,
) -> bool:
    if plan is None or not key or not states:
        return False
    state_info = states.get(key)
    if not isinstance(state_info, Mapping) or not state_info:
        return False
    return component_detection.component_version_proof_current(plan, state_info, key=key)


def _marker_component_proof_current(
    plan: Any | None,
    marker: Mapping[str, Any] | None,
    key: str | None,
) -> bool:
    if plan is None or not key or not isinstance(marker, Mapping):
        return False
    components = marker.get("components")
    if not isinstance(components, Mapping):
        return False
    entry = components.get(key)
    if not isinstance(entry, Mapping) or not entry:
        return False
    return component_detection.component_version_proof_current(plan, entry, key=key)


def _component_proof_current_with_marker(
    plan: Any | None,
    states: Mapping[str, Mapping[str, Any]] | None,
    marker: Mapping[str, Any] | None,
    key: str | None,
) -> bool:
    return _component_proof_current(plan, states, key) or _marker_component_proof_current(plan, marker, key)


def _versioned_operation_proof_current(
    operation: Any,
    states: Mapping[str, Mapping[str, Any]] | None,
    plan: Any | None,
    marker: Mapping[str, Any] | None = None,
) -> bool:
    key = _versioned_operation_key(operation, plan)
    if key is None:
        return True
    return _component_proof_current_with_marker(plan, states, marker, key)


def _advisory_candidate_operation_ids(
    operations: Sequence[Any],
    states: Mapping[str, Mapping[str, Any]] | None,
    plan: Any | None,
) -> set[str]:
    """Versioned operations whose current pin cannot be proven in a non-blocking state."""
    states = states or {}
    candidate_ids: set[str] = set()
    for operation in operations:
        key = _versioned_operation_key(operation, plan)
        if key is None:
            continue
        state_info = states.get(key) or {}
        state = str(state_info.get("state") or "")
        if state not in _ADVISORY_CANDIDATE_STATES:
            continue
        if plan is not None and component_detection.component_version_proof_current(plan, state_info, key=key):
            continue
        candidate_ids.add(str(operation.id))
    return candidate_ids


def _unproven_versioned_operation_ids(
    operations: Sequence[Any],
    states: Mapping[str, Mapping[str, Any]] | None,
    plan: Any | None,
) -> set[str]:
    """Versioned operations whose current pin cannot be proven from detection states."""
    states = states or {}
    unproven: set[str] = set()
    for operation in operations:
        key = _versioned_operation_key(operation, plan)
        if key is None:
            continue
        if not _component_proof_current(plan, states, key):
            unproven.add(str(operation.id))
    return unproven


def _versioned_operation_map(plan: Any | None, operations: Sequence[Any] | None = None) -> dict[str, str]:
    requirements = _versioned_keys_for_plan(plan)
    mapping = {
        operation_id: key for operation_id, key in _VERSIONED_OPERATION_COMPONENT_KEYS.items() if key in requirements
    }
    for operation in operations or ():
        key = _versioned_operation_key(operation, plan)
        if key is not None:
            mapping[str(operation.id)] = key
    return mapping


def _sanitize_versioned_marker(
    marker: Mapping[str, Any] | None,
    plan: Any | None = None,
    *,
    states: Mapping[str, Mapping[str, Any]] | None = None,
    operations: Sequence[Any] | None = None,
    admin_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Drop unproven versioned operations from a handoff marker.

    A marker component entry that proves the current pin, or live detection
    states when the caller has them, keeps the operation. Unproven versioned
    operations are removed from ``operations`` and ``operationStates`` so an
    old skip cannot satisfy the current plan. When ``admin_ids`` is supplied,
    the marker status/verified flag is recomputed from those blocking admin
    operations only.
    """
    updated = dict(marker or {})
    if not updated or plan is None:
        return updated
    requirements = _versioned_keys_for_plan(plan)
    if not requirements:
        return updated
    components = updated.get("components") if isinstance(updated.get("components"), Mapping) else {}
    proof_by_key: dict[str, bool] = {}
    for key in requirements:
        proof = False
        entry = components.get(key) if isinstance(components, Mapping) else None
        if isinstance(entry, Mapping) and entry:
            proof = component_detection.component_version_proof_current(plan, entry, key=key)
        if not proof and isinstance(states, Mapping):
            state_info = states.get(key)
            if isinstance(state_info, Mapping) and state_info:
                proof = component_detection.component_version_proof_current(plan, state_info, key=key)
        proof_by_key[key] = proof
    operation_map = _versioned_operation_map(plan, operations)
    unproven_ids = {operation_id for operation_id, key in operation_map.items() if not proof_by_key.get(key, False)}
    if unproven_ids:
        raw_operations = updated.get("operations")
        if isinstance(raw_operations, Sequence) and not isinstance(raw_operations, (str, bytes)):
            new_operations = [item for item in raw_operations if str(item) not in unproven_ids]
            if list(raw_operations) != new_operations:
                updated["operations"] = new_operations
        raw_states = updated.get("operationStates")
        if isinstance(raw_states, Mapping):
            new_states = {key: value for key, value in raw_states.items() if str(key) not in unproven_ids}
            if new_states != dict(raw_states):
                updated["operationStates"] = new_states
    if admin_ids is not None:
        status = str(updated.get("status") or "")
        if status in {"complete", "partial"}:
            required = [str(operation_id) for operation_id in admin_ids if str(operation_id)]
            present = {str(item) for item in (updated.get("operations") or ())}
            if any(operation_id not in present for operation_id in required):
                updated["status"] = "partial"
                updated["verified"] = False
            else:
                updated["status"] = "complete"
                updated["verified"] = True
    return updated


def _filter_skipped_component_operations(
    operations: Sequence[Any],
    states: Mapping[str, Mapping[str, Any]],
    plan: Any | None = None,
) -> list[Any]:
    """Remove operations for healthy existing components so they are never checked or scripted.

    Versioned components (CRD bundles and the LWS controller) are skipped only
    when their current pinned version is proven; an unverified existing
    component stays in the evaluation so it can become advisory or blocking.
    """
    skipped_ids = {
        operation.id
        for operation in operations
        if _component_state(states, _component_key_for(operation) or "") in _HEALTHY_COMPONENT_STATES
        and (
            _versioned_operation_key(operation, plan) is None
            or _versioned_operation_proof_current(operation, states, plan)
        )
    }
    if not skipped_ids:
        return list(operations)
    return [
        replace(
            operation,
            depends_on=tuple(dependency for dependency in operation.depends_on if dependency not in skipped_ids),
        )
        for operation in operations
        if operation.id not in skipped_ids
    ]


_RECORD_SATISFIED_STATES = frozenset({"done", "skipped-existing", "running", "installed"})


def _filter_record_satisfied_operations(
    operations: Sequence[Any],
    states: Mapping[str, str],
    component_states: Mapping[str, Mapping[str, Any]] | None = None,
    plan: Any | None = None,
) -> list[Any]:
    """Remove operations the administrator record already completed for this namespace.

    A versioned operation is satisfied by the record only when the current pin
    is proven; a metadata-less skipped-existing versioned component is never
    considered satisfied.
    """
    component_states = component_states or {}
    satisfied = {
        operation.id
        for operation in operations
        if states.get(str(operation.id)) in _RECORD_SATISFIED_STATES
        and _record_may_satisfy(operation)
        and _component_state(component_states, _component_key_for(operation) or "")
        not in _RECORD_BLOCKED_BY_DETECTION_STATES
        and (
            _versioned_operation_key(operation, plan) is None
            or _versioned_operation_proof_current(operation, component_states, plan)
        )
    }
    if not satisfied:
        return list(operations)
    return [
        replace(
            operation,
            depends_on=tuple(dependency for dependency in operation.depends_on if dependency not in satisfied),
        )
        for operation in operations
        if operation.id not in satisfied
    ]


def _ordered_operations(operations: Sequence[Any]) -> list[Any]:
    """Return ``operations`` in topological order when local edges are out of order."""
    ops = list(operations)
    by_id = {op.id: op for op in ops}
    seen_order: set[str] = set()
    for op in ops:
        if any(dep in by_id and dep not in seen_order for dep in op.depends_on):
            return list(_topological_order(ops))
        seen_order.add(op.id)
    return ops


def _apply_component_states(
    operations: Sequence[Any],
    report: OperationReport,
    states: Mapping[str, Mapping[str, Any]],
) -> OperationReport:
    """Apply detection overrides, close admin dependencies, and validate the split."""
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415

    ordered_ops = _ordered_operations(operations)
    by_id = {op.id: op for op in ordered_ops}
    existing_user = {str(entry["id"]): entry for entry in report.user_operations if entry.get("id")}
    existing_admin = {str(entry["id"]): entry for entry in report.admin_operations if entry.get("id")}
    existing_lens = {str(entry["id"]): entry for entry in report.lens_operations if entry.get("id")}
    existing_blocked = {str(entry["id"]): entry for entry in report.blocked_operations if entry.get("id")}
    existing_advisory = {str(entry["id"]): entry for entry in report.advisory_operations if entry.get("id")}

    unknown_entries: dict[str, dict[str, Any]] = {}
    blocked_entries: dict[str, dict[str, Any]] = {}
    for operation in ordered_ops:
        key = _component_key_for(operation)
        if not key:
            continue
        state_info = states.get(key) or {}
        state = str(state_info.get("state") or "")
        detail = state_info.get("detail")
        if state == component_detection.COMPONENT_STATE_UNKNOWN:
            if operation.id in existing_blocked and not _is_promotable_to_admin(operation):
                continue
            if operation.id in existing_admin and not detail:
                unknown_entries[operation.id] = existing_admin[operation.id]
            else:
                unknown_entries[operation.id] = _component_report_entry(operation, "admin", detail)
        elif state in {
            component_detection.COMPONENT_STATE_VERSION_MISMATCH,
            component_detection.COMPONENT_STATE_VERSION_UNKNOWN,
            component_detection.COMPONENT_STATE_UNHEALTHY,
        }:
            is_lens_op = operation.executor == "lens" or getattr(operation.apply, "kind", None) == "lens"
            blocked_entries[operation.id] = _component_report_entry(
                operation,
                "lens" if is_lens_op else "user",
                detail,
            )
    if not unknown_entries and not blocked_entries:
        return report

    blocked_set = (set(existing_blocked) - set(unknown_entries)) | set(blocked_entries)
    admin_seed_set = (set(existing_admin) - blocked_set) | set(unknown_entries)
    seed_admin_ids = [op.id for op in ordered_ops if op.id in admin_seed_set]
    seed_admin_ids.extend(op_id for op_id in existing_admin if op_id in admin_seed_set and op_id not in by_id)

    known_report_ids = (
        set(existing_user) | set(existing_admin) | set(existing_lens) | set(existing_blocked) | set(existing_advisory)
    )
    completed_ids = {op.id for op in ordered_ops if op.id not in known_report_ids}
    closed_admin_ids = promote_admin_dependencies(
        ordered_ops,
        seed_admin_ids,
        completed_ids=completed_ids,
        blocked_ids=blocked_set,
    )
    admin_set = set(closed_admin_ids)
    lens_set = {op_id for op_id in existing_lens if op_id not in admin_set and op_id not in blocked_set}
    user_set = {op_id for op_id in existing_user if op_id not in admin_set and op_id not in blocked_set}

    validate_operation_split(
        ordered_ops,
        user_ids=user_set,
        admin_ids=admin_set,
        lens_ids=lens_set,
        blocked_ids=blocked_set,
        # A blocked upstream component is already actionable in
        # ``blocked_operations``; an admin downstream step must not turn the
        # permission check into a dependency error. User and live lens
        # dependencies still fail closed.
        completed_ids=completed_ids | blocked_set,
    )

    def _admin_entry(op: Any) -> dict[str, Any]:
        if op.id in unknown_entries:
            return unknown_entries[op.id]
        if op.id in existing_admin:
            return existing_admin[op.id]
        if op.id in existing_user:
            return {**existing_user[op.id], "executor": "admin"}
        if op.id in existing_lens:
            return {**existing_lens[op.id], "executor": "admin"}
        return _component_report_entry(op, "admin")

    admin: list[dict[str, Any]] = []
    for op_id in closed_admin_ids:
        if op_id in by_id:
            admin.append(_admin_entry(by_id[op_id]))
        elif op_id in existing_admin:
            admin.append(existing_admin[op_id])

    user = [existing_user[op.id] for op in ordered_ops if op.id in user_set and op.id in existing_user]
    user.extend(
        entry for entry in report.user_operations if entry.get("id") not in by_id and entry.get("id") in user_set
    )

    lens = [existing_lens[op.id] for op in ordered_ops if op.id in lens_set and op.id in existing_lens]
    lens.extend(
        entry for entry in report.lens_operations if entry.get("id") not in by_id and entry.get("id") in lens_set
    )

    blocked = [
        blocked_entries[op.id] if op.id in blocked_entries else existing_blocked[op.id]
        for op in ordered_ops
        if op.id in blocked_set and (op.id in blocked_entries or op.id in existing_blocked)
    ]
    blocked.extend(
        entry for entry in report.blocked_operations if entry.get("id") not in by_id and entry.get("id") in blocked_set
    )

    if not unknown_entries and not blocked_entries:
        return report
    return report.model_copy(
        update={
            "user_operations": user,
            "admin_operations": admin,
            "lens_operations": lens,
            "blocked_operations": blocked,
            "advisory_operations": list(report.advisory_operations),
            "status": "blocked" if blocked else "admin_required" if admin else "ready",
            "sufficient": not admin and not blocked,
        }
    )


async def _reclassify_admin_granted_secret_operations(
    cluster: registry.Cluster,
    state: Any,
    report: OperationReport,
) -> OperationReport:
    """Report lens-namespace Secret writes as awaiting the administrator grant.

    The admin script can only bind the role when the kubeconfig subject is
    detectable; otherwise the blocked state stays and the UI asks for a manual
    binding rather than promising a runnable operation.
    """
    lens_namespace = state.plan.lens_namespace
    candidates = [
        entry for entry in report.blocked_operations if user_secret_awaiting_admin(entry, lens_namespace=lens_namespace)
    ]
    if not candidates:
        return report
    try:
        subject = await detect_kubeconfig_subject(cluster.id)
        subject_detected = namespace_operator_role_binding_manifest(lens_namespace, subject) is not None
    except Exception:  # noqa: BLE001 - an undetectable subject keeps the operation blocked
        subject_detected = False
    if not subject_detected:
        candidate_ids = {str(entry.get("id") or "") for entry in candidates}
        blocked = [
            {**entry, "blockedReason": "subject_unknown"} if str(entry.get("id") or "") in candidate_ids else entry
            for entry in report.blocked_operations
        ]
        return report.model_copy(update={"blocked_operations": blocked})
    return reclassify_admin_granted_user_secrets(
        report,
        lens_namespace=lens_namespace,
        subject_detected=True,
    )


_VERSIONED_OPERATION_IDS = frozenset(_VERSIONED_OPERATION_COMPONENT_KEYS)


def _clear_stored_admin_record_states(cluster_id: str) -> None:
    try:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        def _drop(current: Mapping[str, Any]) -> dict[str, Any]:
            if not isinstance(current, Mapping):
                return {}
            updated = dict(current)
            updated.pop("recordOperationStates", None)
            updated.pop("recordClusterId", None)
            return updated

        ClusterDao().mutate_component_detections(cluster_id, _drop)
    except Exception:  # noqa: BLE001 - clearing the stale shortcut is best effort
        logger.debug("Could not clear stored admin record states for %s", cluster_id, exc_info=True)


def _stored_admin_record_operation_states(cluster_id: str) -> dict[str, str]:
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    try:
        stored = ClusterDao().get_component_detections(cluster_id) or {}
    except Exception:  # noqa: BLE001 - DB-less tests keep the fallback read
        return {}
    if str(stored.get("recordClusterId") or "").strip() != cluster_id:
        # States cached before the record's cluster id was stored (or from a
        # record written for another cluster) cannot prove anything.
        return {}
    raw = stored.get("recordOperationStates")
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(operation_id): str(state)
        for operation_id, state in raw.items()
        if str(state) in _RECORD_SATISFIED_STATES and str(operation_id) not in _VERSIONED_OPERATION_IDS
    }


async def _load_admin_record_operation_states(cluster: registry.Cluster, state: Any) -> dict[str, str]:
    """Read per-operation record states live first; use the cached shortcut only on read failure."""
    try:
        from llm_d_lens.cluster import component_detection  # noqa: PLC0415
        from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

        try:
            kubeconfig_namespace = registry.cluster_kubeconfig_namespace(cluster.id)
        except Exception:  # noqa: BLE001 - optional fallback location
            kubeconfig_namespace = None
        evidence, _source = await component_detection.read_admin_evidence(
            scoped_runner(cluster.id),
            state.plan,
            handoff_namespaces=(state.plan.handoff.namespace, kubeconfig_namespace),
        )
        if not evidence:
            _clear_stored_admin_record_states(cluster.id)
            return {}
        live_states = component_detection.read_record_operation_states(
            evidence,
            cluster_id=cluster.id,
            gateway_uid=_cluster_gateway_uid(cluster.id),
        )
        if not live_states:
            # An empty record cannot prove old cached completions either.
            _clear_stored_admin_record_states(cluster.id)
            return {}
        return live_states
    except Exception:  # noqa: BLE001 - an unreadable record falls back to the last live cache
        return _stored_admin_record_operation_states(cluster.id)


async def _evaluate_plan_operations(
    cluster: registry.Cluster,
    state: Any,
    *,
    use_cache: bool = True,
    operations: Sequence[Any] | None = None,
    states: Mapping[str, Mapping[str, Any]] | None = None,
    record_states: Mapping[str, str] | None = None,
) -> tuple[list[Any], OperationReport]:
    """Build and evaluate a stored plan, mapping every catalog/check failure.

    ``record_states`` lets a caller that already read the administrator
    verification record reuse that read; ``None`` reads it here as before.
    """
    try:
        plan_operations = (
            list(operations)
            if operations is not None
            else build_operations(
                state.plan,
                cluster_id=cluster.id,
                storage_volume=_plan_storage_volume(state.plan, cluster.id),
            )
        )
        component_states = (
            states if states is not None else await _plan_component_states(cluster, state, force=not use_cache)
        )
        plan_operations = _filter_skipped_component_operations(
            plan_operations,
            component_states,
            plan=state.plan,
        )
        if record_states is None:
            record_states = await _load_admin_record_operation_states(cluster, state)
        plan_operations = _filter_record_satisfied_operations(
            plan_operations,
            record_states,
            component_states,
            plan=state.plan,
        )
        non_blocking_ids = _advisory_candidate_operation_ids(plan_operations, component_states, state.plan)
        report = await evaluate_operations(
            cluster.id,
            plan_operations,
            plan_hash=state.plan_hash,
            plan_version=state.plan_version,
            handoff_namespace=state.plan.handoff.namespace,
            use_cache=use_cache,
            non_blocking_operation_ids=non_blocking_ids,
        )
        report = _apply_component_states(plan_operations, report, component_states)
        report = await _reclassify_admin_granted_secret_operations(cluster, state, report)
        report = _reclassify_monitoring_rbac_operations(report, cluster_id=cluster.id, plan=state.plan)
        report = await _reclassify_lens_namespace_rbac(
            report,
            cluster=cluster,
            state=state,
            operations=plan_operations,
        )
        report = _classify_advisory_operations(plan_operations, report, component_states, state.plan)
        sanitized_marker = _sanitize_versioned_marker(
            report.marker,
            state.plan,
            states=component_states,
            operations=plan_operations,
            admin_ids=[str(entry.get("id") or "") for entry in report.admin_operations if entry.get("id")],
        )
        if sanitized_marker != report.marker:
            report = report.model_copy(update={"marker": sanitized_marker})
    except EgressBlockedError as error:
        raise _egress_blocked(error) from None
    except CapabilityCheckUnavailable as error:
        raise ClusterOverviewError(
            f"Kubernetes permission check is unavailable: {error}",
            status_code=503,
            code="capability_check_unavailable",
            title="Permission check unavailable",
        ) from error
    except OperationDependencyError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_dependency_invalid",
            title="Operation dependency invalid",
        ) from error
    except ValueError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_invalid",
            title="Operation catalog is invalid",
        ) from error
    return plan_operations, report


async def _plan_evaluation(
    cluster: registry.Cluster,
    state: Any,
    *,
    force: bool,
) -> tuple[list[Any], list[Any], OperationReport, dict[str, dict[str, Any]], dict[str, str]]:
    """All plan operations, the detection-filtered operations, report, states and record states."""
    # Detection runs before the catalog so operations that depend on persisted
    # detection metadata (monitoring dashboard placement) declare checks in the
    # namespace they actually write to.
    states = await _plan_component_states(cluster, state, force=force)
    try:
        operations = build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=_plan_storage_volume(state.plan, cluster.id),
        )
    except OperationDependencyError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_dependency_invalid",
            title="Operation dependency invalid",
        ) from error
    except ValueError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_invalid",
            title="Operation catalog is invalid",
        ) from error
    # Read the administrator verification record once per evaluation. Reading it
    # here (rather than only inside ``_evaluate_plan_operations``) keeps the
    # idempotent cache clear in ``_load_admin_record_operation_states`` and lets
    # callers reuse the states for satisfaction instead of issuing a second read.
    record_states = await _load_admin_record_operation_states(cluster, state)
    filtered, report = await _evaluate_plan_operations(
        cluster,
        state,
        use_cache=not force,
        operations=operations,
        states=states,
        record_states=record_states,
    )
    return list(operations), filtered, report, states, record_states


_COMPLETED_OPERATION_STATUSES = frozenset(
    {"user_done", "admin_done", "lens_done", "lens_warning", "succeeded", "satisfied_detection", "advisory"}
)
SATISFIED_DETECTION_STATUS = "satisfied_detection"
_DONE_BY_LEDGER = frozenset(
    {"user_done", "admin_done", "lens_done", "lens_warning", "succeeded", SATISFIED_DETECTION_STATUS, "advisory"}
)
_SATISFIED_BY_DETECTION_STATES = frozenset({"skipped-existing", "running", "installed"})
_SATISFIED_OPERATION_STATUSES = frozenset(
    {"done-ledger", "done-marker", "satisfied-detection", "satisfied-record", "lens"}
)
_DONE_OPERATION_STATUSES = frozenset({"done-ledger", "done-marker", "satisfied-detection", "satisfied-record"})
#: Maps the internal satisfaction classification (hyphenated) onto the ledger
#: status vocabulary the execution response and ``executionOperations`` use.
#: ``done-ledger`` is absent on purpose: the replay prefers the recorded ledger
#: value, so it only reaches this map if that value is unexpectedly missing.
_LEDGER_STATUS_BY_CLASSIFICATION = {
    "done-marker": "admin_done",
    "satisfied-detection": SATISFIED_DETECTION_STATUS,
    "satisfied-record": SATISFIED_DETECTION_STATUS,
}
#: Non-lens operations a token-less completion may treat as already satisfied.
#: ``done-ledger`` is deliberately absent: it means a user/admin ran the
#: operation under an execution token, whose expiry must not be bypassed.
_TOKENLESS_COMPLETABLE_STATUSES = frozenset({"done-marker", "satisfied-detection", "satisfied-record", "advisory"})

#: Operations whose effect is the same for every Lens cluster that reuses a
#: namespace and therefore remains valid when an administrator record proves it.
#: Per-cluster/plan-identity operations (gateway manifests/authz/exposure,
#: storage PV/PVC, cache/model-cache secrets and jobs, image prepull, the
#: pool, monitoring verification/dashboards) stay out: a record from another
#: cluster must not satisfy them.
_RECORD_SATISFIABLE_OPERATION_IDS = frozenset(
    {
        "gateway.namespace",
        "gateway.crds",
        "gateway.authz",
        "stack.crds",
        "lws.namespace",
        "lws.crds",
        "lws.controller",
        "images.namespace",
        "monitoring.stack",
        "monitoring.grafana",
    }
)
# Aligned with component_detection.RECORD_PROVABLE_COMPONENT_*: cluster-wide and
# namespace-stable installs qualify. Per-cluster objects (gateway manifests,
# exporter/monitor, storage, HF secret, model cache) stay live-detection only;
# ``gateway.authz`` qualifies only after read_record_operation_states filtered
# the op state to this cluster id and live detection did not report it absent or
# unhealthy.
_RECORD_SATISFIABLE_PREFIXES = ("gateway.provider.", "accelerator.")
_RECORD_BLOCKED_BY_DETECTION_STATES = frozenset(
    {
        component_detection.COMPONENT_STATE_ABSENT,
        component_detection.COMPONENT_STATE_OUTDATED,
        component_detection.COMPONENT_STATE_VERSION_MISMATCH,
        component_detection.COMPONENT_STATE_VERSION_UNKNOWN,
        component_detection.COMPONENT_STATE_UNHEALTHY,
    }
)


def _record_may_satisfy(operation: Any) -> bool:
    """Whether an administrator record may stand in for this operation.

    Only promotable non-Lens operations qualify; cluster-wide/namespace-stable
    installs are allowed, per-cluster objects are not.
    """
    if not _is_promotable_to_admin(operation):
        return False
    operation_id = str(getattr(operation, "id", "") or "")
    if operation_id in _RECORD_SATISFIABLE_OPERATION_IDS:
        return True
    if operation_id.startswith(_RECORD_SATISFIABLE_PREFIXES):
        return True
    # The accelerator exporter install is a cluster-wide admin component, like
    # an accelerator driver. Its monitor (``monitoring.accelerator.<p>.monitor``)
    # is a Lens-owned ServiceMonitor and stays live-detected only.
    if operation_id.startswith("monitoring.accelerator.") and not operation_id.endswith(".monitor"):
        return True
    return str(getattr(operation, "component_key", "") or "").startswith("exporter:")


async def _resolve_lens_fallback_operations(
    cluster: Any,
    state: Any,
    operations: Sequence[Any],
    *,
    states: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    """Resolve every ``lens_fallback`` operation to ``lens`` or ``admin``.

    The evaluator's SSAR result is the single source of truth. An evaluation
    failure is treated as ``admin`` so completion never runs an unverified
    operation as Lens; the caller then reports it as unfinished admin work
    instead of a misleading 403/504.
    """
    candidates = [operation for operation in operations if bool(getattr(operation, "lens_fallback", False))]
    if not candidates:
        return {}
    try:
        report = await evaluate_operations(
            cluster.id,
            operations,
            plan_hash=state.plan_hash,
            plan_version=state.plan_version,
            handoff_namespace=state.plan.handoff.namespace,
            use_cache=True,
            non_blocking_operation_ids=_advisory_candidate_operation_ids(operations, states, state.plan),
        )
    except Exception as error:  # noqa: BLE001 - unresolved means "not proven Lens"
        logger.warning("Could not resolve lens-fallback operations for %s: %s", cluster.id, error)
        return {operation.id: "admin" for operation in candidates}
    lens_ids = {str(entry.get("id") or "") for entry in report.lens_operations}
    return {operation.id: ("lens" if operation.id in lens_ids else "admin") for operation in candidates}


def _operation_satisfaction(
    operations: Sequence[Any],
    *,
    states: Mapping[str, Mapping[str, Any]],
    ledger: Mapping[str, str] | None,
    marker: Mapping[str, Any] | None,
    report: OperationReport | None = None,
    trust_marker: bool = False,
    record_states: Mapping[str, str] | None = None,
    lens_fallback_resolution: Mapping[str, str] | None = None,
    plan: Any | None = None,
) -> dict[str, str]:
    """The single source of truth for every plan operation's satisfaction.

    Statuses: ``done-ledger``, ``done-marker``, ``satisfied-detection``,
    ``satisfied-record``, ``lens``, ``advisory``, ``pending-user``,
    ``pending-admin`` or ``blocked``.

    The evaluation report already removes operations the marker and ledger
    proved complete, so an explicit pending classification in the report wins
    over a stale ledger entry. Versioned operations (CRD bundles and the LWS
    controller) are proved done only by a current-pin version proof; an old
    record, ledger entry, marker entry or metadata-less skipped detection is
    never enough and leaves the operation advisory when non-blocking.
    """
    ledger = ledger or {}
    marker_verified = bool((marker or {}).get("verified"))
    marker_operations = (
        {str(operation_id) for operation_id in (marker or {}).get("operations") or ()} if marker_verified else set()
    )
    report_admin = {str(entry.get("id") or "") for entry in (report.admin_operations if report else ())}
    report_user = {str(entry.get("id") or "") for entry in (report.user_operations if report else ())}
    report_lens = {str(entry.get("id") or "") for entry in (report.lens_operations if report else ())}
    report_blocked = {str(entry.get("id") or "") for entry in (report.blocked_operations if report else ())}
    report_advisory = {str(entry.get("id") or "") for entry in (report.advisory_operations if report else ())}
    record_states = record_states or {}
    statuses: dict[str, str] = {}
    for operation in operations:
        operation_id = operation.id
        # A lens_fallback operation is Lens only when the evaluator proved every
        # required check; otherwise it stays an administrator operation. Without
        # an explicit resolution (older callers) keep the historical lens default.
        lens_fallback_is_lens = bool(getattr(operation, "lens_fallback", False)) and (
            lens_fallback_resolution is None or lens_fallback_resolution.get(operation_id) == "lens"
        )
        is_lens = (
            operation.executor == "lens" or getattr(operation.apply, "kind", None) == "lens" or lens_fallback_is_lens
        )
        component_key = _component_key_for(operation) or ""
        versioned_key = _versioned_operation_key(operation, plan)
        proof_current = (
            True if versioned_key is None else _component_proof_current_with_marker(plan, states, marker, versioned_key)
        )
        component_state = _component_state(states, component_key)
        is_advisory_candidate = versioned_key is not None and component_state in _ADVISORY_CANDIDATE_STATES
        record_satisfied = (
            operation_id not in report_user
            and _record_may_satisfy(operation)
            and record_states.get(operation_id) in {"done", "skipped-existing", "running", "installed"}
            and component_state not in _RECORD_BLOCKED_BY_DETECTION_STATES
            and proof_current
        )
        if record_satisfied:
            statuses[operation_id] = "satisfied-record"
            continue
        if report is not None and operation_id in report_admin:
            if (
                trust_marker
                and operation_id in marker_operations
                and _is_promotable_to_admin(operation)
                and proof_current
            ):
                statuses[operation_id] = "done-marker"
            else:
                statuses[operation_id] = "pending-admin"
            continue
        if report is not None and operation_id in report_blocked:
            statuses[operation_id] = "blocked"
            continue
        if report is not None and operation_id in report_lens:
            statuses[operation_id] = "lens"
            continue
        if report is not None and operation_id in report_user:
            statuses[operation_id] = "pending-user"
            continue
        ledger_status = ledger.get(operation_id)
        if ledger_status == "advisory":
            statuses[operation_id] = "advisory"
            continue
        if ledger_status in _DONE_BY_LEDGER and proof_current:
            statuses[operation_id] = "done-ledger"
            continue
        if operation_id in marker_operations and _is_promotable_to_admin(operation) and proof_current:
            statuses[operation_id] = "done-marker"
            continue
        if component_state in _SATISFIED_BY_DETECTION_STATES and proof_current:
            statuses[operation_id] = "satisfied-detection"
            continue
        if report is not None and operation_id in report_advisory:
            statuses[operation_id] = "advisory"
            continue
        if report is None and is_advisory_candidate:
            statuses[operation_id] = "advisory"
            continue
        if is_lens:
            statuses[operation_id] = "lens"
            continue
        statuses[operation_id] = "pending-user"
    return statuses


def _prune_satisfied_report(report: OperationReport, statuses: Mapping[str, str]) -> OperationReport:
    """Remove operations the satisfaction function proves complete."""

    def _keep(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [entry for entry in entries if statuses.get(str(entry.get("id") or "")) not in _DONE_OPERATION_STATUSES]

    admin = _keep(report.admin_operations)
    user = _keep(report.user_operations)
    lens = _keep(report.lens_operations)
    blocked = _keep(report.blocked_operations)
    advisory = _keep(report.advisory_operations)
    status = "blocked" if blocked else "admin_required" if admin else "ready"
    return report.model_copy(
        update={
            "status": status,
            "sufficient": not admin and not blocked,
            "user_operations": user,
            "admin_operations": admin,
            "lens_operations": lens,
            "blocked_operations": blocked,
            "advisory_operations": advisory,
        }
    )


def _excluded_admin_operation_ids(report: OperationReport | None) -> set[str]:
    if report is None:
        return set()
    return {str(entry.get("id") or "") for entry in report.advisory_operations if entry.get("id")}


def _reclassified_admin_operation_ids(
    cluster_id: str,
    operations: Sequence[Any],
    *,
    current_admin_ids: Iterable[str] = (),
    excluded_ids: Iterable[str] = (),
) -> list[str]:
    ledger = _execution().operations(cluster_id) or {}
    current = set(current_admin_ids)
    excluded = {str(item) for item in excluded_ids if str(item)}
    return [
        operation.id
        for operation in operations
        if operation.id not in excluded
        and (
            ledger.get(operation.id) == "failed_permission"
            or (ledger.get(operation.id) == "admin_done" and operation.id not in current)
        )
        and _is_promotable_to_admin(operation)
    ]


def _effective_admin_operation_ids(
    cluster_id: str,
    operations: Sequence[Any],
    *,
    current_admin_ids: Iterable[str] = (),
    extra_admin_ids: Iterable[str] = (),
    blocked_ids: Iterable[str] = (),
    satisfied_ids: Iterable[str] = (),
    excluded_ids: Iterable[str] = (),
) -> tuple[list[str], list[str], set[str]]:
    ledger = _execution().operations(cluster_id) or {}
    completed_ids = {op_id for op_id, status in ledger.items() if status in _COMPLETED_OPERATION_STATUSES} | {
        str(operation_id) for operation_id in satisfied_ids
    }
    excluded_set = {str(item) for item in excluded_ids if str(item)}
    current_tuple = tuple(operation_id for operation_id in current_admin_ids if str(operation_id) not in excluded_set)
    current_set = set(current_tuple)
    by_id = {operation.id: operation for operation in operations}
    reclassified = _reclassified_admin_operation_ids(
        cluster_id,
        operations,
        current_admin_ids=current_tuple,
        excluded_ids=excluded_set,
    )
    extra_valid = [
        op_id
        for op_id in extra_admin_ids
        if str(op_id) not in excluded_set and (op_id not in by_id or _is_promotable_to_admin(by_id[op_id]))
    ]
    for op_id in extra_valid:
        if op_id not in current_set and op_id not in reclassified:
            reclassified.append(op_id)
    seed_ids = [
        op_id for op_id in dict.fromkeys([*current_tuple, *reclassified, *extra_valid]) if op_id not in excluded_set
    ]
    closed_admin_ids = list(
        promote_admin_dependencies(
            operations,
            seed_ids,
            completed_ids=completed_ids,
            blocked_ids={*blocked_ids, *excluded_set},
        )
    )
    return closed_admin_ids, reclassified, completed_ids


def _normalize_handoff_marker(
    marker: Mapping[str, Any],
    admin_ids: Sequence[str],
    *,
    excluded_ids: Iterable[str] = (),
) -> dict[str, Any]:
    updated = dict(marker)
    if (
        updated
        and _remaining_admin_operations(updated, list(admin_ids), excluded_ids=excluded_ids)
        and (bool(updated.get("verified")) or updated.get("status") == "complete")
    ):
        updated["status"] = "partial"
        updated["verified"] = False
    return updated


def _handoff_completed_operation_ids(
    cluster_id: str,
    marker: Mapping[str, Any],
    *,
    excluded_ids: Iterable[str] = (),
) -> set[str]:
    """Admin operations a verified handoff already completed for the current plan.

    The marker is only ``verified`` when its plan hash matches the evaluated
    plan, so a plan change makes its operations required again. The ledger must
    also record ``admin_done``: a verified marker alone means the administrator
    ran the script, but not that this cluster's run recorded the result.
    """
    if not marker.get("verified"):
        return set()
    excluded = {str(item) for item in excluded_ids if str(item)}
    marked = {str(item) for item in (marker.get("operations") or []) if item and str(item) not in excluded}
    if not marked:
        return set()
    ledger = _execution().operations(cluster_id) or {}
    return {operation_id for operation_id in marked if ledger.get(operation_id) == "admin_done"}


def _awaiting_admin_entries(report: OperationReport) -> list[dict[str, Any]]:
    return [entry for entry in report.user_operations if entry.get("awaitingAdmin")]


def _block_awaiting_admin_after_verified_marker(report: OperationReport) -> OperationReport:
    """Turn an unfulfilled post-admin grant into a blocker once the marker verified.

    The marker proves the administrator ran a script, but an older script may
    predate the marker-reader/lens-operator grant. Leaving the operation as a
    runnable user step would let execution hit a 403, so it becomes blocked with
    instructions to re-run the latest script.
    """
    awaiting = _awaiting_admin_entries(report)
    if not awaiting or not report.marker.get("verified") or report.admin_operations:
        return report
    awaiting_ids = {str(entry.get("id") or "") for entry in awaiting}
    user_operations = [entry for entry in report.user_operations if str(entry.get("id") or "") not in awaiting_ids]
    blocked_operations = [
        *report.blocked_operations,
        *({**entry, "executor": "user", "blockedReason": "admin_grant_missing"} for entry in awaiting),
    ]
    return report.model_copy(
        update={
            "status": "blocked",
            "sufficient": False,
            "user_operations": user_operations,
            "blocked_operations": blocked_operations,
        }
    )


def _report_with_reclassified_operations(
    cluster_id: str,
    operations: list[Any],
    report: OperationReport,
    *,
    excluded_operation_ids: Iterable[str] = (),
) -> OperationReport:
    excluded_ids = set(_excluded_admin_operation_ids(report)) | {
        str(item) for item in excluded_operation_ids if str(item)
    }
    current_admin_ids = tuple(
        str(entry["id"])
        for entry in report.admin_operations
        if entry.get("id") and str(entry["id"]) not in excluded_ids
    )
    blocked_ids = tuple(str(entry["id"]) for entry in report.blocked_operations if entry.get("id"))
    closed_admin_ids, reclassified, _completed_ids = _effective_admin_operation_ids(
        cluster_id,
        operations,
        current_admin_ids=current_admin_ids,
        blocked_ids=blocked_ids,
        excluded_ids=excluded_ids,
    )
    normalized_marker = _normalize_handoff_marker(report.marker, closed_admin_ids, excluded_ids=excluded_ids)
    completed_ids = _handoff_completed_operation_ids(cluster_id, normalized_marker, excluded_ids=excluded_ids)
    remaining_admin_ids = [
        operation_id
        for operation_id in closed_admin_ids
        if operation_id not in completed_ids and operation_id not in excluded_ids
    ]
    if tuple(remaining_admin_ids) == current_admin_ids and not reclassified:
        if normalized_marker != report.marker:
            report = report.model_copy(update={"marker": normalized_marker})
        return _block_awaiting_admin_after_verified_marker(report)
    closed_set = set(closed_admin_ids)
    user_operations = [entry for entry in report.user_operations if entry.get("id") not in closed_set]
    existing_admin = {entry["id"]: entry for entry in report.admin_operations if "id" in entry}
    existing_user = {entry["id"]: entry for entry in report.user_operations if "id" in entry}
    admin_operations: list[dict[str, Any]] = []
    for operation_id in remaining_admin_ids:
        if operation_id in existing_admin:
            admin_operations.append(existing_admin[operation_id])
        elif operation_id in existing_user:
            admin_operations.append({**existing_user[operation_id], "executor": "admin"})
        else:
            admin_operations.append({"id": operation_id, "executor": "admin"})
    missing = [
        rule
        for rule in report.missing
        if rule.get("operationId") not in completed_ids and rule.get("operationId") not in excluded_ids
    ]
    awaiting = _awaiting_admin_entries(report)
    if report.blocked_operations:
        status = "blocked"
    elif admin_operations or awaiting:
        status = "admin_required"
    else:
        status = "ready"
    updated = report.model_copy(
        update={
            "status": status,
            "sufficient": not admin_operations and not report.blocked_operations and not awaiting,
            "user_operations": user_operations,
            "admin_operations": admin_operations,
            "missing": missing,
            "marker": normalized_marker,
        }
    )
    return _block_awaiting_admin_after_verified_marker(updated)


def _remaining_admin_operations(
    marker: dict[str, Any],
    admin_ids: list[str],
    *,
    excluded_ids: Iterable[str] = (),
) -> list[str]:
    completed = set(marker.get("operations") or [])
    excluded = {str(item) for item in excluded_ids if str(item)}
    return [
        operation_id for operation_id in admin_ids if operation_id not in completed and operation_id not in excluded
    ]


def _plan_advisory_remediation(
    operations: Sequence[Any],
    admin_ids: Sequence[str],
    advisory_entries: Sequence[Mapping[str, Any]],
    statuses: Mapping[str, str],
    completed_ids: Iterable[str],
    blocked_ids: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Return the scriptable administrator and advisory operation ids.

    Advisory maintenance is optional. A dependency that is already satisfied
    goes to ``completed_operation_ids``; a promotable pending dependency joins
    the administrator seed set; an advisory operation whose dependency is
    non-promotable, blocked, missing or part of a non-actionable advisory item
    is dropped instead of failing script rendering with a 400.
    """
    base_admin_ids = [str(operation_id) for operation_id in admin_ids if str(operation_id)]
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in advisory_entries:
        operation_id = str(entry.get("id") or "")
        if operation_id:
            entries[operation_id] = entry
    actionable = {
        operation_id
        for operation_id, entry in entries.items()
        if entry.get("adminActionable") is not False
        and str(entry.get("advisoryReason") or "") != "version-unverified-no-admin-action"
        and statuses.get(operation_id) not in _DONE_OPERATION_STATUSES
    }
    if not actionable:
        return base_admin_ids, []
    operation_list = list(operations)
    by_id = {operation.id: operation for operation in operation_list}
    all_advisory_ids = set(entries)
    completed = {str(operation_id) for operation_id in completed_ids if str(operation_id)}
    completed |= {operation_id for operation_id, status in statuses.items() if status in _DONE_OPERATION_STATUSES}
    blocked = {str(operation_id) for operation_id in blocked_ids if str(operation_id)}
    blocked |= {operation_id for operation_id, status in statuses.items() if status == "blocked"}
    scriptable = set(actionable)
    while scriptable:
        seeds = [*base_admin_ids, *[operation.id for operation in operation_list if operation.id in scriptable]]
        closed = promote_admin_dependencies(
            operation_list,
            seeds,
            completed_ids=completed,
            blocked_ids=blocked | (all_advisory_ids - scriptable),
        )
        scripted_admin = [operation_id for operation_id in closed if operation_id not in scriptable]
        allowed = set(scripted_admin) | scriptable | completed
        dropped: set[str] = set()
        for operation_id in scriptable:
            operation = by_id.get(operation_id)
            if operation is None:
                dropped.add(operation_id)
                continue
            for dependency in operation.depends_on:
                dependency_id = str(dependency)
                if dependency_id in allowed:
                    continue
                if dependency_id in all_advisory_ids or dependency_id in blocked:
                    dropped.add(operation_id)
                    break
                dependency_operation = by_id.get(dependency_id)
                if dependency_operation is None or not _is_promotable_to_admin(dependency_operation):
                    dropped.add(operation_id)
                    break
                # A promotable dependency that was not promoted cannot be ordered.
                dropped.add(operation_id)
                break
        if not dropped:
            base_admin_set = set(base_admin_ids)
            promoted = [operation_id for operation_id in scripted_admin if operation_id not in base_admin_set]
            allowed_admin_ids = base_admin_set | set(promoted)
            final_admin_ids = [operation_id for operation_id in closed if operation_id in allowed_admin_ids]
            # Keep any seed IDs that were absent from the catalog in their original order.
            for operation_id in base_admin_ids:
                if operation_id not in final_admin_ids:
                    final_admin_ids.append(operation_id)
            advisory_order = [operation.id for operation in operation_list if operation.id in scriptable]
            return final_admin_ids, advisory_order
        scriptable -= dropped
    return base_admin_ids, []


def _marker_read_role_name(cluster_id: str, plan: Any) -> str:
    """The Role that grants the edit identity read on this plan's marker."""
    del plan
    # Always the per-cluster marker reader: the namespace-level Lens operator
    # Role only grants the stable verification record, never a per-plan marker.
    return marker_reader_role_name(cluster_id)


def _unconfirmed_marker_message(
    marker: dict[str, Any] | None,
    *,
    kubeconfig_namespace: str | None = None,
    role_name: str = LENS_NAMESPACE_OPERATOR_ROLE_NAME,
) -> str:
    marker_ns = str((marker or {}).get("namespace") or "").strip()
    marker_name = str((marker or {}).get("name") or "the completion marker").strip()
    if marker_ns:
        return (
            f"The completion marker ConfigMap '{marker_name}' in namespace '{marker_ns}' is not readable with the edit "
            "kubeconfig yet. The generated Orchestration administrator script creates the marker and grants your edit "
            f"identity get on ConfigMaps/{marker_name} in '{marker_ns}' (Role {role_name}). Run the latest "
            "script for this plan, then click Re-check. If the plan changed, regenerate the script first: the marker "
            "name and its grant change with the plan hash."
        )
    return (
        "The completion marker could not be read with the edit kubeconfig. Run the latest Orchestration administrator "
        "script for this plan, then click Re-check."
    )


async def _resolve_marker_prometheus_endpoint(
    cluster: registry.Cluster,
    plan: ProvisioningPlan,
    settings: Mapping[str, Any],
    marker_monitoring: Mapping[str, Any],
) -> Any | None:
    """Resolve a marker-reported ClusterIP Prometheus through the existing port-forward path."""
    from llm_d_lens.monitoring.prometheus import resolve_prometheus_endpoint  # noqa: PLC0415

    service_ref = marker_monitoring.get("prometheusService")
    namespace = ""
    if isinstance(service_ref, Mapping):
        namespace = str(service_ref.get("namespace") or "")
    namespace = namespace or str(settings.get("monitoring_namespace") or plan.monitoring.namespace or "")
    if not namespace:
        return None
    try:
        return await resolve_prometheus_endpoint(
            cluster.id,
            namespace=namespace,
            allow_port_forward=True,
            use_cache=False,
            skip_direct_url=True,
        )
    except Exception:  # noqa: BLE001 - verify reports an actionable warning instead of failing
        logger.debug("Could not resolve the marker Prometheus endpoint for %s", cluster.id, exc_info=True)
        return None


def _admin_handoff_warnings(
    status: str,
    *,
    marker: dict[str, Any] | None = None,
    kubeconfig_namespace: str | None = None,
    role_name: str = LENS_NAMESPACE_OPERATOR_ROLE_NAME,
) -> list[str]:
    if status == "stale":
        return ["The plan changed; regenerate the Orchestration administrator script and re-check."]
    if status == "unconfirmed":
        return [
            _unconfirmed_marker_message(
                marker,
                kubeconfig_namespace=kubeconfig_namespace,
                role_name=role_name,
            )
        ]
    if status == "partial":
        return ["The completion marker is partial; the remaining Orchestration administrator operations must run."]
    if status == "failed":
        return [
            "The Orchestration administrator script stopped before completing; "
            "review the failed operation and rerun it."
        ]
    if status == "in-progress":
        return ["The Orchestration administrator script is still running; click Re-check after it finishes."]
    if status == "missing":
        return ["The Orchestration administrator completion marker was not found."]
    if status == "unknown":
        return ["The completion marker state is unknown."]
    return []


def _raise_admin_handoff_error(
    marker: dict[str, Any],
    *,
    plan_hash: str,
    admin_ids: list[str],
    kubeconfig_namespace: str | None = None,
    role_name: str = LENS_NAMESPACE_OPERATOR_ROLE_NAME,
) -> None:
    status = str(marker.get("status") or "unknown")
    remaining = _remaining_admin_operations(marker, admin_ids)
    extra = {
        "planHash": plan_hash,
        "adminOperations": admin_ids,
        "remainingOperations": remaining,
        "marker": marker,
    }
    if status == "stale":
        raise ClusterOverviewError(
            "The Orchestration administrator completion marker belongs to a different plan",
            status_code=409,
            code="admin_handoff_stale",
            title="Orchestration administrator handoff is stale",
            extra=extra,
        )
    if status in {"unconfirmed", "unknown"}:
        detail = (
            _unconfirmed_marker_message(
                marker,
                kubeconfig_namespace=kubeconfig_namespace,
                role_name=role_name,
            )
            if status == "unconfirmed"
            else "The completion marker could not be read with the edit kubeconfig"
        )
        raise ClusterOverviewError(
            detail,
            status_code=409,
            code="admin_handoff_unconfirmed",
            title="Orchestration administrator handoff is unconfirmed",
            extra=extra,
        )
    raise ClusterOverviewError(
        "The Orchestration administrator operations are not complete",
        status_code=409,
        code="admin_handoff_incomplete",
        title="Orchestration administrator handoff is incomplete",
        extra=extra,
    )


def _resolve_handoff_prometheus_url(
    cluster: registry.Cluster,
    plan: ProvisioningPlan,
    marker: Mapping[str, Any],
) -> str | None:
    preview = _preview_handoff_monitoring(cluster, plan, marker)
    if preview is not None and preview.get("prometheusUrl"):
        return str(preview["prometheusUrl"])

    explicit_prom_url = (plan.monitoring.prometheus_url or "").strip()
    if explicit_prom_url:
        return explicit_prom_url

    effective_host = (plan.monitoring.host or "").strip() or registry.extract_url_host(
        plan.gateway.public_url or cluster.gateway_public_url
    )
    if not effective_host:
        try:
            effective_host = registry.kubeconfig_server_host(registry.read_kubeconfig(cluster.id))
        except Exception:  # noqa: BLE001 - read-only fallback for synthetic/unmaterialized clusters
            effective_host = None
    node_port_url = registry.format_host_port_url(effective_host, plan.monitoring.prometheus_node_port)
    if node_port_url:
        return node_port_url

    cluster_prom_url = (cluster.prometheus_url or "").strip()
    if cluster_prom_url:
        return cluster_prom_url

    try:
        settings = registry.get_cluster_monitoring_settings(cluster.id) or {}
    except Exception:  # noqa: BLE001 - read-only fallback for synthetic/unmaterialized clusters
        settings = {}
    settings_prom_url = str(settings.get("prometheus_url") or "").strip()
    return settings_prom_url or None


async def _reconcile_marker_live_prometheus(
    cluster: registry.Cluster,
    plan: ProvisioningPlan,
    marker: Mapping[str, Any],
    admin_ids: Sequence[str],
) -> dict[str, Any]:
    prom_url = _resolve_handoff_prometheus_url(cluster, plan, marker)
    return await apply_live_prometheus_satisfaction(
        marker,
        admin_operation_ids=admin_ids,
        prometheus_url=prom_url,
        timeout=3.0,
    )


async def _admin_handoff_state(
    cluster: registry.Cluster,
    state: Any,
) -> tuple[list[Any], OperationReport, list[str], dict[str, Any], list[str], list[str], dict[str, str]]:
    all_operations, filtered_operations, report, states, record_states = await _plan_evaluation(
        cluster, state, force=True
    )
    report = _with_pool_admin_required(report, await _pool_admin_pending(cluster.id))
    excluded_ids = _excluded_admin_operation_ids(report)
    # Split with the evaluation's own admin/blocked sets so a marker-proven or
    # detection-satisfied operation is not mistaken for a reclassified failure.
    admin_ids, reclassified, _completed_ids = _effective_admin_operation_ids(
        cluster.id,
        filtered_operations,
        current_admin_ids=tuple(entry["id"] for entry in report.admin_operations),
        blocked_ids=tuple(entry["id"] for entry in report.blocked_operations),
        excluded_ids=excluded_ids,
    )
    marker = await _reconcile_marker_live_prometheus(
        cluster,
        state.plan,
        report.marker,
        admin_ids,
    )
    real_admin_ids, _pool_admin = _split_pool_admin(admin_ids)
    marker = _sanitize_versioned_marker(
        marker,
        state.plan,
        states=states,
        operations=filtered_operations,
        admin_ids=real_admin_ids,
    )
    marker = _normalize_handoff_marker(marker, real_admin_ids, excluded_ids=excluded_ids)
    ledger = _execution().operations(cluster.id) or {}
    statuses = _operation_satisfaction(
        all_operations,
        states=states,
        ledger=ledger,
        marker=marker,
        report=report,
        trust_marker=True,
        record_states=record_states,
        plan=state.plan,
    )
    report = _prune_satisfied_report(report, statuses)
    real_admin_ids = [
        operation_id for operation_id in real_admin_ids if statuses.get(operation_id) != "satisfied-record"
    ]
    admin_ids = [operation_id for operation_id in admin_ids if statuses.get(operation_id) != "satisfied-record"]
    excluded_ids = _excluded_admin_operation_ids(report)
    remaining = _remaining_admin_operations(marker, real_admin_ids, excluded_ids=excluded_ids)
    return all_operations, report, admin_ids, marker, remaining, reclassified, statuses


async def _read_handoff_marker(cluster: registry.Cluster, state: Any) -> dict[str, Any]:
    """Read the administrator completion marker for completeness checks (best effort)."""
    from llm_d_lens.cluster import evaluator  # noqa: PLC0415
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    try:
        marker = await evaluator._read_marker(  # noqa: SLF001 - same package's marker reader
            runner=scoped_runner(cluster.id),
            cluster_id=cluster.id,
            handoff_namespace=state.plan.handoff.namespace,
            plan_hash=state.plan_hash,
            kubeconfig_path=None,
        )
    except Exception:  # noqa: BLE001 - detection may still satisfy every operation
        logger.debug("Could not read the handoff marker for %s", cluster.id, exc_info=True)
        return {}
    return _sanitize_versioned_marker(marker, state.plan)


async def _pool_admin_pending(cluster_id: str) -> bool:
    """Whether the deployment namespace pool still needs an administrator."""
    try:
        from llm_d_lens.deploy import namespace_pool  # noqa: PLC0415

        status = await namespace_pool.pool_status(cluster_id, include_script=False)
    except Exception:  # noqa: BLE001 - pool state must not break permission reporting
        logger.debug("Could not read the deployment pool for %s", cluster_id, exc_info=True)
        return False
    return bool(status.get("adminRequired"))


def _split_pool_admin(admin_ids: Sequence[str]) -> tuple[list[str], bool]:
    """Separate real admin operations from the synthetic pool-admin requirement."""
    return [operation_id for operation_id in admin_ids if operation_id != POOL_ADMIN_OPERATION_ID], (
        POOL_ADMIN_OPERATION_ID in admin_ids
    )


def _with_pool_admin_required(report: OperationReport, pool_pending: bool) -> OperationReport:
    if not pool_pending:
        return report
    if any(entry.get("id") == POOL_ADMIN_OPERATION_ID for entry in report.admin_operations):
        return report
    return report.model_copy(
        update={
            "admin_operations": [
                *report.admin_operations,
                {
                    "id": POOL_ADMIN_OPERATION_ID,
                    "executor": "admin",
                    "title": "Deployment namespace pool",
                    "missing": [],
                },
            ],
            "status": "blocked" if report.status == "blocked" else "admin_required",
            "sufficient": False,
        }
    )


def _with_rbac_admin_required(
    report: OperationReport,
    operation_ids: Iterable[str],
) -> OperationReport:
    """Add the missing synthetic RBAC-only admin steps."""
    existing = {str(entry.get("id") or "") for entry in report.admin_operations}
    additions = [
        {
            "id": operation_id,
            "executor": "admin",
            "title": _SYNTHETIC_RBAC_TITLES.get(operation_id, "Grant Lens namespace permissions"),
            "missing": [],
        }
        for operation_id in operation_ids
        if operation_id not in existing
    ]
    if not additions:
        return report
    return report.model_copy(
        update={
            "admin_operations": [*report.admin_operations, *additions],
            "status": "admin_required" if report.status != "blocked" else "blocked",
            "sufficient": False,
        }
    )


def _with_lens_rbac_admin_required(report: OperationReport) -> OperationReport:
    """Add the synthetic Lens-namespace RBAC-only admin step when nothing else carries it."""
    return _with_rbac_admin_required(report, (LENS_NAMESPACE_RBAC_OPERATION_ID,))


def _split_synthetic_rbac_admin(admin_ids: Sequence[str]) -> tuple[list[str], set[str]]:
    """Separate synthetic RBAC-only admin operations from real ones."""
    synthetic = {operation_id for operation_id in admin_ids if operation_id in _SYNTHETIC_RBAC_OPERATION_IDS}
    return [operation_id for operation_id in admin_ids if operation_id not in _SYNTHETIC_RBAC_OPERATION_IDS], synthetic


def _preview_handoff_monitoring(
    cluster: registry.Cluster,
    plan: ProvisioningPlan,
    marker: Mapping[str, Any],
) -> dict[str, Any] | None:
    marker_mon = marker.get("monitoring")
    if not isinstance(marker_mon, Mapping):
        return None
    auto_discovered = set(getattr(plan.monitoring, "auto_discovered", ()) or ())
    explicit_host = plan.monitoring.host if "host" not in auto_discovered else None
    gw_host = registry.extract_url_host(plan.gateway.public_url or cluster.gateway_public_url)
    marker_host = registry.extract_url_host(marker_mon.get("monitoringHost"))
    effective_host = explicit_host or gw_host or marker_host
    if effective_host is None:
        try:
            effective_host = registry.kubeconfig_server_host(registry.read_kubeconfig(cluster.id))
        except Exception:  # noqa: BLE001 - read-only preview fallback
            effective_host = None

    explicit_prom_port = plan.monitoring.prometheus_node_port if "prometheusNodePort" not in auto_discovered else None
    explicit_graf_port = plan.monitoring.grafana_node_port if "grafanaNodePort" not in auto_discovered else None
    valid_prom_port = registry._monitoring_node_port(marker_mon.get("prometheusNodePort"))
    valid_graf_port = registry._monitoring_node_port(marker_mon.get("grafanaNodePort"))
    if valid_prom_port is not None and valid_graf_port is not None and valid_prom_port == valid_graf_port:
        valid_prom_port = None
        valid_graf_port = None

    gateway_port = getattr(getattr(plan, "gateway", None), "port", None)
    if plan.monitoring.mode == "managed" and gateway_port is not None:
        if valid_prom_port == gateway_port:
            valid_prom_port = None
        if valid_graf_port == gateway_port:
            valid_graf_port = None

    if explicit_prom_port is not None and valid_graf_port == explicit_prom_port:
        valid_graf_port = None
    if explicit_graf_port is not None and valid_prom_port == explicit_graf_port:
        valid_prom_port = None

    prom_port = explicit_prom_port if explicit_prom_port is not None else valid_prom_port
    graf_port = (
        explicit_graf_port
        if explicit_graf_port is not None
        else (valid_graf_port if valid_graf_port != prom_port else None)
    )

    explicit_prom_url = plan.monitoring.prometheus_url if "prometheusUrl" not in auto_discovered else None
    prom_url = explicit_prom_url or registry.format_host_port_url(effective_host, prom_port)
    explicit_graf_url = plan.monitoring.grafana_url if "grafanaUrl" not in auto_discovered else None
    graf_url = explicit_graf_url or registry.format_host_port_url(effective_host, graf_port)
    return {
        "prometheusUrl": prom_url,
        "grafanaUrl": graf_url,
        "prometheusNodePort": prom_port,
        "grafanaNodePort": graf_port,
        "host": effective_host,
        "checked": False,
        "healthy": None,
    }


@router.get(
    "/clusters/{cluster_id}/admin-handoff/status",
    response_model=AdminHandoffStatusResponse,
    operation_id="get_cluster_admin_handoff_status",
    summary="Read a cluster's Orchestration administrator handoff marker status.",
    description=(
        "Return the current plan's Orchestration administrator operations, completion marker, and remaining "
        "Orchestration administrator operations. This is read-only: it does not write the execution ledger or an "
        "audit entry."
    ),
)
async def read_admin_handoff_status(cluster_id: str, request: Request) -> AdminHandoffStatusResponse:
    """Read the marker and split; never write the ledger or audit."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    if state.requires_resave:
        raise _plan_resave_required()
    (
        _operations,
        report,
        admin_ids,
        marker,
        remaining,
        _reclassified,
        _statuses,
    ) = await _admin_handoff_state(cluster, state)
    marker_role = _marker_read_role_name(cluster.id, state.plan)
    marker = {**marker, "readerRole": marker_role}
    status = "ready" if not admin_ids else str(marker.get("status") or "unknown")
    if remaining and status == "complete":
        status = "partial"
    kubeconfig_namespace = registry.cluster_kubeconfig_namespace(cluster.id) if status == "unconfirmed" else None
    monitoring_preview = _preview_handoff_monitoring(cluster, state.plan, marker)
    return AdminHandoffStatusResponse(
        plan_hash=report.plan_hash,
        status=status,
        admin_operations=admin_ids,
        remaining_operations=remaining,
        marker=marker,
        warnings=_admin_handoff_warnings(
            status,
            marker=marker,
            kubeconfig_namespace=kubeconfig_namespace,
            role_name=marker_role,
        ),
        **({"monitoring": monitoring_preview} if monitoring_preview is not None else {}),
    )


@router.post(
    "/clusters/{cluster_id}/admin-handoff/verify",
    response_model=AdminHandoffStatusResponse,
)
async def verify_admin_handoff(cluster_id: str, request: Request) -> AdminHandoffStatusResponse:
    """Verify the marker, acquire the run token, and record admin_done.

    Verification only acquires the token after the marker is fully verified.
    It records the admin operations atomically. A later user operation reuses
    the returned token; verify must never acquire again after marking
    ``admin_done`` because acquisition clears the ledger.
    """
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    if state.requires_resave:
        raise _plan_resave_required()

    (
        operations,
        report,
        admin_ids,
        marker,
        _remaining,
        reclassified,
        _statuses,
    ) = await _admin_handoff_state(cluster, state)
    marker_role = _marker_read_role_name(cluster.id, state.plan)
    excluded_ids = _excluded_admin_operation_ids(report)
    real_admin_ids, pool_admin = _split_pool_admin(admin_ids)
    real_admin_ids, synthetic_admin_ids = _split_synthetic_rbac_admin(real_admin_ids)
    marker_operations = {
        operation_id for operation_id in (marker.get("operations") or []) if operation_id not in excluded_ids
    }
    marker_synthetic_ids = (
        sorted(
            operation_id
            for operation_id in set(synthetic_admin_ids) | _SYNTHETIC_RBAC_OPERATION_IDS
            if operation_id in marker_operations
        )
        if marker.get("verified")
        else []
    )
    if (
        not real_admin_ids
        and not pool_admin
        and not marker_synthetic_ids
        and not (marker.get("verified") and marker_operations)
    ):
        raise ClusterOverviewError(
            "This plan has no Orchestration administrator operations",
            status_code=409,
            code="admin_operations_not_required",
            title="No Orchestration administrator operations are required",
            extra={"planHash": report.plan_hash, "status": report.status},
        )
    if not marker.get("verified"):
        _raise_admin_handoff_error(
            marker,
            plan_hash=report.plan_hash,
            admin_ids=admin_ids,
            kubeconfig_namespace=(
                registry.cluster_kubeconfig_namespace(cluster.id)
                if str(marker.get("status") or "unknown") == "unconfirmed"
                else None
            ),
            role_name=marker_role,
        )
    if any(operation_id not in marker_operations for operation_id in real_admin_ids):
        _raise_admin_handoff_error(
            {**marker, "status": "partial", "verified": False},
            plan_hash=report.plan_hash,
            admin_ids=real_admin_ids,
            role_name=marker_role,
        )

    ids_to_mark = list(
        dict.fromkeys(
            [
                *real_admin_ids,
                *marker_synthetic_ids,
                *(
                    op.id
                    for op in operations
                    if op.id in marker_operations and op.id not in excluded_ids and _is_promotable_to_admin(op)
                ),
            ]
        )
    )

    # Verify the deployment namespace pool before acquiring/marking the run,
    # writing the audit log, or persisting monitoring endpoints so a 409 never
    # leaves dirty persisted state.
    pool_verified: bool | None = None
    try:
        from llm_d_lens.deploy import namespace_pool  # noqa: PLC0415
        from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

        pool_state = await namespace_pool.verify_pool(cluster.id, runner=scoped_runner(cluster.id))
        pool_verified = bool(pool_state.get("verified"))
    except Exception as error:  # noqa: BLE001 - pool refresh must not invalidate a verified handoff
        logger.warning("Could not refresh the deployment pool during admin verification for %s: %s", cluster.id, error)
    if pool_admin and pool_verified is not True:
        raise ClusterOverviewError(
            "The deployment namespace pool is not ready yet",
            status_code=409,
            code="admin_handoff_incomplete",
            title="Orchestration administrator handoff is incomplete",
            extra={
                "planHash": report.plan_hash,
                "adminOperations": [POOL_ADMIN_OPERATION_ID],
            },
        )

    all_ids_to_mark = [*ids_to_mark, *([POOL_ADMIN_OPERATION_ID] if pool_admin else [])]
    execution = _execution()
    current = execution.state(cluster.id) or {}
    token = current.get("token")
    ledger = execution.operations(cluster.id) or {}
    already_marked = all(ledger.get(operation_id) == "admin_done" for operation_id in all_ids_to_mark)
    acquired = False
    if token:
        if execution.refresh(cluster.id, token):
            # Reuse the live run; marking missing admin_done below preserves
            # completed user operations from a runtime 403 re-split.
            pass
        else:
            token = None
    if reclassified and not token:
        raise ClusterOverviewError(
            "The execution token is missing for the re-split handoff",
            status_code=409,
            code="execution_token_invalid",
            title="Execution token invalid",
        )
    if not token:
        try:
            token = execution.acquire(cluster.id)
            acquired = True
        except execution.ExecutionInProgress as error:
            raise ClusterOverviewError(
                str(error),
                status_code=409,
                code="execution_in_progress",
                title="Execution in progress",
            ) from error
    if all_ids_to_mark and (acquired or not already_marked):
        try:
            marked = execution.mark_operations(
                cluster.id,
                token,
                dict.fromkeys(all_ids_to_mark, "admin_done"),
            )
        except Exception:
            if acquired:
                execution.release(cluster.id, token)
            raise
        if not marked:
            if acquired:
                execution.release(cluster.id, token)
            raise ClusterOverviewError(
                "The execution state changed while verifying the Orchestration administrator handoff",
                status_code=409,
                code="execution_in_progress",
                title="Execution in progress",
            )
    clear_capability_cache()
    _invalidate_fresh_component_cache(cluster.id)

    from llm_d_lens.auth.service import default_service  # noqa: PLC0415 - keeps the router import light

    try:
        default_service().audit(
            "cluster_admin_handoff_verified",
            actor_user_id=principal.user_id if principal is not None and principal.user_id != "system" else None,
            actor_username=principal.username if principal is not None else "",
            cluster_id=cluster.id,
            target_type="cluster",
            target_id=cluster.id,
            detail={
                "adminOperations": all_ids_to_mark,
                "marker": marker,
                "planHash": report.plan_hash,
            },
            source="api",
        )
    except Exception:  # noqa: BLE001 - audit is best-effort; the verified run stays valid
        logger.exception("event=admin_handoff_audit_failed cluster_id=%s", cluster.id)

    warnings: list[str] = []
    monitoring_payload: dict[str, Any] | None = None
    marker_mon = marker.get("monitoring") if isinstance(marker.get("monitoring"), Mapping) else None
    if "monitoring.stack" in admin_ids or marker_mon is not None:
        registry.persist_discovered_monitoring_endpoints(
            cluster,
            state.plan,
            prometheus_node_port=(marker_mon or {}).get("prometheusNodePort"),
            grafana_node_port=(marker_mon or {}).get("grafanaNodePort"),
            host=(marker_mon or {}).get("monitoringHost"),
        )
        from llm_d_lens.monitoring.prometheus import reconcile_monitoring_nodeport_host  # noqa: PLC0415

        settings = (
            await reconcile_monitoring_nodeport_host(cluster.id, state.plan)
            or registry.get_cluster_monitoring_settings(cluster.id)
            or {}
        )
        prom_url = settings.get("prometheus_url")
        prometheus_service = (marker_mon or {}).get("prometheusService")
        grafana_service = (marker_mon or {}).get("grafanaService")
        if prometheus_service or grafana_service:
            registry.persist_monitoring_service_references(
                cluster.id,
                prometheus=prometheus_service,
                grafana=grafana_service,
            )
        if prom_url:
            from llm_d_lens.monitoring.prometheus import check_prometheus_health  # noqa: PLC0415

            healthy = await check_prometheus_health(prom_url, timeout=3.0)
            monitoring_payload = {
                "prometheusUrl": prom_url,
                "grafanaUrl": settings.get("grafana_url"),
                "prometheusNodePort": settings.get("prometheus_node_port"),
                "grafanaNodePort": settings.get("grafana_node_port"),
                "host": settings.get("monitoring_host"),
                **({"prometheusService": prometheus_service} if prometheus_service else {}),
                **({"grafanaService": grafana_service} if grafana_service else {}),
                "checked": True,
                "healthy": healthy,
            }
            if not healthy:
                warnings.append(
                    f"Prometheus at {prom_url} is not reachable yet; "
                    "verify NodePort/firewall connectivity and click Re-check before Complete."
                )
        else:
            endpoint = await _resolve_marker_prometheus_endpoint(
                cluster,
                state.plan,
                settings,
                marker_mon or {},
            )
            if endpoint is not None:
                from llm_d_lens.monitoring.prometheus import check_prometheus_health  # noqa: PLC0415

                healthy = await check_prometheus_health(endpoint, timeout=3.0)
                monitoring_payload = {
                    "prometheusUrl": None if endpoint.source == "port_forward" else endpoint.base_url,
                    "grafanaUrl": settings.get("grafana_url"),
                    "prometheusNodePort": settings.get("prometheus_node_port"),
                    "grafanaNodePort": settings.get("grafana_node_port"),
                    "host": settings.get("monitoring_host"),
                    **({"prometheusService": prometheus_service} if prometheus_service else {}),
                    **({"grafanaService": grafana_service} if grafana_service else {}),
                    "prometheusSource": endpoint.source,
                    "checked": True,
                    "healthy": healthy,
                }
                if not healthy:
                    target = (
                        f"ClusterIP Service {prometheus_service.get('namespace')}/{prometheus_service.get('service')}"
                        if isinstance(prometheus_service, Mapping)
                        else "the discovered Prometheus Service"
                    )
                    warnings.append(
                        f"Prometheus {target} is not reachable through Lens yet; "
                        "verify Pod access and click Re-check before Complete."
                    )
            elif "monitoring.stack" in admin_ids:
                monitoring_payload = {
                    "prometheusUrl": None,
                    "grafanaUrl": settings.get("grafana_url"),
                    "prometheusNodePort": settings.get("prometheus_node_port"),
                    "grafanaNodePort": settings.get("grafana_node_port"),
                    "host": settings.get("monitoring_host"),
                    **({"prometheusService": prometheus_service} if prometheus_service else {}),
                    **({"grafanaService": grafana_service} if grafana_service else {}),
                    "checked": False,
                    "healthy": False,
                }
                namespace = str(state.plan.monitoring.namespace or "")
                warnings.append(
                    "No usable Prometheus endpoint was reported in the completion marker. "
                    f"Lens could not discover a Prometheus Service in '{namespace}' and no NodePort "
                    "was reported; grant Lens access to that namespace or configure monitoring endpoints."
                )

    return AdminHandoffStatusResponse(
        plan_hash=report.plan_hash,
        status=str(marker.get("status") or "complete"),
        admin_operations=all_ids_to_mark,
        remaining_operations=[],
        marker={**marker, "readerRole": marker_role},
        warnings=warnings,
        token=token,
        **({"monitoring": monitoring_payload} if monitoring_payload is not None else {}),
    )


@router.post(
    "/clusters/{cluster_id}/permission-check",
    response_model=OperationReport,
)
async def check_cluster_permissions(cluster_id: str, request: Request) -> OperationReport:
    """Evaluate the stored plan's operations against the kubeconfig."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    if state.requires_resave:
        raise _plan_resave_required()

    all_operations, operations, report, states, record_states = await _plan_evaluation(cluster, state, force=True)

    report = _report_with_reclassified_operations(cluster.id, list(operations), report)
    reconciled_marker = await _reconcile_marker_live_prometheus(
        cluster,
        state.plan,
        report.marker,
        [entry["id"] for entry in report.admin_operations],
    )
    if reconciled_marker != report.marker:
        # Live Prometheus can satisfy a monitoring admin operation. Reclassify
        # after reconciliation so the report does not contradict the marker.
        report = _report_with_reclassified_operations(
            cluster.id,
            list(operations),
            report.model_copy(update={"marker": reconciled_marker}),
        )
    sanitized_marker = _sanitize_versioned_marker(
        report.marker,
        state.plan,
        states=states,
        operations=operations,
        admin_ids=[str(entry.get("id") or "") for entry in report.admin_operations if entry.get("id")],
    )
    if sanitized_marker != report.marker:
        report = report.model_copy(update={"marker": sanitized_marker})
    ledger = _execution().operations(cluster.id) or {}
    statuses = _operation_satisfaction(
        all_operations,
        states=states,
        ledger=ledger,
        marker=report.marker,
        report=report,
        record_states=record_states,
        plan=state.plan,
    )
    report = _prune_satisfied_report(report, statuses)
    report = _with_pool_admin_required(report, await _pool_admin_pending(cluster.id))
    report = report.model_copy(
        update={
            "marker": {
                **report.marker,
                "readerRole": _marker_read_role_name(cluster.id, state.plan),
            }
        }
    )
    return report.model_copy(
        update={
            "plan": _plan_payload(state.plan),
            "remediation": {
                "path": f"/api/cluster/clusters/{cluster.id}/permission-remediation",
            },
        }
    )


async def _inspect_kubectl_json(runner: Any, argv: Sequence[str], *, input_text: str | None = None) -> Any:
    """Best-effort ``kubectl ... -o json``; ``None`` when unreadable."""
    try:
        result = await runner.run(list(argv), input=input_text, timeout=30)
    except Exception:  # noqa: BLE001 - inspection degrades to "unknown"
        return None
    if not isinstance(result, CommandResult) or result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout or "{}")
    except (TypeError, ValueError):
        return None


def _inspect_provider_for_class(class_name: str | None, controller_name: str | None) -> str | None:
    from llm_d_lens.model_service.gateway_providers import PROVIDER_SPECS  # noqa: PLC0415

    if controller_name:
        for provider, spec in PROVIDER_SPECS.items():
            if spec.controller_name == controller_name:
                return provider
    if class_name:
        for provider, spec in PROVIDER_SPECS.items():
            if spec.gateway_class == class_name or provider == class_name:
                return provider
    return None


def _inspect_condition_healthy(item: Mapping[str, Any]) -> bool:
    conditions = ((item.get("status") or {}).get("conditions") or []) if isinstance(item, Mapping) else []
    seen = {
        str((condition or {}).get("type") or ""): str((condition or {}).get("status") or "")
        for condition in conditions
        if isinstance(condition, Mapping)
    }
    if "Programmed" in seen:
        return seen.get("Programmed") == "True"
    return bool(((item.get("status") or {}).get("addresses")) or seen.get("Accepted") == "True")


async def _inspect_gateway(runner: Any, namespace: str) -> dict[str, Any] | None:
    payload = await _inspect_kubectl_json(
        runner, ["kubectl", "get", "gateways.gateway.networking.k8s.io", "-n", namespace, "-o", "json"]
    )
    items = payload.get("items") if isinstance(payload, Mapping) else None
    if not isinstance(items, list) or not items:
        return None

    async def describe(item: Mapping[str, Any]) -> dict[str, Any]:
        metadata = item.get("metadata") or {}
        spec = item.get("spec") or {}
        class_name = str(spec.get("gatewayClassName") or "") or None
        controller_name = None
        if class_name:
            gateway_class = await _inspect_kubectl_json(
                runner, ["kubectl", "get", "gatewayclass", class_name, "-o", "json"]
            )
            if isinstance(gateway_class, Mapping):
                controller_name = str((gateway_class.get("spec") or {}).get("controllerName") or "") or None
        return {
            "name": str(metadata.get("name") or ""),
            "namespace": str(metadata.get("namespace") or namespace),
            "uid": str(metadata.get("uid") or ""),
            "gatewayClassName": class_name,
            "provider": _inspect_provider_for_class(class_name, controller_name),
            "healthy": _inspect_condition_healthy(item),
            "hostname": str((spec.get("addresses") or [{}])[0].get("value") or "") if spec.get("addresses") else None,
        }

    candidates = [await describe(item) for item in items if isinstance(item, Mapping)]
    if not candidates:
        return None
    chosen = sorted(
        candidates,
        key=lambda candidate: (
            not (candidate.get("healthy") and candidate.get("provider")),
            not any(token in candidate["name"] for token in ("lens", "inference-gateway")),
        ),
    )[0]
    return {**chosen, "candidates": candidates}


async def _inspect_object_presence(runner: Any, argv: Sequence[str]) -> bool | None:
    """Tri-state existence of one namespaced object.

    ``True`` when the object is readable, ``False`` only when the API server
    confirms NotFound, and ``None`` when the kubeconfig cannot read it (403 or
    another error). Folding 403 into "absent" would silently disable a
    component that may be installed.
    """
    from llm_d_lens.infrastructure.kubernetes import command_result_is_object_not_found  # noqa: PLC0415

    try:
        result = await runner.run(list(argv), timeout=30)
    except Exception:  # noqa: BLE001 - inspection degrades to "unverifiable"
        return None
    if not isinstance(result, CommandResult):
        return None
    if result.returncode == 0:
        try:
            payload = json.loads(result.stdout or "{}")
        except (TypeError, ValueError):
            return None
        return isinstance(payload, Mapping)
    if command_result_is_object_not_found(result):
        return False
    return None


async def _inspect_authz_present(runner: Any, namespace: str) -> bool | None:
    """Whether the namespace already carries Lens's Gateway ext_authz Service.

    A reused namespace whose Gateway was configured with ``lens-authz`` must
    keep the same authz setting; one without it must not silently inherit the
    cluster default and add administrator work. Unreadable is tri-state.
    """
    from llm_d_lens.model_service.gateway_providers import AUTHZ_SERVICE_NAME  # noqa: PLC0415

    return await _inspect_object_presence(
        runner,
        ["kubectl", "get", "service", AUTHZ_SERVICE_NAME, "-n", namespace, "-o", "json"],
    )


async def _inspect_image_prepull(runner: Any, namespace: str) -> bool | None:
    """Whether the namespace already runs Lens's image pre-pull DaemonSet."""
    from llm_d_lens.cluster.images import IMAGES_NAME  # noqa: PLC0415

    return await _inspect_object_presence(
        runner,
        ["kubectl", "get", "daemonset", IMAGES_NAME, "-n", namespace, "-o", "json"],
    )


def _inspect_presence_from_record(
    components: Mapping[str, Mapping[str, Any]],
    key: str,
    *,
    admin_record: bool,
) -> bool | None:
    """Fallback presence from the administrator verification record only.

    A legacy handoff marker is writable by the edit identity, so it is never
    allowed to claim a component exists. The record's ``absent`` state is
    positive evidence the component is not installed.
    """
    if not admin_record:
        return None
    entry = components.get(key)
    if not isinstance(entry, Mapping):
        return None
    state = str(entry.get("state") or "")
    if state in {"running", "skipped-existing", "installed"}:
        return True
    if state == "absent":
        return False
    return None


def _capacity_bytes(value: Any) -> int:
    """Rough capacity rank for candidate ordering (``50Gi`` -> bytes)."""
    text = str(value or "").strip()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGTPE]i?)", text)
    if match is None:
        return 0
    number = float(match.group(1))
    suffix = match.group(2)
    power = {"K": 1, "M": 2, "G": 3, "T": 4, "P": 5, "E": 6}[suffix[0]]
    base = 1024 if suffix.endswith("i") else 1000
    return int(number * (base**power))


async def _inspect_storage(
    runner: Any,
    namespace: str,
    *,
    admin_sources: Mapping[str, Mapping[str, Any]] | None = None,
    cluster_id: str | None = None,
) -> list[dict[str, Any]]:
    payload = await _inspect_kubectl_json(
        runner,
        ["kubectl", "get", "persistentvolumeclaims", "-n", namespace, "-o", "json"],
    )
    items = payload.get("items") if isinstance(payload, Mapping) else None
    if not isinstance(items, list):
        return []
    candidates: list[dict[str, Any]] = []
    from llm_d_lens.storage.service import default_store  # noqa: PLC0415

    try:
        # Keep records from other clusters too: a new record reusing a kept
        # Lens namespace may adopt the previous cluster's retained volume.
        retained_records = list(default_store().list())
    except Exception:  # noqa: BLE001 - the Lens record is an optional naming source
        retained_records = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        metadata = item.get("metadata") or {}
        spec = item.get("spec") or {}
        pvc_name = str(metadata.get("name") or "")
        if not pvc_name:
            continue
        pv_name = str(spec.get("volumeName") or "") or None
        owner_id = str((metadata.get("labels") or {}).get("prism.ai/storage-volume-id") or "").strip() or None
        capacity = ((item.get("status") or {}).get("capacity") or {}).get("storage") or (
            (spec.get("resources") or {}).get("requests") or {}
        ).get("storage")
        access_modes = spec.get("accessModes") or []
        kind = None
        host_path = None
        nfs_server = None
        nfs_path = None
        pv_info = (
            await _inspect_kubectl_json(runner, ["kubectl", "get", "pv", pv_name, "-o", "json"]) if pv_name else None
        )
        if isinstance(pv_info, Mapping):
            pv_spec = pv_info.get("spec") or {}
            if "hostPath" in pv_spec:
                kind = "local-disk"
                host_path = str((pv_spec.get("hostPath") or {}).get("path") or "") or None
            elif "nfs" in pv_spec:
                kind = "nfs"
                nfs_server = str((pv_spec.get("nfs") or {}).get("server") or "") or None
                nfs_path = str((pv_spec.get("nfs") or {}).get("path") or "") or None
            capacity = capacity or ((pv_spec.get("capacity") or {}).get("storage"))
            access_modes = pv_spec.get("accessModes") or access_modes
        source = "live"
        if not kind and admin_sources:
            recorded = admin_sources.get(pvc_name)
            if isinstance(recorded, Mapping):
                recorded_owner = str(recorded.get("ownerId") or "").strip()
                if owner_id and recorded_owner == owner_id:
                    kind = str(recorded.get("kind") or "") or None
                    host_path = str(recorded.get("hostPath") or "") or None
                    nfs_server = str(recorded.get("nfsServer") or "") or None
                    nfs_path = str(recorded.get("nfsPath") or "") or None
                    if kind:
                        source = "admin-record"
        # A retained record may name the source only when its identity is
        # proven for this live PVC: the record is the labelled volume, it
        # belongs to this cluster with the same claim name, or its recorded
        # namespace is the inspected namespace.
        matched_index: int | None = None
        matched_rank = 3
        for index, stored in enumerate(retained_records):
            name_matches = bool(
                (pv_name and stored.pv_name == pv_name) or (pvc_name and stored.pvc_name == pvc_name)
            )
            if owner_id and stored.id == owner_id:
                rank = 0
            elif name_matches and cluster_id is not None and stored.cluster_id == cluster_id:
                rank = 1
            elif name_matches:
                stored_namespace = ""
                for stored_spec in (stored.dynamic_pvc, stored.local_disk, stored.nfs):
                    stored_namespace = str(getattr(stored_spec, "namespace", None) or "").strip()
                    if stored_namespace:
                        break
                if not stored_namespace or stored_namespace != namespace:
                    continue
                rank = 2
            else:
                continue
            if rank < matched_rank:
                matched_rank = rank
                matched_index = index
        matched_record = retained_records[matched_index] if matched_index is not None else None
        if not kind and matched_record is not None:
            # A retained Lens storage record may still hold the source.
            if matched_record.local_disk is not None and matched_record.local_disk.host_path:
                kind, host_path = "local-disk", matched_record.local_disk.host_path
            elif matched_record.nfs is not None:
                kind, nfs_server, nfs_path = "nfs", matched_record.nfs.server, matched_record.nfs.path
            if kind:
                source = "storage-record"
        if not kind:
            # The PV is cluster-scoped and often unreadable to an edit identity.
            # A PVC annotation is edit-writable, so it is the last resort and
            # only prefills the wizard; every write path verifies it against
            # the real home PV before modifying anything.
            from llm_d_lens.storage.service import storage_source_from_annotations  # noqa: PLC0415

            annotated = storage_source_from_annotations(metadata.get("annotations"))
            if annotated is not None:
                kind, host_path, nfs_server, nfs_path = annotated
                source = "pvc-annotation"
        storage_name = (matched_record.name if matched_record is not None else None) or pvc_name
        phase = str((item.get("status") or {}).get("phase") or "") or None
        access_mode = (access_modes or [None])[0]
        bound = phase == "Bound"
        model_cache_suitable = (
            not owner_id
            and bound
            and access_mode in {"ReadWriteMany", "ReadWriteOnce"}
            and kind in {None, "local-disk", "nfs"}
        )
        candidates.append(
            {
                "pvcName": pvc_name,
                "pvName": pv_name,
                "ownerId": owner_id,
                "storageName": storage_name,
                "lensOwned": bool(owner_id),
                # An unlabelled PVC is offered for explicit adoption; Lens never
                # relabels or rewrites it until the operator adopts it.
                "adoptable": not owner_id,
                "modelCacheSuitable": model_cache_suitable,
                "phase": phase,
                "bound": bound,
                "capacity": capacity,
                "accessMode": access_mode,
                "kind": kind,
                "hostPath": host_path,
                "nfsServer": nfs_server,
                "nfsPath": nfs_path,
                "createdAt": metadata.get("creationTimestamp"),
                "source": source if kind else "unknown",
                "sourceVerified": bool(kind and source != "pvc-annotation"),
            }
        )
    candidates.sort(key=lambda entry: str(entry.get("createdAt") or ""), reverse=True)
    return candidates


async def _inspect_live_components(runner: Any) -> dict[str, dict[str, Any]]:
    """Live signals for accelerators and LWS when no administrator record exists.

    API groups and node allocatable resources are readable by most edit
    identities even when the administrator record is absent, so they are
    returned as suggestions (never as proof of a Lens install).
    """
    found: dict[str, dict[str, Any]] = {}
    apis = await _inspect_kubectl_json(runner, ["kubectl", "get", "--raw", "/apis"])
    groups = {
        str((group or {}).get("name") or "")
        for group in ((apis or {}).get("groups") or [])
        if isinstance(group, Mapping)
    }
    if "leaderworkerset.x-k8s.io" in groups:
        found["lws"] = {"key": "lws", "state": "skipped-existing", "source": "api-discovery"}
    nodes_payload = await _inspect_kubectl_json(runner, ["kubectl", "get", "nodes", "-o", "json"])
    allocatable: set[str] = set()
    for node in ((nodes_payload or {}).get("items") or []) if isinstance(nodes_payload, Mapping) else []:
        if not isinstance(node, Mapping):
            continue
        for key in (node.get("status") or {}).get("allocatable") or {}:
            allocatable.add(str(key))
    if allocatable:
        from llm_d_lens.hardware.registry import all_profiles, ensure_loaded  # noqa: PLC0415

        ensure_loaded()
        for profile in all_profiles():
            if not any(
                key == prefix or key.startswith(f"{prefix}/")
                for key in allocatable
                for prefix in (profile.resource_prefixes or ())
            ):
                continue
            mode = "plugin" if "plugin" in (profile.access_modes or ()) else (profile.access_modes or ("plugin",))[0]
            found[f"accelerator:{profile.vendor}:{mode}"] = {
                "key": f"accelerator:{profile.vendor}:{mode}",
                "state": "skipped-existing",
                "source": "node-allocatable",
            }
    return found


async def _inspect_secret_names_from_rules(runner: Any, namespace: str) -> list[str]:
    """Resource names granted on ``secrets`` by the namespace SelfSubjectRulesReview."""
    review = {
        "apiVersion": "authorization.k8s.io/v1",
        "kind": "SelfSubjectRulesReview",
        "spec": {"namespace": namespace},
    }
    # Client-side validation lists cluster CRDs, which an edit identity usually
    # cannot read; the review object itself is still created and returned.
    payload = await _inspect_kubectl_json(
        runner,
        ["kubectl", "create", "--validate=false", "-f", "-", "-o", "json"],
        input_text=json.dumps(review),
    )
    rules = ((payload or {}).get("status") or {}).get("resourceRules") if isinstance(payload, Mapping) else None
    names: list[str] = []
    for rule in rules or []:
        if not isinstance(rule, Mapping):
            continue
        resources = rule.get("resources") or []
        verbs = rule.get("verbs") or []
        if "secrets" in resources and "get" in verbs:
            names.extend(str(name) for name in (rule.get("resourceNames") or []) if name)
    return sorted(set(names))


async def _inspect_monitoring_candidates(runner: Any) -> list[dict[str, Any]]:
    """Prometheus stacks discoverable across readable namespaces."""
    candidates: dict[str, dict[str, Any]] = {}
    crds = await _inspect_kubectl_json(
        runner, ["kubectl", "get", "prometheuses.monitoring.coreos.com", "--all-namespaces", "-o", "json"]
    )
    for item in ((crds or {}).get("items") or []) if isinstance(crds, Mapping) else []:
        metadata = (item or {}).get("metadata") or {}
        namespace = str(metadata.get("namespace") or "")
        if namespace:
            candidates[namespace] = {
                "namespace": namespace,
                "name": str(metadata.get("name") or ""),
                "source": "prometheus-crd",
            }
    if not candidates:
        workloads = await _inspect_kubectl_json(
            runner, ["kubectl", "get", "statefulsets,deployments", "--all-namespaces", "-o", "json"]
        )
        for item in ((workloads or {}).get("items") or []) if isinstance(workloads, Mapping) else []:
            metadata = (item or {}).get("metadata") or {}
            namespace = str(metadata.get("namespace") or "")
            name = str(metadata.get("name") or "")
            if namespace and "prometheus" in name.lower():
                candidates.setdefault(
                    namespace,
                    {"namespace": namespace, "name": name, "source": "prometheus-workload"},
                )
    return sorted(candidates.values(), key=lambda entry: entry["namespace"])


async def _inspect_hf_secret(
    runner: Any,
    namespace: str,
    cluster_id: str,
    *,
    recorded_name: str | None = None,
    recorded_names: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """A readable namespace Secret containing ``HF_TOKEN`` (names only, never values)."""
    candidates: list[str] = ["lens-hf-token", "hf-token", "huggingface-token"]
    if recorded_name:
        candidates.append(str(recorded_name))
    for name in recorded_names or ():
        if str(name or "").strip():
            candidates.append(str(name).strip())
    listing = await _inspect_kubectl_json(runner, ["kubectl", "get", "secrets", "-n", namespace, "-o", "json"])
    items = listing.get("items") if isinstance(listing, Mapping) else None
    for item in items or []:
        name = str(((item or {}).get("metadata") or {}).get("name") or "") if isinstance(item, Mapping) else ""
        if name:
            candidates.append(name)
    candidates.extend(await _inspect_secret_names_from_rules(runner, namespace))
    candidates.append(f"hf-token-{cluster_id}")
    seen: set[str] = set()
    readable: list[str] = []
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        secret = await _inspect_kubectl_json(runner, ["kubectl", "get", "secret", name, "-n", namespace, "-o", "json"])
        if not isinstance(secret, Mapping):
            continue
        data = secret.get("data") or {}
        if isinstance(data, Mapping) and "HF_TOKEN" in data:
            readable.append(name)
    if not readable:
        return None
    preferred = "lens-hf-token" if "lens-hf-token" in readable else readable[0]
    return {"name": preferred, "namespace": namespace, "candidates": readable}


def _inspect_synthetic_plan(
    *,
    cluster_id: str,
    namespace: str,
    gateway: dict[str, Any] | None,
    components: Mapping[str, Mapping[str, Any]],
    storage: dict[str, Any] | None,
    hf_secret: dict[str, Any] | None,
    handoff_namespace: str | None,
    authz_present: bool | None,
    authz_host: str | None,
    image_prepull: bool | None,
    gateway_namespace: str | None = None,
    lens_namespace_exists: bool = True,
) -> tuple[ProvisioningPlan, dict[str, Any]]:
    from llm_d_lens.cluster.plan import normalize_plan  # noqa: PLC0415

    effective_gateway_namespace = gateway_namespace or namespace
    provider_known = str((gateway or {}).get("provider") or "") or None
    provider = provider_known or "istio"
    gateway_name = str((gateway or {}).get("name") or "lens-inference-gateway")
    gateway_class_name = str((gateway or {}).get("gatewayClassName") or "") or None
    accelerators: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for key in components:
        if not key.startswith("accelerator:"):
            continue
        parts = key.split(":")
        if len(parts) != 3:
            continue
        _, vendor, mode = parts
        if not vendor or not mode or (vendor, mode) in seen:
            continue
        seen.add((vendor, mode))
        accelerators.append({"vendor": vendor, "mode": mode})
    monitoring_ns = str((components.get("monitoring") or {}).get("namespace") or "monitoring")
    grafana_ns = str((components.get("monitoring.grafana") or {}).get("namespace") or monitoring_ns)
    lws_enabled = "lws" in components or "lws.crds" in components
    storage_raw: dict[str, Any]
    storage_adopt: dict[str, Any] | None = None
    if storage is not None:
        # Only a size the claim/PV actually reported goes into the adopt block;
        # the suggestion must not assert a measurement that never happened.
        reported_capacity = storage.get("capacity")
        storage_adopt = {
            "pvcName": storage.get("pvcName"),
            "pvName": storage.get("pvName"),
            "ownerId": storage.get("ownerId"),
            "storageName": storage.get("storageName"),
            "capacity": reported_capacity,
            "accessMode": storage.get("accessMode") or "ReadWriteMany",
            "sourceOrigin": storage.get("source"),
            "sourceVerified": bool(storage.get("sourceVerified")),
        }
        if storage.get("kind") in {"local-disk", "nfs", "dynamic-pvc"}:
            storage_raw = {
                "kind": storage.get("kind"),
                "namespaceMode": "existing",
                # ``_normalize_storage`` requires ``storage.capacity`` for
                # every non-``none`` kind, so the probe plan carries the
                # applied size: the nominal when the claim reports none. The
                # adopted evidence stays on ``adoptExisting`` and the nominal
                # is never mirrored into it.
                "capacity": reported_capacity or "100Gi",
                "accessMode": storage.get("accessMode") or "ReadWriteMany",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": storage.get("hostPath"),
                "nfsServer": storage.get("nfsServer"),
                "nfsPath": storage.get("nfsPath"),
                "adoptExisting": storage_adopt,
            }
        else:
            # The administrator PVC is adoptable but its PV source is
            # unreadable: keep the suggestion for the wizard to ask the source,
            # and do not fabricate a provisionable storage kind.
            storage_raw = {"kind": "none"}
    else:
        storage_raw = {"kind": "none"}
    hf_raw = (
        {
            "tokenSource": f"existing-secret:{hf_secret['name']}",
            "secretName": hf_secret["name"],
            "secretNamespace": namespace,
            "secretNamespaceMode": "existing",
        }
        if hf_secret
        else {"tokenSource": "create-secret", "secretNamespace": namespace}
    )
    plan = normalize_plan(
        {
            "lensNamespace": namespace,
            **(
                {"lensNamespaceMode": "existing" if lens_namespace_exists else "create"}
                if effective_gateway_namespace != namespace
                else {}
            ),
            "gateway": {
                "provider": provider,
                "namespace": effective_gateway_namespace,
                "namespaceMode": "existing",
                "name": gateway_name,
                **({"gatewayClassName": gateway_class_name} if gateway_class_name else {}),
                # Only a namespace that already has the ext_authz Service keeps
                # an authz host; otherwise the reuse plan must not reintroduce
                # the administrator-only ext_authz install.
                **({"authzHost": authz_host} if authz_present is True and authz_host else {}),
            },
            "accelerators": accelerators,
            "storage": storage_raw,
            "hfTokenSecret": hf_raw,
            "modelCache": {"enabled": False},
            "stack": {
                "lwsEnabled": lws_enabled,
                "crdsEnabled": True,
                # Unverifiable (None) is not evidence of absence; the probe
                # plan only enables detection when presence is proven.
                "imagePrepullEnabled": image_prepull is True,
            },
            "runtime": {"inotifyEnabled": True},
            "handoff": {"namespace": handoff_namespace or namespace},
            "monitoring": {
                "enabled": True,
                "mode": "existing",
                "namespace": monitoring_ns,
                "grafanaNamespace": grafana_ns,
                # Keep exporter management enabled: the Prometheus-derived
                # accelerator inventory depends on the exporter metrics being
                # scraped, and a complete namespace's exporter is record-provable.
                "installAcceleratorExporters": True,
            },
        },
        cluster_id=cluster_id,
    )
    suggestions = {
        "gateway": {
            "provider": provider_known,
            "providerKnown": provider_known is not None,
            "name": gateway_name,
            "namespace": effective_gateway_namespace,
            **({"gatewayClassName": gateway_class_name} if gateway_class_name else {}),
            # Explicit for the wizard: absent authz means the reuse plan must
            # clear any cluster-default authz host; present authz keeps one so
            # live detection can skip the already-installed resources.
            # ``None`` means unverifiable; the wizard keeps the user's/default
            # choice instead of silently disabling (or enabling) the authz.
            "authzPresent": authz_present,
            **({"authzHost": authz_host} if authz_present is True and authz_host else {}),
        },
        "accelerators": accelerators,
        "installAcceleratorExporters": True,
        # Mirror the namespace: true/false are proven, ``None`` is unverifiable
        # and leaves the wizard's current pre-pull choice alone.
        "imagePrepullEnabled": image_prepull,
        "lwsEnabled": lws_enabled,
        "crdsEnabled": True,
    }
    if hf_secret:
        suggestions["hfTokenSecret"] = hf_raw
    if storage_adopt is not None:
        suggestions["storage"] = {"adoptExisting": {**storage_adopt, "kind": storage.get("kind") if storage else None}}
    return plan, suggestions


@router.post(
    "/clusters/{cluster_id}/inspect-lens-namespace",
    response_model=InspectLensNamespaceResponse,
    summary="Inspect a Lens namespace before reusing it.",
    description=(
        "Discover what an existing Lens namespace already contains (shared Gateway, retained storage, "
        "HF token Secret, monitoring, accelerators and administrator evidence) so the wizard can reuse "
        "it without reinstalling or changing administrator-owned objects. Read-only and plan-agnostic."
    ),
    operation_id="inspect_lens_namespace",
)
async def inspect_lens_namespace(
    cluster_id: str,
    payload: InspectLensNamespaceRequest,
    request: Request,
) -> InspectLensNamespaceResponse:
    """Read-only discovery for a namespace the operator wants to reuse."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    namespace = _validated_dns1123_namespace(payload.lens_namespace)
    if not namespace:
        raise ClusterOverviewError(
            "lensNamespace must be a valid DNS-1123 label",
            status_code=422,
            code="invalid_lens_namespace",
            title="Invalid Lens namespace",
        )
    requested_gateway_namespace = (payload.gateway_namespace or "").strip()
    if requested_gateway_namespace:
        try:
            gateway_namespace = validate_gateway_namespace(
                requested_gateway_namespace,
                mode="existing",
                lens_namespace=namespace,
            )
        except PlanValidationError as error:
            raise ClusterOverviewError(
                str(error),
                status_code=422,
                code="invalid_gateway_namespace",
                title="Invalid Gateway namespace",
            ) from error
    else:
        gateway_namespace = namespace
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    runner = scoped_runner(cluster.id)
    try:
        kubeconfig_namespace = registry.cluster_kubeconfig_namespace(cluster.id)
    except Exception:  # noqa: BLE001 - optional marker location
        kubeconfig_namespace = None
    warnings: list[str] = []
    namespace_payload = await _inspect_kubectl_json(runner, ["kubectl", "get", "namespace", namespace, "-o", "json"])
    exists = isinstance(namespace_payload, Mapping)
    if not exists:
        listing = await _inspect_kubectl_json(
            runner, ["kubectl", "get", "serviceaccount", "default", "-n", namespace, "-o", "json"]
        )
        exists = isinstance(listing, Mapping)
    if gateway_namespace == namespace:
        gateway_exists = exists
    else:
        gateway_namespace_payload = await _inspect_kubectl_json(
            runner, ["kubectl", "get", "namespace", gateway_namespace, "-o", "json"]
        )
        gateway_exists = isinstance(gateway_namespace_payload, Mapping)
        if not gateway_exists:
            gateway_listing = await _inspect_kubectl_json(
                runner, ["kubectl", "get", "serviceaccount", "default", "-n", gateway_namespace, "-o", "json"]
            )
            gateway_exists = isinstance(gateway_listing, Mapping)
    gateway = await _inspect_gateway(runner, gateway_namespace) if gateway_exists else None
    if gateway is not None and not gateway.get("provider"):
        warnings.append("The shared Gateway provider could not be determined; pick it manually.")
    gateway_candidates = list((gateway or {}).get("candidates") or [])
    if len(gateway_candidates) > 1:
        warnings.append(
            "Multiple Gateways exist in the namespace; confirm the one the wizard will use "
            "(the suggestion prefers a Lens/inference-gateway name)."
        )
    elif gateway_exists and gateway is None:
        warnings.append(
            "No readable Gateway was found in the namespace; if one exists, the kubeconfig cannot list it. "
            "Choose the Gateway name and provider manually."
        )
    authz_live = await _inspect_authz_present(runner, gateway_namespace) if gateway_exists else None
    image_prepull_live = await _inspect_image_prepull(runner, namespace) if exists else False
    authz_host = _default_lens_host()
    evidence, evidence_source = await component_detection.read_admin_evidence(
        runner,
        SimpleNamespace(lens_namespace=namespace),
        handoff_namespaces=(kubeconfig_namespace, namespace),
    )
    admin_record = evidence_source == component_detection.ADMIN_VERIFICATION_SOURCE
    record_cluster_id = str((evidence or {}).get("clusterId") or "").strip()
    admin_storage_sources = (
        component_detection.read_storage_sources(evidence or {})
        if admin_record and evidence and record_cluster_id == cluster.id
        else None
    )
    storage_candidates = (
        await _inspect_storage(runner, namespace, admin_sources=admin_storage_sources, cluster_id=cluster.id)
        if exists
        else []
    )
    monitoring_candidates = await _inspect_monitoring_candidates(runner) if exists else []
    owned_storage = [candidate for candidate in storage_candidates if candidate.get("ownerId")]
    if owned_storage:
        storage = next(
            (candidate for candidate in owned_storage if candidate.get("kind")),
            owned_storage[0],
        )
    else:
        # With no Lens-owned volume, default to the best administrator-provided
        # model-cache candidate: bound RWX first, then largest capacity.
        adoptable = [candidate for candidate in storage_candidates if candidate.get("modelCacheSuitable")]
        adoptable.sort(
            key=lambda candidate: (
                candidate.get("accessMode") != "ReadWriteMany",
                -_capacity_bytes(candidate.get("capacity")),
                str(candidate.get("createdAt") or ""),
            )
        )
        storage = adoptable[0] if adoptable else None
    if storage is not None and not storage.get("kind"):
        warnings.append(
            "The retained PersistentVolume source is not readable and no PVC annotation or administrator "
            "record supplies it; its source kind stays unknown."
        )
    # A new record reusing a kept Lens namespace may find the previous
    # cluster's recorded Secret name even when listing Secrets is forbidden.
    reused_hf_names: list[str] = []
    try:
        for other in registry.list_clusters(include_drafts=True):
            if other.id == cluster.id:
                continue
            if (other.lens_namespace or "") != namespace:
                continue
            if other.hf_token_secret_namespace and other.hf_token_secret_namespace != namespace:
                continue
            if other.hf_token_secret_name:
                reused_hf_names.append(other.hf_token_secret_name)
            reused_hf_names.append(f"hf-token-{other.id}")
    except Exception:  # noqa: BLE001 - prior-record hints are optional
        reused_hf_names = []
    hf_secret = (
        await _inspect_hf_secret(
            runner,
            namespace,
            cluster.id,
            recorded_name=cluster.hf_token_secret_name,
            recorded_names=reused_hf_names,
        )
        if exists
        else None
    )
    verified_at = str((evidence or {}).get("completedAt") or (evidence or {}).get("verifiedAt") or "") or None
    # Build the probe plan from the evidence-derived accelerators/monitoring so
    # live detection covers the components a legacy namespace may contain.
    evidence_components = component_detection.read_marker_components(evidence or {}) if evidence else {}
    if exists or gateway_exists:
        live_components = await _inspect_live_components(runner)
        # Administrator evidence wins; live signals only fill gaps.
        evidence_components = {**live_components, **evidence_components}
        if "monitoring" not in evidence_components and monitoring_candidates:
            # A Prometheus in any readable namespace is a candidate; the probe
            # below verifies its health before the wizard suggests reusing it.
            evidence_components["monitoring"] = {
                "key": "monitoring",
                "state": "skipped-existing",
                "namespace": monitoring_candidates[0]["namespace"],
            }
    # Live reads are authoritative. Only the administrator verification record
    # (never the edit-writable legacy marker) may fill an unreadable answer.
    authz_present = authz_live
    if gateway_exists and authz_present is None:
        authz_present = _inspect_presence_from_record(evidence_components, "gateway.authz", admin_record=admin_record)
    image_prepull = image_prepull_live
    if exists and image_prepull is None:
        image_prepull = _inspect_presence_from_record(evidence_components, "images.prepull", admin_record=admin_record)
    if gateway_exists and authz_present is None:
        warnings.append(
            "The kubeconfig cannot verify whether Gateway ext_authz is installed; "
            "the current Lens address choice is kept."
        )
    if exists and image_prepull is None:
        warnings.append(
            "The kubeconfig cannot verify whether the image pre-pull DaemonSet exists; "
            "the current pre-pull choice is kept."
        )
    plan, suggestions = _inspect_synthetic_plan(
        cluster_id=cluster.id,
        namespace=namespace,
        gateway=gateway,
        components=evidence_components,
        storage=storage,
        hf_secret=hf_secret,
        handoff_namespace=kubeconfig_namespace,
        authz_present=authz_present,
        authz_host=authz_host,
        image_prepull=image_prepull,
        gateway_namespace=gateway_namespace,
        lens_namespace_exists=exists,
    )
    results, _used = await component_detection.detect_components_with_admin_record_and_record(
        runner,
        plan,
        cluster_id=cluster.id,
        persist_record=False,
        persist_state=False,
        handoff_namespaces=(kubeconfig_namespace, namespace),
    )
    # Only suggest reusing an existing monitoring stack when live detection or
    # administrator evidence proved one. Without that proof the wizard keeps its
    # normal managed-stack default instead of pointing at an unverified
    # namespace that may not contain a Prometheus at all.
    monitoring_result = results.get("monitoring")
    if monitoring_result is not None and monitoring_result.is_skipped:
        suggestions["monitoring"] = {
            "mode": "existing",
            "namespace": plan.monitoring.namespace,
            "grafanaNamespace": plan.monitoring.grafana_namespace,
        }
    components: list[dict[str, Any]] = []
    for _key, result in results.items():
        entry = result.to_dict()
        metadata = result.metadata or {}
        if result.state == component_detection.COMPONENT_STATE_UNKNOWN:
            entry["source"] = "unknown"
        else:
            entry["source"] = str(metadata.get("source") or component_detection.LIVE_SOURCE)
        entry["verifiedAt"] = metadata.get("verifiedAt")
        components.append(entry)
    return InspectLensNamespaceResponse(
        lensNamespace=namespace,
        gatewayNamespace=gateway_namespace,
        exists=exists,
        gatewayExists=gateway_exists,
        gateway=gateway,
        gatewayCandidates=gateway_candidates,
        accelerators=suggestions.get("accelerators", []),
        monitoring=suggestions.get("monitoring"),
        monitoringCandidates=monitoring_candidates,
        hfSecret=hf_secret,
        storage=storage,
        storageCandidates=storage_candidates,
        components=components,
        suggestions=suggestions,
        evidenceSource=evidence_source,
        verifiedAt=verified_at,
        warnings=warnings,
    )


@router.get(
    "/clusters/{cluster_id}/component-detection",
    response_model=ComponentDetectionResponse,
    summary="Detect existing Lens components and the deployment namespace pool.",
    description=(
        "Search for each component the stored plan would install by its signature across namespaces. "
        "Returns skipped-existing components with their namespace and version, components Lens will install, "
        "version-mismatch or unhealthy errors, components an administrator must detect, and the current "
        "deployment namespace pool state. Nothing is installed."
    ),
    operation_id="detect_cluster_components",
)
async def detect_cluster_components(cluster_id: str, request: Request) -> ComponentDetectionResponse:
    """Run read-only component detection and read the deployment namespace pool."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415
    from llm_d_lens.deploy import namespace_pool  # noqa: PLC0415
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    runner = scoped_runner(cluster.id)
    live_results = await component_detection.detect_components_with_admin_record(
        runner,
        state.plan,
        plan_hash=state.plan_hash,
        cluster_id=cluster.id,
        persist_record=True,
    )
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    stored = ClusterDao().get_component_detections(cluster.id)
    results = component_detection.merge_authoritative_results(
        live_results, stored, component_detection.component_specs(state.plan)
    )
    summary = component_detection.detection_summary(results)
    pool: dict[str, Any] | None
    try:
        pool = await namespace_pool.pool_status(cluster.id, runner=runner, include_script=False)
    except Exception:  # noqa: BLE001 - pool state must not hide component results
        pool = None
    if results:
        try:
            ClusterDao().mutate_component_detections(
                cluster.id,
                lambda current: component_detection.detection_payload(live_results, state.plan_hash, existing=current),
            )
        except Exception:  # noqa: BLE001 - detection caching is best effort
            logger.warning("Could not cache component detections for %s", cluster.id, exc_info=True)
    return ComponentDetectionResponse(
        planHash=state.plan_hash,
        components=summary["components"],
        skipped=summary["skipped"],
        install=summary["install"],
        errors=summary["errors"],
        adminRequired=summary["adminRequired"],
        pool=pool,
    )


@router.post("/clusters/{cluster_id}/keda-install-script")
async def cluster_keda_install_script(cluster_id: str, request: Request):
    import shlex

    from .operations import keda_chart_args

    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    namespace = state.plan.lens_namespace if state else _validated_dns1123_namespace(cluster.lens_namespace)
    if not namespace:
        raise _plan_missing()
    server = _kubeconfig_cluster(registry.read_kubeconfig(cluster.id))["server"]
    install = shlex.join(("helm", "install", *keda_chart_args(namespace)))
    script = f"""#!/usr/bin/env bash
set -euo pipefail
context=$(kubectl config current-context)
server=$(kubectl config view --minify -o jsonpath='{{.clusters[0].cluster.server}}')
[[ "$server" == {shlex.quote(server)} ]] || {{ echo 'Wrong Kubernetes context.' >&2; exit 1; }}
get_operators() {{ kubectl get deployment -A -l app.kubernetes.io/name=keda-operator -o jsonpath='{{range .items[*]}}{{.metadata.namespace}}/{{.metadata.name}}{{"\\n"}}{{end}}'; }}
crd=$(kubectl get crd scaledobjects.keda.sh --ignore-not-found -o name)
if [[ -z "$crd" ]]; then
    operators=$(get_operators)
    metrics=$(kubectl get apiservice v1beta1.external.metrics.k8s.io --ignore-not-found -o name)
    [[ -z "$operators$metrics" ]] || {{ echo 'An operator or external metrics provider already exists; inspect before installing KEDA.' >&2; exit 1; }}
    {install} --kube-context "$context"
fi
kubectl wait crd/scaledobjects.keda.sh --for=condition=Established --timeout=60s
kubectl wait apiservice/v1beta1.external.metrics.k8s.io --for=condition=Available --timeout=120s
operators=$(get_operators)
[[ -n "$operators" ]] || {{ echo 'KEDA CRD exists but the operator could not be verified; inspect the existing installation.' >&2; exit 1; }}
while IFS=/ read -r ns name; do kubectl rollout status deployment/"$name" -n "$ns" --timeout=120s; done <<< "$operators"
"""  # noqa: E501
    return {"script": script}


@router.post(
    "/clusters/{cluster_id}/permission-remediation",
    response_model=RemediationResponse,
)
async def generate_cluster_permission_remediation(
    cluster_id: str,
    request: Request,
    payload: PermissionRemediationRequest | None = None,
) -> RemediationResponse:
    """Render the current plan's Orchestration administrator operations; never execute them.

    The route is UI-only. It requires ``cluster:cluster:update`` and records an
    audit entry. A plan with no admin operations returns 409; a chart source
    that cannot be resolved returns 503 ``admin_script_source_unavailable``.
    With ``includeAdvisory`` false the script omits advisory operations, and an
    advisory-only plan then returns the existing 409
    ``admin_operations_not_required``.
    """
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    state = _guard().load_plan(cluster.id)
    if state is None:
        raise _plan_missing()
    if state.requires_resave:
        raise _plan_resave_required()

    started = last = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(stage: str) -> None:
        nonlocal last
        now = time.perf_counter()
        timings[stage] = round(timings.get(stage, 0) + now - last, 2)
        last = now

    _subject_task: asyncio.Task | None = None

    async def _subject() -> dict[str, Any]:
        # The kubeconfig identity cannot legitimately change mid-request, so the
        # five RBAC branches (storage, lens, gateway, monitoring, marker) share
        # one detection. A failed task re-raises on every await, which keeps each
        # branch's own fallback unchanged. Plan evaluation may detect the subject
        # once more for blocked user-owned Secret operations
        # (``_reclassify_admin_granted_secret_operations``); that independent
        # detection runs first and is not shared with these branches.
        nonlocal _subject_task
        if _subject_task is None:
            _subject_task = asyncio.ensure_future(detect_kubeconfig_subject(cluster.id))
        return await _subject_task

    all_operations, operations, report, states, record_states = await _plan_evaluation(cluster, state, force=True)
    lap("plan_evaluation")
    report = _with_pool_admin_required(report, await _pool_admin_pending(cluster.id))
    ledger = _execution().operations(cluster.id) or {}
    statuses = _operation_satisfaction(
        all_operations,
        states=states,
        ledger=ledger,
        marker=report.marker,
        report=report,
        record_states=record_states,
        plan=state.plan,
    )
    report = _prune_satisfied_report(report, statuses)
    blocked_ids = tuple(entry["id"] for entry in report.blocked_operations)
    excluded_ids = tuple(sorted(_excluded_admin_operation_ids(report)))
    effective_admin_ids, reclassified, completed_ids = _effective_admin_operation_ids(
        cluster.id,
        operations,
        current_admin_ids=tuple(entry["id"] for entry in report.admin_operations),
        blocked_ids=blocked_ids,
        satisfied_ids=(operation_id for operation_id, status in statuses.items() if status == "satisfied-record"),
        excluded_ids=excluded_ids,
    )
    pending_admin_ids = {operation_id for operation_id, status in statuses.items() if status == "pending-admin"}
    reclassified_set = set(reclassified)
    effective_admin_ids = [
        operation_id
        for operation_id in effective_admin_ids
        if operation_id in pending_admin_ids
        or operation_id in reclassified_set
        or operation_id not in statuses
        or statuses.get(operation_id) != "satisfied-record"
    ]
    admin_ids, _pool_admin = _split_pool_admin(effective_admin_ids)
    admin_ids, synthetic_rbac_ids = _split_synthetic_rbac_admin(admin_ids)
    completed_ids = {
        *completed_ids,
        *(operation_id for operation_id, status in statuses.items() if status in _DONE_OPERATION_STATUSES),
    }
    include_advisory = True if payload is None else payload.include_advisory
    advisory_ids: list[str] = []
    if include_advisory:
        admin_ids, advisory_ids = _plan_advisory_remediation(
            operations,
            admin_ids,
            report.advisory_operations,
            statuses,
            completed_ids,
            blocked_ids,
        )
    lap("plan")
    params = inspect.signature(render_admin_operations_script).parameters
    accepts_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    pool_script: str | None = None
    if "pool_script" in params or accepts_var_kw:
        try:
            from llm_d_lens.deploy import namespace_pool  # noqa: PLC0415
            from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

            runner = scoped_runner(cluster.id)
            await namespace_pool.refresh_pool(cluster.id, runner=runner)
            pool_status = await namespace_pool.pool_status(cluster.id, runner=runner, include_script=True)
            pool_script = (pool_status.get("adminScript") or {}).get("script")
        except Exception as error:  # noqa: BLE001 - pool state must not block the rest of the script
            logger.warning("Could not render the deployment pool script for %s: %s", cluster.id, error)
    lap("pool")
    warnings = []
    if report.blocked_operations:
        warnings.append(
            f"{len(report.blocked_operations)} user-owned operation(s) are blocked and are not in this script"
        )
    if str((report.marker or {}).get("status") or "") == "unconfirmed":
        warnings.append(
            _unconfirmed_marker_message(
                report.marker,
                kubeconfig_namespace=registry.cluster_kubeconfig_namespace(cluster.id),
                role_name=_marker_read_role_name(cluster.id, state.plan),
            )
        )
    remediation_kwargs: dict[str, Any] = {
        "cluster_id": cluster.id,
        "plan": state.plan,
        "operations": operations,
        "admin_operation_ids": admin_ids,
        "warnings": warnings,
    }
    if pool_script:
        remediation_kwargs["pool_script"] = pool_script
    if completed_ids and ("completed_operation_ids" in params or accepts_var_kw):
        remediation_kwargs["completed_operation_ids"] = completed_ids
    if advisory_ids and ("advisory_operation_ids" in params or accepts_var_kw):
        remediation_kwargs["advisory_operation_ids"] = advisory_ids
    if state.plan.storage.kind != "none":
        storage_ns = state.plan.storage.namespace or state.plan.lens_namespace
        if {"storage.pvc", "model-cache.token-secret", "model-cache.job"} & (set(admin_ids) | set(blocked_ids)):
            needs_storage_rbac = True
        else:
            try:
                needs_storage_rbac = not await check_storage_operator_permissions(
                    cluster.id,
                    storage_ns,
                    timeout_seconds=10.0,
                )
            except Exception:  # noqa: BLE001 - fallback when SSAR check is unavailable/mocked
                needs_storage_rbac = "storage.namespace" in admin_ids
        if needs_storage_rbac:
            try:
                subject = await _subject()
            except Exception:  # noqa: BLE001 - egress was already validated; degrade to unknown in synthetic mocks
                subject = {
                    "kind": "unknown",
                    "name": None,
                    "namespace": None,
                    "subject": None,
                    "source": "none",
                    "overrideRequired": True,
                }
            if "storage_rbac_namespace" in params or accepts_var_kw:
                remediation_kwargs["storage_rbac_namespace"] = storage_ns
            if "storage_rbac_subject" in params or accepts_var_kw:
                remediation_kwargs["storage_rbac_subject"] = subject
    lap("storage_rbac")
    lens_namespace = state.plan.lens_namespace
    marker_namespace = state.plan.handoff.namespace
    marker_name = f"lens-admin-handoff-{plan_hash16(state.plan)}"
    lens_operator_checks = _lens_namespace_operator_checks(
        operations,
        lens_namespace,
        admin_ids,
        plan=state.plan,
    )
    grant_work_required = bool(admin_ids or synthetic_rbac_ids or report.blocked_operations)
    lens_rbac_required = LENS_NAMESPACE_RBAC_OPERATION_ID in synthetic_rbac_ids
    if lens_operator_checks and lens_rbac_required and ("lens_rbac_namespace" in params or accepts_var_kw):
        try:
            lens_allowed = await check_namespace_operator_permissions(
                cluster.id,
                lens_namespace,
                lens_operator_checks,
                timeout_seconds=10.0,
            )
        except Exception:  # noqa: BLE001 - an unreadable SSAR must not omit needed grants
            lens_allowed = False
        if not lens_allowed:
            # Re-render even when permission-check did not list this synthetic
            # op: an existing lens-namespace-operator may come from another
            # cluster and carry that cluster's hf-token-<id>/marker resourceNames.
            synthetic_rbac_ids.add(LENS_NAMESPACE_RBAC_OPERATION_ID)
            try:
                lens_subject = await _subject()
            except Exception:  # noqa: BLE001 - keep the Role, warn about binding
                lens_subject = {
                    "kind": "unknown",
                    "name": None,
                    "namespace": None,
                    "subject": None,
                    "source": "none",
                    "overrideRequired": True,
                }
            remediation_kwargs["lens_rbac_namespace"] = lens_namespace
            if "lens_rbac_subject" in params or accepts_var_kw:
                remediation_kwargs["lens_rbac_subject"] = lens_subject
            if "lens_rbac_checks" in params or accepts_var_kw:
                remediation_kwargs["lens_rbac_checks"] = lens_operator_checks
            if "lens_rbac_role_name" in params or accepts_var_kw:
                remediation_kwargs["lens_rbac_role_name"] = lens_namespace_operator_role_name(cluster.id)
            if "lens_rbac_marker_name" in params or accepts_var_kw:
                from llm_d_lens.cluster.component_detection import ADMIN_VERIFICATION_CONFIGMAP  # noqa: PLC0415

                remediation_kwargs["lens_rbac_marker_name"] = ADMIN_VERIFICATION_CONFIGMAP
    lap("lens_rbac")
    gateway_namespace = str(getattr(state.plan.gateway, "namespace", "") or "") or lens_namespace
    if gateway_namespace != lens_namespace and ("gateway_rbac_namespace" in params or accepts_var_kw):
        gateway_operator_checks = _namespace_operator_checks(
            operations,
            gateway_namespace,
            admin_ids,
            plan=state.plan,
        )
        if gateway_operator_checks:
            try:
                gateway_allowed = await check_namespace_operator_permissions(
                    cluster.id,
                    gateway_namespace,
                    gateway_operator_checks,
                    timeout_seconds=10.0,
                )
            except Exception:  # noqa: BLE001 - an unreadable SSAR must not omit needed grants
                gateway_allowed = False
            if not gateway_allowed:
                synthetic_rbac_ids.add(GATEWAY_NAMESPACE_RBAC_OPERATION_ID)
                try:
                    gateway_subject = await _subject()
                except Exception:  # noqa: BLE001 - keep the Role, warn about binding
                    gateway_subject = {
                        "kind": "unknown",
                        "name": None,
                        "namespace": None,
                        "subject": None,
                        "source": "none",
                        "overrideRequired": True,
                    }
                remediation_kwargs["gateway_rbac_namespace"] = gateway_namespace
                if "gateway_rbac_subject" in params or accepts_var_kw:
                    remediation_kwargs["gateway_rbac_subject"] = gateway_subject
                if "gateway_rbac_checks" in params or accepts_var_kw:
                    remediation_kwargs["gateway_rbac_checks"] = gateway_operator_checks
                if "gateway_rbac_role_name" in params or accepts_var_kw:
                    remediation_kwargs["gateway_rbac_role_name"] = gateway_operator_role_name(cluster.id)
    lap("gateway_rbac")
    monitoring_operator_checks = _monitoring_operator_checks(operations, lens_namespace, admin_ids)
    if monitoring_operator_checks and grant_work_required and ("monitoring_rbac_grants" in params or accepts_var_kw):
        from llm_d_lens.cluster.remediation import monitoring_operator_role_name  # noqa: PLC0415

        monitoring_grants: list[dict[str, Any]] = []
        for rbac_namespace, rbac_checks in sorted(monitoring_operator_checks.items()):
            try:
                allowed = await check_namespace_operator_permissions(
                    cluster.id,
                    rbac_namespace,
                    rbac_checks,
                    timeout_seconds=10.0,
                )
            except Exception:  # noqa: BLE001 - an unreadable SSAR must not omit needed grants
                allowed = False
            if allowed:
                continue
            monitoring_grants.append(
                {
                    "namespace": rbac_namespace,
                    "checks": rbac_checks,
                    "role_name": monitoring_operator_role_name(cluster.id, lens_namespace=lens_namespace),
                }
            )
        if monitoring_grants:
            synthetic_rbac_ids.add(MONITORING_RBAC_OPERATION_ID)
            try:
                monitoring_subject = await _subject()
            except Exception:  # noqa: BLE001 - keep the Role, warn about binding
                monitoring_subject = {
                    "kind": "unknown",
                    "name": None,
                    "namespace": None,
                    "subject": None,
                    "source": "none",
                    "overrideRequired": True,
                }
            for grant in monitoring_grants:
                grant["subject"] = monitoring_subject
            remediation_kwargs["monitoring_rbac_grants"] = monitoring_grants
    lap("monitoring_rbac")
    if synthetic_rbac_ids and ("synthetic_done_operation_ids" in params or accepts_var_kw):
        remediation_kwargs["synthetic_done_operation_ids"] = tuple(sorted(synthetic_rbac_ids))
    if not admin_ids and not pool_script and not synthetic_rbac_ids and not advisory_ids:
        raise ClusterOverviewError(
            "This plan has no Orchestration administrator operations",
            status_code=409,
            code="admin_operations_not_required",
            title="No Orchestration administrator operations are required",
            extra={"status": report.status},
        )
    if marker_namespace:
        # The marker may live in a namespace the edit identity cannot read (for
        # example a kubeconfig namespace managed by another team). The script
        # must grant exactly the marker ConfigMap get or verify can never pass.
        from llm_d_lens.cluster.capabilities import CheckRule  # noqa: PLC0415

        marker_check = CheckRule(
            verb="get",
            api_group="",
            resource="configmaps",
            scope="namespace",
            namespace=marker_namespace,
            name=marker_name,
        )
        try:
            marker_allowed = await check_namespace_operator_permissions(
                cluster.id,
                marker_namespace,
                (marker_check,),
                timeout_seconds=10.0,
            )
        except Exception:  # noqa: BLE001 - an unreadable SSAR must not omit the grant
            marker_allowed = False
        if not marker_allowed:
            try:
                marker_subject = await _subject()
            except Exception:  # noqa: BLE001 - keep the Role, warn about binding
                marker_subject = {
                    "kind": "unknown",
                    "name": None,
                    "namespace": None,
                    "subject": None,
                    "source": "none",
                    "overrideRequired": True,
                }
            if "marker_rbac_namespace" in params or accepts_var_kw:
                remediation_kwargs["marker_rbac_namespace"] = marker_namespace
            if "marker_rbac_subject" in params or accepts_var_kw:
                remediation_kwargs["marker_rbac_subject"] = marker_subject
            if "marker_rbac_checks" in params or accepts_var_kw:
                remediation_kwargs["marker_rbac_checks"] = (marker_check,)
            if "marker_rbac_marker_name" in params or accepts_var_kw:
                remediation_kwargs["marker_rbac_marker_name"] = marker_name
            if "marker_rbac_role_name" in params or accepts_var_kw:
                remediation_kwargs["marker_rbac_role_name"] = marker_reader_role_name(cluster.id)
    lap("marker_rbac")
    try:
        generated = await asyncio.to_thread(
            render_admin_operations_script,
            **remediation_kwargs,
        )
    except AdminScriptSourceUnavailableError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=503,
            code="admin_script_source_unavailable",
            title="Orchestration administrator script source unavailable",
        ) from error
    except AdminScriptValidationError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_invalid",
            title="Operation catalog is invalid",
        ) from error
    lap("render")

    from llm_d_lens.auth.service import default_service  # noqa: PLC0415 - keeps the router import light

    # Record that an administrator script was issued. The script may create
    # resources before the administrator's verify call writes a marker, so a
    # draft whose script was downloaded must not be discarded as "never started".
    try:
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        ClusterDao().mutate_component_detections(
            cluster.id,
            lambda current: {
                **current,
                "adminScriptIssuedAt": datetime.now(UTC).isoformat(),
            },
        )
    except Exception:  # noqa: BLE001 - recording the script issuance is best effort
        logger.warning("Could not record administrator script issuance for %s", cluster.id, exc_info=True)

    default_service().audit(
        "cluster_permission_remediation_rendered",
        actor_user_id=principal.user_id if principal is not None and principal.user_id != "system" else None,
        actor_username=principal.username if principal is not None else "",
        cluster_id=cluster.id,
        target_type="cluster",
        target_id=cluster.id,
        detail={
            "adminOperations": [*admin_ids, *advisory_ids],
            "advisoryIncluded": include_advisory,
            "marker": generated.marker,
            "planHash": generated.plan_hash,
            "sourceDigests": dict(generated.source_digests),
        },
        source="api",
    )
    lap("finalize")
    timing_logger.info(
        "Administrator script cluster=%s plan=%s stage_seconds=%s total=%.2fs",
        cluster.id,
        state.plan_hash,
        timings,
        time.perf_counter() - started,
    )
    return RemediationResponse(
        filename=generated.filename,
        script=generated.script,
        instructions=generated.instructions,
        plan_hash=generated.plan_hash,
        admin_operations=list(generated.admin_operations),
        marker=generated.marker,
        warnings=list(generated.warnings),
        advisory_included=include_advisory,
    )


@router.post(
    "/clusters/{cluster_id}/execution/cancel",
    status_code=204,
)
async def cancel_cluster_execution(
    cluster_id: str,
    request: Request,
    payload: ExecutionCancelRequest | None = None,
) -> Response:
    """Cancel the active run and release its execution lock immediately.

    The flag is set first so an executor between steps observes the cancel, then
    the token/started/heartbeat/cancel columns are cleared so the next acquire
    can start a fresh run without waiting for the heartbeat to expire. A running
    executor stops at its next step because its token no longer matches.
    """
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    force = bool(payload.force) if payload is not None else False
    if (
        force
        and principal is not None
        and not (principal.is_global_admin() or principal.user_id == cluster.owner_user_id)
    ):
        from llm_d_lens.core.exceptions import ForbiddenError  # noqa: PLC0415

        raise ForbiddenError("force cancel requires the cluster owner or a global admin")
    current = _execution().state(cluster.id)
    if not _execution_is_active(current):
        raise ClusterOverviewError(
            "No execution run is active for this cluster",
            status_code=409,
            code="execution_not_running",
            title="No execution run to cancel",
        )
    owner_token = current["token"]
    requested_token = (payload.token if payload is not None else None) or owner_token
    if not _execution().cancel(cluster.id, requested_token, force=force):
        raise ClusterOverviewError(
            "No execution run is active for this cluster",
            status_code=409,
            code="execution_not_running",
            title="No execution run to cancel",
        )
    # Release the live owner's lock (``force`` may have ignored a stale caller
    # token). This clears the cancel flag with the rest of the run state; a
    # running executor then fails its next token refresh instead of the flag
    # being the only signal.
    _execution().release(cluster.id, owner_token)
    return Response(status_code=204)


def _egress_blocked(error: EgressBlockedError) -> ClusterOverviewError:
    return ClusterOverviewError(
        str(error),
        status_code=400,
        code="kubeconfig_egress_blocked",
        title="Kubeconfig egress blocked",
        extra={"reason": error.reason, "host": error.host, "address": error.address},
    )


def _kubeconfig_cluster(text: str) -> dict[str, Any]:
    payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ClusterOverviewError("Uploaded kubeconfig is not valid", status_code=422, code="invalid_kubeconfig")
    clusters = {
        item.get("name"): item.get("cluster") for item in payload.get("clusters") or [] if isinstance(item, dict)
    }
    context_name = payload.get("current-context")
    contexts = {
        item.get("name"): item.get("context") for item in payload.get("contexts") or [] if isinstance(item, dict)
    }
    context = contexts.get(context_name) or (next(iter(contexts.values()), None) if contexts else None)
    cluster = (
        clusters.get((context or {}).get("cluster"))
        if context and (context or {}).get("cluster")
        else next(iter(clusters.values()), None)
    )
    if not isinstance(cluster, dict) or not cluster.get("server"):
        raise ClusterOverviewError(
            "Kubeconfig does not define a cluster server",
            status_code=400,
            code="kubeconfig_egress_blocked",
            extra={"reason": "no_server"},
        )
    return cluster


def _ca_fingerprint(cluster: dict[str, Any], *, base_dir: Path | None = None) -> str | None:
    data = cluster.get("certificate-authority-data")
    if not data and cluster.get("certificate-authority") and base_dir is not None:
        path = Path(str(cluster["certificate-authority"]))
        if not path.is_absolute():
            path = base_dir / path
        try:
            data = path.read_text(encoding="utf-8")
        except OSError:
            data = None
    if not data:
        return None
    return hashlib.sha256(str(data).encode("utf-8")).hexdigest()


async def _probe_candidate_target(runner: Any) -> tuple[str | None, bool]:
    version = await runner.run(["kubectl", "version", "-o", "json"], timeout=15)
    if version.returncode != 0:
        message = version.stderr or version.stdout or ""
        code = "kubeconfig_unauthorized" if command_output_is_unauthorized(message) else "kubeconfig_unreachable"
        raise ClusterOverviewError(
            "Unable to reach the Kubernetes API with this kubeconfig",
            status_code=401 if code == "kubeconfig_unauthorized" else 502,
            code=code,
            title="Kubeconfig connectivity failed",
        )
    readiness = await runner.run(["kubectl", "get", "--raw=/readyz"], timeout=15)
    if readiness.returncode != 0:
        raise ClusterOverviewError(
            "The Kubernetes API is not ready for this kubeconfig",
            status_code=502,
            code="kubeconfig_unreachable",
            title="Kubeconfig connectivity failed",
        )
    uid = await runner.run(
        ["kubectl", "get", "namespace", "kube-system", "-o", "jsonpath={.metadata.uid}"],
        timeout=15,
    )
    return ((uid.stdout or "").strip() or None) if uid.returncode == 0 else None, True


async def _stored_cluster_uid(cluster_id: str) -> str | None:
    runner = ScopedCommandRunner({"KUBECONFIG": str(registry.kubeconfig_path(cluster_id))})
    result = await runner.run(
        ["kubectl", "get", "namespace", "kube-system", "-o", "jsonpath={.metadata.uid}"],
        timeout=15,
    )
    return ((result.stdout or "").strip() or None) if result.returncode == 0 else None


def _compare_kubeconfig_targets(
    *,
    candidate_text: str,
    candidate_server: str,
    candidate_uid: str | None,
    stored_text: str,
    stored_server: str,
    stored_uid: str | None,
    candidate_dir: Path,
    stored_dir: Path,
) -> tuple[str, bool]:
    if candidate_uid and stored_uid:
        if candidate_uid != stored_uid:
            raise ClusterOverviewError(
                "The kubeconfig targets a different Kubernetes cluster",
                status_code=409,
                code="kubeconfig_target_mismatch",
                title="Kubeconfig target mismatch",
            )
        return "uid", candidate_server != stored_server
    candidate_cluster = _kubeconfig_cluster(candidate_text)
    stored_cluster = _kubeconfig_cluster(stored_text)
    if candidate_server != stored_server or _ca_fingerprint(
        candidate_cluster, base_dir=candidate_dir
    ) != _ca_fingerprint(stored_cluster, base_dir=stored_dir):
        raise ClusterOverviewError(
            "The kubeconfig targets a different Kubernetes cluster",
            status_code=409,
            code="kubeconfig_target_mismatch",
            title="Kubeconfig target mismatch",
        )
    return "server_ca", False


def _remove_durable_session_kubeconfigs(previous_text: str) -> None:
    directory = getattr(sessions, "_SESSION_DIRECTORY", None)
    if directory is None:
        return
    for path in Path(directory).glob("*.yaml"):
        try:
            if path.read_text(encoding="utf-8") == previous_text:
                path.unlink()
        except OSError:
            continue


def _audit_kubeconfig_replacement(
    request: Request,
    cluster: registry.Cluster,
    *,
    endpoint_changed: bool,
    target_matched_by: str,
) -> None:
    from llm_d_lens.auth.service import default_service  # noqa: PLC0415

    principal = current_principal(request)
    default_service().audit(
        "cluster_kubeconfig_replaced",
        actor_user_id=principal.user_id if principal is not None and principal.user_id != "system" else None,
        actor_username=principal.username if principal is not None else "",
        cluster_id=cluster.id,
        target_type="cluster",
        target_id=cluster.id,
        detail={
            "timestamp": datetime.now(UTC).isoformat(),
            "endpointChanged": endpoint_changed,
            "targetMatchedBy": target_matched_by,
        },
        source="api",
    )


@router.put(
    "/clusters/{cluster_id}/kubeconfig",
    response_model=KubeconfigReplaceResponse,
)
async def replace_cluster_kubeconfig(
    cluster_id: str,
    request: Request,
    file: Annotated[UploadFile, File()],
    confirm: Annotated[bool, Form()] = False,
) -> KubeconfigReplaceResponse:
    """Rotate a cluster credential without changing the plan or permission split."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    raw = await file.read()
    try:
        kubeconfig_text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ClusterOverviewError(
            "Kubeconfig must be UTF-8 text", status_code=422, code="invalid_kubeconfig"
        ) from error
    if not kubeconfig_text.strip():
        raise ClusterOverviewError("A kubeconfig file is required", status_code=422, code="invalid_kubeconfig")
    try:
        yaml.safe_load(kubeconfig_text)
    except yaml.YAMLError as error:
        raise ClusterOverviewError(
            f"Uploaded kubeconfig is not valid YAML: {error}", status_code=422, code="invalid_kubeconfig"
        ) from None
    try:
        target = validate_kubeconfig_egress(kubeconfig_text)
    except EgressBlockedError as error:
        raise _egress_blocked(error) from None
    if not cluster.draft and not confirm:
        raise ClusterOverviewError(
            "Replacing the kubeconfig of an active cluster requires confirm=true",
            status_code=409,
            code="kubeconfig_confirmation_required",
            title="Kubeconfig replacement not confirmed",
        )
    stored_text = registry.read_kubeconfig(cluster.id) or ""
    stored_server = str(_kubeconfig_cluster(stored_text).get("server") or "")
    plan_state = _guard().load_plan(cluster.id)
    with tempfile.TemporaryDirectory(prefix="lens-kubeconfig-") as directory:
        candidate_dir = Path(directory)
        candidate_path = candidate_dir / "kubeconfig.yaml"
        candidate_path.write_text(kubeconfig_text, encoding="utf-8")
        candidate_path.chmod(0o600)
        runner = ScopedCommandRunner({"KUBECONFIG": str(candidate_path)})
        candidate_uid, _ = await _probe_candidate_target(runner)
        stored_uid = await _stored_cluster_uid(cluster.id)
        target_matched_by, endpoint_changed = _compare_kubeconfig_targets(
            candidate_text=kubeconfig_text,
            candidate_server=target.server,
            candidate_uid=candidate_uid,
            stored_text=stored_text,
            stored_server=stored_server,
            stored_uid=stored_uid,
            candidate_dir=candidate_dir,
            stored_dir=registry.kubeconfig_path(cluster.id).parent,
        )
        registry.update_cluster(cluster.id, kubeconfig=kubeconfig_text)
        registry.kubeconfig_path(cluster.id)
        sessions.close_session_for_server(cluster.id)
        _remove_durable_session_kubeconfigs(stored_text)
        clear_capability_cache()
        _invalidate_cluster_monitoring_caches(cluster.id)
    if not cluster.draft:
        _audit_kubeconfig_replacement(
            request, cluster, endpoint_changed=endpoint_changed, target_matched_by=target_matched_by
        )
    warning = "The kubeconfig points at a different API endpoint for the same cluster." if endpoint_changed else None
    return KubeconfigReplaceResponse(
        plan_hash=plan_state.plan_hash if plan_state is not None else None,
        target_matched_by=target_matched_by,
        endpoint_changed=endpoint_changed,
        warning=warning,
    )


def _operation_missing_rules(operation: Any) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for check in operation.requirement.checks:
        rule = {
            "operationId": operation.id,
            "verb": check.verb,
            "apiGroup": check.api_group,
            "resource": check.resource,
            "scope": check.scope,
        }
        if check.namespace:
            rule["namespace"] = check.namespace
        if check.name:
            rule["name"] = check.name
        rules.append(rule)
    return rules


def _validate_operation_secrets(
    operation: Any,
    secret_values: dict[str, str] | None,
    *,
    cluster: registry.Cluster,
    actor_user_id: str | None,
) -> dict[str, str]:
    values = dict(secret_values or {})
    if values:
        if not operation.user_owned_secrets or not operation.user_secret_fields:
            raise ClusterOverviewError(
                "secretValues are only accepted for user-owned secret operations",
                status_code=400,
                code="user_secret_not_allowed",
                title="Secret values not allowed",
                extra={"operationId": operation.id},
            )
        unexpected = sorted(set(values) - set(operation.user_secret_fields))
        if unexpected:
            raise ClusterOverviewError(
                "secretValues contains fields this operation does not accept",
                status_code=400,
                code="user_secret_not_allowed",
                title="Secret values not allowed",
                extra={"operationId": operation.id, "fields": unexpected},
            )
    if (
        operation.user_owned_secrets
        and "HF_TOKEN" in operation.user_secret_fields
        and operation.apply.secret_copy is None
    ):
        if "HF_TOKEN" in values:
            raw_token = values["HF_TOKEN"]
            if (
                not any(ch in raw_token for ch in ("\r", "\n", "\x00"))
                and len(raw_token) <= _MAX_SECRET_TOKEN_LEN
                and not raw_token.strip()
            ):
                raise ClusterOverviewError(
                    "secretValues is missing required fields",
                    status_code=400,
                    code="user_secret_required",
                    title="Secret values required",
                    extra={"operationId": operation.id, "fields": ["HF_TOKEN"]},
                )
            values["HF_TOKEN"] = _validate_secret_token_format(raw_token)
        elif cluster.draft:
            saved = registry.read_draft_hf_token(cluster, actor_user_id=actor_user_id)
            if saved is not None:
                values["HF_TOKEN"] = saved
    if not values:
        if operation.user_secret_fields and operation.apply.secret_copy is None:
            raise ClusterOverviewError(
                "This operation requires secret values",
                status_code=400,
                code="user_secret_required",
                title="Secret values required",
                extra={"fields": list(operation.user_secret_fields)},
            )
        return {}
    if operation.apply.secret_copy is None:
        missing = [field for field in operation.user_secret_fields if field not in values]
        if missing:
            raise ClusterOverviewError(
                "secretValues is missing required fields",
                status_code=400,
                code="user_secret_required",
                title="Secret values required",
                extra={"operationId": operation.id, "fields": missing},
            )
    return values


def _recover_completed_admin_token(
    cluster_id: str,
    execution: Any,
    admin_ids: Sequence[str],
) -> tuple[str, bool]:
    """Return ``(token, newly_acquired)`` when the admin handoff is already done.

    Reuses an idle live run so completed ledger entries survive. When the
    previous run is gone or stale, acquires a new token (which clears the
    ledger) and restores both the admin completions and this plan's prior
    ``user_done`` entries so later operations keep passing the handoff check.
    """
    current = execution.state(cluster_id) or {}
    ledger = execution.operations(cluster_id) or {}
    live_token = current.get("token")
    if live_token and execution.refresh(cluster_id, live_token):
        execution.mark_operations(cluster_id, live_token, dict.fromkeys(admin_ids, "admin_done"))
        return live_token, False
    restore_user_done = {op: status for op, status in ledger.items() if status == "user_done"}
    try:
        token = execution.acquire(cluster_id)
    except execution.ExecutionInProgress as error:
        raise ClusterOverviewError(
            str(error),
            status_code=409,
            code="execution_in_progress",
            title="Execution in progress",
        ) from error
    statuses = {**restore_user_done, **dict.fromkeys(admin_ids, "admin_done")}
    if not execution.mark_operations(cluster_id, token, statuses):
        execution.release(cluster_id, token)
        raise ClusterOverviewError(
            "Could not restore the verified Orchestration administrator run",
            status_code=409,
            code="execution_token_invalid",
            title="Execution token invalid",
        )
    return token, True


def _principal_owns_cluster(cluster: Any, principal: Any) -> bool:
    """Whether ``principal`` is the cluster owner whose run issued the token.

    Auth-disabled clusters have no recorded owner and run as the ``system``
    sentinel; only that sentinel (or an unauthenticated direct call) matches.
    This mirrors the progress endpoint's rule that run tokens are owner-only.
    """
    owner_user_id = getattr(cluster, "owner_user_id", None)
    principal_user_id = getattr(principal, "user_id", None)
    if owner_user_id is None:
        return principal is None or principal_user_id in (None, "system")
    return principal_user_id == owner_user_id


def _live_execution_token(cluster_id: str) -> str | None:
    """Return the live run token without extending its heartbeat.

    Read-only liveness check: repeated 409s or idempotent replays must not keep
    an otherwise stale/orphaned run alive.
    """
    current = _execution().state(cluster_id) or {}
    if not _execution_is_active(current):
        return None
    return current.get("token") or None


def _idempotent_done_operation_response(
    cluster: Any,
    principal: Any,
    operation_id: str,
    *,
    ledger: Mapping[str, str] | None = None,
    status: str | None = None,
) -> JSONResponse | None:
    """Replay an already-done operation without starting or extending a run.

    A re-click on a completed or detection-satisfied operation is a no-op; the
    client needs the ledger back even when the previous run token is gone (the
    progress read consumes it). The ``status`` is translated from the internal
    classification vocabulary to the ledger vocabulary (for example
    ``satisfied-detection`` becomes ``satisfied_detection``) so every replay
    matches the status a real execution would record. Returns ``None`` only
    when the operation is not done, so an unknown/not-planned id keeps its
    409/404.

    The run token is returned only to the cluster owner and only when the run
    is still live; the replay never refreshes the heartbeat.
    """
    current_ledger = dict(ledger) if ledger is not None else (_execution().operations(cluster.id) or {})
    ledger_status = current_ledger.get(operation_id)
    if ledger_status in _DONE_BY_LEDGER:
        replay_status = ledger_status
    elif status in _DONE_OPERATION_STATUSES:
        replay_status = _LEDGER_STATUS_BY_CLASSIFICATION.get(status, SATISFIED_DETECTION_STATUS)
    else:
        return None
    token = _live_execution_token(cluster.id) if _principal_owns_cluster(cluster, principal) else None
    return JSONResponse(
        status_code=200,
        content={
            "operationId": operation_id,
            "status": replay_status,
            "token": token,
            "result": {},
            "executionOperations": current_ledger,
        },
        headers={"X-Lens-Execution-Token": token} if token else None,
    )


def _execution_in_progress_response(
    cluster: Any,
    principal: Any,
    detail: str,
    *,
    extra: Mapping[str, object] | None = None,
) -> JSONResponse:
    """A 409 execution_in_progress that reveals the live token to its owner."""
    token = _live_execution_token(cluster.id) if _principal_owns_cluster(cluster, principal) else None
    return problem(
        409,
        "Execution in progress",
        detail,
        "execution_in_progress",
        extra=dict(extra or {}),
        headers={"X-Lens-Execution-Token": token} if token else None,
    )


@router.post(
    "/clusters/{cluster_id}/operations/{operation_id}/execute",
    response_model=OperationExecuteResponse,
)
async def execute_cluster_operation(
    cluster_id: str,
    operation_id: str,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    payload: OperationExecuteRequest | None = None,
    plan_hash: str | None = Header(default=None, alias="X-Lens-Plan-Hash"),
    execution_token: str | None = Header(default=None, alias="X-Lens-Execution-Token"),
) -> OperationExecuteResponse | Response:
    """Execute one user operation under the edit kubeconfig."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    principal_user_id = getattr(principal, "user_id", None)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    if not cluster.draft:
        raise ClusterOverviewError(
            "An active cluster cannot execute operations",
            status_code=409,
            code="cluster_not_draft",
            title="Cluster is not a draft",
        )
    if not plan_hash:
        raise ClusterOverviewError(
            "Execution requests for a stored plan must include the plan hash",
            status_code=409,
            code="plan_missing",
            title="Plan missing",
        )
    guard_module = _guard()
    try:
        state = guard_module.require_plan(cluster.id, plan_hash)
    except guard_module.GuardError as error:
        raise _guard_problem(error) from error
    if state.requires_resave:
        raise _plan_resave_required()
    try:
        operations = build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=_plan_storage_volume(state.plan, cluster.id),
        )
    except OperationDependencyError as error:
        raise ClusterOverviewError(str(error), status_code=400, code="operation_dependency_invalid") from error
    except ValueError as error:
        raise ClusterOverviewError(str(error), status_code=400, code="operation_invalid") from error
    operation = next((item for item in operations if item.id == operation_id), None)
    if operation is None and operation_id in _OPERATIONS_THAT_MAY_BECOME_UNNECESSARY:
        replay = _idempotent_done_operation_response(cluster, principal, operation_id)
        if replay is not None:
            return replay
        raise ClusterOverviewError(
            "No longer needed: the operation is already satisfied; refresh the operation list.",
            status_code=409,
            code="operation_not_required",
            title="Operation no longer required",
            extra={"operationId": operation_id, "planHash": state.plan_hash},
        )
    if operation is None:
        raise ClusterOverviewError(
            "Unknown operation",
            status_code=404,
            code="operation_not_found",
            title="Operation not found",
        )
    all_operations, evaluated_operations, report, states, record_states = await _plan_evaluation(
        cluster, state, force=True
    )
    reconciled_marker = await _reconcile_marker_live_prometheus(
        cluster,
        state.plan,
        report.marker,
        [entry["id"] for entry in report.admin_operations],
    )
    if reconciled_marker != report.marker:
        # Token recovery must see the same marker the permission report shows.
        report = _report_with_reclassified_operations(
            cluster.id,
            list(evaluated_operations),
            report.model_copy(update={"marker": reconciled_marker}),
        )
    execution = _execution()
    ledger = execution.operations(cluster.id) or {}
    statuses = _operation_satisfaction(
        all_operations,
        states=states,
        ledger=ledger,
        marker=report.marker,
        report=report,
        record_states=record_states,
        plan=state.plan,
    )
    # A completed or unnecessary operation is a no-op replay even when live
    # detection, the marker or the ledger already removed it from the report.
    # A genuinely unknown id still 404s above; a not-yet-done operation keeps
    # its normal permission gate.
    if statuses.get(operation_id) in _DONE_OPERATION_STATUSES:
        # The status is a done classification, so the helper always builds a
        # replay; there is no 409 fallback left for this branch.
        replay = _idempotent_done_operation_response(
            cluster,
            principal,
            operation_id,
            ledger=ledger,
            status=statuses.get(operation_id),
        )
        assert replay is not None
        return replay
    try:
        guard_module.require_operation(report, operation_id)
    except guard_module.GuardError as error:
        raise _guard_problem(error) from error
    pre_prune_admin_ids = tuple(entry["id"] for entry in report.admin_operations if entry.get("id"))
    report = _prune_satisfied_report(report, statuses)
    admin_ids, reclassified, _completed_ids = _effective_admin_operation_ids(
        cluster.id,
        list(evaluated_operations),
        current_admin_ids=(
            *pre_prune_admin_ids,
            *(entry["id"] for entry in report.admin_operations if entry.get("id")),
        ),
        blocked_ids=tuple(entry["id"] for entry in report.blocked_operations),
        satisfied_ids=(operation_id for operation_id, status in statuses.items() if status == "satisfied-record"),
        excluded_ids=_excluded_admin_operation_ids(report),
    )
    admin_ids = [admin_id for admin_id in admin_ids if statuses.get(admin_id) != "satisfied-record"]
    missing_admin: list[str] = []
    if admin_ids:
        missing_admin = [admin_id for admin_id in admin_ids if ledger.get(admin_id) != "admin_done"]
        if missing_admin:
            raise ClusterOverviewError(
                "The Orchestration administrator operations have not been verified",
                status_code=409,
                code="admin_handoff_incomplete",
                title="Orchestration administrator handoff is incomplete",
                extra={
                    "planHash": state.plan_hash,
                    "adminOperations": admin_ids,
                    "remainingOperations": missing_admin,
                },
            )
    if operation_id in admin_ids:
        raise _guard_problem(
            guard_module.GuardError(
                409,
                "admin_operation_required",
                f"Operation {operation_id!r} must be run by the Orchestration administrator",
                extra={"operation_id": operation_id},
            )
        )
    values = _validate_operation_secrets(
        operation,
        payload.secret_values if payload is not None else None,
        cluster=cluster,
        actor_user_id=owner_for_create(principal),
    )

    async def _run_operation(
        *,
        busy_held: bool = False,
        keep_progress: bool = False,
        http_response: Response | None = None,
        owner_user_id: str | None = None,
    ) -> OperationExecuteResponse | Response:
        nonlocal execution_token, admin_ids
        if not busy_held:
            try:
                _ensure_cluster_idle(cluster.id)
            except ClusterOverviewError as error:
                if error.code == "execution_in_progress":
                    return _execution_in_progress_response(cluster, principal, error.message)
                raise
            _busy_clusters.add(cluster.id)
        # A terminal record from a previous run must not suppress this run's updates.
        _completion_progress_update(
            cluster.id,
            status="running",
            phase="user-operations",
            detail=f"Running {getattr(operation, 'title', None) or operation.id}",
            operations=[_completion_operation_entry(operation, state="running")],
            error=None,
            clear_error=True,
            clear_result=True,
            owner_user_id=owner_user_id,
        )
        recovered_acquired = False
        progress_published = False

        async def _operation_progress(message: str) -> None:
            nonlocal progress_published
            progress_published = True
            _completion_progress_update(
                cluster.id,
                phase="user-operations",
                operations=[_completion_operation_entry(operation, state="running")],
                operation_id=operation.id,
                operation_state="running",
                operation_detail=message,
            )

        async def _operation_progress_items(items: list[dict[str, str]]) -> None:
            nonlocal progress_published
            progress_published = True
            # Merge into the existing row so its id/title/state/detail survive.
            _completion_progress_update(
                cluster.id,
                operation_id=operation.id,
                operation_items=items,
            )

        try:
            if admin_ids and not execution_token:
                if not (report.marker or {}).get("verified"):
                    raise ClusterOverviewError(
                        "The Orchestration administrator handoff must be verified before user operations",
                        status_code=409,
                        code="admin_handoff_incomplete",
                        title="Orchestration administrator handoff is incomplete",
                        extra={"planHash": state.plan_hash, "adminOperations": admin_ids},
                    )
                # Every admin operation is already recorded admin_done and the marker is
                # verified. The browser may have lost the run token (for example after a
                # reload) even though the permission report is now `ready`. Recover the
                # live run or acquire a new one and restore the admin_done ledger,
                # without requiring the user to verify again.
                try:
                    execution_token, recovered_acquired = _recover_completed_admin_token(
                        cluster.id, execution, admin_ids
                    )
                except ClusterOverviewError as error:
                    if error.code == "execution_in_progress":
                        return _execution_in_progress_response(
                            cluster,
                            principal,
                            error.message,
                            extra={"planHash": state.plan_hash, "operationId": operation_id},
                        )
                    raise
            try:
                token, acquired = guard_module.begin_user_operation(
                    cluster.id,
                    plan_hash=plan_hash,
                    execution_token=execution_token,
                )
            except guard_module.GuardError as error:
                if recovered_acquired and execution_token:
                    execution.release(cluster.id, execution_token)
                raise _guard_problem(error) from error
            except execution.ExecutionInProgress as error:
                if recovered_acquired and execution_token:
                    execution.release(cluster.id, execution_token)
                return _execution_in_progress_response(
                    cluster,
                    principal,
                    str(error),
                    extra={"planHash": state.plan_hash, "operationId": operation_id},
                )
            if not acquired and not execution.refresh(cluster.id, token):
                if recovered_acquired:
                    execution.release(cluster.id, token)
                raise ClusterOverviewError(
                    "The execution token is stale or no longer owns the run",
                    status_code=409,
                    code="execution_token_invalid",
                    title="Execution token invalid",
                )
            try:
                async with _execution_heartbeat(cluster.id, token):
                    detections = None
                    record_component_installed = True
                    component_key = getattr(operation, "component_key", None)
                    if component_key:
                        decision = await _run_component_decision(cluster, state, token, str(component_key))
                        detections = {str(component_key): decision}
                        record_component_installed = (
                            _component_group_last_operation_id(operations, str(component_key)) == operation.id
                        )
                    await execution.execute_user_operation(
                        cluster.id,
                        operation,
                        secret_values=values,
                        detections=detections,
                        record_component_installed=record_component_installed,
                        on_progress=_operation_progress,
                        on_progress_items=_operation_progress_items,
                    )
            except execution.OperationPermissionError as error:
                if operation.user_owned_secrets:
                    execution.mark_operation(cluster.id, token, operation_id, "failed")
                    clear_capability_cache()
                    missing = _operation_missing_rules(operation)
                    return problem(
                        409,
                        "Operation blocked",
                        "This operation needs user-owned secret access; fix the user's permissions before retrying",
                        "operation_blocked",
                        extra={
                            "operationId": operation_id,
                            "planHash": state.plan_hash,
                            "blockedOperations": [{"id": operation_id, "executor": "user", "missing": missing}],
                            "missing": missing,
                        },
                        headers={"X-Lens-Execution-Token": token},
                    )
                execution.mark_operation(cluster.id, token, operation_id, "failed_permission")
                clear_capability_cache()
                try:
                    all_fresh, fresh_operations, fresh, fresh_states, fresh_record_states = await _plan_evaluation(
                        cluster, state, force=True
                    )
                    fresh_ledger = execution.operations(cluster.id) or {}
                    fresh_statuses = _operation_satisfaction(
                        all_fresh,
                        states=fresh_states,
                        ledger=fresh_ledger,
                        marker=fresh.marker,
                        report=fresh,
                        record_states=fresh_record_states,
                        plan=state.plan,
                    )
                    fresh = _prune_satisfied_report(fresh, fresh_statuses)
                    fresh_admin_ids = tuple(entry["id"] for entry in fresh.admin_operations)
                    fresh_blocked_ids = tuple(entry["id"] for entry in fresh.blocked_operations)
                    fresh_excluded_ids = tuple(sorted(_excluded_admin_operation_ids(fresh)))
                except Exception:  # noqa: BLE001 - the permission error is still the primary response
                    fresh_operations = []
                    fresh_statuses = {}
                    fresh_admin_ids = ()
                    fresh_blocked_ids = ()
                    fresh_excluded_ids = ()
                admin_ids, _reclassified, _completed_ids = _effective_admin_operation_ids(
                    cluster.id,
                    list(fresh_operations),
                    current_admin_ids=fresh_admin_ids,
                    extra_admin_ids=(operation_id,),
                    blocked_ids=fresh_blocked_ids,
                    satisfied_ids=(
                        operation_id for operation_id, status in fresh_statuses.items() if status == "satisfied-record"
                    ),
                    excluded_ids=fresh_excluded_ids,
                )
                return problem(
                    403,
                    "Kubernetes permission denied",
                    error.message,
                    "kubernetes_permission_denied",
                    extra={
                        "operationId": operation_id,
                        "adminOperations": admin_ids,
                        "planHash": state.plan_hash,
                        "remediation": {
                            "path": f"/api/cluster/clusters/{cluster.id}/permission-remediation",
                        },
                    },
                    headers={"X-Lens-Execution-Token": token},
                )
            except execution.OperationUnauthorizedError as error:
                execution.mark_operation(cluster.id, token, operation_id, "failed")
                execution.release(cluster.id, token)
                raise ClusterOverviewError(
                    error.message,
                    status_code=401,
                    code="kubeconfig_unauthorized",
                    title="Kubeconfig unauthorized",
                ) from error
            except execution.OperationExecutionError as error:
                execution.mark_operation(cluster.id, token, operation_id, "failed")
                if acquired or recovered_acquired:
                    execution.release(cluster.id, token)
                raise ClusterOverviewError(
                    error.message,
                    status_code=error.status_code,
                    code=error.code,
                    title="Operation failed",
                    extra={"operationId": operation_id},
                ) from error
            except Exception:
                if acquired or recovered_acquired:
                    execution.release(cluster.id, token)
                raise
            if not execution.mark_operation(cluster.id, token, operation_id, "user_done"):
                if acquired or recovered_acquired:
                    execution.release(cluster.id, token)
                raise ClusterOverviewError(
                    "The execution token is no longer valid",
                    status_code=409,
                    code="execution_token_invalid",
                    title="Execution token invalid",
                )
            if http_response is not None:
                http_response.headers["X-Lens-Execution-Token"] = token
            return OperationExecuteResponse(
                operation_id=operation_id,
                status="user_done",
                token=token,
                result={},
            )

        finally:
            if not keep_progress:
                # The record was only for this user operation; leaving it "running"
                # would make the next async completion attach to a stale record.
                _COMPLETION_PROGRESS.pop(cluster.id, None)
            if not busy_held:
                # A background task keeps the cluster busy until it writes the
                # terminal progress record.
                _busy_clusters.discard(cluster.id)

    if request.headers.get(_ASYNC_COMPLETION_HEADER) == "1":
        try:
            _ensure_cluster_idle(cluster.id)
        except ClusterOverviewError as error:
            if error.code == "execution_in_progress":
                return _execution_in_progress_response(cluster, principal, error.message)
            raise
        _busy_clusters.add(cluster.id)
        initial = _completion_progress_update(
            cluster.id,
            status="running",
            phase="starting",
            detail=f"Running {getattr(operation, 'title', None) or operation.id}",
            operations=[_completion_operation_entry(operation, state="running")],
            error=None,
            clear_error=True,
            clear_result=True,
            owner_user_id=principal_user_id,
        )

        async def _background_operation() -> None:
            try:
                result = await _run_operation(
                    busy_held=True,
                    keep_progress=True,
                    owner_user_id=principal_user_id,
                )
                if isinstance(result, Response):
                    payload = json.loads(bytes(result.body or b"{}") or b"{}")
                    token = result.headers.get("X-Lens-Execution-Token")
                    if token:
                        payload["executionToken"] = token
                    _completion_progress_update(
                        cluster.id,
                        status="failed",
                        operation_id=operation.id,
                        operation_state="failed",
                        error=payload,
                        clear_result=True,
                        owner_user_id=principal_user_id,
                    )
                    return
                _completion_progress_update(
                    cluster.id,
                    status="succeeded",
                    phase="done",
                    detail="Operation complete",
                    operation_id=operation.id,
                    operation_state="done",
                    result=result.model_dump(by_alias=True),
                    error=None,
                    clear_error=True,
                    owner_user_id=principal_user_id,
                )
            except ClusterOverviewError as error:
                _completion_progress_update(
                    cluster.id,
                    status="failed",
                    operation_id=operation.id,
                    operation_state="failed",
                    error=error.problem(),
                    clear_result=True,
                    owner_user_id=principal_user_id,
                )
            except Exception as error:  # noqa: BLE001 - the polled record must carry every failure
                from llm_d_lens.cluster import guard as guard_module  # noqa: PLC0415

                if isinstance(error, guard_module.GuardError):
                    payload = _guard_problem(error).problem()
                else:
                    logger.exception(
                        "event=cluster_operation_failed cluster_id=%s operation_id=%s",
                        cluster.id,
                        operation.id,
                    )
                    payload = ClusterOverviewError(
                        "Cluster operation failed",
                        code="operation_execute_failed",
                        title="Cluster operation failed",
                        extra={"operationId": operation.id},
                    ).problem()
                _completion_progress_update(
                    cluster.id,
                    status="failed",
                    operation_id=operation.id,
                    operation_state="failed",
                    error=payload,
                    clear_result=True,
                    owner_user_id=principal_user_id,
                )
            finally:
                _busy_clusters.discard(cluster.id)

        background_tasks.add_task(_background_operation)
        return JSONResponse(status_code=202, content=initial)
    return await _run_operation(http_response=response, owner_user_id=principal_user_id)


@router.post(
    "/clusters/{cluster_id}/execution/complete",
    status_code=204,
    summary="Complete the cluster execution run once every enabled plan step succeeded.",
    description=(
        "Verify every enabled plan step is recorded as succeeded, mark the run complete and release the "
        "execution token so the draft cluster can be finalized. Send X-Lens-Async-Completion: 1 to start the "
        "run in the background and poll GET /execution/complete/progress for its progress record."
    ),
    operation_id="complete_cluster_execution",
)
async def complete_cluster_execution(
    cluster_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    plan_hash: str | None = Header(default=None, alias="X-Lens-Plan-Hash"),
    execution_token: str | None = Header(default=None, alias="X-Lens-Execution-Token"),
) -> Response:
    """Complete a guarded operation run after every operation is done."""
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    principal_user_id = getattr(principal, "user_id", None)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    if not cluster.draft:
        raise ClusterOverviewError(
            "An active cluster cannot complete an execution run",
            status_code=409,
            code="cluster_not_draft",
            title="Cluster is not a draft",
        )
    guard_module = _guard()
    if not plan_hash:
        raise _guard_problem(
            guard_module.GuardError(
                409,
                "plan_missing",
                "Execution requests for a stored plan must include the plan hash",
            )
        )
    try:
        state = guard_module.require_plan(cluster.id, plan_hash)
        if execution_token:
            guard_module.require_execution_token(cluster.id, execution_token)
    except guard_module.GuardError as error:
        raise _guard_problem(error) from error

    try:
        operations = build_operations(
            state.plan,
            cluster_id=cluster.id,
            storage_volume=_plan_storage_volume(state.plan, cluster.id),
        )
    except OperationDependencyError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_dependency_invalid",
            title="Operation dependency invalid",
        ) from error
    except ValueError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=400,
            code="operation_invalid",
            title="Operation catalog is invalid",
        ) from error

    self_acquired_token: str | None = None
    if not execution_token:
        # A fully reusable plan has no admin/user operation that could have
        # issued a token. Prove that with fresh detection plus the same
        # satisfaction function completion uses (ledger, marker, admin record);
        # only genuinely reusable plans may take the single-run lock itself.
        try:
            component_states = await _plan_component_states(cluster, state, force=True)
        except Exception as error:  # noqa: BLE001 - unknown detection cannot prove reuse
            logger.warning("Component detection before token-less completion failed for %s: %s", cluster.id, error)
            component_states = {}
        marker = await _read_handoff_marker(cluster, state)
        marker = _sanitize_versioned_marker(marker, state.plan, states=component_states)
        recorded = _execution().operations(cluster.id) or {}
        # A prior completion writes ``satisfied_detection`` for ops it proved
        # without running them; exclude that from the ledger so this check
        # re-derives the evidence instead of treating it as a token run.
        gate_ledger = {
            operation_id: state for operation_id, state in recorded.items() if state != SATISFIED_DETECTION_STATUS
        }
        lens_fallback_resolution = await _resolve_lens_fallback_operations(
            cluster, state, operations, states=component_states
        )
        statuses = _operation_satisfaction(
            operations,
            states=component_states,
            ledger=gate_ledger,
            marker=marker,
            report=None,
            trust_marker=True,
            record_states=await _load_admin_record_operation_states(cluster, state),
            lens_fallback_resolution=lens_fallback_resolution,
            plan=state.plan,
        )
        for operation in operations:
            if operation.executor == "lens":
                continue
            if (
                bool(getattr(operation, "lens_fallback", False))
                and lens_fallback_resolution.get(operation.id) == "lens"
            ):
                # The evaluator proved Lens may run it during completion; a
                # permitted satellite apply needs no administrator token.
                continue
            # ``user_done``/``admin_done`` is a run under an execution token;
            # an expired or lost token must not bypass the lock by calling
            # completion without it. Other ops must be proven reusable by fresh
            # detection, the marker or the administrator record.
            if recorded.get(operation.id) in {"user_done", "admin_done"}:
                raise _guard_problem(
                    guard_module.GuardError(
                        409,
                        "execution_token_invalid",
                        "The execution token is missing, expired or no longer owns the run",
                    )
                )
            if statuses.get(operation.id) not in _TOKENLESS_COMPLETABLE_STATUSES:
                raise _guard_problem(
                    guard_module.GuardError(
                        409,
                        "execution_token_invalid",
                        "The execution token is missing, expired or no longer owns the run",
                    )
                )
        execution_module = _execution()
        try:
            execution_token = execution_module.acquire(cluster.id)
            self_acquired_token = execution_token
        except execution_module.ExecutionInProgress as error:
            # Only an async caller attaches to the running progress record; a
            # synchronous caller is rejected.
            if request.headers.get(_ASYNC_COMPLETION_HEADER) == "1":
                existing = _completion_progress_snapshot(cluster.id)
                if existing is not None and existing.get("status") == "running":
                    return JSONResponse(status_code=202, content=existing)
            return _execution_in_progress_response(cluster, principal, str(error), extra={"planHash": plan_hash})

    try:
        if request.headers.get(_ASYNC_COMPLETION_HEADER) == "1":
            return _start_async_completion(
                background_tasks,
                cluster,
                state,
                operations,
                execution_token,
                replace_stale=bool(self_acquired_token),
                release_on_failure=bool(self_acquired_token),
                owner_user_id=principal_user_id,
            )
        return await _complete_execution_run(cluster, state, operations, execution_token)
    except Exception:
        # A self-acquired synchronous run that fails before finalizing must not
        # leave the draft locked for the stale-timeout window.
        if self_acquired_token:
            _execution().release(cluster.id, self_acquired_token)
        raise


def _start_async_completion(
    background_tasks: BackgroundTasks,
    cluster: Any,
    state: Any,
    operations: Sequence[Any],
    execution_token: str | None,
    *,
    replace_stale: bool = False,
    release_on_failure: bool = False,
    owner_user_id: str | None = None,
) -> JSONResponse:
    """Start completion in the background and return the initial progress record.

    ``replace_stale`` is set when this request just acquired the run lock
    itself, so a leftover "running" progress record belongs to a stale run and
    must not be attached to. ``release_on_failure`` releases that self-acquired
    lock when the background run fails, because the client never received its
    token and must be able to retry immediately.
    """

    existing = _completion_progress_snapshot(cluster.id)
    if not replace_stale and existing is not None and existing.get("status") == "running":
        return JSONResponse(status_code=202, content=existing)
    _ensure_cluster_idle(cluster.id)
    _busy_clusters.add(cluster.id)
    recorded = _execution().operations(cluster.id) or {}
    initial_operations = [
        _completion_operation_entry(
            operation,
            state="done" if recorded.get(operation.id) in _DONE_BY_LEDGER else "pending",
        )
        for operation in operations
        if operation.executor == "lens"
    ]
    record = _completion_progress_update(
        cluster.id,
        status="running",
        phase="preparing",
        detail="Checking the completed plan operations",
        operations=initial_operations,
        error=None,
        owner_user_id=owner_user_id,
    )
    background_tasks.add_task(
        _run_background_completion,
        cluster,
        state,
        operations,
        execution_token,
        release_on_failure,
    )
    return JSONResponse(status_code=202, content=record)


async def _run_background_completion(
    cluster: Any,
    state: Any,
    operations: Sequence[Any],
    execution_token: str | None,
    release_on_failure: bool = False,
) -> None:
    """Run async completion and publish its terminal state to the progress record."""

    failed = False
    try:
        async with _execution_heartbeat(cluster.id, execution_token):
            await _complete_execution_run(cluster, state, operations, execution_token, progress=True)
    except ClusterOverviewError as error:
        failed = True
        _completion_progress_update(cluster.id, status="failed", error=error.problem())
    except Exception as error:  # noqa: BLE001 - the polled record must carry every failure
        failed = True
        from llm_d_lens.cluster import guard as guard_module  # noqa: PLC0415

        if isinstance(error, guard_module.GuardError):
            payload = _guard_problem(error).problem()
        else:
            logger.exception("event=cluster_execution_complete_failed cluster_id=%s", cluster.id)
            payload = ClusterOverviewError(
                "Cluster setup completion failed",
                code="execution_complete_failed",
                title="Cluster setup completion failed",
            ).problem()
        _completion_progress_update(cluster.id, status="failed", error=payload)
    else:
        _completion_progress_update(
            cluster.id,
            status="succeeded",
            phase="done",
            detail="Cluster setup complete",
            error=None,
        )
    finally:
        if failed and release_on_failure and execution_token:
            _execution().release(cluster.id, execution_token)
        _busy_clusters.discard(cluster.id)


async def _complete_execution_run(
    cluster: Any,
    state: Any,
    operations: Sequence[Any],
    execution_token: str | None,
    *,
    progress: bool = False,
) -> Response:
    """Run the completion phases; ``progress`` publishes them to the polled record."""

    guard_module = _guard()

    def report(phase: str, detail: str | None = None) -> None:
        if progress:
            _completion_progress_update(cluster.id, phase=phase, detail=detail)

    execution = _execution()
    recorded = execution.operations(cluster.id) or {}
    report("detection", "Checking existing components and plan operations")
    try:
        component_states = await _plan_component_states(cluster, state, force=True)
    except Exception as error:  # noqa: BLE001 - an unreadable detection keeps operations pending
        logger.warning("Component detection before completion failed for %s: %s", cluster.id, error)
        component_states = {}
    marker = await _read_handoff_marker(cluster, state)
    marker = _sanitize_versioned_marker(marker, state.plan, states=component_states)
    lens_fallback_resolution = await _resolve_lens_fallback_operations(
        cluster, state, operations, states=component_states
    )
    statuses = _operation_satisfaction(
        operations,
        states=component_states,
        ledger=recorded,
        marker=marker,
        report=None,
        trust_marker=True,
        record_states=await _load_admin_record_operation_states(cluster, state),
        lens_fallback_resolution=lens_fallback_resolution,
        plan=state.plan,
    )
    statuses_to_record: dict[str, str] = {}
    marker_operations = (
        {str(operation_id) for operation_id in marker.get("operations") or ()} if marker.get("verified") else set()
    )
    for operation in operations:
        if operation.executor == "lens" or recorded.get(operation.id) in _DONE_BY_LEDGER:
            continue
        if (
            operation.id in marker_operations
            and _is_promotable_to_admin(operation)
            and _versioned_operation_proof_current(operation, component_states, state.plan, marker)
        ):
            statuses_to_record[operation.id] = "admin_done"
        elif statuses.get(operation.id) in {"satisfied-detection", "satisfied-record"}:
            statuses_to_record[operation.id] = SATISFIED_DETECTION_STATUS
    if statuses_to_record:
        if not execution.mark_operations(cluster.id, execution_token, statuses_to_record):
            raise _guard_problem(
                guard_module.GuardError(
                    409,
                    "execution_token_invalid",
                    "The execution token is missing, expired or no longer owns the run",
                )
            )
        recorded.update(statuses_to_record)
    missing = [
        operation.id
        for operation in operations
        if operation.executor != "lens"
        and not (
            bool(getattr(operation, "lens_fallback", False)) and lens_fallback_resolution.get(operation.id) == "lens"
        )
        and statuses.get(operation.id)
        not in {"done-ledger", "done-marker", "satisfied-detection", "satisfied-record", "advisory"}
    ]
    if missing:
        detail = f"Run the remaining user operations first: {', '.join(missing)}"
        if progress:
            _completion_progress_update(cluster.id, phase="user-operations", detail=detail)
        raise ClusterOverviewError(
            f"The execution run has not completed every plan operation. {detail}",
            status_code=409,
            code="execution_incomplete",
            title="Execution incomplete",
            extra={"missing_operations": missing},
        )
    if not execution.refresh(cluster.id, execution_token):
        raise _guard_problem(
            guard_module.GuardError(
                409,
                "execution_token_invalid",
                "The execution token is missing, expired or no longer owns the run",
            )
        )
    # Only a complete, owned run registers the planned storage volume (and
    # pre-creates satellites). Doing it after the missing-operation and token
    # checks guarantees a 409 leaves no storage record; it still runs before
    # the detection refresh and Lens operations. Pool self-heal also treats
    # satellite PVCs as baseline independently of this record.
    if state.plan.storage.kind != "none":
        from llm_d_lens.storage.service import sync_planned_storage_for_cluster  # noqa: PLC0415

        report("storage", "Registering the planned storage volume")
        async with _execution_heartbeat(cluster.id, execution_token):
            await sync_planned_storage_for_cluster(cluster.id, state.plan, run_model_scan=False)
    pending_lens_operations = [
        operation
        for operation in operations
        if recorded.get(operation.id) not in _DONE_BY_LEDGER
        and (
            operation.executor == "lens"
            or (
                bool(getattr(operation, "lens_fallback", False))
                and lens_fallback_resolution.get(operation.id) == "lens"
                and statuses.get(operation.id) not in {"done-marker", "satisfied-detection", "satisfied-record"}
            )
        )
    ]
    monitoring_lens_pending = any(
        operation.lens_action in {"monitoring-verify", "monitoring-dashboards"} for operation in pending_lens_operations
    )
    marker_monitoring = marker.get("monitoring") if isinstance(marker.get("monitoring"), Mapping) else None
    reconcile_monitoring = monitoring_lens_pending or bool(
        isinstance(marker_monitoring, Mapping) and marker_monitoring.get("monitoringHost")
    )
    ran_monitoring_lens = False
    report("detection", "Refreshing component detections before Lens operations")
    try:
        await _fresh_component_detections(cluster, state, force=True)
    except Exception as error:  # noqa: BLE001 - detection is best effort before the lens ops
        logger.warning("Component detection before completion failed for %s: %s", cluster.id, error)
    try:
        await execution.persist_marker_gateway_port(cluster.id, state.plan, state.plan_hash)
    except Exception as error:  # noqa: BLE001 - marker persistence must not fail completion
        logger.warning("Gateway port persistence before completion failed for %s: %s", cluster.id, error)
    if reconcile_monitoring:
        report("monitoring", "Resolving the monitoring NodePort host")
        try:
            from llm_d_lens.monitoring.prometheus import reconcile_monitoring_nodeport_host  # noqa: PLC0415

            async with _execution_heartbeat(cluster.id, execution_token):
                await reconcile_monitoring_nodeport_host(cluster.id, state.plan)
        except Exception as error:  # noqa: BLE001 - URL reconciliation must not fail completion
            logger.warning(
                "Monitoring NodePort host reconciliation failed before completion for %s: %s", cluster.id, error
            )
    for operation in pending_lens_operations:
        report("operations", f"Running {operation.title or operation.id}")
        if progress:
            _completion_progress_update(
                cluster.id,
                operation_id=operation.id,
                operation_state="running",
                operation_detail=None,
            )
        if operation.lens_action in {"monitoring-verify", "monitoring-dashboards"}:
            ran_monitoring_lens = True

        async def _operation_progress(message: str, _operation=operation) -> None:
            report("operations", message)
            if progress:
                _completion_progress_update(
                    cluster.id,
                    operation_id=_operation.id,
                    operation_detail=message,
                )

        async def _operation_progress_items(items: list[dict[str, str]], _operation=operation) -> None:
            if progress:
                _completion_progress_update(
                    cluster.id,
                    operation_id=_operation.id,
                    operation_items=items,
                )

        try:
            async with _execution_heartbeat(cluster.id, execution_token):
                warning = await execution.execute_lens_operation(
                    cluster.id,
                    state.plan,
                    operation,
                    on_progress=_operation_progress,
                    on_progress_items=_operation_progress_items,
                )
        except execution.OperationPermissionError as error:
            clear_capability_cache()
            if progress:
                _completion_progress_update(
                    cluster.id,
                    operation_id=operation.id,
                    operation_state="failed",
                    operation_detail=error.message,
                )
            raise ClusterOverviewError(
                error.message,
                status_code=403,
                code="kubernetes_permission_denied",
                title="Kubernetes permission denied",
                extra={"operationId": operation.id, "planHash": state.plan_hash},
            ) from error
        except execution.OperationUnauthorizedError as error:
            if progress:
                _completion_progress_update(
                    cluster.id,
                    operation_id=operation.id,
                    operation_state="failed",
                    operation_detail=error.message,
                )
            raise ClusterOverviewError(
                error.message,
                status_code=401,
                code="kubeconfig_unauthorized",
                title="Kubeconfig unauthorized",
            ) from error
        except execution.OperationExecutionError as error:
            if progress:
                _completion_progress_update(
                    cluster.id,
                    operation_id=operation.id,
                    operation_state="failed",
                    operation_detail=error.message,
                )
            if error.code.startswith("monitoring_"):
                raise ClusterOverviewError(
                    error.message,
                    status_code=error.status_code,
                    code=error.code,
                    title="Monitoring verification failed",
                    extra={"operationId": operation.id},
                ) from error
            raise ClusterOverviewError(
                error.message,
                status_code=504,
                code=error.code if error.status_code == 504 else "lens_operation_failed",
                title="Lens operation failed",
                extra={"operationId": operation.id},
            ) from error
        status = "lens_warning" if warning else "lens_done"
        if progress:
            _completion_progress_update(
                cluster.id,
                operation_id=operation.id,
                operation_state="warning" if warning else "done",
                operation_detail=warning or None,
            )
        if not execution.mark_operation(cluster.id, execution_token, operation.id, status):
            raise _guard_problem(
                guard_module.GuardError(
                    409,
                    "execution_token_invalid",
                    "The execution token is missing, expired or no longer owns the run",
                )
            )
    if component_states and all(
        str((item or {}).get("state") or "") != "unknown" for item in component_states.values()
    ):
        # A full-visibility identity records what it verified so a later
        # permission check reuses the record instead of re-detecting. The first
        # detection ran before the Lens operations, so refresh once the final
        # components exist; a restricted identity keeps returning unknown and
        # cannot write the record, making this a no-op there.
        report("detection", "Recording the component verification state")
        try:
            await _fresh_component_detections(cluster, state, force=True)
        except Exception as error:  # noqa: BLE001 - the record must not fail completion
            logger.warning("Admin verification record detection failed for %s: %s", cluster.id, error)
    if not ran_monitoring_lens:
        # Nothing in this run can change the discovered monitoring endpoints;
        # avoid a second discovery pass over nodes and services.
        reconcile_monitoring = False
    if reconcile_monitoring:
        report("monitoring", "Verifying the monitoring NodePort host")
        try:
            from llm_d_lens.monitoring.prometheus import (
                invalidate_prometheus_endpoint_cache,  # noqa: PLC0415
                reconcile_monitoring_nodeport_host,  # noqa: PLC0415
            )

            # Executing ``monitoring.verify`` persists the discovered endpoint
            # host (often the first node IP). Reconcile once more after the
            # run, now that the NodePorts are persisted, so the cluster record
            # keeps a host that actually answers instead of an unreachable
            # first node. Reload the plan: the request-start copy still carries
            # the pre-execution monitoring host/autoDiscovered fields.
            invalidate_prometheus_endpoint_cache(cluster.id)
            post_plan = state.plan
            try:
                post_state = _guard().load_plan(cluster.id)
            except Exception:  # noqa: BLE001 - fall back to the request-start plan
                post_state = None
            if post_state is not None and getattr(post_state, "plan", None) is not None:
                post_plan = post_state.plan
            async with _execution_heartbeat(cluster.id, execution_token):
                await reconcile_monitoring_nodeport_host(cluster.id, post_plan)
        except Exception as error:  # noqa: BLE001 - URL reconciliation must not fail completion
            logger.warning(
                "Monitoring NodePort host reconciliation after execution failed for %s: %s", cluster.id, error
            )
    report("finalizing", "Finalizing the cluster record")
    if not execution.finalize(cluster.id, execution_token, plan_hash=state.plan_hash):
        raise _guard_problem(
            guard_module.GuardError(
                409,
                "execution_token_invalid",
                "The execution token is missing, expired or no longer owns the run",
            )
        )
    registry.delete_draft_hf_token(cluster.id)
    report("storage-scan", "Synchronizing storage and scanning for existing models")
    try:
        from llm_d_lens.storage.service import sync_planned_storage_for_cluster  # noqa: PLC0415

        await sync_planned_storage_for_cluster(cluster.id, state.plan, run_model_scan=True)
    except Exception:
        logger.exception("event=cluster_execution_storage_sync_failed cluster_id=%s", cluster.id)
    return Response(status_code=204)


@router.get(
    "/clusters/{cluster_id}/execution/complete/progress",
    summary="Read the background cluster completion progress record.",
    description=(
        "Return the in-process progress for an asynchronous execution/complete run: its status, phase, "
        "Lens operation states and the failure payload, if any. The wizard polls this after starting "
        "completion with X-Lens-Async-Completion: 1."
    ),
    operation_id="get_cluster_execution_completion_progress",
)
async def read_execution_completion_progress(cluster_id: str, request: Request) -> dict[str, Any]:
    """Return the background completion record for one cluster."""

    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    progress = _completion_progress_snapshot(cluster.id)
    if progress is not None:
        principal_user_id = getattr(principal, "user_id", None)
        record_owner = progress.get("ownerUserId")
        is_owner = (record_owner is None and principal_user_id is None) or (
            record_owner is not None and principal_user_id == record_owner
        )
        payload = _progress_for_principal(progress, is_owner=is_owner)
        if is_owner and progress.get("status") in _TERMINAL_PROGRESS_STATUSES:
            # The initiating caller gets the run token once; later reads (and
            # the stored record) retain only the non-secret outcome.
            _clear_progress_tokens(cluster.id)
        return payload
    if not cluster.draft:
        return {
            "status": "succeeded",
            "phase": "done",
            "detail": "Cluster setup complete",
            "operations": [],
            "error": None,
        }
    return {
        "status": "idle",
        "phase": "idle",
        "detail": None,
        "operations": [],
        "error": None,
    }


@router.post(
    "/clusters",
    response_model=CreateClusterResponse,
    status_code=201,
    summary="Register a cluster from an uploaded kubeconfig.",
    description=(
        "Register a cluster using multipart form data with a name and UTF-8 kubeconfig file, plus optional "
        "description, proxy settings, software refs, and draft flag. Returns the cluster record and a session id "
        "when a session is created."
    ),
    operation_id="create_cluster",
)
async def create_cluster(
    request: Request,
    file: Annotated[UploadFile, File()],
    name: str = Form(..., min_length=1, max_length=128),
    description: str = Form(default="", max_length=4096),
    proxy: str | None = Form(default=None),
    llm_d_ref: str | None = Form(default=None, alias="llmDRef"),
    llm_d_lensmark_ref: str | None = Form(default=None, alias="llmDBenchmarkRef"),
    lens_namespace: str | None = Form(default=None, alias="lensNamespace", max_length=63),
    gateway_provider: str | None = Form(default=None, alias="gatewayProvider"),
    gateway_public_url: str | None = Form(default=None, alias="gatewayPublicUrl"),
    gateway_port: int | None = Form(default=None, alias="gatewayPort"),
    gateway_authz_host: str | None = Form(default=None, alias="gatewayAuthzHost"),
    inotify_max_user_instances: int | None = Form(default=None, alias="inotifyMaxUserInstances"),
    vllm_image: str | None = Form(default=None, alias="vllmImage"),
    draft: bool | None = Form(default=None),
) -> CreateClusterResponse:
    if draft is False:
        raise ClusterOverviewError(
            "Clusters are always created as drafts; finalize through execution/complete",
            status_code=400,
            code="draft_creation_forbidden",
            title="Draft creation is required",
        )
    raw = await file.read()
    try:
        kubeconfig_text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ClusterOverviewError(
            "Kubeconfig must be UTF-8 text", status_code=422, code="invalid_kubeconfig"
        ) from error
    try:
        validated_vllm_image = registry.validate_container_image_ref(vllm_image, field="vllmImage")
    except ValueError as error:
        raise ClusterOverviewError(
            str(error),
            status_code=422,
            code="invalid_vllm_image",
        ) from error
    proxy_config = _parse_proxy_form_field(proxy)
    requested_lens_namespace = (lens_namespace or "").strip()
    if requested_lens_namespace:
        _reject_shared_lens_namespace(None, requested_lens_namespace, kubeconfig_text)
    cluster, session = service.create_cluster(
        name,
        description,
        kubeconfig_text,
        proxy_mode=proxy_config.mode,
        http_proxy=proxy_config.http_proxy,
        https_proxy=proxy_config.https_proxy,
        no_proxy=proxy_config.no_proxy,
        llm_d_ref=(llm_d_ref or "").strip() or None,
        llm_d_lensmark_ref=(llm_d_lensmark_ref or "").strip() or None,
        lens_namespace=(lens_namespace or "").strip() or None,
        gateway_provider=(gateway_provider or "").strip() or None,
        gateway_public_url=(gateway_public_url or "").strip() or None,
        gateway_port=gateway_port,
        gateway_authz_host=(gateway_authz_host or "").strip() or _default_lens_host(),
        inotify_max_user_instances=(inotify_max_user_instances if inotify_max_user_instances is not None else 8192),
        vllm_image=validated_vllm_image,
        draft=True,
        owner_user_id=owner_for_create(current_principal(request)),
    )
    # Creation only registers the draft record and session. Gateway and inotify
    # work are catalog operations driven by the stored plan, never configuration
    # side effects.
    return CreateClusterResponse(
        cluster=_record(cluster, kubeconfig_namespace=registry.kubeconfig_namespace_hint(kubeconfig_text)),
        session_id=session.id if session else None,
    )


def _parse_proxy_form_field(raw: str | None) -> ProxyConfigDTO:
    if not raw or not raw.strip():
        return ProxyConfigDTO()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ClusterOverviewError("proxy must be valid JSON", status_code=422, code="invalid_proxy_config") from error
    try:
        return ProxyConfigDTO.model_validate(payload)
    except ValidationError as error:
        raise ClusterOverviewError(str(error), status_code=422, code="invalid_proxy_config") from error


_MONITORING_PATCH_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("monitoring_mode", "mode"),
    ("monitoring_namespace", "namespace"),
    ("grafana_namespace", "grafana_namespace"),
    ("prometheus_url", "prometheus_url"),
    ("grafana_url", "grafana_url"),
    ("prometheus_node_port", "prometheus_node_port"),
    ("grafana_node_port", "grafana_node_port"),
    ("monitoring_host", "host"),
    ("install_accelerator_exporters", "install_accelerator_exporters"),
)


_GATEWAY_PATCH_FIELDS = (
    "gateway_public_url",
    "gateway_port",
    "gateway_provider",
    "gateway_authz_host",
    "gateway_namespace",
    "gateway_name",
)


@router.patch(
    "/clusters/{cluster_id}",
    response_model=CreateClusterResponse,
    summary=(
        "Patch a cluster's editable settings such as name, description, proxy config, pinned llm-d revisions, "
        "or monitoring endpoints and settings."
    ),
    description=(
        "Patch a cluster's editable settings such as name, description, proxy config, pinned llm-d revisions, "
        "or monitoring endpoints and settings. Use this for draft completion or later cluster maintenance."
    ),
    operation_id="update_cluster",
)
async def update_cluster(
    cluster_id: str,
    payload: ClusterSettingsUpdateRequest,
    request: Request,
) -> CreateClusterResponse:
    """Patch a cluster's name/description/proxy/version-pin/monitoring settings (wizard Step 2/3,
    or the Clusters overview page's "Edit cluster" action)."""
    prior = registry.get_cluster(cluster_id)
    if prior is not None:
        require_cluster_or_owner_access(current_principal(request), prior.id, prior.owner_user_id)
    if payload.draft is not None:
        raise ClusterOverviewError(
            "PATCH does not accept draft; finalize through execution/complete",
            status_code=400,
            code="draft_update_forbidden",
            title="Draft updates are not accepted",
        )
    raw_monitoring_updates = {
        target_key: getattr(payload, attr_name)
        for attr_name, target_key in _MONITORING_PATCH_FIELD_MAP
        if attr_name in payload.model_fields_set
    }
    monitoring_updates = raw_monitoring_updates or None
    vllm_image_supplied = "vllm_image" in payload.model_fields_set
    validated_vllm_image: str | None = None
    if vllm_image_supplied:
        try:
            validated_vllm_image = registry.validate_container_image_ref(payload.vllm_image, field="vllmImage")
        except ValueError as error:
            raise ClusterOverviewError(
                str(error),
                status_code=422,
                code="invalid_vllm_image",
            ) from error
    lens_namespace_changing = bool(
        prior is not None
        and payload.lens_namespace is not None
        and payload.lens_namespace.strip() != (prior.lens_namespace or "")
    )
    gateway_namespace_changing = bool(
        prior is not None
        and payload.gateway_namespace is not None
        and payload.gateway_namespace.strip() != (prior.gateway_namespace or prior.lens_namespace or "")
    )
    monitoring_namespace_changing = bool(
        prior is not None
        and monitoring_updates is not None
        and "namespace" in monitoring_updates
        and str(monitoring_updates.get("namespace") or "").strip() != (prior.monitoring_namespace or "")
    )
    grafana_namespace_changing = False
    if prior is not None and monitoring_updates is not None and "grafana_namespace" in monitoring_updates:
        try:
            from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

            raw_prior_plan = ClusterDao().get_provisioning_plan(prior.id)
        except Exception:  # noqa: BLE001 - a missing plan cannot prove ownership
            raw_prior_plan = None
        prior_grafana_ns = ""
        if isinstance(raw_prior_plan, Mapping) and isinstance(raw_prior_plan.get("monitoring"), Mapping):
            mon_raw = raw_prior_plan["monitoring"]
            prior_grafana_ns = str(
                mon_raw.get("grafanaNamespace") or mon_raw.get("grafana_namespace") or mon_raw.get("namespace") or ""
            ).strip()
        new_grafana_ns = str(monitoring_updates.get("grafana_namespace") or "").strip()
        grafana_namespace_changing = bool(new_grafana_ns and new_grafana_ns != prior_grafana_ns)
    needs_execution_guard = bool(
        prior is not None
        and prior.draft
        and (
            monitoring_updates is not None
            or vllm_image_supplied
            or lens_namespace_changing
            or gateway_namespace_changing
            or monitoring_namespace_changing
        )
    )
    stale_before = _execution_stale_before() if needs_execution_guard else None
    if needs_execution_guard and _execution_is_active(_execution().state(prior.id)):
        raise ClusterOverviewError(
            "A cluster execution run is in progress; wait for it to finish or cancel it",
            status_code=409,
            code="execution_in_progress",
            title="Execution in progress",
        )
    if lens_namespace_changing and service.lens_namespace_is_immutable(prior):
        raise ClusterOverviewError(
            "The Lens namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="lens_namespace_immutable",
            title="Lens namespace is immutable",
        )
    if gateway_namespace_changing and service.lens_namespace_is_immutable(prior):
        raise ClusterOverviewError(
            "The Gateway namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="gateway_namespace_immutable",
            title="Gateway namespace is immutable",
        )
    if monitoring_namespace_changing and service.lens_namespace_is_immutable(prior):
        raise ClusterOverviewError(
            "The monitoring namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="monitoring_namespace_immutable",
            title="Monitoring namespace is immutable",
        )
    if grafana_namespace_changing and service.lens_namespace_is_immutable(prior):
        raise ClusterOverviewError(
            "The Grafana namespace is fixed once the cluster is finalized or its plan starts executing",
            status_code=409,
            code="grafana_namespace_immutable",
            title="Grafana namespace is immutable",
        )
    if prior is not None and (lens_namespace_changing or gateway_namespace_changing):
        candidate_lens_namespace = (payload.lens_namespace or "").strip() if lens_namespace_changing else ""
        if payload.gateway_namespace is not None:
            candidate_gateway_namespace = payload.gateway_namespace.strip()
        elif lens_namespace_changing and (
            not prior.gateway_namespace or prior.gateway_namespace == prior.lens_namespace
        ):
            candidate_gateway_namespace = (payload.lens_namespace or "").strip()
        else:
            candidate_gateway_namespace = prior.gateway_namespace or (prior.lens_namespace or "")
        _reject_shared_lens_namespace(
            prior.id,
            candidate_lens_namespace,
            registry.read_kubeconfig(prior.id),
            gateway_namespace=candidate_gateway_namespace,
        )
    # An explicitly empty Lens address means "auto": fill in this host's
    # reachable IP. The authz port is added later from Lens' own serving port.
    # ``None`` (omitted) leaves the stored value untouched.
    authz_host = payload.gateway_authz_host
    if authz_host is not None and not authz_host.strip():
        authz_host = _default_lens_host()
    # A changed exposed port must take effect immediately: validate it and free
    # the old tunnel. Gateway Service rendering runs as a catalog operation on
    # the next execute, not as a configuration side effect.
    if payload.gateway_port is not None:
        if not (30000 <= payload.gateway_port <= 32767):
            raise ClusterOverviewError(
                "Gateway port must be between 30000 and 32767", status_code=422, code="invalid_gateway_port"
            )
        if prior is None or payload.gateway_port != prior.gateway_port:
            from llm_d_lens.model_service.gateway_ops import GatewayOpsService  # noqa: PLC0415

            ops = GatewayOpsService()
            owner = await ops.node_port_owner(cluster_id, payload.gateway_port)
            if owner:
                raise ClusterOverviewError(
                    f"Gateway port {payload.gateway_port} is already used by {owner[0]}/{owner[1]}",
                    status_code=422,
                    code="gateway_port_in_use",
                )
            if prior is not None:
                await ops.release_gateway_port(cluster_id, prior.gateway_port)
    cluster = service.update_cluster_settings(
        cluster_id,
        name=payload.name,
        description=payload.description,
        proxy_mode=payload.proxy.mode if payload.proxy is not None else None,
        http_proxy=payload.proxy.http_proxy if payload.proxy is not None else None,
        https_proxy=payload.proxy.https_proxy if payload.proxy is not None else None,
        no_proxy=payload.proxy.no_proxy if payload.proxy is not None else None,
        llm_d_ref=payload.llm_d_ref,
        llm_d_lensmark_ref=payload.llm_d_lensmark_ref,
        lens_namespace=payload.lens_namespace,
        gateway_provider=payload.gateway_provider,
        gateway_namespace=payload.gateway_namespace,
        gateway_name=payload.gateway_name,
        gateway_public_url=payload.gateway_public_url,
        gateway_port=payload.gateway_port,
        gateway_authz_host=authz_host,
        inotify_max_user_instances=payload.inotify_max_user_instances,
        router_version=payload.router_version,
        gie_version=payload.gie_version,
        ipp_version=payload.ipp_version,
        monitoring_updates=monitoring_updates,
        invalidate_execution_on_monitoring_change=bool(prior and prior.draft),
        update_vllm_image=vllm_image_supplied,
        vllm_image=validated_vllm_image,
        invalidate_execution_on_vllm_image_change=bool(prior and prior.draft),
        stale_before=stale_before,
    )
    gateway_modified = any(
        field in payload.model_fields_set
        and getattr(payload, field) is not None
        and (
            prior is None
            or (getattr(payload, field) or None) != getattr(prior, field, None)
            or getattr(cluster, field, None) != getattr(prior, field, None)
        )
        for field in _GATEWAY_PATCH_FIELDS
    )
    if gateway_modified:
        with contextlib.suppress(Exception):
            from llm_d_lens.dashboard.collector import default_collector  # noqa: PLC0415

            default_collector()._gateway = None
        try:
            from llm_d_lens.model_service.gateway_ops import (  # noqa: PLC0415
                GatewayOpsService,
                invalidate_gateway_capability_cache,
            )

            invalidate_gateway_capability_cache(cluster_id)
            await asyncio.wait_for(
                GatewayOpsService().probe_members(cluster_id=cluster_id, allow_mutations=False),
                timeout=10.0,
            )
        except Exception as error:  # noqa: BLE001 - best effort; cluster PATCH stands
            logger.warning("post-patch member health probe failed for %s: %s", cluster_id, error)
    is_ready = await service.cluster_is_ready(cluster)
    state = _guard().load_plan(cluster.id)
    return CreateClusterResponse(
        cluster=_record(
            cluster,
            ready=is_ready,
            kubeconfig_namespace=registry.cluster_kubeconfig_namespace(cluster.id),
        ),
        plan=_plan_payload(state.plan) if state is not None else None,
        plan_hash=state.plan_hash if state is not None else None,
        plan_version=state.plan_version if state is not None else None,
    )


def _download_status_response(cluster_id: str) -> SoftwareDownloadStatusResponse:
    llm_d = repo_downloads.get_status(cluster_id, "llm-d")
    llm_d_lensmark = repo_downloads.get_status(cluster_id, "llm-d-benchmark")
    return SoftwareDownloadStatusResponse(
        llmD=RepoDownloadStatus(
            ref=llm_d.ref, state=llm_d.state, path=llm_d.path, error=llm_d.error, message=llm_d.message
        ),
        llmDBenchmark=RepoDownloadStatus(
            ref=llm_d_lensmark.ref,
            state=llm_d_lensmark.state,
            path=llm_d_lensmark.path,
            error=llm_d_lensmark.error,
            message=llm_d_lensmark.message,
        ),
    )


async def _download_and_record(cluster_id: str, repo: repo_downloads.RepoName, ref: str) -> None:
    try:
        path = await repo_downloads.ensure_downloaded(cluster_id, repo, ref)
    except Exception:
        # Failure is already captured in repo_downloads' in-memory status
        # (polled via GET below); nothing further to persist on the cluster.
        return
    try:
        if repo == "llm-d":
            service.record_repo_download(cluster_id, llm_d_ref=ref, llm_d_repo_path=str(path))
        else:
            service.record_repo_download(cluster_id, llm_d_lensmark_ref=ref, llm_d_lensmark_repo_path=str(path))
    except ClusterOverviewError:
        # The cluster was deleted/discarded while the download ran; the
        # checkout is cached but there is no record left to update.
        pass


@router.post(
    "/clusters/{cluster_id}/software-downloads",
    response_model=SoftwareDownloadStatusResponse,
    status_code=202,
    summary="Start downloading the llm-d and/or llm-d-benchmark source refs attached to a cluster.",
    description=(
        "Start downloading the llm-d and/or llm-d-benchmark source refs attached to a cluster. "
        "Use this after pinning software versions on a cluster record."
    ),
    operation_id="create_cluster_software_downloads",
)
async def create_software_downloads(
    cluster_id: str, payload: SoftwareDownloadRequest
) -> SoftwareDownloadStatusResponse:
    """Kick off real downloads of the llm-d / llm-d-benchmark refs selected in the
    wizard's Software Versions step (cached under ``~/.cache/lens/repos``;
    see ``llm_d_lens.cluster.repo_downloads``). Poll via the GET below."""
    registry.require_cluster(cluster_id)
    # The downloaded revisions always follow the Lens stack profile; the request
    # body is ignored so a caller cannot pin another revision.
    current = stack_profile()
    repo_downloads.track_download_task(
        cluster_id, asyncio.create_task(_download_and_record(cluster_id, "llm-d", current.llm_d))
    )
    repo_downloads.track_download_task(
        cluster_id, asyncio.create_task(_download_and_record(cluster_id, "llm-d-benchmark", current.llm_d_lensmark))
    )
    return _download_status_response(cluster_id)


@router.get(
    "/clusters/{cluster_id}/software-downloads",
    response_model=SoftwareDownloadStatusResponse,
    summary="Get the current llm-d and llm-d-benchmark download status for a cluster.",
    description=(
        "Get the current llm-d and llm-d-benchmark download status for a cluster. "
        "Use this to poll cluster software preparation progress."
    ),
    operation_id="get_cluster_software_downloads",
)
async def read_software_downloads(cluster_id: str) -> SoftwareDownloadStatusResponse:
    registry.require_cluster(cluster_id)
    return _download_status_response(cluster_id)


@router.get(
    "/clusters/{cluster_id}/images/prepull",
    summary="Get the current image pre-pull status for a cluster.",
    description=(
        "Get the current image pre-pull status for a cluster: overall state, ready/desired node count "
        "and each puller pod's node readiness."
    ),
    operation_id="get_cluster_image_prepull",
)
async def read_cluster_image_prepull(cluster_id: str) -> dict:
    registry.require_cluster(cluster_id)
    return await images.image_prepull_status(cluster_id)


@router.get(
    "/clusters/{cluster_id}/crds",
    summary="Get Gateway API / Gateway API Inference Extension / llm-d Router CRD status.",
    description=(
        "Report whether the pinned Gateway API, Gateway API Inference Extension and llm-d Router CRDs "
        "are present on the cluster (ready/missing/unknown per bundle). With an identity that cannot "
        "read cluster-scoped CRDs, presence falls back to API discovery and is reported unknown when "
        "discovery cannot answer. The llm-d Router bundle is ready only when discovery also serves "
        "the inferencemodelrewrites resource."
    ),
    operation_id="get_cluster_crds",
)
async def read_cluster_crds(cluster_id: str) -> dict:
    registry.require_cluster(cluster_id)
    return await gateway_crds.gateway_crds_status(cluster_id)


@router.get(
    "/clusters/{cluster_id}/lws",
    summary="Get LeaderWorkerSet controller and DisaggregatedSet API status.",
    description=(
        "Report whether the pinned LeaderWorkerSet CRD and controller are present on the cluster, "
        "so the P/D Guide can create DisaggregatedSet resources."
    ),
    operation_id="get_cluster_lws",
)
async def read_cluster_lws(cluster_id: str) -> dict:
    registry.require_cluster(cluster_id)
    return await service.lws_status(cluster_id)


@router.get(
    "/clusters/{cluster_id}/kubernetes-version",
    summary="Check a cluster's reachability and Kubernetes version against the stack minimum.",
    description=(
        "Probe the cluster's Kubernetes API for reachability and its server version, and compare it "
        "with the minimum Kubernetes version pinned by the Lens stack profile."
    ),
    operation_id="get_cluster_kubernetes_version",
)
async def read_cluster_kubernetes_version(cluster_id: str) -> dict:
    from llm_d_lens.hardware.version import server_kubernetes_version  # noqa: PLC0415
    from llm_d_lens.versions import k8s_version_supports, min_k8s_version  # noqa: PLC0415

    registry.require_cluster(cluster_id)
    minimum = min_k8s_version()
    result = await server_kubernetes_version(cluster_id)
    # ``reachable`` means the API answered with a usable (or authenticated but
    # denied) response. An invalid credential, a timeout, an unreachable API
    # and a blocked egress target are all hard blocks for the wizard.
    reachable = result.reason in ("ok", "forbidden")
    payload: dict[str, Any] = {
        "reachable": reachable,
        "version": None,
        "min_k8s_version": minimum,
        "supported": None,
        "reason": result.reason,
        "message": result.message,
        "kubeconfig_namespace": registry.cluster_kubeconfig_namespace(cluster_id),
    }
    if result.version is not None:
        version = f"{result.version[0]}.{result.version[1]}"
        payload["version"] = version
        payload["supported"] = k8s_version_supports(version)
    if result.egress_reason is not None:
        payload["egress_reason"] = result.egress_reason
    return payload


@router.put(
    "/clusters/{cluster_id}/hf-token-secret",
    response_model=HfTokenSecretRef,
    summary="Rotate the HF_TOKEN Kubernetes Secret of a Lens-managed cluster.",
    description=(
        "Rotate the HF_TOKEN Kubernetes Secret of a Lens-managed cluster. Use this from the Edit cluster drawer "
        "when the Hugging Face token changed. Omit namespace and name to rewrite the Secret the cluster already "
        "references; supply them to point the cluster at a different Secret, which is created when absent. "
        "Namespace-local copies that Deploy and Model Cache derive are refreshed on the next deployment or "
        "download, so already-running workloads keep the previous token until they are recreated."
    ),
    operation_id="update_cluster_hf_token_secret",
)
async def update_hf_token_secret(
    cluster_id: str,
    payload: HfTokenSecretUpdateRequest,
    request: Request = None,
) -> HfTokenSecretRef:
    """Rotate the cluster-level HF_TOKEN Secret (Edit cluster drawer)."""
    cluster = registry.require_cluster(cluster_id)
    require_cluster_or_owner_access(current_principal(request), cluster.id, cluster.owner_user_id)
    try:
        ref = await service.update_hf_token_secret(
            cluster, payload.token, namespace=payload.namespace, name=payload.name
        )
    except FileNotFoundError as error:
        raise ClusterOverviewError(str(error), status_code=503, code="kubectl_unavailable") from error
    except TimeoutError as error:
        raise ClusterOverviewError(str(error), status_code=504, code="kubectl_timeout") from error
    return HfTokenSecretRef(**ref)


def _require_cluster_delete_access(principal: Principal | None, cluster: registry.Cluster) -> None:
    """Enforce ownership/cluster reachability plus scoped ``cluster:cluster:delete`` RBAC."""
    require_cluster_or_owner_access(principal, cluster.id, cluster.owner_user_id)
    if principal is not None and (principal.bindings or not get_auth_settings().disabled):
        if cluster.owner_user_id is not None and principal.user_id == cluster.owner_user_id:
            allowed = authorize(principal, "cluster:cluster:delete").allowed
        else:
            allowed = authorize(principal, "cluster:cluster:delete", target_cluster_id=cluster.id).allowed
        if not allowed:
            raise ForbiddenError("permission denied")


@router.get(
    "/clusters/{cluster_id}/deletion-preview",
    response_model=ClusterDeletionPreviewResponse,
    summary="Preview the resources a cluster deletion would clean up.",
    description=(
        "Preview the resources a cluster deletion would clean up. Returns the deployments that option 1 would "
        "clean, the Lens namespace option 2 would delete, the Gateway namespace option 4 would clean and delete "
        "when Lens created it, the CRDs Lens can prove it installed for option 3 with candidates it leaves "
        "undeleted and why, the model services that lose this cluster's providers, and the warnings for risky "
        "option combinations. deleteGatewayNamespace cleans Lens-owned resources in the Gateway namespace and "
        "deletes a Lens-created Gateway namespace; it is a no-op when it equals the Lens namespace. CRD ownership "
        "uses persisted proofs plus a best-effort read of Helm release metadata. All options default to false, "
        "matching the unchecked confirmation checkboxes."
    ),
    operation_id="preview_cluster_deletion",
)
async def preview_cluster_deletion(
    cluster_id: str,
    request: Request = None,
    clean_deployments: Annotated[bool, Query(alias="cleanDeployments")] = False,
    delete_lens_namespace: Annotated[bool, Query(alias="deleteLensNamespace")] = False,
    delete_gateway_namespace: Annotated[bool, Query(alias="deleteGatewayNamespace")] = False,
    delete_crds: Annotated[bool, Query(alias="deleteCrds")] = False,
) -> ClusterDeletionPreviewResponse:
    cluster = registry.require_cluster(cluster_id)
    _require_cluster_delete_access(current_principal(request), cluster)
    return ClusterDeletionPreviewResponse.model_validate(
        await service.deletion_preview(
            cluster,
            clean_deployments=clean_deployments,
            delete_lens_namespace=delete_lens_namespace,
            delete_gateway_namespace=delete_gateway_namespace,
            delete_crds=delete_crds,
        )
    )


@router.post(
    "/clusters/{cluster_id}/cleanup",
    status_code=204,
    summary="Clean up a cluster's Kubernetes resources without deleting its Lens record.",
    description=(
        "Clean up a cluster's Gateway namespace, HF_TOKEN Secret resources and Storage resources in place. "
        "Accepts an optional temporary Orchestration administrator kubeconfig (multipart `file`) for identities "
        "that cannot enumerate every namespaced kind. Discovery and every list run before any deletion; a kind that "
        "cannot be listed returns 409 cleanup_permission_denied and deletes no namespace. The credential is validated "
        "against the outbound policy, used only for this request, and never stored or logged. The cluster record "
        "is retained; call DELETE /clusters/{id} afterwards to remove it."
    ),
    operation_id="cleanup_cluster",
)
async def cleanup_cluster(
    cluster_id: str,
    request: Request,
    file: Annotated[UploadFile | None, File()] = None,
) -> Response:
    """Run namespace cleanup with the stored or a temporary admin kubeconfig."""
    cluster = registry.require_cluster(cluster_id)
    _require_cluster_delete_access(current_principal(request), cluster)
    if file is None:
        await _run_cluster_cleanup(cluster.id, None)
        return Response(status_code=204)

    raw = await file.read()
    try:
        kubeconfig_text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ClusterOverviewError(
            "Kubeconfig must be UTF-8 text", status_code=400, code="invalid_kubeconfig"
        ) from error
    if not kubeconfig_text.strip():
        raise ClusterOverviewError("A kubeconfig file is empty", status_code=400, code="invalid_kubeconfig")
    try:
        validate_kubeconfig_egress(kubeconfig_text)
    except EgressBlockedError as error:
        raise _egress_blocked(error) from None

    with tempfile.TemporaryDirectory(prefix="lens-cleanup-kubeconfig-") as directory:
        temporary = Path(directory)
        temporary.chmod(0o700)
        kubeconfig_path = temporary / "kubeconfig.yaml"
        kubeconfig_path.write_text(kubeconfig_text, encoding="utf-8")
        kubeconfig_path.chmod(0o600)
        runner = ScopedCommandRunner({"KUBECONFIG": str(kubeconfig_path)})
        await _run_cluster_cleanup(cluster.id, runner)
    return Response(status_code=204)


async def _run_cluster_cleanup(cluster_id: str, runner: ScopedCommandRunner | None) -> None:
    try:
        await service.cleanup_cluster(cluster_id, runner=runner)
    except ClusterOverviewError:
        raise
    except FileNotFoundError as error:
        raise ClusterOverviewError(str(error), status_code=503, code="kubectl_unavailable") from error
    except TimeoutError as error:
        raise ClusterOverviewError(str(error), status_code=504, code="kubectl_timeout") from error


@router.delete(
    "/clusters/{cluster_id}",
    status_code=204,
    summary="Delete a Lens-managed cluster record and clean up related state.",
    description=(
        "Delete a Lens-managed cluster record and clean up only the four independent options: "
        "cleanDeployments cleans deployment resources in deployment pool namespaces (the namespaces, their RBAC and "
        "markers are kept), deleteLensNamespace deletes the lens namespace and all components inside it, "
        "deleteGatewayNamespace cleans Lens-owned resources in a separate Gateway namespace and deletes a "
        "Lens-created Gateway namespace (no-op when it equals the Lens namespace), and "
        "deleteCrds deletes only CRDs Lens can prove it installed. All options default to false. Deployment pool "
        "namespaces lens-deploy-* are never deleted. If Orchestration administrator-only resources cannot be deleted "
        "by the stored kubeconfig, returns 409 cluster_admin_cleanup_required with one idempotent administrator "
        "script and ConfigMap marker verification metadata; re-calling DELETE with the same options after running "
        "the script verifies the marker or resource absence and removes the cluster record. Returns 502 "
        "cluster_gateway_cleanup_failed with an offline cleanup script when the cluster is unreachable or fails "
        "with a non-permission error. Pass confirmAdminCleanup=true only when cleanup was completed out-of-band "
        "without a readable verification marker or when the cluster is permanently unreachable (the Storage volume "
        "guard remains enforced). Protected system namespaces, other Lens installations' Leases/resources, "
        "existing-secret:* Secrets, and shared/existing namespaces are never touched."
    ),
    operation_id="delete_cluster",
)
async def delete_cluster(
    cluster_id: str,
    request: Request = None,
    confirm_admin_cleanup: Annotated[
        bool,
        Query(
            alias="confirmAdminCleanup",
            description=(
                "Confirm that Orchestration administrator cleanup was completed out-of-band when the cleanup marker "
                "cannot be verified or the cluster is unreachable."
            ),
        ),
    ] = False,
    clean_deployments: Annotated[
        bool,
        Query(
            alias="cleanDeployments",
            description=(
                "Clean deployment resources in deployment pool namespaces. The namespaces, their authorization and "
                "claim markers are kept; only resources this Lens instance owns are touched."
            ),
        ),
    ] = False,
    delete_lens_namespace: Annotated[
        bool,
        Query(
            alias="deleteLensNamespace",
            description="Delete the lens namespace and every component inside it.",
        ),
    ] = False,
    delete_gateway_namespace: Annotated[
        bool,
        Query(
            alias="deleteGatewayNamespace",
            description=(
                "Clean Lens-owned resources in the separate Gateway namespace and delete it when Lens created "
                "it. No-op when the Gateway namespace equals the Lens namespace."
            ),
        ),
    ] = False,
    delete_crds: Annotated[
        bool,
        Query(
            alias="deleteCrds",
            description=(
                "Delete cluster-scoped CRDs Lens can prove it installed. CRDs that already existed at detection "
                "time (skipped-existing) are never deleted."
            ),
        ),
    ] = False,
    discard: Annotated[
        bool,
        Query(
            alias="discard",
            description=(
                "Draft-cancel path: run the direct per-cluster cleanup, then always remove the draft record. "
                "Administrator-only leftovers are returned instead of blocking with 409 so the draft stops "
                "holding its Lens namespace."
            ),
        ),
    ] = False,
) -> Response:
    cluster = registry.require_cluster(cluster_id)
    principal = current_principal(request)
    _require_cluster_delete_access(principal, cluster)
    try:
        result = await service.delete_cluster(
            cluster_id,
            confirm_admin_cleanup=confirm_admin_cleanup,
            clean_deployments=clean_deployments,
            delete_lens_namespace=delete_lens_namespace,
            delete_gateway_namespace=delete_gateway_namespace,
            delete_crds=delete_crds,
            discard=discard,
            actor_user_id=principal.user_id if principal is not None and principal.user_id != "system" else None,
            actor_username=principal.username if principal is not None else "",
        )
    except ClusterOverviewError:
        raise
    _invalidate_cluster_monitoring_caches(cluster_id)
    if discard and isinstance(result, Mapping):
        return JSONResponse(status_code=200, content=result)
    return Response(status_code=204)


@router.get(
    "/session",
    response_model=ClusterSessionResponse,
    summary="Get or create the active Lens session metadata for a cluster id.",
    description=(
        "Get or create the active Lens session metadata for a cluster id. "
        "Use this when another API requires a cluster session id instead of a cluster id."
    ),
    operation_id="get_cluster_session",
)
async def cluster_session(
    cluster_id: str = Query(..., alias="clusterId", min_length=1, max_length=128),
) -> ClusterSessionResponse:
    cluster, session = service.get_cluster_session(cluster_id)
    return ClusterSessionResponse(cluster=_record(cluster, ready=True), session_id=session.id)


@router.get(
    "/overview",
    response_model=OverviewResponse,
    summary=(
        "Get the live Kubernetes overview for a Lens-managed cluster, including node, GPU, cached image, and "
        "component health summaries."
    ),
    description=(
        "Get the live Kubernetes overview for a Lens-managed cluster, including node, GPU, cached container image, "
        "and component health summaries. Each worker node reports cachedImages from its Kubernetes node status; "
        "clients can use images shared by eligible workers to avoid an image pull at deployment time. "
        "Set includeTelemetry=false for resource planning without monitoring, metrics-server, "
        "Prometheus or disk probes."
    ),
    operation_id="get_cluster_overview",
)
async def overview(
    cluster_id: str = Query(..., alias="clusterId", min_length=1, max_length=128),
    include_telemetry: bool = Query(True, alias="includeTelemetry"),
) -> OverviewResponse:
    cluster = registry.require_cluster(cluster_id)
    try:
        kubernetes = await service.build_overview(cluster, include_telemetry=include_telemetry)
    except ClusterOverviewError:
        raise
    except FileNotFoundError as error:
        raise ClusterOverviewError(str(error), status_code=503, code="kubectl_unavailable") from error
    except TimeoutError as error:
        raise ClusterOverviewError(str(error), status_code=504, code="kubectl_timeout") from error
    # ``build_overview`` already issued successful Kubernetes reads against this
    # cluster, so it is reachable. A second ``/readyz`` probe here only added
    # latency to a request the Configure-deployment cluster field waits on.
    return OverviewResponse(
        cluster=_record(cluster, ready=True),
        fetched_at=datetime.now(UTC).isoformat(),
        kubernetes=KubernetesSummary.model_validate(kubernetes),
    )


@router.get(
    "/clusters/{cluster_id}/topology",
    response_model=TopologyResponse,
    summary="Get the PCIe-root topology of a cluster and which roots are entirely free.",
    description=(
        "Group the cluster's DRA devices into PCIe roots per node. A tensor-parallel group needs whole roots, "
        "so free capacity is reported per root (all GPUs unallocated and, for hardware with RDMA NICs, the NIC "
        "available) rather than as a GPU total. Hardware without topology support returns 409 topology_unsupported."
    ),
    operation_id="get_cluster_topology",
)
async def cluster_topology(cluster_id: str, request: Request) -> TopologyResponse:
    require_cluster_access(current_principal(request), cluster_id)
    return TopologyResponse.model_validate(await service.get_topology(registry.require_cluster(cluster_id)))


@router.post(
    "/clusters/{cluster_id}/placement/probe",
    response_model=PlacementProbeResponse,
    summary="Check whether prefill/decode style roles can be placed on whole free PCIe roots now.",
    description=(
        "Each replica of each role takes tensorParallelSize / gpusPerRoot whole free roots on one node. Roles can "
        "be required to use different nodes. The answer is advisory: capacity can change before the deployment is "
        "created. Returns the pods per node for each role, or the reasons it does not fit."
    ),
    operation_id="probe_cluster_placement",
)
async def probe_placement(cluster_id: str, payload: PlacementProbeRequest, request: Request) -> PlacementProbeResponse:
    require_cluster_access(current_principal(request), cluster_id)
    roles = [role.model_dump(by_alias=True) for role in payload.roles]
    plan = await service.probe_placement(
        registry.require_cluster(cluster_id),
        roles,
        role_nodes_disjoint=payload.role_nodes_disjoint,
        exclude_nodes=tuple(payload.exclude_nodes),
    )
    return PlacementProbeResponse.model_validate(plan)


@router.get(
    "/model-secrets",
    summary=(
        "List model-related secrets visible to a cluster, including whether host-managed Hugging Face credentials "
        "are available."
    ),
    description=(
        "List model-related secrets visible to a cluster, including whether host-managed Hugging Face credentials "
        "are available."
    ),
    operation_id="list_cluster_model_secrets",
)
async def model_secrets(
    cluster_id: str = Query(..., alias="clusterId", min_length=1, max_length=128),
) -> dict[str, object]:
    cluster = registry.require_cluster(cluster_id)
    items, warnings = await service.list_model_secrets(cluster)
    return {
        "hostManagedAvailable": (Path.home() / ".cache" / "huggingface" / "token").is_file(),
        "items": items,
        "partial": bool(warnings),
        "warnings": warnings,
    }


async def _apply_node_maintenance(
    cluster_id: str, payload: NodeMaintenanceRequest, *, disabled: bool
) -> NodeMaintenanceResponse:
    cluster = registry.require_cluster(cluster_id)
    try:
        items = await service.set_node_maintenance(cluster, payload.names, disabled=disabled)
    except ClusterOverviewError:
        raise
    except FileNotFoundError as error:
        raise ClusterOverviewError(str(error), status_code=503, code="kubectl_unavailable") from error
    except TimeoutError as error:
        raise ClusterOverviewError(str(error), status_code=504, code="kubectl_timeout") from error
    return NodeMaintenanceResponse(items=items)


@router.post(
    "/clusters/{cluster_id}/nodes/cordon",
    response_model=NodeMaintenanceResponse,
    summary="Mark one or more cluster worker nodes unschedulable so new pods stop landing there.",
    description=(
        "Mark one or more cluster worker nodes unschedulable so new pods stop landing there. "
        "Use this for maintenance windows or targeted isolation."
    ),
    operation_id="cordon_cluster_nodes",
)
async def cordon_nodes(cluster_id: str, payload: NodeMaintenanceRequest) -> NodeMaintenanceResponse:
    """Enter maintenance mode: mark the given worker nodes unschedulable.

    This only stops *new* Pods from being scheduled onto these nodes; Pods
    already running there keep running (no eviction/drain is performed).
    """
    return await _apply_node_maintenance(cluster_id, payload, disabled=True)


@router.post(
    "/clusters/{cluster_id}/nodes/uncordon",
    response_model=NodeMaintenanceResponse,
    summary="Mark one or more cluster worker nodes schedulable again.",
    description=(
        "Mark one or more cluster worker nodes schedulable again. "
        "Use this to return previously cordoned nodes to normal service."
    ),
    operation_id="uncordon_cluster_nodes",
)
async def uncordon_nodes(cluster_id: str, payload: NodeMaintenanceRequest) -> NodeMaintenanceResponse:
    """Exit maintenance mode: mark the given worker nodes schedulable again."""
    return await _apply_node_maintenance(cluster_id, payload, disabled=False)


@legacy_router.get("/sessions/{session_id}")
async def get_overview_session(session_id: str) -> dict[str, object]:
    try:
        session = sessions.require_active_session(session_id)
    except ValueError:
        raise _inactive() from None
    return {
        "id": session.id,
        "serverId": session.server_id,
        "createdAt": session.created_at,
        "status": "connected",
    }


@legacy_router.post("/sessions/{session_id}/disconnect", status_code=204)
async def disconnect(session_id: str) -> Response:
    if not sessions.close_session(session_id):
        raise _inactive()
    return Response(status_code=204)
