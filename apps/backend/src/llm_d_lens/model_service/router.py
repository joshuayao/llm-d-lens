"""HTTP API for the model service domain.

Three surfaces:
- user (self-scoped): tokens, visible models, own usage
- admin: routing groups/members, usage reports
- internal: Edge Envoy ext_authz authorize + usage recording

Design reference: docs/design/model-service-design.md#6-domain-model
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import os
import re
from contextlib import suppress
from contextvars import ContextVar
from datetime import datetime, timedelta
from typing import Annotated, Any

import pydantic_core
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from llm_d_lens.api.problems import problem
from llm_d_lens.auth.access import (
    current_principal,
    effective_cluster_filter,
    filter_by_cluster,
    owner_for_create,
    require_cluster_access,
    resource_readable,
    visible_cluster_ids,
)
from llm_d_lens.auth.contracts import Principal, ResourceRef
from llm_d_lens.auth.policy import authorize
from llm_d_lens.cluster.registry import (
    cluster_ids_for_gateway_uid,
    cluster_ids_for_legacy_authz_id,
    extract_url_host,
    gateway_lock,
)
from llm_d_lens.core.exceptions import ForbiddenError
from llm_d_lens.db.dao.base import read_only_scope
from llm_d_lens.deploy.usage import register_usage_probe
from llm_d_lens.model_service.contracts import (
    AuthorizeRequest,
    AuthorizeResult,
    GroupCreateRequest,
    GroupPublishRequest,
    GroupStatusRequest,
    GroupUpdateRequest,
    MemberCreateRequest,
    MemberUpdateRequest,
    ModelGrantRequest,
    ProvidersStatusRequest,
    TokenCreateRequest,
    TrafficUpdateRequest,
    UsageRecordRequest,
)
from llm_d_lens.model_service.gateway_contracts import (
    ClusterGatewayRequest,
    ComponentLogsRequest,
    ComponentScaleRequest,
    GatewayReconcileRequest,
    GatewayRemediationMode,
    GatewayRemediationRequest,
    GatewayRemediationVerifyRequest,
    GatewayStreamRequest,
    IppConfigRequest,
)
from llm_d_lens.model_service.gateway_ops import (
    GatewayAdminHandoffRequired,
    GatewayClusterNotFoundError,
    GatewayOpsError,
    GatewayOpsService,
    GatewayUnauthenticatedError,
    GatewayValidationError,
    local_public_ip,
)
from llm_d_lens.model_service.service import (
    ModelService,
    ModelServiceConflictError,
    ModelServiceNotFoundError,
    ModelServiceUnauthorizedError,
    default_service,
)
from llm_d_lens.model_service.targets import execution_name
from llm_d_lens.model_service.usage_sync import GatewayUsageSync

logger = logging.getLogger(__name__)
_service = default_service()
_gateway_ops = GatewayOpsService()


def _deployment_usage_reason(execution_id: str) -> str | None:
    """Keep published deployment records and workloads available until unpublished."""
    for member in _service.list_members():
        if member.execution_id == execution_id:
            return f"deployment is published in model service {member.group_id}; unpublish it first"
    return None


register_usage_probe("model-service", _deployment_usage_reason)

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _stream_gateway_operation(run) -> StreamingResponse:
    """Run ``run(on_log)`` in the background and relay its log lines + final
    operation payload as Server-Sent Events (``log``/``complete``/``error``)."""

    async def events():
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()

        async def on_log(message: str) -> None:
            await queue.put({"event": "log", "data": {"message": message}})

        async def worker() -> None:
            try:
                operation = await run(on_log)
                await queue.put({"event": "complete", "data": operation.api_payload()})
            except Exception:  # noqa: BLE001 - relay as an SSE error event
                logger.exception("gateway operation stream failed")
                await queue.put({"event": "error", "data": {"message": "Operation failed unexpectedly."}})

        task = asyncio.create_task(worker())
        try:
            while True:
                item = await queue.get()
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
                if item["event"] in {"complete", "error"}:
                    break
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(events(), media_type="text/event-stream", headers=_SSE_HEADERS)


router = APIRouter(prefix="/api/v1/model-service", tags=["model-service"])
admin_router = APIRouter(prefix="/api/v1/model-service/admin", tags=["model-service-admin"])
internal_router = APIRouter(prefix="/api/v1/internal/model-gateway", tags=["model-service-internal"])
#: OpenAI-compatible public surface served to model tokens (Edge forwards /v1/*).
public_router = APIRouter(tags=["model-service-public"])


def _user_id(request: Request | None) -> str:
    principal = current_principal(request)
    if principal is None or principal.user_id == "system":
        raise HTTPException(status_code=401, detail="authentication required")
    return principal.user_id


def _request_token(request: Request) -> str:
    """Read a model token from ``Authorization: Bearer`` or ``x-api-key``."""
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return request.headers.get("x-api-key", "").strip()


async def _reconcile_clusters(cluster_ids: list[str]) -> None:
    """Auto-sync the shared Gateway and model routes after member changes."""
    for cluster_id in sorted(set(cluster_ids)):
        await _gateway_ops.reconcile_cluster(cluster_id)


async def _schedule_or_handoff_reconcile(
    cluster_id: str, background: BackgroundTasks, *, actor: str | None
) -> dict[str, Any]:
    """Schedule background sync on Admin clusters, or run sync handoff on Non-Admin clusters."""
    _gateway_ops._invalidate_capability_cache(cluster_id)
    caps = await _gateway_ops.probe_capabilities(cluster_id, refresh=True)
    if caps.can_reconcile_routes:
        background.add_task(_reconcile_clusters, [cluster_id])
        return {}
    try:
        operation = await _gateway_ops.reconcile_cluster(cluster_id, actor=actor)
    except (GatewayOpsError, OSError, ValueError):
        logger.exception("Non-Admin post-create reconciliation handoff failed for cluster %s", cluster_id)
        return {}
    handoff = _gateway_ops.handoff_from_operation(operation)
    if handoff is not None:
        return {"reconcileStatus": "admin_handoff_required", "handoff": handoff}
    return {}


async def _apply_publication_change(
    cluster_ids: list[str], *, actor: str | None
) -> tuple[Response | None, dict[str, Any] | None]:
    handoff: dict[str, Any] | None = None
    try:
        for cluster_id in sorted(set(cluster_ids)):
            _gateway_ops._invalidate_capability_cache(cluster_id)
            operation = await _gateway_ops.reconcile_cluster(cluster_id, actor=actor)
            op_handoff = _gateway_ops.handoff_from_operation(operation)
            if op_handoff is not None:
                handoff = op_handoff
                continue
            if operation.status != "succeeded":
                raise GatewayOpsError(operation.message)
    except (GatewayOpsError, OSError, ValueError):
        logger.exception("publication state saved but Gateway reconciliation failed for %s", cluster_ids)
        return (
            problem(
                502,
                "State saved; Gateway reconciliation failed",
                "The requested state was saved, but routing could not be updated. Reload and use Reconcile to retry.",
                "model_publication_apply_failed",
            ),
            None,
        )
    return None, handoff


def _require_cluster_permissions(
    principal: Principal | None,
    cluster_id: str,
    permissions: tuple[str, ...],
    *,
    always_enforce: bool = False,
) -> None:
    require_cluster_access(principal, cluster_id)
    if principal is None:
        return
    if not always_enforce and not principal.role_permissions:
        return
    resource = ResourceRef(resource_type="cluster", resource_id=cluster_id, cluster_id=cluster_id)
    if not any(authorize(principal, permission, resource=resource).allowed for permission in permissions):
        raise ForbiddenError(f"permission denied: {' or '.join(permissions)}")


def _handle_remediation_error(error: GatewayOpsError) -> Response:
    if isinstance(error, GatewayClusterNotFoundError):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, GatewayValidationError):
        return problem(400, "Invalid remediation request", str(error), "model_gateway_remediation_invalid")
    if isinstance(error, GatewayUnauthenticatedError):
        return problem(401, "Cluster authentication failed", str(error), "cluster_unauthenticated")
    logger.warning("Gateway remediation failed: %s", error)
    return problem(
        502,
        "Gateway remediation failed",
        "Gateway remediation could not be completed. Check cluster connectivity and retry.",
        "model_gateway_remediation_failed",
        expose_detail=True,
    )


# --- user: tokens ------------------------------------------------------------


@router.get(
    "/tokens",
    summary="List the caller's active model access tokens (never plaintext).",
    description="List the caller's active model access tokens. Plaintext token values are never returned.",
    operation_id="list_model_service_tokens",
)
async def list_tokens(request: Request) -> dict:
    user_id = _user_id(request)
    tokens = await asyncio.to_thread(_service.tokens.list_for_user, user_id, include_revoked=False)
    return {"items": [token.api_payload() for token in tokens]}


@router.post("/tokens", status_code=201, summary="Create a model access token; plaintext returned once.")
async def create_token(request: Request, body: TokenCreateRequest) -> dict:
    user_id = _user_id(request)
    token, raw = await asyncio.to_thread(_service.tokens.create, user_id, name=body.name)
    payload = token.api_payload()
    payload["token"] = raw
    logger.info("event=model_token_created user_id=%s token_id=%s", user_id, token.id)
    return payload


@router.post("/tokens/regenerate", summary="Revoke the active token(s) and issue a new one.")
async def regenerate_token(request: Request, body: TokenCreateRequest | None = None) -> dict:
    user_id = _user_id(request)
    name = body.name if body is not None else "default"
    token, raw = await asyncio.to_thread(_service.tokens.regenerate, user_id, name=name)
    payload = token.api_payload()
    payload["token"] = raw
    logger.info("event=model_token_regenerated user_id=%s token_id=%s", user_id, token.id)
    return payload


@router.delete(
    "/tokens/{token_id}",
    status_code=204,
    summary="Revoke a model access token.",
    description="Revoke one model access token owned by the caller. Missing or foreign tokens return 404.",
    operation_id="revoke_model_service_token",
)
async def revoke_token(token_id: str, request: Request) -> Response:
    user_id = _user_id(request)
    if not await asyncio.to_thread(_service.tokens.revoke, user_id, token_id):
        raise HTTPException(status_code=404, detail=f"token not found: {token_id}")
    logger.info("event=model_token_revoked user_id=%s token_id=%s", user_id, token_id)
    return Response(status_code=204)


# --- user: models + usage ----------------------------------------------------


@router.get(
    "/models",
    summary="List the model names the caller may call.",
    description="Return active services with positive-weight online providers. Consumers need inference permission "
    "in the model's cluster and a user/group grant on the model service. Operators retain non-self-scoped inference "
    "access in their binding's cluster scope. Deployment grants do not confer access. "
    "Includes the cluster display name.",
    operation_id="list_model_service_models",
)
async def list_models(request: Request) -> dict:
    user_id = _user_id(request)
    return {"items": await asyncio.to_thread(_service.list_model_entries_for_user, user_id)}


@router.get(
    "/connection",
    summary="Gateway connection info for clients (per cluster).",
    description=(
        "Return per-cluster Gateway base URLs for clients. Use after publishing a Model Service to give the user "
        "the callable endpoint; deployment readiness alone does not establish this route."
    ),
    operation_id="get_model_service_connection",
)
async def model_service_connection(request: Request) -> dict:
    """Per-cluster Gateway base URLs a client copies into its OpenAI client.

    Each cluster runs its own shared Gateway with its own address, so callers get
    one connection per cluster they can access. ``LENS_MODEL_GATEWAY_PUBLIC_URL``,
    when set, is a single externally reachable override that applies to every cluster.
    """
    global_url = os.environ.get("LENS_MODEL_GATEWAY_PUBLIC_URL", "").strip()
    allowed = visible_cluster_ids(current_principal(request))
    host_header = (request.headers.get("host") or "").split(":")[0]
    public_host = (
        os.environ.get("LENS_PUBLIC_HOST", "").strip()
        or local_public_ip()
        or host_header
        or (request.url.hostname or "")
    )
    status = await _gateway_ops.status()
    visible_clusters = [cluster for cluster in status.clusters if allowed is None or cluster.cluster_id in allowed]

    async def connection_for(cluster) -> dict:
        base_url, reachable = await _gateway_ops.reachable_gateway_base_url(
            cluster,
            public_host=public_host,
            global_url=global_url or None,
        )
        try:
            base_host = extract_url_host(base_url) if base_url else None
        except ValueError:
            base_host = None
        try:
            public_host_label = extract_url_host(cluster.gateway_public_url)
        except ValueError:
            public_host_label = None
        address = (
            base_host
            or public_host_label
            or cluster.gateway_address
            or (cluster.gateway_node_address if cluster.gateway_port else None)
        )
        return {
            "clusterId": cluster.cluster_id,
            "clusterName": cluster.cluster_name,
            "provider": cluster.gateway_provider,
            "gatewayName": cluster.gateway_name,
            "address": address,
            "publicUrl": cluster.gateway_public_url,
            "port": cluster.gateway_port,
            "baseUrl": base_url,
            "ready": (
                bool(cluster.gateway_ready)
                and reachable
                and not cluster.gateway_repair_required
                and (cluster.authz_state in (None, "matches"))
            ),
            "reconcileStatus": cluster.reconcile_status,
            "accessMode": cluster.access_mode,
            "authzState": cluster.authz_state,
            "gatewayRepairRequired": cluster.gateway_repair_required,
            "canReadAuthzPolicy": cluster.can_read_authz_policy,
        }

    # Probe clusters concurrently so /connection latency is the slowest single
    # cluster (bounded per cluster), not the sum across every cluster.
    clusters = list(await asyncio.gather(*(connection_for(cluster) for cluster in visible_clusters)))
    return {"baseUrl": global_url, "clusters": clusters}


@public_router.get(
    "/v1/models",
    summary="OpenAI-compatible model list for a model token.",
    description="Validate the model token and list callable active services with positive-weight online providers. "
    "Consumers require inference cluster scope plus a model-service user/group grant; non-self-scoped operators "
    "retain inference access in scope. Uses the same entitlement rule as Gateway authorization.",
)
async def public_list_models(request: Request) -> Response:
    """OpenAI ``GET /v1/models`` served by the control plane (decision D13).

    Edge Envoy routes ``/v1/models`` to Python; the token is validated here and
    the response lists only the model names this token may call (the same
    visibility rule as ext_authz).
    """
    token = _request_token(request)
    if not token:
        return problem(401, "Invalid token", "token is missing, expired or revoked", "token_invalid")
    client_ip = request.client.host if request.client else None
    groups = await asyncio.to_thread(_service.list_models_for_token, token, ip=client_ip)
    if groups is None:
        return problem(401, "Invalid token", "token is missing, expired or revoked", "token_invalid")
    data = [
        {
            "id": group.name,
            "object": "model",
            "created": int(group.created_at.timestamp()),
            "owned_by": "lens",
        }
        for group in groups
    ]
    return JSONResponse({"object": "list", "data": data})


@router.get(
    "/usage/records",
    summary="List the caller's recent usage records.",
    description="List the caller's recent model inference usage records, newest first, with limit and offset.",
    operation_id="list_model_service_usage_records",
)
async def usage_records(request: Request, limit: int = 100, offset: int = 0) -> dict:
    user_id = _user_id(request)
    records = await asyncio.to_thread(
        _service.usage.list_for_user, user_id, limit=min(max(limit, 1), 500), offset=max(offset, 0)
    )
    return {"items": [record.api_payload() for record in records]}


@router.get(
    "/usage/timeseries",
    summary="Daily token totals for the caller.",
    description="Return daily token totals for the caller over the requested number of days.",
    operation_id="get_model_service_usage_timeseries",
)
async def usage_timeseries(request: Request, days: int = 30) -> dict:
    user_id = _user_id(request)
    since = datetime.now(tz=None) - timedelta(days=max(1, min(days, 365)))
    records = await asyncio.to_thread(
        _service.usage.list_for_user, user_id, since=since.replace(tzinfo=None), limit=10000
    )
    return {"items": _daily_totals(records)}


def _daily_totals(records) -> list[dict]:
    buckets: dict[str, dict] = {}
    for record in records:
        day = record.created_at.date().isoformat()
        bucket = buckets.setdefault(
            day,
            {
                "date": day,
                "requests": 0,
                "inputTokens": 0,
                "cachedInputTokens": 0,
                "cacheWriteTokens": 0,
                "outputTokens": 0,
            },
        )
        bucket["requests"] += 1
        bucket["inputTokens"] += record.input_tokens
        bucket["cachedInputTokens"] += record.cached_input_tokens
        bucket["cacheWriteTokens"] += record.cache_write_tokens
        bucket["outputTokens"] += record.output_tokens
    return [buckets[key] for key in sorted(buckets)]


# --- admin: groups / members / usage -----------------------------------------


@admin_router.get(
    "/groups",
    summary="List model routing groups in the caller's cluster scope.",
    description=(
        "List public Model Services visible in the caller's cluster scope. Use this before publishing to check "
        "whether the desired public model name already exists."
    ),
    operation_id="list_model_service_groups",
)
async def admin_list_groups(request: Request) -> dict:
    principal = current_principal(request)
    all_groups = await asyncio.to_thread(_service.list_groups)
    groups = [
        group
        for group in all_groups
        if resource_readable(
            principal,
            permission="model-service:group:read",
            resource_type="cluster",
            resource_id=group.cluster_id or "",
            cluster_id=group.cluster_id,
        )
    ]
    return {"items": [group.api_payload() for group in groups]}


@admin_router.post(
    "/groups",
    status_code=201,
    summary="Create a model service with an optional ready deployment.",
    description="Create a cluster-scoped public model name. With executionId, derive the deployment model names "
    "server-side and create the service and first member in one transaction, then schedule gateway reconciliation. "
    "Combined creation requires group and member management permissions in the deployment's cluster. "
    "Returns the created group (201); inaccessible clusters or missing permissions return 403, "
    "missing deployment targets return 404, and duplicate names, non-ready providers or cluster mismatch return 409. "
    "Without executionId, retains standalone group creation.",
    operation_id="create_model_service_group",
)
async def admin_create_group(request: Request, body: GroupCreateRequest, background: BackgroundTasks) -> dict:
    try:
        principal = current_principal(request)
        group = await asyncio.to_thread(
            _service.create_group, body, created_by=owner_for_create(principal), principal=principal
        )
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model group conflict", str(error), "model_group_conflict")
    payload = group.api_payload()
    if body.execution_id is not None and group.cluster_id:
        payload.update(
            await _schedule_or_handoff_reconcile(group.cluster_id, background, actor=owner_for_create(principal))
        )
    return payload


@admin_router.post(
    "/groups/publish",
    status_code=201,
    summary="Publish a ready deployment as a new public model name.",
    description=(
        "Publish a ready deployment as a new public Model Service: a cluster-scoped public model name "
        "plus its first Gateway provider. This is the publishing step, not deployment; deployment "
        "readiness alone does not create a Model Service. Use list_publishable_deployments to choose "
        "the execution, then verify with get_model_service_group. Requires model-service:member:manage "
        "in the deployment's cluster. Returns 409 for duplicate names, non-ready providers or cluster mismatch."
    ),
    operation_id="publish_model_service",
)
async def admin_publish_group(request: Request, body: GroupPublishRequest, background: BackgroundTasks) -> dict:
    try:
        principal = current_principal(request)
        group = await asyncio.to_thread(
            _service.publish_group, body, created_by=owner_for_create(principal), principal=principal
        )
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model group conflict", str(error), "model_group_conflict")
    payload = group.api_payload()
    if group.cluster_id:
        payload.update(
            await _schedule_or_handoff_reconcile(group.cluster_id, background, actor=owner_for_create(principal))
        )
    return payload


@admin_router.get(
    "/groups/{group_id}",
    summary="Get a model routing group with cluster-scoped read permission.",
    description=(
        "Return one Model Service's public name, providers and status. Use after publish_model_service or "
        "create_model_service_member to verify that publication and its provider are present."
    ),
    operation_id="get_model_service_group",
)
async def admin_get_group(group_id: str, request: Request) -> dict:
    group = await asyncio.to_thread(
        _service.require_group_access, group_id, current_principal(request), "model-service:group:read"
    )
    return group.api_payload()


@admin_router.get(
    "/groups/{group_id}/access",
    summary="List a model service's inference grants.",
    description="Requires model-service:group:share in the model's cluster. Returns user/group grants with display "
    "names, binding IDs and inference permission. A missing model returns 404; insufficient scope returns 403.",
    operation_id="list_model_service_access",
)
async def list_model_access(group_id: str, request: Request) -> dict:
    return {"items": await asyncio.to_thread(_service.list_access, group_id, principal=current_principal(request))}


@admin_router.get(
    "/groups/{group_id}/access/options",
    summary="List eligible model inference grant recipients.",
    description="Requires scoped model-service:group:share. Returns only user IDs/usernames and group IDs/names "
    "for recipients with inference permission in this model's cluster; does not expose the full identity directory. "
    "Only active, non-protected users are selectable. Model grants do not establish cluster scope.",
    operation_id="list_model_service_access_options",
)
async def model_access_options(group_id: str, request: Request) -> dict:
    return await asyncio.to_thread(_service.access_options, group_id, principal=current_principal(request))


@admin_router.post(
    "/groups/{group_id}/access",
    status_code=201,
    summary="Grant inference access to a model service.",
    description="Requires model-service:group:share in the model's cluster. Accepts subjectType (user/group) and "
    "subjectId only. The server derives cluster and inference-only grant role; no management, direct deployment "
    "access or onward sharing is granted. Recipient must already have inference cluster scope. Returns the grant "
    "ID and recipient (201), 403 for insufficient scope, 404 for missing resources, or 409 for duplicate grants. "
    "The grant covers all providers of this model without changing HTTPRoute weights.",
    operation_id="grant_model_service_access",
)
async def grant_model_access(group_id: str, body: ModelGrantRequest, request: Request) -> dict:
    return await asyncio.to_thread(_service.grant_access, group_id, body, principal=current_principal(request))


@admin_router.delete(
    "/groups/{group_id}/access/{binding_id}",
    status_code=204,
    summary="Revoke a model service's inference grant.",
    description="Requires scoped model-service:group:share. Deletes only the specified model's grant and invalidates "
    "recipient authorization. New inference requests re-evaluate access; existing streams are not interrupted. "
    "A missing or mismatched binding returns 404. Other grants and HTTPRoute weights are unchanged.",
    operation_id="revoke_model_service_access",
)
async def revoke_model_access(group_id: str, binding_id: str, request: Request) -> Response:
    await asyncio.to_thread(_service.revoke_access, group_id, binding_id, principal=current_principal(request))
    return Response(status_code=204)


def _group_cluster_ids(group_id: str) -> list[str]:
    with read_only_scope():
        previous = _service.groups.get(group_id)
        cluster_ids = [member.cluster_id for member in _service.list_members(group_id)]
    if previous and previous.cluster_id:
        cluster_ids.append(previous.cluster_id)
    return cluster_ids


def _list_member_payloads(group_id: str | None, principal: Principal | None) -> list[dict]:
    with read_only_scope():
        members = filter_by_cluster(_service.list_members(group_id), lambda member: member.cluster_id, principal)
        items = []
        for member in members:
            payload = member.api_payload()
            payload["name"] = execution_name(member.execution_id) or member.execution_id
            items.append(payload)
        return items


def _load_member_and_group(member_id: str):
    with read_only_scope():
        loaded_member = _service.members.get(member_id)
        loaded_group = _service.groups.get(loaded_member.group_id) if loaded_member is not None else None
    return loaded_member, loaded_group


@admin_router.put(
    "/groups/{group_id}/traffic",
    summary="Save and apply model traffic distribution.",
    description="Atomically update all provider weights and optionally add ready llm-d deployments in the same cluster "
    "with the same provider model name. Weights are integers from 0 to 1000000; zero receives no traffic. "
    "At least one non-disabled provider must have positive weight; at most 16 distinct pools are supported. "
    "expectedWeights must match the previously read executionId-to-weight map. Returns 409 for stale or invalid "
    "allocations, 404 for missing targets, and 403 for insufficient cluster-scoped member-management permission. "
    "After commit, reconciles the cluster Gateway and returns members and the operation result. A failed operation "
    "does not roll back saved weights: configuration remains saved and can be retried with Reconcile. "
    "Known reconciliation exceptions return 502 model_traffic_apply_failed, explicitly indicating saved configuration.",
    operation_id="update_model_service_traffic",
)
async def admin_update_traffic(group_id: str, body: TrafficUpdateRequest, request: Request) -> dict:
    principal = current_principal(request)
    try:
        members = await asyncio.to_thread(_service.update_traffic, group_id, body, principal=principal)
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Traffic distribution conflict", str(error), "model_traffic_conflict")
    try:
        _gateway_ops._invalidate_capability_cache(members[0].cluster_id)
        operation = await _gateway_ops.reconcile_cluster(members[0].cluster_id, actor=owner_for_create(principal))
    except (GatewayOpsError, OSError, ValueError):
        logger.exception("traffic configuration saved but Gateway reconciliation failed for group %s", group_id)
        return problem(
            502,
            "Configuration saved; Gateway reconciliation failed",
            "Traffic weights were saved. Reload the configuration and use Reconcile to retry.",
            "model_traffic_apply_failed",
        )
    payload: dict[str, Any] = {
        "items": [member.api_payload() for member in members],
        "operation": operation.api_payload(),
    }
    handoff = _gateway_ops.handoff_from_operation(operation)
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.patch(
    "/groups/{group_id}",
    summary="Update or stop/resume a model routing group.",
    description="Save group configuration and reconcile affected cluster routes before returning. "
    "Status disabled stops this public model; active restores routing to enabled positive-weight providers. "
    "Provider states, weights and running Pods are preserved. A 502 model_publication_apply_failed means "
    "configuration was saved but routing could not be applied; use Reconcile to retry.",
    operation_id="update_model_service_group",
)
async def admin_update_group(group_id: str, body: GroupUpdateRequest, request: Request) -> dict:
    principal = current_principal(request)
    cluster_ids = await asyncio.to_thread(_group_cluster_ids, group_id)
    try:
        group = await asyncio.to_thread(_service.update_group, group_id, body, principal=principal)
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model group conflict", str(error), "model_group_conflict")
    if group.cluster_id:
        cluster_ids.append(group.cluster_id)
    failure, handoff = await _apply_publication_change(cluster_ids, actor=owner_for_create(principal))
    if failure is not None:
        return failure
    payload = group.api_payload()
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.post(
    "/groups/{group_id}/status",
    summary="Enable or disable a model service.",
    description=(
        "Start or stop serving a public model without changing provider states, weights or running Pods. "
        "Requires model-service:group:toggle in the model's cluster; provider and metadata edits keep "
        "their existing permissions."
    ),
    operation_id="set_model_service_status",
)
async def admin_set_group_status(group_id: str, body: GroupStatusRequest, request: Request) -> dict:
    principal = current_principal(request)
    cluster_ids = await asyncio.to_thread(_group_cluster_ids, group_id)
    try:
        group = await asyncio.to_thread(
            _service.update_group,
            group_id,
            GroupUpdateRequest(status=body.status),
            principal=principal,
            required_permission="model-service:group:toggle",
        )
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model group conflict", str(error), "model_group_conflict")
    if group.cluster_id:
        cluster_ids.append(group.cluster_id)
    failure, handoff = await _apply_publication_change(cluster_ids, actor=owner_for_create(principal))
    if failure is not None:
        return failure
    payload = group.api_payload()
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.delete(
    "/groups/{group_id}",
    status_code=204,
    summary="Safely remove an empty model.",
    description="Requires group management in the model's cluster. Returns 409 model_group_conflict "
    "while any provider remains, including offline providers. Removes the model's Lens-managed HTTPRoute "
    "and IPP mapping and confirms deletion before deleting the record. On Non-Admin clusters where route "
    "cleanup requires Orchestration administrator handoff, records pending deletion and returns 200 with "
    "handoff details. "
    "Returns 404 for a missing model; 502 model_removal_failed preserves the record for retry when cleanup "
    "fails. Deployments, Pods, other models and shared Gateway resources are not deleted. Associated model "
    "inference grants are revoked.",
    operation_id="delete_model_service_group",
)
async def admin_delete_group(group_id: str, request: Request) -> Response:
    principal = current_principal(request)
    handoff_payload: dict[str, Any] | None = None
    try:
        group = await asyncio.to_thread(
            _service.require_empty_group,
            group_id,
            principal=principal,
            required_permission="model-service:group:remove",
        )
        async with gateway_lock(group.cluster_id):
            group = await asyncio.to_thread(
                _service.require_empty_group,
                group_id,
                principal=principal,
                required_permission="model-service:group:remove",
            )
            try:
                await _gateway_ops.remove_model_route(group)
            except GatewayAdminHandoffRequired as error:
                handoff_payload = error.handoff.api_payload()
            await asyncio.to_thread(
                _service.delete_group,
                group_id,
                principal=principal,
                required_permission="model-service:group:remove",
            )
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model group conflict", str(error), "model_group_conflict")
    except (GatewayOpsError, FileNotFoundError, TimeoutError, OSError, ValueError) as error:
        logger.warning("Model removal cleanup failed for %s: %s", group_id, error)
        return problem(
            502,
            "Model removal failed",
            "Route cleanup could not be confirmed. The model record was retained; retry Remove model.",
            "model_removal_failed",
            expose_detail=True,
        )
    if handoff_payload is not None:
        return JSONResponse(
            status_code=200,
            content={
                "deleted": True,
                "groupId": group_id,
                "reconcileStatus": "admin_handoff_required",
                "handoff": handoff_payload,
            },
        )
    return Response(status_code=204)


@admin_router.put(
    "/groups/{group_id}/providers/status",
    summary="Start or stop all model providers.",
    description="Requires member management in the model's cluster. Atomically sets every provider active "
    "or disabled, preserving weights, model status and Pods, then reconciles routing. Starting requires "
    "every deployment to be ready in its registered cluster. Empty models, unready deployments or concurrent "
    "provider changes return 409 model_member_conflict without partial status updates; a missing model returns "
    "404. A 502 model_publication_apply_failed means statuses were saved but routing failed; use Reconcile.",
    operation_id="set_model_service_providers_status",
)
async def admin_set_providers_status(group_id: str, body: ProvidersStatusRequest, request: Request) -> dict:
    principal = current_principal(request)
    try:
        members = await asyncio.to_thread(_service.set_providers_status, group_id, body, principal=principal)
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model member conflict", str(error), "model_member_conflict")
    failure, handoff = await _apply_publication_change(
        [member.cluster_id for member in members], actor=owner_for_create(principal)
    )
    if failure is not None:
        return failure
    payload: dict[str, Any] = {"items": [member.api_payload() for member in members]}
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.get(
    "/members",
    summary="List published model service members.",
    description="List published model service members, optionally filtered by group, within cluster scope.",
    operation_id="list_model_service_members",
)
async def admin_list_members(request: Request, group_id: str | None = None) -> dict:
    return {"items": await asyncio.to_thread(_list_member_payloads, group_id, current_principal(request))}


@admin_router.get(
    "/deployments",
    summary="Ready deployments that can be published as members.",
    description=(
        "List ready llm-d deployments with a deployment-owned InferencePool and EPP that can be published to a "
        "Model Service. Plain vLLM deployments are excluded. This does not publish anything: use "
        "publish_model_service for a new public model name or create_model_service_member to add a provider to an "
        "existing one."
    ),
    operation_id="list_publishable_deployments",
)
async def admin_publishable_deployments(request: Request) -> dict:
    items = await asyncio.to_thread(_service.list_publishable_deployments, current_principal(request))
    return {"items": [item.api_payload() for item in items]}


@admin_router.post(
    "/members",
    status_code=201,
    summary="Publish a deployment as a group member.",
    description=(
        "Add a ready deployment as a provider to an existing public Model Service, with default weight 1 and "
        "preserving existing provider weights. Use this when the public model name already exists; use "
        "publish_model_service to create a new public name. Schedules Gateway reconciliation; use traffic "
        "distribution to change the allocation."
    ),
    operation_id="create_model_service_member",
)
async def admin_create_member(request: Request, body: MemberCreateRequest, background: BackgroundTasks) -> dict:
    principal = current_principal(request)
    try:
        member = await asyncio.to_thread(
            _service.create_member, body, published_by=owner_for_create(principal), principal=principal
        )
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model member conflict", str(error), "model_member_conflict")
    payload = member.api_payload()
    payload.update(
        await _schedule_or_handoff_reconcile(member.cluster_id, background, actor=owner_for_create(principal))
    )
    return payload


@admin_router.patch(
    "/members/{member_id}",
    summary="Take a model deployment offline or online.",
    description="Save member status and reconcile its cluster routing before returning. Disabled excludes this "
    "deployment from the model's route without scaling Pods or changing its saved weight. Restoring active "
    "requires a ready deployment; weight 0 remains standby, and a stopped parent model remains stopped. "
    "All providers may be offline. A 409 rejects an unready deployment; a 502 model_publication_apply_failed "
    "means state was saved but routing could not be applied.",
    operation_id="update_model_service_member",
)
async def admin_update_member(member_id: str, body: MemberUpdateRequest, request: Request) -> dict:
    principal = current_principal(request)
    try:
        member = await asyncio.to_thread(_service.update_member, member_id, body, principal=principal)
    except ModelServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelServiceConflictError as error:
        return problem(409, "Model member conflict", str(error), "model_member_conflict")
    failure, handoff = await _apply_publication_change([member.cluster_id], actor=owner_for_create(principal))
    if failure is not None:
        return failure
    payload = member.api_payload()
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.delete(
    "/members/{member_id}",
    status_code=204,
    summary="Remove a member.",
    description=(
        "Remove a model service member and reconcile its cluster routing. "
        "Returns 204 for Admin clusters or 200 with Orchestration administrator handoff details on Non-Admin clusters. "
        "Missing members return 404."
    ),
    operation_id="delete_model_service_member",
)
async def admin_delete_member(member_id: str, background: BackgroundTasks, request: Request) -> Response:
    principal = current_principal(request)
    member, group = await asyncio.to_thread(_load_member_and_group, member_id)
    await asyncio.to_thread(_service.delete_member, member_id, principal=principal)
    if member is None:
        return Response(status_code=204)
    remaining_members = [
        item
        for item in await asyncio.to_thread(_service.list_members, member.group_id)
        if item.cluster_id == member.cluster_id
    ]
    try:
        handoff = await _gateway_ops.record_member_deletion(
            member,
            group,
            remaining_members=remaining_members,
            actor=owner_for_create(principal),
        )
    except GatewayClusterNotFoundError:
        return Response(status_code=204)
    except GatewayOpsError as error:
        return _handle_remediation_error(error)
    if handoff is not None:
        if handoff.reconcile_status == "synced":
            return Response(status_code=204)
        return JSONResponse(
            status_code=200,
            content={
                "deleted": True,
                "memberId": member_id,
                "reconcileStatus": "admin_handoff_required",
                "handoff": handoff.api_payload(),
            },
        )
    background.add_task(_reconcile_clusters, [member.cluster_id])
    return Response(status_code=204)


def _parse_dt(value: str | None):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


@admin_router.get(
    "/usage/analytics",
    summary="Aggregated usage analytics (totals, series, per-dimension).",
    description="Return aggregated model usage totals, time series and per-dimension breakdowns with optional filters.",
    operation_id="get_model_service_usage_analytics",
)
async def admin_usage_analytics(
    request: Request,
    since: str | None = None,
    until: str | None = None,
    interval: str = "day",
    group_by: str = "model",
    user_id: Annotated[list[str] | None, Query()] = None,
    group_id: Annotated[list[str] | None, Query()] = None,
    cluster_id: Annotated[list[str] | None, Query()] = None,
) -> dict:
    return await asyncio.to_thread(
        _service.usage_analytics,
        since=_parse_dt(since),
        until=_parse_dt(until),
        interval=interval,
        group_by=group_by,
        user_ids=user_id,
        group_ids=group_id,
        cluster_ids=cluster_id,
        principal=current_principal(request),
    )


@admin_router.get(
    "/usage",
    summary="Recent usage records across users/models/clusters.",
    description="List recent model usage records across visible users, models and clusters, "
    "with optional group and cluster filters.",
    operation_id="list_model_service_usage",
)
async def admin_usage(
    request: Request,
    group_id: Annotated[list[str] | None, Query()] = None,
    cluster_id: Annotated[list[str] | None, Query()] = None,
    limit: int = 100,
) -> dict:
    effective_cluster_ids = effective_cluster_filter(current_principal(request), cluster_id)
    records = await asyncio.to_thread(
        _service.usage.list_all,
        group_ids=group_id,
        cluster_ids=effective_cluster_ids,
        limit=min(max(limit, 1), 500),
    )
    return {"items": [record.api_payload() for record in records]}


# --- admin: gateway operations ----------------------------------------------


@admin_router.get(
    "/gateway/status",
    summary="Gateway data-plane status across clusters.",
    description="Return shared Gateway, IPP, route and last-operation status for clusters visible to the caller.",
    operation_id="get_model_gateway_status",
)
async def admin_gateway_status(request: Request) -> dict:
    status = await _gateway_ops.status()
    status.clusters = filter_by_cluster(status.clusters, lambda cluster: cluster.cluster_id, current_principal(request))
    return status.api_payload()


@admin_router.post(
    "/gateway/reconcile",
    summary="Sync the shared Gateway and model routes for every visible cluster with members.",
    description="Schedule Gateway and HTTPRoute reconciliation for visible clusters. Each enabled positive-weight "
    "provider contributes a weighted InferencePool backendRef; zero-weight providers remain stored but are omitted. "
    "For Non-Admin clusters, records and returns Orchestration administrator handoff scripts instead of "
    "failing in the background. "
    "Returns the scheduled cluster IDs and any handoffs, not proof of controller acceptance or observed "
    "traffic ratios.",
    operation_id="reconcile_model_gateway",
)
async def admin_gateway_reconcile(request: Request, background: BackgroundTasks) -> dict:
    principal = current_principal(request)
    allowed = visible_cluster_ids(principal)
    members = await asyncio.to_thread(_service.members.list_all)
    cluster_ids = sorted(
        {
            member.cluster_id
            for member in members
            if member.status == "active"
            and (allowed is None or member.cluster_id in allowed)
            and (
                principal is None
                or not principal.role_permissions
                or authorize(
                    principal,
                    "model-service:gateway:manage",
                    resource=ResourceRef(
                        resource_type="cluster",
                        resource_id=member.cluster_id,
                        cluster_id=member.cluster_id,
                    ),
                ).allowed
            )
        }
    )
    admin_clusters: list[str] = []
    handoffs: list[dict[str, Any]] = []
    actor = owner_for_create(principal)
    for cluster_id in cluster_ids:
        _gateway_ops._invalidate_capability_cache(cluster_id)
        caps = await _gateway_ops.probe_capabilities(cluster_id, refresh=True)
        if caps.can_reconcile_routes:
            admin_clusters.append(cluster_id)
            continue
        operation = await _gateway_ops.reconcile_cluster(cluster_id, actor=actor)
        handoff = _gateway_ops.handoff_from_operation(operation)
        if handoff is not None:
            handoffs.append(handoff)
    if admin_clusters:
        background.add_task(_reconcile_clusters, admin_clusters)
    payload: dict[str, Any] = {"scheduled": bool(admin_clusters), "clusters": admin_clusters, "handoffs": handoffs}
    if handoffs:
        payload["reconcileStatus"] = "admin_handoff_required"
    return payload


@admin_router.get(
    "/gateway/remediation",
    summary="Read Orchestration administrator remediation script and pending route handoff details for a cluster.",
    description=(
        "Return the current desired-state Orchestration administrator bash script, completion marker coordinates, "
        "pending operations, and warnings for one accessible cluster without modifying cluster state."
    ),
    operation_id="get_model_gateway_remediation",
)
async def admin_gateway_get_remediation(
    request: Request,
    cluster_id: Annotated[str, Query(alias="clusterId")],
    mode: Annotated[GatewayRemediationMode, Query()] = "routes",
    marker_namespace: Annotated[str | None, Query(alias="markerNamespace", max_length=63)] = None,
) -> Any:
    principal = current_principal(request)
    _require_cluster_permissions(
        principal,
        cluster_id,
        ("model-service:gateway:read", "model-service:group:read", "model-service:member:manage"),
    )
    if mode != "routes":
        _require_cluster_permissions(
            principal,
            cluster_id,
            ("model-service:gateway:manage", "model-service:gateway:reconcile"),
            always_enforce=True,
        )
    try:
        handoff = await _gateway_ops.get_remediation(
            cluster_id,
            mode=mode,
            marker_namespace=marker_namespace,
        )
    except GatewayOpsError as error:
        return _handle_remediation_error(error)
    return handoff.api_payload()


@admin_router.post(
    "/gateway/remediation",
    summary="Generate and record an Orchestration administrator remediation script for a cluster.",
)
async def admin_gateway_create_remediation(body: GatewayRemediationRequest, request: Request) -> Any:
    principal = current_principal(request)
    _require_cluster_permissions(
        principal,
        body.cluster_id,
        (
            "model-service:gateway:reconcile",
            "model-service:gateway:manage",
            "model-service:member:manage",
            "model-service:group:manage",
            "model-service:group:toggle",
            "model-service:group:remove",
        ),
    )
    if body.mode != "routes":
        _require_cluster_permissions(
            principal,
            body.cluster_id,
            ("model-service:gateway:manage", "model-service:gateway:reconcile"),
            always_enforce=True,
        )
    try:
        handoff = await _gateway_ops.create_remediation(
            body.cluster_id,
            mode=body.mode,
            ipp_config=body.ipp_config,
            provider=body.provider,
            marker_namespace=body.marker_namespace,
            actor=owner_for_create(principal),
        )
    except GatewayOpsError as error:
        return _handle_remediation_error(error)
    return handoff.api_payload()


@admin_router.post(
    "/gateway/remediation/verify",
    summary="Verify Orchestration administrator remediation completion for a cluster.",
)
async def admin_gateway_verify_remediation(body: GatewayRemediationVerifyRequest, request: Request) -> Any:
    principal = current_principal(request)
    _require_cluster_permissions(
        principal,
        body.cluster_id,
        (
            "model-service:gateway:reconcile",
            "model-service:gateway:manage",
            "model-service:member:manage",
            "model-service:group:manage",
            "model-service:group:toggle",
            "model-service:group:remove",
        ),
    )
    if body.mode is not None and body.mode != "routes":
        _require_cluster_permissions(
            principal,
            body.cluster_id,
            ("model-service:gateway:manage", "model-service:gateway:reconcile"),
            always_enforce=True,
        )
    try:
        verify_kwargs: dict[str, Any] = {
            "expected_hash": body.expected_hash,
            "marker_namespace": body.marker_namespace,
            "actor": owner_for_create(principal),
        }
        if body.mode is not None:
            verify_kwargs["mode"] = body.mode
        elif principal is not None and principal.role_permissions:
            resource = ResourceRef(resource_type="cluster", resource_id=body.cluster_id, cluster_id=body.cluster_id)
            if not any(
                authorize(principal, perm, resource=resource).allowed
                for perm in ("model-service:gateway:manage", "model-service:gateway:reconcile")
            ):
                verify_kwargs["mode"] = "routes"
        result = await _gateway_ops.verify_remediation(body.cluster_id, **verify_kwargs)
    except GatewayOpsError as error:
        return _handle_remediation_error(error)
    return result.api_payload()


@admin_router.post(
    "/gateway/probe",
    summary="Probe members' backends now and refresh health/status.",
    description="Refresh non-disabled providers of enabled models and return the updated count. Stopped models "
    "and offline providers are skipped, and health writes cannot re-enable an offline provider. A zero-weight "
    "InferencePool without Gateway parent status is standby, not degraded; that alone does not trigger "
    "Gateway/IPP auto-healing. Missing resources and endpoint failures still mark the provider unhealthy.",
    operation_id="probe_model_gateway",
)
async def admin_gateway_probe() -> dict:
    updated = await _gateway_ops.probe_members()
    return {"updated": updated}


@admin_router.get(
    "/gateway/ipp-config",
    summary="Read a cluster's live Inference Payload Processor config.",
    description="Read the live Inference Payload Processor config for one accessible cluster.",
    operation_id="get_model_gateway_ipp_config",
)
async def admin_gateway_get_ipp_config(request: Request, cluster_id: str = Query(alias="clusterId")) -> Any:
    require_cluster_access(current_principal(request), cluster_id)
    try:
        return await _gateway_ops.get_ipp_config(cluster_id)
    except GatewayOpsError as error:
        return _handle_remediation_error(error)


def _operation_payload_with_handoff(operation: Any) -> dict:
    payload = operation.api_payload()
    handoff = _gateway_ops.handoff_from_operation(operation)
    if handoff is not None:
        payload["reconcileStatus"] = "admin_handoff_required"
        payload["handoff"] = handoff
    return payload


@admin_router.post(
    "/gateway/ipp-config",
    summary="Set a cluster's Inference Payload Processor config and reinstall it.",
    description="Replace a cluster's Inference Payload Processor config and reinstall the IPP.",
    operation_id="set_model_gateway_ipp_config",
)
async def admin_gateway_ipp_config(body: IppConfigRequest, request: Request) -> dict:
    principal = current_principal(request)
    require_cluster_access(principal, body.cluster_id)
    operation = await _gateway_ops.set_ipp_config(body.cluster_id, body.config, actor=owner_for_create(principal))
    return _operation_payload_with_handoff(operation)


@admin_router.post(
    "/gateway/usage/sync",
    summary="Scrape EPP token counters and record usage deltas (per user/API key).",
    description="Scrape EPP token counters and record usage deltas for all visible model services.",
    operation_id="sync_model_gateway_usage",
)
async def admin_gateway_usage_sync() -> dict:
    sync = GatewayUsageSync(service=_service)
    written = await sync.sync()
    return {"written": written}


@admin_router.post(
    "/gateway/preflight",
    summary="Preflight a cluster (kubectl reachable, active members).",
    description="Check kubectl reachability and active members before installing a shared Gateway in a cluster.",
    operation_id="preflight_model_gateway",
)
async def admin_gateway_preflight(body: ClusterGatewayRequest, request: Request) -> dict:
    require_cluster_access(current_principal(request), body.cluster_id)
    operation = await _gateway_ops.preflight(body.cluster_id, actor=owner_for_create(current_principal(request)))
    return operation.api_payload()


@admin_router.post(
    "/gateway/install",
    summary="Install or reuse the cluster's shared llm-d Gateway.",
    description="Install in a namespace suffixed with the stable Lens cluster-registration short ID. "
    "Gateway, IPP and authentication resources are isolated from other registrations. Existing unsuffixed "
    "resources are not adopted or deleted. A NodePort still used by another Gateway is reported as a conflict.",
    operation_id="install_model_gateway",
)
async def admin_gateway_install(body: ClusterGatewayRequest, request: Request) -> dict:
    require_cluster_access(current_principal(request), body.cluster_id)
    operation = await _gateway_ops.install_cluster_gateway(
        body.cluster_id, provider=body.provider, actor=owner_for_create(current_principal(request))
    )
    return _operation_payload_with_handoff(operation)


@admin_router.post(
    "/gateway/scale",
    summary="Scale a data-plane component Deployment (Gateway data plane / EPP / model server).",
    description="Scale a Gateway data-plane, EPP or model-server Deployment to the requested replica count.",
    operation_id="scale_model_gateway",
)
async def admin_gateway_scale(body: ComponentScaleRequest, request: Request) -> dict:
    require_cluster_access(current_principal(request), body.cluster_id)
    operation = await _gateway_ops.scale_component(
        body.cluster_id,
        body.namespace,
        body.name,
        body.replicas,
        kind=body.kind,
        actor=owner_for_create(current_principal(request)),
    )
    return _operation_payload_with_handoff(operation)


@admin_router.post("/gateway/stream", summary="Run a data-plane operation and stream its log lines (SSE).")
async def admin_gateway_stream(body: GatewayStreamRequest, request: Request) -> StreamingResponse:
    principal = current_principal(request)
    require_cluster_access(principal, body.cluster_id)
    actor = owner_for_create(principal)

    async def run(on_log):
        if body.op == "install-gateway":
            return await _gateway_ops.install_cluster_gateway(
                body.cluster_id, provider=body.provider, actor=actor, on_log=on_log
            )
        if body.op == "uninstall-gateway":
            return await _gateway_ops.uninstall_inference_gateway(body.cluster_id, actor=actor)
        if body.op == "reconcile":
            return await _gateway_ops.reconcile_cluster_gateway(body.cluster_id, actor=actor, on_log=on_log)
        if body.op == "scale":
            if not body.namespace or not body.name or body.replicas is None:
                raise ValueError("scale requires namespace, name and replicas")
            return await _gateway_ops.scale_component(
                body.cluster_id, body.namespace, body.name, body.replicas, kind=body.kind, actor=actor
            )
        if body.op in ("gateway-start", "gateway-stop"):
            return await _gateway_ops.scale_gateway(
                body.cluster_id, 0 if body.op == "gateway-stop" else 1, actor=actor, on_log=on_log
            )
        if body.op == "install-ipp":
            return await _gateway_ops.install_ipp(
                body.cluster_id,
                namespace=body.namespace,
                name=body.name or "lens-ipp",
                provider=body.provider,
                gateway_name=body.gateway_name,
                chart=body.ipp_chart,
                version=body.ipp_version,
                actor=actor,
                on_log=on_log,
            )
        if body.op == "uninstall-ipp":
            return await _gateway_ops.uninstall_ipp(
                body.cluster_id,
                namespace=body.namespace,
                name=body.name or "lens-ipp",
                actor=actor,
                on_log=on_log,
            )
        raise ValueError(f"unknown operation: {body.op}")

    return _stream_gateway_operation(run)


@admin_router.post(
    "/gateway/reconcile/stream",
    summary="Reconcile a cluster's shared Gateway and model routes (SSE).",
    description=(
        "Re-render and reapply the shared Gateway, HTTPRoutes and provider wiring for one cluster. "
        "This is an idempotent maintenance action available to scoped maintainers."
    ),
)
async def admin_gateway_reconcile_cluster(body: GatewayReconcileRequest, request: Request) -> StreamingResponse:
    principal = current_principal(request)
    require_cluster_access(principal, body.cluster_id)
    actor = owner_for_create(principal)

    async def run(on_log):
        return await _gateway_ops.reconcile_cluster_gateway(body.cluster_id, actor=actor, on_log=on_log)

    return _stream_gateway_operation(run)


@admin_router.post("/gateway/logs", summary="Stream a data-plane component's logs (SSE).")
async def admin_gateway_logs(body: ComponentLogsRequest, request: Request) -> StreamingResponse:
    require_cluster_access(current_principal(request), body.cluster_id)

    async def events():
        try:
            namespace, name = await _gateway_ops.resolve_log_target(
                body.cluster_id, component=body.component, namespace=body.namespace, name=body.name
            )
            async for line in _gateway_ops.stream_component_logs(
                body.cluster_id,
                namespace,
                name,
                kind=body.kind,
                container=body.container,
                tail=body.tail,
            ):
                yield f"event: log\ndata: {json.dumps({'message': line})}\n\n"
        except Exception:  # noqa: BLE001 - relay as an SSE error event
            logger.exception("Unable to stream model service logs")
            yield f"event: error\ndata: {json.dumps({'message': 'Unable to stream model service logs'})}\n\n"
        yield "event: complete\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# --- internal: ext_authz + usage ---------------------------------------------


@internal_router.post(
    "/authorize",
    summary="ext_authz: validate token and authorize model access.",
    description="Validate the inference token and authorize the model in the requested cluster. Consumers require "
    "inference cluster scope and a direct or group model grant. Non-self-scoped operators retain inference in scope. "
    "An active positive-weight provider is required. Gateway independently selects its weighted pool; "
    "the legacy member is not actual "
    "Gateway destination attribution. Invalid tokens return 401; unavailable or forbidden models return 404.",
)
async def internal_authorize(request: Request) -> Response:
    return await _authorize(request, None)


@internal_router.api_route(
    "/authorize",
    methods=["GET", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def internal_authorize_other(request: Request) -> Response:
    return await _authorize(request, None)


@internal_router.api_route(
    "/authorize/{rest:path}",
    methods=["POST", "PUT", "PATCH", "DELETE", "GET"],
    include_in_schema=False,
)
async def internal_authorize_rest(request: Request, rest: str) -> Response:
    return await _authorize(request, rest)


MAX_EXT_AUTHZ_BODY_BYTES = 50 * 1024 * 1024

#: Set while Lens's own Gateway health probe is being authorized. The probe
#: expects a 401 from ext_authz, so that one access-log line is suppressed while
#: a real client 401 stays visible. Task-local: uvicorn emits the access record
#: in the same request task that runs the handler.
_GATEWAY_PROBE_ACCESS_LOG: ContextVar[bool] = ContextVar("lens_gateway_probe_access_log", default=False)
_GATEWAY_PROBE_HEADER = "x-lens-probe"
_GATEWAY_PROBE_USER_AGENT = "lens-gateway-probe"
_GATEWAY_PROBE_TOKEN = "lens-gateway-probe"  # noqa: S105 - fixed non-credential probe marker
_GATEWAY_PROBE_AUTHORIZATION = f"Bearer {_GATEWAY_PROBE_TOKEN}"
_AUTHORIZE_PATH_FRAGMENT = "/api/v1/internal/model-gateway/authorize"


def _header(headers: Any, name: str) -> str:
    return str(headers.get(name) or "")


def is_gateway_probe_headers(headers: Any) -> bool:
    """Whether request headers carry Lens's own Gateway-probe marker."""

    return (
        _header(headers, _GATEWAY_PROBE_HEADER).strip() == "1"
        or _GATEWAY_PROBE_USER_AGENT in _header(headers, "user-agent")
        # Older ext_authz policies forward ``authorization`` but not newer
        # custom headers. The sentinel is never a real token and grants nothing.
        or _header(headers, "authorization").strip() == _GATEWAY_PROBE_AUTHORIZATION
    )


def mark_gateway_probe_request(headers: Any) -> None:
    """Set the access-log suppression flag for this request.

    A probe marker alone is not enough: a request that also carries a real
    credential must stay visible, because its 401 is a real client failure.
    """
    authorization = _header(headers, "authorization").strip()
    api_key = _header(headers, "x-api-key").strip()
    has_real_credential = (bool(authorization) and authorization != _GATEWAY_PROBE_AUTHORIZATION) or (
        bool(api_key) and api_key != _GATEWAY_PROBE_TOKEN
    )
    _GATEWAY_PROBE_ACCESS_LOG.set(is_gateway_probe_headers(headers) and not has_real_credential)


def reset_gateway_probe_request() -> None:
    _GATEWAY_PROBE_ACCESS_LOG.set(False)


class GatewayProbeAccessLogFilter(logging.Filter):
    """Drop the expected 401 that Lens's own Gateway probe receives from ext_authz."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != "uvicorn.access" or not _GATEWAY_PROBE_ACCESS_LOG.get():
            return True
        args = record.args
        if not isinstance(args, tuple) or len(args) < 5:
            return True
        try:
            status = int(args[4])
        except (TypeError, ValueError):
            return True
        path = str(args[2])
        return not (status == 401 and _AUTHORIZE_PATH_FRAGMENT in path)


def install_gateway_probe_access_log_filter() -> None:
    """Install the probe 401 filter once on uvicorn's access logger."""
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, GatewayProbeAccessLogFilter) for item in access_logger.filters):
        access_logger.addFilter(GatewayProbeAccessLogFilter())


class GatewayProbeAccessLogMiddleware:
    """Scope the probe marker to one request, including its access-log emission.

    Uvicorn emits the access record while the app sends ``http.response.start``,
    which happens inside ``self.app(...)``. Marking before and resetting in
    ``finally`` therefore covers the emission and never leaks into the next
    request handled in the same context.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if _AUTHORIZE_PATH_FRAGMENT not in str(scope.get("path") or ""):
            # No access-log decision is possible for this path; make sure a
            # probe marker from an earlier request in the same context cannot
            # leak into it.
            reset_gateway_probe_request()
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1") for key, value in (scope.get("headers") or ())
        }
        mark_gateway_probe_request(headers)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_gateway_probe_request()


_MODEL_KEY_VARIANTS = tuple(
    "".join(chars) for chars in itertools.product(*(("m", "M"), ("o", "O"), ("d", "D"), ("e", "E"), ("l", "L")))
)

_AUTHZ_BODY_VALIDATOR = pydantic_core.SchemaValidator(
    pydantic_core.core_schema.typed_dict_schema(
        {
            "token": pydantic_core.core_schema.typed_dict_field(pydantic_core.core_schema.str_schema(), required=False),
            **{
                variant: pydantic_core.core_schema.typed_dict_field(
                    pydantic_core.core_schema.str_schema(), required=False
                )
                for variant in _MODEL_KEY_VARIANTS
            },
        },
        extra_behavior="ignore",
    )
)


def _normalize_authz_body_fields(parsed: object) -> dict[str, str]:
    if not isinstance(parsed, dict):
        return {}
    fields: dict[str, str] = {}
    if "token" in parsed:
        fields["token"] = parsed["token"].strip()
    model_values = {value.strip() for key, value in parsed.items() if key != "token"}
    if len(model_values) > 1:
        raise ModelServiceUnauthorizedError("conflicting model fields in authorization body")
    if len(model_values) == 1:
        fields["model"] = next(iter(model_values))
    return fields


def _extract_authz_body_fields(raw_body: bytes) -> dict[str, str]:
    if not raw_body:
        return {}
    if raw_body.startswith(b"\xef\xbb\xbf"):
        raw_body = raw_body[3:]
    if not raw_body:
        return {}
    try:
        parsed = _AUTHZ_BODY_VALIDATOR.validate_json(raw_body)
    except pydantic_core.ValidationError as exc:
        active_exc = exc
        try:
            raw_body.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw_body.decode("utf-8", errors="replace")
            try:
                parsed = _AUTHZ_BODY_VALIDATOR.validate_json(decoded)
            except pydantic_core.ValidationError as retry_exc:
                active_exc = retry_exc
            else:
                return _normalize_authz_body_fields(parsed)
        if all(
            err.get("loc") == () and err.get("type") in {"json_invalid", "dict_type"} for err in active_exc.errors()
        ):
            return {}
        raise ModelServiceUnauthorizedError("invalid authorization request body") from active_exc
    return _normalize_authz_body_fields(parsed)


def _serialize_authorize_result(result: AuthorizeResult) -> bytes:
    return json.dumps(
        {
            "userId": result.user_id,
            "tokenId": result.token_id,
            "groupId": result.group_id,
            "groupName": result.group_name,
            "modelRef": result.model_ref,
            "clusterId": result.cluster_id,
            "executionId": result.execution_id,
            "targetNamespace": result.target_namespace,
            "targetService": result.target_service,
            "targetPort": result.target_port,
            "endpointKind": result.endpoint_kind,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _gateway_unknown_response(detail: str) -> Response:
    return problem(
        404,
        "Gateway not found",
        detail,
        "gateway_unknown",
        headers={"x-lens-error": "unknown gateway"},
    )


async def _authorize(request: Request, rest: str | None) -> Response:
    """Envoy ext_authz entry point.

    Envoy forwards the client's HTTP method to the authz service, so every method
    is accepted here. Accepts either a JSON body (``{token, model}``) or the raw
    OpenAI request: the token is read from ``Authorization`` / ``x-api-key`` and
    the model from the body (or ``x-lens-model``). On success returns 200 with
    routing headers (``x-lens-*`` and ``x-ai-eg-model``) that Edge Envoy forwards
    upstream. ``/v1/models`` has no model and is only token-checked; Edge routes
    it to the control plane.
    """
    mark_gateway_probe_request(request.headers)
    payload: dict[str, Any] = {}
    content_length = (request.headers.get("content-length") or "").strip()
    has_transfer_encoding = bool(request.headers.get("transfer-encoding"))
    if content_length != "0" or has_transfer_encoding:
        if content_length.isdigit() and int(content_length) > MAX_EXT_AUTHZ_BODY_BYTES:
            return JSONResponse({"error": "request entity too large"}, status_code=413)
        try:
            if "body" in request.__dict__:
                raw_body = await request.body()
                if len(raw_body) > MAX_EXT_AUTHZ_BODY_BYTES:
                    return JSONResponse({"error": "request entity too large"}, status_code=413)
            else:
                chunks: list[bytes] = []
                size = 0
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > MAX_EXT_AUTHZ_BODY_BYTES:
                        return JSONResponse({"error": "request entity too large"}, status_code=413)
                    chunks.append(chunk)
                if not chunks:
                    raw_body = b""
                elif len(chunks) == 1:
                    raw_body = chunks[0]
                else:
                    raw_body = b"".join(chunks)
        except ClientDisconnect:
            return Response(status_code=499)
        if raw_body:
            try:
                payload = _extract_authz_body_fields(raw_body)
            except ModelServiceUnauthorizedError as error:
                reset_gateway_probe_request()
                return problem(
                    401,
                    "Invalid token",
                    str(error),
                    "token_invalid",
                    headers={"x-lens-error": "invalid token"},
                )
    authorization = request.headers.get("authorization", "")
    header_token = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    token = (payload.get("token") or header_token or request.headers.get("x-api-key", "") or "").strip()
    if token and token != _GATEWAY_PROBE_TOKEN:
        reset_gateway_probe_request()
    gateway_model = (request.headers.get("x-gateway-base-model-name") or "").strip()
    lens_model = (request.headers.get("x-lens-model") or "").strip()
    if "model" in payload:
        model = payload["model"]
    else:
        if gateway_model and lens_model and gateway_model != lens_model:
            reset_gateway_probe_request()
            return problem(
                401,
                "Invalid token",
                "conflicting model headers",
                "token_invalid",
                headers={"x-lens-error": "invalid token"},
            )
        model = gateway_model or lens_model
    raw_target = (rest if rest is not None else request.url.path or "").strip("/")
    authz_prefix = _AUTHORIZE_PATH_FRAGMENT.strip("/")
    if raw_target == authz_prefix:
        target = ""
    elif raw_target.startswith(f"{authz_prefix}/"):
        target = raw_target[len(authz_prefix) + 1 :]
    else:
        target = raw_target
    # UID-keyed ext_authz path (".../authorize/gateway/<uid>/...") is the
    # primary identity. Legacy paths carry the Lens cluster id. Anchoring to the
    # start of ``target`` prevents a cluster-scoped path from spoofing another
    # cluster's Gateway UID via ".../cluster/<a-id>/gateway/<b-uid>/...".
    gateway_match = re.match(r"^gateway/([A-Za-z0-9-]+)(?:/(.*))?$", target)
    cluster_match = re.match(r"^cluster/([A-Za-z0-9_-]+)(?:/(.*))?$", target)
    if gateway_match:
        downstream_path = (gateway_match.group(2) or "").strip("/")
    elif cluster_match:
        downstream_path = (cluster_match.group(2) or "").strip("/")
    else:
        downstream_path = target
    client_ip = (request.client.host.strip() or None) if request.client and request.client.host else None
    if token == _GATEWAY_PROBE_TOKEN:
        # A fixed, non-credential sentinel used only by Lens's own probes. It can
        # never validate, so reject it without a token-store lookup.
        return problem(
            401,
            "Invalid token",
            "token is missing, expired or revoked",
            "token_invalid",
            headers={"x-lens-error": "invalid token"},
        )
    # The model token is validated before the Gateway identity so a missing or
    # invalid token always gets 401, never a gateway-existence 404.
    if (
        downstream_path == "v1/models"
        and request.method.upper() in {"GET", "HEAD"}
        and not model
        and not gateway_model
        and not lens_model
    ):
        record = await asyncio.to_thread(_service.tokens.validate, token, ip=client_ip)
        if record is None:
            return problem(
                401,
                "Invalid token",
                "token is missing, expired or revoked",
                "token_invalid",
                headers={"x-lens-error": "invalid token"},
            )
        if gateway_match and len(cluster_ids_for_gateway_uid(gateway_match.group(1))) != 1:
            return _gateway_unknown_response("the Gateway UID is unknown or registered to more than one cluster")
        if cluster_match and len(cluster_ids_for_legacy_authz_id(cluster_match.group(1))) > 1:
            return _gateway_unknown_response("the legacy cluster id is unknown or registered to more than one cluster")
        return JSONResponse(
            {"object": "list"},
            headers={"x-lens-user-id": hashlib.sha256(record.user_id.encode()).hexdigest()[:32]},
        )
    if not token or not model:
        return problem(
            401,
            "Invalid token",
            "missing token or model",
            "token_invalid",
            headers={"x-lens-error": "missing token or model"},
        )
    cluster_id: str | None = None
    if gateway_match:
        cluster_ids = cluster_ids_for_gateway_uid(gateway_match.group(1))
        if len(cluster_ids) != 1:
            # Validate the token before revealing gateway existence, so an
            # invalid token is always 401 and only a valid one sees 404.
            if await asyncio.to_thread(_service.tokens.validate, token, ip=client_ip) is None:
                return problem(
                    401,
                    "Invalid token",
                    "token is missing, expired or revoked",
                    "token_invalid",
                    headers={"x-lens-error": "invalid token"},
                )
            return _gateway_unknown_response("the Gateway UID is unknown or registered to more than one cluster")
        cluster_id = cluster_ids[0]
    elif cluster_match:
        requested = cluster_match.group(1)
        # A reused namespace may still carry a policy rendered for an older
        # (now deleted) record; its legacy id resolves to the single finalized
        # record that recorded it. An id not recorded as an alias keeps the
        # legacy direct-resolution behavior (the authorization itself rejects
        # an unknown target).
        legacy_ids = cluster_ids_for_legacy_authz_id(requested)
        if len(legacy_ids) > 1:
            if await asyncio.to_thread(_service.tokens.validate, token, ip=client_ip) is None:
                return problem(
                    401,
                    "Invalid token",
                    "token is missing, expired or revoked",
                    "token_invalid",
                    headers={"x-lens-error": "invalid token"},
                )
            return _gateway_unknown_response("the legacy cluster id is unknown or registered to more than one cluster")
        cluster_id = legacy_ids[0] if legacy_ids else requested
    else:
        if await asyncio.to_thread(_service.tokens.validate, token, ip=client_ip) is None:
            return problem(
                401,
                "Invalid token",
                "token is missing, expired or revoked",
                "token_invalid",
                headers={"x-lens-error": "invalid token"},
            )
        return _gateway_unknown_response("the request does not identify a registered Gateway")
    use_fast_path = isinstance(_service, ModelService) and "authorize_request" not in _service.__dict__
    pending_touch = None
    user_id_hash = ""
    authz_request = AuthorizeRequest.model_construct(
        token=token,
        model=model,
        request_id=None,
        client_ip=client_ip,
    )
    try:
        if use_fast_path:
            fast_hit = _service.try_authorize_cached(
                raw_token=token,
                model=model,
                cluster_id=cluster_id,
                client_ip=client_ip,
            )
            if fast_hit is not None:
                result, user_id_hash, pending_touch = fast_hit
            else:
                result, user_id_hash, pending_touch = await asyncio.to_thread(
                    _service.authorize_request_for_http,
                    authz_request,
                    cluster_id=cluster_id,
                )
        else:
            result = await asyncio.to_thread(
                _service.authorize_request,
                authz_request,
                cluster_id=cluster_id,
            )
            user_id_hash = hashlib.sha256(result.user_id.encode()).hexdigest()[:32]
    except ModelServiceUnauthorizedError as error:
        return problem(401, "Invalid token", str(error), "token_invalid", headers={"x-lens-error": "invalid token"})
    except ModelServiceNotFoundError as error:
        return problem(
            404, "Model not found", str(error), "model_not_found", headers={"x-lens-error": "model not found"}
        )
    headers = {
        "x-lens-user-id": user_id_hash,
        "x-lens-token": result.token_id,
        "x-lens-group": result.group_id,
        "x-lens-group-name": result.group_name,
        "x-lens-model-ref": result.model_ref,
        "x-lens-cluster": result.cluster_id,
        "x-lens-member": result.execution_id,
        "x-lens-model": result.model_ref or model,
        "x-ai-eg-model": model,
        # llm-d EPP reads this as the per-request `fairness_id` metric label, which
        # the usage sync maps back to this token/user (see usage_sync.py).
        "x-llm-d-inference-fairness-id": result.token_id,
    }
    bg_task = (
        BackgroundTask(
            _service.tokens.execute_claimed_touch,
            pending_touch[0],
            when=pending_touch[1],
            ip=pending_touch[2],
        )
        if pending_touch is not None
        else None
    )
    return Response(
        content=_serialize_authorize_result(result),
        media_type="application/json",
        headers=headers,
        background=bg_task,
    )


@internal_router.post("/record-usage", summary="Record a completed inference's token usage (idempotent).")
async def internal_record_usage(body: UsageRecordRequest) -> dict:
    record = await asyncio.to_thread(_service.record_usage, body)
    return {"recorded": True, "id": record.id}


@internal_router.get("/models", summary="Model names a specific user may call (for /v1/models).")
async def internal_models(user_id: str) -> dict:
    groups = await asyncio.to_thread(_service.list_models_for_user, user_id)
    return {"items": [group.api_payload() for group in groups]}
