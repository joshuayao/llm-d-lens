"""Database-backed execution lock for guarded cluster mutations.

The lock lives on the cluster row (``execution_token``,
``execution_started_at``, ``execution_heartbeat_at``,
``execution_cancel_requested``) so every worker agrees. See
``docs/design/cluster-permission-preflight-design.md`` sections 4.4, 4.4.1, 7
and 12.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn
from uuid import uuid4

from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.hardware.service import (
    NfdAccessError,
    NfdPermissionError,
    NfdState,
    NfdUnauthorizedError,
    apply_nfd_feature_rules,
    detect_nfd_state,
    merge_helm_values,
)
from llm_d_lens.infrastructure import yaml_dumps, yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import (
    ClusterUnschedulableError,
    command_output_is_forbidden,
    command_output_is_not_found,
    command_output_is_unauthorized,
    command_result_is_forbidden,
    command_result_is_unauthorized,
    ensure_cluster_schedulable,
    extract_helm_upgrade_target,
    recover_pending_helm_release,
)
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.model_service import gateway_providers as _gateway_providers

from . import gateway_crds as _gateway_crds
from . import remediation as _remediation
from .capabilities import enabled_steps
from .remediation import (
    AdminScriptSourceUnavailableError,
    AdminScriptValidationError,
    validate_crd_yaml,
    validate_field_manager,
)

ensure_istioctl = _gateway_providers.ensure_istioctl
_DEFAULT_ENSURE_ISTIOCTL = _gateway_providers.ensure_istioctl
resolve_chart_crds = _remediation.resolve_chart_crds
_DEFAULT_RESOLVE_CHART_CRDS = _remediation.resolve_chart_crds
invalidate_cluster_discovery_cache = _gateway_crds.invalidate_cluster_discovery_cache
_DEFAULT_INVALIDATE_DISCOVERY_CACHE = _gateway_crds.invalidate_cluster_discovery_cache

__all__ = [
    "EXECUTION_STALE_SECONDS",
    "HEARTBEAT_SECONDS",
    "ExecutionInProgress",
    "acquire",
    "cancel",
    "complete",
    "completed_at",
    "completed_plan_hash",
    "OperationExecutionError",
    "OperationPermissionError",
    "OperationUnauthorizedError",
    "OperationWaitFailedError",
    "enabled_steps",
    "execute_lens_operation",
    "execute_user_operation",
    "finalize",
    "heartbeat",
    "is_completed",
    "mark_operation",
    "mark_operations",
    "now_utc",
    "operations",
    "refresh",
    "release",
    "state",
]

#: A run whose heartbeat is older than this can be taken over.
EXECUTION_STALE_SECONDS = 300
logger = logging.getLogger(__name__)
#: Long-running steps refresh the heartbeat at this interval.
HEARTBEAT_SECONDS = 30


class ExecutionInProgress(Exception):  # noqa: N818 - name fixed by the design contract
    """Another worker holds a live execution lock for the cluster."""


def _now() -> datetime:
    return datetime.now(UTC)


def now_utc() -> datetime:
    """Current UTC time; split out so tests can observe the same clock."""

    return _now()


def _dao() -> ClusterDao:
    return ClusterDao()


def acquire(cluster_id: str, *, now: datetime | None = None) -> str:
    """Acquire the execution lock and return its token.

    Takes over an idle or stale lock; a live lock raises
    :class:`ExecutionInProgress`. Acquiring resets the cancel flag and clears
    both ledgers and the completion columns.

    M3b contract: ``admin-handoff/verify`` must call this as the run's first
    acquire and return the token; the following user operations reuse that
    token. It records ``admin_done`` only after acquiring, because a later
    acquire would clear the ledger.
    """

    moment = now or _now()
    stale_before = moment - timedelta(seconds=EXECUTION_STALE_SECONDS)
    token = uuid4().hex
    if not _dao().try_acquire_execution(cluster_id, token, now=moment, stale_before=stale_before):
        raise ExecutionInProgress(f"cluster {cluster_id!r} already has an active execution")
    return token


def refresh(cluster_id: str, token: str, *, now: datetime | None = None) -> bool:
    """Refresh the heartbeat for ``token``; false when the token is not the live one."""

    moment = now or _now()
    current = _dao().get_execution_state(cluster_id)
    if not current or current.get("token") != token:
        return False
    heartbeat = current.get("heartbeat_at")
    if heartbeat is None:
        return False
    if heartbeat < moment - timedelta(seconds=EXECUTION_STALE_SECONDS):
        # The run already expired; a new worker may take over instead of
        # resurrecting a dead heartbeat.
        return False
    return _dao().refresh_execution_heartbeat(cluster_id, token, moment)


def cancel(cluster_id: str, token: str, *, force: bool = False) -> bool:
    """Request cancellation for the run holding ``token`` (or any live run)."""

    return _dao().request_execution_cancel(cluster_id, token, force=force)


@asynccontextmanager
async def heartbeat(
    cluster_id: str,
    token: str,
    *,
    interval: float = HEARTBEAT_SECONDS,
) -> AsyncIterator[None]:
    """Refresh the lock heartbeat while a long-running step is executing.

    The refresh task starts when the context is entered and is cancelled on
    exit, including on an exception. A failed refresh is ignored: the next step
    still reloads the lock and fails closed if the run expired or was taken
    over.
    """

    async def _beat() -> None:
        while True:
            await asyncio.sleep(interval)
            refresh(cluster_id, token)

    task = asyncio.create_task(_beat())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def release(cluster_id: str, token: str) -> bool:
    """Clear the lock, heartbeat and cancel flag when ``token`` still owns it."""

    return _dao().release_execution(cluster_id, token)


def complete(
    cluster_id: str,
    token: str | None,
    *,
    now: datetime | None = None,
    plan_hash: str | None = None,
) -> bool:
    """Complete the run owned by ``token`` and record the plan hash it completed."""

    if not token:
        return False
    return _dao().complete_execution(cluster_id, token, now=now, plan_hash=plan_hash)


def finalize(cluster_id: str, token: str | None, *, plan_hash: str, now: datetime | None = None) -> bool:
    """Atomically set ``draft=false`` and release the run token."""

    if not token:
        return False
    from llm_d_lens.cluster import registry  # noqa: PLC0415 - avoid an import cycle

    # A draft may have persisted a live Gateway UID or a legacy authz alias
    # during execution. Reject completion when another finalized record won
    # the race, before the draft becomes resolvable and makes the index
    # ambiguous.
    registry._require_unclaimed_gateway_uid(cluster_id)  # noqa: SLF001 - same package invariant
    registry._require_unclaimed_legacy_authz_ids(cluster_id)  # noqa: SLF001 - same package invariant
    finalized = _dao().finalize_execution(cluster_id, token, now=now, plan_hash=plan_hash)
    if finalized:
        # The guards above built both indexes while the row was still a draft.
        # Rebuild them so the new finalized record resolves /authorize
        # immediately, without waiting for an unrelated registry update.
        registry.invalidate_gateway_uid_index()
        registry.invalidate_legacy_authz_index()
    return finalized


def completed_plan_hash(cluster_id: str) -> str | None:
    """Plan hash recorded by the most recent finalized run."""

    return _dao().get_execution_completed_plan_hash(cluster_id)


def is_completed(cluster_id: str, plan_hash: str | None = None) -> bool:
    """Whether this cluster's run completed for ``plan_hash`` (or any run when omitted)."""

    return _dao().is_execution_completed(cluster_id, plan_hash)


def completed_at(cluster_id: str) -> datetime | None:
    """When this cluster's current plan run completed, or ``None``."""

    return _dao().get_execution_completed_at(cluster_id)


def mark_operation(cluster_id: str, token: str | None, operation_id: str, status: str) -> bool:
    """Record an operation status for the run owned by ``token``.

    M3b's verify path acquires the run first and then records ``admin_done``;
    user operations reuse that token. Never acquire after marking admin done,
    because a new acquire clears the operation ledger.
    """

    if not token:
        return False
    return _dao().mark_execution_operation(cluster_id, token, operation_id, status)


def mark_operations(cluster_id: str, token: str | None, statuses: dict[str, str]) -> bool:
    """Atomically record several operation statuses for the run owned by ``token``."""

    if not token:
        return False
    return _dao().mark_execution_operations(cluster_id, token, statuses)


def operations(cluster_id: str) -> dict[str, str] | None:
    """Return the current plan's operation ledger (``None`` for an unknown cluster)."""

    return _dao().get_execution_operations(cluster_id)


def state(cluster_id: str) -> dict[str, Any] | None:
    """Return the raw lock row, or ``None`` when the cluster does not exist."""

    return _dao().get_execution_state(cluster_id)


class OperationExecutionError(Exception):
    """A user or lens operation could not be applied."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "operation_failed",
        operation_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.operation_id = operation_id
        self.extra = dict(extra or {})


class OperationPermissionError(OperationExecutionError):
    """The edit kubeconfig was rejected by the API server."""

    def __init__(self, operation_id: str) -> None:
        super().__init__(
            f"Operation {operation_id!r} was rejected by Kubernetes permissions",
            status_code=403,
            code="kubernetes_permission_denied",
            operation_id=operation_id,
        )


class OperationUnauthorizedError(OperationExecutionError):
    """The edit kubeconfig is invalid or expired."""

    def __init__(self, operation_id: str) -> None:
        super().__init__(
            f"Operation {operation_id!r} could not authenticate to Kubernetes",
            status_code=401,
            code="kubeconfig_unauthorized",
            operation_id=operation_id,
        )


class OperationWaitFailedError(OperationExecutionError):
    """An operation applied but did not become ready."""

    def __init__(self, operation_id: str, wait_kind: str, *, detail: str | None = None) -> None:
        message = f"Operation {operation_id!r} did not pass its {wait_kind} wait"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(
            message,
            status_code=504,
            code="operation_wait_failed",
            operation_id=operation_id,
        )


def _operation_runner(cluster_id: str) -> Any:
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    return scoped_runner(cluster_id)


async def _run_operation_command(
    runner: Any,
    argv: list[str],
    *,
    operation_id: str,
    input: str | None = None,  # noqa: A002 - subprocess-compatible public keyword
    timeout: float = 300,
) -> CommandResult:
    try:
        result = await runner.run(argv, input=input, timeout=timeout)
    except (FileNotFoundError, TimeoutError, OSError) as error:
        raise OperationExecutionError(
            f"operation {operation_id!r} could not run {argv[0]}: {error}",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        ) from error
    if not isinstance(result, CommandResult):
        raise OperationExecutionError(
            f"operation {operation_id!r} returned an invalid command result",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    if result.returncode != 0:
        if command_result_is_forbidden(result):
            raise OperationPermissionError(operation_id)
        if command_result_is_unauthorized(result):
            raise OperationUnauthorizedError(operation_id)
        raise OperationExecutionError(
            f"operation {operation_id!r} failed",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    return result


def _secret_copy_value(payload: str, key: str) -> str:
    import base64  # noqa: PLC0415

    try:
        data = json.loads(payload or "{}").get("data", {})
    except json.JSONDecodeError as error:
        raise OperationExecutionError(
            "source Secret returned invalid JSON",
            status_code=502,
            code="operation_failed",
        ) from error
    encoded = data.get(key) if isinstance(data, dict) else None
    if not isinstance(encoded, str):
        raise OperationExecutionError(
            f"source Secret is missing key {key!r}",
            status_code=502,
            code="operation_failed",
        )
    try:
        return base64.b64decode(encoded).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as error:
        raise OperationExecutionError(
            f"source Secret key {key!r} is not UTF-8 text",
            status_code=502,
            code="operation_failed",
        ) from error


def _inject_secret_values(
    documents: list[dict[str, Any]],
    *,
    secret_values: dict[str, str],
    copy_data: str | None = None,
    copy_key: str | None = None,
) -> None:
    for document in documents:
        if document.get("kind") != "Secret":
            continue
        string_data = document.setdefault("stringData", {})
        if not isinstance(string_data, dict):
            raise OperationExecutionError(
                "Secret manifest has invalid stringData",
                status_code=400,
                code="operation_invalid",
            )
        for key, value in secret_values.items():
            string_data[key] = value
        if copy_data is not None and copy_key is not None:
            string_data[copy_key] = copy_data


def _inject_proxy_env(documents: list[dict[str, Any]], cluster_id: str) -> None:
    from llm_d_lens.cluster.service import resolve_proxy_env  # noqa: PLC0415

    values = resolve_proxy_env(cluster_id)
    if not values:
        return
    environment = [{"name": name, "value": value} for name, value in sorted(values.items())]
    for document in documents:
        kind = document.get("kind")
        if kind in {"Deployment", "DaemonSet", "StatefulSet", "Job", "ReplicaSet"}:
            pod_spec = document.get("spec", {}).get("template", {}).get("spec", {})
        elif kind == "Pod":
            pod_spec = document.get("spec", {})
        else:
            continue
        if not isinstance(pod_spec, dict):
            continue
        for container_key in ("initContainers", "containers"):
            for container in pod_spec.get(container_key, []) or []:
                if not isinstance(container, dict):
                    continue
                proxy_names = set(values)
                existing = [item for item in container.get("env", []) or [] if isinstance(item, dict)]
                remaining = [item for item in existing if item.get("name") not in proxy_names]
                remaining.extend(environment)
                container["env"] = remaining


def _apply_args(
    apply: Any,
    *,
    namespace: str | None,
    field_manager: str | None = None,
) -> list[str]:
    args = ["kubectl", "apply"]
    options = apply.apply_options
    if options is not None and options.server_side:
        args.append("--server-side")
    if options is not None and options.force_conflicts:
        args.append("--force-conflicts")
    if field_manager:
        try:
            validated_manager = validate_field_manager(field_manager)
        except AdminScriptValidationError as error:
            raise OperationExecutionError(
                str(error),
                status_code=400,
                code="operation_invalid",
            ) from error
        args.append(f"--field-manager={validated_manager}")
    if options is not None and options.timeout_seconds:
        args.append(f"--timeout={int(options.timeout_seconds)}s")
    if namespace:
        args.extend(["--namespace", namespace])
    args.extend(["-f", "-"])
    return args


def _wait_command(wait: Any, remaining: int) -> list[str]:
    timeout = f"--timeout={max(1, remaining)}s"
    namespace = ["--namespace", wait.namespace] if wait.namespace else []
    if wait.kind == "rollout":
        return ["kubectl", "rollout", "status", wait.target, *namespace, timeout]
    if wait.kind == "pvc-bound":
        return ["kubectl", "wait", "--for=jsonpath={.status.phase}=Bound", wait.target, *namespace, timeout]
    if wait.kind == "job-complete" and wait.target.startswith("jobs-by-label/"):
        return [
            "kubectl",
            "wait",
            "--for=condition=Complete",
            f"--selector={wait.target.removeprefix('jobs-by-label/')}",
            "jobs",
            *namespace,
            timeout,
        ]
    if wait.kind == "job-complete":
        return ["kubectl", "wait", "--for=condition=Complete", wait.target, *namespace, timeout]
    if wait.kind == "crd-established":
        return ["kubectl", "wait", "--for=condition=Established", wait.target, timeout]
    if wait.kind == "gateway-programmed":
        return ["kubectl", "wait", "--for=condition=Programmed", wait.target, *namespace, timeout]
    if wait.kind == "helm":
        return ["helm", "status", wait.target, *namespace]
    raise OperationExecutionError(
        f"unsupported wait kind {wait.kind!r}",
        status_code=400,
        code="operation_invalid",
    )


async def _run_wait_command(
    runner: Any,
    argv: list[str],
    *,
    operation_id: str,
    timeout: float,
) -> CommandResult:
    """Run a readiness command, preserving non-zero status for polling."""
    try:
        result = await runner.run(argv, timeout=timeout)
    except (FileNotFoundError, TimeoutError, OSError) as error:
        raise OperationExecutionError(
            f"operation {operation_id!r} could not run {argv[0]}: {error}",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        ) from error
    if not isinstance(result, CommandResult):
        raise OperationExecutionError(
            f"operation {operation_id!r} returned an invalid command result",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    if result.returncode != 0 and command_result_is_forbidden(result):
        raise OperationPermissionError(operation_id)
    if result.returncode != 0 and command_result_is_unauthorized(result):
        raise OperationUnauthorizedError(operation_id)
    return result


def _daemonset_matches_group(item: dict[str, Any], pairs: list[tuple[str, str]]) -> bool:
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "").lower()
    namespace = str(metadata.get("namespace") or "")
    labels = {str(k): str(v) for k, v in (metadata.get("labels") or {}).items()}
    for key, value in pairs:
        if key == "name_contains":
            if value.lower() not in name:
                return False
        elif key == "name":
            if value.lower() != name:
                return False
        elif key == "namespace":
            if value != namespace:
                return False
        elif key == "label":
            lk, _, lv = value.partition("=")
            if labels.get(lk) != lv:
                return False
        elif labels.get(key) != value:
            return False
    return True


def _daemonset_ready_for_target(items: list[Any], target: str) -> bool:
    groups: list[list[tuple[str, str]]] = []
    for raw_group in target.split(";"):
        pairs = []
        for raw_pair in raw_group.split(","):
            pair = raw_pair.strip()
            if not pair or "=" not in pair:
                continue
            key, _, value = pair.partition("=")
            if key and value:
                pairs.append((key, value))
        if pairs:
            groups.append(pairs)
    if not groups:
        return False
    for item in items:
        if not isinstance(item, dict):
            continue
        status = item.get("status") or {}
        desired = int(status.get("desiredNumberScheduled") or 0)
        ready = int(status.get("numberReady") or 0)
        if desired <= 0 or ready < desired:
            continue
        if any(_daemonset_matches_group(item, group) for group in groups):
            return True
    return False


async def _check_driver_ready(
    runner: Any,
    *,
    operation_id: str,
    target: str,
    timeout: float,
    allow_forbidden: bool = False,
) -> bool:
    try:
        result = await _run_wait_command(
            runner,
            ["kubectl", "get", "daemonsets", "--all-namespaces", "-o", "json"],
            operation_id=operation_id,
            timeout=timeout,
        )
    except (OperationPermissionError, OperationExecutionError):
        if allow_forbidden:
            return False
        raise
    if result.returncode != 0:
        return False
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return False
    items = payload.get("items", []) if isinstance(payload, dict) else []
    return _daemonset_ready_for_target(items if isinstance(items, list) else [], target)


_WAIT_SUBPROCESS_GRACE_SECONDS = 10
_WAIT_SLICE_SECONDS = 60
_GATEWAY_WAIT_SLICE_SECONDS = 15
_POLL_COMMAND_SLICE_SECONDS = 30
_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_DNS1123_SUBDOMAIN_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$")
_NODEPORT_CAPABLE_PROVIDERS = frozenset({"istio", "envoy-ai-gateway", "agentgateway"})


def _gateway_wait_target(wait: Any) -> tuple[str, str] | None:
    target = getattr(wait, "target", None)
    namespace = getattr(wait, "namespace", None)
    if not isinstance(target, str) or not isinstance(namespace, str) or not namespace:
        return None
    if len(namespace) > 63 or not _DNS1123_LABEL_RE.fullmatch(namespace):
        return None
    kind, sep, name = target.partition("/")
    if sep != "/" or kind != "gateway" or not name or "/" in name:
        return None
    if len(name) > 246 or not _DNS1123_SUBDOMAIN_RE.fullmatch(name):
        return None
    if any(len(label) > 63 for label in name.split(".")):
        return None
    return name, namespace


def _parse_kubectl_json_object(stdout: str | None) -> dict[str, Any] | None:
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if isinstance(payload.get("items"), list):
        items = payload["items"]
        first = items[0] if items else None
        return first if isinstance(first, dict) else None
    return payload


def _gateway_has_condition(
    gateway_obj: Mapping[str, Any] | None,
    *,
    condition_type: str,
    status: str,
    reason: str | None = None,
) -> bool:
    if not isinstance(gateway_obj, Mapping):
        return False
    status_obj = gateway_obj.get("status")
    if not isinstance(status_obj, Mapping):
        return False
    conditions = status_obj.get("conditions")
    if not isinstance(conditions, list):
        return False
    for condition in conditions:
        if not isinstance(condition, Mapping):
            continue
        if condition.get("type") != condition_type or str(condition.get("status")) != status:
            continue
        if reason is not None and condition.get("reason") != reason:
            continue
        return True
    return False


def _gateway_has_address_not_assigned(gateway_obj: Mapping[str, Any] | None) -> bool:
    return _gateway_has_condition(
        gateway_obj,
        condition_type="Programmed",
        status="False",
        reason="AddressNotAssigned",
    )


def _gateway_is_accepted(gateway_obj: Mapping[str, Any] | None) -> bool:
    return _gateway_has_condition(gateway_obj, condition_type="Accepted", status="True")


def _service_has_pending_load_balancer(service_obj: Mapping[str, Any] | None) -> bool:
    if not isinstance(service_obj, Mapping):
        return False
    spec = service_obj.get("spec")
    if not isinstance(spec, Mapping) or spec.get("type") != "LoadBalancer":
        return False
    status = service_obj.get("status")
    lb = status.get("loadBalancer") if isinstance(status, Mapping) else None
    ingress = lb.get("ingress") if isinstance(lb, Mapping) else None
    return not ingress


async def _maybe_fallback_gateway_to_nodeport(
    runner: Any,
    operation: Any,
    wait: Any,
    *,
    deadline: float,
    failed_slices: int = 1,
) -> bool:
    if getattr(operation, "id", None) != "gateway.manifests":
        return False
    parsed_target = _gateway_wait_target(wait)
    if parsed_target is None:
        return False
    manifests = getattr(getattr(operation, "apply", None), "manifests", None) or ()
    manifest_provider = _remediation.detect_gateway_provider_from_manifests(manifests)
    if manifest_provider is not None and manifest_provider not in _NODEPORT_CAPABLE_PROVIDERS:
        return False
    if manifest_provider is not None:
        explicit_service_type, _ = _remediation.gateway_manifest_service_config(manifests, manifest_provider)
        if explicit_service_type and explicit_service_type.lower() in {"nodeport", "clusterip"}:
            return False
    remaining_seconds = deadline - time.monotonic()
    if remaining_seconds <= 0:
        return False
    gateway_name, gateway_namespace = parsed_target
    get_slice = min(max(1, int(remaining_seconds)), _GATEWAY_WAIT_SLICE_SECONDS)
    get_result = await _run_wait_command(
        runner,
        ["kubectl", "get", wait.target, "--namespace", gateway_namespace, "-o", "json"],
        operation_id=operation.id,
        timeout=get_slice + _WAIT_SUBPROCESS_GRACE_SECONDS,
    )
    if get_result.returncode != 0:
        return False
    gateway_obj = _parse_kubectl_json_object(get_result.stdout)
    provider = manifest_provider or _remediation.detect_gateway_provider_from_payload(gateway_obj)
    if provider not in _NODEPORT_CAPABLE_PROVIDERS:
        return False
    explicit_service_type, node_port = _remediation.gateway_manifest_service_config(manifests, provider)
    if explicit_service_type and explicit_service_type.lower() in {"nodeport", "clusterip"}:
        return False
    if not _gateway_has_address_not_assigned(gateway_obj):
        if failed_slices < 2 or not _gateway_is_accepted(gateway_obj):
            return False
        svc_query = _remediation.gateway_backing_service_query(provider, gateway_name, gateway_namespace)
        if svc_query is None:
            return False
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            return False
        svc_namespace, svc_selector = svc_query
        svc_slice = min(max(1, int(remaining_seconds)), _GATEWAY_WAIT_SLICE_SECONDS)
        svc_result = await _run_wait_command(
            runner,
            ["kubectl", "get", "svc", "-l", svc_selector, "--namespace", svc_namespace, "-o", "json"],
            operation_id=operation.id,
            timeout=svc_slice + _WAIT_SUBPROCESS_GRACE_SECONDS,
        )
        if svc_result.returncode != 0:
            return False
        if not _service_has_pending_load_balancer(_parse_kubectl_json_object(svc_result.stdout)):
            return False
    if time.monotonic() >= deadline:
        return False

    try:
        resource_doc, patch_dict = _remediation.gateway_nodeport_fallback_spec(
            provider,
            gateway_name,
            gateway_namespace,
            node_port,
        )
    except AdminScriptValidationError:
        return False
    await _run_operation_command(
        runner,
        ["kubectl", "apply", "--namespace", gateway_namespace, "-f", "-"],
        operation_id=operation.id,
        input=yaml_dumps(resource_doc, sort_keys=False),
        timeout=60,
    )
    patch_payload = json.dumps(patch_dict, separators=(",", ":"))
    await _run_operation_command(
        runner,
        [
            "kubectl",
            "patch",
            wait.target,
            "--namespace",
            gateway_namespace,
            "--type=merge",
            "-p",
            patch_payload,
        ],
        operation_id=operation.id,
        timeout=60,
    )
    return True


async def _wait_for_operation(runner: Any, operation: Any, wait: Any) -> None:
    deadline = time.monotonic() + max(1, int(wait.timeout_seconds))
    nodeport_retried = False
    failed_gateway_slices = 0
    while True:
        remaining = max(1, int(deadline - time.monotonic()))
        if wait.kind == "node-label":
            slice_seconds = min(remaining, _POLL_COMMAND_SLICE_SECONDS)
            result = await _run_wait_command(
                runner,
                ["kubectl", "get", "nodes", "-l", wait.target, "-o", "name"],
                operation_id=operation.id,
                timeout=slice_seconds + _WAIT_SUBPROCESS_GRACE_SECONDS,
            )
            if (result.stdout or "").strip():
                return
        elif wait.kind == "driver-status":
            slice_seconds = min(remaining, _POLL_COMMAND_SLICE_SECONDS)
            if await _check_driver_ready(
                runner,
                operation_id=operation.id,
                target=wait.target,
                timeout=slice_seconds + _WAIT_SUBPROCESS_GRACE_SECONDS,
            ):
                return
        else:
            if wait.kind == "gateway-programmed":
                slice_seconds = min(remaining, _GATEWAY_WAIT_SLICE_SECONDS)
            elif wait.kind == "helm":
                slice_seconds = min(remaining, _POLL_COMMAND_SLICE_SECONDS)
            else:
                slice_seconds = min(remaining, _WAIT_SLICE_SECONDS)
            result = await _run_wait_command(
                runner,
                _wait_command(wait, slice_seconds),
                operation_id=operation.id,
                timeout=slice_seconds + _WAIT_SUBPROCESS_GRACE_SECONDS,
            )
            if result.returncode == 0:
                return
            if wait.kind == "gateway-programmed":
                failed_gateway_slices += 1
                if not nodeport_retried and await _maybe_fallback_gateway_to_nodeport(
                    runner,
                    operation,
                    wait,
                    deadline=deadline,
                    failed_slices=failed_gateway_slices,
                ):
                    nodeport_retried = True
                    deadline = time.monotonic() + max(1, int(wait.timeout_seconds))
                    continue
        if time.monotonic() >= deadline:
            raise OperationWaitFailedError(operation.id, wait.kind)
        await asyncio.sleep(1)


async def _wait_for_image_prepull(
    cluster_id: str,
    operation: Any,
    wait: Any,
    runner: Any,
    on_progress: Callable[[str], Awaitable[None]] | None,
    on_progress_items: Callable[[list[dict[str, str]]], Awaitable[None]] | None = None,
) -> None:
    """Wait for the prepull rollout in slices, reporting per-image progress.

    Large model-server images can take many minutes on a slow registry, so a
    single long ``kubectl rollout status`` would hide progress. Each slice stays
    bounded (``_WAIT_SLICE_SECONDS``) like every other wait; between slices the
    per-image readiness is read and published to the execution view.

    ``on_progress`` keeps receiving the short text detail. The optional
    ``on_progress_items`` receives the structured per-image list
    (``[{"label": ..., "state": ...}, ...]``) for the record's ``progressItems``.
    """
    from llm_d_lens.cluster.images import (  # noqa: PLC0415
        image_prepull_progress_items,
        image_prepull_progress_message,
        image_prepull_status,
    )

    deadline = time.monotonic() + max(1, int(wait.timeout_seconds))
    last_message: str | None = None
    last_items: list[dict[str, str]] | None = None

    async def _publish() -> dict[str, Any]:
        nonlocal last_message, last_items
        status = await image_prepull_status(cluster_id, runner=runner)
        message = image_prepull_progress_message(status)
        if on_progress is not None and message != last_message:
            await on_progress(message)
            last_message = message
        if on_progress_items is not None:
            items = image_prepull_progress_items(status)
            if items != last_items:
                await on_progress_items(items)
                last_items = items
        return status

    def _failed_detail(status: dict[str, Any]) -> str:
        images = status.get("images") or []
        failed: list[str] = []
        for entry in images:
            if entry.get("state") != "failed":
                continue
            name = str(entry.get("name") or "")
            message = str(entry.get("message") or "").strip()
            if name and message:
                failed.append(f"{name}: {message}")
            elif name:
                failed.append(name)
        detail = ", ".join(failed)
        return "pull failed for: " + (detail or "unknown images")

    # Publish immediately so the view shows the images before the first wait
    # slice (the pull can be long and the first slice hides the list).
    status = await _publish()
    if status.get("state") == "ready":
        return
    if status.get("state") == "failed":
        raise OperationWaitFailedError(operation.id, wait.kind, detail=_failed_detail(status))

    while True:
        remaining = max(1, int(deadline - time.monotonic()))
        slice_seconds = min(remaining, _WAIT_SLICE_SECONDS)
        result = await _run_wait_command(
            runner,
            _wait_command(wait, slice_seconds),
            operation_id=operation.id,
            timeout=slice_seconds + _WAIT_SUBPROCESS_GRACE_SECONDS,
        )
        status = await _publish()
        if result.returncode == 0 or status.get("state") == "ready":
            return
        images = status.get("images") or []
        if status.get("state") == "failed":
            raise OperationWaitFailedError(operation.id, wait.kind, detail=_failed_detail(status))
        if time.monotonic() >= deadline:
            if not images:
                detail = "Image pre-pull DaemonSet did not become ready. Retry; images already pulled are cached."
            else:
                waiting = [str(entry.get("name") or "") for entry in images if entry.get("state") != "ready"]
                detail = (
                    "still pulling: "
                    + ", ".join(name for name in waiting if name)
                    + ". Retry; images already pulled are cached."
                )
            raise OperationWaitFailedError(operation.id, wait.kind, detail=detail)
        await asyncio.sleep(1)


def _validate_argv(operation_id: str, raw_argv: Any) -> list[str]:
    if isinstance(raw_argv, (str, bytes)) or raw_argv is None:
        argv: list[Any] = []
    else:
        try:
            argv = list(raw_argv)
        except TypeError:
            argv = []
    if not argv or any(not isinstance(arg, str) for arg in argv) or not argv[0].strip():
        raise OperationExecutionError(
            f"operation {operation_id!r} has an empty or invalid command argv",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        )
    return argv


def _reject_unexpected_tool(operation_id: str, apply: Any) -> None:
    if getattr(apply, "tool", None) is not None or getattr(apply, "tool_version", None) is not None:
        raise OperationExecutionError(
            f"operation {operation_id!r} does not support tool resolution for apply kind {apply.kind!r}",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        )


async def _resolve_command_argv(operation_id: str, apply: Any) -> list[str]:
    argv = _validate_argv(operation_id, getattr(apply, "argv", None))
    tool = getattr(apply, "tool", None)
    tool_version = getattr(apply, "tool_version", None)
    if tool is None:
        if tool_version is not None:
            raise OperationExecutionError(
                f"operation {operation_id!r} specifies tool_version without tool",
                status_code=400,
                code="operation_invalid",
                operation_id=operation_id,
            )
        return argv
    if tool != "istioctl":
        raise OperationExecutionError(
            f"operation {operation_id!r} requires unsupported tool {tool!r}",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        )
    if argv[0] != "istioctl":
        raise OperationExecutionError(
            f"operation {operation_id!r} tool {tool!r} does not match command {argv[0]!r}",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        )
    try:
        version = _gateway_providers.validate_istioctl_version(tool_version)
    except ValueError as error:
        raise OperationExecutionError(
            f"operation {operation_id!r} has invalid {tool} version {tool_version!r}: {error}",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        ) from error
    istioctl_resolver = (
        ensure_istioctl if ensure_istioctl is not _DEFAULT_ENSURE_ISTIOCTL else _gateway_providers.ensure_istioctl
    )
    try:
        resolved = await asyncio.to_thread(istioctl_resolver, version)
    except OperationExecutionError:
        raise
    except Exception as error:
        raise OperationExecutionError(
            f"operation {operation_id!r} could not obtain {tool} {version}: {error}",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        ) from error
    if not isinstance(resolved, (str, os.PathLike)):
        raise OperationExecutionError(
            f"operation {operation_id!r} could not obtain {tool} {version}: invalid path {resolved!r}",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    binary = os.fspath(resolved)
    if not isinstance(binary, str) or not binary.strip():
        raise OperationExecutionError(
            f"operation {operation_id!r} could not obtain {tool} {version}: empty path",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    argv[0] = binary
    return argv


async def _detect_operation_nfd_state(
    runner: Any,
    *,
    operation_id: str,
    coexistence: Any,
) -> NfdState:
    try:
        return await detect_nfd_state(
            runner,
            release_name=coexistence.release_name,
            release_namespace=coexistence.release_namespace,
        )
    except NfdUnauthorizedError as error:
        raise OperationUnauthorizedError(operation_id) from error
    except NfdPermissionError as error:
        raise OperationPermissionError(operation_id) from error
    except NfdAccessError as error:
        raise OperationExecutionError(
            str(error),
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        ) from error


async def _apply_operation_nfd_rules(
    runner: Any,
    *,
    operation_id: str,
    feature_rules: tuple[Mapping[str, Any], ...],
) -> None:
    try:
        await apply_nfd_feature_rules(runner, feature_rules)
    except NfdUnauthorizedError as error:
        raise OperationUnauthorizedError(operation_id) from error
    except NfdPermissionError as error:
        raise OperationPermissionError(operation_id) from error
    except NfdAccessError as error:
        raise OperationExecutionError(
            str(error),
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        ) from error


async def _ensure_cluster_schedulable_for_op(runner: Any, operation_id: str) -> None:
    try:
        await ensure_cluster_schedulable(runner=runner)
    except ClusterUnschedulableError as error:
        raise OperationExecutionError(
            error.report.summary,
            status_code=422,
            code="cluster_unschedulable",
            operation_id=operation_id,
        ) from error


async def _ensure_gatewayclass_ownership(
    runner: Any,
    operation_id: str,
    document: Mapping[str, Any],
) -> None:
    """Reuse an existing matching GatewayClass; create it only when absent.

    A different controller on the same name is a blocking conflict: Lens must
    never modify an administrator-owned GatewayClass.
    """

    metadata = document.get("metadata") or {}
    name = str(metadata.get("name") or "")
    expected = str((document.get("spec") or {}).get("controllerName") or "")
    if not name or not expected:
        raise OperationExecutionError(
            f"operation {operation_id!r} has an invalid GatewayClass manifest",
            status_code=400,
            code="operation_invalid",
            operation_id=operation_id,
        )
    existing = await _run_wait_command(
        runner,
        ["kubectl", "get", "gatewayclass", name, "-o", "json"],
        operation_id=operation_id,
        timeout=30,
    )
    if existing.returncode == 0:
        try:
            payload = json.loads(existing.stdout or "{}")
        except json.JSONDecodeError as error:
            raise OperationExecutionError(
                f"could not read GatewayClass {name!r}: {error}",
                status_code=502,
                code="operation_failed",
                operation_id=operation_id,
            ) from error
        actual = str((payload.get("spec") or {}).get("controllerName") or "")
        if actual != expected:
            raise OperationExecutionError(
                f"GatewayClass {name!r} already exists with controller {actual!r}; Lens requires {expected!r}",
                status_code=409,
                code="gatewayclass_conflict",
                operation_id=operation_id,
            )
        return
    if not command_output_is_not_found(f"{existing.stderr or ''} {existing.stdout or ''}"):
        raise OperationExecutionError(
            f"could not read GatewayClass {name!r}: {existing.stderr or existing.stdout}",
            status_code=502,
            code="operation_failed",
            operation_id=operation_id,
        )
    await _run_operation_command(
        runner,
        ["kubectl", "apply", "-f", "-"],
        operation_id=operation_id,
        input=yaml_dumps(document, sort_keys=False),
        timeout=60,
    )


async def _execute_operation_apply(
    cluster_id: str,
    operation: Any,
    *,
    runner: Any,
    secret_values: dict[str, str],
    nfd_state: NfdState | None = None,
) -> None:
    import copy  # noqa: PLC0415

    apply = operation.apply
    if apply.kind == "command":
        argv = await _resolve_command_argv(operation.id, apply)
        configured_timeout = (
            int(apply.apply_options.timeout_seconds)
            if apply.apply_options is not None and apply.apply_options.timeout_seconds > 0
            else None
        )
        is_istioctl = getattr(apply, "tool", None) == "istioctl" or (bool(apply.argv) and apply.argv[0] == "istioctl")
        is_long_command = is_istioctl or (bool(apply.argv) and apply.argv[0] == "helm")
        timeout = configured_timeout or (900 if is_long_command else 300)
        helm_target = extract_helm_upgrade_target(argv)
        if helm_target is not None or is_istioctl:
            await _ensure_cluster_schedulable_for_op(runner, operation.id)
        if helm_target is not None:
            await recover_pending_helm_release(runner, helm_target[0], helm_target[1])
        await _run_operation_command(
            runner,
            argv,
            operation_id=operation.id,
            input=apply.stdin,
            timeout=timeout,
        )
        return
    if apply.kind == "helm":
        _reject_unexpected_tool(operation.id, apply)
        argv = _validate_argv(operation.id, getattr(apply, "argv", None))
        await _ensure_cluster_schedulable_for_op(runner, operation.id)
        configured_timeout = (
            int(apply.apply_options.timeout_seconds)
            if apply.apply_options is not None and apply.apply_options.timeout_seconds > 0
            else None
        )
        timeout = configured_timeout or 900
        stdin_values = apply.stdin
        nfd_coexistence = getattr(apply, "nfd_coexistence", None)
        if nfd_coexistence is not None:
            active_nfd_state = nfd_state or await _detect_operation_nfd_state(
                runner,
                operation_id=operation.id,
                coexistence=nfd_coexistence,
            )
            if active_nfd_state.external_nfd:
                if nfd_coexistence.feature_rules:
                    await _apply_operation_nfd_rules(
                        runner,
                        operation_id=operation.id,
                        feature_rules=nfd_coexistence.feature_rules,
                    )
                if nfd_coexistence.disable_values:
                    stdin_values = merge_helm_values(stdin_values, nfd_coexistence.disable_values)
        helm_target = extract_helm_upgrade_target(argv)
        if helm_target is not None:
            await recover_pending_helm_release(runner, helm_target[0], helm_target[1])
        await _run_operation_command(
            runner,
            argv,
            operation_id=operation.id,
            input=stdin_values,
            timeout=timeout,
        )
        return
    if apply.kind == "manifests_from_chart":
        _reject_unexpected_tool(operation.id, apply)
        source = apply.manifests_source
        if source is None:
            raise OperationExecutionError(
                f"operation {operation.id!r} has no chart source",
                status_code=400,
                code="operation_invalid",
                operation_id=operation.id,
            )
        if apply.apply_options is not None and apply.apply_options.delete_before_apply:
            raise OperationExecutionError(
                f"operation {operation.id!r} uses unsupported delete_before_apply for chart CRDs",
                status_code=400,
                code="operation_invalid",
                operation_id=operation.id,
            )
        field_manager: str | None = None
        if source.field_manager:
            try:
                field_manager = validate_field_manager(source.field_manager)
            except AdminScriptValidationError as error:
                raise OperationExecutionError(
                    str(error),
                    status_code=400,
                    code="operation_invalid",
                    operation_id=operation.id,
                ) from error
        elif source.field_manager is not None and not isinstance(source.field_manager, str):
            raise OperationExecutionError(
                f"operation {operation.id!r} has invalid field_manager",
                status_code=400,
                code="operation_invalid",
                operation_id=operation.id,
            )
        chart_resolver = (
            resolve_chart_crds
            if resolve_chart_crds is not _DEFAULT_RESOLVE_CHART_CRDS
            else _remediation.resolve_chart_crds
        )
        try:
            resolved = await asyncio.to_thread(chart_resolver, source)
            validate_crd_yaml(resolved.yaml, operation.id)
        except (AdminScriptSourceUnavailableError, AdminScriptValidationError) as error:
            raise OperationExecutionError(
                str(error),
                status_code=503,
                code="admin_script_source_unavailable",
                operation_id=operation.id,
            ) from error
        configured_timeout = (
            int(apply.apply_options.timeout_seconds)
            if apply.apply_options is not None and apply.apply_options.timeout_seconds > 0
            else None
        )
        crds_before = await _list_crd_names(runner)
        await _run_operation_command(
            runner,
            _apply_args(apply, namespace=apply.namespace, field_manager=field_manager),
            operation_id=operation.id,
            input=resolved.yaml,
            timeout=configured_timeout or 300,
        )
        crds_after = await _list_crd_names(runner)
        if crds_before is not None and crds_after is not None:
            created = crds_after - crds_before
            declared = _declared_crd_names(operation, resolved_yaml=resolved.yaml)
            if declared:
                created &= declared
            _record_created_crds(cluster_id, operation, created)
        return
    if apply.kind != "manifests":
        raise OperationExecutionError(
            f"operation {operation.id!r} cannot be executed by the user executor",
            status_code=409,
            code="operation_invalid",
            operation_id=operation.id,
        )
    _reject_unexpected_tool(operation.id, apply)
    documents = copy.deepcopy(list(apply.manifests))
    if not documents:
        raise OperationExecutionError(
            f"operation {operation.id!r} has no manifests",
            status_code=400,
            code="operation_invalid",
            operation_id=operation.id,
        )
    if operation.id == "gateway.manifests":
        gatewayclass = next(
            (document for document in documents if document.get("kind") == "GatewayClass"),
            None,
        )
        if gatewayclass is not None:
            await _ensure_gatewayclass_ownership(runner, operation.id, gatewayclass)
            documents = [document for document in documents if document.get("kind") != "GatewayClass"]
        if not documents:
            return
    gateway_uid_substitution: str | None = None
    if operation.id == "gateway.authz" and any("__LENS_GATEWAY_UID__" in str(document) for document in documents):
        from llm_d_lens.cluster import registry  # noqa: PLC0415

        policy_kinds = {"EnvoyFilter", "SecurityPolicy", "AgentgatewayPolicy"}
        gateway_name = ""
        for document in documents:
            if document.get("kind") not in policy_kinds:
                continue
            policy_name = str((document.get("metadata") or {}).get("name") or "")
            if policy_name.endswith("-authz"):
                gateway_name = policy_name[: -len("-authz")]
                break
        namespace = apply.namespace or operation.namespace
        if not gateway_name or not namespace:
            raise OperationExecutionError(
                "gateway.authz cannot resolve its shared Gateway name/namespace",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        try:
            uid_result = await runner.run(
                [
                    "kubectl",
                    "get",
                    "gateway",
                    gateway_name,
                    "-n",
                    namespace,
                    "-o",
                    "jsonpath={.metadata.uid}",
                ],
                timeout=30,
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            raise OperationExecutionError(
                f"gateway.authz could not read the shared Gateway UID: {error}",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            ) from error
        gateway_uid_substitution = (getattr(uid_result, "stdout", "") or "").strip()
        if getattr(uid_result, "returncode", 1) != 0 or not gateway_uid_substitution:
            raise OperationExecutionError(
                "gateway.authz requires the shared Gateway to exist and expose its UID",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        registry.record_gateway_uid(cluster_id, gateway_uid_substitution)
    if apply.inject_proxy_env:
        _inject_proxy_env(documents, cluster_id)
    copy_data = None
    copy_key = None
    if apply.secret_copy is not None:
        copied = await _run_operation_command(
            runner,
            [
                "kubectl",
                "get",
                "secret",
                apply.secret_copy.source_name,
                "--namespace",
                apply.secret_copy.source_namespace,
                "-o",
                "json",
            ],
            operation_id=operation.id,
            timeout=30,
        )
        copy_key = apply.secret_copy.key
        copy_data = _secret_copy_value(copied.stdout or "", copy_key)
    _inject_secret_values(
        documents,
        secret_values=secret_values,
        copy_data=copy_data,
        copy_key=copy_key,
    )
    yaml_text = yaml_dumps_all(documents, sort_keys=False)
    if gateway_uid_substitution:
        yaml_text = yaml_text.replace("__LENS_GATEWAY_UID__", gateway_uid_substitution)
    check_namespace = apply.namespace
    if apply.create_if_absent:
        if not check_namespace:
            for document in documents:
                if document.get("kind") == "Namespace":
                    check_namespace = (document.get("metadata") or {}).get("name")
                    break
        if check_namespace:
            existing = await _run_wait_command(
                runner,
                ["kubectl", "get", "namespace", check_namespace],
                operation_id=operation.id,
                timeout=30,
            )
            if existing.returncode == 0:
                _record_namespace_ownership(cluster_id, check_namespace, created_by_lens=False)
                return
    apply_namespace = None if all(document.get("kind") == "Namespace" for document in documents) else apply.namespace
    if apply.apply_options is not None and apply.apply_options.delete_before_apply:
        await _run_operation_command(
            runner,
            ["kubectl", "delete", "--ignore-not-found", "-f", "-"],
            operation_id=operation.id,
            input=yaml_text,
            timeout=120,
        )
    await _run_operation_command(
        runner,
        _apply_args(apply, namespace=apply_namespace),
        operation_id=operation.id,
        input=yaml_text,
        timeout=300,
    )
    if apply.create_if_absent and check_namespace:
        _record_namespace_ownership(cluster_id, check_namespace, created_by_lens=True)


def _create_if_absent_namespace(operation: Any) -> str | None:
    """The namespace a create-if-absent operation targets, if any."""
    apply = getattr(operation, "apply", None)
    if not getattr(apply, "create_if_absent", False):
        return None
    namespace = str(getattr(apply, "namespace", "") or "").strip()
    if namespace:
        return namespace
    for document in getattr(apply, "manifests", ()) or ():
        if isinstance(document, Mapping) and document.get("kind") == "Namespace":
            name = str((document.get("metadata") or {}).get("name") or "").strip()
            if name:
                return name
    return None


def _record_namespace_ownership(cluster_id: str, namespace: str, *, created_by_lens: bool) -> None:
    """Persist whether Lens created a namespace, for deletion ownership proof."""
    try:
        from llm_d_lens.cluster.component_detection import merge_namespace_ownership  # noqa: PLC0415
        from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

        entry = {
            "createdByLens": bool(created_by_lens),
            "source": "lens",
            "updatedAt": datetime.now(UTC).isoformat(),
        }
        ClusterDao().mutate_component_detections(
            cluster_id, lambda stored: merge_namespace_ownership(stored, {namespace: entry})
        )
    except Exception:  # noqa: BLE001 - ownership evidence is best effort
        logger.warning("Could not record namespace ownership for %s", namespace, exc_info=True)


def _component_spec_for_operation(cluster_id: str, operation: Any) -> Any | None:
    """The detection spec for an operation, when the stored plan can supply it."""
    from llm_d_lens.cluster import component_detection, guard  # noqa: PLC0415

    key = getattr(operation, "component_key", None) or component_detection.operation_component_key(operation)
    if not key:
        return None
    try:
        state = guard.load_plan(cluster_id)
    except Exception:  # noqa: BLE001 - metadata derivation is best effort
        return None
    plan = getattr(state, "plan", None)
    if plan is None:
        return None
    try:
        specs = component_detection.component_specs(plan, cluster_id=cluster_id)
    except Exception:  # noqa: BLE001 - a plan without detection must not fail an install
        return None
    return next((spec for spec in specs if spec.key == str(key)), None)


def _crd_install_metadata(
    cluster_id: str, operation: Any, detected: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None] | None:
    """Authoritative CRD metadata after Lens applied the pinned manifests."""
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415

    raw_metadata = detected.get("metadata") if isinstance(detected.get("metadata"), Mapping) else {}
    raw_required = raw_metadata.get("requiredCrdVersions")
    if raw_required is None:
        raw_required = detected.get("requiredCrdVersions")
    required = component_detection._decode_crd_version_map(raw_required)
    raw_bundles = raw_metadata.get("bundles") if isinstance(raw_metadata.get("bundles"), Mapping) else {}
    bundles: dict[str, dict[str, Any]] = {}
    for bundle, info in raw_bundles.items():
        bundle_info = dict(info) if isinstance(info, Mapping) else {}
        required_version = str(bundle_info.get("requiredVersion") or "").strip()
        if required_version:
            bundle_info["version"] = required_version
            bundle_info["requiredVersion"] = required_version
        bundle_info["status"] = "match"
        bundles[str(bundle)] = bundle_info

    captured_crd_metadata = bool(required) or "requiredCrdVersions" in raw_metadata or "requiredCrdVersions" in detected
    crd_operation = str(getattr(operation, "id", "") or "") in {"gateway.crds", "stack.crds", "lws.crds"} or bool(
        component_detection.operation_installs_crds(operation)
    )
    spec = None
    needs_spec = not required or not bundles or any(not info.get("requiredVersion") for info in bundles.values())
    if needs_spec and (crd_operation or captured_crd_metadata):
        spec = _component_spec_for_operation(cluster_id, operation)
    if spec is not None:
        if not required:
            required = {str(name): str(pinned) for name, pinned in spec.crd_versions if pinned is not None}
        if not bundles and spec.crd_bundles:
            for bundle, names in spec.crd_bundles:
                required_version = next((required[name] for name in names if name in required), None)
                bundles[bundle] = {
                    "version": required_version,
                    "requiredVersion": required_version,
                    "status": "match",
                }
        elif spec.crd_bundles:
            bundle_names = dict(spec.crd_bundles)
            for bundle, info in bundles.items():
                if info.get("requiredVersion"):
                    continue
                required_version = next(
                    (required[name] for name in bundle_names.get(bundle, ()) if name in required), None
                )
                if required_version:
                    info["version"] = required_version
                    info["requiredVersion"] = required_version
    if not required:
        return None
    version = next(iter(required.values()))
    if spec is not None:
        version = next((required[name] for name, _ in spec.crd_versions if name in required), version)
    metadata = {
        "source": "lens",
        "versionVerified": True,
        "versionSource": "lens-apply",
        "crdVersions": dict(required),
        "requiredCrdVersions": dict(required),
        "bundles": bundles,
    }
    return metadata, version


def _helm_argv_with_namespace(argv: Any, namespace: str) -> tuple[str, ...]:
    """Return helm argv with its namespace flag value replaced by ``namespace``."""
    arguments = [str(argument) for argument in (argv or ())]
    found = False
    for index, argument in enumerate(arguments):
        if argument in {"--namespace", "-n"} and index + 1 < len(arguments):
            arguments[index + 1] = namespace
            found = True
        elif argument.startswith("--namespace="):
            arguments[index] = "--namespace=" + namespace
            found = True
        elif argument.startswith("-n="):
            arguments[index] = "-n=" + namespace
            found = True
    if not found:
        arguments.extend(["--namespace", namespace])
    return tuple(arguments)


def _resolve_owned_target_namespace(operation: Any, detected: Mapping[str, Any]) -> Any:
    """Resolve the owned namespace an existing component must be upgraded in.

    Only operations with ``owned_namespaces`` and a helm apply participate. A
    detected namespace outside the static target and owned namespaces fails
    closed; an absent component or missing detected namespace keeps the static
    plan namespace.
    """
    apply = getattr(operation, "apply", None)
    owned = tuple(getattr(apply, "owned_namespaces", ()) or ())
    if not owned or getattr(apply, "kind", None) != "helm":
        return operation
    static = getattr(apply, "namespace", None) or getattr(operation, "namespace", None)
    operation_id = str(getattr(operation, "id", "") or "operation")
    if not static:
        raise OperationExecutionError(
            f"operation {operation_id!r} has owned target namespaces without a static namespace",
            status_code=409,
            code="component_detection_failed",
            operation_id=operation_id,
        )
    allowed = tuple(dict.fromkeys((str(static), *(str(namespace) for namespace in owned))))
    state = str((detected or {}).get("state") or "")
    detected_namespace = str((detected or {}).get("namespace") or "").strip()
    if state == "absent" or not detected_namespace:
        return operation
    if detected_namespace not in allowed:
        raise OperationExecutionError(
            f"operation {operation_id!r} refuses to target namespace {detected_namespace!r}: "
            "not a Lens-owned namespace",
            status_code=409,
            code="component_detection_failed",
            operation_id=operation_id,
        )
    if detected_namespace == str(static):
        return operation
    waits = tuple(
        replace(wait, namespace=detected_namespace)
        if getattr(wait, "kind", None) == "helm" or getattr(wait, "namespace", None)
        else wait
        for wait in (getattr(apply, "wait", ()) or ())
    )
    new_apply = replace(
        apply,
        argv=_helm_argv_with_namespace(getattr(apply, "argv", ()), detected_namespace),
        namespace=detected_namespace,
        wait=waits,
    )
    return replace(operation, namespace=detected_namespace, apply=new_apply)


def _record_component_installed(cluster_id: str, operation: Any, detected: Mapping[str, Any]) -> None:
    """Persist the installed component location separately from the short-lived cache."""
    key = getattr(operation, "component_key", None)
    if not key:
        return
    from llm_d_lens.cluster.component_detection import VERSIONED_COMPONENT_KEYS  # noqa: PLC0415

    crd_install = _crd_install_metadata(cluster_id, operation, detected)
    crd_metadata = crd_install[0] if crd_install is not None else None
    crd_version = crd_install[1] if crd_install is not None else None
    required_version = detected.get("requiredVersion")
    metadata: dict[str, Any] | None = crd_metadata
    is_crd_component = str(key).endswith(".crds") or str(getattr(operation, "id", "")).endswith(".crds")
    if metadata is None and key in VERSIONED_COMPONENT_KEYS and not is_crd_component:
        if not required_version:
            spec = _component_spec_for_operation(cluster_id, operation)
            if spec is not None and spec.required_version:
                required_version = spec.required_version
        metadata = {"versionVerified": True, "versionSource": "lens-apply"}
    try:
        entry = {
            "namespace": getattr(operation, "namespace", None) or detected.get("namespace"),
            "version": crd_version if crd_metadata is not None else (required_version or detected.get("version")),
            "requiredVersion": required_version,
            "state": "installed",
            "source": "lens",
            "updatedAt": datetime.now(UTC).isoformat(),
        }
        if metadata is not None:
            entry["metadata"] = metadata

        def _record(stored: dict[str, Any]) -> dict[str, Any]:
            authoritative = stored.get("authoritative")
            authoritative = dict(authoritative) if isinstance(authoritative, Mapping) else {}
            previous = authoritative.get(key) if isinstance(authoritative.get(key), Mapping) else {}
            merged = {**previous, **entry}
            if previous.get("crdsCreated"):
                merged["crdsCreated"] = previous["crdsCreated"]
            authoritative[key] = merged
            updated = dict(stored)
            updated["authoritative"] = authoritative
            if metadata is not None:
                # A cached ``outdated`` result must not mask the completed
                # upgrade for the rest of the detection TTL.
                updated.pop("cache", None)
            return updated

        ClusterDao().mutate_component_detections(cluster_id, _record)
    except Exception:  # noqa: BLE001 - recording a location must not fail the install
        logger.warning("Could not record installed component %s", key, exc_info=True)


async def _list_crd_names(runner: Any) -> set[str] | None:
    """Current CRD names, or None when they cannot be read (never assume absence)."""
    try:
        result = await runner.run(["kubectl", "get", "crd", "-o", "name"], timeout=30)
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if result.returncode != 0:
        return None
    return {
        line.strip().removeprefix("customresourcedefinition.apiextensions.k8s.io/")
        for line in (result.stdout or "").splitlines()
        if line.strip()
    }


def _declared_crd_names(operation: Any, *, resolved_yaml: str | None = None) -> set[str]:
    """CRD names an operation declares it will install, when the source is known."""
    import yaml  # noqa: PLC0415

    from llm_d_lens.cluster.gateway_crds import REQUIRED_CRDS  # noqa: PLC0415
    from llm_d_lens.cluster.operations import LWS_CRDS  # noqa: PLC0415

    operation_id = str(getattr(operation, "id", "") or "")
    if operation_id in {"gateway.crds", "stack.crds"}:
        return {name for names in REQUIRED_CRDS.values() for name in names}
    if operation_id == "lws.crds":
        return set(LWS_CRDS)
    documents: list[Any] = []
    if resolved_yaml is not None:
        try:
            documents = list(yaml.safe_load_all(resolved_yaml))
        except yaml.YAMLError:
            return set()
    apply = getattr(operation, "apply", None)
    if apply is not None and getattr(apply, "kind", None) == "manifests":
        documents = list(getattr(apply, "manifests", ()) or ())
    return {
        str((document.get("metadata") or {}).get("name") or "")
        for document in documents
        if isinstance(document, Mapping) and document.get("kind") == "CustomResourceDefinition"
    } - {""}


def _record_created_crds(cluster_id: str, operation: Any, created: set[str]) -> None:
    """Persist CRDs this Lens operation created without claiming the component is installed."""
    if not created:
        return
    key = str(getattr(operation, "component_key", "") or f"crd.{operation.id}")
    from llm_d_lens.cluster.component_detection import merge_created_crds  # noqa: PLC0415

    def _record(stored: dict[str, Any]) -> dict[str, Any]:
        return merge_created_crds(stored, {key: sorted(created)})

    try:
        ClusterDao().mutate_component_detections(cluster_id, _record)
    except Exception:  # noqa: BLE001 - recording CRD ownership must not fail the install
        logger.warning("Could not record created CRDs for %s", key, exc_info=True)


_DONE_OPERATION_LEDGER_STATUSES = frozenset(
    {"user_done", "admin_done", "lens_done", "lens_warning", "succeeded", "satisfied_detection"}
)
_DONE_COMPONENT_STATES = frozenset({"skipped-existing", "running", "installed"})


def _missing_operation_dependencies(cluster_id: str, operation: Any) -> list[str]:
    """Prerequisite operation ids that are neither done in the ledger nor detected.

    ``depends_on`` is the plan's dependency graph. The execution endpoint has
    already refreshed component detection for this plan, so a prerequisite whose
    component is ``skipped-existing``/``running``/``installed`` is satisfied even
    without its own ledger entry. Everything else must be executed first; running
    two dependent operations out of order used to surface the second one as a
    generic 502 (for example a Secret into a namespace that does not exist yet).
    """
    dependencies = tuple(getattr(operation, "depends_on", ()) or ())
    if not dependencies:
        return []
    ledger = ClusterDao().get_execution_operations(cluster_id) or {}
    detections = ClusterDao().get_component_detections(cluster_id) or {}
    by_id: dict[str, Any] = {}
    try:
        from llm_d_lens.cluster import guard as guard_module  # noqa: PLC0415

        state = guard_module.load_plan(cluster_id)
    except Exception:  # noqa: BLE001 - dependency enforcement must not block a valid execute
        state = None
    if state is not None:
        from llm_d_lens.cluster.operations import build_operations  # noqa: PLC0415

        try:
            operations = build_operations(state.plan, cluster_id=cluster_id, storage_volume=None)
        except Exception:  # noqa: BLE001 - the caller already built this plan successfully
            operations = ()
        by_id = {item.id: item for item in operations}
    from llm_d_lens.cluster import component_detection  # noqa: PLC0415

    missing: list[str] = []
    for dependency in dependencies:
        if ledger.get(dependency) in _DONE_OPERATION_LEDGER_STATUSES:
            continue
        dependency_operation = by_id.get(dependency)
        component_key = getattr(dependency_operation, "component_key", None)
        if component_key is None and dependency_operation is not None:
            component_key = component_detection.operation_component_key(dependency_operation)
        component = detections.get(component_key) if isinstance(component_key, str) and component_key else None
        state_value = str((component or {}).get("state") or "") if isinstance(component, dict) else ""
        if state_value in _DONE_COMPONENT_STATES:
            continue
        missing.append(dependency)
    return missing


async def execute_user_operation(
    cluster_id: str,
    operation: Any,
    *,
    secret_values: dict[str, str] | None = None,
    runner: Any | None = None,
    detections: Mapping[str, Mapping[str, Any]] | None = None,
    record_component_installed: bool = True,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    on_progress_items: Callable[[list[dict[str, str]]], Awaitable[None]] | None = None,
) -> None:
    """Apply one user operation and wait for its readiness checks.

    A component detected before install (see ``component_detection``) is skipped
    when it is healthy, and a version mismatch or unhealthy component is an
    error. An absent component installs normally; an undeterminable component
    requires a verified administrator marker instead of a blind install.
    """
    active_runner = runner or _operation_runner(cluster_id)
    component_key = getattr(operation, "component_key", None)
    detected: Mapping[str, Any] = {}
    detection_state = ""
    if component_key and detections is not None:
        detected = detections.get(component_key) or {}
        detection_state = str(detected.get("state") or "")
        if detection_state in {"running", "skipped-existing", "installed"}:
            if detection_state == "skipped-existing":
                namespace = _create_if_absent_namespace(operation)
                if namespace:
                    _record_namespace_ownership(cluster_id, namespace, created_by_lens=False)
            return
        if detection_state in {"", "unknown"}:
            # Undeterminable components must never fall through to a blind install.
            ledger = ClusterDao().get_execution_operations(cluster_id) or {}
            if ledger.get(operation.id) == "admin_done":
                return
            raise OperationPermissionError(operation.id)
        if detection_state in {"version-mismatch", "version-unknown", "unhealthy"}:
            detail = detected.get("detail") or detection_state
            raise OperationExecutionError(
                str(detail),
                status_code=409,
                code="component_detection_failed",
                operation_id=operation.id,
            )
    nfd_coexistence = getattr(operation.apply, "nfd_coexistence", None)
    cached_nfd_state: NfdState | None = None
    skip_target = getattr(operation.apply, "skip_if_driver_ready", None)
    if skip_target and await _check_driver_ready(
        active_runner,
        operation_id=operation.id,
        target=skip_target,
        timeout=30,
        allow_forbidden=True,
    ):
        should_skip = True
        if nfd_coexistence is not None and nfd_coexistence.disable_values:
            cached_nfd_state = await _detect_operation_nfd_state(
                active_runner,
                operation_id=operation.id,
                coexistence=nfd_coexistence,
            )
            if cached_nfd_state.dual_nfd:
                should_skip = False
        if should_skip:
            return
    operation = _resolve_owned_target_namespace(operation, detected)
    if detection_state == "outdated" and getattr(operation.apply, "owned_namespaces", ()):
        helm_target = extract_helm_upgrade_target(list(getattr(operation.apply, "argv", ()) or ()))
        if helm_target is None:
            raise OperationExecutionError(
                f"operation {operation.id!r} has owned target namespaces but no helm upgrade target",
                status_code=409,
                code="component_detection_failed",
                operation_id=operation.id,
            )
        release, target_namespace = helm_target
        try:
            status_result = await active_runner.run(
                ["helm", "status", release, "--namespace", target_namespace],
                timeout=30,
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            raise OperationExecutionError(
                f"operation {operation.id!r} could not verify the existing Helm release {release!r} "
                f"in namespace {target_namespace!r}: {error}",
                status_code=409,
                code="component_detection_failed",
                operation_id=operation.id,
            ) from error
        if not isinstance(status_result, CommandResult) or status_result.returncode != 0:
            raise OperationExecutionError(
                f"existing LWS controller was found in namespace {target_namespace!r} without a Helm release "
                f"named {release!r}; Lens refuses to create a duplicate",
                status_code=409,
                code="component_detection_failed",
                operation_id=operation.id,
            )
    should_invalidate_discovery = operation.apply.kind == "manifests_from_chart" or any(
        getattr(wait, "kind", None) == "crd-established" for wait in (operation.apply.wait or ())
    )
    from llm_d_lens.cluster.component_detection import operation_installs_crds  # noqa: PLC0415

    # manifests_from_chart snapshots only after the chart source resolved, so an
    # unavailable source never causes a Kubernetes read before it fails.
    installs_crds = operation_installs_crds(operation) and operation.apply.kind != "manifests_from_chart"
    crds_before = await _list_crd_names(active_runner) if installs_crds else None
    declared_crds = _declared_crd_names(operation) if installs_crds else set()
    values = dict(secret_values or {})
    try:
        try:
            await _execute_operation_apply(
                cluster_id,
                operation,
                runner=active_runner,
                secret_values=values,
                nfd_state=cached_nfd_state,
            )
        except OperationExecutionError as error:
            if error.code == "operation_failed":
                missing = _missing_operation_dependencies(cluster_id, operation)
                if missing:
                    raise OperationExecutionError(
                        f"Operation {getattr(operation, 'id', '')!r} requires prerequisite operation(s) first: "
                        + ", ".join(missing),
                        status_code=409,
                        code="operation_dependency_missing",
                        operation_id=getattr(operation, "id", None),
                    ) from error
            raise
        if installs_crds:
            crds_after = await _list_crd_names(active_runner)
            if crds_before is not None and crds_after is not None:
                created = crds_after - crds_before
                if declared_crds:
                    created &= declared_crds
                _record_created_crds(cluster_id, operation, created)
        for wait in operation.apply.wait:
            if operation.id == "images.prepull" and wait.kind == "rollout":
                await _wait_for_image_prepull(
                    cluster_id, operation, wait, active_runner, on_progress, on_progress_items
                )
            else:
                await _wait_for_operation(active_runner, operation, wait)
        if component_key and record_component_installed:
            _record_component_installed(cluster_id, operation, detected)
    finally:
        if should_invalidate_discovery:
            invalidator = (
                invalidate_cluster_discovery_cache
                if invalidate_cluster_discovery_cache is not _DEFAULT_INVALIDATE_DISCOVERY_CACHE
                else _gateway_crds.invalidate_cluster_discovery_cache
            )
            with suppress(Exception):
                invalidator(cluster_id)


def _raise_lens_error(operation_id: str, error: Exception, *, fallback_message: str) -> NoReturn:
    message = str(error)
    if command_output_is_forbidden(message):
        raise OperationPermissionError(operation_id) from error
    if command_output_is_unauthorized(message):
        raise OperationUnauthorizedError(operation_id) from error
    raise OperationExecutionError(
        fallback_message,
        status_code=502,
        code="operation_failed",
        operation_id=operation_id,
    ) from error


#: Bounded wait for the asynchronously created Gateway data-plane Service.
GATEWAY_SERVICE_DISCOVERY_ATTEMPTS = 8
GATEWAY_SERVICE_DISCOVERY_INTERVAL_SECONDS = 3.0
#: Bounded wait for a data-plane node that can serve the NodePort.
GATEWAY_NODE_DISCOVERY_ATTEMPTS = 2
GATEWAY_NODE_DISCOVERY_INTERVAL_SECONDS = 1.0


async def _wait_for_gateway_port(
    service: Any,
    cluster_id: str,
    plan: Any,
) -> int | None:
    """The data-plane NodePort, waiting bounded for the async Envoy Service."""
    for attempt in range(GATEWAY_SERVICE_DISCOVERY_ATTEMPTS):
        try:
            discovered = await service._gateway_node_port(  # noqa: SLF001 - same module's gateway helper
                cluster_id,
                plan.gateway.namespace,
                plan.gateway.name,
                plan.gateway.provider,
            )
        except Exception:  # noqa: BLE001 - discovery is best effort
            discovered = None
        if discovered is not None:
            return int(discovered)
        if attempt + 1 < GATEWAY_SERVICE_DISCOVERY_ATTEMPTS:
            await asyncio.sleep(GATEWAY_SERVICE_DISCOVERY_INTERVAL_SECONDS)
    return None


async def _wait_for_gateway_node_address(
    service: Any,
    cluster_id: str,
    plan: Any,
) -> str | None:
    """A node that serves the Gateway NodePort, waiting bounded for endpoints."""
    for attempt in range(GATEWAY_NODE_DISCOVERY_ATTEMPTS):
        try:
            node_address = await service._preferred_node_address(  # noqa: SLF001 - same module's gateway helper
                cluster_id,
                plan.gateway.namespace,
                plan.gateway.name,
                plan.gateway.provider,
            )
        except Exception:  # noqa: BLE001 - URL derivation is best effort
            node_address = None
        if node_address:
            return str(node_address)
        if attempt + 1 < GATEWAY_NODE_DISCOVERY_ATTEMPTS:
            await asyncio.sleep(GATEWAY_NODE_DISCOVERY_INTERVAL_SECONDS)
    return None


def _persist_gateway_endpoint(cluster_id: str, port: int, node_address: str | None) -> str | None:
    """Store a gateway NodePort and derive its public URL without overwriting user config.

    A URL Lens derived earlier is replaceable when the node address moves; a
    user-configured URL is never overwritten. Mirrors the marker persistence
    semantics so the reuse path and the completion path agree.
    """
    from llm_d_lens.cluster import registry  # noqa: PLC0415

    cluster = registry.get_cluster(cluster_id)
    if cluster is None:
        return None
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    try:
        stored = ClusterDao().get_component_detections(cluster_id) or {}
    except Exception:  # noqa: BLE001 - marker/derived URL tracking is best effort
        stored = {}
    if not isinstance(stored, Mapping):
        stored = {}
    updates: dict[str, Any] = {}
    if cluster.gateway_port != port:
        updates["gateway_port"] = port
    derived_public_url: str | None = None
    if isinstance(node_address, str) and node_address.strip():
        public_url = registry.format_host_port_url(node_address.strip(), port)
        existing_public_url = cluster.gateway_public_url
        marker_derived_url = str(stored.get("gatewayPublicUrlDerived") or "")
        replace_public_url = not existing_public_url or bool(
            marker_derived_url and existing_public_url == marker_derived_url
        )
        if existing_public_url and public_url and not replace_public_url:
            try:
                existing_host = registry.extract_url_host(existing_public_url)
                api_host = registry.kubeconfig_server_host(registry.read_kubeconfig(cluster_id))
            except Exception:  # noqa: BLE001 - host comparison is best effort
                existing_host = api_host = None
            replace_public_url = bool(existing_host and api_host and existing_host == api_host)
        if public_url and replace_public_url:
            updates["gateway_public_url"] = public_url
            derived_public_url = public_url
    if updates:
        try:
            registry.update_cluster(cluster_id, **updates)
        except Exception:  # noqa: BLE001 - endpoint persistence must not fail completion
            logger.debug("Could not persist gateway endpoint for %s", cluster_id, exc_info=True)
    if isinstance(node_address, str) and node_address.strip():
        recorded: dict[str, Any] = {"gatewayNodeAddress": node_address.strip()}
        if derived_public_url:
            recorded["gatewayPublicUrlDerived"] = derived_public_url
        try:
            ClusterDao().mutate_component_detections(
                cluster_id,
                lambda current: {**current, **recorded},
            )
        except Exception:  # noqa: BLE001 - endpoint tracking must not fail completion
            logger.debug("Could not record gateway node address for %s", cluster_id, exc_info=True)
    return derived_public_url


async def persist_marker_gateway_port(cluster_id: str, plan: Any, plan_hash: str | None) -> int | None:
    """Persist the gateway NodePort an administrator script recorded in its marker.

    The Envoy data-plane Service can live in the controller namespace a non-admin
    identity cannot read, so the script discovers it and records ``gatewayPort``.
    Completion reads that marker and stores the value on the cluster record.
    """
    if not plan_hash:
        return None
    from llm_d_lens.cluster import evaluator  # noqa: PLC0415
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    handoff_namespace = getattr(getattr(plan, "handoff", None), "namespace", None)
    if not handoff_namespace:
        return None
    marker = await evaluator._read_marker(  # noqa: SLF001 - same package's marker reader
        runner=scoped_runner(cluster_id),
        cluster_id=cluster_id,
        handoff_namespace=handoff_namespace,
        plan_hash=plan_hash,
        kubeconfig_path=None,
    )
    if str(marker.get("status") or "") not in {"complete", "partial"}:
        return None
    port = marker.get("gatewayPort")
    if isinstance(port, bool) or not isinstance(port, int) or not (30000 <= port <= 32767):
        return None
    node_address = marker.get("gatewayNodeAddress")
    _persist_gateway_endpoint(cluster_id, port, node_address if isinstance(node_address, str) else None)
    return port


def _service_node_port(service: dict[str, Any], preferred_port: int) -> int | None:
    ports = (service.get("spec") or {}).get("ports")
    if not isinstance(ports, list):
        return None
    fallback: int | None = None
    for entry in ports:
        if not isinstance(entry, dict):
            continue
        raw_np = entry.get("nodePort")
        if isinstance(raw_np, bool) or not isinstance(raw_np, int) or not (30000 <= raw_np <= 32767):
            continue
        if entry.get("port") == preferred_port:
            return raw_np
        if fallback is None:
            fallback = raw_np
    return fallback


def _extract_monitoring_service_ports(payload: Any) -> tuple[int | None, int | None]:
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return None, None
    from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
        find_grafana_service,
        find_prometheus_service,
    )

    services = [svc for svc in items if isinstance(svc, dict)]
    prom_svc = find_prometheus_service(services)
    graf_svc = find_grafana_service(services)
    prom_port = _service_node_port(prom_svc, 9090) if prom_svc is not None else None
    graf_port = _service_node_port(graf_svc, 80) if graf_svc is not None else None
    if prom_port is not None and graf_port == prom_port:
        graf_port = None
    return prom_port, graf_port


def _extract_node_ip(payload: Any) -> str | None:
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return None
    external_fallback: str | None = None
    for node in items:
        if not isinstance(node, dict):
            continue
        addresses = (node.get("status") or {}).get("addresses")
        if not isinstance(addresses, list):
            continue
        for addr in addresses:
            if not isinstance(addr, dict):
                continue
            addr_type = addr.get("type")
            raw_val = str(addr.get("address") or "").strip()
            if not raw_val:
                continue
            if addr_type == "InternalIP":
                return raw_val
            if addr_type == "ExternalIP" and external_fallback is None:
                external_fallback = raw_val
    return external_fallback


async def execute_lens_operation(
    cluster_id: str,
    plan: Any,
    operation: Any,
    *,
    runner: Any | None = None,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    on_progress_items: Callable[[list[dict[str, str]]], Awaitable[None]] | None = None,
) -> str | None:
    """Run one Lens-local operation and its readiness waits.

    Returns a short warning when a non-blocking Lens step (currently reused
    Grafana dashboard apply) failed; the completion records ``lens_warning``
    instead of silently reporting success.
    """
    active_runner = runner or _operation_runner(cluster_id)
    action = operation.lens_action
    if action == "gateway-exposure":
        from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415
        from llm_d_lens.model_service.gateway_ops import GatewayOpsError, GatewayOpsService  # noqa: PLC0415

        cluster = get_cluster(cluster_id)
        port = plan.gateway.port or (getattr(cluster, "gateway_port", None) if cluster else None)
        if not port:
            # The data-plane Service may live in the provider's controller
            # namespace; the model-service helper is controller-namespace-aware
            # and falls back to the EnvoyProxy-pinned NodePort. Envoy Gateway
            # creates the Service asynchronously, so wait a bounded time instead
            # of completing the run without an endpoint.
            discovered = await _wait_for_gateway_port(GatewayOpsService(), cluster_id, plan)
            if discovered is not None:
                try:
                    port = int(discovered)
                    from llm_d_lens.cluster import registry  # noqa: PLC0415

                    registry.update_cluster(cluster_id, gateway_port=port)
                    cluster = registry.get_cluster(cluster_id)
                except Exception:  # noqa: BLE001 - exposure can still proceed with the local value
                    logger.debug("Could not persist discovered gateway port for %s", cluster_id, exc_info=True)
        if port:
            cluster = get_cluster(cluster_id)
            if (
                cluster is not None
                and not cluster.gateway_public_url
                and not getattr(plan.gateway, "public_url", None)
                and plan.gateway.namespace
                and plan.gateway.name
            ):
                # The administrator marker may not carry a node address when the
                # Gateway was reused, so derive the public URL from live discovery.
                node_address = await _wait_for_gateway_node_address(GatewayOpsService(), cluster_id, plan)
                if node_address:
                    _persist_gateway_endpoint(cluster_id, int(port), node_address)
            try:
                await GatewayOpsService().ensure_cluster_exposure(
                    cluster_id,
                    plan.gateway.provider,
                    plan.gateway.namespace,
                    plan.gateway.name,
                    int(port),
                )
            except GatewayOpsError as error:
                _raise_lens_error(
                    operation.id,
                    error,
                    fallback_message=str(error) or f"gateway exposure failed for cluster {cluster_id}",
                )
    elif action == "model-cache-jobs":
        from llm_d_lens.cluster.plan import plan_hash16  # noqa: PLC0415
        from llm_d_lens.model_cache import jobs  # noqa: PLC0415
        from llm_d_lens.model_cache.contracts import ModelCacheEntry, ModelCacheEntryStatus  # noqa: PLC0415
        from llm_d_lens.model_cache.service import ModelCacheNotFoundError  # noqa: PLC0415
        from llm_d_lens.model_cache.service import default_service as cache_service  # noqa: PLC0415
        from llm_d_lens.storage.service import default_service as storage_service  # noqa: PLC0415

        entry_id = plan.model_cache.entry_id
        if not entry_id:
            raise OperationExecutionError(
                "model-cache entry identity is missing",
                status_code=400,
                code="operation_invalid",
                operation_id=operation.id,
            )
        service = cache_service()
        try:
            entry = await service.get(entry_id)
        except ModelCacheNotFoundError as error:
            raise OperationExecutionError(
                str(error),
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            ) from error
        entry_cluster_id = getattr(entry, "cluster_id", None)
        if entry_cluster_id is not None and entry_cluster_id != cluster_id:
            raise OperationExecutionError(
                f"model-cache entry {entry_id!r} belongs to another cluster",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        if (
            plan.storage.volume_id
            and entry_cluster_id is not None
            and entry.storage_volume_id != plan.storage.volume_id
        ):
            raise OperationExecutionError(
                f"model-cache entry {entry_id!r} references another storage volume",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        volume = storage_service().get(entry.storage_volume_id)
        if volume is None:
            raise OperationExecutionError(
                "model-cache storage volume no longer exists",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        volume_cluster_id = getattr(volume, "cluster_id", None)
        if volume_cluster_id is not None and volume_cluster_id != cluster_id:
            raise OperationExecutionError(
                f"model-cache storage volume {entry.storage_volume_id!r} belongs to another cluster",
                status_code=409,
                code="operation_invalid",
                operation_id=operation.id,
            )
        try:
            current_hash16 = plan_hash16(plan)
            if "plan_hash" in inspect.signature(jobs.start_download).parameters:
                updated_entry = await jobs.start_download(entry, volume=volume, plan_hash=current_hash16)
            else:
                updated_entry = await jobs.start_download(entry, volume=volume)
        except jobs.ModelCacheJobError as error:
            _raise_lens_error(
                operation.id,
                error,
                fallback_message=f"model-cache job launch failed for cluster {cluster_id}: {error}",
            )
        if isinstance(updated_entry, ModelCacheEntry):
            # The planned entry is pre-registered as ready; refresh only polls in-progress entries.
            updated_entry.status = ModelCacheEntryStatus.DOWNLOADING
            store = getattr(service, "_store", None)
            if store is not None and callable(getattr(store, "save", None)):
                store.save(updated_entry)
    elif action == "monitoring-verify":
        from llm_d_lens.cluster import registry  # noqa: PLC0415
        from llm_d_lens.monitoring.prometheus import check_prometheus_health  # noqa: PLC0415

        settings = registry.get_cluster_monitoring_settings(cluster_id)
        prometheus_endpoint = None
        if plan.monitoring.enabled and not (settings or {}).get("prometheus_url"):
            from llm_d_lens.monitoring.prometheus import resolve_prometheus_endpoint  # noqa: PLC0415
            from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
                find_grafana_service,
                find_prometheus_service,
                service_port,
            )

            monitoring_ns = plan.monitoring.namespace
            prom_port: int | None = None
            graf_port: int | None = None
            node_ip: str | None = None
            prom_service_ref: dict[str, Any] | None = None
            grafana_service_ref: dict[str, Any] | None = None

            svc_result = await _run_wait_command(
                active_runner,
                ["kubectl", "get", "svc", "-n", monitoring_ns, "-o", "json"],
                operation_id=operation.id,
                timeout=30,
            )
            services: list[dict[str, Any]] = []
            if svc_result.returncode == 0:
                try:
                    svc_payload = json.loads(svc_result.stdout or "{}")
                except json.JSONDecodeError:
                    svc_payload = {}
                items = svc_payload.get("items") if isinstance(svc_payload, Mapping) else None
                services = [item for item in (items or []) if isinstance(item, Mapping)]
                prom_port, graf_port = _extract_monitoring_service_ports(svc_payload)
            prom_svc = find_prometheus_service(services)
            if prom_svc is not None:
                service_name = str((prom_svc.get("metadata") or {}).get("name") or "")
                if service_name:
                    prom_service_ref = {
                        "namespace": monitoring_ns,
                        "service": service_name,
                        "port": service_port(prom_svc, 9090),
                    }

            grafana_ns = plan.monitoring.grafana_namespace or monitoring_ns
            if grafana_ns != monitoring_ns:
                try:
                    graf_result = await active_runner.run(
                        ["kubectl", "get", "services", "-n", grafana_ns, "-o", "json"], timeout=15
                    )
                except (FileNotFoundError, TimeoutError, OSError):
                    graf_result = None
                if isinstance(graf_result, CommandResult) and graf_result.returncode == 0:
                    try:
                        graf_payload = json.loads(graf_result.stdout or "{}")
                    except json.JSONDecodeError:
                        graf_payload = {}
                    graf_svc = find_grafana_service(
                        list((graf_payload.get("items") if isinstance(graf_payload, Mapping) else None) or [])
                    )
                    graf_port = _service_node_port(graf_svc, 80) if graf_svc is not None else None
                    if graf_svc is not None:
                        service_name = str((graf_svc.get("metadata") or {}).get("name") or "")
                        if service_name:
                            grafana_service_ref = {
                                "namespace": grafana_ns,
                                "service": service_name,
                                "port": service_port(graf_svc, 80),
                            }

            # Reading nodes is best effort: with the script-granted namespaced
            # Role the edit identity may not have cluster-scoped node access.
            try:
                nodes_result = await active_runner.run(["kubectl", "get", "nodes", "-o", "json"], timeout=30)
            except (FileNotFoundError, TimeoutError, OSError):
                nodes_result = None
            if isinstance(nodes_result, CommandResult) and nodes_result.returncode == 0:
                try:
                    nodes_payload = json.loads(nodes_result.stdout or "{}")
                except json.JSONDecodeError:
                    nodes_payload = {}
                node_ip = registry.extract_url_host(_extract_node_ip(nodes_payload))
            if node_ip is None:
                try:
                    node_ip = registry.kubeconfig_server_host(registry.read_kubeconfig(cluster_id))
                except Exception:  # noqa: BLE001 - discovery host is best effort
                    node_ip = None

            cluster = registry.get_cluster(cluster_id)
            if cluster is not None and (prom_port is not None or graf_port is not None or node_ip is not None):
                registry.persist_discovered_monitoring_endpoints(
                    cluster,
                    plan,
                    prometheus_node_port=prom_port,
                    grafana_node_port=graf_port,
                    host=node_ip,
                )
                settings = registry.get_cluster_monitoring_settings(cluster_id)
            if prom_service_ref is not None or grafana_service_ref is not None:
                # Persist the Service reference, never a loopback port-forward URL.
                registry.persist_monitoring_service_references(
                    cluster_id,
                    prometheus=prom_service_ref,
                    grafana=grafana_service_ref,
                )

            if prom_port is None and not (settings or {}).get("prometheus_url"):
                # A reused stack commonly exposes Prometheus as a ClusterIP
                # Service. Resolve it through the same port-forward path used by
                # every other monitoring caller instead of converting it.
                async def _kubectl(argv: list[str], **_kwargs: Any) -> Any:
                    return await active_runner.run(argv, timeout=_kwargs.get("timeout", 10))

                try:
                    prometheus_endpoint = await resolve_prometheus_endpoint(
                        cluster_id,
                        namespace=monitoring_ns,
                        allow_port_forward=True,
                        use_cache=False,
                        kubectl_fn=_kubectl,
                        skip_direct_url=True,
                    )
                except Exception:  # noqa: BLE001 - fall through to the actionable error
                    prometheus_endpoint = None

        prometheus_url = (settings or {}).get("prometheus_url")
        if not prometheus_url:
            if prometheus_endpoint is not None:
                prometheus_url = prometheus_endpoint.base_url
            elif plan.monitoring.mode == "existing":
                raise OperationExecutionError(
                    f"No Prometheus Service was found in namespace {plan.monitoring.namespace}, "
                    "and no Prometheus URL is configured for existing monitoring mode",
                    status_code=400,
                    code="monitoring_prometheus_url_missing",
                    operation_id=operation.id,
                )
            else:
                raise OperationExecutionError(
                    "Could not discover a Prometheus endpoint for managed monitoring",
                    status_code=502,
                    code="monitoring_discovery_failed",
                    operation_id=operation.id,
                )

        attempts = 3 if plan.monitoring.mode == "managed" else 1
        healthy = False
        for attempt in range(attempts):
            healthy = await check_prometheus_health(
                prometheus_endpoint or prometheus_url,
                timeout=5.0,
            )
            if healthy:
                break
            if attempt + 1 < attempts:
                await asyncio.sleep(2)
        if not healthy:
            raise OperationExecutionError(
                f"Prometheus at {prometheus_url} is not reachable or ready",
                status_code=502,
                code="monitoring_unhealthy",
                operation_id=operation.id,
            )
    elif action == "monitoring-dashboards":
        from llm_d_lens.monitoring.cluster_stack.service import apply_cluster_dashboards  # noqa: PLC0415

        try:
            await apply_cluster_dashboards(
                cluster_id,
                monitoring_namespace=plan.monitoring.namespace,
                grafana_namespace=plan.monitoring.grafana_namespace,
                lens_namespace=plan.lens_namespace,
                runner=active_runner,
            )
        except Exception as error:  # noqa: BLE001 - dashboard provisioning is non-blocking
            from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
                is_auth_error,
                is_forbidden_error,
            )

            message = str(error)
            if is_forbidden_error(message) or is_auth_error(message):
                # A 403 must not be recorded as lens_done: it means the RBAC
                # preflight missed a namespace grant and needs the administrator.
                _raise_lens_error(
                    operation.id,
                    error,
                    fallback_message=f"Lens Grafana dashboard provisioning failed for {cluster_id}: {message}",
                )
            logger.warning("Lens Grafana dashboard provisioning failed for %s: %s", cluster_id, error)
            return f"Grafana dashboards were not applied: {message}"
    elif action == "deployment-pool":
        from llm_d_lens.deploy import namespace_pool  # noqa: PLC0415

        try:
            status = await namespace_pool.ensure_pool(cluster_id, runner=active_runner, include_script=True)
        except namespace_pool.NamespacePoolError as error:
            _raise_lens_error(
                operation.id,
                error,
                fallback_message=f"deployment namespace pool initialization failed for cluster {cluster_id}",
            )
        except Exception as error:  # noqa: BLE001 - pool init is best effort; lazy allocation remains
            logger.warning("Deployment namespace pool initialization for %s failed: %s", cluster_id, error)
            return None
        if status.get("adminRequired") and status.get("adminScript"):
            # The dedicated pool administrator script stays available from the
            # pool status; creation does not fail because an administrator still
            # has to authorize some namespaces.
            logger.info("Deployment namespace pool for %s needs an administrator script", cluster_id)
    elif action is None and getattr(operation, "lens_fallback", False):
        # Permission-driven fallback without a dedicated handler, for example
        # gateway.authz: apply the operation's own manifests through the shared
        # path, which also substitutes the runtime Gateway UID. It has no secret
        # values to inject, so it must never receive an operation that needs
        # them; such an operation requires a dedicated handler.
        if operation.user_owned_secrets or operation.apply.secret_refs:
            raise OperationExecutionError(
                f"Lens fallback operation {operation.id!r} requires secret values and has no dedicated handler",
                status_code=400,
                code="operation_invalid",
                operation_id=operation.id,
            )
        await _execute_operation_apply(
            cluster_id,
            operation,
            runner=active_runner,
            secret_values={},
        )
    else:
        raise OperationExecutionError(
            f"Lens operation {operation.id!r} has no implementation for lens_action {action!r}",
            status_code=400,
            code="operation_invalid",
            operation_id=operation.id,
        )
    for wait in operation.apply.wait:
        if operation.id == "images.prepull" and wait.kind == "rollout":
            await _wait_for_image_prepull(cluster_id, operation, wait, active_runner, on_progress, on_progress_items)
        else:
            await _wait_for_operation(active_runner, operation, wait)
    return None
