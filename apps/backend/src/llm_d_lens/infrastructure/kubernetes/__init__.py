"""Kubernetes endpoint discovery used by Simulation's in-cluster mode."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query

from llm_d_lens.infrastructure.process import CommandResult, CommandRunner, ScopedCommandRunner, spawn, which

router = APIRouter(prefix="/api/cluster", tags=["cluster"])

logger = logging.getLogger(__name__)


_MISSING_RESOURCE_TYPE_TOKENS = (
    "doesn't have a resource type",
    "no matches for kind",
    "could not find the requested resource",
    "the server could not find the requested resource",
)
_FORBIDDEN_OUTPUT_TOKENS = (
    "forbidden",
    "is forbidden",
    "http 403",
    "cannot create resource",
    "cannot get resource",
    "cannot list resource",
    "cannot patch resource",
    "cannot update resource",
    "cannot delete resource",
)
_UNAUTHORIZED_OUTPUT_TOKENS = (
    "unauthorized",
    "must be logged in",
    "http 401",
    "invalid bearer token",
    "token has expired",
    "x509: certificate has expired",
    "provide credentials",
    "system:anonymous",
)


def command_output_is_object_not_found(text: str | None) -> bool:
    """Whether output describes a Kubernetes API object NotFound response.

    Covers the CLI form (``Error from server (NotFound): ...``) and the
    in-process SDK adapter form (``Kubernetes get failed (NotFound, HTTP 404)``).
    Deliberately rejects generic local errors such as ``executable file not
    found``, ``context "x" not found`` or a missing kubeconfig file.
    """
    lowered = str(text or "").lower()
    if "notfound" in lowered or "http 404" in lowered:
        return True
    return "from server" in lowered and "not found" in lowered


def command_result_is_object_not_found(result: CommandResult) -> bool:
    return getattr(result, "returncode", 1) != 0 and command_output_is_object_not_found(
        f"{getattr(result, 'stderr', '')}\n{getattr(result, 'stdout', '')}"
    )


def command_output_is_missing_resource_type(text: str | None) -> bool:
    """Whether output says the requested API resource type is not installed."""
    lowered = str(text or "").lower()
    return any(token in lowered for token in _MISSING_RESOURCE_TYPE_TOKENS)


def command_result_is_missing_resource_type(result: CommandResult) -> bool:
    return getattr(result, "returncode", 1) != 0 and command_output_is_missing_resource_type(
        f"{getattr(result, 'stderr', '')}\n{getattr(result, 'stdout', '')}"
    )


def command_output_is_not_found(text: str | None, *, include_missing_resource_type: bool = False) -> bool:
    """Whether output is an object NotFound, optionally including a missing CRD kind."""
    if command_output_is_object_not_found(text):
        return True
    return include_missing_resource_type and command_output_is_missing_resource_type(text)


def command_result_is_not_found(result: CommandResult, *, include_missing_resource_type: bool = False) -> bool:
    if getattr(result, "returncode", 1) == 0:
        return False
    return command_output_is_not_found(
        f"{getattr(result, 'stderr', '')}\n{getattr(result, 'stdout', '')}",
        include_missing_resource_type=include_missing_resource_type,
    )


def command_output_mentions_namespace_not_found(text: str | None) -> bool:
    """Whether an object NotFound explicitly names a Namespace object."""
    lowered = str(text or "").lower()
    return "namespace" in lowered and command_output_is_object_not_found(lowered)


def command_output_is_forbidden(text: str | None) -> bool:
    lowered = str(text or "").lower()
    return any(token in lowered for token in _FORBIDDEN_OUTPUT_TOKENS)


def command_result_is_forbidden(result: CommandResult) -> bool:
    return getattr(result, "returncode", 1) != 0 and command_output_is_forbidden(
        f"{getattr(result, 'stderr', '')}\n{getattr(result, 'stdout', '')}"
    )


async def crd_api_served(run: Any, crd_name: str) -> bool | None:
    """Whether API discovery serves one CRD's resource.

    ``run`` may be a ``CommandRunner``-like object or an async kubectl callable.
    Returns ``None`` when discovery cannot answer (forbidden/unreachable) so a
    caller can report "unknown" instead of "missing" for an unreadable
    cluster-scoped CRD.
    """
    group = crd_name.partition(".")[2].strip()
    if not group:
        return None
    runner = getattr(run, "run", run)
    try:
        result = await runner(["kubectl", "api-resources", "--api-group", group, "-o", "name"])
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    names = str(getattr(result, "stdout", "") or "").split()
    return crd_name in names


def command_output_is_unauthorized(text: str | None) -> bool:
    lowered = str(text or "").lower()
    return any(token in lowered for token in _UNAUTHORIZED_OUTPUT_TOKENS)


def command_result_is_unauthorized(result: CommandResult) -> bool:
    return getattr(result, "returncode", 1) != 0 and command_output_is_unauthorized(
        f"{getattr(result, 'stderr', '')}\n{getattr(result, 'stdout', '')}"
    )


_NAMESPACE = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")


def validate_namespace(value: str) -> str:
    """Validate a Kubernetes namespace without normalizing caller input."""
    if len(value) > 63 or not _NAMESPACE.fullmatch(value):
        raise ValueError("namespace must be a valid Kubernetes DNS label")
    return value


@dataclass
class PortForward:
    id: str
    namespace: str
    service: str
    remote_port: int
    address: str | None
    process: asyncio.subprocess.Process
    local_port: int
    session_id: str | None = None
    cluster_id: str | None = None

    @property
    def key(self) -> tuple[str, str, int, str | None, str | None]:
        return (self.namespace, self.service, self.remote_port, self.address, self.cluster_id)


class PortForwardError(Exception):
    """Raised when a port-forward cannot be established."""


_port_forwards: dict[tuple[str, str, int, str | None, str | None], PortForward] = {}
_PORT_RANGE = range(18000, 19000)
_PORT_FORWARD_MAX_RESTARTS = 5
_RESOURCE_NAME = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
# How long to wait for `kubectl port-forward` to report it is actively
# forwarding (and for the local port to actually accept a connection) before
# giving up on that attempt. Deliberately generous: this only gates
# background tunnel setup/reconcile, never a live client request, and slow
# clusters/cold pods can take a few seconds to accept the forwarded stream.
_PORT_FORWARD_READY_TIMEOUT = 15.0
_PORT_FORWARD_READY_MARKER = "Forwarding from"


def _validate_resource_name(value: str, field: str) -> str:
    if len(value) > 253 or not _RESOURCE_NAME.fullmatch(value):
        raise HTTPException(status_code=422, detail=f"{field} must be a valid Kubernetes name")
    return value


def kubeconfig_environment(cluster_id: str | None = None, *, strict: bool = False) -> dict[str, str]:
    """Environment pointing ``kubectl`` at a cluster's kubeconfig.

    With ``cluster_id`` set, resolves that cluster's kubeconfig and injects
    ``KUBECONFIG``. Otherwise no ``KUBECONFIG`` is injected, so ``kubectl`` uses
    its ambient context. ``strict`` refuses an unresolved explicit cluster rather
    than inheriting the environment; SDK reads enable it. Legacy CLI callers keep
    their existing resolution behavior.
    """
    environment = dict(os.environ)
    if cluster_id:
        from llm_d_lens.cluster import registry, sessions

        cluster = registry.get_cluster(cluster_id)
        if cluster and registry.kubeconfig_path(cluster.id).is_file():
            environment["KUBECONFIG"] = str(registry.kubeconfig_path(cluster.id))
        elif sessions.session_kubeconfig_path(cluster_id).is_file():
            environment["KUBECONFIG"] = str(sessions.session_kubeconfig_path(cluster_id))
        else:
            session = sessions.get_session_for_server(cluster_id)
            if session and session.kubeconfig_path.is_file():
                environment["KUBECONFIG"] = str(session.kubeconfig_path)
            elif strict:
                raise FileNotFoundError(f"cluster {cluster_id!r} has no available kubeconfig")
            elif cluster is None:
                raise FileNotFoundError(f"cluster {cluster_id!r} not found")
    return environment


async def run_kubectl(
    command: list[str],
    timeout: float = 10,
    cluster_id: str | None = None,
) -> CommandResult:
    """Run ``kubectl`` against a cluster's kubeconfig (or the ambient context).

    With ``cluster_id`` None the ambient context is used; otherwise the cluster's
    kubeconfig is injected via ``KUBECONFIG``. Raises :class:`FileNotFoundError`
    when ``kubectl`` is missing or the cluster is unknown, and
    :class:`TimeoutError` when the command exceeds ``timeout``.
    """
    return await scoped_runner(cluster_id).run(["kubectl", *command], timeout=timeout)


def scoped_runner(cluster_id: str | None) -> CommandRunner:
    """Return a command runner pointed at a cluster's kubeconfig.

    With ``cluster_id`` None the ambient context is used; otherwise the cluster's
    kubeconfig is injected via ``KUBECONFIG``. Raises :class:`FileNotFoundError`
    when ``cluster_id`` references an unknown cluster.
    """
    from llm_d_lens.infrastructure.kubernetes.commands import sdk_enabled

    if sdk_enabled():
        return KubernetesCommandRunner(kubeconfig_environment(cluster_id, strict=True))
    if cluster_id is None:
        return CommandRunner()
    return ScopedCommandRunner(kubeconfig_environment(cluster_id))


class KubernetesCommandRunner(ScopedCommandRunner):
    """Known resource operations use SDK; other tools retain the shared runner."""

    async def run(
        self,
        argv,
        *,
        cwd=None,
        env=None,
        input=None,  # noqa: A002 - preserves CommandRunner's input= keyword
        timeout=10,
    ):
        from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled, sdk_writes_enabled

        if sdk_enabled() and cwd is None:
            environment = self._merged_env(env)
            result = await execute_sdk_command(
                argv,
                kubeconfig=environment.get("KUBECONFIG"),
                timeout=timeout,
                stdin_data=input,
                allow_writes=sdk_writes_enabled(),
            )
            if result is not None:
                if result.returncode == 124:
                    from llm_d_lens.infrastructure.process import CommandTimeoutError

                    raise CommandTimeoutError(result.stderr)
                return result
        return await super().run(argv, cwd=cwd, env=env, input=input, timeout=timeout)


@router.on_event("startup")
async def start_kubernetes_clients():
    from llm_d_lens.infrastructure.kubernetes.pool import start_pool

    await start_pool()


@router.on_event("shutdown")
async def close_kubernetes_clients():
    from llm_d_lens.infrastructure.kubernetes.pool import close_pool

    await close_pool()


async def list_resources(
    resource: str,
    *,
    namespace: str | None = None,
    selector: str | None = None,
    all_namespaces: bool = False,
    cluster_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return raw Kubernetes items through the configured resource-read backend.

    Failures (including clusters that do not expose the resource) yield an empty
    list, so callers can treat "not found" uniformly. SDK is the default;
    PRISM_KUBERNETES_BACKEND=cli explicitly restores the CLI backend.
    Configuration errors propagate. SDK request failures never retry via CLI.
    """
    from llm_d_lens.infrastructure.kubernetes.commands import sdk_enabled

    if sdk_enabled():
        from llm_d_lens.infrastructure.kubernetes.reads import (
            CliAuthenticationRequiredError,
            list_sdk_resources,
            supports_resource,
        )

        if supports_resource(resource):
            environment = kubeconfig_environment(cluster_id, strict=True)
            try:
                return await list_sdk_resources(
                    resource,
                    kubeconfig=environment.get("KUBECONFIG"),
                    namespace=namespace,
                    selector=selector,
                    all_namespaces=all_namespaces,
                )
            except CliAuthenticationRequiredError:
                logger.info("Kubernetes resource read uses CLI for dynamic authentication")
    argv = ["kubectl", "get", resource]
    if all_namespaces:
        argv.append("--all-namespaces")
    elif namespace:
        argv += ["-n", namespace]
    if selector:
        argv += ["-l", selector]
    argv += ["-o", "json"]
    result = await scoped_runner(cluster_id).run(argv)
    if result.returncode != 0:
        return []
    try:
        return json.loads(result.stdout or "{}").get("items") or []
    except json.JSONDecodeError:
        return []


async def current_context(cluster_id: str | None = None) -> str | None:
    """Return the cluster's current kubectl context name, or None."""
    result = await scoped_runner(cluster_id).run(["kubectl", "config", "current-context"])
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


async def cluster_info(cluster_id: str | None = None) -> CommandResult:
    """Return the result of ``kubectl cluster-info`` (used to probe reachability)."""
    return await scoped_runner(cluster_id).run(["kubectl", "cluster-info"])


async def get_namespace(namespace: str, *, cluster_id: str | None = None) -> dict[str, Any] | None:
    """Return a parsed namespace object, or None when it does not exist."""
    result = await scoped_runner(cluster_id).run(["kubectl", "get", "namespace", namespace, "-o", "json"])
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return None


async def label_node(
    name: str,
    labels: Mapping[str, str],
    *,
    cluster_id: str | None = None,
    overwrite: bool = True,
) -> CommandResult:
    """Apply (or overwrite) labels on a Kubernetes node."""
    argv = ["kubectl", "label", "node", name]
    argv += [f"{key}={value}" for key, value in labels.items()]
    if overwrite:
        argv.append("--overwrite")
    return await scoped_runner(cluster_id).run(argv)


async def helm_status(release: str, namespace: str, *, cluster_id: str | None = None) -> CommandResult:
    """Return the result of ``helm status <release> -o json``."""
    return await scoped_runner(cluster_id).run(["helm", "status", release, "-n", namespace, "-o", "json"])


async def helm_list(
    namespace: str, *, filter_regex: str | None = None, cluster_id: str | None = None
) -> list[dict[str, Any]]:
    """Return parsed ``helm list -o json`` rows, or [] on failure."""
    argv = ["helm", "list", "-n", namespace, "-o", "json"]
    if filter_regex:
        argv += ["--filter", filter_regex]
    result = await scoped_runner(cluster_id).run(argv)
    if result.returncode != 0:
        return []
    try:
        return json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return []


async def helm_get_values(release: str, namespace: str, *, cluster_id: str | None = None) -> dict[str, Any]:
    """Return parsed ``helm get values -o json``, or {} on failure."""
    result = await scoped_runner(cluster_id).run(["helm", "get", "values", release, "-n", namespace, "-o", "json"])
    if result.returncode != 0:
        return {}
    try:
        return json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return {}


HELM_PENDING_STATUSES = frozenset({"pending-install", "pending-upgrade", "pending-rollback"})
_HELM_RELEASE_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_DNS_SUBDOMAIN = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")

KUBELET_CONDITION_TAINT_PREFIX = "node.kubernetes.io/"
KUBELET_PRESSURE_CONDITIONS = ("DiskPressure", "MemoryPressure", "PIDPressure", "NetworkUnavailable")
CONTROL_PLANE_TAINT_KEYS = ("node-role.kubernetes.io/control-plane", "node-role.kubernetes.io/master")
STATIC_TOLERABLE_EFFECTS = frozenset({"NoSchedule", "PreferNoSchedule"})
BASELINE_CONTROL_PLANE_TOLERATIONS: tuple[dict[str, str], ...] = (
    {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"},
    {"key": "node-role.kubernetes.io/master", "operator": "Exists"},
)
DAEMONSET_NOSCHEDULE_TOLERATIONS: tuple[dict[str, str], ...] = ({"operator": "Exists", "effect": "NoSchedule"},)

_PRESSURE_TAINT_TO_FIELD = {
    "node.kubernetes.io/disk-pressure": "diskPressure",
    "node.kubernetes.io/memory-pressure": "memoryPressure",
    "node.kubernetes.io/pid-pressure": "pidPressure",
    "node.kubernetes.io/network-unavailable": "networkUnavailable",
}
_CONDITION_TYPE_TO_FIELD = {
    "DiskPressure": "diskPressure",
    "MemoryPressure": "memoryPressure",
    "PIDPressure": "pidPressure",
    "NetworkUnavailable": "networkUnavailable",
}
_FIELD_TO_PRESSURE_CONDITION = {
    "diskPressure": "DiskPressure",
    "memoryPressure": "MemoryPressure",
    "pidPressure": "PIDPressure",
    "networkUnavailable": "NetworkUnavailable",
}


def _is_valid_dns_subdomain(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 253 and bool(_DNS_SUBDOMAIN.fullmatch(value))


def is_kubelet_condition_taint(key: str | None) -> bool:
    """Return True for empty keys or Kubernetes node-condition taints (``node.kubernetes.io/*``)."""
    if not isinstance(key, str):
        return True
    stripped = key.strip()
    return not stripped or stripped.startswith(KUBELET_CONDITION_TAINT_PREFIX)


def extract_node_taints(node: Mapping[str, Any]) -> list[dict[str, str]]:
    """Normalize ``node.spec.taints`` into ``[{"key", "value", "effect"}]`` entries."""
    spec = node.get("spec")
    if not isinstance(spec, Mapping):
        return []
    raw_taints = spec.get("taints")
    if not isinstance(raw_taints, Sequence) or isinstance(raw_taints, (str, bytes)):
        return []
    taints: list[dict[str, str]] = []
    for item in raw_taints:
        if not isinstance(item, Mapping):
            continue
        key = str(item.get("key") or "").strip()
        if not key:
            continue
        raw_value = item.get("value")
        value = "" if raw_value is None else str(raw_value)
        effect = str(item.get("effect") or "").strip()
        taints.append({"key": key, "value": value, "effect": effect})
    return taints


def extract_node_conditions(node: Mapping[str, Any]) -> dict[str, bool]:
    """Return normalized readiness, cordon, and pressure condition flags for a Node."""
    spec = node.get("spec")
    spec_map = spec if isinstance(spec, Mapping) else {}
    status = node.get("status")
    status_map = status if isinstance(status, Mapping) else {}
    raw_conditions = status_map.get("conditions")
    conditions = (
        raw_conditions if isinstance(raw_conditions, Sequence) and not isinstance(raw_conditions, (str, bytes)) else ()
    )
    result: dict[str, bool] = {
        "ready": False,
        "unschedulable": bool(spec_map.get("unschedulable", False)),
        "diskPressure": False,
        "memoryPressure": False,
        "pidPressure": False,
        "networkUnavailable": False,
    }
    for cond in conditions:
        if not isinstance(cond, Mapping):
            continue
        cond_type = cond.get("type")
        cond_status = cond.get("status")
        if cond_type == "Ready":
            result["ready"] = cond_status == "True"
        elif cond_type in _CONDITION_TYPE_TO_FIELD and cond_status == "True":
            result[_CONDITION_TYPE_TO_FIELD[cond_type]] = True
    for taint in extract_node_taints(node):
        field_name = _PRESSURE_TAINT_TO_FIELD.get(taint["key"])
        if field_name:
            result[field_name] = True
        elif taint["key"] == "node.kubernetes.io/unschedulable":
            result["unschedulable"] = True
    return result


def taint_to_toleration(taint: Mapping[str, Any]) -> dict[str, str] | None:
    """Convert a static ``NoSchedule``/``PreferNoSchedule`` taint to a toleration dict.

    Never converts ``node.kubernetes.io/*`` condition taints or ``NoExecute`` taints.
    Omits the ``"value"`` key completely when ``operator == "Exists"``.
    """
    if not isinstance(taint, Mapping):
        return None
    key = str(taint.get("key") or "").strip()
    if is_kubelet_condition_taint(key):
        return None
    effect = str(taint.get("effect") or "").strip()
    if effect not in STATIC_TOLERABLE_EFFECTS:
        return None
    raw_value = taint.get("value")
    value = "" if raw_value is None else str(raw_value)
    if value:
        return {"key": key, "operator": "Equal", "value": value, "effect": effect}
    return {"key": key, "operator": "Exists", "effect": effect}


def _toleration_dedup_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        entry.get("key"),
        entry.get("operator"),
        entry.get("value"),
        entry.get("effect"),
        entry.get("tolerationSeconds"),
    )


def merge_tolerations(
    *groups: Sequence[Mapping[str, Any]],
    strip_kubelet_conditions: bool = False,
) -> list[dict[str, Any]]:
    """Deduplicate toleration groups preserving order and returning fresh dicts."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for group in groups:
        if not group:
            continue
        for item in group:
            if not isinstance(item, Mapping):
                continue
            if strip_kubelet_conditions and is_kubelet_condition_taint(item.get("key")):
                continue
            fresh = {str(k): v for k, v in item.items()}
            if fresh.get("operator") == "Exists":
                fresh.pop("value", None)
            dedup_key = _toleration_dedup_key(fresh)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            merged.append(fresh)
    return merged


def static_tolerations_for_node(node: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return deduplicated static non-condition ``NoSchedule``/``PreferNoSchedule`` tolerations for one node."""
    tolerations: list[dict[str, str]] = []
    for taint in extract_node_taints(node):
        toleration = taint_to_toleration(taint)
        if toleration is not None:
            tolerations.append(toleration)
    return merge_tolerations(tolerations, strip_kubelet_conditions=True)


def _is_healthy_schedulable_node(node: Mapping[str, Any]) -> bool:
    conds = extract_node_conditions(node)
    if not conds["ready"] or conds["unschedulable"]:
        return False
    if any(conds[field_name] for field_name in _FIELD_TO_PRESSURE_CONDITION):
        return False
    return not any(is_kubelet_condition_taint(taint["key"]) for taint in extract_node_taints(node))


def common_cluster_static_tolerations(
    nodes: Sequence[Mapping[str, Any]],
    *,
    include_control_plane_baseline: bool = True,
) -> list[dict[str, str]]:
    """Return static tolerations shared by ALL healthy schedulable nodes in the cluster."""
    healthy_nodes = [node for node in nodes if isinstance(node, Mapping) and _is_healthy_schedulable_node(node)]
    common: list[dict[str, str]] = []
    if healthy_nodes:
        per_node_lists = [static_tolerations_for_node(node) for node in healthy_nodes]
        common_keys = {_toleration_dedup_key(t) for t in per_node_lists[0]}
        for tlist in per_node_lists[1:]:
            common_keys &= {_toleration_dedup_key(t) for t in tlist}
        for tol in per_node_lists[0]:
            if _toleration_dedup_key(tol) in common_keys:
                if (
                    include_control_plane_baseline
                    and tol.get("key") in CONTROL_PLANE_TAINT_KEYS
                    and tol.get("operator") == "Exists"
                ):
                    continue
                common.append(dict(tol))
    if include_control_plane_baseline:
        return merge_tolerations(BASELINE_CONTROL_PLANE_TOLERATIONS, common, strip_kubelet_conditions=True)
    return merge_tolerations(common, strip_kubelet_conditions=True)


@dataclass
class NodeHealthDiagnostic:
    """Schedulability and pressure diagnostic for a single Kubernetes node."""

    name: str
    schedulable: bool
    ready: bool
    unschedulable: bool = False
    pressure_conditions: list[str] = field(default_factory=list)
    condition_taints: list[dict[str, str]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    disk_pressure_detail: str | None = None

    def format_line(self) -> str:
        parts = list(self.reasons)
        if self.disk_pressure_detail:
            parts.append(self.disk_pressure_detail)
        detail = ", ".join(parts) if parts else "healthy"
        return f"{self.name}: {detail}"


@dataclass
class ClusterSchedulabilityReport:
    """Cluster-wide node schedulability summary and per-node blocker diagnostics."""

    total_nodes: int
    schedulable_nodes: list[str]
    unschedulable_nodes: list[NodeHealthDiagnostic]
    all_nodes: list[NodeHealthDiagnostic] = field(default_factory=list)

    @property
    def has_schedulable_node(self) -> bool:
        return len(self.schedulable_nodes) > 0

    @property
    def has_pressure_or_unhealthy(self) -> bool:
        return len(self.unschedulable_nodes) > 0

    @property
    def summary(self) -> str:
        healthy = len(self.schedulable_nodes)
        if self.total_nodes == 0:
            return "No Kubernetes nodes found in cluster."
        details = "; ".join(diag.format_line() for diag in self.unschedulable_nodes)
        if not self.has_schedulable_node:
            return f"0/{self.total_nodes} schedulable healthy nodes available (cannot schedule new pods): {details}"
        if self.unschedulable_nodes:
            return (
                f"{healthy}/{self.total_nodes} schedulable healthy nodes available "
                f"(some nodes have scheduling blockers: {details})"
            )
        return f"{healthy}/{self.total_nodes} schedulable healthy nodes available."


class ClusterUnschedulableError(Exception):
    """Raised when zero healthy pressure-free schedulable nodes remain in the cluster."""

    def __init__(self, report: ClusterSchedulabilityReport) -> None:
        self.report = report
        super().__init__(report.summary)


def evaluate_cluster_schedulability(nodes: Sequence[Mapping[str, Any]]) -> ClusterSchedulabilityReport:
    """Evaluate node readiness, cordons, pressure conditions, and condition taints."""
    schedulable_nodes: list[str] = []
    unschedulable_nodes: list[NodeHealthDiagnostic] = []
    all_nodes: list[NodeHealthDiagnostic] = []

    for index, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            continue
        metadata = node.get("metadata")
        name = str((metadata.get("name") if isinstance(metadata, Mapping) else "") or f"node-{index}").strip()
        conds = extract_node_conditions(node)
        taints = extract_node_taints(node)
        pressure_conditions = [
            cond_label for field_name, cond_label in _FIELD_TO_PRESSURE_CONDITION.items() if conds[field_name]
        ]
        condition_taints = [t for t in taints if is_kubelet_condition_taint(t["key"])]
        blocking_condition_taints = [t for t in condition_taints if t["effect"] in {"NoSchedule", "NoExecute"}]

        reasons: list[str] = []
        if not conds["ready"]:
            reasons.append("NotReady")
        if conds["unschedulable"]:
            reasons.append("Cordoned (spec.unschedulable=True)")
        for cond_label in pressure_conditions:
            reasons.append(f"{cond_label}=True")
        for taint in blocking_condition_taints:
            reasons.append(f"taint {taint['key']}:{taint['effect']}")

        is_healthy = (
            conds["ready"] and not conds["unschedulable"] and not pressure_conditions and not blocking_condition_taints
        )
        diag = NodeHealthDiagnostic(
            name=name,
            schedulable=is_healthy,
            ready=conds["ready"],
            unschedulable=conds["unschedulable"],
            pressure_conditions=pressure_conditions,
            condition_taints=condition_taints,
            reasons=reasons,
        )
        all_nodes.append(diag)
        if is_healthy:
            schedulable_nodes.append(name)
        else:
            unschedulable_nodes.append(diag)

    return ClusterSchedulabilityReport(
        total_nodes=len(all_nodes),
        schedulable_nodes=schedulable_nodes,
        unschedulable_nodes=unschedulable_nodes,
        all_nodes=all_nodes,
    )


def _format_fs_bytes(avail: Any, cap: Any) -> str | None:
    if isinstance(avail, bool) or isinstance(cap, bool):
        return None
    try:
        avail_f = float(avail)
        cap_f = float(cap)
    except (TypeError, ValueError):
        return None
    if avail_f < 0 or cap_f <= 0:
        return None
    gib = 1024.0**3
    pct = (avail_f / cap_f) * 100.0
    return f"{avail_f / gib:.1f}/{cap_f / gib:.1f} GiB ({pct:.1f}% free)"


async def inspect_node_disk_pressure_details(
    runner: CommandRunner,
    node_name: str,
    *,
    timeout: int = 10,
) -> str | None:
    """Best-effort inspect kubelet ``nodefs``/``imagefs`` and ``evictionHard`` for a node."""
    if not _is_valid_dns_subdomain(node_name):
        return None

    stats_payload: Mapping[str, Any] | None = None
    configz_payload: Mapping[str, Any] | None = None

    try:
        stats_res = await runner.run(
            ["kubectl", "get", "--raw", f"/api/v1/nodes/{node_name}/proxy/stats/summary"],
            timeout=timeout,
        )
        if stats_res.returncode == 0 and (stats_res.stdout or "").strip():
            parsed = json.loads(stats_res.stdout)
            if isinstance(parsed, Mapping):
                stats_payload = parsed
    except (FileNotFoundError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        stats_payload = None

    try:
        cfg_res = await runner.run(
            ["kubectl", "get", "--raw", f"/api/v1/nodes/{node_name}/proxy/configz"],
            timeout=timeout,
        )
        if cfg_res.returncode == 0 and (cfg_res.stdout or "").strip():
            parsed_cfg = json.loads(cfg_res.stdout)
            if isinstance(parsed_cfg, Mapping):
                configz_payload = parsed_cfg
    except (FileNotFoundError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        configz_payload = None

    eviction_hard: Mapping[str, Any] = {}
    if configz_payload is not None:
        kubelet_cfg = configz_payload.get("kubeletconfig")
        raw_evict = (
            kubelet_cfg.get("evictionHard") if isinstance(kubelet_cfg, Mapping) else configz_payload.get("evictionHard")
        )
        if isinstance(raw_evict, Mapping):
            eviction_hard = raw_evict

    evict_parts = [f"{k}={v}" for k, v in eviction_hard.items() if isinstance(k, str) and v is not None]
    nodefs_evict = [f"{k}={v}" for k, v in eviction_hard.items() if str(k).startswith("nodefs.") and v is not None]
    imagefs_evict = [f"{k}={v}" for k, v in eviction_hard.items() if str(k).startswith("imagefs.") and v is not None]

    segments: list[str] = []
    if stats_payload is not None:
        node_obj = stats_payload.get("node")
        if isinstance(node_obj, Mapping):
            nodefs = node_obj.get("fs")
            if isinstance(nodefs, Mapping):
                formatted = _format_fs_bytes(nodefs.get("availableBytes"), nodefs.get("capacityBytes"))
                if formatted:
                    suffix = f" [evictionHard: {', '.join(nodefs_evict)}]" if nodefs_evict else ""
                    segments.append(f"nodefs: {formatted}{suffix}")
            runtime_obj = node_obj.get("runtime")
            imagefs = runtime_obj.get("imageFs") if isinstance(runtime_obj, Mapping) else None
            if isinstance(imagefs, Mapping):
                formatted = _format_fs_bytes(imagefs.get("availableBytes"), imagefs.get("capacityBytes"))
                if formatted:
                    suffix = f" [evictionHard: {', '.join(imagefs_evict)}]" if imagefs_evict else ""
                    segments.append(f"imagefs: {formatted}{suffix}")

    if evict_parts and (not segments or (not nodefs_evict and not imagefs_evict)):
        segments.append(f"evictionHard: {', '.join(evict_parts)}")

    return " | ".join(segments) if segments else None


def _has_schedulability_metadata(nodes: Sequence[Mapping[str, Any]]) -> bool:
    for node in nodes:
        if not isinstance(node, Mapping):
            continue
        status = node.get("status")
        if isinstance(status, Mapping):
            conditions = status.get("conditions")
            if isinstance(conditions, Sequence) and not isinstance(conditions, (str, bytes)) and len(conditions) > 0:
                return True
        spec = node.get("spec")
        if isinstance(spec, Mapping):
            if "unschedulable" in spec:
                return True
            taints = spec.get("taints")
            if isinstance(taints, Sequence) and not isinstance(taints, (str, bytes)) and len(taints) > 0:
                return True
    return False


async def check_cluster_schedulability(
    runner: CommandRunner | None = None,
    *,
    cluster_id: str | None = None,
    enrich_disk_pressure: bool = True,
) -> ClusterSchedulabilityReport | None:
    """Inspect cluster nodes and return a schedulability report, or None if unavailable."""
    try:
        active_runner = runner if runner is not None else scoped_runner(cluster_id)
        result = await active_runner.run(["kubectl", "get", "nodes", "-o", "json"], timeout=15)
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    try:
        payload = json.loads(getattr(result, "stdout", "") or "{}")
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        return None
    node_items = [item for item in items if isinstance(item, Mapping)]
    if not node_items or not _has_schedulability_metadata(node_items):
        return None

    report = evaluate_cluster_schedulability(node_items)
    if enrich_disk_pressure:
        for diag in report.unschedulable_nodes:
            if "DiskPressure" in diag.pressure_conditions:
                detail = await inspect_node_disk_pressure_details(active_runner, diag.name)
                if detail:
                    diag.disk_pressure_detail = detail
    return report


async def ensure_cluster_schedulable(
    runner: CommandRunner | None = None,
    *,
    cluster_id: str | None = None,
) -> ClusterSchedulabilityReport | None:
    """Fail fast with :class:`ClusterUnschedulableError` when zero healthy nodes remain."""
    report = await check_cluster_schedulability(
        runner=runner,
        cluster_id=cluster_id,
        enrich_disk_pressure=True,
    )
    if report is None:
        return None
    if report.total_nodes > 0 and not report.has_schedulable_node:
        raise ClusterUnschedulableError(report)
    if report.unschedulable_nodes:
        logger.warning("Cluster has partial node scheduling blockers: %s", report.summary)
    return report


def render_node_schedulability_preflight_function() -> list[str]:
    """Return POSIX bash + awk lines defining ``_inspect_disk_pressure_node`` and ``check_cluster_schedulability``."""
    nodes_jp = (
        "{range .items[*]}"
        '{.metadata.name}{"\\t"}'
        '{.spec.unschedulable}{"\\t"}'
        '{.status.conditions[?(@.type=="Ready")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="DiskPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="MemoryPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="PIDPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="NetworkUnavailable")].status}{"\\t"}'
        '{range .spec.taints[*]}{.key}{"="}{.value}{":"}{.effect}{";"}{end}{"\\n"}'
        "{end}"
    )
    nodes_awk = (
        "BEGIN { total = 0; healthy = 0 } "
        'NF < 7 || $1 == "" { next } '
        "{ "
        "total++; "
        'ready = ($3 == "True"); '
        'cordoned = ($2 == "true" || $2 == "True"); '
        'dp = ($4 == "True"); mp = ($5 == "True"); pp = ($6 == "True"); nu = ($7 == "True"); '
        'cond_taints = ""; '
        'n = split($8, tlist, ";"); '
        "for (i = 1; i <= n; i++) { "
        '  t = tlist[i]; if (t == "") continue; '
        '  cpos = 0; for (j = length(t); j >= 1; j--) { if (substr(t, j, 1) == ":") { cpos = j; break } } '
        '  eff = (cpos > 0 ? substr(t, cpos + 1) : ""); '
        "  kv = (cpos > 0 ? substr(t, 1, cpos - 1) : t); "
        '  epos = index(kv, "="); '
        "  k = (epos > 0 ? substr(kv, 1, epos - 1) : kv); "
        '  if (k == "node.kubernetes.io/disk-pressure") dp = 1; '
        '  else if (k == "node.kubernetes.io/memory-pressure") mp = 1; '
        '  else if (k == "node.kubernetes.io/pid-pressure") pp = 1; '
        '  else if (k == "node.kubernetes.io/network-unavailable") nu = 1; '
        '  else if (k == "node.kubernetes.io/unschedulable") cordoned = 1; '
        '  if (k ~ /^node\\.kubernetes\\.io\\// && (eff == "NoSchedule" || eff == "NoExecute")) { '
        '    cond_taints = (cond_taints == "" ? k ":" eff : cond_taints ", " k ":" eff) '
        "  } "
        "} "
        'reasons = ""; '
        'if (!ready) reasons = "NotReady"; '
        'if (cordoned) reasons = (reasons == "" ? "Cordoned" : reasons ", Cordoned"); '
        'if (dp) reasons = (reasons == "" ? "DiskPressure=True" : reasons ", DiskPressure=True"); '
        'if (mp) reasons = (reasons == "" ? "MemoryPressure=True" : reasons ", MemoryPressure=True"); '
        'if (pp) reasons = (reasons == "" ? "PIDPressure=True" : reasons ", PIDPressure=True"); '
        'if (nu) reasons = (reasons == "" ? "NetworkUnavailable=True" : reasons ", NetworkUnavailable=True"); '
        'if (cond_taints != "") reasons = (reasons == "" ? "taint " cond_taints : reasons ", taint " cond_taints); '
        'if (reasons != "") { printf "UNHEALTHY|%s|%d|%s\\n", $1, dp, reasons } '
        "else { healthy++ } "
        "} "
        'END { printf "SUMMARY|%d|%d\\n", total, healthy }'
    )
    disk_awk = (
        "function extract_obj(s, key,    pat, rest, pos, depth, in_str, esc, i, ch) { "
        '  pat = "\\"" key "\\"[[:space:]]*:[[:space:]]*\\\\{"; '
        '  if (!match(s, pat)) return ""; '
        "  rest = substr(s, RSTART); "
        '  pos = index(rest, "{"); '
        '  if (pos <= 0) return ""; '
        "  depth = 0; in_str = 0; esc = 0; "
        "  for (i = pos; i <= length(rest); i++) { "
        "    ch = substr(rest, i, 1); "
        "    if (esc) { esc = 0; continue } "
        '    if (in_str) { if (ch == "\\\\") esc = 1; else if (ch == "\\"") in_str = 0; continue } '
        '    if (ch == "\\"") { in_str = 1; continue } '
        '    if (ch == "{") depth++; '
        '    else if (ch == "}") { depth--; if (depth == 0) return substr(rest, pos, i - pos + 1) } '
        "  } "
        '  return "" '
        "} "
        "function extract_num(obj, key,    pat, rest) { "
        '  if (obj == "") return -1; '
        '  pat = "\\"" key "\\"[[:space:]]*:[[:space:]]*[0-9]+(\\\\.[0-9]+)?([eE][+-]?[0-9]+)?"; '
        "  if (!match(obj, pat)) return -1; "
        "  rest = substr(obj, RSTART, RLENGTH); "
        '  sub(/^[^:]*:[[:space:]]*/, "", rest); '
        "  return rest + 0 "
        "} "
        "function extract_str(obj, key,    pat, rest) { "
        '  if (obj == "") return ""; '
        '  pat = "\\"" key "\\"[[:space:]]*:[[:space:]]*\\"[^\\"]*\\""; '
        '  if (!match(obj, pat)) return ""; '
        "  rest = substr(obj, RSTART, RLENGTH); "
        '  sub(/^[^:]*:[[:space:]]*"/, "", rest); '
        '  sub(/"$/, "", rest); '
        "  return rest "
        "} "
        'BEGIN { stats_s = ""; cfg_s = "" } '
        'FILENAME == stats_path { stats_s = stats_s " " $0; next } '
        '{ cfg_s = cfg_s " " $0 } '
        "END { "
        '  node_obj = extract_obj(stats_s, "node"); '
        '  fs_obj = extract_obj(node_obj, "fs"); '
        '  rt_obj = extract_obj(node_obj, "runtime"); '
        '  img_obj = extract_obj(rt_obj, "imageFs"); '
        '  cfg_root = extract_obj(cfg_s, "kubeletconfig"); '
        '  ev_obj = extract_obj((cfg_root != "" ? cfg_root : cfg_s), "evictionHard"); '
        '  ev_node = extract_str(ev_obj, "nodefs\\\\.available"); '
        '  ev_img = extract_str(ev_obj, "imagefs\\\\.available"); '
        '  out = ""; gib = 1073741824.0; '
        '  na = extract_num(fs_obj, "availableBytes"); nc = extract_num(fs_obj, "capacityBytes"); '
        "  if (na >= 0 && nc > 0) { "
        '    seg = sprintf("nodefs: %.1f/%.1f GiB (%.1f%% free)", na / gib, nc / gib, (na / nc) * 100.0); '
        '    if (ev_node != "") seg = seg " [evictionHard: nodefs.available=" ev_node "]"; '
        "    out = seg "
        "  } "
        '  ia = extract_num(img_obj, "availableBytes"); ic = extract_num(img_obj, "capacityBytes"); '
        "  if (ia >= 0 && ic > 0) { "
        '    seg = sprintf("imagefs: %.1f/%.1f GiB (%.1f%% free)", ia / gib, ic / gib, (ia / ic) * 100.0); '
        '    if (ev_img != "") seg = seg " [evictionHard: imagefs.available=" ev_img "]"; '
        '    out = (out == "" ? seg : out " | " seg) '
        "  } "
        '  if (out == "" && (ev_node != "" || ev_img != "")) { '
        '    if (ev_node != "") out = "evictionHard: nodefs.available=" ev_node; '
        '    if (ev_img != "") { '
        '      out = (out == "" ? "evictionHard: imagefs.available=" ev_img : out ", imagefs.available=" ev_img) '
        "    } "
        "  } "
        '  if (out != "") print out '
        "}"
    )
    return [
        "_inspect_disk_pressure_node() {",
        '  local node="$1"',
        '  if [[ -z "$node" || ${#node} -gt 253 || ! "$node" =~ ^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$ ]]; then',
        "    return 0",
        "  fi",
        '  local stats_file="" cfg_file="" detail=""',
        '  stats_file="$(mktemp "${TMP_DIR:-/tmp}/lens-node-stats.XXXXXX")"',
        '  cfg_file="$(mktemp "${TMP_DIR:-/tmp}/lens-node-cfg.XXXXXX")"',
        '  kubectl get --raw "/api/v1/nodes/${node}/proxy/stats/summary" >"$stats_file" 2>/dev/null || true',
        '  kubectl get --raw "/api/v1/nodes/${node}/proxy/configz" >"$cfg_file" 2>/dev/null || true',
        f'  detail="$(awk -v stats_path="$stats_file" \'{disk_awk}\' "$stats_file" "$cfg_file" 2>/dev/null || true)"',
        '  rm -f -- "$stats_file" "$cfg_file"',
        '  if [[ -n "$detail" ]]; then',
        "    printf '%s\\n' \"$detail\"",
        "  fi",
        "  return 0",
        "}",
        "",
        "check_cluster_schedulability() {",
        "  local warn_only=0",
        '  if [[ "${1:-}" == "--warn-only" ]]; then',
        "    warn_only=1",
        "  fi",
        '  local nodes_raw="" parsed="" total_nodes=0 healthy_nodes=0',
        '  local unhealthy_report="" tag="" col1="" col2="" col3="" dp_detail=""',
        (f"  nodes_raw=\"$(kubectl get nodes -o jsonpath='{nodes_jp}' 2>/dev/null || true)\""),
        '  if [[ -z "$nodes_raw" ]]; then',
        "    return 0",
        "  fi",
        f"  parsed=\"$(printf '%s\\n' \"$nodes_raw\" | awk -F'\\t' '{nodes_awk}' || true)\"",
        "  local nl=$'\\n'",
        "  while IFS='|' read -r tag col1 col2 col3; do",
        '    if [[ "$tag" == "UNHEALTHY" ]]; then',
        '      dp_detail=""',
        '      if [[ "$col2" == "1" ]]; then',
        '        dp_detail="$(_inspect_disk_pressure_node "$col1" || true)"',
        "      fi",
        '      if [[ -n "$dp_detail" ]]; then',
        '        unhealthy_report="${unhealthy_report}  ${col1}: ${col3} (${dp_detail})${nl}"',
        "      else",
        '        unhealthy_report="${unhealthy_report}  ${col1}: ${col3}${nl}"',
        "      fi",
        '    elif [[ "$tag" == "SUMMARY" ]]; then',
        '      total_nodes="${col1:-0}"',
        '      healthy_nodes="${col2:-0}"',
        "    fi",
        '  done <<< "$parsed"',
        '  if [[ ! "$total_nodes" =~ ^[0-9]+$ ]] || (( total_nodes == 0 )); then',
        "    return 0",
        "  fi",
        '  if [[ ! "$healthy_nodes" =~ ^[0-9]+$ ]]; then',
        "    healthy_nodes=0",
        "  fi",
        "  if (( healthy_nodes == 0 )); then",
        '    echo "Error: 0/${total_nodes} schedulable healthy nodes available; pod scheduling will fail:" >&2',
        "    printf '%s' \"$unhealthy_report\" >&2",
        "    if (( warn_only )); then",
        "      return 0",
        "    fi",
        "    return 1",
        "  fi",
        '  if [[ -n "$unhealthy_report" ]]; then',
        (
            '    echo "Warning: ${healthy_nodes}/${total_nodes} schedulable healthy nodes available; '
            'some nodes have scheduling blockers:" >&2'
        ),
        "    printf '%s' \"$unhealthy_report\" >&2",
        "  fi",
        "  return 0",
        "}",
    ]


def render_static_taint_tolerations_overlay_function() -> list[str]:
    """Return POSIX bash + awk lines defining ``build_static_taint_tolerations_overlay``."""
    nodes_jp = (
        "{range .items[*]}"
        '{.metadata.name}{"\\t"}'
        '{.spec.unschedulable}{"\\t"}'
        '{.status.conditions[?(@.type=="Ready")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="DiskPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="MemoryPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="PIDPressure")].status}{"\\t"}'
        '{.status.conditions[?(@.type=="NetworkUnavailable")].status}{"\\t"}'
        '{range .spec.taints[*]}{.key}{"="}{.value}{":"}{.effect}{";"}{end}{"\\n"}'
        "{end}"
    )
    overlay_awk = (
        "function valid_taint_key(k,    spos, pfx, nm) { "
        '  if (k == "" || length(k) > 317) return 0; '
        "  if (k ~ /^node\\.kubernetes\\.io\\//) return 0; "
        "  if (k !~ /^([a-z0-9]([-a-z0-9.]*[a-z0-9])?\\/)?[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?$/) return 0; "
        '  spos = index(k, "/"); '
        "  if (spos > 0) { "
        "    pfx = substr(k, 1, spos - 1); nm = substr(k, spos + 1); "
        "    if (length(pfx) > 253 || length(nm) > 63) return 0 "
        "  } else if (length(k) > 63) { "
        "    return 0 "
        "  } "
        "  return 1 "
        "} "
        "function valid_taint_val(v) { "
        "  if (length(v) > 63) return 0; "
        "  return (v ~ /^$|^[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?$/) "
        "} "
        "function emit_tol_list(indent,    j, parts) { "
        '  printf "%s- key: \\"node-role.kubernetes.io/control-plane\\"\\n", indent; '
        '  printf "%s  operator: \\"Exists\\"\\n", indent; '
        '  printf "%s- key: \\"node-role.kubernetes.io/master\\"\\n", indent; '
        '  printf "%s  operator: \\"Exists\\"\\n", indent; '
        "  for (j = 1; j <= extra_n; j++) { "
        '    split(extra_list[j], parts, "\\034"); '
        '    printf "%s- key: \\"%s\\"\\n", indent, parts[1]; '
        '    if (parts[2] != "") { '
        '      printf "%s  operator: \\"Equal\\"\\n", indent; '
        '      printf "%s  value: \\"%s\\"\\n", indent, parts[2]; '
        "    } else { "
        '      printf "%s  operator: \\"Exists\\"\\n", indent; '
        "    } "
        '    printf "%s  effect: \\"%s\\"\\n", indent, parts[3]; '
        "  } "
        "} "
        "BEGIN { healthy = 0; order_n = 0; extra_n = 0 } "
        'NF < 7 || $1 == "" { next } '
        "{ "
        '  if ($3 != "True") next; '
        '  if ($2 == "true" || $2 == "True") next; '
        '  if ($4 == "True" || $5 == "True" || $6 == "True" || $7 == "True") next; '
        "  has_cond_taint = 0; "
        '  split("", cur); '
        '  n = split($8, tlist, ";"); '
        "  for (i = 1; i <= n; i++) { "
        '    t = tlist[i]; if (t == "") continue; '
        '    cpos = 0; for (j = length(t); j >= 1; j--) { if (substr(t, j, 1) == ":") { cpos = j; break } } '
        '    eff = (cpos > 0 ? substr(t, cpos + 1) : ""); '
        "    kv = (cpos > 0 ? substr(t, 1, cpos - 1) : t); "
        '    epos = index(kv, "="); '
        "    k = (epos > 0 ? substr(kv, 1, epos - 1) : kv); "
        '    v = (epos > 0 ? substr(kv, epos + 1) : ""); '
        "    if (k ~ /^node\\.kubernetes\\.io\\//) { has_cond_taint = 1; break } "
        '    if (eff != "NoSchedule" && eff != "PreferNoSchedule") continue; '
        "    if (!valid_taint_key(k) || !valid_taint_val(v)) continue; "
        '    if (v == "" && (k == "node-role.kubernetes.io/control-plane" '
        '|| k == "node-role.kubernetes.io/master")) continue; '
        '    tk = k "\\034" v "\\034" eff; '
        "    if (!(tk in cur)) { "
        "      cur[tk] = 1; "
        "      if (!(tk in seen_order)) { seen_order[tk] = 1; order[++order_n] = tk } "
        "    } "
        "  } "
        "  if (has_cond_taint) next; "
        "  healthy++; "
        "  for (tk in cur) counts[tk]++; "
        "} "
        "END { "
        "  if (healthy == 0) exit 0; "
        "  for (i = 1; i <= order_n; i++) { "
        "    tk = order[i]; "
        "    if (counts[tk] == healthy) extra_list[++extra_n] = tk "
        "  } "
        "  if (extra_n == 0) exit 0; "
        '  printf "prometheusOperator:\\n  tolerations:\\n"; emit_tol_list("    "); '
        '  printf "  admissionWebhooks:\\n    patch:\\n      tolerations:\\n"; emit_tol_list("        "); '
        '  printf "prometheus:\\n  prometheusSpec:\\n    tolerations:\\n"; emit_tol_list("      "); '
        '  printf "grafana:\\n  tolerations:\\n"; emit_tol_list("    "); '
        '  printf "kube-state-metrics:\\n  tolerations:\\n"; emit_tol_list("    "); '
        '  printf "alertmanager:\\n  alertmanagerSpec:\\n    tolerations:\\n"; emit_tol_list("      "); '
        "}"
    )
    return [
        "build_static_taint_tolerations_overlay() {",
        '  local out_file="$1"',
        '  if [[ -z "$out_file" ]]; then',
        "    return 0",
        "  fi",
        '  local nodes_raw="" overlay_yaml=""',
        (f"  nodes_raw=\"$(kubectl get nodes -o jsonpath='{nodes_jp}' 2>/dev/null || true)\""),
        '  if [[ -z "$nodes_raw" ]]; then',
        "    return 0",
        "  fi",
        f"  overlay_yaml=\"$(printf '%s\\n' \"$nodes_raw\" | awk -F'\\t' '{overlay_awk}' || true)\"",
        '  if [[ -n "$overlay_yaml" ]]; then',
        '    printf \'%s\\n\' "$overlay_yaml" >"$out_file"',
        "  fi",
        "  return 0",
        "}",
    ]


def _is_valid_helm_release(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 253 and bool(_HELM_RELEASE_NAME.fullmatch(value))


def _is_valid_namespace(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 63 and bool(_NAMESPACE.fullmatch(value))


_HELM_UPGRADE_VALUE_FLAGS = frozenset(
    {
        "-n",
        "--namespace",
        "-f",
        "--values",
        "--version",
        "--repo",
        "--timeout",
        "--description",
        "--history-max",
        "--ca-file",
        "--cert-file",
        "--key-file",
        "--keyring",
        "--password",
        "--username",
        "--post-renderer",
        "--post-renderer-args",
        "-o",
        "--output",
        "--set",
        "--set-string",
        "--set-file",
        "--set-json",
        "--set-literal",
        "-l",
        "--labels",
        "--kube-apiserver",
        "--kube-as-group",
        "--kube-as-user",
        "--kube-ca-file",
        "--kube-context",
        "--kube-tls-server-name",
        "--kube-token",
        "--kubeconfig",
        "--burst-limit",
        "--qps",
        "--registry-config",
        "--repository-cache",
        "--repository-config",
    }
)


def extract_helm_upgrade_target(argv: Sequence[str]) -> tuple[str, str] | None:
    """Return ``(release, namespace)`` for ``helm upgrade --install`` invocations, or None."""
    if len(argv) < 4 or list(argv[:3]) != ["helm", "upgrade", "--install"]:
        return None
    release: str | None = None
    namespace = "default"
    end_of_flags = False
    index = 3
    while index < len(argv):
        arg = argv[index]
        if end_of_flags:
            if release is None and arg:
                release = arg
            index += 1
            continue
        if arg == "--":
            end_of_flags = True
            index += 1
            continue
        if arg in {"-n", "--namespace"}:
            if index + 1 >= len(argv):
                return None
            ns_val = argv[index + 1]
            if not _is_valid_namespace(ns_val):
                return None
            namespace = ns_val
            index += 2
            continue
        if arg.startswith("--namespace=") or arg.startswith("-n="):
            ns_val = arg.split("=", 1)[1]
            if not _is_valid_namespace(ns_val):
                return None
            namespace = ns_val
            index += 1
            continue
        if arg.startswith("-"):
            if "=" not in arg and arg in _HELM_UPGRADE_VALUE_FLAGS:
                if index + 1 >= len(argv):
                    return None
                index += 2
                continue
            index += 1
            continue
        if release is None:
            release = arg
        index += 1
    if not _is_valid_helm_release(release) or not _is_valid_namespace(namespace):
        return None
    assert release is not None
    return release, namespace


async def _delete_pending_helm_secrets(runner: CommandRunner, release: str, namespace: str) -> bool:
    if not _is_valid_helm_release(release) or not _is_valid_namespace(namespace):
        return False
    selector = f"owner=helm,name={release},status in (pending-install,pending-upgrade,pending-rollback)"
    try:
        result = await runner.run(
            ["kubectl", "delete", "secret", "--namespace", namespace, "-l", selector, "--ignore-not-found"],
            timeout=60,
        )
    except (FileNotFoundError, TimeoutError, OSError) as error:
        logger.warning(
            "Failed deleting stuck pending Helm secrets for %s in namespace %s: %s",
            release,
            namespace,
            error,
        )
        return False
    return result.returncode == 0


def _select_prior_helm_revision(entries: Any) -> int | None:
    if not isinstance(entries, list):
        return None
    best_deployed: int | None = None
    best_superseded: int | None = None
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        raw_rev = entry.get("revision")
        if isinstance(raw_rev, bool):
            continue
        try:
            rev = int(raw_rev)
        except (TypeError, ValueError):
            continue
        if rev <= 0:
            continue
        entry_status = str(entry.get("status") or "").strip().lower()
        if entry_status == "deployed" and (best_deployed is None or rev > best_deployed):
            best_deployed = rev
        elif entry_status == "superseded" and (best_superseded is None or rev > best_superseded):
            best_superseded = rev
    return best_deployed if best_deployed is not None else best_superseded


async def _delete_pending_helm_hook_jobs(runner: CommandRunner, release: str, namespace: str) -> list[str]:
    """Delete incomplete Helm hook Jobs belonging to ``release`` in ``namespace``."""
    if not _is_valid_helm_release(release) or not _is_valid_namespace(namespace):
        return []
    try:
        jobs_result = await runner.run(
            ["kubectl", "get", "jobs", "--namespace", namespace, "-o", "json"],
            timeout=30,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return []
    if jobs_result.returncode != 0:
        return []
    try:
        payload = json.loads(jobs_result.stdout or "{}")
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    items = payload.get("items") if isinstance(payload, Mapping) else None
    if not isinstance(items, list):
        return []

    deleted: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        metadata = item.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        job_name = str(metadata.get("name") or "").strip()
        if not _is_valid_dns_subdomain(job_name):
            continue
        status_obj = item.get("status")
        succeeded_raw = status_obj.get("succeeded", 0) if isinstance(status_obj, Mapping) else 0
        if isinstance(succeeded_raw, bool):
            continue
        try:
            succeeded = int(succeeded_raw or 0)
        except (TypeError, ValueError):
            succeeded = 0
        if succeeded >= 1:
            continue
        annotations = metadata.get("annotations")
        annotations_map = annotations if isinstance(annotations, Mapping) else {}
        if not str(annotations_map.get("helm.sh/hook") or "").strip():
            continue
        labels = metadata.get("labels")
        labels_map = labels if isinstance(labels, Mapping) else {}
        explicit_release_owners = [
            value
            for value in (
                str(labels_map.get("app.kubernetes.io/instance") or "").strip(),
                str(labels_map.get("release") or "").strip(),
                str(annotations_map.get("meta.helm.sh/release-name") or "").strip(),
            )
            if value
        ]
        belongs_to_release = (
            release in explicit_release_owners if explicit_release_owners else job_name.startswith(f"{release}-")
        )
        if not belongs_to_release:
            continue
        try:
            del_res = await runner.run(
                ["kubectl", "delete", "job", "--namespace", namespace, "--ignore-not-found", "--", job_name],
                timeout=30,
            )
            if del_res.returncode == 0:
                deleted.append(job_name)
        except (FileNotFoundError, TimeoutError, OSError) as error:
            logger.warning(
                "Failed deleting leftover Helm hook Job %s for %s in namespace %s: %s",
                job_name,
                release,
                namespace,
                error,
            )
    return deleted


async def recover_pending_helm_release(runner: CommandRunner, release: str, namespace: str) -> str | None:
    """Recover a Helm release stuck in a pending-* state before upgrade/install.

    Returns ``"rolled_back"``, ``"uninstalled"``, ``"deleted_pending_secrets"``,
    or ``None`` when the release is absent, healthy, invalid, or unrecoverable.
    """
    if not _is_valid_helm_release(release) or not _is_valid_namespace(namespace):
        logger.warning(
            "Skipping Helm pending recovery for invalid release/namespace (%r, %r)",
            release,
            namespace,
        )
        return None
    try:
        status_result = await runner.run(
            ["helm", "status", release, "--namespace", namespace, "-o", "json"],
            timeout=60,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return None
    if status_result.returncode != 0:
        return None
    try:
        payload = json.loads(status_result.stdout or "{}")
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    info = payload.get("info")
    status = str((info.get("status") if isinstance(info, Mapping) else "") or "").strip().lower()
    if status not in HELM_PENDING_STATUSES:
        return None

    logger.warning(
        "Detected stuck Helm release %s in namespace %s (status=%s); attempting recovery",
        release,
        namespace,
        status,
    )

    if status in {"pending-upgrade", "pending-rollback"}:
        prior_rev: int | None = None
        history_ok = False
        try:
            history_result = await runner.run(
                ["helm", "history", release, "--namespace", namespace, "--max", "256", "-o", "json"],
                timeout=60,
            )
            if history_result.returncode == 0:
                parsed_history = json.loads(history_result.stdout or "[]")
                if isinstance(parsed_history, list):
                    history_ok = True
                    prior_rev = _select_prior_helm_revision(parsed_history)
        except (FileNotFoundError, TimeoutError, OSError, json.JSONDecodeError):
            history_ok = False
            prior_rev = None

        if not history_ok:
            logger.warning(
                "Helm history unavailable for %s in namespace %s; deleting pending release secrets",
                release,
                namespace,
            )
            if await _delete_pending_helm_secrets(runner, release, namespace):
                await _delete_pending_helm_hook_jobs(runner, release, namespace)
                return "deleted_pending_secrets"
            return None

        if prior_rev is not None:
            try:
                rollback_result = await runner.run(
                    ["helm", "rollback", release, str(prior_rev), "--namespace", namespace, "--cleanup-on-fail"],
                    timeout=60,
                )
            except (FileNotFoundError, TimeoutError, OSError) as error:
                logger.warning("Helm rollback failed for %s in namespace %s: %s", release, namespace, error)
                rollback_result = None
            if rollback_result is not None and rollback_result.returncode == 0:
                logger.info(
                    "Rolled back stuck Helm release %s in namespace %s to revision %d",
                    release,
                    namespace,
                    prior_rev,
                )
                await _delete_pending_helm_hook_jobs(runner, release, namespace)
                return "rolled_back"
            logger.warning(
                "Helm rollback failed for %s in namespace %s; deleting pending release secrets",
                release,
                namespace,
            )
            if await _delete_pending_helm_secrets(runner, release, namespace):
                await _delete_pending_helm_hook_jobs(runner, release, namespace)
                return "deleted_pending_secrets"
            return None

    try:
        uninstall_result = await runner.run(
            ["helm", "uninstall", release, "--namespace", namespace],
            timeout=60,
        )
    except (FileNotFoundError, TimeoutError, OSError) as error:
        logger.warning("Helm uninstall failed for %s in namespace %s: %s", release, namespace, error)
        uninstall_result = None
    if uninstall_result is not None and uninstall_result.returncode == 0:
        logger.info("Uninstalled stuck Helm release %s in namespace %s", release, namespace)
        await _delete_pending_helm_hook_jobs(runner, release, namespace)
        return "uninstalled"
    logger.warning(
        "Helm uninstall failed for %s in namespace %s; deleting pending release secrets",
        release,
        namespace,
    )
    if await _delete_pending_helm_secrets(runner, release, namespace):
        await _delete_pending_helm_hook_jobs(runner, release, namespace)
        return "deleted_pending_secrets"
    return None


def render_helm_pending_recovery_function() -> list[str]:
    """Return bash lines defining ``recover_pending_helm_release`` using standard POSIX tools."""
    history_awk = (
        'BEGIN { rev=""; st=""; best_dep=0; best_sup=0; is_yaml=0 } '
        "function record_entry(r, s) { "
        'gsub(/["\\047[:space:]]/, "", r); '
        'gsub(/["\\047[:space:]]/, "", s); '
        "s = tolower(s); "
        "if (r ~ /^[0-9]+$/) { "
        "r_num = r + 0; "
        'if (s == "deployed" && r_num > best_dep) best_dep = r_num; '
        'else if (s == "superseded" && r_num > best_sup) best_sup = r_num '
        "} "
        "} "
        "/^- / { "
        "is_yaml = 1; "
        'if (rev != "" || st != "") record_entry(rev, st); '
        'rev = ""; st = ""; '
        'sub(/^- /, "") '
        "} "
        "/^[[:space:]]*revision:[[:space:]]*/ { "
        "is_yaml = 1; line = $0; "
        'sub(/^[[:space:]]*revision:[[:space:]]*/, "", line); '
        "rev = line; next "
        "} "
        "/^[[:space:]]*status:[[:space:]]*/ { "
        "is_yaml = 1; line = $0; "
        'sub(/^[[:space:]]*status:[[:space:]]*/, "", line); '
        "st = line; next "
        "} "
        "!is_yaml && /^[[:space:]]*[0-9]+[[:space:]]+/ { "
        "r = $1; "
        "for (i = 2; i <= NF; i++) { "
        "tok = tolower($i); "
        'if (tok == "deployed" || tok == "superseded" || tok == "failed" '
        '|| tok == "uninstalled" || tok ~ /^pending-/) { '
        "record_entry(r, tok); break "
        "} "
        "} "
        "} "
        "END { "
        'if (is_yaml && (rev != "" || st != "")) record_entry(rev, st); '
        "if (best_dep > 0) print best_dep; "
        "else if (best_sup > 0) print best_sup "
        "}"
    )
    jobs_jp = (
        "{range .items[*]}"
        '{.metadata.name}{"\\t"}'
        '{.status.succeeded}{"\\t"}'
        '{.metadata.annotations.helm\\.sh/hook}{"\\t"}'
        '{.metadata.labels.app\\.kubernetes\\.io/instance}{"\\t"}'
        '{.metadata.labels.release}{"\\t"}'
        '{.metadata.annotations.meta\\.helm\\.sh/release-name}{"\\n"}'
        "{end}"
    )
    jobs_awk = (
        '$1 != "" && ($2 == "" || ($2 ~ /^[0-9]+$/ && ($2 + 0) < 1)) '
        '&& $3 != "" '
        '&& (($4 != "" || $5 != "" || $6 != "") ? ($4 == rel || $5 == rel || $6 == rel) : index($1, rel "-") == 1) '
        "{ print $1 }"
    )
    return [
        "recover_pending_helm_release() {",
        '  local release="$1"',
        '  local ns="$2"',
        '  if [[ -z "$release" || ${#release} -gt 253 || ! "$release" =~ ^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$ ]]; then',
        "    return 0",
        "  fi",
        '  if [[ -z "$ns" || ${#ns} -gt 63 || ! "$ns" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]]; then',
        "    return 0",
        "  fi",
        '  local status_out="" status="" hist_out="" last_rev=""',
        "  local need_uninstall=0 need_secret_cleanup=0 was_pending=0",
        '  local hook_jobs_raw="" hook_job=""',
        '  status_out="$(helm status "$release" --namespace "$ns" 2>/dev/null || true)"',
        (
            '  status="$(printf \'%s\\n\' "$status_out" '
            '| awk \'/^STATUS:/ { sub(/^STATUS:[[:space:]]*/, ""); gsub(/[[:space:]]+$/, ""); '
            "print tolower($0); exit }' | tr -d '\\r' || true)\""
        ),
        '  case "$status" in',
        "    pending-upgrade|pending-rollback)",
        "      was_pending=1",
        (
            "      echo \"Detected stuck Helm release '$release' in namespace '$ns' "
            '(status=$status); attempting recovery." >&2'
        ),
        '      if hist_out="$(helm history "$release" --namespace "$ns" --max 256 -o yaml 2>/dev/null)"; then',
        f"        last_rev=\"$(printf '%s\\n' \"$hist_out\" | awk '{history_awk}' || true)\"",
        '        if [[ "$last_rev" =~ ^[0-9]+$ ]] && (( 10#$last_rev > 0 )); then',
        ("          echo \"Rolling back stuck Helm release '$release' in namespace '$ns' to revision $last_rev.\" >&2"),
        '          if ! helm rollback "$release" "$last_rev" --namespace "$ns" --cleanup-on-fail; then',
        "            need_secret_cleanup=1",
        "          fi",
        "        else",
        "          need_uninstall=1",
        "        fi",
        "      else",
        (
            "        echo \"Could not query Helm history for '$release' in namespace '$ns'; "
            'deleting pending release secrets." >&2'
        ),
        "        need_secret_cleanup=1",
        "      fi",
        "      ;;",
        "    pending-install)",
        "      was_pending=1",
        "      need_uninstall=1",
        "      ;;",
        "  esac",
        "  if (( need_uninstall )); then",
        "    echo \"Uninstalling stuck Helm release '$release' in namespace '$ns' (status=$status).\" >&2",
        '    if ! helm uninstall "$release" --namespace "$ns"; then',
        "      need_secret_cleanup=1",
        "    fi",
        "  fi",
        "  if (( need_secret_cleanup )); then",
        "    echo \"Deleting stuck pending Helm secrets for '$release' in namespace '$ns'.\" >&2",
        (
            '    kubectl delete secret --namespace "$ns" '
            '-l "owner=helm,name=${release},status in (pending-install,pending-upgrade,pending-rollback)" '
            "--ignore-not-found || true"
        ),
        "  fi",
        "  if (( was_pending )); then",
        f'    hook_jobs_raw="$(kubectl get jobs --namespace "$ns" -o jsonpath=\'{jobs_jp}\' 2>/dev/null || true)"',
        '    if [[ -n "$hook_jobs_raw" ]]; then',
        "      while IFS= read -r hook_job; do",
        (
            '        if [[ -n "$hook_job" && ${#hook_job} -le 253 '
            '&& "$hook_job" =~ ^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$ ]]; then'
        ),
        '          kubectl delete "job/$hook_job" --namespace "$ns" --ignore-not-found || true',
        "        fi",
        f"      done < <(printf '%s\\n' \"$hook_jobs_raw\" | awk -F'\\t' -v rel=\"$release\" '{jobs_awk}' || true)",
        "    fi",
        "  fi",
        "  return 0",
        "}",
    ]


#: go-template row for one webhook that targets a Service. A webhook that only
#: configures ``clientConfig.url`` has no ``.clientConfig.service``; the guards
#: below drop it instead of printing ``<no value>`` or failing the whole listing.
ISTIO_WEBHOOK_ROW_TEMPLATE = (
    "{{if .clientConfig}}{{if .clientConfig.service}}"
    "{{$c}}|{{.name}}|{{.clientConfig.service.namespace}}|{{.clientConfig.service.name}}"
    '{{"\\n"}}{{end}}{{end}}'
)
ISTIO_WEBHOOK_TEMPLATE = (
    "{{range .items}}{{$c := .metadata.name}}{{range .webhooks}}" + ISTIO_WEBHOOK_ROW_TEMPLATE + "{{end}}{{end}}"
)


def render_istio_webhook_preflight_function() -> list[str]:
    """Return bash lines for the stale Istio webhook preflight.

    The preflight lists Validating/MutatingWebhookConfigurations, keeps the
    entries whose config or webhook name mentions Istio, and reports only the
    ones whose target namespace or Service is genuinely ``NotFound``. Any other
    lookup failure (for example 403) warns and continues, so an unreadable
    optional check never blocks the administrator apply. The template skips
    URL-only webhooks, which have no Service to verify.

    Both the cluster administrator script and the model-service ``gateway_repair``
    handoff render this same function.
    """
    body = r"""lens_istio_webhook_targets() {
  local kind="$1" entries="$2" cfg wh ns svc cfg_lower wh_lower reason
  local ns_err="" svc_err="" ns_rc=0 svc_rc=0
  while IFS='|' read -r cfg wh ns svc; do
    [[ -n "$cfg" && -n "$wh" ]] || continue
    case "$ns" in ""|'<no value>') continue ;; esac
    case "$svc" in ""|'<no value>') continue ;; esac
    ns_rc=0
    svc_rc=0
    cfg_lower="$(printf '%s' "$cfg" | tr '[:upper:]' '[:lower:]')"
    wh_lower="$(printf '%s' "$wh" | tr '[:upper:]' '[:lower:]')"
    case "$cfg_lower$wh_lower" in *istio*) ;; *) continue ;; esac
    if [[ "$ns" == "$LENS_INSTALL_NAMESPACE" && "$svc" == "$LENS_ISTIOD_SERVICE" ]]; then
      continue
    fi
    ns_err="$(kubectl get namespace "$ns" 2>&1 >/dev/null)" || ns_rc=$?
    if (( ns_rc != 0 )); then
      case "$ns_err" in
        *NotFound*|*"not found"*)
          reason="namespace $ns not found" ;;
        *)
          printf 'warning: could not read namespace %s (%s); skipping the stale webhook check for %s\n' \
            "$ns" "$ns_err" "$cfg" >&2
          continue ;;
      esac
    else
      svc_err="$(kubectl get service "$svc" -n "$ns" 2>&1 >/dev/null)" || svc_rc=$?
      if (( svc_rc != 0 )); then
        case "$svc_err" in
          *NotFound*|*"not found"*)
            reason="service $ns/$svc not found" ;;
          *)
            printf 'warning: could not read service %s/%s (%s); skipping the stale webhook check for %s\n' \
              "$ns" "$svc" "$svc_err" "$cfg" >&2
            continue ;;
        esac
      else
        continue
      fi
    fi
    printf '%s|%s|%s/%s|%s\n' "$kind" "$cfg" "$ns" "$svc" "$reason"
  done <<< "$entries"
}

lens_check_stale_istio_webhooks() {
  local allow="${LENS_ALLOW_STALE_ISTIO_WEBHOOKS:-0}"
  local template=__LENS_ISTIO_WEBHOOK_TEMPLATE__
  local validating="" mutating="" validating_rc=0 mutating_rc=0 stale="" seen="" kind cfg target reason
  if [[ "$allow" == "1" ]]; then return 0; fi
  validating="$(kubectl get validatingwebhookconfigurations -o go-template="$template" 2>/dev/null)" || validating_rc=$?
  mutating="$(kubectl get mutatingwebhookconfigurations -o go-template="$template" 2>/dev/null)" || mutating_rc=$?
  if (( validating_rc != 0 )); then
    printf 'warning: could not list ValidatingWebhookConfigurations; skipping the stale Istio webhook preflight\n' >&2
  else
    stale="$(lens_istio_webhook_targets validatingwebhookconfiguration "$validating")"
  fi
  if (( mutating_rc != 0 )); then
    printf 'warning: could not list MutatingWebhookConfigurations; skipping the stale Istio webhook preflight\n' >&2
  else
    stale="${stale}${stale:+$'\n'}$(lens_istio_webhook_targets mutatingwebhookconfiguration "$mutating")"
  fi
  [[ -n "$stale" ]] || return 0
  printf 'Stale Istio webhook configurations target missing objects and would reject the administrator apply:\n' >&2
  while IFS='|' read -r kind cfg target reason; do
    [[ -n "$kind" ]] || continue
    printf '  %s %s -> %s (%s)\n' "$kind" "$cfg" "$target" "$reason" >&2
  done <<< "$stale"
  printf 'Verify they are stale, then delete them:\n' >&2
  while IFS='|' read -r kind cfg target reason; do
    [[ -n "$kind" ]] || continue
    if [[ "$seen" == *"|$kind|$cfg|"* ]]; then continue; fi
    seen="${seen}|$kind|$cfg|"
    printf '  kubectl delete %s %s\n' "$kind" "$cfg" >&2
  done <<< "$stale"
  printf 'Re-run with LENS_ALLOW_STALE_ISTIO_WEBHOOKS=1 to skip this check after verifying.\n' >&2
  exit 1
}"""
    return body.replace("__LENS_ISTIO_WEBHOOK_TEMPLATE__", shlex.quote(ISTIO_WEBHOOK_TEMPLATE)).splitlines()


async def namespace_exists(namespace: str, *, cluster_id: str | None = None) -> bool:
    """Return whether a Kubernetes namespace exists."""
    result = await scoped_runner(cluster_id).run(["kubectl", "get", "namespace", namespace, "-o", "name"])
    return result.returncode == 0


async def create_namespace(namespace: str, *, cluster_id: str | None = None) -> CommandResult:
    """Create a Kubernetes namespace."""
    return await scoped_runner(cluster_id).run(["kubectl", "create", "namespace", namespace])


async def delete_namespace(
    namespace: str,
    *,
    cluster_id: str | None = None,
    timeout: float | None = 60,
    runner: CommandRunner | None = None,
) -> CommandResult:
    """Delete a Kubernetes namespace (and everything in it). Best-effort caller
    should not treat a missing namespace as fatal -- pass ``--ignore-not-found``
    so a namespace that was never created (or already gone) is a no-op.

    ``runner`` overrides the cluster-scoped runner, e.g. for a temporary admin
    kubeconfig used only by cleanup.
    """
    active = runner if runner is not None else scoped_runner(cluster_id)
    return await active.run(["kubectl", "delete", "namespace", namespace, "--ignore-not-found"], timeout=timeout)


async def delete_secret(
    name: str,
    *,
    namespace: str,
    cluster_id: str | None = None,
    timeout: float | None = 30,
    runner: CommandRunner | None = None,
) -> CommandResult:
    """Delete a single Kubernetes Secret, leaving its namespace in place.

    Used when the namespace may be shared with unrelated workloads, so deleting
    the whole namespace would be destructive. Passes ``--ignore-not-found`` so a
    Secret that was never created (or is already gone) is a no-op. ``runner``
    overrides the cluster-scoped runner for temporary-credential cleanup.
    """
    active = runner if runner is not None else scoped_runner(cluster_id)
    return await active.run(
        ["kubectl", "delete", "secret", name, "--namespace", namespace, "--ignore-not-found"], timeout=timeout
    )


async def label_namespace(
    namespace: str,
    labels: Mapping[str, str],
    *,
    cluster_id: str | None = None,
    overwrite: bool = True,
) -> CommandResult:
    """Apply (or overwrite) labels on a Kubernetes namespace."""
    argv = ["kubectl", "label", "namespace", namespace]
    argv += [f"{key}={value}" for key, value in labels.items()]
    if overwrite:
        argv.append("--overwrite")
    return await scoped_runner(cluster_id).run(argv)


def _service_endpoint(namespace: str, item: dict[str, Any]) -> dict[str, Any] | None:
    metadata = item.get("metadata") or {}
    spec = item.get("spec") or {}
    service = str(metadata.get("name") or "")
    if not service or not any(token in service.lower() for token in ("gateway", "istio", "inference")):
        return None
    ports = spec.get("ports") or []
    preferred = next(
        (
            port
            for port in ports
            if str(port.get("port")) == "80" or str(port.get("name") or "").lower() in {"http", "default", "web"}
        ),
        None,
    )
    if preferred is None:
        preferred = next(
            (port for port in ports if str(port.get("name") or "").lower() not in {"status", "status-port", "metrics"}),
            {},
        )
    port = int(preferred.get("port", 80))
    return {
        "namespace": namespace,
        "service": service,
        "type": spec.get("type", "ClusterIP"),
        "cluster_ip": spec.get("clusterIP"),
        "port": port,
        "internal_url": f"http://{service}.{namespace}.svc.cluster.local:{port}",
        "local_url": None,
        "model": None,
    }


@router.get("/endpoints")
async def discover_endpoints(
    namespace: str | None = Query(default=None, max_length=253),
    cluster_id: str | None = Query(default=None, max_length=64),
) -> dict:
    try:
        if namespace:
            namespaces = [_validate_resource_name(namespace, "namespace")]
        else:
            result = await run_kubectl(
                ["get", "namespaces", "-o", "json"],
                cluster_id=cluster_id,
            )
            if result.returncode != 0:
                return {"endpoints": [], "total": 0, "error": result.stderr.strip()}
            namespace_items = json.loads(result.stdout).get("items", [])
            all_namespaces = [str((item.get("metadata") or {}).get("name") or "") for item in namespace_items]
            relevant = [
                name
                for name in all_namespaces
                if name and any(token in name.lower() for token in ("llm", "inference", "model", "bench"))
            ]
            namespaces = (relevant or all_namespaces)[:50]

        endpoints: list[dict[str, Any]] = []
        for current_namespace in namespaces:
            result = await run_kubectl(
                ["get", "services", "-n", current_namespace, "-o", "json"],
                cluster_id=cluster_id,
            )
            if result.returncode != 0:
                continue
            for item in json.loads(result.stdout).get("items", []):
                endpoint = _service_endpoint(current_namespace, item)
                if endpoint is not None:
                    endpoints.append(endpoint)
        return {"endpoints": endpoints, "total": len(endpoints)}
    except FileNotFoundError as error:
        logger.warning("Unable to query Kubernetes endpoints: %s", error)
        return {"endpoints": [], "total": 0, "error": "Kubernetes command is unavailable"}
    except TimeoutError:
        return {"endpoints": [], "total": 0, "error": "Timed out while querying Kubernetes"}
    except (json.JSONDecodeError, OSError) as error:
        logger.warning("Unable to query Kubernetes endpoints: %s", error)
        raise HTTPException(status_code=502, detail="Unable to query Kubernetes") from error


async def _launch_port_forward(
    namespace: str,
    service: str,
    local_port: int,
    remote_port: int,
    *,
    address: str | None = None,
    env: Mapping[str, str] | None = None,
    cluster_id: str | None = None,
) -> asyncio.subprocess.Process:
    """Spawn a ``kubectl port-forward`` process without waiting for it."""
    command = ["kubectl", "port-forward"]
    if address:
        command += ["--address", address]
    command += ["-n", namespace, f"service/{service}", f"{local_port}:{remote_port}"]
    if env is None:
        env = kubeconfig_environment(cluster_id)
    return await spawn(
        command,
        # stdout is piped (not DEVNULL) so `_wait_port_forward` can watch for
        # kubectl's own "Forwarding from" readiness line below.
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )


async def _drain_stream(stream: asyncio.StreamReader | None) -> None:
    """Consume a subprocess stream so its pipe never fills and blocks it."""
    if stream is None:
        return
    try:
        while await stream.readline():
            pass
    except (asyncio.CancelledError, ValueError):
        pass


async def _probe_tcp(host: str, port: int, *, timeout: float) -> bool:
    """Return ``True`` if a bare TCP connection to ``host:port`` succeeds."""
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    except (TimeoutError, OSError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True


async def _read_until_forwarding(process: asyncio.subprocess.Process, deadline: float) -> tuple[bool, str]:
    """Read kubectl's stdout until it reports the tunnel is forwarding.

    Returns ``(True, "")`` once kubectl prints its "Forwarding from" line, or
    ``(False, reason)`` if the process exits, stdout closes, or ``deadline``
    (an ``asyncio`` loop-clock timestamp) passes first.
    """
    stdout = process.stdout
    if stdout is None:
        return False, "port-forward process has no stdout"
    loop = asyncio.get_running_loop()
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False, "timed out waiting for port-forward to report ready"
        try:
            line = await asyncio.wait_for(stdout.readline(), timeout=remaining)
        except TimeoutError:
            return False, "timed out waiting for port-forward to report ready"
        if not line:
            return False, "port-forward stdout closed before reporting ready"
        if _PORT_FORWARD_READY_MARKER in line.decode(errors="replace"):
            return True, ""


async def _wait_port_forward(
    process: asyncio.subprocess.Process,
    *,
    local_port: int,
    address: str | None = None,
    timeout: float = _PORT_FORWARD_READY_TIMEOUT,
) -> tuple[bool, str]:
    """Confirm a ``kubectl port-forward`` tunnel is actually usable.

    A tunnel is only declared ready once (1) kubectl has printed its own
    "Forwarding from" line, confirming it finished negotiating the stream
    with the API server/kubelet, *and* (2) a real TCP connection to the
    local port succeeds. Merely checking that the process hasn't exited yet
    (the previous behavior) can report "ready" before the local listener is
    actually accepting connections; the first request routed through it then
    fails with a "Connection refused" upstream error while a near-instant
    retry succeeds. Waiting for positive evidence here removes that race
    instead of pushing retries onto callers.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    reported, reason = await _read_until_forwarding(process, deadline)
    if not reported:
        if process.returncode is None:
            await _terminate_process(process)
        stderr = b""
        if process.stderr is not None:
            try:
                stderr = await asyncio.wait_for(process.stderr.read(), timeout=2)
            except TimeoutError:
                stderr = b""
        return False, stderr.decode(errors="replace").strip() or reason

    probe_host = "127.0.0.1" if address in (None, "0.0.0.0") else address  # noqa: S104 - comparison, not a bind
    while loop.time() < deadline:
        if await _probe_tcp(probe_host, local_port, timeout=max(0.5, deadline - loop.time())):
            return True, ""
        if process.returncode is not None:
            break
        await asyncio.sleep(0.1)

    if process.returncode is None:
        await _terminate_process(process)
    stderr = b""
    if process.stderr is not None:
        try:
            stderr = await asyncio.wait_for(process.stderr.read(), timeout=2)
        except TimeoutError:
            stderr = b""
    return False, stderr.decode(errors="replace").strip() or (
        "port-forward reported ready but never accepted a connection"
    )


async def _terminate_process(process: asyncio.subprocess.Process) -> None:
    """Terminate a running process, escalating to ``kill`` after a timeout."""
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    except TimeoutError:
        process.kill()
        await process.wait()


async def ensure_port_forward(
    namespace: str,
    service: str,
    remote_port: int,
    *,
    local_port: int = 0,
    address: str | None = None,
    env: Mapping[str, str] | None = None,
    cluster_id: str | None = None,
    session_id: str | None = None,
) -> PortForward:
    """Start (or reuse) a ``kubectl port-forward`` tunnel and return its handle.

    Tunnels are cached by ``(namespace, service, remote_port, address, cluster_id)`` so
    repeated requests for the same service reuse the same process. Pass
    ``address="0.0.0.0"`` to make the tunnel reachable from other machines (e.g.
    browser dashboards); the default (``None``) binds to localhost. When ``cluster_id``
    is provided its kubeconfig is used; otherwise the current cluster is used.
    """
    key = (namespace, service, remote_port, address, cluster_id)
    existing = _port_forwards.get(key)
    if existing is not None and existing.process.returncode is None:
        return existing

    if env is None:
        env = kubeconfig_environment(cluster_id)

    if which("kubectl") is None:
        raise PortForwardError("kubectl is not installed")

    last_error = "kubectl port-forward failed"
    for _ in range(3):
        selected_port = local_port or random.SystemRandom().choice(_PORT_RANGE)
        process = await _launch_port_forward(namespace, service, selected_port, remote_port, address=address, env=env)
        ready, stderr = await _wait_port_forward(process, local_port=selected_port, address=address)
        if ready:
            forward = PortForward(
                id=str(uuid4()),
                namespace=namespace,
                service=service,
                remote_port=remote_port,
                address=address,
                process=process,
                local_port=selected_port,
                session_id=session_id,
                cluster_id=cluster_id,
            )
            _port_forwards[key] = forward
            asyncio.create_task(_watch_port_forward(forward))
            if session_id:
                asyncio.create_task(_watch_port_forward_session(forward))
            return forward
        if stderr:
            last_error = stderr
    raise PortForwardError(last_error)


@router.post("/port-forward")
async def start_port_forward(
    namespace: str = Query(max_length=253),
    service: str = Query(max_length=253),
    local_port: int = Query(default=0, ge=0, le=65535),
    remote_port: int = Query(default=80, ge=1, le=65535),
    cluster_id: str | None = Query(default=None, max_length=64),
) -> dict:
    namespace = _validate_resource_name(namespace, "namespace")
    service = _validate_resource_name(service, "service")
    if which("kubectl") is None:
        raise HTTPException(status_code=503, detail="kubectl is not installed")
    try:
        forward = await ensure_port_forward(
            namespace, service, remote_port, local_port=local_port, cluster_id=cluster_id
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PortForwardError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {
        "success": True,
        "id": forward.id,
        "local_port": forward.local_port,
        "endpoint": f"http://127.0.0.1:{forward.local_port}",
    }


async def _watch_port_forward(forward: PortForward) -> None:
    """Keep a ``kubectl port-forward`` alive, restarting it on the same local port.

    ``kubectl port-forward`` occasionally drops its tunnel (for example with
    "lost connection to pod"), which leaves in-flight simulation requests
    failing with connection errors and every later request refused. This
    watcher transparently relaunches the tunnel on the *same* local port so the
    endpoint URL stays stable and subsequent requests recover automatically.
    """
    restarts = 0
    while _port_forwards.get(forward.key) is forward:
        process = forward.process
        drain_tasks = [
            asyncio.create_task(_drain_stream(process.stdout)),
            asyncio.create_task(_drain_stream(process.stderr)),
        ]
        await process.wait()
        for task in drain_tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if _port_forwards.get(forward.key) is not forward:
            return
        if restarts >= _PORT_FORWARD_MAX_RESTARTS:
            logger.warning(
                "port-forward %s:%d dropped %d times; giving up",
                forward.service,
                forward.local_port,
                restarts,
            )
            _port_forwards.pop(forward.key, None)
            return
        restarts += 1
        delay = min(2.0**restarts, 30.0)
        logger.warning(
            "port-forward %s:%d exited (restart %d/%d); relaunching in %.1fs",
            forward.service,
            forward.local_port,
            restarts,
            _PORT_FORWARD_MAX_RESTARTS,
            delay,
        )
        await asyncio.sleep(delay)
        if _port_forwards.get(forward.key) is not forward:
            return
        try:
            relaunched = await _launch_port_forward(
                forward.namespace,
                forward.service,
                forward.local_port,
                forward.remote_port,
                address=forward.address,
                env=kubeconfig_environment(forward.cluster_id),
            )
        except (FileNotFoundError, OSError):
            _port_forwards.pop(forward.key, None)
            return
        ready, _stderr = await _wait_port_forward(relaunched, local_port=forward.local_port, address=forward.address)
        if not ready:
            logger.warning(
                "port-forward %s:%d relaunch did not become ready; will retry",
                forward.service,
                forward.local_port,
            )
        forward.process = relaunched


async def _watch_port_forward_session(forward: PortForward) -> None:
    from llm_d_lens.cluster import require_active_session

    while _port_forwards.get(forward.key) is forward and forward.process.returncode is None:
        await asyncio.sleep(5)
        try:
            require_active_session(forward.session_id)
        except ValueError:
            await _stop_port_forward(forward)
            return


async def _stop_port_forward(forward: PortForward) -> None:
    _port_forwards.pop(forward.key, None)
    await _terminate_process(forward.process)


@router.delete("/port-forwards/{forward_id}", status_code=204)
async def stop_port_forward(forward_id: str) -> None:
    forward = next((item for item in _port_forwards.values() if item.id == forward_id), None)
    if forward is None:
        raise HTTPException(status_code=404, detail="port-forward not found")
    await _stop_port_forward(forward)


async def stop_port_forward_for(
    namespace: str,
    service: str,
    remote_port: int,
    *,
    address: str | None = None,
    cluster_id: str | None = None,
) -> None:
    """Stop the cached tunnel for one ``(namespace, service, port, address, cluster)``."""
    forward = _port_forwards.get((namespace, service, remote_port, address, cluster_id))
    if forward is not None:
        await _stop_port_forward(forward)


async def stop_port_forwards_for_cluster(cluster_id: str | None) -> None:
    """Stop every cached tunnel owned by a cluster (used when its record is removed)."""
    if cluster_id is None:
        return
    forwards = [forward for forward in _port_forwards.values() if forward.cluster_id == cluster_id]
    await asyncio.gather(*(_stop_port_forward(forward) for forward in forwards), return_exceptions=True)


@router.delete("/sessions/{session_id}/port-forwards", status_code=204)
async def stop_session_port_forwards(session_id: str) -> None:
    from llm_d_lens.cluster import require_active_session

    with contextlib.suppress(ValueError):
        require_active_session(session_id)
    forwards = [forward for forward in _port_forwards.values() if forward.session_id == session_id]
    await asyncio.gather(*(_stop_port_forward(forward) for forward in forwards))


@router.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    from llm_d_lens.cluster import require_active_session

    try:
        session = require_active_session(session_id)
        return {
            "id": session.id,
            "server_id": session.server_id,
            "created_at": session.created_at,
            "status": "connected",
        }
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


async def shutdown_port_forwards() -> None:
    await asyncio.gather(*(_stop_port_forward(forward) for forward in list(_port_forwards.values())))


router.add_event_handler("shutdown", shutdown_port_forwards)
