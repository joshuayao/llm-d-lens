"""Kubernetes discovery and health aggregation for the monitoring stack."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal

from llm_d_lens.hardware import registry as hardware_registry
from llm_d_lens.infrastructure.kubernetes import command_result_is_forbidden, crd_api_served
from llm_d_lens.infrastructure.process import CommandNotFoundError, CommandResult, CommandRunner
from llm_d_lens.monitoring.command_output import parse_command_json
from llm_d_lens.monitoring.prometheus import (
    check_prometheus_health,
    create_prometheus_client,
    query_vector,
    resolve_prometheus_endpoint,
)
from llm_d_lens.monitoring.service_links import (
    check_http_endpoint_reachable,
    probe_accelerator_metrics_via_prometheus,
    redact_monitoring_error,
)

from .errors import ClusterStackError
from .models import (
    ClusterStackComponent,
    ClusterStackStatusResponse,
    ClusterSummary,
    ComponentDiagnostic,
    HelmReleaseSummary,
)

_RELEASE_NOT_FOUND = ("release: not found", "release not found")
#: Health probes are cheap; a down target must not hold the status request.
_GRAFANA_HEALTH_TIMEOUT_SECONDS = 2.0
#: Bound the whole Service probe so a hung tunnel cannot hold /status.
_GRAFANA_PROBE_TIMEOUT_SECONDS = 7.0
#: Avoid spawning kubectl port-forward on every status poll after a failed probe.
_GRAFANA_REF_NEGATIVE_TTL_SECONDS = 10.0
_GRAFANA_REF_CACHE: dict[tuple[str, str, str, int, bool], tuple[float, ClusterStackComponent]] = {}


def _json(result: CommandResult, default: Any) -> Any:
    return parse_command_json(result, default, error_factory=ClusterStackError, code="CLUSTER_QUERY_FAILED")


def _resource_ready(item: dict[str, Any]) -> tuple[int | None, int | None, list[ComponentDiagnostic]]:
    kind = str(item.get("kind") or "")
    metadata = item.get("metadata") or {}
    status = item.get("status") or {}
    spec = item.get("spec") or {}
    name = str(metadata.get("name") or "")
    diagnostics: list[ComponentDiagnostic] = []
    if kind in {"Deployment", "StatefulSet", "DaemonSet"}:
        desired_key = "desiredNumberScheduled" if kind == "DaemonSet" else "replicas"
        ready_key = "numberReady" if kind == "DaemonSet" else "readyReplicas"
        desired = int(status.get(desired_key, spec.get("replicas", 1)) or 0)
        ready = int(status.get(ready_key, 0) or 0)
        if ready < desired:
            diagnostics.append(
                ComponentDiagnostic(
                    severity="warning",
                    code="WORKLOAD_NOT_READY",
                    message=f"{ready}/{desired} replicas are ready",
                    resource=f"{kind.lower()}/{name}",
                )
            )
        return ready, desired, diagnostics
    return None, None, diagnostics


def _is_terminal_pod(item: dict[str, Any]) -> bool:
    if item.get("kind") != "Pod":
        return False
    status = item.get("status") or {}
    phase = str(status.get("phase") or "")
    reason = str(status.get("reason") or "")
    return phase in {"Succeeded", "Failed"} or reason == "Evicted"


def _pod_ready(item: dict[str, Any]) -> tuple[int, int, list[ComponentDiagnostic]]:
    metadata = item.get("metadata") or {}
    status = item.get("status") or {}
    spec = item.get("spec") or {}
    name = str(metadata.get("name") or "")
    container_statuses = status.get("containerStatuses") or []
    total = len(container_statuses) or len(spec.get("containers") or [])
    ready = 0 if _is_terminal_pod(item) else sum(1 for container in container_statuses if container.get("ready"))
    diagnostics: list[ComponentDiagnostic] = []
    for container in container_statuses[:3]:
        if container.get("ready") and not _is_terminal_pod(item):
            continue
        waiting = (container.get("state") or {}).get("waiting")
        terminated = (container.get("state") or {}).get("terminated")
        state = waiting or terminated
        if state and state.get("reason"):
            diagnostics.append(
                ComponentDiagnostic(
                    severity="warning",
                    code="CONTAINER_NOT_READY",
                    message=str(state["reason"]),
                    resource=f"pod/{name}",
                )
            )
    if _is_terminal_pod(item):
        total = max(total, 1)
    return ready, total, diagnostics


def _component(
    name: str,
    resources: list[dict[str, Any]],
    *,
    source: str = "llmd",
) -> ClusterStackComponent:
    pods = [item for item in resources if item.get("kind") == "Pod"]
    active_pods = [item for item in pods if not _is_terminal_pod(item)]
    workloads = [item for item in resources if item.get("kind") in {"Deployment", "StatefulSet", "DaemonSet"}]
    if not pods and not workloads:
        return ClusterStackComponent(name=name, status="missing", source="none")
    if active_pods:
        readiness = [_pod_ready(item) for item in active_pods]
    elif workloads:
        readiness = [_resource_ready(item) for item in workloads]
    else:
        readiness = [_pod_ready(item) for item in pods]
    desired_values = [value for _, value, _ in readiness if value is not None]
    ready_values = [value for value, _, _ in readiness if value is not None]
    diagnostics = [diagnostic for _, _, entries in readiness for diagnostic in entries]
    desired = sum(desired_values) if desired_values else None
    ready = sum(ready_values) if ready_values else None
    status = "ready" if desired is not None and ready == desired and desired > 0 else "progressing"
    return ClusterStackComponent(
        name=name,
        status=status,
        ready=ready,
        desired=desired,
        source=source,
        diagnostics=diagnostics,
    )


_SUFFIXED_OPERATOR_RE = re.compile(r"^[a-z0-9-]+-[0-9a-f]{8}-operator(?:-[a-z0-9]+){0,2}$")
_SUFFIXED_KSM_RE = re.compile(r"^[a-z0-9-]+-[0-9a-f]{8}-ksm(?:-[a-z0-9]+){0,2}$")
_SUFFIXED_NE_RE = re.compile(r"^[a-z0-9-]+-[0-9a-f]{8}-ne(?:-[a-z0-9]+)?$")


def _matching(
    items: list[dict[str, Any]],
    include: tuple[str, ...],
    exclude: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    matched = []
    for item in items:
        name = str((item.get("metadata") or {}).get("name") or "").lower()
        if any(token in name for token in include) and not any(token in name for token in exclude):
            matched.append(item)
    return matched


def _by_label_name(items: list[dict[str, Any]], value: str) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if ((item.get("metadata") or {}).get("labels") or {}).get("app.kubernetes.io/name") == value
    ]


def _filter_items(
    items: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    return [item for item in items if isinstance(item, dict) and predicate(item)]


def _is_grafana_resource(item: dict[str, Any]) -> bool:
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    name = str(metadata.get("name") or "").lower()
    app_name = str(labels.get("app.kubernetes.io/name") or "").lower()
    return app_name == "grafana" or "grafana" in name


def _is_prometheus_operator_resource(item: dict[str, Any]) -> bool:
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    name = str(metadata.get("name") or "").lower()
    app_name = str(labels.get("app.kubernetes.io/name") or "").lower()
    app_label = str(labels.get("app") or "").lower()
    component_label = str(labels.get("app.kubernetes.io/component") or "").lower()
    if "admission" in name or "admission" in app_label or "admission" in component_label:
        return False
    if (
        "prometheus-operator" in app_name
        or "prometheus-stack-operator" in app_name
        or "prometheus-operator" in app_label
        or "prometheus-stack-operator" in app_label
        or component_label == "prometheus-operator"
    ):
        return True
    if "prometheus-stack-operator" in name or "prometheus-operator" in name:
        return True
    return bool(_SUFFIXED_OPERATOR_RE.fullmatch(name))


def _is_kube_state_metrics_resource(item: dict[str, Any]) -> bool:
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    name = str(metadata.get("name") or "").lower()
    app_name = str(labels.get("app.kubernetes.io/name") or "").lower()
    app_label = str(labels.get("app") or "").lower()
    if app_name == "kube-state-metrics" or app_label == "kube-state-metrics":
        return True
    if "kube-state-metrics" in name:
        return True
    return bool(_SUFFIXED_KSM_RE.fullmatch(name))


def _is_node_exporter_resource(item: dict[str, Any]) -> bool:
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    name = str(metadata.get("name") or "").lower()
    app_name = str(labels.get("app.kubernetes.io/name") or "").lower()
    app_label = str(labels.get("app") or "").lower()
    if app_name in {"prometheus-node-exporter", "node-exporter"} or app_label in {
        "prometheus-node-exporter",
        "node-exporter",
    }:
        return True
    if "node-exporter" in name or "nodeexporter" in name:
        return True
    return bool(_SUFFIXED_NE_RE.fullmatch(name))


def _is_prometheus_or_alertmanager_resource(item: dict[str, Any]) -> bool:
    # Prometheus and Alertmanager are CR-managed StatefulSets (or their Pods).
    # Deployments/DaemonSets in the same namespace are companion components
    # (prometheus-adapter, node-exporter, KSM, Grafana) and must not be
    # mistaken for the Prometheus server itself.
    if str(item.get("kind") or "") not in {"StatefulSet", "Pod"}:
        return False
    if (
        _is_prometheus_operator_resource(item)
        or _is_node_exporter_resource(item)
        or _is_kube_state_metrics_resource(item)
        or _is_grafana_resource(item)
    ):
        return False
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    name = str(metadata.get("name") or "").lower()
    if any(token in name for token in ("adapter", "admission", "node-exporter", "kube-state-metrics", "grafana")):
        return False
    app_name = str(labels.get("app.kubernetes.io/name") or "").lower()
    app_label = str(labels.get("app") or "").lower()
    if app_name in {"prometheus", "alertmanager"} or app_label in {"prometheus", "alertmanager"}:
        return True
    return name.startswith("prometheus-") or name.startswith("alertmanager-")


def _parse_release_revision(value: Any) -> int | None:
    try:
        revision = int(value)
    except (TypeError, ValueError):
        return None
    return revision if revision > 0 else None


def _exclude_local_and_scaled_zero(
    items: list[dict[str, Any]],
    namespace: str | None,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for item in items:
        meta = item.get("metadata") or {}
        if namespace is not None and meta.get("namespace") == namespace:
            continue
        kind = item.get("kind")
        status = item.get("status") or {}
        if kind in {"Deployment", "StatefulSet"}:
            if (item.get("spec") or {}).get("replicas") == 0:
                continue
            if int(status.get("readyReplicas", 0) or 0) <= 0:
                continue
        elif kind == "DaemonSet":
            if int(status.get("numberReady", 0) or 0) <= 0:
                continue
        elif kind == "Pod":
            if _is_terminal_pod(item):
                continue
            conditions = status.get("conditions") or []
            if any(
                isinstance(cond, dict) and cond.get("type") == "Ready" and cond.get("status") != "True"
                for cond in conditions
            ):
                continue
            ready, total, _ = _pod_ready(item)
            if total <= 0 or ready < total:
                continue
        filtered.append(item)
    return filtered


def _local_or_external_component(
    name: str,
    local: list[dict[str, Any]],
    cluster: list[dict[str, Any]],
) -> ClusterStackComponent:
    """Build a component that may be satisfied by a shared cluster-scoped resource.

    The installer deliberately reuses pre-existing Prometheus operators and
    node-exporters that live in other namespaces (disabling the chart's own copy
    to avoid conflicts). Those shared resources are reported as ``external``
    rather than ``missing``.
    """
    component = _component(name, local or cluster, source="llmd" if local else "cluster")
    if component.status == "ready" and not local:
        component.status = "external"
    return component


def _dashboard_component(
    dashboards: list[dict[str, Any]],
    expected_dashboards: list[str] | None,
) -> ClusterStackComponent:
    present_names = {str((item.get("metadata") or {}).get("name") or "") for item in dashboards}
    if expected_dashboards:
        expected = list(expected_dashboards)
        present = [name for name in expected if name in present_names]
        missing = [name for name in expected if name not in present_names]
        ready = len(present)
        desired = len(expected)
        if desired and ready == desired:
            status = "ready"
            diagnostics: list[ComponentDiagnostic] = []
        elif ready == 0:
            status = "missing"
            diagnostics = [
                ComponentDiagnostic(
                    severity="warning",
                    code="DASHBOARDS_MISSING",
                    message=f"No llm-d Grafana dashboards are loaded (expected {desired})",
                )
            ]
        else:
            status = "degraded"
            diagnostics = [
                ComponentDiagnostic(
                    severity="warning",
                    code="DASHBOARDS_PARTIAL",
                    message=f"{len(missing)} of {desired} llm-d dashboards are missing: {', '.join(sorted(missing))}",
                )
            ]
        return ClusterStackComponent(
            name="llm_d_dashboards",
            status=status,
            kind="configmap",
            ready=ready,
            desired=desired,
            source="llmd" if ready else "none",
            diagnostics=diagnostics,
        )
    llm_d_names = sorted(name for name in present_names if name.startswith("llm-d-"))
    return ClusterStackComponent(
        name="llm_d_dashboards",
        status="ready" if llm_d_names else "missing",
        kind="configmap",
        ready=len(llm_d_names),
        desired=None,
        source="llmd" if llm_d_names else "none",
        diagnostics=(
            []
            if llm_d_names
            else [
                ComponentDiagnostic(
                    severity="warning",
                    code="DASHBOARDS_MISSING",
                    message="No llm-d Grafana dashboard ConfigMaps were found",
                )
            ]
        ),
    )


async def _discover_dashboards(
    runner: CommandRunner,
    *,
    namespace: str,
    placement_namespace: str,
    label: str,
    label_value: str,
    cluster_id: str | None,
) -> list[dict[str, Any]]:
    """Find Grafana dashboard ConfigMaps in the placement or Lens namespace."""
    selector = f"{label}={label_value}"
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    async def _collect(args: list[str]) -> None:
        result = await runner.run(args)
        for item in (_json(result, {}) or {}).get("items", []):
            if not isinstance(item, Mapping):
                continue
            name = str((item.get("metadata") or {}).get("name") or "")
            if name and name not in seen:
                seen.add(name)
                items.append(dict(item))

    await _collect(["kubectl", "get", "configmaps", "-n", placement_namespace, "-l", selector, "-o", "json"])
    if placement_namespace != namespace:
        await _collect(["kubectl", "get", "configmaps", "-n", namespace, "-l", selector, "-o", "json"])
    if not items and cluster_id:
        await _collect(
            [
                "kubectl",
                "get",
                "configmaps",
                "--all-namespaces",
                "-l",
                f"{selector},llm-d-prism.io/cluster-id={cluster_id}",
                "-o",
                "json",
            ]
        )
    return items


async def discover_cluster_stack(
    namespace: str,
    runner: CommandRunner,
    *,
    active_operation_id: str | None = None,
    expected_dashboards: list[str] | None = None,
    reused: bool = False,
    cluster_id: str | None = None,
    dashboard_namespace: str | None = None,
    dashboard_label: str = "grafana_dashboard",
    dashboard_label_value: str = "1",
    grafana_namespace: str | None = None,
) -> ClusterStackStatusResponse:
    observed_at = datetime.now(UTC)
    try:
        context_result = await runner.run(["kubectl", "config", "current-context"])
        context = context_result.stdout.strip() if context_result.returncode == 0 else None
        reachable = await runner.run(["kubectl", "cluster-info"])
    except CommandNotFoundError as error:
        raise ClusterStackError("PREFLIGHT_FAILED", str(error), status_code=400) from error
    except TimeoutError as error:
        raise ClusterStackError(
            "COMMAND_TIMEOUT",
            "Timed out while querying Kubernetes",
            retryable=True,
            status_code=504,
        ) from error

    if reachable.returncode != 0:
        err_detail = redact_monitoring_error(reachable.stderr.strip())
        return ClusterStackStatusResponse(
            cluster=ClusterSummary(context=context, reachable=False, platform="unknown"),
            namespace=namespace,
            release=HelmReleaseSummary(),
            status="unreachable",
            message=err_detail or "Kubernetes cluster is unreachable",
            observed_at=observed_at,
            active_operation_id=active_operation_id,
        )

    openshift_result = await runner.run(["kubectl", "get", "clusterversion", "-o", "json"])
    platform = "openshift" if openshift_result.returncode == 0 else "kubernetes"
    if platform == "openshift":
        return ClusterStackStatusResponse(
            cluster=ClusterSummary(context=context, reachable=True, platform="openshift"),
            namespace=namespace,
            release=HelmReleaseSummary(),
            status="unsupported",
            message="OpenShift uses built-in user workload monitoring",
            observed_at=observed_at,
            active_operation_id=active_operation_id,
        )

    helm = await runner.run(["helm", "status", "llmd", "-n", namespace, "-o", "json"])
    helm_payload = _json(helm, {})
    helm_error = f"{helm.stdout}\n{helm.stderr}".lower()
    release_missing = helm.returncode != 0 and any(marker in helm_error for marker in _RELEASE_NOT_FOUND)
    release_name = "llmd"
    release_status = (helm_payload.get("info") or {}).get("status") if helm_payload else None
    release_chart = helm_payload.get("chart") if isinstance(helm_payload, Mapping) else None
    release_revision = (
        _parse_release_revision(helm_payload.get("version")) if isinstance(helm_payload, Mapping) else None
    )
    helm_list = await runner.run(["helm", "list", "-n", namespace, "-o", "json"])
    listed_releases = _json(helm_list, [])
    release_entry: Mapping[str, Any] | None = None
    if isinstance(listed_releases, list):
        release_entry = next(
            (item for item in listed_releases if isinstance(item, Mapping) and str(item.get("name") or "") == "llmd"),
            None,
        )
        if release_entry is None and helm.returncode != 0:
            # A reused kube-prometheus-stack release is not named llmd. Match
            # its chart type instead so an edit identity's status is not absent.
            release_entry = next(
                (
                    item
                    for item in listed_releases
                    if isinstance(item, Mapping) and str(item.get("chart") or "").startswith("kube-prometheus-stack")
                ),
                None,
            )
    if release_entry is not None:
        release_name = str(release_entry.get("name") or release_name)
        release_status = release_status or release_entry.get("status")
        release_chart = release_chart or release_entry.get("chart")
        release_revision = release_revision or _parse_release_revision(release_entry.get("revision"))
        release_missing = False
    release = HelmReleaseSummary(
        name=release_name,
        status=release_status,
        chart=release_chart,
        revision=release_revision,
    )

    # A reused stack (or a namespace that no longer carries the Lens llmd
    # release) must be discovered by type in the configured namespace. The
    # instance=llmd label only exists on Lens-owned chart resources.
    scoped_by_namespace = reused or release_name != "llmd"
    resource_command = [
        "kubectl",
        "get",
        "pods,deployments,statefulsets,daemonsets,services",
        "-n",
        namespace,
        "-o",
        "json",
    ]
    if not scoped_by_namespace:
        resource_command = [
            "kubectl",
            "get",
            "pods,deployments,statefulsets,daemonsets,services",
            "-n",
            namespace,
            "-l",
            "app.kubernetes.io/instance=llmd",
            "-o",
            "json",
        ]
    resources_result = await runner.run(resource_command)
    resources = (_json(resources_result, {}) or {}).get("items", [])
    if not resources and not scoped_by_namespace:
        resources_result = await runner.run(
            [
                "kubectl",
                "get",
                "pods,deployments,statefulsets,daemonsets,services",
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        resources = (_json(resources_result, {}) or {}).get("items", [])
    monitoring_result = await runner.run(
        [
            "kubectl",
            "get",
            "pods,statefulsets",
            "-n",
            namespace,
            "-l",
            "app.kubernetes.io/name in (prometheus,alertmanager)",
            "-o",
            "json",
        ]
    )
    monitoring_resources = (_json(monitoring_result, {}) or {}).get("items", [])
    if not monitoring_resources:
        monitoring_resources = _filter_items(resources, _is_prometheus_or_alertmanager_resource)
    local_operator_resources = _filter_items(resources, _is_prometheus_operator_resource)
    local_node_exporter = _filter_items(resources, _is_node_exporter_resource)
    local_kube_state = _filter_items(resources, _is_kube_state_metrics_resource)
    grafana_resources = _filter_items(resources, _is_grafana_resource)
    if not grafana_resources and grafana_namespace and grafana_namespace != namespace:
        grafana_result = await runner.run(
            [
                "kubectl",
                "get",
                "pods,deployments",
                "-n",
                grafana_namespace,
                "-l",
                "app.kubernetes.io/name=grafana",
                "-o",
                "json",
            ]
        )
        grafana_resources = _filter_items((_json(grafana_result, {}) or {}).get("items", []), _is_grafana_resource)

    all_pods_deployments: list[dict[str, Any]] | None = None
    exclude_namespace = None if reused else namespace
    operator_resources: list[dict[str, Any]] = []
    if not local_operator_resources:
        operator_result = await runner.run(
            [
                "kubectl",
                "get",
                "pods,deployments",
                "--all-namespaces",
                "-l",
                "app.kubernetes.io/name=prometheus-operator",
                "-o",
                "json",
            ]
        )
        operator_resources = _exclude_local_and_scaled_zero(
            _filter_items((_json(operator_result, {}) or {}).get("items", []), _is_prometheus_operator_resource),
            exclude_namespace,
        )
        if not operator_resources:
            operator_component = await runner.run(
                [
                    "kubectl",
                    "get",
                    "pods,deployments",
                    "--all-namespaces",
                    "-l",
                    "app.kubernetes.io/component=prometheus-operator",
                    "-o",
                    "json",
                ]
            )
            operator_resources = _exclude_local_and_scaled_zero(
                _filter_items(
                    (_json(operator_component, {}) or {}).get("items", []),
                    _is_prometheus_operator_resource,
                ),
                exclude_namespace,
            )
        if not operator_resources:
            operator_any = await runner.run(["kubectl", "get", "pods,deployments", "--all-namespaces", "-o", "json"])
            all_pods_deployments = (_json(operator_any, {}) or {}).get("items", [])
            operator_resources = _exclude_local_and_scaled_zero(
                _filter_items(all_pods_deployments, _is_prometheus_operator_resource),
                exclude_namespace,
            )

    node_exporter_resources: list[dict[str, Any]] = []
    if not local_node_exporter:
        node_exporter_result = await runner.run(
            [
                "kubectl",
                "get",
                "pods,daemonsets",
                "--all-namespaces",
                "-l",
                "app=node-exporter",
                "-o",
                "json",
            ]
        )
        node_exporter_resources = _exclude_local_and_scaled_zero(
            _filter_items((_json(node_exporter_result, {}) or {}).get("items", []), _is_node_exporter_resource),
            exclude_namespace,
        )
        if not node_exporter_resources:
            node_exporter_named = await runner.run(
                [
                    "kubectl",
                    "get",
                    "pods,daemonsets",
                    "--all-namespaces",
                    "-l",
                    "app.kubernetes.io/name=prometheus-node-exporter",
                    "-o",
                    "json",
                ]
            )
            node_exporter_resources = _exclude_local_and_scaled_zero(
                _filter_items(
                    (_json(node_exporter_named, {}) or {}).get("items", []),
                    _is_node_exporter_resource,
                ),
                exclude_namespace,
            )
        if not node_exporter_resources:
            node_exporter_any = await runner.run(
                ["kubectl", "get", "pods,daemonsets", "--all-namespaces", "-o", "json"]
            )
            node_exporter_resources = _exclude_local_and_scaled_zero(
                _filter_items((_json(node_exporter_any, {}) or {}).get("items", []), _is_node_exporter_resource),
                exclude_namespace,
            )

    kube_state_resources: list[dict[str, Any]] = []
    if not local_kube_state:
        ksm_result = await runner.run(
            [
                "kubectl",
                "get",
                "pods,deployments",
                "--all-namespaces",
                "-l",
                "app.kubernetes.io/name=kube-state-metrics",
                "-o",
                "json",
            ]
        )
        kube_state_resources = _exclude_local_and_scaled_zero(
            _filter_items((_json(ksm_result, {}) or {}).get("items", []), _is_kube_state_metrics_resource),
            exclude_namespace,
        )
        if not kube_state_resources:
            if all_pods_deployments is None:
                ksm_any = await runner.run(["kubectl", "get", "pods,deployments", "--all-namespaces", "-o", "json"])
                all_pods_deployments = (_json(ksm_any, {}) or {}).get("items", [])
            kube_state_resources = _exclude_local_and_scaled_zero(
                _filter_items(all_pods_deployments, _is_kube_state_metrics_resource),
                exclude_namespace,
            )

    dashboards = await _discover_dashboards(
        runner,
        namespace=namespace,
        placement_namespace=dashboard_namespace or namespace,
        label=dashboard_label,
        label_value=dashboard_label_value,
        cluster_id=cluster_id,
    )

    crd_names = (
        "servicemonitors.monitoring.coreos.com",
        "podmonitors.monitoring.coreos.com",
        "prometheusrules.monitoring.coreos.com",
    )
    crd_ready = 0
    crd_unknown = False
    for crd_name in crd_names:
        result = await runner.run(["kubectl", "get", "crd", crd_name, "-o", "name"])
        if result.returncode == 0:
            crd_ready += 1
            continue
        if command_result_is_forbidden(result):
            served = await crd_api_served(runner, crd_name)
            if served is True:
                crd_ready += 1
            elif served is None:
                crd_unknown = True
    crd_status: Literal["ready", "missing", "unknown"] = (
        "ready" if crd_ready == len(crd_names) else "unknown" if crd_unknown else "missing"
    )

    prometheus = _component(
        "prometheus",
        _by_label_name(monitoring_resources, "prometheus")
        or _matching(monitoring_resources, ("prometheus",), exclude=("alertmanager",)),
    )
    grafana = _component("grafana", grafana_resources)
    operator = _local_or_external_component("prometheus_operator", local_operator_resources, operator_resources)
    alertmanager = _component(
        "alertmanager",
        _by_label_name(monitoring_resources, "alertmanager") or _matching(monitoring_resources, ("alertmanager",)),
    )
    kube_state = _local_or_external_component("kube_state_metrics", local_kube_state, kube_state_resources)
    node_exporter = _local_or_external_component("node_exporter", local_node_exporter, node_exporter_resources)
    dashboard_component = _dashboard_component(dashboards, expected_dashboards)
    crds = ClusterStackComponent(
        name="monitoring_crds",
        status=crd_status,
        kind="crd",
        ready=crd_ready,
        desired=len(crd_names),
        source="cluster" if crd_ready else "none",
    )
    components = [prometheus, grafana, operator, alertmanager, kube_state, node_exporter, dashboard_component, crds]

    has_core_resources = prometheus.status != "missing" or grafana.status != "missing"
    dashboards_ready = not expected_dashboards or dashboard_component.status == "ready"
    # These must all report "ready" (or "external" for shared/reused
    # cluster-scoped resources) for the stack as a whole to be "ready" --
    # previously alertmanager/kube_state_metrics/node_exporter were left out
    # of this check entirely, so e.g. a missing/degraded node-exporter
    # silently kept the aggregate status "ready" even though the
    # ready/desired component count (surfaced in the UI as "7/8") showed
    # something was actually wrong.
    core_components = (prometheus, grafana, operator, alertmanager, kube_state, node_exporter)
    # A reused stack with no readable release status may still be healthy; a
    # known failed/pending release must keep the aggregate degraded.
    release_ready = release.status == "deployed" if release.status else reused
    if release_missing and not reused and not has_core_resources:
        status = "absent"
        message = "Monitoring stack is not installed"
    elif active_operation_id or any(component.status == "progressing" for component in core_components):
        status = "installing"
        message = "Monitoring stack is becoming ready"
    elif (
        release_ready
        and prometheus.status == "ready"
        and grafana.status == "ready"
        and operator.status in {"ready", "external"}
        # Reused stacks may omit Alertmanager without degrading the stack.
        and (alertmanager.status in {"ready", "external"} or (reused and alertmanager.status == "missing"))
        and kube_state.status in {"ready", "external"}
        and node_exporter.status in {"ready", "external"}
        and crds.status == "ready"
        and dashboards_ready
    ):
        status = "ready"
        message = "Monitoring stack is ready"
    else:
        status = "degraded"
        message = "Monitoring stack requires attention"

    return ClusterStackStatusResponse(
        cluster=ClusterSummary(context=context, reachable=True, platform="kubernetes"),
        namespace=namespace,
        release=release,
        status=status,
        message=message,
        components=components,
        active_operation_id=active_operation_id,
        observed_at=observed_at,
    )


def _parse_scalar_count(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    value_pair = rows[0].get("value")
    if not isinstance(value_pair, list | tuple) or len(value_pair) < 2:
        return 0
    try:
        return max(0, int(float(value_pair[1])))
    except (TypeError, ValueError):
        return 0


def _unknown_component(name: str, *, kind: Literal["workload", "configmap"] = "workload") -> ClusterStackComponent:
    return ClusterStackComponent(name=name, status="unknown", kind=kind, source="none")


def invalidate_grafana_probe_cache(cluster_id: str | None = None) -> None:
    """Drop cached Grafana Service probe outcomes for one cluster or all clusters."""
    if cluster_id is None:
        _GRAFANA_REF_CACHE.clear()
        return
    for key in [key for key in _GRAFANA_REF_CACHE if key[0] == cluster_id]:
        _GRAFANA_REF_CACHE.pop(key, None)


def _grafana_ref_cache_get(key: tuple[str, str, str, int, bool]) -> ClusterStackComponent | None:
    entry = _GRAFANA_REF_CACHE.get(key)
    if entry is None:
        return None
    component, expires_at = entry
    if expires_at <= time.monotonic():
        _GRAFANA_REF_CACHE.pop(key, None)
        return None
    return component.model_copy(deep=True)


def _grafana_ref_cache_negative(key: tuple[str, str, str, int, bool], component: ClusterStackComponent) -> None:
    if component.status == "ready":
        _GRAFANA_REF_CACHE.pop(key, None)
        return
    _GRAFANA_REF_CACHE[key] = (component.model_copy(deep=True), time.monotonic() + _GRAFANA_REF_NEGATIVE_TTL_SECONDS)


async def _probe_grafana_service_reference(
    cluster_id: str,
    *,
    allow_port_forward: bool,
) -> ClusterStackComponent | None:
    """Probe a recorded Grafana Service, distinguishing forbidden from failed."""
    from llm_d_lens.infrastructure.kubernetes import PortForwardError, ensure_port_forward  # noqa: PLC0415
    from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
        is_forbidden_error,
        monitoring_service_reference,
        redact_monitoring_error,
    )

    service_ref = monitoring_service_reference(cluster_id, "grafana")
    if service_ref is None:
        return None
    namespace = str(service_ref["namespace"])
    service = str(service_ref["service"])
    port = int(service_ref.get("port") or 80)
    target = f"{namespace}/{service}:{port}"
    cache_key = (cluster_id, namespace, service, port, allow_port_forward)
    cached = _grafana_ref_cache_get(cache_key)
    if cached is not None:
        return cached

    if not allow_port_forward:
        component = ClusterStackComponent(
            name="grafana",
            status="unknown",
            source="cluster",
            diagnostics=[
                ComponentDiagnostic(
                    severity="info",
                    code="GRAFANA_SERVICE_REFERENCE",
                    message=(
                        f"Grafana Service {target} is recorded, but no URL is configured and "
                        "port-forward probing is unavailable in this mode."
                    ),
                )
            ],
        )
        _grafana_ref_cache_negative(cache_key, component)
        return component

    async def probe() -> bool:
        forward = await ensure_port_forward(namespace, service, port, cluster_id=cluster_id)
        return await check_http_endpoint_reachable(
            f"http://127.0.0.1:{forward.local_port}",
            timeout=_GRAFANA_HEALTH_TIMEOUT_SECONDS,
        )

    try:
        reachable = await asyncio.wait_for(probe(), timeout=_GRAFANA_PROBE_TIMEOUT_SECONDS)
    except TimeoutError:
        component = ClusterStackComponent(
            name="grafana",
            status="degraded",
            ready=0,
            desired=1,
            source="cluster",
            diagnostics=[
                ComponentDiagnostic(
                    severity="warning",
                    code="GRAFANA_PROBE_TIMEOUT",
                    message=f"Grafana Service {target} did not answer before the readiness probe timed out.",
                )
            ],
        )
        _grafana_ref_cache_negative(cache_key, component)
        return component
    except (PortForwardError, FileNotFoundError, OSError) as error:
        message = redact_monitoring_error(str(error))
        if is_forbidden_error(message):
            component = ClusterStackComponent(
                name="grafana",
                status="unknown",
                source="cluster",
                diagnostics=[
                    ComponentDiagnostic(
                        severity="info",
                        code="GRAFANA_PORT_FORWARD_FORBIDDEN",
                        message=(
                            f"Grafana Service {target} is recorded, but the edit identity may not open a port-forward: "
                            f"{message}"
                        ),
                    )
                ],
            )
        else:
            component = ClusterStackComponent(
                name="grafana",
                status="degraded",
                ready=0,
                desired=1,
                source="cluster",
                diagnostics=[
                    ComponentDiagnostic(
                        severity="warning",
                        code="GRAFANA_PORT_FORWARD_UNAVAILABLE",
                        message=f"Grafana Service {target} could not be reached through a port-forward: {message}",
                    )
                ],
            )
        _grafana_ref_cache_negative(cache_key, component)
        return component
    if reachable:
        _GRAFANA_REF_CACHE.pop(cache_key, None)
        return ClusterStackComponent(
            name="grafana",
            status="ready",
            ready=1,
            desired=1,
            source="cluster",
            diagnostics=[
                ComponentDiagnostic(
                    severity="info",
                    code="GRAFANA_SERVICE_PORT_FORWARD",
                    message=f"Grafana Service {target} is reachable through a Lens port-forward.",
                )
            ],
        )
    component = ClusterStackComponent(
        name="grafana",
        status="degraded",
        ready=0,
        desired=1,
        source="cluster",
        diagnostics=[
            ComponentDiagnostic(
                severity="warning",
                code="GRAFANA_PORT_FORWARD_UNREACHABLE",
                message=f"Grafana Service {target} was found but did not answer through a Lens port-forward.",
            )
        ],
    )
    _grafana_ref_cache_negative(cache_key, component)
    return component


async def _probe_grafana_component(
    grafana_url: str | None,
    monitoring_mode: Literal["managed", "existing"] | None,
    *,
    cluster_id: str | None = None,
    allow_port_forward: bool = False,
) -> ClusterStackComponent:
    """Probe Grafana from a URL, then from its recorded Service.

    ``ready`` requires positive evidence (URL answer or a successful probe over
    a port-forward). A recorded Service that cannot be probed because the mode
    forbids port-forwarding, or because RBAC denies it, is ``unknown`` and does
    not degrade the aggregate. A probe that ran and failed (tunnel unavailable
    or Grafana did not answer) is ``degraded``.
    """
    cleaned = grafana_url.strip() if isinstance(grafana_url, str) else ""
    if cleaned:
        reachable = await check_http_endpoint_reachable(cleaned)
        if reachable:
            return ClusterStackComponent(name="grafana", status="ready", ready=1, desired=1, source="cluster")
    if cluster_id:
        component = await _probe_grafana_service_reference(cluster_id, allow_port_forward=allow_port_forward)
        if component is not None:
            return component
    if cleaned:
        return ClusterStackComponent(
            name="grafana",
            status="degraded",
            ready=0,
            desired=1,
            source="cluster",
            diagnostics=[
                ComponentDiagnostic(
                    severity="warning",
                    code="GRAFANA_UNREACHABLE",
                    message=f"Grafana endpoint {cleaned} is unreachable",
                )
            ],
        )
    if monitoring_mode == "existing":
        return ClusterStackComponent(
            name="grafana",
            status="missing",
            ready=0,
            desired=None,
            source="none",
            diagnostics=[
                ComponentDiagnostic(
                    severity="info",
                    code="GRAFANA_URL_OPTIONAL",
                    message="Grafana URL is not configured (optional in existing monitoring mode)",
                )
            ],
        )
    return ClusterStackComponent(
        name="grafana",
        status="missing",
        ready=0,
        desired=1,
        source="none",
        diagnostics=[
            ComponentDiagnostic(
                severity="warning",
                code="GRAFANA_URL_UNSET",
                message="Grafana URL is not configured",
            )
        ],
    )


def _settings_fields(
    settings: Mapping[str, Any] | None,
) -> tuple[Literal["managed", "existing"] | None, str | None, str | None, int | None, int | None]:
    raw_mode = (settings or {}).get("monitoring_mode")
    mon_mode: Literal["managed", "existing"] | None = raw_mode if raw_mode in ("managed", "existing") else None
    prom_url = (settings or {}).get("prometheus_url")
    graf_url = (settings or {}).get("grafana_url")
    prom_np = (settings or {}).get("prometheus_node_port")
    graf_np = (settings or {}).get("grafana_node_port")
    return (
        mon_mode,
        prom_url if isinstance(prom_url, str) and prom_url.strip() else None,
        graf_url if isinstance(graf_url, str) and graf_url.strip() else None,
        prom_np if isinstance(prom_np, int) and not isinstance(prom_np, bool) else None,
        graf_np if isinstance(graf_np, int) and not isinstance(graf_np, bool) else None,
    )


async def discover_cluster_stack_via_http(
    namespace: str,
    cluster_id: str,
    *,
    context: str | None = None,
    settings: Mapping[str, Any] | None = None,
    active_operation_id: str | None = None,
    access_mode: Literal["admin", "non_admin"] = "non_admin",
    can_manage: bool = False,
    allow_port_forward: bool = False,
) -> ClusterStackStatusResponse:
    """Discover monitoring stack health via Prometheus and Grafana HTTP endpoints."""
    observed_at = datetime.now(UTC)
    mon_mode, prom_url, graf_url, prom_np, graf_np = _settings_fields(settings)

    endpoint = await resolve_prometheus_endpoint(
        cluster_id,
        allow_port_forward=allow_port_forward,
        use_cache=False,
    )
    if endpoint is None:
        graf_comp = await _probe_grafana_component(
            graf_url,
            mon_mode,
            cluster_id=cluster_id,
            allow_port_forward=allow_port_forward,
        )
        prom_code = "PROMETHEUS_URL_INVALID" if prom_url else "PROMETHEUS_URL_UNSET"
        prom_msg = (
            "Configured Prometheus URL is invalid or blocked"
            if prom_url
            else "Prometheus HTTP endpoint is not configured"
        )
        prom_comp = ClusterStackComponent(
            name="prometheus",
            status="missing",
            ready=0,
            desired=1,
            source="none",
            diagnostics=[ComponentDiagnostic(severity="warning", code=prom_code, message=prom_msg)],
        )
        status = "degraded" if (prom_url or graf_comp.status == "ready") else "absent"
        absent_message = (
            "Existing monitoring endpoints are not configured"
            if access_mode == "admin"
            else "Monitoring stack is not configured for non-admin access"
        )
        message = "Prometheus endpoint is invalid or unreachable" if status == "degraded" else absent_message
        return ClusterStackStatusResponse(
            cluster=ClusterSummary(context=context, reachable=True, platform="kubernetes"),
            namespace=namespace,
            release=HelmReleaseSummary(),
            status=status,
            message=message,
            components=[
                prom_comp,
                graf_comp,
                _unknown_component("prometheus_operator"),
                _unknown_component("llm_d_dashboards", kind="configmap"),
            ],
            active_operation_id=active_operation_id,
            observed_at=observed_at,
            access_mode=access_mode,
            can_manage=can_manage,
            monitoring_mode=mon_mode,
            prometheus_url=prom_url,
            grafana_url=graf_url,
            prometheus_node_port=prom_np,
            grafana_node_port=graf_np,
        )

    # Never leak local port-forward loopback URLs into the user-configured URL field.
    snapshot_prom_url = prom_url if endpoint.source == "port_forward" else (prom_url or endpoint.base_url)
    target_label = snapshot_prom_url or (
        "in-cluster port-forward" if endpoint.source == "port_forward" else endpoint.base_url
    )
    try:
        client_cm = create_prometheus_client(endpoint, timeout=5.0)
    except ValueError:
        client_cm = None

    if client_cm is not None:
        async with client_cm as client:
            healthy = await check_prometheus_health(endpoint, client=client)
            if healthy:
                profiles = hardware_registry.all_profiles()
                (
                    graf_comp,
                    kube_state_rows,
                    node_uname_rows,
                    node_cpu_rows,
                    *accel_results,
                ) = await asyncio.gather(
                    _probe_grafana_component(
                        graf_url,
                        mon_mode,
                        cluster_id=cluster_id,
                        allow_port_forward=allow_port_forward,
                    ),
                    query_vector(client, "count(kube_node_info)"),
                    query_vector(client, "count(node_uname_info)"),
                    query_vector(client, "count(count by (instance) (node_cpu_seconds_total))"),
                    *(probe_accelerator_metrics_via_prometheus(client, profile) for profile in profiles),
                )

                prom_comp = ClusterStackComponent(
                    name="prometheus",
                    status="ready",
                    ready=1,
                    desired=1,
                    source="cluster",
                )
                kube_state_count = _parse_scalar_count(kube_state_rows)
                if kube_state_count > 0:
                    kube_state_comp = ClusterStackComponent(
                        name="kube_state_metrics",
                        status="ready",
                        ready=1,
                        desired=1,
                        source="cluster",
                    )
                else:
                    kube_state_comp = ClusterStackComponent(
                        name="kube_state_metrics",
                        status="missing",
                        ready=0,
                        desired=1,
                        source="none",
                        diagnostics=[
                            ComponentDiagnostic(
                                severity="warning",
                                code="KUBE_STATE_METRICS_MISSING",
                                message="kube-state-metrics series (kube_node_info) not found in Prometheus",
                            )
                        ],
                    )

                node_count = _parse_scalar_count(node_uname_rows) or _parse_scalar_count(node_cpu_rows)
                if node_count > 0:
                    node_exp_comp = ClusterStackComponent(
                        name="node_exporter",
                        status="ready",
                        ready=node_count,
                        desired=node_count,
                        source="cluster",
                    )
                else:
                    node_exp_comp = ClusterStackComponent(
                        name="node_exporter",
                        status="missing",
                        ready=0,
                        desired=1,
                        source="none",
                        diagnostics=[
                            ComponentDiagnostic(
                                severity="warning",
                                code="NODE_EXPORTER_MISSING",
                                message="node_exporter metrics not found in Prometheus",
                            )
                        ],
                    )

                detected_names = [
                    profile.display_name
                    for profile, probe_res in zip(profiles, accel_results, strict=True)
                    if probe_res.get("detected")
                ]
                if detected_names:
                    accel_comp = ClusterStackComponent(
                        name="accelerator_exporters",
                        status="ready",
                        ready=len(detected_names),
                        desired=len(detected_names),
                        source="cluster",
                        diagnostics=[
                            ComponentDiagnostic(
                                severity="info",
                                code="ACCELERATOR_METRICS_DETECTED",
                                message=f"Detected accelerator metrics for: {', '.join(detected_names)}",
                            )
                        ],
                    )
                else:
                    accel_comp = ClusterStackComponent(
                        name="accelerator_exporters",
                        status="missing",
                        ready=0,
                        desired=None,
                        source="none",
                        diagnostics=[
                            ComponentDiagnostic(
                                severity="info",
                                code="ACCELERATOR_METRICS_NOT_DETECTED",
                                message=(
                                    "No accelerator exporter metrics detected in Prometheus "
                                    "(optional for CPU-only clusters)"
                                ),
                            )
                        ],
                    )

                grafana_service_unknown = graf_comp.status == "unknown" and any(
                    diagnostic.code
                    in {
                        "GRAFANA_SERVICE_REFERENCE",
                        "GRAFANA_PORT_FORWARD_FORBIDDEN",
                    }
                    for diagnostic in graf_comp.diagnostics
                )
                grafana_ok = (
                    graf_comp.status == "ready"
                    or (mon_mode == "existing" and graf_url is None)
                    or grafana_service_unknown
                )
                all_core_ok = grafana_ok and kube_state_comp.status == "ready" and node_exp_comp.status == "ready"
                status = "ready" if all_core_ok else "degraded"
                message = (
                    "Monitoring stack is reachable via Prometheus HTTP"
                    if status == "ready"
                    else "Monitoring stack requires attention"
                )
                return ClusterStackStatusResponse(
                    cluster=ClusterSummary(context=context, reachable=True, platform="kubernetes"),
                    namespace=namespace,
                    release=HelmReleaseSummary(),
                    status=status,
                    message=message,
                    components=[
                        prom_comp,
                        graf_comp,
                        kube_state_comp,
                        node_exp_comp,
                        accel_comp,
                        _unknown_component("prometheus_operator"),
                        _unknown_component("llm_d_dashboards", kind="configmap"),
                    ],
                    active_operation_id=active_operation_id,
                    observed_at=observed_at,
                    access_mode=access_mode,
                    can_manage=can_manage,
                    monitoring_mode=mon_mode,
                    prometheus_url=snapshot_prom_url,
                    grafana_url=graf_url,
                    prometheus_node_port=prom_np,
                    grafana_node_port=graf_np,
                )

    graf_comp = await _probe_grafana_component(
        graf_url,
        mon_mode,
        cluster_id=cluster_id,
        allow_port_forward=allow_port_forward,
    )
    prom_comp = ClusterStackComponent(
        name="prometheus",
        status="degraded",
        ready=0,
        desired=1,
        source="cluster",
        diagnostics=[
            ComponentDiagnostic(
                severity="warning",
                code="PROMETHEUS_UNREACHABLE",
                message=f"Prometheus endpoint {target_label} is unreachable",
            )
        ],
    )
    return ClusterStackStatusResponse(
        cluster=ClusterSummary(context=context, reachable=True, platform="kubernetes"),
        namespace=namespace,
        release=HelmReleaseSummary(),
        status="degraded",
        message=f"Prometheus endpoint {target_label} is unreachable",
        components=[
            prom_comp,
            graf_comp,
            _unknown_component("prometheus_operator"),
            _unknown_component("llm_d_dashboards", kind="configmap"),
        ],
        active_operation_id=active_operation_id,
        observed_at=observed_at,
        access_mode=access_mode,
        can_manage=can_manage,
        monitoring_mode=mon_mode,
        prometheus_url=snapshot_prom_url,
        grafana_url=graf_url,
        prometheus_node_port=prom_np,
        grafana_node_port=graf_np,
    )


async def discover_cluster_stack_non_admin(
    namespace: str,
    cluster_id: str,
    *,
    context: str | None = None,
    settings: Mapping[str, Any] | None = None,
    active_operation_id: str | None = None,
) -> ClusterStackStatusResponse:
    """Discover monitoring stack health via Prometheus/Grafana HTTP without cluster-admin RBAC."""
    return await discover_cluster_stack_via_http(
        namespace,
        cluster_id,
        context=context,
        settings=settings,
        active_operation_id=active_operation_id,
        access_mode="non_admin",
        can_manage=False,
        # A reused stack is frequently ClusterIP-only. The edit identity is
        # granted pods/portforward in the monitoring namespace by the admin
        # script, so use the same tunneled resolver instead of reporting absent.
        allow_port_forward=True,
    )
