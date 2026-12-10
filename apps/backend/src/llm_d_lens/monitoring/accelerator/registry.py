"""Accelerator provider registry.

Each supported accelerator is a small provider that mirrors the ``cluster_stack``
service contract. Adding a new hardware type means registering a new provider, not
copying routes.
"""

from __future__ import annotations

import hashlib
import importlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from llm_d_lens.monitoring.cluster_stack.models import ClusterStackStatusResponse

from .errors import AcceleratorError
from .models import (
    AcceleratorCapabilitiesResponse,
    AcceleratorCapability,
    AcceleratorInstallRequest,
    AcceleratorPreflightResponse,
    AcceleratorStatusResponse,
    GpuAccess,
)

if TYPE_CHECKING:
    from llm_d_lens.hardware.models import HardwareProfile


_K8S_DNS_SUBDOMAIN_RE = re.compile(
    r"^[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?)*\Z"
)
_K8S_LABEL_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?\Z")


def _validate_label_key(value: Any, *, field: str = "label key") -> str:
    """Validate a Kubernetes label key (optional <=253 DNS subdomain prefix + '/' + 1-63 name)."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if "/" in value:
        prefix, name = value.split("/", 1)
        if not prefix or len(prefix) > 253 or not _K8S_DNS_SUBDOMAIN_RE.fullmatch(prefix):
            raise ValueError(f"{field} {value!r} has an invalid Kubernetes DNS subdomain prefix")
    else:
        name = value
    if not name or len(name) > 63 or not _K8S_LABEL_NAME_RE.fullmatch(name):
        raise ValueError(f"{field} {value!r} is not a valid Kubernetes label key")
    return value


def _validate_label_value(value: Any, *, field: str = "label value", allow_empty: bool = False) -> str:
    """Validate a Kubernetes label value (<=63 chars, alphanumeric boundaries with [-_. ] inside)."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if value == "":
        if allow_empty:
            return ""
        raise ValueError(f"{field} must not be empty")
    if len(value) > 63 or not _K8S_LABEL_NAME_RE.fullmatch(value):
        raise ValueError(f"{field} {value!r} is not a valid Kubernetes label value")
    return value


def _helm_escape_key(key: str) -> str:
    """Escape Helm ``--set`` path separators in a validated Kubernetes label key."""
    return key.replace(".", r"\.")


def _resolve_monitoring_labels(
    monitoring_labels: Mapping[str, str] | None,
    monitoring_release: str,
) -> tuple[str, dict[str, str]]:
    """Validate and merge ``monitoring_labels`` with the fallback ``release`` label."""
    validated_release = _validate_label_value(monitoring_release, field="monitoring release", allow_empty=False)
    validated: dict[str, str] = {}
    if monitoring_labels is not None:
        if not isinstance(monitoring_labels, Mapping):
            raise ValueError("monitoring_labels must be a mapping")
        for raw_key, raw_value in monitoring_labels.items():
            key = _validate_label_key(raw_key, field="monitoring label key")
            value = _validate_label_value(raw_value, field=f"monitoring label value for {key!r}", allow_empty=True)
            validated[key] = value
    explicit_release = validated.get("release")
    mon_rel = explicit_release if explicit_release else validated_release
    merged = {"release": mon_rel}
    for key, value in validated.items():
        if key == "release" and not value:
            continue
        merged[key] = value
    return mon_rel, merged


def _dashboard_placement(cluster_id: str | None, monitoring_namespace: str):
    """Resolve Grafana dashboard placement for ``cluster_id``."""
    from llm_d_lens.monitoring.service_links import (  # noqa: PLC0415
        grafana_dashboard_placement,
        resolve_grafana_namespace,
    )

    lens_namespace: str | None = None
    if cluster_id:
        try:
            from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

            cluster = get_cluster(cluster_id)
            lens_namespace = getattr(cluster, "lens_namespace", None) if cluster is not None else None
        except Exception:  # noqa: BLE001 - detection/dashboard placement must not fail discovery/install
            lens_namespace = None
    return grafana_dashboard_placement(
        cluster_id,
        default_namespace=resolve_grafana_namespace(cluster_id, fallback=monitoring_namespace),
        lens_namespace=lens_namespace,
    )


@dataclass(frozen=True)
class AcceleratorCleanupSpec:
    """Cleanup target metadata derived from a registered accelerator provider."""

    provider_id: str
    display_name: str
    release_name: str
    namespace: str
    monitor_name: str | None = None


@dataclass(frozen=True)
class AcceleratorMonitorSpec:
    """Profile/provider-driven scrape configuration for an accelerator exporter."""

    provider_id: str
    monitor_name: str
    service_name_pattern: str
    metrics_port_names: tuple[str, ...] = ()
    metrics_port_numbers: tuple[int, ...] = ()
    #: Prometheus ``relabelings`` copied onto the monitor endpoint. Exporters that
    #: expose the node only through Kubernetes discovery metadata (Intel xpumd)
    #: need these so the synthesized node inventory can attribute devices.
    endpoint_relabelings: tuple[Mapping[str, Any], ...] = ()


def accelerator_monitor_prefix(provider_id: str) -> str:
    """The name prefix shared by the stable and legacy per-cluster monitors."""
    provider_slug = re.sub(r"[^a-z0-9-]+", "-", provider_id.lower()).strip("-") or "accelerator"
    return f"lens-{provider_slug}-exporter-monitor-"


def accelerator_monitor_name(
    provider_id: str,
    cluster_id: str | None = None,
    *,
    lens_namespace: str | None = None,
    shared_namespace: bool = False,
) -> str:
    """A namespace-stable ServiceMonitor name shared by clusters reusing a Lens namespace.

    When the monitor lives in the lens namespace the name is fixed; when it
    lives in a shared monitoring namespace the lens namespace hash keeps it
    stable across Lens clusters while avoiding collisions.
    """
    prefix = accelerator_monitor_prefix(provider_id)
    lens_ns = str(lens_namespace or "").strip()
    if lens_ns:
        if shared_namespace:
            suffix = hashlib.sha256(lens_ns.encode("utf-8")).hexdigest()[:8]
            return f"{prefix}{suffix}"
        return prefix[:-1]
    raw = str(cluster_id or "").lower()
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw).strip("-")
    suffix = cleaned[:8].strip("-")
    if not suffix:
        suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}{suffix}"


class AcceleratorProvider(Protocol):
    def capability(self) -> AcceleratorCapability: ...

    async def discover_status(
        self,
        namespace: str,
        cluster_id: str | None,
        *,
        access_mode: GpuAccess | None = None,
        monitoring_namespace: str | None = None,
        active_operation_id: str | None = None,
    ) -> AcceleratorStatusResponse: ...

    async def preflight(
        self,
        request: AcceleratorInstallRequest,
        cluster_id: str | None,
        *,
        monitoring_status: ClusterStackStatusResponse | None = None,
    ) -> AcceleratorPreflightResponse: ...

    async def prepare_nodes(
        self,
        cluster_id: str | None,
        *,
        access_mode: GpuAccess | None,
    ) -> None: ...

    def install_argv(
        self,
        request: AcceleratorInstallRequest,
        *,
        monitoring_namespace: str,
        monitoring_release: str,
        dashboard_namespace: str | None = None,
        dashboard_label: str | None = None,
        dashboard_label_value: str | None = None,
        monitoring_labels: Mapping[str, str] | None = None,
    ) -> list[str]: ...

    def render_install_script(
        self,
        *,
        namespace: str | None = None,
        access_mode: GpuAccess | None = None,
        monitoring_namespace: str | None = "llm-d-monitoring",
        monitoring_release: str = "llmd",
        existing_monitoring: bool = False,
        dashboard_placement: object | None = None,
        monitoring_labels: Mapping[str, str] | None = None,
        cluster_id: str | None = None,
    ) -> str: ...

    def cleanup_spec(self, *, namespace: str | None = None) -> AcceleratorCleanupSpec: ...

    def monitor_spec(
        self,
        cluster_id: str | None = None,
        *,
        lens_namespace: str | None = None,
        shared_namespace: bool = False,
    ) -> AcceleratorMonitorSpec: ...


_ACCELERATOR_REGISTRY: dict[str, AcceleratorProvider] = {}


def register(provider: AcceleratorProvider) -> None:
    _ACCELERATOR_REGISTRY[provider.capability().type] = provider


def provider_id_for_profile(profile: HardwareProfile | None) -> str | None:
    """Return the registered telemetry provider id declared by a hardware profile."""
    if profile is None or profile.telemetry is None:
        return None
    provider_id = profile.telemetry.provider_id
    return str(provider_id).strip() or None if provider_id else None


def get_registered_provider(provider_id: str) -> AcceleratorProvider | None:
    """Return a registered provider by id, loading built-in providers if needed."""
    if not provider_id:
        return None
    provider = _ACCELERATOR_REGISTRY.get(provider_id)
    if provider is None:
        importlib.import_module("llm_d_lens.monitoring.accelerator")
        provider = _ACCELERATOR_REGISTRY.get(provider_id)
    return provider


def get_provider(accelerator: str) -> AcceleratorProvider:
    provider = get_registered_provider(accelerator)
    if provider is None:
        raise AcceleratorError(
            "ACCELERATOR_NOT_SUPPORTED",
            f"Accelerator {accelerator!r} is not supported",
            status_code=404,
        )
    return provider


def capabilities() -> AcceleratorCapabilitiesResponse:
    return AcceleratorCapabilitiesResponse(
        accelerators=[provider.capability() for provider in _ACCELERATOR_REGISTRY.values()]
    )
