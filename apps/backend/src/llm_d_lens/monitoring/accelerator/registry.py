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
