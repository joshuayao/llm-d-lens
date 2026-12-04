"""NVIDIA GPU hardware provider.

Declares the NVIDIA profile and implements the provider contract: a read-only
presence probe plus Helm-based device-plugin / DRA-driver status and install.
The host kernel driver is assumed to be pre-installed (decision D1); Lens only
installs the Kubernetes device plugin or DRA driver.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from llm_d_lens.infrastructure import kubernetes as k8s
from llm_d_lens.infrastructure.process import CommandTimeoutError

from ..models import HardwareProfile
from ..registry import get_profile
from ..service import (
    NfdAccessError,
    NfdPermissionError,
    NfdState,
    NfdUnauthorizedError,
    apply_nfd_feature_rules,
    detect_nfd_state,
)
from ..version import access_mode_version_message, server_kubernetes_version

if TYPE_CHECKING:
    from llm_d_lens.monitoring.gpu_driver.models import GpuDriverInstallResponse, GpuDriverStatusResponse

# NOTE: monitoring.gpu_driver is imported lazily inside the methods below. Its
# package import reads profile configuration at import time, which would create
# a cycle while this provider itself is being loaded by entry-point discovery.

_RELEASE_NAME = "nvidia-device-plugin"
_DRA_RELEASE_NAME = "nvidia-dra-driver-gpu"
_DEFAULT_NAMESPACE = "kube-system"
_DRA_NAMESPACE = "nvidia-dra-driver-gpu"
#: The chart's concrete DaemonSet names, used by operation readiness waits.
NVIDIA_PLUGIN_DAEMONSET = "nvidia-device-plugin"
NVIDIA_DRA_DAEMONSET = "nvidia-dra-driver-gpu-kubelet-plugin"
NVIDIA_PLUGIN_NAMESPACE = _DEFAULT_NAMESPACE
NVIDIA_DRA_NAMESPACE = _DRA_NAMESPACE
NVIDIA_PLUGIN_RELEASE = _RELEASE_NAME
NVIDIA_DRA_RELEASE = _DRA_RELEASE_NAME
_APPLY_TIMEOUT_SECONDS = 180.0
_HARDWARE_CHECK_TIMEOUT_SECONDS = 90.0
_HARDWARE_CHECK_POLL_INTERVAL_SECONDS = 5.0
_LABEL = {"dra": "DRA driver", "plugin": "device plugin"}


def lens_namespace(cluster_id: str | None) -> str:
    """The cluster's unified Lens namespace for a hardware install."""
    try:
        from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

        cluster = get_cluster(cluster_id) if cluster_id else None
    except Exception:  # noqa: BLE001 - DB-less tests fall back to the prefix
        cluster = None
    namespace = getattr(cluster, "lens_namespace", None) if cluster is not None else None
    if isinstance(namespace, str) and namespace.strip():
        return namespace.strip()
    from llm_d_lens.cluster.plan import default_lens_namespace  # noqa: PLC0415

    return default_lens_namespace(cluster_id)


def load_profiles() -> list[dict[str, Any]]:
    """Return the bundled NVIDIA profile payload(s)."""
    text = files("llm_d_lens.hardware").joinpath("profiles", "nvidia.json").read_text(encoding="utf-8")
    return [json.loads(text)]


def profile() -> HardwareProfile:
    return get_profile("nvidia")


def _matches(item: Mapping[str, Any], matchers: Sequence[Mapping[str, str]]) -> bool:
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "").lower()
    namespace = str(metadata.get("namespace") or "")
    labels = {str(key): str(value) for key, value in (metadata.get("labels") or {}).items()}

    def condition(key: str, value: str) -> bool:
        if key == "name_contains":
            return value.lower() in name
        if key == "name":
            return value.lower() == name
        if key == "namespace":
            return value == namespace
        if key == "label":
            label_key, _, label_value = value.partition("=")
            return labels.get(label_key) == label_value
        return False

    return any(all(condition(key, str(value)) for key, value in matcher.items()) for matcher in matchers)


def _daemonset_ready(item: Mapping[str, Any]) -> bool:
    status = item.get("status") or {}
    desired = int(status.get("desiredNumberScheduled", 0) or 0)
    ready = int(status.get("numberReady", 0) or 0)
    return desired > 0 and ready >= desired


async def hardware_present(cluster_id: str | None) -> bool:
    """Read-only presence probe: node label, DRA ResourceSlice or extended resource."""
    hardware = profile()
    if hardware.node_label_selector:
        selector = ",".join(f"{key}={value}" for key, value in hardware.node_label_selector.items())
        if await k8s.list_resources("nodes", selector=selector, cluster_id=cluster_id):
            return True
    try:
        slices = await k8s.list_resources("resourceslices", cluster_id=cluster_id)
    except Exception:  # pragma: no cover - optional DRA CRD
        slices = []
    device_classes = set(hardware.device_classes)
    if any(str((item.get("spec") or {}).get("driver") or "") in device_classes for item in slices):
        return True
    prefixes = tuple(hardware.resource_prefixes)
    suffixes = tuple(hardware.monitor_resource_suffixes)
    for node in await k8s.list_resources("nodes", cluster_id=cluster_id):
        allocatable = (node.get("status") or {}).get("allocatable") or {}
        for key in allocatable:
            if any(str(key).startswith(prefix) for prefix in prefixes) and not any(
                str(key).endswith(f"/{suffix}") for suffix in suffixes
            ):
                return True
    return False


class NvidiaProvider:
    """NVIDIA GPU provider: profile link, presence probe and Helm driver install."""

    def profile(self) -> HardwareProfile:
        return profile()

    async def ensure_presence(self, *, cluster_id: str | None) -> None:
        from llm_d_lens.monitoring.gpu_driver.errors import GpuDriverError

        deadline = time.monotonic() + _HARDWARE_CHECK_TIMEOUT_SECONDS
        while True:
            if await hardware_present(cluster_id):
                return
            if time.monotonic() >= deadline:
                raise GpuDriverError(
                    "No NVIDIA GPU hardware detected (no node label, DRA ResourceSlice or nvidia.com/gpu "
                    f"extended resource) within {_HARDWARE_CHECK_TIMEOUT_SECONDS:.0f}s; install the host "
                    "driver first.",
                    status_code=422,
                )
            await asyncio.sleep(_HARDWARE_CHECK_POLL_INTERVAL_SECONDS)

    async def driver_status(self, access_mode: str, *, cluster_id: str | None) -> GpuDriverStatusResponse:
        from llm_d_lens.monitoring.gpu_driver.errors import GpuDriverError
        from llm_d_lens.monitoring.gpu_driver.models import GpuDriverStatusResponse

        driver = profile().driver
        mode = driver.mode(access_mode)
        matchers = mode.daemonset_matchers if mode is not None else ()
        label = _LABEL.get(access_mode, "driver")
        try:
            await k8s.cluster_info(cluster_id)
        except FileNotFoundError as error:
            raise GpuDriverError(str(error), status_code=400) from error
        version = await server_kubernetes_version(cluster_id)
        unsupported = access_mode_version_message(profile(), access_mode, version.version)
        if unsupported:
            return GpuDriverStatusResponse(
                access_mode=access_mode, installed=False, ready=False, cluster_reachable=True, message=unsupported
            )
        daemonsets = await k8s.list_resources("daemonsets", all_namespaces=True, cluster_id=cluster_id)
        matched = [item for item in daemonsets if _matches(item, matchers)]
        if not matched:
            return GpuDriverStatusResponse(
                access_mode=access_mode,
                installed=False,
                ready=False,
                cluster_reachable=True,
                message=f"NVIDIA GPU {label} was not detected on this cluster.",
            )
        ready = any(_daemonset_ready(item) for item in matched)
        return GpuDriverStatusResponse(
            access_mode=access_mode,
            installed=True,
            ready=ready,
            cluster_reachable=True,
            message=(
                f"NVIDIA GPU {label} is installed and ready."
                if ready
                else (
                    f"NVIDIA GPU {label} is installed but its pods are not all ready yet. Ensure the host "
                    "NVIDIA driver and the NVIDIA container toolkit (nvidia-container-toolkit) are installed "
                    "on the GPU nodes."
                )
            ),
        )

    async def install_driver(self, access_mode: str, *, cluster_id: str | None) -> GpuDriverInstallResponse:
        from llm_d_lens.monitoring.gpu_driver.errors import GpuDriverError
        from llm_d_lens.monitoring.gpu_driver.models import GpuDriverInstallResponse

        driver = profile().driver
        if driver.installer != "helm":
            raise GpuDriverError(f"unsupported installer {driver.installer!r} for NVIDIA")
        version = await server_kubernetes_version(cluster_id)
        unsupported = access_mode_version_message(profile(), access_mode, version.version)
        if unsupported:
            raise GpuDriverError(unsupported, status_code=422)
        mode = driver.mode(access_mode)
        if mode is None:
            raise GpuDriverError(f"NVIDIA {access_mode} access mode is not configured")
        release = _DRA_RELEASE_NAME if access_mode == "dra" else _RELEASE_NAME
        namespace = lens_namespace(cluster_id)
        ref = mode.manifest_ref
        version = mode.chart_version
        repo = mode.repo
        if not ref:
            raise GpuDriverError(f"NVIDIA {access_mode} install reference is not configured")
        # Do NOT block on a Kubernetes presence probe here: the device plugin is
        # what publishes the `nvidia.com/gpu` extended resource (and NFD/GFD the
        # node labels), so before installing it that signal is legitimately
        # absent and waiting for it would time out. Readiness polling after the
        # install (gpu-driver status) reports a cluster without real hardware.
        argv = ["helm", "upgrade", "--install", release, ref, "--namespace", namespace, "--create-namespace"]
        if repo:
            argv += ["--repo", repo]
        if version:
            argv += ["--version", version]
        # Vendor-specific install options (each provider interprets its own keys).
        # nfd_enabled installs Node Feature Discovery alongside the plugin; the
        # plugin then schedules onto the NFD-labeled GPU nodes (the chart default
        # affinity). gfd_enabled adds GPU Feature Discovery, which writes the
        # nvidia.com/gpu.* node labels (product/family/count). device_plugin_all_nodes
        # instead clears that affinity and runs the plugin everywhere.
        # runtime_class_name pins the pod to the cluster's NVIDIA RuntimeClass,
        # without which the plugin container cannot see NVML and fails with
        # "invalid device discovery strategy".
        options = dict(mode.options or {})
        feature_rules = tuple(rule.to_manifest() for rule in driver.nfd_feature_rules)
        runner = k8s.scoped_runner(cluster_id)
        try:
            await k8s.ensure_cluster_schedulable(runner=runner, cluster_id=cluster_id)
        except k8s.ClusterUnschedulableError as error:
            raise GpuDriverError(str(error), status_code=422) from error
        nfd_state: NfdState | None = None
        if options.get("nfd_enabled") or feature_rules:
            try:
                nfd_state = await detect_nfd_state(
                    runner,
                    release_name=release,
                    release_namespace=namespace,
                )
                if nfd_state.external_nfd and feature_rules:
                    await apply_nfd_feature_rules(runner, feature_rules)
            except NfdUnauthorizedError as error:
                raise GpuDriverError(str(error), status_code=401) from error
            except NfdPermissionError as error:
                raise GpuDriverError(str(error), status_code=403) from error
            except NfdAccessError as error:
                raise GpuDriverError(str(error), status_code=502) from error
        if access_mode == "dra":
            argv += [
                "--set",
                "kubeletPlugin.tolerations[0].operator=Exists",
                "--set",
                "kubeletPlugin.tolerations[0].effect=NoSchedule",
                "--set",
                "controller.tolerations[0].key=node-role.kubernetes.io/control-plane",
                "--set",
                "controller.tolerations[0].operator=Exists",
                "--set",
                "controller.tolerations[1].key=node-role.kubernetes.io/master",
                "--set",
                "controller.tolerations[1].operator=Exists",
            ]
        else:
            argv += [
                "--set",
                "tolerations[0].operator=Exists",
                "--set",
                "tolerations[0].effect=NoSchedule",
            ]
            if options.get("nfd_enabled"):
                argv += [
                    "--set",
                    "nfd.worker.tolerations[0].operator=Exists",
                    "--set",
                    "nfd.worker.tolerations[0].effect=NoSchedule",
                ]
        if options.get("nfd_enabled"):
            nfd_enabled_value = "false" if (nfd_state is not None and nfd_state.external_nfd) else "true"
            argv += ["--set", f"nfd.enabled={nfd_enabled_value}"]
        if options.get("gfd_enabled"):
            argv += ["--set", "gfd.enabled=true"]
        if options.get("device_plugin_all_nodes"):
            argv += ["--set", "failOnInitError=false", "--set", "affinity=null"]
        runtime_class = options.get("runtime_class_name")
        if runtime_class:
            argv += ["--set", f"runtimeClassName={runtime_class}"]
        await k8s.recover_pending_helm_release(runner, release, namespace)
        try:
            result = await runner.run(argv, timeout=_APPLY_TIMEOUT_SECONDS)
        except (CommandTimeoutError, TimeoutError) as error:
            raise GpuDriverError(
                f"NVIDIA {access_mode} install timed out after {_APPLY_TIMEOUT_SECONDS:.0f}s "
                f"(check the host's network access to {repo or ref}): {error}",
                status_code=504,
            ) from error
        except FileNotFoundError as error:
            raise GpuDriverError(str(error), status_code=400) from error
        if result.returncode != 0:
            raise GpuDriverError(
                f"helm upgrade --install {release} failed: "
                f"{result.stderr.strip() or result.stdout.strip() or 'unknown error'}"
            )
        label = _LABEL.get(access_mode, "driver")
        return GpuDriverInstallResponse(
            access_mode=access_mode,
            applied=True,
            message=(
                f"Applied the NVIDIA GPU {label} Helm release. It may take a few minutes for pods to become ready."
            ),
        )
