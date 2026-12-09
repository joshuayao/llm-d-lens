"""Tests for the NVIDIA GPU (DCGM exporter) accelerator observability provider."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.monitoring.accelerator import nvidia_gpu
from llm_d_lens.monitoring.accelerator.models import AcceleratorInstallRequest
from llm_d_lens.monitoring.cluster_stack.models import (
    ClusterStackStatusResponse,
    ClusterSummary,
    HelmReleaseSummary,
)
from llm_d_lens.monitoring.service_links import GrafanaDashboardPlacement


def _result(argv, stdout="", stderr="", returncode=0):
    return CommandResult(tuple(argv), returncode, stdout, stderr)


def _patch(monkeypatch, *, installed=False, gpu_nodes=True, plugin_ready=False, dra_ready=False):
    async def current_context(_cluster_id):
        return "ctx"

    async def cluster_info(_cluster_id):
        return _result(["kubectl", "cluster-info"], "running")

    async def helm_status(*_args, **_kwargs):
        if installed:
            return _result(["helm", "status"], json.dumps({"version": 2, "info": {"status": "deployed"}}))
        return _result(["helm", "status"], stderr="Error: release: not found", returncode=1)

    async def helm_list(*_args, **_kwargs):
        return [{"chart": "dcgm-exporter-4.8.4"}] if installed else []

    async def helm_get_values(*_args, **_kwargs):
        return {}

    async def list_resources(resource, **kwargs):
        if resource == "daemonsets" and kwargs.get("all_namespaces"):
            items = []
            if plugin_ready:
                items.append(
                    {
                        "kind": "DaemonSet",
                        "metadata": {"name": "nvidia-device-plugin-daemonset"},
                        "status": {"desiredNumberScheduled": 1, "numberReady": 1},
                    }
                )
            if dra_ready:
                items.append(
                    {
                        "kind": "DaemonSet",
                        "metadata": {"name": "nvidia-dra-driver-kubelet-plugin"},
                        "status": {"desiredNumberScheduled": 1, "numberReady": 1},
                    }
                )
            return items
        if resource == "nodes" and kwargs.get("selector"):
            return [{"metadata": {"name": "gpu-node-1"}}] if gpu_nodes else []
        if resource == "nodes":
            if not gpu_nodes:
                return []
            return [{"metadata": {"name": "gpu-node-1"}, "status": {"allocatable": {"nvidia.com/gpu": "8"}}}]
        if resource == "daemonsets,deployments":
            return (
                [
                    {
                        "kind": "DaemonSet",
                        "metadata": {"name": "dcgm-exporter"},
                        "status": {"desiredNumberScheduled": 1, "numberReady": 1},
                    }
                ]
                if installed
                else []
            )
        if resource == "servicemonitors":
            return [{"metadata": {"name": "dcgm-exporter"}}] if installed else []
        if resource == "configmaps":
            return [{"metadata": {"name": "dcgm-exporter-dashboard"}}] if installed else []
        return []

    monkeypatch.setattr(nvidia_gpu.k8s, "current_context", current_context)
    monkeypatch.setattr(nvidia_gpu.k8s, "cluster_info", cluster_info)
    monkeypatch.setattr(nvidia_gpu.k8s, "helm_status", helm_status)
    monkeypatch.setattr(nvidia_gpu.k8s, "helm_list", helm_list)
    monkeypatch.setattr(nvidia_gpu.k8s, "helm_get_values", helm_get_values)
    monkeypatch.setattr(nvidia_gpu.k8s, "list_resources", list_resources)


def test_capability_identifies_nvidia_gpu():
    capability = nvidia_gpu.NvidiaGpuProvider().capability()
    assert capability.type == "nvidia_gpu"
    assert capability.display_name == "NVIDIA GPU"
    assert capability.access_modes == ["plugin", "dra"]
    assert capability.release_name == "dcgm-exporter"


def test_dashboard_manifest_is_a_grafana_configmap():
    from llm_d_lens.monitoring.accelerator.dcgm_dashboard import DASHBOARD_NAME, dashboard_manifest

    manifest = dashboard_manifest("llm-d-monitoring")
    assert manifest["kind"] == "ConfigMap"
    assert manifest["metadata"]["name"] == DASHBOARD_NAME
    assert manifest["metadata"]["namespace"] == "llm-d-monitoring"
    assert manifest["metadata"]["labels"]["grafana_dashboard"] == "1"
    dashboard = json.loads(manifest["data"]["dashboard.json"])
    assert dashboard["title"] == "NVIDIA DCGM Exporter"
    assert {panel["title"] for panel in dashboard["panels"]} >= {"GPU utilization", "GPU memory used"}


def test_install_argv_pins_the_dcgm_exporter_chart():
    argv = nvidia_gpu.NvidiaGpuProvider().install_argv(
        AcceleratorInstallRequest(accelerator="nvidia_gpu", namespace="dcgm-exporter"),
        monitoring_namespace="llm-d-monitoring",
        monitoring_release="llmd",
    )
    assert argv[:4] == ["helm", "upgrade", "--install", "dcgm-exporter"]
    assert nvidia_gpu._CHART_REPO in argv
    assert "4.8.4" in argv
    assert "runtimeClassName=nvidia" in argv
    assert "intel-xpumd" not in argv


def test_install_argv_rejects_invalid_monitoring_label_key_or_value():
    provider = nvidia_gpu.NvidiaGpuProvider()
    request = AcceleratorInstallRequest(accelerator="nvidia_gpu", namespace="dcgm-exporter")
    with pytest.raises(ValueError, match="not a valid Kubernetes label key"):
        provider.install_argv(
            request,
            monitoring_namespace="llm-d-monitoring",
            monitoring_release="llmd",
            monitoring_labels={"bad key": "value"},
        )
    with pytest.raises(ValueError, match="not a valid Kubernetes label value"):
        provider.install_argv(
            request,
            monitoring_namespace="llm-d-monitoring",
            monitoring_release="llmd",
            monitoring_labels={"release": "not a value!"},
        )
    with pytest.raises(ValueError, match="dashboard label"):
        provider.install_argv(
            request,
            monitoring_namespace="llm-d-monitoring",
            monitoring_release="llmd",
            dashboard_label="not valid!",
        )


def test_install_argv_propagates_all_monitoring_labels_to_helm_values():
    provider = nvidia_gpu.NvidiaGpuProvider()
    argv = provider.install_argv(
        AcceleratorInstallRequest(accelerator="nvidia_gpu", namespace="dcgm-exporter"),
        monitoring_namespace="llm-d-monitoring",
        monitoring_release="llmd",
        monitoring_labels={"release": "monitoring", "team": "gpu", "example.com/name": "dcgm"},
    )
    joined = " ".join(argv)
    assert "serviceMonitor.additionalLabels.release=monitoring" in joined
    assert "serviceMonitor.additionalLabels.team=gpu" in joined
    assert r"serviceMonitor.additionalLabels.example\.com/name=dcgm" in joined


def test_render_install_script_propagates_all_monitoring_labels_to_values_and_servicemonitor():
    import yaml

    provider = nvidia_gpu.NvidiaGpuProvider()
    labels = {"release": "monitoring", "team": "gpu"}
    script = provider.render_install_script(
        namespace="dcgm-exporter",
        monitoring_namespace="obs-mon",
        monitoring_release="llmd",
        monitoring_labels=labels,
    )
    values_block = script.split("cat <<'LENS_DCGM_VALUES'")[1].split("LENS_DCGM_VALUES")[0]
    parsed = yaml.safe_load(values_block.split("\n", 1)[1])
    assert parsed["serviceMonitor"]["additionalLabels"] == labels

    sm_lines = provider._fallback_servicemonitor_lines(labels)
    assert '    release: "monitoring"' in sm_lines
    assert '    team: "gpu"' in sm_lines


@pytest.mark.asyncio
async def test_discover_status_uses_configured_dashboard_namespace_and_label(monkeypatch):
    _patch(monkeypatch, installed=True, plugin_ready=True)
    seen_configmaps: list[tuple[str | None, str | None]] = []
    original = nvidia_gpu.k8s.list_resources

    async def spy(resource, **kwargs):
        if resource == "configmaps":
            seen_configmaps.append((kwargs.get("namespace"), kwargs.get("selector")))
        return await original(resource, **kwargs)

    monkeypatch.setattr(nvidia_gpu.k8s, "list_resources", spy)
    monkeypatch.setattr(
        nvidia_gpu,
        "_dashboard_placement",
        lambda *_args: GrafanaDashboardPlacement(
            namespace="custom-dash",
            label="lens_dashboard",
            label_value="enabled",
        ),
    )
    status = await nvidia_gpu.NvidiaGpuProvider().discover_status("dcgm-exporter", None)
    assert status.status == "ready"
    assert seen_configmaps == [("custom-dash", "lens_dashboard=enabled")]


@pytest.mark.asyncio
async def test_discover_status_marks_external_dashboard_without_sidecar_and_stays_ready(monkeypatch):
    _patch(monkeypatch, installed=True, plugin_ready=True)
    queried_configmaps = False
    original = nvidia_gpu.k8s.list_resources

    async def spy(resource, **kwargs):
        nonlocal queried_configmaps
        if resource == "configmaps":
            queried_configmaps = True
        return await original(resource, **kwargs)

    monkeypatch.setattr(nvidia_gpu.k8s, "list_resources", spy)
    monkeypatch.setattr(
        nvidia_gpu,
        "_dashboard_placement",
        lambda *_args: GrafanaDashboardPlacement(
            namespace="custom-dash",
            label="grafana_dashboard",
            label_value="1",
            sidecar=False,
            reason="Existing Grafana has no dashboard sidecar",
        ),
    )
    status = await nvidia_gpu.NvidiaGpuProvider().discover_status("dcgm-exporter", None)
    by_name = {component.name: component for component in status.components}
    assert status.status == "ready"
    assert by_name["grafana_dashboard"].status == "external"
    assert (by_name["grafana_dashboard"].ready, by_name["grafana_dashboard"].desired) == (0, 0)
    assert queried_configmaps is False


@pytest.mark.asyncio
async def test_discover_status_reports_absent(monkeypatch):
    _patch(monkeypatch, installed=False)
    status = await nvidia_gpu.NvidiaGpuProvider().discover_status("dcgm-exporter", None)
    assert status.accelerator == "nvidia_gpu"
    assert status.status == "absent"
    assert status.cluster_reachable is True
    by_name = {c.name: c for c in status.components}
    assert by_name["prometheus_service_monitor"].status == "missing"
    assert (by_name["prometheus_service_monitor"].ready, by_name["prometheus_service_monitor"].desired) == (0, 1)
    assert by_name["grafana_dashboard"].status == "missing"
    assert (by_name["grafana_dashboard"].ready, by_name["grafana_dashboard"].desired) == (0, 1)


@pytest.mark.asyncio
async def test_discover_status_resolves_cluster_monitoring_namespace_when_omitted(monkeypatch):
    from llm_d_lens.cluster import registry as cluster_registry

    _patch(monkeypatch, installed=True, plugin_ready=True)
    seen_cm_namespaces: list[str | None] = []
    orig_list = nvidia_gpu.k8s.list_resources

    async def spy_list_resources(resource, **kwargs):
        if resource == "configmaps":
            seen_cm_namespaces.append(kwargs.get("namespace"))
        return await orig_list(resource, **kwargs)

    monkeypatch.setattr(nvidia_gpu.k8s, "list_resources", spy_list_resources)
    monkeypatch.setattr(
        cluster_registry,
        "get_cluster_monitoring_settings",
        lambda cid: {"monitoring_namespace": "llm-d-monitoring-123454"} if cid == "2790b2ae" else None,
    )
    status = await nvidia_gpu.NvidiaGpuProvider().discover_status("dcgm-exporter", "2790b2ae")
    assert status.status == "ready"
    assert seen_cm_namespaces == ["llm-d-monitoring-123454"]


@pytest.mark.asyncio
async def test_discover_status_reports_ready(monkeypatch):
    _patch(monkeypatch, installed=True, plugin_ready=True)
    status = await nvidia_gpu.NvidiaGpuProvider().discover_status("dcgm-exporter", None)
    assert status.status == "ready"
    assert {mode.mode: mode.available for mode in status.access_modes}["plugin"] is True


@pytest.mark.asyncio
async def test_preflight_blocks_without_nvidia_hardware(monkeypatch):
    _patch(monkeypatch, installed=False, gpu_nodes=False)
    monkeypatch.setattr(nvidia_gpu, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(nvidia_gpu, "hardware_present", _always(False))
    monitoring = ClusterStackStatusResponse(
        cluster=ClusterSummary(reachable=True, platform="kubernetes"),
        namespace="llm-d-monitoring",
        release=HelmReleaseSummary(name="llmd", status="deployed"),
        status="ready",
        message="ready",
        observed_at=datetime.now(UTC),
    )
    result = await nvidia_gpu.NvidiaGpuProvider().preflight(
        AcceleratorInstallRequest(accelerator="nvidia_gpu"), None, monitoring_status=monitoring
    )
    checks = {check.name: check for check in result.checks}
    assert checks["gpu_nodes"].blocking is True
    assert checks["gpu_nodes"].passed is False
    assert result.allowed is False


@pytest.mark.asyncio
async def test_preflight_allows_when_hardware_and_monitoring_ready(monkeypatch):
    _patch(monkeypatch, installed=False, gpu_nodes=True, plugin_ready=True)
    monkeypatch.setattr(nvidia_gpu, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(nvidia_gpu, "hardware_present", _always(True))
    monitoring = ClusterStackStatusResponse(
        cluster=ClusterSummary(reachable=True, platform="kubernetes"),
        namespace="llm-d-monitoring",
        release=HelmReleaseSummary(name="llmd", status="deployed"),
        status="ready",
        message="ready",
        observed_at=datetime.now(UTC),
    )
    result = await nvidia_gpu.NvidiaGpuProvider().preflight(
        AcceleratorInstallRequest(accelerator="nvidia_gpu", access_mode="plugin", namespace="dcgm-exporter"),
        None,
        monitoring_status=monitoring,
    )
    assert result.allowed is True
    assert result.command_preview[0] == "helm"


def _always(value):
    async def probe(_cluster_id):
        return value

    return probe


def test_render_install_script_recovers_pending_helm_and_uses_cleanup_on_fail(tmp_path):
    import os
    import subprocess

    script = nvidia_gpu.NvidiaGpuProvider().render_install_script(
        namespace="dcgm-exporter",
        monitoring_namespace="obs-mon",
        monitoring_release="llmd",
        existing_monitoring=False,
    )
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr
    assert "--cleanup-on-fail" in script

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    (bin_dir / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (bin_dir / "kubectl").chmod(0o755)
    (bin_dir / "helm").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
echo "helm $*" >> {str(helm_log)!r}
if [[ "$1" == "status" ]]; then
  printf 'STATUS: pending-upgrade\\n'
  exit 0
fi
if [[ "$1" == "history" ]]; then
  printf -- '- revision: 1\\n  status: deployed\\n- revision: 2\\n  status: pending-upgrade\\n'
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "helm").chmod(0o755)

    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}")
    proc = subprocess.run(["bash", "-s"], input=script, text=True, env=env, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    cmds = helm_log.read_text(encoding="utf-8").splitlines()
    assert any(
        line.startswith("helm rollback dcgm-exporter 1 --namespace dcgm-exporter --cleanup-on-fail") for line in cmds
    )
    rb_idx = next(i for i, line in enumerate(cmds) if line.startswith("helm rollback"))
    up_idx = next(i for i, line in enumerate(cmds) if line.startswith("helm upgrade --install dcgm-exporter"))
    assert rb_idx < up_idx
    assert "--cleanup-on-fail" in cmds[up_idx]


def test_nvidia_gpu_install_argv_and_script_include_daemonset_tolerations_and_schedulability_gate(tmp_path):
    import os
    import subprocess

    import yaml

    provider = nvidia_gpu.NvidiaGpuProvider()
    argv = provider.install_argv(
        AcceleratorInstallRequest(accelerator="nvidia_gpu", namespace="dcgm-exporter"),
        monitoring_namespace="llm-d-monitoring",
        monitoring_release="llmd",
    )
    assert "tolerations[0].operator=Exists" in argv
    assert "tolerations[0].effect=NoSchedule" in argv

    script = provider.render_install_script(namespace="dcgm-exporter")
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0
    assert "check_cluster_schedulability" in script

    values_block = script.split("cat <<'LENS_DCGM_VALUES'")[1].split("LENS_DCGM_VALUES")[0]
    parsed_vals = yaml.safe_load(values_block.split("\n", 1)[1])
    assert parsed_vals["tolerations"] == [{"operator": "Exists", "effect": "NoSchedule"}]

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    (bin_dir / "kubectl").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == "get" && "$2" == "daemonset" ]]; then exit 0; fi
if [[ "$1" == "get" && "$2" == "nodes" ]]; then
  printf 'gpu-1\\tfalse\\tTrue\\tTrue\\tFalse\\tFalse\\tFalse\\tnode.kubernetes.io/disk-pressure=:NoSchedule;\\n'
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "kubectl").chmod(0o755)
    (bin_dir / "helm").write_text(
        f'#!/usr/bin/env bash\necho "helm $*" >> {str(helm_log)!r}\nexit 0\n',
        encoding="utf-8",
    )
    (bin_dir / "helm").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}")
    proc = subprocess.run(["bash", "-s"], input=script, text=True, env=env, capture_output=True)
    assert proc.returncode == 1
    assert "0/1 schedulable healthy nodes" in proc.stderr
    assert not helm_log.exists()
