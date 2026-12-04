"""NVIDIA provider: profile, presence probe and Helm driver wiring."""

from __future__ import annotations

import json

import pytest

from llm_d_lens.hardware import discovery
from llm_d_lens.hardware.providers import nvidia
from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.monitoring.gpu_driver.errors import GpuDriverError


def _patch_scoped_runner(monkeypatch, *, version="1.32", record=None, deny_other=False):
    major, minor = (version.split(".") + ["0", "0"])[:2]

    class Runner:
        async def run(self, argv, timeout=10):
            del timeout
            if list(argv[:2]) == ["kubectl", "version"]:
                return CommandResult(
                    tuple(argv), 0, json.dumps({"serverVersion": {"major": major, "minor": minor}}), ""
                )
            if list(argv[:3]) in (["kubectl", "get", "deployments"], ["kubectl", "get", "daemonsets"]):
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if record is not None:
                record["argv"] = list(argv)
            if deny_other:
                raise AssertionError("helm must not run when the access mode is unsupported")
            return CommandResult(tuple(argv), 0, "ok", "")

    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: Runner())


def test_bundled_nvidia_profile_validates():
    payloads = nvidia.load_profiles()
    assert len(payloads) == 1
    assert payloads[0]["id"] == "nvidia"
    assert payloads[0]["request_model"] == "extended-resource"
    discovery.validate_profile_payload(payloads[0])


def test_daemonset_matchers_match_name_label_and_namespace():
    assert nvidia._matches(
        {"metadata": {"name": "nvidia-device-plugin-daemonset"}},
        [{"name_contains": "nvidia-device-plugin"}],
    )
    assert nvidia._matches(
        {"metadata": {"name": "x", "labels": {"app.kubernetes.io/name": "nvidia-device-plugin"}}},
        [{"label": "app.kubernetes.io/name=nvidia-device-plugin"}],
    )
    assert nvidia._matches(
        {"metadata": {"name": "x", "namespace": "nvidia-dra-driver-gpu"}},
        [{"namespace": "nvidia-dra-driver-gpu"}],
    )
    assert not nvidia._matches({"metadata": {"name": "other"}}, [{"name_contains": "nvidia-device-plugin"}])


@pytest.mark.asyncio
async def test_driver_status_reports_ready(monkeypatch):
    async def fake_cluster_info(_cluster_id):
        return True

    async def fake_list_resources(resource, **_kwargs):
        if resource == "daemonsets":
            return [
                {
                    "metadata": {"name": "nvidia-device-plugin-daemonset"},
                    "status": {"desiredNumberScheduled": 1, "numberReady": 1},
                }
            ]
        return []

    monkeypatch.setattr(nvidia.k8s, "cluster_info", fake_cluster_info)
    monkeypatch.setattr(nvidia.k8s, "list_resources", fake_list_resources)
    _patch_scoped_runner(monkeypatch)
    status = await nvidia.NvidiaProvider().driver_status("plugin", cluster_id=None)
    assert status.installed is True
    assert status.ready is True


@pytest.mark.asyncio
async def test_install_driver_runs_the_pinned_helm_chart(monkeypatch):
    calls: dict[str, list[str]] = {}
    _patch_scoped_runner(monkeypatch, record=calls)
    response = await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert response.applied is True
    argv = calls["argv"]
    assert argv[:3] == ["helm", "upgrade", "--install"]
    assert "nvidia-device-plugin" in argv
    assert "https://nvidia.github.io/k8s-device-plugin" in argv
    assert "0.17.4" in argv
    # The NVIDIA profile enables NFD, so the chart installs it and the plugin
    # schedules onto the NFD-labeled GPU nodes (no all-nodes override).
    assert "nfd.enabled=true" in argv
    assert "gfd.enabled=true" in argv
    assert "runtimeClassName=nvidia" in argv
    assert "failOnInitError=false" not in argv
    assert "affinity=null" not in argv


@pytest.mark.asyncio
async def test_install_driver_rejects_dra_on_old_kubernetes(monkeypatch):
    _patch_scoped_runner(monkeypatch, version="1.25", deny_other=True)
    with pytest.raises(GpuDriverError) as excinfo:
        await nvidia.NvidiaProvider().install_driver("dra", cluster_id=None)
    message = str(excinfo.value)
    assert "1.32.0" in message
    assert "v1.25" in message


@pytest.mark.asyncio
async def test_driver_status_flags_unsupported_dra_on_old_kubernetes(monkeypatch):
    async def fake_cluster_info(_cluster_id):
        return True

    async def fake_list_resources(_resource, **_kwargs):
        return []

    monkeypatch.setattr(nvidia.k8s, "cluster_info", fake_cluster_info)
    monkeypatch.setattr(nvidia.k8s, "list_resources", fake_list_resources)
    _patch_scoped_runner(monkeypatch, version="1.25")
    status = await nvidia.NvidiaProvider().driver_status("dra", cluster_id=None)
    assert status.installed is False
    assert "1.32.0" in status.message


@pytest.mark.asyncio
async def test_ensure_presence_fails_fast_without_hardware(monkeypatch):
    monkeypatch.setattr(nvidia, "_HARDWARE_CHECK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(nvidia, "_HARDWARE_CHECK_POLL_INTERVAL_SECONDS", 0.005)

    async def fake_list_resources(_resource, **_kwargs):
        return []

    monkeypatch.setattr(nvidia.k8s, "list_resources", fake_list_resources)
    with pytest.raises(GpuDriverError):
        await nvidia.NvidiaProvider().ensure_presence(cluster_id=None)


class _NfdScenarioRunner:
    def __init__(
        self,
        *,
        deployments=None,
        daemonsets=None,
        crd_present=True,
        crd_error=None,
        scan_error=None,
        version="1.32",
    ):
        self.deployments = list(deployments or [])
        self.daemonsets = list(daemonsets or [])
        self.crd_present = crd_present
        self.crd_error = crd_error
        self.scan_error = scan_error
        self.version = version
        self.calls: list[tuple[tuple[str, ...], str | None]] = []

    async def run(self, argv, *, input=None, timeout=10):  # noqa: A002
        del timeout
        self.calls.append((tuple(argv), input))
        if list(argv[:2]) == ["kubectl", "version"]:
            major, minor = (self.version.split(".") + ["0", "0"])[:2]
            return CommandResult(tuple(argv), 0, json.dumps({"serverVersion": {"major": major, "minor": minor}}), "")
        if list(argv[:3]) == ["kubectl", "get", "deployments"]:
            if self.scan_error is not None:
                return self.scan_error
            return CommandResult(tuple(argv), 0, json.dumps({"items": self.deployments}), "")
        if list(argv[:3]) == ["kubectl", "get", "daemonsets"]:
            if self.scan_error is not None:
                return self.scan_error
            return CommandResult(tuple(argv), 0, json.dumps({"items": self.daemonsets}), "")
        if list(argv[:3]) == ["kubectl", "get", "customresourcedefinitions.apiextensions.k8s.io"]:
            if self.crd_error is not None:
                return self.crd_error
            stdout = (
                "customresourcedefinition.apiextensions.k8s.io/nodefeaturerules.nfd.k8s-sigs.io\n"
                if self.crd_present
                else ""
            )
            return CommandResult(tuple(argv), 0, stdout, "")
        if list(argv[:2]) == ["kubectl", "apply"]:
            return CommandResult(
                tuple(argv), 0, "nodefeaturerule.nfd.k8s-sigs.io/lens-nvidia-pci-present configured", ""
            )
        if list(argv[:3]) == ["kubectl", "get", "nodes"]:
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
        if list(argv[:3]) == ["kubectl", "get", "--raw"]:
            return CommandResult(tuple(argv), 1, "", "Forbidden")
        if argv[0] == "helm" and len(argv) >= 2 and argv[1] == "status":
            return CommandResult(tuple(argv), 1, "", "Error: release: not found")
        if argv[0] == "helm":
            return CommandResult(tuple(argv), 0, "ok", "")
        raise AssertionError(f"unexpected command: {argv}")


@pytest.mark.asyncio
async def test_install_driver_standalone_nfd_applies_rule_and_disables_bundled_nfd(monkeypatch):
    runner = _NfdScenarioRunner(
        deployments=[
            {
                "metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}},
                "spec": {"replicas": 1},
            }
        ],
        crd_present=True,
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: runner)
    response = await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert response.applied is True
    apply_calls = [call for call in runner.calls if call[0][:2] == ("kubectl", "apply")]
    assert len(apply_calls) == 1
    applied_yaml = apply_calls[0][1] or ""
    assert "lens-nvidia-pci-present" in applied_yaml
    assert '"0302"' in applied_yaml or "'0302'" in applied_yaml or "0302" in applied_yaml
    helm_call = [call[0] for call in runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    assert "nfd.enabled=false" in helm_call
    assert "nfd.enabled=true" not in helm_call


@pytest.mark.asyncio
async def test_install_driver_standalone_nfd_without_crd_warns_and_still_disables_nfd(monkeypatch, caplog):
    runner = _NfdScenarioRunner(
        deployments=[
            {
                "metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}},
                "spec": {"replicas": 1},
            }
        ],
        crd_present=False,
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: runner)
    with caplog.at_level("WARNING"):
        response = await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert response.applied is True
    assert not any(call[0][:2] == ("kubectl", "apply") for call in runner.calls)
    assert "nodefeaturerules.nfd.k8s-sigs.io" in caplog.text
    helm_call = [call[0] for call in runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    assert "nfd.enabled=false" in helm_call


@pytest.mark.asyncio
async def test_install_driver_dual_nfd_and_bundled_only_nfd_and_dra_and_precedence(monkeypatch):
    # Dual NFD: standalone + bundled -> applies rule and disables bundled NFD.
    dual_runner = _NfdScenarioRunner(
        deployments=[
            {"metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}}},
            {
                "metadata": {
                    "name": "nvidia-device-plugin-node-feature-discovery-master",
                    "namespace": "lens-system",
                    "annotations": {"meta.helm.sh/release-name": "nvidia-device-plugin"},
                }
            },
        ]
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: dual_runner)
    await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert any(call[0][:2] == ("kubectl", "apply") for call in dual_runner.calls)
    assert (
        "nfd.enabled=false"
        in [call[0] for call in dual_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    )

    # Bundled-only NFD -> keeps nfd.enabled=true and does not apply NodeFeatureRule.
    bundled_runner = _NfdScenarioRunner(
        deployments=[
            {
                "metadata": {
                    "name": "nvidia-device-plugin-node-feature-discovery-master",
                    "namespace": "lens-system",
                    "annotations": {"meta.helm.sh/release-name": "nvidia-device-plugin"},
                }
            }
        ]
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: bundled_runner)
    await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert not any(call[0][:2] == ("kubectl", "apply") for call in bundled_runner.calls)
    assert (
        "nfd.enabled=true"
        in [call[0] for call in bundled_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    )

    # Scaled-to-0 external nfd-master is ignored; explicit Helm marker overrides name-prefix.
    scaled_and_marker_runner = _NfdScenarioRunner(
        deployments=[
            {
                "metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}},
                "spec": {"replicas": 0},
            },
            {
                "metadata": {
                    "name": "nvidia-device-plugin-extra-nfd-master",
                    "namespace": "lens-system",
                    "annotations": {"meta.helm.sh/release-name": "other-release"},
                }
            },
        ]
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: scaled_and_marker_runner)
    await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert any(call[0][:2] == ("kubectl", "apply") for call in scaled_and_marker_runner.calls)
    assert (
        "nfd.enabled=false"
        in [call[0] for call in scaled_and_marker_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    )

    # DRA mode with external NFD -> applies NodeFeatureRule without passing nfd.enabled to helm.
    dra_runner = _NfdScenarioRunner(
        deployments=[
            {"metadata": {"name": "nfd-master", "namespace": "node-feature-discovery", "labels": {"app": "nfd"}}}
        ]
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: dra_runner)
    await nvidia.NvidiaProvider().install_driver("dra", cluster_id=None)
    assert any(call[0][:2] == ("kubectl", "apply") for call in dra_runner.calls)
    dra_helm = [call[0] for call in dra_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    assert not any("nfd.enabled" in arg for arg in dra_helm)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stderr", "expected_status"),
    [
        ("Kubernetes get failed (Forbidden, HTTP 403)", 403),
        ("Kubernetes get failed (Unauthorized, HTTP 401)", 401),
    ],
)
async def test_install_driver_fails_closed_on_nfd_rbac_errors(monkeypatch, stderr, expected_status):
    runner = _NfdScenarioRunner(
        scan_error=CommandResult(("kubectl", "get", "deployments"), 1, "", stderr),
    )
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: runner)
    with pytest.raises(GpuDriverError) as excinfo:
        await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert excinfo.value.status_code == expected_status
    assert not any(call[0][0] == "helm" for call in runner.calls)


@pytest.mark.asyncio
async def test_install_driver_emits_tolerations_recovers_pending_helm_and_blocks_on_disk_pressure(monkeypatch):
    # 1. Plugin mode emits plugin + nfd.worker NoSchedule tolerations and runs helm status before upgrade
    plugin_runner = _NfdScenarioRunner(deployments=[])
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: plugin_runner)
    await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    plugin_helm = [call[0] for call in plugin_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    assert "tolerations[0].operator=Exists" in plugin_helm
    assert "tolerations[0].effect=NoSchedule" in plugin_helm
    assert "nfd.worker.tolerations[0].operator=Exists" in plugin_helm
    assert "nfd.worker.tolerations[0].effect=NoSchedule" in plugin_helm
    status_idx = next(i for i, c in enumerate(plugin_runner.calls) if c[0][:2] == ("helm", "status"))
    upgrade_idx = next(i for i, c in enumerate(plugin_runner.calls) if c[0][:3] == ("helm", "upgrade", "--install"))
    assert status_idx < upgrade_idx

    # 2. DRA mode emits kubeletPlugin + controller control-plane/master tolerations
    dra_runner = _NfdScenarioRunner(deployments=[])
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: dra_runner)
    await nvidia.NvidiaProvider().install_driver("dra", cluster_id=None)
    dra_helm = [call[0] for call in dra_runner.calls if call[0][:3] == ("helm", "upgrade", "--install")][0]
    assert "kubeletPlugin.tolerations[0].operator=Exists" in dra_helm
    assert "kubeletPlugin.tolerations[0].effect=NoSchedule" in dra_helm
    assert "controller.tolerations[0].key=node-role.kubernetes.io/control-plane" in dra_helm
    assert "controller.tolerations[0].operator=Exists" in dra_helm
    assert "controller.tolerations[1].key=node-role.kubernetes.io/master" in dra_helm
    assert "controller.tolerations[1].operator=Exists" in dra_helm

    # 3. 0/1 DiskPressure node fails fast with 422 before Helm/NFD mutations
    class _PressuredRunner(_NfdScenarioRunner):
        async def run(self, argv, *, input=None, timeout=10):  # noqa: A002
            if list(argv[:3]) == ["kubectl", "get", "nodes"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "gpu-1"},
                                    "status": {
                                        "conditions": [
                                            {"type": "Ready", "status": "True"},
                                            {"type": "DiskPressure", "status": "True"},
                                        ]
                                    },
                                }
                            ]
                        }
                    ),
                    "",
                )
            return await super().run(argv, input=input, timeout=timeout)

    dp_runner = _PressuredRunner()
    monkeypatch.setattr(nvidia.k8s, "scoped_runner", lambda cluster_id=None: dp_runner)
    with pytest.raises(GpuDriverError) as exc_info:
        await nvidia.NvidiaProvider().install_driver("plugin", cluster_id=None)
    assert exc_info.value.status_code == 422
    assert "0/1 schedulable healthy nodes" in str(exc_info.value)
    assert not any(call[0][0] == "helm" for call in dp_runner.calls)
