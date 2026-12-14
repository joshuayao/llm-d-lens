"""Deployment and telemetry consumers follow plugin data, including new hardware."""

from pathlib import Path

import pytest

from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter
from llm_d_lens.deploy.providers.hardware_profile import guide_overlays, pin_runtime_image, set_accelerator_request
from llm_d_lens.hardware import registry
from llm_d_lens.hardware.models import HardwareProfile
from llm_d_lens.hardware.resolver import configuration_resource_request, resolve_configuration_profile
from llm_d_lens.hardware.telemetry import parse_device_metrics


@pytest.fixture
def plugin():
    registry.ensure_loaded()
    profile = HardwareProfile.from_dict(
        {
            "id": "contract-device",
            "vendor": "contract",
            "display_name": "Contract device",
            "accelerator_keys": ["contract"],
            "upstream_variant": "nested/device",
            "request_model": "extended-resource",
            "resource_prefixes": ["contract.example/cards"],
            "device_classes": ["contract.example"],
            "deployment": {
                "overlay_root": "guides/{guide}/modelserver/{variant}/{model_server}",
                "arch": "nested/device",
                "resource_name": "contract.example/cards",
                "runtime_image": "registry.example/engine:v2",
                "managed_image_repositories": ["registry.example/engine"],
            },
            "telemetry": {
                "provider_id": "contract",
                "label_schema": {"node": "host", "pci": "slot", "device": "tile"},
                "device_metric_sources": {
                    "utilization": {
                        "metric": "contract_busy",
                        "match": {"engine": "compute"},
                        "unit": "ratio",
                        "output_unit": "percent",
                        "scale": 100,
                    },
                    "framebuffer_used": {
                        "metric": "contract_memory",
                        "match": {"location": "device"},
                        "unit": "bytes",
                        "output_unit": "bytes",
                        "scale": 1024,
                        "tile_aggregation": "sum",
                    },
                },
            },
        }
    )
    registry.register_profile(profile)
    yield profile
    registry._reset_for_tests()


def test_new_profile_drives_image_resource_and_nested_guide_discovery(plugin, tmp_path: Path):
    overlay = tmp_path / "guides/new-guide/modelserver/nested/device/vllm/custom/deep"
    overlay.mkdir(parents=True)
    (overlay / "kustomization.yaml").write_text("resources: []")
    (overlay.parent / "patch.yaml").write_text("kind: Deployment")
    assert guide_overlays(tmp_path, "new-guide", accelerator=plugin.id) == {"custom/deep": overlay}
    container = {"resources": {"limits": {"cpu": "2"}}}
    set_accelerator_request(container, None, 3, accelerator=plugin.id)
    assert container["resources"]["limits"] == {"cpu": "2", "contract.example/cards": "3"}
    assert pin_runtime_image("registry.example/engine:old", accelerator=plugin.id) == "registry.example/engine:v2"
    assert pin_runtime_image("custom.example/engine:v1", accelerator=plugin.id) == "custom.example/engine:v1"


def test_direct_metrics_apply_all_matchers_scale_and_node_identity(plugin):
    payload = "\n".join(
        [
            'contract_busy{host="a",slot="01",engine="compute"} 0.4',
            'contract_busy{host="b",slot="01",engine="compute"} 0.8',
            'contract_busy{host="a",slot="01",engine="copy"} 1',
            'contract_memory{host="a",slot="01",location="device"} 2',
            'contract_memory{host="a",slot="01",location="host"} 999',
        ]
    )
    result = parse_device_metrics(payload, plugin)
    assert result["device_count"] == 2
    assert result["devices"][0]["memory_used_bytes"] == 2048
    assert result["devices"][0]["utilization_ratio"] == 0.4
    assert parse_device_metrics(payload, None) is None


def test_baseline_uses_source_extended_resource_on_a_dra_default_profile():
    profile = registry.get_profile("intel-xpu")
    content = {
        "hardware_profile": profile.id,
        "officialGuide": {"renderedManifest": "resources:\n  limits:\n    gpu.intel.com/xe: 2\n"},
    }
    binding = configuration_resource_request(content, profile)
    parameters = BaselineVllmAdapter._parameters(
        {
            **content,
            "hardware_request": binding,
            "model": {"name": "Test/Model"},
            "decode": {"replicaCount": 1, "tensorParallelSize": 2},
            "runtime": {"image": "custom/model:v1"},
        }
    )
    documents = BaselineVllmAdapter._resources(parameters)
    assert not any(doc["kind"] == "ResourceClaimTemplate" for doc in documents)
    deployment = next(doc for doc in documents if doc["kind"] == "Deployment")
    assert deployment["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["gpu.intel.com/xe"] == "2"


def test_device_count_patch_does_not_change_network_claim(plugin):
    claim = {
        "spec": {
            "spec": {
                "devices": {
                    "requests": [
                        {"exactly": {"deviceClassName": "network.example", "count": 1}},
                        {"exactly": {"deviceClassName": "contract.example", "count": 1}},
                    ]
                }
            }
        }
    }
    set_accelerator_request({}, claim, 4, accelerator=plugin.id)
    assert [request["exactly"]["count"] for request in claim["spec"]["spec"]["devices"]["requests"]] == [1, 4]


def test_extended_resource_execution_resolves_without_image_guess(plugin):
    assert (
        resolve_configuration_profile(
            {"officialGuide": {"renderedManifest": "resources:\n  limits:\n    contract.example/cards: 2\n"}}
        )
        == plugin
    )


def test_access_mode_settings_override_legacy_top_level_values(plugin):
    from llm_d_lens.deploy.providers.hardware_profile import claim_request_name, device_class

    data = plugin.to_dict()
    data["deployment"]["modes"] = {
        "custom-dra": {
            "request_model": "dra",
            "device_class": "contract.example",
            "claim_request_name": "custom-request",
        }
    }
    data["request_model"] = "dra"
    registry.register_profile(HardwareProfile.from_dict(data), replace=True)
    assert device_class(accelerator=plugin.id, access_mode="custom-dra") == "contract.example"
    assert claim_request_name(accelerator=plugin.id, access_mode="custom-dra") == "custom-request"


def test_plugin_telemetry_uses_pod_resource_identity_and_rejects_shared_devices():
    from llm_d_lens.hardware.telemetry import workload_telemetry_profiles
    from llm_d_lens.monitoring.profiling.xpu_metrics import device_allocations

    profile = registry.get_profile("intel-xpu")
    pod = {
        "metadata": {"name": "model", "namespace": "bench"},
        "spec": {"nodeName": "node-a", "containers": [{"resources": {"limits": {"gpu.intel.com/xe": 1}}}]},
        "status": {
            "containerStatuses": [
                {
                    "allocatedResourcesStatus": [
                        {"name": "gpu.intel.com/xe", "resources": [{"resourceID": "0000:03:00.0"}]}
                    ]
                }
            ]
        },
    }
    resolved = workload_telemetry_profiles([profile], [pod], [])[0]
    assert resolved.telemetry.allocation_join == "pod-status"
    assert device_allocations([pod], [], [], "bench", resolved)[("node-a", "0000:03:00.0")]["pod"] == "model"
    import copy

    other = copy.deepcopy(pod)
    other["metadata"]["name"] = "shared"
    assert device_allocations([pod, other], [], [], "bench", resolved) == {}
    pod["status"] = {}
    assert device_allocations([pod], [], [], "bench", resolved) == {}


def test_source_default_and_nested_runtime_entries_are_discovered(plugin, tmp_path):
    from llm_d_lens.deploy.providers.hardware_profile import default_guide_variant
    from llm_d_lens.deploy.providers.pd_disaggregation import PdDisaggregationAdapter

    for path in ["vllm/custom/deep", "vllm-special/other/deep"]:
        directory = tmp_path / "guides/pd-disaggregation/modelserver/nested/device" / path
        directory.mkdir(parents=True)
        (directory / "kustomization.yaml").write_text("resources: []")
    sources = PdDisaggregationAdapter._guide_sources(tmp_path, plugin.id)
    assert set(sources) == {"custom/deep", "vllm-special/other/deep"}
    with pytest.raises(ValueError, match="no generic Kustomize entry point"):
        default_guide_variant(sources, guide="pd-disaggregation", accelerator=plugin.id)


def test_preferred_match_on_intel_xpu_filters_sensor_locations_with_absent_label_compat():
    from llm_d_lens.hardware.models import DeviceMetricSource
    from llm_d_lens.hardware.telemetry import matches_device_metric_source, scoped_device_query
    from llm_d_lens.monitoring.profiling.xpu_metrics import xpum_queries

    profile = registry.get_profile("intel-xpu")
    assert profile is not None and profile.telemetry is not None
    power_src = profile.telemetry.device_metric_sources["power"]
    temp_src = profile.telemetry.device_metric_sources["temperature"]
    assert power_src.preferred_match == {"hw_sensor_location": "card"}
    assert temp_src.preferred_match == {"hw_sensor_location": "gpu"}

    # Serialization round-trip preserves non-empty preferred_match and omits empty preferred_match.
    round_trip = HardwareProfile.from_dict(profile.to_dict())
    assert round_trip.telemetry.device_metric_sources["power"].preferred_match == {"hw_sensor_location": "card"}
    assert "preferred_match" not in DeviceMetricSource(metric="m").to_dict()

    # PromQL selectors include RE2 alternation matching either preferred value or absent/empty label.
    assert 'hw_sensor_location=~"card|"' in scoped_device_query(power_src, aggregation="sum")
    q_map = xpum_queries(profile)
    assert q_map["gpu_power_watts"] == 'hw_power_watts{hw_sensor_location=~"card|"}'
    assert q_map["gpu_temperature_celsius"] == 'hw_temperature_celsius{hw_sensor_location=~"gpu|"}'

    # Matcher helper accepts preferred value or missing/empty label, rejects other sensor locations.
    assert matches_device_metric_source({"hw_sensor_location": "card"}, power_src) is True
    assert matches_device_metric_source({}, power_src) is True
    assert matches_device_metric_source({"hw_sensor_location": ""}, power_src) is True
    assert matches_device_metric_source({"hw_sensor_location": "package"}, power_src) is False
    assert matches_device_metric_source({"hw_sensor_location": "gpu"}, power_src) is False

    # Live multi-sensor snapshot avoids 4x power overcounting and selects GPU temperature.
    live_payload = "\n".join(
        [
            'hw_power_watts{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="card"} 48.5',
            'hw_power_watts{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="package"} 25.0',
            'hw_power_watts{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="gpu"} 0.0',
            'hw_power_watts{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="memory"} 0.0',
            'hw_temperature_celsius{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="global"} 49.0',
            'hw_temperature_celsius{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="gpu"} 54.0',
            'hw_temperature_celsius{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="memory"} 44.0',
            'hw_temperature_celsius{node="n1",pci_bdf="0000:03:00.0",hw_sensor_location="voltage_regulator"} 47.0',
        ]
    )
    parsed_live = parse_device_metrics(live_payload, profile)
    assert parsed_live is not None and parsed_live["device_count"] == 1
    assert parsed_live["devices"][0]["power_watts"] == pytest.approx(48.5)
    assert parsed_live["devices"][0]["temperature_celsius"] == pytest.approx(54.0)

    # Backward compatibility when hw_sensor_location is omitted completely.
    legacy_payload = "\n".join(
        [
            'hw_power_watts{node="n1",pci_bdf="0000:03:00.0"} 42.0',
            'hw_temperature_celsius{node="n1",pci_bdf="0000:03:00.0"} 51.0',
        ]
    )
    parsed_legacy = parse_device_metrics(legacy_payload, profile)
    assert parsed_legacy is not None and parsed_legacy["device_count"] == 1
    assert parsed_legacy["devices"][0]["power_watts"] == pytest.approx(42.0)
    assert parsed_legacy["devices"][0]["temperature_celsius"] == pytest.approx(51.0)


def test_claim_pod_device_counts_exclusive_claims_only() -> None:
    """Count only exclusive Pod device results; shared/admin/malformed claims are ignored."""
    from llm_d_lens.monitoring.profiling.xpu_metrics import claim_pod_device_counts

    drivers = ["gpu.intel.com"]

    def _claim(namespace, pod, results, *, consumers=None, allocation=True):
        status = {"reservedFor": consumers if consumers is not None else [{"resource": "pods", "name": pod}]}
        if allocation:
            status["allocation"] = {"devices": {"results": results}}
        return {"metadata": {"namespace": namespace}, "status": status}

    shared_consumers = [
        {"resource": "pods", "name": "pod-c"},
        {"resource": "pods", "name": "pod-c2"},
    ]
    claims = [
        _claim("ns-a", "pod-a", [{"driver": "gpu.intel.com"}, {"driver": "gpu.intel.com"}]),
        _claim("ns-a", "pod-b", [{"driver": "gpu.intel.com"}]),
        # A second claim for the same Pod adds to its count.
        _claim("ns-a", "pod-b", [{"driver": "gpu.intel.com"}]),
        # Shared claim (two consumers) is not exclusive Pod utilization evidence.
        _claim("ns-a", "pod-c", [{"driver": "gpu.intel.com"}], consumers=shared_consumers),
        # Admin access and shared device results are never counted.
        _claim("ns-a", "pod-d", [{"driver": "gpu.intel.com", "adminAccess": True}]),
        _claim("ns-a", "pod-e", [{"driver": "gpu.intel.com", "shareID": "share-1"}]),
        # Other drivers and other namespaces are ignored.
        _claim("ns-a", "pod-f", [{"driver": "gpu.nvidia.com"}]),
        _claim("ns-b", "pod-g", [{"driver": "gpu.intel.com"}]),
        # Consumer resource must be Pods.
        _claim("ns-a", "pod-i", [{"driver": "gpu.intel.com"}], consumers=[{"resource": "services", "name": "svc"}]),
        # Missing allocation/devices is skipped, not raised.
        _claim("ns-a", "pod-j", None, allocation=True),
        _claim("ns-a", "pod-k", None, allocation=False),
        # Malformed entries and results are skipped, valid neighbours still count.
        "not-a-claim",
        {"metadata": None},
        {"metadata": {"namespace": "ns-a"}, "status": "bad"},
        _claim("ns-a", "pod-h", [None, "bad", {"driver": "gpu.intel.com"}]),
    ]

    assert claim_pod_device_counts(claims, namespace="ns-a", drivers=drivers) == {
        "pod-a": 2,
        "pod-b": 2,
        "pod-h": 1,
    }
    assert claim_pod_device_counts(claims, namespace="ns-a", drivers=[]) == {}
    assert claim_pod_device_counts(None, namespace="ns-a", drivers=drivers) == {}
    assert claim_pod_device_counts(claims, namespace="", drivers=drivers) == {}
