"""Component detection before install: signatures, versions, health and admin marker."""

from __future__ import annotations

import json
import os
import re
import subprocess
from types import SimpleNamespace

import pytest

from llm_d_lens.cluster import component_detection as detection
from llm_d_lens.cluster.plan import normalize_plan
from llm_d_lens.infrastructure.process import CommandResult


def _plan(**overrides):
    payload = {
        "lensNamespace": "lens-system-abc12345",
        "gateway": {"provider": "istio", "name": "lens-inference-gateway"},
        "accelerators": [],
        "storage": {"kind": "none"},
        "hfTokenSecret": {"tokenSource": "create-secret"},
        "stack": {"lwsEnabled": True, "lwsVersion": "v1.0.0", "ippVersion": "0.3.0"},
        "monitoring": {"enabled": True},
    }
    payload.update(overrides)
    return normalize_plan(payload, cluster_id="abc12345")


class FakeRunner:
    """Answer the exact kubectl/helm list shapes used by detection."""

    def __init__(self, objects=None, *, forbidden=(), helm=None):
        self.objects = objects or {}
        self.forbidden = set(forbidden)
        self.helm = helm or []
        self.calls: list[list[str]] = []

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["helm", "list"]:
            return CommandResult(tuple(argv), 0, json.dumps(self.helm), "")
        if argv[:3] == ["kubectl", "get", "--raw"]:
            return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
        kind = argv[2] if len(argv) > 2 else ""
        if kind in self.forbidden:
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
        payload = self.objects.get(kind, {"items": []})
        return CommandResult(tuple(argv), 0, json.dumps(payload), "")


def _deploy(name, namespace, *, version="1.0.0", ready=1, desired=1, labels=None):
    return {
        "metadata": {
            "name": name,
            "namespace": namespace,
            "generation": 1,
            "labels": {"app.kubernetes.io/version": version, **(labels or {})},
        },
        "spec": {"replicas": desired},
        "status": {"readyReplicas": ready, "observedGeneration": 1},
    }


def _daemonset(name, namespace, *, ready=1, desired=1, labels=None, image=None):
    return {
        "metadata": {"name": name, "namespace": namespace, "labels": labels or {}},
        "spec": {"template": {"spec": {"containers": [{"image": image}] if image else []}}},
        "status": {"numberReady": ready, "desiredNumberScheduled": desired},
    }


_SED_NEWLINE_REPLACEMENT = re.compile(r"(?<![A-Za-z0-9_])sed\b[^\n]*?'[^']*\\n[^']*'")


def test_rendered_detection_has_no_newline_in_a_sed_replacement():
    script = "\n".join(detection.render_admin_detection_lines(detection.component_specs(_plan())))
    for line in script.splitlines():
        assert not _SED_NEWLINE_REPLACEMENT.search(line), line
    # Negative case: the portable guard still catches the old sed form.
    assert _SED_NEWLINE_REPLACEMENT.search("sed 's/},[[:space:]]*{/}\\n{/g'")


def test_script_renderers_have_no_newline_in_a_sed_replacement():
    import importlib
    from pathlib import Path

    modules = [
        "llm_d_lens.cluster.component_detection",
        "llm_d_lens.cluster.remediation",
        "llm_d_lens.monitoring.deployment.service",
        "llm_d_lens.monitoring.cluster_stack.service",
        "llm_d_lens.monitoring.accelerator.nvidia_gpu",
        "llm_d_lens.monitoring.accelerator.intel_gpu",
        "llm_d_lens.deploy.namespace_pool",
        "llm_d_lens.deploy.capabilities",
        "llm_d_lens.deploy.orphans",
        "llm_d_lens.storage.service",
        "llm_d_lens.model_cache.jobs",
        "llm_d_lens.model_service.gateway_ops",
    ]
    source_pattern = re.compile(r"(?<![A-Za-z0-9_])sed\b[^\n]*?\\n")
    for module_name in modules:
        source = Path(importlib.import_module(module_name).__file__).read_text()
        for line in source.splitlines():
            assert not source_pattern.search(line), f"{module_name}: {line}"


def test_component_specs_use_the_lens_namespace_and_catalog_versions():
    specs = {spec.key: spec for spec in detection.component_specs(_plan())}
    assert specs["gateway:istio"].namespace == "lens-system-abc12345"
    assert specs["gateway:istio"].controller_name == "istio.io/gateway-controller"
    assert specs["lws"].required_version == "v1.0.0"
    assert specs["ipp"].required_version == "0.3.0"
    assert specs["monitoring"].managed_namespace is True
    assert specs["monitoring"].namespace == "lens-system-abc12345"
    assert specs["monitoring.grafana"].namespace == "lens-system-abc12345"


@pytest.mark.asyncio
async def test_absent_component_is_installed_in_the_lens_namespace():
    runner = FakeRunner({"deployments": {"items": []}})
    results = await detection.detect_components(runner, _plan())
    assert results["lws"].state == detection.COMPONENT_STATE_ABSENT
    assert results["lws"].namespace == "lens-system-abc12345"


@pytest.mark.asyncio
async def test_healthy_existing_component_is_skipped_with_its_namespace_and_version():
    runner = FakeRunner(
        {
            "deployments": {
                "items": [
                    _deploy(
                        "lws-controller-manager",
                        "admin-lws",
                        version="v1.0.0",
                        labels={"app.kubernetes.io/name": "lws"},
                    )
                ]
            },
            "daemonsets": {"items": []},
            "gatewayclasses": {"items": []},
            "services": {"items": []},
            "endpoints": {"items": []},
            "nodes": {"items": []},
            "customresourcedefinitions": {"items": []},
            "prometheuses": {"items": []},
            "resourceslices": {"items": []},
        }
    )
    # The only deployment is LWS; detection must still work with other kinds absent.
    result = (await detection.detect_components(runner, _plan()))["lws"]
    # LWS also requires the leaderworkerset API group, which the fake cluster does not serve.
    assert result.state == detection.COMPONENT_STATE_UNHEALTHY
    assert "API group" in (result.detail or "")

    runner.objects["deployments"]["items"][0]["metadata"]["labels"]["app.kubernetes.io/name"] = "lws"
    # The fake /apis response has no groups; declare it served by returning one.
    original = runner.run

    async def run_with_group(argv, **kwargs):
        if list(argv)[:3] == ["kubectl", "get", "--raw"]:
            return CommandResult(tuple(argv), 0, json.dumps({"groups": [{"name": "leaderworkerset.x-k8s.io"}]}), "")
        return await original(argv, **kwargs)

    runner.run = run_with_group
    result = (await detection.detect_components(runner, _plan()))["lws"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "admin-lws"
    assert result.version == "v1.0.0"


@pytest.mark.asyncio
async def test_version_mismatch_is_an_error_and_never_silently_upgraded():
    runner = FakeRunner(
        {
            "deployments": {
                "items": [
                    _deploy(
                        "another-lws",
                        "other-ns",
                        version="v0.9.0",
                        labels={"app.kubernetes.io/name": "lws"},
                    )
                ]
            },
            "daemonsets": {"items": []},
            "gatewayclasses": {"items": []},
            "services": {"items": []},
            "endpoints": {"items": []},
            "nodes": {"items": []},
            "customresourcedefinitions": {"items": []},
            "prometheuses": {"items": []},
            "resourceslices": {"items": []},
        }
    )
    result = (await detection.detect_components(runner, _plan()))["lws"]
    assert result.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert result.version == "v0.9.0"
    assert result.required_version == "v1.0.0"
    assert "other-ns" in (result.detail or "")
    assert result.is_error


@pytest.mark.asyncio
async def test_unreadable_inventory_requires_the_administrator_layer():
    runner = FakeRunner({"deployments": {"items": []}}, forbidden={"deployments"})
    result = (await detection.detect_components(runner, _plan()))["ipp"]
    assert result.state == detection.COMPONENT_STATE_UNKNOWN
    assert result.unknown


@pytest.mark.asyncio
async def test_gatewayclass_version_comes_from_the_helm_release():
    runner = FakeRunner(
        {
            "deployments": {
                "items": [
                    _deploy(
                        "istiod",
                        "lens-system-abc12345",
                        version="1.29.10",
                        labels={"app.kubernetes.io/name": "istiod"},
                    )
                ]
            },
            "gatewayclasses": {
                "items": [
                    {
                        "metadata": {"name": "istio"},
                        "spec": {"controllerName": "istio.io/gateway-controller"},
                        "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                    }
                ]
            },
            "daemonsets": {"items": []},
            "services": {"items": []},
            "endpoints": {"items": []},
            "nodes": {"items": []},
            "customresourcedefinitions": {"items": []},
            "prometheuses": {"items": []},
            "resourceslices": {"items": []},
        },
        helm=[{"name": "istiod", "namespace": "istio-system", "chart": "istiod-1.29.10", "app_version": "1.29.10"}],
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "lens-system-abc12345"
    assert result.version == "1.29.10"


def _istio_gatewayclass_objects(deployments=(), *, statefulsets=(), daemonsets=(), services=()):
    return _empty_objects(
        gatewayclasses={
            "items": [
                {
                    "metadata": {"name": "istio"},
                    "spec": {"controllerName": "istio.io/gateway-controller"},
                    "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                }
            ]
        },
        deployments={"items": list(deployments)},
        statefulsets={"items": list(statefulsets)},
        daemonsets={"items": list(daemonsets)},
        services={"items": list(services)},
    )


@pytest.mark.asyncio
async def test_stale_gatewayclass_without_a_control_plane_fails_closed():
    runner = FakeRunner(_istio_gatewayclass_objects())
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert "no istiod control plane was found in this cluster" in (result.detail or "")
    assert "LENS_COMPONENT_GATEWAY_ISTIO=absent" in (result.detail or "")
    assert result.namespace == "lens-system-abc12345"


@pytest.mark.parametrize(
    ("provider", "env"),
    [
        ("envoy-ai-gateway", "LENS_COMPONENT_GATEWAY_ENVOY_AI_GATEWAY=absent"),
        ("agentgateway", "LENS_COMPONENT_GATEWAY_AGENTGATEWAY=absent"),
    ],
)
@pytest.mark.asyncio
async def test_gatewayclass_without_control_plane_fails_closed_for_each_provider(provider, env):
    plan = _plan(gateway={"provider": provider, "name": "lens-inference-gateway"})
    spec = detection._gateway_specs(plan)[0]
    runner = FakeRunner(
        _empty_objects(
            gatewayclasses={
                "items": [
                    {
                        "metadata": {"name": spec.preferred_name},
                        "spec": {"controllerName": spec.controller_name},
                        "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                    }
                ]
            }
        )
    )
    result = (await detection.detect_components(runner, plan))[spec.key]
    assert result.state == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert env in (result.detail or "")


@pytest.mark.asyncio
async def test_gatewayclass_control_plane_version_label_is_reused():
    runner = FakeRunner(
        _istio_gatewayclass_objects([_deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"})])
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "istio-system"
    assert result.version == "1.29.10"


@pytest.mark.asyncio
async def test_gatewayclass_control_plane_version_falls_back_to_helm():
    unversioned = _deploy("istiod", "istio-system", version="", labels={"app": "istiod"})
    unversioned["metadata"]["labels"].pop("app.kubernetes.io/version")
    unversioned["spec"]["template"] = {"spec": {"containers": [{"image": "docker.io/istio/pilot"}]}}
    runner = FakeRunner(
        _istio_gatewayclass_objects([unversioned]),
        helm=[{"name": "istiod", "namespace": "istio-system", "chart": "istiod-1.29.10", "app_version": "1.29.10"}],
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "1.29.10"


@pytest.mark.asyncio
async def test_gatewayclass_with_forbidden_deployment_list_stays_unknown():
    runner = FakeRunner(_istio_gatewayclass_objects(), forbidden={"deployments"})
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_UNKNOWN
    assert result.unknown


@pytest.mark.parametrize(
    "labels",
    [{"app": "istiod"}, {"istio.io/rev": "1-29-10"}],
)
@pytest.mark.asyncio
async def test_gatewayclass_control_plane_label_matching(labels):
    runner = FakeRunner(
        _istio_gatewayclass_objects([_deploy("custom-controller", "istio-system", version="1.29.10", labels=labels)])
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "1.29.10"


@pytest.mark.parametrize("kind", ["statefulsets", "daemonsets"])
@pytest.mark.asyncio
async def test_gatewayclass_control_plane_workload_can_be_a_statefulset_or_daemonset(kind):
    workload = _deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"})
    runner = FakeRunner(_istio_gatewayclass_objects(**{kind: [workload]}))
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "istio-system"
    assert result.version == "1.29.10"


@pytest.mark.asyncio
async def test_gatewayclass_control_plane_service_is_present_but_fail_closed():
    runner = FakeRunner(
        _istio_gatewayclass_objects(services=[{"metadata": {"name": "istiod", "namespace": "istio-system"}}])
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert result.namespace == "istio-system"


@pytest.mark.asyncio
async def test_gatewayclass_control_plane_version_from_chart_name():
    unversioned = _deploy("istiod", "istio-system", version="", labels={"app": "istiod"})
    unversioned["metadata"]["labels"].pop("app.kubernetes.io/version")
    unversioned["spec"]["template"] = {"spec": {"containers": [{"image": "docker.io/istio/pilot"}]}}
    runner = FakeRunner(
        _istio_gatewayclass_objects([unversioned]),
        helm=[
            {
                "name": "custom-release",
                "namespace": "istio-system",
                "chart": "istiod-1.29.10",
                "app_version": "1.29.10",
            }
        ],
    )
    result = (await detection.detect_components(runner, _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "1.29.10"


@pytest.mark.asyncio
async def test_envoy_gateway_control_plane_matches_eg_workload_names():
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-inference-gateway"})
    spec = detection._gateway_specs(plan)[0]
    workload = _deploy("eg-controller", "envoy-gateway-system", version=spec.required_version or "0.0.0")
    runner = FakeRunner(
        _empty_objects(
            gatewayclasses={
                "items": [
                    {
                        "metadata": {"name": "envoy-ai-gateway"},
                        "spec": {"controllerName": spec.controller_name},
                        "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                    }
                ]
            },
            deployments={"items": [workload]},
        )
    )
    result = (await detection.detect_components(runner, plan))["gateway:envoy-ai-gateway"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "envoy-gateway-system"


def test_failed_admin_record_operation_states_are_ignored():
    data = {
        "status": "failed",
        "clusterId": "abc12345",
        "op.gateway.namespace.state": "done",
    }
    assert detection.read_record_operation_states(data, cluster_id="abc12345") == {}
    assert detection.read_record_operation_states({**data, "status": "complete"}, cluster_id="abc12345") == {
        "gateway.namespace": "done"
    }


class _WebhookRunner(FakeRunner):
    def __init__(self, objects=None, *, forbidden=(), helm=None, stale_namespace=False):
        super().__init__(objects, forbidden=forbidden, helm=helm)
        self.stale_namespace = stale_namespace

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        if self.stale_namespace and argv[:2] == ["kubectl", "get"]:
            target = argv[2] if len(argv) > 2 else ""
            if target == "namespace" and len(argv) > 3 and argv[3] == "istio-system":
                return CommandResult(
                    tuple(argv), 1, "", 'Error from server (NotFound): namespaces "istio-system" not found'
                )
            if target == "serviceaccount" and "--namespace" in argv:
                namespace = argv[argv.index("--namespace") + 1]
                if namespace == "istio-system":
                    return CommandResult(
                        tuple(argv), 1, "", 'Error from server (NotFound): serviceaccounts "default" not found'
                    )
        return await super().run(argv, timeout=timeout, input=input)


def _webhook_config(kind: str, config: str, webhook: str, namespace: str, service: str) -> dict:
    return {
        "metadata": {"name": config},
        "webhooks": [
            {
                "name": webhook,
                "clientConfig": {"service": {"namespace": namespace, "name": service}},
            }
        ],
    }


@pytest.mark.asyncio
async def test_stale_istio_webhooks_are_an_admin_visible_problem():
    objects = _istio_gatewayclass_objects(
        [_deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"})]
    )
    objects["validatingwebhookconfigurations"] = {
        "items": [
            _webhook_config(
                "validating",
                "istiod-default-validator",
                "validation.istio.io",
                "istio-system",
                "istiod",
            )
        ]
    }
    objects["mutatingwebhookconfigurations"] = {
        "items": [
            _webhook_config(
                "mutating",
                "istio-sidecar-injector",
                "rev.namespace.sidecar-injector.istio.io",
                "istio-system",
                "istiod",
            )
        ]
    }
    result = (await detection.detect_components(_WebhookRunner(objects, stale_namespace=True), _plan()))[
        "gateway:istio"
    ]
    assert result.state == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert "istiod-default-validator" in (result.detail or "")
    assert "istio-sidecar-injector" in (result.detail or "")
    assert "kubectl delete validatingwebhookconfiguration istiod-default-validator" in (result.detail or "")
    assert "LENS_ALLOW_STALE_ISTIO_WEBHOOKS=1" in (result.detail or "")


@pytest.mark.asyncio
async def test_live_istio_webhooks_are_reused():
    objects = _istio_gatewayclass_objects(
        [_deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"})]
    )
    objects["validatingwebhookconfigurations"] = {
        "items": [
            _webhook_config("validating", "istiod-default-validator", "validation.istio.io", "istio-system", "istiod")
        ]
    }
    objects["mutatingwebhookconfigurations"] = {"items": []}
    objects["services"] = {"items": [{"metadata": {"name": "istiod", "namespace": "istio-system"}}]}
    result = (await detection.detect_components(_WebhookRunner(objects), _plan()))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert "Stale Istio webhook" not in (result.detail or "")


@pytest.mark.asyncio
async def test_unreadable_istio_webhooks_do_not_change_detection():
    objects = _istio_gatewayclass_objects(
        [_deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"})]
    )
    result = (
        await detection.detect_components(
            FakeRunner(
                objects,
                forbidden={"validatingwebhookconfigurations", "mutatingwebhookconfigurations"},
            ),
            _plan(),
        )
    )["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert "Stale Istio webhook" not in (result.detail or "")


def test_failed_admin_record_is_not_merged_as_success_evidence():
    spec = detection._gateway_specs(_plan(gateway={"provider": "istio", "name": "lens-inference-gateway"}))[0]
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="istio-system",
        version=spec.required_version,
        required_version=spec.required_version,
    )
    unknown = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_UNKNOWN,
        namespace="lens-system-abc12345",
        required_version=spec.required_version,
    )
    failed = {
        **detection.marker_component_data({spec.key: verified}),
        "status": "failed",
        "completedAt": "2026-01-01T00:00:00Z",
    }

    merged_failed = detection.merge_admin_record_results({spec.key: unknown}, failed, [spec], cluster_id="abc12345")
    assert merged_failed[spec.key].state == detection.COMPONENT_STATE_UNKNOWN

    merged_complete = detection.merge_admin_record_results(
        {spec.key: unknown}, {**failed, "status": "complete"}, [spec], cluster_id="abc12345"
    )
    assert merged_complete[spec.key].state == detection.COMPONENT_STATE_SKIPPED


@pytest.mark.asyncio
async def test_missing_nfd_workload_is_absent_even_when_unrelated_node_labels_exist():
    runner = FakeRunner(
        {
            "deployments": {"items": []},
            "daemonsets": {"items": []},
            "nodes": {
                "items": [
                    {"metadata": {"name": "node-1", "labels": {"feature.node.kubernetes.io/pci-10de.present": "true"}}}
                ]
            },
            "gatewayclasses": {"items": []},
            "services": {"items": []},
            "endpoints": {"items": []},
            "customresourcedefinitions": {"items": []},
            "prometheuses": {"items": []},
            "resourceslices": {"items": []},
        }
    )
    plan = _plan(accelerators=[{"vendor": "nvidia", "mode": "plugin"}])
    result = (await detection.detect_components(runner, plan))["nfd"]
    assert result.state == detection.COMPONENT_STATE_ABSENT


def test_detection_cache_is_fresh_only_for_the_same_plan_within_the_ttl():
    from datetime import UTC, datetime, timedelta

    result = detection.ComponentDetection(
        key="lws",
        title="LeaderWorkerSet",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="other-ns",
        version="v1.0.0",
    )
    payload = detection.detection_payload({"lws": result}, "plan-hash")
    fresh = detection.fresh_components(payload, "plan-hash")
    assert fresh is not None and fresh["lws"]["namespace"] == "other-ns"
    assert detection.fresh_components(payload, "another-plan") is None

    stale = dict(payload)
    stale["cache"] = dict(payload["cache"])
    stale["cache"]["computedAt"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    assert detection.fresh_components(stale, "plan-hash") is None


def test_marker_components_round_trip_through_configmap_keys():
    component = detection.ComponentDetection(
        key="gateway:istio",
        title="Istio",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="admin-ns",
        version="1.29.10",
        required_version="1.29.10",
    )
    data = detection.marker_component_data({"gateway:istio": component})
    assert data["component.gateway-istio.state"] == detection.COMPONENT_STATE_SKIPPED
    assert data["component.gateway-istio.key"] == "gateway:istio"
    parsed = detection.read_marker_components(data)
    assert parsed["gateway:istio"]["namespace"] == "admin-ns"
    assert parsed["gateway:istio"]["version"] == "1.29.10"


def test_admin_detection_bash_is_syntactically_valid():
    specs = detection.component_specs(_plan())
    lines = detection.render_admin_detection_lines(specs)
    script = "#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(lines) + "\n"
    result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "lens_component_skip" in script
    assert "lens_detect_record" in script


def test_operation_component_key_maps_install_operations():
    from types import SimpleNamespace

    assert detection.operation_component_key(SimpleNamespace(id="gateway.ipp")) == "ipp"
    assert detection.operation_component_key(SimpleNamespace(id="lws.controller")) == "lws"
    assert detection.operation_component_key(SimpleNamespace(id="monitoring.stack")) == "monitoring"
    assert (
        detection.operation_component_key(SimpleNamespace(id="monitoring.accelerator.nvidia_gpu"))
        == "exporter:nvidia_gpu"
    )
    provider = SimpleNamespace(id="gateway.provider.0", component_key="gateway:istio")
    assert detection.operation_component_key(provider) == "gateway:istio"


@pytest.mark.asyncio
async def test_stored_detection_skips_a_healthy_component_and_rejects_a_mismatch():
    from types import SimpleNamespace

    from llm_d_lens.cluster import execution

    operation = SimpleNamespace(id="gateway.ipp", component_key="ipp", apply=SimpleNamespace())
    calls: list[list[str]] = []

    class Runner:
        async def run(self, argv, **kwargs):
            calls.append(list(argv))
            return CommandResult(tuple(argv), 0, "{}", "")

    # A healthy existing component is skipped without touching the cluster.
    await execution.execute_user_operation(
        "cluster-a",
        operation,
        runner=Runner(),
        detections={"ipp": {"state": detection.COMPONENT_STATE_SKIPPED, "namespace": "other-ns"}},
    )
    assert calls == []

    # A version mismatch is an error before any install is attempted.
    with pytest.raises(execution.OperationExecutionError) as error:
        await execution.execute_user_operation(
            "cluster-a",
            operation,
            runner=Runner(),
            detections={
                "ipp": {
                    "state": detection.COMPONENT_STATE_VERSION_MISMATCH,
                    "detail": "found 0.2.0, Lens requires 0.3.0",
                }
            },
        )
    assert "requires" in str(error.value)


def test_gateway_detection_uses_provider_specific_workload_signatures():
    expected = {
        "istio": ("istiod",),
        "envoy-ai-gateway": ("ai-gateway", "envoy-ai-gateway", "envoy-gateway"),
        "agentgateway": ("agentgateway",),
    }
    for provider, signature in expected.items():
        specs = {
            spec.key: spec
            for spec in detection.component_specs(
                _plan(gateway={"provider": provider, "name": "lens-inference-gateway"})
            )
        }
        assert specs[f"gateway:{provider}"].name_contains == signature


def test_admin_detection_bash_detects_nfd_versions_and_records_installs(tmp_path):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
args=("$@")
case "${args[0]} ${args[1]}" in
  "get daemonsets")
    printf 'admin-ns/nfd-worker\\n' ;;
  "get deployments")
    printf 'admin-ns\x1fmyapp-controller\n' ;;
  "get gatewayclasses")
    printf 'istio.io/gateway-controller|istiod\\ngateway.envoyproxy.io/gatewayclass-controller|envoy-ai-gateway\\n' ;;
  "get gatewayclass")
    printf 'True' ;;
  "get nodes")
    : ;;
  "get daemonset")
    case "$*" in
      *numberReady*) printf '1' ;;
      *desiredNumberScheduled*) printf '1' ;;
    esac ;;
  "get deployment")
    name="${args[2]}"
    case "$*" in
      *metadata.labels*) printf '' ;;
      *containers\\[0\\].image*)
        if [[ "$name" == myapp* ]]; then
          printf 'registry.local:5000/team/myapp:v1.2.3@sha256:deadbeef'
        else
          printf 'registry.local:5000/envoy/ai-gateway:v1.0.0'
        fi ;;
      *status.readyReplicas*) printf '1' ;;
      *spec.replicas*) printf '1' ;;
    esac ;;
esac
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    specs = (
        detection.DetectionSpec(
            key="nfd",
            title="Node Feature Discovery",
            namespace="lens-ns",
            kind="nfd",
            name_contains=("node-feature-discovery", "nfd"),
        ),
        detection.DetectionSpec(
            key="workload",
            title="My app",
            namespace="lens-ns",
            kind="deployment",
            required_version="1.2.3",
            name_contains=("myapp",),
        ),
    )
    lines = detection.render_admin_detection_lines(specs)
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(lines)
        + "\n"
        + "lens_detect_component nfd\n"
        + 'printf "nfd=%s|%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_NS"\n'
        + "lens_detect_component workload\n"
        + 'printf "workload=%s|%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_NS"\n'
        + 'printf "detected:%s\\n" "${MARKER_COMPONENT_LINES[@]}"\n'
        + "lens_component_decide workload LENS_COMPONENT_WORKLOAD\n"
        + 'printf "cached=%s\\n" "${LENS_COMPONENT_WORKLOAD:-missing}"\n'
        + 'lens_component_installed workload 1.2.3 "${LENS_COMPONENT_WORKLOAD_NS}"\n'
        + 'printf "lines=%s\\n" "${#MARKER_COMPONENT_LINES[@]}"\n'
        + 'printf "%s\\n" "${MARKER_COMPONENT_LINES[@]}"\n'
    )
    result = subprocess.run(
        ["bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert "nfd=skipped-existing|admin-ns" in result.stdout
    assert "workload=skipped-existing|admin-ns" in result.stdout
    assert "detected:workload|skipped-existing|admin-ns|v1.2.3|1.2.3|" in result.stdout
    assert "cached=skipped-existing" in result.stdout
    assert "lines=2" in result.stdout
    assert "workload|installed|admin-ns|1.2.3" in result.stdout


def test_skipped_components_are_excluded_from_permission_checks_and_scripts():
    import importlib
    from dataclasses import dataclass

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    @dataclass
    class _Op:
        id: str
        depends_on: tuple[str, ...] = ()
        component_key: str | None = None

    operations = [
        _Op("gateway.provider.istio", (), "gateway:istio"),
        _Op("lws.crds", ("gateway.provider.istio",), "lws"),
        _Op("storage.namespace", (), None),
    ]
    states = {
        "gateway:istio": {"state": detection.COMPONENT_STATE_SKIPPED},
        "lws": {"state": detection.COMPONENT_STATE_ABSENT},
    }
    filtered = cluster_router._filter_skipped_component_operations(operations, states)
    assert [operation.id for operation in filtered] == ["lws.crds", "storage.namespace"]
    assert filtered[0].depends_on == ()


def test_accelerator_detection_separates_dra_and_plugin_signatures():
    dra = {
        spec.key: spec for spec in detection.component_specs(_plan(accelerators=[{"vendor": "nvidia", "mode": "dra"}]))
    }
    plugin = {
        spec.key: spec
        for spec in detection.component_specs(_plan(accelerators=[{"vendor": "nvidia", "mode": "plugin"}]))
    }
    assert dra["accelerator:nvidia:dra"].driver == "gpu.nvidia.com"
    assert dra["accelerator:nvidia:dra"].resource_prefix is None
    assert plugin["accelerator:nvidia:plugin"].driver is None
    assert plugin["accelerator:nvidia:plugin"].resource_prefix == "nvidia.com/gpu"


def _restart_runner(*, ready, restarts, waiting=None, finished_at=None):
    deployment = _deploy("myapp-controller", "lens", version="1.0.0", labels={"app": "myapp"})
    deployment["spec"]["selector"] = {"matchLabels": {"app": "myapp"}}
    container = {
        "name": "controller",
        "restartCount": restarts,
        "ready": ready,
        "state": {"waiting": {"reason": waiting}} if waiting else {"running": {}},
    }
    if finished_at is not None:
        container["lastState"] = {"terminated": {"finishedAt": finished_at}}
    return FakeRunner(
        {
            "deployments": {"items": [deployment]},
            "pods": {
                "items": [
                    {
                        "metadata": {"name": "myapp-abc", "namespace": "lens", "labels": {"app": "myapp"}},
                        "status": {"containerStatuses": [container]},
                    }
                ]
            },
        }
    )


_MYAPP_SPEC = detection.DetectionSpec(
    key="myapp",
    title="My app",
    namespace="lens",
    kind="deployment",
    name_contains=("myapp",),
)


@pytest.mark.asyncio
async def test_old_restarts_of_a_ready_pod_are_healthy():
    from datetime import UTC, datetime, timedelta

    finished = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    runner = _restart_runner(ready=True, restarts=42, finished_at=finished)
    result = await detection.detect_component(detection._Inventory(runner=runner), _MYAPP_SPEC)
    assert result.state == detection.COMPONENT_STATE_SKIPPED


@pytest.mark.asyncio
async def test_crashloopbackoff_is_unhealthy():
    runner = _restart_runner(ready=False, restarts=2, waiting="CrashLoopBackOff")
    result = await detection.detect_component(detection._Inventory(runner=runner), _MYAPP_SPEC)
    assert result.state == detection.COMPONENT_STATE_UNHEALTHY
    assert "CrashLoopBackOff" in (result.detail or "")


@pytest.mark.asyncio
async def test_recent_restarts_of_a_not_ready_pod_are_unhealthy():
    from datetime import UTC, datetime, timedelta

    finished = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    runner = _restart_runner(ready=False, restarts=42, finished_at=finished)
    result = await detection.detect_component(detection._Inventory(runner=runner), _MYAPP_SPEC)
    assert result.state == detection.COMPONENT_STATE_UNHEALTHY
    assert "recently" in (result.detail or "")


def test_error_components_are_not_cached_and_force_redetection():
    error = detection.ComponentDetection(
        key="gateway:istio",
        title="Istio",
        state=detection.COMPONENT_STATE_VERSION_UNKNOWN,
        namespace="lens",
    )
    payload = detection.detection_payload({"gateway:istio": error}, "plan-hash")
    assert "gateway:istio" not in payload["cache"]["components"]
    assert payload["cache"]["errorKeys"] == ["gateway:istio"]
    assert detection.fresh_components(payload, "plan-hash") is None


def test_run_component_decision_is_cached_for_the_execution_token():
    stored = detection.with_run_component_decision(
        {},
        "token-a",
        "gateway:envoy-ai-gateway",
        {"state": detection.COMPONENT_STATE_ABSENT},
    )
    assert detection.run_component_decision(stored, "token-a", "gateway:envoy-ai-gateway") == {
        "state": detection.COMPONENT_STATE_ABSENT
    }
    assert detection.run_component_decision(stored, "token-b", "gateway:envoy-ai-gateway") is None

    stored = detection.with_run_component_decision(
        stored, "token-a", "lws", {"state": detection.COMPONENT_STATE_SKIPPED}
    )
    assert detection.run_component_decision(stored, "token-a", "lws") == {"state": detection.COMPONENT_STATE_SKIPPED}
    assert detection.run_component_decision(stored, "token-a", "gateway:envoy-ai-gateway") == {
        "state": detection.COMPONENT_STATE_ABSENT
    }


def test_detection_payload_preserves_keys_it_does_not_own():
    existing = {
        "crdsCreated": {"crd.gateway.crds": ["widgets.example.io"]},
        "futureKey": {"keep": True},
        "runDecisions": {"token": "run-1", "components": {}},
    }

    payload = detection.detection_payload({}, "plan-hash", existing=existing)

    assert payload["crdsCreated"] == existing["crdsCreated"]
    assert payload["futureKey"] == existing["futureKey"]
    assert payload["runDecisions"] == existing["runDecisions"]
    assert payload["cache"]["planHash"] == "plan-hash"
    assert payload["authoritative"] == {}


def test_merging_created_crds_never_marks_the_component_installed():
    stored = {
        "authoritative": {"gateway:istio": {"state": "skipped-existing"}},
        "crdsCreated": {"lws": ["old.example.com"]},
    }
    merged = detection.merge_created_crds(stored, {"lws": ["new.example.com"], "gateway:istio": ["x.example.com"]})

    assert merged["crdsCreated"] == {
        "lws": ["new.example.com", "old.example.com"],
        "gateway:istio": ["x.example.com"],
    }
    assert merged["authoritative"] == stored["authoritative"]


def test_marker_created_crds_round_trip_and_operation_classification():
    assert detection.read_marker_created_crds(
        {
            "crd.created.widgets-example-io": "crd.gateway.crds|widgets.example.io",
            "crd.created.other-example-io": "crd.gateway.crds|other.example.io",
            "component.lws.state": "installed",
        }
    ) == {"crd.gateway.crds": ["widgets.example.io", "other.example.io"]}

    class _Operation:
        id = "gateway.crds"
        component_key = None
        apply = SimpleNamespace(kind="command", wait=(), manifests=())

    assert detection.operation_installs_crds(_Operation())

    _Operation.id = "invalid.helm"
    _Operation.apply = SimpleNamespace(kind="helm", wait=(), manifests=())
    assert not detection.operation_installs_crds(_Operation())

    _Operation.component_key = "monitoring"
    assert detection.operation_installs_crds(_Operation())


def test_authoritative_locations_ignore_non_healthy_states():
    stored = {
        "authoritative": {
            "gateway:istio": {"state": detection.COMPONENT_STATE_VERSION_MISMATCH, "namespace": "bad"},
            "lws": {"state": detection.COMPONENT_STATE_SKIPPED, "namespace": "good"},
        }
    }
    assert detection.authoritative_locations(stored) == {
        "lws": {"state": detection.COMPONENT_STATE_SKIPPED, "namespace": "good"}
    }


def _empty_objects(**overrides):
    objects = {
        "deployments": {"items": []},
        "daemonsets": {"items": []},
        "gatewayclasses": {"items": []},
        "services": {"items": []},
        "endpoints": {"items": []},
        "nodes": {"items": []},
        "customresourcedefinitions": {"items": []},
        "prometheuses": {"items": []},
        "resourceslices": {"items": []},
    }
    objects.update(overrides)
    return objects


def test_helm_release_version_avoids_ambiguous_same_name_releases():
    spec = detection.DetectionSpec(
        key="ipp",
        title="IPP",
        namespace="lens-system-abc12345",
        kind="deployment",
        release_names=("lens-ipp",),
    )
    releases = [
        {
            "name": "lens-ipp",
            "namespace": "lens-gateway-old-a",
            "chart": "payload-processor-0.1.0",
            "app_version": "0.1.0",
        },
        {
            "name": "lens-ipp",
            "namespace": "lens-gateway-old-b",
            "chart": "payload-processor-1.0.0",
            "app_version": "1.0.0",
        },
    ]
    assert detection._helm_release_version(releases, spec, "lens-system-abc12345") is None
    assert detection._helm_release_version(releases, spec, "lens-gateway-old-b") == "1.0.0"


@pytest.mark.asyncio
async def test_ipp_is_only_reused_from_the_lens_namespace():
    lens_namespace = "lens-system-abc12345"
    plan = _plan()
    runner = FakeRunner(
        _empty_objects(
            deployments={
                "items": [
                    _deploy("lens-ipp", "lens-gateway-deadbeef", version="0.1.0"),
                ]
            },
        ),
        helm=[
            {
                "name": "lens-ipp",
                "namespace": "lens-gateway-deadbeef",
                "chart": "payload-processor-0.1.0",
                "app_version": "0.1.0",
            }
        ],
    )
    result = (await detection.detect_components(runner, plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert result.namespace == lens_namespace

    runner.objects["deployments"]["items"].append(_deploy("lens-ipp", lens_namespace, version="0.3.0"))
    result = (await detection.detect_components(FakeRunner(runner.objects, helm=runner.helm), plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == lens_namespace

    runner.objects["deployments"]["items"][-1] = _deploy("lens-ipp", lens_namespace, version="0.1.0")
    result = (await detection.detect_components(FakeRunner(runner.objects, helm=runner.helm), plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_ABSENT

    runner.objects["deployments"]["items"][-1] = _deploy(
        "lens-ipp", lens_namespace, version="0.3.0", ready=0, desired=1
    )
    result = (await detection.detect_components(FakeRunner(runner.objects, helm=runner.helm), plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_nfd_uses_its_workload_and_profile_labels_not_feature_node_labels():
    nodes = {
        "items": [
            {
                "metadata": {
                    "name": "gpu-1",
                    "labels": {"intel.feature.node.kubernetes.io/gpu": "true"},
                }
            }
        ]
    }
    daemonsets = {
        "items": [
            {
                "metadata": {"name": "nfd-worker", "namespace": "node-feature-discovery"},
                "status": {"numberReady": 1, "desiredNumberScheduled": 1},
            }
        ]
    }
    deployments = {
        "items": [
            _deploy("nfd-master", "node-feature-discovery", version="0.17.1"),
            _deploy("nfd-gc", "node-feature-discovery", version="0.17.1"),
        ]
    }
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    runner = FakeRunner(_empty_objects(nodes=nodes, daemonsets=daemonsets, deployments=deployments))
    results = await detection.detect_components(runner, plan)
    assert results["nfd"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["nfd-rules"].state == detection.COMPONENT_STATE_SKIPPED

    nodes["items"][0]["metadata"]["labels"] = {}
    results = await detection.detect_components(
        FakeRunner(_empty_objects(nodes=nodes, daemonsets=daemonsets, deployments=deployments)), plan
    )
    assert results["nfd"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["nfd-rules"].state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_intel_dra_matches_the_real_chart_labels_and_reads_its_chart_version():
    daemonset = {
        "metadata": {
            "name": "intel-gpu-resource-driver-kubelet-plugin",
            "namespace": "intel-gpu-resource-driver-canary",
            "labels": {
                "helm.sh/chart": "intel-gpu-resource-driver-0.11.0",
                "app.kubernetes.io/version": "0.11.0",
                "app.kubernetes.io/managed-by": "Helm",
            },
        },
        "spec": {
            "selector": {"matchLabels": {"app": "intel-gpu-resource-driver"}},
            "template": {
                "metadata": {"labels": {"app": "intel-gpu-resource-driver"}},
                "spec": {
                    "containers": [
                        {
                            "image": "ghcr.io/intel/intel-resource-drivers-for-kubernetes/intel-gpu-resource-driver@sha256:deadbeef"
                        }
                    ]
                },
            },
        },
        "status": {"numberReady": 1, "desiredNumberScheduled": 1},
    }
    release = {
        "name": "intel-gpu-resource-driver",
        "namespace": "intel-gpu-resource-driver-canary",
        "chart": "intel-gpu-resource-driver-0.11.0",
        "app_version": "0.11.0",
    }
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    runner = FakeRunner(_empty_objects(daemonsets={"items": [daemonset]}), helm=[release])
    result = (await detection.detect_components(runner, plan))["accelerator:intel:dra"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "0.11.0"
    assert result.namespace == "intel-gpu-resource-driver-canary"

    slices_only = FakeRunner(
        _empty_objects(resourceslices={"items": [{"spec": {"driver": "gpu.intel.com"}}]}),
        helm=[],
    )
    result = (await detection.detect_components(slices_only, plan))["accelerator:intel:dra"]
    assert result.state == detection.COMPONENT_STATE_UNKNOWN


def test_crd_detection_skips_identical_bundles_and_flags_version_mismatch():
    spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Pinned Gateway API CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.6.2"),),
    )
    crd = {
        "metadata": {
            "name": "gateways.gateway.networking.k8s.io",
            "annotations": {"gateway.networking.k8s.io/bundle-version": "v1.6.2"},
        },
        "status": {"conditions": [{"type": "Established", "status": "True"}]},
    }
    inventory = detection._Inventory(runner=FakeRunner(_empty_objects(customresourcedefinitions={"items": [crd]})))
    assert asyncio_run(detection.detect_component(inventory, spec)).state == detection.COMPONENT_STATE_SKIPPED

    crd["metadata"]["annotations"]["gateway.networking.k8s.io/bundle-version"] = "v1.4.0"
    inventory = detection._Inventory(runner=FakeRunner(_empty_objects(customresourcedefinitions={"items": [crd]})))
    assert asyncio_run(detection.detect_component(inventory, spec)).state == detection.COMPONENT_STATE_VERSION_MISMATCH

    inventory = detection._Inventory(runner=FakeRunner(_empty_objects()))
    assert asyncio_run(detection.detect_component(inventory, spec)).state == detection.COMPONENT_STATE_ABSENT


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)


@pytest.mark.asyncio
async def test_gatewayclass_prefers_the_ai_gateway_when_controllers_collide():
    gatewayclasses = {
        "items": [
            {
                "metadata": {"name": "eg"},
                "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
                "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
            },
            {
                "metadata": {"name": "envoy-ai-gateway"},
                "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
                "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
            },
        ]
    }
    deployments = {
        "items": [
            _deploy("eg-controller", "envoy-gateway-system", version="v1.8.1"),
            _deploy("ai-gateway-controller", "envoy-ai-gateway-system", version="v0.7.0"),
        ]
    }
    releases = [
        {"name": "eg", "namespace": "envoy-gateway-system", "chart": "gateway-helm-1.8.1", "app_version": "v1.8.1"},
        {
            "name": "aieg",
            "namespace": "envoy-ai-gateway-system",
            "chart": "ai-gateway-helm-0.7.0",
            "app_version": "v0.7.0",
        },
    ]
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    runner = FakeRunner(_empty_objects(gatewayclasses=gatewayclasses, deployments=deployments), helm=releases)
    result = (await detection.detect_components(runner, plan))["gateway:envoy-ai-gateway"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "v0.7.0"
    assert result.namespace == "envoy-ai-gateway-system"


@pytest.mark.asyncio
async def test_istio_version_comes_from_the_pilot_image_tag():
    gatewayclasses = {
        "items": [
            {
                "metadata": {"name": "istio"},
                "spec": {"controllerName": "istio.io/gateway-controller"},
                "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
            }
        ]
    }
    deployments = {
        "items": [
            _deploy("istiod", "istio-system", version="1.29.10", labels={"app": "istiod"}),
        ]
    }
    deployments["items"][0]["spec"]["template"] = {"spec": {"containers": [{"image": "docker.io/istio/pilot:1.29.10"}]}}
    # Hide the version label so the image tag is the only source.
    deployments["items"][0]["metadata"]["labels"].pop("app.kubernetes.io/version", None)
    plan = _plan(gateway={"provider": "istio", "name": "lens-gateway"})
    runner = FakeRunner(_empty_objects(gatewayclasses=gatewayclasses, deployments=deployments), helm=[])
    result = (await detection.detect_components(runner, plan))["gateway:istio"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.version == "1.29.10"


def test_component_specs_include_crd_components_for_gateway_stack_and_lws():
    plan = _plan(
        gateway={"provider": "istio", "name": "lens-inference-gateway"},
        stack={
            "lwsEnabled": True,
            "crdsEnabled": True,
            "imagePrepullEnabled": False,
            "ippVersion": "0.3.0",
        },
    )
    specs = {spec.key: spec for spec in detection.component_specs(plan)}
    assert specs["gateway.crds"].kind == "crds"
    assert specs["stack.crds"].kind == "crds"
    assert specs["lws.crds"].kind == "crds"
    assert any(
        name == "gateways.gateway.networking.k8s.io" and version for name, version in specs["gateway.crds"].crd_versions
    )


_BASH_KUBECTL = r"""#!/usr/bin/env bash
set -euo pipefail
cmd="$*"
case "${SCENARIO:-}" in
  managed)
    case "$cmd" in
      *"get deployments -n lens-system-abc12345 -o jsonpath={range .items"*)
        printf 'lens-system-abc12345\x1flens-ipp\n' ;;
      *"get deployment lens-ipp -n lens-system-abc12345 -o jsonpath="*".metadata.labels"*)
        printf '%s' "${IPP_VERSION:-0.3.0}" ;;
      *"get deployment lens-ipp -n lens-system-abc12345 -o jsonpath="*"status.readyReplicas"*)
        printf '%s' "${IPP_READY:-1}" ;;
      *"get deployment lens-ipp -n lens-system-abc12345 -o jsonpath="*"spec.replicas"*)
        printf '1' ;;
    esac ;;
  crd)
    case "$cmd" in
      *"get crd"*"-o jsonpath="*"status.conditions"*) printf 'True' ;;
      *"get crd"*"-o jsonpath="*"bundle-version"*)
        printf '%s' "${CRD_VERSION:-v1.6.2}" ;;
      *"get crd"*"-o jsonpath="*".served"*)
        printf '%s' "${CRD_SERVED:-true}" ;;
      *"get crd"*) exit 0 ;;
    esac ;;
  matcher_template)
    case "$cmd" in
      *"get daemonsets --all-namespaces -o jsonpath="*)
        if [[ "${NO_DS:-0}" == "1" ]]; then printf ''; else
          printf 'intel-gpu-resource-driver-canary\x1fintel-gpu-resource-driver-kubelet-plugin\x1fintel-gpu-resource-driver\n'
        fi ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*metadata.labels*) printf '0.11.0' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*numberReady*) printf '1' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*desiredNumberScheduled*) printf '1' ;;
      *"get resourceslices -o jsonpath="*)
        [[ "${NO_DATA:-0}" == "1" ]] && exit 1
        printf 'gpu.intel.com\n' ;;
      *"get nodes -o jsonpath="*)
        [[ "${NO_DATA:-0}" == "1" ]] && exit 1
        printf 'map[gpu.intel.com/i915:1]\n' ;;
    esac ;;
  restart)
    case "$cmd" in
      *"get daemonsets --all-namespaces -o jsonpath="*)
        printf 'intel-gpu-resource-driver-canary\x1fintel-gpu-resource-driver-kubelet-plugin\x1fintel-gpu-resource-driver\n' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*metadata.labels*) printf '0.11.0' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*numberReady*) printf '1' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*desiredNumberScheduled*) printf '1' ;;
      *"get pods -n intel-gpu-resource-driver-canary"*)
        case "${RESTART_MODE:-old}" in
          old) printf 'POD\x1fintel-gpu-resource-driver-kubelet-plugin-abc\nCTR\x1fcontroller\x1ftrue\x1f42\x1f\x1f%s\n' "$(date -u -d '2 hours ago' +%Y-%m-%dT%H:%M:%SZ)" ;;
          crash) printf 'POD\x1fintel-gpu-resource-driver-kubelet-plugin-abc\nCTR\x1fcontroller\x1ffalse\x1f2\x1fCrashLoopBackOff\x1f\n' ;;
          recent) printf 'POD\x1fintel-gpu-resource-driver-kubelet-plugin-abc\nCTR\x1fcontroller\x1ffalse\x1f42\x1f\x1f%s\n' "$(date -u -d '5 minutes ago' +%Y-%m-%dT%H:%M:%SZ)" ;;
          multi) printf 'POD\x1fintel-gpu-resource-driver-kubelet-plugin-abc\nCTR\x1fcontroller\x1ftrue\x1f1\x1f\x1f\nCTR\x1fsidecar\x1ffalse\x1f2\x1fCrashLoopBackOff\x1f\n' ;;
          pending) printf 'POD\x1fintel-gpu-resource-driver-kubelet-plugin-pending\nPOD\x1fintel-gpu-resource-driver-kubelet-plugin-healthy\nCTR\x1fcontroller\x1ftrue\x1f1\x1f\x1f\n' ;;
        esac ;;
    esac ;;
  matcher_label)
    case "$cmd" in
      *"get daemonsets --all-namespaces -o jsonpath="*)
        printf 'intel-gpu-resource-driver-canary\x1fintel-gpu-resource-driver-kubelet-plugin\x1f0.11.0\n' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*metadata.labels*) printf '0.11.0' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*numberReady*) printf '1' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*desiredNumberScheduled*) printf '1' ;;
    esac ;;
  matcher_namespace)
    case "$cmd" in
      *"get daemonsets --all-namespaces -o jsonpath="*)
        printf 'intel-gpu-resource-driver-canary\x1fintel-gpu-resource-driver-kubelet-plugin\n' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*metadata.labels*) printf '0.11.0' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*numberReady*) printf '1' ;;
      *"get daemonset intel-gpu-resource-driver-kubelet-plugin"*desiredNumberScheduled*) printf '1' ;;
    esac ;;
  nfd)
    case "$cmd" in
      *"get daemonsets --all-namespaces -o jsonpath="*worker*)
        printf 'node-feature-discovery/node-feature-discovery-worker\n' ;;
      *"get daemonsets --all-namespaces -o jsonpath="*)
        printf 'node-feature-discovery/node-feature-discovery-worker\n' ;;
      *"get daemonset node-feature-discovery-worker"*numberReady*) printf '1' ;;
      *"get daemonset node-feature-discovery-worker"*desiredNumberScheduled*) printf '1' ;;
      *"get deployments -n node-feature-discovery -o jsonpath="*)
        printf 'node-feature-discovery-master\n' ;;
      *"get deployment node-feature-discovery-master"*readyReplicas*) printf '1' ;;
      *"get deployment node-feature-discovery-master"*spec.replicas*) printf '1' ;;
    esac ;;
  gateway_istio)
    case "$cmd" in
      *"get gatewayclasses -o jsonpath="*) printf 'istio.io/gateway-controller|istio\n' ;;
      *"get gatewayclass istio -o jsonpath="*controllerName*) printf 'istio.io/gateway-controller' ;;
      *"get gatewayclass istio -o jsonpath="*Accepted*) printf 'True' ;;
      *"get deployments,statefulsets,daemonsets --all-namespaces -o jsonpath="*)
        if [[ "${GW_WORKLOADS_RC:-0}" != "0" ]]; then
          echo "Error from server (Forbidden): forbidden" >&2
          exit 1
        fi
        printf '%s' "${GW_WORKLOADS:-}" ;;
      *"get services --all-namespaces -o jsonpath="*) printf '%s' "${GW_SERVICES:-}" ;;
      *"get deployment "*metadata.labels*|*"get statefulset "*metadata.labels*|*"get daemonset "*metadata.labels*) printf '%s' "${GW_VERSION:-}" ;;
      *"get deployment "*"containers[0].image"*|*"get statefulset "*"containers[0].image"*|*"get daemonset "*"containers[0].image"*) printf '%s' "${GW_IMAGE:-}" ;;
      *"get deployment "*readyReplicas*|*"get statefulset "*readyReplicas*|*"get daemonset "*numberReady*) printf '1' ;;
      *"get deployment "*spec.replicas*|*"get statefulset "*spec.replicas*|*"get daemonset "*desiredNumberScheduled*) printf '1' ;;
    esac ;;
  gateway)
    case "$cmd" in
      *"get gatewayclasses -o jsonpath="*)
        printf 'gateway.envoyproxy.io/gatewayclass-controller|eg\ngateway.envoyproxy.io/gatewayclass-controller|envoy-ai-gateway\n' ;;
      *"get gatewayclass envoy-ai-gateway -o jsonpath="*controllerName*)
        printf 'gateway.envoyproxy.io/gatewayclass-controller' ;;
      *"get gatewayclass envoy-ai-gateway -o jsonpath="*Accepted*)
        printf 'True' ;;
      *"get deployments,statefulsets,daemonsets --all-namespaces -o jsonpath="*)
        printf 'Deployment|envoy-gateway-system/eg-controller\nDeployment|envoy-ai-gateway-system/ai-gateway-controller\n' ;;
      *"get services --all-namespaces -o jsonpath="*) printf '' ;;
      *"get deployment ai-gateway-controller"*metadata.labels*)
        printf 'v0.7.0' ;;
      *"get deployment ai-gateway-controller"*readyReplicas*) printf '1' ;;
      *"get deployment ai-gateway-controller"*spec.replicas*) printf '1' ;;
    esac ;;
esac
"""


def _bash_detect(tmp_path, spec, scenario, env=None):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(_BASH_KUBECTL, encoding="utf-8")
    kubectl.chmod(0o755)
    lines = detection.render_admin_detection_lines([spec])
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(lines)
        + f"\nlens_detect_component {spec.key}\n"
        + 'printf "%s" "$LENS_DETECT_STATE"\n'
    )
    process_env = {
        "PATH": f"{tmp_path}:{os.environ.get('PATH', '')}",
        "SCENARIO": scenario,
        **(env or {}),
    }
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True, check=False, env=process_env)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_bash_managed_component_matches_python_states(tmp_path):
    spec = detection.DetectionSpec(
        key="ipp",
        title="IPP",
        namespace="lens-system-abc12345",
        kind="deployment",
        required_version="0.3.0",
        name_contains=("lens-ipp",),
        managed_namespace=True,
    )
    assert _bash_detect(tmp_path, spec, "managed") == detection.COMPONENT_STATE_SKIPPED
    assert _bash_detect(tmp_path, spec, "managed", {"IPP_VERSION": "0.1.0"}) == detection.COMPONENT_STATE_ABSENT
    assert _bash_detect(tmp_path, spec, "managed", {"IPP_READY": "0"}) == detection.COMPONENT_STATE_ABSENT


def test_bash_crd_detection_parses_versions_and_served_apis(tmp_path):
    spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Gateway CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.6.2"),),
        crd_served_versions=(("gateways.gateway.networking.k8s.io", "v1"),),
    )
    assert _bash_detect(tmp_path, spec, "crd") == detection.COMPONENT_STATE_SKIPPED
    assert _bash_detect(tmp_path, spec, "crd", {"CRD_VERSION": "v1.4.0"}) == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert _bash_detect(tmp_path, spec, "crd", {"CRD_SERVED": "false"}) == detection.COMPONENT_STATE_VERSION_MISMATCH


@pytest.mark.parametrize(
    ("scenario", "matcher"),
    [
        ("matcher_template", {"template_label": "app=intel-gpu-resource-driver"}),
        ("matcher_label", {"label": "app.kubernetes.io/version=0.11.0"}),
        ("matcher_namespace", {"namespace": "intel-gpu-resource-driver-canary"}),
    ],
)
def test_bash_matchers_match_the_real_intel_driver(tmp_path, scenario, matcher):
    spec = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace="lens-system-abc12345",
        kind="daemonset",
        required_version="0.11.0",
        matchers=(matcher,),
        release_names=("intel-gpu-resource-driver",),
    )
    assert _bash_detect(tmp_path, spec, scenario) == detection.COMPONENT_STATE_SKIPPED


def test_bash_driver_fallback_is_unknown_when_version_is_required(tmp_path):
    spec = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace="lens-system-abc12345",
        kind="daemonset",
        required_version="0.11.0",
        matchers=({"name_contains": "intel-gpu-resource-driver"},),
        driver="gpu.intel.com",
    )
    assert _bash_detect(tmp_path, spec, "matcher_template", {"NO_DS": "1"}) == detection.COMPONENT_STATE_UNKNOWN

    unversioned = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace="lens-system-abc12345",
        kind="daemonset",
        matchers=({"name_contains": "intel-gpu-resource-driver"},),
        driver="gpu.intel.com",
    )
    assert _bash_detect(tmp_path, unversioned, "matcher_template", {"NO_DS": "1"}) == detection.COMPONENT_STATE_SKIPPED


def test_bash_multi_container_crashloop_is_unhealthy(tmp_path):
    spec = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace="lens-system-abc12345",
        kind="daemonset",
        required_version="0.11.0",
        matchers=({"template_label": "app=intel-gpu-resource-driver"},),
    )
    assert _bash_detect(tmp_path, spec, "restart", {"RESTART_MODE": "multi"}) == detection.COMPONENT_STATE_UNHEALTHY


def test_bash_pending_pod_without_container_statuses_does_not_shift_columns(tmp_path):
    spec = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace="lens-system-abc12345",
        kind="daemonset",
        required_version="0.11.0",
        matchers=({"template_label": "app=intel-gpu-resource-driver"},),
    )
    assert _bash_detect(tmp_path, spec, "restart", {"RESTART_MODE": "pending"}) == detection.COMPONENT_STATE_SKIPPED


def test_bash_nfd_accepts_the_upstream_workload_names(tmp_path):
    spec = detection._nfd_spec(_plan(accelerators=[{"vendor": "intel", "mode": "dra"}]))
    assert _bash_detect(tmp_path, spec, "nfd") == detection.COMPONENT_STATE_SKIPPED


def test_bash_gatewayclass_uses_preferred_name_and_workload_priority(tmp_path):
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    spec = detection._gateway_specs(plan)[0]
    assert _bash_detect(tmp_path, spec, "gateway") == detection.COMPONENT_STATE_SKIPPED


def _istio_gateway_bash_spec():
    return detection._gateway_specs(_plan(gateway={"provider": "istio", "name": "lens-inference-gateway"}))[0]


def test_bash_stale_gatewayclass_fails_closed_and_names_the_override(tmp_path):
    record = _bash_detect_record(tmp_path, _istio_gateway_bash_spec(), "gateway_istio")
    assert record["state"] == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert "no istiod control plane was found in this cluster" in (record["detail"] or "")
    assert "LENS_COMPONENT_GATEWAY_ISTIO=absent" in (record["detail"] or "")
    assert record["namespace"] == "lens-system-abc12345"


def test_bash_gatewayclass_version_and_label_matching(tmp_path):
    spec = _istio_gateway_bash_spec()
    by_name = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "Deployment|istio-system/istiod|istiod|||\n", "GW_VERSION": "1.29.10"},
    )
    assert by_name["state"] == detection.COMPONENT_STATE_SKIPPED
    assert by_name["namespace"] == "istio-system"
    assert by_name["version"] == "1.29.10"

    by_app = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "Deployment|istio-system/custom-controller|istiod|||\n", "GW_VERSION": "1.29.10"},
    )
    assert by_app["state"] == detection.COMPONENT_STATE_SKIPPED

    by_rev = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "Deployment|istio-system/custom-controller||1-29-10||\n", "GW_VERSION": "1.29.10"},
    )
    assert by_rev["state"] == detection.COMPONENT_STATE_SKIPPED

    by_template_app = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "Deployment|istio-system/custom-controller|||istiod|\n", "GW_VERSION": "1.29.10"},
    )
    assert by_template_app["state"] == detection.COMPONENT_STATE_SKIPPED

    by_statefulset = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "StatefulSet|istio-system/istiod|istiod|||\n", "GW_VERSION": "1.29.10"},
    )
    assert by_statefulset["state"] == detection.COMPONENT_STATE_SKIPPED

    by_daemonset = _bash_detect_record(
        tmp_path,
        spec,
        "gateway_istio",
        {"GW_WORKLOADS": "DaemonSet|istio-system/istiod|istiod|||\n", "GW_VERSION": "1.29.10"},
    )
    assert by_daemonset["state"] == detection.COMPONENT_STATE_SKIPPED


_HELM_JSON = '[{"name":"istiod","namespace":"istio-system","chart":"istiod-1.29.10","app_version":"1.29.10"}]'


def _strict_helm(tmp_path, payload: str) -> None:
    helm = tmp_path / "helm"
    helm.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'if [[ "$1" != "list" || "$2" != "--all-namespaces" || "$3" != "-o" || "$4" != "json" || $# -ne 4 ]]; then\n'
        '  echo "unexpected helm arguments: $*" >&2\n'
        "  exit 64\n"
        "fi\n"
        f"printf '%s' {payload!r}\n",
        encoding="utf-8",
    )
    helm.chmod(0o755)


def test_bash_gatewayclass_version_falls_back_to_helm(tmp_path):
    _strict_helm(tmp_path, _HELM_JSON)
    record = _bash_detect_record(tmp_path, _istio_gateway_bash_spec(), "gateway_istio")
    assert record["state"] == detection.COMPONENT_STATE_SKIPPED
    assert record["namespace"] == "istio-system"
    assert record["version"] == "1.29.10"


def test_bash_gatewayclass_service_presence_is_fail_closed(tmp_path):
    record = _bash_detect_record(
        tmp_path,
        _istio_gateway_bash_spec(),
        "gateway_istio",
        {"GW_SERVICES": "istio-system/istiod\n"},
    )
    assert record["state"] == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert record["namespace"] == "istio-system"


def test_bash_helm_helper_splits_three_release_names_and_matches_chart(tmp_path):
    import os
    import subprocess

    _strict_helm(
        tmp_path,
        (
            '[{"name":"aieg","namespace":"other-system","chart":"aieg-0.1.0","app_version":"0.1.0"},'
            '{"name":"aieg-crd","namespace":"envoy-gateway-system","chart":"aieg-crd-0.2.0","app_version":"0.2.0"},'
            '{"name":"eg","namespace":"envoy-gateway-system","chart":"eg-1.0.0","app_version":"1.0.0"},'
            '{"name":"custom","namespace":"envoy-gateway-system","chart":"aieg-9.9.9","app_version":"9.9.9"}]'
        ),
    )
    lines = detection.render_admin_detection_lines([_istio_gateway_bash_spec()])
    start = next(index for index, line in enumerate(lines) if line.startswith("lens_helm_release_info() {"))
    end = next(index for index, line in enumerate(lines) if line.startswith("lens_control_plane_service_namespace() {"))
    script = "set -euo pipefail\n" + "\n".join(lines[start:end])
    script += "\nlens_helm_release_info 'aieg aieg-crd eg' 'envoy-gateway-system'\n"
    result = subprocess.run(
        ["bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "envoy-gateway-system|0.2.0"


def test_bash_helm_helper_matches_by_chart_name(tmp_path):
    import os
    import subprocess

    _strict_helm(
        tmp_path,
        '[{"name":"custom","namespace":"envoy-gateway-system","chart":"aieg-9.9.9","app_version":"9.9.9"}]',
    )
    lines = detection.render_admin_detection_lines([_istio_gateway_bash_spec()])
    start = next(index for index, line in enumerate(lines) if line.startswith("lens_helm_release_info() {"))
    end = next(index for index, line in enumerate(lines) if line.startswith("lens_control_plane_service_namespace() {"))
    script = "set -euo pipefail\n" + "\n".join(lines[start:end])
    script += "\nlens_helm_release_info 'aieg' 'envoy-gateway-system'\n"
    result = subprocess.run(
        ["bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "envoy-gateway-system|9.9.9"


def test_bash_gatewayclass_forbidden_deployments_stay_unknown(tmp_path):
    record = _bash_detect_record(
        tmp_path,
        _istio_gateway_bash_spec(),
        "gateway_istio",
        {"GW_WORKLOADS_RC": "1"},
    )
    assert record["state"] == detection.COMPONENT_STATE_VERSION_UNKNOWN


def test_crd_detection_requires_the_served_api_version():
    spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Gateway CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.6.2"),),
        crd_served_versions=(("gateways.gateway.networking.k8s.io", "v1"),),
    )
    crd = {
        "metadata": {
            "name": "gateways.gateway.networking.k8s.io",
            "annotations": {"gateway.networking.k8s.io/bundle-version": "v1.6.2"},
        },
        "spec": {"versions": [{"name": "v1beta1", "served": True}]},
        "status": {"conditions": [{"type": "Established", "status": "True"}]},
    }
    inventory = detection._Inventory(runner=FakeRunner(_empty_objects(customresourcedefinitions={"items": [crd]})))
    assert asyncio_run(detection.detect_component(inventory, spec)).state == (
        detection.COMPONENT_STATE_VERSION_MISMATCH
    )

    crd["spec"]["versions"] = [{"name": "v1", "served": True}]
    inventory = detection._Inventory(runner=FakeRunner(_empty_objects(customresourcedefinitions={"items": [crd]})))
    assert asyncio_run(detection.detect_component(inventory, spec)).state == detection.COMPONENT_STATE_SKIPPED


def _bash_detect_record(tmp_path, spec, scenario, env=None):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(_BASH_KUBECTL, encoding="utf-8")
    kubectl.chmod(0o755)
    lines = detection.render_admin_detection_lines([spec])
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(lines)
        + f"\nlens_detect_component {spec.key}\n"
        + 'printf "%s" "${MARKER_COMPONENT_LINES[-1]}"\n'
    )
    process_env = {
        "PATH": f"{tmp_path}:{os.environ.get('PATH', '')}",
        "SCENARIO": scenario,
        **(env or {}),
    }
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True, check=False, env=process_env)
    assert result.returncode == 0, result.stderr
    fields = result.stdout.strip().split("|")
    return {
        "state": fields[1],
        "namespace": fields[2] or None,
        "version": fields[3] or None,
        "detail": (fields[5] or None) if len(fields) > 5 else None,
        "controller_namespace": (fields[6] or None) if len(fields) > 6 else None,
    }


def _python_detect_record(spec, objects, helm=None):
    return asyncio_run(
        detection.detect_component(detection._Inventory(runner=FakeRunner(objects, helm=helm or [])), spec)
    )


def test_python_and_bash_detection_agree_on_shared_sprocean_fixtures(tmp_path):
    lens_namespace = "lens-system-abc12345"

    managed_spec = detection.DetectionSpec(
        key="ipp",
        title="IPP",
        namespace=lens_namespace,
        kind="deployment",
        required_version="0.3.0",
        name_contains=("lens-ipp",),
        managed_namespace=True,
    )
    managed_objects = _empty_objects(deployments={"items": [_deploy("lens-ipp", lens_namespace, version="0.3.0")]})
    managed_python = _python_detect_record(managed_spec, managed_objects)
    managed_bash = _bash_detect_record(tmp_path, managed_spec, "managed")
    assert (managed_bash["state"], managed_bash["namespace"], managed_bash["version"]) == (
        managed_python.state,
        managed_python.namespace,
        managed_python.version,
    )

    gateway_plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    gateway_spec = detection._gateway_specs(gateway_plan)[0]
    gateway_objects = _empty_objects(
        gatewayclasses={
            "items": [
                {
                    "metadata": {"name": "envoy-ai-gateway"},
                    "spec": {"controllerName": gateway_spec.controller_name},
                    "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                }
            ]
        },
        deployments={
            "items": [
                {
                    "metadata": {
                        "name": "eg-controller",
                        "namespace": "envoy-gateway-system",
                        "labels": {"app.kubernetes.io/version": gateway_spec.required_version or "v0.7.0"},
                    }
                },
                {
                    "metadata": {
                        "name": "ai-gateway-controller",
                        "namespace": "envoy-ai-gateway-system",
                        "labels": {"app.kubernetes.io/version": gateway_spec.required_version or "v0.7.0"},
                    }
                },
            ]
        },
    )
    gateway_python = _python_detect_record(gateway_spec, gateway_objects)
    gateway_bash = _bash_detect_record(tmp_path, gateway_spec, "gateway")
    assert gateway_bash["controller_namespace"] == gateway_python.controller_namespace == "envoy-gateway-system"
    assert gateway_bash["namespace"] == gateway_python.namespace == "envoy-ai-gateway-system"

    crd_spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Gateway CRDs",
        namespace=lens_namespace,
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.6.2"),),
        crd_served_versions=(("gateways.gateway.networking.k8s.io", "v1"),),
    )
    crd_object = {
        "metadata": {
            "name": "gateways.gateway.networking.k8s.io",
            "annotations": {"gateway.networking.k8s.io/bundle-version": "v1.6.2"},
        },
        "spec": {"versions": [{"name": "v1", "served": True}]},
        "status": {"conditions": [{"type": "Established", "status": "True"}]},
    }
    crd_python = _python_detect_record(crd_spec, _empty_objects(customresourcedefinitions={"items": [crd_object]}))
    crd_bash = _bash_detect_record(tmp_path, crd_spec, "crd")
    assert (crd_bash["state"], crd_bash["version"]) == (crd_python.state, crd_python.version)

    matcher_spec = detection.DetectionSpec(
        key="accelerator:intel:dra",
        title="Intel DRA",
        namespace=lens_namespace,
        kind="daemonset",
        required_version="0.11.0",
        matchers=({"template_label": "app=intel-gpu-resource-driver"},),
        release_names=("intel-gpu-resource-driver",),
    )
    driver_object = {
        "metadata": {
            "name": "intel-gpu-resource-driver-kubelet-plugin",
            "namespace": "intel-gpu-resource-driver-canary",
            "labels": {"app.kubernetes.io/version": "0.11.0"},
        },
        "spec": {
            "selector": {"matchLabels": {"app": "intel-gpu-resource-driver"}},
            "template": {"metadata": {"labels": {"app": "intel-gpu-resource-driver"}}},
        },
        "status": {"numberReady": 1, "desiredNumberScheduled": 1},
    }
    matcher_objects = _empty_objects(daemonsets={"items": [driver_object]})
    matcher_python = _python_detect_record(matcher_spec, matcher_objects)
    matcher_bash = _bash_detect_record(tmp_path, matcher_spec, "matcher_template")
    assert (matcher_bash["state"], matcher_bash["namespace"], matcher_bash["version"]) == (
        matcher_python.state,
        matcher_python.namespace,
        matcher_python.version,
    )

    fallback_python = _python_detect_record(
        matcher_spec,
        _empty_objects(resourceslices={"items": [{"spec": {"driver": "gpu.intel.com"}}]}),
    )
    fallback_bash = _bash_detect_record(tmp_path, matcher_spec, "matcher_template", {"NO_DS": "1"})
    assert (fallback_bash["state"], fallback_bash["namespace"]) == (
        fallback_python.state,
        fallback_python.namespace,
    )

    from datetime import UTC, datetime, timedelta

    for mode, ready, waiting, finished_delta in (
        ("old", True, None, timedelta(hours=2)),
        ("crash", False, "CrashLoopBackOff", None),
        ("recent", False, None, timedelta(minutes=5)),
    ):
        container = {
            "name": "controller",
            "restartCount": 2 if mode == "crash" else 42,
            "ready": ready,
            "state": {"waiting": {"reason": waiting}} if waiting else {"running": {}},
        }
        if finished_delta is not None:
            container["lastState"] = {"terminated": {"finishedAt": (datetime.now(UTC) - finished_delta).isoformat()}}
        restart_objects = _empty_objects(
            daemonsets={"items": [driver_object]},
            pods={
                "items": [
                    {
                        "metadata": {
                            "name": "intel-gpu-resource-driver-kubelet-plugin-abc",
                            "namespace": "intel-gpu-resource-driver-canary",
                            "labels": {"app": "intel-gpu-resource-driver"},
                        },
                        "status": {"containerStatuses": [container]},
                    }
                ]
            },
        )
        restart_python = _python_detect_record(matcher_spec, restart_objects)
        restart_bash = _bash_detect_record(tmp_path, matcher_spec, "restart", {"RESTART_MODE": mode})
        assert (restart_bash["state"], restart_bash["namespace"], restart_bash["version"]) == (
            restart_python.state,
            restart_python.namespace,
            restart_python.version,
        )

    multi_objects = _empty_objects(
        daemonsets={"items": [driver_object]},
        pods={
            "items": [
                {
                    "metadata": {
                        "name": "intel-gpu-resource-driver-kubelet-plugin-abc",
                        "namespace": "intel-gpu-resource-driver-canary",
                        "labels": {"app": "intel-gpu-resource-driver"},
                    },
                    "status": {
                        "containerStatuses": [
                            {"name": "controller", "ready": True, "restartCount": 1},
                            {
                                "name": "sidecar",
                                "ready": False,
                                "restartCount": 2,
                                "state": {"waiting": {"reason": "CrashLoopBackOff"}},
                            },
                        ]
                    },
                }
            ]
        },
    )
    multi_python = _python_detect_record(matcher_spec, multi_objects)
    multi_bash = _bash_detect_record(tmp_path, matcher_spec, "restart", {"RESTART_MODE": "multi"})
    assert (multi_bash["state"], multi_bash["namespace"], multi_bash["version"]) == (
        multi_python.state,
        multi_python.namespace,
        multi_python.version,
    )

    pending_objects = _empty_objects(
        daemonsets={"items": [driver_object]},
        pods={
            "items": [
                {
                    "metadata": {
                        "name": "intel-gpu-resource-driver-kubelet-plugin-pending",
                        "namespace": "intel-gpu-resource-driver-canary",
                        "labels": {"app": "intel-gpu-resource-driver"},
                    },
                    "status": {},
                },
                {
                    "metadata": {
                        "name": "intel-gpu-resource-driver-kubelet-plugin-healthy",
                        "namespace": "intel-gpu-resource-driver-canary",
                        "labels": {"app": "intel-gpu-resource-driver"},
                    },
                    "status": {"containerStatuses": [{"name": "controller", "ready": True, "restartCount": 1}]},
                },
            ]
        },
    )
    pending_python = _python_detect_record(matcher_spec, pending_objects)
    pending_bash = _bash_detect_record(tmp_path, matcher_spec, "restart", {"RESTART_MODE": "pending"})
    assert (pending_bash["state"], pending_bash["namespace"], pending_bash["version"]) == (
        pending_python.state,
        pending_python.namespace,
        pending_python.version,
    )

    nfd_plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    nfd_spec = detection._nfd_spec(nfd_plan)
    nfd_objects = _empty_objects(
        daemonsets={
            "items": [
                {
                    "metadata": {"name": "nfd-worker", "namespace": "node-feature-discovery"},
                    "status": {"numberReady": 1, "desiredNumberScheduled": 1},
                }
            ]
        },
        deployments={"items": [_deploy("nfd-master", "node-feature-discovery", version="0.17.1")]},
    )
    nfd_python = _python_detect_record(nfd_spec, nfd_objects)
    nfd_bash = _bash_detect_record(tmp_path, nfd_spec, "nfd")
    assert (nfd_bash["state"], nfd_bash["namespace"], nfd_bash["version"]) == (
        nfd_python.state,
        nfd_python.namespace,
        nfd_python.version,
    )

    gateway_plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    gateway_spec = detection._gateway_specs(gateway_plan)[0]
    gateway_objects = _empty_objects(
        gatewayclasses={
            "items": [
                {
                    "metadata": {"name": "eg"},
                    "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
                    "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                },
                {
                    "metadata": {"name": "envoy-ai-gateway"},
                    "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
                    "status": {"conditions": [{"type": "Accepted", "status": "True"}]},
                },
            ]
        },
        deployments={
            "items": [
                _deploy("eg-controller", "envoy-gateway-system", version="v1.8.1"),
                _deploy("ai-gateway-controller", "envoy-ai-gateway-system", version="v0.7.0"),
            ]
        },
    )
    gateway_python = _python_detect_record(gateway_spec, gateway_objects)
    gateway_bash = _bash_detect_record(tmp_path, gateway_spec, "gateway")
    assert (gateway_bash["state"], gateway_bash["namespace"], gateway_bash["version"]) == (
        gateway_python.state,
        gateway_python.namespace,
        gateway_python.version,
    )


def test_detection_payload_never_downgrades_an_installed_component():
    existing = {
        "authoritative": {
            "monitoring": {
                "namespace": "lens-system-a",
                "state": detection.COMPONENT_STATE_INSTALLED,
                "source": "lens",
            }
        }
    }
    live = detection.ComponentDetection(
        key="monitoring",
        title="Monitoring",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lens-system-a",
    )

    payload = detection.detection_payload({"monitoring": live}, "plan-hash", existing=existing)

    entry = payload["authoritative"]["monitoring"]
    assert entry["state"] == detection.COMPONENT_STATE_INSTALLED
    assert entry["source"] == "lens"


def test_merge_authoritative_results_detail_matches_the_recorded_source():
    specs = (
        detection.DetectionSpec(
            key="monitoring",
            title="Monitoring",
            namespace="lens-system-a",
            kind="monitoring",
        ),
    )
    live = {
        "monitoring": detection.ComponentDetection(
            key="monitoring",
            title="Monitoring",
            state=detection.COMPONENT_STATE_UNKNOWN,
        )
    }

    admin = detection.merge_authoritative_results(
        live,
        {"authoritative": {"monitoring": {"state": "installed", "source": "admin"}}},
        specs,
    )
    lens = detection.merge_authoritative_results(
        live,
        {"authoritative": {"monitoring": {"state": "installed", "source": "lens"}}},
        specs,
    )

    assert "administrator handoff marker" in (admin["monitoring"].detail or "")
    assert "previously recorded Lens" in (lens["monitoring"].detail or "")


def test_marker_namespace_creation_proof_is_parsed_and_persisted():
    stored = detection.merge_namespace_ownership(
        {},
        detection.read_marker_namespaces(
            {
                "namespace.lens-system-a.name": "lens-system-a",
                "namespace.lens-system-a.createdByLens": "true",
                "namespace.shared-ns.name": "shared-ns",
                "namespace.shared-ns.createdByLens": "false",
            }
        ),
    )

    assert detection.namespace_ownership(stored, "lens-system-a")["createdByLens"] is True
    assert detection.namespace_ownership(stored, "shared-ns")["createdByLens"] is False
    assert detection.namespace_ownership(stored, "missing") is None

    payload = detection.detection_payload({}, "plan-hash", existing=stored)
    assert payload["namespaces"]["lens-system-a"]["createdByLens"] is True


def test_namespace_ownership_merge_keeps_created_true_sticky():
    created = {"lens-system-a": {"createdByLens": True, "source": "lens"}}
    existing = {"lens-system-a": {"createdByLens": False, "source": "lens"}}

    assert (
        detection.merge_namespace_ownership({"namespaces": created}, existing)["namespaces"]["lens-system-a"][
            "createdByLens"
        ]
        is True
    )
    assert (
        detection.merge_namespace_ownership({"namespaces": existing}, created)["namespaces"]["lens-system-a"][
            "createdByLens"
        ]
        is True
    )


def test_image_prepull_has_detection_specs_and_operation_keys():
    from llm_d_lens.cluster.operations import build_operations

    plan = _plan(
        stack={
            "lwsEnabled": True,
            "lwsVersion": "v1.0.0",
            "ippVersion": "0.3.0",
            "imagePrepullEnabled": True,
        }
    )
    specs = {spec.key: spec for spec in detection.component_specs(plan)}
    assert specs["images.prepull"].namespace == "lens-system-abc12345"
    assert "namespace:lens-system-abc12345" in specs

    operations = {operation.id: operation for operation in build_operations(plan)}
    assert detection.operation_component_key(operations["images.prepull"]) == "images.prepull"
    assert detection.operation_component_key(operations["images.namespace"]) == "namespace:lens-system-abc12345"

    disabled = _plan()
    assert "images.prepull" not in {spec.key for spec in detection.component_specs(disabled)}


def test_reuse_plan_without_authz_or_prepull_builds_no_extra_operations():
    from llm_d_lens.cluster.operations import build_operations

    plan = _plan(
        gateway={"provider": "istio", "name": "lens-inference-gateway", "namespaceMode": "existing"},
        stack={
            "lwsEnabled": True,
            "lwsVersion": "v1.0.0",
            "ippVersion": "0.3.0",
            "imagePrepullEnabled": False,
        },
    )
    ids = {operation.id for operation in build_operations(plan)}

    assert not {"gateway.authz", "images.namespace", "images.prepull"} & ids


def test_persist_admin_namespace_ownership_records_and_keeps_creation_proof(monkeypatch):
    stored: dict = {}

    class FakeDao:
        def mutate_component_detections(self, cluster_id, mutate):
            nonlocal stored
            assert cluster_id == "abc12345"
            stored = mutate(stored)

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: FakeDao())

    detection.persist_admin_namespace_ownership(
        "abc12345",
        {
            "namespace.lens_system_a.name": "lens-system-a",
            "namespace.lens_system_a.createdByLens": "true",
        },
    )
    assert detection.namespace_ownership(stored, "lens-system-a")["createdByLens"] is True

    # Reusing the namespace writes "existing" (false); creation proof is sticky.
    detection.persist_admin_namespace_ownership(
        "abc12345",
        {
            "namespace.lens_system_a.name": "lens-system-a",
            "namespace.lens_system_a.createdByLens": "false",
        },
    )
    assert detection.namespace_ownership(stored, "lens-system-a")["createdByLens"] is True


@pytest.mark.asyncio
async def test_legacy_marker_never_persists_namespace_creation_proof(monkeypatch):
    stored: dict = {}

    class FakeDao:
        def mutate_component_detections(self, cluster_id, mutate):
            nonlocal stored
            stored = mutate(stored)

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: FakeDao())

    async def fake_detect(_runner, _plan, **_kwargs):
        return {}

    async def fake_evidence(_runner, _plan, **_kwargs):
        return (
            {"namespace.legacy-ns.name": "legacy-ns", "namespace.legacy-ns.createdByLens": "true"},
            detection.LEGACY_MARKER_SOURCE,
        )

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    monkeypatch.setattr(detection, "read_admin_evidence", fake_evidence)

    await detection.detect_components_with_admin_record_and_record(None, _plan(), cluster_id="abc12345")

    assert detection.namespace_ownership(stored, "legacy-ns") is None


@pytest.mark.asyncio
async def test_admin_record_persists_namespace_creation_proof(monkeypatch):
    stored: dict = {}

    class FakeDao:
        def mutate_component_detections(self, cluster_id, mutate):
            nonlocal stored
            stored = mutate(stored)

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: FakeDao())

    async def fake_detect(_runner, _plan, **_kwargs):
        return {}

    async def fake_evidence(_runner, _plan, **_kwargs):
        return (
            {"namespace.record-ns.name": "record-ns", "namespace.record-ns.createdByLens": "true"},
            detection.ADMIN_VERIFICATION_SOURCE,
        )

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    monkeypatch.setattr(detection, "read_admin_evidence", fake_evidence)

    await detection.detect_components_with_admin_record_and_record(None, _plan(), cluster_id="abc12345")

    assert detection.namespace_ownership(stored, "record-ns")["createdByLens"] is True


@pytest.mark.asyncio
async def test_satellite_storage_detection_accepts_recorded_adoption_aliases():
    spec = detection.DetectionSpec(
        key="storage-satellites:storage-new",
        title="Model Cache storage satellites",
        namespace="lens-system-a",
        kind="satellite-storage",
        storage_pvc_name="prism-storage-storage-old",
        storage_owner_ids=("storage-new", "storage-old"),
        storage_pool_namespaces=("lens-deploy-01", "lens-deploy-02"),
    )

    class Runner:
        def __init__(self, owner: str, *, phase: str = "Bound") -> None:
            self.owner = owner
            self.phase = phase

        async def run(self, argv, **_kwargs):
            namespace = argv[argv.index("--namespace") + 1]
            item = {
                "metadata": {
                    "name": "prism-storage-storage-old",
                    "namespace": namespace,
                    "labels": {"prism.ai/storage-volume-id": self.owner},
                },
                "status": {"phase": self.phase},
            }
            return CommandResult(tuple(argv), 0, json.dumps({"items": [item]}), "")

    reused = await detection.detect_component(
        detection._Inventory(runner=Runner("storage-old")),
        spec,
    )
    assert reused.state == detection.COMPONENT_STATE_SKIPPED

    unrelated = await detection.detect_component(
        detection._Inventory(runner=Runner("storage-other")),
        spec,
    )
    assert unrelated.state == detection.COMPONENT_STATE_ABSENT

    # A Pending satellite (for example after a Released PV) is not satisfied.
    pending = await detection.detect_component(
        detection._Inventory(runner=Runner("storage-old", phase="Pending")),
        spec,
    )
    assert pending.state == detection.COMPONENT_STATE_ABSENT


def test_satellite_storage_detection_script_requires_bound_phase():
    spec = detection.DetectionSpec(
        key="storage-satellites:storage-new",
        title="Model Cache storage satellites",
        namespace="lens-system-a",
        kind="satellite-storage",
        storage_pvc_name="prism-storage-storage-old",
        storage_owner_ids=("storage-new", "storage-old"),
        storage_pool_namespaces=("lens-deploy-01",),
    )

    script = "\n".join(detection._render_detection_function(spec))

    assert '"$phase" != "Bound"' in script
    assert "storage-satellites:storage-new" in script


def test_controller_namespace_survives_authoritative_storage_and_merge():
    result = detection.ComponentDetection(
        key="gateway:envoy-ai-gateway",
        title="Envoy AI Gateway",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="envoy-ai-gateway-system",
        controller_namespace="envoy-gateway-system",
    )
    payload = detection.detection_payload({"gateway:envoy-ai-gateway": result}, "plan-hash")
    assert payload["authoritative"]["gateway:envoy-ai-gateway"]["controllerNamespace"] == "envoy-gateway-system"

    merged = detection.merge_authoritative_results(
        {
            "gateway:envoy-ai-gateway": detection.ComponentDetection(
                key="gateway:envoy-ai-gateway",
                title="Envoy AI Gateway",
                state=detection.COMPONENT_STATE_UNKNOWN,
            )
        },
        payload,
        (
            detection.DetectionSpec(
                key="gateway:envoy-ai-gateway",
                title="Envoy AI Gateway",
                namespace="lens-system-a",
                kind="gatewayclass",
            ),
        ),
    )
    assert merged["gateway:envoy-ai-gateway"].controller_namespace == "envoy-gateway-system"

    refreshed = detection.detection_payload(
        {
            "gateway:envoy-ai-gateway": detection.ComponentDetection(
                key="gateway:envoy-ai-gateway",
                title="Envoy AI Gateway",
                state=detection.COMPONENT_STATE_SKIPPED,
                namespace="envoy-ai-gateway-system",
            )
        },
        "plan-hash",
        existing=payload,
    )
    assert refreshed["authoritative"]["gateway:envoy-ai-gateway"]["controllerNamespace"] == "envoy-gateway-system"

    marker = detection.marker_component_data({"gateway:envoy-ai-gateway": result})
    parsed = detection.read_marker_components(marker)
    assert parsed["gateway:envoy-ai-gateway"]["controllerNamespace"] == "envoy-gateway-system"


def _prometheus(namespace, name="prometheus", *, labels=None, available=1, replicas=1):
    return {
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "replicas": replicas,
            "serviceMonitorSelector": {"matchLabels": labels or {}},
            "podMonitorSelector": {"matchLabels": labels or {}},
        },
        "status": {"availableReplicas": available},
    }


def _service(name, namespace):
    return {"metadata": {"name": name, "namespace": namespace}}


def _endpoints(name, namespace):
    return {"metadata": {"name": name, "namespace": namespace}, "subsets": [{"addresses": [{"ip": "10.0.0.1"}]}]}


@pytest.mark.asyncio
async def test_monitoring_component_targets_the_independent_monitoring_namespace():
    plan = _plan(
        monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"},
    )
    specs = {spec.key: spec for spec in detection.component_specs(plan)}
    assert specs["monitoring"].namespace == "monitoring"
    assert specs["monitoring.grafana"].namespace == "grafana"


@pytest.mark.asyncio
async def test_reused_monitoring_stack_records_selector_labels_and_is_skipped():
    runner = FakeRunner(
        {
            "prometheuses": {"items": [_prometheus("monitoring", labels={"release": "monitoring"})]},
            "services": {"items": [_service("monitoring-kube-prometheus-prometheus", "monitoring")]},
            "endpoints": {"items": [_endpoints("monitoring-kube-prometheus-prometheus", "monitoring")]},
        }
    )
    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring"})
    result = (await detection.detect_components(runner, plan))["monitoring"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.metadata["monitorLabels"] == {"release": "monitoring"}
    assert result.action() == "skip"


@pytest.mark.asyncio
async def test_absent_monitoring_in_a_protected_namespace_is_a_blocking_error():
    runner = FakeRunner({"prometheuses": {"items": []}, "daemonsets": {"items": []}})
    plan = _plan(monitoring={"enabled": True, "namespace": "kube-system"})
    result = (await detection.detect_components(runner, plan))["monitoring"]
    assert result.state == detection.COMPONENT_STATE_UNHEALTHY
    assert result.is_error
    assert "protected" in (result.detail or "")


@pytest.mark.asyncio
async def test_reused_grafana_records_sidecar_dashboard_settings():
    runner = FakeRunner(
        {
            "deployments": {
                "items": [
                    {
                        **_deploy("grafana", "grafana"),
                        "spec": {
                            "replicas": 1,
                            "template": {
                                "spec": {
                                    "containers": [
                                        {
                                            "name": "grafana",
                                            "env": [
                                                {"name": "LABEL", "value": "grafana_dashboard"},
                                                {"name": "LABEL_VALUE", "value": "1"},
                                                {"name": "NAMESPACE", "value": "ALL"},
                                            ],
                                        }
                                    ]
                                }
                            },
                        },
                    }
                ]
            },
            "services": {"items": [_service("grafana", "grafana")]},
            "endpoints": {"items": [_endpoints("grafana", "grafana")]},
        }
    )
    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"})
    result = (await detection.detect_components(runner, plan))["monitoring.grafana"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.metadata["dashboardLabel"] == "grafana_dashboard"
    assert result.metadata["dashboardNamespace"] == "ALL"
    marker = detection.marker_component_data({"monitoring.grafana": result})
    parsed = detection.read_marker_components(marker)
    assert parsed["monitoring.grafana"]["metadata"]["dashboardLabel"] == "grafana_dashboard"
    assert parsed["monitoring.grafana"]["metadata"]["dashboardNamespace"] == "ALL"


def test_admin_detection_discovers_grafana_sidecar_and_prometheus_selectors():
    plan = _plan(
        monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"},
    )
    lines = "\n".join(detection.render_admin_detection_lines(detection.component_specs(plan)))
    # Grafana sidecar metadata from env/args and Prometheus selector labels.
    assert "FOLDER_ANNOTATION" in lines
    assert "dashboardLabel" in lines
    assert "serviceMonitorSelector.matchLabels" in lines
    assert "LENS_DETECT_META" in lines


def test_grafana_dashboard_metadata_ignores_datasource_sidecar():
    deployment = {
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "grafana-sc-datasources",
                            "env": [
                                {"name": "LABEL", "value": "grafana_datasource"},
                                {"name": "FOLDER", "value": "Datasources"},
                            ],
                        },
                        {
                            "name": "grafana-sc-dashboard",
                            "env": [
                                {"name": "LABEL", "value": "release"},
                                {"name": "LABEL_VALUE", "value": "monitoring"},
                                {"name": "NAMESPACE", "value": "ALL"},
                                {"name": "FOLDER", "value": "Platform"},
                                {"name": "FOLDER_ANNOTATION", "value": "grafana_folder"},
                            ],
                        },
                    ]
                }
            }
        }
    }
    metadata = detection._grafana_dashboard_metadata(deployment)
    assert metadata["dashboardLabel"] == "release"
    assert metadata["dashboardLabelValue"] == "monitoring"
    assert metadata["dashboardNamespace"] == "ALL"
    assert metadata["dashboardFolder"] == "Platform"
    assert metadata["dashboardFolderAnnotation"] == "grafana_folder"


def test_admin_bash_grafana_detection_selects_dashboard_sidecar(tmp_path):
    import subprocess

    plan = _plan(
        monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"},
    )
    specs = [spec for spec in detection.component_specs(plan) if spec.key == "monitoring.grafana"]
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *detection.render_admin_detection_lines(specs),
        "LENS_DETECT_STATE=''",
        "LENS_DETECT_META=''",
        "lens_detect_monitoring_grafana",
        'printf "STATE=%s\\nMETA=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_META"',
    ]
    script = tmp_path / "detect.sh"
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "deployments" ]]; then printf 'grafana\\n'; exit 0; fi
if [[ "$1" == "get" && "$2" == "deployment" ]]; then
  if [[ "$args" == *"status.readyReplicas"* ]]; then echo 1; exit 0; fi
  if [[ "$args" == *"spec.replicas"* ]]; then echo 1; exit 0; fi
  if [[ "$args" == *"containers[*]}"* ]]; then printf 'grafana-sc-datasources\\ngrafana-sc-dashboard\\n'; exit 0; fi
  if [[ "$args" == *"datasource"* ]]; then
    if [[ "$args" == *"env[*]}{.name}={.value}"* ]]; then
      printf 'LABEL=grafana_datasource\\nFOLDER=Datasources\\n'
    else
      printf 'LABEL\\nFOLDER\\n'
    fi
    exit 0
  fi
  if [[ "$args" == *"dashboard"* ]]; then
    if [[ "$args" == *"env[*]}{.name}={.value}"* ]]; then
      printf 'LABEL=release\\nLABEL_VALUE=monitoring\\nNAMESPACE=ALL\\nFOLDER=Platform\\nFOLDER_ANNOTATION=grafana_folder\\n'
    else
      printf 'LABEL\\nLABEL_VALUE\\nNAMESPACE\\nFOLDER\\nFOLDER_ANNOTATION\\n'
    fi
    exit 0
  fi
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "STATE=skipped-existing" in result.stdout
    assert "dashboardLabel=release" in result.stdout
    assert "dashboardLabelValue=monitoring" in result.stdout
    assert "dashboardNamespace=ALL" in result.stdout
    assert "dashboardFolder=Platform" in result.stdout
    assert "dashboardFolderAnnotation=grafana_folder" in result.stdout
    assert "grafana_datasource" not in result.stdout


def test_lens_component_installed_updates_cached_component_state(tmp_path):
    import subprocess

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *detection.render_admin_detection_lines(()),
        "LENS_COMPONENT_MONITORING='installed'",
        'lens_component_installed monitoring.grafana "" "lens-custom"',
        'printf "STATE=%s\\n" "${LENS_COMPONENT_MONITORING_GRAFANA:-missing}"',
    ]
    script = tmp_path / "installed.sh"
    script.write_text("\n".join(lines), encoding="utf-8")
    script.chmod(0o755)
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "STATE=installed" in result.stdout


def test_generated_grafana_jsonpath_is_valid_kubectl_syntax(tmp_path):
    import json
    import shutil
    import subprocess

    kubectl = shutil.which("kubectl")
    if kubectl is None:
        pytest.skip("kubectl is not available")
    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"})
    specs = [spec for spec in detection.component_specs(plan) if spec.key == "monitoring.grafana"]
    lines = detection.render_admin_detection_lines(specs)
    expression = None
    for line in lines:
        if "].env[*]}{.name}={.value}" in line and "jsonpath=" in line:
            raw = line.split('jsonpath="', 1)[1].rsplit('" 2>/dev/null', 1)[0]
            expression = raw.replace('\\"', '"').replace("$chosen", "grafana-sc-dashboard")
            break
    assert expression is not None
    fixture = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "grafana", "namespace": "grafana"},
        "spec": {
            "selector": {"matchLabels": {"app": "grafana"}},
            "template": {
                "metadata": {"labels": {"app": "grafana"}},
                "spec": {
                    "containers": [
                        {
                            "name": "grafana-sc-datasources",
                            "image": "sidecar:1",
                            "env": [{"name": "LABEL", "value": "grafana_datasource"}],
                        },
                        {
                            "name": "grafana-sc-dashboard",
                            "image": "sidecar:1",
                            "env": [
                                {"name": "LABEL", "value": "release"},
                                {"name": "LABEL_VALUE", "value": "monitoring"},
                            ],
                            "args": ["--folder=Platform"],
                        },
                    ]
                },
            },
        },
    }
    fixture_path = tmp_path / "deployment.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    # An empty kubeconfig forces kubectl to stay offline: the runner has no
    # cluster, and local commands must not fall back to localhost:8080.
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text("", encoding="utf-8")
    env = {**os.environ, "KUBECONFIG": str(kubeconfig)}
    # `create --dry-run=client` still needs API discovery to map the kind, even
    # with --validate=false. `label --local` renders the same fixture and runs
    # the same jsonpath printer without contacting a server.
    command = [kubectl, "label", "--local", "--dry-run=client", "-f", str(fixture_path), "lens-check=true"]
    result = subprocess.run(
        [*command, "-o", f"jsonpath={expression}"],
        capture_output=True,
        text=True,
        timeout=15,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "LABEL=release" in result.stdout
    assert "LABEL_VALUE=monitoring" in result.stdout
    assert "--folder=Platform" in result.stdout
    assert "grafana_datasource" not in result.stdout
    # Guard against a command that accepts the flag but never parses the
    # expression: an unclosed action must be rejected locally.
    invalid = subprocess.run(
        [*command, "-o", "jsonpath={.metadata.name"],
        capture_output=True,
        text=True,
        timeout=15,
        env=env,
    )
    assert invalid.returncode != 0
    assert "jsonpath" in invalid.stderr.lower()


def test_generated_grafana_args_jsonpath_extracts_sidecar_flags(tmp_path):
    import json
    import shutil
    import subprocess

    kubectl = shutil.which("kubectl")
    if kubectl is None:
        pytest.skip("kubectl is not available")
    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"})
    specs = [spec for spec in detection.component_specs(plan) if spec.key == "monitoring.grafana"]
    expression = None
    for line in detection.render_admin_detection_lines(specs):
        if "].env[*]}{.name}={.value}" in line and "jsonpath=" in line:
            raw = line.split('jsonpath="', 1)[1].rsplit('" 2>/dev/null', 1)[0]
            expression = raw.replace('\\"', '"').replace("$chosen", "grafana-sc-dashboard")
            break
    assert expression is not None
    fixture = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "grafana", "namespace": "monitoring"},
        "spec": {
            "selector": {"matchLabels": {"app.kubernetes.io/name": "grafana"}},
            "template": {
                "metadata": {"labels": {"app.kubernetes.io/name": "grafana"}},
                "spec": {
                    "containers": [
                        {
                            "name": "grafana-sc-datasources",
                            "image": "sidecar:1",
                            "args": ["--label=grafana_datasource", "--label-value=1"],
                        },
                        {
                            "name": "grafana-sc-dashboard",
                            "image": "sidecar:1",
                            "args": [
                                "--label=grafana_dashboard",
                                "--label-value=1",
                                "--folder=Platform",
                                "--folder-annotation=grafana_folder",
                            ],
                        },
                    ]
                },
            },
        },
    }
    # CLI-configured sidecars carry these values in args, not env; the
    # expression must emit them for the shell parser that follows.
    assert detection._grafana_dashboard_metadata(fixture) == {
        "dashboardLabel": "grafana_dashboard",
        "dashboardLabelValue": "1",
        "dashboardFolder": "Platform",
        "dashboardFolderAnnotation": "grafana_folder",
    }
    fixture_path = tmp_path / "deployment.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text("", encoding="utf-8")
    result = subprocess.run(
        [
            kubectl,
            "label",
            "--local",
            "--dry-run=client",
            "-f",
            str(fixture_path),
            "lens-check=true",
            "-o",
            f"jsonpath={expression}",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        env={**os.environ, "KUBECONFIG": str(kubeconfig)},
    )
    assert result.returncode == 0, result.stderr
    assert "--label=grafana_dashboard" in result.stdout
    assert "--label-value=1" in result.stdout
    assert "--folder=Platform" in result.stdout
    assert "--folder-annotation=grafana_folder" in result.stdout
    assert "grafana_datasource" not in result.stdout


def test_admin_bash_prometheus_detects_name_only_query_service(tmp_path):
    import subprocess

    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring"})
    specs = [spec for spec in detection.component_specs(plan) if spec.key == "monitoring"]
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *detection.render_admin_detection_lines(specs),
        "LENS_DETECT_STATE=''",
        "lens_detect_monitoring",
        'printf "STATE=%s\\nDETAIL=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_DETAIL"',
    ]
    script = tmp_path / "detect.sh"
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "prometheus" ]]; then
  if [[ "$args" == *"availableReplicas"* ]]; then echo 1; exit 0; fi
  if [[ "$args" == *"spec.replicas"* ]]; then echo 1; exit 0; fi
  echo prometheus; exit 0
fi
if [[ "$1" == "get" && "$2" == "services" ]]; then
  if [[ "$args" == *"-l operated-prometheus=true"* ]]; then exit 0; fi
  if [[ "$args" == *"-l app.kubernetes.io/name=prometheus"* ]]; then exit 0; fi
  if [[ "$args" == *"clusterIP"* ]]; then printf '10.0.0.10|kube-prometheus-stack-prometheus\\n'; exit 0; fi
  exit 0
fi
if [[ "$1" == "get" && "$2" == "endpoints" ]]; then echo 10.0.0.10; exit 0; fi
if [[ "$1" == "get" && "$2" == "-n" ]]; then exit 0; fi
if [[ "$1" == "get" ]]; then exit 0; fi
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "STATE=skipped-existing" in result.stdout


class _NamespaceOnlyRunner(FakeRunner):
    """A cluster where only namespace-scoped reads are allowed."""

    _CLUSTER_SCOPED = {"customresourcedefinitions", "gatewayclasses", "nodes", "resourceslices"}

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        resource = argv[2] if len(argv) > 2 else ""
        if "--all-namespaces" in argv or resource in self._CLUSTER_SCOPED:
            self.calls.append(argv)
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
        return await super().run(argv, timeout=timeout, input=input)


@pytest.mark.asyncio
async def test_lens_namespace_components_use_namespace_scoped_reads():
    namespace = "lens-system-abc12345"
    runner = _NamespaceOnlyRunner(
        {
            "deployments": {
                "items": [
                    _deploy("lens-ipp", namespace, version="0.3.0"),
                    _deploy("grafana", namespace),
                ]
            },
            "prometheuses": {
                "items": [
                    {
                        "metadata": {"name": "llmd-prometheus", "namespace": namespace},
                        "spec": {"replicas": 1, "serviceMonitorSelector": {"matchLabels": {"release": "llmd"}}},
                        "status": {"availableReplicas": 1},
                    }
                ]
            },
            "services": {
                "items": [
                    {
                        "metadata": {"name": "llmd-kube-prometheus-prometheus", "namespace": namespace},
                        "spec": {"clusterIP": "10.0.0.10"},
                    },
                    {
                        "metadata": {"name": "grafana", "namespace": namespace},
                        "spec": {"clusterIP": "10.0.0.11"},
                    },
                ]
            },
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "llmd-kube-prometheus-prometheus", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.10"}]}],
                    },
                    {
                        "metadata": {"name": "grafana", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.11"}]}],
                    },
                ]
            },
            "statefulsets": {"items": []},
            "pods": {"items": []},
        }
    )

    results = await detection.detect_components(runner, _plan())

    assert results["ipp"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["monitoring"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["monitoring.grafana"].state == detection.COMPONENT_STATE_SKIPPED
    # Genuinely cluster-wide components stay undetermined, with the new detail.
    for key in ("lws", "gateway.crds", "gateway:istio"):
        assert results[key].state == detection.COMPONENT_STATE_UNKNOWN
        assert results[key].detail == detection.CLUSTER_WIDE_UNKNOWN_DETAIL
    assert tuple(call for call in runner.calls if call[:3] == ["kubectl", "get", "deployments"] and namespace in call)
    assert not any(
        call[:3] == ["kubectl", "get", "prometheuses"] and "--all-namespaces" in call for call in runner.calls
    )
    assert any(call[:3] == ["kubectl", "get", "prometheuses"] and "--namespace" in call for call in runner.calls)


def test_unknown_detail_explains_what_lens_could_not_verify():
    namespace_spec = detection.DetectionSpec(
        key="namespace:lens-e2e-q",
        title="Namespace lens-e2e-q",
        namespace="lens-e2e-q",
        kind="namespace",
        managed_namespace=True,
    )
    assert detection._unknown_detail(namespace_spec, "the namespace") == (
        "Lens can't verify namespace lens-e2e-q with your kubeconfig; "
        "the administrator script creates it only if it is missing."
    )

    daemonset_spec = detection.DetectionSpec(
        key="inotify",
        title="Node inotify limit DaemonSet",
        namespace="lens-e2e-q",
        kind="daemonset",
        managed_namespace=True,
    )
    assert detection._unknown_detail(daemonset_spec, "DaemonSets") == (
        "Lens can't verify DaemonSets in namespace lens-e2e-q with your kubeconfig; "
        "the administrator script installs this component only if it is missing; "
        "existing installations are reused."
    )

    cluster_wide_spec = detection.DetectionSpec(
        key="lws",
        title="LeaderWorkerSet",
        namespace="lens-e2e-q",
        kind="deployment",
    )
    assert detection._unknown_detail(cluster_wide_spec, "Deployments") == detection.CLUSTER_WIDE_UNKNOWN_DETAIL
    assert "can't see cluster-wide components" not in detection.CLUSTER_WIDE_UNKNOWN_DETAIL


def test_lens_namespace_read_resources_are_derived_and_exclude_secrets():
    resources = detection.lens_namespace_read_resources(_plan(), "lens-system-abc12345")

    assert ("apps", "deployments") in resources
    assert ("apps", "statefulsets") in resources
    assert ("apps", "daemonsets") in resources
    assert ("", "services") in resources
    assert ("", "endpoints") in resources
    assert ("", "pods") in resources
    assert ("monitoring.coreos.com", "prometheuses") in resources
    assert ("monitoring.coreos.com", "servicemonitors") in resources
    assert ("gateway.networking.k8s.io", "gateways") in resources
    assert ("gateway.networking.k8s.io", "httproutes") in resources
    assert not any(resource == "secrets" for _group, resource in resources)


def test_lens_namespace_reads_add_monitoring_only_when_stack_is_there():
    outside = _plan(monitoring={"enabled": True, "mode": "existing", "namespace": "platform-mon"})
    resources = detection.lens_namespace_read_resources(outside, "lens-system-abc12345")

    assert ("apps", "deployments") in resources
    assert ("monitoring.coreos.com", "prometheuses") not in resources
    assert ("monitoring.coreos.com", "servicemonitors") not in resources


class _ReusedNamespaceRunner(FakeRunner):
    """A reused lens namespace readable only namespace-scoped."""

    def __init__(self, namespace: str, gateway_name: str):
        super().__init__()
        self.namespace = namespace
        self.gateway_name = gateway_name

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        self.calls.append(argv)
        resource = argv[2] if len(argv) > 2 else ""
        namespaced = "--namespace" in argv or "-n" in argv
        if resource in {"customresourcedefinitions", "gatewayclasses", "nodes", "resourceslices"} or not namespaced:
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
        if resource == "gateways":
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"name": self.gateway_name, "namespace": self.namespace},
                                "spec": {"gatewayClassName": "istio"},
                                "status": {
                                    "conditions": [
                                        {"type": "Accepted", "status": "True"},
                                        {"type": "Programmed", "status": "True"},
                                    ]
                                },
                            }
                        ]
                    }
                ),
                "",
            )
        if resource == "serviceaccount":
            return CommandResult(tuple(argv), 0, "serviceaccount/default", "")
        if resource == "daemonsets":
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"name": "lens-node-sysctl", "namespace": self.namespace},
                                "spec": {"template": {"spec": {"containers": []}}},
                                "status": {"numberReady": 1, "desiredNumberScheduled": 1},
                            }
                        ]
                    }
                ),
                "",
            )
        if resource in {"pods", "services"}:
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
        return await super().run(argv, timeout=timeout, input=input)


@pytest.mark.asyncio
async def test_reused_namespace_gateway_and_inotify_are_skipped_for_non_admin():
    import importlib

    from llm_d_lens.cluster.operations import build_operations

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    namespace = plan.lens_namespace
    gateway_name = plan.gateway.name
    runner = _ReusedNamespaceRunner(namespace, gateway_name)

    results = await detection.detect_components(runner, plan)

    assert results[f"namespace:{namespace}"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["inotify"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["gateway.manifests"].state == detection.COMPONENT_STATE_SKIPPED
    assert results["gateway:istio"].state == detection.COMPONENT_STATE_SKIPPED
    for key in ("gateway.crds", "accelerator:intel:dra", "lws.crds", "lws"):
        assert results[key].state == detection.COMPONENT_STATE_UNKNOWN

    states = {key: result.to_dict() for key, result in results.items()}
    states["ipp"] = {"state": detection.COMPONENT_STATE_SKIPPED}
    states["monitoring"] = {"state": detection.COMPONENT_STATE_SKIPPED}
    states["monitoring.grafana"] = {"state": detection.COMPONENT_STATE_SKIPPED}
    operations = build_operations(plan, cluster_id="abc12345")
    filtered = cluster_router._filter_skipped_component_operations(operations, states)
    remaining_ids = {operation.id for operation in filtered}

    assert "gateway.namespace" not in remaining_ids
    assert "gateway.manifests" not in remaining_ids
    assert "gateway.provider.0" not in remaining_ids
    assert "inotify.daemonset" not in remaining_ids
    assert "lws.namespace" not in remaining_ids
    assert {"gateway.crds", "accelerator.nfd", "lws.crds", "lws.controller"} <= remaining_ids
    for operation in filtered:
        if operation.id in {"gateway.crds", "accelerator.nfd", "lws.crds", "lws.controller"}:
            assert operation.title.startswith("Check ")
            assert "install only if missing" in operation.title


@pytest.mark.asyncio
async def test_empty_namespaced_list_does_not_prove_namespace_exists():
    import importlib

    from llm_d_lens.cluster.operations import build_operations

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            resource = argv[2] if len(argv) > 2 else ""
            if resource == "namespace":
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            if resource == "serviceaccount":
                return CommandResult(
                    tuple(argv),
                    1,
                    "",
                    'Error from server (NotFound): namespaces "gone-lens" not found',
                )
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    spec = detection.DetectionSpec(
        key="namespace:gone-lens",
        title="Namespace gone-lens",
        namespace="gone-lens",
        kind="namespace",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state in {detection.COMPONENT_STATE_ABSENT, detection.COMPONENT_STATE_UNKNOWN}
    assert result.state != detection.COMPONENT_STATE_SKIPPED

    plan = _plan(lensNamespace="gone-lens")
    operations = build_operations(plan, cluster_id="abc12345")
    filtered = cluster_router._filter_skipped_component_operations(
        operations,
        {"namespace:gone-lens": result.to_dict()},
    )
    assert "gateway.namespace" in {operation.id for operation in filtered}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "not_found_message",
    [
        'Error from server (NotFound): namespaces "lens-sdk" not found',
        "Kubernetes get failed (NotFound, HTTP 404)",
    ],
)
async def test_namespace_exists_recognizes_cli_and_sdk_not_found(not_found_message):
    class _Runner:
        def __init__(self):
            self.calls = 0

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            self.calls += 1
            return CommandResult(tuple(argv), 1, "", not_found_message)

    runner = _Runner()
    assert await detection._Inventory(runner=runner).namespace_exists("lens-sdk") is False
    assert runner.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_account_not_found",
    [
        'Error from server (NotFound): serviceaccounts "default" not found',
        "Kubernetes get failed (NotFound, HTTP 404)",
    ],
)
async def test_missing_default_serviceaccount_does_not_prove_namespace_absence(service_account_not_found):
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[2] == "namespace":
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            return CommandResult(tuple(argv), 1, "", service_account_not_found)

    assert await detection._Inventory(runner=_Runner()).namespace_exists("lens-existing") is None


@pytest.mark.asyncio
async def test_missing_namespace_with_sdk_not_found_is_absent_so_lens_creates_it():
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[2] in {"namespace", "serviceaccount"}:
                return CommandResult(tuple(argv), 1, "", "Kubernetes get failed (NotFound, HTTP 404)")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    spec = detection.DetectionSpec(
        key="namespace:lens-sdk",
        title="Namespace lens-sdk",
        namespace="lens-sdk",
        kind="namespace",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == detection.COMPONENT_STATE_ABSENT
    plan = _plan(lensNamespace="lens-sdk")
    import importlib

    from llm_d_lens.cluster.operations import build_operations

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    operations = build_operations(plan, cluster_id="abc12345")
    filtered = {
        operation.id
        for operation in cluster_router._filter_skipped_component_operations(
            operations,
            {"namespace:lens-sdk": result.to_dict()},
        )
    }
    assert "gateway.namespace" in filtered


def _gateway_object(
    *, gateway_class: str = "istio", accepted: bool = True, programmed: bool = True, owned: bool = True
):
    conditions = []
    if accepted:
        conditions.append({"type": "Accepted", "status": "True"})
    if programmed:
        conditions.append({"type": "Programmed", "status": "True"})
    metadata = {"name": "lens-gateway", "namespace": "lens-system-abc12345"}
    if owned:
        metadata["labels"] = {"app.kubernetes.io/part-of": "lens-inference-gateway"}
    return {
        "metadata": metadata,
        "spec": {"gatewayClassName": gateway_class},
        "status": {"conditions": conditions},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gateway_class", "accepted", "programmed", "expected"),
    [
        ("istio", True, True, detection.COMPONENT_STATE_SKIPPED),
        ("istio", True, False, detection.COMPONENT_STATE_ABSENT),
        ("istio", False, True, detection.COMPONENT_STATE_ABSENT),
        ("other", True, True, detection.COMPONENT_STATE_ABSENT),
    ],
)
async def test_gateway_detection_requires_expected_class_accepted_and_programmed(
    gateway_class, accepted, programmed, expected
):
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {"items": [_gateway_object(gateway_class=gateway_class, accepted=accepted, programmed=programmed)]}
                ),
                "",
            )

    spec = detection.DetectionSpec(
        key="gateway.manifests",
        title="Shared inference Gateway",
        namespace="lens-system-abc12345",
        kind="gateway",
        object_name="lens-gateway",
        preferred_name="istio",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == expected


@pytest.mark.asyncio
async def test_gateway_detection_never_rewrites_an_administrator_owned_gateway():
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {"items": [_gateway_object(gateway_class="custom", accepted=False, programmed=False, owned=False)]}
                ),
                "",
            )

    spec = detection.DetectionSpec(
        key="gateway.manifests",
        title="Shared inference Gateway",
        namespace="lens-system-abc12345",
        kind="gateway",
        object_name="lens-gateway",
        preferred_name="istio",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert "not created by Lens" in (result.detail or "")


@pytest.mark.asyncio
async def test_gateway_detection_accepts_a_custom_class_with_the_same_controller():
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "gatewayclasses"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "admin-istio"},
                                    "spec": {"controllerName": "istio.io/gateway-controller"},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] in {
                "gateways",
                "gateway",
                "gateways.gateway.networking.k8s.io",
            }:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [_gateway_object(gateway_class="admin-istio", owned=True)]}),
                    "",
                )
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    spec = detection.DetectionSpec(
        key="gateway.manifests",
        title="Shared inference Gateway",
        namespace="lens-system-abc12345",
        kind="gateway",
        object_name="lens-gateway",
        preferred_name="istio",
        controller_name="istio.io/gateway-controller",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == detection.COMPONENT_STATE_SKIPPED


@pytest.mark.asyncio
async def test_foreign_gateway_with_a_different_proven_controller_is_flagged_not_skipped():
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "gatewayclasses"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "admin-gwclass"},
                                    "spec": {"controllerName": "other.example/controller"},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] in {"gateways", "gateway"}:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [_gateway_object(gateway_class="admin-gwclass", owned=False)]}),
                    "",
                )
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    spec = detection.DetectionSpec(
        key="gateway.manifests",
        title="Shared inference Gateway",
        namespace="lens-system-abc12345",
        kind="gateway",
        object_name="lens-gateway",
        preferred_name="istio",
        controller_name="istio.io/gateway-controller",
        managed_namespace=True,
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert "leaves it untouched" in (result.detail or "")


@pytest.mark.asyncio
async def test_workload_detection_uses_api_discovery_when_the_workload_list_is_forbidden():
    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:4] == ["kubectl", "get", "--raw", "/apis"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"groups": [{"name": "leaderworkerset.x-k8s.io"}]}),
                    "",
                )
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    spec = detection.DetectionSpec(
        key="lws",
        title="LeaderWorkerSet",
        namespace="lens-system-abc12345",
        kind="deployment",
        api_group="leaderworkerset.x-k8s.io",
    )
    result = await detection.detect_component(detection._Inventory(runner=_Runner()), spec)

    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert "API group is served" in (result.detail or "")


@pytest.mark.asyncio
async def test_crd_detection_uses_api_discovery_when_the_crd_list_is_forbidden():
    class _Runner:
        def __init__(self, served):
            self.served = served

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:4] == ["kubectl", "get", "--raw", "/apis/gateway.networking.k8s.io/v1"]:
                resources = [{"name": "gateways"}] if self.served else [{"name": "httproutes"}]
                return CommandResult(tuple(argv), 0, json.dumps({"resources": resources}), "")
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Pinned Gateway API CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.0.0"),),
        crd_served_versions=(("gateways.gateway.networking.k8s.io", "v1"),),
    )
    served = await detection.detect_component(detection._Inventory(runner=_Runner(True)), spec)
    missing = await detection.detect_component(detection._Inventory(runner=_Runner(False)), spec)

    assert served.state == detection.COMPONENT_STATE_SKIPPED
    assert "API discovery proves" in (served.detail or "")
    assert missing.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_crd_api_discovery_distinguishes_not_found_from_forbidden():
    class _Runner:
        def __init__(self, raw_error: str):
            self.raw_error = raw_error

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(tuple(argv), 1, "", self.raw_error)
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    spec = detection.DetectionSpec(
        key="gateway.crds",
        title="Pinned Gateway API CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(("gateways.gateway.networking.k8s.io", "v1.0.0"),),
        crd_served_versions=(("gateways.gateway.networking.k8s.io", "v1"),),
    )
    not_found = await detection.detect_component(
        detection._Inventory(runner=_Runner("Error from server (NotFound): not found")), spec
    )
    forbidden = await detection.detect_component(
        detection._Inventory(runner=_Runner("Error from server (Forbidden): forbidden")), spec
    )

    assert not_found.state == detection.COMPONENT_STATE_ABSENT
    assert forbidden.state == detection.COMPONENT_STATE_UNKNOWN
    script = "\n".join(detection.render_admin_detection_lines([spec], cluster_id="abc12345"))
    assert "crd_raw_rc" in script
    assert "forbidden|unauthorized" in script


@pytest.mark.asyncio
async def test_gatewayclass_fallback_requires_accepted_and_programmed_gateway():
    class _Runner:
        def __init__(self, gateway):
            self.gateway = gateway

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            resource = argv[2] if len(argv) > 2 else ""
            if resource == "gatewayclasses":
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            if resource == "gateways":
                return CommandResult(tuple(argv), 0, json.dumps({"items": [self.gateway]}), "")
            return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")

    spec = detection.DetectionSpec(
        key="gateway:istio",
        title="Istio",
        namespace="lens-system-abc12345",
        kind="gatewayclass",
        controller_name="istio.io/gateway-controller",
        preferred_name="istio",
        object_name="lens-gateway",
    )
    healthy = await detection.detect_component(detection._Inventory(runner=_Runner(_gateway_object())), spec)
    unhealthy = await detection.detect_component(
        detection._Inventory(runner=_Runner(_gateway_object(gateway_class="other"))),
        spec,
    )

    assert healthy.state == detection.COMPONENT_STATE_SKIPPED
    assert unhealthy.state == detection.COMPONENT_STATE_UNKNOWN


def test_admin_detection_gateway_checks_class_and_conditions():
    script = "\n".join(detection.render_admin_detection_lines(detection.component_specs(_plan())))

    assert "spec.gatewayClassName" in script
    assert 'conditions[?(@.type=="Accepted")].status' in script
    assert 'conditions[?(@.type=="Programmed")].status' in script


def test_merge_handoff_plan_hash_records_unique_valid_hashes():
    from llm_d_lens.cluster.component_detection import merge_handoff_plan_hash

    first = "a" * 64
    second = "b" * 64
    stored = merge_handoff_plan_hash({}, first)
    stored = merge_handoff_plan_hash(stored, second)
    stored = merge_handoff_plan_hash(stored, first)
    assert stored["handoffPlanHashes"] == [first, second]
    assert merge_handoff_plan_hash(stored, "not-a-hash")["handoffPlanHashes"] == [first, second]


def _record_data_from_components(components):
    data = {}
    for key, entry in components.items():
        safe = detection._marker_key(key)
        data[f"component.{safe}.key"] = key
        data[f"component.{safe}.state"] = entry["state"]
        for field in ("namespace", "version", "requiredVersion", "controllerNamespace"):
            value = entry.get(field)
            if value:
                data[f"component.{safe}.{field}"] = value
    return data


def test_merge_admin_record_uses_real_e2e14_components():
    components = {
        "lws": {
            "key": "lws",
            "namespace": "lws-system",
            "requiredVersion": "1.0.0",
            "state": "skipped-existing",
            "version": "v1.0.0",
        },
        "lws.crds": {
            "key": "lws.crds",
            "namespace": "lens-e2e-w",
            "requiredVersion": "v1.0.0",
            "state": "skipped-existing",
        },
        "accelerator:intel:dra": {
            "key": "accelerator:intel:dra",
            "namespace": "intel-gpu-resource-driver-canary",
            "requiredVersion": "0.11.0",
            "state": "skipped-existing",
            "version": "v0.11.0",
        },
        "nfd": {
            "key": "nfd",
            "namespace": "node-feature-discovery",
            "state": "skipped-existing",
        },
        "exporter:intel_gpu": {
            "key": "exporter:intel_gpu",
            "namespace": "intel-xpumd",
            "state": "skipped-existing",
            "version": "v2.1.0",
        },
        "monitoring": {
            "key": "monitoring",
            "namespace": "monitoring",
            "state": "skipped-existing",
            "version": "v1.0.0",
        },
        "gateway.manifests": {
            "key": "gateway.manifests",
            "namespace": "lens-e2e-w",
            "state": "installed",
        },
    }
    specs = [
        detection.DetectionSpec("lws", "LeaderWorkerSet", "lens-e2e-w", "deployment", required_version="v1.0.0"),
        detection.DetectionSpec("lws.crds", "LeaderWorkerSet CRDs", "lens-e2e-w", "crds", required_version="v1.0.0"),
        detection.DetectionSpec(
            "accelerator:intel:dra", "intel dra driver", "lens-e2e-w", "daemonset", required_version="0.11.0"
        ),
        detection.DetectionSpec("nfd", "Node Feature Discovery", "lens-e2e-w", "nfd"),
        detection.DetectionSpec("exporter:intel_gpu", "Intel GPU metrics exporter", "lens-e2e-w", "daemonset"),
        detection.DetectionSpec(
            "monitoring", "Cluster monitoring stack", "monitoring", "monitoring", managed_namespace=True
        ),
        detection.DetectionSpec(
            "gateway.manifests",
            "Shared inference Gateway",
            "lens-e2e-w",
            "gateway",
            managed_namespace=True,
        ),
    ]
    unknown = {
        spec.key: detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
            required_version=spec.required_version,
        )
        for spec in specs
    }
    merged = detection.merge_admin_record_results(
        unknown,
        _record_data_from_components(components),
        specs,
    )
    for key in ("lws", "lws.crds", "accelerator:intel:dra", "exporter:intel_gpu", "nfd", "monitoring"):
        assert merged[key].state == detection.COMPONENT_STATE_SKIPPED
    # The shared Gateway manifests stay per-cluster; live detection proves them.
    assert merged["gateway.manifests"].state == detection.COMPONENT_STATE_UNKNOWN
    assert merged["lws"].namespace == "lws-system"
    assert merged["accelerator:intel:dra"].namespace == "intel-gpu-resource-driver-canary"
    assert merged["exporter:intel_gpu"].namespace == "intel-xpumd"
    assert merged["nfd"].namespace == "node-feature-discovery"
    assert merged["lws"].version == "v1.0.0"
    assert merged["lws.crds"].version is None
    # A managed (lens-namespace-scoped) component still requires its planned namespace.
    stray = dict(_record_data_from_components(components))
    stray["component.gateway.manifests.namespace"] = "other-namespace"
    merged_stray = detection.merge_admin_record_results(unknown, stray, specs)
    assert merged_stray["gateway.manifests"].state == detection.COMPONENT_STATE_UNKNOWN


def test_persist_detected_legacy_authz_ids_handles_list_and_csv(monkeypatch):
    from llm_d_lens.cluster import registry

    first = registry.create_cluster("legacy-persist-list", "", "kubeconfig: {}", draft=False)
    second = registry.create_cluster("legacy-persist-csv", "", "kubeconfig: {}", draft=False)
    ignored = registry.create_cluster("legacy-persist-ignored", "", "kubeconfig: {}", draft=False)

    detection.persist_detected_legacy_authz_ids(
        first.id,
        {
            "gateway.authz": detection.ComponentDetection(
                key="gateway.authz",
                title="authz",
                state=detection.COMPONENT_STATE_SKIPPED,
                metadata={"legacyAuthzClusterIds": ["old-a", "old-b"]},
            )
        },
    )
    detection.persist_detected_legacy_authz_ids(
        second.id,
        {
            "gateway.authz": detection.ComponentDetection(
                key="gateway.authz",
                title="authz",
                state=detection.COMPONENT_STATE_SKIPPED,
                metadata={"legacyAuthzClusterIds": "old-c, old-d"},
            )
        },
    )
    detection.persist_detected_legacy_authz_ids(
        ignored.id,
        {
            "gateway.manifests": detection.ComponentDetection(
                key="gateway.manifests",
                title="gw",
                state=detection.COMPONENT_STATE_SKIPPED,
                metadata={"legacyAuthzClusterIds": ["nope"]},
            )
        },
    )

    assert registry.legacy_authz_cluster_ids(first.id) == ("old-a", "old-b")
    assert registry.legacy_authz_cluster_ids(second.id) == ("old-c", "old-d")
    assert registry.legacy_authz_cluster_ids(ignored.id) == ()

    def boom(*_args, **_kwargs):
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(registry, "record_legacy_authz_cluster_id", boom)
    detection.persist_detected_legacy_authz_ids(
        first.id,
        {
            "gateway.authz": detection.ComponentDetection(
                key="gateway.authz",
                title="authz",
                state=detection.COMPONENT_STATE_SKIPPED,
                metadata={"legacyAuthzClusterIds": ["old-e"]},
            )
        },
    )


def test_admin_record_gateway_authz_accepts_a_deleted_legacy_cluster_id():
    from llm_d_lens.cluster import registry

    plan = _plan(gateway={"provider": "istio", "name": "lens-inference-gateway", "authzHost": "10.0.0.9"})
    spec = next(s for s in detection.component_specs(plan) if s.key == "gateway.authz")
    new = registry.create_cluster("record-authz-new", "", "kubeconfig: {}", draft=False)
    old = registry.create_cluster("record-authz-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    unknown = {
        "gateway.authz": detection.ComponentDetection(
            key="gateway.authz",
            title=spec.title,
            state=detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
        )
    }
    data = {
        "clusterId": old_id,
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "installed",
        "component.gateway.authz.clusterId": old_id,
        "component.gateway.authz.gatewayUid": "uid-1",
    }

    merged = detection.merge_admin_record_results(unknown, data, [spec], cluster_id=new.id, gateway_uid="uid-1")

    assert merged["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged["gateway.authz"].metadata["legacyAuthzClusterIds"] == [old_id]


def test_admin_record_gateway_authz_requires_a_matching_gateway_uid_and_a_dead_old_id():
    from llm_d_lens.cluster import registry

    plan = _plan(gateway={"provider": "istio", "name": "lens-inference-gateway", "authzHost": "10.0.0.9"})
    spec = next(s for s in detection.component_specs(plan) if s.key == "gateway.authz")
    new = registry.create_cluster("record-authz-new-live", "", "kubeconfig: {}", draft=False)
    live = registry.create_cluster("record-authz-live", "", "kubeconfig: {}", draft=False)
    unknown = {
        "gateway.authz": detection.ComponentDetection(
            key="gateway.authz",
            title=spec.title,
            state=detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
        )
    }
    live_data = {
        "clusterId": live.id,
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "installed",
        "component.gateway.authz.clusterId": live.id,
        "component.gateway.authz.gatewayUid": "uid-1",
    }
    no_uid_data = {
        "clusterId": "deleted-old",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "installed",
        "component.gateway.authz.clusterId": "deleted-old",
    }

    merged_live = detection.merge_admin_record_results(
        unknown, live_data, [spec], cluster_id=new.id, gateway_uid="uid-1"
    )
    merged_no_uid = detection.merge_admin_record_results(
        unknown, no_uid_data, [spec], cluster_id=new.id, gateway_uid="uid-1"
    )

    assert merged_live["gateway.authz"].state == detection.COMPONENT_STATE_UNKNOWN
    assert merged_no_uid["gateway.authz"].state == detection.COMPONENT_STATE_UNKNOWN


def test_read_record_operation_states_uses_top_level_cluster_id_only_when_entry_has_none():
    data = {
        "clusterId": "old-cluster",
        "op.gateway.authz.state": "done",
        "op.gateway.authz.gatewayUid": "uid-1",
    }
    assert detection.read_record_operation_states(data, cluster_id="new-cluster", gateway_uid="uid-1") == {
        "gateway.authz": "done"
    }
    assert detection.read_record_operation_states(data, cluster_id="new-cluster", gateway_uid="uid-2") == {}
    assert detection.read_record_operation_states(data, cluster_id="old-cluster", gateway_uid=None) == {
        "gateway.authz": "done"
    }


def test_read_record_operation_states_parses_script_entries():
    data = {
        "op.monitoring.accelerator.intel_gpu.monitor.state": "done",
        "op.monitoring.accelerator.intel_gpu.monitor.at": "2026-12-06T05:46:05Z",
        "op.accelerator.nfd.state": "skipped-existing",
        "op.bad.state": "bogus",
    }
    assert detection.read_record_operation_states(data) == {
        "monitoring.accelerator.intel_gpu.monitor": "done",
        "accelerator.nfd": "skipped-existing",
    }


def test_read_record_operation_states_ignores_another_cluster_record():
    data = {
        "clusterId": "old-cluster",
        "op.gateway.authz.state": "done",
        "op.gateway.crds.state": "done",
        "op.gateway.crds.clusterId": "old-cluster",
    }
    assert detection.read_record_operation_states(data, cluster_id="new-cluster") == {}

    data["clusterId"] = "new-cluster"
    data["op.gateway.authz.clusterId"] = "new-cluster"
    data["op.gateway.crds.clusterId"] = "new-cluster"
    assert detection.read_record_operation_states(data, cluster_id="new-cluster") == {
        "gateway.authz": "done",
        "gateway.crds": "done",
    }


def test_accelerator_monitor_spec_is_namespace_stable_and_operation_mapped():
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    specs = {spec.key: spec for spec in detection.component_specs(plan, cluster_id="abc12345")}
    monitor = specs["monitor:intel_gpu"]
    assert monitor.kind == "servicemonitor"
    assert monitor.namespace == "lens-system-abc12345"
    assert monitor.names == ("lens-intel-gpu-exporter-monitor",)
    operation = SimpleNamespace(id="monitoring.accelerator.intel_gpu.monitor")
    assert detection.operation_component_key(operation) == "monitor:intel_gpu"


@pytest.mark.asyncio
async def test_accelerator_monitor_is_detected_when_readable():
    plan = _plan(accelerators=[{"vendor": "intel", "mode": "dra"}])
    present = FakeRunner(
        {
            "servicemonitors.monitoring.coreos.com": {
                "items": [
                    {
                        "metadata": {
                            "name": "lens-intel-gpu-exporter-monitor",
                            "namespace": "lens-system-abc12345",
                        }
                    }
                ]
            }
        }
    )
    results = await detection.detect_components(present, plan, cluster_id="abc12345")
    assert results["monitor:intel_gpu"].state == detection.COMPONENT_STATE_SKIPPED

    absent = FakeRunner({"servicemonitors.monitoring.coreos.com": {"items": []}})
    results = await detection.detect_components(absent, plan, cluster_id="abc12345")
    assert results["monitor:intel_gpu"].state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_persist_admin_record_writes_when_detection_is_fully_visible(monkeypatch):
    plan = _plan()

    async def fake_detect(_runner, _plan, *, cluster_id=None):
        return {
            "gateway.crds": detection.ComponentDetection(
                key="gateway.crds", title="Pinned Gateway API CRDs", state=detection.COMPONENT_STATE_SKIPPED
            )
        }

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    runner = FakeRunner()

    await detection.detect_components_with_admin_record_and_record(
        runner, plan, plan_hash="h" * 64, cluster_id="abc12345", persist_record=True
    )

    assert any(call[:2] == ["kubectl", "apply"] for call in runner.calls)


@pytest.mark.asyncio
async def test_persist_admin_record_skips_an_unknown_detection(monkeypatch):
    plan = _plan()

    async def fake_detect(_runner, _plan, *, cluster_id=None):
        return {
            "gateway.crds": detection.ComponentDetection(
                key="gateway.crds", title="Pinned Gateway API CRDs", state=detection.COMPONENT_STATE_UNKNOWN
            )
        }

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    runner = FakeRunner()

    await detection.detect_components_with_admin_record_and_record(
        runner, plan, plan_hash="h" * 64, cluster_id="abc12345", persist_record=True
    )

    assert not any(call[:2] == ["kubectl", "apply"] for call in runner.calls)


def test_gateway_authz_spec_is_detected_live_for_a_configured_authz():
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    specs = {spec.key: spec for spec in detection.component_specs(plan)}

    authz = specs["gateway.authz"]
    assert authz.kind == "authz"
    assert authz.namespace == plan.lens_namespace
    assert authz.api_group == "networking.istio.io"
    assert authz.preferred_name == "lens-inference-gateway-authz"
    assert authz.service_name_contains == ("lens-authz",)
    reads = detection.lens_namespace_read_resources(plan, plan.lens_namespace)
    assert ("networking.istio.io", "envoyfilters") in reads
    assert ("networking.istio.io", "destinationrules") in reads


@pytest.mark.asyncio
async def test_authz_detection_requires_record_when_the_policy_is_forbidden():
    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    spec = next(item for item in detection.component_specs(plan) if item.key == "gateway.authz")
    runner = FakeRunner(
        {
            "services": {
                "items": [
                    {"metadata": {"name": "lens-authz", "namespace": namespace}},
                ]
            },
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8081}]}],
                    }
                ]
            },
        },
        forbidden={"envoyfilters.networking.istio.io"},
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_UNKNOWN
    assert "not readable" in (result.detail or "")


def _authz_policy(
    path: str,
    *,
    name: str = "lens-inference-gateway-authz",
    gateway_name: str | None = None,
) -> dict:
    policy = {
        "apiVersion": "networking.istio.io/v1alpha3",
        "kind": "EnvoyFilter",
        "metadata": {"name": name, "namespace": "lens-system-abc12345"},
        "spec": {
            "configPatches": [
                {
                    "patch": {
                        "value": {
                            "typed_config": {
                                "http_service": {"path_prefix": path},
                            }
                        }
                    }
                }
            ]
        },
    }
    if gateway_name:
        policy["spec"]["workloadSelector"] = {"labels": {"gateway.networking.k8s.io/gateway-name": gateway_name}}
    return policy


@pytest.mark.parametrize(
    ("policy_path", "policy_exists", "expected_state", "expected_detail"),
    [
        (
            "/api/v1/internal/model-gateway/authorize/cluster/old-cluster",
            "1",
            "absent",
            "does not target this Lens cluster record",
        ),
        (
            "/api/v1/internal/model-gateway/authorize/cluster/new-cluster",
            "1",
            "skipped-existing",
            "is reused",
        ),
        ("", "0", "absent", ""),
    ],
)
def test_admin_bash_authz_detection_matches_the_live_cluster_id(
    tmp_path, policy_path, policy_exists, expected_state, expected_detail
):
    import subprocess

    spec = detection.DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace="lens-system-new",
        kind="authz",
        api_group="networking.istio.io",
        names=("envoyfilters", "destinationrules"),
        preferred_name="lens-inference-gateway-authz",
        service_name_contains=("lens-authz",),
        managed_namespace=True,
    )
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'CLUSTER_ID="new-cluster"',
        *detection.render_admin_detection_lines([spec], cluster_id="new-cluster"),
        "lens_detect_gateway_authz",
        'printf "STATE=%s\\nDETAIL=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_DETAIL"',
    ]
    script = tmp_path / "detect-authz.sh"
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "envoyfilters.networking.istio.io" ]]; then
  if [[ "$args" == *"http_service.path_prefix"* ]]; then printf '%s\\n' "$POLICY_PATH"; exit 0; fi
  if [[ "$POLICY_EXISTS" == "1" ]]; then printf 'lens-inference-gateway-authz\\n'; fi
  exit 0
fi
if [[ "$1" == "get" && "$2" == "services" ]]; then printf 'lens-authz\\n'; exit 0; fi
exit 1
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)

    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "POLICY_PATH": policy_path,
            "POLICY_EXISTS": policy_exists,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert f"STATE={expected_state}" in result.stdout
    if expected_detail:
        assert expected_detail in result.stdout
    else:
        assert "DETAIL=\n" in result.stdout


def test_admin_bash_authz_detection_accepts_a_planned_legacy_alias(tmp_path):
    spec = detection.DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace="lens-system-new",
        kind="authz",
        api_group="networking.istio.io",
        names=("envoyfilters", "destinationrules"),
        preferred_name="lens-inference-gateway-authz",
        service_name_contains=("lens-authz",),
        legacy_cluster_ids=("old-cluster", "older-cluster"),
        managed_namespace=True,
    )
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'CLUSTER_ID="new-cluster"',
        *detection.render_admin_detection_lines([spec], cluster_id="new-cluster"),
        "lens_detect_gateway_authz",
        'printf "STATE=%s\\nDETAIL=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_DETAIL"',
    ]
    script = tmp_path / "detect-authz-alias.sh"
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "envoyfilters.networking.istio.io" ]]; then
  if [[ "$args" == *"http_service.path_prefix"* ]]; then
    printf '%s\\n' "/api/v1/internal/model-gateway/authorize/cluster/older-cluster"
    exit 0
  fi
  printf 'lens-inference-gateway-authz\\n'
  exit 0
fi
if [[ "$1" == "get" && "$2" == "services" ]]; then printf 'lens-authz\\n'; exit 0; fi
exit 1
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)

    result = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "STATE=skipped-existing" in result.stdout


@pytest.mark.asyncio
async def test_satellite_storage_detection_reports_missing_and_unreadable_pool_namespaces():
    spec = detection.DetectionSpec(
        key="storage-satellites:storage-x",
        title="Model Cache storage satellites",
        namespace="lens-system",
        kind="satellite-storage",
        storage_pvc_name="prism-storage-storage-x",
        storage_owner_ids=("storage-x",),
        storage_pool_namespaces=("lens-deploy-01", "lens-deploy-02"),
    )

    def _bound(namespace: str) -> dict:
        return {
            "items": [
                {
                    "metadata": {
                        "name": "prism-storage-storage-x",
                        "namespace": namespace,
                        "labels": {"prism.ai/storage-volume-id": "storage-x"},
                    },
                    "status": {"phase": "Bound"},
                }
            ]
        }

    class _Runner:
        def __init__(self, *, missing_pool: str | None = None, forbidden_pool: str | None = None):
            self.missing_pool = missing_pool
            self.forbidden_pool = forbidden_pool

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            namespace = argv[argv.index("--namespace") + 1]
            if namespace == self.forbidden_pool:
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            if namespace == self.missing_pool:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            return CommandResult(tuple(argv), 0, json.dumps(_bound(namespace)), "")

    missing = await detection.detect_component(detection._Inventory(_Runner(missing_pool="lens-deploy-02")), spec)
    unreadable = await detection.detect_component(detection._Inventory(_Runner(forbidden_pool="lens-deploy-02")), spec)

    assert missing.state == detection.COMPONENT_STATE_ABSENT
    assert unreadable.state == detection.COMPONENT_STATE_UNKNOWN


def test_admin_bash_authz_detection_accepts_the_live_gateway_uid(tmp_path):
    spec = detection.DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace="lens-system-new",
        kind="authz",
        api_group="networking.istio.io",
        names=("envoyfilters", "destinationrules"),
        preferred_name="lens-inference-gateway-authz",
        object_name="lens-inference-gateway",
        service_name_contains=("lens-authz",),
        managed_namespace=True,
    )
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'CLUSTER_ID="new-cluster"',
        *detection.render_admin_detection_lines([spec], cluster_id="new-cluster"),
        "lens_detect_gateway_authz",
        'printf "STATE=%s\\nDETAIL=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_DETAIL"',
    ]
    script = tmp_path / "detect-authz-uid.sh"
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "gateway" ]]; then printf 'live-uid\\n'; exit 0; fi
if [[ "$1" == "get" && "$2" == "envoyfilters.networking.istio.io" ]]; then
  if [[ "$args" == *"http_service.path_prefix"* ]]; then
    printf '%s\\n' "/api/v1/internal/model-gateway/authorize/gateway/live-uid"
    exit 0
  fi
  printf 'lens-inference-gateway-authz\\n'
  exit 0
fi
if [[ "$1" == "get" && "$2" == "services" ]]; then printf 'lens-authz\\n'; exit 0; fi
exit 1
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)

    result = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "STATE=skipped-existing" in result.stdout


@pytest.mark.asyncio
async def test_authz_detection_accepts_a_gateway_uid_path_for_a_new_record():
    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    spec = next(item for item in detection.component_specs(plan) if item.key == "gateway.authz")
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy("/api/v1/internal/model-gateway/authorize/gateway/gw-uid-1"),
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8081}]}],
                    }
                ]
            },
        }
    )

    result = await detection.detect_component(
        detection._Inventory(runner),
        spec,
        cluster_id="new-cluster",
        gateway_uid="gw-uid-1",
    )

    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.metadata["gatewayUid"] == "gw-uid-1"


@pytest.mark.asyncio
async def test_authz_detection_uses_the_live_gateway_uid_for_a_draft():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    draft = registry.create_cluster("legacy-authz-draft", "", "kubeconfig: {}", draft=True)
    live_uid = "11111111-1111-1111-1111-111111111111"

    class _Runner(FakeRunner):
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "gateway"] and "jsonpath={.metadata.uid}" in argv:
                return CommandResult(tuple(argv), 0, live_uid, "")
            return await super().run(argv, timeout=timeout, input=input)

    runner = _Runner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy(
                        f"/api/v1/internal/model-gateway/authorize/gateway/{live_uid}",
                        gateway_name="lens-inference-gateway",
                    )
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                    }
                ]
            },
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=draft.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    # A draft never persists the UID; completion records it.
    assert registry.gateway_uid_for_cluster(draft.id) is None


@pytest.mark.asyncio
async def test_authz_detection_rejects_a_live_gateway_uid_owned_by_another_record():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    draft = registry.create_cluster("legacy-authz-draft-conflict", "", "kubeconfig: {}", draft=True)
    owner = registry.create_cluster("legacy-authz-owner", "", "kubeconfig: {}", draft=False)
    live_uid = "22222222-2222-2222-2222-222222222222"
    registry.record_gateway_uid(owner.id, live_uid)
    registry.invalidate_gateway_uid_index()

    class _Runner(FakeRunner):
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "gateway"] and "jsonpath={.metadata.uid}" in argv:
                return CommandResult(tuple(argv), 0, live_uid, "")
            return await super().run(argv, timeout=timeout, input=input)

    runner = _Runner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy(
                        f"/api/v1/internal/model-gateway/authorize/gateway/{live_uid}",
                        gateway_name="lens-inference-gateway",
                    )
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                    }
                ]
            },
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=draft.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_unreadable_uid_policy_is_proven_by_the_admin_record_for_a_draft():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    draft = registry.create_cluster("legacy-authz-record-draft", "", "kubeconfig: {}", draft=True)
    old = registry.create_cluster("legacy-authz-record-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    live_uid = "33333333-3333-3333-3333-333333333333"
    record = {
        "clusterId": old_id,
        "completedAt": "2026-01-01T00:00:00Z",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "installed",
        "component.gateway.authz.clusterId": old_id,
        "component.gateway.authz.gatewayUid": live_uid,
    }

    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "gateway"] and "jsonpath={.metadata.uid}" in argv:
                return CommandResult(tuple(argv), 0, live_uid, "")
            if argv[:3] == ["kubectl", "get", "envoyfilters.networking.istio.io"]:
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "lens-authz", "namespace": namespace},
                                    "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "configmap"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    results, _evidence = await detection.detect_components_with_admin_record_and_record(
        _Runner(), plan, cluster_id=draft.id, persist_record=False
    )

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    assert old_id in (results["gateway.authz"].metadata or {}).get("legacyAuthzClusterIds", [])


@pytest.mark.asyncio
async def test_authz_detection_accepts_a_legacy_cluster_path_for_a_deleted_record():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    new = registry.create_cluster("legacy-authz-new", "", "kubeconfig: {}", draft=False)
    old = registry.create_cluster("legacy-authz-old", "", "kubeconfig: {}", draft=False)
    old_id = old.id
    registry.delete_cluster(old_id)
    registry.invalidate_legacy_authz_index()

    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy(
                        f"/api/v1/internal/model-gateway/authorize/cluster/{old_id}",
                        gateway_name="lens-inference-gateway",
                    )
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                    }
                ]
            },
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=new.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    assert old_id in (results["gateway.authz"].metadata or {}).get("legacyAuthzClusterIds", [])
    assert registry.legacy_authz_cluster_ids(new.id) == (old_id,)


@pytest.mark.asyncio
async def test_authz_detection_rejects_an_alias_owned_by_another_record():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    new = registry.create_cluster("legacy-authz-new-owned", "", "kubeconfig: {}", draft=False)
    owner = registry.create_cluster("legacy-authz-alias-owner", "", "kubeconfig: {}", draft=False)
    registry.record_legacy_authz_cluster_id(owner.id, "claimed-id")
    registry.invalidate_legacy_authz_index()

    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy(
                        "/api/v1/internal/model-gateway/authorize/cluster/claimed-id",
                        gateway_name="lens-inference-gateway",
                    )
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                    }
                ]
            },
        }
    )

    results = await detection.detect_component(
        detection._Inventory(runner),
        next(s for s in detection.component_specs(plan, cluster_id=new.id) if s.key == "gateway.authz"),
        cluster_id=new.id,
    )

    assert results.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_authz_detection_rejects_a_live_or_untargeted_legacy_path():
    from llm_d_lens.cluster import registry

    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    new = registry.create_cluster("legacy-authz-new-live", "", "kubeconfig: {}", draft=False)
    live = registry.create_cluster("legacy-authz-live", "", "kubeconfig: {}", draft=False)

    def _runner(policy: dict) -> FakeRunner:
        return FakeRunner(
            {
                "envoyfilters.networking.istio.io": {"items": [policy]},
                "destinationrules.networking.istio.io": {"items": []},
                "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
                "endpoints": {
                    "items": [
                        {
                            "metadata": {"name": "lens-authz", "namespace": namespace},
                            "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8084}]}],
                        }
                    ]
                },
            }
        )

    live_result = await detection.detect_component(
        detection._Inventory(
            _runner(
                _authz_policy(
                    f"/api/v1/internal/model-gateway/authorize/cluster/{live.id}",
                    gateway_name="lens-inference-gateway",
                )
            )
        ),
        next(s for s in detection.component_specs(plan, cluster_id=new.id) if s.key == "gateway.authz"),
        cluster_id=new.id,
    )
    untargeted = await detection.detect_component(
        detection._Inventory(
            _runner(
                _authz_policy(
                    "/api/v1/internal/model-gateway/authorize/cluster/gone-id",
                )
            )
        ),
        next(s for s in detection.component_specs(plan, cluster_id=new.id) if s.key == "gateway.authz"),
        cluster_id=new.id,
    )

    assert live_result.state == detection.COMPONENT_STATE_ABSENT
    assert untargeted.state == detection.COMPONENT_STATE_ABSENT
    assert registry.legacy_authz_cluster_ids(new.id) == ()


@pytest.mark.asyncio
async def test_authz_detection_rejects_a_policy_for_another_cluster():
    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    spec = next(item for item in detection.component_specs(plan) if item.key == "gateway.authz")
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy("/api/v1/internal/model-gateway/authorize/cluster/old-cluster"),
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8081}]}],
                    }
                ]
            },
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "does not target this Lens cluster record" in (result.detail or "")


@pytest.mark.asyncio
async def test_authz_detection_reuses_a_policy_for_the_current_cluster():
    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    spec = next(item for item in detection.component_specs(plan) if item.key == "gateway.authz")
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [
                    _authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345"),
                ]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [{"metadata": {"name": "lens-authz", "namespace": namespace}}]},
            "endpoints": {
                "items": [
                    {
                        "metadata": {"name": "lens-authz", "namespace": namespace},
                        "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8081}]}],
                    }
                ]
            },
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_SKIPPED


def test_authz_record_proof_is_scoped_to_the_cluster_that_wrote_it():
    spec = detection.DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace="lens-system-abc12345",
        kind="authz",
        api_group="networking.istio.io",
        names=("envoyfilters",),
        preferred_name="lens-inference-gateway-authz",
        managed_namespace=True,
    )
    unknown = {
        "gateway.authz": detection.ComponentDetection(
            key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN
        )
    }

    def record(cluster_id: str) -> dict:
        return {
            "clusterId": cluster_id,
            "completedAt": "2026-02-01T00:00:00Z",
            "component.gateway.authz.key": "gateway.authz",
            "component.gateway.authz.state": "skipped-existing",
            "component.gateway.authz.namespace": "lens-system-abc12345",
            "component.gateway.authz.clusterId": cluster_id,
        }

    same = detection.merge_admin_record_results(unknown, record("abc12345"), [spec], cluster_id="abc12345")
    other = detection.merge_admin_record_results(unknown, record("old-cluster"), [spec], cluster_id="abc12345")
    legacy = detection.merge_admin_record_results(
        unknown,
        {k: v for k, v in record("abc12345").items() if k != "component.gateway.authz.clusterId"},
        [spec],
        cluster_id="abc12345",
    )

    assert same["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    assert other["gateway.authz"].state == detection.COMPONENT_STATE_UNKNOWN
    # Legacy entries written before the per-component cluster id are not trusted.
    assert legacy["gateway.authz"].state == detection.COMPONENT_STATE_UNKNOWN


def test_admin_verification_data_records_the_authz_cluster_id():
    result = detection.ComponentDetection(
        key="gateway.authz",
        title="Gateway ext_authz",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lens-system-abc12345",
    )

    data = detection.admin_verification_data(
        {"gateway.authz": result},
        plan_hash="hash",
        cluster_id="abc12345",
    )

    assert data["component.gateway.authz.clusterId"] == "abc12345"
    assert data["clusterId"] == "abc12345"


def test_cluster_wide_components_stay_valid_across_cluster_records():
    specs = [
        detection.DetectionSpec("gateway.crds", "Gateway CRDs", "lens-system-abc12345", "crds"),
        detection.DetectionSpec(
            "gateway.authz",
            "Gateway ext_authz",
            "lens-system-abc12345",
            "authz",
            api_group="networking.istio.io",
            names=("envoyfilters",),
            preferred_name="lens-inference-gateway-authz",
            managed_namespace=True,
        ),
    ]
    unknown = {
        spec.key: detection.ComponentDetection(key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN)
        for spec in specs
    }
    data = {
        "clusterId": "old-cluster",
        "completedAt": "2026-02-01T00:00:00Z",
        "component.gateway.crds.key": "gateway.crds",
        "component.gateway.crds.state": "skipped-existing",
        "component.gateway.crds.namespace": "lens-system-abc12345",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "skipped-existing",
        "component.gateway.authz.namespace": "lens-system-abc12345",
        "component.gateway.authz.clusterId": "old-cluster",
    }

    merged = detection.merge_admin_record_results(unknown, data, specs, cluster_id="abc12345")

    assert merged["gateway.crds"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged["gateway.authz"].state == detection.COMPONENT_STATE_UNKNOWN


@pytest.mark.asyncio
async def test_legacy_marker_matching_ignores_other_namespaces_and_picks_newest():
    lens_namespace = "lens-system-josh-1"

    def _marker(name, completed_at, namespace):
        return {
            "metadata": {"name": name},
            "data": {
                "status": "complete",
                "completedAt": completed_at,
                f"namespace.{namespace.replace('-', '_')}.name": namespace,
                "component.gateway.crds.key": "gateway.crds",
                "component.gateway.crds.namespace": namespace,
                "component.gateway.crds.state": "skipped-existing",
            },
        }

    runner = FakeRunner(
        {
            "configmaps": {
                "items": [
                    _marker("lens-admin-handoff-older", "2026-01-01T00:00:00Z", "lens-other"),
                    _marker("lens-admin-handoff-newer", "2026-02-01T00:00:00Z", lens_namespace),
                ]
            }
        }
    )

    marker = await detection.read_legacy_handoff_marker(
        runner,
        lens_namespace=lens_namespace,
        namespaces=["lens-edit"],
    )

    assert marker is not None
    assert marker["completedAt"] == "2026-02-01T00:00:00Z"

    mismatched = await detection.read_legacy_handoff_marker(
        runner,
        lens_namespace="lens-system-absent",
        namespaces=["lens-edit"],
    )
    assert mismatched is None


def test_legacy_marker_source_metadata_and_allowlist():
    specs = [
        detection.DetectionSpec("gateway.crds", "Gateway CRDs", "lens-ns", "crds"),
        detection.DetectionSpec("gateway.manifests", "Gateway", "lens-ns", "gateway", managed_namespace=True),
    ]
    unknown = {
        spec.key: detection.ComponentDetection(key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN)
        for spec in specs
    }
    data = {
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
        "component.gateway.crds.key": "gateway.crds",
        "component.gateway.crds.state": "skipped-existing",
        "component.gateway.crds.namespace": "lens-ns",
        "component.gateway.manifests.key": "gateway.manifests",
        "component.gateway.manifests.state": "skipped-existing",
        "component.gateway.manifests.namespace": "lens-ns",
    }

    merged = detection.merge_admin_record_results(unknown, data, specs, source=detection.LEGACY_MARKER_SOURCE)

    assert merged["gateway.crds"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged["gateway.crds"].metadata["source"] == detection.LEGACY_MARKER_SOURCE
    assert "earlier admin handoff" in (merged["gateway.crds"].detail or "")
    # Per-cluster Gateway manifests are excluded from record/marker proof.
    assert merged["gateway.manifests"].state == detection.COMPONENT_STATE_UNKNOWN


def test_record_provable_components_allow_the_exporter_but_not_its_monitor():
    assert detection.record_component_allowed("exporter:intel_gpu")
    assert not detection.record_component_allowed("monitor:intel_gpu")
    assert detection.record_component_allowed("gateway.authz")
    assert detection.record_component_cluster_scoped("gateway.authz")
    assert not detection.record_component_cluster_scoped("gateway.crds")


@pytest.mark.asyncio
async def test_fresh_component_detections_records_the_filtered_cluster_id(monkeypatch):
    import importlib
    from types import SimpleNamespace

    from llm_d_lens.cluster import registry
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")
    cluster = SimpleNamespace(id="cluster-current")
    state = SimpleNamespace(
        plan_hash="plan-hash",
        plan=SimpleNamespace(handoff=SimpleNamespace(namespace="lens-edit")),
    )
    record = {
        "clusterId": "record-other",
        "op.gateway.crds.state": "done",
        "op.gateway.crds.clusterId": "record-other",
    }

    async def fake_detect(*_args, **_kwargs):
        return {}, record

    monkeypatch.setattr(detection, "fresh_components", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(detection, "detect_components_with_admin_record_and_record", fake_detect)
    monkeypatch.setattr(detection, "detection_payload", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    stored: dict = {}

    monkeypatch.setattr(ClusterDao, "get_component_detections", lambda self, _cid: {})

    def mutate(_self, _cid, mutator):
        updated = mutator({})
        stored.update(updated)
        return updated

    monkeypatch.setattr(ClusterDao, "mutate_component_detections", mutate)

    await cluster_router._fresh_component_detections(cluster, state, runner=object())

    assert stored["recordClusterId"] == cluster.id
    assert stored["recordOperationStates"] == {}


def test_admin_detection_bash_uses_bash32_safe_empty_array_expansions(tmp_path):
    import re

    specs = (
        detection.DetectionSpec(
            key="storage.satellites",
            title="Satellite storage",
            namespace="lens-ns",
            kind="satellite-storage",
            storage_pvc_name="model-cache",
            storage_owner_ids=(),
            storage_pool_namespaces=("pool-a",),
        ),
        detection.DetectionSpec(
            key="monitoring.grafana",
            title="Grafana",
            namespace="monitoring",
            kind="grafana",
        ),
    )
    rendered = detection.render_admin_detection_lines(specs)
    text = "\n".join(rendered)
    array_expansion = re.compile(r"\$\{!?[A-Za-z_][A-Za-z0-9_]*\[[@*]\]\}")
    guarded_expansion = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\+"\$\{\1\[@\]\}"\}')

    def _uncovered(value: str) -> list[str]:
        guards = [match.span() for match in guarded_expansion.finditer(value)]
        return [
            match.group(0)
            for match in array_expansion.finditer(value)
            if not any(start < match.start() and match.end() <= end for start, end in guards)
        ]

    assert _uncovered(text) == []
    # Negative case: a bare expansion is still caught, the guarded form is accepted.
    assert _uncovered('echo "${values[@]}"') == ["${values[@]}"]
    assert _uncovered('${values[@]+"${values[@]}"}') == []

    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
case "$1 $2" in
  "get namespace") exit 0 ;;
  "get pvc") printf 'unexpected|Pending\\n' ;;
esac
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(rendered)
        + "\n"
        + "lens_component_installed cold-key 1.0.0 lens-ns\n"
        + 'printf "after_installed=%s\\n" "${MARKER_COMPONENT_LINES[0]}"\n'
        + "MARKER_COMPONENT_LINES=()\n"
        + "lens_detect_component storage.satellites\n"
        + 'printf "sat_state=%s\\n" "$LENS_DETECT_STATE"\n'
        + 'printf "sat_line=%s\\n" "${MARKER_COMPONENT_LINES[0]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert "after_installed=cold-key|installed|lens-ns|1.0.0|1.0.0||||" in result.stdout
    assert "sat_state=absent" in result.stdout
    assert "sat_line=storage.satellites|absent|lens-ns|" in result.stdout


def test_admin_detection_gateway_authz_preserves_legacy_ids_with_gateway_uid(tmp_path):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
case "$1 $2" in
  "get envoyfilters.networking.istio.io")
    if [[ "$3" == "lens-gw-authz" ]]; then
      printf '/ext-authz/cluster/old-cluster-1\\n'
    else
      printf 'lens-gw-authz\\n'
    fi ;;
  "get services")
    printf 'lens-authz\\n' ;;
  "get gateway")
    printf 'gw-uid-999' ;;
esac
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    spec = detection.DetectionSpec(
        key="gateway.authz",
        title="Gateway ext_authz",
        namespace="lens-ns",
        kind="authz",
        api_group="networking.istio.io",
        names=("envoyfilters",),
        preferred_name="lens-gw-authz",
        object_name="lens-gw",
        service_name_contains=("lens-authz",),
        legacy_cluster_ids=("old-cluster-1", "old-cluster-2"),
        managed_namespace=True,
    )
    rendered = detection.render_admin_detection_lines((spec,), cluster_id="new-cluster-1")
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + 'CLUSTER_ID="new-cluster-1"\n'
        + "\n".join(rendered)
        + "\n"
        + "lens_detect_component gateway.authz\n"
        + 'printf "STATE=%s\\nMETA=%s\\nLINE=%s\\n" '
        + '"$LENS_DETECT_STATE" "$LENS_DETECT_META" "${MARKER_COMPONENT_LINES[0]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert "STATE=skipped-existing" in result.stdout
    assert "META=legacyAuthzClusterIds=old-cluster-1,old-cluster-2;gatewayUid=gw-uid-999;" in result.stdout
    assert "|legacyAuthzClusterIds=old-cluster-1,old-cluster-2;gatewayUid=gw-uid-999;" in result.stdout


def test_admin_detection_sanitizes_delimiters_in_record_and_metadata(tmp_path):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
args="$*"
if [[ "$1" == "get" && "$2" == "deployments" ]]; then printf 'grafana\\n'; exit 0; fi
if [[ "$1" == "get" && "$2" == "deployment" ]]; then
  if [[ "$args" == *"status.readyReplicas"* ]]; then echo 1; exit 0; fi
  if [[ "$args" == *"spec.replicas"* ]]; then echo 1; exit 0; fi
  if [[ "$args" == *"containers[*]}"* ]]; then printf 'grafana-sc-dashboard\\n'; exit 0; fi
  if [[ "$args" == *"env[*]}{.name}={.value}"* ]]; then
    printf 'LABEL=team|label\\nFOLDER=Team;A|B\\r\\n'
    exit 0
  fi
fi
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)
    plan = _plan(monitoring={"enabled": True, "namespace": "monitoring", "grafanaNamespace": "grafana"})
    specs = tuple(spec for spec in detection.component_specs(plan) if spec.key == "monitoring.grafana")
    rendered = detection.render_admin_detection_lines(specs)
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(rendered)
        + "\n"
        + "lens_detect_component monitoring.grafana\n"
        + "lens_detect_reset\n"
        + "LENS_DETECT_DETAIL=$'bad|detail\\rwith\\nbreaks'\n"
        + "LENS_DETECT_LABELS=$'k=a|b\\nc=d'\n"
        + "LENS_DETECT_META=$'extra=1|2\\n;gatewayUid=gw-1;'\n"
        + "lens_detect_record 'comp|k' 'skipped|existing' $'ns\\n1' $'1.0|2' $'1.0\\r3' $'ctrl|ns'\n"
        + 'printf "COUNT=%s\\n" "${#MARKER_COMPONENT_LINES[@]}"\n'
        + 'printf "G=%s\\n" "${MARKER_COMPONENT_LINES[0]}"\n'
        + 'printf "C=%s\\n" "${MARKER_COMPONENT_LINES[1]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert "COUNT=2" in result.stdout
    lines = {line.split("=", 1)[0]: line.split("=", 1)[1] for line in result.stdout.splitlines() if "=" in line}
    g_line = lines["G"]
    c_line = lines["C"]
    assert g_line.count("|") == 8
    assert "dashboardLabel=team label;dashboardFolder=Team A B ;" in g_line
    assert c_line.count("|") == 8
    assert (
        c_line
        == "comp k|skipped existing|ns 1|1.0 2|1.0 3|bad detail with breaks|ctrl ns|k=a b c=d|extra=1 2 ;gatewayUid=gw-1;"
    )
