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
from llm_d_lens.infrastructure.network import hostinfo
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
    assert specs["gateway.manifests"].namespace == "lens-system-abc12345"
    assert specs["lws"].required_version == "v1.0.0"
    assert specs["ipp"].required_version == "0.3.0"
    assert specs["ipp"].namespace == "lens-system-abc12345"
    assert specs["monitoring"].managed_namespace is True
    assert specs["monitoring"].namespace == "lens-system-abc12345"
    assert specs["monitoring.grafana"].namespace == "lens-system-abc12345"


def test_separated_gateway_namespace_moves_gateway_data_plane_specs(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
    )
    specs = {spec.key: spec for spec in detection.component_specs(plan)}

    assert specs["gateway.manifests"].namespace == "gw-ops"
    assert specs["gateway.authz"].namespace == "gw-ops"
    assert specs["ipp"].namespace == "gw-ops"
    for key in ("gateway:istio", "inotify", "lws", "monitoring"):
        assert specs[key].namespace == "lens-ops"
    assert "namespace:gw-ops" in specs
    assert "namespace:lens-ops" in specs

    lens_existing = _plan(
        lensNamespace="lens-ops",
        lensNamespaceMode="existing",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "existing",
            "name": "lens-inference-gateway",
        },
        stack={"lwsEnabled": False, "lwsVersion": "v1.0.0", "ippVersion": "0.3.0"},
        hfTokenSecret={"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "lens-ops"},
    )
    assert {spec.key for spec in detection.component_specs(lens_existing)} & {
        "namespace:gw-ops",
        "namespace:lens-ops",
    } == set()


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


def test_marker_components_round_trip_gateway_lens_ownership_fail_closed():
    owned = detection.ComponentDetection(
        key="gateway.manifests",
        title="Shared inference Gateway",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lens-system-abc12345",
        metadata={"lensOwned": True},
    )
    data = detection.marker_component_data({"gateway.manifests": owned})
    assert data["component.gateway.manifests.lensOwned"] == "true"
    parsed = detection.read_marker_components(data)["gateway.manifests"]
    assert parsed["metadata"]["lensOwned"] is True

    unowned = detection.ComponentDetection(
        key="gateway.manifests",
        title="Shared inference Gateway",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lens-system-abc12345",
        metadata={"lensOwned": False},
    )
    data = detection.marker_component_data({"gateway.manifests": unowned})
    assert data["component.gateway.manifests.lensOwned"] == "false"
    parsed = detection.read_marker_components(data)["gateway.manifests"]
    assert parsed["metadata"]["lensOwned"] is False

    record = detection.admin_verification_data({"gateway.manifests": owned}, plan_hash="hash", cluster_id="c")
    assert record["component.gateway.manifests.lensOwned"] == "True"
    assert detection.read_marker_components(record)["gateway.manifests"]["metadata"]["lensOwned"] is True

    raw = {
        "component.gateway.manifests.key": "gateway.manifests",
        "component.gateway.manifests.state": "skipped-existing",
    }
    assert "lensOwned" not in detection.read_marker_components(raw)["gateway.manifests"].get("metadata", {})
    for value in ("false", "yes", ""):
        with_value = {**raw, "component.gateway.manifests.lensOwned": value}
        parsed = detection.read_marker_components(with_value)["gateway.manifests"]
        assert parsed["metadata"]["lensOwned"] is False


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
async def test_ipp_is_only_reused_from_the_effective_gateway_namespace():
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
async def test_ipp_reuses_only_the_separated_gateway_namespace():
    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-inference-gateway",
        },
    )
    objects = _empty_objects(deployments={"items": [_deploy("lens-ipp", "lens-ops", version="0.3.0")]})
    result = (await detection.detect_components(FakeRunner(objects), plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert result.namespace == "gw-ops"

    objects["deployments"]["items"].append(_deploy("lens-ipp", "gw-ops", version="0.3.0"))
    result = (await detection.detect_components(FakeRunner(objects), plan))["ipp"]
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.namespace == "gw-ops"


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
  crd_bundles)
    case "$cmd" in
      *"get crd"*"status.conditions"*)
        printf '%s' "${CRD_ESTABLISHED:-True}" ;;
      *"get crd gateways.gateway.networking.k8s.io"*"metadata.annotations.gateway"*"bundle-version"*)
        printf '%s' "${GATEWAY_VERSION:-v1.7.0}" ;;
      *"get crd httproutes.gateway.networking.k8s.io"*"metadata.annotations.gateway"*"bundle-version"*)
        printf '%s' "${GATEWAY_VERSION:-v1.7.0}" ;;
      *"get crd inferencepools.inference.networking.k8s.io"*"metadata.annotations.inference"*"bundle-version"*)
        if [[ "${GIE_ANNOTATION:-1}" == "0" ]]; then printf ''; else printf '%s' "${GIE_VERSION:-v1.6.2}"; fi ;;
      *"get crd inferencemodelrewrites.llm-d.ai"*"metadata.annotations.llm-d"*"bundle-version"*)
        if [[ "${ROUTER_ANNOTATION:-1}" == "0" ]]; then printf ''; else printf '%s' "${ROUTER_VERSION:-v1.1.0}"; fi ;;
      *"get crd"*"-o jsonpath="*"bundle-version"*)
        printf '' ;;
      *"get crd"*"-o jsonpath="*".served"*)
        printf '%s' "${CRD_SERVED:-true}" ;;
      *"get crd"*) exit 0 ;;
    esac ;;
  crd_bundles_discovery)
    case "$cmd" in
      *"get crd"*) echo "Error from server (Forbidden): forbidden" >&2; exit 1 ;;
      *"/apis/gateway.networking.k8s.io/v1"*)
        printf '{"resources":[{"name":"gateways"},{"name":"httproutes"}]}' ;;
      *"/apis/inference.networking.k8s.io/v1"*)
        printf '{"resources":[{"name":"inferencepools"}]}' ;;
      *"/apis/llm-d.ai/v1alpha2"*)
        if [[ "${DISCOVERY_ALL_SERVED:-0}" == "1" ]]; then
          printf '{"resources":[{"name":"inferencemodelrewrites"}]}'
        else
          printf '{"resources":[{"name":"other"}]}'
        fi ;;
      *"get --raw"*) printf '{"resources":[]}' ;;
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
      *"get gateway "*"-o name"*)
        if [[ "${GW_EXISTS:-1}" == "1" ]]; then printf 'gateway/%s\n' "${GW_NAME:-lens-gateway}"; fi ;;
      *"get gateway "*"spec.gatewayClassName"*)
        printf '%s' "${GW_CLASS:-envoy-ai-gateway}" ;;
      *"get gateway "*"Accepted"*)
        printf '%s' "${GW_ACCEPTED:-True}" ;;
      *"get gateway "*"Programmed"*)
        printf '%s' "${GW_PROGRAMMED:-True}" ;;
      *"get gateway "*"metadata.labels."*)
        if [[ "${GW_LABEL_READ_FAIL:-0}" == "1" ]]; then exit 1; fi
        printf '%s' "${GW_PART_OF:-}" ;;
      *"get deployments,statefulsets,daemonsets --all-namespaces -o jsonpath="*)
        printf 'Deployment|envoy-gateway-system/eg-controller\nDeployment|envoy-ai-gateway-system/ai-gateway-controller\n' ;;
      *"get services --all-namespaces -o jsonpath="*) printf '' ;;
      *"get deployment ai-gateway-controller"*metadata.labels*)
        printf 'v0.7.0' ;;
      *"get deployment ai-gateway-controller"*readyReplicas*) printf '1' ;;
      *"get deployment ai-gateway-controller"*spec.replicas*) printf '1' ;;
    esac ;;
  lws)
    case "$cmd" in
      *"get deployments --all-namespaces"*)
        if [[ "${LWS_CLUSTER_FORBIDDEN:-0}" == "1" ]]; then
          echo "Error from server (Forbidden): forbidden" >&2; exit 1
        fi
        if [[ "${LWS_CLUSTER_ITEMS+x}" == "x" ]]; then printf '%s' "$LWS_CLUSTER_ITEMS"
        else printf 'lens-system-abc12345\x1flws-controller-manager\n'; fi ;;
      *"get deployments -n "*)
        if [[ "${LWS_NAMESPACED_FORBIDDEN:-0}" == "1" ]]; then
          echo "Error from server (Forbidden): forbidden" >&2; exit 1
        fi
        printf '%s' "${LWS_NAMESPACED_ITEMS:-}" ;;
      *"get deployment lws-controller-manager"*"containers[0].image"*)
        printf '%s' "${LWS_IMAGE:-}" ;;
      *"get deployment lws-controller-manager"*"metadata.labels.app"*)
        if [[ "${LWS_LABEL_BY_NAMESPACE:-0}" == "1" ]]; then
          case "$cmd" in
            *"-n lws-system"*) printf '%s' "${LWS_LABEL_LWS_SYSTEM:-}" ;;
            *"-n aaa"*) printf '%s' "${LWS_LABEL_EXTERNAL:-}" ;;
            *) printf '%s' "${LWS_LABEL:-}" ;;
          esac
        else
          printf '%s' "${LWS_LABEL:-}"
        fi ;;
      *"get deployment lws-controller-manager"*readyReplicas*)
        printf '%s' "${LWS_READY:-1}" ;;
      *"get deployment lws-controller-manager"*spec.replicas*)
        printf '1' ;;
      *"get pods -n lens-system-abc12345"*)
        printf '' ;;
      *"get services --all-namespaces"*|*"get services -n "*)
        printf '%s' "${LWS_SERVICES:-}" ;;
      *"get endpoints --all-namespaces"*|*"get endpoints -n "*)
        printf '%s' "${LWS_ENDPOINTS:-}" ;;
      *"get --raw /apis"*)
        if [[ "${LWS_APIS+x}" == "x" ]]; then
          printf '%s' "$LWS_APIS"
        else
          printf '{"groups":[{"name":"leaderworkerset.x-k8s.io"}]}'
        fi ;;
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
        "required": fields[4] or None,
        "detail": (fields[5] or None) if len(fields) > 5 else None,
        "controller_namespace": (fields[6] or None) if len(fields) > 6 else None,
        "meta": (fields[8] or None) if len(fields) > 8 else None,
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


def test_detected_existing_namespace_is_recorded_not_lens_created(monkeypatch):
    stored: dict = {}

    class FakeDao:
        def mutate_component_detections(self, cluster_id, mutate):
            nonlocal stored
            assert cluster_id == "abc12345"
            stored = mutate(stored)

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: FakeDao())
    results = {
        "namespace:lens-system-a": detection.ComponentDetection(
            key="namespace:lens-system-a",
            title="Lens namespace",
            state=detection.COMPONENT_STATE_SKIPPED,
            namespace="lens-system-a",
        ),
        "namespace:lens-system-b": detection.ComponentDetection(
            key="namespace:lens-system-b",
            title="Lens namespace",
            state=detection.COMPONENT_STATE_ABSENT,
            namespace="lens-system-b",
        ),
    }

    detection.persist_detected_namespace_ownership("abc12345", results)

    assert detection.namespace_ownership(stored, "lens-system-a")["createdByLens"] is False
    assert detection.namespace_ownership(stored, "lens-system-b") is None

    # Earlier creation proof stays sticky when a later detection sees reuse.
    stored = detection.merge_namespace_ownership(
        stored,
        {"lens-system-a": {"createdByLens": True, "source": "lens"}},
    )
    detection.persist_detected_namespace_ownership("abc12345", results)
    assert detection.namespace_ownership(stored, "lens-system-a")["createdByLens"] is True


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
async def test_detection_with_persist_state_disabled_writes_no_state(monkeypatch):
    from llm_d_lens.cluster import registry

    def fail_write(*_args, **_kwargs):
        raise AssertionError("read-only detection must not write state")

    class FakeDao:
        def mutate_component_detections(self, *_args, **_kwargs):
            fail_write()

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao", lambda: FakeDao())
    monkeypatch.setattr(registry, "record_legacy_authz_cluster_id", fail_write)

    authz = detection.ComponentDetection(
        key="gateway.authz",
        title="Gateway ext_authz",
        state=detection.COMPONENT_STATE_SKIPPED,
        metadata={"legacyAuthzClusterIds": ["old-cluster"]},
    )

    async def fake_component(_inventory, _spec, **_kwargs):
        return authz

    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )

    monkeypatch.setattr(detection, "detect_component", fake_component)
    results = await detection.detect_components(
        None, plan, cluster_id="abc12345", persist_state=False
    )
    assert results["gateway.authz"] is authz

    async def fake_detect(_runner, _plan, **_kwargs):
        return {"gateway.authz": authz}

    async def fake_evidence(_runner, _plan, **_kwargs):
        return (
            {"namespace.record-ns.name": "record-ns", "namespace.record-ns.createdByLens": "true"},
            detection.ADMIN_VERIFICATION_SOURCE,
        )

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    monkeypatch.setattr(detection, "read_admin_evidence", fake_evidence)
    merged, _evidence = await detection.detect_components_with_admin_record_and_record(
        None,
        plan,
        cluster_id="abc12345",
        persist_record=False,
        persist_state=False,
    )
    assert merged["gateway.authz"] is authz


def test_model_cache_storage_has_no_satellite_detection_spec():
    plans = [
        _plan(
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
                "readOnly": False,
            }
        ),
        _plan(
            storage={
                "kind": "nfs",
                "nfsServer": "nfs.example.test",
                "nfsPath": "/exports/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
                "readOnly": False,
            }
        ),
        _plan(
            storage={
                "kind": "local-disk",
                "hostPath": "/data/models",
                "capacity": "50Gi",
                "purposes": ["model-cache"],
                "readOnly": False,
                "adoptExisting": {
                    "pvcName": "prism-storage-storage-old",
                    "pvName": "prism-storage-storage-old",
                    "ownerId": "storage-old",
                    "capacity": "50Gi",
                    "accessMode": "ReadWriteMany",
                },
            }
        ),
    ]
    for plan in plans:
        specs = detection.component_specs(plan, cluster_id="abc12345")
        assert not any(spec.key.startswith("storage-satellites:") for spec in specs)
        assert not any(spec.kind == "satellite-storage" for spec in specs)


def test_legacy_satellite_marker_and_record_entries_are_ignored():
    plan = _plan(
        storage={
            "kind": "local-disk",
            "hostPath": "/data/models",
            "capacity": "50Gi",
            "purposes": ["model-cache"],
            "readOnly": False,
        }
    )
    legacy_record = {
        "status": "complete",
        "clusterId": "abc12345",
        "component.storage-satellites-storage-x.key": "storage-satellites:storage-x",
        "component.storage-satellites-storage-x.state": "skipped-existing",
        "component.storage-satellites-storage-x.namespace": "lens-system-a",
        "op.storage.satellites.state": "done",
        "op.storage.satellites.clusterId": "abc12345",
        "satelliteStorage": "applied",
    }
    merged = detection.merge_admin_record_results(
        {},
        legacy_record,
        detection.component_specs(plan, cluster_id="abc12345"),
    )
    assert not any(key.startswith("storage-satellites:") for key in merged)
    assert not any(spec.kind == "satellite-storage" for spec in detection.component_specs(plan, cluster_id="abc12345"))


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
    plan = _plan()
    resources = detection.namespace_read_resources(plan, "lens-system-abc12345")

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
    assert detection.lens_namespace_read_resources(plan, "lens-system-abc12345") == resources


def test_namespace_read_resources_are_derived_per_separated_namespace(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        },
    )

    gateway_reads = detection.namespace_read_resources(plan, "gw-ops")
    assert ("apps", "deployments") in gateway_reads
    assert ("gateway.networking.k8s.io", "gateways") in gateway_reads
    assert ("networking.istio.io", "envoyfilters") in gateway_reads
    assert ("networking.istio.io", "destinationrules") in gateway_reads
    assert not any(resource == "secrets" for _group, resource in gateway_reads)

    lens_reads = detection.namespace_read_resources(plan, "lens-ops")
    assert ("apps", "deployments") in lens_reads
    assert ("monitoring.coreos.com", "prometheuses") in lens_reads
    assert ("networking.istio.io", "envoyfilters") not in lens_reads
    assert detection.namespace_read_resources(plan, "unrelated") == ()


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
    assert result.metadata["lensOwned"] is True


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
    assert result.metadata["lensOwned"] is False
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
    assert result.metadata["lensOwned"] is True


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
    assert result.metadata["lensOwned"] is False
    assert "leaves it untouched" in (result.detail or "")


def test_admin_gateway_detection_records_lens_ownership_from_the_gateway_label(tmp_path):
    plan = _plan(gateway={"provider": "envoy-ai-gateway", "name": "lens-gateway"})
    spec = detection._gateway_instance_spec(plan)
    assert spec is not None
    script = "\n".join(detection.render_admin_detection_lines([spec]))
    assert "-o jsonpath='{.metadata.labels.app\\.kubernetes\\.io/part-of}'" in script
    assert 'LENS_DETECT_META="lensOwned=${lens_owned};"' in script

    owned = _bash_detect_record(tmp_path, spec, "gateway", {"GW_PART_OF": "lens-inference-gateway"})
    assert owned["state"] == detection.COMPONENT_STATE_SKIPPED
    assert owned["meta"] == "lensOwned=true;"

    foreign = _bash_detect_record(tmp_path, spec, "gateway", {"GW_PART_OF": "administrator-gateway"})
    assert foreign["state"] == detection.COMPONENT_STATE_SKIPPED
    assert foreign["meta"] == "lensOwned=false;"

    unlabelled = _bash_detect_record(tmp_path, spec, "gateway")
    assert unlabelled["state"] == detection.COMPONENT_STATE_SKIPPED
    assert unlabelled["meta"] == "lensOwned=false;"

    unreadable = _bash_detect_record(
        tmp_path,
        spec,
        "gateway",
        {"GW_PART_OF": "lens-inference-gateway", "GW_LABEL_READ_FAIL": "1"},
    )
    assert unreadable["state"] == detection.COMPONENT_STATE_SKIPPED
    assert unreadable["meta"] == "lensOwned=false;"

    not_ready = _bash_detect_record(
        tmp_path,
        spec,
        "gateway",
        {"GW_PART_OF": "lens-inference-gateway", "GW_PROGRAMMED": "False"},
    )
    assert not_ready["state"] == detection.COMPONENT_STATE_ABSENT
    assert not_ready["meta"] == "lensOwned=true;"

    absent = _bash_detect_record(tmp_path, spec, "gateway", {"GW_EXISTS": "0"})
    assert absent["state"] == detection.COMPONENT_STATE_ABSENT
    assert absent["meta"] is None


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

    async def fake_detect(_runner, _plan, **_kwargs):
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

    async def fake_detect(_runner, _plan, **_kwargs):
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


def _set_authz_serving(monkeypatch, port=8084, *, tls=False, tls_insecure=None):
    monkeypatch.setattr(hostinfo, "current_serving_port", lambda: port)
    monkeypatch.setattr(hostinfo, "current_serving_tls", lambda: tls)
    if tls_insecure is None:
        monkeypatch.delenv("LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE", raising=False)
    else:
        monkeypatch.setenv("LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE", "1" if tls_insecure else "0")


def _authz_service(namespace, *, target_port=8084, port=8081):
    return {
        "metadata": {"name": "lens-authz", "namespace": namespace},
        "spec": {
            "ports": [{"name": "http", "port": port, "targetPort": target_port, "protocol": "TCP"}],
        },
    }


def _authz_endpoints(namespace, *, host="10.0.0.9", port=8084):
    return {
        "metadata": {"name": "lens-authz", "namespace": namespace},
        "subsets": [
            {
                "addresses": [{"ip": host}],
                "ports": [{"name": "http", "port": port, "protocol": "TCP"}],
            }
        ],
    }


def _authz_decoy_service(namespace, *, target_port=3001):
    return {
        "metadata": {"name": "lens-authz-legacy", "namespace": namespace},
        "spec": {
            "ports": [{"name": "http", "port": 8081, "targetPort": target_port, "protocol": "TCP"}],
        },
    }


def _authz_decoy_endpoints(namespace, *, host="10.0.0.9", port=3001):
    return {
        "metadata": {"name": "lens-authz-legacy", "namespace": namespace},
        "subsets": [
            {
                "addresses": [{"ip": host}],
                "ports": [{"name": "http", "port": port, "protocol": "TCP"}],
            }
        ],
    }


def _authz_destination_rule(namespace, *, host=None, mode=None, insecure_skip_verify=None):
    spec = {"host": host or f"lens-authz.{namespace}.svc.cluster.local"}
    tls = {}
    if mode is not None:
        tls["mode"] = mode
    if insecure_skip_verify is not None:
        tls["insecureSkipVerify"] = insecure_skip_verify
    if tls:
        spec["trafficPolicy"] = {"tls": tls}
    return {"metadata": {"name": "lens-authz-tls", "namespace": namespace}, "spec": spec}


def _authz_runner_objects(
    namespace,
    *,
    policy_path="/api/v1/internal/model-gateway/authorize/cluster/abc12345",
    service=None,
    endpoints=None,
    destination_rules=None,
):
    items: dict = {
        "envoyfilters.networking.istio.io": {"items": [_authz_policy(policy_path)]},
        "destinationrules.networking.istio.io": {"items": destination_rules or []},
        "services": {"items": [service if service is not None else _authz_service(namespace)]},
        "endpoints": {"items": [endpoints if endpoints is not None else _authz_endpoints(namespace)]},
    }
    return items


def test_gateway_authz_spec_is_detected_live_for_a_configured_authz(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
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
    assert authz.authz_host == "10.0.0.9"
    assert authz.authz_port == 8084
    assert authz.authz_tls_insecure is False
    reads = detection.namespace_read_resources(plan, plan.lens_namespace)
    assert ("networking.istio.io", "envoyfilters") in reads
    assert ("networking.istio.io", "destinationrules") in reads


@pytest.mark.asyncio
async def test_plan_live_gateway_uid_reads_the_gateway_namespace():
    class _GatewayUidRunner:
        def __init__(self):
            self.calls: list[list[str]] = []

        async def run(self, argv, *, timeout=30):  # noqa: A002
            self.calls.append(list(argv))
            return CommandResult(tuple(argv), 0, "uid-123", "")

    plan = _plan(
        lensNamespace="lens-ops",
        gateway={
            "provider": "istio",
            "namespace": "gw-ops",
            "namespaceMode": "create",
            "name": "lens-inference-gateway",
        },
    )
    runner = _GatewayUidRunner()

    uid = await detection._plan_live_gateway_uid(runner, plan, None)

    assert uid == "uid-123"
    assert runner.calls == [
        [
            "kubectl",
            "get",
            "gateway",
            "lens-inference-gateway",
            "-n",
            "gw-ops",
            "-o",
            "jsonpath={.metadata.uid}",
        ]
    ]


@pytest.mark.asyncio
async def test_authz_detection_requires_record_when_the_policy_is_forbidden(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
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


def _run_admin_bash_authz(
    tmp_path,
    *,
    authz_host="10.0.0.9",
    authz_port=3001,
    tls_insecure=False,
    services_list="lens-authz\n",
    service_ports="8081|3001\n",
    service_get_rc=0,
    service_get_err="",
    endpoint_rows="A 10.0.0.9 \nP 3001\n",
    endpoints_get_rc=0,
    endpoints_get_err="",
    dr_raw="",
    dr_stderr="",
    dr_get_rc=0,
    dr_get_err="",
    name="detect-authz-drift.sh",
):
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
        authz_host=authz_host,
        authz_port=authz_port,
        authz_tls_insecure=tls_insecure,
    )
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'CLUSTER_ID="new-cluster"',
        *detection.render_admin_detection_lines([spec], cluster_id="new-cluster"),
        "lens_detect_gateway_authz",
        'printf "STATE=%s\\nDETAIL=%s\\n" "$LENS_DETECT_STATE" "$LENS_DETECT_DETAIL"',
    ]
    script = tmp_path / name
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(0o755)
    checked = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr

    bindir = tmp_path / f"bin-{name}"
    bindir.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(
        """#!/usr/bin/env bash
set -e
args="$*"
if [[ "$1" == "get" && "$2" == "envoyfilters.networking.istio.io" ]]; then
  if [[ "$args" == *"http_service.path_prefix"* ]]; then
    printf '%s\\n' "/api/v1/internal/model-gateway/authorize/cluster/new-cluster"
    exit 0
  fi
  printf 'lens-inference-gateway-authz\\n'
  exit 0
fi
if [[ "$1" == "get" && "$2" == "gateway" ]]; then printf 'live-uid\\n'; exit 0; fi
if [[ "$1" == "get" && "$2" == "services" ]]; then printf '%s' "$SERVICES_LIST"; exit 0; fi
if [[ "$1" == "get" && "$2" == "service" ]]; then
  if [[ "$3" != "lens-authz" ]]; then printf '8081|3001\\n'; exit 0; fi
  if [[ "${SERVICE_GET_RC:-0}" != "0" ]]; then printf '%s' "$SERVICE_GET_ERR" >&2; exit "$SERVICE_GET_RC"; fi
  if [[ "$args" == *".spec.ports"* ]]; then printf '%s' "$SERVICE_PORTS"; exit 0; fi
  exit 1
fi
if [[ "$1" == "get" && "$2" == "endpoints" ]]; then
  if [[ "$3" != "lens-authz" ]]; then printf 'A 10.0.0.9 \\nP 3001\\n'; exit 0; fi
  if [[ "${ENDPOINTS_GET_RC:-0}" != "0" ]]; then printf '%s' "$ENDPOINTS_GET_ERR" >&2; exit "$ENDPOINTS_GET_RC"; fi
  printf '%s' "$ENDPOINT_ROWS"; exit 0
fi
if [[ "$1" == "get" && "$2" == "destinationrule" ]]; then
  if [[ "$3" != "lens-authz-tls" ]]; then printf 'DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|true'; exit 0; fi
  if [[ "${DR_GET_RC:-0}" != "0" ]]; then printf '%s' "$DR_GET_ERR" >&2; exit "$DR_GET_RC"; fi
  if [[ -n "$DR_STDERR" ]]; then printf '%s' "$DR_STDERR" >&2; fi
  if [[ -n "$DR_RAW" ]]; then printf '%s' "$DR_RAW"; exit 0; fi
  printf 'Error from server (NotFound): destinationrules.networking.istio.io "lens-authz-tls" not found\\n' >&2
  exit 1
fi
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
            "SERVICES_LIST": services_list,
            "SERVICE_PORTS": service_ports,
            "SERVICE_GET_RC": str(service_get_rc),
            "SERVICE_GET_ERR": service_get_err,
            "ENDPOINT_ROWS": endpoint_rows,
            "ENDPOINTS_GET_RC": str(endpoints_get_rc),
            "ENDPOINTS_GET_ERR": endpoints_get_err,
            "DR_RAW": dr_raw,
            "DR_STDERR": dr_stderr,
            "DR_GET_RC": str(dr_get_rc),
            "DR_GET_ERR": dr_get_err,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    state = re.search(r"STATE=(.*)", result.stdout)
    detail = re.search(r"DETAIL=(.*)", result.stdout)
    return (state.group(1) if state else ""), (detail.group(1) if detail else "")


def test_admin_bash_authz_detection_reuses_a_matching_backend(tmp_path):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        service_ports="80|80\n8081|3001\n",
        endpoint_rows="A 10.0.0.9 \nP 3001\n",
    )

    assert state == "skipped-existing"
    assert "is reused" in detail


@pytest.mark.parametrize(
    ("service_ports", "endpoint_rows", "reason"),
    [
        ("8081|3003\n", "A 10.0.0.9 \nP 3001\n", "Service targetPort"),
        ("8081|\n", "A 10.0.0.9 \nP 3001\n", "Service targetPort"),
        ("8081|3001\n", "A 10.0.0.8 \nP 3001\n", "Endpoints host/port"),
        ("8081|3001\n", "A 10.0.0.9 \nP 3003\n", "Endpoints host/port"),
        ("8081|3001\n", "A 10.0.0.8 \nP 3001\nA 10.0.0.9 \nP 3003\n", "Endpoints host/port"),
    ],
)
def test_admin_bash_authz_detection_reports_stale_backend_resources(tmp_path, service_ports, endpoint_rows, reason):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        service_ports=service_ports,
        endpoint_rows=endpoint_rows,
    )

    assert state == "absent"
    assert "stale" in detail
    assert reason in detail


@pytest.mark.parametrize(
    ("tls_insecure", "dr_raw", "expected"),
    [
        (True, "DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|true", "skipped-existing"),
        (True, "", "absent"),
        (True, "DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|false", "absent"),
        (True, "DRlens-authz.other.svc.cluster.local|SIMPLE|true", "absent"),
        (False, "", "skipped-existing"),
        (False, "DRlens-authz.lens-system-new.svc.cluster.local|DISABLE|", "skipped-existing"),
        (False, "DRlens-authz.lens-system-new.svc.cluster.local||", "skipped-existing"),
        (False, "DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|", "absent"),
        (False, "DRlens-authz.other.svc.cluster.local|DISABLE|", "absent"),
    ],
)
def test_admin_bash_authz_detection_checks_destination_rule_tls(tmp_path, tls_insecure, dr_raw, expected):
    state, detail = _run_admin_bash_authz(tmp_path, tls_insecure=tls_insecure, dr_raw=dr_raw)

    assert state == expected
    if expected == "absent":
        assert "stale" in detail
        assert "DestinationRule TLS" in detail


@pytest.mark.parametrize(
    ("tls_insecure", "dr_raw", "expected"),
    [
        (True, "DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|true", "skipped-existing"),
        (False, "DRlens-authz.lens-system-new.svc.cluster.local|SIMPLE|", "absent"),
    ],
)
def test_admin_bash_authz_detection_parses_destination_rule_with_stderr_warning(
    tmp_path, tls_insecure, dr_raw, expected
):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        tls_insecure=tls_insecure,
        dr_raw=dr_raw,
        dr_stderr="Warning: deprecated API version\n",
    )

    assert state == expected
    if expected == "absent":
        assert "stale" in detail
        assert "DestinationRule TLS" in detail


def test_admin_bash_authz_drift_destination_rule_host_follows_service_name_constant(monkeypatch):
    monkeypatch.setattr(detection, "AUTHZ_SERVICE_NAME", "lens-authz-renamed")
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
        authz_host="10.0.0.9",
        authz_port=3001,
        authz_tls_insecure=True,
    )

    rendered = "\n".join(detection.render_admin_detection_lines([spec], cluster_id="new-cluster"))

    assert "authz_service_name='lens-authz-renamed'" in rendered
    assert 'drift_dr_expected="$authz_service_name.$ns.svc.cluster.local"' in rendered
    assert 'drift_dr_expected="lens-authz.$ns.svc.cluster.local"' not in rendered


def test_admin_bash_authz_detection_unknown_port_preserves_existing_behavior(tmp_path):
    state, _detail = _run_admin_bash_authz(
        tmp_path,
        authz_port=None,
        service_ports="8081|3003\n",
        endpoint_rows="A 10.0.0.8 \nP 3003\n",
    )

    assert state == "skipped-existing"


def test_admin_bash_authz_detection_requires_exact_service_name(tmp_path):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        services_list="lens-authz-legacy\n",
        service_get_rc=1,
        service_get_err='Error from server (NotFound): services "lens-authz" not found\n',
    )

    assert state == "absent"
    assert "stale" in detail
    assert "Service missing" in detail


@pytest.mark.parametrize(
    ("service_ports", "endpoint_rows", "reason"),
    [
        ("8081|3003\n", "A 10.0.0.9 \nP 3001\n", "Service targetPort"),
        ("8081|3001\n", "A 10.0.0.8 \nP 3001\n", "Endpoints host/port"),
    ],
)
def test_admin_bash_authz_detection_decoy_does_not_mask_stale_exact_backend(
    tmp_path, service_ports, endpoint_rows, reason
):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        services_list="lens-authz-legacy\nlens-authz\n",
        service_ports=service_ports,
        endpoint_rows=endpoint_rows,
    )

    assert state == "absent"
    assert "stale" in detail
    assert reason in detail


def test_admin_bash_authz_detection_reports_missing_exact_endpoints(tmp_path):
    state, detail = _run_admin_bash_authz(
        tmp_path,
        endpoints_get_rc=1,
        endpoints_get_err='Error from server (NotFound): endpoints "lens-authz" not found\n',
    )

    assert state == "absent"
    assert "stale" in detail
    assert "Endpoints missing" in detail


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        (
            {"service_get_rc": 1, "service_get_err": 'Error from server (NotFound): services "lens-authz" not found\n'},
            "Service missing",
        ),
        (
            {
                "endpoints_get_rc": 1,
                "endpoints_get_err": 'Error from server (NotFound): endpoints "lens-authz" not found\n',
            },
            "Endpoints missing",
        ),
        (
            {
                "tls_insecure": True,
                "dr_get_rc": 1,
                "dr_get_err": (
                    'Error from server (NotFound): destinationrules.networking.istio.io "lens-authz-tls" not found\n'
                ),
            },
            "DestinationRule TLS",
        ),
        (
            {
                "tls_insecure": True,
                "dr_get_rc": 1,
                "dr_get_err": 'error: the server doesn\'t have a resource type "destinationrule"\n',
            },
            "DestinationRule TLS",
        ),
    ],
)
def test_admin_bash_authz_detection_reports_not_found_backend_as_stale(tmp_path, kwargs, reason):
    state, detail = _run_admin_bash_authz(tmp_path, **kwargs)

    assert state == "absent"
    assert "stale" in detail
    assert reason in detail


@pytest.mark.parametrize(
    ("kwargs", "tls_insecure"),
    [
        (
            {"service_get_rc": 1, "service_get_err": "Error from server (Forbidden): services is forbidden\n"},
            False,
        ),
        (
            {"endpoints_get_rc": 1, "endpoints_get_err": "Error from server (Forbidden): endpoints is forbidden\n"},
            False,
        ),
        (
            {
                "dr_get_rc": 1,
                "dr_get_err": "Error from server (Forbidden): destinationrules.networking.istio.io is forbidden\n",
            },
            True,
        ),
    ],
)
def test_admin_bash_authz_detection_skips_unreadable_backend_resources(tmp_path, kwargs, tls_insecure):
    state, _detail = _run_admin_bash_authz(tmp_path, tls_insecure=tls_insecure, **kwargs)

    assert state == "skipped-existing"


def test_admin_bash_authz_detection_accepts_missing_destinationrule_kind_without_tls(tmp_path):
    state, _detail = _run_admin_bash_authz(
        tmp_path,
        tls_insecure=False,
        dr_get_rc=1,
        dr_get_err='error: the server doesn\'t have a resource type "destinationrule"\n',
    )

    assert state == "skipped-existing"


@pytest.mark.asyncio
async def test_authz_detection_accepts_a_gateway_uid_path_for_a_new_record(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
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
async def test_authz_detection_uses_the_live_gateway_uid_for_a_draft(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=draft.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    # A draft never persists the UID; completion records it.
    assert registry.gateway_uid_for_cluster(draft.id) is None


@pytest.mark.asyncio
async def test_authz_detection_rejects_a_live_gateway_uid_owned_by_another_record(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=draft.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_unreadable_uid_policy_is_proven_by_the_admin_record_for_a_draft(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
                    json.dumps({"items": [_authz_service(namespace)]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [_authz_endpoints(namespace)]}),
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
async def test_authz_detection_accepts_a_legacy_cluster_path_for_a_deleted_record(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    results = await detection.detect_components(runner, plan, cluster_id=new.id)

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_SKIPPED
    assert old_id in (results["gateway.authz"].metadata or {}).get("legacyAuthzClusterIds", [])
    assert registry.legacy_authz_cluster_ids(new.id) == (old_id,)


@pytest.mark.asyncio
async def test_authz_detection_rejects_an_alias_owned_by_another_record(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    results = await detection.detect_component(
        detection._Inventory(runner),
        next(s for s in detection.component_specs(plan, cluster_id=new.id) if s.key == "gateway.authz"),
        cluster_id=new.id,
    )

    assert results.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
async def test_authz_detection_rejects_a_live_or_untargeted_legacy_path(monkeypatch):
    from llm_d_lens.cluster import registry

    _set_authz_serving(monkeypatch, 8084)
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
                "services": {"items": [_authz_service(namespace)]},
                "endpoints": {"items": [_authz_endpoints(namespace)]},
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
async def test_authz_detection_rejects_a_policy_for_another_cluster(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "does not target this Lens cluster record" in (result.detail or "")


@pytest.mark.asyncio
async def test_authz_detection_reuses_a_policy_for_the_current_cluster(monkeypatch):
    _set_authz_serving(monkeypatch, 8084)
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
            "services": {"items": [_authz_service(namespace)]},
            "endpoints": {"items": [_authz_endpoints(namespace)]},
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_SKIPPED


def _authz_detection_spec(monkeypatch, *, serving_port=3001, tls_insecure=None):
    _set_authz_serving(monkeypatch, serving_port, tls_insecure=tls_insecure)
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    return next(item for item in detection.component_specs(plan) if item.key == "gateway.authz")


@pytest.mark.asyncio
async def test_authz_detection_reuses_a_matching_backend(monkeypatch):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service=_authz_service(namespace, target_port=3001),
            endpoints=_authz_endpoints(namespace, port=3001),
            destination_rules=[_authz_destination_rule(namespace)],
        )
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.detail and "is reused." in result.detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_kwargs", "endpoints_kwargs", "reason"),
    [
        ({"target_port": 3003}, {"port": 3001}, "Service targetPort"),
        ({"target_port": 3001}, {"host": "10.0.0.8", "port": 3001}, "Endpoints host/port"),
        ({"target_port": 3001}, {"port": 3003}, "Endpoints host/port"),
    ],
)
async def test_authz_detection_reports_stale_backend_resources(monkeypatch, service_kwargs, endpoints_kwargs, reason):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service=_authz_service(namespace, **service_kwargs),
            endpoints=_authz_endpoints(namespace, **endpoints_kwargs),
        )
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "stale" in (result.detail or "")
    assert reason in (result.detail or "")


@pytest.mark.asyncio
async def test_authz_detection_rejects_decoy_service_without_exact_lens_authz(monkeypatch):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [_authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345")]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": [_authz_decoy_service(namespace)]},
            "endpoints": {"items": [_authz_decoy_endpoints(namespace)]},
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("services", "endpoints", "reason"),
    [
        (
            [_authz_decoy_service("lens-system-abc12345")],
            [_authz_endpoints("lens-system-abc12345", port=3001)],
            "Service missing",
        ),
        (
            [_authz_service("lens-system-abc12345", target_port=3001)],
            [_authz_decoy_endpoints("lens-system-abc12345")],
            "Endpoints missing",
        ),
    ],
)
async def test_authz_detection_reports_missing_exact_backend_despite_matching_decoy(
    monkeypatch, services, endpoints, reason
):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [_authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345")]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": services},
            "endpoints": {"items": endpoints},
        },
        forbidden={"envoyfilters.networking.istio.io"},
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "stale" in (result.detail or "")
    assert reason in (result.detail or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("services", "endpoints", "reason"),
    [
        (
            [
                _authz_decoy_service("lens-system-abc12345"),
                _authz_service("lens-system-abc12345", target_port=3003),
            ],
            [_authz_endpoints("lens-system-abc12345", port=3001)],
            "Service targetPort",
        ),
        (
            [_authz_service("lens-system-abc12345", target_port=3001)],
            [
                _authz_decoy_endpoints("lens-system-abc12345"),
                _authz_endpoints("lens-system-abc12345", host="10.0.0.8", port=3001),
            ],
            "Endpoints host/port",
        ),
    ],
)
async def test_authz_detection_decoy_does_not_mask_stale_exact_backend(monkeypatch, services, endpoints, reason):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [_authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345")]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": services},
            "endpoints": {"items": endpoints},
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "stale" in (result.detail or "")
    assert reason in (result.detail or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_items", "endpoints_items"),
    [
        ([], None),
        (None, []),
    ],
)
async def test_authz_detection_rejects_a_policy_without_a_ready_backend(monkeypatch, service_items, endpoints_items):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [_authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345")]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {
                "items": service_items if service_items is not None else [_authz_service(namespace, target_port=3001)]
            },
            "endpoints": {
                "items": endpoints_items if endpoints_items is not None else [_authz_endpoints(namespace, port=3001)]
            },
        }
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_items", "endpoints_items", "reason"),
    [
        ([], "endpoints", "Service missing"),
        ("service", [], "Endpoints missing"),
    ],
)
async def test_authz_detection_reports_missing_backend_as_stale_when_policy_is_unreadable(
    monkeypatch, service_items, endpoints_items, reason
):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    service_list = [_authz_service(namespace, target_port=3001)] if service_items == "service" else []
    endpoints_list = [_authz_endpoints(namespace, port=3001)] if endpoints_items == "endpoints" else []
    runner = FakeRunner(
        {
            "envoyfilters.networking.istio.io": {
                "items": [_authz_policy("/api/v1/internal/model-gateway/authorize/cluster/abc12345")]
            },
            "destinationrules.networking.istio.io": {"items": []},
            "services": {"items": service_list},
            "endpoints": {"items": endpoints_list},
        },
        forbidden={"envoyfilters.networking.istio.io"},
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert "stale" in (result.detail or "")
    assert reason in (result.detail or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dr_spec", "expected"),
    [
        ({"mode": "SIMPLE", "insecure_skip_verify": True}, detection.COMPONENT_STATE_SKIPPED),
        (None, detection.COMPONENT_STATE_ABSENT),
        ({"mode": "SIMPLE", "insecure_skip_verify": False}, detection.COMPONENT_STATE_ABSENT),
        (
            {
                "mode": "SIMPLE",
                "insecure_skip_verify": True,
                "host": "lens-authz.other.svc.cluster.local",
            },
            detection.COMPONENT_STATE_ABSENT,
        ),
    ],
)
async def test_authz_detection_checks_destination_rule_tls_insecure(monkeypatch, dr_spec, expected):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001, tls_insecure=True)
    namespace = spec.namespace
    destination_rules = [] if dr_spec is None else [_authz_destination_rule(namespace, **dr_spec)]
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service=_authz_service(namespace, target_port=3001),
            endpoints=_authz_endpoints(namespace, port=3001),
            destination_rules=destination_rules,
        )
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == expected
    if expected == detection.COMPONENT_STATE_ABSENT:
        assert "DestinationRule TLS" in (result.detail or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dr_spec", "expected"),
    [
        (None, detection.COMPONENT_STATE_SKIPPED),
        ({"mode": "DISABLE"}, detection.COMPONENT_STATE_SKIPPED),
        ({}, detection.COMPONENT_STATE_SKIPPED),
        ({"mode": "SIMPLE"}, detection.COMPONENT_STATE_ABSENT),
        ({"mode": "DISABLE", "host": "lens-authz.other.svc.cluster.local"}, detection.COMPONENT_STATE_ABSENT),
    ],
)
async def test_authz_detection_checks_destination_rule_tls_disabled(monkeypatch, dr_spec, expected):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001, tls_insecure=False)
    namespace = spec.namespace
    destination_rules = [] if dr_spec is None else [_authz_destination_rule(namespace, **dr_spec)]
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service=_authz_service(namespace, target_port=3001),
            endpoints=_authz_endpoints(namespace, port=3001),
            destination_rules=destination_rules,
        )
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == expected
    if expected == detection.COMPONENT_STATE_ABSENT:
        assert "DestinationRule TLS" in (result.detail or "")


@pytest.mark.asyncio
async def test_authz_detection_skips_backend_drift_when_serving_port_is_unknown(monkeypatch):
    spec = _authz_detection_spec(monkeypatch, serving_port=None)
    assert spec.authz_port is None
    namespace = spec.namespace
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service={"metadata": {"name": "lens-authz", "namespace": namespace}},
            endpoints={
                "metadata": {"name": "lens-authz", "namespace": namespace},
                "subsets": [{"addresses": [{"ip": "10.0.0.9"}], "ports": [{"port": 8081}]}],
            },
        )
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_SKIPPED


@pytest.mark.asyncio
@pytest.mark.parametrize("forbidden_kind", ["services", "endpoints"])
async def test_authz_detection_reuses_when_backend_resources_are_unreadable(monkeypatch, forbidden_kind):
    spec = _authz_detection_spec(monkeypatch, serving_port=3001)
    namespace = spec.namespace
    runner = FakeRunner(
        _authz_runner_objects(
            namespace,
            service=_authz_service(namespace, target_port=3001),
            endpoints=_authz_endpoints(namespace, port=3001),
        ),
        forbidden={forbidden_kind},
    )

    result = await detection.detect_component(detection._Inventory(runner), spec, cluster_id="abc12345")

    assert result.state == detection.COMPONENT_STATE_SKIPPED


@pytest.mark.asyncio
async def test_authz_detection_readable_drift_is_not_masked_by_an_admin_record(monkeypatch):
    _set_authz_serving(monkeypatch, 3001)
    namespace = "lens-system-abc12345"
    plan = _plan(
        gateway={
            "provider": "istio",
            "name": "lens-inference-gateway",
            "authzHost": "10.0.0.9",
        }
    )
    record = {
        "clusterId": "abc12345",
        "completedAt": "2026-01-01T00:00:00Z",
        "component.gateway.authz.key": "gateway.authz",
        "component.gateway.authz.state": "skipped-existing",
        "component.gateway.authz.clusterId": "abc12345",
        "component.gateway.authz.namespace": namespace,
    }

    class _Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = [str(item) for item in argv]
            if argv[:3] == ["kubectl", "get", "--raw"]:
                return CommandResult(tuple(argv), 0, json.dumps({"groups": []}), "")
            if argv[:3] == ["kubectl", "get", "envoyfilters.networking.istio.io"]:
                return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
            if argv[:3] == ["kubectl", "get", "destinationrules.networking.istio.io"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[:3] == ["kubectl", "get", "services"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [_authz_service(namespace, target_port=3003)]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "endpoints"]:
                return CommandResult(
                    tuple(argv),
                    0,
                    json.dumps({"items": [_authz_endpoints(namespace, host="10.0.0.9", port=3003)]}),
                    "",
                )
            if argv[:3] == ["kubectl", "get", "configmap"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": record}), "")
            return CommandResult(tuple(argv), 1, "", "NotFound")

    results, _evidence = await detection.detect_components_with_admin_record_and_record(
        _Runner(), plan, cluster_id="abc12345", persist_record=False
    )

    assert results["gateway.authz"].state == detection.COMPONENT_STATE_ABSENT
    assert "stale" in (results["gateway.authz"].detail or "")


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

    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(rendered)
        + "\n"
        + "lens_component_installed cold-key 1.0.0 lens-ns\n"
        + 'printf "after_installed=%s\\n" "${MARKER_COMPONENT_LINES[0]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "after_installed=cold-key|installed|lens-ns|1.0.0|1.0.0||||" in result.stdout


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


_GATEWAYS_CRD = "gateways.gateway.networking.k8s.io"
_HTTPROUTES_CRD = "httproutes.gateway.networking.k8s.io"
_INFERENCEPOOLS_CRD = "inferencepools.inference.networking.k8s.io"
_ROUTER_CRD = "inferencemodelrewrites.llm-d.ai"


def _versioned_crd_spec(*, version_required: bool = True):
    return detection.DetectionSpec(
        key="stack.crds",
        title="Pinned llm-d stack CRDs",
        namespace="lens-system-abc12345",
        kind="crds",
        crd_versions=(
            (_GATEWAYS_CRD, "v1.7.0"),
            (_HTTPROUTES_CRD, "v1.7.0"),
            (_INFERENCEPOOLS_CRD, "v1.6.2"),
            (_ROUTER_CRD, "v1.1.0"),
        ),
        crd_served_versions=(
            (_GATEWAYS_CRD, "v1"),
            (_HTTPROUTES_CRD, "v1"),
            (_INFERENCEPOOLS_CRD, "v1"),
            (_ROUTER_CRD, "v1alpha2"),
        ),
        crd_bundles=(
            ("gateway_api", (_GATEWAYS_CRD, _HTTPROUTES_CRD)),
            ("gateway_api_inference_extension", (_INFERENCEPOOLS_CRD,)),
            ("llm_d_router", (_ROUTER_CRD,)),
        ),
        crd_version_required=version_required,
    )


def _versioned_crd_item(name, version, *, established=True, annotation=True):
    served_version = "v1alpha2" if name.endswith("llm-d.ai") else "v1"
    annotations = {}
    if annotation and version is not None:
        annotations[f"{name.split('.', 1)[1]}/bundle-version"] = version
    return {
        "metadata": {"name": name, "annotations": annotations},
        "spec": {"versions": [{"name": served_version, "served": True}]},
        "status": {"conditions": [{"type": "Established", "status": "True" if established else "False"}]},
    }


def _versioned_crd_items(
    overrides=None,
    *,
    omit=(),
    not_established=(),
    no_annotation=(),
):
    defaults = {
        _GATEWAYS_CRD: "v1.7.0",
        _HTTPROUTES_CRD: "v1.7.0",
        _INFERENCEPOOLS_CRD: "v1.6.2",
        _ROUTER_CRD: "v1.1.0",
    }
    overrides = overrides or {}
    items = []
    for name, default_version in defaults.items():
        if name in omit:
            continue
        version = overrides.get(name, default_version)
        items.append(
            _versioned_crd_item(
                name,
                version,
                established=name not in not_established,
                annotation=name not in no_annotation,
            )
        )
    return items


def _detect_versioned_crds(items, spec=None):
    objects = _empty_objects(customresourcedefinitions={"items": items})
    return asyncio_run(
        detection.detect_component(
            detection._Inventory(runner=FakeRunner(objects)),
            spec or _versioned_crd_spec(),
        )
    )


def _pinned_versions(spec=None):
    spec = spec or _versioned_crd_spec()
    return {name: pinned for name, pinned in spec.crd_versions if pinned}


def _parse_bash_meta(meta):
    fields = {}
    for pair in (meta or "").split(";"):
        if not pair or "=" not in pair:
            continue
        key, _, value = pair.partition("=")
        fields[key] = value
    return fields


def test_versioned_crd_detection_uses_group_qualified_annotations_and_verifies_match():
    result = _detect_versioned_crds(_versioned_crd_items())

    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.action() == "skip"
    assert result.version == "v1.7.0"
    assert result.required_version is None
    metadata = result.metadata
    assert metadata["versionVerified"] is True
    assert metadata["versionSource"] == "crd-annotation"
    assert metadata["crdVersions"] == _pinned_versions()
    assert metadata["requiredCrdVersions"] == _pinned_versions()
    assert set(metadata["bundles"]) == {
        "gateway_api",
        "gateway_api_inference_extension",
        "llm_d_router",
    }
    assert all(bundle["status"] == "match" for bundle in metadata["bundles"].values())
    assert metadata["bundles"]["gateway_api"]["version"] == "v1.7.0"
    assert metadata["bundles"]["gateway_api"]["requiredVersion"] == "v1.7.0"


def test_versioned_crd_detection_flags_older_gateway_and_router_as_outdated():
    gateway_older = _detect_versioned_crds(_versioned_crd_items({_GATEWAYS_CRD: "v1.6.2"}))
    assert gateway_older.state == detection.COMPONENT_STATE_OUTDATED
    assert gateway_older.action() == "upgrade"
    assert gateway_older.needs_upgrade is True
    assert gateway_older.is_skipped is False
    assert gateway_older.is_error is False
    assert gateway_older.version == "v1.6.2"
    assert "installed bundle version v1.6.2" in (gateway_older.detail or "")
    assert "pinned v1.7.0" in (gateway_older.detail or "")
    assert gateway_older.metadata["versionVerified"] is False
    assert gateway_older.metadata["bundles"]["gateway_api"]["status"] == "older"
    assert gateway_older.metadata["bundles"]["gateway_api"]["version"] == "v1.6.2"
    assert gateway_older.metadata["bundles"]["gateway_api"]["requiredVersion"] == "v1.7.0"
    assert gateway_older.metadata["bundles"]["gateway_api_inference_extension"]["status"] == "match"
    assert gateway_older.metadata["bundles"]["llm_d_router"]["status"] == "match"

    router_older = _detect_versioned_crds(_versioned_crd_items({_ROUTER_CRD: "v1.0.0"}))
    assert router_older.state == detection.COMPONENT_STATE_OUTDATED
    assert router_older.action() == "upgrade"
    assert router_older.metadata["bundles"]["llm_d_router"]["status"] == "older"
    assert router_older.metadata["bundles"]["gateway_api"]["status"] == "match"
    assert "v1.0.0" in (router_older.detail or "")
    assert "v1.1.0" in (router_older.detail or "")


def test_versioned_crd_detection_rejects_newer_bundles_and_mixed_newer_older():
    newer = _detect_versioned_crds(_versioned_crd_items({_GATEWAYS_CRD: "v1.8.0"}))
    assert newer.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert newer.action() == "error"
    assert "newer" in (newer.detail or "")
    assert "never downgrades" in (newer.detail or "")
    assert newer.metadata["versionVerified"] is False
    assert newer.metadata["bundles"]["gateway_api"]["status"] == "newer"

    mixed = _detect_versioned_crds(_versioned_crd_items({_GATEWAYS_CRD: "v1.6.2", _ROUTER_CRD: "v1.2.0"}))
    assert mixed.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert "never downgrades" in (mixed.detail or "")

    older_and_match = _detect_versioned_crds(_versioned_crd_items({_GATEWAYS_CRD: "v1.6.2", _ROUTER_CRD: "v1.1.0"}))
    assert older_and_match.state == detection.COMPONENT_STATE_OUTDATED


def test_versioned_crd_detection_reports_missing_or_unestablished_crds_as_absent():
    missing = _detect_versioned_crds(_versioned_crd_items(omit=(_ROUTER_CRD,)))
    assert missing.state == detection.COMPONENT_STATE_ABSENT
    assert missing.metadata["versionVerified"] is False
    assert missing.metadata["requiredCrdVersions"] == _pinned_versions()
    assert missing.metadata["bundles"]["llm_d_router"]["status"] == "missing"
    assert missing.metadata["bundles"]["gateway_api"]["status"] == "match"

    unestablished = _detect_versioned_crds(_versioned_crd_items(not_established=(_INFERENCEPOOLS_CRD,)))
    assert unestablished.state == detection.COMPONENT_STATE_ABSENT
    assert unestablished.metadata["bundles"]["gateway_api_inference_extension"]["status"] == "missing"


def test_versioned_crd_missing_annotation_is_unverified_skip_but_legacy_spec_is_unchanged():
    unverified = _detect_versioned_crds(_versioned_crd_items(no_annotation=(_INFERENCEPOOLS_CRD,)))
    assert unverified.state == detection.COMPONENT_STATE_SKIPPED
    assert unverified.action() == "skip"
    assert unverified.metadata["versionVerified"] is False
    assert unverified.metadata["versionSource"] == "crd-annotation"
    assert unverified.metadata["bundles"]["gateway_api_inference_extension"]["status"] == "unverified"
    assert unverified.metadata["bundles"]["gateway_api"]["status"] == "match"
    assert _INFERENCEPOOLS_CRD in (unverified.detail or "")
    assert "inference.networking.k8s.io/bundle-version" in (unverified.detail or "")

    legacy_spec = _versioned_crd_spec(version_required=False)
    legacy = _detect_versioned_crds(_versioned_crd_items(no_annotation=(_INFERENCEPOOLS_CRD,)), legacy_spec)
    assert legacy.state == detection.COMPONENT_STATE_SKIPPED
    assert "versionVerified" not in legacy.metadata


@pytest.mark.asyncio
async def test_versioned_crd_detection_discovery_fallback_marks_version_unverified():
    class Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "--raw"]:
                path = argv[3]
                group = path.rsplit("/apis/", 1)[-1].partition("/")[0]
                resources = []
                if group == "gateway.networking.k8s.io":
                    resources = [{"name": "gateways"}, {"name": "httproutes"}]
                elif group == "inference.networking.k8s.io":
                    resources = [{"name": "inferencepools"}]
                elif group == "llm-d.ai":
                    resources = [{"name": "inferencemodelrewrites"}]
                return CommandResult(tuple(argv), 0, json.dumps({"resources": resources}), "")
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    spec = _versioned_crd_spec()
    served = await detection.detect_component(detection._Inventory(runner=Runner()), spec)

    assert served.state == detection.COMPONENT_STATE_SKIPPED
    assert "API discovery proves" in (served.detail or "")
    assert "version unverifiable" in (served.detail or "") or "unverifiable" in (served.detail or "")
    assert served.metadata["versionVerified"] is False
    assert served.metadata["versionSource"] == "api-discovery"
    assert served.metadata["requiredCrdVersions"] == _pinned_versions()
    assert served.metadata["crdVersions"] == {}
    assert all(bundle["status"] == "unverified" for bundle in served.metadata["bundles"].values())


def _verified_metadata(pinned=None, *, detected=None):
    pinned = pinned or _pinned_versions()
    detected = detected or dict(pinned)
    spec = _versioned_crd_spec()
    statuses = {name: "match" for name, _ in spec.crd_versions}
    return detection._crd_metadata(
        spec,
        crd_versions=detected,
        statuses=statuses,
        version_verified=True,
        version_source="crd-annotation",
    )


def test_crd_record_serialization_writes_flat_fields_and_omits_unverified_or_unhealthy():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    data = detection.admin_verification_data({spec.key: verified}, plan_hash="hash", cluster_id="c")
    assert data["component.stack.crds.versionVerified"] == "true"
    assert data["component.stack.crds.versionSource"] == "crd-annotation"
    assert data["component.stack.crds.crdVersions"] == detection._encode_crd_version_map(_pinned_versions())
    assert data["component.stack.crds.requiredCrdVersions"] == detection._encode_crd_version_map(_pinned_versions())
    assert "component.stack.crds.bundles" not in data

    unverified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    outgoing = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    assert spec.key not in detection.admin_verification_data({spec.key: unverified}, plan_hash="h", cluster_id="c")
    assert spec.key not in detection.admin_verification_data({spec.key: outgoing}, plan_hash="h", cluster_id="c")
    other = detection.ComponentDetection(
        key="other", title="Other", state=detection.COMPONENT_STATE_SKIPPED, namespace=spec.namespace
    )
    marker = detection.marker_component_data({spec.key: unverified, "other": other})
    assert f"component.{detection._marker_key(spec.key)}.key" not in marker
    assert marker["component.other.key"] == "other"
    marker_verified = detection.marker_component_data({spec.key: verified})
    parsed = detection.read_marker_components(marker_verified)[spec.key]
    assert parsed["metadata"]["versionVerified"] is True
    assert parsed["metadata"]["crdVersions"] == _pinned_versions()
    assert parsed["metadata"]["versionSource"] == "crd-annotation"


def test_merge_admin_record_results_validates_pinned_crd_records():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    record = {
        **detection.marker_component_data({spec.key: verified}),
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
    }
    live_unknown = {
        spec.key: detection.ComponentDetection(
            key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN, namespace=spec.namespace
        )
    }
    merged = detection.merge_admin_record_results(live_unknown, record, [spec], cluster_id="abc12345")
    assert merged[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert merged[spec.key].metadata["versionVerified"] is True
    assert merged[spec.key].metadata["versionSource"] == detection.ADMIN_VERIFICATION_SOURCE
    assert merged[spec.key].metadata["source"] == detection.ADMIN_VERIFICATION_SOURCE
    assert merged[spec.key].metadata["verifiedAt"] == "2026-02-01T00:00:00Z"
    assert merged[spec.key].metadata["requiredCrdVersions"] == _pinned_versions()
    assert merged[spec.key].metadata["crdVersions"] == _pinned_versions()
    assert all(bundle["status"] == "match" for bundle in merged[spec.key].metadata["bundles"].values())

    live_unverified = {
        spec.key: detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=detection.COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            metadata={**_verified_metadata(), "versionVerified": False},
        )
    }
    merged_unverified = detection.merge_admin_record_results(live_unverified, record, [spec], cluster_id="abc12345")
    assert merged_unverified[spec.key].metadata["versionVerified"] is True

    # Old-pin and versionless healthy records never prove the current pin.
    old_pins = dict.fromkeys(_pinned_versions(), "v1.6.2")
    old_verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(pinned=old_pins, detected=old_pins),
    )
    old_record = {
        **detection.marker_component_data({spec.key: old_verified}),
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
    }
    downgraded = detection.merge_admin_record_results(live_unknown, old_record, [spec], cluster_id="abc12345")
    assert downgraded[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert downgraded[spec.key].metadata["versionVerified"] is False
    assert downgraded[spec.key].metadata["versionSource"] == "crd-annotation"
    assert downgraded[spec.key].metadata["requiredCrdVersions"] == _pinned_versions()
    assert all(bundle["status"] == "unverified" for bundle in downgraded[spec.key].metadata["bundles"].values())
    assert "re-verification" in (downgraded[spec.key].detail or "")

    versionless_record = {
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
        f"component.{detection._marker_key(spec.key)}.key": spec.key,
        f"component.{detection._marker_key(spec.key)}.state": "skipped-existing",
        f"component.{detection._marker_key(spec.key)}.namespace": spec.namespace,
    }
    versionless = detection.merge_admin_record_results(live_unknown, versionless_record, [spec], cluster_id="abc12345")
    assert versionless[spec.key].metadata["versionVerified"] is False
    assert versionless[spec.key].metadata["versionSource"] == detection.ADMIN_VERIFICATION_SOURCE
    assert versionless[spec.key].metadata["requiredCrdVersions"] == _pinned_versions()

    kept_unverified = detection.merge_admin_record_results(
        live_unverified, versionless_record, [spec], cluster_id="abc12345"
    )
    assert kept_unverified[spec.key] is live_unverified[spec.key]

    for state in (
        detection.COMPONENT_STATE_ABSENT,
        detection.COMPONENT_STATE_OUTDATED,
        detection.COMPONENT_STATE_VERSION_MISMATCH,
        detection.COMPONENT_STATE_VERSION_UNKNOWN,
        detection.COMPONENT_STATE_UNHEALTHY,
    ):
        live = {
            spec.key: detection.ComponentDetection(
                key=spec.key, title=spec.title, state=state, namespace=spec.namespace
            )
        }
        merged_live = detection.merge_admin_record_results(live, record, [spec], cluster_id="abc12345")
        assert merged_live[spec.key] is live[spec.key]
        assert merged_live[spec.key].state == state


def test_authoritative_crd_entries_require_verified_metadata():
    spec = _versioned_crd_spec()
    unverified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    payload = detection.detection_payload({spec.key: unverified}, "plan-hash")
    assert spec.key not in payload["authoritative"]

    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    verified_payload = detection.detection_payload({spec.key: verified}, "plan-hash")
    assert verified_payload["authoritative"][spec.key]["metadata"]["versionVerified"] is True
    preserved = detection.detection_payload({spec.key: unverified}, "plan-hash", existing=verified_payload)
    assert preserved["authoritative"][spec.key]["metadata"]["versionVerified"] is True


def test_merge_authoritative_results_validates_crd_pins_and_never_overrides_live_errors():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    stored = detection.detection_payload({spec.key: verified}, "plan-hash")
    unknown = {
        spec.key: detection.ComponentDetection(
            key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN, namespace=spec.namespace
        )
    }
    merged = detection.merge_authoritative_results(unknown, stored, [spec])
    assert merged[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert merged[spec.key].metadata["versionVerified"] is True
    assert merged[spec.key].metadata["requiredCrdVersions"] == _pinned_versions()
    assert all(bundle["status"] == "match" for bundle in merged[spec.key].metadata["bundles"].values())

    unverified_skip = {
        spec.key: detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=detection.COMPONENT_STATE_SKIPPED,
            namespace=spec.namespace,
            metadata={**_verified_metadata(), "versionVerified": False},
        )
    }
    upgraded = detection.merge_authoritative_results(unverified_skip, stored, [spec])
    assert upgraded[spec.key].metadata["versionVerified"] is True

    old_pins = dict.fromkeys(_pinned_versions(), "v1.6.2")
    stale = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(pinned=old_pins, detected=old_pins),
    )
    stale_stored = detection.detection_payload({spec.key: stale}, "plan-hash")
    downgraded = detection.merge_authoritative_results(unknown, stale_stored, [spec])
    assert downgraded[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert downgraded[spec.key].metadata["versionVerified"] is False
    assert downgraded[spec.key].metadata["requiredCrdVersions"] == _pinned_versions()
    assert all(bundle["status"] == "unverified" for bundle in downgraded[spec.key].metadata["bundles"].values())

    versionless_stored = {
        "authoritative": {
            spec.key: {
                "namespace": spec.namespace,
                "version": None,
                "requiredVersion": None,
                "state": detection.COMPONENT_STATE_SKIPPED,
                "source": "admin",
            }
        }
    }
    downgraded_versionless = detection.merge_authoritative_results(unknown, versionless_stored, [spec])
    assert downgraded_versionless[spec.key].metadata["versionVerified"] is False

    for state in (
        detection.COMPONENT_STATE_ABSENT,
        detection.COMPONENT_STATE_OUTDATED,
        detection.COMPONENT_STATE_VERSION_MISMATCH,
        detection.COMPONENT_STATE_UNHEALTHY,
    ):
        live = {
            spec.key: detection.ComponentDetection(
                key=spec.key, title=spec.title, state=state, namespace=spec.namespace
            )
        }
        merged_live = detection.merge_authoritative_results(live, stored, [spec])
        assert merged_live[spec.key] is live[spec.key]
        assert merged_live[spec.key].state == state


def test_fresh_components_validates_versioned_crd_authoritative_entries():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    authoritative = detection.detection_payload({spec.key: verified}, "plan-hash")["authoritative"]

    unverified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )

    def stored_for(result):
        cache_payload = detection.detection_payload({spec.key: result}, "plan-hash")
        return {"cache": cache_payload["cache"], "authoritative": authoritative}

    upgraded = detection.fresh_components(stored_for(unverified), "plan-hash", specs=[spec])
    assert upgraded[spec.key]["state"] == detection.COMPONENT_STATE_SKIPPED
    assert upgraded[spec.key]["metadata"]["versionVerified"] is True

    unknown = detection.ComponentDetection(
        key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN, namespace=spec.namespace
    )
    upgraded_unknown = detection.fresh_components(stored_for(unknown), "plan-hash", specs=[spec])
    assert upgraded_unknown[spec.key]["metadata"]["versionVerified"] is True

    absent = detection.ComponentDetection(
        key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_ABSENT, namespace=spec.namespace
    )
    kept_absent = detection.fresh_components(stored_for(absent), "plan-hash", specs=[spec])
    assert kept_absent[spec.key]["state"] == detection.COMPONENT_STATE_ABSENT

    outgoing = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    kept_outdated = detection.fresh_components(stored_for(outgoing), "plan-hash", specs=[spec])
    assert kept_outdated[spec.key]["state"] == detection.COMPONENT_STATE_OUTDATED

    old_pins = dict.fromkeys(_pinned_versions(), "v1.6.2")
    stale = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(pinned=old_pins, detected=old_pins),
    )
    stale_authoritative = detection.detection_payload({spec.key: stale}, "plan-hash")["authoritative"]
    cache_payload = detection.detection_payload({spec.key: unverified}, "plan-hash")
    kept_unverified = detection.fresh_components(
        {"cache": cache_payload["cache"], "authoritative": stale_authoritative},
        "plan-hash",
        specs=[spec],
    )
    assert kept_unverified[spec.key]["metadata"]["versionVerified"] is False


def test_detection_summary_lists_outdated_as_install():
    outdated = detection.ComponentDetection(
        key="stack.crds",
        title="Pinned llm-d stack CRDs",
        state=detection.COMPONENT_STATE_OUTDATED,
    )
    absent = detection.ComponentDetection(
        key="lws",
        title="LeaderWorkerSet",
        state=detection.COMPONENT_STATE_ABSENT,
    )
    summary = detection.detection_summary({"stack.crds": outdated, "lws": absent})
    assert summary["install"] == ["stack.crds", "lws"]
    assert summary["components"][0]["action"] == "upgrade"


def test_bash_versioned_crd_detection_matches_python_states_metadata_and_keys(tmp_path):
    spec = _versioned_crd_spec()
    script = "\n".join(detection.render_admin_detection_lines([spec]))
    assert r"metadata.annotations.inference\.networking\.k8s\.io/bundle-version" in script
    assert r"metadata.annotations.llm-d\.ai/bundle-version" in script

    matched = _bash_detect_record(tmp_path, spec, "crd_bundles")
    assert matched["state"] == detection.COMPONENT_STATE_SKIPPED
    meta = _parse_bash_meta(matched["meta"])
    assert meta["versionVerified"] == "true"
    assert meta["versionSource"] == "crd-annotation"
    assert detection._decode_crd_version_map(meta["crdVersions"]) == _pinned_versions()
    assert detection._decode_crd_version_map(meta["requiredCrdVersions"]) == _pinned_versions()

    gateway_older = _bash_detect_record(tmp_path, spec, "crd_bundles", {"GATEWAY_VERSION": "v1.6.2"})
    assert gateway_older["state"] == detection.COMPONENT_STATE_OUTDATED
    assert "installed bundle version v1.6.2" in (gateway_older["detail"] or "")
    assert "pinned v1.7.0" in (gateway_older["detail"] or "")
    older_meta = _parse_bash_meta(gateway_older["meta"])
    assert older_meta["versionVerified"] == "false"
    assert older_meta["versionSource"] == "crd-annotation"

    router_older = _bash_detect_record(tmp_path, spec, "crd_bundles", {"ROUTER_VERSION": "v1.0.0"})
    assert router_older["state"] == detection.COMPONENT_STATE_OUTDATED
    assert _ROUTER_CRD in (router_older["detail"] or "")
    assert "v1.1.0" in (router_older["detail"] or "")

    newer = _bash_detect_record(tmp_path, spec, "crd_bundles", {"GATEWAY_VERSION": "v1.8.0"})
    assert newer["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert "newer" in (newer["detail"] or "")
    assert "never downgrades" in (newer["detail"] or "")

    mixed = _bash_detect_record(
        tmp_path,
        spec,
        "crd_bundles",
        {"GATEWAY_VERSION": "v1.6.2", "ROUTER_VERSION": "v1.2.0"},
    )
    assert mixed["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert "never downgrades" in (mixed["detail"] or "")

    unverified = _bash_detect_record(tmp_path, spec, "crd_bundles", {"GIE_ANNOTATION": "0"})
    assert unverified["state"] == detection.COMPONENT_STATE_OUTDATED
    assert _INFERENCEPOOLS_CRD in (unverified["detail"] or "")
    assert "inference.networking.k8s.io/bundle-version" in (unverified["detail"] or "")
    assert "version could not be verified" in (unverified["detail"] or "")
    assert "will apply the pinned" in (unverified["detail"] or "")
    unverified_meta = _parse_bash_meta(unverified["meta"])
    assert unverified_meta["versionVerified"] == "false"


def test_bash_outdated_is_neither_skip_nor_error_and_installed_accepts_metadata(tmp_path):
    spec = _versioned_crd_spec()
    lines = detection.render_admin_detection_lines([spec])
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(lines)
        + "\n"
        + 'if lens_state_is_skip "outdated"; then echo skip=true; else echo skip=false; fi\n'
        + 'if lens_state_is_error "outdated"; then echo error=true; else echo error=false; fi\n'
        + 'if lens_state_is_skip "skipped-existing"; then echo existing_skip=true; fi\n'
        + 'if lens_state_is_error "version-mismatch"; then echo mismatch_error=true; fi\n'
        + "lens_component_installed stack.crds '' lens-ns 'versionVerified=true;versionSource=lens-apply;'\n"
        + 'printf "line=%s\\n" "${MARKER_COMPONENT_LINES[0]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    assert "skip=false" in result.stdout
    assert "error=false" in result.stdout
    assert "existing_skip=true" in result.stdout
    assert "mismatch_error=true" in result.stdout
    line = next(line for line in result.stdout.splitlines() if line.startswith("line="))
    assert line.count("|") == 8
    assert line.endswith("|versionVerified=true;versionSource=lens-apply;")


@pytest.mark.asyncio
async def test_versioned_crd_discovery_missing_marks_only_the_failing_bundle_missing():
    class Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "--raw"]:
                path = argv[3]
                if "gateway.networking.k8s.io/v1" in path:
                    resources = [{"name": "gateways"}, {"name": "httproutes"}]
                elif "inference.networking.k8s.io/v1" in path:
                    resources = [{"name": "inferencepools"}]
                else:
                    resources = [{"name": "other"}]
                return CommandResult(tuple(argv), 0, json.dumps({"resources": resources}), "")
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    result = await detection.detect_component(detection._Inventory(runner=Runner()), _versioned_crd_spec())

    assert result.state == detection.COMPONENT_STATE_ABSENT
    assert result.metadata["versionVerified"] is False
    assert result.metadata["versionSource"] == "api-discovery"
    assert result.metadata["crdVersions"] == {}
    assert result.metadata["requiredCrdVersions"] == _pinned_versions()
    assert result.metadata["bundles"]["gateway_api"]["status"] == "unverified"
    assert result.metadata["bundles"]["gateway_api_inference_extension"]["status"] == "unverified"
    assert result.metadata["bundles"]["llm_d_router"]["status"] == "missing"


def test_bash_versioned_crd_discovery_missing_matches_python(tmp_path):
    spec = _versioned_crd_spec()
    record = _bash_detect_record(tmp_path, spec, "crd_bundles_discovery")
    assert record["state"] == detection.COMPONENT_STATE_ABSENT
    meta = _parse_bash_meta(record["meta"])
    assert meta["versionVerified"] == "false"
    assert meta["versionSource"] == "api-discovery"
    assert detection._decode_crd_version_map(meta.get("requiredCrdVersions", "")) == _pinned_versions()
    assert detection._decode_crd_version_map(meta.get("crdVersions", "")) == {}


@pytest.mark.asyncio
async def test_persisted_admin_record_drops_stale_verified_crd_entry_after_live_drift():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    existing = {
        **detection.marker_component_data({spec.key: verified}),
        "op.gateway.crds.state": "done",
        "op.gateway.crds.clusterId": "abc12345",
        "namespace.lens-system-abc12345.name": "lens-system-abc12345",
        "component.removed.key": "removed",
        "component.removed.state": "skipped-existing",
    }

    class Runner:
        def __init__(self):
            self.applied = None

        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "configmap"]:
                return CommandResult(tuple(argv), 0, json.dumps({"data": existing}), "")
            if argv[:2] == ["kubectl", "apply"]:
                self.applied = json.loads(input)
                return CommandResult(tuple(argv), 0, "", "")
            return CommandResult(tuple(argv), 0, "{}", "")

    runner = Runner()
    drifted = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        version="v1.6.2",
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    applied = await detection.persist_admin_verification_record(
        runner,
        _plan(),
        plan_hash="h" * 64,
        cluster_id="abc12345",
        results={spec.key: drifted},
    )
    assert applied is True
    written = runner.applied["data"]
    assert not any(key.startswith("component.stack.crds.") for key in written)
    # Entries for components outside this plan are shared with other records.
    assert written["component.removed.key"] == "removed"
    assert written["op.gateway.crds.state"] == "done"
    assert written["namespace.lens-system-abc12345.name"] == "lens-system-abc12345"

    # A later restricted/discovery-only read gets an unverified skip, not a
    # verified reuse from the stale administrator record.
    class DiscoveryRunner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "--raw"]:
                path = argv[3]
                if "gateway.networking.k8s.io/v1" in path:
                    resources = [{"name": "gateways"}, {"name": "httproutes"}]
                elif "inference.networking.k8s.io/v1" in path:
                    resources = [{"name": "inferencepools"}]
                else:
                    resources = [{"name": "inferencemodelrewrites"}]
                return CommandResult(tuple(argv), 0, json.dumps({"resources": resources}), "")
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    discovery = await detection.detect_component(detection._Inventory(runner=DiscoveryRunner()), spec)
    merged = detection.merge_admin_record_results({spec.key: discovery}, written, [spec], cluster_id="abc12345")
    assert merged[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert merged[spec.key].metadata["versionVerified"] is False
    assert "Reused from" not in (merged[spec.key].detail or "")


def test_authoritative_crd_proof_is_cleared_after_live_drift_and_provenance_is_preserved():
    spec = _versioned_crd_spec()
    admin_verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata={
            **_verified_metadata(),
            "source": "admin-record",
            "verifiedAt": "2026-02-01T00:00:00Z",
            "versionSource": "admin-record",
        },
    )
    stored = detection.detection_payload({spec.key: admin_verified}, "plan-hash")

    # Verified administrator provenance is preserved when reused through the
    # authoritative cache entry that detection_payload labels source="lens".
    unknown = {
        spec.key: detection.ComponentDetection(
            key=spec.key, title=spec.title, state=detection.COMPONENT_STATE_UNKNOWN, namespace=spec.namespace
        )
    }
    merged = detection.merge_authoritative_results(unknown, stored, [spec])
    assert merged[spec.key].metadata["versionVerified"] is True
    assert merged[spec.key].metadata["source"] == "admin-record"
    assert merged[spec.key].metadata["verifiedAt"] == "2026-02-01T00:00:00Z"

    for state in (
        detection.COMPONENT_STATE_ABSENT,
        detection.COMPONENT_STATE_OUTDATED,
        detection.COMPONENT_STATE_VERSION_MISMATCH,
    ):
        non_match = detection.ComponentDetection(
            key=spec.key,
            title=spec.title,
            state=state,
            namespace=spec.namespace,
            metadata={**_verified_metadata(), "versionVerified": False},
        )
        payload = detection.detection_payload({spec.key: non_match}, "plan-hash", existing=stored)
        entry = payload["authoritative"][spec.key]
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        assert metadata.get("versionVerified") is not True
        assert "crdVersions" not in metadata
        assert "verifiedAt" not in metadata

        downgraded = detection.merge_authoritative_results(unknown, payload, [spec])
        assert downgraded[spec.key].state == detection.COMPONENT_STATE_SKIPPED
        assert downgraded[spec.key].metadata["versionVerified"] is False
        assert "re-verification" in (downgraded[spec.key].detail or "")

    installed = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_INSTALLED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "source": "admin-record"},
    )
    installed_stored = detection.detection_payload({spec.key: installed}, "plan-hash")
    drifted = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    cleared_payload = detection.detection_payload({spec.key: drifted}, "plan-hash", existing=installed_stored)
    installed_entry = cleared_payload["authoritative"][spec.key]
    assert installed_entry["state"] == detection.COMPONENT_STATE_INSTALLED
    assert "versionVerified" not in (installed_entry.get("metadata") or {})


def _record_plan():
    return _plan(
        stack={
            "lwsEnabled": True,
            "lwsVersion": "v1.0.0",
            "ippVersion": "0.3.0",
            "crdsEnabled": True,
        }
    )


class _UpdatingRecordRunner:
    """Emulates kubectl apply three-way merge and merge patches on a ConfigMap.

    ``kubectl apply`` only removes live keys that were present in the previous
    ``last-applied-configuration`` and are absent from the new manifest. Live
    keys absent from both are preserved (for example keys added by the admin
    script through ``kubectl patch --type merge``). A merge patch deletes keys
    whose value is ``null``.
    """

    def __init__(self, data, *, last_applied=None):
        self.data = {str(key): str(value) for key, value in data.items()}
        self.last_applied = (
            dict(self.data) if last_applied is None else {str(key): str(value) for key, value in last_applied.items()}
        )
        self.applied: list[dict] = []
        self.patches: list[dict] = []
        self.calls: list[list[str]] = []

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        self.calls.append(argv)
        if argv[:3] == ["kubectl", "get", "configmap"]:
            return CommandResult(tuple(argv), 0, json.dumps({"data": self.data}), "")
        if argv[:2] == ["kubectl", "apply"]:
            manifest = json.loads(input)
            self.applied.append(manifest)
            desired = {str(key): str(value) for key, value in manifest["data"].items()}
            live = dict(self.data)
            for key in self.last_applied:
                if key not in desired:
                    live.pop(key, None)
            live.update(desired)
            self.data = live
            self.last_applied = dict(desired)
            return CommandResult(tuple(argv), 0, "", "")
        if argv[:3] == ["kubectl", "patch", "configmap"]:
            payload = json.loads(argv[argv.index("-p") + 1])
            self.patches.append(payload)
            for key, value in payload.get("data", {}).items():
                if value is None:
                    self.data.pop(key, None)
                else:
                    self.data[str(key)] = str(value)
            return CommandResult(tuple(argv), 0, json.dumps({"kind": "ConfigMap"}), "")
        return CommandResult(tuple(argv), 0, "{}", "")


@pytest.mark.asyncio
async def test_write_capable_unverified_crd_skip_preserves_verified_record_and_merges(monkeypatch):
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    existing = {
        **detection.marker_component_data({spec.key: verified}),
        "status": "complete",
        "planHash": "old-hash",
        "completedAt": "2026-01-01T00:00:00Z",
        "clusterId": "abc12345",
    }
    runner = _UpdatingRecordRunner(existing)
    unverified_skip = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=detection._crd_metadata(
            spec,
            default_status="unverified",
            version_verified=False,
            version_source="api-discovery",
        ),
    )

    async def fake_detect(_runner, _plan, **_kwargs):
        return {spec.key: unverified_skip}

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    merged, _evidence = await detection.detect_components_with_admin_record_and_record(
        runner,
        _record_plan(),
        plan_hash="h" * 64,
        cluster_id="abc12345",
        persist_record=True,
    )

    assert runner.applied
    written = runner.applied[-1]["data"]
    assert written["component.stack.crds.versionVerified"] == "true"
    assert written["component.stack.crds.crdVersions"] == detection._encode_crd_version_map(_pinned_versions())
    assert merged[spec.key].state == detection.COMPONENT_STATE_SKIPPED
    assert merged[spec.key].metadata["versionVerified"] is True


def test_unrelated_plan_component_record_entry_survives_pruning():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    existing = {
        **detection.marker_component_data({spec.key: verified}),
        "component.gateway-envoy-ai-gateway.key": "gateway:envoy-ai-gateway",
        "component.gateway-envoy-ai-gateway.state": "skipped-existing",
        "component.gateway-envoy-ai-gateway.version": "v0.7.0",
        "op.gateway.crds.state": "done",
    }
    runner = _UpdatingRecordRunner(existing)
    outdated = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )

    applied = asyncio_run(
        detection.persist_admin_verification_record(
            runner,
            _record_plan(),
            plan_hash="h" * 64,
            cluster_id="abc12345",
            results={spec.key: outdated},
        )
    )
    assert applied is True
    written = runner.applied[-1]["data"]
    assert not any(key.startswith("component.stack.crds.") for key in written)
    assert written["component.gateway-envoy-ai-gateway.key"] == "gateway:envoy-ai-gateway"
    assert written["component.gateway-envoy-ai-gateway.version"] == "v0.7.0"
    assert written["op.gateway.crds.state"] == "done"


@pytest.mark.asyncio
async def test_incomplete_detection_prunes_stale_crd_record_without_overwriting_header(monkeypatch):
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    existing = {
        **detection.marker_component_data({spec.key: verified}),
        "component.lws.key": "lws",
        "component.lws.state": "skipped-existing",
        "component.lws.namespace": "lws-system",
        "component.gateway-envoy-ai-gateway.key": "gateway:envoy-ai-gateway",
        "component.gateway-envoy-ai-gateway.state": "skipped-existing",
        "op.gateway.crds.state": "done",
        "status": "complete",
        "planHash": "old-plan-hash",
        "completedAt": "2026-01-01T00:00:00Z",
        "clusterId": "abc12345",
    }
    runner = _UpdatingRecordRunner(existing)
    outdated = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_OUTDATED,
        namespace=spec.namespace,
        metadata={**_verified_metadata(), "versionVerified": False},
    )
    unknown_lws = detection.ComponentDetection(
        key="lws",
        title="LeaderWorkerSet",
        state=detection.COMPONENT_STATE_UNKNOWN,
        namespace=spec.namespace,
    )
    unknown_nfd = detection.ComponentDetection(
        key="nfd",
        title="Node Feature Discovery",
        state=detection.COMPONENT_STATE_UNKNOWN,
        namespace=spec.namespace,
    )

    async def fake_detect(_runner, _plan, **_kwargs):
        return {
            spec.key: outdated,
            "lws": unknown_lws,
            "nfd": unknown_nfd,
        }

    monkeypatch.setattr(detection, "detect_components", fake_detect)
    await detection.detect_components_with_admin_record_and_record(
        runner,
        _record_plan(),
        plan_hash="new-plan-hash",
        cluster_id="abc12345",
        persist_record=True,
    )

    assert len(runner.applied) == 1
    written = runner.applied[-1]["data"]
    assert not any(key.startswith("component.stack.crds.") for key in written)
    assert not any(key.startswith("component.nfd.") for key in written)
    assert written["component.lws.key"] == "lws"
    assert written["component.lws.state"] == "skipped-existing"
    assert written["component.gateway-envoy-ai-gateway.key"] == "gateway:envoy-ai-gateway"
    assert written["op.gateway.crds.state"] == "done"
    assert written["planHash"] == "old-plan-hash"
    assert written["completedAt"] == "2026-01-01T00:00:00Z"
    assert written["status"] == "complete"
    assert runner.patches == [{"data": {key: None for key in existing if key.startswith("component.stack.crds.")}}]
    assert not any(key.startswith("component.stack.crds.") for key in runner.data)


@pytest.mark.asyncio
async def test_pruned_admin_patched_keys_are_explicitly_deleted_even_when_not_last_applied():
    spec = _versioned_crd_spec()
    verified = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        metadata=_verified_metadata(),
    )
    verified_fields = detection.marker_component_data({spec.key: verified})
    existing = {
        **verified_fields,
        "component.gateway-envoy-ai-gateway.key": "gateway:envoy-ai-gateway",
        "component.gateway-envoy-ai-gateway.state": "skipped-existing",
        "op.gateway.crds.state": "done",
        "status": "complete",
        "planHash": "old-plan-hash",
        "completedAt": "2026-01-01T00:00:00Z",
        "clusterId": "abc12345",
    }
    # Simulate the admin script patching component entries live without they
    # ever entering last-applied-configuration.
    last_applied = {
        key: value
        for key, value in existing.items()
        if key not in verified_fields and not key.startswith("component.stack.crds.")
    }
    runner = _UpdatingRecordRunner(existing, last_applied=last_applied)
    drifted = detection.ComponentDetection(
        key=spec.key,
        title=spec.title,
        state=detection.COMPONENT_STATE_VERSION_MISMATCH,
        namespace=spec.namespace,
        version="v1.6.2",
        required_version=spec.required_version,
        metadata={**_verified_metadata(), "versionVerified": False},
    )

    applied = await detection.persist_admin_verification_record(
        runner,
        _record_plan(),
        plan_hash="h" * 64,
        cluster_id="abc12345",
        results={spec.key: drifted},
    )

    assert applied is True
    assert not any(key.startswith("component.stack.crds.") for key in runner.applied[-1]["data"])
    expected_removed = sorted(verified_fields)
    assert runner.patches == [{"data": dict.fromkeys(expected_removed)}]
    patch_argv = next(call for call in runner.calls if call[:2] == ["kubectl", "patch"])
    assert patch_argv == [
        "kubectl",
        "patch",
        "configmap",
        detection.ADMIN_VERIFICATION_CONFIGMAP,
        "-n",
        _record_plan().lens_namespace,
        "--type",
        "merge",
        "-p",
        json.dumps({"data": dict.fromkeys(expected_removed)}),
    ]
    # Without the explicit patch, apply would have kept the admin-patched keys.
    assert not any(key.startswith("component.stack.crds.") for key in runner.data)
    assert runner.data["component.gateway-envoy-ai-gateway.key"] == "gateway:envoy-ai-gateway"
    assert runner.data["op.gateway.crds.state"] == "done"
    assert runner.data["clusterId"] == "abc12345"


def _lws_plan(lws_version="v1.1.0"):
    return _plan(
        stack={
            "lwsEnabled": True,
            "lwsVersion": lws_version,
            "ippVersion": "0.3.0",
            "crdsEnabled": True,
        }
    )


def _lws_spec(plan=None, *, version_signal="lws"):
    plan = plan or _lws_plan()
    spec = next(spec for spec in detection.component_specs(plan) if spec.key == "lws")
    if version_signal is None:
        return detection.DetectionSpec(
            key=spec.key,
            title=spec.title,
            namespace=spec.namespace,
            kind=spec.kind,
            required_version=spec.required_version,
            selector=spec.selector,
            name_contains=spec.name_contains,
            release_names=spec.release_names,
            api_group=spec.api_group,
            service_name_contains=spec.service_name_contains,
            upgradeable_namespace=spec.upgradeable_namespace,
        )
    return spec


def _lws_deployment(
    namespace,
    *,
    name="lws-controller-manager",
    version_label=None,
    image=None,
    ready=1,
    desired=1,
):
    labels = {"app.kubernetes.io/name": "lws"}
    if version_label is not None:
        labels["app.kubernetes.io/version"] = version_label
    containers = [{"image": image}] if image else []
    return {
        "metadata": {"name": name, "namespace": namespace, "generation": 1, "labels": labels},
        "spec": {"replicas": desired, "template": {"spec": {"containers": containers}}},
        "status": {"readyReplicas": ready, "observedGeneration": 1},
    }


class _LwsRunner(FakeRunner):
    def __init__(
        self,
        objects=None,
        *,
        forbidden=(),
        cluster_wide_forbidden=(),
        helm=None,
        groups=("leaderworkerset.x-k8s.io",),
    ):
        super().__init__(objects, forbidden=forbidden, helm=helm)
        self.cluster_wide_forbidden = set(cluster_wide_forbidden)
        self.groups = tuple(groups)

    async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
        argv = list(argv)
        if argv[:3] == ["kubectl", "get", "--raw"]:
            self.calls.append(argv)
            path = argv[3] if len(argv) > 3 else ""
            payload = {"groups": [{"name": group} for group in self.groups]} if path == "/apis" else {"resources": []}
            return CommandResult(tuple(argv), 0, json.dumps(payload), "")
        resource = argv[2] if len(argv) > 2 else ""
        if resource in self.cluster_wide_forbidden and "--all-namespaces" in argv:
            self.calls.append(argv)
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")
        return await super().run(argv, timeout=timeout, input=input)


def _detect_lws(spec, items, *, helm=None, forbidden=(), cluster_wide_forbidden=()):
    runner = _LwsRunner(
        _empty_objects(deployments={"items": list(items)}),
        forbidden=forbidden,
        cluster_wide_forbidden=cluster_wide_forbidden,
        helm=list(helm or ()),
    )
    return asyncio_run(detection.detect_component(detection._Inventory(runner=runner), spec))


def test_crd_metadata_unverified_and_versioned_component_requirements():
    assert detection.crd_metadata_unverified({"versionVerified": False}) is True
    assert detection.crd_metadata_unverified({"crdVersions": {}}) is True
    assert detection.crd_metadata_unverified({"versionVerified": True}) is False
    assert detection.crd_metadata_unverified({"other": 1}) is False
    assert detection.crd_metadata_unverified(None) is False

    plan = _lws_plan("v1.1.0")
    requirements = detection.versioned_component_requirements(plan)
    assert set(requirements) == set(detection.versioned_component_keys())
    assert detection.versioned_component_keys() == ("gateway.crds", "stack.crds", "lws.crds", "lws")

    gateway = requirements["gateway.crds"]
    assert gateway.kind == "crds"
    assert gateway.version_signal is None
    assert gateway.required_crd_versions
    assert all(version for version in gateway.required_crd_versions.values())
    assert gateway.spec is not None and gateway.spec.key == "gateway.crds"

    lws_crds = requirements["lws.crds"]
    assert lws_crds.kind == "crds"
    assert lws_crds.required_version == "v1.1.0"
    assert lws_crds.version_signal is None
    assert set(lws_crds.required_crd_versions) == {
        "leaderworkersets.leaderworkerset.x-k8s.io",
        "disaggregatedsets.disaggregatedset.x-k8s.io",
        "disaggregatedsetrolescalers.disaggregatedset.x-k8s.io",
    }
    assert set(lws_crds.required_crd_versions.values()) == {"v1.1.0"}
    assert lws_crds.crd_bundles[0][0] == "lws"
    assert set(lws_crds.crd_bundles[0][1]) == set(lws_crds.required_crd_versions)

    lws = requirements["lws"]
    assert lws.kind == "deployment"
    assert lws.version_signal == "lws"
    assert lws.upgradeable_namespace is True
    assert lws.required_version == "v1.1.0"
    assert lws.required_crd_versions == {}


def test_component_version_proof_current_for_crds_and_lws_controller():
    plan = _lws_plan("v1.1.0")
    requirements = detection.versioned_component_requirements(plan)
    lws_spec = next(spec for spec in detection.component_specs(plan) if spec.key == "lws")
    lws_crds_spec = next(spec for spec in detection.component_specs(plan) if spec.key == "lws.crds")
    pinned = detection._spec_required_crd_versions(lws_crds_spec)
    crd_entry = {
        "key": "lws.crds",
        "state": "skipped-existing",
        "metadata": {
            "versionVerified": True,
            "versionSource": "lens-apply",
            "crdVersions": dict(pinned),
            "requiredCrdVersions": dict(pinned),
        },
    }
    for state in ("skipped-existing", "running", "installed"):
        assert detection.component_version_proof_current(requirements["lws.crds"], {**crd_entry, "state": state})
    assert detection.component_version_proof_current(plan, crd_entry)
    for state in ("unknown", "absent", "outdated", "version-mismatch", "unhealthy", "version-unknown"):
        assert not detection.component_version_proof_current(requirements["lws.crds"], {**crd_entry, "state": state})
    assert not detection.component_version_proof_current(
        requirements["lws.crds"], {**crd_entry, "metadata": {**crd_entry["metadata"], "versionVerified": False}}
    )
    assert not detection.component_version_proof_current(
        requirements["lws.crds"],
        {**crd_entry, "metadata": {"versionSource": "lens-apply"}},
    )
    assert not detection.component_version_proof_current(
        requirements["lws.crds"],
        {
            **crd_entry,
            "metadata": {
                **crd_entry["metadata"],
                "requiredCrdVersions": dict.fromkeys(pinned, "v1.0.0"),
            },
        },
    )
    assert not detection.component_version_proof_current(
        requirements["lws.crds"],
        {
            **crd_entry,
            "metadata": {
                **crd_entry["metadata"],
                "crdVersions": dict.fromkeys(pinned, "v1.0.0"),
            },
        },
    )
    assert not detection.component_version_proof_current(
        requirements["lws.crds"], {**crd_entry, "metadata": {"versionSource": "lens-apply"}}
    )

    controller_entry = {
        "key": "lws",
        "state": "skipped-existing",
        "version": "v1.1.0",
        "requiredVersion": "v1.1.0",
        "metadata": {"versionVerified": True, "versionSource": "lws-deployment-label"},
    }
    for state in ("skipped-existing", "running", "installed"):
        assert detection.component_version_proof_current(requirements["lws"], {**controller_entry, "state": state})
    assert detection.component_version_proof_current(plan, controller_entry)
    assert detection.component_version_proof_current(lws_spec, controller_entry)
    other_spec = next(spec for spec in detection.component_specs(plan) if spec.key == "gateway.crds")
    assert detection.component_version_proof_current(other_spec, controller_entry) is False
    for state in ("unknown", "absent", "outdated", "version-mismatch", "unhealthy", "version-unknown"):
        assert not detection.component_version_proof_current(requirements["lws"], {**controller_entry, "state": state})
    assert not detection.component_version_proof_current(
        requirements["lws"],
        {**controller_entry, "metadata": {"versionVerified": False, "versionSource": "lws-deployment-label"}},
    )
    assert not detection.component_version_proof_current(
        requirements["lws"], {**controller_entry, "metadata": {"versionSource": "lws-deployment-label"}}
    )
    assert not detection.component_version_proof_current(requirements["lws"], {**controller_entry, "version": "v1.0.0"})
    assert not detection.component_version_proof_current(
        requirements["lws"], {**controller_entry, "requiredVersion": "v1.0.0"}
    )
    assert detection.component_version_proof_current(plan, controller_entry, key="lws") is True

    # ComponentDetection objects work as state info.
    verified_detection = detection.ComponentDetection(
        key="lws",
        title="LeaderWorkerSet",
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=lws_spec.namespace,
        version="v1.1.0",
        required_version="v1.1.0",
        metadata={"versionVerified": True, "versionSource": "lws-helm-release"},
    )
    assert detection.component_version_proof_current(plan, verified_detection)
    assert not detection.component_version_proof_current(
        plan,
        detection.ComponentDetection(
            key="lws",
            title="LeaderWorkerSet",
            state=detection.COMPONENT_STATE_SKIPPED,
            namespace=lws_spec.namespace,
            version="v1.1.0",
            required_version="v1.1.0",
            metadata={"versionVerified": False, "versionSource": "lws-helm-release"},
        ),
    )


def test_restricted_crd_reads_return_unverified_skipped_metadata():
    class Runner:
        async def run(self, argv, *, timeout=30, input=None):  # noqa: A002
            argv = list(argv)
            if argv[:3] == ["kubectl", "get", "--raw"]:
                path = argv[3] if len(argv) > 3 else ""
                resources = []
                if "gateway.networking.k8s.io/v1" in path:
                    resources = [{"name": "gateways"}, {"name": "httproutes"}]
                elif "inference.networking.k8s.io/v1" in path:
                    resources = [{"name": "inferencepools"}]
                elif "llm-d.ai/v1alpha2" in path:
                    resources = [{"name": "inferencemodelrewrites"}]
                elif "leaderworkerset.x-k8s.io/v1" in path:
                    resources = [{"name": "leaderworkersets"}]
                elif "disaggregatedset.x-k8s.io/v1" in path:
                    resources = [{"name": "disaggregatedsets"}]
                elif path == "/apis":
                    return CommandResult(
                        tuple(argv),
                        0,
                        json.dumps({"groups": [{"name": "leaderworkerset.x-k8s.io"}]}),
                        "",
                    )
                return CommandResult(tuple(argv), 0, json.dumps({"resources": resources}), "")
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): forbidden")

    plan = _lws_plan("v1.1.0")
    requirements = detection.versioned_component_requirements(plan)
    results = asyncio_run(detection.detect_components(Runner(), plan))

    for key in ("gateway.crds", "stack.crds", "lws.crds"):
        result = results[key]
        assert result.state == detection.COMPONENT_STATE_SKIPPED
        assert result.action() == "skip"
        assert result.is_error is False
        assert result.metadata["versionVerified"] is False
        assert result.metadata["versionSource"] == "api-discovery"
        assert result.metadata["crdVersions"] == {}
        assert result.metadata["requiredCrdVersions"] == requirements[key].required_crd_versions
        assert "missing" not in (result.detail or "").lower()


def test_lws_controller_version_signal_precedence_and_states():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    namespace = plan.lens_namespace
    helm_release = [
        {
            "name": "lws",
            "namespace": namespace,
            "chart": "lws-0.8.0",
            "app_version": "v1.1.0",
        }
    ]

    labelled = _detect_lws(
        spec,
        [
            _lws_deployment(
                namespace,
                version_label="v1.1.0",
                image="registry.example/lws:v0.9.0",
            )
        ],
        helm=[{"name": "lws", "namespace": namespace, "chart": "lws-0.8.0", "app_version": "v0.8.0"}],
    )
    assert labelled.state == detection.COMPONENT_STATE_SKIPPED
    assert labelled.version == "v1.1.0"
    assert labelled.metadata == {"versionVerified": True, "versionSource": "lws-deployment-label"}

    from_helm = _detect_lws(
        spec,
        [_lws_deployment(namespace, image="registry.example/lws:v0.9.0")],
        helm=helm_release,
    )
    assert from_helm.state == detection.COMPONENT_STATE_SKIPPED
    assert from_helm.version == "v1.1.0"
    assert from_helm.metadata == {"versionVerified": True, "versionSource": "lws-helm-release"}

    from_image = _detect_lws(
        spec,
        [_lws_deployment(namespace, image="registry.example/lws:v1.1.0")],
        helm=[],
    )
    assert from_image.state == detection.COMPONENT_STATE_SKIPPED
    assert from_image.version == "v1.1.0"
    assert from_image.metadata == {"versionVerified": True, "versionSource": "lws-image-tag"}

    older = _detect_lws(spec, [_lws_deployment(namespace, version_label="v1.0.0")])
    assert older.state == detection.COMPONENT_STATE_OUTDATED
    assert older.action() == "upgrade"
    assert older.version == "v1.0.0"
    assert older.metadata == {"versionVerified": False, "versionSource": "lws-deployment-label"}

    newer = _detect_lws(spec, [_lws_deployment(namespace, version_label="v1.2.0")])
    assert newer.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert newer.is_error is True
    assert newer.metadata["versionVerified"] is False

    unparseable = _detect_lws(spec, [_lws_deployment(namespace, version_label="latest")])
    assert unparseable.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert unparseable.metadata["versionVerified"] is False

    no_signal = _detect_lws(spec, [_lws_deployment(namespace)], helm=[])
    assert no_signal.state == detection.COMPONENT_STATE_SKIPPED
    assert no_signal.action() == "skip"
    assert no_signal.is_error is False
    assert no_signal.metadata["versionVerified"] is False
    assert "versionSource" not in no_signal.metadata


def test_lws_controller_namespace_fallback_and_external_namespace_rules():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    namespace = plan.lens_namespace
    readable_empty = _detect_lws(spec, [])
    assert readable_empty.state == detection.COMPONENT_STATE_ABSENT

    namespaced_match = _detect_lws(
        spec,
        [_lws_deployment(namespace, version_label="v1.1.0")],
        cluster_wide_forbidden=("deployments",),
    )
    assert namespaced_match.state == detection.COMPONENT_STATE_SKIPPED
    assert namespaced_match.version == "v1.1.0"
    assert namespaced_match.metadata["versionVerified"] is True
    assert namespaced_match.metadata["versionSource"] == "lws-deployment-label"

    fallback_empty = _detect_lws(
        spec,
        [],
        cluster_wide_forbidden=("deployments",),
    )
    assert fallback_empty.state == detection.COMPONENT_STATE_UNKNOWN
    assert fallback_empty.is_error is False
    assert fallback_empty.metadata == {"versionVerified": False}
    assert fallback_empty.detail == detection.CLUSTER_WIDE_UNKNOWN_DETAIL

    fallback_unavailable = _detect_lws(
        spec,
        [],
        forbidden=("deployments",),
    )
    assert fallback_unavailable.state == detection.COMPONENT_STATE_UNKNOWN
    assert fallback_unavailable.metadata == {"versionVerified": False}
    assert fallback_unavailable.detail == detection.CLUSTER_WIDE_UNKNOWN_DETAIL

    # A namespaced fallback only processes a match in the plan namespace; an
    # external object cannot be mistaken for the owned copy.
    external_filtered = _detect_lws(
        spec,
        [_lws_deployment("other-ns", version_label="v1.1.0")],
        cluster_wide_forbidden=("deployments",),
    )
    assert external_filtered.state == detection.COMPONENT_STATE_UNKNOWN
    assert external_filtered.metadata == {"versionVerified": False}

    external_older = _detect_lws(spec, [_lws_deployment("other-ns", version_label="v1.0.0")])
    assert external_older.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert external_older.is_error is True
    assert external_older.namespace == "other-ns"
    assert "other-ns" in (external_older.detail or "")

    external_equal = _detect_lws(spec, [_lws_deployment("other-ns", version_label="v1.1.0")])
    assert external_equal.state == detection.COMPONENT_STATE_SKIPPED
    assert external_equal.metadata == {
        "versionVerified": True,
        "versionSource": "lws-deployment-label",
    }

    external_upper = _detect_lws(spec, [_lws_deployment("other-ns", version_label="V1.1.0")])
    assert external_upper.state == detection.COMPONENT_STATE_SKIPPED
    assert external_upper.metadata == {
        "versionVerified": True,
        "versionSource": "lws-deployment-label",
    }


def test_lws_controller_in_lws_system_is_lens_owned_and_upgraded_in_place():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    assert detection.lws_owned_namespaces(plan) == (plan.lens_namespace, "lws-system")
    assert spec.namespace == plan.lens_namespace
    assert spec.owned_namespaces == ("lws-system",)
    assert detection.versioned_component_requirements(plan)["lws"].owned_namespaces == ("lws-system",)

    matching = _detect_lws(spec, [_lws_deployment("lws-system", version_label="v1.1.0")])
    assert matching.state == detection.COMPONENT_STATE_SKIPPED
    assert matching.action() == "skip"
    assert matching.namespace == "lws-system"
    assert matching.version == "v1.1.0"
    assert matching.required_version == "v1.1.0"
    assert matching.metadata == {"versionVerified": True, "versionSource": "lws-deployment-label"}
    assert detection.component_version_proof_current(plan, matching) is True

    outdated = _detect_lws(spec, [_lws_deployment("lws-system", version_label="v1.0.0")])
    assert outdated.state == detection.COMPONENT_STATE_OUTDATED
    assert outdated.action() == "upgrade"
    assert outdated.namespace == "lws-system"
    assert outdated.version == "v1.0.0"
    assert "will upgrade it" in (outdated.detail or "")
    assert outdated.metadata == {"versionVerified": False, "versionSource": "lws-deployment-label"}

    newer = _detect_lws(spec, [_lws_deployment("lws-system", version_label="v1.2.0")])
    assert newer.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert newer.is_error is True
    assert newer.metadata["versionVerified"] is False

    unparseable = _detect_lws(spec, [_lws_deployment("lws-system", version_label="latest")])
    assert unparseable.state == detection.COMPONENT_STATE_VERSION_MISMATCH
    assert unparseable.metadata["versionVerified"] is False

    unhealthy = _detect_lws(spec, [_lws_deployment("lws-system", version_label="v1.1.0", ready=0, desired=1)])
    assert unhealthy.state == detection.COMPONENT_STATE_UNHEALTHY
    assert unhealthy.namespace == "lws-system"
    assert unhealthy.metadata == {"versionVerified": False, "versionSource": "lws-deployment-label"}

    restricted = _detect_lws(
        spec,
        [_lws_deployment("lws-system", version_label="v1.1.0")],
        cluster_wide_forbidden=("deployments",),
    )
    assert restricted.state == detection.COMPONENT_STATE_UNKNOWN
    assert restricted.metadata == {"versionVerified": False}
    assert restricted.detail == detection.CLUSTER_WIDE_UNKNOWN_DETAIL

    empty = _detect_lws(spec, [])
    assert empty.state == detection.COMPONENT_STATE_ABSENT
    assert empty.namespace == plan.lens_namespace


def test_lws_controller_duplicate_in_owned_namespaces_fails_closed():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    runner = _LwsRunner(
        _empty_objects(
            deployments={
                "items": [
                    _lws_deployment(plan.lens_namespace, version_label="v1.1.0"),
                    _lws_deployment("lws-system", version_label="v1.1.0"),
                ]
            }
        )
    )
    result = asyncio_run(detection.detect_component(detection._Inventory(runner=runner), spec))
    assert result.state == detection.COMPONENT_STATE_UNHEALTHY
    assert result.is_error is True
    assert result.namespace == plan.lens_namespace
    assert result.metadata == {"versionVerified": False}
    detail = result.detail or ""
    assert "multiple Lens-owned namespaces" in detail
    assert plan.lens_namespace in detail
    assert "lws-system" in detail
    assert not any(call[:3] == ["kubectl", "get", "deployment"] for call in runner.calls)


def test_lws_system_version_proof_round_trips_authoritative_and_marker_records():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    verified = detection.ComponentDetection(
        key="lws",
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lws-system",
        version="v1.1.0",
        required_version="v1.1.0",
        metadata={"versionVerified": True, "versionSource": "lws-deployment-label"},
    )
    stale = detection.ComponentDetection(
        key="lws",
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace="lws-system",
        version="v1.0.0",
        required_version="v1.1.0",
        metadata={"versionVerified": True, "versionSource": "lws-deployment-label"},
    )
    assert detection.component_version_proof_current(plan, verified) is True
    assert detection.component_version_proof_current(plan, stale) is False

    payload = detection.detection_payload({"lws": verified}, "plan-hash")
    assert payload["authoritative"]["lws"]["namespace"] == "lws-system"
    fresh = detection.fresh_components(
        {"cache": payload["cache"], "authoritative": payload["authoritative"]},
        "plan-hash",
        specs=[spec],
    )
    assert fresh is not None
    assert fresh["lws"]["namespace"] == "lws-system"
    assert fresh["lws"]["metadata"]["versionVerified"] is True

    unknown = {
        "lws": detection.ComponentDetection(
            key="lws",
            title=spec.title,
            state=detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
        )
    }
    marker = {
        **detection.marker_component_data({"lws": verified}),
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
    }
    merged = detection.merge_admin_record_results(unknown, marker, [spec], source=detection.LEGACY_MARKER_SOURCE)
    assert merged["lws"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged["lws"].namespace == "lws-system"
    assert merged["lws"].version == "v1.1.0"
    assert merged["lws"].metadata["versionVerified"] is True
    assert merged["lws"].metadata["versionSource"] == "lws-deployment-label"
    assert "Reused from the earlier admin handoff" in (merged["lws"].detail or "")

    stale_marker = {
        **detection.marker_component_data({"lws": stale}),
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
    }
    merged_stale = detection.merge_admin_record_results(unknown, stale_marker, [spec])
    assert merged_stale["lws"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged_stale["lws"].namespace == "lws-system"
    assert merged_stale["lws"].metadata["versionVerified"] is False
    assert "does not verify the currently pinned version" in (merged_stale["lws"].detail or "")
    stale_authoritative = detection.detection_payload({"lws": stale}, "plan-hash")["authoritative"]
    merged_authoritative = detection.merge_authoritative_results(
        unknown, {"authoritative": stale_authoritative}, [spec]
    )
    assert merged_authoritative["lws"].metadata["versionVerified"] is False


def test_lws_crds_without_crd_level_proof_are_unverified_not_verified():
    from llm_d_lens.cluster.operations import LWS_CRDS

    plan = _lws_plan("v1.1.0")
    spec = next(spec for spec in detection.component_specs(plan) if spec.key == "lws.crds")
    items = [
        {
            "metadata": {"name": name, "annotations": {}},
            "spec": {"versions": [{"name": "v1", "served": True}]},
            "status": {"conditions": [{"type": "Established", "status": "True"}]},
        }
        for name in LWS_CRDS
    ]
    objects = _empty_objects(
        deployments={"items": [_lws_deployment(plan.lens_namespace, version_label="v1.1.0")]},
        customresourcedefinitions={"items": items},
    )
    runner = _LwsRunner(objects)
    result = asyncio_run(detection.detect_component(detection._Inventory(runner=runner), spec))
    assert result.state == detection.COMPONENT_STATE_SKIPPED
    assert result.is_error is False
    assert result.metadata["versionVerified"] is False
    assert result.metadata["versionSource"] == "crd-annotation"
    assert result.metadata["crdVersions"] == {}
    pinned = dict.fromkeys(LWS_CRDS, "v1.1.0")
    assert result.metadata["requiredCrdVersions"] == pinned
    assert result.metadata["bundles"]["lws"]["status"] == "unverified"
    requirement = detection.versioned_component_requirements(plan)["lws.crds"]
    assert detection.component_version_proof_current(requirement, result) is False

    verified_entry = {
        "key": "lws.crds",
        "state": "installed",
        "metadata": {
            "versionVerified": True,
            "versionSource": "lens-apply",
            "crdVersions": pinned,
            "requiredCrdVersions": pinned,
        },
    }
    assert detection.component_version_proof_current(requirement, verified_entry) is True


def test_fresh_components_and_admin_record_proof_overlay_for_lws_controller():
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    verified = detection.ComponentDetection(
        key="lws",
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        version="v1.1.0",
        required_version="v1.1.0",
        metadata={"versionVerified": True, "versionSource": "lws-deployment-label"},
    )
    stale = detection.ComponentDetection(
        key="lws",
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        version="v1.0.0",
        required_version="v1.1.0",
        metadata={"versionVerified": True, "versionSource": "lws-deployment-label"},
    )
    unverified = detection.ComponentDetection(
        key="lws",
        title=spec.title,
        state=detection.COMPONENT_STATE_SKIPPED,
        namespace=spec.namespace,
        version="v1.1.0",
        required_version="v1.1.0",
        metadata={"versionVerified": False, "versionSource": "lws-deployment-label"},
    )
    verified_authoritative = detection.detection_payload({"lws": verified}, "plan-hash")["authoritative"]
    cache_payload = detection.detection_payload({"lws": unverified}, "plan-hash")
    upgraded = detection.fresh_components(
        {"cache": cache_payload["cache"], "authoritative": verified_authoritative},
        "plan-hash",
        specs=[spec],
    )
    assert upgraded["lws"]["metadata"]["versionVerified"] is True
    assert upgraded["lws"]["state"] == detection.COMPONENT_STATE_SKIPPED

    stale_authoritative = detection.detection_payload({"lws": stale}, "plan-hash")["authoritative"]
    kept = detection.fresh_components(
        {"cache": cache_payload["cache"], "authoritative": stale_authoritative},
        "plan-hash",
        specs=[spec],
    )
    assert kept["lws"]["metadata"]["versionVerified"] is False

    record = {
        **detection.marker_component_data({"lws": verified}),
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
    }
    unknown = {
        "lws": detection.ComponentDetection(
            key="lws",
            title=spec.title,
            state=detection.COMPONENT_STATE_UNKNOWN,
            namespace=spec.namespace,
        )
    }
    merged = detection.merge_admin_record_results(unknown, record, [spec])
    assert merged["lws"].state == detection.COMPONENT_STATE_SKIPPED
    assert merged["lws"].metadata["versionVerified"] is True

    unverified_record = {
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
        "component.lws.key": "lws",
        "component.lws.state": "skipped-existing",
        "component.lws.namespace": spec.namespace,
        "component.lws.version": "v1.1.0",
        "component.lws.requiredVersion": "v1.1.0",
        "component.lws.versionVerified": "false",
        "component.lws.versionSource": "lws-deployment-label",
    }
    downgraded = detection.merge_admin_record_results(unknown, unverified_record, [spec])
    assert downgraded["lws"].metadata["versionVerified"] is False

    legacy_record = {
        "status": "complete",
        "completedAt": "2026-02-01T00:00:00Z",
        f"component.{detection._marker_key('lws')}.key": "lws",
        f"component.{detection._marker_key('lws')}.state": "skipped-existing",
        f"component.{detection._marker_key('lws')}.namespace": spec.namespace,
        f"component.{detection._marker_key('lws')}.version": "v1.1.0",
        f"component.{detection._marker_key('lws')}.requiredVersion": "v1.1.0",
    }
    downgraded_legacy = detection.merge_admin_record_results(unknown, legacy_record, [spec])
    assert downgraded_legacy["lws"].state == detection.COMPONENT_STATE_SKIPPED
    assert downgraded_legacy["lws"].metadata["versionVerified"] is False


def test_bash_lws_controller_version_signal_parity_and_restricted_fallback(tmp_path):
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    namespace = plan.lens_namespace

    helm_json = f'[{{"name":"lws","namespace":"{namespace}","chart":"lws-0.8.0","app_version":"v0.8.0"}}]'
    _strict_helm(tmp_path, helm_json)
    label_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_LABEL": "v1.1.0", "LWS_IMAGE": "registry.example/lws:v0.9.0"},
    )
    label_python = _detect_lws(
        spec,
        [
            _lws_deployment(
                namespace,
                version_label="v1.1.0",
                image="registry.example/lws:v0.9.0",
            )
        ],
        helm=[{"name": "lws", "namespace": namespace, "chart": "lws-0.8.0", "app_version": "v0.8.0"}],
    )
    assert label_bash["state"] == label_python.state == detection.COMPONENT_STATE_SKIPPED
    assert label_bash["version"] == label_python.version == "v1.1.0"
    label_meta = _parse_bash_meta(label_bash["meta"])
    assert label_meta["versionVerified"] == "true"
    assert label_meta["versionSource"] == "lws-deployment-label"
    assert label_python.metadata["versionSource"] == "lws-deployment-label"

    _strict_helm(
        tmp_path,
        f'[{{"name":"lws","namespace":"{namespace}","chart":"lws-0.8.0","app_version":"v1.1.0"}}]',
    )
    helm_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_LABEL": "", "LWS_IMAGE": "registry.example/lws:v0.9.0"},
    )
    helm_python = _detect_lws(
        spec,
        [_lws_deployment(namespace, image="registry.example/lws:v0.9.0")],
        helm=[{"name": "lws", "namespace": namespace, "chart": "lws-0.8.0", "app_version": "v1.1.0"}],
    )
    assert helm_bash["state"] == helm_python.state == detection.COMPONENT_STATE_SKIPPED
    assert helm_bash["version"] == helm_python.version == "v1.1.0"
    helm_meta = _parse_bash_meta(helm_bash["meta"])
    assert helm_meta["versionVerified"] == "true"
    assert helm_meta["versionSource"] == "lws-helm-release"
    assert helm_python.metadata["versionSource"] == "lws-helm-release"

    _strict_helm(tmp_path, "[]")
    image_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_LABEL": "", "LWS_IMAGE": "registry.example/lws:v1.1.0"},
    )
    image_python = _detect_lws(
        spec,
        [_lws_deployment(namespace, image="registry.example/lws:v1.1.0")],
    )
    assert image_bash["state"] == image_python.state == detection.COMPONENT_STATE_SKIPPED
    assert image_bash["version"] == image_python.version == "v1.1.0"
    image_meta = _parse_bash_meta(image_bash["meta"])
    assert image_meta["versionVerified"] == "true"
    assert image_meta["versionSource"] == "lws-image-tag"
    assert image_python.metadata["versionSource"] == "lws-image-tag"

    older_bash = _bash_detect_record(tmp_path, spec, "lws", {"LWS_LABEL": "v1.0.0", "LWS_IMAGE": ""})
    older_python = _detect_lws(spec, [_lws_deployment(namespace, version_label="v1.0.0")])
    assert older_bash["state"] == older_python.state == detection.COMPONENT_STATE_OUTDATED
    assert "will upgrade" in (older_bash["detail"] or "")
    assert _parse_bash_meta(older_bash["meta"])["versionVerified"] == "false"

    newer_bash = _bash_detect_record(tmp_path, spec, "lws", {"LWS_LABEL": "v1.2.0", "LWS_IMAGE": ""})
    newer_python = _detect_lws(spec, [_lws_deployment(namespace, version_label="v1.2.0")])
    assert newer_bash["state"] == newer_python.state == detection.COMPONENT_STATE_VERSION_MISMATCH

    unparseable_bash = _bash_detect_record(tmp_path, spec, "lws", {"LWS_LABEL": "latest", "LWS_IMAGE": ""})
    unparseable_python = _detect_lws(spec, [_lws_deployment(namespace, version_label="latest")])
    assert unparseable_bash["state"] == unparseable_python.state == detection.COMPONENT_STATE_VERSION_MISMATCH

    no_signal_bash = _bash_detect_record(tmp_path, spec, "lws", {"LWS_LABEL": "", "LWS_IMAGE": ""})
    no_signal_python = _detect_lws(spec, [_lws_deployment(namespace)])
    assert no_signal_bash["state"] == no_signal_python.state == detection.COMPONENT_STATE_SKIPPED
    assert no_signal_python.is_error is False
    assert _parse_bash_meta(no_signal_bash["meta"])["versionVerified"] == "false"
    assert "versionVerified" in (no_signal_bash["meta"] or "")
    assert no_signal_python.metadata["versionVerified"] is False

    _strict_helm(tmp_path, "[]")
    restricted_empty = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "1", "LWS_NAMESPACED_ITEMS": "", "LWS_LABEL": "", "LWS_IMAGE": ""},
    )
    assert restricted_empty["state"] == detection.COMPONENT_STATE_SKIPPED
    assert _parse_bash_meta(restricted_empty["meta"])["versionVerified"] == "false"

    restricted_unavailable = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "1", "LWS_NAMESPACED_FORBIDDEN": "1", "LWS_LABEL": "", "LWS_IMAGE": ""},
    )
    assert restricted_unavailable["state"] == detection.COMPONENT_STATE_SKIPPED
    assert _parse_bash_meta(restricted_unavailable["meta"])["versionVerified"] == "false"

    namespaced_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "1",
            "LWS_NAMESPACED_ITEMS": f"{namespace}\x1flws-controller-manager\n",
            "LWS_LABEL": "v1.1.0",
            "LWS_IMAGE": "",
        },
    )
    namespaced_python = _detect_lws(
        spec,
        [_lws_deployment(namespace, version_label="v1.1.0")],
        cluster_wide_forbidden=("deployments",),
    )
    assert namespaced_bash["state"] == namespaced_python.state == detection.COMPONENT_STATE_SKIPPED
    assert namespaced_bash["version"] == namespaced_python.version == "v1.1.0"
    assert _parse_bash_meta(namespaced_bash["meta"])["versionVerified"] == "true"

    absent_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": "", "LWS_LABEL": "", "LWS_IMAGE": ""},
    )
    assert absent_bash["state"] == detection.COMPONENT_STATE_ABSENT

    external_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": "other-ns\x1flws-controller-manager\n",
            "LWS_LABEL": "v1.1.0",
            "LWS_IMAGE": "",
        },
    )
    external_python = _detect_lws(spec, [_lws_deployment("other-ns", version_label="v1.1.0")])
    assert external_bash["state"] == external_python.state == detection.COMPONENT_STATE_SKIPPED
    assert external_bash["namespace"] == "other-ns"
    assert external_bash["version"] == external_python.version == "v1.1.0"
    external_meta = _parse_bash_meta(external_bash["meta"])
    assert external_meta["versionVerified"] == "true"
    assert external_meta["versionSource"] == "lws-deployment-label"
    assert external_python.metadata == {
        "versionVerified": True,
        "versionSource": "lws-deployment-label",
    }

    external_upper_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": "other-ns\x1flws-controller-manager\n",
            "LWS_LABEL": "V1.1.0",
            "LWS_IMAGE": "",
        },
    )
    assert external_upper_bash["state"] == detection.COMPONENT_STATE_SKIPPED
    assert _parse_bash_meta(external_upper_bash["meta"])["versionVerified"] == "true"

    external_older_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": "other-ns\x1flws-controller-manager\n",
            "LWS_LABEL": "v1.0.0",
            "LWS_IMAGE": "",
        },
    )
    assert external_older_bash["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH

    external_unknown_bash = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": "other-ns\x1flws-controller-manager\n",
            "LWS_LABEL": "",
            "LWS_IMAGE": "",
        },
    )
    assert external_unknown_bash["state"] == detection.COMPONENT_STATE_VERSION_UNKNOWN


def test_bash_lws_controller_owned_lws_system_and_duplicates_match_python(tmp_path):
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    legacy = "lws-system"
    legacy_items = f"{legacy}\x1flws-controller-manager\n"

    matching = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": legacy_items, "LWS_LABEL": "v1.1.0", "LWS_IMAGE": ""},
    )
    assert matching["state"] == detection.COMPONENT_STATE_SKIPPED
    assert matching["namespace"] == legacy
    assert matching["version"] == "v1.1.0"
    matching_meta = _parse_bash_meta(matching["meta"])
    assert matching_meta["versionVerified"] == "true"
    assert matching_meta["versionSource"] == "lws-deployment-label"

    outdated = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": legacy_items, "LWS_LABEL": "v1.0.0", "LWS_IMAGE": ""},
    )
    assert outdated["state"] == detection.COMPONENT_STATE_OUTDATED
    assert outdated["namespace"] == legacy
    assert "will upgrade" in (outdated["detail"] or "")
    outdated_meta = _parse_bash_meta(outdated["meta"])
    assert outdated_meta["versionVerified"] == "false"
    assert outdated_meta["versionSource"] == "lws-deployment-label"

    newer = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": legacy_items, "LWS_LABEL": "v1.2.0", "LWS_IMAGE": ""},
    )
    assert newer["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH
    unparseable = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": legacy_items, "LWS_LABEL": "latest", "LWS_IMAGE": ""},
    )
    assert unparseable["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH

    unhealthy = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": legacy_items,
            "LWS_LABEL": "v1.1.0",
            "LWS_IMAGE": "",
            "LWS_READY": "0",
        },
    )
    assert unhealthy["state"] == detection.COMPONENT_STATE_UNHEALTHY
    assert unhealthy["namespace"] == legacy
    assert _parse_bash_meta(unhealthy["meta"])["versionVerified"] == "false"

    duplicate = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": (
                f"{legacy}\x1flws-controller-manager\n{plan.lens_namespace}\x1flws-controller-manager\n"
            ),
            "LWS_LABEL": "v1.1.0",
            "LWS_IMAGE": "",
        },
    )
    assert duplicate["state"] == detection.COMPONENT_STATE_UNHEALTHY
    assert duplicate["namespace"] == plan.lens_namespace
    duplicate_detail = duplicate["detail"] or ""
    assert "multiple Lens-owned namespaces" in duplicate_detail
    assert legacy in duplicate_detail
    assert plan.lens_namespace in duplicate_detail
    assert _parse_bash_meta(duplicate["meta"])["versionVerified"] == "false"

    restricted = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "1",
            "LWS_NAMESPACED_ITEMS": "",
            "LWS_LABEL": "v1.1.0",
            "LWS_IMAGE": "",
        },
    )
    assert restricted["state"] == detection.COMPONENT_STATE_SKIPPED
    assert restricted["namespace"] == plan.lens_namespace
    assert _parse_bash_meta(restricted["meta"])["versionVerified"] == "false"
    assert "cannot list cluster-wide" in (restricted["detail"] or "")

    absent = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {"LWS_CLUSTER_FORBIDDEN": "0", "LWS_CLUSTER_ITEMS": "", "LWS_LABEL": "", "LWS_IMAGE": ""},
    )
    assert absent["state"] == detection.COMPONENT_STATE_ABSENT
    assert absent["namespace"] == plan.lens_namespace

    external_older = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": "other-ns\x1flws-controller-manager\n",
            "LWS_LABEL": "v1.0.0",
            "LWS_IMAGE": "",
        },
    )
    assert external_older["state"] == detection.COMPONENT_STATE_VERSION_MISMATCH


def test_bash_lws_crds_present_unproven_apply_pinned_and_record_lens_apply(tmp_path):
    from llm_d_lens.cluster.operations import LWS_CRDS

    plan = _lws_plan("v1.1.0")
    spec = next(spec for spec in detection.component_specs(plan) if spec.key == "lws.crds")
    record = _bash_detect_record(tmp_path, spec, "crd_bundles")
    assert record["state"] == detection.COMPONENT_STATE_OUTDATED
    assert "version could not be verified" in (record["detail"] or "")
    assert "will apply the pinned" in (record["detail"] or "")
    meta = _parse_bash_meta(record["meta"])
    assert meta["versionVerified"] == "false"
    pinned = dict.fromkeys(LWS_CRDS, "v1.1.0")
    assert detection._decode_crd_version_map(meta["requiredCrdVersions"]) == pinned
    assert detection._decode_crd_version_map(meta.get("crdVersions", "")) == {}

    encoded = detection._encode_crd_version_map(pinned)
    install_meta = f"crdVersions={encoded};requiredCrdVersions={encoded};versionVerified=true;versionSource=lens-apply;"
    lines = detection.render_admin_detection_lines([spec])
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(lines)
        + "\n"
        + f"lens_component_installed 'lws.crds' 'v1.1.0' '{plan.lens_namespace}' '{install_meta}'\n"
        + 'printf "%s" "${MARKER_COMPONENT_LINES[-1]}"\n'
    )
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 0, result.stderr
    fields = result.stdout.strip().split("|")
    assert fields[1] == detection.COMPONENT_STATE_INSTALLED
    installed_meta = _parse_bash_meta(fields[8])
    assert installed_meta["versionVerified"] == "true"
    assert installed_meta["versionSource"] == "lens-apply"
    assert detection._decode_crd_version_map(installed_meta["crdVersions"]) == pinned
    assert detection._decode_crd_version_map(installed_meta["requiredCrdVersions"]) == pinned


def test_bash_lws_and_versioned_crd_detection_script_is_valid(tmp_path):
    plan = _lws_plan("v1.1.0")
    specs = [
        spec
        for spec in detection.component_specs(plan)
        if spec.key in {"gateway.crds", "stack.crds", "lws.crds", "lws"}
    ]
    script = "#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(
        detection.render_admin_detection_lines(specs, cluster_id="abc12345")
    )
    path = tmp_path / "detect.sh"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_bash_versioned_crd_forbidden_objects_fail_closed(tmp_path):
    spec = _versioned_crd_spec()
    record = _bash_detect_record(
        tmp_path,
        spec,
        "crd_bundles_discovery",
        {"DISCOVERY_ALL_SERVED": "1"},
    )
    assert record["state"] == detection.COMPONENT_STATE_VERSION_UNKNOWN
    assert record["detail"]
    assert _parse_bash_meta(record["meta"])["versionVerified"] == "false"


def test_lws_matching_controller_with_unready_webhook_service_and_missing_api_group_matches_bash(tmp_path):
    plan = _lws_plan("v1.1.0")
    spec = _lws_spec(plan)
    base_env = {
        "LWS_CLUSTER_FORBIDDEN": "0",
        "LWS_CLUSTER_ITEMS": "lws-system\x1flws-controller-manager\n",
        "LWS_LABEL": "v1.1.0",
        "LWS_IMAGE": "",
    }

    def python_detect(*, services=(), endpoints=(), groups=("leaderworkerset.x-k8s.io",)):
        runner = _LwsRunner(
            _empty_objects(
                deployments={"items": [_lws_deployment("lws-system", version_label="v1.1.0")]},
                services={"items": list(services)},
                endpoints={"items": list(endpoints)},
            ),
            groups=groups,
        )
        return asyncio_run(detection.detect_component(detection._Inventory(runner=runner), spec))

    service = _service("lws-webhook-service", "lws-system")
    no_endpoints = {"metadata": {"name": "lws-webhook-service", "namespace": "lws-system"}, "subsets": []}
    python_unready = python_detect(services=[service], endpoints=[no_endpoints])
    bash_unready = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            **base_env,
            "LWS_SERVICES": "lws-system\x1flws-webhook-service\n",
            "LWS_ENDPOINTS": "",
        },
    )
    assert python_unready.state == bash_unready["state"] == detection.COMPONENT_STATE_UNHEALTHY
    assert python_unready.namespace == bash_unready["namespace"] == "lws-system"
    assert "its Service has no ready endpoints" in (python_unready.detail or "")
    assert "its Service has no ready endpoints" in (bash_unready["detail"] or "")
    assert _parse_bash_meta(bash_unready["meta"])["versionVerified"] == "false"

    python_ready = python_detect(
        services=[service],
        endpoints=[_endpoints("lws-webhook-service", "lws-system")],
    )
    bash_ready = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            **base_env,
            "LWS_SERVICES": "lws-system\x1flws-webhook-service\n",
            "LWS_ENDPOINTS": "lws-system\x1flws-webhook-service\x1f1\n",
        },
    )
    assert python_ready.state == bash_ready["state"] == detection.COMPONENT_STATE_SKIPPED
    assert _parse_bash_meta(bash_ready["meta"])["versionVerified"] == "true"

    python_no_group = python_detect(groups=("other.example",))
    bash_no_group = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {**base_env, "LWS_APIS": '{"groups":[{"name":"other.example"}]}'},
    )
    assert python_no_group.state == bash_no_group["state"] == detection.COMPONENT_STATE_UNHEALTHY
    assert python_no_group.namespace == bash_no_group["namespace"] == "lws-system"
    assert "API group is not served" in (python_no_group.detail or "")
    assert "API group is not served" in (bash_no_group["detail"] or "")
    assert _parse_bash_meta(bash_no_group["meta"])["versionVerified"] == "false"


def test_lws_owned_preference_when_plan_namespace_is_lws_system_matches_bash(tmp_path):
    plan = _plan(
        lensNamespace="lws-system",
        gateway={"provider": "gke", "name": "lens-gateway"},
        stack={"lwsEnabled": True, "lwsVersion": "v1.1.0", "ippVersion": "0.3.0", "crdsEnabled": False},
    )
    spec = _lws_spec(plan)
    assert spec.namespace == "lws-system"
    assert spec.owned_namespaces == ()
    cluster_items = "aaa\x1flws-controller-manager\nlws-system\x1flws-controller-manager\n"

    python_outdated = _detect_lws(
        spec,
        [
            _lws_deployment("aaa", version_label="v1.1.0"),
            _lws_deployment("lws-system", version_label="v1.0.0"),
        ],
    )
    bash_outdated = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": cluster_items,
            "LWS_LABEL_BY_NAMESPACE": "1",
            "LWS_LABEL_EXTERNAL": "v1.1.0",
            "LWS_LABEL_LWS_SYSTEM": "v1.0.0",
            "LWS_IMAGE": "",
        },
    )
    assert python_outdated.state == bash_outdated["state"] == detection.COMPONENT_STATE_OUTDATED
    assert python_outdated.namespace == bash_outdated["namespace"] == "lws-system"
    assert python_outdated.version == bash_outdated["version"] == "v1.0.0"
    assert "will upgrade" in (bash_outdated["detail"] or "")
    assert _parse_bash_meta(bash_outdated["meta"])["versionVerified"] == "false"

    python_skipped = _detect_lws(
        spec,
        [
            _lws_deployment("aaa", version_label="v1.0.0"),
            _lws_deployment("lws-system", version_label="v1.1.0"),
        ],
    )
    bash_skipped = _bash_detect_record(
        tmp_path,
        spec,
        "lws",
        {
            "LWS_CLUSTER_FORBIDDEN": "0",
            "LWS_CLUSTER_ITEMS": cluster_items,
            "LWS_LABEL_BY_NAMESPACE": "1",
            "LWS_LABEL_EXTERNAL": "v1.0.0",
            "LWS_LABEL_LWS_SYSTEM": "v1.1.0",
            "LWS_IMAGE": "",
        },
    )
    assert python_skipped.state == bash_skipped["state"] == detection.COMPONENT_STATE_SKIPPED
    assert python_skipped.namespace == bash_skipped["namespace"] == "lws-system"
    assert python_skipped.version == bash_skipped["version"] == "v1.1.0"
    assert python_skipped.metadata["versionVerified"] is True
    bash_meta = _parse_bash_meta(bash_skipped["meta"])
    assert bash_meta["versionVerified"] == "true"
    assert bash_meta["versionSource"] == "lws-deployment-label"
