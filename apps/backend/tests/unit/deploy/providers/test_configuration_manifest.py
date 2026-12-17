"""Tests for deploying published configuration manifests."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

import llm_d_lens.deploy.providers.configuration_manifest as configuration_manifest
from llm_d_lens.deploy.providers.configuration_manifest import (
    ConfigurationManifestAdapter,
    SourceCompositionAdapter,
)
from llm_d_lens.deploy.providers.guide_adapter import GuideDefinition, GuideDeploymentArtifact
from llm_d_lens.deploy.providers.target_node import apply_placement
from llm_d_lens.infrastructure.artifacts.manifests import text_checksum


class _Runner:
    def __init__(self) -> None:
        self.copy_model_secret = AsyncMock()
        self.commands: list[list[str]] = []

    async def __call__(self, command: list[str]) -> tuple[int, str, str]:
        self.commands.append(command)
        return 0, "ok", ""


class _RoutedDelegate:
    published_manifest_lifecycle = True

    def __init__(self) -> None:
        self.router_installs: list[str] = []

    async def install_published_router(self, artifact, context) -> None:
        self.router_installs.append(context["namespace"])
        context.update(
            {
                "router_effective_values": "router: {}\n",
                "router_effective_values_checksum": "sha256:values",
                "router_rendered_manifest": "kind: Deployment\n",
                "router_rendered_manifest_checksum": "sha256:manifest",
            }
        )


def _asset(name: str, content: str) -> dict[str, str]:
    return {
        "name": name,
        "content": content,
        "checksum": f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize(
    "policy,available,expected",
    [
        ({"mode": "auto"}, [], None),
        ({"mode": "auto"}, ["nvidia"], "nvidia"),
        ({"mode": "node-default"}, [], None),
        ({"mode": "named", "name": "custom"}, ["custom"], "custom"),
    ],
)
async def test_runtime_policy_derives_deployment_manifest_without_mutating_configuration(
    monkeypatch, tmp_path, directory, policy, available, expected
):
    manifest = yaml.safe_dump(
        {
            "kind": "Pod",
            "spec": {
                **({"runtimeClassName": "nvidia"} if policy["mode"] == "node-default" else {}),
                "containers": [{"name": "modelserver", "resources": {"limits": {"nvidia.com/gpu": "1"}}}],
            },
        }
    )
    source = tmp_path / "source.yaml"
    source.write_text(manifest)
    if directory:
        overlay = tmp_path / "overlay"
        overlay.mkdir()
        (overlay / "manifest.yaml").write_text(manifest)
    delegate = SimpleNamespace(
        _accelerator="nvidia",
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="baseline-vllm",
                artifact_hash="source",
                manifest_ref=str(overlay if directory else source),
                manifest_checksum="sha256:source",
            )
        ),
    )
    discovery = AsyncMock(
        return_value={
            "items": [{"metadata": {"name": name}} for name in available],
            "nodes": [{"metadata": {"name": "gpu-node"}}],
        }
    )
    monkeypatch.setattr(configuration_manifest, "discover_runtime_classes", discovery)
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llmd-", 5, tmp_path / "output")
    artifact = await adapter.render(
        GuideDefinition("baseline-vllm", "source", "hash", "stable"),
        {
            "_runtime_class_policy": policy,
            "_cluster_id": "cluster-a",
        },
    )
    path = Path(artifact.manifest_ref)
    if directory:
        path = path / "manifest.yaml"
    assert yaml.safe_load(path.read_text())["spec"].get("runtimeClassName") == expected
    assert source.read_text() == manifest
    assert artifact.deployment_contract["runtimeClass"]["policy"] == policy
    assert artifact.artifact_hash != "source"
    if policy["mode"] == "node-default":
        discovery.assert_not_awaited()
    else:
        discovery.assert_awaited_once_with("cluster-a")


@pytest.mark.asyncio
async def test_directory_runtime_policies_do_not_overwrite_another_deployment(monkeypatch, tmp_path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    manifest = yaml.safe_dump({"kind": "Pod", "spec": {"containers": [{"name": "modelserver"}]}})
    (overlay / "manifest.yaml").write_text(manifest)
    (overlay / "kustomization.yaml").write_text("resources:\n- manifest.yaml\n")
    delegate = SimpleNamespace(
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="optimized-baseline",
                artifact_hash="source",
                manifest_ref=str(overlay),
                manifest_checksum="sha256:source",
            )
        )
    )
    monkeypatch.setattr(
        configuration_manifest,
        "discover_runtime_classes",
        AsyncMock(
            return_value={
                "items": [{"metadata": {"name": name}} for name in ("first", "second")],
                "nodes": [{"metadata": {"name": "gpu-node"}}],
            }
        ),
    )
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llmd-", 5, tmp_path / "output")
    definition = GuideDefinition("optimized-baseline", "source", "hash", "stable")
    first = await adapter.render(
        definition,
        {
            "_runtime_class_policy": {"mode": "named", "name": "first"},
            "_cluster_id": "cluster-a",
        },
    )
    first_manifest = (Path(first.manifest_ref) / "manifest.yaml").read_text()
    second = await adapter.render(
        definition,
        {
            "_runtime_class_policy": {"mode": "named", "name": "second"},
            "_cluster_id": "cluster-a",
        },
    )
    assert first.manifest_ref != second.manifest_ref
    assert (Path(first.manifest_ref) / "manifest.yaml").read_text() == first_manifest
    assert yaml.safe_load(first_manifest)["spec"]["runtimeClassName"] == "first"
    assert (
        yaml.safe_load((Path(second.manifest_ref) / "manifest.yaml").read_text())["spec"]["runtimeClassName"]
        == "second"
    )
    assert (overlay / "manifest.yaml").read_text() == manifest
    assert (Path(first.manifest_ref) / "kustomization.yaml").read_text() == "resources:\n- manifest.yaml\n"


@pytest.mark.parametrize(
    "provider",
    ["baseline-vllm", "pd-disaggregation", "tiered-prefix-cache", "precise-prefix-cache-routing", "optimized-baseline"],
)
@pytest.mark.parametrize("invalid", [False, True])
def test_provider_serving_controls_validate_explicit_values_and_fall_back_to_model(tmp_path, provider, invalid):
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter
    from llm_d_lens.deploy.providers.helm_kustomize import HelmKustomizeGuideAdapter
    from llm_d_lens.deploy.providers.optimized_baseline import OptimizedBaselineGuideAdapter
    from llm_d_lens.deploy.providers.pd_disaggregation import PdDisaggregationAdapter
    from llm_d_lens.deploy.providers.precise_prefix_cache_routing import PrecisePrefixCacheRoutingAdapter

    overrides = {
        "model": {"name": "org/model", "maxModelLen": 4096},
        "runtime": {"image": "example/vllm:1", "imageMode": "use-upstream-image"},
        "prefill": {"replicaCount": 1, "tensorParallelSize": 1},
        "decode": {"replicaCount": 1, "tensorParallelSize": 1},
    }
    if invalid:
        overrides["decode"]["maxModelLen"] = 0

    def parameters():
        if provider == "optimized-baseline":
            adapter = OptimizedBaselineGuideAdapter.__new__(OptimizedBaselineGuideAdapter)
            return adapter._deployment_parameters(overrides)[2]["serving_arguments"]
        if provider == "baseline-vllm":
            return BaselineVllmAdapter._parameters(overrides)["serving_arguments"]
        if provider == "pd-disaggregation":
            adapter = PdDisaggregationAdapter.__new__(PdDisaggregationAdapter)
            adapter._accelerator = "xpu"
            adapter._sources = {".": tmp_path}
            parsed = adapter._parameters(overrides)
            assert parsed["prefill"]["serving_arguments"] == {"max-model-len": 4096}
            return parsed["decode"]["serving_arguments"]
        if provider == "tiered-prefix-cache":
            adapter = HelmKustomizeGuideAdapter.__new__(HelmKustomizeGuideAdapter)
            adapter._accelerator = "xpu"
            adapter._descriptor = SimpleNamespace(variants={"native/cpu": tmp_path}, guide_id=provider)
        else:
            adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
        return adapter._parameters(overrides)["serving_arguments"]

    if invalid:
        with pytest.raises(ValueError, match="maxModelLen"):
            parameters()
    else:
        assert parameters() == {"max-model-len": 4096}


def test_same_node_placement_adds_required_pod_affinity():
    manifest = yaml.safe_dump(
        {
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {
                "template": {
                    "metadata": {"labels": {"app": "model"}},
                    "spec": {"containers": [{"name": "modelserver"}]},
                }
            },
        }
    )
    rendered, count = apply_placement(manifest, {"replicas": "same-node"})

    pod = yaml.safe_load(rendered)["spec"]["template"]
    assert count == 1
    term = pod["spec"]["affinity"]["podAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]
    assert term["labelSelector"]["matchLabels"] == {
        "lens.llm-d.ai/placement-group": pod["metadata"]["labels"]["lens.llm-d.ai/placement-group"]
    }
    assert term["topologyKey"] == "kubernetes.io/hostname"


@pytest.mark.parametrize("replicas,affinity_type", [("spread", "podAntiAffinity"), ("none", "podAffinity")])
def test_placement_spread_and_default_prefer_same_node(replicas, affinity_type):
    manifest = yaml.safe_dump(
        {
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {
                "template": {
                    "metadata": {"labels": {"app": "model"}},
                    "spec": {"containers": [{"name": "modelserver"}]},
                }
            },
        }
    )
    rendered, count = apply_placement(manifest, {"replicas": replicas})
    affinity = yaml.safe_load(rendered)["spec"]["template"]["spec"]["affinity"]
    assert count == 1
    if replicas == "spread":
        assert (
            affinity[affinity_type]["requiredDuringSchedulingIgnoredDuringExecution"][0]["topologyKey"]
            == "kubernetes.io/hostname"
        )
    else:
        assert affinity["podAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"][0]["weight"] == 100


def test_balanced_placement_spreads_replicas_across_eligible_nodes():
    manifest = yaml.safe_dump(
        {
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {
                "template": {
                    "metadata": {"labels": {"app": "model"}},
                    "spec": {"containers": [{"name": "modelserver"}]},
                }
            },
        }
    )
    rendered, count = apply_placement(manifest, {"replicas": "balanced"})
    template = yaml.safe_load(rendered)["spec"]["template"]
    assert count == 1
    assert template["spec"]["topologySpreadConstraints"] == [
        {
            "maxSkew": 1,
            "topologyKey": "kubernetes.io/hostname",
            "whenUnsatisfiable": "DoNotSchedule",
            "labelSelector": {
                "matchLabels": {
                    "lens.llm-d.ai/placement-group": template["metadata"]["labels"]["lens.llm-d.ai/placement-group"]
                }
            },
        }
    ]
    assert "affinity" not in template["spec"]


@pytest.mark.parametrize("replicas", ["prefer-same-node", "same-node", "balanced", "spread"])
def test_placement_groups_modelserver_deployments_in_one_manifest(replicas):
    documents = [
        {
            "kind": "Deployment",
            "metadata": {"name": name},
            "spec": {"template": {"spec": {"containers": [{"name": container}]}}},
        }
        for name, container in [("pd-prefill", "modelserver"), ("pd-router", "router"), ("pd-decode", "modelserver")]
    ]
    rendered, count = apply_placement(yaml.safe_dump_all(documents), {"replicas": replicas})
    prefill, router, decode = list(yaml.safe_load_all(rendered))
    assert count == 2
    assert "lens.llm-d.ai/placement-group" not in router["spec"]["template"].get("metadata", {}).get("labels", {})
    prefill_template = prefill["spec"]["template"]
    decode_template = decode["spec"]["template"]
    group = prefill_template["metadata"]["labels"]["lens.llm-d.ai/placement-group"]
    assert decode_template["metadata"]["labels"]["lens.llm-d.ai/placement-group"] == group
    for template in [prefill_template, decode_template]:
        pod_spec = template["spec"]
        if replicas == "balanced":
            selector = pod_spec["topologySpreadConstraints"][0]["labelSelector"]
        else:
            affinity_type = "podAntiAffinity" if replicas == "spread" else "podAffinity"
            strength = (
                "requiredDuringSchedulingIgnoredDuringExecution"
                if replicas in {"spread", "same-node"}
                else "preferredDuringSchedulingIgnoredDuringExecution"
            )
            term = pod_spec["affinity"][affinity_type][strength][0]
            selector = (term.get("podAffinityTerm") or term)["labelSelector"]
        assert selector == {"matchLabels": {"lens.llm-d.ai/placement-group": group}}


def test_placement_node_label_only_with_same_node():
    manifest = yaml.safe_dump(
        {
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {"template": {"spec": {"containers": [{"name": "modelserver"}]}}},
        }
    )
    rendered, _ = apply_placement(manifest, {"replicas": "same-node", "nodeLabel": {"key": "pool", "value": "gpu"}})
    assert yaml.safe_load(rendered)["spec"]["template"]["spec"]["nodeSelector"] == {"pool": "gpu"}
    with pytest.raises(ValueError, match="node label requires same-node"):
        apply_placement(manifest, {"replicas": "spread", "nodeLabel": {"key": "pool", "value": "gpu"}})


def test_leader_worker_templates_prefer_same_node_without_forcing_it():
    template = {"metadata": {"labels": {"app": "model"}}, "spec": {"containers": [{"name": "worker"}]}}
    manifest = yaml.safe_dump(
        {
            "kind": "LeaderWorkerSet",
            "metadata": {"name": "model"},
            "spec": {"leaderWorkerTemplate": {"leaderTemplate": template, "workerTemplate": template.copy()}},
        }
    )
    rendered, count = apply_placement(manifest, {"replicas": "prefer-same-node"})
    templates = yaml.safe_load(rendered)["spec"]["leaderWorkerTemplate"]
    assert count == 2
    for key in ("leaderTemplate", "workerTemplate"):
        assert (
            templates[key]["spec"]["affinity"]["podAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"][0][
                "weight"
            ]
            == 100
        )
    for replicas in ("spread", "balanced"):
        with pytest.raises(ValueError, match="not supported for LeaderWorkerSet"):
            apply_placement(manifest, {"replicas": replicas})


@pytest.mark.asyncio
async def test_render_preserves_validated_deployment_bundle_and_router_profile(monkeypatch, tmp_path: Path):
    manifest = "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: model\n"
    bundle = {
        "schemaVersion": "guide-deployment-bundle.v1",
        "guide": "optimized-baseline",
        "sourceCommit": "a" * 40,
        "helm": {
            "chart": "oci://router",
            "version": "v1",
            "releaseName": "optimized-baseline",
            "values": [_asset("router-effective.yaml", "router: {}\n")],
        },
        "resources": [],
    }
    deployment = {
        "readinessDeployments": ["model"],
        "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
    }
    monkeypatch.setattr(
        configuration_manifest,
        "validate_configuration_manifest_content",
        lambda *_: (
            manifest,
            "sha256:source",
            deployment,
            {
                "guide": "optimized-baseline",
                "commit": "a" * 40,
            },
        ),
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)
    definition = GuideDefinition("optimized-baseline", "source", "hash", "supported")

    artifact = await adapter.render(
        definition,
        {
            "_deployment_namespace": "llm-d-bench-run",
            "routerProfile": "load-only",
            "officialGuide": {"deploymentBundle": bundle},
        },
    )

    assert artifact.deployment_contract["deploymentBundle"] == bundle
    assert artifact.deployment_contract["routerProfile"] == "load-only"


@pytest.mark.asyncio
async def test_target_node_does_not_read_kustomize_directory_as_manifest(monkeypatch, tmp_path: Path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "manifest.yaml").write_text("kind: Service\n", encoding="utf-8")
    delegate = AsyncMock()
    delegate.render.return_value = GuideDeploymentArtifact(
        guide_id="optimized-baseline", artifact_hash="hash", manifest_ref=str(overlay)
    )
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    definition = GuideDefinition("optimized-baseline", "source", "hash", "supported")
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: "smc-19")

    artifact = await adapter.render(definition, {})

    assert Path(artifact.manifest_ref).is_dir()
    assert Path(artifact.manifest_ref) != overlay
    assert (Path(artifact.manifest_ref) / "manifest.yaml").read_text() == "kind: Service\n"


@pytest.mark.asyncio
async def test_placement_accepts_overlay_when_delegate_applied_it(monkeypatch, tmp_path: Path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "manifest.yaml").write_text("kind: Service\n", encoding="utf-8")
    delegate = AsyncMock()
    delegate.render.return_value = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(overlay),
        deployment_contract={"placementApplied": True},
    )
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)

    artifact = await adapter.render(
        GuideDefinition("optimized-baseline", "source", "hash", "supported"),
        {"_placement": {"replicas": "spread"}},
    )

    assert Path(artifact.manifest_ref).is_dir()
    assert Path(artifact.manifest_ref) != overlay
    assert artifact.deployment_contract["placementApplied"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", ["spread", "balanced"])
async def test_render_applies_advanced_placement_to_modelserver_manifest(monkeypatch, tmp_path: Path, replicas: str):
    manifest = yaml.safe_dump(
        {
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {"template": {"spec": {"containers": [{"name": "modelserver"}]}}},
        }
    )
    source = tmp_path / "source.yaml"
    source.write_text(manifest, encoding="utf-8")
    delegate = AsyncMock()
    delegate.render.return_value = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="source",
        manifest_ref=str(source),
        manifest_checksum="sha256:source",
    )
    monkeypatch.setattr(configuration_manifest, "instrument_manifest", lambda artifact, _: artifact)
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    artifact = await adapter.render(
        GuideDefinition("optimized-baseline", "source", "hash", "supported"),
        {"_placement": {"replicas": replicas}},
    )
    pod_spec = yaml.safe_load(Path(artifact.manifest_ref).read_text(encoding="utf-8"))["spec"]["template"]["spec"]
    if replicas == "spread":
        assert pod_spec["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    else:
        assert pod_spec["topologySpreadConstraints"][0]["whenUnsatisfiable"] == "DoNotSchedule"
    assert artifact.manifest_checksum != "sha256:source"


@pytest.mark.asyncio
async def test_deploy_delegates_kustomize_directory_artifact(tmp_path: Path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(overlay),
        deployment_contract={"routerProfile": "optimized-baseline"},
    )
    runner = _Runner()
    delegate = AsyncMock()
    delegate.deploy.return_value = {"namespace": "llm-d-bench-run"}
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)
    context = {"namespace": "llm-d-bench-run"}

    result = await adapter.deploy(artifact, context)
    assert result == {"namespace": "llm-d-bench-run", "_artifact": artifact}
    delegate.deploy.assert_awaited_once_with(artifact, context)
    assert runner.commands == []


@pytest.mark.asyncio
async def test_direct_data_plane_contract_delegates_lifecycle(tmp_path: Path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("kind: Deployment\n", encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="baseline-vllm",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={"data_plane_kind": "direct"},
    )
    runner = _Runner()
    delegate = AsyncMock()
    delegate.deploy.return_value = {"namespace": "llm-d-bench-run"}
    delegate.diagnostics.return_value = {}
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)
    context = {"namespace": "llm-d-bench-run", "_artifact": artifact}

    await adapter.deploy(artifact, context)
    await adapter.readiness(context)
    await adapter.diagnostics(context)
    await adapter.stop(context, artifact)
    await adapter.cleanup(context, artifact, force=True)

    delegate.deploy.assert_awaited_once_with(artifact, context)
    delegate.readiness.assert_awaited_once_with(context)
    delegate.diagnostics.assert_awaited_once_with(context)
    delegate.stop.assert_awaited_once_with(context, artifact)
    delegate.cleanup.assert_awaited_once_with(context, artifact, force=True)
    assert runner.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["pd-disaggregation", "baseline-vllm", "manifest", "legacy"])
async def test_startup_diagnostics_cover_delegate_and_manifest_lifecycles(tmp_path, lifecycle):
    from tests.unit.deploy.test_readiness_transient import startup_snapshot

    snapshot = startup_snapshot()
    pod = snapshot["pod_statuses"][0]
    raw_pod = {
        "metadata": {"name": pod["name"]},
        "spec": {
            "containers": [
                {
                    **pod["containers"][0],
                    "env": [{"name": "PRIVATE_VALUE", "value": "not-for-diagnostics"}],
                }
            ]
        },
        "status": pod["status"],
    }

    class Runner(_Runner):
        async def __call__(self, command):
            self.commands.append(command)
            if command[-2:] == ["-o", "json"]:
                return 0, json.dumps({"items": [raw_pod]}), ""
            if command[1:3] == ["get", "pods"]:
                return 0, snapshot["pods"], ""
            return 0, "ok", ""

    delegate = AsyncMock()
    delegate.diagnostics.return_value = {"pods": snapshot["pods"]}
    runner = Runner()
    contract = {
        "readinessDeployments": ["model"],
        "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
    }
    artifact = GuideDeploymentArtifact(
        lifecycle, "hash", deployment_contract={} if lifecycle == "baseline-vllm" else contract
    )
    context = {"namespace": "llm-d-bench-run"}
    if lifecycle != "legacy":
        context["_artifact"] = artifact
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)

    diagnostics = await adapter.diagnostics(context)

    assert diagnostics["pod_statuses"] == [pod]
    assert "not-for-diagnostics" not in json.dumps(diagnostics)
    assert "PRIVATE_VALUE" not in json.dumps(diagnostics)
    assert runner.commands[-1] == ["kubectl", "get", "pods", "--namespace", "llm-d-bench-run", "-o", "json"]


@pytest.mark.asyncio
async def test_failed_startup_query_is_reported_in_diagnostics(tmp_path, caplog):
    delegate = AsyncMock()
    delegate.diagnostics.return_value = {"pods": "model-0 0/1 Running"}
    runner = AsyncMock(return_value=(1, "", "Unable to connect to the server"))
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)

    diagnostics = await adapter.diagnostics({"namespace": "llm-d-bench-run"})

    assert diagnostics["pod_statuses_error"] == "Unable to connect to the server"
    assert "pod_statuses" not in diagnostics
    assert "Pod startup diagnostics failed" in caplog.text


@pytest.mark.asyncio
async def test_deploy_copies_frontend_selected_existing_secret(tmp_path: Path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("env:\n  - secretKeyRef:\n      name: llm-d-hf-token\n", encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
        },
    )
    runner = _Runner()
    adapter = ConfigurationManifestAdapter(AsyncMock(), runner, "llm-d-bench-", 30, tmp_path)

    await adapter.deploy(
        artifact,
        {
            "namespace": "llm-d-bench-run",
            "deployment_policy": {
                "model_secret": {
                    "mode": "existing-secret",
                    "sourceNamespace": "model-secrets",
                    "sourceName": "huggingface",
                }
            },
        },
    )

    runner.copy_model_secret.assert_awaited_once_with("llm-d-bench-run", "model-secrets", "huggingface")
    assert runner.commands[-1][:3] == ["kubectl", "apply", "--namespace"]


@pytest.mark.asyncio
async def test_pd_manifest_uses_delegate_for_router_lifecycle(tmp_path: Path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("kind: Deployment\n", encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["decode", "prefill"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8200},
        },
    )
    runner = _Runner()
    delegate = AsyncMock()
    delegate.deploy.return_value = {"namespace": "llm-d-bench-run"}
    delegate.readiness.return_value = object()
    delegate.diagnostics.return_value = {"router": "ready"}
    delegate.stop.return_value = {"stopped": True}
    delegate.cleanup.return_value = {"cleaned_up": True}
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)
    context = {"namespace": "llm-d-bench-run", "_artifact": artifact}

    result = await adapter.deploy(artifact, context)
    assert result == {"namespace": "llm-d-bench-run", "_artifact": artifact}
    await adapter.readiness(context)
    await adapter.diagnostics(context)
    await adapter.stop(context, artifact)
    await adapter.cleanup(context, artifact, force=True)

    delegate.deploy.assert_awaited_once_with(artifact, context)
    delegate.readiness.assert_awaited_once_with(context)
    delegate.diagnostics.assert_awaited_once_with(context)
    delegate.stop.assert_awaited_once_with(context, artifact)
    delegate.cleanup.assert_awaited_once_with(context, artifact, force=True)
    assert all(command[:2] != ["kubectl", "apply"] for command in runner.commands)


@pytest.mark.asyncio
async def test_optimized_manifest_installs_router_then_applies_exact_model_manifest(tmp_path: Path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("kind: Deployment\n", encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["optimized-baseline-xpu-vllm-decode"],
            "endpoint": {"protocol": "http", "serviceName": "optimized-baseline-modelserver", "port": 8000},
        },
    )
    runner = _Runner()
    delegate = _RoutedDelegate()
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)

    result = await adapter.deploy(artifact, {"namespace": "llm-d-bench-run"})

    assert delegate.router_installs == ["llm-d-bench-run"]
    assert runner.commands[-1] == ["kubectl", "apply", "--namespace", "llm-d-bench-run", "--filename", str(manifest)]
    assert result["namespace"] == "llm-d-bench-run"
    assert result["router_effective_values"] == "router: {}\n"
    assert result["router_rendered_manifest_checksum"] == "sha256:manifest"


@pytest.mark.asyncio
async def test_readiness_retries_until_newly_applied_deployment_is_visible(monkeypatch, tmp_path: Path):
    """An apply/read visibility gap must not become a terminal rollout failure."""
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(tmp_path / "manifest.yaml"),
        deployment_contract={
            "readinessDeployments": ["optimized-baseline-xpu-vllm-decode"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
        },
    )
    responses = iter(
        [
            (1, "", 'Error from server (NotFound): deployments.apps "optimized-baseline-xpu-vllm-decode" not found'),
            (1, "", 'Error from server (NotFound): deployments.apps "optimized-baseline-xpu-vllm-decode" not found'),
            (0, "deployment successfully rolled out", ""),
        ]
    )

    async def runner(_command):
        return next(responses)

    sleep = AsyncMock()
    monkeypatch.setattr(configuration_manifest.asyncio, "sleep", sleep)
    adapter = ConfigurationManifestAdapter(AsyncMock(), runner, "llm-d-bench-", 30, tmp_path)

    result = await adapter.readiness({"namespace": "llm-d-bench-run", "_artifact": artifact})

    assert result.accepted
    assert sleep.await_count == 2


def _storage_manifest(volume_source: dict) -> str:
    return yaml.safe_dump_all(
        [
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "decode"},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "modelserver",
                                    "image": "model:v1",
                                    "volumeMounts": [
                                        {"name": "model-cache", "mountPath": "/model-cache", "readOnly": False}
                                    ],
                                }
                            ],
                            "volumes": [{"name": "model-cache", **volume_source}],
                        }
                    }
                },
            }
        ]
    )


@pytest.mark.asyncio
async def test_legacy_manifest_rewrites_inline_storage_before_apply(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-storage-6bb85a3e"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        manifest_checksum=text_checksum(original),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
        },
    )
    runner = _Runner()
    delegate = _RoutedDelegate()
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/models"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            }
        ),
    )

    result = await adapter.deploy(
        artifact,
        {
            "namespace": "llm-d-bench-run",
            "provenance": {"cluster_server_id": "d459a19d"},
            "runtime": {"storageVolumeId": "storage-6bb85a3e"},
        },
    )

    applied = runner.commands[-1]
    assert applied[:4] == ["kubectl", "apply", "--namespace", "llm-d-bench-run"]
    rewritten_path = Path(applied[-1])
    assert rewritten_path != manifest
    rewritten = yaml.safe_load(rewritten_path.read_text(encoding="utf-8"))
    pod = rewritten["spec"]["template"]["spec"]
    assert pod["volumes"][0]["nfs"] == {"server": "nfs.example.com", "path": "/export/models"}
    assert "persistentVolumeClaim" not in pod["volumes"][0]
    assert manifest.read_text(encoding="utf-8") == original
    assert result["artifact_hash"] != "hash"


@pytest.mark.asyncio
async def test_pd_legacy_manifest_rewrites_inline_storage_before_delegate_lifecycle(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-storage-fcb73102"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        manifest_checksum=text_checksum(original),
        deployment_contract={
            "readinessDeployments": ["decode", "prefill"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8200},
        },
    )
    runner = _Runner()
    delegate = AsyncMock()
    delegate.deploy.return_value = {"namespace": "llm-d-bench-run"}
    adapter = ConfigurationManifestAdapter(delegate, runner, "llm-d-bench-", 30, tmp_path)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}},
                "mount_path": "/model-cache",
                "read_only": True,
                "model_source": "shared-path",
            }
        ),
    )

    context = {
        "namespace": "llm-d-bench-run",
        "provenance": {"cluster_server_id": "d459a19d"},
        "runtime": {"storageVolumeId": "storage-fcb73102"},
    }
    result = await adapter.deploy(artifact, context)

    delegate.deploy.assert_awaited_once()
    delegated_artifact, delegated_context = delegate.deploy.await_args.args
    assert delegated_context is context
    assert delegated_artifact.manifest_checksum != artifact.manifest_checksum
    assert delegated_artifact.artifact_hash != artifact.artifact_hash
    assert delegated_artifact.deployment_contract["inlineMount"] is True
    rewritten = yaml.safe_load(Path(delegated_artifact.manifest_ref).read_text(encoding="utf-8"))
    volume = rewritten["spec"]["template"]["spec"]["volumes"][0]
    assert volume["hostPath"]["path"] == "/data/models"
    assert "persistentVolumeClaim" not in volume
    assert manifest.read_text(encoding="utf-8") == original
    assert result["namespace"] == "llm-d-bench-run"
    assert result["_artifact"] is delegated_artifact


@pytest.mark.asyncio
async def test_legacy_directory_artifact_with_pvc_is_rejected(monkeypatch, tmp_path: Path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "manifest.yaml").write_text(
        _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-storage-fcb73102"}}),
        encoding="utf-8",
    )
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(overlay),
        deployment_contract={"routerProfile": "optimized-baseline"},
    )
    delegate = AsyncMock()
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ValueError, match="Kustomize"):
        await adapter.deploy(
            artifact,
            {
                "namespace": "llm-d-bench-run",
                "runtime": {"storageVolumeId": "storage-fcb73102"},
                "provenance": {"cluster_server_id": "d459a19d"},
            },
        )
    delegate.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_directory_with_mismatched_inline_storage_is_rejected(monkeypatch, tmp_path: Path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "manifest.yaml").write_text(
        _storage_manifest({"hostPath": {"path": "/data/old", "type": "DirectoryOrCreate"}}),
        encoding="utf-8",
    )
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(overlay),
        deployment_contract={"inlineMount": True},
    )
    delegate = AsyncMock()
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/models"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            }
        ),
    )
    with pytest.raises(ValueError, match="Kustomize"):
        await adapter.deploy(
            artifact,
            {
                "namespace": "llm-d-bench-run",
                "runtime": {"storageVolumeId": "storage-fcb73102"},
                "provenance": {"cluster_server_id": "d459a19d"},
            },
        )
    delegate.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_manifest_without_resolvable_storage_volume_is_rejected(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-storage-fcb73102"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
        },
    )
    adapter = ConfigurationManifestAdapter(_RoutedDelegate(), _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ValueError, match="resolvable storage volume"):
        await adapter.deploy(artifact, {"namespace": "llm-d-bench-run"})


@pytest.mark.asyncio
async def test_legacy_manifest_storage_source_unavailable_requires_regeneration(monkeypatch, tmp_path: Path):
    from llm_d_lens.deploy.providers import storage_mount

    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-storage-fcb73102"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
        },
    )
    monkeypatch.setattr(
        storage_mount,
        "resolve_mount",
        AsyncMock(side_effect=ValueError("PersistentVolume source is unknown")),
    )
    adapter = ConfigurationManifestAdapter(_RoutedDelegate(), _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ValueError, match="regenerate this Configuration"):
        await adapter.deploy(
            artifact,
            {
                "namespace": "llm-d-bench-run",
                "runtime": {"storageVolumeId": "storage-fcb73102"},
            },
        )


@pytest.mark.asyncio
async def test_exact_render_rewrites_inline_storage_and_marks_contract(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-abc123"}})
    deployment = {
        "readinessDeployments": ["decode"],
        "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
    }
    source = {"guide": "optimized-baseline", "commit": "a" * 40}

    def fake_validate(content, guide):
        manifest = content["officialGuide"]["renderedManifest"]
        return manifest, "sha256:source", deployment, source

    monkeypatch.setattr(configuration_manifest, "validate_configuration_manifest_content", fake_validate)
    monkeypatch.setattr(configuration_manifest, "instrument_manifest", lambda artifact, _: artifact)
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/models"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            }
        ),
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)
    overrides = {
        "_deployment_namespace": "llm-d-bench-run",
        "runtime": {
            "modelSource": "auto-cache",
            "storageVolumeId": "storage-abc123",
            "modelPvcClaimName": "stale-claim",
        },
        "officialGuide": {
            "renderedManifest": original,
            "manifestChecksum": text_checksum(original),
        },
    }
    artifact = await adapter.render(
        GuideDefinition("optimized-baseline", "source", "hash", "supported"),
        overrides,
    )
    rewritten = yaml.safe_load(Path(artifact.manifest_ref).read_text(encoding="utf-8"))
    volume = rewritten["spec"]["template"]["spec"]["volumes"][0]
    assert volume["nfs"] == {"server": "nfs.example.com", "path": "/export/models"}
    assert "persistentVolumeClaim" not in volume
    assert artifact.manifest_checksum == text_checksum(Path(artifact.manifest_ref).read_text(encoding="utf-8"))
    assert artifact.deployment_contract["inlineMount"] is True
    assert overrides["officialGuide"]["renderedManifest"] == original


@pytest.mark.asyncio
async def test_exact_render_rewrites_mismatched_inline_storage(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"hostPath": {"path": "/data/volume-a", "type": "DirectoryOrCreate"}})
    deployment = {
        "readinessDeployments": ["decode"],
        "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
    }
    source = {"guide": "optimized-baseline", "commit": "a" * 40}
    monkeypatch.setattr(
        configuration_manifest,
        "validate_configuration_manifest_content",
        lambda content, _guide: (
            content["officialGuide"]["renderedManifest"],
            "sha256:source",
            deployment,
            source,
        ),
    )
    monkeypatch.setattr(configuration_manifest, "instrument_manifest", lambda artifact, _: artifact)
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/volume-b"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            }
        ),
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)
    overrides = {
        "_deployment_namespace": "llm-d-bench-run",
        "runtime": {"modelSource": "auto-cache", "storageVolumeId": "storage-volume-b"},
        "officialGuide": {
            "renderedManifest": original,
            "manifestChecksum": text_checksum(original),
        },
    }
    artifact = await adapter.render(GuideDefinition("optimized-baseline", "source", "hash", "supported"), overrides)
    rewritten = yaml.safe_load(Path(artifact.manifest_ref).read_text(encoding="utf-8"))
    volume = rewritten["spec"]["template"]["spec"]["volumes"][0]
    assert volume["nfs"] == {"server": "nfs.example.com", "path": "/export/volume-b"}
    assert "hostPath" not in volume
    assert artifact.deployment_contract["inlineMount"] is True


@pytest.mark.asyncio
async def test_exact_render_propagates_storage_auth_error(monkeypatch, tmp_path: Path):
    from llm_d_lens.deploy.providers import storage_mount
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError

    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-abc123"}})
    deployment = {
        "readinessDeployments": ["decode"],
        "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
    }
    source = {"guide": "optimized-baseline", "commit": "a" * 40}
    monkeypatch.setattr(
        configuration_manifest,
        "validate_configuration_manifest_content",
        lambda *_: (original, "sha256:source", deployment, source),
    )
    monkeypatch.setattr(
        storage_mount,
        "resolve_mount",
        AsyncMock(side_effect=ClusterInventoryAuthError("unauthorized (401)")),
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ClusterInventoryAuthError):
        await adapter.render(
            GuideDefinition("optimized-baseline", "source", "hash", "supported"),
            {
                "_deployment_namespace": "llm-d-bench-run",
                "runtime": {"modelSource": "auto-cache", "storageVolumeId": "storage-abc123"},
                "officialGuide": {
                    "renderedManifest": original,
                    "manifestChecksum": text_checksum(original),
                },
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [False, True])
async def test_deploy_rewrites_mismatched_inline_storage_before_apply(monkeypatch, tmp_path: Path, marked):
    original = _storage_manifest({"hostPath": {"path": "/data/volume-a", "type": "DirectoryOrCreate"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        manifest_checksum=text_checksum(original),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
            **({"inlineMount": True} if marked else {}),
        },
    )
    runner = _Runner()
    adapter = ConfigurationManifestAdapter(_RoutedDelegate(), runner, "llm-d-bench-", 30, tmp_path)
    monkeypatch.setattr(
        configuration_manifest,
        "_resolve_inline_storage_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/volume-b"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            }
        ),
    )
    result = await adapter.deploy(
        artifact,
        {
            "namespace": "llm-d-bench-run",
            "provenance": {"cluster_server_id": "d459a19d"},
            "runtime": {"storageVolumeId": "storage-volume-b"},
        },
    )
    applied = runner.commands[-1]
    rewritten = yaml.safe_load(Path(applied[-1]).read_text(encoding="utf-8"))
    volume = rewritten["spec"]["template"]["spec"]["volumes"][0]
    assert volume["nfs"] == {"server": "nfs.example.com", "path": "/export/volume-b"}
    assert "hostPath" not in volume
    assert manifest.read_text(encoding="utf-8") == original
    assert result["_artifact"].deployment_contract["inlineMount"] is True


@pytest.mark.asyncio
async def test_deploy_rejects_prepared_reviewed_storage_source_change(monkeypatch, tmp_path: Path):
    from llm_d_lens.deploy.providers import storage_mount

    original = _storage_manifest({"nfs": {"server": "nfs.example.com", "path": "/export/reviewed"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        manifest_checksum=text_checksum(original),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
            "inlineMount": True,
        },
    )
    monkeypatch.setattr(
        storage_mount,
        "resolve_mount",
        AsyncMock(
            return_value={
                "volume_source": {"nfs": {"server": "nfs.example.com", "path": "/export/changed"}},
                "mount_path": "/model-cache",
                "read_only": True,
                "model_source": "auto-cache",
            }
        ),
    )
    delegate = AsyncMock()
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ValueError, match="Storage source changed after plan review"):
        await adapter.deploy(
            artifact,
            {
                "namespace": "llm-d-bench-run",
                "provenance": {"cluster_server_id": "d459a19d", "_prepared_plan_id": "plan-1"},
                "runtime": {"modelSource": "auto-cache", "storageVolumeId": "storage-volume-b"},
            },
        )
    assert manifest.read_text(encoding="utf-8") == original
    delegate.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_deploy_propagates_storage_auth_error(monkeypatch, tmp_path: Path):
    from llm_d_lens.deploy.providers import storage_mount
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError

    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-abc123"}})
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(original, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="optimized-baseline",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        manifest_checksum=text_checksum(original),
        deployment_contract={
            "readinessDeployments": ["decode"],
            "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
        },
    )
    monkeypatch.setattr(
        storage_mount,
        "resolve_mount",
        AsyncMock(side_effect=ClusterInventoryAuthError("unauthorized (401)")),
    )
    adapter = ConfigurationManifestAdapter(_RoutedDelegate(), _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ClusterInventoryAuthError):
        await adapter.deploy(
            artifact,
            {"namespace": "llm-d-bench-run", "runtime": {"storageVolumeId": "storage-abc123"}},
        )


@pytest.mark.asyncio
async def test_exact_render_rejects_legacy_pvc_without_storage_volume(monkeypatch, tmp_path: Path):
    original = _storage_manifest({"persistentVolumeClaim": {"claimName": "prism-storage-abc123"}})
    deployment = {
        "readinessDeployments": ["decode"],
        "endpoint": {"protocol": "http", "serviceName": "modelserver", "port": 8000},
    }
    source = {"guide": "optimized-baseline", "commit": "a" * 40}
    monkeypatch.setattr(
        configuration_manifest,
        "validate_configuration_manifest_content",
        lambda *_: (original, "sha256:source", deployment, source),
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)
    with pytest.raises(ValueError, match="resolvable storage volume"):
        await adapter.render(
            GuideDefinition("optimized-baseline", "source", "hash", "supported"),
            {
                "_deployment_namespace": "llm-d-bench-run",
                "runtime": {"modelSource": "auto-cache"},
                "officialGuide": {
                    "renderedManifest": original,
                    "manifestChecksum": text_checksum(original),
                },
            },
        )


def _vllm_deployment(name: str, *, args=None, shell_style: bool = False, grace=None, prestop=None):
    container = {
        "name": "modelserver",
        "image": "vllm/vllm-openai:v1",
        "command": ["/bin/sh", "-c"] if shell_style else ["vllm", "serve"],
        "args": ["vllm serve model --max-model-len=4096"] if shell_style else ["model", "--max-model-len=4096"],
    }
    if args is not None:
        container["args"] = args
    if prestop is not None:
        container["lifecycle"] = {"preStop": prestop}
    pod = {"containers": [container]}
    if grace is not None:
        pod["terminationGracePeriodSeconds"] = grace
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name},
        "spec": {"template": {"spec": pod}},
    }


def test_graceful_shutdown_manifest_applies_vllm_settings():
    manifest = yaml.safe_dump_all(
        [_vllm_deployment("decode"), _vllm_deployment("prefill", shell_style=True)],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    documents = list(yaml.safe_load_all(rendered))
    for document in documents:
        pod = document["spec"]["template"]["spec"]
        assert pod["terminationGracePeriodSeconds"] == 120
        container = pod["containers"][0]
        assert container["lifecycle"]["preStop"]["exec"]["command"] == ["/bin/sh", "-c", "sleep 5"]

    decode = documents[0]["spec"]["template"]["spec"]["containers"][0]
    assert decode["args"] == ["model", "--max-model-len=4096", "--shutdown-timeout=90"]
    prefill = documents[1]["spec"]["template"]["spec"]["containers"][0]
    assert prefill["args"][0].endswith("--shutdown-timeout=90")
    assert [entry["runtime"] for entry in report["containers"]] == ["vllm", "vllm"]
    assert report["warnings"] == []


def test_graceful_shutdown_manifest_patches_shell_command_script():
    from llm_d_lens.configuration.manifest_facts import _invocation_tokens

    document = _vllm_deployment("command-shell")
    container = document["spec"]["template"]["spec"]["containers"][0]
    container["command"] = ["/bin/sh", "-c", "vllm serve model --max-model-len=4096"]
    container.pop("args")

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(
        yaml.safe_dump_all([document], sort_keys=False)
    )

    rendered_container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    assert rendered_container["command"][2].endswith("--shutdown-timeout=90")
    assert not rendered_container.get("args")
    assert report["containers"][0]["shutdownTimeoutSeconds"] == 90
    assert "--shutdown-timeout=90" in _invocation_tokens(rendered_container, "command-shell")


def test_graceful_shutdown_manifest_patches_python_module_invocation():
    from llm_d_lens.configuration.manifest_facts import _invocation_tokens

    document = _vllm_deployment("python-module")
    container = document["spec"]["template"]["spec"]["containers"][0]
    container["command"] = ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    container["args"] = ["--model", "model"]

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(
        yaml.safe_dump_all([document], sort_keys=False)
    )

    rendered_container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    assert "--shutdown-timeout=90" in rendered_container["args"]
    assert report["containers"][0]["shutdownTimeoutSeconds"] == 90
    assert "--shutdown-timeout=90" in _invocation_tokens(rendered_container, "python-module")


@pytest.mark.parametrize(
    ("command", "args"),
    [
        (["/bin/sh", "-c"], ["exec vllm serve model \\\n  --tensor-parallel-size=4\n"]),
        (["/bin/sh", "-c"], ['vllm serve model --host "$HOST_IP" --shutdown-timeout 30']),
        (["vllm"], ["serve", "model"]),
    ],
)
def test_graceful_shutdown_manifest_patches_recognizable_invocations(command, args):
    from llm_d_lens.configuration.manifest_facts import vllm_argument_value

    document = _vllm_deployment("recognizable")
    container = document["spec"]["template"]["spec"]["containers"][0]
    container["command"] = command
    container["args"] = args

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(
        yaml.safe_dump_all([document], sort_keys=False)
    )

    rendered_container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    assert vllm_argument_value(rendered_container, {"--shutdown-timeout"}, "recognizable") == "90"
    assert report["containers"][0]["shutdownTimeoutSeconds"] == 90
    assert report["warnings"] == []


def test_graceful_shutdown_manifest_keeps_non_literal_shutdown_timeout():
    document = _vllm_deployment("variable-timeout")
    container = document["spec"]["template"]["spec"]["containers"][0]
    container["command"] = ["/bin/sh", "-c", "vllm serve model --shutdown-timeout=$TIMEOUT"]
    container.pop("args")

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(
        yaml.safe_dump_all([document], sort_keys=False)
    )

    rendered_container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    assert rendered_container["command"][2] == "vllm serve model --shutdown-timeout=$TIMEOUT"
    assert report["containers"][0]["shutdownTimeoutSeconds"] is None


def test_graceful_shutdown_manifest_skips_unsafe_shell_command_with_warning():
    document = _vllm_deployment("unsafe-shell")
    container = document["spec"]["template"]["spec"]["containers"][0]
    container["command"] = ["/bin/sh", "-c", "vllm serve model && echo done"]
    container.pop("args")

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(
        yaml.safe_dump_all([document], sort_keys=False)
    )

    rendered_container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    assert rendered_container["command"] == ["/bin/sh", "-c", "vllm serve model && echo done"]
    assert report["containers"][0]["shutdownTimeoutSeconds"] is None
    assert any("could not safely apply" in warning for warning in report["warnings"])


def test_graceful_shutdown_manifest_preserves_existing_values_and_handles_sglang():
    manifest = yaml.safe_dump_all(
        [
            _vllm_deployment(
                "decode",
                args=["model", "--shutdown-timeout=180"],
                grace=300,
                prestop={"exec": {"command": ["custom-drain"]}},
            ),
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "sglang"},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "modelserver",
                                    "image": "lmsysorg/sglang:latest",
                                    "command": ["python", "-m", "sglang.launch_server"],
                                    "args": ["--model", "test"],
                                }
                            ]
                        }
                    }
                },
            },
        ],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    documents = list(yaml.safe_load_all(rendered))
    decode_pod = documents[0]["spec"]["template"]["spec"]
    decode = decode_pod["containers"][0]
    assert decode_pod["terminationGracePeriodSeconds"] == 300
    assert decode["args"] == ["model", "--shutdown-timeout=180"]
    assert decode["lifecycle"]["preStop"]["exec"]["command"] == ["custom-drain"]
    sglang = documents[1]["spec"]["template"]["spec"]["containers"][0]
    assert not any("--shutdown-timeout" in str(item) for item in sglang["args"])
    assert sglang["lifecycle"]["preStop"]["exec"]["command"] == ["/bin/sh", "-c", "sleep 5"]
    assert report["containers"][0]["shutdownTimeoutSeconds"] == 180
    assert report["containers"][1]["runtime"] == "sglang"
    assert report["warnings"]


def test_graceful_shutdown_manifest_expands_grace_for_longer_timeout():
    manifest = yaml.safe_dump_all(
        [_vllm_deployment("decode", args=["model", "--shutdown-timeout=180"])],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    pod = yaml.safe_load(rendered)["spec"]["template"]["spec"]
    assert pod["terminationGracePeriodSeconds"] == 195
    assert report["containers"][0]["terminationGracePeriodSeconds"] == 195


def test_graceful_shutdown_manifest_is_idempotent():
    manifest = yaml.safe_dump_all([_vllm_deployment("decode", shell_style=True)], sort_keys=False)

    first, _ = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)
    second, _ = configuration_manifest.prepare_graceful_shutdown_manifest(first)

    assert second == first


def test_graceful_shutdown_manifest_covers_leader_worker_templates():
    manifest = yaml.safe_dump_all(
        [
            {
                "apiVersion": "llm-d.ai/v1alpha1",
                "kind": "LeaderWorkerSet",
                "metadata": {"name": "wide-ep"},
                "spec": {
                    "leaderWorkerTemplate": {
                        "leaderTemplate": {
                            "spec": {
                                "containers": [
                                    {
                                        "name": "modelserver-leader",
                                        "image": "vllm/vllm-openai:v1",
                                        "command": ["/bin/sh", "-c"],
                                        "args": ["vllm serve model"],
                                    }
                                ]
                            }
                        },
                        "workerTemplate": {
                            "spec": {
                                "containers": [
                                    {
                                        "name": "modelserver-worker",
                                        "image": "vllm/vllm-openai:v1",
                                        "command": ["/bin/sh", "-c"],
                                        "args": ["bash worker.sh"],
                                    }
                                ]
                            }
                        },
                    }
                },
            }
        ],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    document = yaml.safe_load(rendered)
    templates = document["spec"]["leaderWorkerTemplate"]
    for key in ("leaderTemplate", "workerTemplate"):
        assert templates[key]["spec"]["terminationGracePeriodSeconds"] == 120
    leader = templates["leaderTemplate"]["spec"]["containers"][0]
    worker = templates["workerTemplate"]["spec"]["containers"][0]
    assert leader["args"][0].endswith("--shutdown-timeout=90")
    assert not any("--shutdown-timeout" in str(item) for item in worker["args"])
    assert len(report["containers"]) == 2


def test_graceful_shutdown_manifest_covers_disaggregated_set_roles():
    def role(name):
        return {
            "name": name,
            "spec": {
                "leaderWorkerTemplate": {
                    "size": 1,
                    "workerTemplate": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "modelserver",
                                    "image": "vllm/vllm-openai:v1",
                                    "command": ["vllm", "serve"],
                                    "args": ["model"],
                                }
                            ]
                        }
                    },
                }
            },
        }

    manifest = yaml.safe_dump(
        {
            "apiVersion": "disaggregatedset.x-k8s.io/v1",
            "kind": "DisaggregatedSet",
            "metadata": {"name": "pd-disagg"},
            "spec": {"roles": [role("prefill"), role("decode")]},
        },
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    document = yaml.safe_load(rendered)
    for item in document["spec"]["roles"]:
        pod = item["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
        assert pod["terminationGracePeriodSeconds"] == 120
        assert pod["containers"][0]["args"][-1] == "--shutdown-timeout=90"
    assert [entry["container"] for entry in report["containers"]] == ["modelserver", "modelserver"]


@pytest.mark.asyncio
@pytest.mark.parametrize("directory", [False, True])
async def test_render_applies_graceful_shutdown_to_delegate_manifest(monkeypatch, tmp_path, directory):
    manifest = yaml.safe_dump_all([_vllm_deployment("decode")], sort_keys=False)
    source = tmp_path / "source.yaml"
    source.write_text(manifest, encoding="utf-8")
    if directory:
        overlay = tmp_path / "overlay"
        overlay.mkdir()
        (overlay / "manifest.yaml").write_text(manifest, encoding="utf-8")
        (overlay / "kustomization.yaml").write_text("resources:\n- manifest.yaml\n", encoding="utf-8")
        manifest_ref = str(overlay)
    else:
        manifest_ref = str(source)

    delegate = SimpleNamespace(
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="baseline-vllm",
                artifact_hash="source",
                manifest_ref=manifest_ref,
                manifest_checksum="sha256:source",
            )
        )
    )
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llmd-", 5, tmp_path / "output")

    artifact = await adapter.render(GuideDefinition("baseline-vllm", "source", "hash", "stable"), {})

    path = Path(artifact.manifest_ref)
    if directory:
        path = path / "manifest.yaml"
    documents = [item for item in yaml.safe_load_all(path.read_text()) if isinstance(item, dict)]
    deployment = next(item for item in documents if item.get("kind") == "Deployment")
    pod = deployment["spec"]["template"]["spec"]
    assert pod["terminationGracePeriodSeconds"] == 120
    assert "--shutdown-timeout=90" in pod["containers"][0]["args"]
    assert artifact.deployment_contract["gracefulShutdown"]["containers"]
    if directory:
        assert (overlay / "manifest.yaml").read_text(encoding="utf-8") == manifest
    else:
        assert source.read_text(encoding="utf-8") == manifest


def test_graceful_shutdown_sets_kv_load_failure_policy_in_structured_args():
    transfer = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"backends": ["UCX"]},
    }
    manifest = yaml.safe_dump_all(
        [
            _vllm_deployment(
                "decode",
                args=["model", "--kv-transfer-config", json.dumps(transfer)],
            )
        ],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    index = container["args"].index("--kv-transfer-config")
    updated = json.loads(container["args"][index + 1])
    assert updated["kv_load_failure_policy"] == "recompute"
    assert updated["kv_connector"] == "NixlConnector"
    assert updated["kv_role"] == "kv_both"
    assert updated["kv_connector_extra_config"] == {"backends": ["UCX"]}
    assert report["kvTransferConfigsDetected"] == 1
    assert report["kvTransferConfigsUpdated"] == 1
    assert report["warnings"] == []


def test_graceful_shutdown_sets_kv_load_failure_policy_in_shell_args():
    manifest = yaml.safe_dump_all(
        [
            _vllm_deployment(
                "prefill",
                shell_style=True,
                args=['vllm serve model --kv-transfer-config \'{"kv_connector":"NixlConnector","kv_role":"kv_both"}\''],
            )
        ],
        sort_keys=False,
    )

    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)

    command = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "kv_load_failure_policy" in command
    assert "recompute" in command
    assert report["kvTransferConfigsDetected"] == 1
    assert report["kvTransferConfigsUpdated"] == 1


def test_graceful_shutdown_kv_policy_is_idempotent_and_preserved():
    transfer = {"kv_connector": "NixlConnector", "kv_load_failure_policy": "recompute"}
    manifest = yaml.safe_dump_all(
        [
            _vllm_deployment(
                "decode",
                args=["model", "--kv-transfer-config", json.dumps(transfer)],
            )
        ],
        sort_keys=False,
    )

    first, first_report = configuration_manifest.prepare_graceful_shutdown_manifest(manifest)
    second, second_report = configuration_manifest.prepare_graceful_shutdown_manifest(first)

    assert second == first
    assert first_report["kvTransferConfigsDetected"] == 1
    assert first_report["kvTransferConfigsUpdated"] == 0
    assert second_report["kvTransferConfigsUpdated"] == 0


def test_graceful_shutdown_ignores_non_kv_and_invalid_transfer_configs():
    without_kv = yaml.safe_dump_all([_vllm_deployment("decode")], sort_keys=False)
    _, no_kv_report = configuration_manifest.prepare_graceful_shutdown_manifest(without_kv)
    assert no_kv_report["kvTransferConfigsDetected"] == 0

    invalid = yaml.safe_dump_all(
        [
            _vllm_deployment(
                "decode",
                args=["model", "--kv-transfer-config", "{not-json}"],
            )
        ],
        sort_keys=False,
    )
    rendered, report = configuration_manifest.prepare_graceful_shutdown_manifest(invalid)
    container = yaml.safe_load(rendered)["spec"]["template"]["spec"]["containers"][0]
    index = container["args"].index("--kv-transfer-config")
    assert container["args"][index + 1] == "{not-json}"
    assert report["kvTransferConfigsDetected"] == 1
    assert report["kvTransferConfigsUpdated"] == 0
    assert "not a JSON object" in report["warnings"][0]


def _disaggregated_set(slices):
    return {
        "apiVersion": "disaggregatedset.x-k8s.io/v1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd-disagg-xpu"},
        "spec": {
            "slices": slices,
            "roles": [
                {
                    "name": "prefill",
                    "spec": {
                        "replicas": 4,
                        "leaderWorkerTemplate": {
                            "workerTemplate": {
                                "spec": {"containers": [{"name": "modelserver", "image": "vllm/vllm-openai:v1"}]}
                            }
                        },
                    },
                },
                {
                    "name": "decode",
                    "spec": {
                        "replicas": 1,
                        "leaderWorkerTemplate": {
                            "workerTemplate": {
                                "spec": {"containers": [{"name": "modelserver", "image": "vllm/vllm-openai:v1"}]}
                            }
                        },
                    },
                },
            ],
        },
    }


def test_single_slice_disaggregated_set_manifest_preserves_slices():
    manifest = yaml.safe_dump_all([_disaggregated_set(2)], sort_keys=False)

    rendered, report = configuration_manifest.prepare_single_slice_disaggregated_set_manifest(manifest)

    document = yaml.safe_load(rendered)
    assert document["spec"]["slices"] == 2
    assert report["disaggregatedSets"] == 1
    assert report["adjusted"] == 0


def test_single_slice_disaggregated_set_manifest_leaves_other_kinds_unchanged():
    manifest = yaml.safe_dump_all([_vllm_deployment("decode")], sort_keys=False)

    rendered, report = configuration_manifest.prepare_single_slice_disaggregated_set_manifest(manifest)

    assert rendered == manifest
    assert report["disaggregatedSets"] == 0
    assert report["adjusted"] == 0


def test_single_slice_disaggregated_set_manifest_is_idempotent():
    manifest = yaml.safe_dump_all([_disaggregated_set(3)], sort_keys=False)

    first, first_report = configuration_manifest.prepare_single_slice_disaggregated_set_manifest(manifest)
    second, second_report = configuration_manifest.prepare_single_slice_disaggregated_set_manifest(first)

    assert second == first
    assert first_report["adjusted"] == 0
    assert second_report["adjusted"] == 0


@pytest.mark.asyncio
async def test_render_preserves_single_slice_disaggregated_set_contract(monkeypatch, tmp_path):
    manifest = yaml.safe_dump_all([_disaggregated_set(2)], sort_keys=False)
    source = tmp_path / "manifest.yaml"
    source.write_text(manifest, encoding="utf-8")
    delegate = SimpleNamespace(
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="pd-disaggregation",
                artifact_hash="source",
                manifest_ref=str(source),
                manifest_checksum="sha256:source",
            )
        )
    )
    monkeypatch.setattr(configuration_manifest, "configured_target_node", lambda: None)
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llmd-", 5, tmp_path / "output")

    artifact = await adapter.render(GuideDefinition("pd-disaggregation", "source", "hash", "stable"), {})

    documents = list(yaml.safe_load_all(Path(artifact.manifest_ref).read_text()))
    assert any(item["kind"] == "ConfigMap" and "prism_kv_engine.py" in item["data"] for item in documents)
    document = next(item for item in documents if item["kind"] == "DisaggregatedSet")
    assert document["spec"]["slices"] == 2
    assert artifact.deployment_contract["disaggregatedSet"]["slices"] == 2


@pytest.mark.asyncio
async def test_native_cpu_cache_composition_renders_before_deploy(monkeypatch, tmp_path):
    from llm_d_lens.deploy import guide_planning

    base = {
        "kind": "Deployment",
        "metadata": {"name": "model"},
        "spec": {
            "template": {"spec": {"containers": [{"name": "modelserver", "image": "runtime:1", "args": ["model"]}]}}
        },
    }
    source = tmp_path / "base.yaml"
    source.write_text(yaml.safe_dump(base))
    donor = json.loads(json.dumps(base))
    donor["spec"]["template"]["spec"]["containers"][0]["args"] += [
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"cpu_bytes_to_use": 1024**3},
            }
        ),
    ]
    runner = AsyncMock(return_value=(0, yaml.safe_dump(donor), ""))
    monkeypatch.setattr(guide_planning, "select_manifest_paths", lambda *args: {"guidePath": "guides/cache"})
    delegate = SimpleNamespace(
        _guide_root=tmp_path,
        _accelerator="gpu",
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="optimized-baseline", artifact_hash="base", manifest_ref=str(source)
            )
        ),
    )
    adapter = ConfigurationManifestAdapter(delegate, runner, "test-", 5, tmp_path / "output")
    artifact = await adapter.render(
        GuideDefinition("optimized-baseline", "revision", "hash", "stable"),
        {"guideComposition": {"nativeCpuCacheGiB": 4}},
    )
    rendered = Path(artifact.manifest_ref).read_text()
    assert "OffloadingConnector" in rendered
    assert str(4 * 1024**3) in rendered
    assert "OffloadingConnector" not in source.read_text()
    deployment = next(
        document
        for document in yaml.safe_load_all(rendered)
        if document.get("kind") == "Deployment" and document["metadata"]["name"] == "model"
    )
    pod = deployment["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert pod["terminationGracePeriodSeconds"] == 120
    assert "--shutdown-timeout=90" in container["args"]
    assert container["lifecycle"]["preStop"]["exec"]["command"] == ["/bin/sh", "-c", "sleep 5"]
    kv_config = json.loads(container["args"][container["args"].index("--kv-transfer-config") + 1])
    assert kv_config["kv_load_failure_policy"] == "recompute"
    runner.assert_awaited_once()


@pytest.mark.asyncio
async def test_readiness_derives_baseline_endpoint_url_excluding_epp_and_shadow_ports(tmp_path: Path):
    docs = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "optimized-baseline-decode"},
            "spec": {
                "template": {
                    "metadata": {"labels": {"llm-d.ai/role": "decode", "app": "vllm"}},
                    "spec": {
                        "containers": [
                            {
                                "name": "modelserver",
                                "image": "vllm:1",
                                "ports": [{"name": "http", "containerPort": 8000, "protocol": "TCP"}],
                            }
                        ]
                    },
                }
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "optimized-baseline-epp"},
            "spec": {
                "selector": {"llm-d.ai/role": "decode"},
                "ports": [{"port": 80, "targetPort": 8000}],
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "optimized-baseline-ip-5790737e"},
            "spec": {
                "selector": {"llm-d.ai/role": "decode"},
                "ports": [{"port": 54321, "targetPort": 54321}],
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "epp-grpc"},
            "spec": {
                "selector": {"llm-d.ai/role": "decode"},
                "ports": [{"port": 9002, "targetPort": 9002}, {"port": 9090, "targetPort": 9090}],
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "optimized-baseline-epp-model-servers"},
            "spec": {
                "clusterIP": "None",
                "selector": {"llm-d.ai/role": "decode"},
                "ports": [{"port": 8000, "targetPort": 8000}],
            },
        },
    ]
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False), encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        guide_id="source-composition",
        artifact_hash="hash",
        manifest_ref=str(manifest),
        deployment_contract={
            "readinessDeployments": ["optimized-baseline-decode"],
            "endpoint": {"protocol": "http", "serviceName": "optimized-baseline-epp", "port": 80},
        },
    )
    adapter = ConfigurationManifestAdapter(AsyncMock(), _Runner(), "llm-d-bench-", 30, tmp_path)

    execution = {"namespace": "llm-d-bench-ns", "_artifact": artifact}
    result = await adapter.readiness(execution)

    assert result.accepted
    assert execution["endpoint_url"] == "http://optimized-baseline-epp.llm-d-bench-ns.svc.cluster.local:80"
    assert (
        execution["baseline_endpoint_url"]
        == "http://optimized-baseline-epp-model-servers.llm-d-bench-ns.svc.cluster.local:8000"
    )

    # Already-populated baseline_endpoint_url is preserved.
    preserved = {
        "namespace": "llm-d-bench-ns",
        "_artifact": artifact,
        "baseline_endpoint_url": "http://explicit-baseline.llm-d-bench-ns.svc.cluster.local:8000",
    }
    await adapter.readiness(preserved)
    assert preserved["baseline_endpoint_url"] == "http://explicit-baseline.llm-d-bench-ns.svc.cluster.local:8000"


def test_manifest_baseline_endpoint_port_resolution_and_ranking():
    # 1. Omitted targetPort defaults to port; named targetPort resolves container.ports[*].name.
    named_manifest = yaml.safe_dump_all(
        [
            {
                "kind": "Deployment",
                "metadata": {"name": "decode"},
                "spec": {
                    "template": {
                        "metadata": {"labels": {"app": "vllm"}},
                        "spec": {
                            "containers": [
                                {"name": "modelserver", "ports": [{"name": "serving", "containerPort": 8000}]}
                            ]
                        },
                    }
                },
            },
            {
                "kind": "Service",
                "metadata": {"name": "headless-model-servers"},
                "spec": {"clusterIP": "None", "selector": {"app": "vllm"}, "ports": [{"port": 8000}]},
            },
            {
                "kind": "Service",
                "metadata": {"name": "clusterip-named"},
                "spec": {"selector": {"app": "vllm"}, "ports": [{"port": 80, "targetPort": "serving"}]},
            },
        ],
        sort_keys=False,
    )
    # Non-headless ClusterIP wins over headless even when headless has -model-servers suffix and port 8000.
    assert (
        configuration_manifest._manifest_baseline_endpoint(named_manifest, "ns", "router")
        == "http://clusterip-named.ns.svc.cluster.local:80"
    )

    # 2. Omitted container.ports infers port from --port (via _invocation_tokens/_option), excluding EPP/shadow ports.
    inferred_manifest = yaml.safe_dump_all(
        [
            {
                "kind": "Deployment",
                "metadata": {"name": "decode"},
                "spec": {
                    "template": {
                        "metadata": {"labels": {"app": "vllm"}},
                        "spec": {
                            "containers": [
                                {"name": "modelserver", "command": ["vllm", "serve"], "args": ["org/m", "--port=8080"]}
                            ]
                        },
                    }
                },
            },
            {
                "kind": "Service",
                "metadata": {"name": "shadow"},
                "spec": {"selector": {"app": "vllm"}, "ports": [{"port": 54321}]},
            },
            {
                "kind": "Service",
                "metadata": {"name": "epp-metrics"},
                "spec": {"selector": {"app": "vllm"}, "ports": [{"port": 9090}, {"port": 9002}]},
            },
            {
                "kind": "Service",
                "metadata": {"name": "direct-baseline"},
                "spec": {"selector": {"app": "vllm"}, "ports": [{"port": 8080}]},
            },
        ],
        sort_keys=False,
    )
    assert (
        configuration_manifest._manifest_baseline_endpoint(inferred_manifest, "ns", "router")
        == "http://direct-baseline.ns.svc.cluster.local:8080"
    )

    # 3. DisaggregatedSet decode/prefill workloads default to port 8000 when container.ports and --port are omitted.
    disagg_manifest = yaml.safe_dump_all(
        [
            _disaggregated_set(1),
            {
                "kind": "Service",
                "metadata": {"name": "pd-baseline"},
                "spec": {"selector": {"llm-d.ai/role": "decode"}, "ports": [{"port": 8000}]},
            },
        ],
        sort_keys=False,
    )
    # _disaggregated_set has no role labels on workerTemplate, so add a label on role 1:
    disagg_docs = list(yaml.safe_load_all(disagg_manifest))
    disagg_docs[0]["spec"]["roles"][1]["metadata"] = {"labels": {"llm-d.ai/role": "decode"}}
    assert (
        configuration_manifest._manifest_baseline_endpoint(
            yaml.safe_dump_all(disagg_docs, sort_keys=False), "ns", "router"
        )
        == "http://pd-baseline.ns.svc.cluster.local:8000"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "accelerator,resources,existing,policy,capabilities,expected",
    [
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            None,
            {"mode": "auto"},
            {"items": [{"metadata": {"name": "nvidia"}}], "nodes": [{"metadata": {"name": "gpu-1"}}]},
            "nvidia",
        ),
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            None,
            {"mode": "auto"},
            {"items": [], "nodes": [{"metadata": {"name": "gpu-1"}}]},
            None,
        ),
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            None,
            {"mode": "auto"},
            {"items": [], "nodes": [], "restricted": True},
            "nvidia",
        ),
        (
            "nvidia",
            {"claims": [{"name": "gpu"}]},
            None,
            {"mode": "auto"},
            {"items": [], "nodes": [], "restricted": True},
            None,
        ),
        (
            "intel-xpu",
            {"limits": {"gpu.intel.com/i915": "1"}},
            None,
            {"mode": "auto"},
            {"items": [], "nodes": [], "restricted": True},
            None,
        ),
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            "custom-rc",
            {"mode": "auto"},
            {"items": [], "nodes": [], "restricted": True},
            "custom-rc",
        ),
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            None,
            {"mode": "named", "name": "manual-rc"},
            {"items": [], "nodes": [], "restricted": True},
            "manual-rc",
        ),
        (
            "nvidia",
            {"limits": {"nvidia.com/gpu": "1"}},
            "nvidia",
            {"mode": "node-default"},
            {"items": [], "nodes": [], "restricted": True},
            None,
        ),
    ],
)
async def test_configuration_manifest_adapter_applies_runtime_class_under_restricted_discovery(
    monkeypatch, tmp_path, accelerator, resources, existing, policy, capabilities, expected
):
    manifest = yaml.safe_dump(
        {
            "kind": "Pod",
            "spec": {
                **({"runtimeClassName": existing} if existing else {}),
                "containers": [{"name": "modelserver", "resources": resources}],
            },
        }
    )
    source = tmp_path / "source.yaml"
    source.write_text(manifest, encoding="utf-8")
    delegate = SimpleNamespace(
        _accelerator=accelerator,
        render=AsyncMock(
            return_value=GuideDeploymentArtifact(
                guide_id="baseline-vllm",
                artifact_hash="source",
                manifest_ref=str(source),
                manifest_checksum="sha256:source",
            )
        ),
    )
    monkeypatch.setattr(configuration_manifest, "discover_runtime_classes", AsyncMock(return_value=capabilities))
    adapter = ConfigurationManifestAdapter(delegate, _Runner(), "llmd-", 5, tmp_path / "output")
    artifact = await adapter.render(
        GuideDefinition("baseline-vllm", "source", "hash", "stable"),
        {"_runtime_class_policy": policy, "_cluster_id": "cluster-a"},
    )
    rendered = yaml.safe_load(Path(artifact.manifest_ref).read_text(encoding="utf-8"))
    assert rendered["spec"].get("runtimeClassName") == expected


@pytest.mark.asyncio
async def test_validate_prepared_router_reconciles_rbac_before_validating_frozen_bundle(monkeypatch):
    from llm_d_lens.deploy.providers import deployment_bundle

    calls = []

    async def reconcile(*args, **kwargs):
        calls.append(("reconcile", args, kwargs))

    async def validate(*args, **kwargs):
        calls.append(("validate", args, kwargs))

    monkeypatch.setattr(deployment_bundle, "resolve_helm_rbac_mode", AsyncMock(return_value=False))
    monkeypatch.setattr(deployment_bundle, "reconcile_deployment_bundle_namespaced_rbac", reconcile)
    monkeypatch.setattr(deployment_bundle, "validate_frozen_bundle", validate)
    runner = AsyncMock()
    delegate = SimpleNamespace(_bundle_command_runner=runner)
    adapter = ConfigurationManifestAdapter.__new__(ConfigurationManifestAdapter)
    adapter._delegate = delegate
    bundle = {"schemaVersion": "guide-deployment-bundle.v1"}
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        source_ref="a" * 40,
        deployment_contract={"deploymentBundle": bundle},
    )

    await adapter.validate_prepared_router(artifact, "llmd-owned", cluster_id="cluster-a")

    assert [call[0] for call in calls] == ["reconcile", "validate"]
    reconcile_call, validate_call = calls
    assert reconcile_call[1] == (bundle,)
    assert reconcile_call[2] == {
        "guide": "optimized-baseline",
        "source_commit": "a" * 40,
        "namespace": "llmd-owned",
        "command_runner": runner,
    }
    assert validate_call[1] == (bundle,)
    assert validate_call[2] == {
        "guide": "optimized-baseline",
        "source_commit": "a" * 40,
        "namespace": "llmd-owned",
        "command_runner": runner,
        "strip_metrics_auth_rbac": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("already_marked", [False, True])
async def test_source_deploy_stamps_namespaced_rbac_only_when_missing(tmp_path, already_marked):
    from llm_d_lens.deploy.capabilities import deployment_rbac_labels
    from llm_d_lens.infrastructure.artifacts.manifests import text_checksum

    namespace = "llmd-owned"
    labels = deployment_rbac_labels(namespace)
    documents = [
        {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "model"}},
        {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {
                "name": "router",
                **({"labels": dict(labels)} if already_marked else {}),
            },
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "Role",
            "metadata": {
                "name": "reader",
                "labels": {"keep": "yes", **(labels if already_marked else {})},
            },
            "rules": [{"apiGroups": [""], "resources": ["services"], "verbs": ["get"]}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {
                "name": "binding",
                **({"labels": dict(labels)} if already_marked else {}),
            },
            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": "reader"},
            "subjects": [{"kind": "ServiceAccount", "name": "router"}],
        },
    ]
    content = yaml.safe_dump_all(documents, sort_keys=False)
    source = tmp_path / "source.yaml"
    source.write_text(content, encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        "source-composition",
        "hash",
        manifest_ref=str(source),
        source_ref="a" * 40,
        manifest_checksum=text_checksum(content),
        deployment_contract={
            "readinessDeployments": ["model"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
        },
    )
    runner = AsyncMock(return_value=(0, "ok", ""))
    output_root = tmp_path / "output"
    adapter = SourceCompositionAdapter(runner, "llmd-", 30, output_root=output_root)

    await adapter.deploy(artifact, {"namespace": namespace})

    commands = [call.args[0] for call in runner.await_args_list]
    applied = Path(commands[-1][-1])
    if already_marked:
        assert applied == source
        assert not output_root.exists()
        assert source.read_text(encoding="utf-8") == content
    else:
        assert applied.name == "source-owned-namespaced.yaml"
        assert applied.is_relative_to(output_root)
        rewritten = list(yaml.safe_load_all(applied.read_text(encoding="utf-8")))
        by_kind = {doc["kind"]: doc for doc in rewritten}
        assert by_kind["Deployment"]["metadata"].get("labels") is None
        assert by_kind["ServiceAccount"]["metadata"]["labels"] == labels
        assert by_kind["Role"]["metadata"]["labels"] == {"keep": "yes", **labels}
        assert by_kind["RoleBinding"]["metadata"]["labels"] == labels
        assert source.read_text(encoding="utf-8") == content
        manifest = json.loads((applied.parent / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["owner_id"] == text_checksum(applied.read_text(encoding="utf-8")).removeprefix("sha256:")
        assert commands[-1] == ["kubectl", "apply", "--namespace", namespace, "--filename", str(applied)]
