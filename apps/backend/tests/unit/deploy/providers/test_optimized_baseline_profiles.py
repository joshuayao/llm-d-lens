import hashlib
import shlex
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from llm_d_lens.deploy.providers.configuration_manifest import ConfigurationManifestAdapter
from llm_d_lens.deploy.providers.guide_adapter import GuideDefinition, GuideDeploymentArtifact
from llm_d_lens.deploy.providers.optimized_baseline import (
    OptimizedBaselineGuideAdapter,
    OptimizedBaselineGuidePolicy,
)


async def _runner(_command):
    return 0, "", ""


def _adapter(tmp_path: Path) -> tuple[OptimizedBaselineGuideAdapter, Path]:
    root = tmp_path / "guide"
    overlay = root / "rendered"
    overlay.mkdir(parents=True)
    full = root / "optimized.values.yaml"
    plugin_document = {
        "apiVersion": "llm-d.ai/v1alpha1",
        "kind": "EndpointPickerConfig",
        "plugins": [
            {"type": "approx-prefix-cache-producer"},
            {"type": "inflight-load-producer"},
            {"type": "prefix-cache-affinity-filter", "parameters": {"peakPrefillThroughput": 100}},
            {"type": "token-load-scorer"},
        ],
        "schedulingProfiles": [
            {
                "name": "default",
                "plugins": [
                    {"pluginRef": "prefix-cache-affinity-filter"},
                    {"pluginRef": "token-load-scorer"},
                ],
            }
        ],
    }
    full.write_text(
        yaml.safe_dump(
            {
                "router": {
                    "epp": {
                        "pluginsConfigFile": "full.yaml",
                        "pluginsCustomConfig": {"full.yaml": yaml.safe_dump(plugin_document)},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    neutral = root / "neutral.values.yaml"
    neutral.write_text("router: {}\n", encoding="utf-8")
    policy = OptimizedBaselineGuidePolicy(
        namespace_prefix="test",
        guide_root=root,
        overlay_path=overlay,
        router_base_values_path=full,
        router_values_path=full,
        neutral_router_values_path=neutral,
        gateway_mode_values_path=neutral,
        router_chart="chart",
        router_chart_version="1",
        router_release_name="router",
        model_deployment_name="model",
        endpoint_service_name="epp",
        endpoint_service_port=80,
        baseline_service_name="modelserver",
        baseline_service_port=8000,
        accelerator="intel-xpu",
        rendered_overlay_root=root,
    )
    return OptimizedBaselineGuideAdapter(
        GuideDefinition("optimized-baseline", "source", "hash", "supported"),
        _runner,
        policy=policy,
    ), overlay


def _plugin_types(values_path: Path) -> tuple[set[str], list[str]]:
    values = yaml.safe_load(values_path.read_text(encoding="utf-8"))
    epp = values["router"]["epp"]
    document = yaml.safe_load(epp["pluginsCustomConfig"][epp["pluginsConfigFile"]])
    return {item["type"] for item in document["plugins"]}, [
        item["pluginRef"] for item in document["schedulingProfiles"][0]["plugins"]
    ]


def _asset(name: str, content: str) -> dict[str, str]:
    return {"name": name, "content": content, "checksum": f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"}


def _bundle(values: str = "router:\n  saved: true\n") -> dict:
    return {
        "schemaVersion": "guide-deployment-bundle.v1",
        "guide": "optimized-baseline",
        "sourceCommit": "a" * 40,
        "helm": {
            "chart": "saved-chart",
            "version": "saved-version",
            "releaseName": "saved-release",
            "values": [_asset("router-effective.yaml", values)],
        },
        "resources": [],
    }


def test_load_only_profile_keeps_load_producer_and_scorer(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    types, scheduled = _plugin_types(adapter._router_values_for_profile("load-only", overlay))
    assert types == {"inflight-load-producer", "token-load-scorer"}
    assert scheduled == ["token-load-scorer"]


def test_affinity_only_profile_keeps_affinity_gate_without_final_scorer(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    types, scheduled = _plugin_types(adapter._router_values_for_profile("affinity-only", overlay))
    assert types == {"approx-prefix-cache-producer", "inflight-load-producer", "prefix-cache-affinity-filter"}
    assert scheduled == ["prefix-cache-affinity-filter"]


def test_neutral_profile_preserves_saved_user_values_while_replacing_policy(tmp_path):
    adapter, _overlay = _adapter(tmp_path)
    values = yaml.safe_load(adapter._policy.router_values_path.read_text(encoding="utf-8"))
    values["userSetting"] = {"preserved": True}

    neutral = yaml.safe_load(
        adapter._profiled_router_values_content(
            yaml.safe_dump(values, sort_keys=False),
            "router-neutral",
        )
    )

    assert neutral["userSetting"] == {"preserved": True}
    epp = neutral["router"]["epp"]
    plugins = yaml.safe_load(epp["pluginsCustomConfig"][epp["pluginsConfigFile"]])
    assert plugins["plugins"] == [{"type": "random-picker"}]


@pytest.mark.asyncio
async def test_published_default_profile_installs_bundle_after_guide_values_disappear(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    commands = []

    async def bundle_runner(command):
        commands.append(command)
        return (0, "kind: Deployment\n" if command[1] == "template" else "ok", "")

    adapter._bundle_command_runner = bundle_runner
    adapter._policy.router_base_values_path.unlink()
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        manifest_ref=str(overlay),
        source_ref="a" * 40,
        deployment_contract={"deploymentBundle": _bundle()},
    )
    context = {"namespace": "test-run"}

    await adapter.install_published_router(artifact, context)

    assert commands[0][1:5] == ["template", "saved-release", "saved-chart", "--namespace"]
    # Gateway Mode: the saved effective values are merged with the shared-Gateway
    # values so the deployment's own proxy is disabled for the shared Gateway.
    effective = yaml.safe_load(context["router_effective_values"])
    assert effective["router"]["saved"] is True
    assert effective["router"]["proxy"]["enabled"] is True
    assert effective["router"]["epp"]["flags"]["secure-serving"] is False


@pytest.mark.asyncio
async def test_published_ablation_profile_derives_from_saved_values_for_manifest_file(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    bundle_commands = []

    async def bundle_runner(command):
        bundle_commands.append(command)
        return 0, "kind: Deployment\n", ""

    adapter._bundle_command_runner = bundle_runner
    saved_values = adapter._policy.router_values_path.read_text(encoding="utf-8")
    manifest = overlay / "published-manifest.yaml"
    manifest.write_text("kind: Deployment\n", encoding="utf-8")
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        manifest_ref=str(manifest),
        source_ref="a" * 40,
        deployment_contract={"deploymentBundle": _bundle(saved_values), "routerProfile": "load-only"},
    )

    await adapter.install_published_router(artifact, {"namespace": "test-run"})

    values_argument = bundle_commands[0][bundle_commands[0].index("--values") + 1]
    types, scheduled = _plugin_types(Path(values_argument))
    assert types == {"inflight-load-producer", "token-load-scorer"}
    assert scheduled == ["token-load-scorer"]
    assert "saved-chart" in bundle_commands[0]


@pytest.mark.asyncio
async def test_published_readiness_and_stop_use_saved_deployment_names(tmp_path):
    adapter, _ = _adapter(tmp_path)
    commands = []

    async def runner(command):
        commands.append(command)
        if "deployment/model" in command:
            return 1, "", 'Error from server (NotFound): deployments.apps "model" not found'
        return 0, "ok", ""

    adapter._command_runner = runner
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        deployment_contract={
            "readinessDeployments": ["saved-decode", "saved-helper"],
            "endpoint": {"protocol": "http", "serviceName": "saved-modelserver", "port": 80},
        },
    )
    execution = {"namespace": "test-run", "_artifact": artifact}
    result = await adapter.readiness(execution)
    assert result.accepted, result.reasons
    assert [command[3] for command in commands] == ["deployment/saved-decode", "deployment/saved-helper"]
    assert "epp.test-run.svc" in execution["endpoint_url"]
    assert "saved-modelserver.test-run.svc" in execution["baseline_endpoint_url"]
    commands.clear()
    result = await adapter.stop(execution, artifact)
    assert result["stopped"]
    assert [command[2] for command in commands] == ["deployment/saved-decode", "deployment/saved-helper"]


@pytest.mark.asyncio
async def test_published_readiness_retries_transient_missing_deployment(monkeypatch, tmp_path):
    """The delegate lifecycle needs the same propagation-race protection."""
    adapter, _ = _adapter(tmp_path)
    responses = iter(
        [
            (1, "", 'Error from server (NotFound): deployments.apps "saved-decode" not found'),
            (0, "deployment successfully rolled out", ""),
        ]
    )

    async def runner(_command):
        return next(responses)

    adapter._command_runner = runner
    sleep = AsyncMock()
    monkeypatch.setattr("llm_d_lens.deploy.providers.optimized_baseline.asyncio.sleep", sleep)
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        deployment_contract={
            "readinessDeployments": ["saved-decode"],
            "endpoint": {"protocol": "http", "serviceName": "saved-modelserver", "port": 80},
        },
    )

    result = await adapter.readiness({"namespace": "test-run", "_artifact": artifact})

    assert result.accepted, result.reasons
    sleep.assert_awaited_once_with(1)


_MODEL_PATCH = """\
apiVersion: apps/v1
kind: Deployment
metadata:
  name: model
spec:
  replicas: 1
  template:
    spec:
      resourceClaims:
        - name: model-claim
          resourceClaimTemplateName: model-claim
      containers:
        - name: modelserver
          args:
            - "Qwen/Qwen3-0.6B"
          env: []
          volumeMounts:
            - name: unrelated
              mountPath: /tmp
      volumes:
        - name: unrelated
          emptyDir: {}
"""

_MODEL_CLAIM = """\
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: model-claim
spec:
  spec:
    devices:
      requests:
        - exactly:
            deviceClassName: gpu.intel.com
            count: 1
"""


def _write_model_overlay(overlay: Path) -> None:
    (overlay / "patch-vllm.yaml").write_text(_MODEL_PATCH, encoding="utf-8")
    (overlay / "resource-claim-template.yaml").write_text(_MODEL_CLAIM, encoding="utf-8")
    (overlay / "kustomization.yaml").write_text(
        "resources:\n  - patch-vllm.yaml\n  - resource-claim-template.yaml\n", encoding="utf-8"
    )


def _deployment_parameters() -> dict[str, int | None]:
    return {
        "replicas": 1,
        "tensor_parallel_size": 1,
        "accelerator_count": 1,
        "max_num_seqs": None,
        "max_model_len": None,
    }


def _runtime(**overrides) -> dict:
    runtime = {
        "image": "example/vllm:1",
        "image_mode": "prebuilt",
        "resolved_mount": None,
        "environment": {},
        "mount_host_path": "",
        "model_source": "huggingface",
        "mounted_model_path": "",
        "configuration_source_document": None,
    }
    runtime.update(overrides)
    return runtime


def _rendered_container(adapter, overlay: Path, runtime: dict) -> tuple[dict, dict[str, str | None]]:
    _write_model_overlay(overlay)
    path = adapter._render_overlay(_deployment_parameters(), "Qwen/Qwen3-0.6B", runtime)
    patch = next(
        doc
        for doc in yaml.safe_load_all((path / "manifest.yaml").read_text(encoding="utf-8"))
        if doc.get("kind") == "Deployment"
    )
    container = patch["spec"]["template"]["spec"]["containers"][0]
    entries = container.get("env") or []
    return container, {item["name"]: item.get("value") for item in entries}


def test_repeated_rendering_does_not_delete_or_reuse_another_deployment_directory(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    _write_model_overlay(overlay)
    first = adapter._render_overlay(_deployment_parameters(), "Qwen/Qwen3-8B", _runtime())
    original = (first / "manifest.yaml").read_text()
    (first / "deployment-marker").write_text("first deployment")

    second = adapter._render_overlay(_deployment_parameters(), "Qwen/Qwen3-8B", _runtime())

    assert second != first
    assert first.parent == second.parent == adapter._policy.rendered_overlay_root
    assert first.name.startswith("llm-d-bench-")
    assert second.name.startswith("llm-d-bench-")
    assert (first / "manifest.yaml").read_text() == original
    assert (first / "deployment-marker").read_text() == "first deployment"
    assert not (second / "deployment-marker").exists()


@pytest.mark.asyncio
async def test_isolated_directory_preserves_deployment_validation_and_cleanup(monkeypatch, tmp_path):
    adapter, overlay = _adapter(tmp_path)
    _write_model_overlay(overlay)
    monkeypatch.setattr("llm_d_lens.deploy.providers.optimized_baseline.resolve_mount", AsyncMock(return_value=None))
    wrapper = ConfigurationManifestAdapter(adapter, _runner, "test", 5, tmp_path / "output")
    overrides = {
        "model": {"name": "Qwen/Qwen3-8B"},
        "decode": {"replicaCount": 1, "tensorParallelSize": 1},
        "runtime": {"image": "example/vllm:1", "imageMode": "use-upstream-image"},
        "_runtime_class_policy": {"mode": "node-default"},
    }
    first = await wrapper.render(adapter.discover(), overrides)
    second = await wrapper.render(adapter.discover(), overrides)
    second_manifest = (Path(second.manifest_ref) / "manifest.yaml").read_text()

    adapter._validate_artifact(first)
    adapter._validate_artifact(second)
    assert first.manifest_ref != second.manifest_ref
    assert adapter.remove_rendered_overlay(first)
    assert not Path(first.manifest_ref).exists()
    assert (Path(second.manifest_ref) / "manifest.yaml").read_text() == second_manifest
    adapter._validate_artifact(second)


@pytest.mark.parametrize("existing", [None, "custom-runtime"])
def test_render_overlay_applies_hardware_runtime_class(tmp_path, existing):
    adapter, overlay = _adapter(tmp_path)
    adapter._policy = replace(adapter._policy, accelerator="nvidia")
    _write_model_overlay(overlay)
    source = overlay / "patch-vllm.yaml"
    document = yaml.safe_load(source.read_text())
    pod = document["spec"]["template"]["spec"]
    pod.pop("resourceClaims")
    if existing:
        pod["runtimeClassName"] = existing
    source.write_text(yaml.safe_dump(document))

    rendered = adapter._render_overlay(_deployment_parameters(), "Qwen/Qwen3-8B", _runtime())

    deployment = next(
        item
        for item in yaml.safe_load_all((rendered / "manifest.yaml").read_text())
        if item.get("kind") == "Deployment"
    )
    result = deployment["spec"]["template"]["spec"]
    assert result.get("runtimeClassName") == existing
    assert result["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"


@pytest.mark.parametrize("shell", [False, True])
def test_structured_serving_parameters_and_custom_overrides_reach_rendered_overlay(tmp_path, shell):
    adapter, overlay = _adapter(tmp_path)
    _write_model_overlay(overlay)
    if shell:
        source = yaml.safe_load((overlay / "patch-vllm.yaml").read_text())
        container = source["spec"]["template"]["spec"]["containers"][0]
        container["command"] = ["/bin/bash", "-c"]
        container["args"] = ["exec vllm serve Qwen/Old --max-model-len 32000 --gpu-memory-utilization=0.8"]
        (overlay / "patch-vllm.yaml").write_text(yaml.safe_dump(source))
    deployment, model, runtime = adapter._deployment_parameters(
        {
            "model": {"name": "Qwen/Qwen3-8B"},
            "runtime": {"image": "example/vllm:1", "imageMode": "use-upstream-image"},
            "decode": {
                "replicaCount": 1,
                "tensorParallelSize": 1,
                "maxModelLen": 4096,
                "maxNumSeqs": 128,
                "gpuMemoryUtilization": 0.85,
                "blockSize": 32,
                "maxNumBatchedTokens": 8192,
            },
            "customParameters": [
                {"target": "decode", "kind": "argument", "name": "max-model-len", "value": "2048"},
                {"target": "prefill", "kind": "argument", "name": "max-model-len", "value": "1024"},
                {"target": "both", "kind": "environment", "name": "TEST_VALUE", "value": "present"},
            ],
        }
    )
    path = adapter._render_overlay(deployment, model, runtime)
    workload = next(
        item for item in yaml.safe_load_all((path / "manifest.yaml").read_text()) if item.get("kind") == "Deployment"
    )
    container = workload["spec"]["template"]["spec"]["containers"][0]
    arguments = shlex.split(container["args"][0].replace("\\\n", " ")) if shell else container["args"]
    for argument in (
        "--max-model-len=2048",
        "--max-num-seqs=128",
        "--gpu-memory-utilization=0.85",
        "--block-size=32",
        "--max-num-batched-tokens=8192",
    ):
        assert argument in arguments
    assert "--max-model-len=4096" not in arguments
    assert "--max-model-len" not in arguments
    assert {"name": "TEST_VALUE", "value": "present"} in container["env"]


@pytest.mark.asyncio
async def test_render_applies_placement_inside_kustomize_overlay(monkeypatch, tmp_path: Path):
    adapter, overlay = _adapter(tmp_path)
    _write_model_overlay(overlay)
    monkeypatch.setattr(
        adapter, "_deployment_parameters", Mock(return_value=(_deployment_parameters(), "Qwen/Qwen3-0.6B", _runtime()))
    )
    artifact = await adapter.render(adapter.discover(), {"_placement": {"replicas": "spread"}})

    assert Path(artifact.manifest_ref).is_dir()
    assert artifact.deployment_contract["placementApplied"] is True
    document = next(
        item
        for item in yaml.safe_load_all((Path(artifact.manifest_ref) / "manifest.yaml").read_text())
        if item.get("kind") == "Deployment"
    )
    assert document["spec"]["template"]["spec"]["affinity"]["podAntiAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]


def test_auto_cache_serving_pod_cannot_download_missing_snapshot(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    _, environment = _rendered_container(
        adapter,
        overlay,
        _runtime(
            model_source="auto-cache",
            resolved_mount={
                "volume_source": {"persistentVolumeClaim": {"claimName": "cache"}},
                "mount_path": "/model-cache",
                "read_only": False,
                "model_source": "auto-cache",
            },
        ),
    )
    assert environment["HF_HOME"] == "/model-cache"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"


def test_huggingface_source_serving_pod_stays_offline(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    _, environment = _rendered_container(adapter, overlay, _runtime())
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"


def test_read_only_volume_resolves_shared_path_and_drops_stale_hf_home(tmp_path):
    adapter, overlay = _adapter(tmp_path)
    container, environment = _rendered_container(
        adapter,
        overlay,
        _runtime(
            model_source="auto-cache",
            resolved_mount={
                "volume_source": {"persistentVolumeClaim": {"claimName": "cache"}},
                "mount_path": "/model-cache",
                "read_only": True,
                "model_source": "shared-path",
            },
        ),
    )
    # A read-only volume resolves to shared-path, so vLLM is handed the local
    # directory rather than a repo id: HF_HOME must not linger from the requested
    # auto-cache source, but the mounted cache still runs offline.
    assert container["args"][0] == "/model-cache"
    assert "HF_HOME" not in environment
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"


def test_input_validation_allows_waiting_for_accelerators(tmp_path):
    adapter, _ = _adapter(tmp_path)
    result = adapter.validate_inputs(
        adapter._definition,
        {"accelerators": 1},
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "decode": {"replicaCount": 4, "tensorParallelSize": 1},
            "runtime": {"image": "example/vllm:xpu", "imageMode": "use-upstream-image"},
        },
    )
    assert result.accepted, result.reasons


def test_gateway_mode_proxy_disable_skipped_for_evaluation_owned_deployments(tmp_path):
    from llm_d_lens.deploy.data_plane import PLAINTEXT_EPP_VALUES_PATH

    adapter, _ = _adapter(tmp_path)
    plaintext = [
        "--values",
        str(PLAINTEXT_EPP_VALUES_PATH),
        "--set",
        "router.epp.flags.secure-serving=false",
        "--set",
        "router.proxy.enabled=true",
    ]

    assert adapter._gateway_mode_args({}) == plaintext
    # Evaluation-owned deployments keep their own proxy, but the EPP is still
    # forced plaintext so the proxy's ext_proc stays consistent.
    assert adapter._gateway_mode_args({"provenance": {"evaluate_workflow": True}}) == plaintext
    assert adapter._gateway_mode_args({"provenance": {"evaluation_id": "eval-1"}}) == plaintext
    assert adapter._gateway_mode_args({"provenance": {"evaluation_case_id": "case-1"}}) == plaintext


@pytest.mark.parametrize(
    ("valid_image", "expected_parts"),
    [
        ("registry.internal:5000/org/vllm:v0.8.5", ("registry.internal:5000/org/vllm", "v0.8.5")),
        (
            f"registry.internal:5000/org/vllm@sha256:{'a' * 64}",
            ("registry.internal:5000/org/vllm", f"sha256:{'a' * 64}"),
        ),
        (
            f"docker.io/vllm/vllm-openai:v0.8.5@sha256:{'b' * 64}",
            ("docker.io/vllm/vllm-openai", f"v0.8.5@sha256:{'b' * 64}"),
        ),
    ],
)
def test_deploy_providers_accept_registry_ports_and_digests(tmp_path, valid_image, expected_parts):
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter
    from llm_d_lens.deploy.providers.helm_kustomize import HelmKustomizeGuideAdapter, HelmKustomizeGuideDescriptor
    from llm_d_lens.deploy.providers.optimized_baseline import _image_parts
    from llm_d_lens.deploy.providers.pd_disaggregation import PdDisaggregationAdapter
    from llm_d_lens.deploy.providers.precise_prefix_cache_routing import PrecisePrefixCacheRoutingAdapter

    adapter, _ = _adapter(tmp_path)
    _, _, ob_runtime = adapter._deployment_parameters(
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "decode": {"replicaCount": 1, "tensorParallelSize": 1},
            "runtime": {"image": valid_image, "imageMode": "use-upstream-image"},
        }
    )
    assert ob_runtime["image"] == valid_image
    assert _image_parts(valid_image) == expected_parts

    bv_params = BaselineVllmAdapter._parameters(
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "decode": {"replicaCount": 1, "tensorParallelSize": 1},
            "runtime": {"image": valid_image, "imageMode": "pull-existing"},
        }
    )
    assert bv_params["image"] == valid_image

    hk = HelmKustomizeGuideAdapter.__new__(HelmKustomizeGuideAdapter)
    hk._accelerator = "nvidia"
    hk._descriptor = HelmKustomizeGuideDescriptor(
        guide_id="tiered-prefix-cache",
        guide_root=tmp_path,
        variants={"base": tmp_path},
        default_variant="base",
        router_chart="chart",
        router_version="1",
        router_values=(),
        release_name="rel",
        readiness_deployments=(),
        endpoint_service="svc",
        endpoint_port=8000,
    )
    hk_params = hk._parameters(
        {
            "guideVariant": "base",
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "decode": {"replicaCount": 1, "tensorParallelSize": 1},
            "runtime": {"image": valid_image},
        }
    )
    assert hk_params["image"] == valid_image

    pd = PdDisaggregationAdapter.__new__(PdDisaggregationAdapter)
    pd._accelerator = "nvidia"
    pd._sources = {"base": tmp_path}
    pd_params = pd._parameters(
        {
            "guideVariant": "base",
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "prefill": {"replicaCount": 1, "tensorParallelSize": 1},
            "decode": {"replicaCount": 1, "tensorParallelSize": 1},
            "runtime": {"image": valid_image},
        }
    )
    assert pd_params["image"] == valid_image

    pp = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    pp_params = pp._parameters(
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "decode": {"replicaCount": 1, "tensorParallelSize": 1},
            "runtime": {"image": valid_image},
        }
    )
    assert pp_params["image"] == valid_image


@pytest.mark.parametrize(
    "invalid_image",
    [
        "registry.internal:5000/org/vllm",
        "untagged",
        "docker.io/vllm/vllm-openai:latest;id",
        "",
    ],
)
def test_deploy_providers_reject_invalid_or_untagged_images(tmp_path, invalid_image):
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter
    from llm_d_lens.deploy.providers.helm_kustomize import HelmKustomizeGuideAdapter, HelmKustomizeGuideDescriptor
    from llm_d_lens.deploy.providers.pd_disaggregation import PdDisaggregationAdapter
    from llm_d_lens.deploy.providers.precise_prefix_cache_routing import PrecisePrefixCacheRoutingAdapter

    adapter, _ = _adapter(tmp_path)
    with pytest.raises(ValueError):
        adapter._deployment_parameters(
            {
                "model": {"name": "Qwen/Qwen3-0.6B"},
                "decode": {"replicaCount": 1, "tensorParallelSize": 1},
                "runtime": {"image": invalid_image, "imageMode": "use-upstream-image"},
            }
        )
    with pytest.raises(ValueError):
        BaselineVllmAdapter._parameters(
            {
                "model": {"name": "Qwen/Qwen3-0.6B"},
                "decode": {"replicaCount": 1, "tensorParallelSize": 1},
                "runtime": {"image": invalid_image},
            }
        )

    hk = HelmKustomizeGuideAdapter.__new__(HelmKustomizeGuideAdapter)
    hk._accelerator = "nvidia"
    hk._descriptor = HelmKustomizeGuideDescriptor(
        guide_id="tiered-prefix-cache",
        guide_root=tmp_path,
        variants={"base": tmp_path},
        default_variant="base",
        router_chart="chart",
        router_version="1",
        router_values=(),
        release_name="rel",
        readiness_deployments=(),
        endpoint_service="svc",
        endpoint_port=8000,
    )
    with pytest.raises(ValueError):
        hk._parameters(
            {
                "guideVariant": "base",
                "model": {"name": "Qwen/Qwen3-0.6B"},
                "decode": {"replicaCount": 1, "tensorParallelSize": 1},
                "runtime": {"image": invalid_image},
            }
        )

    pd = PdDisaggregationAdapter.__new__(PdDisaggregationAdapter)
    pd._accelerator = "nvidia"
    pd._sources = {"base": tmp_path}
    with pytest.raises(ValueError):
        pd._parameters(
            {
                "guideVariant": "base",
                "model": {"name": "Qwen/Qwen3-0.6B"},
                "prefill": {"replicaCount": 1, "tensorParallelSize": 1},
                "decode": {"replicaCount": 1, "tensorParallelSize": 1},
                "runtime": {"image": invalid_image},
            }
        )

    pp = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    with pytest.raises(ValueError, match="tagged runtime.image"):
        pp._parameters(
            {
                "model": {"name": "Qwen/Qwen3-0.6B"},
                "decode": {"replicaCount": 1, "tensorParallelSize": 1},
                "runtime": {"image": invalid_image},
            }
        )


@pytest.mark.asyncio
async def test_optimized_baseline_and_prepared_router_wire_post_renderer_when_non_admin(tmp_path, monkeypatch):
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setattr(deployment_bundle, "prism_temp_root", lambda *args: tmp_path / "post-renderers")
    adapter, overlay = _adapter(tmp_path)
    commands: list[list[str]] = []

    async def recording_runner(command):
        commands.append(command)
        return 0, "kind: Deployment\n", ""

    adapter._command_runner = recording_runner
    adapter._bundle_command_runner = recording_runner

    monkeypatch.setattr(deployment_bundle, "resolve_helm_rbac_mode", AsyncMock(return_value=True))
    artifact = GuideDeploymentArtifact(
        "optimized-baseline",
        "hash",
        manifest_ref=str(overlay),
        source_ref="a" * 40,
        deployment_contract={"deploymentBundle": _bundle()},
    )
    await adapter.install_published_router(
        artifact,
        {"namespace": "test-run", "provenance": {"cluster_server_id": "cluster-1"}},
    )
    upgrade_cmd = next(cmd for cmd in commands if cmd[1] == "upgrade")
    assert "--post-renderer" in upgrade_cmd
    deployment_bundle.resolve_helm_rbac_mode.assert_awaited_with(
        "test-run",
        cluster_id="cluster-1",
        environment=None,
        kubectl_path=None,
    )

    commands.clear()
    await adapter.install_published_router(
        GuideDeploymentArtifact("optimized-baseline", "hash", manifest_ref=str(overlay), source_ref="a" * 40),
        {"namespace": "test-run"},
    )
    assert "--post-renderer" in commands[0]

    commands.clear()
    from llm_d_lens.core.hashing import stable_hash
    from llm_d_lens.deploy.providers.optimized_baseline import _tree_checksum

    manifest_checksum = stable_hash(
        {
            "overlay": _tree_checksum(adapter._policy.overlay_path),
            "router_values": adapter._policy.router_values_path.read_text(encoding="utf-8"),
        }
    )
    await adapter.deploy(
        GuideDeploymentArtifact(
            "optimized-baseline",
            "hash",
            manifest_ref=str(overlay),
            source_ref="source",
            guide_content_hash="hash",
            manifest_checksum=manifest_checksum,
        ),
        {"namespace": "test-run"},
    )
    helm_cmd = next(cmd for cmd in commands if cmd[0] == "helm")
    apply_cmd = next(cmd for cmd in commands if cmd[:2] == ["kubectl", "apply"])
    assert "--post-renderer" in helm_cmd
    assert "--post-renderer" not in apply_cmd

    # __new__-constructed adapter and ConfigurationManifestAdapter.validate_prepared_router(..., cluster_id=...)
    validate_frozen = AsyncMock()
    monkeypatch.setattr(deployment_bundle, "validate_frozen_bundle", validate_frozen)
    bare_delegate = OptimizedBaselineGuideAdapter.__new__(OptimizedBaselineGuideAdapter)
    bare_delegate._bundle_command_runner = recording_runner
    manifest_adapter = ConfigurationManifestAdapter.__new__(ConfigurationManifestAdapter)
    manifest_adapter._delegate = bare_delegate
    await manifest_adapter.validate_prepared_router(artifact, "test-run", cluster_id="cluster-2")
    validate_frozen.assert_awaited_once()
    assert validate_frozen.call_args.kwargs["strip_metrics_auth_rbac"] is True
    deployment_bundle.resolve_helm_rbac_mode.assert_awaited_with(
        "test-run",
        cluster_id="cluster-2",
        environment=None,
        kubectl_path=None,
    )

    # Helm v4 passes plugin name and sets active HELM_PLUGINS context for runner
    commands.clear()
    seen_plugins_dirs: list[Path | None] = []

    async def recording_v4_runner(command):
        commands.append(command)
        seen_plugins_dirs.append(deployment_bundle.active_helm_post_renderer_plugins_dir())
        return 0, "kind: Deployment\n", ""

    recording_v4_runner._helm_path = Path("/opt/helm4")
    adapter._command_runner = recording_v4_runner
    seen_bins: list[object] = []

    def fake_v4(helm_bin="helm"):
        seen_bins.append(helm_bin)
        return 4

    monkeypatch.setattr(deployment_bundle, "_helm_major_version", fake_v4)
    await adapter.install_published_router(
        GuideDeploymentArtifact("optimized-baseline", "hash", manifest_ref=str(overlay), source_ref="a" * 40),
        {"namespace": "test-run"},
    )
    assert seen_bins == [Path("/opt/helm4")]
    assert commands[0][-2:] == ["--post-renderer", "strip-metrics-auth-rbac"]
    assert seen_plugins_dirs == [seen_plugins_dirs[0]] and seen_plugins_dirs[0] is not None
    assert deployment_bundle.active_helm_post_renderer_plugins_dir() is None


@pytest.mark.asyncio
async def test_cleanup_uninstalls_router_release_before_deleting_namespace(tmp_path):
    commands: list[list[str]] = []

    async def runner(command):
        commands.append(list(command))
        return 0, "", ""

    adapter, _overlay = _adapter(tmp_path)
    adapter._command_runner = runner

    result = await adapter.cleanup(
        {"namespace": "test-lens-deploy", "router_release_name": "optimized-baseline"},
        None,
        force=True,
    )

    assert result["cleaned_up"] is True
    assert commands[0] == ["helm", "uninstall", "optimized-baseline", "--namespace", "test-lens-deploy"]
    assert commands[1][:3] == ["kubectl", "delete", "namespace"]


@pytest.mark.asyncio
async def test_cleanup_tolerates_missing_router_release(tmp_path):
    commands: list[list[str]] = []

    async def runner(command):
        commands.append(list(command))
        if command[:2] == ["helm", "uninstall"]:
            return 1, "", "Error: uninstall: Release not loaded: optimized-baseline: release: not found"
        return 0, "", ""

    adapter, _overlay = _adapter(tmp_path)
    adapter._command_runner = runner

    result = await adapter.cleanup(
        {"namespace": "test-lens-deploy", "router_release_name": "optimized-baseline"},
        None,
        force=True,
    )

    assert result["cleaned_up"] is True
    assert len(commands) == 2
