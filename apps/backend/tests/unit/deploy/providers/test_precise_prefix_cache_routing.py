"""Tests for the structured precise-prefix-cache-routing deployment adapter."""

import asyncio
import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from llm_d_lens.deploy.providers.guide_adapter import (
    GuideDefinition,
    GuideDeploymentArtifact,
    set_rendering_model,
)
from llm_d_lens.deploy.providers.hardware_profile import precise_render_relatives, precise_render_source
from llm_d_lens.deploy.providers.model_cache_environment import (
    patch_precise_tokenizer,
    tokenizer_binding_from_pod,
)
from llm_d_lens.deploy.providers.precise_prefix_cache_routing import (
    _EPP_ENDPOINT_SETTLE_SECONDS,
    UPSTREAM_SAMPLE_PEAK_PREFILL_THROUGHPUT,
    PrecisePrefixCacheRoutingAdapter,
)


def _valid_overrides(**extra):
    overrides = {
        "model": {"name": "Qwen/Qwen3-30B-A3B"},
        "runtime": {"image": "ghcr.io/llm-d/llm-d-xpu:v0.9.0"},
        "decode": {"replicaCount": 8, "tensorParallelSize": 4},
    }
    overrides.update(extra)
    return overrides


@pytest.mark.asyncio
async def test_render_resolves_selected_storage_volume(monkeypatch, tmp_path: Path):
    import llm_d_lens.deploy.providers.precise_prefix_cache_routing as precise

    mount = {"volume_source": {"persistentVolumeClaim": {"claimName": "cache-pvc"}}, "read_only": False}
    resolve = AsyncMock(return_value=mount)
    monkeypatch.setattr(precise, "resolve_mount", resolve)
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._definition = GuideDefinition("precise-prefix-cache-routing", "source", "content", "supported-extension")
    adapter._root = tmp_path
    adapter._modelserver_source = tmp_path
    adapter._modelserver_source_error = None
    adapter._kustomize_build = AsyncMock(return_value=[{"kind": "ConfigMap"}])
    adapter._patch_modelserver = Mock()
    adapter._patched_router_values = Mock(return_value="router: {}\n")
    overrides = _valid_overrides(
        runtime={"image": "img:tag", "storageVolumeId": "volume-id"},
        _cluster_id="cluster-id",
        _deployment_namespace="llmd-run",
    )

    await adapter.render(adapter._definition, overrides)

    resolve.assert_awaited_once_with(overrides["runtime"], cluster_id="cluster-id", namespace="llmd-run")
    assert adapter._patch_modelserver.call_args.args[1]["resolved_mount"] == mount


def test_parameters_requires_model_image_and_decode_topology():
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)

    with pytest.raises(ValueError, match="model.name"):
        adapter._parameters(_valid_overrides(model={}))
    with pytest.raises(ValueError, match="tagged runtime.image"):
        adapter._parameters(_valid_overrides(runtime={"image": "untagged"}))
    with pytest.raises(ValueError, match="replicaCount and tensorParallelSize"):
        adapter._parameters(_valid_overrides(decode={"replicaCount": 0, "tensorParallelSize": 4}))


def test_parameters_validates_optional_router_overrides():
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)

    with pytest.raises(ValueError, match="peakPrefillThroughput must be a positive number"):
        adapter._parameters(_valid_overrides(router={"peakPrefillThroughput": -1}))
    with pytest.raises(ValueError, match="valuesOverride must be a YAML string"):
        adapter._parameters(_valid_overrides(router={"valuesOverride": 123}))
    with pytest.raises(ValueError, match="mountPath must be an absolute host path"):
        adapter._parameters(_valid_overrides(runtime={"image": "img:tag", "mountPath": "relative/path"}))


def test_parameters_defaults_router_fields_to_none():
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)

    parameters = adapter._parameters(_valid_overrides())

    assert parameters["peak_prefill_throughput"] is None
    assert parameters["router_values_override"] is None
    assert parameters["serving_arguments"] == {}


def test_decode_deployment_follows_contract_and_manifest(tmp_path: Path):
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    contract_artifact = GuideDeploymentArtifact(
        "precise-prefix-cache-routing",
        "hash",
        deployment_contract={"readinessDeployments": ["precise-prefix-cache-routing-gpu-vllm-decode"]},
    )
    assert adapter._decode_deployment(contract_artifact) == "precise-prefix-cache-routing-gpu-vllm-decode"

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "kind: Deployment\nmetadata:\n  name: precise-prefix-cache-routing-gpu-vllm-decode\n", encoding="utf-8"
    )
    manifest_artifact = GuideDeploymentArtifact(
        "precise-prefix-cache-routing", "hash", manifest_ref=str(manifest), deployment_contract={}
    )
    assert adapter._decode_deployment(manifest_artifact) == "precise-prefix-cache-routing-gpu-vllm-decode"


def test_parse_peak_prefill_throughput_reads_either_format():
    from llm_d_lens.deploy.providers.precise_prefix_cache_routing import _parse_peak_prefill_throughput

    assert _parse_peak_prefill_throughput("  Measured peakPrefillThroughput = 12345 tokens/sec\n") == 12345
    assert _parse_peak_prefill_throughput("PEAK_PREFILL_THROUGHPUT=99\n") == 99
    assert _parse_peak_prefill_throughput("nothing here") is None
    assert _parse_peak_prefill_throughput("PEAK_PREFILL_THROUGHPUT=0") is None


def test_modelserver_overlay_follows_the_active_accelerator(tmp_path: Path):
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    for key, variant in (("gpu", "base"), ("xpu", ".")):
        overlay = tmp_path / f"guides/precise-prefix-cache-routing/modelserver/{key}/vllm" / variant
        overlay.mkdir(parents=True)
        (overlay / "kustomization.yaml").write_text("resources: []")
        adapter._accelerator = key
        assert adapter._modelserver_overlay(tmp_path) == overlay


@pytest.mark.parametrize(
    ("accelerator", "variant", "legacy"), [("nvidia", "gpu", "standalone"), ("intel-xpu", "xpu", "xpu-sglang")]
)
def test_precise_render_source_prefers_v11_tokenizer_pool(tmp_path: Path, accelerator, variant, legacy):
    modelserver = tmp_path / f"guides/precise-prefix-cache-routing/modelserver/{variant}/vllm"
    for name in ("base", "tokenizer"):
        overlay = modelserver / name
        overlay.mkdir(parents=True)
        (overlay / "kustomization.yaml").write_text("resources: []")
    v10 = tmp_path / f"guides/precise-prefix-cache-routing/render/{legacy}"
    v10.mkdir(parents=True)
    (v10 / "kustomization.yaml").write_text("resources: []")

    assert precise_render_source(tmp_path, accelerator) == modelserver / "tokenizer"


@pytest.mark.parametrize(("accelerator", "variant"), [("nvidia", "standalone"), ("intel-xpu", "xpu-sglang")])
def test_precise_render_source_falls_back_to_v10_render_overlay(tmp_path: Path, accelerator, variant):
    overlay = tmp_path / f"guides/precise-prefix-cache-routing/render/{variant}"
    overlay.mkdir(parents=True)
    (overlay / "kustomization.yaml").write_text("resources: []")

    assert precise_render_source(tmp_path, accelerator) == overlay


@pytest.mark.parametrize(
    ("accelerator", "variant", "legacy"), [("nvidia", "gpu", "standalone"), ("intel-xpu", "xpu", "xpu-sglang")]
)
def test_precise_render_relatives_try_tokenizer_then_render(accelerator, variant, legacy):
    assert precise_render_relatives(accelerator) == (
        f"guides/precise-prefix-cache-routing/modelserver/{variant}/vllm/tokenizer",
        "guides/precise-prefix-cache-routing/render",
        f"guides/precise-prefix-cache-routing/render/{legacy}",
    )


def test_validate_inputs_reports_missing_tokenizer_and_render_source(tmp_path: Path):
    overlay = tmp_path / "guides/precise-prefix-cache-routing/modelserver/gpu/vllm/base"
    overlay.mkdir(parents=True)
    (overlay / "kustomization.yaml").write_text("resources: []")
    adapter = PrecisePrefixCacheRoutingAdapter(
        _ReadinessRunner(), tmp_path, "llmd-", 30, Path("helm"), None, accelerator="nvidia"
    )

    result = adapter.validate_inputs(adapter.discover(), {}, {})

    assert not result.accepted
    assert any(
        "tokenizer or render source is unavailable" in reason and "modelserver/gpu/vllm/tokenizer" in reason
        for reason in result.reasons
    )


def _render_tokenizer_documents() -> list[dict]:
    return [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "precise-prefix-cache-routing-tokenizer"},
            "spec": {
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "tokenizer",
                                "image": "docker.io/vllm/vllm-openai-cpu:v0.30.0",
                                "command": ["vllm", "launch", "render"],
                                "args": ["Qwen/Qwen3-32B", "--port=8000"],
                                "env": [
                                    {"name": "HF_HOME", "value": "/tmp/hf"},
                                    {
                                        "name": "HF_TOKEN",
                                        "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}},
                                    },
                                ],
                                "volumeMounts": [{"name": "hf-cache", "mountPath": "/tmp/hf"}],
                            }
                        ],
                        "volumes": [{"name": "hf-cache", "emptyDir": {}}],
                    }
                }
            },
        }
    ]


def _modelserver_pod(
    *, shared: bool = False, optional_token: bool = True, cache: bool = True, proxy: bool = False
) -> dict:
    model = "Qwen/Qwen3-30B-A3B"
    environment = []
    if cache:
        environment.extend(
            [
                {"name": "HF_HUB_OFFLINE", "value": "1"},
                {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
                {"name": "HF_HUB_DISABLE_XET", "value": "1"},
            ]
        )
        if not shared:
            environment.append({"name": "HF_HOME", "value": "/model-cache"})
    environment.append(
        {
            "name": "HF_TOKEN",
            "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN", "optional": optional_token}},
        }
    )
    if proxy:
        environment.extend(
            [
                {"name": "HTTP_PROXY", "value": "http://proxy:3128"},
                {"name": "HTTPS_PROXY", "value": "http://proxy:3128"},
                {"name": "NO_PROXY", "value": "localhost,.svc"},
            ]
        )
    pod = {
        "containers": [
            {
                "name": "modelserver",
                "args": ["/model-cache" if shared else model, "--port=8000"],
                "env": environment,
            }
        ]
    }
    if cache:
        pod["containers"][0]["volumeMounts"] = [
            {"name": "model-cache", "mountPath": "/model-cache", "readOnly": shared}
        ]
        pod["volumes"] = [{"name": "model-cache", "persistentVolumeClaim": {"claimName": "model-cache"}}]
    return pod


def test_tokenizer_binding_follows_auto_cache_modelserver():
    binding = tokenizer_binding_from_pod(_modelserver_pod(), model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["model_argument"] == "Qwen/Qwen3-30B-A3B"
    assert binding["served_model_name"] is None
    assert binding["environment"] == {
        "HF_HOME": {"name": "HF_HOME", "value": "/model-cache"},
        "HF_HUB_OFFLINE": {"name": "HF_HUB_OFFLINE", "value": "1"},
        "TRANSFORMERS_OFFLINE": {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
        "HF_HUB_DISABLE_XET": {"name": "HF_HUB_DISABLE_XET", "value": "1"},
    }
    assert binding["hf_token"] == "optional"  # noqa: S105
    assert binding["hf_token_literal"] is None
    documents = _render_tokenizer_documents()

    assert patch_precise_tokenizer(documents, binding) == 1

    pod = documents[0]["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert container["args"][0] == "Qwen/Qwen3-30B-A3B"
    assert not any(arg.startswith("--served-model-name") for arg in container["args"])
    assert {"name": "model-cache", "persistentVolumeClaim": {"claimName": "model-cache"}} in pod["volumes"]
    assert {"name": "hf-cache", "emptyDir": {}} not in pod["volumes"]
    assert {"name": "model-cache", "mountPath": "/model-cache", "readOnly": False} in container["volumeMounts"]
    assert not any(mount["mountPath"] == "/tmp/hf" for mount in container["volumeMounts"])
    environment = {item["name"]: item for item in container["env"]}
    assert environment["HF_HOME"]["value"] == "/model-cache"
    assert environment["HF_HUB_DISABLE_XET"]["value"] == "1"
    assert environment["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["optional"] is True
    assert container["image"] == "docker.io/vllm/vllm-openai-cpu:v0.30.0"


def test_tokenizer_binding_mirrors_modelserver_render_flags_and_drops_guide_defaults():
    pod = _modelserver_pod()
    pod["containers"][0]["args"].extend(
        [
            "--enable-auto-tool-choice",
            "--tool-call-parser=qwen3_coder",
            "--reasoning-parser",
            "deepseek_r1",
            "--max-model-len=40960",
            "--revision",
            "abc123",
            "--chat-template=/etc/chat.jinja",
            "--tensor-parallel-size=4",
            '--kv-events-config={"enable_kv_cache_events":true}',
            "--block-size=64",
        ]
    )
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    expected_render_arguments = [
        "--enable-auto-tool-choice",
        "--tool-call-parser=qwen3_coder",
        "--reasoning-parser",
        "deepseek_r1",
        "--max-model-len=40960",
        "--revision",
        "abc123",
        "--chat-template=/etc/chat.jinja",
    ]
    assert binding["render_arguments"] == expected_render_arguments
    documents = _render_tokenizer_documents()
    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    container["args"] = [
        "Qwen/Qwen3-32B",
        "--port=8000",
        "--renderer-num-workers=4",
        "--tool-call-parser",
        "hermes",
        "--enable-auto-tool-choice",
        "--served-model-name",
        "Qwen/Qwen3-30B-A3B",
    ]

    assert patch_precise_tokenizer(documents, binding) == 1

    args = container["args"]
    assert args == [
        "Qwen/Qwen3-30B-A3B",
        "--port=8000",
        "--renderer-num-workers=4",
        "--served-model-name",
        "Qwen/Qwen3-30B-A3B",
        *expected_render_arguments,
    ]
    assert "hermes" not in args
    assert not any(arg.startswith(("--tensor-parallel-size", "--kv-events-config", "--block-size")) for arg in args)


@pytest.mark.parametrize(
    ("server_args", "expected_render_arguments"),
    [
        (["--tool-call-parser=qwen3_coder"], ["--tool-call-parser=qwen3_coder"]),
        ([], []),
        (
            ["--tool-call-parser", "qwen3_coder", "--no-enable-auto-tool-choice"],
            ["--tool-call-parser", "qwen3_coder", "--no-enable-auto-tool-choice"],
        ),
        (
            ["--enable-auto-tool-choice=false", "--trust-remote-code", "false"],
            ["--enable-auto-tool-choice=false", "--trust-remote-code", "false"],
        ),
        (
            ["--enable-auto-tool-choice", "true", "--trust-remote-code"],
            ["--enable-auto-tool-choice", "true", "--trust-remote-code"],
        ),
    ],
)
def test_tokenizer_render_flags_replace_guide_defaults(server_args, expected_render_arguments):
    pod = _modelserver_pod()
    pod["containers"][0]["args"].extend(server_args)
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["render_arguments"] == expected_render_arguments
    documents = _render_tokenizer_documents()
    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    container["args"] = [
        "Qwen/Qwen3-32B",
        "--port=8000",
        "--tool-call-parser",
        "hermes",
        "--enable-auto-tool-choice",
    ]

    assert patch_precise_tokenizer(documents, binding) == 1

    assert container["args"] == [
        "Qwen/Qwen3-30B-A3B",
        "--port=8000",
        *expected_render_arguments,
    ]
    assert "hermes" not in container["args"]


def test_tokenizer_binding_follows_shared_path_modelserver():
    binding = tokenizer_binding_from_pod(_modelserver_pod(shared=True), model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["model_argument"] == "/model-cache"
    assert binding["served_model_name"] == "Qwen/Qwen3-30B-A3B"
    assert "HF_HOME" not in binding["environment"]
    assert binding["hf_token"] == "optional"  # noqa: S105
    documents = _render_tokenizer_documents()

    assert patch_precise_tokenizer(documents, binding) == 1

    pod = documents[0]["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert container["args"][0] == "/model-cache"
    assert "--served-model-name=Qwen/Qwen3-30B-A3B" in container["args"]
    assert {"name": "model-cache", "mountPath": "/model-cache", "readOnly": True} in container["volumeMounts"]
    assert {"name": "hf-cache", "emptyDir": {}} in pod["volumes"]
    assert any(mount["mountPath"] == "/tmp/hf" for mount in container["volumeMounts"])
    environment = {item["name"]: item for item in container["env"]}
    assert environment["HF_HUB_OFFLINE"]["value"] == "1"


def test_tokenizer_binding_mirrors_huggingface_proxy_and_optional_token():
    binding = tokenizer_binding_from_pod(_modelserver_pod(cache=False, proxy=True), model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["volume"] is None
    assert binding["mount"] is None
    assert binding["model_argument"] == "Qwen/Qwen3-30B-A3B"
    assert binding["served_model_name"] is None
    assert binding["environment"] == {
        "HTTP_PROXY": {"name": "HTTP_PROXY", "value": "http://proxy:3128"},
        "HTTPS_PROXY": {"name": "HTTPS_PROXY", "value": "http://proxy:3128"},
        "NO_PROXY": {"name": "NO_PROXY", "value": "localhost,.svc"},
    }
    assert binding["hf_token"] == "optional"  # noqa: S105
    documents = _render_tokenizer_documents()

    assert patch_precise_tokenizer(documents, binding) == 1

    pod = documents[0]["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert container["args"][0] == "Qwen/Qwen3-30B-A3B"
    assert pod["volumes"] == [{"name": "hf-cache", "emptyDir": {}}]
    assert container["volumeMounts"] == [{"name": "hf-cache", "mountPath": "/tmp/hf"}]
    environment = {item["name"]: item for item in container["env"]}
    assert environment["HF_HOME"]["value"] == "/tmp/hf"
    assert environment["HTTP_PROXY"]["value"] == "http://proxy:3128"
    assert environment["NO_PROXY"]["value"] == "localhost,.svc"
    assert environment["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["optional"] is True
    assert container["image"] == "docker.io/vllm/vllm-openai-cpu:v0.30.0"


def test_tokenizer_binding_mirrors_value_from_proxy_environment():
    pod = _modelserver_pod(cache=False)
    pod["containers"][0]["env"].append(
        {
            "name": "HTTP_PROXY",
            "valueFrom": {"secretKeyRef": {"name": "proxy-settings", "key": "http-proxy"}},
        }
    )
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["environment"]["HTTP_PROXY"] == {
        "name": "HTTP_PROXY",
        "valueFrom": {"secretKeyRef": {"name": "proxy-settings", "key": "http-proxy"}},
    }
    pod["containers"][0]["env"][-1]["valueFrom"]["secretKeyRef"]["key"] = "mutated"
    documents = _render_tokenizer_documents()

    assert patch_precise_tokenizer(documents, binding) == 1

    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    environment = {item["name"]: item for item in container["env"]}
    assert environment["HTTP_PROXY"] == {
        "name": "HTTP_PROXY",
        "valueFrom": {"secretKeyRef": {"name": "proxy-settings", "key": "http-proxy"}},
    }


def test_tokenizer_binding_mirrors_literal_hf_token():
    pod = _modelserver_pod(cache=False)
    token = next(item for item in pod["containers"][0]["env"] if item["name"] == "HF_TOKEN")
    token.pop("valueFrom")
    token["value"] = "literal-token"
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    assert binding is not None
    assert binding["hf_token"] == "literal"  # noqa: S105
    assert binding["hf_token_literal"] == {"name": "HF_TOKEN", "value": "literal-token"}
    documents = _render_tokenizer_documents()

    assert patch_precise_tokenizer(documents, binding) == 1

    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    environment = {item["name"]: item for item in container["env"]}
    assert environment["HF_TOKEN"] == {"name": "HF_TOKEN", "value": "literal-token"}
    assert "valueFrom" not in environment["HF_TOKEN"]


def test_tokenizer_binding_uses_the_volume_mounted_at_the_model_cache_path():
    pod = _modelserver_pod()
    pod["volumes"][0]["name"] = "lens-model-cache"
    pod["containers"][0]["volumeMounts"][0]["name"] = "lens-model-cache"
    pod["volumes"].append({"name": "model-cache", "emptyDir": {}})

    binding = tokenizer_binding_from_pod(pod, model="example/model")

    assert binding["volume"] == pod["volumes"][0]
    assert binding["mount"]["name"] == binding["volume"]["name"]


def test_patch_tokenizer_drops_renamed_replaced_cache_volume_and_keeps_unrelated_volumes():
    pod = _modelserver_pod()
    pod["volumes"][0]["name"] = "lens-model-cache"
    pod["containers"][0]["volumeMounts"][0]["name"] = "lens-model-cache"
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    documents = _render_tokenizer_documents()
    tokenizer_pod = documents[0]["spec"]["template"]["spec"]
    container = tokenizer_pod["containers"][0]
    container["volumeMounts"].extend(
        [
            {"name": "model-cache", "mountPath": "/model-cache"},
            {"name": "extra", "mountPath": "/extra"},
        ]
    )
    tokenizer_pod["volumes"].extend(
        [
            {"name": "model-cache", "persistentVolumeClaim": {"claimName": "user-edited"}},
            {"name": "extra", "emptyDir": {}},
        ]
    )

    assert patch_precise_tokenizer(documents, binding) == 1

    assert tokenizer_pod["volumes"] == [
        {"name": "extra", "emptyDir": {}},
        {"name": "lens-model-cache", "persistentVolumeClaim": {"claimName": "model-cache"}},
    ]
    assert container["volumeMounts"] == [
        {"name": "extra", "mountPath": "/extra"},
        {"name": "lens-model-cache", "mountPath": "/model-cache", "readOnly": False},
    ]


def test_patch_tokenizer_keeps_replaced_cache_volume_referenced_by_non_cache_mount():
    pod = _modelserver_pod()
    pod["volumes"][0]["name"] = "lens-model-cache"
    pod["containers"][0]["volumeMounts"][0]["name"] = "lens-model-cache"
    binding = tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")
    documents = _render_tokenizer_documents()
    tokenizer_pod = documents[0]["spec"]["template"]["spec"]
    container = tokenizer_pod["containers"][0]
    container["volumeMounts"].extend(
        [
            {"name": "model-cache", "mountPath": "/model-cache"},
            {"name": "model-cache", "mountPath": "/shared"},
        ]
    )
    tokenizer_pod["volumes"].append({"name": "model-cache", "persistentVolumeClaim": {"claimName": "user-edited"}})

    assert patch_precise_tokenizer(documents, binding) == 1

    assert {"name": "model-cache", "persistentVolumeClaim": {"claimName": "user-edited"}} in tokenizer_pod["volumes"]
    assert {"name": "model-cache", "mountPath": "/shared"} in container["volumeMounts"]
    assert {"name": "lens-model-cache", "mountPath": "/model-cache", "readOnly": False} in container["volumeMounts"]


def test_tokenizer_binding_rejects_volume_without_mount():
    pod = _modelserver_pod()
    pod["containers"][0].pop("volumeMounts")

    with pytest.raises(ValueError, match="volume and mount"):
        tokenizer_binding_from_pod(pod, model="Qwen/Qwen3-30B-A3B")


def test_render_source_without_vllm_render_container_is_rejected():
    documents = [{"kind": "Deployment", "spec": {"template": {"spec": {"containers": [{"command": ["python"]}]}}}}]

    assert set_rendering_model(documents, "Qwen/Qwen3-30B-A3B") == 0
    with pytest.raises(ValueError, match="no vllm launch render container"):
        patch_precise_tokenizer(documents, tokenizer_binding_from_pod(_modelserver_pod(), model="model"))


@pytest.mark.parametrize("entries", [[], ["gke", "coreweave"]])
def test_modelserver_overlay_reports_missing_generic_entry(tmp_path, entries):
    for entry in entries:
        overlay = tmp_path / "guides/precise-prefix-cache-routing/modelserver/gpu/vllm" / entry
        overlay.mkdir(parents=True)
        (overlay / "kustomization.yaml").write_text("resources: []")
    adapter = PrecisePrefixCacheRoutingAdapter(
        _ReadinessRunner(), tmp_path, "llmd-", 30, Path("helm"), None, accelerator="nvidia"
    )

    result = adapter.validate_inputs(adapter.discover(), {}, {})

    assert not result.accepted
    message = " ".join(result.reasons)
    assert "precise-prefix-cache-routing" in message
    assert "nvidia" in message
    assert "expected '.' or 'base'" in message
    assert "available variants:" in message


def _upstream_deployment_documents():
    return [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "precise-prefix-cache-routing-xpu-vllm-decode"},
            "spec": {
                "replicas": 2,
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "modelserver",
                                "command": ["vllm", "serve"],
                                "args": [
                                    "Qwen/Qwen3-0.6B",
                                    "--port=$(POD_PORT)",
                                    "--dtype=float16",
                                    "--block-size=64",
                                    '--kv-events-config={"enable_kv_cache_events":true,"topic":"kv@$(POD_IP):$(POD_PORT)@Qwen/Qwen3-0.6B"}',
                                ],
                                "env": [{"name": "DO_NOT_TRACK", "value": "1"}],
                            }
                        ],
                    },
                },
            },
        },
        {
            "apiVersion": "resource.k8s.io/v1",
            "kind": "ResourceClaimTemplate",
            "metadata": {"name": "precise-prefix-cache-routing-xpu-vllm-intel-claim-template-decode"},
            "spec": {
                "spec": {
                    "devices": {
                        "requests": [{"name": "intel", "exactly": {"deviceClassName": "gpu.intel.com", "count": 1}}]
                    }
                }
            },
        },
    ]


def test_patch_modelserver_sets_model_replicas_tp_and_claim_count():
    documents = _upstream_deployment_documents()
    parameters = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)._parameters(
        _valid_overrides(
            decode={
                "replicaCount": 8,
                "tensorParallelSize": 4,
                "maxModelLen": 6000,
                "gpuMemoryUtilization": 0.9,
                "maxNumSeqs": 128,
                "blockSize": 32,
                "maxNumBatchedTokens": 8192,
            }
        )
    )

    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._accelerator = "intel-xpu"
    adapter._patch_modelserver(documents, parameters)

    deployment = next(item for item in documents if item["kind"] == "Deployment")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert "--max-num-seqs=128" in container["args"]
    assert "--block-size=32" in container["args"]
    assert "--max-num-batched-tokens=8192" in container["args"]
    assert deployment["spec"]["replicas"] == 8
    assert container["args"][0] == "Qwen/Qwen3-30B-A3B"
    assert "--tensor-parallel-size=4" in container["args"]
    assert "--max-model-len=6000" in container["args"]
    assert "--gpu-memory-utilization=0.9" in container["args"]
    kv_events_argument = next(item for item in container["args"] if item.startswith("--kv-events-config="))
    kv_events = json.loads(kv_events_argument.removeprefix("--kv-events-config="))
    assert kv_events["enable_kv_cache_events"] is True
    assert kv_events["topic"] == "kv@$(POD_IP):$(POD_PORT)@Qwen/Qwen3-30B-A3B"
    assert container["image"] == "ghcr.io/llm-d/llm-d-xpu:v0.9.0"
    claim = next(item for item in documents if item["kind"] == "ResourceClaimTemplate")
    assert claim["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] == 4


@pytest.mark.parametrize("existing", [None, "custom-runtime"])
def test_patch_modelserver_applies_hardware_runtime_class(existing):
    documents = [item for item in _upstream_deployment_documents() if item["kind"] == "Deployment"]
    pod = documents[0]["spec"]["template"]["spec"]
    if existing:
        pod["runtimeClassName"] = existing
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._accelerator = "nvidia"
    parameters = adapter._parameters(_valid_overrides(runtime={"image": "model-server:test"}))

    adapter._patch_modelserver(documents, parameters)

    assert pod.get("runtimeClassName") == existing
    assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == str(parameters["tensor_parallel_size"])


def test_patch_modelserver_applies_custom_parameters_and_mount_path():
    documents = _upstream_deployment_documents()
    parameters = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)._parameters(
        _valid_overrides(
            runtime={
                "image": "img:tag",
                "mountPath": "/mnt/data/huggingface-cache",
                "environment": {"HF_HOME": "/models"},
            },
            customParameters=[{"target": "decode", "kind": "argument", "name": "max-num-seqs", "value": "64"}],
        )
    )

    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._accelerator = "intel-xpu"
    adapter._patch_modelserver(documents, parameters)

    deployment = next(item for item in documents if item["kind"] == "Deployment")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["args"][0] == "/model-cache"
    assert "--max-num-seqs=64" in container["args"]
    assert {"name": "HF_HOME", "value": "/models"} in container["env"]
    # A mounted cache serves the local directory, so Hugging Face stays offline.
    assert {"name": "HF_HUB_OFFLINE", "value": "1"} in container["env"]
    assert {"name": "TRANSFORMERS_OFFLINE", "value": "1"} in container["env"]
    pod_spec = deployment["spec"]["template"]["spec"]
    assert {
        "name": "model-cache",
        "hostPath": {"path": "/mnt/data/huggingface-cache", "type": "DirectoryOrCreate"},
    } in pod_spec["volumes"]
    assert {"name": "model-cache", "mountPath": "/model-cache", "readOnly": True} in container["volumeMounts"]


@pytest.mark.parametrize("read_only", [False, True])
def test_patch_modelserver_uses_selected_storage_volume_cache(read_only):
    documents = _upstream_deployment_documents()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._accelerator = "intel-xpu"
    parameters = adapter._parameters(_valid_overrides())
    parameters["resolved_mount"] = {
        "volume_source": {"persistentVolumeClaim": {"claimName": "cache-in-deployment-namespace"}},
        "mount_path": "/model-cache",
        "read_only": read_only,
        "model_source": "shared-path" if read_only else "auto-cache",
    }

    adapter._patch_modelserver(documents, parameters)

    pod_spec = documents[0]["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]
    assert pod_spec["volumes"] == [
        {"name": "model-cache", "persistentVolumeClaim": {"claimName": "cache-in-deployment-namespace"}}
    ]
    assert container["volumeMounts"] == [{"name": "model-cache", "mountPath": "/model-cache", "readOnly": read_only}]
    assert container["args"][0] == ("/model-cache" if read_only else "Qwen/Qwen3-30B-A3B")
    assert ("--served-model-name=Qwen/Qwen3-30B-A3B" in container["args"]) is read_only
    environment = {item["name"]: item["value"] for item in container["env"]}
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment.get("HF_HOME") == (None if read_only else "/model-cache")


def _write_router_values(path: Path, model_name: str = "Qwen/Qwen3-0.6B") -> None:
    plugins_config = {
        "apiVersion": "llm-d.ai/v1alpha1",
        "kind": "EndpointPickerConfig",
        "plugins": [
            {
                "type": "token-producer",
                "parameters": {
                    "modelName": model_name,
                    "vllm": {"url": "http://precise-prefix-cache-routing-render:8000"},
                },
            },
            {"type": "precise-prefix-cache-producer", "parameters": {"tokenProcessorConfig": {"blockSizeTokens": 64}}},
            {
                "type": "prefix-cache-affinity-filter",
                "parameters": {"peakPrefillThroughput": UPSTREAM_SAMPLE_PEAK_PREFILL_THROUGHPUT},
            },
        ],
    }
    base = {
        "router": {
            "epp": {
                "replicas": 1,
                "pluginsConfigFile": "precise-prefix-cache-routing-plugins.yaml",
                "pluginsCustomConfig": {
                    "precise-prefix-cache-routing-plugins.yaml": yaml.safe_dump(plugins_config, sort_keys=False),
                },
            },
        },
    }
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")


def _asset(name: str, content: str) -> dict[str, str]:
    return {"name": name, "content": content, "checksum": f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"}


@pytest.mark.asyncio
async def test_deploy_uses_saved_precise_resources_values_and_calibration_when_sources_are_missing(tmp_path: Path):
    runner = _ReadinessRunner()
    operations = []

    async def copy_model_secret(namespace, source_namespace, source_name):
        operations.append("copy_secret")

    runner.copy_model_secret = AsyncMock(side_effect=copy_model_secret)
    adapter = PrecisePrefixCacheRoutingAdapter(
        runner,
        tmp_path / "removed-guide",
        "llmd-",
        30,
        Path("helm"),
        None,
    )
    bundle_commands = []

    async def bundle_runner(command):
        operations.append("bundle")
        bundle_commands.append(command)
        if command[1:3] == ["get", "manifest"]:
            return 0, "kind: Deployment\nmetadata:\n  name: installed-router\n", ""
        return 0, "kind: Deployment\n", ""

    adapter._bundle_command_runner = bundle_runner
    values_path = tmp_path / "effective.yaml"
    _write_router_values(values_path, "Qwen/Qwen3-0.6B")
    values = values_path.read_text(encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump_all(_upstream_deployment_documents()), encoding="utf-8")
    calibration = "#!/bin/bash\necho PEAK_PREFILL_THROUGHPUT=123\n"
    bundle = {
        "schemaVersion": "guide-deployment-bundle.v1",
        "guide": "precise-prefix-cache-routing",
        "sourceCommit": "a" * 40,
        "helm": {
            "chart": "saved-chart",
            "version": "saved-version",
            "releaseName": "precise-prefix-cache-routing",
            "values": [_asset("router-effective.yaml", values)],
        },
        "resources": [
            _asset(
                "render.yaml",
                "kind: Deployment\n"
                "metadata:\n"
                "  name: precise-prefix-cache-routing-tokenizer\n"
                "spec:\n"
                "  template:\n"
                "    spec:\n"
                "      containers:\n"
                "      - name: tokenizer\n"
                "        command: [vllm, launch, render]\n",
            ),
            _asset("baseline.yaml", "kind: Service\nmetadata:\n  name: precise-prefix-cache-routing-baseline\n"),
        ],
        "calibration": [
            _asset("calibrate.sh", calibration),
            _asset("calibration-peak-throughput.yaml", "kind: Job\nmetadata:\n  name: calibrate\n"),
        ],
    }
    artifact = GuideDeploymentArtifact(
        "precise-prefix-cache-routing",
        "hash",
        manifest_ref=str(manifest),
        source_ref="a" * 40,
        deployment_contract={"deploymentBundle": bundle},
    )

    execution = await adapter.deploy(
        artifact,
        {
            "namespace": "llmd-run",
            "deployment_policy": {
                "model_secret": {
                    "mode": "existing-secret",
                    "sourceNamespace": "model-secrets",
                    "sourceName": "huggingface",
                }
            },
        },
    )

    runner.copy_model_secret.assert_awaited_once_with("llmd-run", "model-secrets", "huggingface")
    assert operations[0] == "copy_secret"
    applied = [command for command in bundle_commands if command[:2] == ["kubectl", "apply"]]
    assert [Path(command[-1]).name for command in applied] == ["render.yaml", "baseline.yaml"]
    assert not any("removed-guide" in " ".join(command) for command in bundle_commands + runner.commands)
    assert Path(execution["calibration_script_path"]).read_text(encoding="utf-8") == calibration
    assert execution["router_rendered_manifest"].endswith("name: installed-router\n")
    assert execution["tokenizer_deployments"] == ["precise-prefix-cache-routing-tokenizer"]


@pytest.mark.asyncio
async def test_deploy_stops_before_router_if_model_secret_copy_fails():
    runner = _ReadinessRunner()
    runner.copy_model_secret = AsyncMock(side_effect=RuntimeError("source Secret is not accessible"))
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._namespace_prefix = "llmd-"
    artifact = GuideDeploymentArtifact("precise-prefix-cache-routing", "hash")

    with pytest.raises(RuntimeError, match="source Secret is not accessible"):
        await adapter.deploy(
            artifact,
            {
                "namespace": "llmd-run",
                "deployment_policy": {
                    "model_secret": {
                        "mode": "existing-secret",
                        "sourceNamespace": "model-secrets",
                        "sourceName": "huggingface",
                    }
                },
            },
        )

    assert runner.commands == [["kubectl", "create", "namespace", "llmd-run"]]


@pytest.mark.asyncio
async def test_calibrated_upgrade_patches_saved_effective_values_and_captures_installed_manifest(tmp_path: Path):
    values_path = tmp_path / "router-effective.yaml"
    _write_router_values(values_path, "Qwen/Saved")
    values = yaml.safe_load(values_path.read_text(encoding="utf-8"))
    values["customSetting"] = {"preserve": True}
    values_path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    commands = []

    async def runner(command):
        commands.append(command)
        if command[1] == "template":
            return 0, "kind: Deployment\n", ""
        if command[1:3] == ["get", "manifest"]:
            return 0, "kind: Deployment\nmetadata:\n  name: calibrated-router\n", ""
        return 0, "ok", ""

    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._bundle_command_runner = runner
    execution = {
        "namespace": "llmd-run",
        "model": "Qwen/Saved",
        "router_values_path": str(values_path),
        "router_chart": "saved-chart",
        "router_version": "saved-version",
        "router_release_name": "precise-prefix-cache-routing",
    }

    await adapter._apply_calibrated_router_values(execution, 23456)

    assert Path(execution["router_values_path"]).name == "router-values-calibrated-llmd-run.yaml"
    calibrated = yaml.safe_load(execution["router_effective_values"])
    assert calibrated["customSetting"] == {"preserve": True}
    plugins_file = calibrated["router"]["epp"]["pluginsConfigFile"]
    plugins = yaml.safe_load(calibrated["router"]["epp"]["pluginsCustomConfig"][plugins_file])
    affinity = next(item for item in plugins["plugins"] if item["type"] == "prefix-cache-affinity-filter")
    assert affinity["parameters"]["peakPrefillThroughput"] == 23456
    assert commands[-1] == ["helm", "get", "manifest", "precise-prefix-cache-routing", "--namespace", "llmd-run"]
    assert execution["router_rendered_manifest"].endswith("name: calibrated-router\n")
    # The post-calibration re-render must keep the plaintext EPP data-plane
    # values, or the deployment's proxy reverts to TLS and 503s.
    from llm_d_lens.deploy.data_plane import PLAINTEXT_EPP_VALUES_PATH

    template_command = next(command for command in commands if "template" in command)
    assert str(PLAINTEXT_EPP_VALUES_PATH) in template_command


def test_patched_router_values_updates_model_name_and_peak_prefill_throughput(tmp_path: Path):
    router_values = tmp_path / "router.values.yaml"
    _write_router_values(router_values)
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._router_values = router_values

    patched = adapter._patched_router_values("Qwen/Qwen3-30B-A3B", 12345)

    base = yaml.safe_load(patched)
    plugins_config = yaml.safe_load(
        base["router"]["epp"]["pluginsCustomConfig"]["precise-prefix-cache-routing-plugins.yaml"]
    )
    token_producer = next(item for item in plugins_config["plugins"] if item["type"] == "token-producer")
    affinity_filter = next(item for item in plugins_config["plugins"] if item["type"] == "prefix-cache-affinity-filter")
    assert token_producer["parameters"]["modelName"] == "Qwen/Qwen3-30B-A3B"
    assert affinity_filter["parameters"]["peakPrefillThroughput"] == 12345
    # Unrelated plugin config (block size, render URL) survives the round-trip untouched.
    producer = next(item for item in plugins_config["plugins"] if item["type"] == "precise-prefix-cache-producer")
    assert producer["parameters"]["tokenProcessorConfig"]["blockSizeTokens"] == 64
    assert token_producer["parameters"]["vllm"]["url"] == "http://precise-prefix-cache-routing-render:8000"


def test_patched_router_values_leaves_peak_prefill_throughput_when_not_overridden(tmp_path: Path):
    router_values = tmp_path / "router.values.yaml"
    _write_router_values(router_values)
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._router_values = router_values

    patched = adapter._patched_router_values("Qwen/Qwen3-32B", None)

    base = yaml.safe_load(patched)
    plugins_config = yaml.safe_load(
        base["router"]["epp"]["pluginsCustomConfig"]["precise-prefix-cache-routing-plugins.yaml"]
    )
    affinity_filter = next(item for item in plugins_config["plugins"] if item["type"] == "prefix-cache-affinity-filter")
    assert affinity_filter["parameters"]["peakPrefillThroughput"] == UPSTREAM_SAMPLE_PEAK_PREFILL_THROUGHPUT


def test_tokenizer_deployments_extracts_only_render_deployment_names():
    from llm_d_lens.deploy.providers.precise_prefix_cache_routing import _tokenizer_deployments

    def deployment(name, command, kind="Deployment"):
        metadata = {"name": name} if name is not None else {}
        return {
            "kind": kind,
            "metadata": metadata,
            "spec": {"template": {"spec": {"containers": [{"name": "container", "command": command}]}}},
        }

    documents = [
        deployment("tokenizer-b", ["vllm", "launch", "render", "--port=8000"]),
        deployment("tokenizer-a", ["vllm", "launch", "render"]),
        deployment("tokenizer-b", ["vllm", "launch", "render"]),
        deployment("decode", ["vllm", "serve"]),
        deployment("tokenizer-service", ["vllm", "launch", "render"], kind="Service"),
        deployment("tokenizer-without-command", None),
        deployment(None, ["vllm", "launch", "render"]),
        {"kind": "Deployment", "metadata": {"name": "no-containers"}, "spec": {}},
        "not-a-document",
    ]

    assert _tokenizer_deployments(documents) == ["tokenizer-b", "tokenizer-a"]


def test_extract_model_name_reads_first_arg_of_modelserver_container():
    manifest = yaml.safe_dump_all(_upstream_deployment_documents())

    model = PrecisePrefixCacheRoutingAdapter._extract_model_name(manifest)

    assert model == "Qwen/Qwen3-0.6B"


def test_extract_model_name_uses_kv_topic_when_model_is_mounted_path():
    documents = _upstream_deployment_documents()
    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    container["args"][0] = "/model-cache"

    model = PrecisePrefixCacheRoutingAdapter._extract_model_name(yaml.safe_dump_all(documents))

    assert model == "Qwen/Qwen3-0.6B"


def test_extract_model_name_returns_none_when_no_deployment_present():
    manifest = yaml.safe_dump({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "foo"}})

    assert PrecisePrefixCacheRoutingAdapter._extract_model_name(manifest) is None


def test_extract_calibration_chunk_size_uses_vllm_max_num_batched_tokens():
    documents = _upstream_deployment_documents()
    documents[0]["spec"]["template"]["spec"]["containers"][0]["args"].append("--max-num-batched-tokens=4096")

    chunk_size = PrecisePrefixCacheRoutingAdapter._extract_calibration_chunk_size(yaml.safe_dump_all(documents))

    assert chunk_size == 4096


def test_extract_calibration_chunk_size_defaults_to_upstream_recipe_value():
    assert (
        PrecisePrefixCacheRoutingAdapter._extract_calibration_chunk_size(
            yaml.safe_dump_all(_upstream_deployment_documents())
        )
        == 8192
    )


def test_extract_calibration_chunk_size_leaves_one_token_below_max_model_len():
    documents = _upstream_deployment_documents()
    documents[0]["spec"]["template"]["spec"]["containers"][0]["args"].append("--max-model-len=6000")

    assert PrecisePrefixCacheRoutingAdapter._extract_calibration_chunk_size(yaml.safe_dump_all(documents)) == 5999


def test_extractors_parse_bash_c_vllm_invocation():
    documents = _upstream_deployment_documents()
    container = documents[0]["spec"]["template"]["spec"]["containers"][0]
    container["command"] = ["/bin/bash", "-c"]
    container["args"] = [
        ("exec vllm serve Qwen/Qwen3-8B " + "\\\n  --max-model-len=4096 " + "\\\n  --max-num-batched-tokens 2048")
    ]
    manifest = yaml.safe_dump_all(documents)

    assert PrecisePrefixCacheRoutingAdapter._extract_model_name(manifest) == "Qwen/Qwen3-8B"
    assert PrecisePrefixCacheRoutingAdapter._extract_calibration_chunk_size(manifest) == 2048


def test_resolve_router_values_prefers_override_then_patched_then_derived_then_static(tmp_path: Path):
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    static_router_values = tmp_path / "static-router-values.yaml"
    _write_router_values(static_router_values)
    adapter._router_values = static_router_values

    directory = tmp_path / "artifact"
    directory.mkdir()
    manifest_path = directory / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump_all(_upstream_deployment_documents()), encoding="utf-8")

    class _Artifact:
        manifest_ref = str(manifest_path)

    # No override or patched file yet -> derives modelName from the manifest and writes it.
    resolved = adapter._resolve_router_values(_Artifact())
    assert resolved == directory / "router-values-patched.yaml"
    derived = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    plugins_config = yaml.safe_load(
        derived["router"]["epp"]["pluginsCustomConfig"]["precise-prefix-cache-routing-plugins.yaml"]
    )
    token_producer = next(item for item in plugins_config["plugins"] if item["type"] == "token-producer")
    assert token_producer["parameters"]["modelName"] == "Qwen/Qwen3-0.6B"

    # An override file, once present, always wins.
    (directory / "router-values-override.yaml").write_text("custom: true\n", encoding="utf-8")
    assert adapter._resolve_router_values(_Artifact()) == directory / "router-values-override.yaml"


class _ReadinessRunner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    async def __call__(self, command: list[str]) -> tuple[int, str, str]:
        self.commands.append(command)
        return 0, "deployment successfully rolled out", ""


@pytest.mark.asyncio
async def test_readiness_exposes_routed_and_baseline_endpoints(tmp_path: Path, monkeypatch):
    sleep_calls: list[float] = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    runner = _ReadinessRunner()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30
    adapter._bundle_calibration_scripts = {}
    calibration_script = tmp_path / "calibrate.sh"
    calibration_script.write_text("echo saved\n", encoding="utf-8")

    async def calibrate(_namespace, _model, _chunk_size):
        assert adapter._bundle_calibration_scripts[_namespace] == calibration_script
        return 12345

    async def apply_calibrated(execution, measured):
        execution["calibration_output"] = f"PEAK_PREFILL_THROUGHPUT={measured}"

    adapter._calibrate_peak_prefill_throughput = calibrate
    adapter._apply_calibrated_router_values = apply_calibrated
    execution = {
        "namespace": "llmd-precise-prefix-cache-routing-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
        "calibration_script_path": str(calibration_script),
    }

    result = await adapter.readiness(execution)

    assert result.accepted
    assert (
        execution["endpoint_url"]
        == "http://precise-prefix-cache-routing-epp.llmd-precise-prefix-cache-routing-run.svc:80"
    )
    assert execution["baseline_endpoint_url"] == (
        "http://precise-prefix-cache-routing-baseline.llmd-precise-prefix-cache-routing-run.svc:8000"
    )
    assert execution["calibrated_peak_prefill_throughput"] == 12345
    assert runner.commands[-1] == [
        "kubectl",
        "rollout",
        "status",
        "deployment/precise-prefix-cache-routing-epp",
        "--namespace",
        "llmd-precise-prefix-cache-routing-run",
        "--timeout=30s",
    ]
    assert sleep_calls == [_EPP_ENDPOINT_SETTLE_SECONDS]


@pytest.mark.asyncio
async def test_diagnostics_exposes_state_needed_to_restore_calibration():
    runner = _ReadinessRunner()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    execution = {
        "namespace": "llmd-run",
        "model": "Qwen/Saved",
        "calibration_chunk_size": 2048,
        "calibration_script_path": "/saved/calibrate.sh",
        "router_values_path": "/saved/effective.yaml",
        "router_chart": "saved-chart",
        "router_version": "v1",
        "router_release_name": "precise",
    }

    diagnostics = await adapter.diagnostics(execution)

    for key, value in execution.items():
        assert diagnostics[key] == value
    assert diagnostics["tokenizer_deployments"] == []
    execution["tokenizer_deployments"] = ["precise-prefix-cache-routing-tokenizer"]
    diagnostics = await adapter.diagnostics(execution)
    assert diagnostics["tokenizer_deployments"] == ["precise-prefix-cache-routing-tokenizer"]


@pytest.mark.asyncio
async def test_readiness_waits_for_tokenizer_deployments_before_calibration_and_epp(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    events: list[str] = []
    commands: list[list[str]] = []

    async def runner(command):
        commands.append(command)
        events.append(command[3].removeprefix("deployment/"))
        return 0, "deployment successfully rolled out", ""

    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30

    async def calibrate(_namespace, _model, _chunk_size):
        events.append("calibrate")
        return 23456

    async def apply_calibrated(execution, measured):
        events.append("apply_calibrated")
        execution["calibration_output"] = f"PEAK_PREFILL_THROUGHPUT={measured}"

    adapter._calibrate_peak_prefill_throughput = calibrate
    adapter._apply_calibrated_router_values = apply_calibrated
    execution = {
        "namespace": "llmd-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
        "tokenizer_deployments": [
            "precise-prefix-cache-routing-tokenizer",
            "precise-prefix-cache-routing-tokenizer-alt",
        ],
    }

    result = await adapter.readiness(execution)

    assert result.accepted
    assert events[0].endswith("decode")
    assert events[1:] == [
        "precise-prefix-cache-routing-tokenizer",
        "precise-prefix-cache-routing-tokenizer-alt",
        "calibrate",
        "apply_calibrated",
        "precise-prefix-cache-routing-epp",
    ]
    assert len(commands) == 4
    for command in commands:
        assert command[4:] == ["--namespace", "llmd-run", "--timeout=30s"]
    assert execution["calibrated_peak_prefill_throughput"] == 23456


@pytest.mark.asyncio
async def test_readiness_fails_when_tokenizer_rollout_fails_without_calibration_or_epp():
    commands: list[list[str]] = []

    async def runner(command):
        commands.append(command)
        if command[3].endswith("-tokenizer"):
            return 1, "", "tokenizer not ready"
        return 0, "deployment successfully rolled out", ""

    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30

    async def calibrate(_namespace, _model, _chunk_size):
        raise AssertionError("calibration must not run when a tokenizer rollout fails")

    adapter._calibrate_peak_prefill_throughput = calibrate
    execution = {
        "namespace": "llmd-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
        "tokenizer_deployments": ["precise-prefix-cache-routing-tokenizer"],
    }

    result = await adapter.readiness(execution)

    assert not result.accepted
    assert result.reasons == ["tokenizer not ready"]
    assert len(commands) == 2
    assert commands[0][3].endswith("decode")
    assert commands[1][:4] == [
        "kubectl",
        "rollout",
        "status",
        "deployment/precise-prefix-cache-routing-tokenizer",
    ]
    assert "endpoint_url" not in execution
    assert "calibrated_peak_prefill_throughput" not in execution


@pytest.mark.asyncio
@pytest.mark.parametrize("tokenizer_deployments", [None, []])
async def test_readiness_without_tokenizer_deployments_keeps_decode_and_epp_rollouts(
    monkeypatch, tokenizer_deployments
):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    runner = _ReadinessRunner()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30
    execution = {
        "namespace": "llmd-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
        "calibrated_peak_prefill_throughput": 12345,
    }
    if tokenizer_deployments is not None:
        execution["tokenizer_deployments"] = tokenizer_deployments

    result = await adapter.readiness(execution)

    assert result.accepted
    assert len(runner.commands) == 2
    assert runner.commands[0][3].endswith("decode")
    assert runner.commands[1][3] == "deployment/precise-prefix-cache-routing-epp"


@pytest.mark.asyncio
async def test_readiness_reuses_successful_calibration(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    runner = _ReadinessRunner()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30

    async def calibrate(_namespace, _model, _chunk_size):
        raise AssertionError("readiness must not repeat a successful calibration")

    async def apply_calibrated(_execution, _measured):
        raise AssertionError("readiness must not reapply calibrated router values")

    adapter._calibrate_peak_prefill_throughput = calibrate
    adapter._apply_calibrated_router_values = apply_calibrated
    execution = {
        "namespace": "llmd-precise-prefix-cache-routing-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
        "calibrated_peak_prefill_throughput": 12345,
    }

    result = await adapter.readiness(execution)

    assert result.accepted
    assert execution["calibrated_peak_prefill_throughput"] == 12345
    assert len(runner.commands) == 2


@pytest.mark.asyncio
async def test_readiness_fails_when_live_calibration_fails():
    runner = _ReadinessRunner()
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = runner
    adapter._timeout = 30

    async def calibrate(_namespace, _model, _chunk_size):
        raise RuntimeError("measurement failed")

    adapter._calibrate_peak_prefill_throughput = calibrate
    execution = {
        "namespace": "llmd-precise-prefix-cache-routing-run",
        "model": "Qwen/Qwen3-30B-A3B",
        "calibration_chunk_size": 8192,
    }

    result = await adapter.readiness(execution)

    assert not result.accepted
    assert result.reasons == ["peakPrefillThroughput calibration failed: measurement failed"]
    assert "endpoint_url" not in execution


@pytest.mark.asyncio
async def test_precise_routing_deploy_and_calibration_wire_post_renderer(tmp_path: Path, monkeypatch):
    import llm_d_lens.deploy.providers.precise_prefix_cache_routing as precise
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setattr(deployment_bundle, "prism_temp_root", lambda *args: tmp_path / "post-renderers")
    helm_commands: list[tuple[str, ...]] = []
    helm_envs: list[dict[str, str] | None] = []

    async def fake_exec(*command, **kwargs):
        helm_commands.append(command)
        helm_envs.append(kwargs.get("env"))
        proc = Mock(returncode=0)
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    monkeypatch.setattr(precise.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(deployment_bundle, "resolve_helm_rbac_mode", AsyncMock(return_value=True))

    values_path = tmp_path / "router-effective.yaml"
    _write_router_values(values_path, "Qwen/Saved")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump_all(_upstream_deployment_documents()), encoding="utf-8")
    direct_commands: list[list[str]] = []

    async def direct_bundle_runner(command):
        direct_commands.append(command)
        return 0, "kind: Deployment\n", ""

    # __new__-constructed adapter without _environment
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = _ReadinessRunner()
    adapter._namespace_prefix = "llmd-"
    adapter._helm_path = Path("helm")
    adapter._bundle_command_runner = direct_bundle_runner
    adapter._render_source = tmp_path
    adapter._baseline_source = tmp_path
    adapter._router_base_values = values_path
    adapter._router_values = values_path
    adapter._kustomize_build = AsyncMock(
        return_value=[
            {
                "kind": "Deployment",
                "metadata": {"name": "precise-prefix-cache-routing-tokenizer"},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "tokenizer",
                                    "command": ["vllm", "launch", "render"],
                                    "args": ["Qwen/Qwen3-32B", "--port=8000"],
                                }
                            ]
                        }
                    }
                },
            }
        ]
    )
    artifact = GuideDeploymentArtifact("precise-prefix-cache-routing", "hash", manifest_ref=str(manifest))

    execution = await adapter.deploy(
        artifact,
        {"namespace": "llmd-run", "provenance": {"cluster_server_id": "cluster-pp"}},
    )
    assert direct_commands[0][:2] == ["helm", "template"]
    assert "--post-renderer" not in direct_commands[0]
    assert "--post-renderer" in helm_commands[0]
    assert execution["tokenizer_deployments"] == ["precise-prefix-cache-routing-tokenizer"]
    render_manifest = tmp_path / "render.yaml"
    tokenizer = yaml.safe_load(render_manifest.read_text(encoding="utf-8"))
    assert tokenizer["spec"]["template"]["spec"]["containers"][0]["args"][0] == "Qwen/Qwen3-0.6B"
    assert [
        "kubectl",
        "apply",
        "--namespace",
        "llmd-run",
        "--filename",
        str(render_manifest),
    ] in adapter._runner.commands
    deployment_bundle.resolve_helm_rbac_mode.assert_awaited_with(
        "llmd-run",
        cluster_id="cluster-pp",
        environment=None,
        kubectl_path=None,
    )

    # Direct calibration upgrade path
    helm_commands.clear()
    direct_commands.clear()
    await adapter._apply_calibrated_router_values(execution, 9876)
    assert direct_commands[0][:2] == ["helm", "template"]
    assert "--post-renderer" not in direct_commands[0]
    assert "--post-renderer" in helm_commands[0]

    # Bundle calibration upgrade path
    bundle_commands: list[list[str]] = []

    async def bundle_runner(command):
        bundle_commands.append(command)
        if command[1:3] == ["get", "manifest"]:
            return 0, "kind: Deployment\n", ""
        return 0, "kind: Deployment\n", ""

    adapter._bundle_command_runner = bundle_runner
    bundle_exec = {
        "namespace": "llmd-run",
        "model": "Qwen/Saved",
        "router_values_path": str(values_path),
        "router_chart": "saved-chart",
        "router_version": "v1.0.0",
        "router_release_name": "precise-prefix-cache-routing",
        "provenance": {"cluster_server_id": "cluster-pp-bundle"},
    }
    await adapter._apply_calibrated_router_values(bundle_exec, 5432)
    template_cmd = next(cmd for cmd in bundle_commands if cmd[1] == "template")
    upgrade_cmd = next(cmd for cmd in bundle_commands if cmd[1] == "upgrade")
    assert "--post-renderer" not in template_cmd
    assert "--post-renderer" in upgrade_cmd
    deployment_bundle.resolve_helm_rbac_mode.assert_awaited_with(
        "llmd-run",
        cluster_id="cluster-pp-bundle",
        environment=None,
        kubectl_path=None,
    )

    # Helm v4 direct deploy + calibration wire plugin name + HELM_PLUGINS env
    helm_commands.clear()
    helm_envs.clear()
    monkeypatch.setattr(deployment_bundle, "_helm_major_version", lambda _helm_bin="helm": 4)
    v4_exec = await adapter.deploy(artifact, {"namespace": "llmd-run"})
    assert helm_commands[0][-2:] == ("--post-renderer", "strip-metrics-auth-rbac")
    assert helm_envs[0] is not None
    assert "HELM_PLUGINS" in helm_envs[0]
    helm_commands.clear()
    helm_envs.clear()
    await adapter._apply_calibrated_router_values(v4_exec, 4321)
    assert helm_commands[0][-2:] == ("--post-renderer", "strip-metrics-auth-rbac")
    assert helm_envs[0] is not None
    assert "HELM_PLUGINS" in helm_envs[0]


@pytest.mark.asyncio
async def test_direct_deploy_reconciles_namespaced_rbac_before_upgrade(tmp_path: Path, monkeypatch):
    import llm_d_lens.deploy.providers.precise_prefix_cache_routing as precise
    from llm_d_lens.deploy import capabilities
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setattr(deployment_bundle, "resolve_helm_rbac_mode", AsyncMock(return_value=False))
    namespace = "llmd-run"
    rendered_role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": "router-epp", "namespace": namespace},
        "rules": [{"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get"]}],
    }
    live_role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": "router-epp",
            "namespace": namespace,
            "labels": capabilities.deployment_rbac_labels(namespace),
        },
        "rules": rendered_role["rules"],
    }
    values_path = tmp_path / "router-values.yaml"
    _write_router_values(values_path, "Qwen/Saved")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump_all(_upstream_deployment_documents()), encoding="utf-8")
    commands: list[list[str]] = []

    async def bundle_runner(command):
        commands.append(command)
        if command[:2] == ["helm", "template"]:
            return 0, yaml.safe_dump(rendered_role, sort_keys=False), ""
        if command[:3] == ["kubectl", "get", "role/router-epp"]:
            return 0, json.dumps(live_role), ""
        if command[:2] == ["kubectl", "delete"]:
            return 0, "deleted", ""
        return 0, "ok", ""

    async def fake_exec(*command, **kwargs):
        commands.append(list(command))
        proc = Mock(returncode=0)
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    monkeypatch.setattr(precise.asyncio, "create_subprocess_exec", fake_exec)
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._runner = _ReadinessRunner()
    adapter._namespace_prefix = "llmd-"
    adapter._helm_path = Path("helm")
    adapter._bundle_command_runner = bundle_runner
    adapter._render_source = tmp_path
    adapter._baseline_source = tmp_path
    adapter._router_base_values = values_path
    adapter._router_values = values_path
    adapter._kustomize_build = AsyncMock(
        return_value=[
            {
                "kind": "Deployment",
                "metadata": {"name": "precise-prefix-cache-routing-tokenizer"},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "tokenizer",
                                    "command": ["vllm", "launch", "render"],
                                    "args": ["Qwen/Qwen3-32B", "--port=8000"],
                                }
                            ]
                        }
                    }
                },
            }
        ]
    )
    artifact = GuideDeploymentArtifact("precise-prefix-cache-routing", "hash", manifest_ref=str(manifest))

    await adapter.deploy(artifact, {"namespace": namespace})

    template_index = next(index for index, command in enumerate(commands) if command[:2] == ["helm", "template"])
    get_index = next(
        index for index, command in enumerate(commands) if command[:3] == ["kubectl", "get", "role/router-epp"]
    )
    delete_index = next(
        index for index, command in enumerate(commands) if command[:3] == ["kubectl", "delete", "role/router-epp"]
    )
    upgrade_index = next(index for index, command in enumerate(commands) if command[:2] == ["helm", "upgrade"])
    assert template_index < get_index < delete_index < upgrade_index
    assert "--post-renderer" not in commands[template_index]
    assert commands[template_index][2:] == commands[upgrade_index][3:]


@pytest.mark.asyncio
@pytest.mark.parametrize("router_chart", [None, "saved-chart"])
async def test_calibrated_router_upgrade_reconciles_namespaced_rbac_before_upgrade(
    tmp_path: Path, monkeypatch, router_chart
):
    import llm_d_lens.deploy.providers.precise_prefix_cache_routing as precise
    from llm_d_lens.deploy import capabilities
    from llm_d_lens.deploy.providers import deployment_bundle

    monkeypatch.setattr(deployment_bundle, "resolve_helm_rbac_mode", AsyncMock(return_value=False))
    namespace = "llmd-run"
    rendered_role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": "router-epp", "namespace": namespace},
        "rules": [{"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get"]}],
    }
    live_role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": "router-epp",
            "namespace": namespace,
            "labels": capabilities.deployment_rbac_labels(namespace),
        },
        "rules": rendered_role["rules"],
    }
    commands: list[list[str]] = []

    async def bundle_runner(command):
        commands.append(command)
        if command[:2] == ["helm", "template"]:
            return 0, yaml.safe_dump(rendered_role, sort_keys=False), ""
        if command[:3] == ["kubectl", "get", "role/router-epp"]:
            return 0, json.dumps(live_role), ""
        if command[:2] == ["kubectl", "delete"]:
            return 0, "deleted", ""
        if command[1:3] == ["get", "manifest"]:
            return 0, "kind: Deployment\nmetadata:\n  name: calibrated-router\n", ""
        return 0, "ok", ""

    async def fake_exec(*command, **kwargs):
        commands.append(list(command))
        proc = Mock(returncode=0)
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    monkeypatch.setattr(precise.asyncio, "create_subprocess_exec", fake_exec)
    source_values = tmp_path / "router-effective.yaml"
    _write_router_values(source_values, "Qwen/Saved")
    adapter = PrecisePrefixCacheRoutingAdapter.__new__(PrecisePrefixCacheRoutingAdapter)
    adapter._helm_path = Path("helm")
    adapter._bundle_command_runner = bundle_runner
    adapter._router_base_values = source_values
    adapter._router_values = source_values
    execution = {
        "namespace": namespace,
        "model": "Qwen/Saved",
        "router_values_path": str(source_values),
        "router_release_name": "precise-prefix-cache-routing",
        "provenance": {"cluster_server_id": "cluster-pp"},
    }
    if router_chart is not None:
        execution.update({"router_chart": router_chart, "router_version": "v1.0.0"})

    await adapter._apply_calibrated_router_values(execution, 12345)

    template_index = next(index for index, command in enumerate(commands) if command[:2] == ["helm", "template"])
    get_index = next(
        index for index, command in enumerate(commands) if command[:3] == ["kubectl", "get", "role/router-epp"]
    )
    delete_index = next(
        index for index, command in enumerate(commands) if command[:3] == ["kubectl", "delete", "role/router-epp"]
    )
    upgrade_index = next(index for index, command in enumerate(commands) if command[:2] == ["helm", "upgrade"])
    assert template_index < get_index < delete_index < upgrade_index
    assert "--post-renderer" not in commands[template_index]
    assert commands[template_index][2:] == commands[upgrade_index][3:]
