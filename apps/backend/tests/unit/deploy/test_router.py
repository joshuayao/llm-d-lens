"""Tests for the public deployment query API."""

import asyncio
import importlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from llm_d_lens.deploy.contracts import DeploymentCaseStatus, DeploymentStatus
from llm_d_lens.deploy.providers.hardware_profile import runtime_image
from llm_d_lens.deploy.standard_kubernetes_service import (
    StandardKubernetesServiceRequest,
    build_standard_kubernetes_service_configuration,
)
from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumePurpose

router = importlib.import_module("llm_d_lens.deploy.router")
executions = importlib.import_module("llm_d_lens.deploy.executions")


@pytest.mark.asyncio
async def test_runtime_classes_api_exposes_capabilities_without_claiming_runtime_readiness(monkeypatch):
    from unittest.mock import AsyncMock

    accesses = []
    monkeypatch.setattr(router, "require_cluster_access", lambda principal, cluster_id: accesses.append(cluster_id))
    monkeypatch.setattr(
        router,
        "discover_runtime_classes",
        AsyncMock(
            return_value={
                "items": [
                    {
                        "metadata": {"name": "nvidia"},
                        "handler": "gpu-handler",
                        "scheduling": {"nodeSelector": {"pool": "gpu"}},
                    }
                ],
                "nodes": [
                    {"metadata": {"name": "gpu-node", "labels": {"pool": "gpu"}}},
                    {"metadata": {"name": "cpu-node"}},
                ],
            }
        ),
    )
    result = await router.list_deployment_runtime_classes("cluster-a", accelerator="nvidia", access_mode="plugin")
    assert accesses == ["cluster-a"]
    assert result["available_suggestion"] == "nvidia"
    assert result["items"][0]["matching_nodes"] == ["gpu-node"]
    assert result["requirement"] == result["node_runtime_readiness"] == "unknown"


@pytest.mark.asyncio
async def test_runtime_classes_api_reports_discovery_failure(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(router, "discover_runtime_classes", AsyncMock(side_effect=ValueError("discovery unavailable")))
    with pytest.raises(HTTPException) as error:
        await router.list_deployment_runtime_classes("cluster-a")
    assert error.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capabilities,expected_fragment",
    [
        ({"items": [], "nodes": [], "restricted": True}, "auto mode uses the unverified profile suggestion"),
        (
            {"items": [{"metadata": {"name": "nvidia"}}], "nodes": [], "nodes_restricted": True},
            "Node discovery is restricted",
        ),
    ],
)
async def test_runtime_classes_api_reports_restricted_warnings(monkeypatch, capabilities, expected_fragment):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(router, "require_cluster_access", lambda _principal, _cluster_id: None)
    monkeypatch.setattr(router, "discover_runtime_classes", AsyncMock(return_value=capabilities))
    result = await router.list_deployment_runtime_classes("cluster-a", accelerator="nvidia", access_mode="plugin")
    assert any(expected_fragment in warning for warning in result["warnings"])


def test_deployment_run_route_requires_request_body_not_cluster_query():
    route = next(route for route in router.router.routes if route.path.endswith("/runs") and "POST" in route.methods)
    assert route.endpoint is router.create_run
    assert not [parameter for parameter in route.dependant.query_params if parameter.required]


def test_standard_kubernetes_service_configuration_is_an_immutable_baseline_artifact():
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-8B",
        deployment_name="qwen3-8b-20260904",
        cluster_session_id="a" * 36,
        replicas=2,
        tensor_parallel_size=4,
        storage_type="model-cache",
        storage_volume_id="storage-model-cache",
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        enforce_eager=True,
        use_cluster_proxy=True,
        http_proxy="http://proxy.example:911",
        https_proxy="http://proxy.example:911",
        no_proxy="localhost,.svc",
    )

    configuration = build_standard_kubernetes_service_configuration(request)

    assert configuration.provider_ref == "baseline-vllm"
    assert configuration.type == "baseline"
    assert configuration.content["model"] == {"name": "Qwen/Qwen3-8B"}
    assert configuration.content["decode"] == {
        "replicaCount": 2,
        "tensorParallelSize": 4,
        "maxModelLen": 8192,
    }
    assert configuration.content["runtime"] == {
        "image": runtime_image(),
        "imageMode": "pull-existing",
        "modelSource": "auto-cache",
        "storageVolumeId": "storage-model-cache",
        "cacheOffline": True,
        "environment": {
            "HTTP_PROXY": "http://proxy.example:911",
            "HTTPS_PROXY": "http://proxy.example:911",
            "NO_PROXY": "localhost,.svc,127.0.0.1,.cluster.local",
        },
    }
    assert configuration.provenance["deployment_name"] == "qwen3-8b-20260904"
    assert "namespace_policy" not in configuration.provenance
    assert {item["name"]: item["value"] for item in configuration.content["customParameters"]} == {
        "gpu-memory-utilization": "0.85",
        "enable-prefix-caching": "false",
        "max-num-seqs": "128",
        "max-num-batched-tokens": "4096",
        "enforce-eager": "true",
    }


def test_standard_configuration_uses_selected_accelerator_image(monkeypatch):
    monkeypatch.setenv("PRISM_DEPLOY_ACCELERATOR", "intel-xpu")
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-standard",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
    )

    configuration = build_standard_kubernetes_service_configuration(request, accelerator="nvidia")

    assert configuration.content["runtime"]["image"] == runtime_image(accelerator="nvidia")
    assert configuration.content["hardware_profile"] == "nvidia"


@pytest.fixture
def standard_cluster_hardware(monkeypatch):
    monkeypatch.setattr(
        "llm_d_lens.cluster.sessions.require_active_session",
        lambda _session_id: SimpleNamespace(server_id="cluster-a"),
    )
    monkeypatch.setattr(
        "llm_d_lens.cluster.registry.require_cluster",
        lambda _cluster_id: SimpleNamespace(id="cluster-a"),
    )

    async def overview(_cluster):
        return {"hardware": {"accelerators": [{"id": "nvidia", "gpuCount": 2}]}}

    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)

    async def ready_volume(*_args, **_kwargs):
        return SimpleNamespace(kind=StorageVolumeKind.NFS, purposes=[StorageVolumePurpose.MODEL_CACHE])

    async def ready_entries(**_kwargs):
        return [
            SimpleNamespace(
                status="ready",
                source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="Qwen/Qwen3-0.6B", revision="main")),
            )
        ]

    monkeypatch.setattr("llm_d_lens.storage.service.get_ready_volume", ready_volume)
    monkeypatch.setattr("llm_d_lens.model_cache.service.default_service", lambda: SimpleNamespace(list=ready_entries))


def test_standard_kubernetes_service_run_keeps_the_requested_name_in_run_provenance(
    monkeypatch, standard_cluster_hardware
):
    captured = {}

    async def start_run(request, **_kwargs):
        captured["request"] = request
        return request

    monkeypatch.setattr(router.deployment_run_manager, "start_run", start_run)
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-standard",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
    )

    asyncio.run(router.create_standard_kubernetes_service_run(request))

    assert captured["request"].provenance["deployment_name"] == "qwen3-standard"
    assert captured["request"].configurations[0].content["runtime"]["image"] == runtime_image(accelerator="nvidia")
    assert captured["request"].configurations[0].content["hardware_profile"] == "nvidia"
    assert captured["request"].runtime_binding.placement == {"replicas": "prefer-same-node"}

    request.placement_replicas = "balanced"
    asyncio.run(router.create_standard_kubernetes_service_run(request))
    assert captured["request"].runtime_binding.placement == {"replicas": "balanced"}


def test_standard_run_carries_the_namespace_claim_id_for_pool_ownership(monkeypatch, standard_cluster_hardware):
    captured = {}

    async def start_run(request, **_kwargs):
        captured["request"] = request
        return request

    monkeypatch.setattr(router.deployment_run_manager, "start_run", start_run)
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-standard",
        cluster_session_id="a" * 36,
        namespace_claim_id="claim-123",
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
    )

    asyncio.run(router.create_standard_kubernetes_service_run(request))

    assert captured["request"].provenance["namespace_claim_id"] == "claim-123"

    request.namespace_claim_id = None
    asyncio.run(router.create_standard_kubernetes_service_run(request))
    assert "namespace_claim_id" not in captured["request"].provenance


def test_standard_run_uses_ready_cache_revision(monkeypatch, standard_cluster_hardware):
    from llm_d_lens.model_cache import service as model_cache_service
    from llm_d_lens.storage import service as storage_service

    async def get_ready_volume(*_args, **_kwargs):
        return SimpleNamespace(kind=StorageVolumeKind.LOCAL_DISK, purposes=[StorageVolumePurpose.MODEL_CACHE])

    async def list_entries(**_kwargs):
        return [
            SimpleNamespace(
                status="ready",
                source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="Qwen/Qwen3-0.6B", revision="v1")),
            )
        ]

    captured = {}

    async def start_run(request, **_kwargs):
        captured["request"] = request
        return request

    monkeypatch.setattr(storage_service, "get_ready_volume", get_ready_volume)
    monkeypatch.setattr(model_cache_service, "default_service", lambda: SimpleNamespace(list=list_entries))
    monkeypatch.setattr(router.deployment_run_manager, "start_run", start_run)
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_type="model-cache",
        storage_volume_id="storage-model-cache",
        use_cluster_proxy=False,
    )

    asyncio.run(router.create_standard_kubernetes_service_run(request))

    assert {"target": "decode", "kind": "argument", "name": "revision", "value": "v1"} in captured[
        "request"
    ].configurations[0].content["customParameters"]


def test_standard_run_restricts_required_colocation_to_selected_node(monkeypatch, standard_cluster_hardware):
    captured = {}

    async def start_run(request, **_kwargs):
        captured["request"] = request
        return request

    async def nodes(*_args, **_kwargs):
        return [{"metadata": {"labels": {"kubernetes.io/hostname": "smc-22"}}}]

    monkeypatch.setattr(router.deployment_run_manager, "start_run", start_run)
    monkeypatch.setattr(
        "llm_d_lens.cluster.sessions.require_active_session",
        lambda _session_id: SimpleNamespace(server_id="cluster-a"),
    )
    monkeypatch.setattr(router, "current_principal", lambda _request: None)
    monkeypatch.setattr(router, "require_cluster_access", lambda *_args: None)
    monkeypatch.setattr(router, "list_resources", nodes)
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-standard",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
        placement_replicas="same-node",
        placement_node_label={"key": "kubernetes.io/hostname", "value": "smc-22"},
    )

    asyncio.run(router.create_standard_kubernetes_service_run(request))
    assert captured["request"].runtime_binding.placement == {
        "replicas": "same-node",
        "nodeLabel": {"key": "kubernetes.io/hostname", "value": "smc-22"},
    }

    request.placement_node_label = {"key": "kubernetes.io/hostname", "value": "missing"}
    with pytest.raises(HTTPException, match="selected node label is not present"):
        asyncio.run(router.create_standard_kubernetes_service_run(request))


def test_baseline_vllm_renders_boolean_arguments_as_cli_flags():
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter

    resources = BaselineVllmAdapter._resources(
        {
            "accelerator": "intel-xpu",
            "model": "Qwen/Qwen3-0.6B",
            "image": "ghcr.io/llm-d/llm-d-xpu:v0.9.0",
            "replicas": 1,
            "tensor_parallel_size": 1,
            "max_model_len": 4096,
            "mount_path": "",
            "pvc_name": "",
            "model_source": "huggingface",
            "environment": {},
            "serving_arguments": {},
            "custom_parameters": [
                {"target": "decode", "kind": "argument", "name": "enable-auto-tool-choice", "value": "true"},
                {"target": "decode", "kind": "argument", "name": "enable-prefix-caching", "value": "true"},
                {"target": "decode", "kind": "argument", "name": "enforce-eager", "value": "false"},
                {"target": "decode", "kind": "argument", "name": "max-num-seqs", "value": "256"},
            ],
        }
    )

    args = resources[1]["spec"]["template"]["spec"]["containers"][0]["args"]
    assert "--enable-auto-tool-choice" in args
    assert "--enable-prefix-caching" in args
    assert "--no-enforce-eager" in args
    assert "--max-num-seqs=256" in args
    assert not any(argument.startswith("--enable-auto-tool-choice=") for argument in args)
    assert not any(argument.startswith("--enable-prefix-caching=") for argument in args)


def test_baseline_vllm_accepts_the_standard_model_market_namespace():
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter

    adapter = BaselineVllmAdapter(None, "lens-deploy-", 900, None)

    assert adapter._namespace({"namespace": "standard-4-1-20260904081451502388"}) == "standard-4-1-20260904081451502388"


@pytest.mark.parametrize("storage_type", ["local-cache", "pvc"])
def test_standard_kubernetes_service_rejects_non_model_cache_storage(storage_type):
    with pytest.raises(ValidationError, match="storage_type"):
        StandardKubernetesServiceRequest(
            model="Qwen/Qwen3-0.6B",
            deployment_name="qwen3-pvc",
            cluster_session_id="a" * 36,
            replicas=1,
            tensor_parallel_size=1,
            storage_type=storage_type,
            storage_volume_id="storage-model-cache",
        )


def test_standard_kubernetes_service_configuration_uses_registered_model_cache_storage():
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-model-cache",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_type="model-cache",
        storage_volume_id="storage-model-cache",
    )

    configuration = build_standard_kubernetes_service_configuration(request)

    assert configuration.content["runtime"]["storageVolumeId"] == "storage-model-cache"
    assert configuration.content["runtime"]["cacheOffline"] is True
    assert "mountPath" not in configuration.content["runtime"]
    assert "pvcName" not in configuration.content["runtime"]


def test_ready_model_cache_entry_exists_requires_matching_ready_huggingface_model():
    ready_entry = SimpleNamespace(
        status="ready",
        source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="Qwen/Qwen3-0.6B")),
    )
    downloading_entry = SimpleNamespace(
        status="downloading",
        source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="Qwen/Qwen3-0.6B")),
    )

    assert router._ready_model_cache_entry([downloading_entry, ready_entry], "qwen/qwen3-0.6b") is ready_entry
    assert router._ready_model_cache_entry_exists([downloading_entry, ready_entry], "qwen/qwen3-0.6b")


def test_ready_model_cache_entry_exists_rejects_missing_model():
    ready_entry = SimpleNamespace(
        status="ready",
        source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="TheBloke/Mistral-7B-Instruct-v0.2-GGUF")),
    )

    assert router._ready_model_cache_entry([ready_entry], "Qwen/Qwen3-0.6B") is None
    assert not router._ready_model_cache_entry_exists([ready_entry], "Qwen/Qwen3-0.6B")


def test_standard_model_cache_uses_downloaded_revision():
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_type="model-cache",
        storage_volume_id="storage-model-cache",
        use_cluster_proxy=False,
    )

    configuration = build_standard_kubernetes_service_configuration(request, model_revision="v1")

    assert {"target": "decode", "kind": "argument", "name": "revision", "value": "v1"} in configuration.content[
        "customParameters"
    ]


def test_standard_model_cache_rejects_conflicting_revision():
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_type="model-cache",
        storage_volume_id="storage-model-cache",
        vllm_arguments=[{"name": "revision", "value": "main"}],
        use_cluster_proxy=False,
    )

    with pytest.raises(ValueError, match="revision does not match"):
        build_standard_kubernetes_service_configuration(request, model_revision="v1")


def test_standard_kubernetes_service_run_rejects_dynamic_pvc_model_cache_storage(monkeypatch):
    import llm_d_lens.cluster.sessions as cluster_sessions
    import llm_d_lens.storage.service as storage_service

    monkeypatch.setattr(
        cluster_sessions,
        "require_active_session",
        lambda _session_id: SimpleNamespace(server_id="cluster-1"),
    )

    async def get_ready_volume(_volume_id, *, cluster_id):
        assert cluster_id == "cluster-1"
        return SimpleNamespace(
            kind=StorageVolumeKind.DYNAMIC_PVC,
            purposes=[StorageVolumePurpose.MODEL_CACHE],
        )

    monkeypatch.setattr(storage_service, "get_ready_volume", get_ready_volume)
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-model-cache",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_type="model-cache",
        storage_volume_id="storage-dynamic-pvc",
    )

    with pytest.raises(HTTPException) as captured:
        asyncio.run(router.create_standard_kubernetes_service_run(request))

    assert captured.value.status_code == 422


def test_get_execution_pods_returns_pods(monkeypatch):
    mock_context = SimpleNamespace(
        execution_id="exec-123",
        namespace="prism-exec-123",
        cluster_id="cluster-1",
        cluster_session_id=None,
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _id: mock_context)

    k8s_pods_json = json.dumps(
        {
            "items": [
                {
                    "metadata": {
                        "name": "pod-1",
                        "namespace": "prism-exec-123",
                        "creationTimestamp": "2026-09-06T00:00:00Z",
                    },
                    "status": {
                        "phase": "Running",
                        "podIP": "10.244.0.5",
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "containerStatuses": [
                            {
                                "name": "vllm",
                                "image": "vllm:latest",
                                "ready": True,
                                "restartCount": 0,
                                "state": {"running": {}},
                            }
                        ],
                    },
                    "spec": {"nodeName": "worker-1"},
                }
            ]
        }
    )

    async def mock_run_kubectl(cmd, cluster_id, timeout):
        return SimpleNamespace(returncode=0, stdout=k8s_pods_json, stderr="")

    import llm_d_lens.infrastructure.kubernetes as k8s

    monkeypatch.setattr(k8s, "run_kubectl", mock_run_kubectl)

    res = asyncio.run(router.get_execution_pods("exec-123"))
    assert res["execution_id"] == "exec-123"
    assert res["namespace"] == "prism-exec-123"
    assert len(res["pods"]) == 1
    assert res["pods"][0]["name"] == "pod-1"
    assert res["pods"][0]["phase"] == "Running"
    assert res["pods"][0]["ready"] is True
    assert res["pods"][0]["deleting"] is False
    assert res["pods"][0]["status_reason"] == "Running"
    assert res["pods"][0]["pod_ip"] == "10.244.0.5"


@pytest.mark.parametrize(
    ("pod_item", "expected_reason"),
    [
        pytest.param(
            {
                "metadata": {"name": "pod-init-done-creating"},
                "spec": {"initContainers": [{"name": "init-cfg"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [
                        {"name": "init-cfg", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}}
                    ],
                    "containerStatuses": [
                        {"name": "vllm", "ready": False, "state": {"waiting": {"reason": "ContainerCreating"}}}
                    ],
                },
            },
            "ContainerCreating",
            id="finished-init-main-container-creating",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-done-running-not-ready"},
                "spec": {"initContainers": [{"name": "init-cfg"}]},
                "status": {
                    "phase": "Running",
                    "initContainerStatuses": [
                        {"name": "init-cfg", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}}
                    ],
                    "containerStatuses": [{"name": "vllm", "ready": False, "state": {"running": {}}}],
                },
            },
            "Running",
            id="finished-init-main-running-not-ready",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-done-running-ready"},
                "spec": {"initContainers": [{"name": "init-cfg"}]},
                "status": {
                    "phase": "Running",
                    "initContainerStatuses": [
                        {"name": "init-cfg", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}}
                    ],
                    "containerStatuses": [{"name": "vllm", "ready": True, "state": {"running": {}}}],
                },
            },
            "Running",
            id="finished-init-main-running-ready",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-running-first"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [{"name": "init-1", "state": {"running": {}}}],
                },
            },
            "Init:0/1",
            id="init-actively-running-single",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-running-second"},
                "spec": {"initContainers": [{"name": "init-1"}, {"name": "init-2"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [
                        {"name": "init-1", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}},
                        {"name": "init-2", "state": {"running": {}}},
                    ],
                },
            },
            "Init:1/2",
            id="init-first-finished-second-running",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-pod-initializing"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [{"name": "init-1", "state": {"waiting": {"reason": "PodInitializing"}}}],
                },
            },
            "Init:0/1",
            id="init-waiting-pod-initializing",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-image-pull-backoff"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [{"name": "init-1", "state": {"waiting": {"reason": "ImagePullBackOff"}}}],
                },
            },
            "Init:ImagePullBackOff",
            id="init-waiting-image-pull-backoff",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-crash-loop"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [{"name": "init-1", "state": {"waiting": {"reason": "CrashLoopBackOff"}}}],
                },
            },
            "Init:CrashLoopBackOff",
            id="init-waiting-crash-loop-backoff",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-terminated-error"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Failed",
                    "initContainerStatuses": [
                        {"name": "init-1", "state": {"terminated": {"exitCode": 1, "reason": "Error"}}}
                    ],
                },
            },
            "Init:Error",
            id="init-terminated-error",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-terminated-oom"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Failed",
                    "initContainerStatuses": [
                        {"name": "init-1", "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}}}
                    ],
                },
            },
            "Init:OOMKilled",
            id="init-terminated-oomkilled",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-terminated-exitcode"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Failed",
                    "initContainerStatuses": [{"name": "init-1", "state": {"terminated": {"exitCode": 137}}}],
                },
            },
            "Init:ExitCode:137",
            id="init-terminated-no-reason-exitcode",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-init-terminated-signal"},
                "spec": {"initContainers": [{"name": "init-1"}]},
                "status": {
                    "phase": "Failed",
                    "initContainerStatuses": [
                        {"name": "init-1", "state": {"terminated": {"exitCode": 137, "signal": 9}}}
                    ],
                },
            },
            "Init:Signal:9",
            id="init-terminated-signal",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-sidecar-started"},
                "spec": {"initContainers": [{"name": "istio-proxy", "restartPolicy": "Always"}]},
                "status": {
                    "phase": "Running",
                    "initContainerStatuses": [{"name": "istio-proxy", "started": True, "state": {"running": {}}}],
                    "containerStatuses": [{"name": "vllm", "ready": True, "state": {"running": {}}}],
                },
            },
            "Running",
            id="native-sidecar-init-started-main-running",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-sidecar-not-started"},
                "spec": {"initContainers": [{"name": "istio-proxy", "restartPolicy": "Always"}]},
                "status": {
                    "phase": "Pending",
                    "initContainerStatuses": [{"name": "istio-proxy", "started": False, "state": {"running": {}}}],
                },
            },
            "Init:0/1",
            id="native-sidecar-init-not-started",
        ),
        pytest.param(
            {
                "metadata": {"name": "calibration-job-pod"},
                "spec": {},
                "status": {
                    "phase": "Succeeded",
                    "containerStatuses": [
                        {
                            "name": "calibrate",
                            "ready": False,
                            "state": {"terminated": {"exitCode": 0, "reason": "Completed"}},
                        }
                    ],
                },
            },
            "Completed",
            id="job-pod-succeeded-completed",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-deleting", "deletionTimestamp": "2026-09-06T00:05:00Z"},
                "spec": {},
                "status": {
                    "phase": "Running",
                    "containerStatuses": [{"name": "vllm", "ready": True, "state": {"running": {}}}],
                },
            },
            "Terminating",
            id="deleting-pod-terminating",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-deleting-nodelost", "deletionTimestamp": "2026-09-06T00:05:00Z"},
                "spec": {},
                "status": {"phase": "Running", "reason": "NodeLost"},
            },
            "Unknown",
            id="deleting-nodelost-unknown",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-multi-running-and-crashloop"},
                "spec": {},
                "status": {
                    "phase": "Running",
                    "containerStatuses": [
                        {"name": "sidecar", "ready": True, "state": {"running": {}}},
                        {"name": "vllm", "ready": False, "state": {"waiting": {"reason": "CrashLoopBackOff"}}},
                    ],
                },
            },
            "CrashLoopBackOff",
            id="multi-container-running-and-crashloop",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-multi-oom-and-running"},
                "spec": {},
                "status": {
                    "phase": "Running",
                    "containerStatuses": [
                        {"name": "sidecar", "ready": True, "state": {"running": {}}},
                        {
                            "name": "vllm",
                            "ready": False,
                            "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}},
                        },
                    ],
                },
            },
            "OOMKilled",
            id="multi-container-running-and-oomkilled",
        ),
        pytest.param(
            {
                "metadata": {"name": "pod-multi-running-unready-and-completed"},
                "spec": {},
                "status": {
                    "phase": "Running",
                    "containerStatuses": [
                        {
                            "name": "helper",
                            "ready": False,
                            "state": {"terminated": {"exitCode": 0, "reason": "Completed"}},
                        },
                        {"name": "vllm", "ready": False, "state": {"running": {}}},
                    ],
                },
            },
            "Running",
            id="multi-container-running-not-ready-beats-completed",
        ),
    ],
)
def test_derive_pod_status_reason(pod_item, expected_reason):
    assert router._derive_pod_status_reason(pod_item) == expected_reason


def test_get_execution_pods_init_container_and_deleting(monkeypatch):
    mock_context = SimpleNamespace(
        execution_id="exec-init",
        namespace="prism-exec-init",
        cluster_id="cluster-1",
        cluster_session_id=None,
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _id: mock_context)

    k8s_pods_json = json.dumps(
        {
            "items": [
                {
                    "metadata": {
                        "name": "decode-0",
                        "namespace": "prism-exec-init",
                        "creationTimestamp": "2026-09-06T00:00:00Z",
                    },
                    "spec": {"nodeName": "worker-1", "initContainers": [{"name": "init-model"}]},
                    "status": {
                        "phase": "Running",
                        "podIP": "10.244.0.9",
                        "conditions": [{"type": "Ready", "status": "False"}],
                        "initContainerStatuses": [
                            {
                                "name": "init-model",
                                "restartCount": 0,
                                "state": {"terminated": {"exitCode": 0, "reason": "Completed"}},
                            }
                        ],
                        "containerStatuses": [
                            {
                                "name": "vllm",
                                "image": "vllm:latest",
                                "ready": False,
                                "restartCount": 0,
                                "state": {"running": {}},
                            }
                        ],
                    },
                },
                {
                    "metadata": {
                        "name": "decode-1",
                        "namespace": "prism-exec-init",
                        "creationTimestamp": "2026-09-06T00:00:00Z",
                        "deletionTimestamp": "2026-09-06T00:05:00Z",
                    },
                    "spec": {"nodeName": "worker-2"},
                    "status": {
                        "phase": "Running",
                        "conditions": [{"type": "Ready", "status": "False"}],
                        "containerStatuses": [
                            {
                                "name": "vllm",
                                "image": "vllm:latest",
                                "ready": False,
                                "restartCount": 0,
                                "state": {"running": {}},
                            }
                        ],
                    },
                },
            ]
        }
    )

    async def mock_run_kubectl(cmd, cluster_id, timeout):
        return SimpleNamespace(returncode=0, stdout=k8s_pods_json, stderr="")

    import llm_d_lens.infrastructure.kubernetes as k8s

    monkeypatch.setattr(k8s, "run_kubectl", mock_run_kubectl)

    res = asyncio.run(router.get_execution_pods("exec-init"))
    assert len(res["pods"]) == 2
    assert res["pods"][0]["status_reason"] == "Running"
    assert res["pods"][0]["deleting"] is False
    assert res["pods"][1]["status_reason"] == "Terminating"
    assert res["pods"][1]["deleting"] is True


def test_get_execution_pod_logs_returns_logs(monkeypatch):
    mock_context = SimpleNamespace(
        execution_id="exec-123",
        namespace="prism-exec-123",
        cluster_id="cluster-1",
        cluster_session_id=None,
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _id: mock_context)

    async def mock_run_kubectl(cmd, cluster_id, timeout):
        assert "logs" in cmd
        assert "pod-1" in cmd
        return SimpleNamespace(returncode=0, stdout="[INFO] Server started\n", stderr="")

    import llm_d_lens.infrastructure.kubernetes as k8s

    monkeypatch.setattr(k8s, "run_kubectl", mock_run_kubectl)

    res = asyncio.run(router.get_execution_pod_logs("exec-123", "pod-1", tail=100))
    assert res["execution_id"] == "exec-123"
    assert res["pod_name"] == "pod-1"
    assert res["logs"] == "[INFO] Server started"
    assert res["success"] is True


def test_standard_kubernetes_service_requires_model_cache_volume():
    with pytest.raises(ValidationError, match="storage_volume_id"):
        StandardKubernetesServiceRequest(
            model="Qwen/Qwen3-0.6B",
            deployment_name="qwen3-cache",
            cluster_session_id="a" * 36,
            replicas=1,
            tensor_parallel_size=1,
        )


def test_baseline_vllm_renders_model_cache_pvc():
    from llm_d_lens.deploy.providers.baseline_vllm import BaselineVllmAdapter

    resources = BaselineVllmAdapter._resources(
        {
            "accelerator": "intel-xpu",
            "model": "Qwen/Qwen3-0.6B",
            "image": "ghcr.io/llm-d/llm-d-xpu:v0.9.0",
            "replicas": 1,
            "tensor_parallel_size": 1,
            "max_model_len": 4096,
            "mount_path": "",
            "pvc_name": "shared-model-cache",
            "model_source": "auto-cache",
            "environment": {},
            "serving_arguments": {},
            "custom_parameters": [],
        }
    )

    pod_spec = resources[1]["spec"]["template"]["spec"]
    assert pod_spec["volumes"] == [
        {"name": "model-cache", "persistentVolumeClaim": {"claimName": "shared-model-cache"}},
        {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "4Gi"}},
    ]


def test_standard_kubernetes_service_configuration_inherits_backend_proxy(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:911")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:911")
    monkeypatch.setenv("NO_PROXY", "internal.example")
    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-0.6b-20260904",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
    )

    configuration = build_standard_kubernetes_service_configuration(request)

    assert configuration.content["runtime"]["environment"] == {
        "HTTP_PROXY": "http://proxy.example:911",
        "HTTPS_PROXY": "http://proxy.example:911",
        "NO_PROXY": "internal.example,localhost,127.0.0.1,.svc,.cluster.local",
    }


@pytest.mark.asyncio
async def test_deployment_run_scheduling_is_idempotent():
    from llm_d_lens.deploy.application import DeploymentRunManager

    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    class Worker:
        async def execute_run(self, run_id):
            nonlocal calls
            assert run_id == "run-1"
            calls += 1
            started.set()
            await release.wait()

    manager = DeploymentRunManager(store=SimpleNamespace())
    worker = Worker()
    manager._schedule_run("run-1", worker)
    manager._schedule_run("run-1", worker)
    await started.wait()
    assert calls == 1
    release.set()
    await manager._run_tasks["run-1"]


def test_cluster_deployment_source_uses_registered_checkout(monkeypatch, tmp_path):
    from llm_d_lens.deploy import application

    checkout = tmp_path / "llm-d"
    (checkout / "guides").mkdir(parents=True)
    monkeypatch.setattr(
        application.cluster_registry,
        "require_cluster",
        lambda cluster_id: SimpleNamespace(
            id=cluster_id, name="test-cluster", llm_d_repo_path=str(checkout), llm_d_ref="v1.2.3"
        ),
    )

    source = application.cluster_deployment_source(
        SimpleNamespace(server_id="cluster-1"),
        {"kind": "evaluation", "repository": "https://example.com/ignored.git", "branch": "main"},
    )

    assert source == {
        "kind": "evaluation",
        "resolved_repository": str(checkout),
        "ref": "v1.2.3",
        "resolved_from": "cluster-registry",
    }


def test_worker_uses_registered_checkout_for_legacy_cluster_bound_run(monkeypatch):
    from llm_d_lens.deploy import application

    manager = application.DeploymentRunManager(store=SimpleNamespace())
    captured = {}
    monkeypatch.setattr(
        application,
        "cluster_deployment_source",
        lambda session, source: {"resolved_repository": "/checkout/llm-d"},
    )
    monkeypatch.setattr(application, "deployment_runtime_overrides", lambda _session_id: {})
    monkeypatch.setattr(
        manager,
        "_build_worker",
        lambda environment, lifecycle_error=None: captured.update(environment=environment) or SimpleNamespace(),
    )
    # This legacy cluster has no saved proxy config; keep the environment limited
    # to what the run itself supplies.
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cluster_id: {})

    manager._worker(
        SimpleNamespace(
            provenance={
                "cluster_server_id": "cluster-1",
                "cluster_session_id": "session-1",
                "deployment_source": {"kind": "agentic-deployment"},
            }
        )
    )

    assert captured["environment"] == {"LLM_D_ROOT": "/checkout/llm-d"}


def _execution(execution_id: str, status: DeploymentStatus, metadata=None):
    return SimpleNamespace(
        execution_id=execution_id,
        status=status,
        endpoint=(
            SimpleNamespace(url=f"http://{execution_id}.namespace.svc:8000")
            if status == DeploymentStatus.READY
            else None
        ),
        forwarded_endpoint=None,
        namespace="namespace",
        artifact=SimpleNamespace(manifest_ref="vllm/manifest.yaml"),
        provenance={
            "cluster_server_id": "cluster-1",
            "cluster_session_id": "session-1",
            "preserve_deployment": True,
        },
        metadata=metadata,
        created_at=datetime.now(UTC),
        updated_at=None,
    )


def _case(execution_id: str):
    return SimpleNamespace(
        id=f"case-{execution_id}",
        run_id="run-1",
        execution_id=execution_id,
        provider_ref="optimized-baseline",
        status=DeploymentCaseStatus.READY,
        create_request=SimpleNamespace(
            configuration_artifacts=[SimpleNamespace(content='{"model":{"name":"Qwen"}}')],
            deployment_policy=SimpleNamespace(value={"deployment_name": "qwen"}),
        ),
    )


@pytest.mark.asyncio
async def test_list_ready_executions_is_side_effect_free_and_filtered(monkeypatch):
    ready = _execution("execution-ready", DeploymentStatus.READY)
    failed = _execution("execution-failed", DeploymentStatus.FAILED)
    run = SimpleNamespace(
        id="run-1",
        provenance={"cluster_server_id": "cluster-1"},
        cases=[_case(ready.execution_id), _case(failed.execution_id)],
        created_at=datetime.now(UTC),
    )
    store = {ready.execution_id: ready, failed.execution_id: failed}
    monkeypatch.setattr(
        executions,
        "_store",
        SimpleNamespace(list_runs=lambda: [run], get_execution=store.get),
    )

    response = await router.list_executions(
        status=DeploymentStatus.READY,
        cluster_id="cluster-1",
    )

    assert len(response["items"]) == 1
    assert response["items"][0] == {
        "execution_id": "execution-ready",
        "run_id": "run-1",
        "case_id": "case-execution-ready",
        "ownership": "unknown",
        "capabilities": {"connect": False, "update": False, "stop": False, "delete": False},
        "status": "ready",
        "cluster_id": "cluster-1",
        "cluster_session_id": "session-1",
        "namespace": "namespace",
        "namespace_pool": False,
        "namespace_released": None,
        "name": "qwen",
        "display_name": "",
        "description": "",
        "model": "Qwen",
        "backend": "vLLM",
        "guide": "optimized-baseline",
        "endpoint": "http://execution-ready.namespace.svc:8000",
        "forwarded_endpoint": None,
        "replicas": None,
        "tensor_parallel_size": None,
        "image": None,
        "preserve_deployment": True,
        "created_at": ready.created_at.isoformat(),
        "updated_at": None,
        "max_model_len": None,
        "gpu_memory_utilization": None,
        "enable_prefix_caching": None,
        "max_num_seqs": None,
        "max_num_batched_tokens": None,
        "storage_type": None,
        "storage_volume_id": None,
        "mount_path": None,
        "pvc_name": None,
        "failure": None,
        "custom_parameters": [],
        "baseline_endpoint": None,
        "service_ref": None,
        "scale": None,
    }


@pytest.mark.asyncio
async def test_execution_payload_exposes_canonical_run_and_case_links(monkeypatch):
    """Execution links let Web and MCP address the same deployment case."""
    ready = _execution("execution-ready", DeploymentStatus.READY)
    run = SimpleNamespace(
        id="run-1",
        provenance={"cluster_server_id": "cluster-1"},
        cases=[_case(ready.execution_id)],
        created_at=datetime.now(UTC),
    )
    monkeypatch.setattr(
        executions,
        "_store",
        SimpleNamespace(list_runs=lambda: [run], get_execution=lambda _id: ready),
    )

    payload = await router.get_execution("execution-ready")

    assert payload["execution_id"] == "execution-ready"
    assert payload["run_id"] == "run-1"
    assert payload["case_id"] == "case-execution-ready"


@pytest.mark.asyncio
async def test_get_execution_reports_missing_execution(monkeypatch):
    monkeypatch.setattr(
        executions,
        "_store",
        SimpleNamespace(list_runs=lambda: [], get_execution=lambda _id: None),
    )

    with pytest.raises(HTTPException) as error:
        await router.get_execution("absent")

    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_list_executions_rejects_other_cluster(monkeypatch):
    ready = _execution("execution-ready", DeploymentStatus.READY)
    run = SimpleNamespace(
        id="run-1",
        provenance={"cluster_server_id": "cluster-1"},
        cases=[_case(ready.execution_id)],
        created_at=datetime.now(UTC),
    )
    monkeypatch.setattr(
        executions,
        "_store",
        SimpleNamespace(list_runs=lambda: [run], get_execution=lambda _id: ready),
    )

    response = await router.list_executions(cluster_id="cluster-2")

    assert response == {"items": []}


def test_execution_readable_rejects_a_retired_execution_share():
    from uuid import uuid4

    from llm_d_lens.auth.records import RoleRecord, UserRecord, UserRoleBindingRecord
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.role import RoleDao, RolePermissionDao, UserRoleBindingDao
    from llm_d_lens.db.dao.user import UserDao

    suffix = uuid4().hex[:6]
    cluster_id = ClusterDao().create(f"dep-{suffix}", "", "apiVersion: v1\nkind: Config").id
    base_role = RoleDao().create(RoleRecord(name=f"base-{suffix}"))
    RolePermissionDao().set_for_role(base_role.id, {"cluster:cluster:read"})
    share_role = RoleDao().create(RoleRecord(name=f"share-{suffix}"))
    RolePermissionDao().set_for_role(share_role.id, {"deployment:run:read"})
    user = UserDao().create(UserRecord(username=f"dep-{suffix}"))
    UserRoleBindingDao().create(
        UserRoleBindingRecord(user_id=user.id, role_id=base_role.id, scope_type="cluster", scope_cluster_id=cluster_id)
    )
    service = default_service()
    UserRoleBindingDao().create(
        UserRoleBindingRecord(
            user_id=user.id,
            role_id=share_role.id,
            scope_type="resource",
            scope_resource_type="deployment_execution",
            scope_resource_id="exec-x",
            scope_cluster_id=cluster_id,
        )
    )
    principal = service.principal_for(user)
    shared = SimpleNamespace(run_id="run-x", execution_id="exec-x", cluster_id=cluster_id)
    assert not router._execution_readable(principal, shared, None)
    unshared = SimpleNamespace(run_id="run-y", execution_id="exec-y", cluster_id=cluster_id)
    assert not router._execution_readable(principal, unshared, None)


@pytest.mark.asyncio
async def test_start_run_consumes_verified_namespace_for_single_case_only(monkeypatch, tmp_path):
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import application, capabilities
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest
    from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    capabilities.clear_verified_namespaces()
    capabilities.record_verified_namespace(
        "cluster-a",
        "lens-deploy-76",
        agentic_deployment_run_id="agentic-run-9",
    )

    store = JsonDeploymentRunStore(tmp_path)
    manager = application.DeploymentRunManager(store=store)
    monkeypatch.setattr(
        application, "require_active_session", lambda _sid: SimpleNamespace(id="s1", server_id="cluster-a")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda _s, _d: {"resolved_repository": "/tmp/llm-d"})
    monkeypatch.setattr(manager, "_worker", lambda _run: SimpleNamespace())
    monkeypatch.setattr(manager, "_schedule_run", lambda _run_id, _worker: None)

    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    config_content = {"model": {"name": "Qwen/Qwen3-0.6B"}}
    config = DeployableConfiguration(
        type="optimized-baseline",
        format="helm",
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(config_content),
        content=config_content,
    )
    req = DeploymentRunCreateRequest(
        configurations=[config],
        provenance={
            "cluster_session_id": "s1",
            "cluster_server_id": "cluster-a",
            "agentic_deployment_run_id": "agentic-run-9",
        },
    )
    run = await manager.start_run(req)
    assert run.provenance["target_namespace"] == "lens-deploy-76"
    assert run.cases[0].create_request.deployment_policy.value["namespace_policy"] == {"exact": "lens-deploy-76"}

    # Second run with same agentic_deployment_run_id does NOT reuse consumed namespace
    run2 = await manager.start_run(req)
    assert "target_namespace" not in run2.provenance
    assert run2.cases[0].create_request.deployment_policy.value.get("namespace_policy") is None

    # Multi-case run never shares one verified namespace across cases
    capabilities.record_verified_namespace("cluster-a", "lens-deploy-76", agentic_deployment_run_id="agentic-multi")
    multi_req = DeploymentRunCreateRequest(
        configurations=[config, config],
        provenance={
            "cluster_session_id": "s1",
            "cluster_server_id": "cluster-a",
            "agentic_deployment_run_id": "agentic-multi",
        },
    )
    multi_run = await manager.start_run(multi_req)
    assert len(multi_run.cases) == 2
    assert "target_namespace" not in multi_run.provenance


@pytest.mark.asyncio
async def test_topology_and_node_labels_surface_401_and_prometheus_fallback(monkeypatch):
    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy import slice_capacity
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

    monkeypatch.setattr(router, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(router, "current_principal", lambda _r: None)
    monkeypatch.setattr(router, "list_resources", lambda *_a, **_kw: asyncio.sleep(0, result=[]))

    async def fake_prom(_cid):
        return (
            [
                {
                    "metadata": {"name": "node-1", "labels": {"kubernetes.io/hostname": "node-1", "gpu": "xpu"}},
                    "status": {"allocatable": {"cpu": "16"}, "conditions": []},
                    "spec": {},
                }
            ],
            [],
            "prometheus",
        )

    monkeypatch.setattr(slice_capacity, "fetch_cluster_nodes_and_pods", fake_prom, raising=False)
    topo = await router.get_deployment_topology("cluster-a", None)
    assert topo["nodes"][0]["name"] == "node-1"
    labels = await router.list_deployment_node_labels("cluster-a", None)
    assert {"key": "gpu", "value": "xpu"} in labels["items"]

    async def fake_401(_cid):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr(slice_capacity, "fetch_cluster_nodes_and_pods", fake_401, raising=False)
    resp_topo = await router.get_deployment_topology("cluster-a", None)
    assert isinstance(resp_topo, JSONResponse)
    assert resp_topo.status_code == 401
    assert json.loads(resp_topo.body)["code"] == "kubeconfig_unauthorized"

    resp_labels = await router.list_deployment_node_labels("cluster-a", None)
    assert isinstance(resp_labels, JSONResponse)
    assert resp_labels.status_code == 401


@pytest.mark.asyncio
async def test_deployment_permission_routes_delegate_and_map_errors(monkeypatch):
    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy.capabilities import (
        DeploymentBootstrapVerifyRequest,
        DeploymentCapabilityValidationError,
        DeploymentClusterAuthError,
        DeploymentPermissionCheckRequest,
    )

    monkeypatch.setattr(router, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(router, "current_principal", lambda _r: None)
    monkeypatch.setattr(
        router,
        "check_deployment_permissions",
        lambda _body: asyncio.sleep(0, result={"status": "sufficient", "sufficient": True}),
    )
    res = await router.check_deployment_permissions_route(
        DeploymentPermissionCheckRequest(cluster_id="cluster-a", namespace="lens-deploy-74")
    )
    assert res["sufficient"] is True

    async def raise_401(_body, **_kwargs):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr(router, "generate_deployment_bootstrap_script", raise_401)
    resp_401 = await router.generate_deployment_permission_remediation(
        DeploymentPermissionCheckRequest(cluster_id="cluster-a", namespace="lens-deploy-74")
    )
    assert isinstance(resp_401, JSONResponse)
    assert resp_401.status_code == 401

    async def raise_422(_body, **_kwargs):
        raise DeploymentCapabilityValidationError("Protected namespace", code="protected_namespace")

    monkeypatch.setattr(router, "verify_deployment_bootstrap", raise_422)
    resp_422 = await router.verify_deployment_admin_handoff(
        DeploymentBootstrapVerifyRequest(cluster_id="cluster-a", namespace="kube-system")
    )
    assert isinstance(resp_422, JSONResponse)
    assert resp_422.status_code == 422
    assert json.loads(resp_422.body)["code"] == "protected_namespace"


@pytest.mark.asyncio
async def test_router_preserves_401_and_redacts_kubectl_errors(monkeypatch):
    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest
    from llm_d_lens.infrastructure.process import CommandResult

    class _FakeInventoryAuthError(Exception):
        pass

    monkeypatch.setattr(router, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(router, "current_principal", lambda _r: None)
    monkeypatch.setattr(router, "_require_execution_permission", lambda *_a, **_kw: None)
    monkeypatch.setattr(router, "_require_run_permission", lambda *_a, **_kw: None)

    exec_ctx = SimpleNamespace(
        execution_id="exec-401",
        namespace="lens-deploy-60",
        cluster_id="cluster-a",
        run_id="run-1",
        case_id="case-1",
        provenance={"cluster_server_id": "cluster-a"},
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: exec_ctx)
    monkeypatch.setattr(router, "_require_execution", lambda _eid: exec_ctx)

    async def fail_401_run(_eid, **_kw):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr(router, "delete_execution_record", fail_401_run)
    del_resp = await router.delete_execution("exec-401")
    assert isinstance(del_resp, JSONResponse)
    assert del_resp.status_code == 401

    monkeypatch.setattr(router, "verify_execution_cleanup", fail_401_run)
    clean_resp = await router.verify_deployment_execution_cleanup("exec-401")
    assert isinstance(clean_resp, JSONResponse)
    assert clean_resp.status_code == 401

    async def prepare_401(*_a, **_kw):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr("llm_d_lens.deploy.prepared_plans.prepare", prepare_401)
    plan_req = DeploymentRunCreateRequest(
        configurations=[
            DeployableConfiguration(
                type="deployment",
                format="helm-values",
                content={},
                provider_ref="optimized-baseline",
                checksum="abc",
            )
        ],
        provenance={"cluster_server_id": "cluster-a"},
    )
    plan_resp = await router.prepare_deployment_plan(plan_req, None)
    assert isinstance(plan_resp, JSONResponse)
    assert plan_resp.status_code == 401

    fake_run = SimpleNamespace(
        id="run-1",
        provenance={"_prepared_plan_id": "plan-1"},
        cases=[SimpleNamespace(id="case-1")],
    )
    monkeypatch.setattr(router._store, "get_run", lambda _rid: fake_run)
    monkeypatch.setattr("llm_d_lens.db.dao.deployment_plan.DeploymentPlanDao.get", lambda _s, _pid: SimpleNamespace())
    monkeypatch.setattr("llm_d_lens.deploy.prepared_plans.plan_documents", lambda _p, _i: [])

    async def verify_exec_401(*_a, **_kw):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr("llm_d_lens.deploy.runtime_verification.verify_execution", verify_exec_401)
    ver_resp = await router.verify_deployment_execution(
        "exec-401",
        router.RuntimeVerificationRequest(metrics_only=True),
        None,
    )
    assert isinstance(ver_resp, JSONResponse)
    assert ver_resp.status_code == 401

    async def restart_401(*_a, **_kw):
        raise _FakeInventoryAuthError("Unauthorized")

    monkeypatch.setattr(
        "llm_d_lens.deploy.slice_capacity.ClusterInventoryAuthError", _FakeInventoryAuthError, raising=False
    )
    monkeypatch.setattr(
        router.deployment_run_manager, "worker_for_run", lambda _rid: SimpleNamespace(restart_case=restart_401)
    )
    monkeypatch.setattr(router._store, "get_run", lambda _rid: SimpleNamespace(id="run-1", provenance={}))
    restart_resp = await router.restart_case("run-1", "case-1", router.RestartCaseRequest(), None)
    assert isinstance(restart_resp, JSONResponse)
    assert restart_resp.status_code == 401

    # get_execution_pods / get_execution_pod_logs redact tokens & kubeconfig paths and preserve 401
    async def kubectl_leak(*_a, **_kw):
        return CommandResult(
            ("kubectl",),
            1,
            "",
            "error --kubeconfig=/tmp/secret.kubeconfig Bearer secret.tok.123",
        )

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.run_kubectl", kubectl_leak)
    pods_err = await router.get_execution_pods("exec-401")
    assert "secret.kubeconfig" not in pods_err["error"]
    assert "secret.tok.123" not in pods_err["error"]

    logs_err = await router.get_execution_pod_logs("exec-401", "pod-1")
    assert "secret.kubeconfig" not in logs_err["logs"]
    assert "secret.tok.123" not in logs_err["logs"]

    async def kubectl_401(*_a, **_kw):
        return CommandResult(("kubectl",), 1, "", "You must be logged in to the server (Unauthorized)")

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.run_kubectl", kubectl_401)
    pods_401 = await router.get_execution_pods("exec-401")
    assert isinstance(pods_401, JSONResponse)
    assert pods_401.status_code == 401
    logs_401 = await router.get_execution_pod_logs("exec-401", "pod-1")
    assert isinstance(logs_401, JSONResponse)
    assert logs_401.status_code == 401


@pytest.mark.asyncio
async def test_permission_check_records_bootstrapped_namespace_and_start_run_verifies_marker(monkeypatch, tmp_path):
    from llm_d_lens.deploy import application, capabilities, router
    from llm_d_lens.deploy.contracts import (
        DeploymentRunCreateRequest,
        DeploymentStatus,
    )
    from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    capabilities.clear_verified_namespaces()
    monkeypatch.setattr(router, "current_principal", lambda _req: SimpleNamespace(user_id="alice"))
    monkeypatch.setattr(router, "owner_for_create", lambda _p: "alice")
    monkeypatch.setattr(router, "require_cluster_access", lambda *_args: None)

    # 1. Admin cluster where namespace does NOT exist and marker is absent -> does NOT pin static namespace
    async def admin_fresh_check(_body):
        return {
            "status": "sufficient",
            "sufficient": True,
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-62",
            "namespaceExists": False,
            "marker": {"present": False, "status": "missing"},
        }

    monkeypatch.setattr(router, "check_deployment_permissions", admin_fresh_check)
    await router.check_deployment_permissions_route(
        capabilities.DeploymentPermissionCheckRequest(
            cluster_id="cluster-a",
            agentic_deployment_run_id="agentic-admin-1",
            deployment_name="admin-deploy",
        ),
        None,
    )
    assert (
        capabilities.consume_verified_namespace(
            "cluster-a",
            owner_user_id="alice",
            agentic_deployment_run_id="agentic-admin-1",
            deployment_name="admin-deploy",
        )
        is None
    )

    # 2. Bootstrapped namespace (sufficient=True + marker.present=True) -> recorded for start_run()
    async def bootstrapped_check(_body):
        return {
            "status": "sufficient",
            "sufficient": True,
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-64",
            "namespaceExists": True,
            "marker": {"present": True, "status": "completed"},
        }

    monkeypatch.setattr(router, "check_deployment_permissions", bootstrapped_check)
    await router.check_deployment_permissions_route(
        capabilities.DeploymentPermissionCheckRequest(
            cluster_id="cluster-a",
            namespace="lens-deploy-64",
            agentic_deployment_run_id="agentic-nonadmin-1",
            deployment_name="nonadmin-deploy",
        ),
        None,
    )
    assert (
        capabilities.consume_verified_namespace(
            "cluster-a",
            owner_user_id="alice",
            agentic_deployment_run_id="agentic-nonadmin-1",
        )
        == "lens-deploy-64"
    )

    # 2b. Stale marker (clusterId/namespace mismatch) is NEVER recorded even if namespaceExists=True
    async def stale_marker_check(_body):
        return {
            "status": "sufficient",
            "sufficient": True,
            "canCreateNamespaces": False,
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-73",
            "namespaceExists": True,
            "marker": {"present": False, "status": "stale"},
        }

    monkeypatch.setattr(router, "check_deployment_permissions", stale_marker_check)
    await router.check_deployment_permissions_route(
        capabilities.DeploymentPermissionCheckRequest(
            cluster_id="cluster-a",
            namespace="lens-deploy-73",
            agentic_deployment_run_id="agentic-stale-1",
        ),
        None,
    )
    assert (
        capabilities.consume_verified_namespace(
            "cluster-a",
            owner_user_id="alice",
            agentic_deployment_run_id="agentic-stale-1",
        )
        is None
    )

    # 2c. Admin cluster (canCreateNamespaces=True) with existing markerless namespace is NEVER recorded
    async def admin_existing_markerless_check(_body):
        return {
            "status": "sufficient",
            "sufficient": True,
            "canCreateNamespaces": True,
            "clusterId": "cluster-a",
            "namespace": "lens-deploy-69",
            "namespaceExists": True,
            "marker": {"present": False, "status": "missing"},
        }

    monkeypatch.setattr(router, "check_deployment_permissions", admin_existing_markerless_check)
    await router.check_deployment_permissions_route(
        capabilities.DeploymentPermissionCheckRequest(
            cluster_id="cluster-a",
            namespace="lens-deploy-69",
            agentic_deployment_run_id="agentic-admin-hijack-1",
        ),
        None,
    )
    assert (
        capabilities.consume_verified_namespace(
            "cluster-a",
            owner_user_id="alice",
            agentic_deployment_run_id="agentic-admin-hijack-1",
        )
        is None
    )

    # 3. DeploymentRunManager.start_run falls back to explicit target_namespace when bootstrap marker is present on cluster
    store = JsonDeploymentRunStore(tmp_path / "runs")
    manager = application.DeploymentRunManager(store=store)
    monkeypatch.setattr(
        application,
        "require_active_session",
        lambda sid: SimpleNamespace(id=sid, server_id="cluster-a"),
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda _session, _source: {"kind": "agentic"})
    monkeypatch.setattr(manager, "_worker", lambda _run=None: SimpleNamespace())
    monkeypatch.setattr(manager, "_schedule_run", lambda *_args: None)
    monkeypatch.setattr(
        "llm_d_lens.db.dao.deployment_batch.DeploymentBatchDao.set_owner",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "llm_d_lens.cluster.registry.get_cluster",
        lambda _cid: None,
    )
    monkeypatch.setattr(
        "llm_d_lens.cluster.registry.cluster_kubeconfig_namespace",
        lambda _cid: None,
    )

    async def marker_present(cluster_id, namespace, **_kwargs):
        return cluster_id == "cluster-a" and namespace == "lens-deploy-70"

    monkeypatch.setattr(capabilities, "is_bootstrap_marker_present", marker_present)

    config = build_standard_kubernetes_service_configuration(
        StandardKubernetesServiceRequest(
            model="Qwen/Qwen3-0.6B",
            deployment_name="qwen-svc",
            cluster_session_id="a" * 36,
            replicas=1,
            tensor_parallel_size=1,
            storage_volume_id="vol-1",
        )
    )
    created = await manager.start_run(
        DeploymentRunCreateRequest(
            configurations=[config],
            provenance={
                "cluster_session_id": "s-1",
                "deployment_name": "qwen-svc",
                "agentic_deployment_run_id": "agentic-explicit-1",
                "target_namespace": "lens-deploy-70",
            },
        ),
        owner_user_id="alice",
    )
    assert created.provenance["target_namespace"] == "lens-deploy-70"
    assert created.cases[0].create_request.deployment_policy.value["namespace_policy"] == {"exact": "lens-deploy-70"}

    # On a registered cluster a target_namespace without this Lens's pool claim is rejected
    from llm_d_lens.deploy import namespace_pool

    with monkeypatch.context() as scoped:
        scoped.setattr(namespace_pool, "pool_managed", lambda _cid: True)
        with pytest.raises(namespace_pool.NamespaceClaimLostError):
            await manager.start_run(
                DeploymentRunCreateRequest(
                    configurations=[config],
                    provenance={
                        "cluster_session_id": "s-1",
                        "deployment_name": "qwen-admin",
                        "agentic_deployment_run_id": "agentic-explicit-2",
                        "target_namespace": "lens-deploy-75",
                    },
                ),
                owner_user_id="alice",
            )

    # Re-records consumed namespace if active_owner collision raises on same cluster
    capabilities.record_verified_namespace(
        "cluster-a",
        "lens-deploy-68",
        owner_user_id="alice",
        agentic_deployment_run_id="agentic-retry-1",
    )
    same_cluster_exec = SimpleNamespace(
        execution_id="exec-same",
        namespace="lens-deploy-68",
        status=DeploymentStatus.READY,
        provenance={"cluster_server_id": "cluster-a"},
    )
    monkeypatch.setattr(store, "list_executions", lambda: [same_cluster_exec])
    with pytest.raises(ValueError, match="already used by an active deployment"):
        await manager.start_run(
            DeploymentRunCreateRequest(
                configurations=[config],
                provenance={
                    "cluster_session_id": "s-1",
                    "agentic_deployment_run_id": "agentic-retry-1",
                },
            ),
            owner_user_id="alice",
        )
    assert (
        capabilities.consume_verified_namespace(
            "cluster-a",
            owner_user_id="alice",
            agentic_deployment_run_id="agentic-retry-1",
        )
        == "lens-deploy-68"
    )


def test_standard_kubernetes_service_uses_cluster_vllm_image_when_configured(monkeypatch, standard_cluster_hardware):
    captured = {}

    async def start_run(request, **_kwargs):
        captured["request"] = request
        return request

    monkeypatch.setattr(
        "llm_d_lens.cluster.registry.require_cluster",
        lambda _cluster_id: SimpleNamespace(id="cluster-a", vllm_image="registry.internal:5000/org/vllm:cluster"),
    )
    monkeypatch.setattr(router.deployment_run_manager, "start_run", start_run)

    request = StandardKubernetesServiceRequest(
        model="Qwen/Qwen3-0.6B",
        deployment_name="qwen3-standard-custom-img",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        storage_volume_id="storage-model-cache",
    )

    asyncio.run(router.create_standard_kubernetes_service_run(request))

    assert (
        captured["request"].configurations[0].content["runtime"]["image"] == "registry.internal:5000/org/vllm:cluster"
    )
    fallback_cfg = build_standard_kubernetes_service_configuration(
        request,
        accelerator="nvidia",
        cluster_vllm_image=None,
    )
    assert fallback_cfg.content["runtime"]["image"] == runtime_image(accelerator="nvidia")


@pytest.mark.asyncio
async def test_deploy_and_agentic_approve_map_admin_setup_required_to_403_and_allow_retry(monkeypatch):
    import json

    from fastapi.responses import JSONResponse

    from llm_d_lens.agentic import router as agentic_router
    from llm_d_lens.agentic.models import (
        AgenticApprovalRequest,
        AgenticCandidate,
        AgenticDeploymentCreateRequest,
        AgenticDeploymentRun,
        AgenticDeploymentStatus,
    )
    from llm_d_lens.agentic.planner import PlanningFacts
    from llm_d_lens.configuration.plan_models import ConfigurationPlan, DeploymentRequirements
    from llm_d_lens.deploy import capabilities, router
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    report = {
        "status": "admin_required",
        "sufficient": False,
        "clusterId": "cluster-nonadmin",
        "namespace": "lens-deploy-72",
        "adminOperations": [{"id": "deploy.rbac", "step": 2, "title": "Grant RBAC", "executor": "admin"}],
        "missing": [],
    }

    # 1. POST /api/v1/deployments/runs maps DeploymentAdminSetupRequiredError to 403 JSONResponse
    monkeypatch.setattr(router, "_validate_cluster_placement", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(router, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "owner_for_create", lambda _p: "alice")

    async def raise_admin_setup(*_args, **_kwargs):
        raise capabilities.DeploymentAdminSetupRequiredError(report)

    monkeypatch.setattr(router.deployment_run_manager, "start_run", raise_admin_setup)
    config_content = {"model": {"name": "Qwen/Qwen3-0.6B"}}
    cfg = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum=configuration_checksum(config_content),
        content=config_content,
    )
    deploy_req = DeploymentRunCreateRequest(
        configurations=[cfg],
        provenance={"cluster_session_id": "s1", "cluster_server_id": "cluster-nonadmin"},
    )
    deploy_resp = await router.create_run(deploy_req, None)
    assert isinstance(deploy_resp, JSONResponse)
    assert deploy_resp.status_code == 403
    deploy_body = json.loads(deploy_resp.body)
    assert deploy_body["code"] == "deployment_admin_setup_required"
    assert deploy_body["namespace"] == "lens-deploy-72"
    assert deploy_body["adminOperations"] == report["adminOperations"]

    # 2. POST /api/agentic-deployments/{run_id}/approve maps to 403 AND keeps run AWAITING_APPROVAL for retry
    candidate = AgenticCandidate(
        provider_ref="pd-disaggregation",
        replicas=1,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
    )
    agentic_run = AgenticDeploymentRun(
        status=AgenticDeploymentStatus.AWAITING_APPROVAL,
        selected_candidate=candidate,
        request=AgenticDeploymentCreateRequest(
            cluster_session_id="a" * 36,
            deployment_name="pd-deploy",
            model="Qwen/Qwen3-0.6B",
            replicas=1,
            tensor_parallel_size=1,
            storage_volume_id="vol-1",
            planning_facts=PlanningFacts(8, 32, 8),
            requirements=DeploymentRequirements(model="Qwen/Qwen3-0.6B"),
        ),
        configuration_plan=ConfigurationPlan(
            plan_id="plan-1",
            mode="agentic",
            requirements=DeploymentRequirements(model="Qwen/Qwen3-0.6B"),
            configuration={"checksum": "cfg-sum"},
            validation={"status": "resources_checked"},
        ),
    )
    monkeypatch.setattr(agentic_router.service, "get", lambda _rid: agentic_run)
    monkeypatch.setattr(agentic_router, "current_principal", lambda _req: None)
    monkeypatch.setattr(agentic_router, "owner_for_create", lambda _p: "alice")

    attempts = {"count": 0}

    async def fake_approve(*_args, **_kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise capabilities.DeploymentAdminSetupRequiredError(report)
        agentic_run.status = AgenticDeploymentStatus.DEPLOYING
        agentic_run.deployment_run_id = "deploy-run-1"
        return agentic_run

    monkeypatch.setattr(agentic_router.service, "approve", fake_approve)
    approval = AgenticApprovalRequest(
        configuration_checksum="cfg-sum",
        prepared_plan_id="plan-1",
        expected_plan_digest="sha256:digest",
        acknowledge_unknown=True,
    )
    approve_resp = await agentic_router.approve_agentic_deployment(agentic_run.id, None, approval)
    assert isinstance(approve_resp, JSONResponse)
    assert approve_resp.status_code == 403
    approve_body = json.loads(approve_resp.body)
    assert approve_body["code"] == "deployment_admin_setup_required"
    assert approve_body["namespace"] == "lens-deploy-72"
    assert agentic_run.status == AgenticDeploymentStatus.AWAITING_APPROVAL

    retried = await agentic_router.approve_agentic_deployment(agentic_run.id, None, approval)
    assert retried.status == AgenticDeploymentStatus.DEPLOYING
    assert retried.deployment_run_id == "deploy-run-1"

    # 3. AgenticDeploymentService._approve keeps AWAITING_APPROVAL on 403/503/401 recoverable errors
    from llm_d_lens.agentic import service as agentic_service_mod
    from llm_d_lens.agentic import source_plan as source_plan_mod
    from llm_d_lens.agentic.planner import PlannedCandidate

    svc = agentic_service_mod.AgenticDeploymentService()
    planned = PlannedCandidate(
        id=candidate.id,
        provider_ref="pd-disaggregation",
        replicas=1,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        required_gpus=1,
        deployable=True,
        rationale="PD candidate",
    )
    svc_run = agentic_run.model_copy(
        deep=True,
        update={
            "status": AgenticDeploymentStatus.AWAITING_APPROVAL,
            "deployment_run_id": None,
            "candidates": [planned],
            "configuration_plan": ConfigurationPlan(
                plan_id="plan-1",
                mode="agentic",
                requirements=DeploymentRequirements(model="Qwen/Qwen3-0.6B"),
                configuration=cfg.model_dump(mode="json"),
                validation={"status": "resources_checked"},
            ),
        },
    )
    svc._runs[svc_run.id] = svc_run
    monkeypatch.setattr(
        agentic_service_mod, "require_active_session", lambda sid: SimpleNamespace(id=sid, server_id="cluster-nonadmin")
    )
    monkeypatch.setattr(svc, "_validate_model_cache", lambda *_args: asyncio.sleep(0, result=None))
    monkeypatch.setattr(
        agentic_service_mod,
        "resolve_planning_facts",
        lambda *_args, **_kwargs: asyncio.sleep(
            0,
            result=SimpleNamespace(
                facts=PlanningFacts(8, 32, 8),
                cluster_snapshot={"hardware": {}},
            ),
        ),
    )
    monkeypatch.setattr(
        agentic_service_mod.CandidateValidator,
        "validate",
        lambda _self, _facts, _proposals: SimpleNamespace(accepted=[SimpleNamespace(deployable=True)], rejected=[]),
    )
    monkeypatch.setattr(
        agentic_service_mod,
        "evaluate_capacity",
        lambda *_args, **_kwargs: SimpleNamespace(is_deployable=True, rejection_reasons=[]),
    )
    monkeypatch.setattr(agentic_service_mod, "resolve_cluster_vllm_image", lambda _cid: None)
    monkeypatch.setattr(agentic_service_mod, "cluster_accelerator", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        agentic_service_mod,
        "build_agentic_configuration",
        lambda *_args, **_kwargs: cfg.model_copy(deep=True),
    )

    for recoverable_err in (
        capabilities.DeploymentAdminSetupRequiredError(report),
        capabilities.DeploymentCapabilityUnavailableError("SSAR unavailable"),
        capabilities.DeploymentClusterAuthError("401 Unauthorized"),
    ):

        async def fail_reviewed(*_args, _err=recoverable_err, **_kwargs):
            raise _err

        monkeypatch.setattr(source_plan_mod, "reviewed_deployment", fail_reviewed)
        with pytest.raises(type(recoverable_err)):
            await svc.approve(svc_run.id, approval=approval)
        assert svc_run.status == AgenticDeploymentStatus.AWAITING_APPROVAL

    # 4. POST /api/v1/deployments/runs enforces require_cluster_access even without placement.nodeLabel
    from llm_d_lens.core.exceptions import ForbiddenError

    checked_clusters: list[str] = []

    def deny_revoked_cluster(_principal, cid):
        checked_clusters.append(cid)
        if cid == "cluster-revoked":
            raise ForbiddenError("cluster access revoked")

    monkeypatch.setattr(router, "require_cluster_access", deny_revoked_cluster)
    revoked_req = DeploymentRunCreateRequest(
        configurations=[cfg],
        provenance={"cluster_session_id": "s1", "cluster_server_id": "cluster-revoked"},
    )
    with pytest.raises(ForbiddenError, match="cluster access revoked"):
        await router.create_run(revoked_req, None)
    assert checked_clusters == ["cluster-revoked"]


@pytest.mark.asyncio
async def test_list_orphan_namespaces_and_clean_case_map_403_409_and_401(monkeypatch):
    import json

    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy import orphans, router
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError
    from llm_d_lens.deploy.executions import DeploymentCleanupPermissionDenied

    monkeypatch.setattr(router, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "require_cluster_access", lambda _p, _cid: None)

    async def fail_scan_forbidden(_cid):
        raise orphans.OrphanScanPermissionDeniedError("Cluster-wide namespace listing is forbidden (403)")

    monkeypatch.setattr(router, "scan_orphan_namespaces", fail_scan_forbidden)
    resp_403 = await router.list_orphan_namespaces("cluster-a")
    assert isinstance(resp_403, JSONResponse)
    assert resp_403.status_code == 403
    assert json.loads(resp_403.body)["code"] == "orphan_scan_forbidden"

    async def fail_scan_401(_cid):
        raise DeploymentClusterAuthError("401 Unauthorized")

    monkeypatch.setattr(router, "scan_orphan_namespaces", fail_scan_401)
    resp_401 = await router.list_orphan_namespaces("cluster-a")
    assert isinstance(resp_401, JSONResponse)
    assert resp_401.status_code == 401
    assert json.loads(resp_401.body)["code"] == "kubeconfig_unauthorized"

    monkeypatch.setattr(router._store, "get_run", lambda _rid: None)
    handoff_payload = {
        "phase1Completed": True,
        "namespace": "lens-deploy-65",
        "adminCleanup": {"detail": "Admin cleanup needed", "script": "kubectl delete ns lens-deploy-65"},
    }

    class _Worker409:
        async def clean_case(self, _run_id, _case_id, *, preserve_rendered_overlay=False):
            raise DeploymentCleanupPermissionDenied("Admin cleanup needed", payload=handoff_payload)

    monkeypatch.setattr(router.deployment_run_manager, "worker_for_run", lambda _rid: _Worker409())
    case_resp_409 = await router.clean_case("run-1", "case-1", router.CleanCaseRequest())
    assert isinstance(case_resp_409, JSONResponse)
    assert case_resp_409.status_code == 409
    case_body = json.loads(case_resp_409.body)
    assert case_body["code"] == "deployment_cleanup_permission_denied"
    assert case_body["phase1Completed"] is True
    assert case_body["namespace"] == "lens-deploy-65"

    class _Worker401:
        async def clean_case(self, _run_id, _case_id, *, preserve_rendered_overlay=False):
            raise DeploymentClusterAuthError("401 Unauthorized")

    monkeypatch.setattr(router.deployment_run_manager, "worker_for_run", lambda _rid: _Worker401())
    case_resp_401 = await router.clean_case("run-1", "case-1", router.CleanCaseRequest())
    assert isinstance(case_resp_401, JSONResponse)
    assert case_resp_401.status_code == 401
    assert json.loads(case_resp_401.body)["code"] == "kubeconfig_unauthorized"


@pytest.mark.asyncio
async def test_get_execution_pods_403_phase1_cleanup_and_prometheus_fallback(monkeypatch):
    from llm_d_lens.deploy import router, slice_capacity
    from llm_d_lens.infrastructure.process import CommandResult

    async def kubectl_403(*_a, **_kw):
        return CommandResult(("kubectl",), 1, "", 'pods is forbidden: User cannot list resource "pods" (HTTP 403)')

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.run_kubectl", kubectl_403)

    # 1. Phase 1 cleanup completed via context.execution.diagnostics -> clean empty pods, no error
    phase1_diag = SimpleNamespace(value={"cleanup": {"phase1": {"phase1Completed": True}}})
    cleaned_ctx = SimpleNamespace(
        execution_id="exec-cleaned",
        namespace="lens-deploy-66",
        cluster_id="cluster-1",
        cluster_session_id=None,
        execution=SimpleNamespace(diagnostics=phase1_diag),
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: cleaned_ctx)

    async def prom_should_not_run(_cid):
        raise AssertionError("prometheus_inventory_nodes_and_pods should not run after phase1 cleanup")

    monkeypatch.setattr(slice_capacity, "prometheus_inventory_nodes_and_pods", prom_should_not_run)

    res_cleaned = await router.get_execution_pods("exec-cleaned")
    assert res_cleaned == {"execution_id": "exec-cleaned", "namespace": "lens-deploy-66", "pods": []}
    assert "error" not in res_cleaned

    # 2. Phase 1 cleanup completed resolved via _store.get_execution fallback when context lacks .execution
    store_ctx = SimpleNamespace(
        execution_id="exec-cleaned-store",
        namespace="lens-deploy-67",
        cluster_id="cluster-1",
        cluster_session_id=None,
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: store_ctx)
    monkeypatch.setattr(router._store, "get_execution", lambda _eid: SimpleNamespace(diagnostics=phase1_diag))

    res_store_cleaned = await router.get_execution_pods("exec-cleaned-store")
    assert res_store_cleaned == {"execution_id": "exec-cleaned-store", "namespace": "lens-deploy-67", "pods": []}
    assert "error" not in res_store_cleaned

    # 3. Not cleaned + Prometheus succeeds -> filter to context.namespace and map into pod schema
    active_ctx = SimpleNamespace(
        execution_id="exec-active",
        namespace="lens-deploy-61",
        cluster_id="cluster-1",
        cluster_session_id=None,
        execution=SimpleNamespace(diagnostics=None),
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: active_ctx)

    prom_pods = [
        {
            "metadata": {"name": "prometheus-allocated-node-1", "namespace": "default"},
            "spec": {"nodeName": "node-1", "containers": [{"name": "allocated", "resources": {"requests": {}}}]},
            "status": {"phase": "Running"},
        },
        {
            "metadata": {
                "name": "vllm-decode-0",
                "namespace": "lens-deploy-61",
                "labels": {"app": "vllm"},
                "creationTimestamp": "2026-11-27T00:00:00Z",
            },
            "spec": {"nodeName": "node-2"},
            "status": {"phase": "Running", "podIP": "10.0.0.8"},
        },
    ]

    async def prom_ok(_cid):
        return [], prom_pods

    monkeypatch.setattr(slice_capacity, "prometheus_inventory_nodes_and_pods", prom_ok)

    res_prom = await router.get_execution_pods("exec-active")
    assert "error" not in res_prom
    assert res_prom["execution_id"] == "exec-active"
    assert res_prom["namespace"] == "lens-deploy-61"
    assert res_prom["pods"] == [
        {
            "name": "vllm-decode-0",
            "namespace": "lens-deploy-61",
            "labels": {"app": "vllm"},
            "phase": "Running",
            "ready": False,
            "deleting": False,
            "pod_ip": "10.0.0.8",
            "node_name": "node-2",
            "restarts": 0,
            "status_reason": "Running",
            "containers": [],
            "creation_timestamp": "2026-11-27T00:00:00Z",
        }
    ]

    # 4. Prometheus succeeds with only synthetic "default" pods -> fall through to clean RBAC error
    async def prom_default_only(_cid):
        return [], [
            {
                "metadata": {"name": "prometheus-allocated-node-1", "namespace": "default"},
                "spec": {"nodeName": "node-1", "containers": [{"name": "allocated", "resources": {"requests": {}}}]},
                "status": {"phase": "Running"},
            }
        ]

    monkeypatch.setattr(slice_capacity, "prometheus_inventory_nodes_and_pods", prom_default_only)
    res_prom_default_only = await router.get_execution_pods("exec-active")
    assert res_prom_default_only == {
        "execution_id": "exec-active",
        "namespace": "lens-deploy-61",
        "pods": [],
        "error": "Pod status is restricted by cluster RBAC permissions for this namespace.",
    }
    assert "Forbidden" not in res_prom_default_only["error"]
    assert "403" not in res_prom_default_only["error"]

    # 5. Prometheus fails -> clean RBAC error (never raw Forbidden / HTTP 403)
    async def prom_fail(_cid):
        raise slice_capacity.ClusterInventoryForbiddenError("Prometheus inventory unavailable")

    monkeypatch.setattr(slice_capacity, "prometheus_inventory_nodes_and_pods", prom_fail)
    res_rbac_err = await router.get_execution_pods("exec-active")
    assert res_rbac_err == {
        "execution_id": "exec-active",
        "namespace": "lens-deploy-61",
        "pods": [],
        "error": "Pod status is restricted by cluster RBAC permissions for this namespace.",
    }
    assert "Forbidden" not in res_rbac_err["error"]
    assert "403" not in res_rbac_err["error"]

    # 6. Missing cluster_id -> clean RBAC error without calling Prometheus
    no_cluster_ctx = SimpleNamespace(
        execution_id="exec-no-cluster",
        namespace="lens-deploy-71",
        cluster_id=None,
        cluster_session_id=None,
        execution=SimpleNamespace(diagnostics=None),
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: no_cluster_ctx)
    res_no_cluster = await router.get_execution_pods("exec-no-cluster")
    assert res_no_cluster == {
        "execution_id": "exec-no-cluster",
        "namespace": "lens-deploy-71",
        "pods": [],
        "error": "Pod status is restricted by cluster RBAC permissions for this namespace.",
    }


@pytest.mark.asyncio
async def test_get_execution_pod_logs_403_graceful_messages(monkeypatch):
    from llm_d_lens.deploy import router
    from llm_d_lens.infrastructure.process import CommandResult

    async def kubectl_403(*_a, **_kw):
        return CommandResult(("kubectl",), 1, "", "Kubernetes get failed (Forbidden, HTTP 403)")

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.run_kubectl", kubectl_403)

    active_ctx = SimpleNamespace(
        execution_id="exec-active",
        namespace="lens-deploy-61",
        cluster_id="cluster-1",
        cluster_session_id=None,
        execution=SimpleNamespace(diagnostics=None),
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: active_ctx)
    res_rbac = await router.get_execution_pod_logs("exec-active", "pod-1")
    assert res_rbac["success"] is False
    assert "RBAC" in res_rbac["logs"]
    assert "Forbidden" not in res_rbac["logs"]
    assert "403" not in res_rbac["logs"]

    cleaned_ctx = SimpleNamespace(
        execution_id="exec-cleaned",
        namespace="lens-deploy-66",
        cluster_id="cluster-1",
        cluster_session_id=None,
        execution=SimpleNamespace(
            diagnostics=SimpleNamespace(value={"cleanup": {"phase1": {"phase1Completed": True}}})
        ),
    )
    monkeypatch.setattr(router, "find_execution_context", lambda _eid: cleaned_ctx)
    res_cleaned = await router.get_execution_pod_logs("exec-cleaned", "pod-1")
    assert res_cleaned["success"] is False
    assert "cleaned up" in res_cleaned["logs"]
    assert "Forbidden" not in res_cleaned["logs"]
    assert "403" not in res_cleaned["logs"]


def test_map_k8s_pod_item_uses_pod_scheduled_false_reason_when_pending():
    mapped = router._map_k8s_pod_item(
        {
            "metadata": {"name": "vllm-decode-0", "namespace": "ns-1"},
            "spec": {},
            "status": {
                "phase": "Pending",
                "conditions": [
                    {
                        "type": "PodScheduled",
                        "status": "False",
                        "reason": "Unschedulable",
                        "message": "0/4 nodes are available: cannot allocate DRA devices",
                    }
                ],
            },
        }
    )
    assert mapped["phase"] == "Pending"
    assert mapped["status_reason"] == "Unschedulable"


@pytest.mark.asyncio
async def test_start_run_atomically_rejects_duplicate_active_name_including_queued_runs(monkeypatch, tmp_path):
    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.contracts import DeploymentRunCreateRequest
    from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

    store = JsonDeploymentRunStore(tmp_path / "runs")
    manager = application.DeploymentRunManager(store=store)
    monkeypatch.setattr(
        application, "require_active_session", lambda sid: SimpleNamespace(id=sid, server_id="cluster-a")
    )
    monkeypatch.setattr(
        application, "cluster_deployment_source", lambda _session, _src: {"resolved_repository": str(tmp_path)}
    )
    monkeypatch.setattr(manager, "_worker", lambda _run=None: SimpleNamespace())
    monkeypatch.setattr(manager, "_schedule_run", lambda *_args: None)
    monkeypatch.setattr(
        "llm_d_lens.db.dao.deployment_batch.DeploymentBatchDao.set_owner",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr("llm_d_lens.cluster.registry.get_cluster", lambda _cid: None)
    monkeypatch.setattr("llm_d_lens.cluster.registry.cluster_kubeconfig_namespace", lambda _cid: None)

    cfg = build_standard_kubernetes_service_configuration(
        StandardKubernetesServiceRequest(
            model="Qwen/Qwen3-0.6B",
            deployment_name="qwen-dup",
            cluster_session_id="a" * 36,
            replicas=1,
            tensor_parallel_size=1,
            storage_volume_id="vol-1",
        )
    )
    req = DeploymentRunCreateRequest(
        configurations=[cfg],
        provenance={"cluster_session_id": "s-1", "cluster_server_id": "cluster-a", "deployment_name": "qwen-dup"},
    )

    first = await manager.start_run(req)
    assert first.cases[0].execution_id is None  # still queued, no execution yet

    with pytest.raises(application.DuplicateActiveDeploymentNameError) as exc_info:
        await manager.start_run(req.model_copy(deep=True))
    assert exc_info.value.existing_deployment_id == first.id
    assert exc_info.value.existing_status == "queued"

    # router.create_run maps DuplicateActiveDeploymentNameError to structured HTTP 409
    monkeypatch.setattr(router, "deployment_run_manager", manager)
    monkeypatch.setattr(router, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "owner_for_create", lambda _p: None)
    monkeypatch.setattr(router, "require_cluster_access", lambda _p, _cid: None)
    monkeypatch.setattr(router, "_validate_cluster_placement", lambda *_args: asyncio.sleep(0))
    resp = await router.create_run(req.model_copy(deep=True), None)
    assert isinstance(resp, JSONResponse) and resp.status_code == 409
    body = json.loads(resp.body)
    assert body["code"] == "duplicate_deployment_name"
    assert body["existing_deployment_id"] == first.id
    assert body["existing_status"] == "queued"

    # Once the queued case fails/cancels, reusing the name succeeds
    stored = store.get_run(first.id)
    stored.cases[0].status = DeploymentCaseStatus.FAILED
    store.save_run(stored)
    second = await manager.start_run(req.model_copy(deep=True))
    assert second.id != first.id


@pytest.mark.asyncio
async def test_execution_runtime_config_get_dry_run_and_rolling_update(monkeypatch):
    from llm_d_lens.deploy import executions
    from llm_d_lens.deploy.contracts import (
        DeploymentRuntimeConfigUpdateRequest,
        DeploymentStatus,
        EnvVarItem,
        WorkloadRuntimeUpdate,
    )
    from llm_d_lens.infrastructure.process import CommandResult

    live_deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "vllm-decode", "namespace": "ns-edit", "labels": {"llm-d.ai/role": "decode"}},
        "spec": {
            "replicas": 1,
            "template": {
                "metadata": {"labels": {"llm-d.ai/role": "decode"}},
                "spec": {
                    "containers": [
                        {
                            "name": "modelserver",
                            "args": [
                                "--model",
                                "Qwen/Qwen3-8B",
                                "--tensor-parallel-size",
                                "1",
                                "--max-model-len=40960",
                            ],
                            "env": [
                                {"name": "VLLM_LOGGING_LEVEL", "value": "INFO"},
                                {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}},
                            ],
                            "resources": {
                                "limits": {"gpu.intel.com/xe": "1"},
                                "requests": {"gpu.intel.com/xe": "1"},
                            },
                        }
                    ]
                },
            },
        },
    }

    fake_execution = SimpleNamespace(
        id="exec-rt-1",
        status=DeploymentStatus.READY,
        namespace="ns-edit",
        provenance={"cluster_ref": {"id": "cluster-1"}},
    )
    saved_provenance: list[dict] = []
    kubectl_calls: list[list[str]] = []

    class _FakeStore:
        def get_execution(self, eid):
            return fake_execution if eid == "exec-rt-1" else None

        def update_execution_provenance(self, _eid, prov):
            saved_provenance.append(prov)
            fake_execution.provenance = prov

    async def fake_kubectl(args, **_kw):
        kubectl_calls.append(list(args))
        if args[0] == "get":
            return CommandResult(("kubectl",), 0, json.dumps({"items": [live_deployment]}), "")
        if args[0] == "patch":
            return CommandResult(("kubectl",), 0, "deployment.apps/vllm-decode patched", "")
        return CommandResult(("kubectl",), 1, "", "unexpected")

    monkeypatch.setattr(executions, "_get_store", lambda: _FakeStore())
    monkeypatch.setattr(executions, "_execution_manifest_documents", lambda _e: [])
    monkeypatch.setattr(executions, "run_kubectl", fake_kubectl)
    monkeypatch.setattr(
        executions,
        "get_execution_context",
        lambda _eid: SimpleNamespace(api_payload=lambda: {"execution_id": "exec-rt-1", "status": "ready"}),
    )

    cfg = await executions.get_deployment_runtime_config("exec-rt-1")
    assert cfg["source"] == "live"
    assert len(cfg["workloads"]) == 1
    assert cfg["workloads"][0]["tensor_parallel_size"] == 1
    assert cfg["workloads"][0]["env"] == [{"name": "VLLM_LOGGING_LEVEL", "value": "INFO"}]
    assert cfg["workloads"][0]["protected_env_names"] == ["HF_TOKEN"]

    req = DeploymentRuntimeConfigUpdateRequest(
        dry_run=True,
        workloads=[
            WorkloadRuntimeUpdate(
                role="decode",
                replicas=2,
                tensor_parallel_size=2,
                args=["--model", "Qwen/Qwen3-8B", "--tensor-parallel-size", "1", "--max-model-len=16384"],
                env=[EnvVarItem(name="VLLM_LOGGING_LEVEL", value="DEBUG")],
            )
        ],
    )
    preview = await executions.update_deployment_runtime_config("exec-rt-1", req, actor="user-1")
    assert preview["dry_run"] is True
    assert preview["has_changes"] is True
    assert "--- current" in preview["diff"]
    assert "+  replicas: 2" in preview["diff"]
    assert "+    VLLM_LOGGING_LEVEL: DEBUG" in preview["diff"]
    assert not any(call[0] == "patch" for call in kubectl_calls)

    apply_req = req.model_copy(update={"dry_run": False})
    applied = await executions.update_deployment_runtime_config("exec-rt-1", apply_req, actor="user-1")
    assert applied["dry_run"] is False
    assert applied["has_changes"] is True
    patch_calls = [call for call in kubectl_calls if call[0] == "patch"]
    assert len(patch_calls) == 1
    patch_ops = json.loads(patch_calls[0][patch_calls[0].index("--patch") + 1])
    env_op = next(op for op in patch_ops if op["path"].endswith("/env"))
    assert env_op["value"] == [
        {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"},
        {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}},
    ]
    res_op = next(op for op in patch_ops if op["path"].endswith("/resources"))
    assert res_op["value"]["limits"]["gpu.intel.com/xe"] == "2"
    assert saved_provenance and saved_provenance[-1]["runtime_update"]["roles"] == ["decode"]


@pytest.mark.asyncio
async def test_execution_runtime_config_patches_disaggregatedset_lwt_paths(monkeypatch):
    from llm_d_lens.deploy import executions
    from llm_d_lens.deploy.contracts import (
        DeploymentRuntimeConfigUpdateRequest,
        DeploymentStatus,
        EnvVarItem,
        WorkloadRuntimeUpdate,
    )
    from llm_d_lens.infrastructure.process import CommandResult

    disagg = {
        "apiVersion": "leaderworkerset.x-k8s.io/v1alpha1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd-disagg-xpu", "namespace": "ns-pd"},
        "spec": {
            "slices": 1,
            "roles": [
                {
                    "name": "prefill",
                    "spec": {
                        "replicas": 1,
                        "leaderWorkerTemplate": {
                            "size": 1,
                            "workerTemplate": {
                                "spec": {
                                    "containers": [
                                        {
                                            "name": "modelserver",
                                            "args": ["--tensor-parallel-size=2"],
                                            "env": [{"name": "UCX_TLS", "value": "tcp"}],
                                        }
                                    ]
                                }
                            },
                        },
                    },
                }
            ],
        },
    }
    fake_execution = SimpleNamespace(
        id="exec-pd-1",
        status=DeploymentStatus.READY,
        namespace="ns-pd",
        provenance={"cluster_ref": {"id": "cluster-1"}},
    )
    kubectl_calls: list[list[str]] = []

    class _FakeStore:
        def get_execution(self, eid):
            return fake_execution if eid == "exec-pd-1" else None

        def update_execution_provenance(self, _eid, prov):
            fake_execution.provenance = prov

    async def fake_kubectl(args, **_kw):
        kubectl_calls.append(list(args))
        if args[0] == "get" and args[1] == "disaggregatedset":
            return CommandResult(("kubectl",), 0, json.dumps(disagg), "")
        if args[0] == "get":
            return CommandResult(("kubectl",), 0, json.dumps({"items": []}), "")
        if args[0] == "patch":
            return CommandResult(("kubectl",), 0, "disaggregatedset/pd-disagg-xpu patched", "")
        return CommandResult(("kubectl",), 1, "", "unexpected")

    monkeypatch.setattr(executions, "_get_store", lambda: _FakeStore())
    monkeypatch.setattr(executions, "_execution_manifest_documents", lambda _e: [disagg])
    monkeypatch.setattr(executions, "run_kubectl", fake_kubectl)
    monkeypatch.setattr(
        executions,
        "get_execution_context",
        lambda _eid: SimpleNamespace(api_payload=lambda: {"execution_id": "exec-pd-1", "status": "ready"}),
    )

    req = DeploymentRuntimeConfigUpdateRequest(
        dry_run=False,
        workloads=[WorkloadRuntimeUpdate(role="prefill", env=[EnvVarItem(name="UCX_TLS", value="shm,tcp")])],
    )
    applied = await executions.update_deployment_runtime_config("exec-pd-1", req, actor="user-1")
    assert applied["has_changes"] is True
    patch_calls = [call for call in kubectl_calls if call[0] == "patch"]
    assert len(patch_calls) == 1
    ops = json.loads(patch_calls[0][patch_calls[0].index("--patch") + 1])
    paths = [op["path"] for op in ops]
    assert "/spec/roles/0/spec/replicas" in paths
    assert "/spec/roles/0/spec/leaderWorkerTemplate/workerTemplate/spec/containers/0/args" in paths
    assert "/spec/roles/0/spec/leaderWorkerTemplate/workerTemplate/spec/containers/0/env" in paths
