from copy import deepcopy

import pytest
import yaml

from llm_d_lens.deploy import guide_bundle
from llm_d_lens.deploy import guide_planning as guide
from llm_d_lens.deploy import guide_runtime as runtime
from llm_d_lens.deploy import guide_sources as sources


def deployment(name="model", replicas=1, count=1):
    return {
        "kind": "Deployment",
        "metadata": {"name": name},
        "spec": {
            "replicas": replicas,
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "modelserver",
                            "args": ["example/model", f"--tensor-parallel-size={count}"],
                            "resources": {"limits": {"nvidia.com/gpu": count}},
                        }
                    ],
                }
            },
        },
    }


def disaggregated_set():
    return {
        "apiVersion": "disaggregatedset.x-k8s.io/v1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd-disagg", "labels": {"llm-d.ai/guide": "pd-disaggregation"}},
        "spec": {
            "slices": 1,
            "roles": [
                {
                    "name": role,
                    "spec": {
                        "replicas": 1,
                        "leaderWorkerTemplate": {
                            "size": 1,
                            "workerTemplate": {
                                "metadata": {"labels": {"llm-d.ai/role": role}},
                                "spec": {
                                    "containers": [
                                        {
                                            "name": "modelserver",
                                            "args": ["example/model", "--tensor-parallel-size=1"],
                                            "ports": [{"name": "modelserver", "containerPort": 8000}],
                                        }
                                    ],
                                },
                            },
                        },
                    },
                }
                for role in ("prefill", "decode")
            ],
        },
    }


def test_pd_plan_keeps_v1_sidecar_arguments_without_legacy_vllm_port():
    document = disaggregated_set()
    decode = document["spec"]["roles"][1]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
    decode["initContainers"] = [
        {
            "name": "routing-proxy",
            "image": "ghcr.io/llm-d/llm-d-router-disagg-sidecar:v1.0.0",
            "args": ["--port=8000", "--kv-connector=nixlv2", "--secure-serving=false"],
        }
    ]
    plan = guide.plan_documents(
        [document],
        "Qwen/Qwen3-0.6B",
        {"cpu": {"logicalCores": 32}, "memoryGiB": 128, "accelerator": {"count": 8}},
        None,
        {
            "guide": "pd-disaggregation",
            "prefillReplicas": 1,
            "decodeReplicas": 1,
            "prefillTensorParallelSize": 1,
            "decodeTensorParallelSize": 1,
        },
    )

    planned = plan["documents"][0]["spec"]["roles"][1]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
    assert planned["initContainers"][0]["args"] == [
        "--port=8000",
        "--kv-connector=nixlv2",
        "--secure-serving=false",
    ]


def test_disaggregated_set_is_planned_as_native_roles():
    machine = {"cpu": {"logicalCores": 32}, "memoryGiB": 128, "accelerator": {"count": 8}}
    plan = guide.plan_documents(
        [disaggregated_set()],
        "Qwen/Qwen3-0.6B",
        machine,
        None,
        {
            "guide": "pd-disaggregation",
            "prefillReplicas": 2,
            "decodeReplicas": 3,
            "prefillTensorParallelSize": 1,
            "decodeTensorParallelSize": 2,
        },
    )

    assert not plan["validation"]["errors"]
    document = plan["documents"][0]
    assert [role["spec"]["replicas"] for role in document["spec"]["roles"]] == [2, 3]
    assert plan["summary"]["guideReplicas"] == 2
    assert plan["summary"]["plannedReplicas"] == 5

    contract = guide.deployment_contract(plan["documents"], "pd-disaggregation")
    assert contract["readinessDeployments"] == ["pd-disagg"]
    assert contract["endpoint"]["serviceName"] == "pd-disaggregation-modelserver"
    assert any(
        item.get("kind") == "Service" and item["metadata"]["name"] == "pd-disaggregation-modelserver"
        for item in plan["documents"]
    )


def test_variant_normalization_and_parent_rejection():
    paths = [
        "guides/guide/modelserver/gpu/vllm/base/kustomization.yaml",
        "guides/guide/modelserver/gpu/vllm/base/deployment.yaml",
    ]
    selected = guide.select_manifest_paths(paths, "guide", "gpu", "vllm", "/" * 10000 + "base" + "/" * 10000)
    assert selected["selected"] == paths
    assert selected["variant"] == "base"
    with pytest.raises(guide.GuideError, match="invalid"):
        guide.select_manifest_paths(paths, "guide", "gpu", "vllm", "../other")


def test_patch_matches_by_name_without_mutating_source():
    original = deployment()
    documents = [deepcopy(original)]
    errors, warnings = [], []
    applied = guide.apply_custom_patches(
        documents,
        [{"path": "replicas.yaml", "content": "kind: Deployment\nmetadata:\n  name: model\nspec:\n  replicas: 3\n"}],
        errors,
        warnings,
    )
    assert documents[0]["spec"]["replicas"] == 3
    assert original["spec"]["replicas"] == 1
    assert applied == [{"path": "replicas.yaml", "kind": "Deployment", "name": "model", "action": "merged"}]
    assert not errors


def test_ambiguous_patch_does_not_modify_documents():
    documents = [deployment("first"), deployment("second")]
    original = deepcopy(documents)
    errors = []
    assert (
        guide.apply_custom_patches(documents, [{"content": "kind: Deployment\nspec: {replicas: 3}"}], errors, []) == []
    )
    assert "Add metadata.name to disambiguate" in errors[0]
    assert documents == original


def test_capacity_counts_replicas_and_replaces_stale_errors():
    errors = ["Insufficient resources: stale", "other validation"]
    assert guide.validate_manifest_capacity([deployment(replicas=3, count=2)], 4, "available", errors) == 6
    assert len(errors) == 2
    assert "requires 6 accelerators" in errors[1]
    assert "currently available budget is 4" in errors[1]


def test_capacity_includes_restartable_init_and_init_peak():
    document = deployment(count=1)
    document["spec"]["template"]["spec"]["initContainers"] = [
        {"name": "sidecar", "restartPolicy": "Always", "resources": {"limits": {"nvidia.com/gpu": 1}}},
        {"name": "init", "resources": {"limits": {"nvidia.com/gpu": 4}}},
    ]
    errors = []
    assert guide.validate_manifest_capacity([document], 4, "total", errors) == 5
    assert errors


@pytest.mark.parametrize("accelerator", [None, {}, {"devices": None}, {"devices": []}])
def test_hardware_variant_and_runtime_use_registered_profiles(accelerator):
    cluster = {
        "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
        "accelerator": accelerator,
        "runtimeClasses": [{"name": "nvidia", "handler": "nvidia"}],
    }
    assert guide.resolve_accelerator_variant("xpu", cluster) == "gpu"
    assert guide.runtime_class_for_accelerator(cluster, "gpu") == "nvidia"
    assert guide.runtime_class_for_accelerator(cluster, "xpu") is None
    assert (
        guide.resolve_accelerator_variant(
            "xpu", {"allocatable": {"accelerators": {"unknown/gpu": 4}}, "accelerator": accelerator}
        )
        == "xpu"
    )


def test_device_plugin_cluster_without_dra_inventory_keeps_accelerator_resources():
    cluster = sources.cluster_profile(
        {"serverVersion": {"gitVersion": "v1.35.0"}},
        {"items": [{"metadata": {"name": "worker"}, "status": {"allocatable": {"nvidia.com/gpu": "4"}}}]},
    )
    assert cluster["accelerator"] is None
    assert cluster["allocatable"]["accelerators"] == {"nvidia.com/gpu": 4}
    assert guide.resolve_accelerator_variant("xpu", cluster) == "gpu"


def test_shell_model_rewrite_preserves_unmodified_expansions():
    container = {
        "command": ["bash", "-lc"],
        "args": [
            'vllm serve old/model --host "$HOST_IP" --tensor-parallel-size=1 --max-num-seqs=32',
        ],
    }
    runtime.configure_model_server(container, "/model-cache", 4, "new/model", False)
    assert '--host "$HOST_IP"' in container["args"][0]
    assert runtime.runtime_argument(container, "tensor-parallel-size") == "4"
    assert runtime.runtime_argument(container, "served-model-name") == "new/model"


@pytest.mark.parametrize("script", ["vllm serve model; touch /tmp/file", "vllm serve model\necho second"])
def test_compound_shell_commands_are_not_rewritten(script):
    container = {"command": ["bash", "-c"], "args": [script]}
    with pytest.raises(ValueError):
        runtime.configure_model_server(container, "new/model", 2, "new/model", False)


def test_runtime_overrides_preserve_admin_managed_environment():
    with pytest.raises(ValueError, match="must be an array"):
        runtime.runtime_overrides({"customParameters": {}})
    with pytest.raises(ValueError, match="managed by the platform administrator"):
        runtime.runtime_overrides(
            {
                "customParameters": [
                    {"kind": "environment", "target": "both", "name": "HF_TOKEN", "value": "not-a-real-token"},
                ]
            }
        )
    with pytest.raises(ValueError, match="Overlapping"):
        runtime.runtime_overrides(
            {
                "maxModelLen": 4096,
                "customParameters": [
                    {"kind": "argument", "target": "decode", "name": "max-model-len", "value": 8192},
                ],
            }
        )


def test_cpu_cache_connector_and_precise_event_identity():
    import json

    container = {
        "args": [
            "old/model",
            '--kv-transfer-config={"kv_connector":"OffloadingConnector"}',
            '--kv-events-config={"topic":"kv@host:5557@old/model"}',
        ]
    }
    runtime.configure_model_server(container, "new/model", 1, "new/model", True)
    runtime.configure_cpu_cache(container, 2)
    assert json.loads(runtime.runtime_argument(container, "kv-transfer-config"))["kv_connector_extra_config"] == {
        "cpu_bytes_to_use": 2 * 1024**3,
    }
    assert json.loads(runtime.runtime_argument(container, "kv-events-config"))["topic"] == "kv@host:5557@new/model"


def test_full_plan_preserves_explicit_topology_and_validates_budget(monkeypatch):
    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    monkeypatch.delenv("PRISM_K8S_TARGET_NODE", raising=False)
    machine = {"cpu": {"logicalCores": 64}, "memoryGiB": 512, "accelerator": {"count": 2}}
    result = guide.plan_documents(
        [deployment()],
        "example/model",
        machine,
        None,
        {
            "guide": "optimized-baseline",
            "accelerator": "gpu",
            "replicas": 2,
            "tensorParallelSize": 2,
        },
    )
    assert result["summary"]["requestedAccelerators"] == 4
    assert result["summary"]["plannedReplicas"] == 2
    assert result["validation"]["status"] == "invalid"
    assert any("Insufficient resources:" in error for error in result["validation"]["errors"])


def test_full_plan_mounts_cached_pvc_and_keeps_hub_offline(monkeypatch):
    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    machine = {"cpu": {"logicalCores": 64}, "memoryGiB": 512, "accelerator": {"count": 2}}
    result = guide.plan_documents(
        [deployment()],
        "example/model",
        machine,
        None,
        {
            "guide": "optimized-baseline",
            "accelerator": "gpu",
            "replicas": 1,
            "tensorParallelSize": 1,
            "modelSource": "auto-cache",
            "modelPvcClaimName": "cache-pvc",
        },
    )
    pod = result["documents"][0]["spec"]["template"]["spec"]
    assert pod["volumes"] == [{"name": "model-cache", "persistentVolumeClaim": {"claimName": "cache-pvc"}}]
    environment = {entry["name"]: entry.get("value") for entry in pod["containers"][0]["env"]}
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["HF_HOME"] == "/model-cache"
    assert result["validation"]["errors"] == []


def test_catalog_uses_hardware_overlay_templates():
    catalog = sources.catalog_from_paths(
        [
            "guides/optimized-baseline/modelserver/gpu/vllm/base/kustomization.yaml",
            "guides/optimized-baseline/modelserver/gpu/vllm/custom/kustomization.yaml",
            "guides/optimized-baseline/modelserver/unknown/vllm/base/kustomization.yaml",
        ]
    )
    assert catalog == [
        {
            "id": "optimized-baseline",
            "label": "Optimized Baseline",
            "accelerators": [
                {"id": "gpu", "modelServers": [{"id": "vllm", "variants": ["base", "custom"]}]},
            ],
        }
    ]


@pytest.mark.asyncio
async def test_local_source_cannot_escape_allowed_root(monkeypatch, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("kind: Deployment")
    (allowed / "link.yaml").symlink_to(outside)
    monkeypatch.setenv("PRISM_GUIDE_LOCAL_ROOTS", str(allowed))
    with pytest.raises(guide.GuideError, match="allowed root"):
        await sources.load_selected_manifests(None, {"source": {"mode": "local", "path": str(allowed / "link.yaml")}})


@pytest.mark.parametrize("kubernetes_mode", ["disabled", "required"])
@pytest.mark.parametrize("completion", [False, True])
def test_plan_route_emits_validated_bundle_and_preserves_response(monkeypatch, tmp_path, kubernetes_mode, completion):
    from unittest.mock import AsyncMock

    import yaml
    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app
    from llm_d_lens.deploy.providers.deployment_bundle import validate_deployment_bundle

    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    manifest_path = tmp_path / "model.yaml"
    source = deployment()
    if completion:
        source["spec"]["template"]["spec"]["containers"][0]["args"].append("--no-enable-prefix-caching")
    manifest_path.write_text(yaml.safe_dump(source))
    router_root = tmp_path / "guides/optimized-baseline/router"
    router_root.mkdir(parents=True)
    (router_root / "optimized-baseline.values.yaml").write_text("router: {epp: {replicas: 1}}")
    base_root = tmp_path / "guides/recipes/router"
    base_root.mkdir(parents=True)
    (base_root / "base.values.yaml").write_text("router: {}")
    monkeypatch.setenv("PRISM_GUIDE_LOCAL_ROOTS", str(tmp_path))
    monkeypatch.setattr(sources, "command_output", AsyncMock(return_value=""))
    monkeypatch.setattr(
        sources,
        "discover_local_cluster",
        AsyncMock(
            return_value=sources.cluster_profile(
                {"serverVersion": {"gitVersion": "v1.35.0"}},
                {"items": [{"metadata": {"name": "worker"}, "status": {"allocatable": {"nvidia.com/gpu": "4"}}}]},
            )
        ),
    )
    monkeypatch.setattr(
        sources,
        "machine_profile",
        AsyncMock(
            return_value={
                "cpu": {"logicalCores": 64},
                "memoryGiB": 512,
                "accelerator": {"count": 4},
            }
        ),
    )
    response = TestClient(app).post(
        "/api/guide-planning/plan",
        json={
            "optimizationPolicy": {"mode": "manual", "prefixReuse": "yes"} if completion else None,
            "guide": "optimized-baseline",
            "accelerator": "gpu",
            "modelServer": "vllm",
            "model": "example/model",
            "environment": {"kubernetesMode": kubernetes_mode},
            "replicas": 1,
            "tensorParallelSize": 1,
            "source": {"mode": "local", "path": str(manifest_path)},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == ("VERIFIED" if kubernetes_mode == "required" else "PLANNED")
    if kubernetes_mode == "required":
        assert result["clusterProfile"]["accelerator"] is None
        assert result["summary"]["availableAccelerators"] == 4
    assert result["validation"]["errors"] == []
    assert result["plannedDeployment"]["format"] == "yaml"
    if completion:
        assert result["optimizationDecisions"][0]["status"] == "enabled"
        assert "--enable-prefix-caching" in result["plannedDeployment"]["content"]
        assert "--no-enable-prefix-caching" not in result["plannedDeployment"]["content"]
    else:
        assert result["optimizationDecisions"] == []
    assert "total;dur=" in response.headers["server-timing"]
    validate_deployment_bundle(result["deploymentBundle"], "optimized-baseline", result["source"]["commit"])
    if kubernetes_mode == "disabled" and not completion:
        monkeypatch.setattr(
            guide_bundle,
            "build_guide_deployment_bundle",
            AsyncMock(side_effect=ValueError("Prefix routing plugin conflicts with the selected topology.")),
        )
        incompatible = TestClient(app).post(
            "/api/guide-planning/plan",
            json={
                "guide": "optimized-baseline",
                "accelerator": "gpu",
                "modelServer": "vllm",
                "model": "example/model",
                "environment": {"kubernetesMode": "disabled"},
                "replicas": 1,
                "tensorParallelSize": 1,
                "source": {"mode": "local", "path": str(manifest_path)},
            },
        )
        assert incompatible.status_code == 400
        assert incompatible.json()["error"] == "Prefix routing plugin conflicts with the selected topology."


def test_plan_rejects_expired_explicit_session_with_discovery_disabled(monkeypatch):
    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app

    def expired(_session_id):
        raise ValueError("expired")

    monkeypatch.setattr(sources, "require_active_session", expired)
    response = TestClient(app).post(
        "/api/guide-planning/plan",
        json={
            "guide": "optimized-baseline",
            "accelerator": "gpu",
            "modelServer": "vllm",
            "model": "model",
            "clusterSessionId": "expired",
            "environment": {"kubernetesMode": "disabled"},
        },
    )
    assert response.status_code == 409, response.text


@pytest.mark.asyncio
async def test_remote_bundle_falls_back_to_flat_router_path(monkeypatch):
    import httpx

    from llm_d_lens.deploy import guide_bundle

    fetched = []

    async def fetch(url, _accept):
        fetched.append(url)
        if "/single-host/" in url:
            response = httpx.Response(404, request=httpx.Request("GET", url))
            response.raise_for_status()
        return "router: {}"

    monkeypatch.setattr(guide_bundle, "fetch_source", fetch)
    manifest = {"source": {"repository": "example/repository", "commit": "a" * 40}}
    bundle = await guide_bundle.build_guide_deployment_bundle("optimized-baseline", manifest, "model", "gpu")
    assert bundle["sourceCommit"] == "a" * 40
    assert any("/router/optimized-baseline.values.yaml" in url for url in fetched)


@pytest.mark.parametrize(
    ("operation", "loader", "status", "message"),
    [
        ("catalog", "load_guide_paths", 502, "Guide catalog could not be loaded"),
        ("prepare", "load_manifests", 502, "Guide preparation failed; retry when generating configuration"),
        ("plan", "load_selected_manifests", 500, "Guide planning failed"),
    ],
)
def test_guide_internal_errors_are_logged_not_exposed(monkeypatch, caplog, operation, loader, status, message):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app

    detail = "internal traceback /private/guide/config credential-value"
    monkeypatch.setattr(sources, loader, AsyncMock(side_effect=OSError(detail)))
    client = TestClient(app)
    response = (
        client.get("/api/guide-planning/catalog")
        if operation == "catalog"
        else client.post(
            f"/api/guide-planning/{operation}",
            json={
                "guide": "optimized-baseline",
                "accelerator": "gpu",
                "modelServer": "vllm",
                "model": "example/model",
                "environment": {"kubernetesMode": "disabled"},
            },
        )
    )
    assert response.status_code == status
    assert response.json() == {"error": message}
    assert detail not in response.text
    assert detail in caplog.text
    if operation == "plan":
        assert "total;dur=" in response.headers["server-timing"]


def test_guide_validation_keeps_actionable_message_and_status(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app

    monkeypatch.setattr(
        sources,
        "load_selected_manifests",
        AsyncMock(side_effect=guide.GuideError("Remote branch/ref could not be resolved to a commit", 404)),
    )
    response = TestClient(app).post(
        "/api/guide-planning/plan",
        json={
            "guide": "optimized-baseline",
            "accelerator": "gpu",
            "modelServer": "vllm",
            "model": "example/model",
            "environment": {"kubernetesMode": "disabled"},
        },
    )
    assert response.status_code == 404
    assert response.json() == {"error": "Remote branch/ref could not be resolved to a commit"}


def test_patch_parser_exception_is_not_in_validation_errors(monkeypatch, caplog):
    import yaml

    detail = "internal parser detail /private/config credential-value"

    def fail(_content):
        raise yaml.YAMLError(detail)

    monkeypatch.setattr(guide.yaml, "safe_load_all", fail)
    errors = []
    assert guide.apply_custom_patches([deployment()], [{"content": "broken", "path": "patch.yaml"}], errors, []) == []
    assert errors == ["Custom patch patch.yaml could not be parsed as YAML."]
    assert detail in caplog.text


@pytest.mark.parametrize("helper", ["normalize_guide_settings", "runtime_overrides"])
def test_plan_validation_does_not_expose_internal_exceptions(monkeypatch, caplog, helper):
    detail = "internal validation detail /private/config credential-value"

    def fail(*_args):
        raise ValueError(detail)

    monkeypatch.setattr(guide, helper, fail)
    result = guide.plan_documents(
        [deployment()],
        "example/model",
        {"cpu": {"logicalCores": 64}, "memoryGiB": 512, "accelerator": {"count": 2}},
        None,
        {"guide": "optimized-baseline", "accelerator": "gpu"},
    )
    assert result["validation"]["status"] == "invalid"
    assert detail not in str(result)
    assert detail in caplog.text


def test_precise_v1_endpoint_discovery_does_not_need_a_render_pool():
    values = {
        "router": {
            "epp": {
                "pluginsConfigFile": "plugins.yaml",
                "pluginsCustomConfig": {
                    "plugins.yaml": yaml.safe_dump(
                        {
                            "plugins": [
                                {
                                    "type": "token-producer",
                                    "parameters": {"vllm": {"endpointDiscovery": {"attemptTimeout": "2s"}}},
                                }
                            ]
                        }
                    )
                },
            }
        }
    }
    assert guide_bundle._needs_render_service(values) is False


def test_precise_render_url_still_needs_a_render_pool():
    values = {
        "router": {
            "epp": {
                "pluginsConfigFile": "plugins.yaml",
                "pluginsCustomConfig": {
                    "plugins.yaml": yaml.safe_dump(
                        {
                            "plugins": [
                                {
                                    "type": "token-producer",
                                    "parameters": {"vllm": {"url": "http://render:8000"}},
                                }
                            ]
                        }
                    )
                },
            }
        }
    }
    assert guide_bundle._needs_render_service(values) is True


def _recommendation_node(name, labels, devices=2):
    return {
        "metadata": {"name": name, "labels": {"kubernetes.io/hostname": name, **labels}},
        "spec": {},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"cpu": "16", "memory": "64Gi", "pods": "110", "example.com/device": str(devices)},
        },
    }


def _recommendation_workload():
    document = disaggregated_set()
    for role in document["spec"]["roles"]:
        container = role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]
        container["resources"] = {"limits": {"example.com/device": 1}}
    return [document]


def test_capacity_recommendation_prefers_standard_topology_key_over_hostname(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    nodes = [
        _recommendation_node("n1", {"topology.kubernetes.io/zone": "a", "vendor.example/rack": "r1"}),
        _recommendation_node("n2", {"topology.kubernetes.io/zone": "b", "vendor.example/rack": "r1"}),
        _recommendation_node("n3", {"topology.kubernetes.io/zone": "c", "vendor.example/rack": "r2"}, devices=0),
    ]

    async def fake_inventory(cluster_id, resource, namespace=None):
        return {"nodes": nodes, "pods": []}[resource]

    monkeypatch.setattr("llm_d_lens.deploy.slice_capacity.inventory", fake_inventory)
    result = asyncio.run(
        guide._slice_recommendation(_recommendation_workload(), "cluster-1", "example/model", "pd-disaggregation")
    )
    assert result["source"] == "capacity"
    assert result["placementPolicy"] == {"type": "ExclusiveSlice", "topology": "topology.kubernetes.io/zone"}
    assert result["maxSlices"] == 2
    assert "slices" not in result
    assert result["guideDefault"] == {"slices": 1, "placementPolicy": {"type": "None"}}
    keys = [item["key"] for item in result["topologyKeys"]]
    assert keys == ["topology.kubernetes.io/zone", "vendor.example/rack", "kubernetes.io/hostname"]
    zone = result["topologyKeys"][0]
    assert zone["wellKnown"] is True and zone["feasibleDomains"] == 2 and zone["labeledNodes"] == 3
    assert [item["value"] for item in zone["domainDetails"] if item["fitsSlice"]] == ["a", "b"]
    assert result["capacity"]["sliceRequests"]["example.com/device"] == 2
    assert result["capacity"]["acceleratorResources"] == ["example.com/device"]
    assert result["capacity"]["maxSlices"] == {"None": 2}
    assert any("not a reservation" in reason for reason in result["reasons"])


def test_capacity_recommendation_falls_back_to_none_policy_with_packing_count(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    nodes = [_recommendation_node("n1", {}, devices=5)]

    async def fake_inventory(cluster_id, resource, namespace=None):
        return {"nodes": nodes, "pods": []}[resource]

    monkeypatch.setattr("llm_d_lens.deploy.slice_capacity.inventory", fake_inventory)
    result = asyncio.run(
        guide._slice_recommendation(_recommendation_workload(), "cluster-1", "example/model", "pd-disaggregation")
    )
    assert result["source"] == "capacity"
    assert result["placementPolicy"] == {"type": "None"}
    assert result["maxSlices"] == 2
    assert "slices" not in result
    assert [item["key"] for item in result["topologyKeys"]] == ["kubernetes.io/hostname"]


def test_history_is_evidence_and_never_selects_a_slice_count(monkeypatch, tmp_path):
    import asyncio
    import json as json_module

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    workflows = tmp_path / "metadata" / "evaluations" / "workflows"
    workflows.mkdir(parents=True)
    case = {
        "id": "case-1",
        "kind": "guide",
        "status": "succeeded",
        "finished_at": "2026-11-10T00:00:00Z",
        "metrics": {"throughput_tps": 123.5},
        "deployment_configuration": {
            "provider_ref": "pd-disaggregation",
            "content": {
                "model": {"name": "example/model"},
                "disaggregatedSet": {"slices": 2, "placementPolicy": {"type": "ExclusiveSlice", "topology": "zone"}},
                "prefill": {"replicaCount": 1, "tensorParallelSize": 2},
                "decode": {"replicaCount": 2, "tensorParallelSize": 2},
            },
        },
    }
    losing = {
        **case,
        "id": "case-2",
        "metrics": {"throughput_tps": 50},
        "deployment_configuration": {
            **case["deployment_configuration"],
            "content": {**case["deployment_configuration"]["content"], "disaggregatedSet": {"slices": 1}},
        },
    }
    (workflows / "w1.json").write_text(
        json_module.dumps({"id": "w1", "cluster_id": "cluster-1", "cases": [losing, case]}), encoding="utf-8"
    )
    (workflows / "other.json").write_text(
        json_module.dumps({"id": "w2", "cluster_id": "other-cluster", "cases": [case]}), encoding="utf-8"
    )

    async def fake_inventory(cluster_id, resource, namespace=None):
        raise ValueError("inventory should not block history")

    monkeypatch.setattr("llm_d_lens.deploy.slice_capacity.inventory", fake_inventory)
    result = asyncio.run(
        guide._slice_recommendation(_recommendation_workload(), "cluster-1", "Example/Model", "pd-disaggregation")
    )
    assert result["source"] == "unavailable"
    assert "slices" not in result
    assert result["reasons"] == ["Cluster inventory is unavailable"]
    assert [item["caseId"] for item in result["history"]] == ["case-2", "case-1"]
    assert [item["accelerators"] for item in result["history"]] == [6, 12]
    assert result["history"][1]["throughputTps"] == 123.5
    assert {item["evidenceKey"] for item in result["history"]} == {result["history"][0]["evidenceKey"]}


def test_evidence_profile_separates_workload_shape_and_slo_targets():
    shared = {
        "shared_prefix": {
            "num_groups": 4,
            "num_prompts_per_group": 2,
            "system_prompt_len": 100,
            "question_len": 10,
            "output_len": 20,
            "stages": [{"rate": 1, "duration": 10}],
        }
    }
    label, key = guide._evidence_profile(shared, {"ttft_ms": 500})
    assert label == "shared-prefix 4x2, prompt 100+10, output 20"
    faster = {"shared_prefix": {**shared["shared_prefix"], "stages": [{"rate": 8, "duration": 10}]}}
    assert guide._evidence_profile(faster, {"ttft_ms": 500})[1] == key
    assert guide._evidence_profile(shared, {"ttft_ms": 200})[1] != key
    assert guide._evidence_profile({"matrix": [{"isl": 1024, "osl": 128}]}, {})[0] == "matrix ISL/OSL 1024/128"


def test_recommendation_without_cluster_is_explicitly_unavailable(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    result = asyncio.run(guide._slice_recommendation(_recommendation_workload(), "", "", "pd-disaggregation"))
    assert result["source"] == "unavailable"
    assert result["reasons"] == ["No cluster selected; capacity estimation is unavailable"]


@pytest.mark.asyncio
async def test_rdma_defaults_follow_profile_device_class_discovery(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from llm_d_lens.infrastructure import kubernetes

    monkeypatch.setattr(
        sources,
        "all_profiles",
        lambda: [
            SimpleNamespace(upstream_variant="test-accelerator", dranet_device_class="example-rdma"),
            SimpleNamespace(upstream_variant="neutral", dranet_device_class=None),
        ],
    )
    runner = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(ok=True, stdout='{"items":[{"metadata":{"name":"example-rdma"}}]}'))
    )
    monkeypatch.setattr(kubernetes, "scoped_runner", lambda cluster: runner)
    assert await sources.rdma_accelerators("cluster") == ["test-accelerator"]
    runner.run.return_value = SimpleNamespace(ok=True, stdout='{"items":[]}')
    assert await sources.rdma_accelerators("cluster") == []
    runner.run.return_value = SimpleNamespace(ok=False)
    assert await sources.rdma_accelerators("cluster") == []


def _dra_claim_template(name: str, *device_classes: str) -> dict:
    return {
        "apiVersion": "resource.k8s.io/v1",
        "kind": "ResourceClaimTemplate",
        "metadata": {"name": name},
        "spec": {
            "spec": {
                "devices": {
                    "requests": [
                        {"name": f"req-{index}", "exactly": {"deviceClassName": device_class, "count": 1}}
                        for index, device_class in enumerate(device_classes)
                    ]
                }
            }
        },
    }


def test_dra_device_class_verification_contract(monkeypatch):
    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    monkeypatch.delenv("PRISM_K8S_TARGET_NODE", raising=False)
    machine = {"cpu": {"logicalCores": 64}, "memoryGiB": 512, "accelerator": {"count": 4, "memoryGiB": 48}}
    xpu_documents = [
        disaggregated_set(),
        _dra_claim_template("prefill-claim", "gpu.intel.com", "dranet-rdma"),
        _dra_claim_template("decode-claim", "gpu.intel.com", "dranet-rdma"),
    ]
    xpu_requested = {
        "guide": "pd-disaggregation",
        "accelerator": "xpu",
        "prefillReplicas": 1,
        "decodeReplicas": 1,
        "prefillTensorParallelSize": 2,
        "decodeTensorParallelSize": 2,
    }
    base_cluster = {
        "allocatable": {"accelerators": {"gpu.intel.com/i915": 4}},
        "preflightPassed": True,
    }

    unverified = guide.plan_documents(
        deepcopy(xpu_documents),
        "Qwen/Qwen3-0.6B",
        machine,
        {**base_cluster, "deviceClasses": [], "deviceClassesVerified": False},
        xpu_requested,
    )
    assert unverified["validation"]["errors"] == []
    assert unverified["validation"]["status"] == "warnings"
    assert unverified["validation"]["warnings"] == [
        "Could not verify DRA device class gpu.intel.com in the selected cluster "
        "(cluster-scoped DeviceClass read returned 403 Forbidden).",
        "Could not verify DRA device class dranet-rdma in the selected cluster "
        "(cluster-scoped DeviceClass read returned 403 Forbidden).",
    ]
    for template in unverified["documents"][1:]:
        assert template["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] == 2

    verified_missing = guide.plan_documents(
        deepcopy(xpu_documents),
        "Qwen/Qwen3-0.6B",
        machine,
        {**base_cluster, "deviceClasses": [], "deviceClassesVerified": True},
        xpu_requested,
    )
    assert verified_missing["validation"]["status"] == "invalid"
    assert (
        "DRA device class gpu.intel.com is not available in the selected cluster."
        in verified_missing["validation"]["errors"]
    )

    for missing_flag_cluster in (
        {**base_cluster, "deviceClasses": []},
        {**base_cluster, "deviceClasses": [], "deviceClassesVerified": None},
        {**base_cluster, "deviceClasses": None},
    ):
        fail_closed = guide.plan_documents(
            deepcopy(xpu_documents),
            "Qwen/Qwen3-0.6B",
            machine,
            missing_flag_cluster,
            xpu_requested,
        )
        assert fail_closed["validation"]["status"] == "invalid"
        assert (
            "DRA device class gpu.intel.com is not available in the selected cluster."
            in fail_closed["validation"]["errors"]
        )

    verified_present = guide.plan_documents(
        deepcopy(xpu_documents),
        "Qwen/Qwen3-0.6B",
        machine,
        {**base_cluster, "deviceClasses": ["gpu.intel.com", "dranet-rdma"], "deviceClassesVerified": True},
        xpu_requested,
    )
    assert verified_present["validation"]["errors"] == []
    assert verified_present["validation"]["warnings"] == []
    assert verified_present["validation"]["status"] == "valid"

    nvidia_docs = [deployment(), _dra_claim_template("gpu-claim", "gpu.nvidia.com")]
    nvidia_requested = {
        "guide": "optimized-baseline",
        "accelerator": "gpu",
        "replicas": 1,
        "tensorParallelSize": 2,
    }
    nvidia_cluster = {
        "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
        "deviceClasses": [],
        "deviceClassesVerified": False,
        "preflightPassed": True,
    }
    nvidia_unverified = guide.plan_documents(
        nvidia_docs,
        "Qwen/Qwen3-0.6B",
        machine,
        nvidia_cluster,
        nvidia_requested,
    )
    assert nvidia_unverified["validation"]["errors"] == []
    assert nvidia_unverified["validation"]["status"] == "warnings"
    assert nvidia_unverified["validation"]["warnings"] == [
        "Could not verify DRA device class gpu.nvidia.com in the selected cluster "
        "(cluster-scoped DeviceClass read returned 403 Forbidden)."
    ]
    assert nvidia_unverified["documents"][1]["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] == 2


def test_plan_route_required_mode_allows_unverified_dra_device_classes_with_warning(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app

    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    monkeypatch.delenv("PRISM_K8S_TARGET_NODE", raising=False)
    manifest_path = tmp_path / "model.yaml"
    manifest_path.write_text(
        yaml.safe_dump_all(
            [
                deployment(),
                _dra_claim_template("gpu-claim", "gpu.intel.com"),
            ]
        )
    )
    router_root = tmp_path / "guides/optimized-baseline/router"
    router_root.mkdir(parents=True)
    (router_root / "optimized-baseline.values.yaml").write_text("router: {epp: {replicas: 1}}")
    base_root = tmp_path / "guides/recipes/router"
    base_root.mkdir(parents=True)
    (base_root / "base.values.yaml").write_text("router: {}")
    monkeypatch.setenv("PRISM_GUIDE_LOCAL_ROOTS", str(tmp_path))
    monkeypatch.setattr(sources, "command_output", AsyncMock(return_value=""))
    monkeypatch.setattr(
        sources,
        "discover_local_cluster",
        AsyncMock(
            return_value=sources.cluster_profile(
                {"serverVersion": {"gitVersion": "v1.35.0"}},
                {"items": [{"metadata": {"name": "worker"}, "status": {"allocatable": {"gpu.intel.com/i915": "4"}}}]},
                device_classes_verified=False,
            )
        ),
    )
    monkeypatch.setattr(
        sources,
        "machine_profile",
        AsyncMock(
            return_value={
                "cpu": {"logicalCores": 64},
                "memoryGiB": 512,
                "accelerator": {"count": 4, "memoryGiB": 48},
            }
        ),
    )

    response = TestClient(app).post(
        "/api/guide-planning/plan",
        json={
            "guide": "optimized-baseline",
            "accelerator": "xpu",
            "modelServer": "vllm",
            "model": "Qwen/Qwen3-0.6B",
            "environment": {"kubernetesMode": "required"},
            "replicas": 1,
            "tensorParallelSize": 2,
            "source": {"mode": "local", "path": str(manifest_path)},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["validation"]["errors"] == []
    assert result["validation"]["status"] == "warnings"
    assert any("Could not verify DRA device class gpu.intel.com" in w for w in result["validation"]["warnings"])
    assert result["plannedDeployment"]["content"]
    assert result["deploymentBundle"]


def test_cluster_profile_includes_conditions_and_unschedulable():
    profile = sources.cluster_profile(
        {"serverVersion": {"gitVersion": "v1.35.0"}},
        {
            "items": [
                {
                    "metadata": {"name": "n1"},
                    "spec": {"unschedulable": True, "taints": [{"key": "dedicated", "effect": "NoSchedule"}]},
                    "status": {
                        "conditions": [
                            {"type": "Ready", "status": "True"},
                            {"type": "DiskPressure", "status": "True"},
                        ],
                        "allocatable": {"cpu": "8", "memory": "32Gi"},
                    },
                }
            ]
        },
    )
    assert profile["nodes"][0]["unschedulable"] is True
    assert profile["nodes"][0]["conditions"] == [
        {"type": "Ready", "status": "True"},
        {"type": "DiskPressure", "status": "True"},
    ]


def test_plan_documents_merges_static_tolerations_on_worker_and_leader_templates_without_condition_taints():
    lws = {
        "kind": "LeaderWorkerSet",
        "metadata": {"name": "lws-model"},
        "spec": {
            "replicas": 1,
            "leaderWorkerTemplate": {
                "size": 2,
                "leaderTemplate": {
                    "spec": {
                        "containers": [
                            {
                                "name": "modelserver",
                                "args": ["example/model", "--tensor-parallel-size=1"],
                                "resources": {"limits": {"nvidia.com/gpu": 1}},
                            }
                        ]
                    }
                },
                "workerTemplate": {
                    "spec": {
                        "tolerations": [{"key": "user.io/keep", "operator": "Exists", "effect": "NoSchedule"}],
                        "containers": [
                            {
                                "name": "modelserver",
                                "args": ["example/model", "--tensor-parallel-size=1"],
                                "resources": {"limits": {"nvidia.com/gpu": 1}},
                            }
                        ],
                    }
                },
            },
        },
    }
    epp = {
        "kind": "Deployment",
        "metadata": {"name": "epp-proxy"},
        "spec": {"replicas": 1, "template": {"spec": {"containers": [{"name": "epp", "image": "epp:v1"}]}}},
    }
    cluster = sources.cluster_profile(
        {"serverVersion": {"gitVersion": "v1.35.0"}},
        {
            "items": [
                {
                    "metadata": {"name": "cpu-1"},
                    "status": {
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "allocatable": {"cpu": "16", "memory": "64Gi"},
                    },
                },
                {
                    "metadata": {"name": "gpu-pressured"},
                    "spec": {
                        "taints": [
                            {"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"},
                            {"key": "nvidia.com/gpu", "effect": "NoSchedule"},
                        ]
                    },
                    "status": {
                        "conditions": [
                            {"type": "Ready", "status": "True"},
                            {"type": "DiskPressure", "status": "True"},
                        ],
                        "allocatable": {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "4"},
                    },
                },
                {
                    "metadata": {"name": "gpu-healthy"},
                    "spec": {
                        "taints": [
                            {"key": "nvidia.com/gpu", "effect": "NoSchedule"},
                        ]
                    },
                    "status": {
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "allocatable": {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "4"},
                    },
                },
            ]
        },
    )
    machine = {"cpu": {"logicalCores": 32}, "memoryGiB": 128, "accelerator": {"count": 4}}
    plan = guide.plan_documents([lws, epp], "Qwen/Qwen3-0.6B", machine, cluster, {"guide": "optimized-baseline"})

    gpu_tol = {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    planned_lws = plan["documents"][0]
    leader_tols = planned_lws["spec"]["leaderWorkerTemplate"]["leaderTemplate"]["spec"]["tolerations"]
    worker_tols = planned_lws["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["tolerations"]
    assert leader_tols == [gpu_tol]
    assert worker_tols == [
        {"key": "user.io/keep", "operator": "Exists", "effect": "NoSchedule"},
        gpu_tol,
    ]
    # Non-GPU deployment on mixed CPU+GPU cluster does NOT get GPU-only taint toleration
    planned_epp = plan["documents"][1]
    assert "tolerations" not in planned_epp["spec"]["template"]["spec"]

    tol_patches = [p for p in plan["planningPatch"] if p["path"].endswith("/tolerations")]
    assert {p["path"] for p in tol_patches} == {
        "/documents/0/spec/leaderWorkerTemplate/leaderTemplate/spec/tolerations",
        "/documents/0/spec/leaderWorkerTemplate/workerTemplate/spec/tolerations",
    }

    # Second pass when tolerations are already present emits NO new toleration patches.
    replan = guide.plan_documents(
        deepcopy(plan["documents"]), "Qwen/Qwen3-0.6B", machine, cluster, {"guide": "optimized-baseline"}
    )
    assert [p for p in replan["planningPatch"] if p["path"].endswith("/tolerations")] == []


def test_plan_documents_supports_dra_slices_and_cp_plus_gpu_only_workers():
    dra_claim = {
        "apiVersion": "resource.k8s.io/v1",
        "kind": "ResourceClaimTemplate",
        "metadata": {"name": "xpu-claim", "namespace": "default"},
        "spec": {
            "spec": {
                "devices": {
                    "requests": [{"name": "accelerator", "exactly": {"deviceClassName": "gpu.intel.com", "count": 1}}]
                }
            }
        },
    }
    dra_dep = {
        "kind": "Deployment",
        "metadata": {"name": "model-dra"},
        "spec": {
            "replicas": 1,
            "template": {
                "spec": {
                    "resourceClaims": [{"name": "xpu", "resourceClaimTemplateName": "xpu-claim"}],
                    "containers": [
                        {
                            "name": "modelserver",
                            "args": ["example/model", "--tensor-parallel-size=1"],
                            "resources": {"claims": [{"name": "xpu"}]},
                        }
                    ],
                }
            },
        },
    }
    epp = {
        "kind": "Deployment",
        "metadata": {"name": "epp-proxy"},
        "spec": {"replicas": 1, "template": {"spec": {"containers": [{"name": "epp", "image": "epp:v1"}]}}},
    }
    cluster = sources.cluster_profile(
        {"serverVersion": {"gitVersion": "v1.35.0"}},
        {
            "items": [
                {
                    "metadata": {"name": "cp-1"},
                    "spec": {"taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}]},
                    "status": {
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "allocatable": {"cpu": "8", "memory": "32Gi"},
                    },
                },
                {
                    "metadata": {
                        "name": "xpu-1",
                        "labels": {"intel.feature.node.kubernetes.io/gpu": "true"},
                    },
                    "spec": {"taints": [{"key": "intel.com/gpu", "effect": "NoSchedule"}]},
                    "status": {
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "allocatable": {"cpu": "32", "memory": "128Gi"},
                    },
                },
            ]
        },
        device_classes={"items": [{"metadata": {"name": "gpu.intel.com"}}]},
        resource_slices={
            "items": [
                {
                    "metadata": {"name": "xpu-1-slice"},
                    "spec": {
                        "nodeName": "xpu-1",
                        "driver": "gpu.intel.com",
                        "devices": [{"name": "card0", "capacity": {"memory": {"value": "48Gi"}}}],
                    },
                }
            ]
        },
    )
    machine = {"cpu": {"logicalCores": 32}, "memoryGiB": 128, "accelerator": {"count": 1, "memoryGiB": 48}}
    plan = guide.plan_documents(
        [dra_claim, dra_dep, epp],
        "Qwen/Qwen3-0.6B",
        machine,
        cluster,
        {"guide": "optimized-baseline", "accelerator": "xpu"},
    )
    intel_tol = {"key": "intel.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    assert plan["documents"][1]["spec"]["template"]["spec"]["tolerations"] == [intel_tol]
    assert plan["documents"][2]["spec"]["template"]["spec"]["tolerations"] == [intel_tol]


def test_runtime_class_for_accelerator_and_plan_documents_restricted_403(monkeypatch):
    monkeypatch.delenv("PRISM_GPU_PCI_ALLOWLIST", raising=False)
    monkeypatch.delenv("PRISM_K8S_TARGET_NODE", raising=False)

    # Unrestricted with RuntimeClass/nvidia -> "nvidia"
    assert (
        guide.runtime_class_for_accelerator(
            {
                "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
                "runtimeClasses": [{"name": "nvidia", "handler": "nvidia"}],
                "runtimeClassesVerified": True,
            },
            "gpu",
        )
        == "nvidia"
    )
    # Unrestricted without RuntimeClass/nvidia -> None
    for verified_flag in (True, None):
        cluster_no_rc = {
            "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
            "runtimeClasses": [],
            **({"runtimeClassesVerified": verified_flag} if verified_flag is not None else {}),
        }
        assert guide.runtime_class_for_accelerator(cluster_no_rc, "gpu") is None

    # 403 restricted: nvidia extended-resource -> "nvidia"; nvidia DRA -> None; intel-xpu -> None
    assert (
        guide.runtime_class_for_accelerator(
            {
                "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
                "runtimeClasses": [],
                "runtimeClassesVerified": False,
            },
            "gpu",
        )
        == "nvidia"
    )
    assert (
        guide.runtime_class_for_accelerator(
            {
                "allocatable": {"accelerators": {}},
                "accelerator": {"vendor": "nvidia", "source": "kubernetes-dra"},
                "runtimeClasses": [],
                "runtimeClassesVerified": False,
            },
            "gpu",
        )
        is None
    )
    for xpu_cluster in (
        {
            "allocatable": {"accelerators": {"gpu.intel.com/i915": 4}},
            "runtimeClasses": [],
            "runtimeClassesVerified": False,
        },
        {
            "allocatable": {"accelerators": {}},
            "accelerator": {"vendor": "intel", "source": "kubernetes-dra"},
            "runtimeClasses": [],
            "runtimeClassesVerified": False,
        },
    ):
        assert guide.runtime_class_for_accelerator(xpu_cluster, "xpu") is None

    # plan_documents applies nvidia runtimeClassName with warning on 403, and skips on unrestricted without nvidia
    machine = {"cpu": {"logicalCores": 64}, "memoryGiB": 512, "accelerator": {"count": 4, "memoryGiB": 80}}
    requested = {"guide": "optimized-baseline", "accelerator": "gpu", "replicas": 1, "tensorParallelSize": 2}
    restricted_plan = guide.plan_documents(
        [deployment()],
        "Qwen/Qwen3-0.6B",
        machine,
        {
            "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
            "runtimeClasses": [],
            "runtimeClassesVerified": False,
            "preflightPassed": True,
        },
        requested,
    )
    assert restricted_plan["documents"][0]["spec"]["template"]["spec"]["runtimeClassName"] == "nvidia"
    assert any(
        p["path"].endswith("/runtimeClassName") and p["value"] == "nvidia" for p in restricted_plan["planningPatch"]
    )
    assert restricted_plan["validation"]["status"] == "warnings"
    assert any("RuntimeClass" in w and "403 Forbidden" in w for w in restricted_plan["validation"]["warnings"])

    unrestricted_empty_plan = guide.plan_documents(
        [deployment()],
        "Qwen/Qwen3-0.6B",
        machine,
        {
            "allocatable": {"accelerators": {"nvidia.com/gpu": 4}},
            "runtimeClasses": [],
            "runtimeClassesVerified": True,
            "preflightPassed": True,
        },
        requested,
    )
    assert "runtimeClassName" not in unrestricted_empty_plan["documents"][0]["spec"]["template"]["spec"]
    assert not any("RuntimeClass" in w for w in unrestricted_empty_plan["validation"]["warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rc_result,expected_verified,expected_classes",
    [
        (
            {"ok": True, "stdout": '{"items": [{"metadata": {"name": "nvidia"}, "handler": "nvidia"}]}', "stderr": ""},
            True,
            [{"name": "nvidia", "handler": "nvidia"}],
        ),
        (
            {"ok": True, "stdout": '{"items": []}', "stderr": ""},
            True,
            [],
        ),
        (
            {
                "ok": False,
                "stdout": "",
                "stderr": "Error from server (Forbidden): runtimeclasses.node.k8s.io is forbidden",
            },
            False,
            [],
        ),
    ],
)
async def test_discover_local_cluster_sets_runtime_classes_verified(
    monkeypatch, rc_result, expected_verified, expected_classes
):
    import json
    from types import SimpleNamespace

    async def fake_kubectl(argv, **_kwargs):
        if argv[0] == "version":
            return SimpleNamespace(ok=True, stdout='{"serverVersion": {"gitVersion": "v1.35.0"}}', stderr="")
        if argv[:2] == ["get", "nodes"]:
            return SimpleNamespace(
                ok=True,
                stdout=json.dumps({"items": [{"metadata": {"name": "w1"}, "status": {"allocatable": {"cpu": "8"}}}]}),
                stderr="",
            )
        if argv[:2] == ["get", "runtimeclasses.node.k8s.io"]:
            return SimpleNamespace(**rc_result)
        return SimpleNamespace(ok=True, stdout='{"items": []}', stderr="")

    monkeypatch.setattr(sources, "run_kubectl", fake_kubectl)
    profile = await sources.discover_local_cluster(None)
    assert profile is not None
    assert profile["runtimeClassesVerified"] is expected_verified
    assert profile["runtimeClasses"] == expected_classes
