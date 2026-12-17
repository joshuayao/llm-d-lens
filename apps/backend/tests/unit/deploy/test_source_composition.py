import asyncio
import json
import re
import tarfile
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from llm_d_lens.deploy import source_catalog as catalog_module
from llm_d_lens.deploy import source_composition as composition
from llm_d_lens.deploy.guide_planning import GuideError, source_response
from llm_d_lens.infrastructure.process import shell


def workload(args=None, *, name="engine", role="serving", replicas=1):
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": "cache"},
        "spec": {
            "replicas": replicas,
            "template": {
                "metadata": {"labels": {"llm-d.ai/role": role}},
                "spec": {
                    "containers": [
                        {
                            "name": "modelserver",
                            "image": "engine:pinned",
                            "command": ["vllm", "serve"],
                            "args": ["original/model", *(args or [])],
                        }
                    ]
                },
            },
        },
    }


BINDING = {
    "model": "example/model",
    "revision": "pinned",
    "storageVolumeId": "volume",
    "namespace": "cache",
    "volumeSource": {"nfs": {"server": "nfs.example.com", "path": "/exports"}},
    "pvcName": "weights",
}


def test_single_node_disaggregated_roles_preserve_controller_and_use_requested_sizing():
    roles = []
    for name in ("prefill", "decode"):
        template = workload(role=name)["spec"]["template"]
        template["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": 8}}
        roles.append(
            {
                "name": name,
                "spec": {
                    "replicas": 1,
                    "leaderWorkerTemplate": {
                        "size": 1,
                        "workerTemplate": template,
                    },
                },
            }
        )
    parsed = [{"kind": "DisaggregatedSet", "metadata": {"name": "pd"}, "spec": {"slices": 1, "roles": roles}}]
    runtime = {"profileId": "nvidia", "tp": 2, "replicas": 3, "prefillTp": 1, "prefillReplicas": 2}
    composition.apply_runtime(parsed, runtime, "example/model")
    assert parsed[0]["kind"] == "DisaggregatedSet"
    assert [role["spec"]["replicas"] for role in roles] == [2, 3]
    assert [
        role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]["resources"]["limits"][
            "nvidia.com/gpu"
        ]
        for role in roles
    ] == [1, 2]
    roles[0]["spec"]["leaderWorkerTemplate"]["size"] = 2
    with pytest.raises(GuideError, match="single-node"):
        composition.apply_runtime(parsed, runtime, "example/model")


def test_shared_definition_and_scalar_validation():
    assert len(catalog_module.DEFINITION["items"]) == 40
    original = [{"value": 1, "nested": {"text": "old"}, "flag": True}]
    assert (
        composition.scalar_edits(original, [{"path": [0, "nested", "text"], "value": "new"}])[0]["nested"]["text"]
        == "new"
    )
    assert original[0]["nested"]["text"] == "old"
    for edit in [
        {"path": [-1, "value"], "value": 2},
        {"path": [0, "missing"], "value": 2},
        {"path": [0, "flag"], "value": 1},
        {"path": [0, "__proto__"], "value": 1},
    ]:
        with pytest.raises(GuideError):
            composition.scalar_edits(original, [edit])


def dra_workloads():
    parsed = []
    for role in ("prefill", "decode"):
        document = workload(name=role, role=role)
        pod = document["spec"]["template"]["spec"]
        pod["resourceClaims"] = [{"name": "devices", "resourceClaimTemplateName": f"{role}-devices"}]
        pod["containers"][0]["resources"] = {"claims": [{"name": "devices"}]}
        parsed.extend(
            [
                document,
                {
                    "apiVersion": "resource.k8s.io/v1",
                    "kind": "ResourceClaimTemplate",
                    "metadata": {"name": f"{role}-devices", "namespace": "cache"},
                    "spec": {
                        "spec": {
                            "devices": {
                                "requests": [
                                    {
                                        "name": "accelerator",
                                        "exactly": {"deviceClassName": "gpu.intel.com", "count": 1},
                                    },
                                    {"name": "nic", "exactly": {"deviceClassName": "dranet-rdma", "count": 2}},
                                ]
                            }
                        }
                    },
                },
            ]
        )
    return parsed


def test_pd_dra_sizing_preserves_source_transport_roles():
    parsed = dra_workloads()
    transports = []
    for document, role in zip((parsed[0], parsed[2]), ("kv_producer", "kv_consumer"), strict=True):
        connector = {"kv_connector": "NixlConnector", "kv_role": role, "engine_id": document["metadata"]["name"]}
        document["spec"]["template"]["spec"]["containers"][0]["args"].extend(
            ["--kv-transfer-config", json.dumps(connector)]
        )
        transports.append(connector)
    composition.apply_runtime(
        parsed,
        {"profileId": "intel-xpu", "tp": 2, "replicas": 1, "prefillTp": 1, "prefillReplicas": 1},
        "test/model",
    )
    for document, original in zip((parsed[0], parsed[2]), transports, strict=True):
        pod = document["spec"]["template"]["spec"]
        args = pod["containers"][0]["args"]
        assert json.loads(args[args.index("--kv-transfer-config") + 1]) == original
        assert not pod.get("initContainers")
    assert composition.accelerator_demand(parsed)[0] == {"dra:intel-xpu": 3}


def test_dra_runtime_sizes_each_role_and_counts_replicas_and_autoscaling():
    parsed = dra_workloads()
    composition.apply_runtime(
        parsed,
        {
            "profileId": "intel-xpu",
            "tp": 2,
            "replicas": 2,
            "prefillTp": 1,
            "prefillReplicas": 1,
        },
        "test/model",
    )
    assert parsed[1]["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] == 1
    assert parsed[3]["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] == 2
    assert parsed[3]["spec"]["spec"]["devices"]["requests"][1]["exactly"]["count"] == 2
    assert composition.accelerator_demand(parsed)[0] == {"dra:intel-xpu": 5}
    parsed.append(
        {
            "kind": "HorizontalPodAutoscaler",
            "metadata": {"name": "scale-decode", "namespace": "cache"},
            "spec": {
                "scaleTargetRef": {"kind": "Deployment", "name": "decode"},
                "maxReplicas": 3,
            },
        }
    )
    assert composition.accelerator_demand(parsed)[0] == {"dra:intel-xpu": 7}
    assert {"kind": "DeviceClass", "name": "gpu.intel.com", "namespace": None} in composition.resource_references(
        parsed
    )


@pytest.mark.parametrize("change", ["external", "missing", "all", "alternatives", "zero", "shared", "unconsumed"])
def test_dra_ambiguous_or_external_allocation_stays_blocked(change):
    parsed = dra_workloads()
    reference = parsed[2]["spec"]["template"]["spec"]["resourceClaims"][0]
    request = parsed[3]["spec"]["spec"]["devices"]["requests"][0]
    if change == "external":
        reference["resourceClaimName"] = reference.pop("resourceClaimTemplateName")
    elif change == "missing":
        reference["resourceClaimTemplateName"] = "absent"
    elif change == "all":
        request["exactly"]["allocationMode"] = "All"
    elif change == "alternatives":
        request["firstAvailable"] = [request.pop("exactly")]
    elif change == "zero":
        request["exactly"]["count"] = 0
    elif change == "unconsumed":
        parsed[2]["spec"]["template"]["spec"]["containers"][0]["resources"]["claims"] = []
    else:
        reference["resourceClaimTemplateName"] = "prefill-devices"
    with pytest.raises(GuideError, match="DRA"):
        composition.apply_runtime(
            parsed,
            {
                "profileId": "intel-xpu",
                "tp": 2,
                "replicas": 1,
                "prefillTp": 1,
                "prefillReplicas": 1,
            },
            "test/model",
        )


def test_dra_budget_and_live_usable_inventory_are_both_enforced(monkeypatch):
    parsed = dra_workloads()
    body = {"clusterId": "fixture", "clusterSessionId": "session", "deploymentIntent": {"maxDevices": 2}}
    hardware = {"usableGpuCount": 2, "accelerators": [{"id": "intel-xpu", "gpuCount": 4}]}
    commands = []

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def overview(_):
        return {"hardware": hardware}

    async def kubectl(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    monkeypatch.setattr("llm_d_lens.cluster.registry.require_cluster", lambda _: SimpleNamespace(id="fixture"))
    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)
    result = asyncio.run(composition.check_target(None, body, parsed))
    assert result["demand"] == {"dra:intel-xpu": 2}
    assert result["available"]["dra:intel-xpu"] == 2
    assert ["get", "DeviceClass", "gpu.intel.com", "-o", "name"] in commands
    hardware["usableGpuCount"] = 1
    with pytest.raises(GuideError, match="only 1 currently available"):
        asyncio.run(composition.check_target(None, body, parsed))
    body["deploymentIntent"]["maxDevices"] = 1
    with pytest.raises(GuideError, match="above the budget"):
        asyncio.run(composition.check_target(None, body, parsed))
    body["deploymentIntent"]["maxDevices"] = 2
    hardware["accelerators"].append({"id": "different-profile", "gpuCount": 1})
    with pytest.raises(GuideError, match="unambiguous"):
        asyncio.run(composition.check_target(None, body, parsed))


def test_selected_node_capacity_is_checked_instead_of_cluster_total(monkeypatch):
    parsed = [workload(replicas=2)]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": 1}}
    parsed = composition.apply_reviewed_placement(
        parsed, {"podPlacement": "same-node", "nodeLabel": {"key": "pool", "value": "selected"}}
    )
    nodes = [
        {
            "metadata": {"name": name, "labels": {"pool": name}},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"nvidia.com/gpu": str(count), "pods": "110"},
            },
        }
        for name, count in (("selected", 1), ("other", 8))
    ]

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl(args, **kwargs):
        return SimpleNamespace(ok=True, stdout=json.dumps({"items": nodes if args[1] == "nodes" else []}))

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    body = {"clusterId": "fixture", "clusterSessionId": "session"}
    with pytest.raises(GuideError, match="Placement validation failed"):
        asyncio.run(composition.check_target(None, body, parsed))
    nodes[0]["status"]["allocatable"]["nvidia.com/gpu"] = "2"
    assert asyncio.run(composition.check_target(None, body, parsed))["demand"] == {"nvidia.com/gpu": 2}


def test_catalog_keeps_all_definitions_and_new_source_guides_visible():
    catalog = catalog_module.optimization_catalog(
        [{"id": "models/new-model", "title": "New model recipe", "support": {}}], "a" * 40
    )
    items = {item["id"]: item for item in catalog["items"]}
    assert {row[0] for row in catalog_module.DEFINITION["items"]} <= items.keys()
    assert items["guide:models/new-model"]["stage"] == "decode"
    assert items["guide:models/new-model"]["present"] is True
    assert items["affinity"]["guide"] != items["index"]["guide"]
    assert items["shared-cache"]["generation"] == "requires-adapter"
    assert items["transfer"]["present"] is False


@pytest.mark.parametrize(
    "flag",
    [
        "--tensor-parallel-size=-2",
        "--max-num-seqs=0",
        "--gpu-memory-utilization=-2",
        "--gpu-memory-utilization=nan",
        "--max-model-len=1.5",
    ],
)
def test_invalid_engine_parameters_are_rejected(flag):
    with pytest.raises(GuideError):
        composition.validate_engine_parameters([workload([flag])])


def test_model_binding_is_idempotent_and_preserves_user_resources():
    parsed = [workload(["--tensor-parallel-size=2"])]
    parsed.append(
        {
            "apiVersion": "apiextensions.k8s.io/v1",
            "kind": "CustomResourceDefinition",
            "metadata": {"name": "examples.test"},
            "spec": {"properties": {"name": {"type": "string"}}},
        }
    )
    composition.bind_model(parsed, BINDING)
    once = deepcopy(parsed)
    composition.bind_model(parsed, BINDING)
    assert parsed == once
    pod = parsed[0]["spec"]["template"]["spec"]
    assert len(pod["volumes"]) == 1
    assert pod["volumes"][0] == {
        "name": "lens-model-cache",
        **BINDING["volumeSource"],
    }
    assert pod["containers"][0]["args"][0] == "example/model"
    assert "--revision=pinned" in pod["containers"][0]["args"]
    assert pod["containers"][0]["volumeMounts"] == [
        {"name": "lens-model-cache", "mountPath": "/model-cache", "readOnly": True}
    ]
    pod["containers"][0]["volumeMounts"][0]["readOnly"] = False
    with pytest.raises(GuideError, match="Conflicting"):
        composition.bind_model(parsed, BINDING)


def test_bind_model_replaces_matching_legacy_pvc_and_rejects_other_claims():
    parsed = [workload()]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["volumes"] = [
        {
            "name": "lens-model-cache",
            "persistentVolumeClaim": {"claimName": BINDING["pvcName"]},
        }
    ]
    pod["containers"][0]["volumeMounts"] = [{"name": "lens-model-cache", "mountPath": "/model-cache", "readOnly": True}]
    composition.bind_model(parsed, BINDING)
    assert pod["volumes"] == [{"name": "lens-model-cache", **BINDING["volumeSource"]}]

    legacy = [workload()]
    legacy_pod = legacy[0]["spec"]["template"]["spec"]
    legacy_pod["volumes"] = [
        {
            "name": "lens-model-cache",
            "persistentVolumeClaim": {"claimName": "another-claim"},
        }
    ]
    with pytest.raises(GuideError, match="Conflicting lens-model-cache volume"):
        composition.bind_model(legacy, BINDING)

    unresolved = [workload()]
    unresolved_pod = unresolved[0]["spec"]["template"]["spec"]
    unresolved_pod["volumes"] = [
        {
            "name": "lens-model-cache",
            "persistentVolumeClaim": {"claimName": BINDING["pvcName"]},
        }
    ]
    binding_without_claim = {key: value for key, value in BINDING.items() if key != "pvcName"}
    with pytest.raises(GuideError, match="Conflicting lens-model-cache volume"):
        composition.bind_model(unresolved, binding_without_claim)


def test_effective_facts_are_role_scoped_and_not_runtime_success():
    parsed = [
        workload(["--enable-prefix-caching"], name="prefill", role="prefill"),
        workload(["--no-enable-prefix-caching"], name="decode", role="decode"),
    ]
    facts = composition.rendered_optimizations(parsed, "a" * 40)
    prefix = next(item for item in facts["features"] if item["id"] == "prefix")
    assert prefix["state"] == "mixed"
    assert len(prefix["paths"]) == 2
    assert any(item["id"] == "transfer" for item in facts["features"])
    assert facts["checksum"] == composition.checksum(composition.dump(parsed))
    assert all(item["evidence"] == "rendered-manifest" for item in facts["features"])


def test_full_gpu_utilization_is_a_valid_upper_boundary():
    composition.validate_engine_parameters([workload(["--gpu-memory-utilization=1"])])


def test_resource_conflicts_and_multi_role_budget(monkeypatch):
    class Profile:
        id = "fixture"

    monkeypatch.setattr(
        composition, "resolve_by_resource", lambda name: Profile() if name == "example.org/device" else None
    )
    parsed = [workload(name="prefill", role="prefill", replicas=2), workload(name="decode", role="decode", replicas=3)]
    for doc in parsed:
        pod = doc["spec"]["template"]["spec"]
        pod["containers"][0]["resources"] = {"limits": {"example.org/device": 2}}
        pod["initContainers"] = [{"resources": {"requests": {"example.org/device": 3}}}]
    demand, warnings = composition.accelerator_demand(parsed)
    assert demand == {"example.org/device": 15}
    assert warnings == []
    zero = deepcopy(parsed[0])
    zero["spec"]["replicas"] = 0
    assert composition.accelerator_demand([zero])[0] == {"example.org/device": 0}
    assert composition.pod_demand(
        {"containers": [{"resources": {"requests": {"example.org/device": 1}, "limits": {"example.org/device": 2}}}]}
    ) == {"example.org/device": 2}
    unsupported = deepcopy(parsed[0])
    unsupported["kind"] = "StatefulSet"
    with pytest.raises(GuideError, match="additional workload layout"):
        composition.accelerator_demand([unsupported])
    duplicate = deepcopy(parsed[0])
    duplicate["spec"]["replicas"] = 4
    with pytest.raises(GuideError, match="Conflicting"):
        composition.compose_documents([[parsed[0], duplicate]], "cache")
    assert len(composition.compose_documents([[parsed[0], parsed[0]]], "cache")) == 1


def test_leader_resources_are_checked_and_unadapted_model_leaders_fail(monkeypatch):
    monkeypatch.setattr(composition, "resolve_by_resource", lambda name: name == "example.org/device")
    worker = workload()["spec"]["template"]
    leader = deepcopy(worker)
    doc = {
        "apiVersion": "leaderworkerset.x-k8s.io/v1",
        "kind": "LeaderWorkerSet",
        "metadata": {"name": "workers", "namespace": "cache"},
        "spec": {
            "replicas": 2,
            "leaderWorkerTemplate": {"size": 3, "workerTemplate": worker, "leaderTemplate": leader},
        },
    }
    with pytest.raises(GuideError, match="leader templates"):
        composition.bind_model([doc], BINDING)
    leader["spec"]["containers"] = [
        {
            "name": "coordinator",
            "resources": {"limits": {"example.org/device": 1}},
            "envFrom": [{"secretRef": {"name": "leader-secret"}}],
        }
    ]
    worker["spec"]["containers"][0]["resources"] = {"limits": {"example.org/device": 2}}
    assert composition.accelerator_demand([doc])[0] == {"example.org/device": 10}
    assert {"kind": "Secret", "name": "leader-secret", "namespace": "cache"} in composition.resource_references([doc])


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "source"
    root.mkdir()
    shell.run_sync(["git", "-C", str(root), "init", "-q"])
    guide = root / "guides" / "optimized-baseline"
    base = guide / "modelserver" / "base"
    overlay = guide / "modelserver" / "overlay"
    base.mkdir(parents=True)
    overlay.mkdir()
    (guide / "README.md").write_text("# Optimized baseline\n", encoding="utf-8")
    (guide / "guide.yaml").write_text(
        yaml.safe_dump({"name": "optimized-baseline", "env": {"static": {}}}), encoding="utf-8"
    )
    (root / "guides" / "env.sh").write_text(
        "export ROUTER_CHART_VERSION=v1.0.0\n"
        "export ROUTER_STANDALONE_CHART=${ROUTER_STANDALONE_CHART:-oci://ghcr.io/llm-d/charts/router}\n"
        'export QUOTED_VERSION="v2.3.4" # pinned release\n'
        "export SINGLE_QUOTED_VERSION='v3.4.5'\n"
        'export DEFAULT_VERSION="${DEFAULT_VERSION:-v4.5.6}"\n'
        "export DYNAMIC=$(touch /tmp/source-parser-must-not-execute)\n"
        "export REFERENCE=${ROUTER_CHART_VERSION}\n"
        "export NESTED=${NESTED:-$(command)}\n"
        "export CHAINED=v1.0.0; command\n",
        encoding="utf-8",
    )
    (base / "deployment.yaml").write_text(
        composition.dump([workload(["--enable-prefix-caching", "--max-num-seqs=128"])]), encoding="utf-8"
    )
    (base / "kustomization.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "kustomize.config.k8s.io/v1beta1",
                "kind": "Kustomization",
                "resources": ["deployment.yaml"],
            }
        ),
        encoding="utf-8",
    )
    (overlay / "kustomization.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "kustomize.config.k8s.io/v1beta1",
                "kind": "Kustomization",
                "resources": ["../base"],
                "patches": [{"path": "patch.yaml"}],
            }
        ),
        encoding="utf-8",
    )
    (overlay / "patch.yaml").write_text(composition.dump([workload(["--max-num-seqs=64"])]), encoding="utf-8")
    shell.run_sync(["git", "-C", str(root), "add", "."])
    result = shell.run_sync(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ]
    )
    assert result.ok
    return root


def test_source_environment_preserves_literal_and_default_chart_pins(source_tree):
    catalog = asyncio.run(catalog_module.inventory(source_tree))
    assert catalog["environment"] == {
        "ROUTER_CHART_VERSION": "v1.0.0",
        "ROUTER_STANDALONE_CHART": "oci://ghcr.io/llm-d/charts/router",
        "QUOTED_VERSION": "v2.3.4",
        "SINGLE_QUOTED_VERSION": "v3.4.5",
        "DEFAULT_VERSION": "v4.5.6",
    }


def test_real_kustomize_renders_a_kustomize_component_asset(tmp_path, monkeypatch):
    # kubectl's default loader rejects an absolute path in a Component's wrapper
    # kustomization.yaml ("new root ... cannot be absolute"); render_unit must
    # pass --load-restrictor=LoadRestrictionsNone for this synthetic wrapper.
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "source"
    root.mkdir()
    shell.run_sync(["git", "-C", str(root), "init", "-q"])
    guide = root / "guides" / "optimized-baseline"
    component = guide / "modelserver" / "component"
    component.mkdir(parents=True)
    (guide / "README.md").write_text("# Optimized baseline\n", encoding="utf-8")
    (guide / "guide.yaml").write_text(
        yaml.safe_dump({"name": "optimized-baseline", "env": {"static": {}}}), encoding="utf-8"
    )
    (component / "extra-configmap.yaml").write_text(
        yaml.safe_dump({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "extra"}, "data": {"k": "v"}}),
        encoding="utf-8",
    )
    (component / "kustomization.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "kustomize.config.k8s.io/v1alpha1",
                "kind": "Component",
                "resources": ["extra-configmap.yaml"],
            }
        ),
        encoding="utf-8",
    )
    shell.run_sync(["git", "-C", str(root), "add", "."])
    result = shell.run_sync(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ]
    )
    assert result.ok

    async def run():
        catalog = await catalog_module.inventory(root)
        asset = next(item for item in catalog["assets"] if item["kind"] == "component")
        return await composition.render_unit(root, catalog, {"path": asset["path"]})

    preview = asyncio.run(run())
    assert any(doc.get("kind") == "ConfigMap" and doc["metadata"]["name"] == "extra" for doc in preview["documents"])


def test_real_kustomize_applies_replacement_before_feature_detection(source_tree):
    async def run():
        catalog = await catalog_module.inventory(source_tree)
        preview = await composition.render_unit(
            source_tree, catalog, {"path": "guides/optimized-baseline/modelserver/overlay"}
        )
        assert "--enable-prefix-caching" not in preview["content"]
        assert "--max-num-seqs=64" in preview["content"]
        facts = composition.rendered_optimizations(preview["documents"], catalog["commit"])
        assert next(item for item in facts["features"] if item["id"] == "prefix")["state"] == "not-declared"
        assert len(catalog["optimizations"]["sources"]) == 4

    asyncio.run(run())


def test_source_checkout_is_extracted_once_per_commit(source_tree, monkeypatch):
    archives = []
    original = composition.command

    async def counted(argv, timeout=90):
        archives.append(argv)
        return await original(argv, timeout)

    monkeypatch.setattr(composition, "command", counted)

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        first, second = await asyncio.gather(
            composition.source_checkout(source_tree, catalog["commit"]),
            composition.source_checkout(source_tree, catalog["commit"]),
        )
        assert first == second and (first / "guides/optimized-baseline/modelserver/overlay").is_dir()
        for _ in range(2):
            await composition.render_unit(
                source_tree, catalog, {"path": "guides/optimized-baseline/modelserver/overlay"}
            )

    asyncio.run(run())
    assert sum(argv[:2] == ["git", "-C"] for argv in archives) == 1


SOURCE_ARCHIVE_ERROR = "Source archive contains escaping paths or unsupported links."


def _symlink_source_repo(root, links, *, directories=()):
    root.mkdir(parents=True)
    shell.run_sync(["git", "-C", str(root), "init", "-q"])
    (root / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    for directory in directories:
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        (path / "README.md").write_text(f"# {directory}\n", encoding="utf-8")
    for link, target in links.items():
        link_path = root / link
        link_path.parent.mkdir(parents=True, exist_ok=True)
        link_path.symlink_to(target)
    shell.run_sync(["git", "-C", str(root), "add", "."])
    result = shell.run_sync(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "symlinks",
        ]
    )
    assert result.ok
    return shell.run_sync(["git", "-C", str(root), "rev-parse", "HEAD"]).stdout.strip()


def test_source_checkout_keeps_internal_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    repo = tmp_path / "source"
    head = _symlink_source_repo(
        repo,
        {
            "CLAUDE.md": "AGENTS.md",
            ".github/copilot-instructions.md": "../AGENTS.md",
            "docs": "guides",
        },
        directories=("guides",),
    )

    checkout = asyncio.run(composition.source_checkout(repo, head))

    assert (checkout / "CLAUDE.md").is_symlink()
    assert (checkout / "CLAUDE.md").read_text(encoding="utf-8") == "# Agents\n"
    assert (checkout / ".github/copilot-instructions.md").is_symlink()
    assert (checkout / ".github/copilot-instructions.md").read_text(encoding="utf-8") == "# Agents\n"
    assert (checkout / "CLAUDE.md").resolve() == (checkout / "AGENTS.md").resolve()
    assert (checkout / "docs").is_symlink()
    assert (checkout / "docs/README.md").read_text(encoding="utf-8") == "# guides\n"


@pytest.mark.parametrize(
    ("name", "links"),
    [
        ("escaping", {"escape.md": "../outside.md"}),
        ("absolute", {"absolute.md": "/etc/passwd"}),
        ("dangling", {"dangling.md": "missing.md"}),
        ("chain", {"a.md": "b.md", "b.md": "AGENTS.md"}),
        ("loop", {"a.md": "b.md", "b.md": "a.md"}),
        ("directory-cycle", {"a/loop": "."}),
        ("mutual-directory-cycle", {"a/to_b": "../b", "b/to_a": "../a"}),
    ],
)
def test_source_checkout_rejects_unsafe_symlinks(tmp_path, monkeypatch, name, links):
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    repo = tmp_path / name
    head = _symlink_source_repo(repo, links)

    with pytest.raises(composition.GuideError, match=re.escape(SOURCE_ARCHIVE_ERROR)):
        asyncio.run(composition.source_checkout(repo, head))


def _tar_member(name, kind=tarfile.REGTYPE, linkname=""):
    member = tarfile.TarInfo(name)
    member.type = kind
    member.linkname = linkname
    return member


@pytest.mark.parametrize(
    "members",
    [
        pytest.param([_tar_member("hardlink", tarfile.LNKTYPE, "AGENTS.md")], id="hardlink"),
        pytest.param([_tar_member("pipe", tarfile.FIFOTYPE)], id="fifo"),
        pytest.param([_tar_member("/etc/passwd")], id="absolute"),
        pytest.param([_tar_member("../escape")], id="parent-escape"),
        pytest.param(
            [
                _tar_member("real", tarfile.DIRTYPE),
                _tar_member("link", tarfile.SYMTYPE, "real"),
                _tar_member("link/child"),
            ],
            id="under-symlink",
        ),
        pytest.param([_tar_member("a"), _tar_member("a")], id="duplicate"),
        pytest.param(
            [_tar_member("a/", tarfile.DIRTYPE), _tar_member("a")],
            id="duplicate-dir-file",
        ),
        pytest.param([_tar_member("a//b"), _tar_member("a/b")], id="duplicate-normalized"),
        pytest.param([_tar_member("a"), _tar_member("a/b")], id="file-parent-conflict"),
        pytest.param(
            [
                _tar_member("a", tarfile.DIRTYPE),
                _tar_member("a/loop", tarfile.SYMTYPE, "."),
            ],
            id="directory-cycle",
        ),
        pytest.param(
            [
                _tar_member("a", tarfile.DIRTYPE),
                _tar_member("b", tarfile.DIRTYPE),
                _tar_member("a/to_b", tarfile.SYMTYPE, "../b"),
                _tar_member("b/to_a", tarfile.SYMTYPE, "../a"),
            ],
            id="mutual-directory-cycle",
        ),
        pytest.param(
            [
                _tar_member("sub", tarfile.DIRTYPE),
                _tar_member("f"),
                _tar_member("d", tarfile.SYMTYPE, "sub"),
                _tar_member("x", tarfile.SYMTYPE, "d/../f"),
            ],
            id="traverses-symlink-component",
        ),
        pytest.param(
            [
                _tar_member("p", tarfile.DIRTYPE),
                _tar_member("p/q", tarfile.DIRTYPE),
                _tar_member("p/r", tarfile.DIRTYPE),
                _tar_member("p/z"),
                _tar_member("p/q/a", tarfile.SYMTYPE, "../r"),
                _tar_member("x", tarfile.SYMTYPE, "p/q/a/../../z"),
            ],
            id="traverses-symlink-before-parent",
        ),
        pytest.param(
            [
                _tar_member("AGENTS.md"),
                _tar_member("link", tarfile.SYMTYPE, "AGENTS.md/"),
            ],
            id="trailing-slash-file",
        ),
    ],
)
def test_validate_source_archive_rejects_unsafe_members(members):
    with pytest.raises(composition.GuideError, match=re.escape(SOURCE_ARCHIVE_ERROR)):
        composition._validate_source_archive(members)


def test_validate_source_archive_accepts_safe_symlinks():
    composition._validate_source_archive(
        [
            _tar_member("AGENTS.md"),
            _tar_member("guides", tarfile.DIRTYPE),
            _tar_member("guides/README.md"),
            _tar_member("CLAUDE.md", tarfile.SYMTYPE, "AGENTS.md"),
            _tar_member("docs", tarfile.SYMTYPE, "guides"),
            _tar_member(".github/copilot-instructions.md", tarfile.SYMTYPE, "../AGENTS.md"),
            _tar_member("root-instructions.md", tarfile.SYMTYPE, ".github/../AGENTS.md"),
        ]
    )


@pytest.mark.asyncio
async def test_compose_binds_only_the_precise_tokenizer_pool_and_rebinds_edited_yaml(source_tree, monkeypatch):
    catalog = await catalog_module.inventory(source_tree)
    monkeypatch.setattr(composition, "authorized_inventory", AsyncMock(return_value=(source_tree, catalog)))
    monkeypatch.setattr(composition, "model_binding", AsyncMock(return_value=BINDING))
    monkeypatch.setattr(composition, "check_target", AsyncMock(return_value={"warnings": []}))

    pool = workload(name="tokenizer")
    template = pool["spec"]["template"]
    template["metadata"]["labels"] = {
        "app.kubernetes.io/component": "tokenizer",
        "app.kubernetes.io/part-of": "precise-prefix-cache-routing",
    }
    template["spec"] = {
        "containers": [
            {
                "name": "tokenizer",
                "image": "cpu:pinned",
                "command": ["vllm", "launch", "render"],
                "args": ["original/model", "--renderer-num-workers=4"],
                "env": [{"name": "HF_HOME", "value": "/tmp/hf"}],
                "volumeMounts": [{"name": "hf-cache", "mountPath": "/tmp/hf"}],
            }
        ],
        "volumes": [{"name": "hf-cache", "emptyDir": {}}],
    }
    other = deepcopy(pool)
    other["metadata"]["name"] = "other-tokenizer"
    other["spec"]["template"]["metadata"]["labels"]["app.kubernetes.io/part-of"] = "other-guide"
    body = {
        "commit": catalog["commit"],
        "clusterId": "fixture",
        "namespace": "cache",
        "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
        "sourcePlan": {"documents": [pool, other]},
    }
    result = await composition.compose(None, body)
    docs = composition.documents(result["files"][0]["content"])
    pods = {d["metadata"]["name"]: d["spec"]["template"]["spec"] for d in docs if d["kind"] == "Deployment"}
    tokenizer = pods["tokenizer"]["containers"][0]
    assert tokenizer["args"] == [
        BINDING["model"],
        "--renderer-num-workers=4",
        f"--revision={BINDING['revision']}",
    ]
    assert tokenizer["image"] == "cpu:pinned"
    assert pods["tokenizer"]["volumes"] == pods["engine"]["volumes"]
    assert tokenizer["volumeMounts"] == [{"name": "lens-model-cache", "mountPath": "/model-cache", "readOnly": True}]
    env = {item["name"]: item["value"] for item in tokenizer["env"]}
    assert env["HF_HOME"] == "/model-cache"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    assert pods["other-tokenizer"] == other["spec"]["template"]["spec"]

    tokenizer["args"][0] = "stale/model"
    pods["tokenizer"]["volumes"][0] = {
        "name": "lens-model-cache",
        "persistentVolumeClaim": {"claimName": BINDING["pvcName"]},
    }
    body["finalConfiguration"] = {"baseChecksum": result["compositionChecksum"], "content": composition.dump(docs)}
    edited = await composition.compose(None, body)
    assert edited["files"][0]["content"] == result["files"][0]["content"]


def test_python_composition_round_trip_and_stale_edits(source_tree, monkeypatch):
    monkeypatch.setenv("PRISM_K8S_TARGET_NODE", "chosen")

    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return BINDING

    async def target(request, body, parsed):
        pod = next(item for item in parsed if item["kind"] == "Deployment")["spec"]["template"]["spec"]
        assert pod["nodeSelector"] == {"kubernetes.io/hostname": "chosen"}
        return {"warnings": [], "level": "device-count", "demand": {}, "available": {}}

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "check_target", target)

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        body = {
            "commit": catalog["commit"],
            "clusterId": "fixture",
            "namespace": "cache",
            "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
            "validateCluster": False,
            "deploymentIntent": {"scenario": "chat", "objective": "latency", "contextLength": "2048"},
            "guideSelection": {"capabilities": {"prefix": True}},
        }
        result = await composition.compose(None, body)
        assert result["validation"]["clusterValidated"] is False
        assert result["validation"]["runtimeVerified"] is False
        assert "--max-model-len=2048" in result["files"][0]["content"]
        edited = {
            **body,
            "finalConfiguration": {
                "baseChecksum": result["compositionChecksum"],
                "content": result["files"][0]["content"].replace("--max-num-seqs=64", "--max-num-seqs=32"),
            },
        }
        regenerated = await composition.compose(None, edited)
        assert regenerated["compositionChecksum"] == result["compositionChecksum"]
        assert "--max-num-seqs=32" in regenerated["files"][0]["content"]
        assert regenerated["optimizations"]["checksum"] != result["optimizations"]["checksum"]
        edited["finalConfiguration"]["baseChecksum"] = "old"
        with pytest.raises(GuideError, match="Configuration changed"):
            await composition.compose(None, edited)

    asyncio.run(run())


def test_chart_archive_pulls_each_pinned_version_once(tmp_path, monkeypatch):
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path))
    pulls = []

    async def helm(argv, timeout=90):
        pulls.append(argv)
        await asyncio.sleep(0)
        (composition.Path(argv[-1]) / "chart-1.0.0.tgz").write_bytes(b"archive")
        return ""

    monkeypatch.setattr(composition, "command", helm)

    async def run():
        chart = "oci://ghcr.io/llm-d/charts/example"
        first, second = await asyncio.gather(
            composition.chart_archive(chart, "v1.0.0"), composition.chart_archive(chart, "v1.0.0")
        )
        assert first == second and first.read_bytes() == b"archive"
        assert first.is_relative_to(tmp_path.resolve())
        await composition.chart_archive(chart, "v2.0.0")

    asyncio.run(run())
    assert [argv[4] for argv in pulls] == ["v1.0.0", "v2.0.0"]


def test_shared_result_resolves_each_key_once():
    calls = []

    async def factory():
        calls.append(1)
        await asyncio.sleep(0)
        return {"value": 1}

    async def run():
        shared = {}
        results = await asyncio.gather(*(composition.shared_result(shared, ("key",), factory) for _ in range(3)))
        assert all(result is results[0] for result in results)
        await composition.shared_result(None, ("key",), factory)

    asyncio.run(run())
    assert len(calls) == 2


def test_validation_errors_are_public_and_logged():
    async def rejected():
        raise GuideError("Select a source unit.")

    response = asyncio.run(source_response(rejected()))
    assert response.status_code == 400
    assert json.loads(response.body) == {"error": "Select a source unit."}


def test_source_file_rejects_escape(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    (tmp_path / "outside").write_text("outside", encoding="utf-8")
    with pytest.raises(GuideError, match="escapes"):
        catalog_module.source_file(root, "../outside")


def test_real_json_patch_removal_and_generator(source_tree):
    overlay = source_tree / "guides/optimized-baseline/modelserver/overlay"
    definition = {
        "apiVersion": "kustomize.config.k8s.io/v1beta1",
        "kind": "Kustomization",
        "resources": ["../base"],
        "patches": [
            {
                "target": {"kind": "Deployment", "name": "engine"},
                "patch": "- op: remove\n  path: /spec/template/spec/containers/0/args/1\n",
            }
        ],
        "configMapGenerator": [{"name": "engine-config", "literals": ["setting=effective"]}],
    }
    (overlay / "kustomization.yaml").write_text(yaml.safe_dump(definition), encoding="utf-8")
    shell.run_sync(["git", "-C", str(source_tree), "add", "."])
    shell.run_sync(
        [
            "git",
            "-C",
            str(source_tree),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "json patch",
        ]
    )

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        preview = await composition.render_unit(
            source_tree, catalog, {"path": "guides/optimized-baseline/modelserver/overlay"}
        )
        assert "--enable-prefix-caching" not in preview["content"]
        assert any(
            doc["kind"] == "ConfigMap" and doc["data"] == {"setting": "effective"} for doc in preview["documents"]
        )

    asyncio.run(run())


def test_current_device_budget_threshold_and_session_scope(monkeypatch):
    profile = SimpleNamespace(id="fixture")
    monkeypatch.setattr(
        composition, "resolve_by_resource", lambda key: profile if key == "example.org/device" else None
    )
    parsed = [workload()]
    container = parsed[0]["spec"]["template"]["spec"]["containers"][0]
    container["resources"] = {"requests": {"example.org/device": 2}}
    body = {"clusterId": "fixture", "clusterSessionId": "session", "deploymentIntent": {"maxDevices": "2"}}

    async def session(request, identifier):
        return SimpleNamespace(server_id="fixture")

    async def kubectl(args, **kwargs):
        if args[1] == "nodes":
            items = [
                {
                    "status": {
                        "allocatable": {"example.org/device": "4"},
                        "conditions": [{"type": "Ready", "status": "True"}],
                    }
                }
            ]
        else:
            items = [
                {
                    "status": {"phase": "Running"},
                    "spec": {
                        "containers": [{"resources": {"requests": {"example.org/device": 2}}}],
                    },
                }
            ]
        return SimpleNamespace(ok=True, stdout=json.dumps({"items": items}))

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    result = asyncio.run(composition.check_target(None, body, parsed))
    assert result["available"]["example.org/device"] == 2
    container["resources"]["requests"]["example.org/device"] = 3
    with pytest.raises(GuideError, match="above the budget"):
        asyncio.run(composition.check_target(None, body, parsed))
    body["deploymentIntent"]["maxDevices"] = "4"
    with pytest.raises(GuideError, match="only 2 currently available"):
        asyncio.run(composition.check_target(None, body, parsed))
    container["resources"]["requests"]["example.org/device"] = 2
    body["clusterId"] = "another"
    with pytest.raises(GuideError, match="do not match"):
        asyncio.run(composition.check_target(None, body, parsed))


def test_router_policies_and_unreferenced_configs():
    parsed = [workload()]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["volumes"] = [{"name": "config", "configMap": {"name": "router"}}]
    config = {
        "kind": "EndpointPickerConfig",
        "plugins": [{"type": "prefix-cache-affinity-filter"}, {"type": "token-load-scorer"}],
        "schedulingProfiles": [
            {
                "plugins": [
                    {"pluginRef": "prefix-cache-affinity-filter"},
                    {"pluginRef": "token-load-scorer"},
                ]
            }
        ],
    }
    parsed.append(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "router", "namespace": "cache"},
            "data": {"policy.yaml": yaml.safe_dump(config)},
        }
    )
    composition.router_controls(parsed, {"assets": []}, {"affinity": False})
    facts = composition.rendered_optimizations(parsed, "a" * 40)
    assert next(item for item in facts["features"] if item["id"] == "affinity")["state"] == "not-declared"
    assert next(item for item in facts["features"] if item["id"] == "load-routing")["state"] == "configured"
    pod["volumes"] = []
    facts = composition.rendered_optimizations(parsed, "a" * 40)
    assert next(item for item in facts["features"] if item["id"] == "load-routing")["state"] == "not-declared"


def test_prefix_affinity_insertion_preserves_decode_profile():
    config = {
        "kind": "EndpointPickerConfig",
        "plugins": [
            {"type": "token-load-scorer"},
            {"type": "approx-prefix-cache-producer"},
            {"type": "prefix-cache-affinity-filter"},
        ],
        "schedulingProfiles": [
            {"name": name, "plugins": [{"pluginRef": "token-load-scorer"}]} for name in ("default", "prefill", "decode")
        ],
    }
    parsed = [{"kind": "ConfigMap", "data": {"policy.yaml": yaml.safe_dump(config)}}]
    composition.router_controls(parsed, {"assets": []}, {"affinity": True})
    updated = yaml.safe_load(parsed[0]["data"]["policy.yaml"])
    assert updated["schedulingProfiles"][2] == config["schedulingProfiles"][2]
    assert all(
        {"pluginRef": "prefix-cache-affinity-filter"} in profile["plugins"]
        for profile in updated["schedulingProfiles"][:2]
    )


def _latency_router(plugins, *, streaming=True):
    """An EPP Deployment whose --config-file names one of two ConfigMap policies."""
    producer = {"type": "predicted-latency-producer", "parameters": {"streamingMode": streaming}}
    configs = {
        "active.yaml": {"kind": "EndpointPickerConfig", "plugins": [producer, *plugins], "schedulingProfiles": []},
        # An unused sibling policy must never decide the result.
        "unused.yaml": {
            "kind": "EndpointPickerConfig",
            "plugins": [{"type": "latency-slo-admitter"}, {"type": "slo-headroom-tier-filter"}],
            "schedulingProfiles": [],
        },
    }
    container = {"name": "epp", "args": ["--config-file", "/config/active.yaml"]}
    return [
        {"kind": "Deployment", "spec": {"template": {"spec": {"containers": [container]}}}},
        {"kind": "ConfigMap", "data": {name: yaml.safe_dump(config) for name, config in configs.items()}},
    ]


@pytest.mark.parametrize(
    ("file", "plugins", "streaming", "rejected"),
    [
        (
            "predicted-latency-slo",
            [{"type": "latency-slo-admitter"}, {"type": "slo-headroom-tier-filter"}],
            True,
            False,
        ),
        ("predicted-latency-slo", [{"type": "slo-headroom-tier-filter"}], True, True),
        (
            "predicted-latency-slo",
            [{"type": "latency-slo-admitter"}, {"type": "slo-headroom-tier-filter"}],
            False,
            True,
        ),
        ("predicted-latency", [{"type": "latency-scorer"}], False, False),
        ("predicted-latency", [{"type": "latency-slo-admitter"}], False, True),
    ],
)
def test_predicted_latency_mode_must_match_the_policy_the_router_starts_with(file, plugins, streaming, rejected):
    body = {"router": {"values": [{"path": f"guides/predicted-latency-routing/router/{file}.values.yaml"}]}}
    parsed = _latency_router(plugins, streaming=streaming)
    if rejected:
        with pytest.raises(GuideError, match="predicted latency routing"):
            composition.verify_predicted_latency_mode(parsed, body)
    else:
        composition.verify_predicted_latency_mode(parsed, body)


def test_predicted_latency_check_ignores_other_guides_and_rejects_unreadable_policy():
    other = {"router": {"values": [{"path": "guides/optimized-baseline/router/standalone.values.yaml"}]}}
    composition.verify_predicted_latency_mode([], other)
    slo = {
        "router": {"values": [{"path": "guides/predicted-latency-routing/router/predicted-latency-slo.values.yaml"}]}
    }
    with pytest.raises(GuideError, match="no readable router plugin configuration"):
        composition.verify_predicted_latency_mode([], slo)


@pytest.mark.parametrize(
    ("plugins", "mode"),
    [
        ([{"type": "latency-scorer"}], "routing-only"),
        ([{"type": "latency-scorer"}, {"type": "latency-slo-admitter"}], "slo-aware"),
        ([{"type": "token-load-scorer"}], None),
    ],
)
def test_rendered_facts_report_predicted_latency_routing_and_its_mode(plugins, mode):
    facts = composition.rendered_optimizations(_latency_router(plugins), "a" * 40)
    latency = next(item for item in facts["features"] if item["id"] == "latency")
    assert latency["state"] == ("configured" if mode else "not-declared")
    assert latency["mode"] == mode


def test_check_target_handles_403_external_refs_prometheus_fallback_and_401(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import slice_capacity

    parsed = [
        workload(replicas=1),
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "HTTPRoute",
            "metadata": {"name": "route", "namespace": "cache"},
            "spec": {"parentRefs": [{"kind": "Gateway", "name": "shared-gw", "namespace": "envoy-gateway-system"}]},
        },
    ]
    parsed[0]["spec"]["template"]["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": 2}}
    parsed[0]["spec"]["template"]["spec"]["nodeSelector"] = {"nvidia.com/gpu.product": "NVIDIA-H100"}
    body = {"clusterId": "fixture", "clusterSessionId": "session"}

    inv = PrometheusNodeInventory(
        reachable=True,
        all_nodes=[
            {
                "name": "gpu-1",
                "role": "worker",
                "ready": True,
                "schedulingDisabled": False,
                "cpu": 16,
                "memoryBytes": 64 * 1024 * 1024 * 1024,
                "gpuByProfile": {"nvidia": 4},
                "gpuModelsByProfile": {"nvidia": ["NVIDIA-H100"]},
            }
        ],
        allocatable_by_node={
            "gpu-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"nvidia": 4}}
        },
        allocated_gpu_by_node={"gpu-1": 1},
    )

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    monkeypatch.setattr(slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=inv))

    result = asyncio.run(composition.check_target(None, body, parsed))
    assert result["available"]["nvidia.com/gpu"] == 3.0
    assert any("Could not verify external Gateway/shared-gw" in w for w in result["warnings"])
    assert not any("prometheus" in w.lower() for w in result["warnings"])
    assert not any("Admission, quota" in w for w in result["warnings"])
    assert any("synthesized from Prometheus" in item for item in result["unmodeled"])
    assert sum("prometheus" in item.lower() for item in result["unmodeled"]) == 1

    async def kubectl_not_found(args, **kwargs):
        if args[1] == "Gateway":
            return SimpleNamespace(
                ok=False, stdout="", stderr='gateways.gateway.networking.k8s.io "shared-gw" not found'
            )
        return SimpleNamespace(ok=False, stdout="", stderr="is forbidden")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_not_found)
    with pytest.raises(GuideError, match="unavailable"):
        asyncio.run(composition.check_target(None, body, parsed))

    async def kubectl_401(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="error: You must be logged in to the server (Unauthorized)")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_401)
    with pytest.raises(GuideError) as exc:
        asyncio.run(composition.check_target(None, body, parsed))
    assert exc.value.status == 401


def test_compose_dry_run_403_warns_without_failing_and_401_raises(source_tree, monkeypatch):
    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return BINDING

    async def target(request, body, parsed):
        return {"warnings": [], "level": "device-count", "demand": {}, "available": {}}

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "check_target", target)

    async def dry_run_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="deployments.apps is forbidden")

    monkeypatch.setattr(composition, "run_kubectl", dry_run_403)

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        body = {
            "commit": catalog["commit"],
            "clusterId": "fixture",
            "clusterSessionId": "session",
            "namespace": "cache",
            "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
            "validateCluster": True,
        }
        result = await composition.compose(None, body)
        assert result["validation"]["clusterValidated"] is False
        assert any("dry-run skipped" in w for w in result["validation"]["warnings"])

        async def dry_run_401(args, **kwargs):
            return SimpleNamespace(ok=False, stdout="", stderr="Unauthorized")

        monkeypatch.setattr(composition, "run_kubectl", dry_run_401)
        with pytest.raises(GuideError) as exc:
            await composition.compose(None, body)
        assert exc.value.status == 401

    asyncio.run(run())


def test_discover_local_cluster_falls_back_to_prometheus_on_403_and_raises_401(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import guide_sources, slice_capacity

    inv = PrometheusNodeInventory(
        reachable=True,
        all_nodes=[
            {
                "name": "worker-1",
                "role": "worker",
                "version": "v1.32.0",
                "ready": True,
                "schedulingDisabled": False,
                "cpu": 16,
                "memoryBytes": 64 * 1024 * 1024 * 1024,
                "gpuByProfile": {"nvidia": 2},
                "gpuModelsByProfile": {},
            }
        ],
        allocatable_by_node={
            "worker-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"nvidia": 2}}
        },
        allocated_gpu_by_node={},
    )

    monkeypatch.setattr(guide_sources, "require_active_session", lambda _sid: SimpleNamespace(server_id="cluster-1"))
    monkeypatch.setattr(guide_sources, "current_principal", lambda _req: None)
    monkeypatch.setattr(guide_sources, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(guide_sources, "require_internal_permission", lambda _req, _path: asyncio.sleep(0))
    monkeypatch.setattr(slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=inv))

    async def kubectl_403(argv, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="is forbidden")

    monkeypatch.setattr(guide_sources, "run_kubectl", kubectl_403)
    profile = asyncio.run(guide_sources.discover_local_cluster(None, "session-1"))
    assert profile is not None
    assert profile["version"] == "v1.32.0"
    assert profile["allocatable"]["accelerators"] == {"nvidia.com/gpu": 2}
    assert profile["allocatable"]["memoryGiB"] == 64
    assert profile["deviceClasses"] == []
    assert profile["deviceClassesVerified"] is False

    async def kubectl_401(argv, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Unauthorized")

    monkeypatch.setattr(guide_sources, "run_kubectl", kubectl_401)
    with pytest.raises(GuideError) as exc:
        asyncio.run(guide_sources.discover_local_cluster(None, "session-1"))
    assert exc.value.status == 401


@pytest.mark.parametrize(
    ("deviceclasses_result", "expected_verified"),
    [
        (SimpleNamespace(ok=True, stdout='{"items": []}', stderr=""), True),
        (
            SimpleNamespace(
                ok=False,
                stdout="",
                stderr='error: the server doesn\'t have a resource type "deviceclasses"',
            ),
            True,
        ),
        (
            SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): deviceclasses is forbidden"),
            False,
        ),
    ],
)
def test_discover_local_cluster_device_classes_verification_states(
    monkeypatch, deviceclasses_result, expected_verified
):
    from llm_d_lens.deploy import guide_sources

    async def fake_kubectl(argv, **kwargs):
        if argv[0] == "version":
            return SimpleNamespace(ok=True, stdout='{"serverVersion": {"gitVersion": "v1.35.0"}}', stderr="")
        if argv[:2] == ["get", "nodes"]:
            return SimpleNamespace(
                ok=True,
                stdout=json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"name": "worker-1"},
                                "status": {"allocatable": {"cpu": "16", "memory": "64Gi"}},
                            }
                        ]
                    }
                ),
                stderr="",
            )
        if argv[:2] == ["get", "deviceclasses.resource.k8s.io"]:
            return deviceclasses_result
        return SimpleNamespace(ok=True, stdout='{"items": []}', stderr="")

    monkeypatch.setattr(guide_sources, "run_kubectl", fake_kubectl)
    profile = asyncio.run(guide_sources.discover_local_cluster(None))
    assert profile is not None
    assert profile["deviceClasses"] == []
    assert profile["deviceClassesVerified"] is expected_verified


def test_discover_local_cluster_pure_dra_nodes_200_merges_prometheus_only_on_slices_403(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import guide_sources, slice_capacity

    inv = PrometheusNodeInventory(
        reachable=True,
        all_nodes=[
            {
                "name": "worker-1",
                "role": "worker",
                "version": "v1.35.0",
                "ready": True,
                "schedulingDisabled": False,
                "cpu": 16,
                "memoryBytes": 64 * 1024 * 1024 * 1024,
                "gpuByProfile": {"intel-xpu": 4},
                "gpuModelsByProfile": {},
            }
        ],
        allocatable_by_node={
            "worker-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"intel-xpu": 4}}
        },
        allocated_gpu_by_node={},
    )
    prometheus_calls = 0

    async def fake_fetch_prometheus(_cluster_id):
        nonlocal prometheus_calls
        prometheus_calls += 1
        return inv

    monkeypatch.setattr(guide_sources, "require_active_session", lambda _sid: SimpleNamespace(server_id="cluster-1"))
    monkeypatch.setattr(guide_sources, "current_principal", lambda _req: None)
    monkeypatch.setattr(guide_sources, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(guide_sources, "require_internal_permission", lambda _req, _path: asyncio.sleep(0))
    monkeypatch.setattr(slice_capacity, "fetch_prometheus_node_inventory", fake_fetch_prometheus)

    node_payload = {
        "items": [
            {
                "metadata": {"name": "worker-1", "labels": {"topology.kubernetes.io/zone": "az-1"}},
                "spec": {"taints": [{"key": "dedicated", "value": "gpu", "effect": "NoSchedule"}]},
                "status": {"allocatable": {"cpu": "32", "memory": "128Gi"}},
            }
        ]
    }

    async def kubectl_slices_403(argv, **kwargs):
        if argv[0] == "version":
            return SimpleNamespace(ok=True, stdout='{"serverVersion": {"gitVersion": "v1.35.0"}}', stderr="")
        if argv[:2] == ["get", "nodes"]:
            return SimpleNamespace(ok=True, stdout=json.dumps(node_payload), stderr="")
        if argv[:2] == ["get", "deviceclasses.resource.k8s.io"]:
            return SimpleNamespace(ok=False, stdout="", stderr="deviceclasses.resource.k8s.io is forbidden")
        if argv[:2] == ["get", "resourceslices.resource.k8s.io"]:
            return SimpleNamespace(ok=False, stdout="", stderr="resourceslices.resource.k8s.io is forbidden")
        return SimpleNamespace(ok=True, stdout='{"items": []}', stderr="")

    monkeypatch.setattr(guide_sources, "run_kubectl", kubectl_slices_403)
    profile = asyncio.run(guide_sources.discover_local_cluster(None, "session-1"))
    assert profile is not None
    assert prometheus_calls == 1
    assert profile["deviceClassesVerified"] is False
    assert profile["nodes"][0]["labels"] == {"topology.kubernetes.io/zone": "az-1"}
    assert profile["nodes"][0]["taints"] == [{"key": "dedicated", "value": "gpu", "effect": "NoSchedule"}]
    assert profile["allocatable"]["cpu"] == 32
    assert profile["allocatable"]["memoryGiB"] == 128
    assert profile["allocatable"]["accelerators"] == {"gpu.intel.com/i915": 4}

    prometheus_calls = 0

    async def kubectl_slices_404(argv, **kwargs):
        if argv[:2] == ["get", "resourceslices.resource.k8s.io"]:
            return SimpleNamespace(
                ok=False,
                stdout="",
                stderr='error: the server doesn\'t have a resource type "resourceslices"',
            )
        return await kubectl_slices_403(argv, **kwargs)

    monkeypatch.setattr(guide_sources, "run_kubectl", kubectl_slices_404)
    profile_404 = asyncio.run(guide_sources.discover_local_cluster(None, "session-1"))
    assert profile_404 is not None
    assert prometheus_calls == 0
    assert profile_404["allocatable"]["accelerators"] == {}


def test_discover_remote_environment_device_classes_verification_and_401(monkeypatch, tmp_path):
    import os
    import stat
    import subprocess

    from llm_d_lens.deploy import guide_sources

    kubectl_bin = tmp_path / "kubectl"

    def install_fake_kubectl(deviceclasses_body: str):
        kubectl_bin.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  "version -o json")\n'
            '    printf \'{"serverVersion": {"gitVersion": "v1.35.0"}}\\n\'\n'
            "    exit 0 ;;\n"
            '  "get nodes -o json")\n'
            '    printf \'{"items": [{"metadata": {"name": "remote-1"}, "status": {"allocatable": {"cpu": "16", "memory": "64Gi"}}}]}\\n\'\n'
            "    exit 0 ;;\n"
            '  "get deviceclasses.resource.k8s.io -o json")\n'
            f"{deviceclasses_body}\n"
            "    ;;\n"
            '  "get resourceslices.resource.k8s.io -o json")\n'
            "    printf '{\"items\": []}\\n'\n"
            "    exit 0 ;;\n"
            "esac\n"
            "exit 1\n",
            encoding="utf-8",
        )
        kubectl_bin.chmod(kubectl_bin.stat().st_mode | stat.S_IXUSR)

    async def fake_execute(_target, _credentials, command):
        env = dict(os.environ, PATH=f"{tmp_path}:{os.environ.get('PATH', '')}")
        completed = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True, env=env, check=False)
        return {"stdout": completed.stdout, "stderr": completed.stderr}

    monkeypatch.setattr(guide_sources, "execute_remote_inspection", fake_execute)

    install_fake_kubectl(
        '    printf "Error from server (Forbidden): deviceclasses.resource.k8s.io is forbidden\\n" >&2\n    exit 1'
    )
    forbidden = asyncio.run(guide_sources.discover_remote_environment("host", {}))
    assert forbidden["cluster"]["deviceClasses"] == []
    assert forbidden["cluster"]["deviceClassesVerified"] is False

    install_fake_kubectl(
        '    printf "error: the server doesn\'t have a resource type \\"deviceclasses\\"\\n" >&2\n    exit 1'
    )
    missing_crd = asyncio.run(guide_sources.discover_remote_environment("host", {}))
    assert missing_crd["cluster"]["deviceClasses"] == []
    assert missing_crd["cluster"]["deviceClassesVerified"] is True

    install_fake_kubectl(
        '    printf "Warning: test stderr notice\\n" >&2\n'
        '    printf \'{"items": [{"metadata": {"name": "gpu.intel.com"}}]}\\n\'\n'
        "    exit 0"
    )
    valid = asyncio.run(guide_sources.discover_remote_environment("host", {}))
    assert valid["cluster"]["deviceClasses"] == ["gpu.intel.com"]
    assert valid["cluster"]["deviceClassesVerified"] is True

    install_fake_kubectl(
        "    printf 'Error from server (Forbidden): deviceclasses.resource.k8s.io is forbidden: "
        'User "system:anonymous" cannot list resource "deviceclasses" in API group "resource.k8s.io" at the cluster scope\\n\' >&2\n'
        "    exit 1"
    )
    with pytest.raises(GuideError) as exc:
        asyncio.run(guide_sources.discover_remote_environment("host", {}))
    assert exc.value.status == 401


@pytest.mark.asyncio
async def test_model_binding_resolves_inline_sources_across_namespaces(monkeypatch):
    from llm_d_lens.model_cache import router as model_cache_router
    from llm_d_lens.storage import router as storage_router
    from llm_d_lens.storage import service as storage_service

    async def fake_require_internal(_request, _path):
        return None

    async def fake_get_entry(entry_id, _request):
        return {
            "id": entry_id,
            "clusterId": "cluster-1",
            "storageVolumeId": "vol-1",
            "status": "ready",
            "nodeProgress": [{"node": "*", "status": "ready"}],
            "source": {"kind": "huggingface", "huggingface": {"repoId": "org/model", "revision": "main"}},
        }

    def no_runner(_cluster_id):
        raise FileNotFoundError("no kubeconfig")

    monkeypatch.setattr(composition, "require_internal_permission", fake_require_internal)
    monkeypatch.setattr(model_cache_router, "get_entry", fake_get_entry)
    monkeypatch.setattr(storage_service, "scoped_runner", no_runner)
    cases = (
        (
            {
                "id": "vol-1",
                "clusterId": "cluster-1",
                "name": "models",
                "status": "ready",
                "kind": "local-disk",
                "capacity": "10Gi",
                "readOnly": True,
                "purposes": ["model-cache"],
                "localDisk": {"hostPath": "/data/models", "namespace": "lens-edit"},
            },
            {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}},
        ),
        (
            {
                "id": "vol-1",
                "clusterId": "cluster-1",
                "name": "models",
                "status": "ready",
                "kind": "nfs",
                "capacity": "10Gi",
                "readOnly": True,
                "purposes": ["model-cache"],
                "nfs": {"server": "nfs.example.com", "path": "/exports", "namespace": "lens-edit"},
            },
            {"nfs": {"server": "nfs.example.com", "path": "/exports"}},
        ),
    )
    for volume_payload, expected_source in cases:

        async def fake_get_volume(_volume_id, _request, _payload=volume_payload):
            return _payload

        monkeypatch.setattr(storage_router, "get_volume", fake_get_volume)
        binding = await composition.model_binding(
            None,
            {"clusterId": "cluster-1", "namespace": "deploy-ns", "modelCacheEntryId": "mc-1"},
        )
        assert binding["namespace"] == "deploy-ns"
        assert binding["volumeSource"] == expected_source
        assert binding["storageVolumeId"] == "vol-1"
        assert "pvcName" not in binding


@pytest.mark.asyncio
async def test_model_binding_reports_storage_auth_failure_as_401(monkeypatch):
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
    from llm_d_lens.model_cache import router as model_cache_router
    from llm_d_lens.storage import router as storage_router
    from llm_d_lens.storage import service as storage_service

    async def fake_require_internal(_request, _path):
        return None

    async def fake_get_entry(entry_id, _request):
        return {
            "id": entry_id,
            "clusterId": "cluster-1",
            "storageVolumeId": "vol-1",
            "status": "ready",
            "nodeProgress": [{"node": "*", "status": "ready"}],
            "source": {"kind": "huggingface", "huggingface": {"repoId": "org/model", "revision": "main"}},
        }

    async def fake_get_volume(_volume_id, _request):
        return {
            "id": "vol-1",
            "clusterId": "cluster-1",
            "name": "models",
            "status": "ready",
            "kind": "nfs",
            "capacity": "10Gi",
            "readOnly": True,
            "purposes": ["model-cache"],
            "nfs": {"server": "nfs.example.com", "path": "/exports", "namespace": "lens-edit"},
        }

    async def unauthorized(*_args, **_kwargs):
        raise ClusterInventoryAuthError("Cluster kubeconfig is unauthorized (401).")

    monkeypatch.setattr(composition, "require_internal_permission", fake_require_internal)
    monkeypatch.setattr(model_cache_router, "get_entry", fake_get_entry)
    monkeypatch.setattr(storage_router, "get_volume", fake_get_volume)
    monkeypatch.setattr(storage_service, "resolve_mount_source", unauthorized)
    response = await source_response(
        composition.model_binding(
            None,
            {"clusterId": "cluster-1", "namespace": "deploy-ns", "modelCacheEntryId": "mc-1"},
        )
    )
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("level", "volume", "allowed"),
    [
        ("baseline", {"nfs": {"server": "nfs.example.com", "path": "/exports"}}, True),
        (
            "baseline",
            {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}},
            False,
        ),
        ("restricted", {"nfs": {"server": "nfs.example.com", "path": "/exports"}}, False),
        (
            "restricted",
            {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}},
            False,
        ),
    ],
)
def test_check_target_enforces_pod_security_for_inline_storage(monkeypatch, level, volume, allowed):
    parsed = [workload(replicas=1)]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["volumes"] = [{"name": "model-cache", **volume}]

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl(args, **kwargs):
        if args[:2] == ["get", "namespace"]:
            return SimpleNamespace(
                ok=True,
                stdout=json.dumps(
                    {
                        "metadata": {
                            "name": "lens-deploy-1",
                            "labels": {"pod-security.kubernetes.io/enforce": level},
                        }
                    }
                ),
                stderr="",
            )
        return SimpleNamespace(ok=True, stdout='{"items":[]}', stderr="")

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    body = {"clusterId": "fixture", "clusterSessionId": "session", "namespace": "lens-deploy-1"}
    if allowed:
        result = asyncio.run(composition.check_target(None, body, parsed))
        assert result["demand"] == {}
        assert not any("Pod Security" in warning for warning in result["warnings"])
    else:
        with pytest.raises(GuideError, match="Pod Security"):
            asyncio.run(composition.check_target(None, body, parsed))


def test_check_target_uses_planned_namespace_labels_and_warns_when_unreadable(monkeypatch):
    parsed = [
        {
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {
                "name": "lens-deploy-1",
                "labels": {"pod-security.kubernetes.io/enforce": "restricted"},
            },
        },
        workload(replicas=1),
    ]
    parsed[1]["spec"]["template"]["spec"]["volumes"] = [
        {"name": "model-cache", "nfs": {"server": "nfs.example.com", "path": "/exports"}}
    ]

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl_403(args, **kwargs):
        if args[:2] == ["get", "namespace"]:
            return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")
        return SimpleNamespace(ok=True, stdout='{"items":[]}', stderr="")

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    body = {"clusterId": "fixture", "clusterSessionId": "session", "namespace": "lens-deploy-1"}
    with pytest.raises(GuideError, match="Pod Security"):
        asyncio.run(composition.check_target(None, body, parsed))

    parsed[0]["metadata"]["labels"] = {}
    result = asyncio.run(composition.check_target(None, body, parsed))
    assert any("could not be read" in warning for warning in result["warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry_override",
    [
        {"pendingSyncNodes": ["node-2"]},
        {"nodeProgress": [{"node": "node-1", "status": "ready"}, {"node": "node-2", "status": "downloading"}]},
        {"status": "downloading"},
    ],
)
async def test_model_binding_rejects_pending_sync_and_unready_entries(monkeypatch, entry_override):
    from llm_d_lens.model_cache import router as model_cache_router
    from llm_d_lens.storage import router as storage_router
    from llm_d_lens.storage import service as storage_service

    async def fake_require_internal(_request, _path):
        return None

    entry = {
        "id": "mc-1",
        "clusterId": "cluster-1",
        "storageVolumeId": "vol-1",
        "status": "ready",
        "nodeProgress": [{"node": "*", "status": "ready"}],
        "source": {"kind": "huggingface", "huggingface": {"repoId": "org/model", "revision": "main"}},
        **entry_override,
    }
    volume = {
        "id": "vol-1",
        "clusterId": "cluster-1",
        "name": "models",
        "status": "ready",
        "kind": "nfs",
        "capacity": "10Gi",
        "readOnly": True,
        "purposes": ["model-cache"],
        "nfs": {"server": "nfs.example.com", "path": "/exports", "namespace": "lens-edit"},
    }

    async def fake_get_entry(_entry_id, _request):
        return entry

    async def fake_get_volume(_volume_id, _request):
        return volume

    monkeypatch.setattr(composition, "require_internal_permission", fake_require_internal)
    monkeypatch.setattr(model_cache_router, "get_entry", fake_get_entry)
    monkeypatch.setattr(storage_router, "get_volume", fake_get_volume)
    monkeypatch.setattr(
        storage_service, "scoped_runner", lambda _cluster_id: (_ for _ in ()).throw(FileNotFoundError("missing"))
    )
    with pytest.raises(GuideError, match="ready and synchronized") as error:
        await composition.model_binding(
            None,
            {"clusterId": "cluster-1", "namespace": "deploy-ns", "modelCacheEntryId": "mc-1"},
        )
    assert error.value.status == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["standalone", "gateway"])
async def test_render_router_applies_provider_transport_after_overrides(tmp_path, monkeypatch, mode):
    from llm_d_lens.deploy.data_plane import PLAINTEXT_EPP_VALUES_PATH

    archive = tmp_path / f"llm-d-router-{mode}-1.0.0.tgz"
    archive.write_bytes(b"tgz")
    calls = []

    async def fake_chart_archive(chart, version):
        return archive

    async def fake_command(argv, timeout=90):
        calls.append(argv)
        return "kind: Service\nmetadata:\n  name: router\n"

    monkeypatch.setattr(composition, "chart_archive", fake_chart_archive)
    monkeypatch.setattr(composition, "command", fake_command)
    catalog = {
        "assets": [
            {"path": "router/default.yaml", "kind": "values", "content": "router:\n  replicas: 1\n"},
            {
                "path": "router/tls.yaml",
                "kind": "values",
                "content": "router:\n  epp:\n    flags:\n      secure-serving: true\n",
            },
        ]
    }
    base_body = {
        "namespace": "bench-ns",
        "router": {"mode": mode, "release": "rel", "values": [{"path": "router/default.yaml"}]},
    }

    await composition.render_router(catalog, base_body)
    args_default = calls[-1]
    assert str(PLAINTEXT_EPP_VALUES_PATH) in args_default
    expected_transport = args_default[-4:]
    assert expected_transport[0] == "--set"
    assert expected_transport[2] == "--set"

    override_values_body = {
        "namespace": "bench-ns",
        "router": {"mode": mode, "release": "rel", "values": [{"path": "router/tls.yaml"}]},
    }
    await composition.render_router(catalog, override_values_body)
    assert calls[-1][-4:] == expected_transport

    override_set_body = {
        **base_body,
        "router": {**base_body["router"], "set": ["router.epp.flags.secure-serving=true"]},
    }
    await composition.render_router(catalog, override_set_body)
    assert calls[-1][-4:] == expected_transport


@pytest.mark.asyncio
async def test_render_router_marks_namespaced_rbac_only(tmp_path, monkeypatch):
    from llm_d_lens.deploy.capabilities import deployment_rbac_labels

    archive = tmp_path / "llm-d-router-standalone-1.0.0.tgz"
    archive.write_bytes(b"tgz")
    chart_labels = {"app.kubernetes.io/component": "router"}
    chart_annotations = {"chart.example/keep": "true"}
    rendered = [
        {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {
                "name": "rel-epp",
                "namespace": "models",
                "labels": {"app.kubernetes.io/name": "router"},
                "annotations": chart_annotations,
            },
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "Role",
            "metadata": {
                "name": "rel-epp",
                "namespace": "models",
                "labels": chart_labels,
                "annotations": chart_annotations,
            },
            "rules": [{"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get"]}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {
                "name": "rel-epp",
                "namespace": "models",
                "labels": chart_labels,
                "annotations": chart_annotations,
            },
            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": "rel-epp"},
            "subjects": [{"kind": "ServiceAccount", "name": "rel-epp", "namespace": "models"}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRole",
            "metadata": {"name": "rel-auth", "labels": chart_labels, "annotations": chart_annotations},
            "rules": [{"apiGroups": ["authentication.k8s.io"], "resources": ["tokenreviews"], "verbs": ["create"]}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRoleBinding",
            "metadata": {"name": "rel-auth", "labels": chart_labels, "annotations": chart_annotations},
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "ClusterRole",
                "name": "rel-auth",
            },
            "subjects": [{"kind": "ServiceAccount", "name": "rel-epp", "namespace": "models"}],
        },
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": "rel-epp",
                "namespace": "models",
                "labels": chart_labels,
                "annotations": chart_annotations,
            },
            "spec": {"template": {"spec": {"containers": [{"name": "epp", "image": "router:pinned"}]}}},
        },
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "rel-config", "namespace": "models", "labels": chart_labels},
            "data": {"key": "value"},
        },
    ]
    rendered_text = composition.dump(rendered)

    async def fake_chart_archive(chart, version):
        return archive

    async def fake_command(argv, timeout=90):
        return rendered_text

    monkeypatch.setattr(composition, "chart_archive", fake_chart_archive)
    monkeypatch.setattr(composition, "command", fake_command)
    catalog = {"assets": [{"path": "router.yaml", "kind": "values", "content": "router: {}\n"}]}
    body = {
        "namespace": "models",
        "router": {"mode": "standalone", "release": "rel", "values": [{"path": "router.yaml"}]},
    }

    docs = await composition.render_router(catalog, body)
    by_ref = {(doc["kind"], doc["metadata"]["name"]): doc for doc in docs}
    marker = deployment_rbac_labels("models")
    assert by_ref[("ServiceAccount", "rel-epp")]["metadata"]["labels"] == {
        "app.kubernetes.io/name": "router",
        **marker,
    }
    for kind, name in (("Role", "rel-epp"), ("RoleBinding", "rel-epp")):
        metadata = by_ref[(kind, name)]["metadata"]
        assert metadata["annotations"] == chart_annotations
        assert metadata["labels"] == {**chart_labels, **marker}
    assert by_ref[("ServiceAccount", "rel-epp")]["metadata"]["annotations"] == chart_annotations
    for kind, name in (("ClusterRole", "rel-auth"), ("ClusterRoleBinding", "rel-auth")):
        metadata = by_ref[(kind, name)]["metadata"]
        assert metadata == {
            "name": name,
            "labels": chart_labels,
            "annotations": chart_annotations,
        }
    assert by_ref[("Deployment", "rel-epp")]["metadata"] == {
        "name": "rel-epp",
        "namespace": "models",
        "labels": chart_labels,
        "annotations": chart_annotations,
    }
    assert by_ref[("ConfigMap", "rel-config")]["metadata"] == {
        "name": "rel-config",
        "namespace": "models",
        "labels": chart_labels,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("chart_name", ["llm-d-router-standalone", "llm-d-router-gateway"])
async def test_render_unit_applies_plaintext_epp_ignoring_chart_defaults(tmp_path, monkeypatch, chart_name):
    from llm_d_lens.deploy.data_plane import PLAINTEXT_EPP_VALUES_PATH

    archive = tmp_path / f"{chart_name}-1.0.0.tgz"
    archive.write_bytes(b"tgz")
    template_calls = []

    async def fake_chart_archive(chart, version):
        return archive

    async def fake_command(argv, timeout=90):
        if argv[:3] == ["helm", "show", "values"]:
            return "router:\n  epp:\n    flags:\n      secure-serving: true\n"
        template_calls.append(argv)
        return composition.dump(
            [
                {
                    "apiVersion": "apps/v1",
                    "kind": "Deployment",
                    "metadata": {"name": "rel-epp", "namespace": "ns"},
                    "spec": {
                        "template": {
                            "spec": {
                                "volumes": [{"name": "envoy-cfg", "configMap": {"name": "envoy"}}],
                                "containers": [
                                    {"name": "epp", "args": ["--pool-name=p", "--secure-serving=false"]},
                                    {
                                        "name": "envoy-proxy",
                                        "volumeMounts": [{"name": "envoy-cfg", "mountPath": "/etc/envoy"}],
                                    },
                                ],
                            }
                        }
                    },
                },
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {"name": "envoy", "namespace": "ns"},
                    "data": {
                        "envoy.yaml": yaml.safe_dump(
                            {
                                "static_resources": {
                                    "clusters": [
                                        {
                                            "name": "ext_proc",
                                            "transport_socket": {"name": "envoy.transport_sockets.tls"},
                                        }
                                    ]
                                }
                            },
                            sort_keys=False,
                        )
                    },
                },
            ]
        )

    monkeypatch.setattr(composition, "chart_archive", fake_chart_archive)
    monkeypatch.setattr(composition, "command", fake_command)
    catalog = {
        "commit": "a" * 40,
        "guides": [],
        "assets": [
            {
                "path": f"charts/{chart_name}",
                "kind": "chart",
                "guide": "router",
                "chart": f"oci://ghcr.io/llm-d/charts/{chart_name}",
                "release": "rel",
                "version": "v1.0.0",
                "checksum": "chk",
            },
            {
                "path": "values/tls.yaml",
                "kind": "values",
                "content": "router:\n  epp:\n    flags:\n      secure-serving: true\n",
            },
        ],
    }

    # Chart defaults (helm show values) must NOT suppress PLAINTEXT_EPP_VALUES_PATH,
    # and Envoy ext_proc TLS must be reconciled to plaintext when EPP uses --secure-serving=false.
    unit = await composition.render_unit(tmp_path, catalog, {"path": f"charts/{chart_name}", "namespace": "ns"})
    assert str(PLAINTEXT_EPP_VALUES_PATH) in template_calls[-1]
    envoy_cfg = yaml.safe_load(next(d for d in unit["documents"] if d["kind"] == "ConfigMap")["data"]["envoy.yaml"])
    assert "transport_socket" not in envoy_cfg["static_resources"]["clusters"][0]

    # Explicit selection["values"], chartValues, or chartSet overrides MUST be respected.
    await composition.render_unit(
        tmp_path,
        catalog,
        {
            "path": f"charts/{chart_name}",
            "namespace": "ns",
            "values": "router:\n  epp:\n    flags:\n      secure-serving: true\n",
        },
    )
    assert str(PLAINTEXT_EPP_VALUES_PATH) not in template_calls[-1]

    await composition.render_unit(
        tmp_path,
        catalog,
        {"path": f"charts/{chart_name}", "namespace": "ns", "chartValues": ["values/tls.yaml"]},
    )
    assert str(PLAINTEXT_EPP_VALUES_PATH) not in template_calls[-1]

    await composition.render_unit(
        tmp_path,
        catalog,
        {"path": f"charts/{chart_name}", "namespace": "ns", "chartSet": ["router.epp.flags.secure-serving=true"]},
    )
    assert str(PLAINTEXT_EPP_VALUES_PATH) not in template_calls[-1]


@pytest.mark.asyncio
async def test_render_router_reconciles_envoy_ext_proc_tls_only_when_epp_plaintext(tmp_path, monkeypatch):
    archive = tmp_path / "llm-d-router-standalone-0.9.0.tgz"
    archive.write_bytes(b"tgz")

    def make_rendered_manifest(*, epp_flag: str, with_tls: bool) -> str:
        ext_proc_cluster = {"name": "ext_proc", "type": "STRICT_DNS"}
        if with_tls:
            ext_proc_cluster["transport_socket"] = {
                "name": "envoy.transport_sockets.tls",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.UpstreamTlsContext"
                },
            }
            ext_proc_cluster["health_checks"] = [{"timeout": "1s", "tls_options": {"alpn_protocols": ["h2"]}}]
        other_cluster = {
            "name": "upstream_tls",
            "transport_socket": {"name": "envoy.transport_sockets.tls"},
        }
        envoy_yaml = yaml.safe_dump(
            {"static_resources": {"clusters": [ext_proc_cluster, other_cluster]}}, sort_keys=False
        )
        docs = [
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "rel-epp", "namespace": "ns"},
                "spec": {
                    "template": {
                        "spec": {
                            "volumes": [{"name": "envoy-cfg", "configMap": {"name": "envoy"}}],
                            "containers": [
                                {"name": "epp", "args": ["--pool-name=p", epp_flag]},
                                {
                                    "name": "envoy-proxy",
                                    "volumeMounts": [{"name": "envoy-cfg", "mountPath": "/etc/envoy"}],
                                },
                            ],
                        }
                    }
                },
            },
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "envoy", "namespace": "ns"},
                "data": {"envoy.yaml": envoy_yaml},
            },
        ]
        return composition.dump(docs)

    rendered_text = make_rendered_manifest(epp_flag="--secure-serving=false", with_tls=True)

    async def fake_chart_archive(chart, version):
        return archive

    async def fake_command(argv, timeout=90):
        return rendered_text

    monkeypatch.setattr(composition, "chart_archive", fake_chart_archive)
    monkeypatch.setattr(composition, "command", fake_command)
    catalog = {"assets": [{"path": "router/default.yaml", "kind": "values", "content": "router: {}\n"}]}
    body = {
        "namespace": "ns",
        "router": {"mode": "standalone", "release": "rel", "values": [{"path": "router/default.yaml"}]},
    }

    docs = await composition.render_router(catalog, body)
    envoy_cfg = yaml.safe_load(next(d for d in docs if d["kind"] == "ConfigMap")["data"]["envoy.yaml"])
    clusters = {c["name"]: c for c in envoy_cfg["static_resources"]["clusters"]}
    assert "transport_socket" not in clusters["ext_proc"]
    assert clusters["ext_proc"]["health_checks"] == [{"timeout": "1s"}]
    assert clusters["upstream_tls"]["transport_socket"] == {"name": "envoy.transport_sockets.tls"}

    # When EPP is explicitly on TLS (--secure-serving=true), Envoy TLS must stay intact.
    rendered_text = make_rendered_manifest(epp_flag="--secure-serving=true", with_tls=True)
    docs_tls = await composition.render_router(catalog, body)
    envoy_tls = yaml.safe_load(next(d for d in docs_tls if d["kind"] == "ConfigMap")["data"]["envoy.yaml"])
    assert envoy_tls["static_resources"]["clusters"][0]["transport_socket"]["name"] == "envoy.transport_sockets.tls"

    # Already-plaintext Envoy config is a clean no-op preserving raw formatting.
    rendered_text = make_rendered_manifest(epp_flag="--secure-serving=false", with_tls=False)
    raw_envoy = yaml.safe_load(rendered_text.split("---\n")[1])["data"]["envoy.yaml"]
    docs_noop = await composition.render_router(catalog, body)
    assert next(d for d in docs_noop if d["kind"] == "ConfigMap")["data"]["envoy.yaml"] == raw_envoy


def test_guide_planning_image_priority_and_override_preservation():
    from llm_d_lens.deploy import guide_planning
    from llm_d_lens.deploy.providers.hardware_profile import runtime_image

    profile_default = runtime_image(accelerator="nvidia")
    managed_repo = profile_default.rsplit(":", 1)[0]
    custom_tag = f"{managed_repo}:v0.31.0-custom"
    cluster_img = "registry.internal:5000/org/vllm:v0.8.5"

    assert (
        guide_planning.pin_model_server_image(
            custom_tag,
            accelerator="nvidia",
            cluster_vllm_image=cluster_img,
            explicit_override=True,
        )
        == custom_tag
    )

    doc_override = guide_planning.plan_documents(
        [workload()],
        "example/model",
        {},
        None,
        {
            "accelerator": "nvidia",
            "runtimeImage": custom_tag,
            "runtimeImageOverride": True,
        },
        cluster_vllm_image=cluster_img,
    )
    assert doc_override["documents"][0]["spec"]["template"]["spec"]["containers"][0]["image"] == custom_tag

    doc_cluster = guide_planning.plan_documents(
        [workload()],
        "example/model",
        {},
        None,
        {"accelerator": "nvidia"},
        cluster_vllm_image=cluster_img,
    )
    assert doc_cluster["documents"][0]["spec"]["template"]["spec"]["containers"][0]["image"] == cluster_img

    doc_stock_pinned = guide_planning.plan_documents(
        [workload()],
        "example/model",
        {},
        None,
        {"accelerator": "nvidia", "runtimeImage": profile_default, "runtimeImageOverride": False},
        cluster_vllm_image=cluster_img,
    )
    assert doc_stock_pinned["documents"][0]["spec"]["template"]["spec"]["containers"][0]["image"] == cluster_img

    doc_profile = guide_planning.plan_documents(
        [workload()],
        "example/model",
        {},
        None,
        {"accelerator": "nvidia"},
    )
    assert doc_profile["documents"][0]["spec"]["template"]["spec"]["containers"][0]["image"] == profile_default

    with pytest.raises(GuideError):
        guide_planning.plan_documents(
            [workload()],
            "example/model",
            {},
            None,
            {"accelerator": "nvidia", "runtimeImage": "untagged"},
        )


def test_compose_falls_back_to_profile_image_without_cluster_image(source_tree, monkeypatch):
    seen = []

    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return BINDING

    async def render(root, catalog, selection):
        seen.append(selection["runtimeImage"])
        raise GuideError("stop")

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "render_unit", render)
    monkeypatch.setattr(composition, "resolve_cluster_vllm_image", lambda _cid: None)

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        with pytest.raises(GuideError, match="stop"):
            await composition.compose(
                None,
                {
                    "commit": catalog["commit"],
                    "clusterId": "fixture",
                    "namespace": "cache",
                    "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
                    "guideSelection": {"accelerator": "gpu"},
                    "validateCluster": False,
                },
            )

    asyncio.run(run())
    assert seen == [composition.runtime_image(accelerator="gpu")]
    assert seen[0]


def test_compose_inherits_cluster_vllm_image_and_respects_explicit_override(source_tree, monkeypatch):
    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return BINDING

    async def target(request, body, parsed):
        return {"warnings": [], "level": "device-count", "demand": {}, "available": {}}

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "check_target", target)
    monkeypatch.setattr(
        composition,
        "resolve_cluster_vllm_image",
        lambda cid: "registry.internal:5000/org/vllm:cluster-1" if cid == "cluster-custom" else None,
    )

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        base_body = {
            "commit": catalog["commit"],
            "clusterId": "cluster-custom",
            "namespace": "cache",
            "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
            "validateCluster": False,
        }
        inherited = await composition.compose(None, base_body)
        inherited_docs = list(yaml.safe_load_all(inherited["files"][0]["content"]))
        inherited_deploy = next(d for d in inherited_docs if d["kind"] == "Deployment")
        assert (
            inherited_deploy["spec"]["template"]["spec"]["containers"][0]["image"]
            == "registry.internal:5000/org/vllm:cluster-1"
        )

        overridden = await composition.compose(
            None,
            {
                **base_body,
                "runtimeImage": "docker.io/vllm/vllm-openai:v0.31.0-manual",
                "runtimeImageOverride": True,
            },
        )
        overridden_docs = list(yaml.safe_load_all(overridden["files"][0]["content"]))
        overridden_deploy = next(d for d in overridden_docs if d["kind"] == "Deployment")
        assert (
            overridden_deploy["spec"]["template"]["spec"]["containers"][0]["image"]
            == "docker.io/vllm/vllm-openai:v0.31.0-manual"
        )

        with pytest.raises(GuideError):
            await composition.compose(None, {**base_body, "runtimeImage": "invalid image;id"})

        tampered = inherited["files"][0]["content"].replace(
            "registry.internal:5000/org/vllm:cluster-1",
            "registry:5000/untagged",
        )
        with pytest.raises(GuideError):
            await composition.compose(
                None,
                {
                    **base_body,
                    "finalConfiguration": {
                        "baseChecksum": inherited["compositionChecksum"],
                        "content": tampered,
                    },
                },
            )

    asyncio.run(run())


def test_plan_documents_ignores_smuggled_cluster_vllm_image_and_validates_kwarg():
    from llm_d_lens.deploy import guide_planning
    from llm_d_lens.deploy.providers.hardware_profile import runtime_image

    profile_default = runtime_image(accelerator="nvidia")
    smuggled = guide_planning.plan_documents(
        [workload()],
        "example/model",
        {},
        None,
        {"accelerator": "nvidia", "_clusterVllmImage": "-flag;injection"},
    )
    assert smuggled["documents"][0]["spec"]["template"]["spec"]["containers"][0]["image"] == profile_default

    with pytest.raises(GuideError):
        guide_planning.plan_documents(
            [workload()],
            "example/model",
            {},
            None,
            {"accelerator": "nvidia"},
            cluster_vllm_image="-flag;injection",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,secure", [("istio", "false"), ("agentgateway", "false"), ("envoy-ai-gateway", "true"), ("gke", "true")]
)
@pytest.mark.parametrize("mode,enabled", [("standalone", "true"), ("gateway", "false")])
async def test_router_render_manages_both_transport_and_proxy_after_user_overrides(
    monkeypatch, tmp_path, provider, secure, mode, enabled
):
    async def archive(*args):
        return tmp_path / "router.tgz"

    calls = []

    async def command(args):
        calls.append(args)
        return "kind: Service\nmetadata: {name: router}\n"

    from contextlib import nullcontext

    monkeypatch.setattr(composition, "scratch_directory", lambda: nullcontext(tmp_path))
    monkeypatch.setattr(composition, "chart_archive", archive)
    monkeypatch.setattr(composition, "command", command)
    monkeypatch.setattr("llm_d_lens.cluster.registry.get_cluster", lambda _: SimpleNamespace(gateway_provider=provider))
    result = await composition.render_router(
        {"assets": [{"path": "router.yaml", "kind": "values", "content": "router: {}"}]},
        {
            "namespace": "models",
            "clusterId": "cluster-a",
            "router": {
                "mode": mode,
                "release": "qwen",
                "version": "v1.0.0",
                "values": [{"path": "router.yaml"}],
                "set": ["router.epp.flags.secure-serving=wrong", "router.proxy.enabled=wrong"],
            },
        },
    )
    assert result[0]["kind"] == "Service"
    assert calls[0][-4:] == [
        "--set",
        f"router.epp.flags.secure-serving={secure}",
        "--set",
        f"router.proxy.enabled={enabled}",
    ]


def test_device_class_403_suppressed_when_profile_matched_accelerator_present(monkeypatch):
    profile = next(p for p in composition.all_profiles() if p.device_classes)
    device_class = profile.device_classes[0]
    parsed = [
        workload(replicas=1),
        {
            "apiVersion": "resource.k8s.io/v1",
            "kind": "ResourceClaimTemplate",
            "metadata": {"name": "accel-devices", "namespace": "cache"},
            "spec": {
                "spec": {
                    "devices": {
                        "requests": [{"name": "accelerator", "exactly": {"deviceClassName": device_class, "count": 1}}]
                    }
                }
            },
        },
    ]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["resourceClaims"] = [{"name": "devices", "resourceClaimTemplateName": "accel-devices"}]
    pod["containers"][0]["resources"] = {"claims": [{"name": "devices"}]}
    pod["volumes"] = [{"name": "ext", "secret": {"secretName": "external-secret"}}]
    pod["nodeSelector"] = {"pool": "accel"}

    overview_calls = 0

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def overview(_):
        nonlocal overview_calls
        overview_calls += 1
        return {
            "hardware": {
                "usableGpuCount": 2,
                "accelerators": [{"id": profile.id, "gpuCount": 4}],
            }
        }

    async def kubectl(args, **kwargs):
        if args[1] in {"DeviceClass", "Secret"}:
            return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")
        if args[1] == "nodes":
            return SimpleNamespace(
                ok=True,
                stdout=json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"name": "n1", "labels": {"pool": "accel"}},
                                "status": {
                                    "conditions": [{"type": "Ready", "status": "True"}],
                                    "allocatable": {"cpu": "16", "pods": "110"},
                                },
                            }
                        ]
                    }
                ),
            )
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    monkeypatch.setattr("llm_d_lens.cluster.registry.require_cluster", lambda _: SimpleNamespace(id="fixture"))
    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)

    body = {"clusterId": "fixture", "clusterSessionId": "session"}
    result = asyncio.run(composition.check_target(None, body, parsed))
    assert overview_calls == 1
    assert not any("DeviceClass" in w for w in result["warnings"])
    assert "Could not verify external Secret/external-secret in cache (403 Forbidden)." in result["warnings"]
    assert "DRA allocation" not in result["unmodeled"]
    assert (
        "Admission, quota, competing scheduling and rollout surge are not reserved or simulated" in result["unmodeled"]
    )


@pytest.mark.parametrize("case", ["zero_gpu", "missing_profile", "profile_not_detected", "overview_fails"])
def test_device_class_403_preserved_when_unverified_or_overview_fails(monkeypatch, case):
    custom_profile = SimpleNamespace(id="custom-accel", device_classes=("accel.example.com",))
    monkeypatch.setattr(composition, "all_profiles", lambda: [custom_profile])

    target_dc = "unmapped.example.com" if case == "missing_profile" else "accel.example.com"
    parsed = [workload(replicas=1)]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["volumes"] = [{"name": "ext", "secret": {"secretName": "external-secret"}}]

    monkeypatch.setattr(
        composition,
        "resource_references",
        lambda _parsed: [
            {"kind": "DeviceClass", "name": target_dc, "namespace": None},
            {"kind": "Secret", "name": "external-secret", "namespace": "cache"},
        ],
    )
    monkeypatch.setattr(composition, "accelerator_demand", lambda _parsed: ({}, []))

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl(args, **kwargs):
        if args[1] in {"DeviceClass", "Secret"}:
            return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    async def overview(_):
        if case == "overview_fails":
            raise RuntimeError("overview unavailable")
        if case == "missing_profile":
            return {"hardware": {"accelerators": [{"id": "custom-accel", "gpuCount": 4}]}}
        if case == "profile_not_detected":
            return {"hardware": {"accelerators": [{"id": "other-accel", "gpuCount": 4}]}}
        return {"hardware": {"accelerators": [{"id": "custom-accel", "gpuCount": 0}]}}

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    monkeypatch.setattr("llm_d_lens.cluster.registry.require_cluster", lambda _: SimpleNamespace(id="fixture"))
    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)

    result = asyncio.run(
        composition.check_target(None, {"clusterId": "fixture", "clusterSessionId": "session"}, parsed)
    )
    assert f"Could not verify external DeviceClass/{target_dc} (403 Forbidden)." in result["warnings"]
    assert "Could not verify external Secret/external-secret in cache (403 Forbidden)." in result["warnings"]


def test_mixed_mapped_and_unmapped_dra_claims_keep_dra_allocation_unmodeled(monkeypatch):
    profile = next(p for p in composition.all_profiles() if p.device_classes)
    mapped_dc = profile.device_classes[0]
    unmapped_dc = "nic.example.com"
    parsed = [
        workload(replicas=1),
        {
            "apiVersion": "resource.k8s.io/v1",
            "kind": "ResourceClaimTemplate",
            "metadata": {"name": "mixed-devices", "namespace": "cache"},
            "spec": {
                "spec": {
                    "devices": {
                        "requests": [
                            {"name": "accelerator", "exactly": {"deviceClassName": mapped_dc, "count": 1}},
                            {"name": "nic", "exactly": {"deviceClassName": unmapped_dc, "count": 2}},
                        ]
                    }
                }
            },
        },
    ]
    pod = parsed[0]["spec"]["template"]["spec"]
    pod["resourceClaims"] = [{"name": "devices", "resourceClaimTemplateName": "mixed-devices"}]
    pod["containers"][0]["resources"] = {"claims": [{"name": "devices"}]}
    pod["nodeSelector"] = {"pool": "accel"}

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def overview(_):
        return {
            "hardware": {
                "usableGpuCount": 2,
                "accelerators": [{"id": profile.id, "gpuCount": 4}],
            }
        }

    async def kubectl(args, **kwargs):
        if args[1] == "DeviceClass":
            return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")
        if args[1] == "nodes":
            return SimpleNamespace(
                ok=True,
                stdout=json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"name": "n1", "labels": {"pool": "accel"}},
                                "status": {
                                    "conditions": [{"type": "Ready", "status": "True"}],
                                    "allocatable": {"cpu": "16", "pods": "110"},
                                },
                            }
                        ]
                    }
                ),
            )
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    monkeypatch.setattr("llm_d_lens.cluster.registry.require_cluster", lambda _: SimpleNamespace(id="fixture"))
    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)

    result = asyncio.run(
        composition.check_target(None, {"clusterId": "fixture", "clusterSessionId": "session"}, parsed)
    )
    assert f"Could not verify external DeviceClass/{mapped_dc} (403 Forbidden)." not in result["warnings"]
    assert f"Could not verify external DeviceClass/{unmapped_dc} (403 Forbidden)." in result["warnings"]
    assert "DRA allocation" in result["unmodeled"]


def test_unmodeled_and_prometheus_notes_separated_from_warnings_and_propagated_to_compose(source_tree, monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import placement_preflight as preflight_module
    from llm_d_lens.deploy import slice_capacity

    inv = PrometheusNodeInventory(
        reachable=True,
        all_nodes=[
            {
                "name": "gpu-1",
                "role": "worker",
                "ready": True,
                "schedulingDisabled": False,
                "cpu": 16,
                "memoryBytes": 64 * 1024 * 1024 * 1024,
                "gpuByProfile": {"nvidia": 4},
                "gpuModelsByProfile": {"nvidia": ["NVIDIA-H100"]},
            }
        ],
        allocatable_by_node={
            "gpu-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"nvidia": 4}}
        },
        allocated_gpu_by_node={"gpu-1": 0},
    )

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    monkeypatch.setattr(slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=inv))

    # Unconstrained workload with Prometheus fallback -> Prometheus note in unmodeled, NOT warnings.
    unconstrained_parsed = [workload(replicas=1)]
    unconstrained_parsed[0]["spec"]["template"]["spec"]["containers"][0]["resources"] = {
        "limits": {"nvidia.com/gpu": 1}
    }
    body = {"clusterId": "fixture", "clusterSessionId": "session"}
    unconstrained_result = asyncio.run(composition.check_target(None, body, unconstrained_parsed))
    assert unconstrained_result["warnings"] == []
    assert unconstrained_result["unmodeled"] == [
        "Node capacity derived from Prometheus metrics (cluster-wide Kubernetes read restricted)."
    ]

    # Constrained workload with placement warnings (str & dict) + duplicate unmodeled entries.
    constrained_parsed = deepcopy(unconstrained_parsed)
    constrained_parsed[0]["spec"]["template"]["spec"]["nodeSelector"] = {"nvidia.com/gpu.product": "NVIDIA-H100"}
    monkeypatch.setattr(
        preflight_module,
        "placement_preflight",
        lambda *_args, **_kwargs: {
            "status": "pass",
            "errors": [],
            "warnings": ["Direct warning", {"message": "Dict warning"}],
            "unmodeled": [
                "Node inventory synthesized from Prometheus; node taints and custom labels may be incomplete",
                "Admission, quota, competing scheduling and rollout surge are not reserved or simulated",
                "Admission, quota, competing scheduling and rollout surge are not reserved or simulated",
            ],
        },
    )
    constrained_result = asyncio.run(composition.check_target(None, body, constrained_parsed))
    assert constrained_result["warnings"] == ["Direct warning", "Dict warning"]
    assert constrained_result["unmodeled"] == [
        "Node inventory synthesized from Prometheus; node taints and custom labels may be incomplete",
        "Admission, quota, competing scheduling and rollout surge are not reserved or simulated",
    ]

    # compose() propagates hardware["unmodeled"] to validation["unmodeled"] without leaking into warnings.
    async def authorized(request, req_body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, req_body):
        return BINDING

    async def target(request, req_body, parsed):
        return constrained_result

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "check_target", target)

    async def run_compose():
        catalog = await catalog_module.inventory(source_tree)
        composed = await composition.compose(
            None,
            {
                "commit": catalog["commit"],
                "clusterId": "fixture",
                "clusterSessionId": "session",
                "namespace": "cache",
                "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
                "validateCluster": False,
            },
        )
        assert composed["validation"]["warnings"] == ["Direct warning", "Dict warning"]
        assert composed["validation"]["unmodeled"] == constrained_result["unmodeled"]

    asyncio.run(run_compose())


def test_bind_model_strips_hf_secrets_across_non_modelserver_containers_and_syncs_probe_image():
    serving = workload(
        [
            "--kv-events-config",
            '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5556","topic":"kv@$(POD_IP):$(POD_PORT)@Qwen/Qwen3-32B"}',
        ]
    )
    pod = serving["spec"]["template"]["spec"]
    pod["containers"][0]["env"] = [
        {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}},
        {"name": "CUSTOM_SECRET", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "TOKEN"}}},
        {"name": "VLLM_USE_V1", "value": "1"},
    ]
    pod["containers"].append({"name": "envoy-proxy"})
    pod["initContainers"] = [
        {
            "name": "lens-kv-connector-check",
            "image": "engine:pinned",
            "env": [
                {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}},
                {"name": "HUGGING_FACE_HUB_TOKEN", "value": "legacy"},
                {"name": "VLLM_USE_V1", "value": "1"},
            ],
        },
        {"name": "plain-init"},
    ]
    router_deploy = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "router-epp", "namespace": "cache"},
        "spec": {
            "replicas": 1,
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "epp",
                            "image": "router:pinned",
                            "env": [
                                {
                                    "name": "HF_TOKEN",
                                    "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}},
                                },
                            ],
                        },
                        {
                            "name": "vllm-render",
                            "image": "engine:pinned",
                            "env": [
                                {"name": "OTHER_REF", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token"}}},
                                {"name": "DO_NOT_TRACK", "value": "1"},
                            ],
                        },
                    ]
                }
            },
        },
    }
    lws = {
        "apiVersion": "leaderworkerset.x-k8s.io/v1",
        "kind": "LeaderWorkerSet",
        "metadata": {"name": "workers", "namespace": "cache"},
        "spec": {
            "replicas": 1,
            "leaderWorkerTemplate": {
                "size": 2,
                "leaderTemplate": {
                    "spec": {
                        "containers": [
                            {
                                "name": "coordinator",
                                "env": [
                                    {
                                        "name": "HF_TOKEN",
                                        "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}},
                                    }
                                ],
                            }
                        ],
                        "initContainers": [
                            {"name": "leader-init", "env": [{"name": "HUGGING_FACE_HUB_TOKEN", "value": "token"}]}
                        ],
                    }
                },
                "workerTemplate": deepcopy(serving["spec"]["template"]),
            },
        },
    }
    parsed = [serving, router_deploy, lws]

    composition.bind_model(parsed, BINDING, image="registry.internal:5000/org/vllm:override")

    # modelserver gets image override, /model-cache, offline env, updated kv-events topic, and stripped secrets.
    ms = pod["containers"][0]
    assert ms["image"] == "registry.internal:5000/org/vllm:override"
    assert [item["name"] for item in ms["env"]] == ["VLLM_USE_V1", "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]
    assert any(m["mountPath"] == "/model-cache" for m in ms["volumeMounts"])
    kv_arg_idx = ms["args"].index("--kv-events-config") + 1
    assert json.loads(ms["args"][kv_arg_idx])["topic"] == "kv@$(POD_IP):$(POD_PORT)@example/model"

    # initContainer lens-kv-connector-check keeps image synced and non-secret env, without /model-cache mount.
    probe = pod["initContainers"][0]
    assert probe["image"] == "registry.internal:5000/org/vllm:override"
    assert probe["env"] == [{"name": "VLLM_USE_V1", "value": "1"}]
    assert "volumeMounts" not in probe

    # Unrelated containers without HF env remain untouched (no spurious empty env: []).
    assert "env" not in pod["containers"][1]
    assert "env" not in pod["initContainers"][1]

    # Router epp and vllm-render strip HF secrets without mounting /model-cache.
    epp, render = router_deploy["spec"]["template"]["spec"]["containers"]
    assert "env" not in epp
    assert "volumeMounts" not in epp
    assert "volumes" not in router_deploy["spec"]["template"]["spec"]
    assert render["env"] == [{"name": "DO_NOT_TRACK", "value": "1"}]
    assert "volumeMounts" not in render

    # Leader pod containers and initContainers also strip HF secrets.
    leader_pod = lws["spec"]["leaderWorkerTemplate"]["leaderTemplate"]["spec"]
    assert "env" not in leader_pod["containers"][0]
    assert "env" not in leader_pod["initContainers"][0]

    # No Secret/llm-d-hf-token remains referenced anywhere.
    assert not any(
        ref["kind"] == "Secret" and ref["name"] == "llm-d-hf-token" for ref in composition.resource_references(parsed)
    )


def test_bind_model_rewrites_embedded_configmap_model_identity_and_preserves_untouched():
    untouched_envoy = "# keep comment\nstatic_resources:\n  clusters:\n    - name: ext_proc\n"
    epp_plugins = (
        "# header comment\n"
        "apiVersion: llm-d.ai/v1\n"
        "kind: EndpointPickerConfig\n"
        "plugins:\n"
        "  - type: token-producer\n"
        "    parameters:\n"
        "      modelName: Qwen/Qwen3-32B\n"
    )
    json_cfg = json.dumps({"modelName": "Qwen/Qwen3-32B", "other": 1})
    parsed = [
        workload(),
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "epp-config", "namespace": "cache"},
            "data": {
                "precise-prefix-cache-routing-plugins.yaml": epp_plugins,
                "envoy.yaml": untouched_envoy,
                "extra.json": json_cfg,
                "notes.txt": "modelName: Qwen/Qwen3-32B\n",
                "invalid.yaml": "key: [unclosed",
            },
        },
    ]

    composition.bind_model(parsed, BINDING)
    once = deepcopy(parsed)
    composition.bind_model(parsed, BINDING)
    assert parsed == once

    data = parsed[1]["data"]
    updated_epp = yaml.safe_load(data["precise-prefix-cache-routing-plugins.yaml"])
    assert updated_epp["plugins"][0]["parameters"]["modelName"] == "example/model"
    assert json.loads(data["extra.json"]) == {"modelName": "example/model", "other": 1}
    assert data["envoy.yaml"] == untouched_envoy
    assert data["notes.txt"] == "modelName: Qwen/Qwen3-32B\n"
    assert data["invalid.yaml"] == "key: [unclosed"


def test_compose_pd_disaggregation_native_cpu_cache_and_precise_router_clears_hf_secret(source_tree, monkeypatch):
    (source_tree / "guides" / "pd-disaggregation").mkdir(parents=True, exist_ok=True)
    (source_tree / "guides" / "pd-disaggregation" / "guide.yaml").write_text(
        yaml.safe_dump({"name": "pd-disaggregation"}), encoding="utf-8"
    )
    (source_tree / "guides" / "tiered-prefix-cache").mkdir(parents=True, exist_ok=True)
    (source_tree / "guides" / "tiered-prefix-cache" / "guide.yaml").write_text(
        yaml.safe_dump({"name": "tiered-prefix-cache"}), encoding="utf-8"
    )
    pd_base = source_tree / "guides" / "pd-disaggregation" / "modelserver" / "xpu" / "vllm" / "base"
    pd_base.mkdir(parents=True)
    pd_docs = []
    for role, kv_role in (("prefill", "kv_producer"), ("decode", "kv_consumer")):
        doc = workload(
            [
                f"--kv-transfer-config={json.dumps({'kv_connector': 'NixlConnector', 'kv_role': kv_role, 'kv_buffer_device': 'cpu'})}",
            ],
            name=role,
            role=role,
        )
        doc["spec"]["template"]["spec"]["containers"][0]["env"] = [
            {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}},
            {"name": "VLLM_USE_V1", "value": "1"},
        ]
        pd_docs.append(doc)
    (pd_base / "deployment.yaml").write_text(composition.dump(pd_docs), encoding="utf-8")
    (pd_base / "kustomization.yaml").write_text(
        yaml.safe_dump(
            {"apiVersion": "kustomize.config.k8s.io/v1beta1", "kind": "Kustomization", "resources": ["deployment.yaml"]}
        ),
        encoding="utf-8",
    )

    cpu_donor = (
        source_tree / "guides" / "tiered-prefix-cache" / "modelserver" / "xpu" / "vllm" / "native" / "cpu" / "base"
    )
    cpu_donor.mkdir(parents=True)
    donor_doc = workload(
        [
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"cpu_bytes_to_use": 1024**3},
                }
            ),
        ],
        name="decode",
        role="decode",
    )
    (cpu_donor / "deployment.yaml").write_text(composition.dump([donor_doc]), encoding="utf-8")
    (cpu_donor / "kustomization.yaml").write_text(
        yaml.safe_dump(
            {"apiVersion": "kustomize.config.k8s.io/v1beta1", "kind": "Kustomization", "resources": ["deployment.yaml"]}
        ),
        encoding="utf-8",
    )
    shell.run_sync(["git", "-C", str(source_tree), "add", "."])
    assert shell.run_sync(
        [
            "git",
            "-C",
            str(source_tree),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "add pd and native cpu donor",
        ]
    ).ok

    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return {**BINDING, "model": "Qwen/Qwen3-0.6B"}

    async def fake_router(catalog, body):
        return [
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "epp-router", "namespace": "cache"},
                "spec": {
                    "replicas": 1,
                    "template": {
                        "spec": {
                            "volumes": [{"name": "plugins", "configMap": {"name": "epp-plugins"}}],
                            "containers": [
                                {
                                    "name": "epp",
                                    "image": "router:pinned",
                                    "env": [
                                        {
                                            "name": "HF_TOKEN",
                                            "valueFrom": {
                                                "secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}
                                            },
                                        },
                                        {"name": "NAMESPACE", "value": "cache"},
                                    ],
                                }
                            ],
                        }
                    },
                },
            },
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "epp-plugins", "namespace": "cache"},
                "data": {
                    "precise-prefix-cache-routing-plugins.yaml": yaml.safe_dump(
                        {
                            "apiVersion": "llm-d.ai/v1",
                            "kind": "EndpointPickerConfig",
                            "plugins": [
                                {"type": "token-producer", "parameters": {"modelName": "Qwen/Qwen3-32B"}},
                                {"type": "prefix-cache-affinity-filter"},
                            ],
                            "schedulingProfiles": [
                                {"name": "default", "plugins": [{"pluginRef": "prefix-cache-affinity-filter"}]}
                            ],
                        },
                        sort_keys=False,
                    )
                },
            },
        ]

    async def target(request, body, parsed):
        assert not any(
            ref["kind"] == "Secret" and ref["name"] == "llm-d-hf-token"
            for ref in composition.resource_references(parsed)
        )
        return {"warnings": [], "level": "device-count", "demand": {}, "available": {}}

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "render_router", fake_router)
    monkeypatch.setattr(composition, "check_target", target)
    monkeypatch.setattr(
        composition, "resolve_cluster_vllm_image", lambda _cid: "registry.internal:5000/org/vllm-xpu:cluster"
    )

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        result = await composition.compose(
            None,
            {
                "commit": catalog["commit"],
                "clusterId": "fixture",
                "namespace": "cache",
                "units": [{"path": "guides/pd-disaggregation/modelserver/xpu/vllm/base"}],
                "guideSelection": {"accelerator": "xpu"},
                "nativeCpuCacheGiB": 4,
                "validateCluster": False,
            },
        )
        docs = list(yaml.safe_load_all(result["files"][0]["content"]))
        assert not any(
            ref["kind"] == "Secret" and ref["name"] == "llm-d-hf-token" for ref in composition.resource_references(docs)
        )
        for name in ("prefill", "decode"):
            deploy = next(d for d in docs if d["kind"] == "Deployment" and d["metadata"]["name"] == name)
            pod = deploy["spec"]["template"]["spec"]
            ms = pod["containers"][0]
            probe = pod["initContainers"][0]
            assert ms["image"] == "registry.internal:5000/org/vllm-xpu:cluster"
            assert probe["name"] == "lens-kv-connector-check"
            assert probe["image"] == "registry.internal:5000/org/vllm-xpu:cluster"
            assert probe["env"] == [{"name": "VLLM_USE_V1", "value": "1"}]
            assert "volumeMounts" not in probe
            kv_cfg = json.loads(ms["args"][ms["args"].index("--kv-transfer-config") + 1])
            assert kv_cfg["kv_connector"] == "MultiConnector"
            assert kv_cfg["kv_connector_extra_config"]["connectors"][1]["kv_connector"] == "OffloadingConnector"
        epp_deploy = next(d for d in docs if d["kind"] == "Deployment" and d["metadata"]["name"] == "epp-router")
        epp = epp_deploy["spec"]["template"]["spec"]["containers"][0]
        assert epp["env"] == [{"name": "NAMESPACE", "value": "cache"}]
        assert "volumeMounts" not in epp
        cm = next(d for d in docs if d["kind"] == "ConfigMap" and d["metadata"]["name"] == "epp-plugins")
        epp_cfg = yaml.safe_load(cm["data"]["precise-prefix-cache-routing-plugins.yaml"])
        assert epp_cfg["plugins"][0]["parameters"]["modelName"] == "Qwen/Qwen3-0.6B"

    asyncio.run(run())


def test_apply_cluster_static_tolerations_covers_lws_leader_and_gpu_vs_non_gpu_workloads():
    gpu_tol = {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    nodes = [
        {
            "metadata": {"name": "cpu-1"},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "16"},
            },
        },
        {
            "metadata": {"name": "gpu-1"},
            "spec": {
                "taints": [
                    {"key": "nvidia.com/gpu", "effect": "NoSchedule"},
                    {"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"},
                ]
            },
            "status": {
                "conditions": [
                    {"type": "Ready", "status": "True"},
                    {"type": "DiskPressure", "status": "True"},
                ],
                "allocatable": {"nvidia.com/gpu": "4"},
            },
        },
        {
            "metadata": {"name": "gpu-2"},
            "spec": {"taints": [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}]},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"nvidia.com/gpu": "4"},
            },
        },
    ]
    lws = {
        "apiVersion": "leaderworkerset.x-k8s.io/v1",
        "kind": "LeaderWorkerSet",
        "metadata": {"name": "pd-lws", "namespace": "cache"},
        "spec": {
            "replicas": 1,
            "leaderWorkerTemplate": {
                "size": 2,
                "leaderTemplate": {
                    "spec": {"containers": [{"name": "modelserver", "resources": {"limits": {"nvidia.com/gpu": 1}}}]}
                },
                "workerTemplate": {
                    "spec": {
                        "tolerations": [{"key": "user.example/keep", "operator": "Exists", "effect": "NoSchedule"}],
                        "containers": [{"name": "modelserver", "resources": {"limits": {"nvidia.com/gpu": 1}}}],
                    }
                },
            },
        },
    }
    epp = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "epp-router", "namespace": "cache"},
        "spec": {"replicas": 1, "template": {"spec": {"containers": [{"name": "epp", "image": "epp:v1"}]}}},
    }
    parsed = [lws, epp]
    composition._apply_cluster_static_tolerations(parsed, nodes)

    leader_tols = lws["spec"]["leaderWorkerTemplate"]["leaderTemplate"]["spec"]["tolerations"]
    worker_tols = lws["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["tolerations"]
    assert leader_tols == [gpu_tol]
    assert worker_tols == [
        {"key": "user.example/keep", "operator": "Exists", "effect": "NoSchedule"},
        gpu_tol,
    ]
    assert "tolerations" not in epp["spec"]["template"]["spec"]


def test_compose_injects_tolerations_before_checksum_reuses_nodes_and_preserves_final_yaml(source_tree, monkeypatch):
    node_get_calls = 0
    nodes_payload = {
        "items": [
            {
                "metadata": {"name": "gpu-only-1"},
                "spec": {"taints": [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}]},
                "status": {
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "allocatable": {"nvidia.com/gpu": "4", "cpu": "16", "pods": "110"},
                },
            }
        ]
    }

    async def authorized(request, body):
        return source_tree, await catalog_module.inventory(source_tree)

    async def binding(request, body):
        return BINDING

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def fake_kubectl(args, **kwargs):
        nonlocal node_get_calls
        if args[:2] == ["get", "nodes"]:
            node_get_calls += 1
            return SimpleNamespace(ok=True, stdout=json.dumps(nodes_payload), stderr="")
        if args[:2] == ["get", "pods"]:
            return SimpleNamespace(ok=True, stdout='{"items":[]}', stderr="")
        return SimpleNamespace(ok=True, stdout='{"items":[]}', stderr="")

    monkeypatch.setattr(composition, "authorized_inventory", authorized)
    monkeypatch.setattr(composition, "model_binding", binding)
    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", fake_kubectl)

    async def run():
        catalog = await catalog_module.inventory(source_tree)
        body = {
            "commit": catalog["commit"],
            "clusterId": "fixture",
            "clusterSessionId": "session",
            "namespace": "cache",
            "units": [{"path": "guides/optimized-baseline/modelserver/overlay"}],
            "validateCluster": False,
        }
        result = await composition.compose(None, body)
        # Reused prefetched nodes between compose() and check_target(): only 1 kubectl get nodes call.
        assert node_get_calls == 1
        rendered_docs = list(yaml.safe_load_all(result["files"][0]["content"]))
        dep = next(d for d in rendered_docs if d["kind"] == "Deployment")
        assert dep["spec"]["template"]["spec"]["tolerations"] == [
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
        ]

        # User finalConfiguration edits (removing tolerations) are preserved verbatim.
        edited_yaml = result["files"][0]["content"].replace(
            "effect: NoSchedule\n        key: nvidia.com/gpu\n        operator: Exists",
            "effect: PreferNoSchedule\n        key: custom.io/user\n        operator: Exists",
        )
        edited_yaml_docs = list(yaml.safe_load_all(result["files"][0]["content"]))
        for d in edited_yaml_docs:
            if d["kind"] == "Deployment":
                d["spec"]["template"]["spec"]["tolerations"] = [
                    {"key": "custom.io/user", "operator": "Exists", "effect": "PreferNoSchedule"}
                ]
        edited_body = {
            **body,
            "finalConfiguration": {
                "baseChecksum": result["compositionChecksum"],
                "content": yaml.safe_dump_all(edited_yaml_docs, sort_keys=False),
            },
        }
        regenerated = await composition.compose(None, edited_body)
        regen_docs = list(yaml.safe_load_all(regenerated["files"][0]["content"]))
        regen_dep = next(d for d in regen_docs if d["kind"] == "Deployment")
        assert regen_dep["spec"]["template"]["spec"]["tolerations"] == [
            {"key": "custom.io/user", "operator": "Exists", "effect": "PreferNoSchedule"}
        ]
        del edited_yaml

    asyncio.run(run())


def test_check_target_fails_fast_when_zero_healthy_schedulable_nodes_remain(monkeypatch):
    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    pressured_nodes = [
        {
            "metadata": {"name": "node-disk"},
            "status": {
                "conditions": [
                    {"type": "Ready", "status": "True"},
                    {"type": "DiskPressure", "status": "True"},
                ],
                "allocatable": {"nvidia.com/gpu": "4", "pods": "110"},
            },
        }
    ]

    async def kubectl_zero_healthy(args, **kwargs):
        if args[1] == "nodes":
            return SimpleNamespace(ok=True, stdout=json.dumps({"items": pressured_nodes}))
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_zero_healthy)
    parsed = [workload()]
    body = {"clusterId": "fixture", "clusterSessionId": "session"}
    with pytest.raises(GuideError, match="0/1 schedulable healthy nodes available.*DiskPressure=True"):
        asyncio.run(composition.check_target(None, body, parsed))

    # Partial pressure (1 healthy + 1 pressured) succeeds.
    mixed_nodes = [
        *pressured_nodes,
        {
            "metadata": {"name": "node-ok"},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"nvidia.com/gpu": "4", "pods": "110"},
            },
        },
    ]

    async def kubectl_partial(args, **kwargs):
        if args[1] == "nodes":
            return SimpleNamespace(ok=True, stdout=json.dumps({"items": mixed_nodes}))
        return SimpleNamespace(ok=True, stdout='{"items":[]}')

    monkeypatch.setattr(composition, "run_kubectl", kubectl_partial)
    res = asyncio.run(composition.check_target(None, body, parsed))
    assert res["level"] == "device-count"


def test_apply_cluster_static_tolerations_supports_dra_profiles_and_cp_plus_gpu_only_workers():
    intel_tol = {"key": "intel.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    nodes = [
        {
            "metadata": {"name": "cp-1"},
            "spec": {"taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}]},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "8"},
            },
        },
        {
            "metadata": {"name": "xpu-1", "labels": {"intel.feature.node.kubernetes.io/gpu": "true"}},
            "spec": {"taints": [{"key": "intel.com/gpu", "effect": "NoSchedule"}]},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "32"},
            },
        },
        {
            "metadata": {"name": "xpu-2", "labels": {"intel.feature.node.kubernetes.io/gpu": "true"}},
            "spec": {"taints": [{"key": "intel.com/gpu", "effect": "NoSchedule"}]},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "32"},
            },
        },
    ]
    dra_docs = dra_workloads()
    epp = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "epp-proxy", "namespace": "cache"},
        "spec": {"replicas": 1, "template": {"spec": {"containers": [{"name": "epp", "image": "epp:v1"}]}}},
    }
    parsed = [*dra_docs, epp]
    composition._apply_cluster_static_tolerations(parsed, nodes)

    for dep in (dra_docs[0], dra_docs[2], epp):
        assert dep["spec"]["template"]["spec"]["tolerations"] == [intel_tol]


def test_check_target_403_and_prometheus_unavailable_degrades_gracefully_for_gpu_and_constrained_workloads(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import slice_capacity

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")

    unreachable_inv = PrometheusNodeInventory(reachable=False)
    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    monkeypatch.setattr(
        slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=unreachable_inv)
    )

    body = {"clusterId": "fixture", "clusterSessionId": "session"}

    # Unconstrained NVIDIA GPU demand -> succeeds with available=None, level="unverified".
    unconstrained = [workload(replicas=1)]
    unconstrained[0]["spec"]["template"]["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": 2}}
    result = asyncio.run(composition.check_target(None, body, unconstrained))
    assert result["demand"] == {"nvidia.com/gpu": 2.0}
    assert result["available"] is None
    assert result["level"] == "unverified"
    assert any("403" in w and "Prometheus" in w and "Kubernetes" in w for w in result["warnings"])
    assert any("unverified" in note.lower() for note in result["unmodeled"])
    assert len(result["unmodeled"]) == len(dict.fromkeys(result["unmodeled"]))

    # Constrained Deployment (nodeSelector) -> succeeds via placement_preflight(complete=False).
    constrained = deepcopy(unconstrained)
    constrained[0]["spec"]["template"]["spec"]["nodeSelector"] = {"nvidia.com/gpu.product": "NVIDIA-H100"}
    constrained_result = asyncio.run(composition.check_target(None, body, constrained))
    assert constrained_result["available"] is None
    assert constrained_result["level"] == "unverified"
    assert "Cluster inventory is incomplete or inaccessible" in constrained_result["unmodeled"]
    assert any("unverified" in note.lower() for note in constrained_result["unmodeled"])
    assert len(constrained_result["unmodeled"]) == len(dict.fromkeys(constrained_result["unmodeled"]))

    # Constrained DisaggregatedSet -> also succeeds with complete=False unmodeled note.
    disagg = [
        {
            "apiVersion": "llm-d.ai/v1alpha1",
            "kind": "DisaggregatedSet",
            "metadata": {"name": "disagg", "namespace": "cache"},
            "spec": {
                "slices": 1,
                "roles": [
                    {
                        "name": "decode",
                        "spec": {
                            "replicas": 1,
                            "leaderWorkerTemplate": {
                                "size": 1,
                                "workerTemplate": {
                                    "spec": {
                                        "containers": [
                                            {"name": "modelserver", "resources": {"limits": {"nvidia.com/gpu": 2}}}
                                        ]
                                    }
                                },
                            },
                        },
                    }
                ],
            },
        }
    ]
    disagg_result = asyncio.run(composition.check_target(None, body, disagg))
    assert disagg_result["demand"] == {"nvidia.com/gpu": 2.0}
    assert disagg_result["available"] is None
    assert disagg_result["level"] == "unverified"
    assert "Cluster inventory is incomplete or inaccessible" in disagg_result["unmodeled"]


@pytest.mark.parametrize(
    "overview_case",
    ["raises", "empty", "ambiguous", "missing_usable_gpu", "insufficient_usable_gpu"],
)
def test_check_target_403_and_prometheus_unavailable_degrades_cleanly_for_dra(monkeypatch, overview_case):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import slice_capacity

    parsed = dra_workloads()
    body = {"clusterId": "fixture", "clusterSessionId": "session"}

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")

    async def overview(_):
        if overview_case == "raises":
            raise RuntimeError("overview unavailable")
        if overview_case == "empty":
            return {"hardware": {}}
        if overview_case == "ambiguous":
            return {
                "hardware": {
                    "accelerators": [{"id": "intel-xpu", "gpuCount": 4}, {"id": "nvidia", "gpuCount": 2}],
                    "usableGpuCount": 4,
                }
            }
        if overview_case == "insufficient_usable_gpu":
            return {"hardware": {"accelerators": [{"id": "intel-xpu", "gpuCount": 4}], "usableGpuCount": 1}}
        return {"hardware": {"accelerators": [{"id": "intel-xpu", "gpuCount": 4}], "usableGpuCount": None}}

    unreachable_inv = PrometheusNodeInventory(reachable=False)
    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    monkeypatch.setattr(
        slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=unreachable_inv)
    )
    monkeypatch.setattr("llm_d_lens.cluster.registry.require_cluster", lambda _: SimpleNamespace(id="fixture"))
    monkeypatch.setattr("llm_d_lens.cluster.service.build_overview", overview)

    result = asyncio.run(composition.check_target(None, body, parsed))
    assert result["demand"] == {"dra:intel-xpu": 2}
    assert result["available"] is None
    assert result["level"] == "unverified"
    assert "DRA allocation" in result["unmodeled"]
    assert any("unverified" in note.lower() for note in result["unmodeled"])
    assert any("403" in w and "Prometheus" in w for w in result["warnings"])

    # When inventory_source != "unavailable", strict DRA verification remains enforced.
    async def kubectl_ok(args, **kwargs):
        return SimpleNamespace(ok=True, stdout='{"items": []}')

    monkeypatch.setattr(composition, "run_kubectl", kubectl_ok)
    with pytest.raises((GuideError, RuntimeError)):
        asyncio.run(composition.check_target(None, body, parsed))


def test_check_target_403_fallback_regressions_401_502_insufficient_gpus_and_budget(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import slice_capacity

    parsed = [workload(replicas=1)]
    parsed[0]["spec"]["template"]["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": 2}}
    body = {"clusterId": "fixture", "clusterSessionId": "session"}

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    monkeypatch.setattr(composition, "validate_planning_session", session)

    # 401 still raises 401.
    async def kubectl_401(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="error: You must be logged in to the server (Unauthorized)")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_401)
    with pytest.raises(GuideError) as exc_401:
        asyncio.run(composition.check_target(None, body, parsed))
    assert exc_401.value.status == 401

    # Non-403 failure (e.g. API server unreachable) still raises 502.
    async def kubectl_502(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Unable to connect to the server: dial tcp: i/o timeout")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_502)
    with pytest.raises(GuideError) as exc_502:
        asyncio.run(composition.check_target(None, body, parsed))
    assert exc_502.value.status == 502

    # Mixed 403 on nodes + 502 on pods must NOT mask the 502 as a 403 fallback.
    async def kubectl_nodes_403_pods_502(args, **kwargs):
        if args[1] == "nodes":
            return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")
        return SimpleNamespace(ok=False, stdout="", stderr="Unable to connect to the server: dial tcp: i/o timeout")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_nodes_403_pods_502)
    with pytest.raises(GuideError) as exc_mixed:
        asyncio.run(composition.check_target(None, body, parsed))
    assert exc_mixed.value.status == 502

    # Reachable Prometheus with insufficient GPUs still raises GuideError.
    insufficient_inv = PrometheusNodeInventory(
        reachable=True,
        all_nodes=[
            {
                "name": "gpu-1",
                "role": "worker",
                "ready": True,
                "schedulingDisabled": False,
                "cpu": 16,
                "memoryBytes": 64 * 1024 * 1024 * 1024,
                "gpuByProfile": {"nvidia": 2},
                "gpuModelsByProfile": {"nvidia": ["NVIDIA-H100"]},
            }
        ],
        allocatable_by_node={
            "gpu-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"nvidia": 2}}
        },
        allocated_gpu_by_node={"gpu-1": 1},
    )

    async def kubectl_403(args, **kwargs):
        return SimpleNamespace(ok=False, stdout="", stderr="Error from server (Forbidden): is forbidden")

    monkeypatch.setattr(composition, "run_kubectl", kubectl_403)
    monkeypatch.setattr(
        slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=insufficient_inv)
    )
    with pytest.raises(GuideError, match="only 1 currently available"):
        asyncio.run(composition.check_target(None, body, parsed))

    # maxDevices budget violation still raises GuideError even under 403 + Prometheus unavailable.
    unreachable_inv = PrometheusNodeInventory(reachable=False)
    monkeypatch.setattr(
        slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=unreachable_inv)
    )
    budget_body = {**body, "deploymentIntent": {"maxDevices": 1}}
    with pytest.raises(GuideError, match="above the budget"):
        asyncio.run(composition.check_target(None, budget_body, parsed))


def _autoscaling_catalog(guide="workload-autoscaling/keda-epp"):
    return {"assets": [{"path": "guides/scaling/unit", "guide": guide}]}


def _autoscaling_units():
    return [{"path": "guides/scaling/unit"}]


def test_validate_autoscaling_request_allows_requests_without_autoscaling_guides():
    composition.validate_autoscaling_request(
        [{"path": "guides/optimized-baseline/unit"}],
        {"assets": [{"path": "guides/optimized-baseline/unit", "guide": "optimized-baseline"}]},
        {},
    )


def test_validate_autoscaling_request_rejects_enabled_flag_without_autoscaling_unit():
    with pytest.raises(GuideError, match="workload-autoscaling/keda-epp must be included"):
        composition.validate_autoscaling_request(
            [{"path": "guides/optimized-baseline/unit"}],
            {"assets": [{"path": "guides/optimized-baseline/unit", "guide": "optimized-baseline"}]},
            {"autoscalingEnabled": True},
        )


def test_validate_autoscaling_request_rejects_pd_disaggregation():
    pd_catalog = {
        "assets": [
            {"path": "guides/pd/unit", "guide": "pd-disaggregation"},
            {"path": "guides/scaling/unit", "guide": "workload-autoscaling/keda-epp"},
        ]
    }
    with pytest.raises(GuideError, match="Prefill / Decode separation"):
        composition.validate_autoscaling_request(
            [{"path": "guides/pd/unit"}, {"path": "guides/scaling/unit"}],
            pd_catalog,
            {"autoscalingEnabled": True},
        )
    with pytest.raises(GuideError, match="Prefill / Decode separation"):
        composition.validate_autoscaling_request(
            _autoscaling_units(),
            _autoscaling_catalog(),
            {"autoscalingEnabled": True, "guideSelection": {"capabilities": {"transfer": True}}},
        )


def test_validate_autoscaling_request_rejects_disabled_autoscaling():
    with pytest.raises(GuideError, match="Automatic scaling is disabled"):
        composition.validate_autoscaling_request(_autoscaling_units(), _autoscaling_catalog(), {})


def test_validate_autoscaling_request_rejects_unsupported_autoscaling_guide():
    catalog = _autoscaling_catalog(guide="workload-autoscaling/keda-epp-token-aware")
    with pytest.raises(GuideError, match="Only workload-autoscaling/keda-epp"):
        composition.validate_autoscaling_request(_autoscaling_units(), catalog, {"autoscalingEnabled": True})


def test_validate_autoscaling_request_rejects_non_inflight_signal():
    body = {
        "autoscalingEnabled": True,
        "variables": {"workload-autoscaling/keda-epp": {"SIGNAL": "saturation"}},
    }
    with pytest.raises(GuideError, match="in-flight scaling signal"):
        composition.validate_autoscaling_request(_autoscaling_units(), _autoscaling_catalog(), body)


def test_validate_autoscaling_request_allows_inflight_keda_epp():
    composition.validate_autoscaling_request(_autoscaling_units(), _autoscaling_catalog(), {"autoscalingEnabled": True})
    composition.validate_autoscaling_request(
        _autoscaling_units(),
        _autoscaling_catalog(),
        {"autoscalingEnabled": True, "variables": {"workload-autoscaling/keda-epp": {"SIGNAL": "inflight"}}},
    )
    with pytest.raises(GuideError, match="cannot be combined with predicted latency routing"):
        composition.validate_autoscaling_request(
            _autoscaling_units(),
            _autoscaling_catalog(),
            {
                "autoscalingEnabled": True,
                "router": {
                    "values": [{"path": "guides/predicted-latency-routing/router/predicted-latency.values.yaml"}]
                },
            },
        )


def _scaled_workloads(gpus=2, replicas=1, max_replicas=8):
    decode = workload(name="optimized-baseline-rocm-vllm-decode", role="decode", replicas=replicas)
    decode["spec"]["template"]["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": gpus}}
    scaled = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": "optimized-baseline-keda-epp", "namespace": "cache"},
        "spec": {
            "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": "missing-decode"},
            "minReplicaCount": 1,
            "maxReplicaCount": max_replicas,
            "triggers": [{"type": "prometheus", "metadata": {"serverAddress": "http://default:9090"}}],
        },
    }
    return [decode, scaled]


def test_bind_autoscaling_targets_uses_rendered_workload_and_cluster_prometheus(monkeypatch):
    from llm_d_lens.monitoring import service_links

    parsed = _scaled_workloads()
    monkeypatch.setattr(
        service_links,
        "monitoring_service_reference",
        lambda cluster_id, kind: {"namespace": "observability", "service": "prom", "port": None},
    )
    composition.bind_autoscaling_targets(parsed, "cluster-a")
    spec = parsed[1]["spec"]
    assert spec["scaleTargetRef"] == {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "name": "optimized-baseline-rocm-vllm-decode",
    }
    assert spec["triggers"][0]["metadata"]["serverAddress"] == "http://prom.observability.svc.cluster.local:9090"

    ambiguous = [*_scaled_workloads(), workload(name="second-decode", role="decode")]
    with pytest.raises(GuideError, match="exactly one model-server workload"):
        composition.bind_autoscaling_targets(ambiguous, "cluster-a")

    disaggregated = {
        "apiVersion": "llmd.ai/v1alpha1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd-serving", "namespace": "cache"},
        "spec": {
            "roles": [
                {
                    "name": "decode",
                    "spec": {
                        "replicas": 1,
                        "leaderWorkerTemplate": {
                            "workerTemplate": {"spec": {"containers": [{"name": "modelserver", "image": "vllm:test"}]}}
                        },
                    },
                }
            ]
        },
    }
    epp_router = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "llm-d-epp", "namespace": "cache"},
        "spec": {"replicas": 1, "template": {"spec": {"containers": [{"name": "epp", "image": "epp:test"}]}}},
    }
    pd_with_router = [disaggregated, epp_router, deepcopy(_scaled_workloads()[1])]
    with pytest.raises(GuideError, match="exactly one model-server workload"):
        composition.bind_autoscaling_targets(pd_with_router, "cluster-a")


def test_fit_autoscalers_lowers_max_replicas_to_capacity_and_budget():
    parsed = _scaled_workloads(replicas=8)
    parsed[1]["spec"]["scaleTargetRef"]["name"] = "optimized-baseline-rocm-vllm-decode"

    warnings = composition.fit_autoscalers(parsed, None, 10)
    assert parsed[1]["spec"]["maxReplicaCount"] == 5
    assert parsed[0]["spec"]["replicas"] == 5
    assert "from 8 to 5" in warnings[0] and "budget of 10" in warnings[0]

    warnings = composition.fit_autoscalers(parsed, {"nvidia.com/gpu": 6}, 10)
    assert parsed[1]["spec"]["maxReplicaCount"] == 3
    assert "from 5 to 3" in warnings[0] and "available devices" in warnings[0]
    assert composition.accelerator_demand(parsed)[0] == {"nvidia.com/gpu": 6}

    assert composition.fit_autoscalers(parsed, {"nvidia.com/gpu": 6}, None) == []
    assert composition.fit_autoscalers([workload()], {}, 1) == []


def test_check_target_sizes_autoscaling_headroom_to_free_devices(monkeypatch):
    parsed = _scaled_workloads()
    parsed[1]["spec"]["scaleTargetRef"]["name"] = "optimized-baseline-rocm-vllm-decode"
    free = {"value": "4"}

    async def session(*_):
        return SimpleNamespace(server_id="fixture")

    async def kubectl(args, **kwargs):
        nodes = [
            {
                "metadata": {"name": "gpu-node"},
                "status": {
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "allocatable": {"nvidia.com/gpu": free["value"], "pods": "110"},
                },
            }
        ]
        return SimpleNamespace(ok=True, stdout=json.dumps({"items": nodes if args[1] == "nodes" else []}))

    monkeypatch.setattr(composition, "validate_planning_session", session)
    monkeypatch.setattr(composition, "run_kubectl", kubectl)
    body = {"clusterId": "fixture", "clusterSessionId": "session"}
    result = asyncio.run(composition.check_target(None, body, parsed))
    assert parsed[1]["spec"]["maxReplicaCount"] == 2
    assert result["demand"] == {"nvidia.com/gpu": 4}
    assert any("from 8 to 2" in warning for warning in result["warnings"])

    free["value"] = "1"
    with pytest.raises(GuideError, match="only 1 currently available"):
        asyncio.run(composition.check_target(None, body, parsed))
