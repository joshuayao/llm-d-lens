from types import SimpleNamespace

import pytest

from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
from llm_d_lens.deploy.contracts import (
    DeployableConfiguration,
    DeploymentPreparedPlan,
    DeploymentRun,
    DeploymentRunCreateRequest,
)


@pytest.mark.asyncio
async def test_verified_namespace_binding_pins_prepared_namespace_for_non_admin():
    from llm_d_lens.deploy import capabilities
    from llm_d_lens.deploy.application import DeploymentRunManager

    capabilities.clear_verified_namespaces()
    capabilities.record_verified_namespace("cluster", "lens-deploy-68", agentic_deployment_run_id="agentic-1")
    case = SimpleNamespace(
        create_request=SimpleNamespace(
            provenance={}, deployment_policy=SimpleNamespace(value={"deployment_name": "demo"})
        )
    )
    run = SimpleNamespace(cases=[case], provenance={})
    request = SimpleNamespace(provenance={"agentic_deployment_run_id": "agentic-1"}, prepared_plan_id=None)
    manager = SimpleNamespace(store=SimpleNamespace(list_executions=lambda: []))

    async with DeploymentRunManager.verified_namespace_binding(manager, run, request, "cluster", None):
        pass

    assert case.create_request.deployment_policy.value["namespace_policy"] == {"exact": "lens-deploy-68"}
    assert run.provenance["target_namespace"] == "lens-deploy-68"


def test_plan_round_trip_and_atomic_run_creation():
    dao = DeploymentPlanDao()
    plan = dao.create(
        DeploymentPreparedPlan(
            cluster_id="cluster", digest="sha256:test", payload={"manifest": "saved"}, preflight={"status": "unknown"}
        )
    )
    assert dao.get(plan.id).payload == {"manifest": "saved"}
    configuration = DeployableConfiguration(
        type="pd", format="manifest", provider_ref="pd-disaggregation", checksum="checksum", content={}
    )
    run = DeploymentRun(source_configurations=[configuration])
    assert dao.consume(plan.id, plan.digest, run) == run.id
    assert dao.consume(plan.id, plan.digest, DeploymentRun(source_configurations=[configuration])) == run.id
    assert dao.get(plan.id).status == "consumed"


def test_plan_digest_mismatch_cannot_create_run():
    dao = DeploymentPlanDao()
    plan = dao.create(DeploymentPreparedPlan(cluster_id="cluster", digest="sha256:test", payload={}, preflight={}))
    configuration = DeployableConfiguration(
        type="pd", format="manifest", provider_ref="pd-disaggregation", checksum="checksum", content={}
    )
    with pytest.raises(ValueError, match="digest changed"):
        dao.consume(plan.id, "wrong", DeploymentRun(source_configurations=[configuration]))
    assert dao.get(plan.id).status == "prepared"


@pytest.mark.asyncio
async def test_agentic_inline_router_waits_for_review_then_submits_exact_plan(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.agentic.models import AgenticApprovalRequest
    from llm_d_lens.agentic.source_plan import reviewed_deployment
    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.contracts import DeploymentRunCreateRequest

    manifest = "kind: DisaggregatedSet\nmetadata: {name: serving}\n"
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="source-composition",
        content={"officialGuide": {"renderedManifest": manifest}},
        checksum="source",
    )
    request = DeploymentRunCreateRequest(configurations=[configuration])
    plan = DeploymentPreparedPlan(
        cluster_id="cluster",
        digest="sha256:frozen",
        preflight={"status": "unknown"},
        payload={
            "artifacts": [
                {
                    "context": {"namespace": "serving"},
                    "manifest": manifest,
                    "artifact": {
                        "guide_id": "source-composition",
                        "deployment_contract": {},
                        "source_ref": "commit",
                        "manifest_checksum": "source",
                    },
                }
            ]
        },
    )
    manager = SimpleNamespace(start_run=AsyncMock())
    prepare = AsyncMock(return_value=plan)
    monkeypatch.setattr(prepared_plans, "prepare", prepare)
    run = Mock()
    run.model_copy.return_value.configuration_plan.validation = {}
    deployment, review = await reviewed_deployment(manager, run, request, "owner", None)
    assert deployment is None
    manager.start_run.assert_not_awaited()
    frozen = review.configuration_plan.validation["preparedDeployment"]
    assert frozen["cases"][0]["manifest"] == manifest
    assert prepared_plans.plan_documents(plan)[0]["kind"] == "DisaggregatedSet"
    approval = AgenticApprovalRequest(
        configuration_checksum="source",
        prepared_plan_id=frozen["id"],
        expected_plan_digest=frozen["digest"],
        acknowledge_unknown=True,
    )
    await reviewed_deployment(manager, run, request, "owner", approval)
    prepare.assert_awaited_once_with(manager, request, owner_user_id="owner")
    manager.start_run.assert_awaited_once_with(request, owner_user_id="owner")
    assert (request.prepared_plan_id, request.expected_plan_digest, request.acknowledge_unknown) == (
        plan.id,
        plan.digest,
        True,
    )


@pytest.mark.parametrize(
    "kind,metadata",
    [
        ("Secret", {"name": "secret"}),
        ("Namespace", {"name": "other"}),
        ("Service", {"name": "service", "namespace": "other"}),
    ],
)
def test_review_rejects_nested_secrets_and_namespace_escape(kind, metadata):
    from llm_d_lens.deploy.providers.deployment_bundle import validate_review_resources

    document = {"kind": "List", "items": [{"apiVersion": "v1", "kind": kind, "metadata": metadata}]}
    with pytest.raises(ValueError):
        validate_review_resources([document], "reviewed")
    validate_review_resources([{"apiVersion": "v1", "kind": "Service", "metadata": {"name": "router"}}], "reviewed")


def test_request_identity_binds_runtime_and_allows_only_session_renewal():
    from llm_d_lens.deploy.contracts import DeploymentRunCreateRequest, RuntimeBinding
    from llm_d_lens.deploy.prepared_plans import request_identity

    configuration = DeployableConfiguration(
        type="pd", format="manifest", provider_ref="pd-disaggregation", checksum="checksum", content={}
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration], provenance={"cluster_session_id": "old", "cluster_server_id": "cluster"}
    )
    original = request_identity(request)
    request.provenance["cluster_session_id"] = "new"
    request.prepared_plan_id = "reviewed"
    request.acknowledge_unknown = True
    assert request_identity(request) == original
    request.runtime_binding = RuntimeBinding(environment={"EXPERIMENT": "changed"})
    assert request_identity(request) != original


@pytest.mark.asyncio
async def test_chart_is_frozen_and_render_drift_rejected(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from llm_d_lens.deploy.providers import deployment_bundle as module

    monkeypatch.setattr(module, "prism_temp_root", lambda *args: tmp_path)
    values = "router: {}\n"
    bundle = {
        "schemaVersion": "guide-deployment-bundle.v1",
        "guide": "pd-disaggregation",
        "sourceCommit": "a" * 40,
        "helm": {
            "chart": "oci://example/chart",
            "version": "v1.0.0",
            "releaseName": "pd",
            "values": [{"name": "router-effective.yaml", "content": values, "checksum": module.text_checksum(values)}],
        },
        "resources": [],
    }
    manifest = "apiVersion: v1\nkind: Service\nmetadata:\n  name: router\n"
    commands = []

    async def runner(command):
        commands.append(command)
        if command[1] == "pull":
            (Path(command[-1]) / "router.tgz").write_bytes(b"frozen chart")
            return 0, "", ""
        if command[1] in {"template", "get"}:
            return 0, manifest, ""
        return 0, json.dumps({"manifest": manifest.replace("router", "changed")}), ""

    frozen = await module.freeze_deployment_bundle(
        bundle,
        guide=bundle["guide"],
        source_commit=bundle["sourceCommit"],
        namespace="reviewed",
        command_runner=runner,
        effective_values=values,
    )
    assert "frozen" not in bundle
    assert frozen["frozen"]["manifest"] == manifest
    with pytest.raises(ValueError, match="differs from the reviewed plan"):
        await module.validate_frozen_bundle(
            frozen,
            guide=bundle["guide"],
            source_commit=bundle["sourceCommit"],
            namespace="reviewed",
            command_runner=runner,
        )
    assert "--skip-crds" in commands[-1]
    await module.install_deployment_bundle(
        frozen,
        guide=bundle["guide"],
        source_commit=bundle["sourceCommit"],
        namespace="reviewed",
        command_runner=runner,
    )
    install = next(command for command in commands if command[1] == "upgrade")
    assert "--skip-crds" in install
    assert "--no-hooks" in install


@pytest.mark.asyncio
async def test_evaluation_waits_for_review_without_starting_deployment(monkeypatch, tmp_path):
    import importlib
    from unittest.mock import AsyncMock

    module = importlib.import_module("llm_d_lens.evaluation.router")
    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    workflow = {"id": "reviewed-evaluation", "status": "awaiting_review", "cases": []}
    monkeypatch.setattr(module, "_get", lambda *args: workflow)
    start = AsyncMock()
    monkeypatch.setattr(module.deployment_run_manager, "start_run", start)
    await module._execute_evaluation(workflow["id"])
    start.assert_not_called()
    assert workflow["status"] == "awaiting_review"


@pytest.mark.asyncio
async def test_prepare_confirm_and_materialize_reuse_the_reviewed_inputs(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.deploy import application, prepared_plans
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentCase,
        DeploymentCreateRequest,
        DeploymentRunCreateRequest,
    )
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        content={},
        checksum=configuration_checksum({}),
        provenance={"cluster_ref": {"id": "cluster"}},
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration], provenance={"cluster_session_id": "session", "cluster_server_id": "cluster"}
    )
    run = DeploymentRun(source_configurations=[configuration])
    run.cases = [
        DeploymentCase(
            run_id=run.id,
            ordinal=0,
            source_configuration_ordinal=0,
            provider_ref=configuration.provider_ref,
            component="pd",
            create_request=DeploymentCreateRequest(
                configuration_artifacts=[
                    ConfigurationArtifact(
                        schema_version="v1",
                        kind="pd",
                        provider_ref=configuration.provider_ref,
                        media_type="application/json",
                        content="{}",
                        checksum=configuration.checksum,
                    )
                ],
                provenance=dict(request.provenance),
            ),
        )
    ]
    manifest = "apiVersion: v1\nkind: Service\nmetadata:\n  name: reviewed\n"
    path = tmp_path / "workload.yaml"
    path.write_text(manifest)
    artifact = GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="saved",
        manifest_ref=str(path),
        deployment_contract={
            "deploymentBundle": {
                "frozen": {"manifest": manifest, "chartChecksum": "sha256:chart"},
                "helm": {"values": [{"content": "router: {}"}]},
                "resources": [],
            }
        },
    )
    worker = SimpleNamespace(prepare_case=AsyncMock(return_value=(artifact, {"namespace": "reviewed", "runtime": {}})))
    manager = SimpleNamespace(
        store=SimpleNamespace(get_run=Mock(return_value=run), create_run=Mock()),
        _worker=Mock(return_value=worker),
        worker_for_run=Mock(return_value=worker),
        _schedule_run=Mock(),
    )
    monkeypatch.setattr(
        prepared_plans, "require_active_session", lambda _: SimpleNamespace(id="renewed", server_id="cluster")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *args: {})
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *args: run)
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "unknown"}))
    plan = await prepared_plans.prepare(manager, request)
    review = prepared_plans.public_plan(plan)
    assert review["cases"][0]["storageResources"] == []
    assert review["cases"][0]["secretReference"] == {"mode": "none"}
    manager.store.create_run.assert_not_called()
    manager._schedule_run.assert_not_called()
    request.prepared_plan_id = plan.id
    request.expected_plan_digest = plan.digest
    with pytest.raises(ValueError, match="owner"):
        await prepared_plans.consume(manager, request, owner_user_id="another-owner")
    with pytest.raises(ValueError, match="acknowledged"):
        await prepared_plans.consume(manager, request)
    request.acknowledge_unknown = True
    changed = request.model_copy(deep=True)
    changed.failure_policy = "stop"
    with pytest.raises(ValueError, match="changed"):
        await prepared_plans.consume(manager, changed)
    changed = request.model_copy(deep=True)
    changed.expected_plan_digest = "sha256:wrong"
    with pytest.raises(ValueError, match="digest"):
        await prepared_plans.consume(manager, changed)
    await prepared_plans.consume(manager, request)
    await prepared_plans.consume(manager, request)
    manager._schedule_run.assert_called_once()
    saved = DeploymentPlanDao().get(plan.id)
    frozen_request = DeploymentCreateRequest.model_validate(saved.payload["run"]["cases"][0]["create_request"])
    frozen_request.provenance.update(
        {
            "_prepared_plan_id": plan.id,
            "_prepared_plan_digest": plan.digest,
            "_prepared_case_index": 0,
            "_prepared_acknowledge_unknown": True,
        }
    )
    materialized, context = await prepared_plans.execution_artifact(frozen_request)
    from pathlib import Path

    assert Path(materialized.manifest_ref).read_text() == manifest
    assert context["namespace"] == "reviewed"
    assert saved.payload["artifacts"][0]["artifact"]["deployment_contract"]["inlineMount"] is True
    assert saved.payload["artifacts"][0]["artifact"]["deployment_contract"]["preparedStorage"] == []
    worker.prepare_case.assert_awaited_once()


@pytest.mark.asyncio
async def test_shared_evaluation_reader_cannot_confirm_another_owners_plan(monkeypatch, tmp_path):
    import importlib

    from fastapi import HTTPException

    from llm_d_lens.evaluation.models import EvaluationPlanConfirmation

    module = importlib.import_module("llm_d_lens.evaluation.router")
    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        module, "_get", lambda *args: {"id": "review", "owner_user_id": "owner", "status": "awaiting_review"}
    )
    monkeypatch.setattr(module, "current_principal", lambda _: None)
    monkeypatch.setattr(module, "owner_for_create", lambda _: "reader")
    with pytest.raises(HTTPException) as error:
        await module.confirm_evaluation_plans("review", EvaluationPlanConfirmation(plan_digests={}), None)
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_reprepare_evaluation_replaces_stale_plans_and_preserves_ready_cases(monkeypatch):
    import importlib
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import prepared_plans

    module = importlib.import_module("llm_d_lens.evaluation.router")
    workflow = {
        "cases": [{"id": "new", "status": "queued"}, {"id": "ready", "status": "benchmarking", "execution_id": "live"}],
        "acknowledge_unknown": True,
    }
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum="x",
        content={"disaggregatedSet": {"slices": 2}},
    )
    monkeypatch.setattr(module, "_case_configuration", lambda *args: configuration)
    monkeypatch.setattr(module, "_evaluation_deployment_request", lambda *args: object())
    prepare = AsyncMock(return_value=SimpleNamespace(id="fresh", digest="sha256:fresh"))
    monkeypatch.setattr(prepared_plans, "prepare", prepare)
    monkeypatch.setattr(prepared_plans, "public_plan", lambda plan: {"id": plan.id, "digest": plan.digest})
    await module._prepare_evaluation_plans(workflow)
    prepare.assert_awaited_once()
    assert workflow["status"] == "awaiting_review"
    assert not workflow["acknowledge_unknown"]
    assert workflow["prepared_plans"][0]["id"] == "fresh"


def test_comparison_budget_requires_review_without_ds():
    from types import SimpleNamespace

    from llm_d_lens.deploy.prepared_plans import requires_prepared_plan

    assert requires_prepared_plan(
        [SimpleNamespace(content={"comparisonBudget": {"resource": "example.com/device", "quantity": 4}})]
    )
    assert not requires_prepared_plan([SimpleNamespace(content={})])


def test_slice_preview_summarizes_reviewed_ds_case():
    import yaml

    from llm_d_lens.deploy.prepared_plans import slice_preview

    def role(name, devices):
        return {
            "name": name,
            "spec": {
                "replicas": 1,
                "leaderWorkerTemplate": {
                    "workerTemplate": {
                        "spec": {"containers": [{"resources": {"limits": {"example.com/device": devices}}}]}
                    }
                },
            },
        }

    manifest = yaml.safe_dump(
        {
            "kind": "DisaggregatedSet",
            "metadata": {"name": "pd"},
            "spec": {
                "slices": 2,
                "placementPolicy": {"type": "ExclusiveSlice", "topology": "zone"},
                "roles": [role("prefill", 1), role("decode", 4)],
            },
        }
    )
    plan = DeploymentPreparedPlan(
        cluster_id="cluster",
        digest="sha256:test",
        payload={
            "artifacts": [
                {
                    "manifest": manifest,
                    "artifact": {
                        "deployment_contract": {
                            "deploymentBundle": {"helm": {"values": [{"content": "type: topology-affinity-scorer"}]}}
                        }
                    },
                }
            ]
        },
        preflight={},
    )
    nodes = [
        {
            "metadata": {"name": name, "labels": {"zone": zone}},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"example.com/device": 5, "pods": 10},
            },
        }
        for name, zone in (("a1", "a"), ("b1", "b"))
    ]
    assignments = [{"workload": "pd", "slice": 1, "role": "decode", "group": 0, "rank": 0, "node": "b1", "domain": "b"}]
    preview = slice_preview(plan, 0, assignments, nodes, [])
    assert preview["slices"] == 2 and preview["maxFeasibleSlices"] == 2
    assert preview["sliceRouting"] == "prefer"
    assert preview["sliceRequests"] == {"example.com/device": 5}
    assert [item["name"] for item in preview["roles"]] == ["prefill", "decode"]
    assert preview["placement"] == [
        {"slice": 1, "pods": [{"role": "decode", "group": 0, "rank": 0, "node": "b1", "domain": "b"}]}
    ]


def test_restart_request_clears_consumed_binding_without_mutating_history():
    from types import SimpleNamespace

    from llm_d_lens.deploy.prepared_plans import restart_request

    config = DeployableConfiguration(
        type="pd", format="manifest", provider_ref="pd-disaggregation", checksum="checksum", content={}
    )
    run = SimpleNamespace(
        id="run",
        cases=[
            SimpleNamespace(
                id="case",
                status="failed",
                source_configuration_ordinal=0,
                create_request=SimpleNamespace(
                    provenance={
                        "namespace_claim_id": "claim-old",
                        "target_namespace": "lens-deploy-03",
                    }
                ),
            )
        ],
        source_configurations=[config],
        failure_policy="continue",
        provenance={
            "_prepared_plan_id": "old",
            "cluster_server_id": "cluster",
            "namespace_claim_id": "claim-old",
            "target_namespace": "lens-deploy-03",
        },
    )
    request = restart_request(run, "case")
    assert "_prepared_plan_id" not in request.provenance
    assert "namespace_claim_id" not in request.provenance
    assert request.provenance["target_namespace"] == "lens-deploy-03"
    assert request.provenance["retry_of"] == {"run_id": "run", "case_id": "case"}
    assert run.provenance["_prepared_plan_id"] == "old"


@pytest.mark.asyncio
async def test_consume_plan_only_without_configurations_verifies_digest_and_runs_frozen_plan(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from pydantic import ValidationError

    from llm_d_lens.deploy import application, prepared_plans
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentCase,
        DeploymentCreateRequest,
        DeploymentRunCreateRequest,
    )
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    with pytest.raises(ValidationError):
        DeploymentRunCreateRequest(configurations=[])

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        content={},
        checksum=configuration_checksum({}),
        provenance={"cluster_ref": {"id": "cluster"}, "deployment_name": "pd-bench"},
    )
    prepare_req = DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={"cluster_session_id": "session", "cluster_server_id": "cluster"},
    )
    run = DeploymentRun(source_configurations=[configuration])
    run.cases = [
        DeploymentCase(
            run_id=run.id,
            ordinal=0,
            source_configuration_ordinal=0,
            provider_ref=configuration.provider_ref,
            component="pd",
            create_request=DeploymentCreateRequest(
                configuration_artifacts=[
                    ConfigurationArtifact(
                        schema_version="v1",
                        kind="pd",
                        provider_ref=configuration.provider_ref,
                        media_type="application/json",
                        content="{}",
                        checksum=configuration.checksum,
                    )
                ],
                provenance={**prepare_req.provenance, "deployment_name": "pd-bench"},
            ),
        )
    ]
    manifest = "apiVersion: v1\nkind: Service\nmetadata:\n  name: reviewed\n"
    path = tmp_path / "workload.yaml"
    path.write_text(manifest)
    artifact = GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="saved",
        manifest_ref=str(path),
        deployment_contract={
            "deploymentBundle": {
                "frozen": {"manifest": manifest, "chartChecksum": "sha256:chart"},
                "helm": {"values": [{"content": "router: {}"}]},
                "resources": [],
            }
        },
    )
    worker = SimpleNamespace(
        prepare_case=AsyncMock(return_value=(artifact, {"namespace": "lens-deploy-72", "runtime": {}}))
    )
    manager = SimpleNamespace(
        store=SimpleNamespace(get_run=Mock(return_value=run), create_run=Mock(), list_executions=Mock(return_value=[])),
        _worker=Mock(return_value=worker),
        worker_for_run=Mock(return_value=worker),
        _schedule_run=Mock(),
    )
    monkeypatch.setattr(
        prepared_plans, "require_active_session", lambda _: SimpleNamespace(id="renewed", server_id="cluster")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *args: {})
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *args: run)
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "pass"}))

    plan = await prepared_plans.prepare(manager, prepare_req)
    review = prepared_plans.public_plan(plan)
    assert review["cases"][0]["namespace"] == "lens-deploy-72"
    assert review["cases"][0]["deploymentName"] == "pd-bench"

    plan_only = DeploymentRunCreateRequest(
        configurations=[],
        prepared_plan_id=plan.id,
        expected_plan_digest=plan.digest,
        provenance={"cluster_session_id": "renewed", "cluster_server_id": "cluster"},
    )
    saved = await prepared_plans.consume(manager, plan_only)
    assert saved.id == run.id
    manager._schedule_run.assert_called_once()


@pytest.mark.asyncio
async def test_prepared_plan_preflight_handles_non_admin_403_fallbacks_and_401(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import yaml

    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.deploy import prepared_plans, slice_capacity

    manifest = yaml.safe_dump(
        {
            "kind": "DisaggregatedSet",
            "metadata": {"name": "pd"},
            "spec": {
                "slices": 1,
                "roles": [
                    {
                        "name": "decode",
                        "spec": {
                            "replicas": 1,
                            "leaderWorkerTemplate": {
                                "workerTemplate": {
                                    "spec": {
                                        "runtimeClassName": "nvidia",
                                        "containers": [{"resources": {"limits": {"nvidia.com/gpu": 2}}}],
                                    }
                                }
                            },
                        },
                    }
                ],
            },
        }
    )
    plan = DeploymentPreparedPlan(
        cluster_id="cluster-1",
        digest="sha256:test",
        payload={
            "artifacts": [
                {
                    "manifest": manifest,
                    "context": {"namespace": "lens-deploy-60"},
                    "artifact": {
                        "deployment_contract": {
                            "preparedStorage": [{"kind": "PersistentVolume", "metadata": {"name": "pv-sat"}}],
                            "deploymentBundle": {
                                "frozen": {"manifest": ""},
                                "resources": [],
                                "helm": {"values": [{"content": ""}]},
                            },
                        }
                    },
                }
            ]
        },
        preflight={},
    )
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
                "gpuModelsByProfile": {},
            }
        ],
        allocatable_by_node={
            "gpu-1": {"cpu": 16, "memoryBytes": 64 * 1024 * 1024 * 1024, "gpuByProfile": {"nvidia": 4}}
        },
        allocated_gpu_by_node={},
    )

    class Runner403:
        async def run(self, cmd, timeout=30):
            if cmd[:2] == ["kubectl", "get"] and cmd[2] == "--raw":
                return SimpleNamespace(returncode=0, stdout="{}", stderr="")
            if cmd[:4] == ["kubectl", "get", "serviceaccounts", "--namespace"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="namespaces not found")
            return SimpleNamespace(returncode=1, stdout="", stderr="Error from server (Forbidden): is forbidden")

    monkeypatch.setattr(slice_capacity, "scoped_runner", lambda _cid: Runner403())
    monkeypatch.setattr(slice_capacity, "fetch_prometheus_node_inventory", lambda _cid: asyncio.sleep(0, result=inv))
    monkeypatch.setattr(prepared_plans, "scoped_runner", lambda _cid: Runner403())
    monkeypatch.setattr(prepared_plans, "_namespace_bootstrapped", lambda _cid, _ns: asyncio.sleep(0, result=True))

    report = await prepared_plans.preflight(plan)
    assert report["errors"] == []
    assert report["status"] == "unknown"
    assert any("Prometheus" in item for item in report["unmodeled"])
    assert any("RuntimeClass" in item for item in report["unmodeled"])
    assert any("PersistentVolume" in item for item in report["unmodeled"])

    class Runner401:
        async def run(self, cmd, timeout=30):
            return SimpleNamespace(returncode=1, stdout="", stderr="Unauthorized")

    monkeypatch.setattr(slice_capacity, "scoped_runner", lambda _cid: Runner401())
    with pytest.raises(slice_capacity.ClusterInventoryAuthError):
        await prepared_plans.preflight(plan)


@pytest.mark.asyncio
async def test_non_admin_provider_and_storage_mount_fixes(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import yaml

    from llm_d_lens.deploy import slice_capacity
    from llm_d_lens.deploy.providers import configuration_manifest as cm_module
    from llm_d_lens.deploy.providers import hardware_profile, kubernetes, storage_mount
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import NfsSpec, StorageVolume, StorageVolumeKind, StorageVolumeStatus

    # 1. ensure_namespace_accessible
    async def runner_ok_403(cmd):
        if cmd[:3] == ["kubectl", "create", "namespace"]:
            return 1, "", "namespaces is forbidden"
        if cmd == ["kubectl", "get", "serviceaccounts", "--namespace", "lens-deploy-69", "-o", "name"]:
            return 0, "serviceaccount/default\n", ""
        return 1, "", "unexpected"

    assert await kubernetes.ensure_namespace_accessible(runner_ok_403, "lens-deploy-69") is True

    async def runner_401(cmd):
        return 1, "", "Unauthorized"

    with pytest.raises(slice_capacity.ClusterInventoryAuthError):
        await kubernetes.ensure_namespace_accessible(runner_401, "lens-deploy-69")

    # 2. storage_mount.resolve_mount returns an inline NFS body without namespace writes
    from llm_d_lens.storage.contracts import StorageVolumePurpose

    volume = StorageVolume(
        clusterId="cluster-1",
        name="shared-cache",
        kind=StorageVolumeKind.NFS,
        status=StorageVolumeStatus.READY,
        capacity="10Gi",
        readOnly=False,
        purposes=[StorageVolumePurpose.MODEL_CACHE],
        nfs=NfsSpec(server="nfs.example.com", path="/export/shared"),
        pvcName="prism-storage-bound",
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))

    class BoundPvcRunner:
        async def run(self, cmd, timeout=15):
            if cmd[:3] == ["kubectl", "get", "pvc"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"status": {"phase": "Bound"}}), stderr="")
            if cmd[:3] == ["kubectl", "get", "pv"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="forbidden")
            raise AssertionError(cmd)

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: BoundPvcRunner())
    mount = await storage_mount.resolve_mount(
        {"storageVolumeId": volume.id}, cluster_id="cluster-1", namespace="lens-deploy-69"
    )
    assert mount["volume_source"] == {"nfs": {"server": "nfs.example.com", "path": "/export/shared"}}

    # 3. discover_runtime_classes degrades cleanly on 403 and raises 401
    class Rc403Runner:
        async def run(self, cmd, timeout=30):
            return SimpleNamespace(returncode=1, stdout="", stderr="is forbidden")

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.kubeconfig_environment", lambda _cid, strict: {})
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: Rc403Runner())
    monkeypatch.setattr(
        slice_capacity,
        "prometheus_inventory_nodes_and_pods",
        AsyncMock(return_value=([{"metadata": {"name": "n1"}}], [])),
    )
    rc_info = await hardware_profile.discover_runtime_classes("cluster-1")
    assert rc_info == {"items": [], "nodes": [{"metadata": {"name": "n1"}}], "restricted": True}

    # 4. ConfigurationManifestAdapter._check_prepared_namespace + SourceCompositionAdapter 403 handling
    manifest_file = tmp_path / "manifest.yaml"
    manifest_docs = [
        {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {"name": "epp-sa", "namespace": "lens-deploy-manual"},
        },
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "epp", "namespace": "lens-deploy-manual"},
            "spec": {"template": {"spec": {"serviceAccountName": "epp-sa", "containers": [{"name": "epp"}]}}},
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRole",
            "metadata": {"name": "lens-deploy-manual-router-auth-0123456789ab"},
            "rules": [{"apiGroups": ["authentication.k8s.io"], "resources": ["tokenreviews"], "verbs": ["create"]}],
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRoleBinding",
            "metadata": {"name": "lens-deploy-manual-router-auth-0123456789ab"},
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "ClusterRole",
                "name": "lens-deploy-manual-router-auth-0123456789ab",
            },
            "subjects": [{"kind": "ServiceAccount", "name": "epp-sa", "namespace": "lens-deploy-manual"}],
        },
    ]
    manifest_file.write_text(yaml.safe_dump_all(manifest_docs), encoding="utf-8")

    commands = []

    async def sc_runner(cmd):
        commands.append(cmd)
        if cmd[:3] in (
            ["kubectl", "create", "namespace"],
            ["kubectl", "create", "--filename"],
            ["kubectl", "get", "namespace"],
            ["kubectl", "delete", "namespace"],
        ):
            return 1, "", "is forbidden"
        if cmd[:3] == ["kubectl", "get", "configmap"] and cmd[3] == "lens-deployment-bootstrap":
            return (
                0,
                json.dumps(
                    {"data": {"status": "completed", "eppAuthDelegator": "applied", "preparedRequest": "req-1"}}
                ),
                "",
            )
        if cmd[:3] == ["kubectl", "get", "serviceaccounts"]:
            return 0, "serviceaccount/default\n", ""
        if cmd[:2] == ["kubectl", "apply"]:
            with open(cmd[-1], encoding="utf-8") as handle:
                applied = list(yaml.safe_load_all(handle.read()))
            assert all(doc["kind"] not in {"ClusterRole", "ClusterRoleBinding", "Namespace"} for doc in applied)
            return 0, "ok", ""
        return 1, "", "unexpected"

    adapter = cm_module.SourceCompositionAdapter(sc_runner, "lens-deploy-", 30, output_root=tmp_path)
    artifact = cm_module.GuideDeploymentArtifact(
        guide_id="source-composition",
        artifact_hash="hash",
        manifest_ref=str(manifest_file),
        manifest_checksum=cm_module.text_checksum(manifest_file.read_text(encoding="utf-8")),
        source_ref="a" * 40,
        deployment_contract={
            "readinessDeployments": ["epp"],
            "endpoint": {"protocol": "http", "serviceName": "epp", "port": 80},
            "namespaceLabels": {"example.test/team": "ai"},
            "preparedNamespace": {
                "metadata": {"name": "lens-deploy-manual", "labels": {"lens.io/prepared-request": "req-1"}}
            },
            "routerRbac": [{"kind": "ClusterRole", "name": "lens-deploy-manual-router-auth-0123456789ab"}],
        },
    )
    await adapter._check_prepared_namespace({"namespace": "lens-deploy-manual"}, artifact)
    await adapter.deploy(artifact, {"namespace": "lens-deploy-manual", "provenance": {"cluster_server_id": "c1"}})
    assert not any(cmd[:3] == ["kubectl", "create", "--namespace"] for cmd in commands)

    # A non-pool namespace may skip a forbidden cluster-scoped Router RBAC cleanup
    # (pool namespaces have their own ownership-checked handoff tests).
    async def cleanup_runner(cmd):
        if cmd[:3] == ["kubectl", "delete", "namespace"]:
            return 0, "deleted", ""
        if cmd[:3] == ["kubectl", "get", "namespace"]:
            return 1, "", "is forbidden"
        if cmd[:3] == ["kubectl", "get", "configmap"]:
            return 0, json.dumps({"data": {"status": "completed", "preparedRequest": "req-1"}}), ""
        if cmd[:3] == ["kubectl", "get", "clusterrole/lens-deploy-manual-router-auth-0123456789ab"]:
            return 1, "", "is forbidden"
        return 0, "", ""

    cleanup_adapter = cm_module.SourceCompositionAdapter(cleanup_runner, "lens-deploy-", 30, output_root=tmp_path)
    cleanup_res = await cleanup_adapter.cleanup({"namespace": "lens-deploy-manual"}, artifact)
    assert cleanup_res["cleaned_up"] is True

    calls = []

    async def admin_cleanup(cmd):
        calls.append(cmd)
        if cmd[1:3] == ["get", "namespace"]:
            return 0, json.dumps({"metadata": {"uid": "uid1", "labels": {"lens.io/prepared-request": "req-1"}}}), ""
        if cmd[1] == "get":
            return (
                0,
                json.dumps(
                    {
                        "metadata": {
                            "ownerReferences": [
                                {"apiVersion": "v1", "kind": "Namespace", "name": "lens-deploy-manual", "uid": "uid1"}
                            ]
                        }
                    }
                ),
                "",
            )
        return 0, "", ""

    adapter = cm_module.SourceCompositionAdapter(admin_cleanup, "lens-deploy-", 30, output_root=tmp_path)
    assert (await adapter.cleanup({"namespace": "lens-deploy-manual"}, artifact))["cleaned_up"]
    assert [
        "kubectl",
        "wait",
        "clusterrole/lens-deploy-manual-router-auth-0123456789ab",
        "--namespace",
        "lens-deploy-manual",
        "--for=delete",
        "--timeout=30s",
    ] in calls


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", ["lens-edit", "other-ns"])
async def test_prepared_plan_storage_resources_create_no_satellite_documents(monkeypatch, namespace):
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumePurpose,
        StorageVolumeStatus,
    )

    volume = StorageVolume(
        clusterId="cluster-1",
        name="edit-cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="100Gi",
        readOnly=True,
        purposes=[StorageVolumePurpose.MODEL_CACHE],
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-edit"),
        pvcName="prism-storage-edit1",
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: None)

    documents = await prepared_plans.storage_resources(
        {
            "namespace": namespace,
            "runtime": {"storageVolumeId": volume.id, "modelSource": "auto-cache"},
            "provenance": {"cluster_server_id": "cluster-1"},
        }
    )
    assert documents == []


@pytest.mark.asyncio
async def test_prepared_plan_storage_resources_reject_unknown_source(monkeypatch):
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.storage import service as storage_service
    from llm_d_lens.storage.contracts import StorageVolume, StorageVolumeKind, StorageVolumePurpose, StorageVolumeStatus

    volume = StorageVolume(
        id="storage-562d1887",
        clusterId="cluster-1",
        name="adopted-cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="100Gi",
        readOnly=False,
        purposes=[StorageVolumePurpose.MODEL_CACHE],
        localDisk=None,
        pvcName="prism-storage-storage-955fe625",
        pvName="prism-storage-storage-955fe625",
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: None)

    with pytest.raises(ValueError, match="source.*unknown"):
        await prepared_plans.storage_resources(
            {
                "namespace": "lens-deploy-01",
                "runtime": {"storageVolumeId": volume.id},
                "provenance": {"cluster_server_id": "cluster-1"},
            }
        )


@pytest.mark.asyncio
async def test_storage_resources_propagates_cluster_auth_error(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
    from llm_d_lens.storage import service as storage_service

    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(
        storage_service,
        "resolve_mount_source",
        AsyncMock(side_effect=ClusterInventoryAuthError("unauthorized (401)")),
    )
    with pytest.raises(ClusterInventoryAuthError):
        await prepared_plans.storage_resources(
            {"runtime": {"storageVolumeId": "vol-1"}, "provenance": {"cluster_server_id": "cluster-1"}}
        )


@pytest.mark.asyncio
async def test_prepare_deployment_plan_returns_401_for_storage_auth_error(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy import router as deploy_router
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
    from llm_d_lens.storage import service as storage_service

    monkeypatch.setattr(deploy_router, "require_cluster_access", lambda _p, _c: None)
    monkeypatch.setattr(deploy_router, "current_principal", lambda _r: None)
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(
        storage_service,
        "resolve_mount_source",
        AsyncMock(side_effect=ClusterInventoryAuthError("unauthorized (401)")),
    )

    async def prepare(_manager, request, **_kwargs):
        await prepared_plans.storage_resources(
            {"runtime": {"storageVolumeId": "vol-1"}, "provenance": {"cluster_server_id": "cluster-1"}}
        )

    monkeypatch.setattr(prepared_plans, "prepare", prepare)
    request = DeploymentRunCreateRequest(
        configurations=[
            DeployableConfiguration(
                type="deployment",
                format="helm-values",
                content={},
                provider_ref="optimized-baseline",
                checksum="abc",
            )
        ],
        provenance={"cluster_server_id": "cluster-1"},
    )
    response = await deploy_router.prepare_deployment_plan(request, None)
    assert isinstance(response, JSONResponse)
    assert response.status_code == 401
    assert json.loads(response.body)["code"] == "kubeconfig_unauthorized"


@pytest.mark.asyncio
async def test_prepare_honors_verified_and_bootstrapped_target_namespace_and_rejects_conflicts(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import application, capabilities, prepared_plans
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentCase,
        DeploymentCreateRequest,
        DeploymentRunCreateRequest,
        DeploymentStatus,
    )
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(
        prepared_plans, "require_active_session", lambda _sid: SimpleNamespace(id="sess-1", server_id="cluster-a")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *_args: {})
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "pass"}))

    capabilities.clear_verified_namespaces()

    def build_request_and_run(*, target_namespace: str | None = None, agentic_run_id: str | None = None):
        config = DeployableConfiguration(
            type="pd",
            format="manifest",
            provider_ref="pd-disaggregation",
            content={},
            checksum=configuration_checksum({}),
            provenance={"cluster_ref": {"id": "cluster-a"}},
        )
        provenance = {"cluster_session_id": "sess-1", "cluster_server_id": "cluster-a"}
        if agentic_run_id:
            provenance["agentic_deployment_run_id"] = agentic_run_id
        if target_namespace:
            provenance["target_namespace"] = target_namespace
        req = DeploymentRunCreateRequest(configurations=[config], provenance=provenance)
        run = DeploymentRun(source_configurations=[config], provenance=dict(provenance))
        run.cases = [
            DeploymentCase(
                run_id=run.id,
                ordinal=0,
                source_configuration_ordinal=0,
                provider_ref=config.provider_ref,
                component="pd",
                create_request=DeploymentCreateRequest(
                    configuration_artifacts=[
                        ConfigurationArtifact(
                            schema_version="v1",
                            kind="pd",
                            provider_ref=config.provider_ref,
                            media_type="application/json",
                            content="{}",
                            checksum=config.checksum,
                        )
                    ],
                    provenance=dict(provenance),
                ),
            )
        ]
        return req, run

    manifest_file = tmp_path / "workload.yaml"
    manifest_file.write_text("apiVersion: v1\nkind: Service\nmetadata:\n  name: router\n", encoding="utf-8")

    observed_prepare_policies = []

    async def fake_prepare_case(case):
        observed_prepare_policies.append(
            {
                "namespace_policy": (case.create_request.deployment_policy.value or {}).get("namespace_policy"),
                "target_namespace": (case.create_request.provenance or {}).get("target_namespace"),
            }
        )
        ns = ((case.create_request.deployment_policy.value or {}).get("namespace_policy") or {}).get(
            "exact"
        ) or "lens-deploy-75"
        artifact = GuideDeploymentArtifact(
            guide_id="pd-disaggregation",
            artifact_hash="hash-1",
            manifest_ref=str(manifest_file),
            deployment_contract={},
        )
        return artifact, {"namespace": ns, "runtime": {}}

    worker = SimpleNamespace(prepare_case=AsyncMock(side_effect=fake_prepare_case))

    # Target namespaces must be pool namespaces claimed by this Lens (the cluster is registered).
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.db.dao.cluster import ClusterDao, DeploymentNamespaceDao
    from llm_d_lens.db.dao.user import UserDao
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)
    dao = ClusterDao()
    monkeypatch.setattr(dao, "_new_cluster_id", lambda _: "cluster-a")
    dao.create("test", "", "")
    owner = UserDao().create(UserRecord(username="owner")).id
    for claimed_ns in ("lens-deploy-74", "lens-deploy-61"):
        DeploymentNamespaceDao().save(
            DeploymentPoolNamespace(
                cluster_id="cluster-a",
                namespace=claimed_ns,
                number=namespace_pool.pool_number(claimed_ns),
                state=PoolNamespaceState.LOCKED,
                holder_draft_id=f"claim-{claimed_ns}",
                owner_user_id=owner,
            )
        )

    # 1. Verified namespace via peek_verified_namespace (non-destructive; still available for consume)
    capabilities.record_verified_namespace(
        "cluster-a", "lens-deploy-74", agentic_deployment_run_id="agentic-1", owner_user_id=owner
    )
    req1, run1 = build_request_and_run(agentic_run_id="agentic-1")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run1)
    manager1 = SimpleNamespace(
        store=SimpleNamespace(list_executions=lambda: []),
        _worker=Mock(return_value=worker),
    )
    req1.provenance["namespace_claim_id"] = "claim-lens-deploy-74"
    plan1 = await prepared_plans.prepare(manager1, req1, owner_user_id=owner)
    assert plan1.payload["artifacts"][0]["context"]["namespace"] == "lens-deploy-74"
    assert plan1.payload["run"]["provenance"]["target_namespace"] == "lens-deploy-74"
    assert observed_prepare_policies[-1] == {
        "namespace_policy": {"exact": "lens-deploy-74"},
        "target_namespace": "lens-deploy-74",
    }
    assert (
        capabilities.peek_verified_namespace("cluster-a", agentic_deployment_run_id="agentic-1", owner_user_id=owner)
        == "lens-deploy-74"
    )

    # 2. An explicit target_namespace is pinned when this Lens holds its pool claim
    req2, run2 = build_request_and_run(target_namespace="lens-deploy-61", agentic_run_id="agentic-2")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run2)
    req2.provenance["namespace_claim_id"] = "claim-lens-deploy-61"
    plan2 = await prepared_plans.prepare(manager1, req2, owner_user_id=owner)
    assert plan2.payload["artifacts"][0]["context"]["namespace"] == "lens-deploy-61"
    assert observed_prepare_policies[-1]["namespace_policy"] == {"exact": "lens-deploy-61"}

    # 3. A target_namespace without a pool claim is rejected rather than deployed into
    req3, run3 = build_request_and_run(target_namespace="lens-deploy-77", agentic_run_id="agentic-3")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run3)
    with pytest.raises(namespace_pool.NamespaceClaimLostError):
        await prepared_plans.prepare(manager1, req3)

    # 4. Active execution collision on verified namespace is rejected before prepare_case
    active_exec = SimpleNamespace(
        execution_id="exec-live",
        namespace="lens-deploy-61",
        status=DeploymentStatus.READY,
    )
    req4, run4 = build_request_and_run(target_namespace="lens-deploy-61", agentic_run_id="agentic-4")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run4)
    manager_busy = SimpleNamespace(
        store=SimpleNamespace(list_executions=lambda: [active_exec]),
        _worker=Mock(return_value=worker),
    )
    with pytest.raises(ValueError, match="already used by an active deployment"):
        req4.provenance["namespace_claim_id"] = "claim-lens-deploy-61"
        await prepared_plans.prepare(manager_busy, req4, owner_user_id=owner)


@pytest.mark.asyncio
async def test_preflight_rejects_existing_planned_pv_without_satellite_allowance(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import yaml

    from llm_d_lens.deploy import prepared_plans

    manifest = yaml.safe_dump(
        {
            "kind": "DisaggregatedSet",
            "metadata": {"name": "pd"},
            "spec": {
                "slices": 1,
                "roles": [
                    {
                        "name": "decode",
                        "spec": {
                            "replicas": 1,
                            "leaderWorkerTemplate": {
                                "workerTemplate": {
                                    "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": 1}}}]}
                                }
                            },
                        },
                    }
                ],
            },
        }
    )

    def make_plan(namespace: str) -> DeploymentPreparedPlan:
        return DeploymentPreparedPlan(
            cluster_id="cluster-1",
            digest="sha256:test",
            payload={
                "artifacts": [
                    {
                        "manifest": manifest,
                        "context": {"namespace": namespace},
                        "artifact": {
                            "deployment_contract": {
                                "preparedStorage": [
                                    {
                                        "kind": "PersistentVolume",
                                        "metadata": {"name": "pv-sat"},
                                        "spec": {"claimRef": {"namespace": namespace, "name": "pvc-sat"}},
                                    }
                                ],
                                "deploymentBundle": {
                                    "frozen": {"manifest": ""},
                                    "resources": [],
                                    "helm": {"values": [{"content": ""}]},
                                },
                            }
                        },
                    }
                ]
            },
            preflight={},
        )

    nodes = [
        {
            "metadata": {"name": "gpu-1", "labels": {}},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "2", "pods": "110"},
            },
        }
    ]
    crds = [
        {
            "metadata": {"name": name},
            "status": {"conditions": [{"type": "Established", "status": "True"}]},
        }
        for name in ("disaggregatedsets.disaggregatedset.x-k8s.io", "leaderworkersets.leaderworkerset.x-k8s.io")
    ]
    namespaces = [{"metadata": {"name": "lens-deploy-60"}}, {"metadata": {"name": "lens-deploy-77"}}]
    cluster_pvs: list[dict] = []

    class FakeRunner:
        async def run(self, cmd, timeout=30):
            resource = cmd[2] if len(cmd) > 2 else ""
            if resource == "customresourcedefinitions":
                return SimpleNamespace(returncode=0, stdout=json.dumps({"items": crds}), stderr="")
            if resource == "namespaces":
                return SimpleNamespace(returncode=0, stdout=json.dumps({"items": namespaces}), stderr="")
            if resource == "persistentvolumes":
                return SimpleNamespace(returncode=0, stdout=json.dumps({"items": cluster_pvs}), stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

    monkeypatch.setattr(
        prepared_plans, "fetch_cluster_nodes_and_pods", AsyncMock(return_value=(nodes, [], "kubernetes"))
    )
    monkeypatch.setattr(prepared_plans, "scoped_runner", lambda _cid: FakeRunner())
    monkeypatch.setattr(
        prepared_plans,
        "_namespace_bootstrapped",
        AsyncMock(side_effect=lambda _cid, ns: ns == "lens-deploy-60"),
    )

    # Legacy frozen satellite PVs are never allowed, even in a bootstrapped namespace.
    for namespace in ("lens-deploy-60", "other-ns", "lens-deploy-77"):
        cluster_pvs[:] = [{"metadata": {"name": "pv-sat"}, "spec": {"claimRef": {"namespace": namespace}}}]
        report = await prepared_plans.preflight(make_plan("lens-deploy-60"))
        assert any(err["code"] == "PERSISTENT_VOLUME_ALREADY_EXISTS" for err in report["errors"])
        assert report["status"] == "fail"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contract",
    [
        {"preparedStorage": [{"kind": "PersistentVolume", "metadata": {"name": "pv-legacy"}}]},
        {"preparedStorage": []},
    ],
)
async def test_execution_artifact_rejects_legacy_prepared_plans(monkeypatch, contract):
    from types import SimpleNamespace

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    payload = {
        "artifacts": [{"context": {}, "artifact": {"deployment_contract": contract}}],
        "run": {"cases": [{"create_request": {}}]},
    }
    digest = configuration_checksum(payload)
    plan = SimpleNamespace(cluster_id="cluster-1", run_id="run-1", digest=digest, payload=payload)
    monkeypatch.setattr(prepared_plans.DeploymentPlanDao, "get", lambda _self, _plan_id: plan)
    request = SimpleNamespace(
        provenance={
            "_prepared_plan_id": "plan-1",
            "_prepared_plan_digest": digest,
            "_prepared_case_index": 0,
            "cluster_server_id": "cluster-1",
        }
    )
    with pytest.raises(ValueError, match="re-prepare this deployment"):
        await prepared_plans.execution_artifact(request)


@pytest.mark.asyncio
async def test_execution_artifact_rejects_inline_storage_source_changed_after_review(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import yaml

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.providers import storage_mount
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    manifest = yaml.safe_dump(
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
                        "volumes": [
                            {"name": "model-cache", "nfs": {"server": "nfs.example.com", "path": "/export/reviewed"}}
                        ],
                    }
                }
            },
        }
    )
    original_request = {
        "request_id": "req-1",
        "deployment_policy": {"schema_version": "deployment-policy.v1", "value": {}},
        "configuration_artifacts": [],
    }

    class Policy:
        def model_dump(self, mode="json"):
            return original_request["deployment_policy"]

    payload = {
        "artifacts": [
            {
                "manifest": manifest,
                "context": {
                    "namespace": "lens-deploy-60",
                    "runtime": {"modelSource": "auto-cache", "storageVolumeId": "vol-1"},
                    "provenance": {"cluster_server_id": "cluster-1"},
                },
                "artifact": {"deployment_contract": {"inlineMount": True, "preparedStorage": []}},
            }
        ],
        "run": {"cases": [{"create_request": original_request}]},
    }
    digest = configuration_checksum(payload)
    plan = SimpleNamespace(cluster_id="cluster-1", run_id="run-1", digest=digest, payload=payload)
    monkeypatch.setattr(prepared_plans.DeploymentPlanDao, "get", lambda _self, _plan_id: plan)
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
    request = SimpleNamespace(
        request_id="req-1",
        deployment_policy=Policy(),
        configuration_artifacts=[],
        provenance={
            "_prepared_plan_id": "plan-1",
            "_prepared_plan_digest": digest,
            "_prepared_case_index": 0,
            "cluster_server_id": "cluster-1",
        },
    )
    with pytest.raises(ValueError, match="Storage source changed after plan review"):
        await prepared_plans.execution_artifact(request)


@pytest.mark.asyncio
async def test_preflight_checks_pod_security_enforce_for_inline_nfs_storage(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import yaml

    from llm_d_lens.deploy import prepared_plans

    manifest = yaml.safe_dump(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "model"},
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
                        "volumes": [
                            {"name": "model-cache", "nfs": {"server": "nfs.example.com", "path": "/export/models"}}
                        ],
                    }
                }
            },
        }
    )
    plan = DeploymentPreparedPlan(
        cluster_id="cluster-1",
        digest="sha256:test",
        payload={
            "artifacts": [
                {
                    "manifest": manifest,
                    "context": {"namespace": "lens-deploy-60", "runtime": {}, "provenance": {}},
                    "artifact": {
                        "deployment_contract": {
                            "namespaceLabels": {"pod-security.kubernetes.io/enforce": "restricted"},
                            "deploymentBundle": {
                                "frozen": {"manifest": ""},
                                "resources": [],
                                "helm": {"values": [{"content": ""}]},
                            },
                        }
                    },
                }
            ]
        },
        preflight={},
    )
    nodes = [
        {
            "metadata": {"name": "gpu-1", "labels": {}},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "16", "memory": "64Gi", "pods": "110"},
            },
        }
    ]

    class FakeRunner:
        def __init__(self, namespaces):
            self.namespaces = namespaces

        async def run(self, cmd, timeout=30):
            resource = cmd[2] if len(cmd) > 2 else ""
            if resource == "customresourcedefinitions":
                return SimpleNamespace(returncode=0, stdout=json.dumps({"items": []}), stderr="")
            if resource == "namespaces":
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"items": self.namespaces}),
                    stderr="",
                )
            if cmd[:3] == ["kubectl", "get", "serviceaccounts"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="not found")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

    monkeypatch.setattr(
        prepared_plans, "fetch_cluster_nodes_and_pods", AsyncMock(return_value=(nodes, [], "kubernetes"))
    )
    monkeypatch.setattr(prepared_plans, "_namespace_bootstrapped", AsyncMock(return_value=True))

    # Actual namespace label baseline allows NFS; planned restricted label rejects it.
    monkeypatch.setattr(
        prepared_plans,
        "scoped_runner",
        lambda _cid: FakeRunner(
            [{"metadata": {"name": "lens-deploy-60", "labels": {"pod-security.kubernetes.io/enforce": "baseline"}}}]
        ),
    )
    report = await prepared_plans.preflight(plan)
    assert any(err["code"] == "POD_SECURITY_ENFORCE" for err in report["errors"])
    assert report["status"] == "fail"

    # Only baseline (actual and planned) allows NFS.
    plan.payload["artifacts"][0]["artifact"]["deployment_contract"]["namespaceLabels"] = {
        "pod-security.kubernetes.io/enforce": "baseline"
    }
    report = await prepared_plans.preflight(plan)
    assert not any(err["code"] == "POD_SECURITY_ENFORCE" for err in report["errors"])

    # An unreadable namespace label warns instead of failing closed.
    plan.payload["artifacts"][0]["artifact"]["deployment_contract"]["namespaceLabels"] = {}

    def forbidden_runner(_cid):
        class Runner:
            async def run(self, cmd, timeout=30):
                if cmd[:3] == ["kubectl", "get", "customresourcedefinitions"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps({"items": []}), stderr="")
                if cmd[:3] == ["kubectl", "get", "namespaces"]:
                    return SimpleNamespace(returncode=1, stdout="", stderr="Error from server (Forbidden): namespaces")
                if cmd[:3] == ["kubectl", "get", "serviceaccounts"]:
                    return SimpleNamespace(returncode=1, stdout="", stderr="not found")
                return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        return Runner()

    monkeypatch.setattr(prepared_plans, "scoped_runner", forbidden_runner)
    report = await prepared_plans.preflight(plan)
    assert not any(err["code"] == "POD_SECURITY_ENFORCE" for err in report["errors"])
    assert any("could not be read" in warning for warning in report["warnings"])


def _inline_nfs_security_plan(namespace_labels: dict | None = None, *, namespace: str = "lens-deploy-60"):
    import yaml

    from llm_d_lens.deploy.contracts import DeploymentPreparedPlan

    manifest = yaml.safe_dump(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "model"},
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
                        "volumes": [
                            {"name": "model-cache", "nfs": {"server": "nfs.example.com", "path": "/export/models"}}
                        ],
                    }
                }
            },
        }
    )
    return DeploymentPreparedPlan(
        cluster_id="cluster-1",
        digest="sha256:test",
        payload={
            "artifacts": [
                {
                    "manifest": manifest,
                    "context": {"namespace": namespace, "runtime": {}, "provenance": {}},
                    "artifact": {
                        "deployment_contract": {
                            **({"namespaceLabels": namespace_labels} if namespace_labels is not None else {}),
                            "deploymentBundle": {
                                "frozen": {"manifest": ""},
                                "resources": [],
                                "helm": {"values": [{"content": ""}]},
                            },
                        }
                    },
                }
            ]
        },
        preflight={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["actual", "planned", "unreadable"])
async def test_preflight_runs_pod_security_when_cluster_inventory_fails(monkeypatch, source):
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryForbiddenError

    plan = _inline_nfs_security_plan(
        {"pod-security.kubernetes.io/enforce": "restricted"} if source == "planned" else None
    )

    async def failing_inventory(_cluster_id, resource):
        assert resource == "namespaces"
        if source == "unreadable":
            raise ClusterInventoryForbiddenError("namespaces is forbidden")
        labels = {"pod-security.kubernetes.io/enforce": "restricted"} if source == "actual" else {}
        return [{"metadata": {"name": "lens-deploy-60", "labels": labels}}]

    monkeypatch.setattr(
        prepared_plans,
        "fetch_cluster_nodes_and_pods",
        AsyncMock(side_effect=ValueError("inventory unavailable")),
    )
    monkeypatch.setattr(prepared_plans, "inventory", failing_inventory)

    report = await prepared_plans.preflight(plan)

    assert "Cluster inventory is incomplete or inaccessible" in report["unmodeled"]
    if source == "unreadable":
        assert not any(err["code"] == "POD_SECURITY_ENFORCE" for err in report["errors"])
        assert any("could not be read" in warning for warning in report["warnings"])
    else:
        assert any(err["code"] == "POD_SECURITY_ENFORCE" for err in report["errors"])
        assert report["status"] == "fail"


@pytest.mark.asyncio
async def test_consume_enforces_non_admin_permission_gate_and_consumes_verified_namespace(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import application, capabilities, namespace_pool, prepared_plans

    # Submitting turns each pool namespace claim into an occupied one.
    occupied = AsyncMock()
    monkeypatch.setattr(namespace_pool, "occupy", occupied)
    monkeypatch.setattr(namespace_pool, "validate_claim", lambda _cid, ns, **_kw: ns)
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentCase,
        DeploymentCreateRequest,
        DeploymentRunCreateRequest,
    )
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    capabilities.clear_verified_namespaces()

    monkeypatch.setattr(
        cluster_registry,
        "get_cluster",
        lambda cid: SimpleNamespace(id=cid) if cid == "cluster-nonadmin" else None,
    )
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(
        prepared_plans,
        "require_active_session",
        lambda _sid: SimpleNamespace(id="sess-1", server_id="cluster-nonadmin"),
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *_args: {})
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "pass"}))

    ds_manifest = "apiVersion: disaggregatedset.x-k8s.io/v1\nkind: DisaggregatedSet\nmetadata:\n  name: pd\n"
    manifest_file = tmp_path / "ds.yaml"
    manifest_file.write_text(ds_manifest, encoding="utf-8")

    config = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        content={},
        checksum=configuration_checksum({}),
        provenance={"cluster_ref": {"id": "cluster-nonadmin"}},
    )
    request = DeploymentRunCreateRequest(
        configurations=[config],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-nonadmin",
            "agentic_deployment_run_id": "agentic-gate-1",
        },
    )
    run = DeploymentRun(source_configurations=[config], provenance=dict(request.provenance))
    run.cases = [
        DeploymentCase(
            run_id=run.id,
            ordinal=0,
            source_configuration_ordinal=0,
            provider_ref=config.provider_ref,
            component="pd",
            create_request=DeploymentCreateRequest(
                configuration_artifacts=[
                    ConfigurationArtifact(
                        schema_version="v1",
                        kind="pd",
                        provider_ref=config.provider_ref,
                        media_type="application/json",
                        content="{}",
                        checksum=config.checksum,
                    )
                ],
                provenance=dict(request.provenance),
            ),
        )
    ]
    artifact = GuideDeploymentArtifact(
        guide_id="pd-disaggregation",
        artifact_hash="hash-ds",
        manifest_ref=str(manifest_file),
        deployment_contract={
            "deploymentBundle": {
                "frozen": {"manifest": "apiVersion: v1\nkind: Service\nmetadata:\n  name: router\n"},
                "helm": {"values": [{"content": "router: {}"}]},
                "resources": [],
            }
        },
    )
    worker = SimpleNamespace(
        prepare_case=AsyncMock(
            return_value=(artifact, {"namespace": "lens-deploy-73", "runtime": {"storageVolumeId": "vol-1"}})
        )
    )
    stored_runs: dict[str, DeploymentRun] = {}

    def create_run_fn(new_run):
        stored_runs[new_run.id] = new_run
        return new_run

    manager = SimpleNamespace(
        store=SimpleNamespace(
            list_executions=lambda: [],
            get_run=lambda rid: stored_runs.get(rid) or run,
            create_run=create_run_fn,
        ),
        _worker=Mock(return_value=worker),
        worker_for_run=Mock(return_value=worker),
        _schedule_run=Mock(),
    )
    monkeypatch.setattr(prepared_plans, "storage_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run)
    plan = await prepared_plans.prepare(manager, request)
    request.prepared_plan_id = plan.id
    request.expected_plan_digest = plan.digest

    # 1. Missing permissions -> consume raises DeploymentAdminSetupRequiredError before dao.consume
    # and restores any unrelated verified namespace binding if present
    capabilities.record_verified_namespace(
        "cluster-nonadmin",
        "lens-deploy-71",
        agentic_deployment_run_id="agentic-gate-1",
    )
    seen_perm_requests = []

    async def deny_permissions(perm_req):
        seen_perm_requests.append(perm_req)
        return {
            "status": "admin_required",
            "sufficient": False,
            "clusterId": perm_req.cluster_id,
            "namespace": perm_req.namespace,
            "adminOperations": [{"id": "deploy.rbac", "step": 2, "title": "Grant RBAC", "executor": "admin"}],
            "missing": [],
        }

    monkeypatch.setattr(capabilities, "check_deployment_permissions", deny_permissions)
    with pytest.raises(capabilities.DeploymentAdminSetupRequiredError) as setup_err:
        await prepared_plans.consume(manager, request)
    assert setup_err.value.code == "deployment_admin_setup_required"
    assert setup_err.value.report["namespace"] == "lens-deploy-73"
    assert seen_perm_requests[0].uses_lws is True
    assert seen_perm_requests[0].uses_router is True
    assert seen_perm_requests[0].storage_volume_id == "vol-1"
    assert seen_perm_requests[0].prepared_plan_id == plan.id
    assert DeploymentPlanDao().get(plan.id).status == "prepared"
    manager._schedule_run.assert_not_called()
    assert capabilities.peek_verified_namespace("cluster-nonadmin", prepared_plan_id=plan.id) is None
    assert (
        capabilities.consume_verified_namespace("cluster-nonadmin", agentic_deployment_run_id="agentic-gate-1")
        == "lens-deploy-71"
    )

    # 2. After namespace bootstrap verification -> consume skips redundant check, consumes binding, and schedules run
    capabilities.record_verified_namespace(
        "cluster-nonadmin",
        "lens-deploy-73",
        prepared_plan_id=plan.id,
    )
    monkeypatch.setattr(
        capabilities,
        "check_deployment_permissions",
        AsyncMock(side_effect=AssertionError("should not re-run SSAR when namespace was just verified")),
    )

    # Occupied claims are released when consuming fails before the run exists.
    release = AsyncMock()
    monkeypatch.setattr(namespace_pool, "release_after_cleanup", release)
    original_consume = prepared_plans.DeploymentPlanDao.consume

    def fail_consume(_self, *_args, **_kwargs):
        raise RuntimeError("consume failed")

    monkeypatch.setattr(prepared_plans.DeploymentPlanDao, "consume", fail_consume)
    with pytest.raises(RuntimeError, match="consume failed"):
        await prepared_plans.consume(manager, request)
    monkeypatch.setattr(prepared_plans.DeploymentPlanDao, "consume", original_consume)
    assert release.await_count >= 1
    assert release.await_args.args[1] == "lens-deploy-73"
    assert release.await_args.kwargs["draft_id"] == occupied.await_args.kwargs["draft_id"]
    assert release.await_args.kwargs["cleaned_up"] is True
    assert capabilities.peek_verified_namespace("cluster-nonadmin", prepared_plan_id=plan.id) == "lens-deploy-73"

    saved = await prepared_plans.consume(manager, request)
    assert saved is not None
    manager._schedule_run.assert_called_once()
    assert capabilities.peek_verified_namespace("cluster-nonadmin", prepared_plan_id=plan.id) is None
    assert occupied.await_count >= 1


@pytest.mark.asyncio
async def test_consume_target_namespace_reconciles_between_prepare_and_consume(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import application, capabilities, prepared_plans
    from llm_d_lens.deploy.contracts import (
        ConfigurationArtifact,
        DeploymentCase,
        DeploymentCreateRequest,
        DeploymentRunCreateRequest,
    )
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    capabilities.clear_verified_namespaces()
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(
        prepared_plans, "require_active_session", lambda _sid: SimpleNamespace(id="sess-1", server_id="cluster-a")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *_args: {})
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "pass"}))
    monkeypatch.setattr(capabilities, "is_bootstrap_marker_present", AsyncMock(return_value=True))

    manifest_file = tmp_path / "ds.yaml"
    manifest_file.write_text("apiVersion: v1\nkind: Service\nmetadata:\n  name: router\n", encoding="utf-8")

    def make_case_and_manager(frozen_ns: str):
        config = DeployableConfiguration(
            type="pd",
            format="manifest",
            provider_ref="pd-disaggregation",
            content={},
            checksum=configuration_checksum({}),
            provenance={"cluster_ref": {"id": "cluster-a"}},
        )
        run = DeploymentRun(source_configurations=[config], provenance={"cluster_server_id": "cluster-a"})
        run.cases = [
            DeploymentCase(
                run_id=run.id,
                ordinal=0,
                source_configuration_ordinal=0,
                provider_ref=config.provider_ref,
                component="pd",
                create_request=DeploymentCreateRequest(
                    configuration_artifacts=[
                        ConfigurationArtifact(
                            schema_version="v1",
                            kind="pd",
                            provider_ref=config.provider_ref,
                            media_type="application/json",
                            content="{}",
                            checksum=config.checksum,
                        )
                    ],
                    provenance={"cluster_server_id": "cluster-a"},
                ),
            )
        ]
        artifact = GuideDeploymentArtifact(
            guide_id="pd-disaggregation",
            artifact_hash="hash-1",
            manifest_ref=str(manifest_file),
            deployment_contract={},
        )
        worker = SimpleNamespace(
            prepare_case=AsyncMock(return_value=(artifact, {"namespace": frozen_ns, "runtime": {}}))
        )
        stored: dict[str, DeploymentRun] = {}

        def create_run_fn(new_run):
            stored[new_run.id] = new_run
            return new_run

        manager = SimpleNamespace(
            store=SimpleNamespace(
                list_executions=lambda: [],
                get_run=lambda rid: stored.get(rid) or run,
                create_run=create_run_fn,
            ),
            _worker=Mock(return_value=worker),
            worker_for_run=Mock(return_value=worker),
            _schedule_run=Mock(),
        )
        return config, run, manager

    # Case 1: prepare(none) -> consume(frozen_ns) succeeds (post-403 recovery retry passes frozen namespace)
    cfg1, run1, mgr1 = make_case_and_manager("lens-deploy-65")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run1)
    prep_req1 = DeploymentRunCreateRequest(
        configurations=[cfg1], provenance={"cluster_session_id": "sess-1", "cluster_server_id": "cluster-a"}
    )
    plan1 = await prepared_plans.prepare(mgr1, prep_req1)
    consume_req1 = DeploymentRunCreateRequest(
        configurations=[cfg1],
        prepared_plan_id=plan1.id,
        expected_plan_digest=plan1.digest,
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "target_namespace": "lens-deploy-65",
        },
    )
    assert await prepared_plans.consume(mgr1, consume_req1) is not None

    # Case 2: prepare(frozen_ns) -> consume(none) succeeds
    cfg2, run2, mgr2 = make_case_and_manager("lens-deploy-66")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run2)
    prep_req2 = DeploymentRunCreateRequest(
        configurations=[cfg2],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "target_namespace": "lens-deploy-66",
        },
    )
    plan2 = await prepared_plans.prepare(mgr2, prep_req2)
    consume_req2 = DeploymentRunCreateRequest(
        configurations=[cfg2],
        prepared_plan_id=plan2.id,
        expected_plan_digest=plan2.digest,
        provenance={"cluster_session_id": "sess-1", "cluster_server_id": "cluster-a"},
    )
    assert await prepared_plans.consume(mgr2, consume_req2) is not None

    # Case 3: prepare(frozen_ns) -> consume(other_ns) MUST still reject
    cfg3, run3, mgr3 = make_case_and_manager("lens-deploy-67")
    monkeypatch.setattr(prepared_plans.DeploymentPlanService, "build_run", lambda *_args: run3)
    prep_req3 = DeploymentRunCreateRequest(
        configurations=[cfg3],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "target_namespace": "lens-deploy-67",
        },
    )
    plan3 = await prepared_plans.prepare(mgr3, prep_req3)
    consume_req3 = DeploymentRunCreateRequest(
        configurations=[cfg3],
        prepared_plan_id=plan3.id,
        expected_plan_digest=plan3.digest,
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "target_namespace": "lens-deploy-70",
        },
    )
    with pytest.raises(ValueError, match="prepare a new plan"):
        await prepared_plans.consume(mgr3, consume_req3)


@pytest.mark.asyncio
async def test_client_namespace_policy_exact_stripped_and_multi_case_active_execution_rejected(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.deploy import application, capabilities, prepared_plans
    from llm_d_lens.deploy.configuration_adapter import DeploymentConfigurationPlanner
    from llm_d_lens.deploy.contracts import DeploymentRunCreateRequest, DeploymentStatus
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_D_BENCH_NAMESPACE_PREFIX", "lens-deploy-")
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: None)
    monkeypatch.setattr(
        prepared_plans, "require_active_session", lambda _sid: SimpleNamespace(id="sess-1", server_id="cluster-a")
    )
    monkeypatch.setattr(application, "cluster_deployment_source", lambda *_args: {})
    monkeypatch.setattr(prepared_plans, "preflight", AsyncMock(return_value={"status": "pass"}))
    capabilities.clear_verified_namespaces()

    # 1. Client-supplied namespace_policy.exact in configuration.provenance is stripped (prefix preserved)
    content = {"model": {"name": "Qwen/Qwen3-0.6B"}}
    cfg = DeployableConfiguration(
        type="pd",
        format="helm",
        provider_ref="pd-disaggregation",
        content=content,
        checksum=configuration_checksum(content),
        provenance={
            "cluster_ref": {"id": "cluster-a"},
            "namespace_policy": {"exact": "lens-deploy-79", "prefix": "lens-deploy-64-"},
        },
    )
    planned_cases = DeploymentConfigurationPlanner().plan(
        [cfg], run_id="run-1", provenance={"cluster_server_id": "cluster-a"}
    )
    assert planned_cases[0].create_request.deployment_policy.value["namespace_policy"] == {"prefix": "lens-deploy-64-"}

    # bind_single_case_target_namespace(..., None) also strips any residual exact policy
    dummy_run = DeploymentRun(source_configurations=[cfg], provenance={"target_namespace": "lens-deploy-78"})
    planned_cases[0].create_request.deployment_policy.value["namespace_policy"] = {
        "exact": "lens-deploy-78",
        "prefix": "lens-deploy-64-",
    }
    application.bind_single_case_target_namespace(dummy_run, planned_cases[0], None)
    assert planned_cases[0].create_request.deployment_policy.value["namespace_policy"] == {"prefix": "lens-deploy-64-"}

    # 2. Multi-case consume() checks active execution ownership across all cases
    manifest_file = tmp_path / "ds.yaml"
    manifest_file.write_text("apiVersion: v1\nkind: Service\nmetadata:\n  name: router\n", encoding="utf-8")
    ns_iter = iter(["lens-deploy-62", "lens-deploy-63"])

    async def fake_prepare_case(_case):
        return (
            GuideDeploymentArtifact(
                guide_id="pd-disaggregation",
                artifact_hash="h",
                manifest_ref=str(manifest_file),
                deployment_contract={},
            ),
            {"namespace": next(ns_iter), "runtime": {}},
        )

    worker = SimpleNamespace(prepare_case=AsyncMock(side_effect=fake_prepare_case))
    active_exec = SimpleNamespace(execution_id="exec-2", namespace="lens-deploy-63", status=DeploymentStatus.READY)
    manager = SimpleNamespace(
        store=SimpleNamespace(list_executions=lambda: [active_exec]),
        _worker=Mock(return_value=worker),
        worker_for_run=Mock(return_value=worker),
        _schedule_run=Mock(),
    )
    multi_req = DeploymentRunCreateRequest(
        configurations=[cfg, cfg],
        provenance={"cluster_session_id": "sess-1", "cluster_server_id": "cluster-a"},
    )
    multi_plan = await prepared_plans.prepare(manager, multi_req)
    multi_req.prepared_plan_id = multi_plan.id
    multi_req.expected_plan_digest = multi_plan.digest
    with pytest.raises(ValueError, match="already used by an active deployment"):
        await prepared_plans.consume(manager, multi_req)
    manager._schedule_run.assert_not_called()


@pytest.mark.asyncio
async def test_prepared_plan_and_placement_preflight_accept_runtime_class_on_403(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import yaml

    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.placement_preflight import placement_preflight
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryForbiddenError

    manifest = yaml.safe_dump(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {
                "replicas": 1,
                "template": {
                    "spec": {
                        "runtimeClassName": "nvidia",
                        "containers": [{"name": "modelserver", "resources": {"limits": {"nvidia.com/gpu": "1"}}}],
                    }
                },
            },
        }
    )
    node = {
        "metadata": {"name": "gpu-1"},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "4", "pods": "100"},
        },
    }
    docs = list(yaml.safe_load_all(manifest))

    # Direct placement_preflight accepts runtimeClassName="nvidia" when runtime_classes is None (403)
    direct_403 = placement_preflight(docs, [node], [], runtime_classes=None)
    assert direct_403["errors"] == []
    assert direct_403["status"] == "pass"
    assert "RuntimeClass scheduling and overhead" in direct_403["unmodeled"]

    # Unrestricted without RuntimeClass/nvidia still fails with RUNTIMECLASS_UNAVAILABLE
    direct_missing = placement_preflight(docs, [node], [], runtime_classes=[])
    assert direct_missing["status"] == "fail"
    assert any(err["code"] == "RUNTIMECLASS_UNAVAILABLE" for err in direct_missing["errors"])

    # prepared_plans.preflight degrades to status="unknown" (not "fail") on runtimeclasses 403
    plan = DeploymentPreparedPlan(
        cluster_id="cluster-1",
        digest="sha256:rc-403",
        payload={
            "artifacts": [
                {
                    "manifest": manifest,
                    "context": {"namespace": "lens-deploy-69"},
                    "artifact": {"guide_id": "source-composition", "deployment_contract": {}},
                }
            ]
        },
        preflight={},
    )

    async def fake_inventory(_cluster_id, resource):
        if resource == "runtimeclasses":
            raise ClusterInventoryForbiddenError("runtimeclasses is forbidden")
        return []

    monkeypatch.setattr(
        prepared_plans, "fetch_cluster_nodes_and_pods", AsyncMock(return_value=([node], [], "kubernetes"))
    )
    monkeypatch.setattr(prepared_plans, "inventory", fake_inventory)
    monkeypatch.setattr(prepared_plans, "_namespace_bootstrapped", AsyncMock(return_value=True))
    monkeypatch.setattr(prepared_plans, "scoped_runner", lambda _cid: SimpleNamespace())

    report_403 = await prepared_plans.preflight(plan)
    assert report_403["errors"] == []
    assert report_403["status"] == "unknown"
    assert "RuntimeClass inspection is restricted (403)" in report_403["unmodeled"]
    assert "RuntimeClass scheduling and overhead" in report_403["unmodeled"]

    async def fake_inventory_unrestricted(_cluster_id, _resource):
        return []

    monkeypatch.setattr(prepared_plans, "inventory", fake_inventory_unrestricted)
    report_unrestricted_missing = await prepared_plans.preflight(plan)
    assert report_unrestricted_missing["status"] == "fail"
    assert any(err["code"] == "RUNTIMECLASS_UNAVAILABLE" for err in report_unrestricted_missing["errors"])


@pytest.mark.asyncio
async def test_evaluation_prepares_one_plan_per_deployment_group_and_reuses_it(monkeypatch):
    import importlib

    from llm_d_lens.db.dao import deployment_plan as plan_dao_module
    from llm_d_lens.deploy import prepared_plans

    module = importlib.import_module("llm_d_lens.evaluation.router")
    workflow = {
        "kind": "workflow",
        "id": "00000000-0000-4000-8000-000000000401",
        "cluster_id": "cluster-1",
        "cluster_session_id": "session-1",
        "owner_user_id": "alice",
        "acknowledge_unknown": True,
        "cases": [
            {"id": "guide-s1", "kind": "guide", "status": "queued", "deployment_group_id": "setup-1:guide"},
            {"id": "guide-s2", "kind": "guide", "status": "queued", "deployment_group_id": "setup-1:guide"},
            {
                "id": "baseline-s1",
                "kind": "baseline",
                "status": "queued",
                "deployment_group_id": "setup-1:baseline:direct-vllm",
            },
        ],
    }
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum="x",
        content={"comparisonBudget": {"resource": "example.com/device", "quantity": 4}},
    )
    monkeypatch.setattr(module, "_case_configuration", lambda *_: configuration)
    monkeypatch.setattr(module, "_runtime_binding", lambda _wf: None)
    calls = []
    plans: dict[str, SimpleNamespace] = {}

    async def fake_prepare(_manager, request, *, owner_user_id=None):
        calls.append(request.provenance["evaluation_case_id"])
        number = len(calls)
        plan = SimpleNamespace(
            id=f"plan-{number}",
            digest=f"digest-{number}",
            cluster_id="cluster-1",
            owner_user_id="alice",
            run_id=None,
            payload={
                "requestIdentity": prepared_plans.request_identity(request),
                "artifacts": [],
                "run": {"cases": [{"create_request": {"provenance": dict(request.provenance)}}]},
            },
            preflight={},
        )
        plans[plan.id] = plan
        return plan

    monkeypatch.setattr(prepared_plans, "prepare", fake_prepare)
    monkeypatch.setattr(prepared_plans, "public_plan", lambda plan: {"id": plan.id, "digest": plan.digest})

    class _Dao:
        def get(self, plan_id):
            return plans.get(plan_id)

    monkeypatch.setattr(plan_dao_module, "DeploymentPlanDao", _Dao)

    await module._prepare_evaluation_plans(workflow)

    # Two deployment groups, two plans: both scenarios in a group share one reviewed plan.
    assert calls == ["guide-s1", "baseline-s1"]
    assert workflow["cases"][0]["prepared_plan_id"] == workflow["cases"][1]["prepared_plan_id"] == "plan-1"
    assert workflow["cases"][2]["prepared_plan_id"] == "plan-2"
    assert workflow["status"] == "awaiting_review"
    assert [item["id"] for item in workflow["prepared_plans"]] == ["plan-1", "plan-2"]

    await module._prepare_evaluation_plans(workflow)

    # Preparation is idempotent: an unconsumed plan for the group is reused, not prepared again.
    assert calls == ["guide-s1", "baseline-s1"]


@pytest.mark.asyncio
async def test_evaluation_replaces_stale_group_plan_and_releases_replaced_claim(monkeypatch):
    import importlib

    from llm_d_lens.db.dao import deployment_plan as plan_dao_module
    from llm_d_lens.deploy import prepared_plans

    module = importlib.import_module("llm_d_lens.evaluation.router")
    workflow = {
        "kind": "workflow",
        "id": "00000000-0000-4000-8000-000000000402",
        "cluster_id": "cluster-1",
        "owner_user_id": "alice",
        "cases": [
            {
                "id": "guide-s1",
                "kind": "guide",
                "status": "queued",
                "deployment_group_id": "setup-1:guide",
                "prepared_plan_id": "plan-other-cluster",
                "prepared_plan_digest": "old",
            },
        ],
    }
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum="x",
        content={"disaggregatedSet": {"slices": 2}},
    )
    monkeypatch.setattr(module, "_case_configuration", lambda *_: configuration)
    monkeypatch.setattr(
        module,
        "_evaluation_deployment_request",
        lambda _wf, case: SimpleNamespace(request_id=f"req-{case['id']}", provenance={}),
    )
    old_plan = SimpleNamespace(
        id="plan-other-cluster",
        digest="old",
        cluster_id="another-cluster",
        owner_user_id="alice",
        run_id=None,
        payload={"artifacts": [], "run": {"cases": []}},
        preflight={},
    )

    class _Dao:
        def get(self, plan_id):
            return old_plan if plan_id == old_plan.id else None

    monkeypatch.setattr(plan_dao_module, "DeploymentPlanDao", _Dao)
    released = []

    async def fake_release(plan):
        released.append(plan.id)

    monkeypatch.setattr(module, "_release_prepared_plan_claim", fake_release)

    async def fake_prepare(_manager, _request, *, owner_user_id=None):
        return SimpleNamespace(
            id="plan-new",
            digest="new",
            cluster_id="cluster-1",
            owner_user_id="alice",
            run_id=None,
            payload={"artifacts": [], "run": {"cases": []}},
            preflight={},
        )

    monkeypatch.setattr(prepared_plans, "prepare", fake_prepare)
    monkeypatch.setattr(prepared_plans, "public_plan", lambda plan: {"id": plan.id, "digest": plan.digest})

    await module._prepare_evaluation_plans(workflow)

    assert released == ["plan-other-cluster"]
    assert workflow["cases"][0]["prepared_plan_id"] == "plan-new"


@pytest.mark.asyncio
async def test_evaluation_prepare_failure_releases_plans_created_before_the_failure(monkeypatch):
    import importlib

    from llm_d_lens.db.dao import deployment_plan as plan_dao_module
    from llm_d_lens.deploy import prepared_plans

    module = importlib.import_module("llm_d_lens.evaluation.router")
    workflow = {
        "kind": "workflow",
        "id": "00000000-0000-4000-8000-000000000403",
        "cluster_id": "cluster-1",
        "cluster_session_id": "session-1",
        "owner_user_id": "alice",
        "cases": [
            {"id": "guide-s1", "kind": "guide", "status": "queued", "deployment_group_id": "group-1"},
            {"id": "guide-s2", "kind": "guide", "status": "queued", "deployment_group_id": "group-2"},
        ],
    }
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum="x",
        content={"disaggregatedSet": {"slices": 2}},
    )
    monkeypatch.setattr(module, "_case_configuration", lambda *_: configuration)
    monkeypatch.setattr(module, "_runtime_binding", lambda _wf: None)

    class _Dao:
        def get(self, _plan_id):
            return None

    monkeypatch.setattr(plan_dao_module, "DeploymentPlanDao", _Dao)
    calls = []

    async def fake_prepare(_manager, request, *, owner_user_id=None):
        calls.append(request.provenance["evaluation_case_id"])
        if len(calls) == 2:
            raise RuntimeError("render failed")
        return SimpleNamespace(
            id="plan-created",
            digest="digest-created",
            cluster_id="cluster-1",
            owner_user_id="alice",
            run_id=None,
            payload={"artifacts": [], "run": {"cases": []}},
            preflight={},
        )

    monkeypatch.setattr(prepared_plans, "prepare", fake_prepare)
    monkeypatch.setattr(prepared_plans, "public_plan", lambda plan: {"id": plan.id, "digest": plan.digest})
    released = []

    async def fake_release(plan):
        released.append(plan.id)

    monkeypatch.setattr(module, "_release_prepared_plan_claim", fake_release)

    with pytest.raises(RuntimeError, match="render failed"):
        await module._prepare_evaluation_plans(workflow)

    # The first group's plan was created and reviewed; the later failure abandons it and releases its claim.
    assert released == ["plan-created"]


@pytest.mark.asyncio
async def test_prepare_releases_an_acquired_claim_when_artifact_preparation_fails(monkeypatch):
    from llm_d_lens.deploy import namespace_pool, prepared_plans
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    content = {"model": {"name": "demo"}}
    configuration = DeployableConfiguration(
        type="baseline",
        format="helm",
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(content),
        content=content,
        provenance={"cluster_ref": {"id": "cluster-1"}},
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={"cluster_session_id": "session-1", "cluster_server_id": "cluster-1"},
    )
    from llm_d_lens.deploy import application as deploy_application

    monkeypatch.setattr(
        prepared_plans,
        "require_active_session",
        lambda _sid: SimpleNamespace(id="session-1", server_id="cluster-1"),
    )
    monkeypatch.setattr(deploy_application, "cluster_deployment_source", lambda *_: {})

    class _RunCase:
        create_request = SimpleNamespace(
            request_id="acquired-draft",
            provenance={},
            deployment_policy=SimpleNamespace(value={}),
        )
        source_configuration_ordinal = 0

    run = SimpleNamespace(cases=[_RunCase()], provenance={}, model_dump=lambda mode="json": {})

    class _PlanService:
        def __init__(self, _store):
            pass

        def build_run(self, _request):
            return run

    class _Worker:
        async def prepare_case(self, _case):
            raise RuntimeError("render failed")

    class _Manager:
        store = SimpleNamespace()

        def _worker(self, _run):
            return _Worker()

    monkeypatch.setattr(prepared_plans, "DeploymentPlanService", _PlanService)
    released = []

    async def fake_release(cluster_id, draft_id, *, owner_user_id=None):
        released.append((cluster_id, draft_id, owner_user_id))

    monkeypatch.setattr(namespace_pool, "release_claim", fake_release)

    with pytest.raises(RuntimeError, match="render failed"):
        await prepared_plans.prepare(_Manager(), request, owner_user_id="alice")

    assert released == [("cluster-1", "acquired-draft", "alice")]


@pytest.mark.asyncio
async def test_evaluation_replaces_a_reusable_matching_plan_whose_claim_was_lost(monkeypatch):
    import importlib

    from llm_d_lens.db.dao import deployment_plan as plan_dao_module
    from llm_d_lens.deploy import namespace_pool, prepared_plans

    module = importlib.import_module("llm_d_lens.evaluation.router")
    workflow = {
        "kind": "workflow",
        "id": "00000000-0000-4000-8000-000000000404",
        "cluster_id": "cluster-1",
        "cluster_session_id": "session-1",
        "owner_user_id": "alice",
        "runtime": {},
        "cases": [
            {
                "id": "guide-1",
                "kind": "guide",
                "status": "queued",
                "deployment_group_id": "setup-1:guide",
                "prepared_plan_id": "plan-old",
                "prepared_plan_digest": "old",
            }
        ],
    }
    configuration = DeployableConfiguration(
        type="pd",
        format="manifest",
        provider_ref="pd-disaggregation",
        checksum="x",
        content={"disaggregatedSet": {"slices": 2}},
    )
    monkeypatch.setattr(module, "_case_configuration", lambda *_: configuration)
    monkeypatch.setattr(module, "_runtime_binding", lambda _wf: None)
    identity_request = module._evaluation_deployment_request(
        workflow, {**workflow["cases"][0], "prepared_plan_id": None}
    )
    old_plan = SimpleNamespace(
        id="plan-old",
        digest="old",
        cluster_id="cluster-1",
        owner_user_id="alice",
        run_id=None,
        payload={
            "requestIdentity": prepared_plans.request_identity(identity_request),
            "artifacts": [{"context": {"namespace": "lens-deploy-75"}}],
            "run": {
                "cases": [
                    {
                        "create_request": {
                            "request_id": "claim-old",
                            "provenance": dict(identity_request.provenance),
                        }
                    }
                ]
            },
        },
        preflight={},
    )

    class _Dao:
        def get(self, plan_id):
            return old_plan if plan_id == old_plan.id else None

    monkeypatch.setattr(plan_dao_module, "DeploymentPlanDao", _Dao)
    monkeypatch.setattr(
        namespace_pool,
        "validate_claim",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(namespace_pool.NamespaceClaimLostError("claim is gone")),
    )
    released = []

    async def fake_release(plan):
        released.append(plan.id)

    monkeypatch.setattr(module, "_release_prepared_plan_claim", fake_release)

    async def fake_prepare(_manager, _request, *, owner_user_id=None):
        return SimpleNamespace(
            id="plan-new",
            digest="new",
            cluster_id="cluster-1",
            owner_user_id="alice",
            run_id=None,
            payload={"artifacts": [], "run": {"cases": []}},
            preflight={},
        )

    monkeypatch.setattr(prepared_plans, "prepare", fake_prepare)
    monkeypatch.setattr(prepared_plans, "public_plan", lambda plan: {"id": plan.id, "digest": plan.digest})

    await module._prepare_evaluation_plans(workflow)

    assert released == ["plan-old"]
    assert workflow["cases"][0]["prepared_plan_id"] == "plan-new"


def test_deployment_run_request_ignores_client_supplied_owner_provenance():
    content = {"model": {"name": "demo"}}
    configuration = DeployableConfiguration(
        type="baseline",
        format="helm",
        provider_ref="optimized-baseline",
        checksum="x",
        content=content,
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={"_owner_user_id": "mallory"},
    )

    assert "_owner_user_id" not in request.provenance


@pytest.mark.asyncio
async def test_prepare_does_not_store_a_client_supplied_owner_without_a_server_owner(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.deploy import application as deploy_application
    from llm_d_lens.deploy import namespace_pool, prepared_plans
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    content = {"model": {"name": "demo"}}
    configuration = DeployableConfiguration(
        type="baseline",
        format="helm",
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(content),
        content=content,
        provenance={"cluster_ref": {"id": "cluster-1"}, "_owner_user_id": "mallory"},
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={"cluster_session_id": "session-1", "cluster_server_id": "cluster-1"},
    )
    monkeypatch.setattr(
        prepared_plans,
        "require_active_session",
        lambda _sid: SimpleNamespace(id="session-1", server_id="cluster-1"),
    )
    monkeypatch.setattr(deploy_application, "cluster_deployment_source", lambda *_: {})

    seen_case_provenance = []

    class _RunCase:
        create_request = SimpleNamespace(
            request_id="acquired-draft",
            provenance={"_owner_user_id": "mallory"},
            deployment_policy=SimpleNamespace(value={}),
        )
        source_configuration_ordinal = 0

    run = SimpleNamespace(cases=[_RunCase()], provenance={"_owner_user_id": "mallory"})

    class _PlanService:
        def __init__(self, _store):
            pass

        def build_run(self, bound):
            assert "_owner_user_id" not in bound.provenance
            assert "_owner_user_id" not in bound.configurations[0].provenance
            return run

    class _Worker:
        async def prepare_case(self, case):
            seen_case_provenance.append(dict(case.create_request.provenance))
            raise RuntimeError("render failed")

    class _Manager:
        store = SimpleNamespace()

        def _worker(self, _run):
            return _Worker()

    monkeypatch.setattr(prepared_plans, "DeploymentPlanService", _PlanService)

    async def fake_release(*_args, **_kwargs):
        return None

    monkeypatch.setattr(namespace_pool, "release_claim", fake_release)

    with pytest.raises(RuntimeError, match="render failed"):
        await prepared_plans.prepare(_Manager(), request, owner_user_id=None)

    assert seen_case_provenance == [{}]
