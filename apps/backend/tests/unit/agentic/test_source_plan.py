import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_d_lens.agentic import source_plan as source
from llm_d_lens.agentic.facts import PlanningEvidence
from llm_d_lens.agentic.models import AgenticCandidate, AgenticDeploymentCreateRequest, AgenticDeploymentRun
from llm_d_lens.agentic.planner import (
    PlannedCandidate,
    PlannerDecision,
    PlanningFacts,
    StreamingAdmissionBudgets,
    WorkloadProfile,
)
from llm_d_lens.agentic.planning_snapshot import PlanningSnapshotStore
from llm_d_lens.agentic.service import AgenticDeploymentService
from llm_d_lens.configuration.decision_engine import optimization_choices, rank_manual_candidates
from llm_d_lens.configuration.plan_models import ConfigurationPlan, DeploymentRequirements
from llm_d_lens.deploy.source_composition import bind_model, dump


def bundle(features=("prefix",)):
    binding = {
        "entryId": "cache",
        "storageVolumeId": "volume",
        "model": "test/model",
        "revision": "pinned",
        "volumeSource": {"nfs": {"server": "nfs.example.com", "path": "/exports"}},
        "pvcName": "weights",
        "namespace": "cache",
    }
    docs = [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "cache"}},
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "engine", "namespace": "cache"},
            "spec": {
                "replicas": 1,
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "modelserver",
                                "image": "test:pinned",
                                "command": ["vllm", "serve"],
                                "args": [
                                    "test/model",
                                    "--tensor-parallel-size=1",
                                    "--max-model-len=1024",
                                    "--gpu-memory-utilization=0.9",
                                    "--enable-prefix-caching",
                                ],
                            }
                        ]
                    }
                },
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "inference", "namespace": "cache"},
            "spec": {"ports": [{"port": 8000}]},
        },
    ]
    bind_model(docs, binding)
    return {
        "commit": "a" * 40,
        "compositionChecksum": "baseline",
        "resourceCount": len(docs),
        "optimizations": {"features": [{"id": identifier, "state": "configured"} for identifier in features]},
        "validation": {"warnings": [], "hardware": {"demand": {"fixture/device": 1}}, "clusterValidated": False},
        "files": [
            {"name": "deployment.yaml", "content": dump(docs)},
            {
                "name": "provenance.json",
                "content": json.dumps(
                    {"modelBinding": binding, "components": [{"path": "guides/optimized-baseline/fixture"}]}
                ),
            },
        ],
    }


def test_joint_candidate_rejects_changed_topology_missing_cache_and_imprecise_router(monkeypatch):
    candidate = PlannedCandidate(
        id="joint",
        provider_ref="optimized-baseline",
        replicas=1,
        tensor_parallel_size=1,
        required_gpus=1,
        deployable=True,
        max_model_len=1024,
        gpu_memory_utilization=0.9,
        native_cpu_cache_gib=2,
        prefix_routing=True,
        evidence_ids=[source.JOINT_SEARCH_ID],
    )
    manifest = bundle(features=("prefix", "affinity"))
    with pytest.raises(ValueError, match="native CPU KV cache"):
        source.candidate_from_bundle(candidate, manifest)
    docs = source.bundle_documents(manifest)
    cfg = {"kv_connector": "OffloadingConnector", "kv_connector_extra_config": {"cpu_bytes_to_use": 2 * 1024**3}}
    deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
    deployment["spec"]["template"]["spec"]["containers"][0]["args"].append("--kv-transfer-config=" + json.dumps(cfg))
    manifest["files"][0]["content"] = dump(docs)
    with pytest.raises(ValueError, match="precise prefix-aware routing"):
        source.candidate_from_bundle(candidate, manifest)
    monkeypatch.setattr(source, "has_precise_router_policy", lambda _docs: True)
    assert source.candidate_from_bundle(candidate, manifest).evidence_ids == [source.JOINT_SEARCH_ID]
    with pytest.raises(ValueError, match="changed a topology"):
        source.candidate_from_bundle(candidate.model_copy(update={"replicas": 2}), manifest)


@pytest.mark.parametrize(("offload", "routing"), [(False, False), (False, True), (True, False)])
def test_joint_manifest_preserves_independent_feature_choices(workflow, monkeypatch, offload, routing):
    _, run, _ = workflow
    candidate = run.candidates[0].model_copy(
        update={
            "native_cpu_cache_gib": 2 if offload else None,
            "prefix_routing": routing,
            "evidence_ids": [source.JOINT_SEARCH_ID],
        }
    )
    manifest = bundle(features=("prefix", "affinity") if routing else ("prefix",))
    if offload:
        docs = source.bundle_documents(manifest)
        cfg = {"kv_connector": "OffloadingConnector", "kv_connector_extra_config": {"cpu_bytes_to_use": 2 * 1024**3}}
        deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
        deployment["spec"]["template"]["spec"]["containers"][0]["args"].append(
            "--kv-transfer-config=" + json.dumps(cfg)
        )
        manifest["files"][0]["content"] = dump(docs)
    monkeypatch.setattr(source, "has_precise_router_policy", lambda _docs: routing)
    actual = source.candidate_from_bundle(candidate, manifest)
    assert actual.native_cpu_cache_gib == candidate.native_cpu_cache_gib
    assert actual.prefix_routing is routing
    assert actual.evidence_ids == [source.JOINT_SEARCH_ID]
    with pytest.raises(ValueError, match="native CPU KV cache"):
        source.candidate_from_bundle(
            candidate.model_copy(update={"native_cpu_cache_gib": None if offload else 2}), manifest
        )
    with pytest.raises(ValueError, match="prefix-aware routing"):
        source.candidate_from_bundle(candidate.model_copy(update={"prefix_routing": not routing}), manifest)


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    facts = PlanningFacts(8, 32, 4, cpu_buffer_gib=128)
    requirements = DeploymentRequirements(
        model="test/model", cluster_id="cluster", hard_constraints={"maxAccelerators": 2}
    )
    request = AgenticDeploymentCreateRequest(
        model="test/model",
        deployment_name="fixture",
        cluster_session_id="a" * 36,
        storage_volume_id="volume",
        replicas=1,
        tensor_parallel_size=1,
        max_model_len=1024,
        planning_facts=facts,
        planning_mode="manual",
        requirements=requirements,
    )
    candidates = [
        PlannedCandidate(
            id=identifier,
            provider_ref="optimized-baseline",
            replicas=1,
            tensor_parallel_size=1,
            required_gpus=1,
            deployable=True,
            max_model_len=1024,
            gpu_memory_utilization=0.9,
        )
        for identifier in ("a", "b")
    ]
    run = AgenticDeploymentRun(
        request=request,
        status="awaiting_approval",
        candidates=candidates,
        selected_candidate=AgenticCandidate(
            id="a", replicas=1, tensor_parallel_size=1, max_model_len=1024, gpu_memory_utilization=0.9
        ),
        configuration_plan=ConfigurationPlan(plan_id="initial", mode="manual", requirements=requirements),
    )
    service = AgenticDeploymentService(snapshot_store=PlanningSnapshotStore(tmp_path))
    service._runs[run.id] = run
    session = SimpleNamespace(id="a" * 36, server_id="cluster")
    monkeypatch.setattr(source, "require_active_session", lambda _: session)
    monkeypatch.setattr(source, "all_profiles", lambda: [SimpleNamespace(id="fixture", upstream_variant="fixture")])

    async def resolve(*args, **kwargs):
        return SimpleNamespace(facts=facts)

    async def binding(*args, **kwargs):
        return source.bundle_binding(bundle())

    async def compose(request, body, **_):
        assert body["deploymentIntent"]["maxDevices"] == 2
        return bundle(("prefix", "chunked") if body.get("extra") else ("prefix",))

    monkeypatch.setattr(source, "resolve_planning_facts", resolve)
    monkeypatch.setattr(source, "model_binding", binding)
    monkeypatch.setattr(source, "compose", compose)
    proposals = [
        {
            "candidate_id": identifier,
            "draft": {"profileId": "fixture"},
            "composition": {"clusterId": "cluster", "modelCacheEntryId": "cache", "extra": identifier == "b"},
        }
        for identifier in ("a", "b")
    ]
    return service, run, proposals


def test_manual_compares_final_features_persists_revision_and_restores(workflow, monkeypatch):
    service, run, proposals = workflow
    run.configuration_plan.resource_estimate = {"available_accelerators": 99}
    original_convert = source.candidate_from_bundle
    converted_ids = []

    def convert(candidate, rendered, **kwargs):
        converted_ids.append(candidate.id)
        return original_convert(candidate, rendered, **kwargs)

    monkeypatch.setattr(source, "candidate_from_bundle", convert)
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    assert result.selected_candidate.id == "b"
    assert sorted(converted_ids) == ["a", "b"]
    assert result.revision == 2
    assert {"prefix", "chunked"} <= set(result.configuration_plan.selected_capabilities)
    assert len(result.configuration_plan.decisions) == 40
    assert result.configuration_plan.configuration["checksum"] != "baseline"
    assert result.source_endpoint is None
    restored = service._snapshot_store.load_run(run.id)
    assert restored.configuration_plan.source_bundle == result.configuration_plan.source_bundle
    estimate = result.configuration_plan.resource_estimate
    assert estimate["available_accelerators"] == 4
    assert estimate["accelerators"] == 1
    assert estimate["checked_at"]
    assert estimate["cluster_id"] == "cluster"
    assert estimate["source"] == "cluster-planning-facts"
    assert restored.configuration_plan.resource_estimate == estimate


@pytest.mark.parametrize(
    ("score", "gpus", "rejected", "winner"),
    [(1, 1, False, "b"), (0.9, 1, False, "a"), (1, 2, False, "a"), (1, 1, True, "a")],
)
def test_joint_source_comparison_breaks_only_simulator_ties_by_verified_coverage(
    workflow, monkeypatch, score, gpus, rejected, winner
):
    service, run, proposals = workflow
    for candidate in run.candidates:
        candidate.evidence_ids = [source.JOINT_SEARCH_ID]
        candidate.prefix_routing = False
    offload = run.candidates[1]
    offload.native_cpu_cache_gib = 2
    offload.tensor_parallel_size = gpus
    offload.required_gpus = gpus
    run.planning_evidence = [
        PlanningEvidence(
            id=source.JOINT_SEARCH_ID,
            source="fixture",
            status="complete",
            details={
                "candidates": [
                    {
                        **{field: getattr(candidate, field) for field in source.JOINT_TOPOLOGY_FIELDS},
                        "cache_gib": candidate.native_cpu_cache_gib,
                        "prefix_routing": candidate.prefix_routing,
                        "used_gpus": candidate.required_gpus,
                        "optimization_score": score if candidate.id == "b" else 1,
                    }
                    for candidate in run.candidates
                ]
            },
        )
    ]
    run.configuration_plan.optimization_choices = optimization_choices(run.request.requirements)
    run.decision = PlannerDecision(
        action="select_candidate", candidate_id="a", fallback_candidate_ids=["b"], confidence=0.7, rationale="Fixture."
    )
    if rejected:
        proposals[1]["error"] = "Source check failed."

    async def compose(_request, body, **_):
        if not body.get("extra"):
            return bundle()
        manifest = bundle(("prefix", "cache"))
        docs = source.bundle_documents(manifest)
        deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
        args = deployment["spec"]["template"]["spec"]["containers"][0]["args"]
        args[1] = f"--tensor-parallel-size={gpus}"
        connector = {
            "kv_connector": "OffloadingConnector",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 2 * 1024**3},
        }
        args.append("--kv-transfer-config=" + json.dumps(connector))
        manifest["files"][0]["content"] = dump(docs)
        manifest["validation"]["hardware"]["demand"]["fixture/device"] = gpus
        return manifest

    monkeypatch.setattr(source, "compose", compose)
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals[::-1]), None
        )
    )
    assert result.selected_candidate.id == result.candidates[0].id == winner
    alternative = "b" if winner == "a" else "a"
    assert result.decision.fallback_candidate_ids == ([] if rejected else [alternative])

    def cache_choice(reviewed):
        return next(
            c for c in reviewed.configuration_plan.optimization_choices if c.capability_id == "external_kv_cache"
        )

    choice = cache_choice(result)
    assert choice.intended and choice.checked is (winner == "b")
    if not rejected:
        assert cache_choice(service.select_candidate(run.id, alternative)).checked is (alternative == "b")
    with pytest.raises(ValueError, match="plan changed"):
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
            )
        )


def test_selecting_reviewed_source_candidate_restores_exact_parameters(workflow):
    service, run, proposals = workflow
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    result.optimization = {"status": "completed", "best_candidate_id": "a"}
    result.source_endpoint = result.configuration_plan.endpoints[0]["value"]
    selected = service.select_candidate(run.id, "a")
    assert selected.revision == 3
    assert selected.selected_candidate.id == "a"
    assert selected.source_endpoint is None
    assert selected.optimization == result.optimization
    assert selected.configuration_plan.source_bundle == result.configuration_plan.source_candidates["a"]["bundle"]
    assert selected.configuration_plan.source_request["extra"] is False
    assert selected.configuration_plan.selected_capabilities == ["prefix"]
    assert selected.configuration_plan.resource_estimate == result.configuration_plan.resource_estimate
    assert service._snapshot_store.load_run(run.id).configuration_plan == selected.configuration_plan
    assert result.selected_candidate.id == "b"
    selected.optimization = {"status": "running"}
    with pytest.raises(ValueError, match="Finish or clean up"):
        service.select_candidate(run.id, "b")


@pytest.mark.parametrize("failure", ["model_binding_guide_error", "compose_auth_error"])
def test_composition_route_maps_storage_auth_failure_to_401_and_preserves_plan(workflow, monkeypatch, failure):
    from fastapi.responses import JSONResponse

    from llm_d_lens.agentic import router
    from llm_d_lens.auth import context as auth_context
    from llm_d_lens.deploy.guide_planning import GuideError
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError

    service, run, proposals = workflow
    previous = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    prior_bundle = previous.configuration_plan.source_bundle
    prior_revision = previous.revision
    if failure == "model_binding_guide_error":

        async def unauthorized(*_args, **_kwargs):
            raise GuideError("Cluster kubeconfig is unauthorized (401).", 401)

        monkeypatch.setattr(source, "model_binding", unauthorized)
    else:

        async def unauthorized_compose(*_args, **_kwargs):
            raise ClusterInventoryAuthError("Cluster kubeconfig is unauthorized (401).")

        monkeypatch.setattr(source, "compose", unauthorized_compose)
    monkeypatch.setattr(router, "service", service)
    monkeypatch.setattr(router, "_optimization_run", lambda _rid, _req: service.get(run.id))
    monkeypatch.setattr(auth_context, "require_route_permission", AsyncMock())
    request = SimpleNamespace(
        state=SimpleNamespace(principal=None),
        scope={
            "type": "http",
            "method": "POST",
            "path": f"/api/agentic-deployments/{run.id}/composition",
            "headers": [],
            "query_string": b"",
            "root_path": "",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
        },
    )
    response = asyncio.run(
        router.compose_deployment_plan(
            run.id,
            source.SourcePlanRequest(revision=prior_revision, compare=True, candidates=proposals),
            request,
        )
    )
    assert isinstance(response, JSONResponse)
    assert response.status_code == 401
    payload = json.loads(response.body)
    assert payload["status"] == 401
    assert payload["code"] == "kubeconfig_unauthorized"
    unchanged = service.get(run.id)
    assert unchanged.revision == prior_revision
    assert unchanged.configuration_plan.source_bundle == prior_bundle


@pytest.mark.parametrize("edit", [{"render_resources": True}, {"replicas": 2}])
def test_legacy_edits_cannot_replace_reviewed_source_parameters(workflow, monkeypatch, edit):
    from fastapi import HTTPException

    from llm_d_lens.agentic import router
    from llm_d_lens.agentic.models import AgenticCandidateSelectionRequest

    service, run, proposals = workflow
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    monkeypatch.setattr(router, "service", service)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            router.select_agentic_candidate(run.id, AgenticCandidateSelectionRequest(candidate_id="b", **edit), None)
        )
    assert error.value.status_code == 409
    assert "composition endpoint" in error.value.detail
    assert service.get(run.id) is result


def test_required_feature_failure_and_foreign_cluster_leave_original_untouched(workflow):
    service, run, proposals = workflow
    run.request.requirements.required_features = ["chunked_prefill"]
    proposals[0]["composition"]["clusterId"] = "another-cluster"
    proposals[1]["composition"]["extra"] = False
    with pytest.raises(ValueError, match="No composition passed"):
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
            )
        )
    assert service.get(run.id) is run
    assert run.configuration_plan.source_bundle is None


@pytest.mark.parametrize(
    ("mode_file", "approved", "message"),
    [
        ("predicted-latency.values.yaml", False, None),
        ("predicted-latency.values.yaml", True, None),
        ("predicted-latency-slo.values.yaml", True, None),
        ("predicted-latency-slo.values.yaml", False, "SLO-aware admission can reject requests"),
        ("predicted-latency-pd.values.yaml", True, "exactly one pinned router mode"),
    ],
)
def test_slo_aware_latency_routing_needs_the_operators_explicit_admission_permission(
    workflow, mode_file, approved, message
):
    service, run, proposals = workflow
    if approved:
        budgets = StreamingAdmissionBudgets(ttft_ms=1375, tpot_ms=73)
        run.request = run.request.model_copy(
            update={"planning_facts": replace(run.request.planning_facts, streaming_admission=budgets)}
        )
    proposal = proposals[0]
    proposal["composition"]["router"] = {
        "values": [
            {"path": "guides/recipes/router/base.values.yaml"},
            {"path": f"guides/predicted-latency-routing/router/{mode_file}"},
        ]
    }
    request = source.SourcePlanRequest(revision=1, candidates=[proposal])
    if message is None:
        asyncio.run(source.render_source_plan(service, run.id, request, None))
    else:
        with pytest.raises(ValueError, match=message):
            asyncio.run(source.render_source_plan(service, run.id, request, None))


def test_identical_source_failures_are_reported_once_without_changing_plan(workflow, monkeypatch):
    service, run, proposals = workflow
    message = "Inspect the chart and pin a concrete version before generating."

    async def failed_compose(*_, **__):
        raise source.GuideError(message)

    monkeypatch.setattr(source, "compose", failed_compose)
    with pytest.raises(ValueError) as error:
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
            )
        )
    assert str(error.value) == f"No composition passed: {message}"
    assert service.get(run.id) is run
    assert run.configuration_plan.source_bundle is None


def test_compare_requires_all_candidates_and_rejects_midflight_revisions(workflow, monkeypatch):
    service, run, proposals = workflow
    with pytest.raises(ValueError, match="every retained"):
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals[:1]), None
            )
        )
    original = source.compose

    async def raced(request, body, **kwargs):
        run.revision += 1
        return await original(request, body, **kwargs)

    monkeypatch.setattr(source, "compose", raced)
    with pytest.raises(ValueError, match="changed during"):
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None
            )
        )
    assert run.configuration_plan.source_bundle is None


def test_ai_assisted_plan_uses_same_source_coverage_selection(workflow):
    service, run, proposals = workflow
    run.request.planning_mode = "agentic"
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    assert result.selected_candidate.id == "b"
    assert len(result.configuration_plan.source_candidates) == 2


@pytest.mark.parametrize("reject_first", [False, True])
def test_agentic_source_review_keeps_ai_reason_and_evidence_only_for_original_choice(workflow, reject_first):
    service, run, proposals = workflow
    run.request.planning_mode = "agentic"
    run.planner = "openai-compatible"
    run.decision = PlannerDecision(
        action="select_candidate",
        candidate_id="a",
        fallback_candidate_ids=["b"],
        confidence=0.9,
        rationale="AI prefers candidate a based on its benchmark.",
        evidence_ids=["benchmark:first"],
        reference_material_ids=["case:first"],
    )
    run.decision_evidence_ids = ["cluster-overview:cluster", "benchmark:first"]
    run.decision_metadata = service._decision_metadata(run.planner, None, 2)
    if reject_first:
        proposals[0]["error"] = "This source variant has unsupported prerequisites."
    result = asyncio.run(
        source.render_source_plan(
            service, run.id, source.SourcePlanRequest(revision=1, compare=True, candidates=proposals), None
        )
    )
    assert result.decision.candidate_id == result.selected_candidate.id
    if reject_first:
        assert result.selected_candidate.id == "b"
        assert "Source checks selected compatible alternative b." in result.decision.rationale
        assert run.decision.rationale not in result.decision.rationale
        assert result.decision.evidence_ids == result.decision_evidence_ids == []
        assert result.decision.reference_material_ids == []
        assert result.decision.confidence == 0
        assert "Source" in result.decision_metadata.selection_method
        assert "first recommendation failed" in result.configuration_plan.validation["warnings"][-1]
        assert result.configuration_plan.validation["coverage"]["rejected"][0]["candidate_id"] == "a"
        assert result.configuration_plan.validation["coverage"]["rejected"][0]["candidate"]["replicas"] == 1
        assert result.configuration_plan.validation["coverage"]["rejected"][0]["candidate"]["provider_ref"] == (
            "optimized-baseline"
        )
    else:
        assert result.selected_candidate.id == "a"
        assert result.decision.rationale == run.decision.rationale
        assert result.decision.evidence_ids == run.decision.evidence_ids
        assert result.decision_evidence_ids == run.decision_evidence_ids


def test_memory_and_required_exclusion_use_final_manifest(workflow):
    _, run, _ = workflow
    facts = PlanningFacts(8, 32, 4)
    parsed = source.bundle_documents(bundle())
    assert source.validate_memory(run, parsed, facts)
    with pytest.raises(ValueError):
        source.validate_memory(run, parsed, PlanningFacts(800, 1, 4))
    run.request.requirements.forbidden_features = ["prefix_cache"]
    with pytest.raises(ValueError, match="Forbidden"):
        source.validate_requirements(run, bundle())


def test_final_edits_update_candidate_sizes_and_invalidate_old_predictions(workflow):
    _, run, _ = workflow
    candidate = run.candidates[0].model_copy(update={"slo_status": "satisfied", "score": 0.9})
    rendered = bundle()
    parsed = source.bundle_documents(rendered)
    parsed[1]["spec"]["replicas"] = 2
    parsed[1]["spec"]["template"]["spec"]["containers"][0]["args"].append("--max-num-seqs=12")
    rendered["files"][0]["content"] = dump(parsed)
    rendered["validation"]["hardware"]["demand"] = {"nvidia.com/gpu": 2}
    updated = source.candidate_from_bundle(candidate, rendered)
    assert updated.replicas == 2
    assert updated.required_gpus == 2
    assert updated.slo_status == "unknown"
    assert updated.score is None
    assert candidate.slo_status == "satisfied"


def test_final_resources_clear_removed_seed_optimizations(workflow):
    _, run, _ = workflow
    candidate = run.candidates[0].model_copy(update={"native_cpu_cache_gib": 8, "prefix_routing": True})
    result = source.candidate_from_bundle(candidate, bundle())
    assert result.native_cpu_cache_gib is None
    assert result.prefix_routing is False


@pytest.mark.parametrize("recipe", ["optimized-baseline", "precise-prefix-cache-routing", "tiered-prefix-cache"])
def test_rendered_candidate_uses_source_recipe_identity(workflow, recipe):
    _, run, _ = workflow
    rendered = bundle()
    provenance = json.loads(rendered["files"][1]["content"])
    provenance["components"] = [{"path": f"guides/{recipe}/fixture"}]
    rendered["files"][1]["content"] = json.dumps(provenance)
    assert source.candidate_from_bundle(run.candidates[0], rendered).provider_ref == recipe
    provenance["components"].append({"path": "guides/tiered-prefix-cache/modelserver/fixture/vllm/native/cpu"})
    rendered["files"][1]["content"] = json.dumps(provenance)
    assert source.candidate_from_bundle(run.candidates[0], rendered).provider_ref == recipe
    if recipe != "tiered-prefix-cache":
        provenance["components"][-1]["path"] += "-unknown"
        rendered["files"][1]["content"] = json.dumps(provenance)
        with pytest.raises(ValueError, match="unambiguous source recipe"):
            source.candidate_from_bundle(run.candidates[0], rendered)
    provenance["components"] = [{"path": "custom/unknown"}]
    rendered["files"][1]["content"] = json.dumps(provenance)
    with pytest.raises(ValueError, match="unambiguous source recipe"):
        source.candidate_from_bundle(run.candidates[0], rendered)


def test_mixed_cpu_cache_capacities_are_not_reported_as_cache_free(workflow):
    from llm_d_lens.agentic.benchmark_context import configuration_snapshot
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    _, run, _ = workflow
    rendered = bundle()
    parsed = source.bundle_documents(rendered)
    prefill = deepcopy(parsed[1])
    prefill["metadata"]["name"] = "prefill"
    parsed.append(prefill)
    for workload, capacity in ((parsed[1], 8), (prefill, 16)):
        workload["spec"]["template"]["spec"]["containers"][0]["args"].append(
            "--kv-transfer-config="
            + json.dumps(
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_connector_extra_config": {"cpu_bytes_to_use": capacity * 1024**3},
                }
            )
        )
    rendered["files"][0]["content"] = dump(parsed)
    with pytest.raises(ValueError, match="different CPU cache capacities"):
        source.candidate_from_bundle(run.candidates[0], rendered)
    content = {"officialGuide": {"renderedManifest": dump(parsed)}}
    with pytest.raises(ValueError, match="different CPU cache capacities"):
        configuration_snapshot(
            {
                "deployment_configuration": {
                    "type": "baseline",
                    "format": "manifest",
                    "provider_ref": "source-composition",
                    "checksum": configuration_checksum(content),
                    "content": content,
                }
            }
        )


def test_midflight_legacy_selection_invalidates_source_render(workflow, monkeypatch):
    service, run, proposals = workflow
    original_compose = source.compose

    async def compose(request, body, **kwargs):
        result = await original_compose(request, body, **kwargs)
        run.configuration_plan = run.configuration_plan.model_copy(deep=True)
        return result

    monkeypatch.setattr(source, "compose", compose)
    with pytest.raises(ValueError, match="changed during rendering"):
        asyncio.run(
            source.render_source_plan(
                service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None
            )
        )


def test_approval_requires_authorized_context_and_unchanged_reviewed_bytes(workflow):
    service, run, proposals = workflow
    run = asyncio.run(
        source.render_source_plan(service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None)
    )
    with pytest.raises(ValueError, match="authorized"):
        asyncio.run(source.approve_source_plan(service, run, owner_user_id=None, request=None))
    run.configuration_plan.source_bundle["files"][0]["content"] += "\n# changed after review\n"
    with pytest.raises(ValueError, match="changed after review"):
        asyncio.run(source.approve_source_plan(service, run, owner_user_id=None, request=object()))


def test_manual_never_prefers_more_features_that_fail_slo():
    more = SimpleNamespace(
        id="more",
        provider_ref="pd-disaggregation",
        prefix_routing=True,
        native_cpu_cache_gib=1,
        deployable=True,
        slo_status="not_satisfied",
        required_gpus=4,
        tensor_parallel_size=2,
        replicas=1,
    )
    less = SimpleNamespace(
        id="less",
        provider_ref="optimized-baseline",
        prefix_routing=False,
        native_cpu_cache_gib=None,
        deployable=True,
        slo_status="satisfied",
        required_gpus=1,
        tensor_parallel_size=1,
        replicas=1,
    )
    # SLA misses are ranked last but kept, so the plan can report them instead of failing.
    assert [item.id for item in rank_manual_candidates([more, less], DeploymentRequirements(model="test"))] == [
        "less",
        "more",
    ]


def test_manual_objective_orders_topology_after_coverage():
    def topology(name, tp, replicas):
        return SimpleNamespace(
            id=name,
            provider_ref="optimized-baseline",
            prefix_routing=True,
            native_cpu_cache_gib=None,
            deployable=True,
            slo_status="unknown",
            required_gpus=tp * replicas,
            tensor_parallel_size=tp,
            replicas=replicas,
            max_concurrent_requests=4,
        )

    wide, many, small = topology("wide", 4, 1), topology("many", 1, 4), topology("small", 1, 1)

    def first(objective, facts=None, **workload):
        requirements = DeploymentRequirements(model="test", objective=objective, workload=workload)
        return rank_manual_candidates([small, many, wide], requirements, facts)[0].id

    assert first("balanced") == "small"
    assert first("latency") == "wide"
    assert first("throughput") == "many"
    facts = PlanningFacts(8, 32, 8, max_num_seqs=4, workload_profile=WorkloadProfile(concurrency=8))
    assert first("balanced", facts, concurrency=8) == "many"


def test_manual_capability_coverage_outranks_the_load_target():
    facts = PlanningFacts(8, 32, 8, max_num_seqs=4, workload_profile=WorkloadProfile(concurrency=8))
    sized = SimpleNamespace(
        id="sized",
        provider_ref="optimized-baseline",
        prefix_routing=False,
        native_cpu_cache_gib=None,
        deployable=True,
        slo_status="unknown",
        required_gpus=2,
        tensor_parallel_size=1,
        replicas=2,
        max_concurrent_requests=4,
    )
    covered = SimpleNamespace(
        **{
            **vars(sized),
            "id": "covered",
            "prefix_routing": True,
            "native_cpu_cache_gib": 1,
            "required_gpus": 1,
            "replicas": 1,
        }
    )
    requirements = DeploymentRequirements(model="test", workload={"concurrency": 8})
    assert rank_manual_candidates([sized, covered], requirements, facts)[0].id == "covered"


def test_managed_artifact_uses_the_selected_service_and_exact_manifest(workflow, monkeypatch):
    service, run, proposals = workflow
    run = asyncio.run(
        source.render_source_plan(service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None)
    )
    monkeypatch.setattr(
        source.registry, "require_cluster", lambda _: SimpleNamespace(llm_d_repo_path="/fixture", llm_d_ref="pinned")
    )
    import llm_d_lens.configuration.service as configuration_service

    monkeypatch.setattr(configuration_service, "require_active_session", source.require_active_session)
    with pytest.raises(ValueError, match="Service"):
        source.source_configuration(run, run.configuration_plan.source_bundle, "unknown:8000")
    result = source.source_configuration(run, run.configuration_plan.source_bundle, "inference:8000")
    assert result.provider_ref == "source-composition"
    assert result.content["officialGuide"]["deployment"]["endpoint"]["serviceName"] == "inference"
    assert "--enable-prefix-caching" in result.content["officialGuide"]["renderedManifest"]
    assert result.content["runtime"]["storageVolumeId"] == "volume"
    assert "modelPvcClaimName" not in result.content["runtime"]


def test_shared_prometheus_address_is_not_rebound_to_the_deployment_namespace(workflow, monkeypatch):
    import yaml

    import llm_d_lens.configuration.service as configuration_service
    import llm_d_lens.monitoring.service_links as service_links

    service, run, proposals = workflow
    rendered = bundle()
    docs = list(yaml.safe_load_all(rendered["files"][0]["content"]))
    docs.append(
        {
            "apiVersion": "keda.sh/v1alpha1",
            "kind": "ScaledObject",
            "metadata": {"name": "scaler", "namespace": "cache"},
            "spec": {
                "scaleTargetRef": {"name": "engine"},
                "triggers": [
                    {
                        "type": "prometheus",
                        "metadata": {
                            "serverAddress": "http://prom.cache.svc.cluster.local:9090",
                            "query": 'sum(inflight{namespace="cache"})',
                        },
                    }
                ],
            },
        }
    )
    rendered["files"][0]["content"] = dump(docs)

    async def compose(*_args, **_kwargs):
        return rendered

    monkeypatch.setattr(source, "compose", compose)
    monkeypatch.setattr(
        service_links,
        "monitoring_service_reference",
        lambda *_: {"namespace": "cache", "service": "prom", "port": 9090},
    )
    monkeypatch.setattr(
        source.registry, "require_cluster", lambda _: SimpleNamespace(llm_d_repo_path="/fixture", llm_d_ref="pinned")
    )
    monkeypatch.setattr(configuration_service, "require_active_session", source.require_active_session)
    reviewed = asyncio.run(
        source.render_source_plan(service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None)
    )
    manifest = source.source_configuration(reviewed, reviewed.configuration_plan.source_bundle, "inference:8000")
    text = manifest.content["officialGuide"]["renderedManifest"]
    assert "http://prom.cache.svc.cluster.local:9090" in text
    assert 'namespace="__PRISM_NAMESPACE__"' in text


def test_source_plan_checksum_matches_non_canonical_yaml_and_threads_namespace_and_guide_error(workflow, monkeypatch):
    from fastapi import HTTPException

    from llm_d_lens.agentic import router
    from llm_d_lens.agentic.models import AgenticApprovalRequest
    from llm_d_lens.deploy.guide_planning import GuideError

    service, run, proposals = workflow

    async def compose_with_comments(_request, _body, **_kwargs):
        rendered = bundle()
        # Add comments/blank lines that yaml.safe_dump_all would strip on re-dump.
        rendered["files"][0]["content"] = "# pinned header comment\n" + rendered["files"][0]["content"] + "\n"
        return rendered

    monkeypatch.setattr(source, "compose", compose_with_comments)
    monkeypatch.setattr(
        source.registry, "require_cluster", lambda _: SimpleNamespace(llm_d_repo_path="/fixture", llm_d_ref="pinned")
    )
    import llm_d_lens.configuration.service as configuration_service

    monkeypatch.setattr(configuration_service, "require_active_session", source.require_active_session)
    monkeypatch.setattr(source, "require_cluster_access", lambda *_args: None)
    monkeypatch.setattr(source, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "owner_for_create", lambda _p: "user-1")
    monkeypatch.setattr(router, "_optimization_run", lambda _rid, _req: run)
    monkeypatch.setattr(router, "service", service)

    async def noop_check_target(*_args, **_kwargs):
        return None

    monkeypatch.setattr(source, "check_target", noop_check_target)
    captured = {}

    async def fake_start_run(deploy_req, *, owner_user_id=None):
        captured["request"] = deploy_req
        captured["owner_user_id"] = owner_user_id
        return SimpleNamespace(id="deploy-source-1")

    monkeypatch.setattr("llm_d_lens.deploy.application.deployment_run_manager.start_run", fake_start_run)

    reviewed = asyncio.run(
        source.render_source_plan(service, run.id, source.SourcePlanRequest(revision=1, candidates=proposals[:1]), None)
    )
    checksum = reviewed.configuration_plan.configuration["checksum"]
    endpoint = reviewed.configuration_plan.endpoints[0]["value"]

    approved = asyncio.run(
        router.approve_agentic_deployment(
            run.id,
            request=object(),
            approval=AgenticApprovalRequest(
                configuration_checksum=checksum,
                endpoint=endpoint,
                namespace="  llmd-bootstrapped-ns  ",
            ),
        )
    )
    assert approved.deployment_run_id == "deploy-source-1"
    assert captured["owner_user_id"] == "user-1"
    assert captured["request"].provenance["target_namespace"] == "llmd-bootstrapped-ns"

    # Reset to awaiting_approval and verify GuideError translates cleanly to HTTPException
    reviewed.status = source.AgenticDeploymentStatus.AWAITING_APPROVAL

    async def failing_check_target(*_args, **_kwargs):
        raise GuideError("Target cluster check rejected the composition.", 409)

    monkeypatch.setattr(source, "check_target", failing_check_target)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            router.approve_agentic_deployment(
                run.id,
                request=object(),
                approval=AgenticApprovalRequest(configuration_checksum=checksum, endpoint=endpoint),
            )
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == "Target cluster check rejected the composition."


def test_validate_requirements_enforces_autoscaling_scaled_object(workflow):
    _, run, _ = workflow
    without_scaler = bundle()
    run_requiring_autoscaling = run.model_copy(
        update={
            "request": run.request.model_copy(
                update={
                    "requirements": run.request.requirements.model_copy(update={"required_features": ["autoscaling"]})
                }
            )
        }
    )
    with pytest.raises(ValueError, match="Required optimization autoscaling"):
        source.validate_requirements(run_requiring_autoscaling, without_scaler)

    docs = source.bundle_documents(without_scaler)
    docs.append({"apiVersion": "keda.sh/v1alpha1", "kind": "ScaledObject", "metadata": {"name": "scaler"}})
    with_scaler = {**without_scaler, "files": [{"name": "deployment.yaml", "content": dump(docs)}]}
    source.validate_requirements(run_requiring_autoscaling, with_scaler)

    run_forbidding_autoscaling = run.model_copy(
        update={
            "request": run.request.model_copy(
                update={
                    "requirements": run.request.requirements.model_copy(update={"forbidden_features": ["autoscaling"]})
                }
            )
        }
    )
    with pytest.raises(ValueError, match="Forbidden optimization autoscaling"):
        source.validate_requirements(run_forbidding_autoscaling, with_scaler)


def test_candidate_from_bundle_rejects_changed_provider_ref_on_joint_candidate():
    joint_candidate = PlannedCandidate(
        id="joint-1",
        provider_ref="optimized-baseline",
        replicas=1,
        tensor_parallel_size=2,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        required_gpus=2,
        deployable=True,
        evidence_ids=[source.JOINT_SEARCH_ID],
    )
    altered_bundle = bundle()
    docs = source.bundle_documents(altered_bundle)
    docs[1]["spec"]["replicas"] = 1
    docs[1]["spec"]["template"]["spec"]["containers"][0]["args"] = ["--tensor-parallel-size", "2"]
    altered_bundle["files"] = [
        {"name": "deployment.yaml", "content": dump(docs)},
        {
            "name": "provenance.json",
            "content": json.dumps({"components": [{"path": "guides/tiered-prefix-cache/fixture"}]}),
        },
    ]
    with pytest.raises(ValueError, match="topology selected by joint recommendation"):
        source.candidate_from_bundle(joint_candidate, altered_bundle)
