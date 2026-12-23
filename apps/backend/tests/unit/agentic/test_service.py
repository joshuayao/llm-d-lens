"""Tests for Agentic Deploy's delegation to existing Prism services."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from llm_d_lens.agentic.configuration import planning_resource_request
from llm_d_lens.agentic.facts import PlanningEvidence, ResolvedPlanningFacts, manual_joint_search
from llm_d_lens.agentic.generator import AICandidateGenerator, CandidateProposal
from llm_d_lens.agentic.historical_candidate_seeds import HistoricalCandidateSeed
from llm_d_lens.agentic.models import (
    AgenticDeploymentCreateRequest,
    AgenticDeploymentStatus,
)
from llm_d_lens.agentic.planner import (
    AICCandidatePrediction,
    DeterministicPlanner,
    OpenAICompatiblePlanner,
    OpenAIPlannerSettings,
    PlannedCandidate,
    PlanningFacts,
    WorkloadProfile,
)
from llm_d_lens.agentic.planning_snapshot import PlanningSnapshotStore
from llm_d_lens.agentic.service import (
    AgenticDeploymentService,
    _joint_search_features,
    _limit_displayed_plan_candidates,
)

_ORIGINAL_VALIDATE_MODEL_CACHE = AgenticDeploymentService._validate_model_cache


async def _validate_model_cache(*_args, **_kwargs) -> None:
    pass


def test_displayed_plan_candidates_keep_selected_and_limit_total_to_three():
    candidates = [
        PlannedCandidate(
            id=f"candidate-{index}",
            replicas=1,
            tensor_parallel_size=index,
            max_model_len=4096,
            gpu_memory_utilization=0.9,
            required_gpus=index,
            deployable=True,
            score=1 - index / 10,
            score_source="deterministic",
        )
        for index in range(1, 7)
    ]
    invalid = PlannedCandidate(
        id="constraint-violating",
        replicas=1,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        required_gpus=1,
        deployable=False,
        rejection_reasons=["Violates a hard constraint."],
        score=0.5,
        score_source="deterministic",
    )

    displayed, excluded = _limit_displayed_plan_candidates(
        [*candidates[:3], invalid],
        "candidate-4",
        [*candidates, invalid],
    )

    assert [candidate.id for candidate in displayed] == ["candidate-4", "candidate-1", "candidate-2"]
    assert [item.candidate.id for item in excluded] == ["candidate-3"]
    assert "candidate-5" not in {item.candidate.id for item in excluded}
    assert "constraint-violating" not in {item.candidate.id for item in excluded}
    assert {item.reason for item in excluded} == {"Excluded from display because only the top 3 plans are shown."}
    complete_displayed, complete_excluded = _limit_displayed_plan_candidates(candidates, "candidate-4")
    assert [candidate.id for candidate in complete_displayed] == ["candidate-4", "candidate-1", "candidate-2"]
    assert [item.candidate.id for item in complete_excluded] == ["candidate-3", "candidate-5", "candidate-6"]


@pytest.fixture(autouse=True)
def validated_model_cache(monkeypatch, tmp_path):
    async def hardware(_cluster, _model, facts, _principal, *, hardware_snapshot=None):
        return facts, {"status": "unavailable"}

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_retrieval_hardware", hardware)
    monkeypatch.setattr(AgenticDeploymentService, "_validate_model_cache", staticmethod(_validate_model_cache))
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.PlanningSnapshotStore",
        lambda: PlanningSnapshotStore(tmp_path),
    )


def test_joint_load_targets_fail_before_cluster_or_cache_access(monkeypatch):
    from llm_d_lens.agentic.planner import WorkloadProfile

    request = SimpleNamespace(
        planning_facts=PlanningFacts(
            8,
            32,
            8,
            workload_profile=WorkloadProfile(concurrency=10, request_rate=2),
        )
    )
    with pytest.raises(ValueError, match="choose one and clear the other"):
        asyncio.run(AgenticDeploymentService().create(request))


def test_context_budget_failures_are_distinct_from_provider_and_response_failures():
    from llm_d_lens.agentic.generator import CandidateGenerationError
    from llm_d_lens.agentic.planner import OpenAIPlannerError

    assert (
        AgenticDeploymentService._generator_failure_reason(CandidateGenerationError("Context window budget exceeded"))
        == "context_budget_exceeded"
    )
    assert (
        AgenticDeploymentService._planner_failure_reason(OpenAIPlannerError("Context window budget exceeded"))
        == "context_budget_exceeded"
    )


def _request(**overrides) -> AgenticDeploymentCreateRequest:
    overrides.setdefault("storage_volume_id", "storage-model-cache")
    # Agentic requires an AI provider; provider-free fixtures exercise the rule-based Manual planner.
    overrides.setdefault("planning_mode", "agentic" if overrides.get("ai_provider_id") else "manual")
    return AgenticDeploymentCreateRequest(
        model="Qwen/Qwen3-8B",
        deployment_name="agentic-qwen3",
        cluster_session_id="a" * 36,
        replicas=1,
        tensor_parallel_size=1,
        planning_facts={"model_weight_gib": 8, "vram_per_gpu_gib": 32, "free_gpu_count": 4},
        **overrides,
    )


@pytest.mark.parametrize("context_length", [40960, 262144, 1048576])
def test_model_card_context_reaches_effective_planning_facts(context_length):
    request = _request(max_model_len=context_length)
    facts = AgenticDeploymentService._planning_only_facts(
        request.planning_facts,
        max_model_len=request.max_model_len,
        gpu_memory_utilization=request.gpu_memory_utilization,
    )

    assert request.planning_facts.context_length == 4096
    assert facts.context_length == context_length


@pytest.mark.parametrize("context_length", [255, 1048577])
def test_deployment_context_rejects_values_outside_supported_range(context_length):
    with pytest.raises(ValidationError, match="max_model_len"):
        _request(max_model_len=context_length)


def _resolved_facts(*, free_gpu_count=4, aic_predictions=()) -> ResolvedPlanningFacts:
    facts = PlanningFacts(
        model_weight_gib=8,
        vram_per_gpu_gib=32,
        free_gpu_count=free_gpu_count,
        aic_predictions=aic_predictions,
    )
    return ResolvedPlanningFacts(
        facts=facts,
        cluster_snapshot={
            "hardware": {
                "availableGpuCount": free_gpu_count,
                "accelerators": [{"id": "nvidia", "gpuCount": free_gpu_count}],
            }
        },
        evidence=[PlanningEvidence(id="cluster-overview:cluster-a", source="cluster-overview", status="available")],
    )


async def _resolve_facts(*_args, **_kwargs) -> ResolvedPlanningFacts:
    return _resolved_facts()


def test_create_generates_an_approval_plan_without_deploying(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_environment",
        lambda: None,
    )

    run = asyncio.run(service.create(_request()))

    assert run.status == AgenticDeploymentStatus.AWAITING_APPROVAL
    assert run.deployment_run_id is None
    assert run.configuration_artifact_id is None
    assert run.selected_candidate.replicas == 1
    assert run.selected_candidate.tensor_parallel_size == 1
    assert run.planning_evidence[0].source == "cluster-overview"
    assert run.decision_metadata is not None
    assert run.decision_metadata.planner == "deterministic"
    assert run.decision_metadata.score_method == "No recommendation score was assigned."
    assert [item["phase"] for item in run.planning_trace] == [
        "input",
        "public_rag",
        "configuration_cases",
        "generation",
        "candidate_validation",
        "recommendation_ranking",
        "scoring",
        "selection",
    ]
    assert run.planning_trace[-1]["candidate_id"] == run.selected_candidate.id
    ranking = next(item for item in run.planning_trace if item["phase"] == "recommendation_ranking")
    assert run.selected_candidate.id in {item["candidate_id"] for item in ranking["ranking"]}


def test_agentic_planning_requires_an_ai_provider(monkeypatch):
    service = _shared_service(monkeypatch)
    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_environment", lambda: None)
    with pytest.raises(ValueError, match="requires a configured AI provider"):
        asyncio.run(service.create(_request(planning_mode="agentic")))


@pytest.mark.parametrize(
    ("requirements", "available", "intended", "reason"),
    [
        ({}, None, True, "On by default with at least two accelerators"),
        ({"objective": "throughput"}, 1, False, "at least two accelerators"),
        (
            {"workload": {"inputTokens": 8192, "outputTokens": 256}},
            4,
            True,
            "AIC compares disaggregated with aggregated serving",
        ),
        (
            {"workload": {"aicPrefillDecode": False, "aicPrefillDecodeReason": "AIC predicts less."}},
            4,
            False,
            "AIC predicts",
        ),
        ({"workload": {"prefillHeavy": True}, "forbidden_features": ["pd_disaggregation"]}, 4, False, "Turned off"),
    ],
)
def test_optimization_preview_reports_checked_state_and_pd_auto(requirements, available, intended, reason):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_d_lens.agentic import router

    app = FastAPI()
    app.include_router(router.router)
    with TestClient(app) as client:
        response = client.post(
            "/api/agentic-deployments/optimizations/preview",
            json={
                "requirements": {"model": "Qwen/Qwen3-8B", **requirements},
                "available_accelerators": available,
            },
        )
    assert response.status_code == 200
    choices = {item["capability_id"]: item for item in response.json()}
    assert list(choices) == [
        "prefix_routing",
        "prefix_cache",
        "chunked_prefill",
        "external_kv_cache",
        "pd_disaggregation",
    ]
    pd = choices["pd_disaggregation"]
    assert pd["auto"] and pd["intended"] is intended and reason in pd["reason"]
    assert pd["checked"] is ("pd_disaggregation" not in requirements.get("forbidden_features", []))
    assert all(item["checked"] and item["intended"] for key, item in choices.items() if key != "pd_disaggregation")


def test_unchecked_engine_cache_degrades_dependent_choices():
    from llm_d_lens.configuration.decision_engine import optimization_choices
    from llm_d_lens.configuration.plan_models import DeploymentRequirements

    choices = {
        item.capability_id: item
        for item in optimization_choices(DeploymentRequirements(model="m", forbidden_features=["prefix_cache"]))
    }
    assert not choices["prefix_cache"].checked
    assert choices["prefix_routing"].checked and not choices["prefix_routing"].intended
    assert "engine prefix cache" in choices["external_kv_cache"].reason


def test_autoscaling_explains_why_pd_is_off():
    from llm_d_lens.configuration.decision_engine import AUTOSCALING_PD_REASON, optimization_choices
    from llm_d_lens.configuration.plan_models import DeploymentRequirements

    requirements = DeploymentRequirements(
        model="m", required_features=["autoscaling"], forbidden_features=["pd_disaggregation"]
    )
    pd = next(item for item in optimization_choices(requirements) if item.capability_id == "pd_disaggregation")
    assert not pd.intended and pd.reason == AUTOSCALING_PD_REASON


def _shared_request(mode="manual", *, joint_search=False, **requirements):
    if mode == "manual" and not joint_search:
        required = set(requirements.get("required_features") or [])
        forbidden = set(requirements.get("forbidden_features") or [])
        if not {"external_kv_cache", "prefix_routing"}.intersection(forbidden) and not {
            "external_kv_cache",
            "prefix_routing",
        }.issubset(required):
            fallback_feature = "prefix_routing" if "external_kv_cache" in required else "external_kv_cache"
            requirements["forbidden_features"] = [*requirements.get("forbidden_features", []), fallback_feature]
    return _request(
        planning_mode=mode,
        requirements={
            "model": "Qwen/Qwen3-8B",
            "cluster_id": "cluster-a",
            "hard_constraints": {"maxAccelerators": 2},
            **requirements,
        },
    )


@pytest.mark.parametrize(
    ("mode", "forbidden_features", "expected"),
    [
        ("manual", [], True),
        ("manual", ["pd_disaggregation"], True),
        ("manual", ["external_kv_cache"], True),
        ("manual", ["cache"], True),
        ("manual", ["prefix_routing"], True),
        ("manual", ["affinity"], True),
        ("manual", ["index"], True),
        ("manual", ["external_kv_cache", "prefix_routing"], False),
        ("manual", ["cache", "affinity"], False),
        ("manual", ["cache", "index"], False),
        ("manual", ["prefix_cache"], False),
        ("manual", ["prefix"], False),
        ("agentic", [], True),
        ("agentic", ["external_kv_cache", "prefix_routing"], False),
    ],
)
def test_manual_joint_search_defaults_on_when_any_search_dimension_is_allowed(mode, forbidden_features, expected):
    request = _shared_request(mode=mode, joint_search=True, forbidden_features=forbidden_features)
    assert any(_joint_search_features(request)) is expected


def _shared_service(monkeypatch, *, joint_search=False):
    if not joint_search:
        monkeypatch.setattr("llm_d_lens.agentic.service._joint_search_features", lambda _request: (False, False))

        async def unavailable(*_args):
            raise ValueError("No matching search evidence in this fixture.")

        monkeypatch.setattr(AgenticDeploymentService, "_generate_non_joint", staticmethod(unavailable))
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    return AgenticDeploymentService()


def _stub_structured_candidates(monkeypatch, service, *, legacy_source_review=False):
    """Supply ranked topology fixtures to tests of the workflow after generation."""
    from llm_d_lens.configuration.decision_engine import manual_combinations, rank_manual_candidates

    async def generate(request, provider, cluster_id, facts, *_args):
        resolved = await service_module.resolve_planning_facts(cluster_id, request.model, facts)
        candidates = manual_combinations(
            DeterministicPlanner().candidates(resolved.facts), resolved.facts, request.requirements
        )
        eligible = service._eligible_structured(candidates, request.requirements)
        ranked = rank_manual_candidates(eligible, request.requirements, resolved.facts)
        unique = {}
        for item in ranked:
            unique.setdefault((item.provider_ref, item.prefix_routing, bool(item.native_cpu_cache_gib)), item)
        generation = {
            "name": "deterministic",
            "model": None,
            "fallback_reason": None,
            "fallback_detail": None,
            "tool_trace": [],
            "candidate_proposals": [],
            "rejected": [item for item in candidates if item not in eligible],
        }
        return list(unique.values()), generation, resolved, "non_joint_search"

    from llm_d_lens.agentic import service as service_module

    monkeypatch.setattr(service, "_generate_structured", generate)


@pytest.mark.parametrize("broken", ["off", "keda.sh/v1alpha1", "external.metrics.k8s.io/v1beta1", None])
def test_autoscaling_preflight_only_checks_selected_cluster_when_enabled(monkeypatch, broken):
    import json

    service = _shared_service(monkeypatch)
    calls = []

    async def discovery(command, *, cluster_id, timeout):
        assert cluster_id == "cluster-a" and command[:2] == ["get", "--raw"]
        api = command[2].removeprefix("/apis/")
        calls.append(api)
        return SimpleNamespace(
            ok=True,
            stdout="[]"
            if broken == api
            else json.dumps(
                {
                    "groupVersion": api,
                    "resources": [{"name": "scaledobjects"}],
                }
            ),
        )

    monkeypatch.setattr("llm_d_lens.agentic.service.run_kubectl", discovery)
    request = _shared_request(required_features=[] if broken == "off" else ["autoscaling"])
    if broken not in {None, "off"}:
        with pytest.raises(ValueError, match="Automatic scaling requires access"):
            asyncio.run(service.create(request))
        assert calls[-1] == broken
    else:
        run = asyncio.run(service.create(request))
        assert calls == ([] if broken == "off" else ["keda.sh/v1alpha1", "external.metrics.k8s.io/v1beta1"])
        if broken is None:
            assert "pd_disaggregation" in run.request.requirements.forbidden_features
            candidates = run.candidates + [item.candidate for item in run.excluded_candidates]
            assert {item.provider_ref for item in candidates} <= {"optimized-baseline", "tiered-prefix-cache"}
            from dataclasses import replace as dc_replace

            from llm_d_lens.agentic.planner import StreamingAdmissionBudgets

            conflicting = request.model_copy(
                update={
                    "planning_facts": dc_replace(
                        request.planning_facts, streaming_admission=StreamingAdmissionBudgets(ttft_ms=500, tpot_ms=50)
                    )
                }
            )
            with pytest.raises(ValueError, match="cannot be combined with SLO-aware streaming admission"):
                asyncio.run(service.create(conflicting))
        else:
            p95_only = asyncio.run(service.create(_shared_request(performance_targets={"ttftMs": 200, "tpotMs": 40})))
            assert p95_only.request.planning_facts.streaming_admission is None


def test_autoscaling_rejects_pd_disaggregation_in_create(monkeypatch):
    service = _shared_service(monkeypatch)
    calls = []

    async def discovery(command, *, cluster_id, timeout):
        calls.append(command)
        return SimpleNamespace(ok=True, stdout="{}")

    monkeypatch.setattr("llm_d_lens.agentic.service.run_kubectl", discovery)
    for extra in (
        {"required_features": ["autoscaling", "pd_disaggregation"]},
        {
            "required_features": ["autoscaling"],
            "hard_constraints": {"maxAccelerators": 2, "providerRef": "pd-disaggregation"},
        },
    ):
        with pytest.raises(ValueError, match="Prefill / Decode separation"):
            asyncio.run(service.create(_shared_request(**extra)))
    assert calls == []


class _FirstCandidateProvider:
    """AI ranking stub that keeps the first validated candidate."""

    async def recommend(self, _facts, candidates, **_kwargs):
        from llm_d_lens.agentic.planner import PlannerDecision

        return PlannerDecision(
            action="select_candidate",
            candidate_id=candidates[0].id,
            confidence=0.5,
            rationale="First candidate.",
        ), candidates


@pytest.mark.parametrize("preference", [None, "Prefer a single accelerator."])
def test_structured_agentic_search_is_bound_and_only_reranked_for_explicit_preference(monkeypatch, preference):
    from llm_d_lens.agentic.planner import PlannerDecision

    service = _shared_service(monkeypatch, joint_search=True)
    calls = []

    async def evidence(*_args):
        calls.append("search")
        return [
            PlanningEvidence(
                id="aic:search",
                source="aic",
                status="available",
                details={
                    "configs": [
                        {
                            "mode": "agg",
                            "tp": 1,
                            "replicas": 2,
                            "num_total_gpus": 2,
                            "throughput_tokens_per_sec": 900,
                            "ttft_ms": 40,
                        },
                        {
                            "mode": "agg",
                            "tp": 1,
                            "replicas": 1,
                            "num_total_gpus": 1,
                            "throughput_tokens_per_sec": 500,
                            "ttft_ms": 40,
                        },
                    ]
                },
            )
        ]

    async def generate(_self, _cluster, _model, _facts, prompt, *, structured_search, **_kwargs):
        assert prompt == preference
        assert structured_search["mode"] == "non_joint"
        assert calls == []
        result = await structured_search["run"]()
        assert result["status"] == "available"
        assert [item["replicas"] for item in result["candidates"]] == [2, 1]
        # A proposal covering only the alternative must not silently override search.
        return SimpleNamespace(
            proposals=SimpleNamespace(
                tool_trace=[],
                candidates=[
                    CandidateProposal(
                        provider_ref="optimized-baseline", replicas=1, tensor_parallel_size=1, rationale="Alternative."
                    )
                ],
            )
        )

    async def recommend(_facts, candidates, *, operator_prompt, **_kwargs):
        assert operator_prompt == preference
        assert [item.replicas for item in candidates] == [2, 1]
        calls.append("rerank")
        return PlannerDecision(
            action="select_candidate",
            candidate_id=candidates[1].id,
            confidence=0.8,
            rationale="The operator prefers one accelerator.",
        ), list(reversed(candidates))

    provider = SimpleNamespace(settings=SimpleNamespace(model="fixture"), recommend=recommend)
    monkeypatch.setattr(OpenAICompatiblePlanner, "from_provider_id", lambda _id: provider)
    monkeypatch.setattr(AICandidateGenerator, "generate", generate)
    monkeypatch.setattr("llm_d_lens.agentic.facts._supplementary_evidence", evidence)
    request = _shared_request(
        "agentic",
        workload={"prefixReuse": False, "prefillHeavy": False},
        forbidden_features=["external_kv_cache", "prefix_routing"],
        performance_targets={"e2eMs": 500},
    ).model_copy(update={"ai_provider_id": "fixture", "planner_prompt": preference})
    run = asyncio.run(service.create(request))
    assert run.recommendation_source == "non_joint_search"
    assert run.selected_candidate.replicas == (1 if preference else 2)
    assert run.decision.slo_status == "unknown"
    assert calls == (["search", "rerank"] if preference else ["search"])


def test_manual_uses_live_candidates_without_calling_ai_and_preserves_unknowns(monkeypatch):
    service = _shared_service(monkeypatch)

    def unexpected_ai(*_args):
        pytest.fail("Manual must not initialize an external AI planner")

    monkeypatch.setattr(OpenAICompatiblePlanner, "from_provider_id", unexpected_ai)
    run = asyncio.run(
        service.create(_shared_request(forbidden_features=["pd_disaggregation", "external_kv_cache", "prefix_routing"]))
    )
    # Explicitly disabling both joint-search dimensions keeps the regular Manual path.
    assert run.selected_candidate.provider_ref == "optimized-baseline"
    assert run.selected_candidate.prefix_routing is False
    assert all(item.required_gpus <= 2 for item in run.candidates)
    assert run.configuration_plan.mode == "manual"
    assert run.configuration_plan.validation["status"] == "planning_checked"
    assert "rendered manifests" in run.configuration_plan.validation["pending"]
    assert run.configuration_plan.configuration["provider_ref"] == run.selected_candidate.provider_ref
    assert "prefix_routing" not in run.configuration_plan.selected_capabilities
    decisions = {item.capability_id: item for item in run.configuration_plan.decisions}
    assert decisions["pd_disaggregation"].status == "user_disabled"
    assert decisions["external_kv_cache"].status == "user_disabled"
    assert decisions["prefix_routing"].status == "user_disabled"
    choices = {item.capability_id: item for item in run.configuration_plan.optimization_choices}
    assert not choices["pd_disaggregation"].checked
    assert not choices["external_kv_cache"].checked
    assert not choices["prefix_routing"].checked
    assert {key for key, item in choices.items() if item.checked} == {
        key for key in choices if decisions[key].status in {"enabled", "dependency"}
    }
    assert choices["pd_disaggregation"].auto and not choices["pd_disaggregation"].intended
    assert not choices["prefix_routing"].intended
    assert run.recommendation_source == "default_draft"
    assert run.candidates[0].score is None
    restored = AgenticDeploymentService(snapshot_store=service._snapshot_store).get(run.id)
    assert restored.configuration_plan == run.configuration_plan
    assert restored.status == AgenticDeploymentStatus.AWAITING_APPROVAL


@pytest.mark.parametrize(
    ("objective", "target", "load", "sla", "workload", "required_features"),
    [
        (
            "balanced",
            "throughput_per_gpu",
            {"concurrency": 4},
            {},
            {"inputTokens": 256, "outputTokens": 16, "sharedPrefixPercent": 50, "prefixReuse": False, "concurrency": 4},
            [],
        ),
        (
            "latency",
            "e2e_latency",
            {"concurrency": 4},
            {"ttftMs": 200},
            {"inputTokens": 256, "outputTokens": 16, "sharedPrefixPercent": 50, "concurrency": 4},
            [],
        ),
        (
            "throughput",
            "throughput",
            {"requestRate": 2},
            {},
            {"inputTokens": 256, "outputTokens": 16, "sharedPrefixPercent": 50, "requestRate": 2},
            [],
        ),
        (
            "throughput",
            "throughput",
            {"requestRate": 2},
            {"ttftMs": 200},
            {"inputTokens": 256, "outputTokens": 16, "sharedPrefixPercent": 50, "requestRate": 2},
            [],
        ),
        (
            "balanced",
            "throughput_per_gpu",
            {},
            {},
            {"prefixReuse": False},
            ["external_kv_cache", "prefix_routing"],
        ),
        (
            "balanced",
            "throughput_per_gpu",
            {},
            {},
            {},
            [],
        ),
    ],
)
def test_manual_joint_search_ranks_simulated_topologies(
    monkeypatch, objective, target, load, sla, workload, required_features
):
    from dataclasses import replace

    from llm_d_lens.estimate_tools.aic.service import AICDynamoUnsupportedTopologyError

    service = _shared_service(monkeypatch, joint_search=True)
    calls = []
    progress = []

    async def on_progress(event):
        progress.append(event)

    async def resolve(_cluster, _model, requested, **kwargs):
        assert not kwargs["include_supplementary_evidence"]
        return ResolvedPlanningFacts(
            facts=replace(requested, free_gpu_count=4, vram_per_gpu_gib=48, cpu_buffer_gib=64, context_length=8192),
            cluster_snapshot={"hardware": {"accelerators": [{"id": "nvidia", "gpuCount": 4}]}},
        )

    async def recommend(config):
        calls.append(config)
        assert config["router"]["policy"] == {"choices": ["round_robin", "kv_router"]}
        expected_load = (
            {"type": "concurrency", "concurrency": load["concurrency"]}
            if "concurrency" in load
            else {"type": "constant_rate", "sessions_per_second": load["requestRate"] * 1.05 / 2}
            if "requestRate" in load
            else {"type": "concurrency", "concurrency": 1}
        )
        assert config["traffic"]["load"] == expected_load
        source = config["traffic"]["source"]
        assert source["new_input_tokens_per_turn"] == workload.get("inputTokens", 4000)
        assert source["output_tokens_per_turn"] == workload.get("outputTokens", 1000)
        expected_ratio = workload.get("sharedPrefixPercent", 0 if workload.get("prefixReuse") is False else 50) / 100
        assert source["session"]["shared_prefix_ratio"] == expected_ratio
        assert config["optimization"] == {"target": target, "constraints": {"max_candidate_gpus": 2}}
        if sla:
            assert config["evaluation"] == {"sla": {"ttft_ms": 200}}
        else:
            assert "evaluation" not in config
        workers = config["engine"]["workers"]
        for worker in workers.values():
            if "host_offload" in worker["kv_cache"]:
                assert worker["kv_cache"]["host_offload"]["num_host_blocks"] > 0
        if config["engine"]["mode"] == "disaggregated":
            raise AICDynamoUnsupportedTopologyError("Fixture has no P/D model data.")
        worker = workers["aggregated"]
        tensor_choices = worker["parallelism"]["tensor"]["choices"]
        return {
            "candidates": [
                {
                    "status": "feasible",
                    "used_gpus": tp,
                    "score": float(tp)
                    + (0.25 if policy == "kv_router" else 0)
                    + (0.1 if "host_offload" in worker["kv_cache"] else 0),
                    "metrics": {
                        "p95_ttft_ms": 50 if tp == 2 else 300,
                        "request_throughput_rps": 2.0 if tp == 2 else 1.99,
                        "goodput_request_throughput_rps": 2.0 if tp == 2 else 1.99,
                    },
                    "prediction_config": {
                        "router": {"policy": policy},
                        "engine": {
                            "workers": {
                                "aggregated": {
                                    **worker,
                                    "parallelism": {"tensor": tp, "replicas": 1},
                                }
                            }
                        },
                    },
                }
                for tp in tensor_choices
                for policy in config["router"]["policy"]["choices"]
            ]
        }

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    monkeypatch.setattr("aisim.capacity.estimate_kv_bytes_per_token", lambda *_args, **_kwargs: 65536)
    monkeypatch.setattr("llm_d_lens.agentic.facts.dynamo_recommend", recommend)
    run = asyncio.run(
        service.create(
            _shared_request(
                joint_search=True,
                objective=objective,
                workload=workload,
                required_features=required_features,
                performance_targets=sla,
            ),
            on_progress=on_progress,
        )
    )
    assert len(calls) == 5
    expected = [(2, True, True)]
    if required_features:
        expected += [(1, True, True)]
    else:
        expected += [(2, False, True), (2, True, False)]
    assert [
        (item.tensor_parallel_size, item.native_cpu_cache_gib is not None, item.prefix_routing)
        for item in run.candidates
    ] == expected
    candidate = run.candidates[0]
    assert candidate.tensor_parallel_size == 2
    assert candidate.prefix_routing is True and candidate.native_cpu_cache_gib == 8
    assert candidate.slo_status == "unknown"
    assert run.selected_candidate.id == candidate.id
    retained_ids = [item.id for item in run.candidates]
    phases = {item["phase"]: item for item in run.planning_trace}
    assert "deterministic_ranking" not in phases
    assert phases["joint_ranking"]["source"] == phases["scoring"]["source"] == "aisimulate"
    assert [row["candidate_id"] for row in phases["joint_ranking"]["ranking"]][: len(retained_ids)] == retained_ids
    assert phases["selection"]["candidate_id"] == retained_ids[0]
    assert phases["selection"]["fallback_candidate_ids"] == retained_ids[1:]
    assert "aic:dynamo-joint-search" in run.decision_evidence_ids
    evidence = next(item for item in run.planning_evidence if item.id == "aic:dynamo-joint-search")
    assert evidence.details["optimization_target"] == target
    assert {(row["cache_gib"] is not None, row["prefix_routing"]) for row in evidence.details["candidates"]} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }
    assert target in run.decision_metadata.selection_method
    assert any(item.get("unsupported") == "Fixture has no P/D model data." for item in evidence.details["runs"])
    joint_search_progress = [
        event for event in progress if event.get("progress_key") == "manual_joint_search_generation"
    ]
    assert [event["status"] for event in joint_search_progress] == ["running", "complete"]
    assert "G2 CPU KV offload (host memory)" in joint_search_progress[-1]["message"]
    assert "simulated topology candidate(s) passed initial cluster validation" in joint_search_progress[-1]["message"]


@pytest.mark.parametrize(
    ("forbidden_feature", "expected_combinations"),
    [
        ("external_kv_cache", {(False, False), (False, True)}),
        ("prefix_routing", {(False, False), (True, False)}),
    ],
)
def test_manual_joint_search_keeps_remaining_feature_dimension(monkeypatch, forbidden_feature, expected_combinations):
    service = _shared_service(monkeypatch, joint_search=True)
    calls = []

    async def resolve(_cluster, _model, requested, **_kwargs):
        return ResolvedPlanningFacts(
            facts=replace(requested, free_gpu_count=1, vram_per_gpu_gib=48, cpu_buffer_gib=64, context_length=8192),
            cluster_snapshot={"hardware": {"accelerators": [{"id": "nvidia", "gpuCount": 1}]}},
        )

    async def recommend(config):
        calls.append(config)
        worker = config["engine"]["workers"]["aggregated"]
        router_policy = config["router"]["policy"]
        policies = router_policy.get("choices", [router_policy]) if isinstance(router_policy, dict) else [router_policy]
        return {
            "candidates": [
                {
                    "status": "feasible",
                    "used_gpus": 1,
                    "score": 1.0,
                    "metrics": {},
                    "prediction_config": {
                        "router": {"policy": policy},
                        "engine": {
                            "workers": {
                                "aggregated": {
                                    **worker,
                                    "parallelism": {"tensor": 1, "replicas": 1},
                                }
                            }
                        },
                    },
                }
                for policy in policies
            ]
        }

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    monkeypatch.setattr("aisim.capacity.estimate_kv_bytes_per_token", lambda *_args, **_kwargs: 65536)
    monkeypatch.setattr("llm_d_lens.agentic.facts.dynamo_recommend", recommend)
    run = asyncio.run(service.create(_shared_request(joint_search=True, forbidden_features=[forbidden_feature])))

    evidence = next(item for item in run.planning_evidence if item.id == "aic:dynamo-joint-search")
    assert {
        (row["cache_gib"] is not None, row["prefix_routing"]) for row in evidence.details["candidates"]
    } == expected_combinations
    assert all(
        candidate.id.endswith(("-offload-0-router-0", "-offload-0-router-1", "-offload-1-router-0"))
        for candidate in run.candidates
    )
    if forbidden_feature == "external_kv_cache":
        assert all("host_offload" not in config["engine"]["workers"]["aggregated"]["kv_cache"] for config in calls)
        assert len(calls) == 1
    else:
        assert all(config["router"]["policy"] == "round_robin" for config in calls)
        assert len(calls) == 2


def test_manual_joint_search_keeps_every_pd_preset_within_gpu_budget(monkeypatch):
    from llm_d_lens.estimate_tools.aic.service import AICDynamoUnsupportedTopologyError

    service = _shared_service(monkeypatch, joint_search=True)
    calls = []

    async def resolve(_cluster, _model, requested, **_kwargs):
        return ResolvedPlanningFacts(
            facts=replace(requested, free_gpu_count=8, vram_per_gpu_gib=48, cpu_buffer_gib=64),
            cluster_snapshot={"hardware": {"accelerators": [{"id": "nvidia", "gpuCount": 8}]}},
        )

    async def recommend(config):
        calls.append(config)
        raise AICDynamoUnsupportedTopologyError("Fixture has no simulator data.")

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    monkeypatch.setattr("aisim.capacity.estimate_kv_bytes_per_token", lambda *_args, **_kwargs: 65536)
    monkeypatch.setattr("llm_d_lens.agentic.facts.dynamo_recommend", recommend)
    run = asyncio.run(
        service.create(
            _shared_request(
                joint_search=True,
                hard_constraints={"maxAccelerators": 8},
                workload={"inputTokens": 1024, "outputTokens": 256, "sharedPrefixPercent": 50, "concurrency": 32},
            )
        )
    )
    assert run.recommendation_source == "default_draft"

    pd_configs = [config for config in calls if config["engine"]["mode"] == "disaggregated"]
    assert pd_configs
    for config in pd_configs:
        workers = config["engine"]["workers"]
        prefill = workers["prefill"]["parallelism"]
        decode = workers["decode"]["parallelism"]
        assert prefill["preset"] is False and decode["preset"] is False
        expected_max_replicas = 8 // prefill["tensor"]["choices"][0]
        assert max(prefill["replicas"]["choices"]) == max(decode["replicas"]["choices"]) == expected_max_replicas
        assert prefill["tensor"] == decode["tensor"]
        assert "moe_tensor" not in prefill and "moe_expert" not in prefill
        assert config["optimization"]["constraints"]["max_candidate_gpus"] == 8


def test_manual_joint_search_rounds_score_to_one_decimal_and_prefers_more_optimizations(monkeypatch):
    from dataclasses import replace

    from llm_d_lens.estimate_tools.aic.service import AICDynamoUnsupportedTopologyError

    service = _shared_service(monkeypatch, joint_search=True)

    async def resolve(_cluster, _model, requested, **kwargs):
        return ResolvedPlanningFacts(
            facts=replace(requested, free_gpu_count=4, vram_per_gpu_gib=48, cpu_buffer_gib=64, context_length=8192),
            cluster_snapshot={"hardware": {"accelerators": [{"id": "nvidia", "gpuCount": 4}]}},
        )

    async def recommend(config):
        if config["engine"]["mode"] == "disaggregated":
            raise AICDynamoUnsupportedTopologyError("Fixture has no P/D model data.")
        worker = config["engine"]["workers"]["aggregated"]
        has_offload = "host_offload" in worker["kv_cache"]
        tensor_choices = worker["parallelism"]["tensor"]["choices"]
        if 2 not in tensor_choices:
            return {"candidates": []}
        return {
            "candidates": [
                {
                    "status": "feasible",
                    "used_gpus": 2,
                    "score": (11.512845372490169 if has_offload else 11.512845372490172)
                    if policy == "kv_router"
                    else 11.512845372490172,
                    "metrics": {
                        "p95_ttft_ms": 500,
                        "request_throughput_rps": 0.046,
                        "goodput_request_throughput_rps": None,
                    },
                    "prediction_config": {
                        "router": {"policy": policy},
                        "engine": {
                            "workers": {
                                "aggregated": {
                                    **worker,
                                    "parallelism": {"tensor": 2, "replicas": 1},
                                }
                            }
                        },
                    },
                }
                for policy in config["router"]["policy"]["choices"]
            ]
        }

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    monkeypatch.setattr("aisim.capacity.estimate_kv_bytes_per_token", lambda *_args, **_kwargs: 65536)
    monkeypatch.setattr("llm_d_lens.agentic.facts.dynamo_recommend", recommend)
    run = asyncio.run(service.create(_shared_request(joint_search=True)))
    evidence = next(item for item in run.planning_evidence if item.id == "aic:dynamo-joint-search")
    assert all(row["optimization_score"] == 11.5 for row in evidence.details["candidates"])
    assert [(item.native_cpu_cache_gib is not None, item.prefix_routing) for item in run.candidates] == [
        (True, True),
        (False, True),
        (True, False),
    ]
    assert run.selected_candidate.native_cpu_cache_gib is not None
    assert run.selected_candidate.prefix_routing is True


@pytest.mark.parametrize("geometry_mismatch", [False, True])
def test_manual_joint_search_merges_tp_per_mode_and_checks_auto_geometry(monkeypatch, geometry_mismatch):
    resolved = ResolvedPlanningFacts(
        facts=PlanningFacts(
            model_weight_gib=16,
            vram_per_gpu_gib=24,
            free_gpu_count=8,
            cpu_buffer_gib=256,
            context_length=40960,
            workload_profile=WorkloadProfile(
                mean_input_tokens=1000, mean_output_tokens=256, concurrency=16, shared_prefix_ratio=0.5
            ),
        ),
        cluster_snapshot={},
    )
    merged_modes = set()
    both_running = asyncio.Event()

    async def recommend(config):
        engine = config["engine"]
        mode = engine["mode"]
        workers = engine["workers"]
        choices = next(iter(workers.values()))["parallelism"]["tensor"]["choices"]
        merged = len(choices) > 1
        offload_enabled = "host_offload" in next(iter(workers.values()))["kv_cache"]
        if merged:
            assert config["optimizer"]["max_trials"] == 15
            assert {worker["kv_cache"]["bytes_per_token"] for worker in workers.values()} == {"auto"}
            merged_modes.add(mode)
            if len(merged_modes) == 2:
                both_running.set()
            await asyncio.wait_for(both_running.wait(), timeout=1)
        else:
            assert config["optimizer"]["max_trials"] == 12

        def candidate(role_tps, score, policy):
            return {
                "status": "feasible",
                "used_gpus": sum(role_tps.values()),
                "score": score,
                "metrics": {},
                "prediction_config": {
                    "router": {"policy": policy},
                    "engine": {
                        "workers": {
                            role: {
                                "parallelism": {"tensor": role_tp, "replicas": 1},
                                "kv_cache": {
                                    **workers[role]["kv_cache"],
                                    "bytes_per_token": 65536 // role_tp
                                    + (
                                        1
                                        if offload_enabled and merged and geometry_mismatch and mode == "aggregated"
                                        else 0
                                    ),
                                },
                            }
                            for role, role_tp in role_tps.items()
                        }
                    },
                },
            }

        policies = config["router"]["policy"]["choices"]
        rows = [
            candidate(dict.fromkeys(workers, tp), 100 - tp, policy)
            for tp in ([2] if merged else choices)
            for policy in policies
        ]
        if mode == "disaggregated":
            rows.extend(candidate({"prefill": 1, "decode": 2}, 1000, policy) for policy in policies)
        return {"candidates": rows, "counts": {"evaluated": len(rows)}}

    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    monkeypatch.setattr("aisim.capacity.estimate_kv_bytes_per_token", lambda _, tp_size, pp_size: 65536 // tp_size)
    monkeypatch.setattr("llm_d_lens.agentic.facts.dynamo_recommend", recommend)
    evidence = asyncio.run(
        manual_joint_search(resolved, "fixture/model", max_num_seqs=256, max_num_batched_tokens=8192, provider_ref=None)
    )
    runs = evidence.details["runs"]
    assert len(runs) == (8 if geometry_mismatch else 4)
    assert ("fallback_reason" in runs[1]) == geometry_mismatch
    candidates = evidence.details["candidates"]
    assert {row["provider_ref"] for row in candidates} == {"optimized-baseline", "pd-disaggregation"}
    assert {row["cache_gib"] for row in candidates} == {None, 8}
    assert {
        (row["prefill_tensor_parallel_size"], row["tensor_parallel_size"])
        for row in candidates
        if row["prefill_replicas"]
    } == {(2, 2)}
    assert {(row["cache_gib"] is not None, row["prefix_routing"]) for row in candidates} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }


def test_manual_offers_a_non_recommended_draft_when_search_and_history_fail(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(service.create(_shared_request()))
    assert run.recommendation_source == "default_draft"
    assert run.decision.action == "cannot_satisfy"
    assert run.candidates[0].score is None
    assert run.selected_candidate.provider_ref == "optimized-baseline"


def test_manual_uses_historical_ranking_when_non_joint_search_fails(monkeypatch):
    service = _shared_service(monkeypatch)

    def history(_model, facts, _requirements, *, records):
        baseline = next(
            item
            for item in DeterministicPlanner().candidates(facts)
            if item.deployable and item.provider_ref == "optimized-baseline"
        )
        return [
            baseline.model_copy(update={"score": 0.6, "score_source": "historical", "evidence_ids": ["benchmark:test"]})
        ]

    monkeypatch.setattr(service._historical_seed_retriever, "recommendations", history)
    run = asyncio.run(service.create(_shared_request(forbidden_features=["external_kv_cache", "prefix_routing"])))
    assert run.recommendation_source == "historical"
    assert run.decision.action == "select_candidate"
    assert run.candidates[0].score == 0.6
    assert run.decision_evidence_ids == ["benchmark:test"]


@pytest.mark.parametrize("joint_search", [False, True])
def test_agentic_uses_manual_draft_when_search_and_history_fail(monkeypatch, caplog, joint_search):
    from llm_d_lens.agentic.generator import CandidateGenerationResult

    service = _shared_service(monkeypatch, joint_search=joint_search)
    monkeypatch.setattr(service._historical_seed_retriever, "recommendations", lambda *_args, **_kwargs: [])

    async def unavailable(*_args, **_kwargs):
        raise ValueError("No matching search evidence in this fixture.")

    monkeypatch.setattr(AgenticDeploymentService, "_generate_manual_joint", staticmethod(unavailable))
    provider = OpenAICompatiblePlanner("https://example.test", "generator-model")
    monkeypatch.setattr(OpenAICompatiblePlanner, "from_provider_id", lambda _id: provider)

    async def recommend(*_args, **_kwargs):
        pytest.fail("The AI must not rank a draft without recommendation evidence.")

    monkeypatch.setattr(provider, "recommend", recommend)

    async def generate(*_args, structured_search, **_kwargs):
        await structured_search["run"]()
        return CandidateGenerationResult(
            proposals={
                "candidates": [
                    {
                        "provider_ref": "optimized-baseline",
                        "replicas": 8,
                        "tensor_parallel_size": 8,
                        "rationale": "Exceeds capacity.",
                    }
                ]
            },
            resolved=_resolved_facts(),
        )

    monkeypatch.setattr("llm_d_lens.agentic.service.AICandidateGenerator.generate", generate)
    requirements = {
        "forbidden_features": [] if joint_search else ["external_kv_cache", "prefix_routing"],
        "workload": {"prefixReuse": False, "prefillHeavy": False},
    }
    request = _shared_request(mode="agentic", joint_search=joint_search, **requirements).model_copy(
        update={"ai_provider_id": "test-provider", "planner_prompt": "Prefer fewer GPUs."}
    )
    manual = asyncio.run(service.create(_shared_request(joint_search=joint_search, **requirements)))
    with caplog.at_level("WARNING", logger="llm_d_lens.agentic.service"):
        run = asyncio.run(service.create(request))

    assert run.recommendation_source == manual.recommendation_source == "default_draft"
    assert run.selected_candidate == manual.selected_candidate
    assert run.decision == manual.decision
    assert run.decision.action == "cannot_satisfy"
    assert run.candidates[0].score is None
    assert run.planner == "deterministic"
    assert "event=agentic_recommendation_unavailable" in caplog.text
    assert f"run_id={run.id}" in caplog.text
    assert f"search_mode={'joint' if joint_search else 'non_joint'}" in caplog.text
    assert "search_attempted=True" in caplog.text
    assert "search_failure=No matching search evidence in this fixture." in caplog.text
    assert "search_returned_candidates=0" in caplog.text
    assert "qualified_historical_candidates=0" in caplog.text
    assert "ai_generated_proposals=1" in caplog.text
    assert "ai_eligible_proposals=0" in caplog.text
    assert "ai_rejected_proposals=1" in caplog.text


def test_manual_selects_applicable_mechanism_and_enforces_required_budget(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)
    run = asyncio.run(service.create(_shared_request(workload={"prefillHeavy": True})))
    assert run.selected_candidate.provider_ref == "pd-disaggregation"
    assert set(run.configuration_plan.selected_capabilities) == {"pd_disaggregation", "prefix_routing"}
    with pytest.raises(ValueError, match="No candidate meets"):
        asyncio.run(
            service.create(
                _shared_request(
                    hard_constraints={"maxAccelerators": 1},
                    workload={"prefillHeavy": True},
                    required_features=["pd_disaggregation"],
                )
            )
        )
    forbidden = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefillHeavy": True},
                forbidden_features=["pd_disaggregation"],
            )
        )
    )
    assert all(item.provider_ref != "pd-disaggregation" for item in forbidden.candidates)


@pytest.mark.parametrize(
    "objective,provider",
    [
        ("throughput", "pd-disaggregation"),
        ("latency", "pd-disaggregation"),
        ("cost", "pd-disaggregation"),
    ],
)
def test_manual_compares_combinations_with_explicit_objective_and_bounded_cache(monkeypatch, objective, provider):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)

    async def resolve(*_args, **_kwargs):
        resolved = _resolved_facts()
        resolved.facts = replace(resolved.facts, cpu_buffer_gib=32)
        return resolved

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    request = _shared_request(
        objective=objective,
        workload={"prefillHeavy": True, "prefixReuse": True},
        forbidden_features=["prefix_routing"],
    )
    run = asyncio.run(service.create(request))
    assert run.selected_candidate.provider_ref == provider
    assert run.selected_candidate.native_cpu_cache_gib is not None
    all_candidates = run.candidates + [item.candidate for item in run.excluded_candidates]
    assert len(run.candidates) == 3
    assert run.selected_candidate.id in {item.id for item in run.candidates}
    assert run.decision.fallback_candidate_ids == [
        item.id for item in run.candidates if item.id != run.selected_candidate.id
    ]
    assert all(item.deployable for item in all_candidates)
    assert all(
        item.reason == "Excluded from display because only the top 3 plans are shown."
        for item in run.excluded_candidates
    )
    assert run.excluded_candidates
    assert any(item.native_cpu_cache_gib for item in all_candidates if item.prefill_replicas)
    assert any(not item.native_cpu_cache_gib for item in all_candidates if item.prefill_replicas)
    assert any(item.native_cpu_cache_gib for item in all_candidates if not item.prefill_replicas)
    assert len({item.provider_ref for item in run.candidates}) >= 2
    for candidate in all_candidates:
        cache = candidate.native_cpu_cache_gib or 0
        assert cache <= 8
        assert cache * (candidate.replicas + (candidate.prefill_replicas or 0)) <= 32 * 0.25
        if cache:
            assert candidate.performance_estimate is None
            assert candidate.slo_status == "unknown"
    assert run.configuration_plan.resource_estimate["cpu_cache_gib"] <= 8
    assert (
        next(item for item in run.configuration_plan.decisions if item.capability_id == "external_kv_cache").status
        == "unknown"
    )
    assert run.recommendation_source == "non_joint_search"
    assert run.request.max_num_seqs == request.max_num_seqs
    body = planning_resource_request(run)
    assert body["guideComposition"]["nativeCpuCacheGiB"] == run.selected_candidate.native_cpu_cache_gib


def test_manual_does_not_confuse_workload_benefit_with_compatibility(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefillHeavy": False},
                forbidden_features=["external_kv_cache"],
            )
        )
    )
    decisions = {item.capability_id: item for item in run.configuration_plan.decisions}
    assert decisions["pd_disaggregation"].status == "excluded"
    assert "not prefill-heavy" in decisions["pd_disaggregation"].reason
    assert decisions["prefix_routing"].status == "enabled"
    assert "benefit is unmeasured" in decisions["prefix_routing"].reason
    assert decisions["external_kv_cache"].status == "user_disabled"
    assert decisions["autoscaling"].status == "unsupported"
    assert decisions["speculative_decoding"].status == "unsupported"


def test_pd_and_prefix_routing_are_independent_composable_capabilities(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefillHeavy": True, "prefixReuse": True},
            )
        )
    )
    decisions = {item.capability_id: item for item in run.configuration_plan.decisions}
    assert decisions["prefix_routing"].status == decisions["pd_disaggregation"].status == "enabled"
    assert planning_resource_request(run)["prefixRouting"] is True


def test_manual_keeps_capability_families_even_with_a_small_candidate_display_limit(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)
    request = _shared_request(workload={"prefillHeavy": True, "prefixReuse": True})
    request.planning_facts = replace(request.planning_facts, max_candidates=1)
    run = asyncio.run(service.create(request))
    providers = {item.provider_ref for item in run.candidates}
    assert providers >= {"optimized-baseline", "pd-disaggregation"}
    assert "precise-prefix-cache-routing" not in providers


def test_explicit_request_lengths_can_establish_workload_shape_without_a_preset(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"inputTokens": 8192, "outputTokens": 256},
            )
        )
    )
    assert run.selected_candidate.provider_ref == "pd-disaggregation"
    assert run.request.requirements.workload.get("prefillHeavy") is None


def test_agentic_goal_fills_unknown_traits_but_preserves_explicit_requirements(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)
    provider = OpenAICompatiblePlanner("https://example.test", "test")
    monkeypatch.setattr(OpenAICompatiblePlanner, "from_provider_id", lambda _id: provider)

    async def interpret(goal):
        assert goal == "Repeated long documents with short answers"
        return {"prefixReuse": True, "prefillHeavy": True}

    async def recommend(facts, candidates, **_kwargs):
        planner = DeterministicPlanner()
        return planner.decide(facts, candidates), planner.score(facts, candidates)

    monkeypatch.setattr(provider, "interpret_workload", interpret)
    monkeypatch.setattr(provider, "recommend", recommend)
    request = _shared_request(mode="agentic", workload={"prefixReuse": False})
    request = request.model_copy(
        update={
            "ai_provider_id": "test-provider",
            "planner_prompt": "Repeated long documents with short answers",
        }
    )
    run = asyncio.run(service.create(request))
    assert run.request.requirements.workload == {
        "prefixReuse": False,
        "prefillHeavy": True,
        "interpretationSource": "ai_goal",
    }
    assert run.request.requirements.hard_constraints == {"maxAccelerators": 2}
    assert all(item.provider_ref != "precise-prefix-cache-routing" for item in run.candidates)


def test_disabled_engine_cache_excludes_dependent_optimizations(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefixReuse": True},
                forbidden_features=["prefix_cache"],
            )
        )
    )
    assert all(not item.prefix_routing and not item.native_cpu_cache_gib for item in run.candidates)
    assert all(item.provider_ref != "precise-prefix-cache-routing" for item in run.candidates)
    assert planning_resource_request(run)["optimizationPolicy"]["excluded"] == ["prefix"]


def test_agentic_plans_required_pd_and_cpu_offload_for_source_validation(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)

    async def resolve(*_args, **_kwargs):
        resolved = _resolved_facts()
        resolved.facts = replace(resolved.facts, cpu_buffer_gib=128)
        return resolved

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    monkeypatch.setattr(OpenAICompatiblePlanner, "from_provider_id", lambda _id: _FirstCandidateProvider())
    run = asyncio.run(
        service.create(
            _shared_request(
                mode="agentic",
                workload={"prefillHeavy": True, "prefixReuse": True},
                required_features=["pd_disaggregation", "external_kv_cache"],
            )
        )
    )
    assert run.selected_candidate.provider_ref == "pd-disaggregation"
    assert run.selected_candidate.native_cpu_cache_gib is not None
    cache = next(item for item in run.configuration_plan.decisions if item.capability_id == "external_kv_cache")
    assert cache.status == "unknown"
    assert cache.parameters["cpu_cache_gib_per_replica"] == run.selected_candidate.native_cpu_cache_gib


def test_manual_plans_required_pd_and_cpu_offload_for_source_validation(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)

    async def resolve(*_args, **_kwargs):
        resolved = _resolved_facts()
        resolved.facts = replace(resolved.facts, cpu_buffer_gib=128)
        return resolved

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefillHeavy": True, "prefixReuse": True},
                required_features=["pd_disaggregation", "external_kv_cache"],
            )
        )
    )
    assert run.selected_candidate.provider_ref == "pd-disaggregation"
    assert run.selected_candidate.native_cpu_cache_gib is not None
    cache = next(item for item in run.configuration_plan.decisions if item.capability_id == "external_kv_cache")
    assert cache.status == "unknown"


def test_manual_throughput_keeps_pd_and_aggregated_cache_candidates(monkeypatch):
    from llm_d_lens.agentic.models import AgenticCandidateSelectionRequest

    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service)

    async def resolve(*_args, **_kwargs):
        resolved = _resolved_facts()
        resolved.facts = replace(resolved.facts, cpu_buffer_gib=128)
        return resolved

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    run = asyncio.run(service.create(_shared_request(objective="throughput", forbidden_features=["prefix_routing"])))
    assert run.request.requirements.workload == {}
    assert run.selected_candidate.prefill_replicas == 1
    assert run.selected_candidate.prefix_routing is False
    assert any(item.prefill_replicas and item.native_cpu_cache_gib for item in run.candidates)
    original_cache_gib = run.selected_candidate.native_cpu_cache_gib
    request = planning_resource_request(run)
    assert request["prefixRouting"] is False
    if original_cache_gib:
        assert request["guideComposition"]["nativeCpuCacheGiB"] == original_cache_gib
    else:
        assert "guideComposition" not in request
    assert request["optimizationPolicy"]["required"] == ["prefix"]
    aggregated = next(
        item
        for item in run.candidates
        if not item.prefill_replicas and item.native_cpu_cache_gib and not item.prefix_routing
    )
    revised = asyncio.run(
        service.revise_candidate(
            run.id,
            AgenticCandidateSelectionRequest(
                candidate_id=aggregated.id,
                native_cpu_cache_gib=4,
            ),
        )
    )
    assert revised.selected_candidate.native_cpu_cache_gib == 4
    assert revised.selected_candidate.prefix_routing is False
    assert not revised.selected_candidate.prefill_replicas
    assert run.selected_candidate.native_cpu_cache_gib == original_cache_gib
    with pytest.raises(ValueError, match="host memory"):
        asyncio.run(
            service.revise_candidate(
                run.id,
                AgenticCandidateSelectionRequest(
                    candidate_id=aggregated.id,
                    native_cpu_cache_gib=17,
                ),
            )
        )


def test_default_draft_does_not_infer_pd_and_respects_accelerator_limit(monkeypatch):
    service = _shared_service(monkeypatch)
    unknown = asyncio.run(service.create(_shared_request()))
    assert unknown.recommendation_source == "default_draft"
    assert not unknown.selected_candidate.prefill_replicas
    shaped = asyncio.run(service.create(_shared_request(workload={"inputTokens": 64, "outputTokens": 64})))
    assert shaped.recommendation_source == "default_draft"
    assert not shaped.selected_candidate.prefill_replicas
    assert "aicPrefillDecode" not in shaped.request.requirements.workload
    limited = asyncio.run(service.create(_shared_request(hard_constraints={"maxAccelerators": 1})))
    assert not limited.selected_candidate.prefill_replicas
    assert limited.selected_candidate.prefix_routing
    reason = next(
        item for item in limited.configuration_plan.decisions if item.capability_id == "pd_disaggregation"
    ).reason
    assert "at least two accelerators" in reason


def test_manual_cache_rounds_down_and_never_uses_client_host_memory(monkeypatch):
    from llm_d_lens.configuration.decision_engine import manual_combinations
    from llm_d_lens.configuration.plan_models import DeploymentRequirements

    facts = PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=32, free_gpu_count=4, cpu_buffer_gib=20)
    candidates = DeterministicPlanner().candidates(facts)
    candidates.append(candidates[0].model_copy(update={"id": "three-replicas", "replicas": 3, "required_gpus": 3}))
    candidates.append(
        candidates[0].model_copy(
            update={
                "id": "pd-source",
                "provider_ref": "pd-disaggregation",
                "prefill_replicas": 1,
                "prefill_tensor_parallel_size": 1,
                "required_gpus": 2,
            }
        )
    )
    requirements = DeploymentRequirements(model="test/model", workload={"prefixReuse": True})
    planned = manual_combinations(candidates, facts, requirements)
    for candidate in planned:
        assert (candidate.native_cpu_cache_gib or 0) * (candidate.replicas + (candidate.prefill_replicas or 0)) <= 5
    pd_cache = [
        item for item in planned if item.provider_ref == "pd-disaggregation" and item.native_cpu_cache_gib is not None
    ]
    assert pd_cache
    from math import floor

    assert all(
        item.native_cpu_cache_gib
        == floor(min(8.0, facts.cpu_buffer_gib * 0.25 / (item.replicas + (item.prefill_replicas or 0))) * 1000) / 1000
        for item in pd_cache
    )
    service = _shared_service(monkeypatch)
    observed = []

    async def resolve(_cluster, _model, requested, **_kwargs):
        observed.append(requested.cpu_buffer_gib)
        return _resolved_facts()

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    request = _shared_request(workload={"prefixReuse": True})
    request.planning_facts = replace(request.planning_facts, cpu_buffer_gib=9999)
    run = asyncio.run(service.create(request))
    assert observed == [0]
    assert all(item.native_cpu_cache_gib is None for item in run.candidates)


def test_user_revision_preserves_original_and_invalidates_resource_evidence(monkeypatch):
    from llm_d_lens.agentic.models import AgenticCandidateSelectionRequest

    service = _shared_service(monkeypatch)
    original = asyncio.run(service.create(_shared_request(forbidden_features=["pd_disaggregation"])))
    before = original.model_dump(mode="json")
    revised = asyncio.run(
        service.revise_candidate(
            original.id,
            AgenticCandidateSelectionRequest(
                candidate_id=original.selected_candidate.id,
                replicas=2,
            ),
        )
    )
    assert original.model_dump(mode="json") == before
    assert revised.parent_run_id == original.id
    assert revised.revision == 2
    assert revised.selected_candidate.replicas == 2
    assert revised.configuration_plan.configuration["content"]["decode"]["replicaCount"] == 2
    assert revised.optimization is None
    assert revised.configuration_plan.validation["status"] == "planning_checked"
    with pytest.raises(ValueError, match="hard limit"):
        asyncio.run(
            service.revise_candidate(
                original.id,
                AgenticCandidateSelectionRequest(
                    candidate_id=original.selected_candidate.id,
                    replicas=3,
                ),
            )
        )
    assert original.model_dump(mode="json") == before


def test_compatibility_intent_endpoint_does_not_invent_executable_candidates():
    from llm_d_lens.configuration.decision_engine import build_plan
    from llm_d_lens.configuration.plan_models import DeploymentRequirements, PlanRequest

    for mode in ("manual", "agentic"):
        result = build_plan(
            PlanRequest(
                mode=mode,
                requirements=DeploymentRequirements(
                    model="test/model",
                    workload={"inputTokens": 8192, "prefixReuse": True},
                ),
            )
        )
        assert result.candidates == []
        assert result.selected_capabilities == []
        assert "topology" not in result.configuration
        assert result.resource_estimate["status"] == "unknown"


def test_shared_requirements_reject_conflicts_and_nonfinite_or_unenforced_limits():
    from llm_d_lens.configuration.plan_models import DeploymentRequirements

    for values in (
        {"hard_constraints": {"maxAccelerators": 1.5}},
        {"hard_constraints": {"maxAccelerators": float("inf")}},
        {"hard_constraints": {"unimplementedBudget": 10}},
        {"workload": {"prefixReuse": "false"}},
        {"workload": {"inputTokens": -1}},
        {"performance_targets": {"ttftMs": 0}},
        {"required_features": ["pd_disaggregation"], "forbidden_features": ["pd_disaggregation"]},
    ):
        with pytest.raises(ValidationError):
            DeploymentRequirements(model="test/model", **values)


def _rendered_result(run):
    from copy import deepcopy

    import yaml

    from llm_d_lens.configuration.router_compatibility import compose_prefix_routing
    from llm_d_lens.deploy.providers.deployment_bundle import text_checksum

    content = run.configuration_plan.configuration["content"]
    container = {
        "name": "modelserver",
        "image": content["runtime"]["image"],
        "command": ["vllm", "serve"],
        "args": [
            run.request.model,
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            str(run.request.max_model_len),
            "--max-num-seqs",
            str(run.request.max_num_seqs),
            "--gpu-memory-utilization",
            str(run.request.gpu_memory_utilization),
            "--max-num-batched-tokens",
            str(run.request.max_num_batched_tokens),
        ],
        "volumeMounts": [{"name": "model-cache", "mountPath": "/model-cache"}],
    }
    documents = []
    for role in ("prefill", "decode") if run.selected_candidate.prefill_replicas else ("decode",):
        server = deepcopy(container)
        server["args"][server["args"].index("--tensor-parallel-size") + 1] = str(content[role]["tensorParallelSize"])
        documents.append(
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": role, "namespace": "__PRISM_NAMESPACE__"},
                "spec": {
                    "replicas": content[role]["replicaCount"],
                    "template": {
                        "metadata": {"labels": {"llm-d.ai/role": role}},
                        "spec": {
                            "containers": [server],
                            "volumes": [
                                {"name": "model-cache", "nfs": {"server": "nfs.example.com", "path": "/exports"}}
                            ],
                        },
                    },
                },
            }
        )
    manifest = yaml.safe_dump_all(documents)
    result = {
        "source": {
            "guide": run.selected_candidate.provider_ref,
            "commit": "a" * 40,
            "modelServer": "vllm",
            "accelerator": "nvidia",
        },
        "deployment": {
            "readinessDeployments": ["model"],
            "endpoint": {"protocol": "http", "serviceName": "model", "port": 8000},
        },
        "plannedDeployment": {"content": manifest},
        "validation": {"errors": [], "warnings": ["Readiness requires deployment."]},
    }
    if run.selected_candidate.prefix_routing is not None:
        plugins = {
            "plugins": [
                {"type": "approx-prefix-cache-producer"},
                {"type": "inflight-load-producer"},
                {"type": "prefix-cache-affinity-filter"},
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
        values = {
            "router": {
                "epp": {
                    "pluginsConfigFile": "plugins.yaml",
                    "pluginsCustomConfig": {"plugins.yaml": yaml.safe_dump(plugins)},
                }
            }
        }
        effective = compose_prefix_routing(values, values, run.selected_candidate.prefix_routing)
        assets = [
            ("router-base.yaml", "{}"),
            ("router-guide.yaml", yaml.safe_dump(values)),
            ("router-prefix-source.yaml", yaml.safe_dump(values)),
            ("router-effective.yaml", yaml.safe_dump(effective)),
        ]
        result["deploymentBundle"] = {
            "schemaVersion": "guide-deployment-bundle.v1",
            "guide": run.selected_candidate.provider_ref,
            "sourceCommit": "a" * 40,
            "helm": {
                "chart": "router",
                "version": "v0.11.0",
                "releaseName": "serving",
                "values": [{"name": name, "content": text, "checksum": text_checksum(text)} for name, text in assets],
            },
            "resources": [],
        }
        result["optimizationDecisions"] = [
            {"id": "prefix", "effective_enabled": True, "reason": "Source-established prefix caching."}
        ]
    return result


def test_reviewed_manifest_is_the_configuration_sent_to_deploy(monkeypatch):
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    service = _shared_service(monkeypatch)
    run = asyncio.run(service.create(_shared_request()))
    body = planning_resource_request(run)
    assert body["clusterSessionId"] == run.request.cluster_session_id
    assert body["recommendationGpuCount"] == 2
    assert body["optimizationPolicy"]["prefixReuse"] == "unknown"
    result = _rendered_result(run)
    manifest = result["plannedDeployment"]["content"]
    service.accept_rendered_plan(run, result)
    assert run.configuration_plan.validation["status"] == "resources_checked"
    reviewed = run.configuration_plan.configuration
    assert reviewed["checksum"] == configuration_checksum(reviewed["content"])
    captured = []

    async def start(request, **_kwargs):
        captured.append(request.configurations[0])
        return SimpleNamespace(id="deployment-1")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start)
    approved = asyncio.run(service.approve(run.id))
    assert captured[0].content["officialGuide"]["renderedManifest"] == manifest
    assert captured[0].checksum == reviewed["checksum"]
    assert approved.status == AgenticDeploymentStatus.DEPLOYING
    assert service._snapshot_store.load_run(run.id).deployment_run_id == "deployment-1"


def test_manual_source_comparison_reports_rejected_recipes_and_checks_the_winner(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service, legacy_source_review=True)
    original = asyncio.run(
        service.create(_shared_request(workload={"prefixReuse": True}, forbidden_features=["pd_disaggregation"]))
    )
    assert original.selected_candidate.prefix_routing is True
    before = original.model_dump(mode="json")
    checked = []

    async def render(trial):
        checked.append(trial.selected_candidate.id)
        if (
            trial.selected_candidate.provider_ref == "precise-prefix-cache-routing"
            or trial.selected_candidate.prefix_routing
        ):
            raise ValueError("Pinned runtime does not support this routing recipe.")
        return _rendered_result(trial)

    winner = asyncio.run(service.compare_manual_resources(original.id, original.selected_candidate.id, render))
    # Manual retains prefix-affinity and load-aware combinations; precise KV-event routing is not offered.
    assert len(checked) == 3
    assert original.model_dump(mode="json") == before
    assert winner.selected_candidate.provider_ref == "optimized-baseline"
    assert winner.configuration_plan.validation["status"] == "resources_checked"
    assert "2 passed, 1 excluded" in winner.decision.rationale
    assert len(winner.rejected_candidates) > len(original.rejected_candidates)
    decision = next(item for item in winner.configuration_plan.decisions if item.capability_id == "prefix_routing")
    assert decision.status == "resource_limited"
    assert "Pinned runtime" in decision.reason
    assert service.get(original.id) is winner
    assert service._snapshot_store.load_run(original.id).configuration_plan == winner.configuration_plan


def test_manual_source_comparison_failure_preserves_original_and_does_not_deploy(monkeypatch):
    service = _shared_service(monkeypatch)
    original = asyncio.run(service.create(_shared_request(workload={"prefixReuse": True})))
    before = original.model_dump(mode="json")

    async def render(_trial):
        raise ValueError("Unsupported pinned source.")

    with pytest.raises(ValueError, match="No retained combination passed"):
        asyncio.run(service.compare_manual_resources(original.id, original.selected_candidate.id, render))
    assert service.get(original.id).model_dump(mode="json") == before
    assert service.get(original.id).deployment_run_id is None


def test_manual_source_comparison_rejects_concurrent_selection(monkeypatch):
    service = _shared_service(monkeypatch)
    _stub_structured_candidates(monkeypatch, service, legacy_source_review=True)
    original = asyncio.run(service.create(_shared_request(workload={"prefixReuse": True})))
    candidate_id = original.selected_candidate.id
    alternative = next(item for item in original.candidates if item.id != candidate_id)

    async def render(trial):
        service.select_candidate(original.id, alternative.id)
        return _rendered_result(trial)

    with pytest.raises(ValueError, match="plan changed during source comparison"):
        asyncio.run(service.compare_manual_resources(original.id, candidate_id, render))
    assert service.get(original.id).selected_candidate.id == alternative.id
    assert service.get(original.id).configuration_plan.validation["status"] == "planning_checked"


def test_rendered_guide_inherited_runtime_flags_keep_their_actual_enabled_state(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(service.create(_shared_request()))
    result = _rendered_result(run)
    result["optimizationDecisions"] = [
        {"id": "prefix", "status": "inherited", "effective_enabled": True, "reason": "Enabled in pinned source."},
        {"id": "chunked", "status": "inherited", "effective_enabled": False, "reason": "Disabled in pinned source."},
    ]
    service.accept_rendered_plan(run, result)
    decisions = {item.capability_id: item.status for item in run.configuration_plan.decisions}
    assert decisions["prefix_cache"] == "enabled"
    assert decisions["chunked_prefill"] == "excluded"


def test_manifest_validation_failure_does_not_replace_the_reviewed_configuration(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(service.create(_shared_request()))
    before = run.configuration_plan.model_dump()
    with pytest.raises(ValueError, match="no modelserver"):
        service.accept_rendered_plan(
            run,
            {
                "source": {"guide": run.selected_candidate.provider_ref},
                "deployment": {},
                "plannedDeployment": {"content": "kind: Service\nmetadata: {name: service}"},
                "validation": {"errors": []},
            },
        )
    assert run.configuration_plan.model_dump() == before


def test_shared_http_approval_requires_the_current_review_checksum(monkeypatch):
    import importlib

    from fastapi import HTTPException

    from llm_d_lens.agentic.models import AgenticApprovalRequest

    router = importlib.import_module("llm_d_lens.agentic.router")
    service = _shared_service(monkeypatch)
    monkeypatch.setattr(router, "service", service)
    run = asyncio.run(service.create(_shared_request()))
    with pytest.raises(HTTPException) as pending:
        asyncio.run(router.approve_agentic_deployment(run.id))
    assert pending.value.status_code == 409
    run.configuration_plan.validation["status"] = "resources_checked"
    with pytest.raises(HTTPException) as stale:
        asyncio.run(
            router.approve_agentic_deployment(
                run.id,
                approval=AgenticApprovalRequest(configuration_checksum="stale"),
            )
        )
    assert stale.value.status_code == 409
    assert run.deployment_run_id is None


def test_approval_excludes_concurrent_mutations_and_releases_the_lock(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(service.create(_shared_request()))

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def approve(*_args, **_kwargs):
            entered.set()
            await release.wait()
            return run

        monkeypatch.setattr(service, "_approve", approve)
        task = asyncio.create_task(service.approve(run.id))
        await entered.wait()
        with pytest.raises(ValueError, match="already in progress"):
            service.select_candidate(run.id, run.selected_candidate.id)
        with pytest.raises(ValueError, match="already in progress"):
            await service.approve(run.id)
        release.set()
        await task
        assert service.select_candidate(run.id, run.selected_candidate.id).id == run.id

    asyncio.run(scenario())


def test_create_preserves_full_prompt_in_append_only_planning_snapshot(monkeypatch, tmp_path):
    service = AgenticDeploymentService(snapshot_store=PlanningSnapshotStore(tmp_path))
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)

    run = asyncio.run(service.create(_request(planner_prompt="persist this complete prompt")))

    assert run.planning_snapshot_id is not None
    assert run.planning_snapshot_path is not None
    payload = json.loads((tmp_path / run.planning_snapshot_path).read_text(encoding="utf-8"))
    assert payload["event"] == "created"
    assert payload["run_id"] == run.id
    assert payload["request"]["planner_prompt_present"] is True
    assert payload["schema_version"] == 2
    assert payload["request"]["planner_prompt"] == "persist this complete prompt"
    assert payload["generator"]["requests"] == []
    assert payload["planner"]["requests"] == []
    assert payload["selected_candidate"]["id"] == run.selected_candidate.id


@pytest.mark.parametrize("fallback", [False, True])
def test_public_rag_is_queried_before_generation_and_requeried_on_refinement(monkeypatch, tmp_path, fallback):
    from llm_d_lens.agentic.generator import CandidateGenerationResult
    from llm_d_lens.agentic.planner import PlannerDecision
    from llm_d_lens.auth.contracts import Principal, RoleBinding

    calls = []
    observations = []
    principal = Principal("admin-user", "admin", bindings=(RoleBinding("admin"),))

    async def hardware(_cluster, _model, facts, _principal, *, hardware_snapshot=None):
        from llm_d_lens.agentic.planning_requirements import enrich_planning_requirements

        return enrich_planning_requirements(facts, model_name=_model, hardware_model="H100", profile_id="nvidia"), {
            "status": "available",
            "hardware": "H100",
        }

    for module in ("generator", "planner", "facts"):
        monkeypatch.setattr(f"llm_d_lens.agentic.{module}.load_model_config", lambda _model: None)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_retrieval_hardware", hardware)

    async def query(model, caller, *, cluster_server_id, planning_facts, hardware_snapshot=None):
        assert model == "Qwen/Qwen3-8B"
        assert caller is principal
        assert cluster_server_id == "cluster-a"
        assert planning_facts.workload_profile.mean_input_tokens == (2048 if not observations else 1024)
        assert planning_facts.workload_profile.mean_output_tokens == 256
        assert planning_facts.ttft_slo_ms == (100 if not observations else 50)
        calls.append("rag")
        item_id = f"observation-{len(observations) + 1}"
        observation = {
            "item_id": item_id,
            "metric": "ttft",
            "statistic": "p95" if fallback else None,
            "value": "125.50",
            "unit": "ms",
            "citation": {"source_revision": f"rev-{len(observations) + 1}", "sha256": "a" * 64},
            "experiment": {
                "item_id": f"experiment-{item_id}",
                "origin_id": "public",
                "model": model,
                "hardware": "H100",
                "runtime": "vllm",
                "workload": {}
                if fallback
                else {"mean_input_tokens": planning_facts.workload_profile.mean_input_tokens},
                "configuration": {"tp": 1},
            },
        }
        observations.append(observation)
        return PlanningEvidence(
            id="public-rag:query",
            source="public-benchmark-rag",
            status="available",
            details={
                "response": {"evidence": [observation]},
                "message": "Public evidence precedes AIC.",
                "target_hardware": {"model": "H100", "profile_id": "nvidia"},
            },
        )

    async def generate(_self, _cluster, _model, facts, _prompt, **kwargs):
        calls.append("generation")
        assert facts.requirements.hardware.device_model == "H100"
        assert facts.public_rag_evidence[0]["item_id"] == observations[-1]["item_id"]
        assert facts.configuration_cases[0]["experiment_id"] == f"experiment-{observations[-1]['item_id']}"
        assert facts.configuration_cases[0]["ranking"]["queue"] == ("fallback" if fallback else "ranked")
        if "structured_search" in kwargs:
            await kwargs["structured_search"]["run"]()
        return CandidateGenerationResult(
            proposals={
                "candidates": [
                    {
                        "provider_ref": "optimized-baseline",
                        "replicas": 1,
                        "tensor_parallel_size": 1,
                        "rationale": "Fits.",
                    }
                ]
            },
            resolved=_resolved_facts().model_copy(update={"facts": facts}),
        )

    class Provider:
        settings = SimpleNamespace(model="planner")

        async def recommend(self, facts, candidates, **kwargs):
            calls.append("ranking")
            assert facts.requirements.hardware.device_model == "H100"
            reference = f"public-rag:{observations[-1]['item_id']}"
            assert facts.public_rag_evidence[0]["evidence_id"] == reference
            return PlannerDecision(
                action="select_candidate",
                candidate_id=candidates[0].id,
                confidence=0.8,
                rationale="Published evidence is primary.",
                reference_material_ids=[reference],
            ), candidates[:1]

    async def estimate(_self, _model, candidates, facts, _trace):
        return candidates, facts

    _mock_two_joint_candidates(monkeypatch)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_public_rag_evidence", query)
    from llm_d_lens.agentic.public_benchmark_record.case_retrieval import InternalCaseOutcome

    async def internal_query(*_args, **_kwargs):
        return InternalCaseOutcome(status="empty")

    async def resolve_with_facts(_cluster, _model, facts, **_kwargs):
        return _resolved_facts().model_copy(update={"facts": replace(facts, vram_per_gpu_gib=32, free_gpu_count=4)})

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_internal_cases", internal_query)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve_with_facts)
    monkeypatch.setattr("llm_d_lens.agentic.service.AICandidateGenerator.generate", generate)
    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_provider_id", lambda _id: Provider())
    monkeypatch.setattr(AgenticDeploymentService, "_estimate_missing_topologies", estimate)
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session", lambda _id: SimpleNamespace(server_id="cluster-a")
    )
    service = AgenticDeploymentService(snapshot_store=PlanningSnapshotStore(tmp_path))
    events = []

    async def progress(event):
        events.append(event)

    create_request = _request(ai_provider_id="provider", planner_prompt="ISL 2048 OSL 256 TTFT 100")
    run = asyncio.run(
        service.create(
            create_request,
            principal=principal,
            on_progress=progress,
        )
    )
    created = json.loads((tmp_path / run.planning_snapshot_path).read_text())
    public = next(item for item in created["planning_evidence"] if item["source"] == "public-benchmark-rag")
    assert public["details"]["response"]["evidence"][0]["citation"]["source_revision"] == "rev-1"
    case_packet = next(item for item in created["planning_evidence"] if item["source"] == "configuration-cases")
    assert case_packet["details"]["cases"][0]["measurements"][0]["evidence_id"] == "public-rag:observation-1"
    assert case_packet["details"]["cases"][0]["ranking"]["queue"] == ("fallback" if fallback else "ranked")
    assert created["decision"]["reference_material_ids"] == ["public-rag:observation-1"]
    assert "public-rag:observation-1" not in created["decision_evidence_ids"]
    assert any("Public evidence" in event.get("message", "") for event in events)

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_d_lens.agentic import router

    monkeypatch.setattr(router, "service", service)
    monkeypatch.setattr(router, "current_principal", lambda _request: principal)
    app = FastAPI()
    app.include_router(router.router)
    with TestClient(app) as client:
        response = client.get(f"/api/agentic-deployments/{run.id}")
    assert response.status_code == 200
    wire_packet = next(item for item in response.json()["planning_evidence"] if item["source"] == "configuration-cases")
    assert wire_packet["details"]["cases"][0]["ranking"]["queue"] == ("fallback" if fallback else "ranked")


def test_case_selection_preserves_authorized_internal_history():
    from llm_d_lens.agentic.public_benchmark_record.case_retrieval import InternalCaseOutcome, build_case_bundle

    facts = PlanningFacts(8, 32, 4)
    observation = {
        "item_id": "measurement",
        "evidence_id": "public-rag:measurement",
        "metric": "ttft",
        "statistic": "mean",
        "value": "100",
        "unit": "ms",
        "citation": {"origin_id": "public", "source_revision": "rev", "sha256": "a" * 64},
        "experiment": {
            "item_id": "experiment",
            "origin_id": "public",
            "model": "model",
            "hardware": "accelerator",
            "runtime": "vllm",
            "workload": {},
            "configuration": {"tp": 1},
        },
    }
    bundle, kept = build_case_bundle((observation,), facts, model="model", hardware="accelerator", branch_status={})
    assert bundle.cases
    public = PlanningEvidence(
        id="public-rag:query",
        source="public-benchmark-rag",
        status="available",
        details={"response": {"evidence": [observation]}, "target_hardware": {"model": "accelerator"}},
    )
    internal = InternalCaseOutcome()
    selected_facts, selected_public, selected_internal, selected = AgenticDeploymentService._apply_case_selection(
        facts, public, internal, bundle, kept
    )
    assert len(selected.cases) == 1
    assert selected_facts.configuration_cases[0]["case_id"] == selected.cases[0].case_id
    assert selected_public.details["response"]["evidence"][0]["item_id"] == "measurement"
    assert selected_internal is internal


def test_approve_publishes_configuration_then_starts_existing_deploy(monkeypatch):
    from llm_d_lens.configuration.models import ModelSecretConfiguration

    service = AgenticDeploymentService()
    cache_checks = []

    async def validate_cache(_request, _cluster_id, *, require_model_ready=True):
        cache_checks.append(require_model_ready)
        if require_model_ready:
            return ModelSecretConfiguration(mode="existing-secret", sourceNamespace="models", sourceName="hf-token")
        return None

    monkeypatch.setattr(service, "_validate_model_cache", validate_cache)
    monkeypatch.setenv("PRISM_DEPLOY_ACCELERATOR", "intel-xpu")
    session = SimpleNamespace(id="a" * 36, server_id="cluster-a")
    monkeypatch.setattr("llm_d_lens.agentic.service.require_active_session", lambda _session_id: session)
    planning_lengths = []
    planning_utilizations = []

    async def resolve_facts(_cluster_id, _model, facts, **_kwargs):
        planning_lengths.append(facts.context_length)
        planning_utilizations.append(facts.gpu_memory_utilization)
        resolved = _resolved_facts()
        resolved.facts = replace(
            resolved.facts,
            context_length=facts.context_length,
            gpu_memory_utilization=facts.gpu_memory_utilization,
        )
        return resolved

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve_facts)
    saved = {}

    async def start_run(request, **_kwargs):
        saved["configuration"] = request.configurations[0]
        saved["deployment"] = request
        return SimpleNamespace(id="deploy-run-1")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run)

    async def nodes(*_args, **_kwargs):
        return [{"metadata": {"labels": {"kubernetes.io/hostname": "smc-22"}}}]

    monkeypatch.setattr("llm_d_lens.agentic.service.list_resources", nodes)
    run = asyncio.run(
        service.create(
            _request(
                max_model_len=32768,
                gpu_memory_utilization=0.6,
                placement_replicas="same-node",
                placement_node_label={"key": "kubernetes.io/hostname", "value": "smc-22"},
            )
        )
    )

    approved = asyncio.run(service.approve(run.id))

    assert approved.status == AgenticDeploymentStatus.DEPLOYING
    assert approved.configuration_artifact_id is None
    assert approved.deployment_run_id == "deploy-run-1"
    assert cache_checks == [False, True]
    assert approved.model_secret.mode == "existing-secret"
    assert approved.model_secret.source_name == "hf-token"
    assert planning_lengths == [32768, 32768]
    assert planning_utilizations == [0.6, 0.6]
    assert run.selected_candidate.gpu_memory_utilization == 0.6
    assert saved["configuration"].content["decode"]["maxModelLen"] == 32768
    assert saved["configuration"].content["runtime"]["image"] == "docker.io/vllm/vllm-openai:v0.34.0"
    assert saved["configuration"].content["hardware_profile"] == "nvidia"
    assert saved["configuration"].content["decode"]["gpuMemoryUtilization"] == 0.6
    assert saved["configuration"].provenance["cluster_ref"]["session_id"] == session.id
    assert saved["deployment"].runtime_binding.placement == {
        "replicas": "same-node",
        "nodeLabel": {"key": "kubernetes.io/hostname", "value": "smc-22"},
    }
    assert saved["deployment"].provenance["agentic_deployment_run_id"] == run.id


@pytest.mark.parametrize("capacity_simulation", [False, True])
def test_simulated_plan_cannot_enter_deployment(monkeypatch, capacity_simulation):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    run = asyncio.run(service.create(_request()))
    run.planning_evidence.append(
        PlanningEvidence(
            id="cluster-overview:cluster-a" if capacity_simulation else "public-rag:query",
            source="cluster-overview" if capacity_simulation else "public-benchmark-rag",
            status="no_matches",
            details={"simulation": True}
            if capacity_simulation
            else {"target_hardware": {"model": "H100", "simulation": True}},
        )
    )
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda _session_id: pytest.fail("Simulation must fail before deployment preflight or mutations"),
    )
    with pytest.raises(ValueError, match="validation-only and cannot be deployed"):
        asyncio.run(service.approve(run.id))
    assert run.status == AgenticDeploymentStatus.AWAITING_APPROVAL
    assert run.deployment_run_id is None


def _mock_two_joint_candidates(monkeypatch):
    async def fake_joint_search(*_args, **_kwargs):
        return PlanningEvidence(
            id="aisimulate:joint-search",
            source="aisimulate",
            status="available",
            details={
                "optimization_target": "balanced",
                "feature_search": {"cpu_kv_offload": True, "kv_router": True},
                "candidates": [
                    {
                        "provider_ref": "optimized-baseline",
                        "replicas": 1,
                        "tensor_parallel_size": 1,
                        "prefill_replicas": None,
                        "prefill_tensor_parallel_size": None,
                        "cache_gib": None,
                        "prefix_routing": False,
                        "score": 80.0,
                        "optimization_score": 80.0,
                        "used_gpus": 1,
                        "ttft_ms": 120.0,
                        "tpot_ms": 20.0,
                        "throughput_tokens_per_sec": 200.0,
                    },
                    {
                        "provider_ref": "optimized-baseline",
                        "replicas": 1,
                        "tensor_parallel_size": 2,
                        "prefill_replicas": None,
                        "prefill_tensor_parallel_size": None,
                        "cache_gib": None,
                        "prefix_routing": False,
                        "score": 70.0,
                        "optimization_score": 70.0,
                        "used_gpus": 2,
                        "ttft_ms": 100.0,
                        "tpot_ms": 15.0,
                        "throughput_tokens_per_sec": 250.0,
                    },
                ],
            },
        )

    monkeypatch.setattr("llm_d_lens.agentic.service.manual_joint_search", fake_joint_search)


def test_select_candidate_only_allows_a_validated_alternative(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    _mock_two_joint_candidates(monkeypatch)
    run = asyncio.run(service.create(_request()))
    alternative = run.candidates[1]
    alternative.slo_status = "not_satisfied"
    alternative.slo_confidence = 0.9
    alternative.evidence_ids = ["cluster-overview:cluster-a", "benchmark:alternative"]
    run.decision.evidence_ids = ["benchmark:previous"]

    updated = service.select_candidate(run.id, alternative.id)

    assert updated.selected_candidate.id == alternative.id
    assert updated.decision is not None
    assert updated.decision.rationale.startswith("Selected by the user")
    assert updated.decision.slo_status == alternative.slo_status
    assert updated.decision.slo_confidence == alternative.slo_confidence
    assert updated.decision.evidence_ids == alternative.evidence_ids
    assert "benchmark:alternative" in updated.decision_evidence_ids
    assert "benchmark:previous" not in updated.decision_evidence_ids
    with pytest.raises(ValueError, match="not a validated alternative"):
        service.select_candidate(run.id, "not-a-candidate")


def test_approval_cannot_submit_the_same_plan_twice(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    run = asyncio.run(service.create(_request()))
    submissions = []

    async def start_run(request, **_kwargs):
        submissions.append(request)
        if len(submissions) == 1:
            with pytest.raises(ValueError, match="already in progress"):
                await service.approve(run.id)
        return SimpleNamespace(id="deploy-run-1")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run)
    asyncio.run(service.approve(run.id))
    assert len(submissions) == 1


def test_approval_blocks_selection_changes_during_preflight(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    _mock_two_joint_candidates(monkeypatch)
    run = asyncio.run(service.create(_request()))
    original = run.selected_candidate.id
    alternative = run.candidates[1]

    async def resolve(*_args, **_kwargs):
        with pytest.raises(ValueError, match="already in progress"):
            service.select_candidate(run.id, alternative.id)
        return _resolved_facts()

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)

    async def start_run(*_args, **_kwargs):
        return SimpleNamespace(id="deploy-run-1")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run)
    asyncio.run(service.approve(run.id))
    assert run.selected_candidate.id == original


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_uncertain_deployment_submission_is_not_left_approvable(monkeypatch, error_type):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    run = asyncio.run(service.create(_request()))

    async def start_run(*_args, **_kwargs):
        raise error_type("submission interrupted")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run)
    with pytest.raises(error_type):
        asyncio.run(service.approve(run.id))
    assert run.status == AgenticDeploymentStatus.FAILED
    assert run.error


def test_approve_carries_model_specific_vllm_arguments_to_deployment(monkeypatch):
    service = AgenticDeploymentService()
    session = SimpleNamespace(id="a" * 36, server_id="cluster-a")
    monkeypatch.setattr("llm_d_lens.agentic.service.require_active_session", lambda _session_id: session)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    saved = {}

    async def start_run(request, **_kwargs):
        saved["configuration"] = request.configurations[0]
        return SimpleNamespace(id="deploy-run-1")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run)
    run = asyncio.run(
        service.create(
            _request(
                vllm_arguments=[
                    {"name": "enable-auto-tool-choice", "value": "true"},
                    {"name": "tool-call-parser", "value": "hermes"},
                ]
            )
        )
    )

    asyncio.run(service.approve(run.id))

    arguments = saved["configuration"].content["customParameters"]
    assert {item["name"] for item in arguments} >= {"enable-auto-tool-choice", "tool-call-parser"}


def test_planning_uses_deployment_context_length_and_preserves_workload_signals(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    captured = {}

    async def resolve(_cluster_id, _model, facts, **_kwargs):
        captured["facts"] = facts
        return _resolved_facts(
            aic_predictions=(AICCandidatePrediction(mode="agg", tensor_parallel_size=1, replicas=1),)
        )

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    request = _request(
        max_model_len=32768,
        gpu_memory_utilization=0.6,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        vllm_arguments=[{"name": "enforce-eager", "value": "true"}],
    ).model_copy(
        update={
            "planning_facts": PlanningFacts(
                model_weight_gib=8,
                vram_per_gpu_gib=32,
                free_gpu_count=4,
                context_length=4096,
                use_case="long-inputs",
                workload_profile=WorkloadProfile(mean_input_tokens=16384, concurrency=32),
                vllm_arguments=(("enforce-eager", "true"),),
            )
        }
    )
    asyncio.run(service.create(request))

    facts = captured["facts"]
    assert facts.context_length == 32768
    assert facts.gpu_memory_utilization == 0.6
    assert facts.use_case == "long-inputs"
    assert facts.workload_profile is not None
    assert facts.workload_profile.mean_input_tokens == 16384
    assert facts.vllm_arguments == ()


def test_automatic_execution_is_not_enabled(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )

    with pytest.raises(ValueError, match="automatic Agentic execution is not enabled"):
        asyncio.run(service.create(_request(execution_policy={"mode": "automatic"})))


def test_apply_mode_merges_only_validated_historical_candidate_seeds(monkeypatch):
    service = AgenticDeploymentService(historical_seed_mode="apply")
    facts = PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=32, free_gpu_count=2)
    candidates = DeterministicPlanner().candidates(facts)
    monkeypatch.setattr(
        service._historical_seed_retriever,
        "retrieve",
        lambda *_args, **_kwargs: (
            HistoricalCandidateSeed(
                proposal=CandidateProposal(
                    provider_ref="precise-prefix-cache-routing",
                    replicas=1,
                    tensor_parallel_size=1,
                    rationale="Qualified history.",
                ),
                evidence_refs=("benchmark:seed-1",),
            ),
            HistoricalCandidateSeed(
                proposal=CandidateProposal(
                    provider_ref="optimized-baseline",
                    replicas=3,
                    tensor_parallel_size=1,
                    rationale="Exceeds available capacity.",
                ),
                evidence_refs=("benchmark:invalid",),
            ),
        ),
    )

    merged, seed_count = asyncio.run(service._merge_historical_seeds("Qwen/Qwen3-8B", facts, candidates))

    seeded = next(candidate for candidate in merged if candidate.id == "precise-prefix-cache-routing-tp1-r1")
    assert seed_count == 1
    assert "benchmark:seed-1" in seeded.evidence_ids
    assert all(candidate.id != "optimized-baseline-tp1-r3" for candidate in merged)


@pytest.fixture
def live_planning_boundaries(monkeypatch):
    from llm_d_lens.agentic.facts import resolve_retrieval_hardware
    from llm_d_lens.agentic.public_benchmark_record.case_retrieval import InternalCaseOutcome
    from llm_d_lens.agentic.public_benchmark_record.query_contracts import QueryFilters, QueryResponse
    from llm_d_lens.auth.contracts import Principal, RoleBinding

    discoveries, queries, internal_facts = [], [], []

    async def overview(cluster):
        discoveries.append(cluster.id)
        return {
            "hardware": {
                "gpuCount": 4,
                "availableGpuCount": 4,
                "vramBytes": 4 * 80 * 1024**3,
                "accelerators": [{"id": "nvidia", "gpuCount": 4, "models": ["NVIDIA-A100-80GB-PCIe"]}],
            },
            "discovery": len(discoveries),
        }

    class PublicQuery:
        def __init__(self, *, dao):
            self.dao = dao

        def query(self, query, _principal, **_kwargs):
            queries.append((query, self.dao.planning_facts))
            return QueryResponse(
                question=query.question,
                intent="comparison",
                filters=QueryFilters(model=query.filters.model, hardware=query.filters.hardware),
                status="abstained",
                answer="No public matches.",
                evidence=(),
                matched_items=0,
                returned_observations=0,
                truncated=False,
            )

    records = []

    async def internal(_model, _principal, *, facts):
        internal_facts.append(facts)
        return InternalCaseOutcome(status="available", records=tuple(records))

    async def supplementary(*_args):
        return []

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_retrieval_hardware", resolve_retrieval_hardware)
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr(
        "llm_d_lens.agentic.facts.registry.require_cluster", lambda cluster_id: SimpleNamespace(id=cluster_id)
    )
    monkeypatch.setattr("llm_d_lens.agentic.facts.build_overview", overview)
    monkeypatch.setattr("llm_d_lens.agentic.facts._supplementary_evidence", supplementary)
    monkeypatch.setattr(
        "llm_d_lens.agentic.facts.PublicBenchmarkRecordQueryDao",
        lambda: SimpleNamespace(hardware_options=lambda _filters: ("NVIDIA-A100-80GB-PCIe",)),
    )
    monkeypatch.setattr("llm_d_lens.agentic.facts.PublicBenchmarkRecordQueryService", PublicQuery)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_internal_cases", internal)
    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_provider_id", lambda _id: None)
    request = _request()
    request.planning_facts = replace(
        request.planning_facts,
        model_config_dict={"quantization": "bf16"},
        workload_profile=WorkloadProfile(
            mean_input_tokens=1000, p95_input_tokens=1000, mean_output_tokens=200, shared_prefix_ratio=0.25
        ),
    )
    return SimpleNamespace(
        discoveries=discoveries,
        queries=queries,
        internal_facts=internal_facts,
        records=records,
        request=request,
        principal=Principal("admin-user", "admin", bindings=(RoleBinding("admin"),)),
    )


def test_create_refine_share_one_discovery_but_approval_refreshes(live_planning_boundaries, monkeypatch):
    boundary = live_planning_boundaries
    service = AgenticDeploymentService()
    run = asyncio.run(service.create(boundary.request, principal=boundary.principal))
    assert boundary.discoveries == ["cluster-a"]
    assert run.planning_cluster_snapshot["discovery"] == 1
    assert len(boundary.queries) == 1
    for (_, public_facts), internal_facts in zip(boundary.queries, boundary.internal_facts, strict=True):
        assert public_facts.requirements.hardware == internal_facts.requirements.hardware
    for (query, facts), result in zip(boundary.queries, (run,), strict=True):
        models = result.planning_cluster_snapshot["hardware"]["accelerators"][0]["models"]
        assert query.filters.hardware == facts.requirements.hardware.raw == models[0]

    another = asyncio.run(service.create(boundary.request, principal=boundary.principal))
    assert another.planning_cluster_snapshot["discovery"] == 2

    async def unavailable(_cluster):
        boundary.discoveries.append("approval")
        raise ValueError("fresh approval discovery")

    monkeypatch.setattr("llm_d_lens.agentic.facts.build_overview", unavailable)
    with pytest.raises(ValueError, match="fresh approval discovery"):
        asyncio.run(service.approve(run.id))
    assert boundary.discoveries == ["cluster-a", "cluster-a", "approval"]


def test_decision_evidence_includes_selected_ai_raw_samples_once():
    facts = PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=32, free_gpu_count=2)
    candidate = (
        DeterministicPlanner()
        .candidates(facts)[0]
        .model_copy(
            update={
                "evidence_ids": ["benchmark:shared", "benchmark:seed"],
                "historical_benchmarks": [
                    {"benchmark_id": "shared"},
                    {"benchmark_id": "raw"},
                ],
            }
        )
    )

    assert AgenticDeploymentService._decision_evidence_ids(facts, candidate) == [
        "benchmark:shared",
        "benchmark:seed",
        "benchmark:raw",
    ]


def test_create_uses_valid_ai_generated_candidates_without_falling_back(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )

    async def resolve_with_facts(_cluster, _model, facts, **_kwargs):
        return _resolved_facts().model_copy(update={"facts": replace(facts, vram_per_gpu_gib=32, free_gpu_count=4)})

    _mock_two_joint_candidates(monkeypatch)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve_with_facts)

    class Provider:
        settings = OpenAIPlannerSettings(base_url="http://provider", model="generator-model")

        async def recommend(self, facts, candidates, **_kwargs):
            from llm_d_lens.agentic.planner import DeterministicPlanner

            return DeterministicPlanner().decide(facts, candidates), DeterministicPlanner().score(facts, candidates)

    async def generate(*_args, **kwargs):
        from llm_d_lens.agentic.generator import CandidateGenerationResult

        if "structured_search" in kwargs:
            await kwargs["structured_search"]["run"]()

        return CandidateGenerationResult(
            proposals={
                "candidates": [
                    {
                        "provider_ref": "optimized-baseline",
                        "replicas": 1,
                        "tensor_parallel_size": 1,
                        "rationale": "Fits.",
                    },
                    {
                        "provider_ref": "pd-disaggregation",
                        "replicas": 2,
                        "tensor_parallel_size": 2,
                        "prefill_replicas": 2,
                        "prefill_tensor_parallel_size": 2,
                        "rationale": "Too large.",
                    },
                ]
            },
            resolved=_resolved_facts(),
        )

    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_provider_id", lambda _id: Provider())
    monkeypatch.setattr("llm_d_lens.agentic.service.AICandidateGenerator.generate", generate)

    run = asyncio.run(service.create(_request(ai_provider_id="provider-1")))

    assert run.generator == "ai-mcp"
    assert run.generator_model == "generator-model"
    assert run.generator_fallback_reason is None
    assert [proposal["provider_ref"] for proposal in run.generator_candidate_proposals] == [
        "optimized-baseline",
        "pd-disaggregation",
    ]
    assert run.generator_candidate_proposals[1]["rationale"] == "Too large."
    assert run.candidates[0].id.startswith("optimized-baseline-tp1-r1")
    assert len(run.rejected_candidates) == 1
    assert run.rejected_candidates[0].rejection_reasons == ["insufficient free accelerator cards"]


def test_relaxed_candidate_gets_exact_estimate_before_scoring(monkeypatch):
    calls = []

    async def estimated(request):
        calls.append(request)
        return {"mode": "agg", "tp": 2, "replicas": 1, "ttft_ms": 180, "tpot_ms": 22}

    monkeypatch.setattr("llm_d_lens.agentic.service.estimate", estimated)
    facts = replace(_resolved_facts().facts, ttft_slo_ms=30)
    candidate = (
        DeterministicPlanner()
        .candidates(facts)[0]
        .model_copy(
            update={
                "id": "optimized-baseline-tp2-r1",
                "provider_ref": "optimized-baseline",
                "tensor_parallel_size": 2,
                "replicas": 1,
                "required_gpus": 2,
            }
        )
    )
    candidates, enriched = asyncio.run(
        AgenticDeploymentService._estimate_missing_topologies(
            "Qwen/Qwen3-8B",
            [candidate],
            facts,
            [
                {
                    "tool": "search_candidates",
                    "arguments": {
                        "workload": {"isl": 4096, "osl": 256, "ttftMs": 30, "tpotMs": 10},
                        "searchConfig": {"aicSystemName": "h100_sxm", "aicBackendName": "vllm"},
                    },
                }
            ],
        )
    )

    assert calls[0].gpu_count == 2
    assert calls[0].aic_system_name == "h100_sxm"
    assert calls[0].ttft_target_ms is None
    assert calls[0].tpot_target_ms is None
    assert candidates[0].performance_estimate["ttft_ms"] == 180
    assert candidates[0].performance_estimate_source == "aic_estimate"
    assert DeterministicPlanner()._slo_assessment(enriched, candidates[0])[0] == "not_satisfied"
    assert OpenAICompatiblePlanner._candidate_context(enriched, candidates[0])["performance_estimate"] == {
        "ttft_ms": 180,
        "tpot_ms": 22,
        "throughput_tokens_per_sec": None,
    }


def test_missing_aic_predictions_estimate_each_supported_candidate_for_ai_scoring(monkeypatch):
    calls = []

    async def estimated(request):
        calls.append(request)
        return {"ttft_ms": 180 + len(calls), "tpot_ms": 22, "throughput_tokens_per_sec": 1200}

    monkeypatch.setattr("llm_d_lens.agentic.service.estimate", estimated)
    facts = _resolved_facts(free_gpu_count=4).facts
    candidates = DeterministicPlanner().candidates(facts)
    supported = [
        next(candidate for candidate in candidates if candidate.provider_ref == provider_ref)
        for provider_ref in ("optimized-baseline", "pd-disaggregation")
    ]
    enriched_candidates, enriched_facts = asyncio.run(
        AgenticDeploymentService._estimate_missing_topologies(
            "Qwen/Qwen3-8B",
            supported,
            facts,
            [
                {
                    "tool": "search_candidates",
                    "arguments": {
                        "workload": {"isl": 1024, "osl": 256},
                        "searchConfig": {"aicSystemName": "h100_sxm"},
                    },
                }
            ],
        )
    )

    assert len(calls) == len(supported)
    for index, (candidate, request) in enumerate(zip(enriched_candidates, calls, strict=True), start=1):
        assert request.gpu_count == candidate.required_gpus
        assert request.tp == candidate.tensor_parallel_size
        assert request.replicas == candidate.replicas
        if candidate.provider_ref == "pd-disaggregation":
            assert request.prefill_tp == candidate.prefill_tensor_parallel_size
            assert request.prefill_replicas == candidate.prefill_replicas
        context = OpenAICompatiblePlanner._candidate_context(enriched_facts, candidate)
        assert context["performance_estimate_source"] == "aic_estimate"
        assert context["performance_estimate"] == {
            "ttft_ms": 180 + index,
            "tpot_ms": 22,
            "throughput_tokens_per_sec": 1200,
        }


def test_relaxed_candidate_keeps_unknown_performance_when_estimate_fails(monkeypatch):
    from llm_d_lens.estimate_tools.aic.service import AICError

    async def unavailable(_request):
        raise AICError("no matching topology")

    monkeypatch.setattr("llm_d_lens.agentic.service.estimate", unavailable)
    facts = _resolved_facts().facts
    candidate = DeterministicPlanner().candidates(facts)[0]
    candidates, enriched = asyncio.run(
        AgenticDeploymentService._estimate_missing_topologies(
            "Qwen/Qwen3-8B",
            [candidate],
            facts,
            [
                {
                    "tool": "search_candidates",
                    "arguments": {"workload": {}, "searchConfig": {"aicSystemName": "h100_sxm"}},
                }
            ],
        )
    )

    assert candidates[0].performance_estimate is None
    assert enriched.aic_predictions == ()


@pytest.mark.parametrize(
    ("error_message", "reason"),
    [
        ('MCP tool "search_candidates" failed: unavailable', "mcp unavailable"),
        ("AI candidate generation returned too many tool calls in round 1: 5 (limit 4)", "invalid response"),
    ],
)
def test_create_fails_when_ai_generator_mcp_is_unavailable(monkeypatch, error_message, reason):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)

    class Provider:
        settings = OpenAIPlannerSettings(base_url="http://provider", model="generator-model")

        async def recommend(self, facts, candidates, **_kwargs):
            from llm_d_lens.agentic.planner import DeterministicPlanner

            return DeterministicPlanner().decide(facts, candidates), DeterministicPlanner().score(facts, candidates)

    async def generate(*_args, **_kwargs):
        from llm_d_lens.agentic.generator import CandidateGenerationError

        raise CandidateGenerationError(error_message)

    estimate_requests = []

    async def estimated(request):
        estimate_requests.append(request)
        return {"ttft_ms": 150, "tpot_ms": 20, "throughput_tokens_per_sec": 100}

    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_provider_id", lambda _id: Provider())
    monkeypatch.setattr("llm_d_lens.agentic.service.AICandidateGenerator.generate", generate)
    monkeypatch.setattr("llm_d_lens.agentic.service.estimate", estimated)

    with pytest.raises(ValueError, match=rf"candidate generation \({reason}\)"):
        asyncio.run(service.create(_request(ai_provider_id="provider-1")))
    assert estimate_requests == []


def test_missing_requested_provider_fails_agentic_planning(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_provider_id", lambda _id: None)

    with pytest.raises(ValueError, match="requires a configured AI provider"):
        asyncio.run(service.create(_request(ai_provider_id="provider-1")))


def test_generator_provider_http_error_is_not_classified_as_invalid_candidate_response():
    from llm_d_lens.agentic.generator import CandidateGenerationError

    error = CandidateGenerationError(
        "AI candidate generation failed: OpenAI-compatible provider request failed: "
        "Client error '400 Bad Request' for url 'https://api.deepseek.com/v1/chat/completions'"
    )

    assert AgenticDeploymentService._generator_failure_reason(error) == "provider_unavailable"


def test_generator_invalid_initial_tool_batch_is_classified_as_invalid_response():
    from llm_d_lens.agentic.generator import CandidateGenerationError

    error = CandidateGenerationError(
        "AI candidate generation must first call only get_cluster_overview and AIC search_candidates"
    )

    assert AgenticDeploymentService._generator_failure_reason(error) == "invalid_response"


def test_create_requires_a_model_cache_volume(monkeypatch):
    service = AgenticDeploymentService()
    monkeypatch.setattr(
        service,
        "_validate_model_cache",
        _ORIGINAL_VALIDATE_MODEL_CACHE,
    )
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )

    with pytest.raises(ValidationError, match="storage_volume_id"):
        asyncio.run(service.create(_request(storage_volume_id="")))


@pytest.mark.parametrize("cache_status", [None, "downloading"])
def test_planning_defers_model_readiness_until_approval(monkeypatch, cache_status):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry
    from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumePurpose

    service = AgenticDeploymentService()
    monkeypatch.setattr(service, "_validate_model_cache", _ORIGINAL_VALIDATE_MODEL_CACHE)
    monkeypatch.setattr(
        "llm_d_lens.agentic.service.require_active_session",
        lambda session_id: SimpleNamespace(id=session_id, server_id="cluster-a"),
    )
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    monkeypatch.setattr("llm_d_lens.agentic.service.OpenAICompatiblePlanner.from_environment", lambda: None)
    calls = []

    async def get_ready_volume(*_args, **_kwargs):
        return SimpleNamespace(purposes=[StorageVolumePurpose.MODEL_CACHE], kind=StorageVolumeKind.NFS)

    class CacheService:
        async def list(self, **kwargs):
            calls.append(kwargs)
            if cache_status is None:
                return []
            return [
                ModelCacheEntry.model_validate(
                    {
                        "clusterId": "cluster-a",
                        "storageVolumeId": "storage-model-cache",
                        "status": cache_status,
                        "cachePath": "hub/models--Qwen--Qwen3-8B",
                        "source": {"kind": "huggingface", "huggingface": {"repoId": "Qwen/Qwen3-8B"}},
                    }
                )
            ]

    monkeypatch.setattr("llm_d_lens.storage.service.get_ready_volume", get_ready_volume)
    monkeypatch.setattr("llm_d_lens.model_cache.service.default_service", lambda: CacheService())
    run = asyncio.run(service.create(_request()))
    assert run.status == AgenticDeploymentStatus.AWAITING_APPROVAL
    assert calls == []
    with pytest.raises(ValueError, match="selected model is not ready"):
        asyncio.run(service.approve(run.id))
    assert calls == [{"cluster_id": "cluster-a", "storage_volume_id": "storage-model-cache"}]
    assert run.status == AgenticDeploymentStatus.AWAITING_APPROVAL
    assert run.deployment_run_id is None


@pytest.mark.parametrize(
    ("token_source", "expected"),
    [
        (
            {"mode": "existing-secret", "namespace": "models", "name": "hf-token"},
            {"mode": "existing-secret", "sourceNamespace": "models", "sourceName": "hf-token"},
        ),
        # Model Cache ``host`` is best-effort; Deploy ``host`` is not, and
        # mapping it would disable the cluster default Secret fallback.
        ({"mode": "host"}, None),
        ({"mode": "none"}, None),
    ],
    ids=["existing-secret", "host", "none"],
)
def test_validate_model_cache_maps_only_existing_secret_token_source(monkeypatch, token_source, expected):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry
    from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumePurpose

    entry = ModelCacheEntry.model_validate(
        {
            "clusterId": "cluster-a",
            "storageVolumeId": "vol-1",
            "status": "ready",
            "cachePath": "hub/models--Qwen--Qwen3-8B",
            "source": {"kind": "huggingface", "huggingface": {"repoId": "Qwen/Qwen3-8B", "revision": "main"}},
            "tokenSource": token_source,
        }
    )
    volume = SimpleNamespace(purposes=[StorageVolumePurpose.MODEL_CACHE], kind=StorageVolumeKind.NFS)

    async def get_ready_volume(*_args, **_kwargs):
        return volume

    class _CacheService:
        async def list(self, **_kwargs):
            return [entry]

    monkeypatch.setattr("llm_d_lens.storage.service.get_ready_volume", get_ready_volume)
    monkeypatch.setattr("llm_d_lens.model_cache.service.default_service", lambda: _CacheService())

    result = asyncio.run(
        _ORIGINAL_VALIDATE_MODEL_CACHE(
            _request(storage_type="model-cache", storage_volume_id="vol-1"),
            "cluster-a",
        )
    )

    assert (result.model_dump(mode="json", by_alias=True) if result else None) == expected


def test_approve_rejects_a_candidate_when_live_cluster_capacity_has_changed(monkeypatch):
    service = AgenticDeploymentService()
    session = SimpleNamespace(id="a" * 36, server_id="cluster-a")
    monkeypatch.setattr("llm_d_lens.agentic.service.require_active_session", lambda _session_id: session)
    resolved = iter([_resolved_facts(free_gpu_count=4), _resolved_facts(free_gpu_count=0)])

    async def resolve(*_args, **_kwargs):
        return next(resolved)

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    run = asyncio.run(service.create(_request()))

    with pytest.raises(ValueError, match="sufficient free accelerator cards"):
        asyncio.run(service.approve(run.id))


def test_approve_rejects_a_candidate_when_preflight_capacity_validation_fails(monkeypatch):
    service = AgenticDeploymentService()
    session = SimpleNamespace(id="a" * 36, server_id="cluster-a")
    monkeypatch.setattr("llm_d_lens.agentic.service.require_active_session", lambda _session_id: session)

    llama_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "max_position_embeddings": 8192,
        "torch_dtype": "bfloat16",
    }
    # First call: cluster has 80GB VRAM, fits
    normal = _resolved_facts(free_gpu_count=4)
    # Second call (during approve): cluster VRAM drops to 8GB, impossible to fit 20GB weights + activation
    oom_facts = _resolved_facts(free_gpu_count=4)
    oom_facts.facts = replace(
        oom_facts.facts,
        vram_per_gpu_gib=8.0,
        model_name="meta-llama/Llama-3-8B",
        model_config_dict=llama_cfg,
    )

    resolved = iter([normal, oom_facts])

    async def resolve(*_args, **_kwargs):
        return next(resolved)

    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", resolve)
    run = asyncio.run(service.create(_request()))

    with pytest.raises(
        ValueError, match="(fails pre-flight capacity validation|satisfies current resource constraints)"
    ):
        asyncio.run(service.approve(run.id))


def test_explicit_provider_is_a_hard_constraint_without_fallback(monkeypatch):
    service = _shared_service(monkeypatch)
    run = asyncio.run(
        service.create(
            _shared_request(
                workload={"prefillHeavy": True},
                hard_constraints={"maxAccelerators": 2, "providerRef": "optimized-baseline"},
            )
        )
    )
    assert run.selected_candidate.provider_ref == "optimized-baseline"
    candidates = run.candidates + [item.candidate for item in run.excluded_candidates]
    assert all(candidate.provider_ref == "optimized-baseline" for candidate in candidates)
    assert run.recommendation_source == "default_draft"
    with pytest.raises(ValueError, match="No recommendation or default aggregated draft"):
        asyncio.run(
            service.create(
                _shared_request(
                    hard_constraints={"maxAccelerators": 1, "providerRef": "pd-disaggregation"},
                    workload={"prefillHeavy": True},
                )
            )
        )
    with pytest.raises(ValueError, match="Unsupported planning provider"):
        asyncio.run(service.create(_shared_request(hard_constraints={"providerRef": "unregistered-provider"})))


def test_shared_planning_preserves_percentiles_end_to_end_target_and_preference(monkeypatch):
    service = _shared_service(monkeypatch)
    request = _shared_request(
        workload={"inputTokens": 1024, "p95InputTokens": 4096, "outputTokens": 128},
        performance_targets={"e2eMs": 2000},
    ).model_copy(update={"planner_prompt": "Prefer simpler operations."})
    run = asyncio.run(service.create(request))
    assert run.request.planning_facts.workload_profile.mean_input_tokens == 1024
    assert run.request.planning_facts.workload_profile.p95_input_tokens == 4096
    assert run.request.planning_facts.end_to_end_latency_slo_ms == 2000
    assert run.request.planner_prompt == "Prefer simpler operations."
    unknown = asyncio.run(service.create(_shared_request(workload={"inputTokens": 1024})))
    assert unknown.request.planning_facts.workload_profile.p95_input_tokens is None


def test_approve_threads_target_namespace_and_non_admin_node_label_fallback(monkeypatch):
    from llm_d_lens.agentic import router
    from llm_d_lens.agentic.models import AgenticApprovalRequest
    from llm_d_lens.deploy import slice_capacity

    service = AgenticDeploymentService()
    session = SimpleNamespace(id="a" * 36, server_id="cluster-a")
    monkeypatch.setattr("llm_d_lens.agentic.service.require_active_session", lambda _sid: session)
    monkeypatch.setattr("llm_d_lens.agentic.service.resolve_planning_facts", _resolve_facts)
    monkeypatch.setattr(router, "service", service)
    monkeypatch.setattr(router, "current_principal", lambda _req: None)
    monkeypatch.setattr(router, "owner_for_create", lambda _p: "owner-1")

    # list_resources("nodes") returns [] on Non-Admin 403
    async def empty_nodes(*_args, **_kwargs):
        return []

    monkeypatch.setattr("llm_d_lens.agentic.service.list_resources", empty_nodes)

    captured = {}

    async def fake_start_run(deploy_req, *, owner_user_id=None):
        captured["request"] = deploy_req
        captured["owner_user_id"] = owner_user_id
        return SimpleNamespace(id="deploy-run-nonadmin")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", fake_start_run)

    # 1. Prometheus fallback confirms hostname label -> succeeds and threads target_namespace
    async def prom_nodes(_cid):
        return (
            [{"metadata": {"name": "worker-1", "labels": {"kubernetes.io/hostname": "worker-1"}}}],
            [],
            "prometheus",
        )

    monkeypatch.setattr(slice_capacity, "fetch_cluster_nodes_and_pods", prom_nodes)
    run1 = asyncio.run(
        service.create(
            _request(
                placement_replicas="same-node",
                placement_node_label={"key": "kubernetes.io/hostname", "value": "worker-1"},
            )
        )
    )
    approved1 = asyncio.run(
        router.approve_agentic_deployment(
            run1.id,
            request=object(),
            approval=AgenticApprovalRequest(configuration_checksum="unused", namespace="llmd-nonadmin-1"),
        )
    )
    assert approved1.status == AgenticDeploymentStatus.DEPLOYING
    assert captured["request"].provenance["target_namespace"] == "llmd-nonadmin-1"
    assert captured["owner_user_id"] == "owner-1"

    # 2. Prometheus fallback sees hostname mismatch -> rejects with 409
    run2 = asyncio.run(
        service.create(
            _request(
                placement_replicas="same-node",
                placement_node_label={"key": "kubernetes.io/hostname", "value": "missing-worker"},
            )
        )
    )
    with pytest.raises(ValueError, match="selected node label is not present"):
        asyncio.run(service.approve(run2.id, target_namespace="llmd-nonadmin-2"))

    # 3. 403-restricted without Prometheus node inventory -> skips client-side rejection instead of false 409
    async def forbidden_inventory(_cid):
        raise slice_capacity.ClusterInventoryForbiddenError("403 restricted")

    monkeypatch.setattr(slice_capacity, "fetch_cluster_nodes_and_pods", forbidden_inventory)
    run3 = asyncio.run(
        service.create(
            _request(
                placement_replicas="same-node",
                placement_node_label={"key": "team.example.io/pool", "value": "gpu-pool"},
            )
        )
    )
    approved3 = asyncio.run(service.approve(run3.id, target_namespace="llmd-nonadmin-3"))
    assert approved3.status == AgenticDeploymentStatus.DEPLOYING
    assert captured["request"].provenance["target_namespace"] == "llmd-nonadmin-3"

    # 4. 401 ClusterInventoryAuthError and DeploymentClusterAuthError return 401 (never swallowed as 409)
    from fastapi.responses import JSONResponse

    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

    async def unauthorized_inventory(_cid):
        raise slice_capacity.ClusterInventoryAuthError("401 unauthorized kubeconfig")

    monkeypatch.setattr(slice_capacity, "fetch_cluster_nodes_and_pods", unauthorized_inventory)
    run4 = asyncio.run(
        service.create(
            _request(
                placement_replicas="same-node",
                placement_node_label={"key": "kubernetes.io/hostname", "value": "worker-1"},
            )
        )
    )
    resp_inv_401 = asyncio.run(
        router.approve_agentic_deployment(
            run4.id,
            request=object(),
            approval=AgenticApprovalRequest(configuration_checksum="unused", namespace="llmd-auth-1"),
        )
    )
    assert isinstance(resp_inv_401, JSONResponse)
    assert resp_inv_401.status_code == 401
    assert json.loads(resp_inv_401.body)["code"] == "kubeconfig_unauthorized"

    async def start_run_401(*_args, **_kwargs):
        raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")

    monkeypatch.setattr("llm_d_lens.agentic.service.deployment_run_manager.start_run", start_run_401)
    run5 = asyncio.run(service.create(_request()))
    resp_cap_401 = asyncio.run(
        router.approve_agentic_deployment(
            run5.id,
            request=object(),
            approval=AgenticApprovalRequest(configuration_checksum="unused", namespace="llmd-auth-2"),
        )
    )
    assert isinstance(resp_cap_401, JSONResponse)
    assert resp_cap_401.status_code == 401
    assert json.loads(resp_cap_401.body)["code"] == "kubeconfig_unauthorized"


def test_approve_requires_reviewed_source_and_performance_gap_acknowledgment(tmp_path):
    from llm_d_lens.agentic.models import AgenticApprovalRequest, AgenticCandidate, AgenticDeploymentRun
    from llm_d_lens.configuration.plan_models import ConfigurationPlan, DeploymentRequirements

    service = AgenticDeploymentService(snapshot_store=PlanningSnapshotStore(tmp_path / "snapshots"))
    run = AgenticDeploymentRun(
        id="run-gap-1",
        status=AgenticDeploymentStatus.AWAITING_APPROVAL,
        request=_request(),
        selected_candidate=AgenticCandidate(
            id="optimized-baseline-tp1-r1",
            provider_ref="optimized-baseline",
            replicas=1,
            tensor_parallel_size=1,
            required_gpus=1,
            max_model_len=8192,
            gpu_memory_utilization=0.9,
            rationale="Fallback candidate",
        ),
        performance_gaps=["The selected recommendation has not been verified by simulation."],
        configuration_plan=ConfigurationPlan(
            plan_id="plan-gap-1",
            mode="manual",
            requirements=DeploymentRequirements(model="Qwen/Qwen3-8B"),
            configuration={"checksum": "chk-1", "provider_ref": "optimized-baseline", "content": {}},
        ),
    )
    service._runs[run.id] = run

    with pytest.raises(ValueError, match="Review and validate the source configuration"):
        asyncio.run(
            service.approve(
                run.id,
                approval=AgenticApprovalRequest(
                    configuration_checksum="chk-1",
                    acknowledge_performance_gap=True,
                ),
            )
        )

    run.configuration_plan.source_bundle = {"files": [{"name": "deployment.yaml", "content": "kind: Service\n"}]}
    run.configuration_plan.validation = {"status": "resources_checked"}
    run.configuration_plan.endpoints = [{"value": "svc:80"}]

    with pytest.raises(ValueError, match="Explicitly acknowledge the performance gaps"):
        asyncio.run(
            service.approve(
                run.id,
                source_endpoint="svc:80",
                approval=AgenticApprovalRequest(
                    configuration_checksum="chk-1",
                    acknowledge_performance_gap=False,
                ),
            )
        )


def test_joint_search_features_rejects_incompatible_provider_and_features():
    from llm_d_lens.agentic.service import _joint_search_features
    from llm_d_lens.configuration.plan_models import DeploymentRequirements

    req_other_provider = _request(
        planning_mode="manual",
        requirements=DeploymentRequirements(
            model="Qwen/Qwen3-32B",
            hard_constraints={"providerRef": "baseline-vllm"},
        ),
    )
    assert _joint_search_features(req_other_provider) == (False, False)

    req_latency_routing = _request(
        planning_mode="manual",
        requirements=DeploymentRequirements(
            model="Qwen/Qwen3-32B",
            required_features=["predicted_latency_routing"],
        ),
    )
    assert _joint_search_features(req_latency_routing) == (False, False)

    req_streaming = _request(
        planning_mode="manual",
        requirements=DeploymentRequirements(model="Qwen/Qwen3-32B"),
    )
    req_streaming.planning_facts = replace(
        req_streaming.planning_facts,
        streaming_admission={"max_concurrent_requests": 4},
    )
    assert _joint_search_features(req_streaming) == (False, False)


def test_joint_report_candidates_filters_nan_none_and_keeps_best_score():
    from llm_d_lens.agentic.facts import _joint_report_candidates

    config = {
        "engine": {
            "mode": "aggregated",
            "workers": {
                "aggregated": {
                    "parallelism": {"tensor": {"choices": [1]}, "replicas": {"choices": [1]}},
                    "kv_cache": {"block_size": 16},
                }
            },
        },
        "router": {"policy": "round_robin"},
    }
    row_cfg = {
        "engine": {"workers": {"aggregated": {"parallelism": {"tensor": 1, "replicas": 1}, "kv_cache": {}}}},
        "router": {"policy": "round_robin"},
    }
    report = {
        "candidates": [
            {
                "status": "feasible",
                "prediction_config": row_cfg,
                "metrics": {"p95_ttft_ms": float("nan"), "request_throughput_rps": 10.0},
                "used_gpus": 1,
                "score": 10.0,
            },
            {
                "status": "feasible",
                "prediction_config": row_cfg,
                "metrics": {"p95_ttft_ms": 100.0, "request_throughput_rps": 10.0},
                "used_gpus": 1,
                "score": None,
            },
            {
                "status": "feasible",
                "prediction_config": row_cfg,
                "metrics": {"p95_ttft_ms": 100.0, "request_throughput_rps": 10.0},
                "used_gpus": 1,
                "score": 12.0,
            },
            {
                "status": "feasible",
                "prediction_config": row_cfg,
                "metrics": {"p95_ttft_ms": 90.0, "request_throughput_rps": 15.0},
                "used_gpus": 1,
                "score": 18.0,
            },
        ]
    }
    candidates, fallback = _joint_report_candidates(report, config, {1: [1]}, {}, {"p95_ttft_ms": 200.0}, None)
    assert fallback is None
    assert len(candidates) == 1
    assert candidates[0]["optimization_score"] == 18.0


def test_manual_joint_search_rejects_negative_concurrency_and_insufficient_required_offload(monkeypatch):
    from llm_d_lens.agentic.facts import ResolvedPlanningFacts, manual_joint_search

    monkeypatch.setattr("llm_d_lens.agentic.facts._aic_system", lambda _hardware: "h200_sxm")
    facts = PlanningFacts(
        model_weight_gib=16.0,
        vram_per_gpu_gib=80.0,
        free_gpu_count=2,
        cpu_buffer_gib=1.0,
        context_length=4096,
        workload_profile=WorkloadProfile(concurrency=-2),
    )
    resolved = ResolvedPlanningFacts(facts=facts, cluster_snapshot={"hardware": {"gpu_name": "NVIDIA H100"}})
    with pytest.raises(ValueError, match="between 1 and 1024"):
        asyncio.run(
            manual_joint_search(
                resolved,
                "Qwen/Qwen3-32B",
                max_num_seqs=64,
                max_num_batched_tokens=4096,
                provider_ref=None,
            )
        )

    facts_low_cpu = replace(facts, workload_profile=WorkloadProfile(concurrency=4))
    resolved_low_cpu = ResolvedPlanningFacts(
        facts=facts_low_cpu, cluster_snapshot={"hardware": {"gpu_name": "NVIDIA H100"}}
    )
    with pytest.raises(ValueError, match="CPU cache budget"):
        asyncio.run(
            manual_joint_search(
                resolved_low_cpu,
                "Qwen/Qwen3-32B",
                max_num_seqs=64,
                max_num_batched_tokens=4096,
                provider_ref=None,
                require_cpu_offload=True,
            )
        )
