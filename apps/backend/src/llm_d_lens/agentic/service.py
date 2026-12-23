"""Agentic Deploy orchestration using existing Configuration and Deploy services."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from kubernetes.aio.config.config_exception import ConfigException

from llm_d_lens.agentic.public_benchmark_record.case_retrieval import (
    CaseEvidenceBundle,
    InternalCaseOutcome,
    assert_case_access,
    build_case_bundle,
    candidate_evidence_results,
    resolve_internal_cases,
)
from llm_d_lens.ai_providers.client import AIProviderClientError
from llm_d_lens.auth.contracts import Principal
from llm_d_lens.capacity import ValidationParams, evaluate_capacity
from llm_d_lens.cluster.sessions import require_active_session
from llm_d_lens.configuration.decision_engine import (
    PROVIDER_MECHANISMS,
    RUNTIME_MECHANISMS,
    candidate_mechanisms,
    candidate_requirement_errors,
    manual_combinations,
    resolved_plan,
    workload_applicability,
)
from llm_d_lens.configuration.manifest_facts import validate_manifest_facts
from llm_d_lens.configuration.models import ModelSecretConfiguration
from llm_d_lens.configuration.plan_models import DeploymentRequirements, OptimizationDecision
from llm_d_lens.deploy.application import deployment_run_manager
from llm_d_lens.deploy.capabilities import (
    DeploymentAdminSetupRequiredError,
    DeploymentCapabilityUnavailableError,
    DeploymentClusterAuthError,
)
from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest, RuntimeBinding
from llm_d_lens.deploy.providers.hardware_profile import cluster_accelerator, resolve_cluster_vllm_image
from llm_d_lens.deploy.providers.target_node import validate_placement
from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
from llm_d_lens.estimate_tools.aic.models import DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, AICEstimateRequest
from llm_d_lens.estimate_tools.aic.service import AICError, estimate, search_rank_key
from llm_d_lens.estimate_tools.models import BatchResult
from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum, text_checksum
from llm_d_lens.infrastructure.kubernetes import list_resources, run_kubectl

from .benchmark_evidence import BenchmarkRecord
from .configuration import AGENTIC_RUNTIME_BACKEND, build_agentic_configuration
from .facts import (
    JOINT_SEARCH_ID,
    JOINT_TOPOLOGY_FIELDS,
    PlanningEvidence,
    PlanningHardwareSnapshot,
    ResolvedPlanningFacts,
    joint_candidate_rank_key,
    manual_joint_search,
    resolve_planning_facts,
    resolve_public_rag_evidence,
    resolve_retrieval_hardware,
    with_public_rag_evidence,
)
from .generator import AICandidateGenerator, CandidateGenerationError, CandidateProposal, CandidateValidator
from .historical_candidate_seeds import HistoricalCandidateSeedRetriever
from .models import (
    AgenticCandidate,
    AgenticCandidateExclusion,
    AgenticCandidateSelectionRequest,
    AgenticDecisionMetadata,
    AgenticDeploymentCreateRequest,
    AgenticDeploymentRun,
    AgenticDeploymentStatus,
    AgenticExactEvaluationResult,
)
from .performance_evidence import BenchmarkPerformanceEvidence
from .planner import (
    AICCandidatePrediction,
    DeterministicPlanner,
    OpenAICompatiblePlanner,
    OpenAIPlannerError,
    PlannedCandidate,
    PlannerDecision,
    PlanningFacts,
    WorkloadProfile,
    fits_cpu_cache_budget,
    format_candidate_id,
    normalize_planning_facts,
    resolve_workload_signals,
)
from .planning_requirements import Provenance, RuntimeIdentity
from .planning_snapshot import PlanningSnapshotStore

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]
RetrievalContext = tuple[PlanningFacts, PlanningEvidence, InternalCaseOutcome, CaseEvidenceBundle]
MAX_DISPLAYED_PLAN_CANDIDATES = 3


def _structured_performance_gaps(
    request: AgenticDeploymentCreateRequest,
    recommendation_source: str | None,
    generation: dict[str, Any],
    selected: PlannedCandidate,
) -> list[str]:
    """List unmet or unverified performance targets for structured fallback recommendations."""
    requirements = request.requirements
    if requirements is None:
        return []
    gaps: list[str] = []
    has_performance_targets = bool(
        requirements.workload.get("requestRate")
        or requirements.workload.get("concurrency")
        or any(requirements.performance_targets.values())
    )
    if recommendation_source in {"historical", "default_draft"} and has_performance_targets:
        if generation.get("search_failure"):
            gaps.append(str(generation["search_failure"]))
        gaps.append(
            "The selected recommendation has not been verified by simulation for the requested load and latency "
            "targets."
        )
    if selected.slo_status == "not_satisfied":
        gaps.append("The selected topology is predicted to miss at least one requested latency target.")
    return list(dict.fromkeys(gaps))


def _structured_candidate_context(items: list[PlannedCandidate]) -> list[dict[str, Any]]:
    return [
        item.model_dump(
            mode="json",
            include={
                "id",
                "provider_ref",
                "replicas",
                "tensor_parallel_size",
                "prefill_replicas",
                "prefill_tensor_parallel_size",
                "required_gpus",
                "native_cpu_cache_gib",
                "prefix_routing",
                "score",
                "performance_estimate",
            },
        )
        for item in items[:10]
    ]


def _limit_displayed_plan_candidates(
    candidates: list[PlannedCandidate],
    selected_id: str | None,
    selection_candidates: list[PlannedCandidate] | None = None,
) -> tuple[list[PlannedCandidate], list[AgenticCandidateExclusion]]:
    by_id: dict[str, PlannedCandidate] = {}
    for candidate in candidates:
        if candidate.deployable:
            by_id.setdefault(candidate.id, candidate)
    selected = by_id.pop(selected_id, None) if selected_id is not None else None
    if selected is None and selected_id is not None:
        selected = next(
            (
                candidate
                for candidate in selection_candidates or []
                if candidate.id == selected_id and candidate.deployable
            ),
            None,
        )
    if selected is None:
        raise ValueError("The selected candidate is missing from the validated planning results.")

    ordered = [selected, *by_id.values()]
    displayed = ordered[:MAX_DISPLAYED_PLAN_CANDIDATES]
    excluded = [
        AgenticCandidateExclusion(
            candidate=candidate,
            reason=f"Excluded from display because only the top {MAX_DISPLAYED_PLAN_CANDIDATES} plans are shown.",
        )
        for candidate in ordered[MAX_DISPLAYED_PLAN_CANDIDATES:]
    ]
    return displayed, excluded


def exact_evaluation_evidence(artifact_id: str, result: BatchResult) -> AgenticExactEvaluationResult:
    evidence = [
        PlanningEvidence(
            id=f"estimate:{evaluation.tool}:{evaluation.configuration_fingerprint}",
            source=evaluation.tool,
            status=evaluation.status,
            details=evaluation.model_dump(mode="json"),
        )
        for evaluation in result.evaluations
    ]
    warnings = ["Exact estimates are independent tool evidence, not measurements, rankings or deployment approval"]
    if any(item.constraint_assessment == "unknown" for item in result.evaluations):
        warnings.append("Unknown constraints remain unknown; successful execution does not establish feasibility")
    assessments = {item.constraint_assessment for item in result.evaluations if item.status == "succeeded"}
    if {"satisfied", "not_satisfied"} <= assessments:
        warnings.append("Selected tools have conflicting constraint assessments; no winning tool is selected")
    return AgenticExactEvaluationResult(
        configuration_artifact_id=artifact_id,
        result=result,
        evidence=evidence,
        warnings=warnings,
    )


def candidate_validation_message(candidates) -> str:
    valid = [candidate for candidate in candidates if candidate.deployable]
    reasons = sorted(
        {reason for candidate in candidates if not candidate.deployable for reason in candidate.rejection_reasons}
    )
    message = (
        f"Built {len(candidates)} layouts (Guide recipe × replicas × tensor parallelism × routing). "
        f"{len(valid)} fit this cluster; {len(candidates) - len(valid)} were dropped"
    )
    message += f" ({'; '.join(reasons[:3])})." if reasons else "."
    if valid:
        counts: dict[str, int] = {}
        for candidate in valid:
            counts[candidate.provider_ref] = counts.get(candidate.provider_ref, 0) + 1
        message += " Fitting layouts by recipe: " + ", ".join(f"{name} {count}" for name, count in counts.items()) + "."
    return message


_MANUAL_JOINT_PREFIX_CACHE_FEATURES = frozenset({"prefix_cache", "prefix"})
_MANUAL_JOINT_OFFLOAD_FEATURES = frozenset({"external_kv_cache", "cache"})
_MANUAL_JOINT_ROUTING_FEATURES = frozenset({"prefix_routing", "affinity", "index"})


def _joint_feature_description(cpu_offload: bool, prefix_routing: bool) -> str:
    return " and ".join(
        name
        for enabled, name in (
            (cpu_offload, "G2 CPU KV offload (host memory)"),
            (prefix_routing, "Dynamo KV Router"),
        )
        if enabled
    )


def _joint_search_features(request: AgenticDeploymentCreateRequest) -> tuple[bool, bool]:
    requirements = request.requirements
    if requirements is None or request.planning_facts.streaming_admission is not None:
        return False, False
    provider_ref = requirements.hard_constraints.get("providerRef")
    if provider_ref is not None and provider_ref not in {"optimized-baseline", "pd-disaggregation"}:
        return False, False
    if set(requirements.required_features) & {"predicted_latency_routing", "latency"}:
        return False, False
    forbidden = set(requirements.forbidden_features)
    if _MANUAL_JOINT_PREFIX_CACHE_FEATURES.intersection(forbidden):
        return False, False
    return (
        not _MANUAL_JOINT_OFFLOAD_FEATURES.intersection(forbidden),
        not _MANUAL_JOINT_ROUTING_FEATURES.intersection(forbidden),
    )


def _recommendation_identity(candidate: PlannedCandidate) -> tuple:
    return (
        *(getattr(candidate, field) for field in JOINT_TOPOLOGY_FIELDS),
        candidate.native_cpu_cache_gib or 0,
        bool(candidate.prefix_routing),
    )


class AgenticDeploymentService:
    """Retain Agentic orchestration state while delegating infrastructure work."""

    def __init__(
        self,
        historical_seed_mode: str | None = None,
        snapshot_store: PlanningSnapshotStore | None = None,
    ) -> None:
        self._runs: dict[str, AgenticDeploymentRun] = {}
        self._approving: set[str] = set()
        enabled = os.getenv("AGENTIC_BENCHMARK_SEEDS_ENABLED", "false").lower() in {"1", "true", "yes"}
        configured_mode = historical_seed_mode or (
            os.getenv("AGENTIC_HISTORICAL_SEEDS_MODE", "shadow") if enabled else "disabled"
        )
        self._historical_seed_mode = (
            configured_mode if configured_mode in {"disabled", "shadow", "apply"} else "disabled"
        )
        self._historical_seed_retriever = HistoricalCandidateSeedRetriever()
        self._snapshot_store = snapshot_store or PlanningSnapshotStore()

    async def create(
        self,
        request: AgenticDeploymentCreateRequest,
        on_progress: ProgressCallback | None = None,
        *,
        principal_id: str | None = None,
        principal: Principal | None = None,
    ) -> AgenticDeploymentRun:
        profile = request.planning_facts.workload_profile
        if profile and profile.concurrency is not None and profile.request_rate is not None:
            raise ValueError("Both load targets were provided; choose one and clear the other.")
        from llm_d_lens.model_catalog.service import resolve_deployment_model

        request = resolve_deployment_model(request)
        async with asyncio.timeout(request.execution_policy.max_total_duration_minutes * 60):
            return await self._create(request, on_progress, principal_id=principal_id, principal=principal)

    async def _create(
        self,
        request: AgenticDeploymentCreateRequest,
        on_progress: ProgressCallback | None = None,
        *,
        principal_id: str | None = None,
        principal: Principal | None = None,
    ) -> AgenticDeploymentRun:
        profile = request.planning_facts.workload_profile
        if profile and profile.concurrency is not None and profile.request_rate is not None:
            raise ValueError(
                "AIC accepts only one load target: Concurrent requests or Request rate (QPS). "
                "Both were provided; choose one and clear the other because AIC does not support joint load targets."
            )
        resolve_workload_signals(request.planning_facts)
        await self._emit_progress(
            on_progress,
            {
                "phase": "validation",
                "status": "running",
                "message": (
                    "Validating deployment inputs and model cache storage; model readiness is deferred until approval."
                ),
            },
        )
        session = require_active_session(request.cluster_session_id)
        operator_preference = request.planner_prompt
        provider = (
            OpenAICompatiblePlanner.from_provider_id(request.ai_provider_id)
            if request.planning_mode == "agentic"
            else None
        )
        if request.planning_mode == "agentic" and provider is None:
            raise ValueError(
                "Agentic planning requires a configured AI provider. Add one under AI Providers and select it, "
                "or use Manual planning (planning_mode=manual) for rule-based recommendations."
            )
        if request.requirements is not None:
            if request.requirements.model != request.model:
                raise ValueError("Requirements must refer to the selected deployment model.")
            if request.requirements.cluster_id != session.server_id:
                raise ValueError("Requirements must refer to the active deployment cluster.")
            if not 1 <= request.planning_facts.max_candidates <= 10:
                raise ValueError("Candidate limit must be between 1 and 10.")
            requirements = request.requirements
            selected_provider = requirements.hard_constraints.get("providerRef")
            if selected_provider is not None and selected_provider not in PROVIDER_MECHANISMS:
                raise ValueError("Unsupported planning provider: " + selected_provider)
            # Autoscaling is a source Guide add-on composed client-side and checked by the composition request.
            known_mechanisms = set().union(*PROVIDER_MECHANISMS.values()) | RUNTIME_MECHANISMS | {"autoscaling"}
            unknown_mechanisms = (
                set(requirements.required_features) | set(requirements.forbidden_features)
            ) - known_mechanisms
            if unknown_mechanisms:
                raise ValueError("Unsupported capability controls: " + ", ".join(sorted(unknown_mechanisms)))
            if "autoscaling" in requirements.required_features:
                if request.planning_facts.streaming_admission is not None:
                    raise ValueError("Automatic scaling cannot be combined with SLO-aware streaming admission.")
                if "pd_disaggregation" in requirements.required_features or selected_provider == "pd-disaggregation":
                    raise ValueError(
                        "Automatic scaling cannot be combined with Prefill / Decode separation (pd_disaggregation)."
                    )
                if "pd_disaggregation" not in requirements.forbidden_features:
                    requirements = requirements.model_copy(
                        update={"forbidden_features": [*requirements.forbidden_features, "pd_disaggregation"]}
                    )
                    request = request.model_copy(update={"requirements": requirements})
                for api, resource in (("keda.sh/v1alpha1", "scaledobjects"), ("external.metrics.k8s.io/v1beta1", None)):
                    error = (
                        f"Automatic scaling requires access to {api}. Check KEDA installation and cluster permissions."
                    )
                    try:
                        result = await run_kubectl(
                            ["get", "--raw", f"/apis/{api}"], cluster_id=session.server_id, timeout=10
                        )
                        inventory = json.loads(result.stdout) if result.ok else None
                    except (ValueError, OSError, TimeoutError, ConfigException) as exc:
                        raise ValueError(error) from exc
                    if not isinstance(inventory, dict) or inventory.get("groupVersion") != api:
                        raise ValueError(error)
                    if resource and not any(
                        isinstance(item, dict) and item.get("name") == resource
                        for item in inventory.get("resources") or []
                    ):
                        raise ValueError(error)
            if (
                request.planner_prompt
                and request.ai_provider_id
                and provider is not None
                and any(requirements.workload.get(key) is None for key in ("prefixReuse", "prefillHeavy"))
            ):
                await self._emit_progress(
                    on_progress,
                    {
                        "phase": "requirements",
                        "status": "running",
                        "message": "Interpreting the deployment goal.",
                    },
                )
                try:
                    interpreted = await provider.interpret_workload(request.planner_prompt)
                except OpenAIPlannerError as error:
                    raise ValueError(str(error)) from error
                additions = {
                    key: value
                    for key, value in interpreted.items()
                    if value is not None and requirements.workload.get(key) is None
                }
                if additions:
                    requirements = requirements.model_copy(
                        update={
                            "workload": {**requirements.workload, **additions, "interpretationSource": "ai_goal"},
                            "unknowns": [key for key in requirements.unknowns if key not in additions],
                        }
                    )
                    request = request.model_copy(update={"requirements": requirements})
            workload = requirements.workload
            shared_prefix_percent = workload.get("sharedPrefixPercent")
            shared_prefix_ratio = (
                shared_prefix_percent / 100
                if shared_prefix_percent is not None
                else (None if workload.get("prefixReuse") is None else int(workload["prefixReuse"]))
            )
            if workload.get("concurrency") is not None and workload.get("requestRate") is not None:
                raise ValueError("Choose concurrency or request rate, not both.")
            ttft_slo_ms = requirements.performance_targets.get("ttftMs")
            tpot_slo_ms = requirements.performance_targets.get("tpotMs")
            streaming_admission = request.planning_facts.streaming_admission
            request = request.model_copy(
                update={
                    "planner_prompt": request.planner_prompt or f"{requirements.objective} priority.",
                    "planning_facts": replace(
                        request.planning_facts,
                        hardware_capacity_mode="free",
                        custom_gpu_count=None,
                        objective=requirements.objective,
                        max_num_seqs=request.max_num_seqs,
                        cpu_buffer_gib=0,
                        required_cpu_buffer_gib=0,
                        ttft_slo_ms=ttft_slo_ms,
                        tpot_slo_ms=tpot_slo_ms,
                        streaming_admission=streaming_admission,
                        end_to_end_latency_slo_ms=requirements.performance_targets.get("e2eMs"),
                        use_case=(
                            "long-inputs"
                            if workload_applicability(requirements)["pd_disaggregation"] is True
                            else "general-chat"
                        ),
                        shared_prefix_ratio=shared_prefix_ratio or 0,
                        prefill_heavy=workload_applicability(requirements)["pd_disaggregation"] is True,
                        workload_profile=WorkloadProfile(
                            mean_input_tokens=workload.get("inputTokens"),
                            p95_input_tokens=workload.get("p95InputTokens"),
                            mean_output_tokens=workload.get("outputTokens"),
                            concurrency=workload.get("concurrency"),
                            request_rate=workload.get("requestRate"),
                            shared_prefix_ratio=shared_prefix_ratio,
                        ),
                    ),
                }
            )
        if request.execution_policy.mode == "automatic":
            raise ValueError("automatic Agentic execution is not enabled")
        model_secret = await self._validate_model_cache(request, session.server_id, require_model_ready=False)
        await self._emit_progress(
            on_progress,
            {
                "phase": "validation",
                "status": "complete",
                "message": "Deployment inputs and cache storage are valid; model download readiness was not checked.",
            },
        )
        planning_facts = self._planning_only_facts(
            request.planning_facts,
            max_model_len=request.max_model_len,
            gpu_memory_utilization=request.gpu_memory_utilization,
            operator_preference=request.planner_prompt or "",
        )
        hardware_snapshot = PlanningHardwareSnapshot(session.server_id)
        planning_facts, public_rag, internal, cases = await self._retrieval_context(
            session.server_id,
            request.model,
            planning_facts,
            principal,
            on_progress,
            hardware_snapshot=hardware_snapshot,
        )
        run_id = str(uuid4())
        structured_request = (
            request
            if request.requirements is not None
            else request.model_copy(update={"requirements": DeploymentRequirements(model=request.model)})
        )
        with self._snapshot_store.capture_requests(run_id, "generator") as generator_requests:
            candidates, generation, resolved, recommendation_source = await self._generate_structured(
                structured_request,
                provider,
                session.server_id,
                planning_facts,
                operator_preference,
                list(internal.records),
                hardware_snapshot,
                on_progress,
                principal_id,
                run_id,
            )
            resolved = with_public_rag_evidence(resolved, public_rag)
            resolved = self._with_cases(resolved, planning_facts, cases)
        if provider is not None and generation["fallback_reason"]:
            raise ValueError(self._ai_failure_message("candidate generation", generation["fallback_reason"]))
        joint_search = recommendation_source == "joint_search"
        rejected_candidates = [candidate for candidate in candidates if not candidate.deployable]
        validation_message = candidate_validation_message(candidates)
        if joint_search:
            validation_message += " Candidates come from joint simulation; llm-d deployment SLA is not verified."
        await self._emit_progress(
            on_progress,
            {
                "phase": "candidate_validation",
                "status": "complete",
                "message": validation_message,
            },
        )
        planner_name = "deterministic"
        planner_fallback_reason: str | None = None
        planner_model: str | None = None
        ranked = [item for item in candidates if item.deployable]
        if not ranked:
            raise ValueError("No candidate meets the deployment requirements: " + validation_message)
        decision_facts = resolved.facts
        selected_candidates = ranked
        with self._snapshot_store.capture_requests(run_id, "planner") as planner_requests:
            decision, scored_candidates = await self._score_structured(
                decision_facts,
                ranked,
                recommendation_source,
                generation,
                provider,
                operator_preference,
                on_progress,
            )
        if not scored_candidates:
            raise ValueError("No candidate was returned after recommendation scoring.")
        scoring_source = "aisimulate" if recommendation_source.endswith("_search") else recommendation_source
        if provider is not None and scored_candidates[0].score_source == "openai-compatible":
            planner_name = scoring_source = "openai-compatible"
            planner_model = provider.settings.model
        ranking_event = {
            "phase": "joint_ranking" if joint_search else "recommendation_ranking",
            "status": "complete",
            "source": scoring_source,
            "ranking": [
                {"rank": rank, "candidate_id": item.id} for rank, item in enumerate(scored_candidates, start=1)
            ],
        }
        await self._emit_progress(
            on_progress,
            {
                "phase": "scoring",
                "status": "complete",
                "message": decision.rationale,
            },
        )
        scored_candidate_count = len(scored_candidates)
        scored_candidates, excluded_candidates = _limit_displayed_plan_candidates(
            scored_candidates,
            decision.candidate_id,
            selected_candidates,
        )
        decision = decision.model_copy(update={"fallback_candidate_ids": [item.id for item in scored_candidates[1:]]})
        selected = scored_candidates[0]
        candidate = self._agentic_candidate(selected)
        if (
            request.requirements is not None
            and request.planning_mode == "manual"
            and not joint_search
            and selected.max_concurrent_requests is not None
        ):
            profile = request.planning_facts.workload_profile
            tokens = (
                ((profile.p95_input_tokens or profile.mean_input_tokens or 0) + (profile.mean_output_tokens or 0))
                if profile
                else 0
            )
            # Concurrency is sized for full-context requests; without a declared size vLLM admits by free KV.
            if tokens:
                cap = int(selected.max_concurrent_requests * request.max_model_len / min(tokens, request.max_model_len))
                request = request.model_copy(update={"max_num_seqs": min(request.max_num_seqs, max(1, cap))})
        metadata = self._decision_metadata(planner_name, planner_model, scored_candidate_count)
        if recommendation_source is not None:
            metadata = metadata.model_copy(
                update={
                    "selection_method": decision.rationale,
                    "score_method": {
                        "joint_search": "Joint simulation is not an llm-d measurement or deployment SLA.",
                        "non_joint_search": "Non-joint simulation is not a deployment SLA.",
                        "historical": "Historical evidence is not a deployment SLA.",
                        "default_draft": "No recommendation score was assigned.",
                    }[recommendation_source],
                }
            )
        performance_gaps = _structured_performance_gaps(request, recommendation_source, generation, selected)
        run = AgenticDeploymentRun(
            id=run_id,
            status=AgenticDeploymentStatus.AWAITING_APPROVAL,
            request=request,
            selected_candidate=candidate,
            recommendation_source=recommendation_source,
            model_secret=model_secret or ModelSecretConfiguration(),
            candidates=scored_candidates,
            candidate_evidence=candidate_evidence_results(scored_candidates, cases, decision_facts),
            decision=decision,
            performance_gaps=performance_gaps,
            planning_evidence=resolved.evidence,
            decision_evidence_ids=self._decision_evidence_ids(decision_facts, selected, decision),
            decision_metadata=metadata,
            planning_cluster_snapshot=resolved.cluster_snapshot,
            generator=generation["name"],
            generator_model=generation["model"],
            generator_fallback_reason=generation["fallback_reason"],
            generator_fallback_detail=generation["fallback_detail"],
            generator_tool_trace=generation["tool_trace"],
            generator_requests=generator_requests,
            planner_requests=planner_requests,
            planning_trace=self._planning_trace(
                request,
                planning_facts,
                resolved,
                generation,
                candidates,
                ranking_event,
                scored_candidates,
                decision,
                scoring_source,
                planner_fallback_reason,
            ),
            generator_candidate_proposals=generation["candidate_proposals"],
            rejected_candidates=list(
                {item.id: item for item in [*generation["rejected"], *rejected_candidates]}.values()
            ),
            excluded_candidates=excluded_candidates,
            planner=planner_name,
            planner_fallback_reason=planner_fallback_reason,
        )
        assert_case_access(planning_facts.configuration_cases, principal, check_public_sources=True)
        if request.requirements is not None:
            self._refresh_configuration_plan(run)
        snapshot = self._snapshot_store.save(run, decision_facts, event="created")
        run.planning_snapshot_id = snapshot.snapshot_id
        run.planning_snapshot_path = snapshot.relative_path
        self._runs[run.id] = run
        logger.info(
            "Agentic plan %s: generator=%s planner=%s candidates=%d selected=%s fallback=%s",
            run.id,
            run.generator,
            run.planner,
            len(candidates),
            decision.candidate_id,
            run.planner_fallback_reason or run.generator_fallback_reason,
        )
        return run

    @staticmethod
    def _planning_trace(
        request,
        planning_facts,
        resolved,
        generation,
        candidates,
        ranking_event,
        scored_candidates,
        decision,
        scoring_source,
        planner_fallback_reason,
    ) -> list[dict[str, Any]]:
        profile = request.planning_facts.workload_profile
        return [
            {
                "phase": "input",
                "status": "complete",
                "model": request.model,
                "requested_workload": asdict(profile) if profile else None,
                "requested_ttft_slo_ms": request.planning_facts.ttft_slo_ms,
                "requested_tpot_slo_ms": request.planning_facts.tpot_slo_ms,
                "effective_context_length": planning_facts.context_length,
            },
            *resolved.trace,
            {
                "phase": "generation",
                "status": "complete",
                "source": generation["name"],
                "fallback_reason": generation["fallback_reason"],
                "fallback_detail": generation["fallback_detail"],
                "proposed_count": len(generation["candidate_proposals"]),
                **(
                    {"matching_proposal_candidate_ids": generation["matching_proposal_candidate_ids"]}
                    if "matching_proposal_candidate_ids" in generation
                    else {}
                ),
                "tool_calls": [{"tool": item["tool"], "status": item["status"]} for item in generation["tool_trace"]],
            },
            {
                "phase": "candidate_validation",
                "status": "complete",
                "candidates": [
                    {
                        "id": item.id,
                        "deployable": item.deployable,
                        "required_gpus": item.required_gpus,
                        "rejection_reasons": item.rejection_reasons,
                    }
                    for item in [*candidates, *generation["rejected"]]
                ],
            },
            ranking_event,
            {
                "phase": "scoring",
                "status": "complete",
                "source": scoring_source,
                "fallback_reason": planner_fallback_reason,
                "candidates": [
                    {
                        "id": item.id,
                        "score": item.score,
                        "score_source": item.score_source,
                        "slo_status": item.slo_status,
                    }
                    for item in scored_candidates
                ],
            },
            {
                "phase": "selection",
                "status": "complete",
                "candidate_id": decision.candidate_id,
                "action": decision.action,
                "fallback_candidate_ids": decision.fallback_candidate_ids,
                "unmet_constraints": decision.unmet_constraints,
            },
        ]

    @staticmethod
    async def _emit_progress(callback: ProgressCallback | None, event: dict[str, Any]) -> None:
        logger.info("Agentic planning phase=%s status=%s %s", event["phase"], event["status"], event.get("message", ""))
        if callback is not None:
            await callback(event)

    @staticmethod
    async def _validate_model_cache(
        request: AgenticDeploymentCreateRequest,
        cluster_id: str,
        *,
        require_model_ready: bool = True,
    ) -> ModelSecretConfiguration | None:
        """Validate storage, optionally requiring ready model files and credentials.

        Planning only needs a valid storage destination. Approval checks model
        readiness and resolves the current token source before deployment.
        """
        if request.storage_type != "model-cache" or not request.storage_volume_id:
            raise ValueError("Agentic deployment requires a model cache storage volume")
        from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumePurpose
        from llm_d_lens.storage.service import get_ready_volume

        volume = await get_ready_volume(request.storage_volume_id, cluster_id=cluster_id)
        if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
            raise ValueError("selected storage volume is not designated for model cache use")
        if volume.kind == StorageVolumeKind.DYNAMIC_PVC:
            raise ValueError("model-cache storage for deployments cannot use dynamic-pvc volumes")
        if not require_model_ready:
            return None
        from llm_d_lens.deploy.router import _ready_model_cache_entry
        from llm_d_lens.model_cache.service import default_service as model_cache_service

        entries = await model_cache_service().list(
            cluster_id=cluster_id,
            storage_volume_id=request.storage_volume_id,
        )
        entry = _ready_model_cache_entry(entries, request.model, request.model_revision)
        if entry is None:
            raise ValueError("selected model is not ready in the selected model cache storage")
        # Select the exact entry already accepted by the readiness check and
        # preserve its token source.  The old path validated the files but
        # discarded these credentials before building the deployment.
        token_source = entry.token_source
        # Translate Model Cache's token contract into Configuration's contract
        # at this boundary so downstream deployment code remains provider
        # agnostic and uses the same policy as manually authored deployments.
        # Only ``existing-secret`` is a concrete, verifiable source.  Model
        # Cache's ``host`` mode is best-effort (a missing token file is a
        # no-op), whereas Deploy's ``host`` mode is either mandatory or skipped
        # for mounted model caches; mapping it would also disable the cluster
        # default Secret fallback.  Leave it unset so that fallback applies.
        if token_source.mode.value == "existing-secret":
            return ModelSecretConfiguration(
                mode="existing-secret",
                sourceNamespace=token_source.namespace,
                sourceName=token_source.name,
            )
        return None

    @staticmethod
    def _decision_evidence_ids(facts, candidate, decision=None) -> list[str]:
        evidence_ids = [
            evidence_id for evidence_id in facts.evidence_ids if evidence_id.startswith("cluster-overview:")
        ]
        if DeterministicPlanner._aic_prediction(facts, candidate) is not None:
            evidence_ids.append("aic:search")
        evidence_ids.extend(candidate.evidence_ids)
        evidence_ids.extend(f"benchmark:{sample['benchmark_id']}" for sample in candidate.historical_benchmarks)
        if decision is not None:
            evidence_ids.extend(decision.evidence_ids)
        if any(reference.startswith("public-rag:") for reference in evidence_ids):
            evidence_ids.append("public-rag:query")
        return list(dict.fromkeys(evidence_ids))

    @staticmethod
    def _decision_metadata(
        planner_name: str,
        planner_model: str | None,
        candidate_count: int,
    ) -> AgenticDecisionMetadata:
        if planner_name == "openai-compatible":
            return AgenticDecisionMetadata(
                planner="openai-compatible",
                planner_model=planner_model,
                selection_method=(
                    f"The configured model selected and scored {candidate_count} Prism-validated candidate(s); "
                    "the highest score is selected and deterministic rank breaks ties."
                ),
                score_method=(
                    "Relative model rank normalized so the selected candidate is 100%; "
                    "it is not confidence or a benchmark measurement."
                ),
            )
        return AgenticDecisionMetadata(
            planner="deterministic",
            selection_method=(
                "Prism applies live resource constraints and operator preference first, uses exact AIC predictions "
                "only within supported aggregated or disaggregated topologies, and treats missing AIC data for other "
                "guides as neutral."
            ),
            score_method=(
                "Relative rank among validated candidates, normalized to 0% to 100%; it is not a benchmark measurement."
            ),
        )

    @staticmethod
    def _ai_failure_message(stage: str, reason: str) -> str:
        return (
            f"AI planning failed during {stage} ({reason.replace('_', ' ')}). Agentic planning does not fall back "
            "to rules; retry, check the AI provider, or use Manual planning."
        )

    @staticmethod
    def _planner_failure_reason(error: Exception) -> str:
        if "context" in str(error).lower() and ("budget" in str(error).lower() or "window" in str(error).lower()):
            return "context_budget_exceeded"
        if isinstance(error, (TypeError, ValueError, OpenAIPlannerError)):
            return "invalid_response"
        if isinstance(error, TimeoutError):
            return "timeout"
        if isinstance(error, AIProviderClientError):
            return "transport"
        return "unavailable"

    @staticmethod
    def _generator_failure_reason(error: CandidateGenerationError) -> str:
        message = str(error).lower()
        if "context" in message and ("budget" in message or "window" in message):
            return "context_budget_exceeded"
        if "mcp tool" in message:
            return "mcp_unavailable"
        if any(
            fragment in message
            for fragment in (
                "invalid response",
                "no tool calls",
                "tool-round limit",
                "too many tool calls",
                "wrong cluster",
                "tool-result budget",
                "mixed submission",
                "must first call only",
            )
        ):
            return "invalid_response"
        return "provider_unavailable"

    @staticmethod
    def _eligible_structured(candidates, requirements):
        return [item for item in candidates if item.deployable and not candidate_requirement_errors(requirements, item)]

    async def _generate_structured(
        self,
        request,
        provider,
        cluster_id,
        facts,
        preference,
        records,
        hardware_snapshot,
        on_progress,
        principal_id,
        run_id,
    ):
        requirements = request.requirements
        assert requirements is not None
        cpu_offload, prefix_routing = _joint_search_features(request)
        joint = cpu_offload or prefix_routing
        budget = requirements.hard_constraints.get("maxAccelerators")
        generation = {
            "name": "deterministic",
            "model": None,
            "fallback_reason": None,
            "fallback_detail": None,
            "tool_trace": [],
            "candidate_proposals": [],
            "rejected": [],
        }
        resolved = await resolve_planning_facts(
            cluster_id, request.model, facts, hardware_snapshot=hardware_snapshot, include_supplementary_evidence=False
        )
        if budget is not None:
            resolved.facts = replace(resolved.facts, free_gpu_count=min(budget, resolved.facts.free_gpu_count))

        def historical_candidates():
            return self._historical_seed_retriever.recommendations(
                request.model, resolved.facts, requirements, records=records
            )

        history = historical_candidates() if provider is not None else []
        searched = []
        search_failure = None
        search_attempted = False
        search_returned_candidates = 0

        async def run_search():
            nonlocal resolved, searched, search_failure, search_attempted, search_returned_candidates
            search_attempted = True
            try:
                await self._emit_progress(
                    on_progress,
                    {
                        "phase": "generation",
                        "status": "running",
                        "progress_key": "manual_joint_search_generation" if joint else "topology_search_generation",
                        "message": (
                            f"Joint search is comparing {_joint_feature_description(cpu_offload, prefix_routing)}."
                            if joint
                            else "Searching aggregated and P/D topologies without offload or prefix routing."
                        ),
                    },
                )
                if joint:
                    options, details, resolved = await self._generate_manual_joint(
                        request, resolved, allow_cpu_offload=cpu_offload, allow_prefix_routing=prefix_routing
                    )
                else:
                    options, details, resolved = await self._generate_non_joint(request, resolved)
                generation.update(details)
                search_returned_candidates = len(options)
                searched = self._eligible_structured(options, requirements)
                if not searched:
                    raise ValueError("No search result passed the deployment requirements.")
            except (ValueError, AICError, TimeoutError) as error:
                logger.info("Structured recommendation search did not return usable candidates: %s", error)
                search_failure = str(error)
            await self._emit_progress(
                on_progress,
                {
                    "phase": "generation",
                    "status": "complete" if searched else "fallback",
                    "progress_key": "manual_joint_search_generation" if joint else "topology_search_generation",
                    "message": (
                        f"Joint search compared {_joint_feature_description(cpu_offload, prefix_routing)}. "
                        f"{len(searched)} simulated topology candidate(s) passed initial cluster validation."
                        if joint and searched
                        else f"Search returned {len(searched)} validated candidate(s)."
                        if searched
                        else f"Search unavailable; considering historical evidence. {search_failure}"
                    ),
                },
            )
            return {
                "status": "available" if searched else "unavailable",
                "candidates": _structured_candidate_context(searched),
            }

        if provider is None:
            await run_search()
        else:
            try:
                result = await AICandidateGenerator(provider.settings, principal_id=principal_id).generate(
                    cluster_id,
                    request.model,
                    resolved.facts,
                    preference,
                    on_progress=on_progress,
                    hardware_snapshot=hardware_snapshot,
                    structured_search={
                        "mode": "joint" if joint else "non_joint",
                        "requirements": requirements.model_dump(mode="json"),
                        "historical_candidates": _structured_candidate_context(history),
                        "run": run_search,
                    },
                )
            except CandidateGenerationError as error:
                reason = self._generator_failure_reason(error)
                raise ValueError(self._ai_failure_message("candidate generation", reason)) from error
            validation = CandidateValidator().validate(resolved.facts, result.proposals.candidates)
            generated = self._eligible_structured(validation.accepted, requirements)
            generation.update(
                name="ai-mcp",
                model=provider.settings.model,
                tool_trace=result.proposals.tool_trace,
                candidate_proposals=[proposal.model_dump() for proposal in result.proposals.candidates],
                rejected=[*generation["rejected"], *validation.rejected],
            )
            # Proposals can corroborate an exact configuration, but cannot attach new evidence to it.
            proposed = {_recommendation_identity(item) for item in generated}
            generation["matching_proposal_candidate_ids"] = [
                item.id for item in searched or history if _recommendation_identity(item) in proposed
            ]
        if searched:
            return searched, generation, resolved, "joint_search" if joint else "non_joint_search"
        generation["search_failure"] = search_failure
        if provider is None:
            history = historical_candidates()
        if history:
            if provider is not None:
                history, resolved = await self._estimate_historical_recommendations(request, history, resolved)
            return history, generation, resolved, "historical"
        if provider is not None:
            logger.warning(
                "event=agentic_recommendation_unavailable run_id=%s search_mode=%s search_attempted=%s "
                "search_failure=%s search_returned_candidates=%d validated_search_candidates=%d "
                "qualified_historical_candidates=%d ai_generated_proposals=%d ai_eligible_proposals=%d "
                "ai_rejected_proposals=%d matching_proposal_candidates=%d",
                run_id,
                "joint" if joint else "non_joint",
                search_attempted,
                search_failure,
                search_returned_candidates,
                len(searched),
                len(history),
                len(result.proposals.candidates),
                len(generated),
                len(validation.rejected),
                len(generation["matching_proposal_candidate_ids"]),
            )
        defaults = self._eligible_structured(
            manual_combinations(
                [
                    item
                    for item in DeterministicPlanner().candidates(resolved.facts)
                    if item.provider_ref == "optimized-baseline"
                ],
                resolved.facts,
                requirements,
            ),
            requirements,
        )
        if not defaults:
            raise ValueError("No recommendation or default aggregated draft satisfies the hard constraints.")
        draft = min(defaults, key=lambda item: (item.required_gpus, -len(candidate_mechanisms(item)), item.id))
        return [draft], generation, resolved, "default_draft"

    @staticmethod
    async def _generate_non_joint(request, resolved):
        from .facts import _aic_predictions, _supplementary_evidence

        hardware = resolved.cluster_snapshot.get("hardware") or {}
        evidence = await _supplementary_evidence(request.model, resolved.facts, resolved.facts.free_gpu_count, hardware)
        search = next((item for item in evidence if item.id == "aic:search" and item.status == "available"), None)
        if search is None:
            raise ValueError("No non-joint AISimulate search ranking is available.")
        configs = search.details["configs"]
        rows = [(row, predictions[0]) for row in configs if (predictions := _aic_predictions([row]))]
        proposals = [
            CandidateProposal(
                provider_ref="pd-disaggregation" if item.mode == "disagg" else "optimized-baseline",
                replicas=item.replicas,
                tensor_parallel_size=item.tensor_parallel_size,
                prefill_replicas=item.prefill_replicas,
                prefill_tensor_parallel_size=item.prefill_tensor_parallel_size,
                rationale="Non-joint AISimulate search result.",
                evidence_ids=["aic:search"],
            )
            for _, item in rows
        ]
        facts = replace(
            resolved.facts,
            aic_predictions=tuple(item for _, item in rows),
            evidence_ids=(*resolved.facts.evidence_ids, "aic:search"),
        )
        validator = CandidateValidator()
        validated = validator.validate(facts, proposals)
        priorities = {}
        profile = facts.workload_profile
        has_load = bool(profile and (profile.concurrency or profile.request_rate))
        for (row, _), proposal in zip(rows, proposals, strict=True):
            priorities.setdefault(
                validator._candidate_id(proposal),
                search_rank_key(row, has_load=has_load),
            )
        ranked = sorted(
            validated.accepted,
            key=lambda item: (priorities[item.id], -len(candidate_mechanisms(item)), item.required_gpus),
        )
        return (
            [item.model_copy(update={"prefix_routing": False}) for item in ranked],
            {"candidate_proposals": [item.model_dump() for item in proposals], "rejected": validated.rejected},
            resolved.model_copy(update={"facts": facts, "evidence": [*resolved.evidence, *evidence]}),
        )

    async def _estimate_historical_recommendations(self, request, history, resolved):
        from .facts import _aic_system

        objective = request.requirements.objective
        if objective in {"cost", "reliability"}:
            return sorted(history, key=lambda item: item.required_gpus), resolved
        try:
            system = _aic_system(resolved.cluster_snapshot.get("hardware") or {})
        except ValueError as error:
            logger.info("Historical topology estimate skipped: %s", error)
            return history, resolved
        # The regular estimate is topology-only; never transfer it to an offload or cache-routing variant.
        eligible = [
            item
            for item in history
            if not item.native_cpu_cache_gib
            and not item.prefix_routing
            and item.provider_ref in {"optimized-baseline", "pd-disaggregation"}
        ][:3]
        estimated, facts = await self._estimate_missing_topologies(
            request.model, eligible, resolved.facts, [], aic_system_name=system
        )
        by_id = {item.id: item for item in estimated}
        candidates = [by_id.get(item.id, item) for item in history]

        def rank(item):
            estimate_result = item.performance_estimate or {}
            if objective == "latency":
                metric = estimate_result.get("e2e_ms")
            else:
                throughput = estimate_result.get("throughput_tokens_per_sec")
                metric = (
                    None if throughput is None else -throughput / (item.required_gpus if objective == "balanced" else 1)
                )
            return metric is None, metric if metric is not None else 0, -(item.score or 0)

        return sorted(candidates, key=rank), resolved.model_copy(update={"facts": facts})

    @staticmethod
    async def _score_structured(facts, ranked, source, generation, provider, preference, on_progress):
        if source == "joint_search":
            description = (
                f"AISimulate ranked feasible joint candidates for {generation['optimization_target']}. "
                "llm-d deployment SLA is not verified."
            )
        else:
            description = {
                "non_joint_search": "AISimulate ranked feasible non-joint candidates. Deployment SLA is not verified.",
                "historical": (
                    "No usable search ranking. Ranked compatible historical evidence; "
                    "current performance is unverified."
                ),
                "default_draft": "No recommendation is available. Showing a minimum aggregated draft for review.",
            }[source]
        if source in {"joint_search", "non_joint_search"}:
            ranked = [
                item.model_copy(update={"score": 1 - index / len(ranked), "score_source": "aisimulate"})
                for index, item in enumerate(ranked)
            ]
        if source != "default_draft" and provider is not None and preference:
            try:
                return await provider.recommend(
                    facts,
                    ranked,
                    operator_prompt=preference,
                    on_progress=on_progress,
                    ranked_context=description,
                )
            except OpenAIPlannerError as error:
                raise ValueError("AI could not rank the validated recommendations.") from error
        selected = ranked[0]
        return PlannerDecision(
            action="cannot_satisfy" if source == "default_draft" else "select_candidate",
            candidate_id=selected.id,
            confidence=0 if source == "default_draft" else 0.7,
            rationale=description,
            evidence_ids=selected.evidence_ids,
            slo_status=selected.slo_status,
            slo_confidence=selected.slo_confidence,
        ), ranked

    @staticmethod
    async def _generate_manual_joint(
        request: AgenticDeploymentCreateRequest,
        resolved: ResolvedPlanningFacts,
        *,
        allow_cpu_offload: bool,
        allow_prefix_routing: bool,
    ) -> tuple[list[PlannedCandidate], dict[str, Any], ResolvedPlanningFacts]:
        requirement = request.requirements
        if requirement is None:
            raise ValueError("Joint recommendation requires structured deployment requirements.")
        provider_ref = requirement.hard_constraints.get("providerRef")
        if "pd_disaggregation" in requirement.forbidden_features or "transfer" in requirement.forbidden_features:
            if provider_ref == "pd-disaggregation":
                raise ValueError("Joint recommendation cannot use a forbidden P/D topology.")
            provider_ref = provider_ref or "optimized-baseline"
        if set(requirement.required_features) & {"pd_disaggregation", "transfer"}:
            if provider_ref and provider_ref != "pd-disaggregation":
                raise ValueError("Joint recommendation requires P/D, but the selected provider does not use it.")
            provider_ref = "pd-disaggregation"
        evidence = await manual_joint_search(
            resolved,
            request.model,
            max_num_seqs=request.max_num_seqs,
            max_num_batched_tokens=request.max_num_batched_tokens,
            provider_ref=provider_ref,
            allow_cpu_offload=allow_cpu_offload,
            allow_prefix_routing=allow_prefix_routing,
            require_cpu_offload=bool(set(requirement.required_features) & _MANUAL_JOINT_OFFLOAD_FEATURES),
        )
        optimization_target = evidence.details["optimization_target"]
        facts = replace(resolved.facts, evidence_ids=(*resolved.facts.evidence_ids, JOINT_SEARCH_ID))
        resolved = resolved.model_copy(
            update={
                "evidence": [*resolved.evidence, evidence],
                "facts": facts,
                "trace": [
                    *(item for item in resolved.trace if item["phase"] != "aic"),
                    {
                        "phase": "aic",
                        "status": "complete",
                        "evidence_id": JOINT_SEARCH_ID,
                        "router": "round_robin or kv_router" if allow_prefix_routing else "round_robin",
                        "host_offload": "optional G2" if evidence.details["feature_search"]["cpu_kv_offload"] else None,
                        "feature_search": evidence.details["feature_search"],
                        "search_target": optimization_target,
                    },
                ],
            }
        )
        rows = evidence.details["candidates"]
        unique_topologies = dict.fromkeys(tuple(row[key] for key in JOINT_TOPOLOGY_FIELDS) for row in rows)
        proposals = [
            CandidateProposal(
                **dict(zip(JOINT_TOPOLOGY_FIELDS, topology, strict=True)),
                rationale="AISimulate Dynamo joint topology recommendation.",
                evidence_ids=[JOINT_SEARCH_ID],
            )
            for topology in unique_topologies
        ]
        validated = CandidateValidator().validate(facts, proposals)
        accepted = {tuple(getattr(item, key) for key in JOINT_TOPOLOGY_FIELDS): item for item in validated.accepted}
        # Reuse topology validation across feature variants without changing simulator rank.
        candidates = []
        for row in sorted(rows, key=joint_candidate_rank_key):
            item = accepted.get(tuple(row[key] for key in JOINT_TOPOLOGY_FIELDS))
            if item is None:
                continue
            cache_gib, prefix_routing = row["cache_gib"], row["prefix_routing"]
            candidates.append(
                item.model_copy(
                    update={
                        "id": format_candidate_id(
                            item.id,
                            native_cpu_cache_gib=cache_gib,
                            prefix_routing=prefix_routing,
                        ),
                        "native_cpu_cache_gib": cache_gib,
                        "prefix_routing": prefix_routing,
                    }
                )
            )
        if not candidates:
            reasons = sorted({reason for item in validated.rejected for reason in item.rejection_reasons})
            raise ValueError("No joint recommendation passes cluster validation: " + "; ".join(reasons))
        return (
            candidates,
            {
                "name": "deterministic",
                "model": None,
                "fallback_reason": None,
                "fallback_detail": None,
                "tool_trace": [],
                "candidate_proposals": [proposal.model_dump() for proposal in proposals],
                "rejected": validated.rejected,
                "optimization_target": optimization_target,
                "feature_search": evidence.details["feature_search"],
            },
            resolved,
        )

    async def _merge_historical_seeds(
        self, model: str, facts, candidates: list, *, on_progress=None, records: list[BenchmarkRecord] | None = None
    ) -> tuple[list, int]:
        if self._historical_seed_mode == "disabled":
            return candidates, 0
        seeds = self._historical_seed_retriever.retrieve(model, facts, records=records if records is not None else [])
        validated_seeds: list = []
        for seed in seeds:
            validation = CandidateValidator().validate(facts, [seed.proposal])
            for candidate in validation.accepted:
                validated_seeds.append(
                    candidate.model_copy(
                        update={
                            "evidence_ids": list(dict.fromkeys([*candidate.evidence_ids, *seed.evidence_refs])),
                        }
                    )
                )
        await self._emit_progress(
            on_progress,
            {
                "phase": "generation",
                "status": "complete" if self._historical_seed_mode == "apply" else "shadow",
                "message": (
                    f"Qualified {len(validated_seeds)} historical candidate seed(s)."
                    if self._historical_seed_mode == "apply"
                    else (
                        f"Observed {len(validated_seeds)} qualified historical candidate seed(s) without applying them."
                    )
                ),
            },
        )
        if self._historical_seed_mode == "shadow":
            return candidates, len(validated_seeds)
        merged = {candidate.id: candidate for candidate in candidates}
        for seed_candidate in validated_seeds:
            existing = merged.get(seed_candidate.id)
            if existing is None:
                merged[seed_candidate.id] = seed_candidate
                continue
            merged[seed_candidate.id] = existing.model_copy(
                update={
                    "evidence_ids": list(dict.fromkeys([*existing.evidence_ids, *seed_candidate.evidence_ids])),
                }
            )
        return list(merged.values()), len(validated_seeds)

    @staticmethod
    async def _estimate_missing_topologies(model, candidates, facts, tool_trace, *, aic_system_name=None):
        searches = [item.get("arguments") for item in tool_trace if item.get("tool") == "search_candidates"]
        arguments = (searches[-1] or {}) if searches else {}
        profile = facts.workload_profile
        workload = arguments.get("workload") or {
            "isl": profile.mean_input_tokens if profile else DEFAULT_INPUT_TOKENS,
            "osl": profile.mean_output_tokens if profile else DEFAULT_OUTPUT_TOKENS,
        }
        config = arguments.get("searchConfig") or {}
        aic_system_name = aic_system_name or config.get("aicSystemName")
        if not aic_system_name:
            return candidates, facts
        predictions = list(facts.aic_predictions)
        updated = []
        for candidate in candidates:
            if candidate.provider_ref not in {"optimized-baseline", "pd-disaggregation"}:
                updated.append(candidate)
                continue
            if DeterministicPlanner._aic_prediction(facts, candidate):
                updated.append(candidate)
                continue
            is_pd = candidate.provider_ref == "pd-disaggregation"
            try:
                request = AICEstimateRequest(
                    model_name=model,
                    scenario="pd_disaggregation" if is_pd else "inference_scheduling",
                    gpu_count=candidate.required_gpus,
                    mean_input_tokens=int(workload.get("isl") or DEFAULT_INPUT_TOKENS),
                    mean_output_tokens=int(workload.get("osl") or DEFAULT_OUTPUT_TOKENS),
                    aic_system_name=aic_system_name,
                    aic_backend_name=config.get("aicBackendName") or "vllm",
                    aic_database_mode=config.get("aicDatabaseMode") or "SILICON",
                    tp=candidate.tensor_parallel_size,
                    replicas=candidate.replicas,
                    prefill_tp=candidate.prefill_tensor_parallel_size or 1,
                    prefill_replicas=candidate.prefill_replicas or 1,
                    decode_tp=candidate.tensor_parallel_size,
                    decode_replicas=candidate.replicas,
                )
                result = await asyncio.wait_for(estimate(request), timeout=20)
                prediction = AICCandidatePrediction(
                    mode="disagg" if is_pd else "agg",
                    tensor_parallel_size=candidate.tensor_parallel_size,
                    replicas=candidate.replicas,
                    prefill_tensor_parallel_size=candidate.prefill_tensor_parallel_size if is_pd else None,
                    prefill_replicas=candidate.prefill_replicas if is_pd else None,
                    ttft_ms=result.get("ttft_ms"),
                    tpot_ms=result.get("tpot_ms"),
                    throughput_tokens_per_sec=result.get("throughput_tokens_per_sec"),
                )
                predictions.append(prediction)
                e2e_ms = (result.get("replay_metrics") or {}).get("mean_e2e_latency_ms")
                updated.append(
                    candidate.model_copy(
                        update={
                            "performance_estimate": {
                                "ttft_ms": prediction.ttft_ms,
                                "tpot_ms": prediction.tpot_ms,
                                "throughput_tokens_per_sec": prediction.throughput_tokens_per_sec,
                                **({"e2e_ms": e2e_ms} if e2e_ms is not None else {}),
                            },
                            "performance_estimate_source": "aic_estimate",
                        }
                    )
                )
            except (AICError, ValueError, TimeoutError) as error:
                logger.info("AIC estimate unavailable for candidate %s: %s", candidate.id, error)
                updated.append(candidate)
        return updated, replace(facts, aic_predictions=tuple(predictions))

    @staticmethod
    def _performance_candidates(
        model: str,
        facts: PlanningFacts,
        candidates: list[PlannedCandidate],
        records: list[BenchmarkRecord],
    ) -> tuple[PlanningFacts, list[PlannedCandidate], list[PlannedCandidate]]:
        evidence = BenchmarkPerformanceEvidence()
        deterministic_facts = replace(
            facts, performance_score_inputs=evidence.score_inputs(model, facts, candidates, records=records)
        )
        planner = DeterministicPlanner()
        deterministic = [
            candidate
            if candidate.native_cpu_cache_gib or candidate.prefix_routing is not None
            else planner._attach_performance_evidence(deterministic_facts, candidate)
            for candidate in candidates
        ]
        deployable_ids = {candidate.id for candidate in deterministic if candidate.deployable}
        samples = evidence.historical_samples(model, facts, candidates, records=records)
        ai = [
            candidate.model_copy(
                update={"historical_benchmarks": [asdict(sample) for sample in samples.get(candidate.id, ())]}
            )
            for candidate in candidates
            if candidate.id in deployable_ids
        ]
        return deterministic_facts, deterministic, ai

    @staticmethod
    def _agentic_candidate(selected):
        return AgenticCandidate(
            id=selected.id,
            provider_ref=selected.provider_ref,
            replicas=selected.replicas,
            tensor_parallel_size=selected.tensor_parallel_size,
            prefill_replicas=selected.prefill_replicas,
            prefill_tensor_parallel_size=selected.prefill_tensor_parallel_size,
            guide_variant=selected.guide_variant,
            native_cpu_cache_gib=selected.native_cpu_cache_gib,
            prefix_routing=selected.prefix_routing,
            max_model_len=selected.max_model_len,
            gpu_memory_utilization=selected.gpu_memory_utilization,
            evidence=selected.evidence_ids,
            allocatable_kv_cache_gib=getattr(selected, "allocatable_kv_cache_gib", None),
            per_request_kv_cache_gib=getattr(selected, "per_request_kv_cache_gib", None),
            max_concurrent_requests=getattr(selected, "max_concurrent_requests", None),
        )

    @staticmethod
    def _planning_only_facts(
        facts: PlanningFacts, *, max_model_len: int, gpu_memory_utilization: float, operator_preference: str = ""
    ) -> PlanningFacts:
        facts = replace(
            facts,
            context_length=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            operator_preference=operator_preference,
            vllm_arguments=(),
            public_rag_evidence=(),
            configuration_cases=(),
            configuration_case_status=None,
            requirements=None,
            evidence_ids=tuple(
                reference for reference in facts.evidence_ids if not reference.startswith("public-rag:")
            ),
        )
        facts = normalize_planning_facts(facts, operator_preference)
        assert facts.requirements is not None
        return replace(
            facts,
            requirements=facts.requirements.model_copy(
                update={
                    "runtime": RuntimeIdentity(backend=AGENTIC_RUNTIME_BACKEND),
                    "provenance": (
                        *facts.requirements.provenance,
                        Provenance(
                            source="verified_discovery",
                            field="runtime.backend",
                            raw=f"agentic-deployment.v1:{AGENTIC_RUNTIME_BACKEND}",
                        ),
                    ),
                }
            ),
        )

    async def _public_rag_context(
        self,
        cluster_server_id: str,
        model: str,
        facts: PlanningFacts,
        principal: Principal | None,
        on_progress: ProgressCallback | None,
        *,
        hardware_snapshot: PlanningHardwareSnapshot | None = None,
    ) -> tuple[PlanningFacts, PlanningEvidence]:
        await self._emit_progress(
            on_progress,
            {
                "phase": "public_rag",
                "status": "running",
                "message": (
                    "Resolving target cluster hardware and querying matching published benchmark SQL records "
                    "before AIC planning."
                ),
            },
        )
        facts = AICandidateGenerator._apply_preference_constraints(facts, facts.operator_preference)
        evidence = await resolve_public_rag_evidence(
            model,
            principal,
            cluster_server_id=cluster_server_id,
            planning_facts=facts,
            hardware_snapshot=hardware_snapshot,
        )
        context = with_public_rag_evidence(ResolvedPlanningFacts(facts=facts, cluster_snapshot={}), evidence)
        await self._emit_progress(
            on_progress,
            {
                "phase": "public_rag",
                "status": "complete" if evidence.status == "available" else "fallback",
                "message": evidence.details["message"],
            },
        )
        return context.facts, evidence

    @staticmethod
    def _with_cases(
        resolved: ResolvedPlanningFacts, facts: PlanningFacts, bundle: CaseEvidenceBundle
    ) -> ResolvedPlanningFacts:
        return resolved.model_copy(
            update={
                "facts": replace(
                    resolved.facts,
                    configuration_cases=facts.configuration_cases,
                    configuration_case_status=facts.configuration_case_status,
                    public_rag_evidence=facts.public_rag_evidence,
                ),
                "evidence": [
                    *[item for item in resolved.evidence if item.source != "configuration-cases"],
                    PlanningEvidence(
                        id="configuration-cases:query",
                        source="configuration-cases",
                        status="available" if bundle.cases else "empty",
                        details=bundle.model_dump(mode="json"),
                    ),
                ],
                "trace": [
                    *resolved.trace,
                    {"phase": "configuration_cases", **bundle.model_dump(mode="json", exclude={"cases"})},
                ],
            }
        )

    async def _retrieval_context(
        self,
        cluster_server_id: str,
        model: str,
        facts: PlanningFacts,
        principal: Principal | None,
        on_progress: ProgressCallback | None,
        *,
        hardware_snapshot: PlanningHardwareSnapshot | None = None,
    ) -> RetrievalContext:
        facts = AICandidateGenerator._apply_preference_constraints(
            replace(facts, model_name=model), facts.operator_preference
        )
        profile = facts.workload_profile
        if profile and profile.concurrency is not None and profile.request_rate is not None:
            raise ValueError(
                "AIC accepts only one load target: Concurrent requests or Request rate (QPS). "
                "Both were provided; choose one and clear the other because AIC does not support joint load targets."
            )
        deadline = asyncio.get_running_loop().time() + 60
        async with asyncio.timeout_at(deadline):
            facts, hardware_status = await resolve_retrieval_hardware(
                cluster_server_id, model, facts, principal, hardware_snapshot=hardware_snapshot
            )

        async def public_branch():
            try:
                async with asyncio.timeout_at(deadline):
                    return await self._public_rag_context(
                        cluster_server_id, model, facts, principal, on_progress, hardware_snapshot=hardware_snapshot
                    )
            except TimeoutError:
                logger.warning("event=planning_public_cases reason=total_deadline_exceeded")
                return facts, PlanningEvidence(
                    id="public-rag:query",
                    source="public-benchmark-rag",
                    status="unavailable",
                    details={
                        "message": "Public retrieval exceeded the total planning evidence deadline.",
                        "code": "total_deadline_exceeded",
                    },
                )

        async def internal_branch():
            try:
                async with asyncio.timeout_at(deadline):
                    return await resolve_internal_cases(model, principal, facts=facts)
            except TimeoutError:
                logger.warning("event=planning_internal_cases reason=total_deadline_exceeded")
                return InternalCaseOutcome(status="unavailable", reason="total_deadline_exceeded")

        (facts, public), internal = await asyncio.gather(
            public_branch(),
            internal_branch(),
        )
        observations = (
            *facts.public_rag_evidence,
            *(
                {"evidence_id": f"internal:{item.item_id}", **item.model_dump(mode="json")}
                for item in internal.observations
            ),
        )
        branches = {
            "target_hardware": hardware_status,
            "public_sql": {"status": public.status, **public.details.get("retrieval", {})},
            "internal_sql": internal.metadata(),
        }
        hardware = public.details.get("target_hardware", {}).get("model")
        bundle, kept = build_case_bundle(
            observations,
            facts,
            model=model,
            hardware=hardware,
            branch_status=branches,
            deadline=deadline,
        )
        await self._emit_progress(
            on_progress,
            {
                "phase": "configuration_cases",
                "status": "complete" if internal.status == "available" else "fallback",
                "message": (
                    f"Internal experiment records: {internal.status}, {internal.total} match(es). "
                    f"Kept {len(bundle.cases)} configuration case(s) for planning."
                ),
            },
        )
        return self._apply_case_selection(facts, public, internal, bundle, kept)

    @classmethod
    async def _emit_aic_summary(cls, on_progress: ProgressCallback | None, resolved: ResolvedPlanningFacts) -> None:
        aic = {item.id: item for item in resolved.evidence if item.source == "aic"}
        search, support = aic.get("aic:search"), aic.get("aic:support")
        if search is not None and search.status == "available":
            count = len(search.details.get("configs") or [])
            status, message = "complete", f"AIConfigurator estimates: {count} predicted configuration(s)."
        elif support is not None and support.status == "available" and not support.details.get("supported"):
            status, message = "fallback", "AIConfigurator does not support this model and hardware; no estimates."
        else:
            status, message = "fallback", "AIConfigurator estimates are unavailable; planning continues without them."
        await cls._emit_progress(on_progress, {"phase": "aic", "status": status, "message": message})

    @staticmethod
    def _apply_case_selection(
        facts: PlanningFacts,
        public: PlanningEvidence,
        internal: InternalCaseOutcome,
        bundle: CaseEvidenceBundle,
        kept: tuple[dict[str, Any], ...],
    ) -> RetrievalContext:
        public_kept = tuple(item for item in kept if item["evidence_id"].startswith("public-rag:"))
        facts = replace(
            facts,
            configuration_cases=tuple(case.model_dump(mode="json") for case in bundle.cases),
            configuration_case_status=(
                None if bundle.model_context_omitted else bundle.model_dump(mode="json", exclude={"cases"})
            ),
            public_rag_evidence=public_kept,
        )
        public_response = dict(public.details.get("response", {}))
        public_response["evidence"] = [
            {key: value for key, value in item.items() if key not in ("evidence_id", "planning_match")}
            for item in public_kept
        ]
        public = public.model_copy(update={"details": {**public.details, "response": public_response}})
        # Prompt budgets must not prune authorized history used by deterministic guardrails.
        return facts, public, internal, bundle

    def list(self) -> list[AgenticDeploymentRun]:
        return sorted(self._runs.values(), key=lambda run: run.created_at, reverse=True)

    def get(self, run_id: str) -> AgenticDeploymentRun | None:
        if run_id not in self._runs:
            restored = self._snapshot_store.load_run(run_id)
            if restored is not None:
                self._runs[run_id] = restored
        return self._runs.get(run_id)

    @staticmethod
    def _refresh_configuration_plan(run: AgenticDeploymentRun) -> None:
        selected = next(item for item in run.candidates if item.id == run.selected_candidate.id)
        cluster_id = run.request.requirements.cluster_id if run.request.requirements is not None else None
        if not cluster_id and getattr(run.request, "cluster_session_id", None):
            with contextlib.suppress(ValueError):
                cluster_id = require_active_session(run.request.cluster_session_id).server_id
        cluster_vllm_image = resolve_cluster_vllm_image(cluster_id)
        accelerator = cluster_accelerator(
            run.planning_cluster_snapshot.get("hardware") or {},
            cluster_vllm_image=cluster_vllm_image,
        )
        configuration = build_agentic_configuration(
            run.request,
            selected,
            run.model_secret,
            accelerator=accelerator,
            cluster_vllm_image=cluster_vllm_image,
        )
        run.configuration_plan = resolved_plan(run, configuration.model_dump(mode="json"))

    async def compare_manual_resources(self, run_id, candidate_id, render):
        """Check retained recipes in order without publishing intermediate selections."""
        original = self.get(run_id)
        if original is None:
            raise KeyError("deployment plan not found")
        if (
            original.request.planning_mode != "manual"
            or original.configuration_plan is None
            or original.status != AgenticDeploymentStatus.AWAITING_APPROVAL
            or run_id in self._approving
            or original.selected_candidate.id != candidate_id
        ):
            raise ValueError("Source comparison requires the selected, idle Manual plan.")
        expected_checksum = original.configuration_plan.configuration["checksum"]
        accepted, rejected = [], []
        winner = winner_payload = None
        coverage = set()
        async with asyncio.timeout(original.request.execution_policy.max_total_duration_minutes * 60):
            for candidate in original.candidates:
                trial = original.model_copy(deep=True)
                trial.selected_candidate = self._agentic_candidate(candidate)
                self._refresh_configuration_plan(trial)
                try:
                    payload = await render(trial)
                    self.accept_rendered_plan(trial, payload, persist=False)
                except ValueError as error:
                    logger.warning("Manual source comparison rejected %s: %s", candidate.id, error)
                    rejected.append(
                        candidate.model_copy(
                            update={
                                "deployable": False,
                                "rejection_reasons": [
                                    *candidate.rejection_reasons,
                                    f"Pinned source/resource check: {error}",
                                ],
                            }
                        )
                    )
                    continue
                accepted.append(candidate)
                enabled = set(trial.configuration_plan.selected_capabilities)
                coverage.update(enabled)
                if winner is None or (
                    original.recommendation_source is None
                    and len(enabled) > len(winner.configuration_plan.selected_capabilities)
                ):
                    winner, winner_payload = trial, payload
        if (
            self.get(run_id) is not original
            or original.status != AgenticDeploymentStatus.AWAITING_APPROVAL
            or run_id in self._approving
            or original.selected_candidate.id != candidate_id
            or original.configuration_plan.configuration["checksum"] != expected_checksum
        ):
            raise ValueError("The plan changed during source comparison. Retry from the current selection.")
        if winner is None:
            raise ValueError(
                "No retained combination passed pinned source/resource checks: "
                + "; ".join(f"{item.id}: {', '.join(item.rejection_reasons)}" for item in rejected)
            )
        winner.candidates = accepted
        winner.rejected_candidates.extend(rejected)
        selected = next(item for item in accepted if item.id == winner.selected_candidate.id)
        winner.decision_evidence_ids = list(selected.evidence_ids)
        winner.decision = winner.decision.model_copy(
            update={
                "candidate_id": winner.selected_candidate.id,
                "evidence_ids": list(selected.evidence_ids),
                "fallback_candidate_ids": [item.id for item in accepted if item.id != selected.id],
                "rationale": (
                    f"{len(accepted)} passed, {len(rejected)} excluded. "
                    f"Enabled {len(winner.configuration_plan.selected_capabilities)} source-checked optimizations. "
                    "Any remaining applicable capabilities are listed with their limitations."
                ),
                "slo_status": selected.slo_status,
                "slo_confidence": selected.slo_confidence,
            }
        )
        self._refresh_configuration_plan(winner)
        self.accept_rendered_plan(winner, winner_payload, persist=False)
        winner.configuration_plan.validation["coverage"] = {
            "enabled": winner.configuration_plan.selected_capabilities,
            "available_in_other_combinations": sorted(coverage - set(winner.configuration_plan.selected_capabilities)),
            "complete": not any(
                item.status in {"unknown", "unsupported", "resource_limited", "conflict"}
                for item in winner.configuration_plan.decisions
            ),
        }
        winner.configuration_plan.validation["checks"].append("retained combination pinned source/resource comparison")
        self._snapshot_store.save(winner, winner.request.planning_facts, event="manual-combinations-checked")
        self._runs[run_id] = winner
        return winner

    def accept_rendered_plan(
        self, run: AgenticDeploymentRun, result: dict, *, persist: bool = True
    ) -> AgenticDeploymentRun:
        if run.id in self._approving or run.status != AgenticDeploymentStatus.AWAITING_APPROVAL:
            raise ValueError("The plan is no longer available for resource edits.")
        plan = run.configuration_plan
        if plan is None:
            raise ValueError("Regenerate this legacy plan before reviewing resources.")
        if result.get("validation", {}).get("errors") or not result.get("plannedDeployment"):
            raise ValueError("; ".join(result.get("validation", {}).get("errors") or ["Resource generation failed."]))
        session = require_active_session(run.request.cluster_session_id)
        configuration = DeployableConfiguration.model_validate(plan.configuration)
        if result.get("source", {}).get("guide") != configuration.provider_ref:
            raise ValueError("Rendered resources do not belong to the selected provider.")
        content = dict(configuration.content)
        manifest = result["plannedDeployment"]["content"]
        official = {
            "source": result["source"],
            "renderedManifest": manifest,
            "manifestChecksum": text_checksum(manifest),
            "cluster": {
                "id": session.server_id,
                "name": session.server_id,
                "session_id": session.id,
                "connection": "managed-kubeconfig",
            },
            "deployment": result["deployment"],
            "modelSecret": run.model_secret.model_dump(mode="json", by_alias=True),
        }
        if result.get("deploymentBundle"):
            official["deploymentBundle"] = result["deploymentBundle"]
        content["officialGuide"] = official
        validate_manifest_facts(content, manifest)
        from llm_d_lens.configuration.guide_settings import validate_configuration_extensions

        validate_configuration_extensions(content, manifest)
        configuration = configuration.model_copy(
            update={"content": content, "checksum": configuration_checksum(content)}
        )
        runtime_decisions = {
            {"prefix": "prefix_cache", "chunked": "chunked_prefill"}[item["id"]]: item
            for item in result.get("optimizationDecisions", [])
            if item.get("id") in {"prefix", "chunked"}
        }
        requirements = run.request.requirements
        if requirements:
            legacy_capabilities = {"pd_disaggregation", "prefix_routing", "external_kv_cache", *RUNTIME_MECHANISMS}
            if (set(requirements.required_features) | set(requirements.forbidden_features)) - legacy_capabilities:
                raise ValueError("Use source composition to validate the complete Guide optimization selection.")
            for capability in RUNTIME_MECHANISMS:
                effective = runtime_decisions.get(capability, {}).get("effective_enabled")
                if capability in requirements.required_features and effective is not True:
                    raise ValueError(f"Required optimization {capability} is not established by the rendered source.")
                if capability in requirements.forbidden_features and effective is not False:
                    raise ValueError(f"Cannot verify that the rendered source disables {capability}.")
        plan.configuration = configuration.model_dump(mode="json")
        plan.decisions = [
            OptimizationDecision(
                capability_id=item.capability_id,
                label=item.label,
                status=(
                    "dependency"
                    if item.capability_id == "prefix_cache"
                    and run.selected_candidate.native_cpu_cache_gib
                    and runtime_decisions[item.capability_id].get("effective_enabled") is True
                    else "enabled"
                    if runtime_decisions[item.capability_id].get("effective_enabled") is True
                    else "user_disabled"
                    if requirements and item.capability_id in requirements.forbidden_features
                    else "excluded"
                    if runtime_decisions[item.capability_id].get("effective_enabled") is False
                    else "unknown"
                ),
                reason=runtime_decisions[item.capability_id]["reason"],
            )
            if item.capability_id in runtime_decisions
            else item
            for item in plan.decisions
        ]
        if run.selected_candidate.native_cpu_cache_gib:
            plan.decisions = [
                item.model_copy(
                    update={
                        "status": "enabled",
                        "reason": (
                            "The pinned source cache adapter and rendered resource budget passed; "
                            "runtime readiness remains pending."
                        ),
                    }
                )
                if item.capability_id == "external_kv_cache"
                else item
                for item in plan.decisions
            ]
        plan.selected_capabilities = [
            item.capability_id for item in plan.decisions if item.status in {"enabled", "dependency"}
        ]
        plan.validation = {
            "status": "resources_checked",
            "checks": [
                "model memory",
                "accelerator capacity",
                "candidate requirements",
                "rendered manifest consistency",
            ],
            "warnings": result["validation"].get("warnings", []),
            "pending": ["cluster admission", "runtime readiness", "workload performance"],
        }
        if persist:
            self._snapshot_store.save(run, run.request.planning_facts, event="resources-rendered")
        return run

    async def revise_candidate(self, run_id: str, request: AgenticCandidateSelectionRequest) -> AgenticDeploymentRun:
        original = self.get(run_id)
        if original is None:
            raise KeyError("deployment plan not found")
        if original.status != AgenticDeploymentStatus.AWAITING_APPROVAL:
            raise ValueError("Only an idle plan awaiting approval can be edited.")
        if run_id in self._approving:
            raise ValueError("Deployment approval is already in progress.")
        selected = next((item for item in original.candidates if item.id == request.candidate_id), None)
        if selected is None or not selected.deployable:
            raise ValueError("Select a validated candidate before editing.")
        if request.role == "prefill" and not selected.prefill_replicas:
            raise ValueError("This candidate has no prefill role.")
        runtime_updates = request.model_dump(
            exclude_none=True,
            include={
                "max_model_len",
                "gpu_memory_utilization",
                "max_num_seqs",
                "max_num_batched_tokens",
            },
        )
        revised_request = AgenticDeploymentCreateRequest.model_validate(
            {
                **original.request.model_dump(mode="json"),
                **runtime_updates,
            }
        )
        session = require_active_session(original.request.cluster_session_id)
        refreshed = await resolve_planning_facts(
            session.server_id,
            original.request.model,
            self._planning_only_facts(
                original.request.planning_facts,
                max_model_len=revised_request.max_model_len,
                gpu_memory_utilization=revised_request.gpu_memory_utilization,
            ),
            include_supplementary_evidence=False,
        )
        prefix = "prefill_" if request.role == "prefill" else ""
        fields = {
            key: getattr(selected, key)
            for key in (
                "provider_ref",
                "replicas",
                "tensor_parallel_size",
                "prefill_replicas",
                "prefill_tensor_parallel_size",
            )
        }
        for key in ("replicas", "tensor_parallel_size"):
            if getattr(request, key) is not None:
                fields[prefix + key] = getattr(request, key)
        proposal = CandidateProposal(
            **fields, rationale="User topology revision; previous performance evidence is invalid."
        )
        validation = CandidateValidator().validate(refreshed.facts, [proposal])
        if not validation.accepted:
            raise ValueError("; ".join(reason for item in validation.rejected for reason in item.rejection_reasons))
        updated = validation.accepted[0]
        updated = updated.model_copy(update={"prefix_routing": selected.prefix_routing})
        cache_gib = (
            request.native_cpu_cache_gib if request.native_cpu_cache_gib is not None else selected.native_cpu_cache_gib
        )
        if request.native_cpu_cache_gib is not None and selected.native_cpu_cache_gib is None:
            raise ValueError("Enable CPU KV cache before editing its capacity.")
        if cache_gib is not None:
            if not fits_cpu_cache_budget(
                cache_gib, updated.replicas, updated.prefill_replicas, refreshed.facts.cpu_buffer_gib
            ):
                raise ValueError("The revised CPU cache exceeds 25% of current free host memory; regenerate the plan.")
            updated = updated.model_copy(
                update={
                    "native_cpu_cache_gib": cache_gib,
                    "guide_variant": selected.guide_variant,
                }
            )
        errors = candidate_requirement_errors(original.request.requirements, updated)
        if errors:
            raise ValueError("; ".join(errors))
        if original.status != AgenticDeploymentStatus.AWAITING_APPROVAL or run_id in self._approving:
            raise ValueError("The original plan changed during validation. Retry from the current plan.")
        run = original.model_copy(
            deep=True,
            update={
                "id": str(uuid4()),
                "parent_run_id": original.id,
                "revision": original.revision + 1,
                "request": revised_request,
                "candidates": [updated],
                "selected_candidate": self._agentic_candidate(updated),
                "optimization": None,
                "decision_evidence_ids": [],
                "planning_evidence": refreshed.evidence,
                "planning_cluster_snapshot": refreshed.cluster_snapshot,
                "planning_snapshot_id": None,
                "planning_snapshot_path": None,
                "created_at": datetime.now(UTC),
                "updated_at": datetime.now(UTC),
            },
        )
        run.decision = None
        self._refresh_configuration_plan(run)
        self._snapshot_store.save(run, refreshed.facts, event="user-revision")
        self._runs[run.id] = run
        return run

    def select_candidate(self, run_id: str, candidate_id: str) -> AgenticDeploymentRun:
        if run_id in self._approving:
            raise ValueError("Deployment approval is already in progress.")
        run = self._runs.get(run_id)
        if run is None:
            raise KeyError("agentic deployment run not found")
        if run.status != AgenticDeploymentStatus.AWAITING_APPROVAL:
            raise ValueError("only an awaiting approval Agentic deployment can change candidate")
        selected = next((candidate for candidate in run.candidates if candidate.id == candidate_id), None)
        if selected is None or not selected.deployable:
            raise ValueError("candidate is not a validated alternative for this Agentic deployment")
        source_plan = run.configuration_plan
        if source_plan is not None and source_plan.source_bundle is not None:
            if candidate_id not in source_plan.source_candidates:
                raise ValueError("The candidate has no reviewed source resources; compose it before selection.")
            if (run.optimization or {}).get("status") in {"running", "cancelling", "interrupted", "cleanup_failed"}:
                raise ValueError("Finish or clean up optimization trials before changing the source candidate.")
            run = run.model_copy(deep=True)
        run.selected_candidate = self._agentic_candidate(selected)
        if run.decision is not None:
            run.decision = run.decision.model_copy(
                update={
                    "candidate_id": selected.id,
                    "fallback_candidate_ids": [
                        candidate.id for candidate in run.candidates if candidate.id != selected.id
                    ][:2],
                    "rationale": "Selected by the user from this plan's validated alternatives.",
                    "evidence_ids": selected.evidence_ids,
                    "slo_status": selected.slo_status,
                    "slo_confidence": selected.slo_confidence,
                }
            )
        run.decision_evidence_ids = self._decision_evidence_ids(
            replace(run.request.planning_facts, evidence_ids=(), aic_predictions=()),
            selected,
            run.decision,
        )
        if run.decision_metadata is not None:
            run.decision_metadata = run.decision_metadata.model_copy(
                update={"selection_method": "The user selected a validated alternative from the current plan."}
            )
        run.updated_at = datetime.now(UTC)
        if run.request.requirements is not None:
            if source_plan is not None and source_plan.source_bundle is not None:
                from .source_plan import apply_source_record

                run.revision += 1
                apply_source_record(
                    run,
                    run.configuration_plan.source_candidates[candidate_id],
                    rejected=source_plan.validation.get("coverage", {}).get("rejected", []),
                )
            else:
                self._refresh_configuration_plan(run)
            self._snapshot_store.save(run, run.request.planning_facts, event="candidate-selected")
            self._runs[run_id] = run
        return run

    async def approve(
        self,
        run_id: str,
        *,
        owner_user_id: str | None = None,
        http_request=None,
        source_endpoint: str | None = None,
        approval=None,
        target_namespace: str | None = None,
    ) -> AgenticDeploymentRun:
        if run_id in self._approving:
            raise ValueError("Deployment approval is already in progress.")
        self._approving.add(run_id)
        try:
            run = self.get(run_id)
            if run is not None and run.performance_gaps:
                plan = run.configuration_plan
                if plan is None or plan.source_bundle is None or plan.validation.get("status") != "resources_checked":
                    raise ValueError("Review and validate the source configuration before accepting performance gaps.")
                if (
                    approval is None
                    or approval.configuration_checksum != plan.configuration["checksum"]
                    or not approval.acknowledge_performance_gap
                ):
                    raise ValueError(
                        "Explicitly acknowledge the performance gaps for the current reviewed configuration."
                    )
            if (
                run is not None
                and run.configuration_plan is not None
                and run.configuration_plan.source_bundle is not None
            ):
                from .source_plan import approve_source_plan

                if run.status != AgenticDeploymentStatus.AWAITING_APPROVAL:
                    raise ValueError("Only an awaiting approval plan can be deployed.")
                if source_endpoint not in {item["value"] for item in run.configuration_plan.endpoints}:
                    raise ValueError("Choose a reviewed inference Service before deployment.")
                run.source_endpoint = source_endpoint
                return await approve_source_plan(
                    self,
                    run,
                    owner_user_id=owner_user_id,
                    request=http_request,
                    approval=approval,
                    target_namespace=target_namespace,
                )
            return await self._approve(
                run_id,
                owner_user_id=owner_user_id,
                approval=approval,
                target_namespace=target_namespace,
            )
        finally:
            self._approving.discard(run_id)

    async def _approve(
        self,
        run_id: str,
        *,
        owner_user_id: str | None = None,
        approval=None,
        target_namespace: str | None = None,
    ) -> AgenticDeploymentRun:
        run = self._runs.get(run_id)
        if run is None:
            raise KeyError("agentic deployment run not found")
        if run.status != AgenticDeploymentStatus.AWAITING_APPROVAL:
            raise ValueError("only an awaiting approval Agentic deployment can be approved")
        previous_updated_at = run.updated_at
        if any(
            item.details.get("simulation") or item.details.get("target_hardware", {}).get("simulation")
            for item in run.planning_evidence
        ):
            raise ValueError(
                "Hardware simulation is validation-only and cannot be deployed. "
                "Generate a new plan with actual hardware before approval."
            )

        session = require_active_session(run.request.cluster_session_id)
        model_secret = await self._validate_model_cache(run.request, session.server_id)
        placement = {"replicas": run.request.placement_replicas}
        if run.request.placement_node_label:
            placement["nodeLabel"] = run.request.placement_node_label
        validate_placement(placement)
        if run.request.placement_node_label:
            nodes = await list_resources("nodes", cluster_id=session.server_id)
            node_inventory_source = "kubernetes"
            node_inventory_restricted = False
            if not nodes:
                from llm_d_lens.deploy.slice_capacity import (
                    ClusterInventoryForbiddenError,
                    fetch_cluster_nodes_and_pods,
                )

                try:
                    nodes, _pods, node_inventory_source = await fetch_cluster_nodes_and_pods(session.server_id)
                except ClusterInventoryAuthError:
                    raise
                except ClusterInventoryForbiddenError:
                    node_inventory_restricted = True
                except (ValueError, OSError, TimeoutError):
                    nodes = []
            label = run.request.placement_node_label
            has_matching_label = any(
                (node.get("metadata") or {}).get("labels", {}).get(label["key"]) == label["value"] for node in nodes
            )
            prometheus_lacks_label_key = (
                node_inventory_source == "prometheus"
                and bool(nodes)
                and not any(label["key"] in ((node.get("metadata") or {}).get("labels") or {}) for node in nodes)
            )
            if not has_matching_label and not node_inventory_restricted and not prometheus_lacks_label_key:
                raise ValueError("selected node label is not present in the cluster")
        selected = next(candidate for candidate in run.candidates if candidate.id == run.selected_candidate.id)
        errors = candidate_requirement_errors(run.request.requirements, selected)
        if errors:
            raise ValueError("; ".join(errors))
        refreshed = await resolve_planning_facts(
            session.server_id,
            run.request.model,
            self._planning_only_facts(
                run.request.planning_facts,
                max_model_len=run.request.max_model_len,
                gpu_memory_utilization=run.request.gpu_memory_utilization,
            ),
            include_supplementary_evidence=False,
        )
        if selected.required_gpus > refreshed.facts.free_gpu_count:
            raise ValueError("selected Agentic candidate no longer has sufficient free accelerator cards")
        if selected.native_cpu_cache_gib is not None and not fits_cpu_cache_budget(
            selected.native_cpu_cache_gib,
            selected.replicas,
            selected.prefill_replicas,
            refreshed.facts.cpu_buffer_gib,
        ):
            raise ValueError(
                "The selected CPU cache no longer fits 25% of current free host memory; regenerate the plan."
            )
        proposal = CandidateProposal(
            provider_ref=selected.provider_ref,
            replicas=selected.replicas,
            tensor_parallel_size=selected.tensor_parallel_size,
            prefill_replicas=selected.prefill_replicas,
            prefill_tensor_parallel_size=selected.prefill_tensor_parallel_size,
            rationale="Revalidate the selected candidate before deployment.",
            evidence_ids=selected.evidence_ids,
        )
        validation = CandidateValidator().validate(refreshed.facts, [proposal])
        refreshed_selected = (validation.accepted or validation.rejected)[0]
        if not refreshed_selected.deployable:
            raise ValueError(
                "selected Agentic candidate no longer satisfies current resource constraints: "
                + "; ".join(refreshed_selected.rejection_reasons)
            )

        # Pre-flight capacity guardrail check
        capacity_res = evaluate_capacity(
            ValidationParams(
                models=[run.request.model],
                gpu_memory=refreshed.facts.vram_per_gpu_gib,
                tp=selected.tensor_parallel_size,
                accelerator_nr=refreshed.facts.free_gpu_count,
                gpu_memory_util=selected.gpu_memory_utilization,
                max_model_len=selected.max_model_len,
                replicas=selected.replicas,
                model_config=refreshed.facts.model_config_dict,
                fallback_weight_gib=refreshed.facts.model_weight_gib,
            )
        )
        if not capacity_res.is_deployable and refreshed.facts.model_config_dict is not None:
            raise ValueError(
                "selected Agentic candidate fails pre-flight capacity validation: "
                + "; ".join(capacity_res.rejection_reasons)
            )

        run.model_secret = model_secret or ModelSecretConfiguration()
        cluster_vllm_image = resolve_cluster_vllm_image(session.server_id)
        accelerator = cluster_accelerator(
            refreshed.cluster_snapshot.get("hardware") or {},
            cluster_vllm_image=cluster_vllm_image,
        )
        if (
            run.configuration_plan is not None
            and run.configuration_plan.validation.get("status") == "resources_checked"
        ):
            configuration = DeployableConfiguration.model_validate(run.configuration_plan.configuration)
        else:
            configuration = build_agentic_configuration(
                run.request,
                selected,
                run.model_secret,
                accelerator=accelerator,
                cluster_vllm_image=cluster_vllm_image,
            )
        configuration.provenance["cluster_ref"] = {
            "id": session.server_id,
            "name": session.server_id,
            "session_id": session.id,
            "connection": "managed-kubeconfig",
        }
        if (
            self._runs.get(run_id) is not run
            or run.status != AgenticDeploymentStatus.AWAITING_APPROVAL
            or run.updated_at != previous_updated_at
        ):
            raise ValueError("Agentic plan changed during approval; reload the current plan")
        from .source_plan import reviewed_deployment

        try:
            deployment, review = await reviewed_deployment(
                deployment_run_manager,
                run,
                DeploymentRunCreateRequest(
                    configurations=[configuration],
                    runtime_binding=RuntimeBinding(placement=placement, runtime_class=run.request.runtime_class),
                    provenance={
                        "deployment_source": {"kind": "agentic-deployment"},
                        "cluster_server_id": session.server_id,
                        "cluster_session_id": session.id,
                        "deployment_name": run.request.deployment_name,
                        "agentic_deployment_run_id": run.id,
                        **({"target_namespace": target_namespace} if target_namespace else {}),
                        **(
                            {"namespace_claim_id": approval.namespace_claim_id}
                            if getattr(approval, "namespace_claim_id", None)
                            else {}
                        ),
                    },
                ),
                owner_user_id,
                approval,
            )
            if review is not None:
                return review
        except (
            DeploymentAdminSetupRequiredError,
            DeploymentCapabilityUnavailableError,
            DeploymentClusterAuthError,
            ClusterInventoryAuthError,
        ):
            raise
        except (Exception, asyncio.CancelledError):
            run.status = AgenticDeploymentStatus.FAILED
            run.error = "Deployment submission did not complete; verify deployment runs before creating a new plan."
            run.updated_at = datetime.now(UTC)
            raise
        run.deployment_run_id = deployment.id
        run.status = AgenticDeploymentStatus.DEPLOYING
        run.updated_at = datetime.now(UTC)
        if run.request.requirements is not None:
            self._snapshot_store.save(run, run.request.planning_facts, event="deployment-approved")
        return run


service = AgenticDeploymentService()
