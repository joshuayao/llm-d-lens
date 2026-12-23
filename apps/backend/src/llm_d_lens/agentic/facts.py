"""Resolve and freeze planning evidence owned by existing Prism domains."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from copy import deepcopy
from dataclasses import asdict, replace
from math import isfinite
from typing import Any, TypedDict

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_d_lens.agentic.public_benchmark_record.access import require_query_access
from llm_d_lens.agentic.public_benchmark_record.contracts import (
    WORKLOAD_ALIASES,
    effective_statistic,
    experiment_rank_key,
    experiment_ranking,
    latency_axes,
    latency_value_ms,
    model_identity_aliases,
    planning_latency_axes,
)
from llm_d_lens.agentic.public_benchmark_record.publication_contracts import PublicationError
from llm_d_lens.agentic.public_benchmark_record.query_contracts import QueryFilters, QueryRequest
from llm_d_lens.agentic.public_benchmark_record.service import PublicBenchmarkRecordQueryService
from llm_d_lens.auth.contracts import Principal
from llm_d_lens.capacity import load_model_config
from llm_d_lens.cluster import registry
from llm_d_lens.cluster.errors import ClusterOverviewError
from llm_d_lens.cluster.service import build_overview
from llm_d_lens.core.exceptions import (
    DomainError,
    ForbiddenError,
    PasswordChangeRequiredError,
    UnauthenticatedError,
)
from llm_d_lens.db.dao.public_benchmark_record_query import PublicBenchmarkRecordQueryDao
from llm_d_lens.estimate_tools.aic.models import DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, AICRequest
from llm_d_lens.estimate_tools.aic.service import (
    AICDynamoUnsupportedTopologyError,
    AICError,
    AICPlanningPolicyError,
    check_support,
    dynamo_recommend,
    search,
)
from llm_d_lens.hardware.models import HardwareProfile
from llm_d_lens.hardware.registry import all_profiles

from .planner import (
    CPU_CACHE_BUFFER_SHARE,
    AICCandidatePrediction,
    PlanningFacts,
    public_rag_workload,
    resolve_workload_signals,
)
from .planning_requirements import NumericRequirement, enrich_planning_requirements

_GIB = 1024**3
_MIN_SHARED_PREFIX_TOKENS = 16
_DEFAULT_SHARED_PREFIX_RATIO = 0.5
JOINT_SEARCH_ID = "aic:dynamo-joint-search"
JOINT_TOPOLOGY_FIELDS = (
    "provider_ref",
    "tensor_parallel_size",
    "replicas",
    "prefill_tensor_parallel_size",
    "prefill_replicas",
)
logger = logging.getLogger(__name__)


class PlanningEvidence(BaseModel):
    id: str
    source: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class ResolvedPlanningFacts(BaseModel):
    facts: PlanningFacts
    cluster_snapshot: dict[str, Any]
    evidence: list[PlanningEvidence] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class PlanningHardwareSnapshot:
    """One discovery attempt shared only by a single create/refine operation."""

    def __init__(self, cluster_id: str) -> None:
        self.cluster_id = cluster_id
        self._task: asyncio.Task[dict[str, Any]] | None = None

    async def get(self, cluster_id: str) -> dict[str, Any]:
        if cluster_id != self.cluster_id:
            raise ValueError("Planning hardware snapshot belongs to a different cluster")
        if self._task is None:
            self._task = asyncio.create_task(build_overview(registry.require_cluster(cluster_id)))
        if self._task.cancelled():
            raise TimeoutError("Planning hardware discovery was cancelled; no snapshot is available")
        from kubernetes.aio.config.config_exception import ConfigException

        try:
            return deepcopy(await self._task)
        except ConfigException as error:
            raise ValueError(
                "Cannot read hardware from the selected cluster. Check its kubeconfig and authentication, then retry."
            ) from error


def _hardware_model_key(model: str, profile: HardwareProfile) -> tuple[str, ...]:
    decoration = {
        token
        for label in (profile.vendor, *profile.accelerator_aliases)
        for token in re.findall(r"[a-z0-9]+", label.lower())
    }
    return tuple(token for token in re.findall(r"[a-z0-9]+", model.lower()) if token not in decoration)


def _public_rag_hardware(overview: dict[str, Any]) -> tuple[HardwareProfile, str] | None:
    accelerators = [
        item for item in (overview.get("hardware") or {}).get("accelerators", []) if item.get("gpuCount", 0) > 0
    ]
    if len(accelerators) != 1:
        return None
    accelerator = accelerators[0]
    profile = next((profile for profile in all_profiles() if profile.id == accelerator.get("id")), None)
    if profile is None:
        return None
    models = {model.strip() for model in accelerator.get("models") or [] if isinstance(model, str) and model.strip()}
    families = {name.lower() for name in profile.planning.model_family_names}
    models = {model for model in models if model.lower() not in families}
    keys = {_hardware_model_key(model, profile) for model in models}
    if len(keys) != 1 or not next(iter(keys)):
        return None
    return profile, sorted(models)[0]


def _reported_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value.replace(",", "") if isinstance(value, str) else value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) and number >= 0 else None


def _public_workload_match(item: dict[str, Any], requested: dict[str, Any]) -> dict[str, Any]:
    experiment = item.get("experiment") or {}
    workload = experiment.get("workload") or {}
    configuration = experiment.get("configuration") or {}
    fields = {}
    for name, target in requested.items():
        for key in WORKLOAD_ALIASES.get(name, (name,)):
            value = _reported_number(workload.get(key))
            if value is not None:
                fields[name] = {"requested": target, "reported": value, "basis": f"experiment.workload.{key}"}
                break
    # These explicitly labelled prompt shapes provide nominal lengths, never measured means or P95s.
    report = configuration.get("published_report") or ""
    shape = re.search(
        r"([\d,]+)-token shared (?:system prompt|prefix)\s*\+\s*"
        r"([\d,]+)-token question\s*,\s*([\d,]+)-token output",
        report,
        re.IGNORECASE,
    )
    if shape:
        prefix, question, output = (int(value.replace(",", "")) for value in shape.groups())
        for name, value in (("mean_input_tokens", prefix + question), ("mean_output_tokens", output)):
            if name in requested and name not in fields:
                fields[name] = {
                    "requested": requested[name],
                    "reported": value,
                    "basis": "published_report.nominal_length_proxy_not_measured_mean",
                }
    for name, comparison in fields.items():
        target, value = comparison["requested"], comparison["reported"]
        comparison["difference"] = value - target
        comparison["relative_difference"] = (value - target) / target if target else None
        comparison["similarity"] = (
            1 - abs(value - target)
            if name == "shared_prefix_ratio"
            else min(value, target) / max(value, target)
            if value or target
            else 1.0
        )
    return {
        "requested": requested,
        "fields": fields,
        "unknown_fields": [name for name in requested if name not in fields],
        "similarity": sum(field["similarity"] for field in fields.values()) / len(fields) if fields else None,
        "coverage": len(fields) / len(requested) if requested else None,
        "reported_workload": workload or None,
        "nominal_prompt_shape": (
            {"shared_prefix_tokens": prefix, "question_tokens": question, "output_tokens": output} if shape else None
        ),
    }


def _public_latency_value(item: dict[str, Any]) -> float | None:
    return latency_value_ms(item)


def rank_public_rag_evidence(
    observations: list[dict[str, Any]], facts: PlanningFacts | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank model-alias/hardware matches without discarding unknown workload or latency."""
    workload = public_rag_workload(facts) if facts else {}
    targets = {
        metric: target
        for metric, target in (
            ("ttft", facts.ttft_slo_ms if facts else None),
            ("tpot", facts.tpot_slo_ms if facts else None),
            ("latency", facts.end_to_end_latency_slo_ms if facts else None),
        )
        if target is not None
    }
    typed_targets: dict[str, list[NumericRequirement]] = {}
    if facts and facts.requirements:
        for requirement in facts.requirements.performance_targets:
            metric = "latency" if requirement.field == "e2e" else requirement.field
            typed_targets.setdefault(metric, []).append(requirement)
            targets.setdefault(metric, requirement.value)
    groups: dict[str, list[dict[str, Any]]] = {}
    scopes = {}
    for item in observations:
        experiment = item.get("experiment") or {}
        citation = item.get("citation") or {}
        scope = json.dumps(
            [
                citation.get("origin_id"),
                citation.get("sha256"),
                experiment.get("item_id") or item["item_id"],
                experiment.get("configuration"),
                experiment.get("workload"),
                item.get("series"),
            ],
            sort_keys=True,
        )
        scopes[item["item_id"]] = scope
        groups.setdefault(scope, []).append(item)
    axes = planning_latency_axes(facts) if facts is not None else latency_axes(())
    profiles = []
    scope_keys = list(groups)
    for scope in scope_keys:
        peers = groups[scope]
        values = {}
        for metric, statistic in axes:
            numbers = [
                value
                for peer in peers
                if ("latency" if peer.get("metric") == "e2e" else peer.get("metric")) == metric
                and effective_statistic(peer.get("statistic")) == statistic
                and (value := _public_latency_value(peer)) is not None
            ]
            if numbers:
                # Conflicting copies must not cherry-pick the fastest reported value.
                values[f"{metric}:{statistic or 'unspecified'}"] = max(numbers)
        profiles.append({"workload": _public_workload_match(peers[0], workload), "latency_values_ms": values})
    rankings = dict(zip(scope_keys, experiment_ranking(profiles), strict=True))
    annotations = []
    for item in observations:
        experiment = item.get("experiment") or {}
        configuration = experiment.get("configuration") or {}
        latency_fields = {}
        for metric, target in targets.items():
            constraints = list(
                dict.fromkeys(
                    (effective_statistic(requirement.statistic), requirement.value, requirement.operator)
                    for requirement in typed_targets.get(metric, ())
                )
            ) or [(effective_statistic(None), target, "<=")]
            assessments = []
            for statistic, bound, operator in constraints:
                values = [
                    {
                        "evidence_id": f"public-rag:{peer['item_id']}",
                        "statistic": effective_statistic(peer.get("statistic")),
                        **(
                            {"statistic_original": None, "statistic_basis": "default_mean"}
                            if peer.get("statistic") is None
                            else {}
                        ),
                        "value_ms": value,
                    }
                    for peer in groups[scopes[item["item_id"]]]
                    if ("latency" if peer.get("metric") == "e2e" else peer.get("metric")) == metric
                    and effective_statistic(peer.get("statistic")) == statistic
                    and (value := _public_latency_value(peer)) is not None
                ]
                for value in values:
                    deviation = value["value_ms"] / bound - 1
                    value["relative_deviation"] = (
                        -deviation if operator in {">", ">="} else abs(deviation) if operator == "=" else deviation
                    )
                    value["target_satisfied"] = {
                        "<": value["value_ms"] < bound,
                        "<=": value["value_ms"] <= bound,
                        ">": value["value_ms"] > bound,
                        ">=": value["value_ms"] >= bound,
                        "=": value["value_ms"] == bound,
                    }[operator]
                assessments.append(
                    {"target_ms": bound, "operator": operator, "statistic": statistic, "observations": values}
                )
            latency_fields[metric] = {
                **assessments[-1],
                **({"targets": assessments} if len(assessments) > 1 else {}),
            }
        assessments = [assessment for field in latency_fields.values() for assessment in field.get("targets", [field])]
        deviations = [value["relative_deviation"] for assessment in assessments for value in assessment["observations"]]
        unknown_metrics = [
            metric
            for metric, field in latency_fields.items()
            if any(not assessment["observations"] for assessment in field.get("targets", [field]))
        ]
        status = (
            "not_requested"
            if not targets
            else "not_satisfied"
            if any(not value["target_satisfied"] for assessment in assessments for value in assessment["observations"])
            else "unknown"
            if unknown_metrics
            else "satisfied"
        )
        annotations.append(
            {
                "evidence_id": f"public-rag:{item['item_id']}",
                "workload": _public_workload_match(item, workload),
                "ranking": rankings[scopes[item["item_id"]]],
                "latency": {
                    "status": status,
                    "fields": latency_fields,
                    "unknown_metrics": unknown_metrics,
                    "relative_violation": max((max(0, value) for value in deviations), default=None),
                    "scope": "same published experiment and series; not current deployment SLO compliance",
                },
                "configuration_basis": {
                    "experiment_id": experiment.get("item_id"),
                    "runtime": experiment.get("runtime"),
                    "configuration": {key: value for key, value in configuration.items() if key != "published_report"},
                    "source_pointer": experiment.get("source_pointer"),
                },
            }
        )

    def rank(annotation: dict[str, Any]) -> tuple[Any, ...]:
        return (
            *experiment_rank_key(annotation["ranking"]),
            annotation["evidence_id"],
        )

    annotations.sort(key=rank)
    by_id = {f"public-rag:{item['item_id']}": item for item in observations}
    return [by_id[annotation["evidence_id"]] for annotation in annotations], annotations


async def resolve_retrieval_hardware(
    cluster_server_id: str,
    model: str,
    facts: PlanningFacts,
    principal: Principal | None,
    *,
    hardware_snapshot: PlanningHardwareSnapshot | None = None,
) -> tuple[PlanningFacts, dict[str, Any]]:
    """Share verified target identity before parallel SQL retrieval, without AIC or history reads."""
    try:
        require_query_access(principal)
        async with asyncio.timeout(15):
            overview = (
                await hardware_snapshot.get(cluster_server_id)
                if hardware_snapshot is not None
                else await build_overview(registry.require_cluster(cluster_server_id))
            )
        target = _public_rag_hardware(overview)
        if target is None:
            logger.warning("event=planning_retrieval_hardware reason=ambiguous_hardware")
            return facts, {"status": "unavailable", "reason": "ambiguous_hardware"}
        profile, hardware = target
        hardware_data = overview.get("hardware") or {}
        gpu_count = hardware_data.get("gpuCount")
        vram_bytes = hardware_data.get("vramBytes")
        verified_vram = (
            vram_bytes / gpu_count / _GIB
            if isinstance(gpu_count, (int, float))
            and gpu_count > 0
            and isinstance(vram_bytes, (int, float))
            and vram_bytes > 0
            else 0
        )
        enriched = enrich_planning_requirements(
            replace(facts, vram_per_gpu_gib=verified_vram),
            model_name=model,
            hardware_model=hardware,
            profile_id=profile.id,
            model_config=facts.model_config_dict,
        )
        return replace(enriched, vram_per_gpu_gib=facts.vram_per_gpu_gib), {
            "status": "available",
            "hardware": hardware,
        }
    except PasswordChangeRequiredError:
        raise
    except (DomainError, ClusterOverviewError, OSError, TimeoutError) as error:
        logger.warning("event=planning_retrieval_hardware reason=%s", type(error).__name__)
        return facts, {"status": "unavailable", "reason": type(error).__name__}


async def resolve_public_rag_evidence(
    model_name: str,
    principal: Principal | None,
    *,
    cluster_server_id: str,
    planning_facts: PlanningFacts | None = None,
    hardware_snapshot: PlanningHardwareSnapshot | None = None,
) -> PlanningEvidence:
    """Read only published public evidence under the actual caller's global grant."""
    query = QueryRequest(
        question="Published deployment benchmark evidence",
        intent="comparison",
        filters=QueryFilters(model=model_name),
        limit=50,
        include_internal=False,
    )
    target_hardware: dict[str, Any] = {"cluster_id": cluster_server_id}
    try:
        require_query_access(principal)
        async with asyncio.timeout(15):
            overview = (
                await hardware_snapshot.get(cluster_server_id)
                if hardware_snapshot is not None
                else await build_overview(registry.require_cluster(cluster_server_id))
            )
            target = _public_rag_hardware(overview)
            if target is None:
                message = (
                    "Published benchmark evidence was not queried: the target cluster does not identify one "
                    "unambiguous accelerator model. Continuing with existing planning evidence."
                )
                logger.warning("Agentic published benchmark hardware unavailable for cluster %s", cluster_server_id)
                return PlanningEvidence(
                    id="public-rag:query",
                    source="public-benchmark-rag",
                    status="unavailable",
                    details={"code": "rag_hardware_unresolved", "message": message, "target_hardware": target_hardware},
                )
            profile, hardware_model = target
            target_hardware.update(profile_id=profile.id, model=hardware_model)
            dao = PublicBenchmarkRecordQueryDao()
            dao.planning_facts = planning_facts
            options = await run_in_threadpool(dao.hardware_options, query.filters)
            aliases = [
                name
                for name in options
                if _hardware_model_key(name, profile) == _hardware_model_key(hardware_model, profile)
            ]
            # Keep exact published labels in the request and citation; never collapse device variants.
            hardware_filter = hardware_model if hardware_model in aliases else (sorted(aliases) or [hardware_model])[0]
            query = query.model_copy(update={"filters": query.filters.model_copy(update={"hardware": hardware_filter})})
            response = await run_in_threadpool(
                PublicBenchmarkRecordQueryService(dao=dao).query,
                query,
                principal,
                experiment_limit=50 if planning_facts is not None else None,
            )
    except (ForbiddenError, UnauthenticatedError) as error:
        status = "forbidden"
        message = (
            "Published benchmark evidence was not queried: authenticated global published benchmark "
            "read permission is required."
        )
        details = {"code": error.code}
    except (DomainError, PublicationError, SQLAlchemyError, OSError, TimeoutError) as error:
        status = "unavailable"
        message = (
            "Published benchmark retrieval failed; continuing with existing planning evidence and supplementary AIC."
        )
        details = {"code": error.code if isinstance(error, DomainError) else type(error).__name__}
        logger.warning("Agentic published benchmark retrieval unavailable: %s", details["code"])
    else:
        status = "available" if response.evidence else "no_matches"
        message = (
            f"Published benchmark SQL observations: retrieved {len(response.evidence)} "
            f"for {model_name} on {hardware_filter}; "
            "applicable evidence takes precedence over AIC estimates."
            if response.evidence
            else f"Published benchmark SQL observations: no matches for {model_name} on {hardware_filter}; "
            "no cross-hardware fallback. "
            "Continuing with existing planning evidence and supplementary AIC."
        )
        payload = response.model_dump(mode="json")
        ranked, matches = rank_public_rag_evidence(payload["evidence"], planning_facts)
        payload["evidence"] = ranked
        workload = public_rag_workload(planning_facts) if planning_facts else {}
        targets = {
            metric: target
            for metric, target in (
                ("ttft", planning_facts.ttft_slo_ms if planning_facts else None),
                ("tpot", planning_facts.tpot_slo_ms if planning_facts else None),
            )
            if target is not None
        }
        details = {
            "response": payload,
            "retrieval": {
                "mode": "approximate_workload" if workload else "latency_targets" if targets else "model_hardware",
                "model_identity_aliases": model_identity_aliases(model_name),
                "all_matches": False,
                "workload": workload,
                "latency_targets_ms": targets,
                "matched_observations": response.matched_items,
                "matched_experiments": response.matched_experiments,
                "returned_experiments": response.returned_experiments,
                "experiment_limit": response.experiment_limit,
                "returned_observations": len(ranked),
                "truncated": response.truncated,
                "ranking": (
                    "explicit workload similarity and coverage, then lower comparable experiment latency (Pareto); "
                    "neither comparable workload nor valid latency: fallback references, not low-latency evidence"
                ),
            },
            "matches": matches,
        }
    return PlanningEvidence(
        id="public-rag:query",
        source="public-benchmark-rag",
        status=status,
        details={
            "query": query.model_dump(mode="json"),
            "target_hardware": target_hardware,
            "message": message,
            **details,
        },
    )


def with_public_rag_evidence(resolved: ResolvedPlanningFacts, evidence: PlanningEvidence) -> ResolvedPlanningFacts:
    """Retain the query outcome and pinned citations across generator/fallback paths."""
    response = evidence.details.get("response", {})
    matches = {item["evidence_id"]: item for item in evidence.details.get("matches", [])}
    observations = tuple(
        {
            "evidence_id": f"public-rag:{item['item_id']}",
            **item,
            **(
                {"planning_match": matches[f"public-rag:{item['item_id']}"]}
                if f"public-rag:{item['item_id']}" in matches
                else {}
            ),
        }
        for item in response.get("evidence", [])
    )
    return resolved.model_copy(
        update={
            "facts": replace(
                resolved.facts,
                public_rag_evidence=observations,
            ),
            "evidence": [*resolved.evidence, evidence],
            "trace": [
                {"phase": "public_rag", "status": evidence.status, "message": evidence.details["message"]},
                *resolved.trace,
            ],
        }
    )


async def resolve_planning_facts(
    cluster_server_id: str,
    model_name: str,
    requested: PlanningFacts,
    *,
    include_supplementary_evidence: bool = True,
    hardware_snapshot: PlanningHardwareSnapshot | None = None,
) -> ResolvedPlanningFacts:
    """Use a live cluster overview for hard constraints and record other evidence."""
    requested = resolve_workload_signals(requested)
    cluster = registry.require_cluster(cluster_server_id)
    overview = (
        await hardware_snapshot.get(cluster_server_id)
        if hardware_snapshot is not None
        else await build_overview(cluster)
    )
    hardware = overview.get("hardware") or {}
    available_gpus = int(hardware.get("availableGpuCount") or 0)
    gpu_count = int(hardware.get("gpuCount") or 0)
    vram_bytes = int(hardware.get("vramBytes") or 0)
    if gpu_count < 1 or vram_bytes < 1:
        raise ValueError("cluster overview does not report usable accelerator VRAM")
    selected_gpu_count = _select_gpu_capacity(requested, available_gpus, gpu_count)
    vram_per_gpu_gib = vram_bytes / gpu_count / _GIB
    memory_bytes = int(hardware.get("memoryBytes") or 0)
    memory_usage = hardware.get("memoryUsagePercent")
    cpu_buffer_gib = requested.cpu_buffer_gib
    if memory_bytes and isinstance(memory_usage, (int, float)):
        cpu_buffer_gib = max(0.0, memory_bytes * (1 - memory_usage / 100) / _GIB)

    cluster_evidence = PlanningEvidence(
        id=f"cluster-overview:{cluster.id}",
        source="cluster-overview",
        status="available",
        details={
            "cluster_id": cluster.id,
            "available_gpu_count": available_gpus,
            "total_gpu_count": gpu_count,
            "selected_gpu_count": selected_gpu_count,
            "capacity_mode": requested.hardware_capacity_mode,
            "vram_per_gpu_gib": vram_per_gpu_gib,
            "cpu_buffer_gib": cpu_buffer_gib,
        },
    )
    evidence = [cluster_evidence]
    if include_supplementary_evidence:
        evidence.extend(await _supplementary_evidence(model_name, requested, selected_gpu_count, hardware))

    model_config_dict = requested.model_config_dict
    if model_config_dict is None and model_name:
        loaded = load_model_config(model_name)
        if loaded is not None:
            model_config_dict = loaded.raw if hasattr(loaded, "raw") else getattr(loaded, "to_dict", lambda: None)()
            if model_config_dict is not None and isinstance(model_config_dict, dict) and include_supplementary_evidence:
                evidence.append(
                    PlanningEvidence(
                        id=f"capacity-planner:{model_name}",
                        source="capacity-planner",
                        status="available",
                        details={
                            "model_name": model_name,
                            "architectures": model_config_dict.get("architectures", []),
                            "num_attention_heads": model_config_dict.get("num_attention_heads"),
                        },
                    )
                )

    aic_predictions = tuple(
        prediction
        for item in evidence
        if item.id == "aic:search" and item.status == "available"
        for prediction in _aic_predictions(item.details.get("configs", []))
    )
    facts = resolve_workload_signals(
        PlanningFacts(
            model_weight_gib=requested.model_weight_gib,
            vram_per_gpu_gib=vram_per_gpu_gib,
            free_gpu_count=selected_gpu_count,
            cpu_buffer_gib=cpu_buffer_gib,
            required_cpu_buffer_gib=requested.required_cpu_buffer_gib,
            context_length=requested.context_length,
            gpu_memory_utilization=requested.gpu_memory_utilization,
            shared_prefix_ratio=requested.shared_prefix_ratio,
            prefill_heavy=requested.prefill_heavy,
            use_case=requested.use_case,
            streaming_admission=requested.streaming_admission,
            ttft_slo_ms=requested.ttft_slo_ms,
            tpot_slo_ms=requested.tpot_slo_ms,
            end_to_end_latency_slo_ms=requested.end_to_end_latency_slo_ms,
            operator_preference=requested.operator_preference,
            vllm_arguments=requested.vllm_arguments,
            evidence_ids=tuple(item.id for item in evidence),
            workload_profile=requested.workload_profile,
            aic_predictions=aic_predictions,
            hardware_capacity_mode=requested.hardware_capacity_mode,
            custom_gpu_count=requested.custom_gpu_count,
            model_name=model_name or requested.model_name,
            model_config_dict=model_config_dict,
            public_rag_evidence=requested.public_rag_evidence,
            configuration_cases=requested.configuration_cases,
            configuration_case_status=requested.configuration_case_status,
            requirements=requested.requirements,
            objective=requested.objective,
            max_num_seqs=requested.max_num_seqs,
        )
    )
    discovered = _public_rag_hardware(overview)
    facts = enrich_planning_requirements(
        facts,
        model_name=model_name,
        hardware_model=discovered[1] if discovered is not None else None,
        profile_id=discovered[0].id if discovered is not None else None,
        device_count=selected_gpu_count if discovered is not None else None,
        model_config=model_config_dict,
    )
    resolved = ResolvedPlanningFacts(
        facts=facts,
        cluster_snapshot=overview,
        evidence=evidence,
        trace=[
            {
                "phase": "workload",
                "status": "complete",
                "profile": asdict(facts.workload_profile) if facts.workload_profile else None,
                "ttft_slo_ms": facts.ttft_slo_ms,
                "tpot_slo_ms": facts.tpot_slo_ms,
                "context_length": facts.context_length,
            },
            {
                "phase": "facts",
                "status": "complete",
                "available_gpu_count": available_gpus,
                "selected_gpu_count": selected_gpu_count,
                "vram_per_gpu_gib": vram_per_gpu_gib,
                "cpu_buffer_gib": cpu_buffer_gib,
                "evidence": [{"id": item.id, "status": item.status} for item in evidence],
                "aic_prediction_count": len(aic_predictions),
            },
            {
                "phase": "aic",
                "status": "requested" if include_supplementary_evidence else "skipped",
                "request": {
                    "model_name": model_name,
                    "gpu_count": max(selected_gpu_count, 1),
                    "mean_input_tokens": int(facts.workload_profile.mean_input_tokens)
                    if facts.workload_profile and facts.workload_profile.mean_input_tokens
                    else DEFAULT_INPUT_TOKENS,
                    "mean_output_tokens": int(facts.workload_profile.mean_output_tokens)
                    if facts.workload_profile and facts.workload_profile.mean_output_tokens
                    else DEFAULT_OUTPUT_TOKENS,
                    "target_concurrency": facts.workload_profile.concurrency if facts.workload_profile else None,
                    "target_request_rate": facts.workload_profile.request_rate if facts.workload_profile else None,
                    "ttft_target_ms": facts.ttft_slo_ms,
                    "tpot_target_ms": facts.tpot_slo_ms,
                }
                if include_supplementary_evidence
                else None,
                "support_status": next((item.status for item in evidence if item.id == "aic:support"), "not_requested"),
                "search_status": next((item.status for item in evidence if item.id == "aic:search"), "not_requested"),
                "prediction_count": len(aic_predictions),
            },
        ],
    )
    logger.info(
        "Agentic facts cluster=%s selected_gpus=%d aic_predictions=%d evidence=%s",
        cluster_server_id,
        selected_gpu_count,
        len(aic_predictions),
        [(item.id, item.status) for item in evidence],
    )
    return resolved


def _select_gpu_capacity(requested: PlanningFacts, available_gpus: int, gpu_count: int) -> int:
    if requested.hardware_capacity_mode == "free":
        return available_gpus
    if requested.hardware_capacity_mode == "all":
        return gpu_count
    if requested.custom_gpu_count is None or requested.custom_gpu_count < 1:
        raise ValueError("custom GPU capacity requires a positive custom_gpu_count")
    if requested.custom_gpu_count > gpu_count:
        raise ValueError("custom GPU capacity cannot exceed total cluster GPUs")
    return requested.custom_gpu_count


def _aic_system(hardware: dict[str, Any]) -> str:
    profiles = {profile.id: profile for profile in all_profiles()}
    systems = []
    for accelerator in hardware.get("accelerators", []):
        profile = profiles.get(accelerator.get("id"))
        systems.append(profile.planning.aic_system_for_models(accelerator.get("models") or []) if profile else None)
    if not systems or systems[0] is None or None in systems or len(set(systems)) != 1:
        raise ValueError("Cluster hardware does not identify a single supported AIC system")
    return systems[0]


class _JointCandidate(TypedDict):
    provider_ref: str
    tensor_parallel_size: int
    replicas: int
    prefill_tensor_parallel_size: int | None
    prefill_replicas: int | None
    cache_gib: float | None
    prefix_routing: bool
    used_gpus: int
    optimization_score: float
    metrics: dict[str, float | None]


def joint_candidate_rank_key(row: _JointCandidate) -> tuple[float, int, int]:
    """Order joint-search candidates by 1-decimal score, more optimizations, then fewer GPUs."""
    return (
        -round(row["optimization_score"], 1),
        -sum((row["cache_gib"] is not None, row["prefix_routing"], row["provider_ref"] == "pd-disaggregation")),
        row["used_gpus"],
    )


def _joint_attempt_config(
    base: dict[str, Any],
    worker: dict[str, Any],
    *,
    mode: str,
    roles: tuple[str, ...],
    tensor_choices: list[int],
    replicas_by_tp: dict[int, list[int]],
    host_blocks: int | None,
    bytes_per_token: int | str,
) -> dict[str, Any]:
    kv_cache = {**worker["kv_cache"], "bytes_per_token": bytes_per_token}
    if host_blocks is not None:
        kv_cache["host_offload"] = {
            "scope": "dp_rank_local",
            "num_host_blocks": host_blocks,
            "d2h_bandwidth_gbps": 32,
            "h2d_bandwidth_gbps": 32,
        }
    worker_config = {
        **worker,
        "parallelism": {
            "preset": False,
            "replicas": {"choices": sorted({r for tp in tensor_choices for r in replicas_by_tp[tp]})},
            "tensor": {"choices": tensor_choices},
            "pipeline": {"choices": [1]},
            "attention_data": {"choices": [1]},
        },
        "kv_cache": kv_cache,
    }
    return {
        **base,
        "engine": {**base["engine"], "mode": mode, "workers": dict.fromkeys(roles, worker_config)},
        "optimizer": {
            "algorithm": "random",
            "max_trials": 15 if len(tensor_choices) > 1 else 12,
            "parallelism": 1,
            "seed": 42,
        },
    }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        return None
    return float(value)


def _joint_report_candidates(
    report: dict[str, Any],
    config: dict[str, Any],
    replicas_by_tp: dict[int, list[int]],
    kv_by_tp: dict[int, int],
    targets: dict[str, float],
    qps: float | None,
) -> tuple[list[_JointCandidate], str | None]:
    engine = config["engine"]
    roles = tuple(engine["workers"])
    planned_worker = engine["workers"][roles[0]]
    tensor_choices = planned_worker["parallelism"]["tensor"]["choices"]
    kv_cache = planned_worker["kv_cache"]
    block_size = kv_cache["block_size"]
    host_blocks = kv_cache.get("host_offload", {}).get("num_host_blocks")
    router = config["router"]["policy"]
    allowed_routers = router["choices"] if isinstance(router, dict) else [router]
    rate_metric = "goodput_request_throughput_rps" if targets else "request_throughput_rps"
    candidates: dict[tuple[int, ...], _JointCandidate] = {}
    raw_scores: dict[tuple[int, ...], float] = {}
    for row in report["candidates"]:
        if row["status"] != "feasible":
            continue
        prediction = row["prediction_config"]
        workers = {role: prediction["engine"]["workers"][role] for role in roles}
        router_policy = prediction["router"]["policy"]
        if router_policy not in allowed_routers:
            raise ValueError("Joint recommendation result returned a router policy outside the search space.")
        if any(
            worker["kv_cache"].get("host_offload", {}).get("num_host_blocks") != host_blocks
            if host_blocks is not None
            else "host_offload" in worker["kv_cache"]
            for worker in workers.values()
        ):
            raise ValueError("Joint recommendation result lost its CPU KV offload configuration.")
        worker_tps = {worker["parallelism"]["tensor"] for worker in workers.values()}
        if not worker_tps.issubset(tensor_choices):
            raise ValueError("Joint recommendation returned tensor parallelism outside the search space.")
        if (
            host_blocks is not None
            and len(tensor_choices) > 1
            and any(
                worker["kv_cache"]["block_size"] != block_size
                or worker["kv_cache"]["bytes_per_token"] != kv_by_tp[worker["parallelism"]["tensor"]]
                for worker in workers.values()
            )
        ):
            return [], "Automatic KV geometry differs from the per-TP cache calculation."
        # Keep the symmetric P/D and per-TP replica search space.
        if len(worker_tps) != 1:
            continue
        tp = next(iter(worker_tps))
        replicas = {role: worker["parallelism"]["replicas"] for role, worker in workers.items()}
        if any(count not in replicas_by_tp[tp] for count in replicas.values()):
            continue
        metrics = row["metrics"]
        if any(
            (actual := _finite_number(metrics.get(key))) is None or actual > value for key, value in targets.items()
        ):
            continue
        if qps is not None and ((rate := _finite_number(metrics.get(rate_metric))) is None or rate < qps):
            continue
        used_gpus = _finite_number(row.get("used_gpus"))
        score = _finite_number(row.get("score"))
        if used_gpus is None or not used_gpus.is_integer() or used_gpus < 1 or score is None:
            continue
        aggregated = engine["mode"] == "aggregated"
        prefix_routing = router_policy == "kv_router"
        key = (tp, *replicas.values(), prefix_routing)
        existing = candidates.get(key)
        if existing is not None and (score, -used_gpus) <= (raw_scores[key], -existing["used_gpus"]):
            continue
        raw_scores[key] = score
        candidates[key] = {
            "provider_ref": "optimized-baseline" if aggregated else "pd-disaggregation",
            "tensor_parallel_size": tp,
            "replicas": replicas["aggregated" if aggregated else "decode"],
            "prefill_tensor_parallel_size": None if aggregated else tp,
            "prefill_replicas": replicas.get("prefill"),
            "cache_gib": host_blocks * block_size * kv_by_tp[tp] * tp / _GIB if host_blocks is not None else None,
            "prefix_routing": prefix_routing,
            "used_gpus": int(used_gpus),
            "optimization_score": round(score, 1),
            "metrics": {
                key: _finite_number(metrics.get(key))
                for key in (
                    "p95_ttft_ms",
                    "p95_tpot_ms",
                    "p95_e2e_latency_ms",
                    "request_throughput_rps",
                    "goodput_request_throughput_rps",
                )
            },
        }
    return list(candidates.values()), None


def _resolve_joint_workload(facts: PlanningFacts) -> tuple[int, int, float, int, float | None]:
    """Validate and resolve token counts, shared-prefix ratio, and load for joint search."""
    profile = facts.workload_profile
    input_value = profile.mean_input_tokens if profile and profile.mean_input_tokens else DEFAULT_INPUT_TOKENS
    output_value = profile.mean_output_tokens if profile and profile.mean_output_tokens else DEFAULT_OUTPUT_TOKENS
    input_tokens, output_tokens = int(input_value), int(output_value)
    if (input_tokens, output_tokens) != (input_value, output_value):
        raise ValueError("Joint recommendation requires whole input and output token counts.")
    input_is_default = not profile or not profile.mean_input_tokens
    output_is_default = not profile or not profile.mean_output_tokens
    if input_tokens + output_tokens > facts.context_length:
        if input_is_default and output_is_default:
            output_tokens = min(output_tokens, max(1, facts.context_length // 5))
            input_tokens = min(input_tokens, max(1, facts.context_length - output_tokens))
        elif input_is_default:
            input_tokens = max(1, facts.context_length - output_tokens)
        elif output_is_default:
            output_tokens = max(1, facts.context_length - input_tokens)
    if input_tokens + output_tokens > facts.context_length:
        raise ValueError("Joint recommendation workload exceeds the model context length.")
    if profile and profile.shared_prefix_ratio is not None:
        shared_prefix_ratio = profile.shared_prefix_ratio
    else:
        shared_prefix_ratio = min(1.0, max(_DEFAULT_SHARED_PREFIX_RATIO, _MIN_SHARED_PREFIX_TOKENS / input_tokens))
    if not 0 <= shared_prefix_ratio <= 1:
        raise ValueError("Joint recommendation shared-prefix ratio must be between 0 and 1.")
    if shared_prefix_ratio > 0 and input_tokens * shared_prefix_ratio < _MIN_SHARED_PREFIX_TOKENS:
        raise ValueError("Joint recommendation needs at least one 16-token shared block.")
    concurrency_value = profile.concurrency if profile else None
    qps = profile.request_rate if profile else None
    if concurrency_value is not None and qps is not None:
        raise ValueError("Joint recommendation requires either concurrency or QPS, not both.")
    if qps is not None and (_finite_number(qps) is None or qps <= 0):
        raise ValueError("Joint recommendation requires a positive finite QPS.")
    if concurrency_value is not None and (
        _finite_number(concurrency_value) is None
        or not 1 <= concurrency_value <= 1024
        or int(concurrency_value) != concurrency_value
    ):
        raise ValueError("Joint recommendation requires whole-number concurrency between 1 and 1024.")
    concurrency = int(concurrency_value) if concurrency_value is not None else 1
    return input_tokens, output_tokens, shared_prefix_ratio, concurrency, qps


async def manual_joint_search(
    resolved: ResolvedPlanningFacts,
    model: str,
    *,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    provider_ref: str | None,
    allow_cpu_offload: bool = True,
    allow_prefix_routing: bool = True,
    require_cpu_offload: bool = False,
) -> PlanningEvidence:
    from aisim.capacity import estimate_kv_bytes_per_token
    from aisim.sweeper.kv_estimate import NoPerfDatabase, resolve_backend_version

    facts = resolved.facts
    if not allow_cpu_offload and not allow_prefix_routing:
        raise ValueError("Joint recommendation requires CPU KV offload or prefix routing to be searchable.")
    if facts.free_gpu_count < 1:
        raise ValueError("Joint recommendation requires available accelerators.")
    if provider_ref not in {None, "optimized-baseline", "pd-disaggregation"}:
        raise ValueError("Joint recommendation supports aggregated vLLM or P/D serving.")
    input_tokens, output_tokens, shared_prefix_ratio, concurrency, qps = _resolve_joint_workload(facts)
    hardware = _aic_system(resolved.cluster_snapshot.get("hardware") or {})
    try:
        backend_version = resolve_backend_version(hardware, "vllm")
    except NoPerfDatabase as error:
        raise ValueError(f"No AISimulate vLLM performance database is available for {hardware}.") from error
    block_size = 16
    load = (
        {"type": "constant_rate", "sessions_per_second": qps * 1.05 / 2}
        if qps is not None
        else {"type": "concurrency", "concurrency": concurrency}
    )
    budget = min(8.0, facts.cpu_buffer_gib * CPU_CACHE_BUFFER_SHARE / facts.free_gpu_count) if allow_cpu_offload else 0
    offload_search_enabled = allow_cpu_offload and budget >= 1
    if (require_cpu_offload or (allow_cpu_offload and not allow_prefix_routing)) and not offload_search_enabled:
        raise ValueError("Joint recommendation needs at least 1 GiB of CPU cache budget per possible replica.")
    if allow_cpu_offload and not offload_search_enabled:
        logger.info(
            "Manual joint recommendation: skipping CPU KV offload because the per-replica budget is below 1 GiB."
        )
    targets = {
        key: value
        for key, value in {
            "p95_ttft_ms": facts.ttft_slo_ms,
            "p95_tpot_ms": facts.tpot_slo_ms,
            "p95_e2e_latency_ms": facts.end_to_end_latency_slo_ms,
        }.items()
        if value is not None
    }
    optimization_target = {
        "balanced": "throughput_per_gpu",
        "latency": "e2e_latency",
        "throughput": "throughput",
        "cost": "min_gpus",
        "reliability": "min_gpus",
    }[facts.objective]
    if optimization_target == "min_gpus" and not targets:
        raise ValueError("Joint recommendation needs at least one latency target to minimize accelerators.")
    if facts.end_to_end_latency_slo_ms is not None:
        native_sla = {"e2e_ms": facts.end_to_end_latency_slo_ms}
    else:
        native_sla = {
            key: value
            for key, value in {
                "ttft_ms": facts.ttft_slo_ms,
                "itl_ms": facts.tpot_slo_ms,
            }.items()
            if value is not None
        }
    constraints: dict[str, int | float] = {"max_candidate_gpus": facts.free_gpu_count}
    if qps is not None and optimization_target == "min_gpus":
        constraints["min_goodput_rps"] = qps
    modes = [
        mode
        for mode, provider, minimum in (
            ("aggregated", "optimized-baseline", 1),
            ("disaggregated", "pd-disaggregation", 2),
        )
        if (provider_ref is None or provider == provider_ref) and facts.free_gpu_count >= minimum
    ]

    replicas_by_tp = {
        tp: sorted({min(count, limit) for count in (1, 2, 4, 8, limit)})
        for tp in (1, 2, 4, 8)
        if (limit := facts.free_gpu_count // tp)
    }
    base_config = {
        "traffic": {
            "source": {
                "type": "synthetic-session",
                "new_input_tokens_per_turn": input_tokens,
                "output_tokens_per_turn": output_tokens,
                "session": {"turns": 2, "prefix_groups": 8, "shared_prefix_ratio": shared_prefix_ratio},
            },
            "load": load,
            "stop": {"sessions": max(64, 4 * concurrency)},
        },
        "engine": {
            "model": model,
            "hardware": hardware,
            "backend": "vllm",
            "backend_version": backend_version,
            "context_length": facts.context_length,
        },
        "router": (
            {"policy": {"choices": ["round_robin", "kv_router"]}, "prefill_load_model": {"type": {"choices": ["none"]}}}
            if allow_prefix_routing
            else {"policy": "round_robin"}
        ),
        "optimization": {"target": optimization_target, "constraints": constraints},
        **({"evaluation": {"sla": native_sla}} if targets else {}),
    }
    worker = {
        "scheduler": {"max_sequences": max_num_seqs, "max_batched_tokens": max_num_batched_tokens},
        "kv_cache": {
            "block_size": block_size,
            "prefix_caching": True,
            "capacity": {"type": "default", "memory_fraction": facts.gpu_memory_utilization},
        },
    }

    async def recommend_mode(
        mode: str,
        offload_enabled: bool,
        kv_by_tp: dict[int, int],
        blocks_by_tp: dict[int, int],
    ) -> tuple[list[dict[str, Any]], list[_JointCandidate]]:
        roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
        tps = [tp for tp in replicas_by_tp if facts.free_gpu_count // tp >= len(roles)]
        if offload_enabled:
            tps = [tp for tp in tps if tp in blocks_by_tp]

        async def recommend(tensor_choices: list[int]) -> tuple[dict[str, Any], list[_JointCandidate]]:
            first_tp = tensor_choices[0]
            config = _joint_attempt_config(
                base_config,
                worker,
                mode=mode,
                roles=roles,
                tensor_choices=tensor_choices,
                replicas_by_tp=replicas_by_tp,
                host_blocks=blocks_by_tp[first_tp] if offload_enabled else None,
                bytes_per_token=kv_by_tp[first_tp] if offload_enabled and len(tensor_choices) == 1 else "auto",
            )
            logger.info(
                "Manual joint recommendation: mode=%s tp=%s cpu_kv_offload=%s prefix_routing=%s load=%s target=%s",
                mode,
                tensor_choices,
                offload_enabled,
                allow_prefix_routing,
                load,
                optimization_target,
            )
            attempt: dict[str, Any] = {"input": config}
            try:
                report = await dynamo_recommend(config)
            except AICDynamoUnsupportedTopologyError as error:
                attempt["unsupported"] = str(error)
                return attempt, []
            attempt["counts"] = report.get("counts")
            candidates, fallback = _joint_report_candidates(report, config, replicas_by_tp, kv_by_tp, targets, qps)
            if fallback is not None:
                attempt["fallback_reason"] = fallback
            return attempt, candidates

        runs: list[dict[str, Any]] = []
        results: list[_JointCandidate] = []
        if len(tps) > 1 and (not offload_enabled or len({blocks_by_tp[tp] for tp in tps}) == 1):
            attempt, results = await recommend(tps)
            runs.append(attempt)
            if results:
                return runs, results
            reason = attempt.get("unsupported") or attempt.get("fallback_reason") or "No eligible merged candidate."
            attempt["fallback_reason"] = reason
            logger.info("Manual joint recommendation: mode=%s falling back to pinned TP: %s", mode, reason)
        for tp in tps:
            attempt, candidates = await recommend([tp])
            runs.append(attempt)
            results.extend(candidates)
        return runs, results

    try:
        async with asyncio.timeout(240):
            kv_by_tp, blocks_by_tp = {}, {}
            if offload_search_enabled:
                for tp in (1, 2, 4, 8):
                    if tp > facts.free_gpu_count:
                        break
                    kv_bytes = await asyncio.to_thread(estimate_kv_bytes_per_token, model, tp_size=tp, pp_size=1)
                    host_blocks = int(budget * _GIB) // (block_size * kv_bytes * tp)
                    if host_blocks:
                        kv_by_tp[tp], blocks_by_tp[tp] = kv_bytes, host_blocks
            offload_variants = [False, True] if offload_search_enabled else [False]
            tasks = [
                asyncio.create_task(recommend_mode(mode, offload, kv_by_tp, blocks_by_tp))
                for mode in modes
                for offload in offload_variants
            ]
            try:
                outcomes = await asyncio.gather(*tasks)
            finally:
                pending = [task for task in tasks if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
    except (TimeoutError, AICError, KeyError, TypeError) as error:
        logger.warning("Manual joint recommendation failed: %s", error)
        message = error.public_message if isinstance(error, AICError) else None
        raise ValueError(message or "AISimulate Dynamo failed to return a complete joint recommendation.") from error
    configs = [attempt for attempts, _ in outcomes for attempt in attempts]
    results = [candidate for _, candidates in outcomes for candidate in candidates]
    if not results:
        if configs and all("unsupported" in config for config in configs):
            raise ValueError("AISimulate has no supported topology for this joint search on the selected hardware.")
        raise ValueError("No evaluated topology met the selected joint-search feature constraints.")
    return PlanningEvidence(
        id=JOINT_SEARCH_ID,
        source="aic",
        status="available",
        details={
            "runs": configs,
            "candidates": sorted(results, key=joint_candidate_rank_key),
            "optimization_target": optimization_target,
            "simulated_p95_targets": targets,
            "deployment_router": "llm-d EPP",
            "feature_search": {
                "cpu_kv_offload": offload_search_enabled,
                "prefix_routing": allow_prefix_routing,
                "cpu_kv_offload_skip_reason": (
                    "Insufficient per-replica CPU memory budget."
                    if allow_cpu_offload and not offload_search_enabled
                    else None
                ),
            },
            "deployment_slo_verified": False,
        },
    )


async def _supplementary_evidence(
    model_name: str,
    facts: PlanningFacts,
    gpu_count: int,
    hardware: dict[str, Any],
) -> list[PlanningEvidence]:
    evidence: list[PlanningEvidence] = []
    aic_details: dict[str, Any] = {"reason": "hardware_mapping_unavailable"}
    try:
        request = AICRequest(
            aic_system_name=_aic_system(hardware),
            model_name=model_name,
            gpu_count=max(gpu_count, 1),
            mean_input_tokens=int(facts.workload_profile.mean_input_tokens)
            if facts.workload_profile and facts.workload_profile.mean_input_tokens
            else DEFAULT_INPUT_TOKENS,
            mean_output_tokens=int(facts.workload_profile.mean_output_tokens)
            if facts.workload_profile and facts.workload_profile.mean_output_tokens
            else DEFAULT_OUTPUT_TOKENS,
            target_concurrency=facts.workload_profile.concurrency if facts.workload_profile else None,
            target_request_rate=facts.workload_profile.request_rate if facts.workload_profile else None,
            ttft_target_ms=facts.ttft_slo_ms,
            tpot_target_ms=facts.tpot_slo_ms,
            max_candidates=max(1, min(int(facts.max_candidates or 3), 10)),
        )
        aic_details = {
            "reason": "aic_support_unavailable",
            "system": request.aic_system_name,
            "database_mode": request.aic_database_mode,
        }
        support = await check_support(request)
        evidence.append(
            PlanningEvidence(
                id="aic:support",
                source="aic",
                status="available",
                details=support.model_dump(),
            )
        )
        if support.supported:
            aic_details["reason"] = "aic_prediction_unavailable"
            prediction = await search(request, for_planning=True)
            prediction_data = prediction.model_dump()
            if not prediction_data.get("configs"):
                if "planning_search_options" in prediction_data:
                    aic_details["planning_search_options"] = prediction_data["planning_search_options"]
                raise AICError("AISimulate returned no predictions for the requested system and database mode")
            evidence.append(
                PlanningEvidence(
                    id="aic:search",
                    source="aic",
                    status="available",
                    details=prediction_data,
                )
            )
        elif facts.workload_profile and facts.workload_profile.request_rate is not None:
            raise ValueError(
                "AIC does not support this model and hardware. Choose a supported source or clear the load target."
            )
    except AICPlanningPolicyError as error:
        raise ValueError(str(error)) from error
    except (AICError, ValueError) as error:
        # Concurrency can still size replicas from KV capacity; a request rate has no AIC-free model.
        if facts.workload_profile and facts.workload_profile.request_rate is not None:
            raise ValueError(f"AIC load-target prediction failed: {error}") from error
        evidence.append(
            PlanningEvidence(
                id="aic:search" if aic_details["reason"] == "aic_prediction_unavailable" else "aic:support",
                source="aic",
                status="unavailable",
                details=aic_details,
            )
        )
    evidence.extend(
        PlanningEvidence(
            id=identity,
            source=source,
            status="unavailable",
            details={"reason": "unscoped_history_disabled", "replacement": "configuration-cases:query"},
        )
        for identity, source in (("deploy-history", "deploy-history"), ("simulation-history", "simulation"))
    )
    return evidence


def _aic_predictions(configs: list[dict[str, Any]]) -> list[AICCandidatePrediction]:
    """Normalize only AIC configurations that can match Prism's bounded topologies."""
    predictions: list[AICCandidatePrediction] = []
    for config in configs:
        try:
            mode = config.get("mode")
            if mode == "agg":
                predictions.append(
                    AICCandidatePrediction(
                        mode="agg",
                        tensor_parallel_size=int(config["tp"]),
                        replicas=int(config["replicas"]),
                        ttft_ms=_positive_float(config.get("ttft_ms")),
                        tpot_ms=_positive_float(config.get("tpot_ms")),
                        throughput_tokens_per_sec=_positive_float(config.get("throughput_tokens_per_sec")),
                    )
                )
            elif mode == "disagg":
                predictions.append(
                    AICCandidatePrediction(
                        mode="disagg",
                        tensor_parallel_size=int(config["decode_tp"]),
                        replicas=int(config["decode_replicas"]),
                        prefill_tensor_parallel_size=int(config["prefill_tp"]),
                        prefill_replicas=int(config["prefill_replicas"]),
                        ttft_ms=_positive_float(config.get("ttft_ms")),
                        tpot_ms=_positive_float(config.get("tpot_ms")),
                        throughput_tokens_per_sec=_positive_float(config.get("throughput_tokens_per_sec")),
                    )
                )
        except (KeyError, TypeError, ValueError):
            continue
    return predictions


def _positive_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if numeric > 0 else None
