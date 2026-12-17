"""Evaluate ready deployments with the local llm-d-benchmark CLI."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from uuid import UUID, uuid4

import yaml
from fastapi import APIRouter, Body, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from llm_d_lens.api.problems import problem
from llm_d_lens.auth.access import (
    current_principal,
    owner_for_create,
    require_cluster_access,
    resource_readable,
)
from llm_d_lens.auth.policy import authorize
from llm_d_lens.cluster import deployment_runtime_overrides, require_active_session, sessions
from llm_d_lens.cluster import registry as cluster_registry
from llm_d_lens.cluster.deployment_source import resolve_cluster_benchmark_source
from llm_d_lens.configuration.manifest_facts import _invocation_tokens, _option, workload_roles
from llm_d_lens.configuration.service import get_configuration_artifact
from llm_d_lens.core.exceptions import ForbiddenError
from llm_d_lens.db.dao.evaluate_run import EvaluateRunDao
from llm_d_lens.db.dao.evaluate_workflow import EvaluateWorkflowDao
from llm_d_lens.db.evaluate_persistence_models import EvaluateRunRecord, EvaluateWorkflowRecord
from llm_d_lens.deploy import capabilities
from llm_d_lens.deploy.application import cluster_deployment_source, deployment_run_manager
from llm_d_lens.deploy.capabilities import (
    DeploymentAdminSetupRequiredError,
    DeploymentCapabilityUnavailableError,
    DeploymentCapabilityValidationError,
    DeploymentClusterAuthError,
    provider_supports,
)
from llm_d_lens.deploy.contracts import (
    DeployableConfiguration,
    DeploymentRunCreateRequest,
    DeploymentStatus,
    RuntimeBinding,
)
from llm_d_lens.deploy.data_plane import deployment_uses_shared_gateway
from llm_d_lens.deploy.executions import DeploymentCleanupPermissionDenied
from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError
from llm_d_lens.deploy.usage import exempt_usage, register_usage_probe
from llm_d_lens.evaluation.api_models import (
    BenchmarkArtifactListResponse,
    BenchmarkDefaultsResponse,
    BenchmarkRunListResponse,
    BenchmarkRunResponse,
    BenchmarkScenarioCatalogResponse,
    BenchmarkTimingResponse,
    EvaluationAIDiagnosisResponse,
    EvaluationCancelResponse,
    EvaluationDetailsResponse,
    EvaluationWorkflowListResponse,
    EvaluationWorkflowResponse,
    evaluation_problem_responses,
)
from llm_d_lens.evaluation.benchmark_evidence import (
    LIFECYCLE_ARTIFACT_NAME,
    capture_benchmark_context,
    ingest_evaluate_run,
    read_lifecycle_artifact,
    summarize_lifecycle,
    verify_benchmark_context,
)
from llm_d_lens.evaluation.comparison import (
    matrix_comparison as _matrix_comparison,
)
from llm_d_lens.evaluation.comparison import (
    rate_stage_comparison as _rate_stage_comparison,
)
from llm_d_lens.evaluation.execution import case_benchmark_request, execute_case_benchmark
from llm_d_lens.evaluation.harness_watch import watch_harness
from llm_d_lens.evaluation.models import (
    SCENARIO_PRESET_CATALOG,
    AutoTuneSpec,
    BenchmarkSpec,
    ConcurrencyStage,
    DatasetSourceSpec,
    EvaluateRunRequest,
    EvaluateWorkflowRequest,
    EvaluationAIDiagnosisRequest,
    EvaluationCreateRequest,
    EvaluationPlanConfirmation,
    EvaluationRetryRequest,
    RateStage,
    SharedPrefixWorkloadSpec,
    WorkloadMatrixPoint,
    validate_inline_workload,
)
from llm_d_lens.evaluation.ownership import evaluation_lock, owned_control, owned_execution
from llm_d_lens.evaluation.request_evidence import apply_request_evidence, enable_request_reports
from llm_d_lens.evaluation.timing import benchmark_timing
from llm_d_lens.evaluation.workflow_state import TERMINAL_EVALUATION_STATUSES as _TERMINAL_EVALUATE_STATUSES
from llm_d_lens.hardware.registry import all_profiles
from llm_d_lens.hardware.resolver import (
    configuration_resource_request,
    deployment_mode,
    resolve_by_accelerator_key,
    resolve_by_device_class,
    resolve_by_node_label,
    resolve_by_resource,
    resolve_configuration_profile,
)
from llm_d_lens.hardware.telemetry import _selector, parse_device_metrics
from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum
from llm_d_lens.infrastructure.artifacts.store import register_artifacts
from llm_d_lens.infrastructure.hostos import current_host
from llm_d_lens.infrastructure.kubernetes import validate_namespace
from llm_d_lens.infrastructure.kubernetes.proxy import api_server_host
from llm_d_lens.infrastructure.process import CommandNotFoundError
from llm_d_lens.infrastructure.process import spawn as _process_spawn
from llm_d_lens.infrastructure.storage.paths import storage_path
from llm_d_lens.model_service.resolution import resolve_model_service_target
from llm_d_lens.monitoring.deployment import service as deployment_monitoring
from llm_d_lens.monitoring.kv_trace.collector import KVTraceCollector
from llm_d_lens.monitoring.profiling.service import (
    collect_benchmark_observability,
    wait_for_deployment_metrics,
)
from llm_d_lens.monitoring.prometheus import (
    create_prometheus_client,
    query_vector,
    resolve_prometheus_endpoint,
)
from llm_d_lens.monitoring.service_links import is_forbidden_error, redact_monitoring_error
from llm_d_lens.versions import router_chart_version, stack

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/evaluate", tags=["evaluate"])

_store = deployment_run_manager.store
_application_root = Path(__file__).resolve().parents[2]
_results_root = storage_path("data", "artifacts", "evaluations")
_runs_directory = storage_path("data", "metadata", "evaluations")
_benchmark_directory = _runs_directory / "runs"
_workflow_directory = _runs_directory / "workflows"
_benchmark_directory.mkdir(parents=True, exist_ok=True)
_workflow_directory.mkdir(parents=True, exist_ok=True)
_benchmark_records = EvaluateRunDao()
_workflow_records = EvaluateWorkflowDao()
_tasks: dict[str, asyncio.Task[None]] = {}
_workflow_tasks: dict[str, asyncio.Task[None]] = {}
_active_workflows: dict[str, dict] = {}
#: Run-only model access tokens (never persisted) keyed by benchmark run id.
_run_api_keys: dict[str, str] = {}
_benchmark_install_lock = asyncio.Lock()


def _timeout_from_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)) or default)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


_MONITORING_PREPARE_TIMEOUT = 600.0
_OBSERVABILITY_COLLECT_TIMEOUT = 120.0
#: Post-run steps that used to be unbounded. Overridable for tests/operators.
_KV_CAPTURE_FINISH_TIMEOUT = _timeout_from_env("LENS_BENCHMARK_KV_FINISH_TIMEOUT_SECONDS", 120.0)
_BENCHMARK_ENRICH_TIMEOUT = _timeout_from_env("LENS_BENCHMARK_ENRICH_TIMEOUT_SECONDS", 120.0)
_BENCHMARK_VERIFY_TIMEOUT = _timeout_from_env("LENS_BENCHMARK_VERIFY_TIMEOUT_SECONDS", 120.0)


def _record_benchmark_warning(run: dict, message: str) -> None:
    warnings = run.setdefault("warnings", [])
    if message not in warnings:
        warnings.append(message)


_BENCHMARK_REPOSITORY = "https://github.com/llm-d/llm-d-benchmark.git"
_BENCHMARK_REVISION = stack().llm_d_lensmark
_BENCHMARK_PLANNER = "git+https://github.com/llm-d-incubation/llm-d-planner.git@v0.1.0"
# llm-d-benchmark owns its component versions (its `chartVersions` defaults);
# Lens only pins the shared llm-d-router release so benchmark and deployment
# runs stay on the same router.
_BENCHMARK_VERSION_OVERRIDES = (f"chartVersions.llmDRouter={router_chart_version()}",)
# Default concurrency sweep for a matrix point when the caller doesn't supply its own
# concurrency_stages: closed-loop (inference-perf `type: concurrent`) stages, each run
# in the same llmdbenchmark invocation and read back individually via its own
# stage_<index>_lifecycle_metrics.json.
_DEFAULT_CONCURRENCY_STAGES = (
    ConcurrencyStage(concurrency=1, num_requests=32),
    ConcurrencyStage(concurrency=8, num_requests=96),
    ConcurrencyStage(concurrency=32, num_requests=96),
    ConcurrencyStage(concurrency=64, num_requests=192),
)


def _cluster_benchmark_runtime(session_id: str) -> dict[str, str | None]:
    """Use the selected cluster's registered benchmark checkout."""
    session = require_active_session(session_id)
    cluster = cluster_registry.require_cluster(session.server_id)
    return resolve_cluster_benchmark_source(cluster)


def _validate_evaluation_capacity(configuration: DeployableConfiguration) -> None:
    """Reject clearly impossible XPU topologies before any cluster mutation."""
    content = configuration.content
    if resolve_configuration_profile(content) is None:
        return
    match = re.search(
        r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/]|$)", str((content.get("model") or {}).get("name") or ""), re.IGNORECASE
    )
    memory_gib = float(os.environ.get("PRISM_ACCELERATOR_MEMORY_GIB", "0") or 0)
    if match and memory_gib > 0:
        footprint_gib = float(match.group(1)) * 2 * 1.2 * 1e9 / 1024**3
        recommended_tp = max(1, math.ceil(footprint_gib / (memory_gib * 0.9)))
        components = [
            (name, content.get(name))
            for name in ("serving", "prefill", "decode")
            if isinstance(content.get(name), dict)
        ]
        for name, component in components:
            tp = component.get("tensorParallelSize")
            if isinstance(tp, int) and tp < recommended_tp:
                raise ValueError(
                    f"{name} TP={tp} is too small for the estimated {footprint_gib:.1f} GiB model footprint "
                    f"on {memory_gib:g} GiB XPU cards; use TP>={recommended_tp} or a smaller/quantized model"
                )
    allowed_devices = [item for item in os.environ.get("PRISM_GPU_PCI_ALLOWLIST", "").split(",") if item.strip()]
    if allowed_devices:
        components = [
            component
            for name, component in (
                ("prefill", content.get("prefill")),
                ("decode", content.get("decode") or content.get("serving")),
            )
            if isinstance(component, dict) and (name == "decode" or configuration.provider_ref == "pd-disaggregation")
        ]
        required = sum(
            int(component.get("replicaCount") or 0) * int(component.get("tensorParallelSize") or 0)
            for component in components
        )
        if required > len(allowed_devices):
            raise ValueError(
                f"configuration requires {required} XPU cards, but only {len(allowed_devices)} are available to Prism"
            )


@router.get(
    "/benchmark-defaults",
    summary="Get llm-d-benchmark default repository and runtime settings Lens Evaluate will use.",
    description=(
        "Get llm-d-benchmark default repository and runtime settings Lens Evaluate will use. "
        "Use this to understand whether benchmarking runs locally or from a managed source checkout."
    ),
    operation_id="get_benchmark_defaults",
    responses=evaluation_problem_responses(401, 403, 422),
    response_model=BenchmarkDefaultsResponse,
    response_model_exclude_unset=True,
)
async def benchmark_defaults() -> dict[str, object]:
    configured_executable = os.environ.get("LLM_D_BENCHMARK_EXECUTABLE", "").strip()
    configured_root = os.environ.get("LLM_D_BENCHMARK_ROOT", "").strip()
    return {
        "mode": "local-runtime" if configured_executable or shutil.which("llmdbenchmark") else "managed-source",
        "repository": _BENCHMARK_REPOSITORY,
        "revision": _BENCHMARK_REVISION,
        "localRuntimeConfigured": bool(configured_executable or configured_root or shutil.which("llmdbenchmark")),
    }


@router.get(
    "/scenarios",
    summary="List built-in Evaluation benchmark scenario presets, datasets, and supported harnesses.",
    description=(
        "List authoritative Evaluation scenario presets (chat, coding, coding-agent, rag, reasoning), "
        "public/registered trace datasets, and benchmark harness capabilities."
    ),
    operation_id="list_benchmark_scenarios",
    responses=evaluation_problem_responses(401, 403, 422),
    response_model=BenchmarkScenarioCatalogResponse,
    response_model_exclude_unset=True,
)
async def list_benchmark_scenarios() -> dict[str, object]:
    from llm_d_lens.simulation.traces import trace_registry

    datasets: list[dict[str, object]] = [
        {
            "name": "sharegpt",
            "scenario": "chat",
            "trace_format": "sharegpt",
            "description": "Public ShareGPT multi-domain real user conversations.",
            "downloaded": True,
            "source_type": "public_dataset",
            "supported_harnesses": ["inference-perf", "aiperf"],
        }
    ]
    for entry in trace_registry.list():
        datasets.append(
            {
                "name": entry["name"],
                "scenario": entry.get("scenario"),
                "trace_format": entry.get("trace_format"),
                "description": entry.get("description"),
                "downloaded": bool(entry.get("downloaded")),
                "source_type": entry.get("source_type") or "registered_trace",
                "supported_harnesses": ["aiperf"],
            }
        )
    harnesses = [
        {
            "name": "inference-perf",
            "display_name": "inference-perf",
            "supports_auto_tune": True,
            "supports_distributions": True,
            "supports_datasets": ["sharegpt"],
        },
        {
            "name": "aiperf",
            "display_name": "AIPerf",
            "supports_auto_tune": True,
            "supports_distributions": True,
            "supports_datasets": ["sharegpt", "registered_trace"],
        },
    ]
    return {
        "scenarios": [deepcopy(item) for item in SCENARIO_PRESET_CATALOG],
        "datasets": datasets,
        "harnesses": harnesses,
    }


def _baseline_key(configuration: DeployableConfiguration, benchmark: dict) -> str:
    content = configuration.content
    payload = {
        "model": content.get("model"),
        "decode": content.get("decode") or content.get("serving"),
        "runtime": content.get("runtime"),
        "custom_parameters": content.get("customParameters"),
        "benchmark": benchmark,
    }
    return configuration_checksum(payload)


def baseline_configuration(
    source: DeployableConfiguration,
    baseline_type: str,
    workload_ids: list[str],
    source_artifact_id: str,
    parameters: dict | None = None,
) -> DeployableConfiguration:
    """Build an independent baseline, preserving a PD candidate's total GPU budget by default."""
    source_content = source.content
    baseline_content = {
        "model": source_content.get("model"),
        "decode": source_content.get("decode") or source_content.get("serving"),
        **({"runtime": source_content["runtime"]} if isinstance(source_content.get("runtime"), dict) else {}),
        **(
            {"customParameters": source_content["customParameters"]}
            if isinstance(source_content.get("customParameters"), list)
            else {}
        ),
        **(
            {"modelSecret": source_content["officialGuide"]["modelSecret"]}
            if isinstance(source_content.get("officialGuide"), dict)
            and isinstance(source_content["officialGuide"].get("modelSecret"), dict)
            else {}
        ),
    }
    profile = resolve_configuration_profile(source_content)
    if profile:
        baseline_content["hardware_profile"] = profile.id
        from llm_d_lens.hardware.resolver import configuration_resource_request

        baseline_content["hardware_request"] = configuration_resource_request(source_content, profile)
    provider_ref = "baseline-vllm"
    if baseline_type in {"router-neutral", "router-round-robin", "load-only", "affinity-only", "optimized-baseline"}:
        provider_ref = "optimized-baseline"
        if source.provider_ref == "optimized-baseline" and not parameters:
            # Ablations change only EPP policy. Reuse the exact saved manifest,
            # chart version and effective values instead of rerendering live defaults.
            baseline_content = deepcopy(source_content)
        baseline_content["routerProfile"] = (
            "router-neutral" if baseline_type in {"router-neutral", "router-round-robin"} else baseline_type
        )
    parameters = parameters or {}
    decode = dict(baseline_content.get("decode") or {})
    field_map = {
        "replicas": "replicaCount",
        "tensor_parallel_size": "tensorParallelSize",
        "max_model_len": "maxModelLen",
        "max_num_seqs": "maxNumSeqs",
    }
    for source_name, target_name in field_map.items():
        if parameters.get(source_name) is not None:
            decode[target_name] = parameters[source_name]
    if source.provider_ref == "pd-disaggregation" and parameters.get("replicas") is None:
        # An aggregated instance performs both prefill and decode. Matching only
        # the decode pool would silently compare different hardware budgets.
        source_decode = source_content.get("decode") or source_content.get("serving") or {}
        prefill = source_content.get("prefill") or {}
        dimensions = [
            prefill.get("replicaCount"),
            prefill.get("tensorParallelSize"),
            source_decode.get("replicaCount"),
            source_decode.get("tensorParallelSize"),
            decode.get("tensorParallelSize"),
        ]
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in dimensions):
            raise ValueError("PD baseline GPU budget requires positive integer P/D replicas and tensor parallel sizes")
        prefill_replicas, prefill_tp, decode_replicas, decode_tp, baseline_tp = dimensions
        total_gpus = prefill_replicas * prefill_tp + decode_replicas * decode_tp
        from llm_d_lens.configuration.disaggregated_set import disaggregated_sets, workload_summary

        documents = list(yaml.safe_load_all((source_content.get("officialGuide") or {}).get("renderedManifest") or ""))
        if disaggregated_sets(documents):
            summary = workload_summary(documents)
            binding = baseline_content.get("hardware_request") or {}
            resource = binding.get("resource_name")
            if summary["unmodeled"] or binding.get("request_model") != "extended-resource" or not resource:
                raise ValueError(
                    "DS baseline accelerator budget cannot be inferred for DRA or unknown resource identity; "
                    "set explicit replicas"
                )
            total = summary["resourceRequests"].get(resource, 0)
            if not total or not float(total).is_integer():
                raise ValueError("DS baseline GPU budget requires a positive integral rendered accelerator request")
            total_gpus = int(total)
            baseline_content["comparisonBudget"] = {
                "scope": "accelerator-request-only",
                "resource": resource,
                "quantity": total_gpus,
                "sourceRequests": summary["resourceRequests"],
                "sourcePodCount": summary["podCount"],
            }
        replicas, remainder = divmod(total_gpus, baseline_tp)
        if remainder or not 1 <= replicas <= 32:
            raise ValueError(
                f"PD baseline GPU budget of {total_gpus} cards cannot be matched with "
                f"tensor_parallel_size={baseline_tp} and 1-32 replicas; choose a compatible "
                "tensor_parallel_size or explicitly set replicas for a different resource budget"
            )
        decode["replicaCount"] = replicas
    baseline_content["decode"] = decode
    argument_map = {
        "gpu_memory_utilization": "gpu-memory-utilization",
        "block_size": "block-size",
        "max_num_batched_tokens": "max-num-batched-tokens",
    }
    replaced_arguments = {name for field, name in argument_map.items() if parameters.get(field) is not None}
    custom = [
        item
        for item in baseline_content.get("customParameters", [])
        if not (item.get("kind") == "argument" and item.get("name") in replaced_arguments)
    ]
    custom.extend(
        {"target": "decode", "kind": "argument", "name": argument_name, "value": str(parameters[field_name])}
        for field_name, argument_name in argument_map.items()
        if parameters.get(field_name) is not None
    )
    if custom:
        baseline_content["customParameters"] = custom
    cluster_ref = source.provenance.get("cluster_ref")
    if not isinstance(cluster_ref, dict) or not cluster_ref.get("id"):
        official = source_content.get("officialGuide")
        cluster_ref = official.get("cluster") if isinstance(official, dict) else None
    return DeployableConfiguration(
        type="baseline",
        provider_ref=provider_ref,
        format="helm",
        content=baseline_content,
        checksum=configuration_checksum(baseline_content),
        provenance={
            **({"cluster_ref": deepcopy(cluster_ref)} if isinstance(cluster_ref, dict) else {}),
            "system_generated": True,
            "baseline_type": baseline_type,
            "derived_from_benchmark_plans": workload_ids,
            "derived_from_configuration_artifact_id": source_artifact_id,
        },
    )


def _evaluation_cases(request: EvaluationCreateRequest, artifacts: dict) -> list[dict]:
    cases: list[dict] = []
    baseline_ids: dict[str, str] = {}
    for ordinal, plan in enumerate(request.benchmark_plans):
        artifact = artifacts[plan.configuration_artifact_id]
        configuration = artifact.deployable_configuration
        metadata = {}
        if plan.deployment_name is not None:
            metadata["deployment_name"] = plan.deployment_name
        if plan.deployment_description is not None:
            metadata["description"] = plan.deployment_description
        if metadata:
            configuration = configuration.model_copy(
                update={
                    "provenance": {**configuration.provenance, **metadata},
                }
            )
        if "kubernetes-service" in plan.baseline_types and not provider_supports(
            artifact.deployable_configuration.provider_ref, "supports_kubernetes_service_baseline"
        ):
            raise ValueError(
                f"kubernetes-service baseline is not supported for "
                f"{artifact.deployable_configuration.provider_ref} configurations"
            )
        scenarios = plan.scenarios or [None]
        for scenario_ordinal, scenario in enumerate(scenarios):
            benchmark = (scenario.benchmark if scenario else plan.benchmark).model_dump(mode="json")
            if (configuration.content.get("guideSettings") or {}).get(
                "predictedLatencyMode"
            ) == "slo-aware" and not benchmark.get("headers"):
                raise ValueError(
                    "SLO-aware evaluation requires a generated streaming workload with per-request latency budgets"
                )
            workload_id = f"{plan.id}--{scenario.id}" if scenario else plan.id
            guide_case_id = f"guide-{ordinal + 1}-{scenario_ordinal + 1}" if scenario else f"guide-{ordinal + 1}"
            scenario_metadata = {
                "scenario_id": scenario.id if scenario else None,
                "scenario_name": scenario.name if scenario else None,
                "scenario_description": scenario.description if scenario else "",
                "sla_targets": scenario.sla_targets.model_dump(mode="json", exclude_none=True) if scenario else {},
            }
            plan_baseline_ids = []
            for baseline_type in plan.baseline_types:
                parameter_model = plan.baseline_parameters.get(baseline_type)
                baseline_parameters = (
                    parameter_model.model_dump(mode="json", exclude_none=True) if parameter_model else {}
                )
                baseline_benchmark = {
                    **benchmark,
                    "baseline_type": baseline_type,
                    "baseline_parameters": baseline_parameters,
                }
                key = (
                    f"kubernetes-service:{guide_case_id}"
                    if baseline_type == "kubernetes-service"
                    else f"{plan.id}:{_baseline_key(artifact.deployable_configuration, baseline_benchmark)}"
                )
                baseline_id = baseline_ids.get(key)
                if baseline_id is None:
                    baseline_id = f"baseline-{len(baseline_ids) + 1}"
                    baseline_ids[key] = baseline_id
                    cases.append(
                        {
                            "id": baseline_id,
                            "kind": "baseline",
                            "status": "queued",
                            "workload_ids": [workload_id],
                            "benchmark": baseline_benchmark,
                            "deployment_run_id": None,
                            "evaluation_run_id": None,
                            "configuration_artifact_id": None,
                            "benchmark_plan_id": plan.id,
                            "deployment_group_id": f"{plan.id}:baseline:{baseline_type}",
                            "baseline_type": baseline_type,
                            "baseline_parameters": baseline_parameters,
                            "dependent_guide_case_id": guide_case_id if baseline_type == "kubernetes-service" else None,
                            "preserve_deployment": False,
                            **scenario_metadata,
                        }
                    )
                else:
                    baseline_case = next(item for item in cases if item["id"] == baseline_id)
                    baseline_case["workload_ids"].append(workload_id)
                plan_baseline_ids.append(baseline_id)
            if plan.include_configuration:
                cases.append(
                    {
                        "id": guide_case_id,
                        "kind": "guide",
                        "status": "queued",
                        "workload_ids": [workload_id],
                        "baseline_case_id": plan_baseline_ids[0] if plan_baseline_ids else None,
                        "baseline_case_ids": plan_baseline_ids,
                        "benchmark": benchmark,
                        "deployment_run_id": None,
                        "evaluation_run_id": None,
                        "configuration_artifact_id": plan.configuration_artifact_id,
                        "benchmark_plan_id": plan.id,
                        "deployment_group_id": f"{plan.id}:guide",
                        "preserve_deployment": plan.preserve_deployment,
                        "deployment_configuration": configuration.model_dump(mode="json"),
                        **scenario_metadata,
                    }
                )
    # Candidate correctness is the primary objective. Run user-selected Guide
    # configurations before optional comparison references so an experimental
    # control cannot prevent the actual Guide from being deployed and measured.
    return sorted(cases, key=lambda case: 0 if case["kind"] == "guide" else 1)


def _ordered_evaluation_cases(cases: list[dict]) -> list[dict]:
    """Run each Guide immediately before its same-pod Kubernetes Service baseline.

    Independently deployed baselines remain after all candidate Guides, preserving the original
    candidate-first failure policy while guaranteeing that a same-pod baseline sees the exact
    execution and cache state produced by its owning candidate.
    """
    ordered: list[dict] = []
    consumed: set[str] = set()
    for guide in (item for item in cases if item["kind"] == "guide"):
        ordered.append(guide)
        consumed.add(guide["id"])
        for baseline in cases:
            if (
                baseline.get("baseline_type") == "kubernetes-service"
                and baseline.get("dependent_guide_case_id") == guide["id"]
            ):
                ordered.append(baseline)
                consumed.add(baseline["id"])
    ordered.extend(item for item in cases if item["id"] not in consumed)
    return ordered


def _embedded_configuration(case: dict) -> DeployableConfiguration | None:
    embedded = case.get("deployment_configuration")
    if not isinstance(embedded, dict):
        return None
    configuration = DeployableConfiguration.model_validate(embedded)
    if configuration.checksum != configuration_checksum(configuration.content):
        raise ValueError(f"stored configuration snapshot for case {case['id']} failed checksum validation")
    return configuration


def _case_configuration(workflow: dict, case: dict) -> DeployableConfiguration:
    embedded = _embedded_configuration(case)
    if embedded is not None:
        return embedded
    artifact_id = case.get("configuration_artifact_id")
    legacy_artifact_id = workflow.get("configuration_artifact_id") if not artifact_id else None
    artifact_id = artifact_id or legacy_artifact_id
    if artifact_id:
        artifact = get_configuration_artifact(artifact_id)
        if artifact is None:
            raise ValueError(
                f"configuration snapshot for case {case['id']} was not retained and artifact {artifact_id} "
                "is no longer available; retry cannot reproduce the original configuration"
            )
        configuration = artifact.deployable_configuration
        content = configuration.content
        runtime_source = "configuration"
        if legacy_artifact_id and not content.get("runtime"):
            spec = case.get("spec", {})
            runtime = workflow.get("runtime", {})
            image = (
                runtime.get("build_image_name")
                if runtime.get("image_mode") == "build-from-source"
                else runtime.get("image")
            )
            content = {
                **content,
                "runtime": {
                    "image": image,
                    "imageMode": runtime.get("image_mode"),
                    "buildSourceUrl": runtime.get("build_source_url", ""),
                    "mountPath": spec.get("mount_path", ""),
                },
            }
            runtime_source = "legacy-evaluation-overlay"
        return configuration.model_copy(
            update={
                "content": content,
                "checksum": configuration_checksum(content),
                "provenance": {
                    **configuration.provenance,
                    "configuration_artifact_id": artifact.artifact_id,
                    "evaluation_id": workflow["id"],
                    "evaluation_case_id": case["id"],
                    "runtime_source": runtime_source,
                },
            }
        )
    # Compatibility path for workflow records created before artifact-first evaluations.
    spec = case["spec"]
    runtime = workflow["runtime"]
    image = runtime["build_image_name"] if runtime["image_mode"] == "build-from-source" else runtime["image"]
    legacy_deployment_runtime = {
        "image": image,
        "imageMode": runtime["image_mode"],
        "buildSourceUrl": runtime["build_source_url"],
        "mountPath": spec["mount_path"],
    }
    provider = "baseline-vllm" if case["kind"] == "baseline" else spec["guide"]
    decode = {
        "replicaCount": spec.get("decode_replicas") or spec.get("replicas"),
        "tensorParallelSize": spec.get("decode_tensor_parallel_size") or spec.get("tensor_parallel_size"),
    }
    content = {
        "model": {"name": spec["model"]},
        "decode": decode,
        "runtime": legacy_deployment_runtime,
        "customParameters": spec.get("custom_parameters", []),
        "guideVariant": spec.get("guide_variant") or None,
    }
    if spec["guide"] == "pd-disaggregation":
        content["prefill"] = {
            "replicaCount": spec["prefill_replicas"],
            "tensorParallelSize": spec["prefill_tensor_parallel_size"],
        }
    return DeployableConfiguration(
        type=provider,
        provider_ref=provider,
        format="helm",
        content=content,
        checksum=configuration_checksum(content),
        provenance={"evaluation_id": workflow["id"], "evaluation_case_id": case["id"]},
    )


def _should_cleanup_deployment(*, owns_deployment: bool, benchmark_succeeded: bool, case: dict) -> bool:
    return owns_deployment and (not benchmark_succeeded or not bool(case.get("preserve_deployment", False)))


def _share_suite_deployment(workflow: dict, case: dict, deployment_run_id: str) -> None:
    """Link later scenarios in the same suite arm to one reusable deployment."""
    group_id = case.get("deployment_group_id")
    if not group_id:
        return
    for sibling in workflow.get("cases", []):
        if sibling.get("deployment_group_id") == group_id and sibling.get("status") == "queued":
            sibling["deployment_run_id"] = deployment_run_id


def _has_pending_suite_scenario(workflow: dict, case: dict) -> bool:
    group_id = case.get("deployment_group_id")
    return bool(group_id) and any(
        sibling["id"] != case["id"]
        and sibling.get("deployment_group_id") == group_id
        and sibling.get("status") not in _TERMINAL_EVALUATE_STATUSES
        for sibling in workflow.get("cases", [])
    )


def _runtime_binding(workflow: dict) -> RuntimeBinding:
    runtime = workflow["runtime"]
    # Prefer the target cluster's saved proxy configuration; per-run values
    # override it. resolve_proxy_env falls back to this backend's environment
    # for auto/unknown clusters.
    cluster_proxy: dict[str, str] = {}
    try:
        from llm_d_lens.cluster import require_active_session
        from llm_d_lens.cluster.service import resolve_proxy_env

        cluster_proxy = resolve_proxy_env(require_active_session(workflow["cluster_session_id"]).server_id)
    except Exception:
        cluster_proxy = {}
    environment = {
        **cluster_proxy,
        **{
            key: value
            for key, value in {
                "HTTP_PROXY": runtime.get("http_proxy", ""),
                "HTTPS_PROXY": runtime.get("https_proxy", ""),
                "NO_PROXY": runtime.get("no_proxy", ""),
            }.items()
            if value
        },
    }
    return RuntimeBinding(cluster_session_id=workflow["cluster_session_id"], environment=environment)


def _rebind_retry_session(workflow: dict) -> None:
    """Bind Retry runtime to the current session for the original target cluster."""
    session_id = workflow.get("cluster_session_id")
    if not session_id:
        return
    try:
        deployment_runtime_overrides(session_id)
        return
    except ValueError as error:
        if str(error) != "cluster session is no longer active":
            raise
    cluster_ids = set()
    for case in workflow.get("cases", []):
        configuration = _case_configuration(workflow, case)
        cluster_ref = configuration.provenance.get("cluster_ref")
        if isinstance(cluster_ref, dict) and cluster_ref.get("id"):
            cluster_ids.add(str(cluster_ref["id"]))
            continue
        official = configuration.content.get("officialGuide")
        cluster = official.get("cluster") if isinstance(official, dict) else None
        if isinstance(cluster, dict) and cluster.get("id"):
            cluster_ids.add(str(cluster["id"]))
    if len(cluster_ids) != 1:
        raise ValueError(
            "the original target cluster cannot be determined from this evaluation; "
            "create a new evaluation on the ready cluster"
        )
    cluster_id = next(iter(cluster_ids))
    session = sessions.get_session_for_server(cluster_id)
    if session is None:
        raise ValueError(f"cluster {cluster_id} has no active session; reconnect that cluster before retrying")
    deployment_runtime_overrides(session.id)
    workflow["cluster_session_id"] = session.id


def _guide_benchmark_specification(guide: str | None) -> str:
    return "guides/optimized-baseline" if guide in {None, "baseline-vllm", "source-composition"} else f"guides/{guide}"


def _benchmark_specification(case: dict) -> str:
    configured = os.environ.get("LLM_D_BENCH_SPECIFICATION_FILE")
    if configured:
        return configured
    if case["kind"] == "baseline":
        return "guides/optimized-baseline"
    embedded = _embedded_configuration(case)
    if embedded is not None:
        return _guide_benchmark_specification(embedded.provider_ref)
    artifact = get_configuration_artifact(case.get("configuration_artifact_id", ""))
    if artifact is not None:
        return _guide_benchmark_specification(artifact.deployable_configuration.provider_ref)
    return _guide_benchmark_specification(case["spec"]["guide"])


def _configuration_facts(case: dict) -> dict:
    configuration = _embedded_configuration(case)
    artifact_id = case.get("configuration_artifact_id")
    if configuration is None:
        artifact = get_configuration_artifact(artifact_id or "")
        configuration = artifact.deployable_configuration if artifact is not None else None
        artifact_id = artifact.artifact_id if artifact is not None else artifact_id
    if configuration is None:
        return case.get("spec", {})
    content = configuration.content
    decode = content.get("decode") or content.get("serving") or {}
    prefill = content.get("prefill") or {}
    runtime = content.get("runtime") or {}
    guide_source = configuration.provenance.get("guide_source") or {}
    return {
        "configuration_artifact_id": artifact_id,
        "model": (content.get("model") or {}).get("name"),
        "guide": configuration.provider_ref,
        "guide_variant": content.get("guideVariant"),
        "runtime": runtime.get("modelServer") or guide_source.get("modelServer") or guide_source.get("model_server"),
        "accelerator": guide_source.get("accelerator"),
        "image": runtime.get("image"),
        "replicas": decode.get("replicaCount"),
        "tensor_parallel_size": decode.get("tensorParallelSize"),
        "decode_replicas": decode.get("replicaCount"),
        "decode_tensor_parallel_size": decode.get("tensorParallelSize"),
        "prefill_replicas": prefill.get("replicaCount"),
        "prefill_tensor_parallel_size": prefill.get("tensorParallelSize"),
        "benchmark": case.get("benchmark") or case.get("spec", {}).get("benchmark", {}),
    }


def _accelerator_count(configuration: dict) -> int | None:
    if configuration.get("prefill_replicas") is not None:
        values = (
            configuration.get("prefill_replicas"),
            configuration.get("prefill_tensor_parallel_size"),
            configuration.get("decode_replicas"),
            configuration.get("decode_tensor_parallel_size"),
        )
        if all(isinstance(value, int) for value in values):
            return values[0] * values[1] + values[2] * values[3]
        return None
    replicas = configuration.get("replicas")
    tp = configuration.get("tensor_parallel_size")
    return replicas * tp if isinstance(replicas, int) and isinstance(tp, int) else None


def _comparison_parity(guide: dict, baseline: dict) -> dict:
    checks = {
        "model": bool(guide.get("model") and guide.get("model") == baseline.get("model")),
        "runtime": bool(guide.get("runtime") and guide.get("runtime") == baseline.get("runtime")),
        "accelerator_type": bool(guide.get("accelerator") and guide.get("accelerator") == baseline.get("accelerator")),
        "accelerator_count": _accelerator_count(guide) is not None
        and _accelerator_count(guide) == _accelerator_count(baseline),
        "workload": bool(guide.get("benchmark") and guide.get("benchmark") == baseline.get("benchmark")),
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "guide_accelerators": _accelerator_count(guide),
        "baseline_accelerators": _accelerator_count(baseline),
    }


_EXPLICIT_SLO_GRID: tuple[tuple[str, str, str, str], ...] = (
    ("slo_avg_ttft", "slo_avg_ttft_ms", "ttft", "mean"),
    ("slo_p95_ttft", "slo_p95_ttft_ms", "ttft", "p95"),
    ("slo_p99_ttft", "slo_p99_ttft_ms", "ttft", "p99"),
    ("slo_avg_tpot", "slo_avg_tpot_ms", "tpot", "mean"),
    ("slo_p95_tpot", "slo_p95_tpot_ms", "tpot", "p95"),
    ("slo_p99_tpot", "slo_p99_tpot_ms", "tpot", "p99"),
    ("slo_avg_e2e", "slo_avg_e2e_ms", "request_latency", "mean"),
    ("slo_p95_e2e", "slo_p95_e2e_ms", "request_latency", "p95"),
    ("slo_p99_e2e", "slo_p99_e2e_ms", "request_latency", "p99"),
)


def _has_explicit_slo(targets: Mapping[str, Any]) -> bool:
    if any(targets.get(key) is not None for key in ("ttft_ms", "tpot_ms", "e2e_ms", "throughput_min_tps")):
        return True
    return any(targets.get(target_key) is not None for _, target_key, _, _ in _EXPLICIT_SLO_GRID)


def _sla_evaluation(metrics: dict, targets: dict) -> dict:
    """Evaluate optional scenario targets without changing benchmark execution status."""
    checks: dict[str, dict] = {}
    distributions = metrics.get("latency_distributions") or {}
    for metric, distribution in (("ttft", "ttft"), ("tpot", "tpot"), ("e2e", "request_latency")):
        threshold = targets.get(f"{metric}_ms")
        if threshold is None:
            continue
        percentile = targets.get(f"{metric}_percentile", "p99")
        actual = (distributions.get(distribution) or {}).get(f"{percentile}_ms")
        if actual is None and distribution == "tpot":
            actual = (distributions.get("itl") or {}).get(f"{percentile}_ms")
        checks[metric] = {
            "actual": actual,
            "target": threshold,
            "unit": "ms",
            "percentile": percentile,
            "met": actual <= threshold if isinstance(actual, (int, float)) and actual > 0 else None,
        }
    for check_name, target_key, distribution, percentile in _EXPLICIT_SLO_GRID:
        threshold = targets.get(target_key)
        if threshold is None:
            continue
        actual = (distributions.get(distribution) or {}).get(f"{percentile}_ms")
        if actual is None and distribution == "tpot":
            actual = (distributions.get("itl") or {}).get(f"{percentile}_ms")
        checks[check_name] = {
            "actual": actual,
            "target": threshold,
            "unit": "ms",
            "percentile": percentile,
            "met": actual <= threshold if isinstance(actual, (int, float)) and actual > 0 else None,
        }
    for name, metric_key, target_key, higher_is_better, unit in (
        ("throughput", "throughput_tps", "throughput_min_tps", True, "tok/s"),
        ("success_rate", "success_rate", "success_rate_min_percent", True, "%"),
    ):
        threshold = targets.get(target_key)
        if threshold is None:
            continue
        actual = metrics.get(metric_key)
        checks[name] = {
            "actual": actual,
            "target": threshold,
            "unit": unit,
            "met": actual >= threshold if higher_is_better and isinstance(actual, (int, float)) else None,
        }
    outcomes = [item["met"] for item in checks.values()]
    met = False if False in outcomes else True if outcomes and all(value is True for value in outcomes) else None
    return {"met": met, "checks": checks}


def _breach_reasons(
    sla: dict, *, load_met: bool | None = None, offered: float | None = None, achieved: float | None = None
) -> list[str]:
    reasons: list[str] = []
    label_map = {
        "ttft": "TTFT",
        "tpot": "TPOT",
        "e2e": "E2E",
        "throughput": "Output throughput",
        "success_rate": "Success rate",
    }
    for key, check in (sla.get("checks") or {}).items():
        if check.get("met") is True:
            continue
        base = key.replace("slo_avg_", "").replace("slo_p95_", "").replace("slo_p99_", "")
        stat = check.get("percentile")
        stat_label = "Avg" if stat == "mean" else str(stat).upper() if stat else ""
        metric_label = f"{label_map.get(base, key.upper())}{f' {stat_label}' if stat_label else ''}"
        actual = check.get("actual")
        target = check.get("target")
        unit = check.get("unit", "")
        if actual is None:
            reasons.append(f"{metric_label} not measured (target {target:g} {unit})".strip())
        elif key in ("throughput", "success_rate"):
            reasons.append(f"{metric_label} {actual:g} < {target:g} {unit}".strip())
        else:
            reasons.append(f"{metric_label} {actual:g} > {target:g} {unit}".strip())
    if load_met is False and isinstance(offered, (int, float)) and isinstance(achieved, (int, float)):
        reasons.append(f"Achieved {achieved:g} req/s < 95% of offered {offered:g} req/s")
    return reasons


def _derive_operating_points_and_validity(
    stages: list[dict],
    targets: dict,
    *,
    load_key: str,
    ramp_facts: dict | None = None,
    auto_tune: dict | None = None,
) -> tuple[dict, dict]:
    """Derive GPUStack-style primary/peak operating points, SLO boundary status, and coverage validity."""
    ordered = sorted(
        [stage for stage in stages if isinstance(stage.get(load_key), (int, float))],
        key=lambda item: (float(item[load_key]), int(item.get("sequence") or 0)),
    )
    target_success = targets.get("success_rate_min_percent")
    if target_success is None:
        target_success = 99.0
    effective_targets = {**targets, "success_rate_min_percent": target_success}
    slo_configured = _has_explicit_slo(targets)

    evaluated: list[dict] = []
    worst_success: float | None = None
    overloaded_any = False

    for index, stage in enumerate(ordered):
        load_val = float(stage[load_key])
        m = stage.get("metrics") or {}
        sla = _sla_evaluation(m, effective_targets)
        achieved_rps = m.get("throughput_rps")
        success = m.get("success_rate")
        if isinstance(success, (int, float)):
            worst_success = success if worst_success is None else min(worst_success, float(success))
            if success < 95.0:
                overloaded_any = True
        load_met = (
            achieved_rps >= load_val * 0.95 if load_key == "rate" and isinstance(achieved_rps, (int, float)) else True
        )
        passing = sla["met"] is True and load_met is True
        if load_key == "rate" and achieved_rps is None and success is None:
            passing = False
        out_tps = m.get("throughput_tps")
        in_tps = m.get("input_throughput_tps")
        tot_tps = m.get("total_throughput_tps")
        if not isinstance(tot_tps, (int, float)):
            if isinstance(out_tps, (int, float)) and isinstance(in_tps, (int, float)):
                tot_tps = out_tps + in_tps
            elif isinstance(out_tps, (int, float)):
                tot_tps = out_tps
        evaluated.append(
            {
                "load": int(load_val) if load_key == "concurrency" and load_val.is_integer() else load_val,
                "sequence": stage.get("sequence") or (index + 1),
                "search_phase": stage.get("search_phase"),
                "passing": passing,
                "load_met": load_met,
                "sla": sla,
                "total_tps": tot_tps if isinstance(tot_tps, (int, float)) else None,
                "output_tps": out_tps if isinstance(out_tps, (int, float)) else None,
                "achieved_rps": achieved_rps if isinstance(achieved_rps, (int, float)) else None,
                "reasons": []
                if passing
                else _breach_reasons(
                    sla,
                    load_met=load_met if load_key == "rate" else None,
                    offered=load_val if load_key == "rate" else None,
                    achieved=achieved_rps if isinstance(achieved_rps, (int, float)) else None,
                ),
            }
        )

    measured_tps = [row for row in evaluated if row["total_tps"] is not None]
    peak_row = max(measured_tps, key=lambda row: (row["total_tps"], -float(row["load"])), default=None)
    passing_rows = [row for row in evaluated if row["passing"]]
    slo_pass_row = max(passing_rows, key=lambda row: (float(row["load"]), row["total_tps"] or 0.0), default=None)
    primary_row = slo_pass_row if slo_configured else (peak_row or slo_pass_row)

    first_breach_row = None
    if slo_pass_row is not None:
        first_breach_row = next(
            (row for row in evaluated if float(row["load"]) > float(slo_pass_row["load"]) and not row["passing"]),
            None,
        )
    elif evaluated:
        first_breach_row = next((row for row in evaluated if not row["passing"]), None)

    slo_boundary_located = False
    if slo_configured and slo_pass_row is not None:
        bracket = (ramp_facts or {}).get("slo_bracket")
        if isinstance(bracket, (list, tuple)) and len(bracket) == 2 and bracket[1] is not None:
            slo_boundary_located = True
        else:
            slo_boundary_located = first_breach_row is not None

    slo_utilization: float | None = None
    if slo_configured and primary_row is not None:
        ratios = [
            float(check["actual"]) / float(check["target"])
            for key, check in (primary_row["sla"].get("checks") or {}).items()
            if key not in ("throughput", "success_rate")
            and isinstance(check.get("actual"), (int, float))
            and isinstance(check.get("target"), (int, float))
            and check["target"] > 0
        ]
        if ratios:
            slo_utilization = round(max(ratios), 3)

    warnings: list[dict[str, Any]] = []
    if overloaded_any and worst_success is not None:
        warnings.append({"code": "point_high_error", "params": {"rate": round(worst_success)}})
    if slo_configured and slo_pass_row is None and evaluated:
        warnings.append({"code": "slo_never_met", "params": {}})

    is_search = bool((auto_tune or {}).get("enabled")) or ramp_facts is not None
    stop_reason = (ramp_facts or {}).get("stop_reason")
    if evaluated:
        lowest = evaluated[0]
        highest = evaluated[-1]
        if (
            load_key == "rate"
            and isinstance(lowest["achieved_rps"], (int, float))
            and lowest["achieved_rps"] < float(lowest["load"]) * 0.8
        ):
            warnings.append(
                {
                    "code": "saturated_at_lower_bound",
                    "params": {"ceiling": round(lowest["achieved_rps"], 2), "lower_bound": lowest["load"]},
                }
            )
        elif is_search:
            if stop_reason in ("budget_points", "budget_seconds") and not slo_boundary_located:
                warnings.append({"code": "budget_exhausted", "params": {"stop_reason": stop_reason}})
            elif slo_configured and slo_pass_row is not None and not slo_boundary_located:
                if stop_reason == "capacity_plateau":
                    warnings.append({"code": "slo_not_binding", "params": {"floor": slo_pass_row["load"]}})
                elif stop_reason == "throughput_decline":
                    warnings.append({"code": "throughput_decline", "params": {"floor": slo_pass_row["load"]}})
                elif float(slo_pass_row["load"]) >= float(highest["load"]):
                    warnings.append({"code": "not_saturated", "params": {"upper_bound": highest["load"]}})
            elif not slo_configured and peak_row is not None and len(evaluated) >= 2:
                prev = evaluated[-2]
                if peak_row["load"] == highest["load"] and prev["total_tps"] and highest["total_tps"]:
                    gain = (highest["total_tps"] - prev["total_tps"]) / prev["total_tps"]
                    if gain >= 0.05:
                        warnings.append({"code": "not_saturated", "params": {"upper_bound": highest["load"]}})
                elif peak_row["load"] == lowest["load"] and len(evaluated) >= 2:
                    warnings.append({"code": "peak_at_floor", "params": {"lower_bound": lowest["load"]}})
        if not slo_configured and 0 < len(evaluated) < 3 and not warnings:
            warnings.append({"code": "few_points", "params": {"count": len(evaluated)}})

    operating_points = {
        "load_axis": load_key,
        "unit": "req/s" if load_key == "rate" else "concurrency",
        "slo_configured": slo_configured,
        "recommended_load": primary_row["load"] if primary_row else None,
        "slo_met_load": slo_pass_row["load"] if slo_pass_row else None,
        "slo_boundary_located": slo_boundary_located if slo_configured else None,
        "slo_utilization": slo_utilization,
        "first_breach_load": first_breach_row["load"] if first_breach_row else None,
        "first_breach_reasons": first_breach_row["reasons"] if first_breach_row else [],
        "peak_load": peak_row["load"] if peak_row else None,
        "peak_total_tps": round(peak_row["total_tps"], 2) if peak_row and peak_row["total_tps"] is not None else None,
        "peak_output_tps": round(peak_row["output_tps"], 2)
        if peak_row and peak_row["output_tps"] is not None
        else None,
    }
    validity = {
        "coverage_applicable": is_search,
        "sufficient": len(warnings) == 0 if is_search else None,
        "stop_reason": stop_reason,
        "slo_boundary_located": slo_boundary_located if slo_configured else None,
        "warnings": warnings,
        "primary_point": {"load": primary_row["load"], "sequence": primary_row["sequence"]} if primary_row else None,
        "peak_point": {"load": peak_row["load"], "sequence": peak_row["sequence"]} if peak_row else None,
    }
    return operating_points, validity


def _apply_capacity_metrics(record: dict) -> bool:
    """Derive stable capacity, operating points, and validity from rate or concurrency sweeps."""
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return False
    targets = record.get("sla_targets") or {}
    auto_tune = record.get("auto_tune") or (record.get("benchmark") or {}).get("auto_tune")
    ramp_facts = record.get("ramp_facts")
    stages = record.get("rate_stage_results") or []
    changed = False

    if stages and any(
        isinstance((stage.get("metrics") or {}).get(key), (int, float))
        for stage in stages
        for key in ("throughput_rps", "success_rate")
    ):
        rows = []
        for stage in sorted(stages, key=lambda item: item.get("rate") or 0):
            rate = stage.get("rate")
            stage_metrics = stage.get("metrics") or {}
            achieved = stage_metrics.get("throughput_rps")
            success = stage_metrics.get("success_rate")
            target_success = targets.get("success_rate_min_percent")
            if target_success is None:
                target_success = 99.0
            sla = _sla_evaluation(stage_metrics, {**targets, "success_rate_min_percent": target_success})
            load_met = (
                achieved >= rate * 0.95
                if isinstance(rate, (int, float)) and isinstance(achieved, (int, float))
                else None
            )
            stable = sla["met"] is True and load_met is True
            # A stage without either achieved request rate or success rate cannot prove stability.
            if achieved is None and success is None:
                stable = False
            rows.append(
                {
                    "offered_rate_rps": rate,
                    "achieved_rate_rps": achieved,
                    "success_rate": success,
                    "stable": stable,
                    "load_met": load_met,
                    "sla": sla,
                }
            )
        stable_rows = [row for row in rows if row["stable"] and isinstance(row["offered_rate_rps"], (int, float))]
        violation = next((row["offered_rate_rps"] for row in rows if not row["stable"]), None)
        saturation = next((row["offered_rate_rps"] for row in rows if row["load_met"] is False), None)
        maximum_stable = max((row["offered_rate_rps"] for row in stable_rows), default=None)
        goodput = max(
            (row["achieved_rate_rps"] for row in stable_rows if isinstance(row["achieved_rate_rps"], (int, float))),
            default=None,
        )
        operating_points, validity = _derive_operating_points_and_validity(
            stages,
            targets,
            load_key="rate",
            ramp_facts=ramp_facts,
            auto_tune=auto_tune if isinstance(auto_tune, dict) else None,
        )
        analysis = {
            "method": (
                "highest offered rate meeting configured SLOs, >=99% success by default, "
                "and >=95% offered-rate attainment"
            ),
            "maximum_stable_qps": maximum_stable,
            "slo_goodput_rps": goodput,
            "slo_violation_point": violation,
            "saturation_point": saturation,
            "rows": rows,
            "operating_points": operating_points,
            "validity": validity,
        }
        if metrics.get("capacity_analysis") != analysis:
            metrics["capacity_analysis"] = analysis
            changed = True
        for key, value in {
            "maximum_stable_qps": maximum_stable,
            "slo_goodput_rps": goodput,
            "slo_violation_point": violation,
            "saturation_point": saturation,
            "operating_points": operating_points,
            "validity": validity,
        }.items():
            if value is not None and metrics.get(key) != value:
                metrics[key] = value
                changed = True
        return changed

    matrix_results = record.get("matrix_results") or []
    for index, point in enumerate(matrix_results):
        stage_metrics = point.get("stage_metrics") or []
        if not stage_metrics or not any(
            isinstance((stage.get("metrics") or {}).get(key), (int, float))
            for stage in stage_metrics
            for key in ("throughput_tps", "throughput_rps", "success_rate")
        ):
            continue
        point_ops, point_validity = _derive_operating_points_and_validity(
            stage_metrics,
            targets,
            load_key="concurrency",
            ramp_facts=point.get("ramp_facts") or (ramp_facts if len(matrix_results) == 1 else None),
            auto_tune=auto_tune if isinstance(auto_tune, dict) else None,
        )
        point_summary = point.setdefault("metrics", {})
        if isinstance(point_summary, dict):
            if point_summary.get("operating_points") != point_ops:
                point_summary["operating_points"] = point_ops
                changed = True
            if point_summary.get("validity") != point_validity:
                point_summary["validity"] = point_validity
                changed = True
        if index == 0:
            for key, value in {
                "maximum_stable_concurrency": point_ops.get("slo_met_load"),
                "operating_points": point_ops,
                "validity": point_validity,
            }.items():
                if value is not None and metrics.get(key) != value:
                    metrics[key] = value
                    changed = True
    return changed


def _attach_rate_stage_observability(record: dict, observability: dict) -> None:
    """Align Prometheus samples to sequential open-loop stages and persist stage summaries."""
    stages = record.get("rate_stage_results") or []
    series = observability.get("series") or []
    if not stages or not series:
        return
    total_duration = sum(float(stage.get("duration") or 0) for stage in stages)
    try:
        window_end = datetime.fromisoformat(str(observability["window"]["end"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return
    traffic_start = window_end - timedelta(seconds=total_duration)
    cursor = traffic_start
    for stage in stages:
        stage_end = cursor + timedelta(seconds=float(stage.get("duration") or 0))
        samples = []
        for point in series:
            try:
                timestamp = datetime.fromisoformat(str(point.get("timestamp")).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if cursor <= timestamp <= stage_end:
                samples.append(point)
        summary = {}
        metric_names = sorted({key for point in samples for key in point if key != "timestamp"})
        for metric_name in metric_names:
            values = sorted(
                float(point[metric_name]) for point in samples if isinstance(point.get(metric_name), (int, float))
            )
            if not values:
                continue

            def pick(fraction: float, metric_values: list[float] = values) -> float:
                index = min(len(metric_values) - 1, max(0, math.ceil(len(metric_values) * fraction) - 1))
                return metric_values[index]

            summary[metric_name] = {
                "mean": sum(values) / len(values),
                "p50": pick(0.50),
                "p95": pick(0.95),
                "p99": pick(0.99),
                "max": values[-1],
            }
        stage["observability"] = {
            "window": {"start": cursor.isoformat(), "end": stage_end.isoformat()},
            "summary": summary,
        }
        stage_metrics = stage.setdefault("metrics", {})
        for source, target in (
            ("queue_depth", "queue_depth"),
            ("running_requests", "running_requests"),
            ("prefix_cache_hit_percent", "prefix_cache_hit_rate"),
            ("epp_inflight_requests", "epp_inflight_requests"),
            ("vllm_queue_time_mean_ms", "vllm_queue_time_mean_ms"),
            ("vllm_prefill_time_mean_ms", "vllm_prefill_time_mean_ms"),
            ("vllm_decode_time_mean_ms", "vllm_decode_time_mean_ms"),
            ("nixl_transfer_latency_p95_ms", "nixl_transfer_latency_p95_ms"),
        ):
            if isinstance((summary.get(source) or {}).get("mean"), (int, float)):
                stage_metrics[target] = summary[source]["mean"]
        cursor = stage_end


def _apply_guide_mechanism_metrics(record: dict) -> bool:
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return False
    mechanism = dict(metrics.get("mechanism_metrics") or {})
    configuration = _embedded_configuration(record)
    content = (
        configuration.content
        if configuration is not None
        else (record.get("configuration") or record.get("spec") or {})
    )
    guide = configuration.provider_ref if configuration is not None else content.get("guide")
    decode = content.get("decode") or content.get("serving") or {}
    prefill = content.get("prefill") or {}
    if guide == "pd-disaggregation" or prefill:
        prefill_replicas = prefill.get("replicaCount")
        prefill_tp = prefill.get("tensorParallelSize")
        decode_replicas = decode.get("replicaCount")
        decode_tp = decode.get("tensorParallelSize")
        mechanism["prefill_pool"] = {"replicas": prefill_replicas, "tensor_parallel_size": prefill_tp}
        mechanism["decode_pool"] = {"replicas": decode_replicas, "tensor_parallel_size": decode_tp}
        mechanism["pd_topology"] = (
            f"{prefill_replicas or '—'}P×TP{prefill_tp or '—'} / {decode_replicas or '—'}D×TP{decode_tp or '—'}"
        )
        if all(isinstance(value, int) for value in (prefill_replicas, prefill_tp, decode_replicas, decode_tp)):
            prefill_accelerators = prefill_replicas * prefill_tp
            decode_accelerators = decode_replicas * decode_tp
            mechanism["pd_accelerator_ratio"] = (
                round(prefill_accelerators / decode_accelerators, 4) if decode_accelerators else None
            )
        source = (content.get("officialGuide") or {}).get("source") or {}
        model_server = str(source.get("modelServer") or source.get("model_server") or "")
        mechanism["rdma_tcp_ucx_path"] = (
            "NIXL / UCX (configured)" if "rdma" in model_server.lower() else "TCP / runtime default (configured)"
        )
    variant = content.get("guideVariant") or ((content.get("officialGuide") or {}).get("source") or {}).get("variant")
    if guide == "tiered-prefix-cache" or variant:
        mechanism["cache_topology"] = variant or "HBM-only"
        mechanism["offload_enabled_disabled"] = "enabled" if variant and variant != "base" else "disabled"
        mechanism["connector_backend"] = (
            "LMCache" if "lmcache" in str(variant).lower() else "Native" if variant and variant != "base" else "None"
        )
    custom_parameters = content.get("customParameters") or []
    parameter_values = {
        str(item.get("name")): item.get("value") for item in custom_parameters if isinstance(item, dict)
    }
    block_size = next((item.get("value") for item in custom_parameters if item.get("name") == "block-size"), None)
    if block_size is not None:
        mechanism["block_size"] = block_size
    for target, names, unit in (
        ("cpu_cache_capacity", ("cpu-offload-gb", "cpu-cache-gb", "kv-cache-cpu-gb"), "GiB configured"),
        ("filesystem_capacity", ("filesystem-cache-gb", "fs-cache-gb", "kv-cache-fs-gb"), "GiB configured"),
    ):
        configured = next(
            (parameter_values[name] for name in names if parameter_values.get(name) not in (None, "")), None
        )
        if configured is not None:
            with contextlib.suppress(TypeError, ValueError):
                configured = float(configured)
            mechanism[target] = {"value": configured, "unit": unit, "status": "configured"}
    router_config = content.get("router") or {}
    if router_config.get("peakPrefillThroughput") is not None:
        mechanism["calibration"] = {
            "peak_prefill_throughput": router_config["peakPrefillThroughput"],
            "status": "configured",
        }
    benchmark = record.get("benchmark") or (record.get("spec") or {}).get("benchmark") or {}
    shared_prefix = benchmark.get("shared_prefix") or {}
    if shared_prefix:
        groups = shared_prefix.get("num_groups")
        prompt_length = shared_prefix.get("system_prompt_len")
        if isinstance(groups, int) and isinstance(prompt_length, int):
            mechanism["working_set"] = {
                "value": groups * prompt_length,
                "unit": "unique prompt tokens",
                "status": "derived from workload",
            }
    observability = metrics.get("observability") or {}
    observed_capacity = observability.get("cache_config") or {}
    hbm_capacity = observed_capacity.get("hbm_capacity_tokens")
    effective_capacity = observed_capacity.get("effective_capacity_tokens")
    if isinstance(hbm_capacity, (int, float)):
        mechanism["hbm_capacity"] = {"value": hbm_capacity, "unit": "tokens", "status": "runtime reported"}
    if isinstance(effective_capacity, (int, float)):
        mechanism["effective_cache_capacity"] = {
            "value": effective_capacity,
            "unit": "tokens",
            "status": "runtime reported",
        }
    working_set = mechanism.get("working_set") or {}
    working_set_tokens = working_set.get("value") if isinstance(working_set, dict) else None
    if isinstance(working_set_tokens, (int, float)) and isinstance(hbm_capacity, (int, float)) and hbm_capacity > 0:
        mechanism["working_set_hbm_ratio"] = round(working_set_tokens / hbm_capacity, 4)
    if (
        isinstance(working_set_tokens, (int, float))
        and isinstance(effective_capacity, (int, float))
        and effective_capacity > 0
    ):
        mechanism["working_set_effective_capacity_ratio"] = round(working_set_tokens / effective_capacity, 4)
    rate_stages = record.get("rate_stage_results") or []
    distributions = metrics.get("latency_distributions") or {}
    itl = distributions.get("itl") or {}
    tpot = distributions.get("tpot") or {}
    latency_tail = {
        key: value
        for key, value in {
            "itl_p95_ms": itl.get("p95_ms"),
            "itl_p99_ms": itl.get("p99_ms"),
            "tpot_p95_ms": tpot.get("p95_ms"),
            "tpot_p99_ms": tpot.get("p99_ms"),
        }.items()
        if isinstance(value, (int, float))
    }
    if latency_tail:
        mechanism["itl_tpot_p95_p99"] = latency_tail
    itl_p95 = []
    for stage in rate_stages:
        distribution = ((stage.get("metrics") or {}).get("latency_distributions") or {}).get("itl") or {}
        if isinstance(distribution.get("p95_ms"), (int, float)):
            itl_p95.append(distribution["p95_ms"])
    if len(itl_p95) >= 2 and itl_p95[0]:
        mechanism["decode_interference_penalty"] = round((max(itl_p95[1:]) - itl_p95[0]) / itl_p95[0] * 100, 3)
    contract = dict(metrics.get("evidence_contract") or {})
    units = {
        "decode_interference_penalty": "%",
        "pd_accelerator_ratio": "ratio",
        "working_set": "unique prompt tokens",
        "kv_transfer_success_rate": "%",
        "transfer_bandwidth": "bytes/s",
        "offloaded_bytes": "bytes",
        "restored_bytes": "bytes",
        "offload_bandwidth": "bytes/s",
        "restore_bandwidth": "bytes/s",
        "hbm_hit_rate": "%",
        "lower_tier_hit_rate": "%",
        "miss_rate": "%",
        "hbm_cache_utilization": "%",
        "cpu_cache_utilization": "%",
        "kv_event_subscriber_coverage": "%",
        "index_lookup_latency": "ms p95",
        "working_set_hbm_ratio": "ratio",
        "working_set_effective_capacity_ratio": "ratio",
    }
    for key, value in mechanism.items():
        if key in contract or value in (None, [], {}):
            continue
        status = value.get("status", "derived") if isinstance(value, dict) else "derived"
        contract[key] = {
            "status": status,
            "value": value,
            **({"unit": units[key]} if key in units and not isinstance(value, dict) else {}),
            "source": "benchmark configuration and persisted benchmark-window measurements",
        }
    changed = metrics.get("mechanism_metrics") != mechanism or metrics.get("evidence_contract") != contract
    if mechanism:
        metrics["mechanism_metrics"] = mechanism
    if contract:
        metrics["evidence_contract"] = contract
    return changed


def _apply_diagnosis(record: dict) -> bool:
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return False
    mechanism = metrics.get("mechanism_metrics") or {}
    observability = metrics.get("observability") or {}
    summary = observability.get("summary") or {}
    capacity = metrics.get("capacity_analysis") or {}
    diagnoses = []

    def add(category, severity, diagnosis_summary, evidence, possible_cause, recommended_action):
        diagnoses.append(
            {
                "category": category,
                "severity": severity,
                "diagnosis_summary": diagnosis_summary,
                "evidence": evidence,
                "possible_cause": possible_cause,
                "recommended_action": recommended_action,
            }
        )

    if observability and observability.get("status") != "available":
        add(
            "Data Availability",
            "info",
            "Benchmark-window system metrics are incomplete.",
            observability.get("reason") or "No Prometheus samples",
            "Monitoring was unavailable, warming, or the runtime did not export compatible metrics.",
            "Verify ServiceMonitor targets before rerunning the benchmark if these signals are required.",
        )
    availability = (observability.get("availability") or {}).get("metrics") or {}
    embedded = _embedded_configuration(record)
    guide = (
        observability.get("guide_type")
        or (embedded.provider_ref if embedded is not None else None)
        or record.get("guide")
        or (record.get("spec") or {}).get("guide")
    )
    required_by_guide = {
        "optimized-baseline": ("prefix_cache_hit_percent", "per_endpoint.inflight_token_load"),
        "pd-disaggregation": ("router.pd_decision_rate_rps", "running_requests"),
        "precise-prefix-cache-routing": ("router.index_lookups_per_second", "router.index_lookup_latency_p95_ms"),
        "tiered-prefix-cache": ("external_prefix_cache_hit_percent", "per_pod.memory_working_set_bytes"),
    }
    missing_required = [key for key in required_by_guide.get(guide, ()) if availability.get(key) != "available"]
    if missing_required and not any(item["category"] == "Data Availability" for item in diagnoses):
        add(
            "Data Availability",
            "info",
            "One or more guide-critical runtime signals were not exported during the benchmark.",
            {"missing_metrics": missing_required},
            "The deployed Router, runtime, or monitoring stack does not expose a compatible series "
            "for this configuration.",
            "Check the metric availability map and enable the corresponding exporter before the next run.",
        )
    if capacity.get("slo_violation_point") is not None:
        add(
            "Saturation",
            "warning",
            f"The first unstable stage occurred at {capacity['slo_violation_point']} req/s.",
            capacity.get("rows"),
            "Offered load exceeded an SLO or the endpoint stopped attaining at least 95% of offered rate.",
            "Use the maximum stable rate as the operating bound and inspect queue/resource evidence at the next stage.",
        )
    queue_p99 = (summary.get("queue_depth") or {}).get("p99")
    if isinstance(queue_p99, (int, float)) and queue_p99 > 0:
        add(
            "Queue Growth",
            "warning",
            "Requests queued during the benchmark window.",
            {"queue_depth_p99": queue_p99},
            "Serving or routing capacity did not keep up with arrivals.",
            "Compare the first queueing stage with accelerator, KV-cache, and per-pod load.",
        )
    if isinstance(metrics.get("error_rate"), (int, float)) and metrics["error_rate"] > 0:
        add(
            "Timeout / Failure",
            "critical" if metrics["error_rate"] >= 5 else "warning",
            "The benchmark recorded failed requests.",
            {"error_rate_percent": metrics["error_rate"], "failure_count": metrics.get("failure_count")},
            "Timeouts, backend errors, overload, or transfer failure may have occurred.",
            "Inspect benchmark, Router, model-server, and Kubernetes event logs before comparing throughput.",
        )
    cache_hit = metrics.get("prefix_cache_hit_rate")
    load_cv = metrics.get("token_load_cv")
    if isinstance(cache_hit, (int, float)) and cache_hit < 20:
        add(
            "Low Cache Locality",
            "warning",
            "Prefix cache locality remained low.",
            {"prefix_cache_hit_rate": cache_hit},
            "The workload has little prefix reuse or affinity routing did not preserve locality.",
            "Validate the shared-prefix geometry and Router affinity plugin configuration.",
        )
    if isinstance(load_cv, (int, float)) and load_cv > 0.25:
        add(
            "Poor Token Load Balance",
            "warning",
            "Per-endpoint token work is imbalanced.",
            {"token_load_cv": load_cv},
            "Affinity may be too sticky or the token-load scorer may not see current endpoint load.",
            "Inspect per-endpoint in-flight tokens and affinity relaxation behavior.",
        )
    pd_ratio = mechanism.get("pd_decision_ratio")
    if isinstance(pd_ratio, (int, float)) and pd_ratio < 95:
        add(
            "Prefill Interference Not Isolated",
            "warning",
            "Not all requests followed the intended P/D decision path.",
            {"pd_decision_ratio_percent": pd_ratio},
            "The disaggregation decision plugin may be falling back or misconfigured.",
            "Validate the P/D decider, endpoint discovery, and KV connector readiness.",
        )
    penalty = mechanism.get("decode_interference_penalty")
    if isinstance(penalty, (int, float)) and penalty > 20:
        add(
            "Decode-bound",
            "warning",
            "Decode ITL degraded materially as offered load increased.",
            {"decode_interference_penalty_percent": penalty},
            "Decode capacity or KV pressure may be limiting isolation.",
            "Increase Decode share or reduce Prefill interference, then rerun the same rate sweep.",
        )
    if (
        guide == "pd-disaggregation"
        and "rdma" in str(mechanism.get("rdma_tcp_ucx_path", "")).lower()
        and mechanism.get("kv_transfer_success_rate") is None
    ):
        add(
            "Transfer-bound",
            "warning",
            "The configured RDMA/NIXL path did not expose transfer completion evidence.",
            {"configured_path": mechanism.get("rdma_tcp_ucx_path")},
            "NIXL metrics may be disabled, unscripted, or no KV handoff occurred.",
            "Verify vLLM NIXL Prometheus metrics and exercise at least one successful prefill-to-decode handoff.",
        )
    if guide == "precise-prefix-cache-routing":
        lookups = mechanism.get("index_lookups")
        if not isinstance(lookups, (int, float)) or lookups <= 0:
            add(
                "Precise Index Unhealthy",
                "warning",
                "No precise KV-index lookup activity was observed.",
                {"index_lookups_per_second": lookups},
                "The precise scorer may be disabled, metrics may be disabled, or requests bypassed EPP.",
                "Enable KV index metrics and verify that benchmark traffic uses the precise Router endpoint.",
            )
        event_errors = mechanism.get("kv_event_errors")
        if isinstance(event_errors, (int, float)) and event_errors > 0:
            add(
                "Stale Index / Recovery Failure",
                "critical",
                "KV-event processing errors were observed.",
                {"kv_event_error_rate_rps": event_errors},
                "The ZMQ event stream or subscriber is unhealthy.",
                "Inspect EPP KV-event logs and subscriber connectivity before interpreting precise-routing gains.",
            )
    if guide == "tiered-prefix-cache":
        if mechanism.get("offload_enabled_disabled") == "enabled" and not (
            isinstance(mechanism.get("offloaded_bytes"), (int, float)) and mechanism["offloaded_bytes"] > 0
        ):
            add(
                "CPU Offload Not Observed",
                "warning",
                "The tiered configuration was enabled but no offload traffic was measured.",
                {
                    "offloaded_bytes": mechanism.get("offloaded_bytes"),
                    "cache_topology": mechanism.get("cache_topology"),
                },
                "The workload may not exceed HBM capacity or the connector metric is unavailable.",
                "Increase cache pressure and verify vLLM kv_offload_total_bytes is exported with transfer_type labels.",
            )
        effective_hit = mechanism.get("effective_prefix_hit_rate")
        if isinstance(effective_hit, (int, float)) and effective_hit < 20:
            add(
                "Low Effective Cache Hit",
                "warning",
                "Effective prefix-cache hit rate remained low.",
                {"effective_prefix_hit_rate": effective_hit},
                "The lower tier may not retain the workload's reuse set or restore latency may prevent reuse.",
                "Inspect offload/restore traffic and rerun with repeated prefixes after warmup.",
            )
    forensics = _analyze_evaluation_forensics(record, guide=guide)
    has_forensics_evidence = bool(
        forensics.get("findings")
        or metrics.get("latency_distributions")
        or metrics.get("observability")
        or metrics.get("operating_points")
    )
    changed = False
    if (has_forensics_evidence or "forensics" in metrics) and metrics.get("forensics") != forensics:
        metrics["forensics"] = forensics
        changed = True
    if (diagnoses or "diagnoses" in metrics) and metrics.get("diagnoses") != diagnoses:
        metrics["diagnoses"] = diagnoses
        changed = True
    return changed


_FORENSICS_SCHEMA_VERSION = 1

_FORENSICS_VERDICT_META: dict[str, tuple[str, str, str]] = {
    "error_saturation": ("Error / Saturation Failure", "critical", "Client / Serving Errors"),
    "kv_transfer_bound": ("KV Transfer (NIXL) Bound", "warning", "P/D KV Interconnect"),
    "kv_cache_eviction": ("KV Cache & Eviction Bound", "critical", "KV Cache Hierarchy"),
    "decode_bound": ("Decode Bound", "warning", "Decode Generation"),
    "ttft_tail_bound": ("TTFT Tail Bound", "warning", "Prefill / Queue Tail"),
    "queue_bound": ("Queue / Admission Bound", "warning", "Engine Queue"),
    "prefill_bound": ("Prefill Compute Bound", "warning", "Prefill Execution"),
    "routing_cache_miss": ("Routing / Cache-Miss Bound", "warning", "EPP / Load Balancing"),
    "gateway_epp_overhead": ("Gateway & EPP Overhead Bound", "warning", "Ingress & Router"),
    "healthy": ("Healthy / Within SLO", "healthy", "Balanced"),
}


def _finite_pos(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return float(value) if float(value) >= 0 else None


def _compute_stage_latency_breakdown(
    metrics: Mapping[str, Any],
    observability: Mapping[str, Any] | None = None,
    *,
    is_pd: bool = False,
) -> dict[str, Any] | None:
    """Decompose E2E and TTFT latency across Gateway, EPP, Queue, Prefill, NIXL KV Transfer, and Decode."""
    distributions = metrics.get("latency_distributions") or {}
    ttft_dist = distributions.get("ttft") or {}
    e2e_dist = distributions.get("request_latency") or {}
    stat_used = "mean" if _finite_pos(ttft_dist.get("mean_ms")) is not None else "p50"
    client_ttft = _finite_pos(ttft_dist.get(f"{stat_used}_ms"))
    if client_ttft is None:
        stat_used = "p95"
        client_ttft = _finite_pos(ttft_dist.get("p95_ms"))
    client_e2e = _finite_pos(e2e_dist.get(f"{stat_used}_ms")) or _finite_pos(e2e_dist.get("p95_ms"))
    if client_ttft is None and client_e2e is None:
        return None

    obs = observability if isinstance(observability, Mapping) else {}
    summary = obs.get("summary") if isinstance(obs.get("summary"), Mapping) else {}
    router_obs = obs.get("router") if isinstance(obs.get("router"), Mapping) else {}
    derived = obs.get("derived") if isinstance(obs.get("derived"), Mapping) else {}
    role_summary = derived.get("role_summary") if isinstance(derived.get("role_summary"), Mapping) else {}
    prefill_role = role_summary.get("prefill") if isinstance(role_summary.get("prefill"), Mapping) else {}
    decode_role = role_summary.get("decode") if isinstance(role_summary.get("decode"), Mapping) else {}

    def _obs_mean(bucket: Mapping[str, Any], key: str) -> float | None:
        raw = bucket.get(key)
        if isinstance(raw, Mapping):
            return _finite_pos(raw.get("mean"))
        return _finite_pos(raw)

    epp_sched = _obs_mean(router_obs, "scheduler_latency_p95_ms") or _obs_mean(
        summary, "router_scheduler_latency_p95_ms"
    )
    epp_proc = _obs_mean(router_obs, "plugin_latency_p95_ms") or _obs_mean(summary, "router_plugin_latency_p95_ms")
    epp_ttft = _obs_mean(router_obs, "request_ttft_p95_ms") or _obs_mean(summary, "router_request_ttft_p95_ms")

    queue_ms = (
        _finite_pos(prefill_role.get("vllm_queue_time_mean_ms"))
        if is_pd and _finite_pos(prefill_role.get("vllm_queue_time_mean_ms")) is not None
        else (_finite_pos(metrics.get("vllm_queue_time_mean_ms")) or _obs_mean(summary, "vllm_queue_time_mean_ms"))
    )
    prefill_ms = (
        _finite_pos(prefill_role.get("vllm_prefill_time_mean_ms"))
        if is_pd and _finite_pos(prefill_role.get("vllm_prefill_time_mean_ms")) is not None
        else (_finite_pos(metrics.get("vllm_prefill_time_mean_ms")) or _obs_mean(summary, "vllm_prefill_time_mean_ms"))
    )
    kv_xfer_ms = _finite_pos(metrics.get("nixl_transfer_latency_p95_ms")) or _obs_mean(
        summary, "nixl_transfer_latency_p95_ms"
    )
    if kv_xfer_ms is None:
        kv_xfer_ms = _obs_mean(summary, "nixl_transfer_latency_p50_ms")

    decode_ms = (
        max(0.0, client_e2e - client_ttft)
        if client_e2e is not None and client_ttft is not None
        else (
            _finite_pos(decode_role.get("vllm_decode_time_mean_ms"))
            or _finite_pos(metrics.get("vllm_decode_time_mean_ms"))
            or _obs_mean(summary, "vllm_decode_time_mean_ms")
        )
    )

    server_ttft_parts: list[tuple[str, str, float]] = []
    if epp_proc is not None and epp_proc > 0:
        server_ttft_parts.append(("epp_processing", "EPP Plugin Processing", epp_proc))
    if epp_sched is not None and epp_sched > 0:
        server_ttft_parts.append(("epp_scheduling", "EPP Scheduling", epp_sched))
    if queue_ms is not None:
        server_ttft_parts.append(("queue_time", "Prefill Queue" if is_pd else "Queue Wait", queue_ms))
    if prefill_ms is not None:
        server_ttft_parts.append(("prefill_time", "Prefill Execution", prefill_ms))
    if kv_xfer_ms is not None and (is_pd or kv_xfer_ms > 0):
        server_ttft_parts.append(("kv_transfer", "KV Transfer (NIXL)", kv_xfer_ms))

    caveat: str | None = None
    stages: list[dict[str, Any]] = []
    if client_ttft is not None and server_ttft_parts:
        sub_sum = sum(val for _, _, val in server_ttft_parts)
        if epp_ttft is not None and 0 < epp_ttft <= client_ttft:
            gateway_ms = max(0.0, client_ttft - epp_ttft)
            in_cluster_ms = max(0.0, epp_ttft - sub_sum)
            attribution_mode = "epp_bounded"
            if gateway_ms > 0:
                stages.append(
                    {"key": "gateway_overhead", "label": "External Gateway, AuthZ & Network", "ms": gateway_ms}
                )
            for k, lbl, v in server_ttft_parts:
                stages.append({"key": k, "label": lbl, "ms": v})
            if in_cluster_ms > 0.5:
                stages.append(
                    {
                        "key": "in_cluster_routing",
                        "label": "In-Cluster P/D Routing & Sidecar" if is_pd else "Engine API & Routing Hop",
                        "ms": in_cluster_ms,
                    }
                )
        else:
            attribution_mode = "unbounded_residual"
            residual = max(0.0, client_ttft - sub_sum)
            scale = (client_ttft / sub_sum) if (sub_sum > client_ttft > 0) else 1.0
            if residual > 0.5:
                stages.append({"key": "gateway_overhead", "label": "Ingress, AuthZ & Proxy Residual", "ms": residual})
            for k, lbl, v in server_ttft_parts:
                stages.append({"key": k, "label": lbl, "ms": v * scale})
            caveat = (
                "EPP request TTFT was not exported separately; Ingress, AuthZ & Proxy Residual bundles "
                "external gateway, authentication, and in-cluster routing overhead."
            )
    else:
        attribution_mode = "client_only"
        if client_ttft is not None:
            stages.append({"key": "ttft_unattributed", "label": "TTFT (Queue + Prefill)", "ms": client_ttft})

    if decode_ms is not None:
        stages.append({"key": "decode_time", "label": "Decode Generation", "ms": decode_ms})

    total_e2e = client_e2e if client_e2e is not None and client_e2e > 0 else sum(item["ms"] for item in stages)
    total_ttft = (
        client_ttft
        if client_ttft is not None and client_ttft > 0
        else sum(item["ms"] for item in stages if item["key"] != "decode_time")
    )
    normalized_stages = []
    for item in stages:
        ms_val = round(float(item["ms"]), 3)
        is_ttft_part = item["key"] != "decode_time"
        normalized_stages.append(
            {
                "key": item["key"],
                "label": item["label"],
                "ms": ms_val,
                "share_e2e_pct": round(min(100.0, ms_val / total_e2e * 100.0), 1)
                if total_e2e and total_e2e > 0
                else None,
                "share_ttft_pct": (
                    round(min(100.0, ms_val / total_ttft * 100.0), 1)
                    if is_ttft_part and total_ttft and total_ttft > 0
                    else None
                ),
            }
        )
    dominant = max(normalized_stages, key=lambda item: item["ms"], default=None)
    by_key = {item["key"]: item["ms"] for item in normalized_stages}
    edge_ms = round(
        sum(by_key.get(k, 0.0) for k in ("gateway_overhead", "epp_processing", "epp_scheduling", "in_cluster_routing")),
        3,
    )
    e2e_components_ms: dict[str, float] | None = None
    if attribution_mode != "client_only" and normalized_stages:
        e2e_components_ms = {
            "edge_overhead_ms": edge_ms,
            "vllm_queue_ms": by_key.get("queue_time", 0.0),
            "vllm_prefill_ms": by_key.get("prefill_time", 0.0),
            "kv_transfer_ms": by_key.get("kv_transfer", 0.0),
            "vllm_decode_ms": by_key.get("decode_time", 0.0),
        }
    clock_alignment = observability.get("clock_alignment") if isinstance(observability, Mapping) else None
    return {
        "stat": stat_used,
        "attribution_mode": attribution_mode,
        "is_role_separated_pd": is_pd,
        "total_e2e_ms": round(total_e2e, 3) if total_e2e is not None else None,
        "total_ttft_ms": round(total_ttft, 3) if total_ttft is not None else None,
        "dominant_stage": dominant["key"] if dominant else None,
        "dominant_stage_label": dominant["label"] if dominant else None,
        "stages": normalized_stages,
        **({"e2e_components_ms": e2e_components_ms} if e2e_components_ms else {}),
        **({"clock_alignment": dict(clock_alignment)} if isinstance(clock_alignment, Mapping) else {}),
        **({"caveat": caveat} if caveat else {}),
    }


def _compute_role_pod_skew(observability: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Compute role-isolated request/load skew across Prefill and Decode replica pools."""
    if not isinstance(observability, Mapping):
        return None
    per_pod = [p for p in (observability.get("per_pod") or []) if isinstance(p, Mapping)]
    if len(per_pod) < 2:
        return None
    pools: dict[str, list[tuple[str, float]]] = {}
    for pod in per_pod:
        role = str(pod.get("role") or "serving")
        rate = _finite_pos((pod.get("request_rate_rps") or {}).get("mean"))
        if rate is None:
            rate = _finite_pos((pod.get("running_requests") or {}).get("mean"))
        if rate is not None and pod.get("pod"):
            pools.setdefault(role, []).append((str(pod["pod"]), rate))
    pool_summaries: dict[str, Any] = {}
    worst_ratio = 1.0
    worst_role: str | None = None
    for role, members in pools.items():
        if len(members) < 2:
            continue
        vals = [v for _, v in members]
        avg = sum(vals) / len(vals)
        if avg <= 0:
            continue
        ratio = round(max(vals) / avg, 2)
        hottest = max(members, key=lambda item: item[1])[0]
        pool_summaries[role] = {
            "pod_count": len(members),
            "skew_ratio": ratio,
            "hottest_pod": hottest,
            "mean_load": round(avg, 3),
            "max_load": round(max(vals), 3),
        }
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_role = role
    if not pool_summaries:
        return None
    return {
        "triggered": worst_ratio >= 1.5,
        "max_skew_ratio": worst_ratio,
        "dominant_role": worst_role,
        "pools": pool_summaries,
    }


def _analyze_evaluation_forensics(record: Mapping[str, Any], *, guide: str | None = None) -> dict[str, Any]:
    """Deterministic post-run bottleneck attribution & ranked forensics over the critical operating point."""
    case_metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    case_obs = case_metrics.get("observability") if isinstance(case_metrics.get("observability"), Mapping) else {}
    mechanism = (
        case_metrics.get("mechanism_metrics") if isinstance(case_metrics.get("mechanism_metrics"), Mapping) else {}
    )
    ops = case_metrics.get("operating_points") if isinstance(case_metrics.get("operating_points"), Mapping) else {}
    targets = record.get("sla_targets") if isinstance(record.get("sla_targets"), Mapping) else {}
    is_pd = guide == "pd-disaggregation" or bool(mechanism.get("prefill_pool"))

    # Attach per-stage breakdowns and locate the critical stage (first breach > peak > summary).
    target_metrics: dict[str, Any] = case_metrics
    target_obs: Mapping[str, Any] = case_obs
    evaluated_at: dict[str, Any] = {"kind": "summary", "load": None, "unit": ops.get("unit")}

    all_stages: list[tuple[float, str, dict[str, Any]]] = []
    for st in record.get("rate_stage_results") or []:
        if isinstance(st, dict) and isinstance(st.get("rate"), (int, float)) and isinstance(st.get("metrics"), dict):
            st_obs = st.get("observability") if isinstance(st.get("observability"), Mapping) else case_obs
            bd = _compute_stage_latency_breakdown(st["metrics"], st_obs, is_pd=is_pd)
            if bd is not None:
                st["metrics"]["stage_latency_breakdown"] = bd
            all_stages.append((float(st["rate"]), "req/s", st))
    for pt in record.get("matrix_results") or []:
        if not isinstance(pt, dict):
            continue
        for st in pt.get("stage_metrics") or []:
            if (
                isinstance(st, dict)
                and isinstance(st.get("concurrency"), (int, float))
                and isinstance(st.get("metrics"), dict)
            ):
                bd = _compute_stage_latency_breakdown(st["metrics"], case_obs, is_pd=is_pd)
                if bd is not None:
                    st["metrics"]["stage_latency_breakdown"] = bd
                all_stages.append((float(st["concurrency"]), "concurrency", st))

    focus_load = ops.get("first_breach_load")
    focus_kind = "first_breach"
    if focus_load is None:
        focus_load = ops.get("peak_load") or ops.get("recommended_load")
        focus_kind = "peak" if ops.get("peak_load") is not None else "recommended"
    if focus_load is not None and all_stages:
        matched = next((item for item in all_stages if math.isclose(item[0], float(focus_load), rel_tol=1e-4)), None)
        if matched is not None:
            load_val, unit, st_dict = matched
            target_metrics = st_dict.get("metrics") or case_metrics
            if isinstance(st_dict.get("observability"), Mapping):
                target_obs = st_dict["observability"]
            evaluated_at = {
                "kind": focus_kind,
                "load": int(load_val) if unit == "concurrency" and load_val.is_integer() else load_val,
                "unit": unit,
            }

    breakdown = _compute_stage_latency_breakdown(target_metrics, target_obs, is_pd=is_pd)
    if breakdown is not None:
        case_metrics["stage_latency_breakdown"] = breakdown
    pod_skew = _compute_role_pod_skew(case_obs)

    stage_by_key = {item["key"]: item for item in (breakdown.get("stages") or [])} if breakdown else {}
    sla_eval = _sla_evaluation(dict(target_metrics), dict(targets))
    checks = sla_eval.get("checks") or {}
    ttft_breached = any(
        k in checks and checks[k].get("met") is False for k in ("ttft", "slo_avg_ttft", "slo_p95_ttft", "slo_p99_ttft")
    )
    tpot_breached = any(
        k in checks and checks[k].get("met") is False for k in ("tpot", "slo_avg_tpot", "slo_p95_tpot", "slo_p99_tpot")
    )
    e2e_breached = any(
        k in checks and checks[k].get("met") is False for k in ("e2e", "slo_avg_e2e", "slo_p95_e2e", "slo_p99_e2e")
    )

    findings: list[dict[str, Any]] = []

    def add_finding(
        code: str,
        title: str,
        severity: str,
        subsystem: str,
        impact_score: float,
        evidence: dict[str, Any],
        root_cause: str,
        recommendation: str,
    ) -> None:
        findings.append(
            {
                "id": f"finding-{len(findings) + 1}-{code}",
                "code": code,
                "title": title,
                "severity": severity,
                "subsystem": subsystem,
                "impact_score": round(impact_score, 2),
                "evidence": {k: v for k, v in evidence.items() if v is not None},
                "root_cause": root_cause,
                "recommendation": recommendation,
            }
        )

    err_rate = _finite_pos(target_metrics.get("error_rate")) or _finite_pos(case_metrics.get("error_rate"))
    fail_cnt = target_metrics.get("failure_count") or case_metrics.get("failure_count")
    if (err_rate is not None and err_rate > 0) or (isinstance(fail_cnt, int) and fail_cnt > 0):
        sev = "critical" if (err_rate or 0) >= 5.0 else "warning"
        add_finding(
            "error_saturation",
            "Request failures or timeouts under load",
            sev,
            "Client / Serving Errors",
            95.0 if sev == "critical" else 65.0,
            {"error_rate_percent": err_rate, "failure_count": fail_cnt, "load": evaluated_at.get("load")},
            "Backend overload, Gateway/EPP request timeouts, or rejected connections occurred before completion.",
            "Lower max concurrency/rate below the saturation point or inspect engine and Gateway timeout logs.",
        )

    decode_share = (stage_by_key.get("decode_time") or {}).get("share_e2e_pct")
    chunk_itl = (target_metrics.get("latency_distributions") or {}).get("itl_per_chunk") or {}
    tpot_dist = (target_metrics.get("latency_distributions") or {}).get("tpot") or {}
    chunk_p99 = _finite_pos(chunk_itl.get("p99_ms"))
    tpot_mean = _finite_pos(tpot_dist.get("mean_ms")) or _finite_pos(tpot_dist.get("p50_ms"))
    decode_penalty = _finite_pos(mechanism.get("decode_interference_penalty"))
    if (
        (decode_share is not None and decode_share >= 80.0 and (e2e_breached or tpot_breached))
        or tpot_breached
        or (chunk_p99 is not None and tpot_mean is not None and tpot_mean > 0 and chunk_p99 >= tpot_mean * 2.2)
        or (decode_penalty is not None and decode_penalty > 20.0)
    ):
        add_finding(
            "decode_bound",
            "Decode generation & token-step latency bottleneck",
            "warning",
            "Decode Generation",
            88.0 if (decode_share or 0) >= 80.0 and (e2e_breached or tpot_breached) else 72.0,
            {
                "decode_share_e2e_pct": decode_share,
                "tpot_p95_ms": _finite_pos(tpot_dist.get("p95_ms")),
                "itl_per_chunk_p99_ms": chunk_p99,
                "decode_interference_penalty_pct": decode_penalty,
            },
            (
                "Decode HBM memory-bandwidth saturation, oversized active batch (--max-num-seqs), "
                "or prefill interference stalled token steps."
            ),
            "Scale Decode replicas/TP, cap max-num-seqs, or enable P/D disaggregation to isolate decode iterations.",
        )

    if ttft_breached and not e2e_breached and not tpot_breached and (decode_share or 0) >= 75.0:
        add_finding(
            "ttft_tail_bound",
            "TTFT tail breach on decode-dominated workload",
            "warning",
            "Prefill / Queue Tail",
            82.0,
            {
                "ttft_p95_ms": _finite_pos(
                    ((target_metrics.get("latency_distributions") or {}).get("ttft") or {}).get("p95_ms")
                ),
                "decode_share_e2e_pct": decode_share,
            },
            "Long decode batches occupy engine slots, forcing newly arriving prompts to wait for prefill scheduling.",
            "Enable chunked-prefill tuning, lower max-num-batched-tokens, or separate Prefill and Decode pools.",
        )

    obs_summary = (case_obs.get("summary") or {}) if isinstance(case_obs, Mapping) else {}
    queue_p99 = _finite_pos((obs_summary.get("queue_depth") or {}).get("p99")) or _finite_pos(
        target_metrics.get("queue_depth")
    )
    queue_share = (stage_by_key.get("queue_time") or {}).get("share_ttft_pct")
    if (queue_share is not None and queue_share >= 35.0) or (queue_p99 is not None and queue_p99 >= 2.0):
        add_finding(
            "queue_bound",
            "Engine admission queue buildup",
            "warning",
            "Engine Queue",
            80.0 if ttft_breached else 60.0,
            {"queue_depth_p99": queue_p99, "queue_share_ttft_pct": queue_share},
            "Arrival rate or concurrency exceeded active scheduler slots or KV block availability.",
            (
                "Increase serving replicas, raise gpu-memory-utilization for additional KV blocks, "
                "or tune EPP load-aware scoring."
            ),
        )

    prefill_share = (stage_by_key.get("prefill_time") or {}).get("share_ttft_pct")
    if prefill_share is not None and prefill_share >= 50.0 and ttft_breached:
        add_finding(
            "prefill_bound",
            "Prefill compute saturation",
            "warning",
            "Prefill Execution",
            76.0,
            {"prefill_share_ttft_pct": prefill_share, "prefill_ms": (stage_by_key.get("prefill_time") or {}).get("ms")},
            "Long prompt token compute dominates time-to-first-token without substantial queue wait.",
            "Increase Prefill tensor-parallel degree / Prefill replica ratio or enable prefix-cache affinity routing.",
        )

    kv_xfer_share = (stage_by_key.get("kv_transfer") or {}).get("share_ttft_pct")
    kv_xfer_ok = _finite_pos(mechanism.get("kv_transfer_success_rate"))
    if (kv_xfer_ok is not None and kv_xfer_ok < 99.0) or (kv_xfer_share is not None and kv_xfer_share >= 25.0):
        sev = "critical" if (kv_xfer_ok is not None and kv_xfer_ok < 95.0) else "warning"
        add_finding(
            "kv_transfer_bound",
            "NIXL P/D KV cache transfer bottleneck",
            sev,
            "P/D KV Interconnect",
            90.0 if sev == "critical" else 75.0,
            {
                "kv_transfer_share_ttft_pct": kv_xfer_share,
                "kv_transfer_ms": (stage_by_key.get("kv_transfer") or {}).get("ms"),
                "kv_transfer_success_rate_pct": kv_xfer_ok,
            },
            "Prefill-to-Decode KV handoff is constrained by NIC/PCIe bandwidth, TCP fallback, or NIXL backpressure.",
            (
                "Verify RDMA/RoCEv2/InfiniBand variant binding, co-locate P/D pods within the same fabric switch, "
                "and check NIXL buffer limits."
            ),
        )

    hbm_peak = _finite_pos(
        (obs_summary.get("gpu_cache_usage_percent") or obs_summary.get("kv_cache_usage_percent") or {}).get("p95")
    )
    evictions = _finite_pos(((case_obs.get("router") or {}).get("index_evictions_per_second") or {}).get("mean"))
    if (hbm_peak is not None and hbm_peak >= 90.0) or (evictions is not None and evictions >= 5.0):
        sev = "critical" if (hbm_peak or 0) >= 97.0 else "warning"
        add_finding(
            "kv_cache_eviction",
            "HBM KV cache pressure & prefix eviction",
            sev,
            "KV Cache Hierarchy",
            85.0 if sev == "critical" else 68.0,
            {"hbm_kv_usage_p95_pct": hbm_peak, "index_evictions_per_sec": evictions},
            (
                "Active KV working set approaches or exceeds HBM capacity, "
                "causing block evictions, recomputation, or preemption."
            ),
            (
                "Enable Tiered Prefix Cache (CPU/NVMe offload), raise gpu-memory-utilization, "
                "or add replicas to expand aggregate HBM."
            ),
        )

    cache_hit = _finite_pos(case_metrics.get("prefix_cache_hit_rate"))
    load_cv = _finite_pos(case_metrics.get("token_load_cv"))
    skew_triggered = bool(pod_skew and pod_skew.get("triggered"))
    if (
        skew_triggered
        or (load_cv is not None and load_cv > 0.25)
        or (cache_hit is not None and cache_hit < 20.0 and record.get("shared_prefix"))
    ):
        add_finding(
            "routing_cache_miss",
            "Pod load skew or low prefix-cache locality",
            "warning",
            "EPP / Load Balancing",
            66.0,
            {
                "max_pod_skew_ratio": pod_skew.get("max_skew_ratio") if pod_skew else None,
                "skewed_role": pod_skew.get("dominant_role") if pod_skew else None,
                "token_load_cv": load_cv,
                "prefix_cache_hit_rate_pct": cache_hit,
            },
            "Traffic distribution across serving pods is uneven or requests missed warm prefix-cache replicas.",
            "Balance EPP prefix-affinity vs load-aware scorer weights, or upgrade to Precise Prefix-Cache Routing.",
        )

    gw_ms = sum(
        (stage_by_key.get(k) or {}).get("ms") or 0.0 for k in ("gateway_overhead", "epp_scheduling", "epp_processing")
    )
    total_ttft = breakdown.get("total_ttft_ms") if breakdown else None
    if (
        total_ttft
        and total_ttft > 50.0
        and gw_ms / total_ttft >= 0.35
        and breakdown
        and breakdown.get("attribution_mode") == "epp_bounded"
    ):
        add_finding(
            "gateway_epp_overhead",
            "Gateway / AuthZ / EPP routing overhead dominates TTFT",
            "warning",
            "Ingress & Router",
            62.0,
            {"gateway_and_epp_ms": round(gw_ms, 2), "share_ttft_pct": round(gw_ms / total_ttft * 100.0, 1)},
            "External Gateway TLS/ext_authz or EPP plugin execution adds substantial pre-engine latency.",
            "Check Gateway connection pools, ext_authz cache hit rate, and EPP plugin latency histograms.",
        )

    severity_rank = {"critical": 0, "warning": 1, "healthy": 2, "info": 3}
    findings.sort(key=lambda item: (severity_rank.get(item["severity"], 3), -item["impact_score"]))
    for rank_idx, item in enumerate(findings, start=1):
        item["rank"] = rank_idx

    if findings:
        top = findings[0]
        v_code = top["code"] if top["code"] in _FORENSICS_VERDICT_META else "queue_bound"
        v_label, v_sev, v_sub = _FORENSICS_VERDICT_META[v_code]
        headline = f"{v_label}: {top['title']}"
    else:
        v_code = "healthy"
        v_label, v_sev, v_sub = _FORENSICS_VERDICT_META["healthy"]
        headline = "All measured latency, throughput, and error indicators remained within healthy bounds."

    return {
        "schema_version": _FORENSICS_SCHEMA_VERSION,
        "evaluated_at": evaluated_at,
        "verdict": {
            "code": v_code,
            "label": v_label,
            "severity": v_sev,
            "subsystem": v_sub,
            "headline": headline,
        },
        "stage_latency_breakdown": breakdown,
        "pod_skew": pod_skew,
        "findings": findings,
    }


def _build_differential_forensics(
    guide_case: Mapping[str, Any], baseline_case: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """Summarize bottleneck shift and SLO capacity gain between a Baseline and a Candidate Guide."""
    if not baseline_case:
        return None
    g_metrics = guide_case.get("metrics") if isinstance(guide_case.get("metrics"), Mapping) else {}
    b_metrics = baseline_case.get("metrics") if isinstance(baseline_case.get("metrics"), Mapping) else {}
    g_for = g_metrics.get("forensics") if isinstance(g_metrics.get("forensics"), Mapping) else None
    b_for = b_metrics.get("forensics") if isinstance(b_metrics.get("forensics"), Mapping) else None
    if not g_for and not b_for:
        return None
    g_verdict = (g_for or {}).get("verdict") or {}
    b_verdict = (b_for or {}).get("verdict") or {}
    g_ops = g_metrics.get("operating_points") if isinstance(g_metrics.get("operating_points"), Mapping) else {}
    b_ops = b_metrics.get("operating_points") if isinstance(b_metrics.get("operating_points"), Mapping) else {}
    g_cap = _finite_pos(g_ops.get("recommended_load"))
    b_cap = _finite_pos(b_ops.get("recommended_load"))
    unit = g_ops.get("unit") or b_ops.get("unit") or "load"
    cap_delta_pct = round((g_cap - b_cap) / b_cap * 100.0, 1) if (g_cap is not None and b_cap and b_cap > 0) else None
    shifted = bool(g_verdict.get("code") and b_verdict.get("code") and g_verdict.get("code") != b_verdict.get("code"))

    clauses: list[str] = []
    if b_verdict.get("label"):
        b_pt = (b_for or {}).get("evaluated_at") or {}
        b_at = f" at {b_pt['load']} {b_pt.get('unit') or unit}" if b_pt.get("load") is not None else ""
        clauses.append(f"Baseline was {b_verdict['label']}{b_at}")
    if g_verdict.get("label"):
        g_pt = (g_for or {}).get("evaluated_at") or {}
        g_at = f" at {g_pt['load']} {g_pt.get('unit') or unit}" if g_pt.get("load") is not None else ""
        clauses.append(f"Candidate is {g_verdict['label']}{g_at}")
    if cap_delta_pct is not None:
        sign = "+" if cap_delta_pct > 0 else ""
        clauses.append(f"recommended operating load changed by {sign}{cap_delta_pct}% ({b_cap:g} -> {g_cap:g} {unit})")

    return {
        "baseline_verdict": b_verdict or None,
        "candidate_verdict": g_verdict or None,
        "bottleneck_shifted": shifted,
        "capacity_delta_pct": cap_delta_pct,
        "summary": "; ".join(clauses) + "." if clauses else None,
    }


def _has_phase1_cleanup(execution: Any) -> bool:
    if execution is None:
        return False
    diagnostics = getattr(execution, "diagnostics", None)
    diag_val = getattr(diagnostics, "value", None) if diagnostics is not None else None
    if not isinstance(diag_val, dict):
        return False
    cleanup = diag_val.get("cleanup")
    if not isinstance(cleanup, dict):
        return False
    phase1 = cleanup.get("phase1")
    return isinstance(phase1, dict) and bool(phase1.get("phase1Completed"))


def _namespace_has_active_execution(namespace: str) -> bool:
    list_executions = getattr(_store, "list_executions", None)
    if not callable(list_executions):
        return False
    return any(
        execution.namespace == namespace
        and execution.status not in {DeploymentStatus.CLEANED, DeploymentStatus.CLEANED_UP}
        for execution in list_executions()
    )


def _ready_deployment_case(workflow_id: str, evaluation_case: dict):
    if evaluation_case.get("cleanup_status") == "pending_admin_cleanup":
        return None, None
    # Evaluation-created runs already have a durable direct link. Older runs
    # may not carry evaluation IDs in each deployment request's provenance.
    candidate_run_ids = [evaluation_case["deployment_run_id"]] if evaluation_case.get("deployment_run_id") else []
    for run in sorted(_store.list_runs(), key=lambda item: item.created_at, reverse=True):
        if any(
            item.create_request.provenance.get("evaluation_id") == workflow_id
            and item.create_request.provenance.get("evaluation_case_id") == evaluation_case["id"]
            for item in run.cases
        ):
            candidate_run_ids.append(run.id)
    for run_id in candidate_run_ids:
        if not run_id:
            continue
        deployment = _store.get_run(run_id)
        if deployment is None:
            continue
        ready_cases = [
            item
            for item in deployment.cases
            if item.status.value == "ready"
            and item.execution_id
            and (execution := _store.get_execution(item.execution_id)) is not None
            and execution.status == DeploymentStatus.READY
            and not _has_phase1_cleanup(execution)
        ]
        ready_case = max(ready_cases, key=lambda item: item.attempt, default=None)
        if ready_case is not None:
            return deployment, ready_case
    return None, None


async def _delete_previous_evaluation_deployment(workflow: dict, case: dict, run_id: str) -> None:
    """Clean a failed/cancelled deployment before retry prepares its replacement."""
    if not _deployment_owned(workflow, case):
        return
    previous_run = _store.get_run(run_id)
    if previous_run is None:
        return
    run_provenance = getattr(previous_run, "provenance", None) or {}
    run_evaluation_id = run_provenance.get("evaluation_id")
    if run_evaluation_id and run_evaluation_id != workflow.get("id"):
        return
    for sibling in workflow.get("cases", []):
        if sibling is case or sibling.get("deployment_run_id") != run_id:
            continue
        if sibling.get("status") == "succeeded" or sibling.get("preserve_deployment"):
            return
        if sibling.get("status") not in _TERMINAL_EVALUATE_STATUSES:
            return
    try:
        worker = deployment_run_manager.worker_for_run(run_id)
        if previous_run.status.value in {"queued", "running", "cancelling"}:
            await worker.cancel_evaluation_deployment(run_id)
        else:
            await worker.delete_run(run_id)
    except DeploymentCleanupPermissionDenied as cleanup_handoff_error:
        _record_case_cleanup_handoff(workflow, case, cleanup_handoff_error)
    except Exception as cleanup_error:
        raise HTTPException(
            status_code=409,
            detail=f"Previous deployment {run_id} could not be cleaned before retry: {cleanup_error}",
        ) from cleanup_error


def _restore_deployment_links(workflow: dict) -> bool:
    """Reconnect Guide deployments that were started outside the workflow task."""
    changed = False
    for evaluation_case in workflow.get("cases", []):
        matching_runs = [
            run
            for run in _store.list_runs()
            if any(
                case.create_request.provenance.get("evaluation_id") == workflow["id"]
                and case.create_request.provenance.get("evaluation_case_id") == evaluation_case["id"]
                for case in run.cases
            )
        ]
        if not matching_runs:
            continue
        deployment = max(matching_runs, key=lambda run: run.created_at)
        matching_cases = [
            case
            for case in deployment.cases
            if case.create_request.provenance.get("evaluation_id") == workflow["id"]
            and case.create_request.provenance.get("evaluation_case_id") == evaluation_case["id"]
        ]
        latest_case = max(matching_cases, key=lambda case: case.attempt, default=None)
        if latest_case is None:
            continue
        updates = {
            "deployment_run_id": deployment.id,
            "deployment_case_id": latest_case.id,
            "execution_id": latest_case.execution_id,
        }
        if evaluation_case.get("status") in {"queued", "deploying", "failed"}:
            updates["status"] = latest_case.status.value
        if any(evaluation_case.get(key) != value for key, value in updates.items()):
            evaluation_case.update(updates)
            changed = True
    return changed


async def _wait_for_deployment(run_id: str) -> tuple[object, object]:
    while True:
        deployment = _store.get_run(run_id)
        if deployment is None:
            raise ValueError("deployment run is no longer available")
        ready = next((item for item in deployment.cases if item.status.value == "ready" and item.execution_id), None)
        if ready:
            return deployment, ready
        # Another API process may reconcile the shared store before manifest
        # creation/readiness has finished. Let the owning worker settle first.
        if deployment.status.value == "failed" and deployment_run_manager.is_run_active(run_id):
            await asyncio.sleep(3)
            continue
        if deployment.status.value in {"failed", "cancelled", "cleaned"}:
            detail = next(
                (item.failure.detail for item in deployment.cases if item.failure and item.failure.detail), None
            )
            raise ValueError(detail or f"deployment ended with status {deployment.status.value}")
        await asyncio.sleep(3)


def _link_evaluation_benchmark(workflow: dict, case: dict, benchmark: dict) -> None:
    benchmark.update(
        deployment_ownership="evaluation" if _deployment_owned(workflow, case) else "existing-endpoint",
        evaluation_workflow_id=workflow["id"],
        evaluation_case_id=case["id"] if "cases" in workflow else None,
        configuration_artifact_id=case.get("configuration_artifact_id") or workflow.get("configuration_artifact_id"),
    )
    _save(benchmark)


def _enrich_benchmark_result(record: dict) -> bool:
    """One result pipeline for standalone runs and workflow cases, including history."""
    changed = _backfill_metric_summary(record)
    for enrich in (apply_request_evidence, _apply_capacity_metrics, _apply_guide_mechanism_metrics, _apply_diagnosis):
        changed = enrich(record) or changed
    return changed


def _enriched_benchmark_snapshot(candidate: dict) -> dict:
    """Enrich an event-loop-owned copy so a timeout cannot race the live record save."""
    _enrich_benchmark_result(candidate)
    return candidate


def _hydrate_benchmark_context(run: dict) -> bool:
    """Retain deployment facts without transferring deployment lifecycle ownership."""
    execution_id = run.get("deployment_execution_id")
    execution = _store.get_execution(execution_id) if execution_id else None
    if execution is None:
        return False
    updates = {}
    artifact_ids = [item.artifact_id for item in getattr(execution, "configuration_artifacts", ())]
    if artifact_ids and not run.get("configuration_artifact_ids"):
        updates["configuration_artifact_ids"] = artifact_ids
    if not run.get("namespace"):
        updates["namespace"] = execution.namespace
    if not run.get("model"):
        # Keep legacy history readable when model metadata is incomplete. A Model
        # Service run must display its published name, matching what _execute()
        # will actually request through the Gateway.
        with contextlib.suppress(ValueError):
            updates["model"] = run.get("model_service_published_name") or _execution_model(execution)
    if not run.get("endpoint") and execution.endpoint:
        updates["endpoint"] = (
            execution.endpoint.baseline_url if run.get("use_baseline_endpoint") else execution.endpoint.url
        )
    if not run.get("deployment_configuration"):
        for deployment in _store.list_runs():
            case = next((item for item in deployment.cases if item.execution_id == execution_id), None)
            if case is not None:
                configuration = deployment.source_configurations[case.source_configuration_ordinal]
                updates.update(
                    deployment_configuration=configuration.model_dump(mode="json"),
                    deployment_run_id=deployment.id,
                    deployment_case_id=case.id,
                )
                break
    # Discovered executions can outlive their DeploymentRun. Their immutable
    # JSON configuration artifacts are still sufficient to recover guide facts.
    if not run.get("deployment_configuration") and "deployment_configuration" not in updates:
        for artifact in execution.configuration_artifacts:
            try:
                content = json.loads(artifact.content or "null")
            except json.JSONDecodeError:
                continue
            if not isinstance(content, dict) or not isinstance(content.get("model"), dict):
                continue
            configuration = DeployableConfiguration(
                type=artifact.provider_ref,
                provider_ref=artifact.provider_ref,
                format="helm",
                content=content,
                checksum=configuration_checksum(content),
            )
            updates["deployment_configuration"] = configuration.model_dump(mode="json")
            break
    context = {**run, **updates}
    if context.get("deployment_configuration"):
        updates["configuration"] = _configuration_facts(context)
        updates["guide"] = updates["configuration"].get("guide")
    changed = any(run.get(key) != value for key, value in updates.items())
    run.update(updates)
    return changed


def _benchmark_response(run: dict) -> dict:
    """Add read-only deployment evidence; leave the original benchmark fields intact."""
    response = dict(run)
    execution_id = run.get("deployment_execution_id")
    execution = _store.get_execution(execution_id) if execution_id else None
    response["deployment_cases"] = (
        [
            {
                "id": run.get("deployment_case_id") or execution_id,
                "execution_id": execution_id,
                "guide": run.get("guide"),
                "namespace": execution.namespace if execution else run.get("namespace"),
                "endpoint": run.get("endpoint_used") or run.get("endpoint"),
                "status": execution.status if execution else "unavailable",
                "execution_status": execution.status if execution else "unavailable",
                "monitoring_setup": execution.monitoring_setup if execution else None,
                "diagnostics": execution.diagnostics if execution else None,
                "resource_snapshot": run.get("resource_snapshot"),
            }
        ]
        if execution_id
        else []
    )
    return response


def _resolve_run_cluster_id(run: dict, execution_id: str) -> str | None:
    if run.get("cluster_id"):
        return str(run["cluster_id"])
    execution = _store.get_execution(execution_id) if execution_id else None
    if execution is not None:
        provenance = getattr(execution, "provenance", None) or {}
        if provenance.get("cluster_server_id"):
            return str(provenance["cluster_server_id"])
        if provenance.get("cluster_session_id"):
            with contextlib.suppress(Exception):
                sess = sessions.get_session(provenance["cluster_session_id"])
                if sess is not None and getattr(sess, "server_id", None):
                    return str(sess.server_id)
    if run.get("cluster_session_id"):
        with contextlib.suppress(Exception):
            sess = sessions.get_session(run["cluster_session_id"])
            if sess is not None and getattr(sess, "server_id", None):
                return str(sess.server_id)
    if execution_id:
        with contextlib.suppress(Exception):
            return deployment_monitoring.resolve_execution_cluster_id(execution_id)
    return None


def _wait_metrics_accepts_optional_epp(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "allow_optional_epp" or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


async def _prepare_benchmark_monitoring(run: dict) -> None:
    """Require serving scrapes before starting traffic, including borrowed endpoints."""
    timeout = float(run.get("wait_timeout_seconds") or _MONITORING_PREPARE_TIMEOUT)
    run["monitoring"] = {"status": "preparing", "enabled": False}
    _save(run)
    skipped_k8s_error: Exception | None = None
    prom_endpoint = None
    try:
        async with asyncio.timeout(timeout):
            execution_id = run["deployment_execution_id"]
            if await wait_for_deployment_metrics(execution_id, timeout_seconds=0):
                run["monitoring"].update(
                    status="ready", enabled=True, source="existing", message="Using existing Prometheus targets"
                )
            else:
                try:
                    status = await deployment_monitoring.enable(execution_id, for_benchmark=True)
                except deployment_monitoring.DeploymentMonitoringError as mon_err:
                    is_k8s_perm_error = (
                        mon_err.status_code == 403
                        or mon_err.code == "admin_handoff_required"
                        or is_forbidden_error(str(mon_err))
                    )
                    if not is_k8s_perm_error:
                        raise
                    cluster_id = _resolve_run_cluster_id(run, execution_id)
                    prom_endpoint = await resolve_prometheus_endpoint(cluster_id, allow_port_forward=True)
                    if prom_endpoint is None:
                        raise
                    skipped_k8s_error = mon_err
                    logger.warning(
                        "Benchmark %s skipped Kubernetes monitoring mutation on cluster %s (%s); "
                        "polling Prometheus HTTP API (%s)",
                        run.get("id") or execution_id,
                        cluster_id,
                        mon_err.code,
                        prom_endpoint.base_url,
                    )
                    run["monitoring"].update(
                        source="prometheus_http",
                        permission_note=redact_monitoring_error(str(mon_err)),
                        message=(
                            "Kubernetes monitoring mutation skipped on non-admin cluster; "
                            "polling Prometheus HTTP API for serving samples"
                        ),
                    )
                else:
                    run["monitoring"].update(
                        resources={
                            "servicemonitors": status.get("servicemonitors", []),
                            "podmonitors": status.get("podmonitors", []),
                        },
                        message="Waiting for Prometheus to load deployment targets and collect serving samples",
                    )
                _save(run)
                if skipped_k8s_error is not None and _wait_metrics_accepts_optional_epp(wait_for_deployment_metrics):
                    wait_coro = wait_for_deployment_metrics(
                        execution_id,
                        timeout_seconds=timeout,
                        allow_optional_epp=True,
                    )
                else:
                    wait_coro = wait_for_deployment_metrics(execution_id, timeout_seconds=timeout)
                pending = asyncio.create_task(wait_coro)
                try:
                    while not pending.done():
                        run["heartbeat_at"] = _now()
                        _save(run)
                        await asyncio.wait({pending}, timeout=5.0)
                    if not await pending:
                        raise TimeoutError
                finally:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                run["monitoring"].update(status="ready", enabled=True, message="Serving metrics are ready")
    except TimeoutError as error:
        if skipped_k8s_error is not None and prom_endpoint is not None:
            message = (
                f"Monitoring preparation exceeded {timeout:g}s waiting for serving metrics from Prometheus HTTP API "
                f"({prom_endpoint.base_url}); benchmark traffic was not started. "
                f"Check Prometheus targets in namespace '{run.get('namespace') or 'deployment'}' or complete "
                f"deployment monitoring setup as an Orchestration administrator: "
                f"{redact_monitoring_error(str(skipped_k8s_error))}"
            )
        else:
            message = (
                f"Monitoring preparation exceeded {timeout:g}s. Benchmark traffic was not started. "
                "Check Prometheus configuration reloads, serving targets and Monitor selectors, then retry."
            )
        run["monitoring"].update(status="unavailable", message=message)
        raise RuntimeError(message) from error
    except Exception as error:
        message = (
            f"Monitoring preparation failed; benchmark traffic was not started: {redact_monitoring_error(str(error))}"
        )
        run["monitoring"].update(status="unavailable", message=message)
        raise RuntimeError(message) from error
    finally:
        _save(run)


async def _wait_for_benchmark(run_id: str) -> dict:
    while True:
        benchmark = _get("benchmark", run_id)
        if benchmark is None:
            raise ValueError("benchmark run is no longer available")
        if benchmark["status"] in _TERMINAL_EVALUATE_STATUSES:
            # Terminal metrics can be saved before the runner's async finally
            # finishes. Do not release its deployment while it is still active.
            with evaluation_lock("benchmark", run_id) as settled:
                if settled:
                    return benchmark
        await asyncio.sleep(3)


def _comparison_report(workflow: dict) -> dict:
    by_id = {case["id"]: case for case in workflow["cases"]}
    comparisons = []
    for case in workflow["cases"]:
        if case["kind"] != "guide":
            continue
        guide_metrics = case.get("metrics") or {}
        guide_matrix = case.get("matrix_results") or []
        guide_rate_stages = case.get("rate_stage_results") or []
        baseline_case_ids = case.get("baseline_case_ids") or (
            [case["baseline_case_id"]] if case.get("baseline_case_id") else []
        )
        baselines = [by_id[item] for item in baseline_case_ids if item in by_id] or [None]
        for baseline in baselines:
            guide_configuration = _configuration_facts(case)
            baseline_configuration = _configuration_facts(baseline) if baseline else {}
            baseline_metrics = baseline.get("metrics") if baseline else {}
            baseline_matrix = (baseline.get("matrix_results") if baseline else None) or []
            baseline_rate_stages = (baseline.get("rate_stage_results") if baseline else None) or []
            guide_mechanism = guide_metrics.get("mechanism_metrics") or {}
            baseline_mechanism = (baseline_metrics or {}).get("mechanism_metrics") or {}
            comparisons.append(
                {
                    "workload_id": case["workload_ids"][0],
                    "scenario_id": case.get("scenario_id"),
                    "scenario_name": case.get("scenario_name"),
                    "sla": _sla_evaluation(guide_metrics, case.get("sla_targets") or {}),
                    "guide": guide_configuration.get("guide"),
                    "guide_configuration": guide_configuration,
                    "baseline_configuration": baseline_configuration,
                    "guide_case_id": case["id"],
                    "baseline_case_id": baseline.get("id") if baseline else None,
                    "baseline_type": baseline.get("baseline_type", "direct-vllm") if baseline else None,
                    "parity": _comparison_parity(guide_configuration, baseline_configuration)
                    if baseline
                    else {"valid": False, "checks": {}},
                    "guide_metrics": guide_metrics,
                    "baseline_metrics": baseline_metrics or {},
                    "delta_percent": {
                        metric: round(
                            (guide_metrics[metric] - baseline_metrics[metric]) / baseline_metrics[metric] * 100, 2
                        )
                        for metric in (
                            "throughput_tps",
                            "input_throughput_tps",
                            "throughput_rps",
                            "ttft_ms",
                            "itl_ms",
                            "tpot_ms",
                            "request_latency_ms",
                            "error_rate",
                            "maximum_stable_qps",
                            "slo_goodput_rps",
                            "prefix_cache_hit_rate",
                            "token_load_cv",
                        )
                        if isinstance(guide_metrics.get(metric), (int, float))
                        and isinstance((baseline_metrics or {}).get(metric), (int, float))
                        and baseline_metrics[metric]
                    },
                    "mechanism_delta_percent": {
                        metric: round(
                            (guide_mechanism[metric] - baseline_mechanism[metric]) / baseline_mechanism[metric] * 100, 2
                        )
                        for metric in set(guide_mechanism) & set(baseline_mechanism)
                        if isinstance(guide_mechanism.get(metric), (int, float))
                        and isinstance(baseline_mechanism.get(metric), (int, float))
                        and baseline_mechanism[metric]
                    },
                    "matrix_statistics": _matrix_comparison(guide_matrix, baseline_matrix)
                    if guide_matrix and baseline_matrix
                    else None,
                    "rate_stage_statistics": _rate_stage_comparison(guide_rate_stages, baseline_rate_stages)
                    if guide_rate_stages and baseline_rate_stages
                    else None,
                    "differential_forensics": _build_differential_forensics(case, baseline),
                }
            )
    topology_comparisons = []
    if workflow.get("compare_configurations", True):
        guides = [case for case in workflow["cases"] if case.get("kind") == "guide"]
        for left_index, left in enumerate(guides):
            for right in guides[left_index + 1 :]:
                if left.get("scenario_id") != right.get("scenario_id"):
                    continue
                left_facts = _configuration_facts(left)
                right_facts = _configuration_facts(right)
                left_metrics = left.get("metrics") or {}
                right_metrics = right.get("metrics") or {}
                topology_comparisons.append(
                    {
                        "left_case_id": left["id"],
                        "right_case_id": right["id"],
                        "left": left_facts,
                        "right": right_facts,
                        "left_metrics": left_metrics,
                        "right_metrics": right_metrics,
                        "ratio": {
                            metric: round(left_metrics[metric] / right_metrics[metric], 4)
                            for metric in (
                                "throughput_tps",
                                "input_throughput_tps",
                                "throughput_rps",
                                "ttft_ms",
                                "itl_ms",
                                "tpot_ms",
                                "request_latency_ms",
                                "error_rate",
                            )
                            if isinstance(left_metrics.get(metric), (int, float))
                            and isinstance(right_metrics.get(metric), (int, float))
                            and right_metrics[metric]
                        },
                        "matrix_statistics": _matrix_comparison(
                            left.get("matrix_results") or [], right.get("matrix_results") or []
                        )
                        if left.get("matrix_results") and right.get("matrix_results")
                        else None,
                        "rate_stage_statistics": _rate_stage_comparison(
                            left.get("rate_stage_results") or [], right.get("rate_stage_results") or []
                        )
                        if left.get("rate_stage_results") and right.get("rate_stage_results")
                        else None,
                    }
                )
    return {
        "generated_at": _now(),
        "comparison_version": 2,
        "comparisons": comparisons,
        "topology_comparisons": topology_comparisons,
    }


def _comparison_report_needs_refresh(report: dict | None) -> bool:
    """Detect reports created before rate-stage absolutes/config identities were persisted."""
    if not report or report.get("comparison_version") != 2:
        return True
    for comparison in report.get("comparisons") or []:
        if "parity" not in comparison or "mechanism_delta_percent" not in comparison:
            return True
        statistics = comparison.get("rate_stage_statistics") or {}
        if statistics.get("rows") and (
            not comparison.get("guide_configuration")
            or not comparison.get("baseline_configuration")
            or any("guide" not in row or "baseline" not in row for row in statistics["rows"])
        ):
            return True
    return False


async def _run_case_benchmark(workflow, case, execution_id, *, use_baseline_endpoint=False):
    request = case_benchmark_request(
        workflow, case, execution_id, _benchmark_specification(case), use_baseline_endpoint=use_baseline_endpoint
    )
    await execute_case_benchmark(
        workflow,
        case,
        request,
        create_run=create_run,
        link_benchmark=_link_evaluation_benchmark,
        save=_save,
        wait_for_benchmark=_wait_for_benchmark,
        enrich=_enrich_benchmark_result,
        now=_now,
    )
    if workflow.get("status") == "running" and all(item["status"] == "succeeded" for item in workflow["cases"]):
        workflow.update(
            status="succeeded",
            report=_comparison_report(workflow),
            active_case_id=None,
            finished_at=_now(),
        )
        _save(workflow)


def _record_case_cleanup_handoff(
    workflow: dict,
    case: dict,
    error: DeploymentCleanupPermissionDenied,
) -> None:
    payload = dict(error.payload) if isinstance(getattr(error, "payload", None), dict) else {}
    case["cleanup_status"] = "pending_admin_cleanup"
    case["cleanup_handoff"] = payload
    case["cleanup_error"] = None
    pending = workflow.setdefault("pending_admin_cleanups", [])
    execution_id = payload.get("executionId") or case.get("execution_id")
    summary = {
        "case_id": case.get("id"),
        "executionId": execution_id,
        "clusterId": payload.get("clusterId") or workflow.get("cluster_id"),
        "namespace": payload.get("namespace") or case.get("namespace"),
        "phase1Completed": bool(payload.get("phase1Completed", True)),
        "adminCleanup": payload.get("adminCleanup"),
    }
    existing_idx = next(
        (
            idx
            for idx, item in enumerate(pending)
            if isinstance(item, dict)
            and (
                (execution_id and item.get("executionId") == execution_id)
                or (not execution_id and item.get("case_id") == case.get("id"))
            )
        ),
        None,
    )
    if existing_idx is None:
        pending.append(summary)
    else:
        pending[existing_idx] = summary


def _clear_owned_case_namespace(
    workflow: dict,
    case: dict,
    requested_namespaces: Mapping[str, str],
) -> None:
    group_id = case.get("deployment_group_id") or case["id"]
    target_ns = case.get("target_namespace")
    had_cleanup_handoff = case.get("cleanup_status") == "pending_admin_cleanup"
    has_active_ns = (
        isinstance(target_ns, str) and bool(target_ns.strip()) and _namespace_has_active_execution(target_ns.strip())
    )
    clear_namespace = group_id not in requested_namespaces and (had_cleanup_handoff or has_active_ns)
    for sibling in workflow.get("cases", []):
        if sibling is not case and sibling.get("status") == "succeeded":
            continue
        sibling_group = sibling.get("deployment_group_id") or sibling["id"]
        if sibling_group != group_id:
            continue
        sibling.pop("cleanup_status", None)
        sibling.pop("cleanup_handoff", None)
        sibling.pop("cleanup_error", None)
        if clear_namespace:
            sibling.pop("target_namespace", None)


def _pool_claim_held(workflow: Mapping[str, Any], namespace: str, claim_id: str | None) -> bool:
    """Only a pool namespace this workflow's owner claimed is pinned; otherwise the pool allocates one."""
    from llm_d_lens.deploy.namespace_pool import NamespacePoolError, validate_claim

    cluster_id = workflow.get("cluster_id")
    if not cluster_id:
        return False
    try:
        validate_claim(str(cluster_id), namespace, owner_user_id=workflow.get("owner_user_id"), claim_id=claim_id)
    except NamespacePoolError:
        return False
    return True


def _permission_preflight_error_response(error: Exception) -> JSONResponse | None:
    from llm_d_lens.deploy.namespace_pool import NamespacePoolError

    if isinstance(error, NamespacePoolError):
        return JSONResponse(status_code=error.status_code, content=error.to_response_payload())
    if isinstance(error, DeploymentAdminSetupRequiredError):
        return JSONResponse(status_code=403, content=error.to_response_payload())
    if isinstance(error, (DeploymentClusterAuthError, ClusterInventoryAuthError)):
        return problem(401, "Kubeconfig unauthorized", str(error), "kubeconfig_unauthorized")
    if isinstance(error, DeploymentCapabilityValidationError):
        return problem(
            error.status_code,
            "Invalid deployment namespace or permission check",
            str(error),
            error.code,
        )
    if isinstance(error, DeploymentCapabilityUnavailableError):
        return problem(503, "Cluster permission check unavailable", str(error), error.code)
    return None


def _epp_service_accounts_from_bundle(bundle: Any) -> list[str]:
    if not isinstance(bundle, Mapping):
        return []
    helm = bundle.get("helm")
    if not isinstance(helm, Mapping):
        return []
    release_name = helm.get("releaseName")
    if isinstance(release_name, str) and release_name.strip():
        return [f"{release_name.strip().lower()[:40]}-epp"]
    return []


def _manifest_has_lws(manifest: str | None) -> bool:
    if not isinstance(manifest, str) or not manifest.strip():
        return False
    try:
        return any(
            isinstance(doc, Mapping) and doc.get("kind") == "LeaderWorkerSet" for doc in yaml.safe_load_all(manifest)
        )
    except yaml.YAMLError:
        return False


def _validate_requested_target_namespaces(
    requested_namespaces: Mapping[str, str] | None,
    *,
    cluster_id: str | None,
    cases: list[dict],
    owner_user_id: str | None = None,
    claim_ids: Mapping[str, str] | None = None,
) -> dict[str, str]:
    if not requested_namespaces:
        return {}
    valid_keys: set[str] = set()
    frozen_by_key: dict[str, str] = {}
    for case in cases:
        if case.get("baseline_type") == "kubernetes-service":
            continue
        group_id = case.get("deployment_group_id") or case["id"]
        valid_keys.add(group_id)
        if case.get("prepared_plan_id"):
            from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao

            plan_key = f"{group_id}:{case['prepared_plan_id']}"
            valid_keys.add(plan_key)
            plan = DeploymentPlanDao().get(case["prepared_plan_id"])
            if plan and plan.cluster_id == cluster_id and plan.owner_user_id == owner_user_id:
                artifacts = plan.payload.get("artifacts", [])
                if len(artifacts) == 1 and (frozen := artifacts[0].get("context", {}).get("namespace")):
                    frozen_by_key.update({group_id: frozen, plan_key: frozen})
    validated: dict[str, str] = {}
    seen_namespaces: set[str] = set()
    for raw_key, raw_ns in requested_namespaces.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise DeploymentCapabilityValidationError(
                "target_namespaces keys must be non-empty strings",
                code="invalid_target_namespace_key",
                status_code=422,
            )
        key = raw_key.strip()
        if key not in valid_keys:
            raise DeploymentCapabilityValidationError(
                f"target_namespaces key {key!r} does not match any deployment group in this evaluation",
                code="invalid_target_namespace_key",
                status_code=422,
            )
        validated_ns = capabilities.validate_deployment_namespace(raw_ns, cluster_id=cluster_id)
        if cluster_id and frozen_by_key.get(key) != validated_ns:
            # Only a pool namespace this Lens holds a claim on can be pinned. A verified but
            # unclaimed namespace (for example the one an administrator just bootstrapped) is
            # treated as a preference and the pool allocates/checks its own namespace instead.
            from llm_d_lens.deploy.namespace_pool import NamespacePoolError, validate_claim

            try:
                validate_claim(
                    cluster_id, validated_ns, owner_user_id=owner_user_id, claim_id=(claim_ids or {}).get(key)
                )
            except NamespacePoolError:
                continue
        if validated_ns in seen_namespaces:
            raise DeploymentCapabilityValidationError(
                f"duplicate target namespace {validated_ns!r} across deployment groups",
                code="duplicate_namespace",
                status_code=422,
            )
        seen_namespaces.add(validated_ns)
        validated[key] = validated_ns
    return validated


def _apply_requested_target_namespaces(
    workflow: dict,
    requested_namespaces: Mapping[str, str] | None,
    *,
    cluster_id: str | None,
    include_prepared_plans: bool = True,
    only_pending: bool = False,
) -> dict[str, str]:
    validated = _validate_requested_target_namespaces(
        requested_namespaces,
        cluster_id=cluster_id,
        cases=workflow.get("cases", []),
        owner_user_id=workflow.get("owner_user_id"),
        claim_ids=workflow.get("namespace_claim_ids"),
    )
    if not validated:
        return {}
    for case in workflow.get("cases", []):
        if case.get("baseline_type") == "kubernetes-service" or case.get("status") == "succeeded":
            continue
        if not include_prepared_plans and case.get("prepared_plan_id"):
            continue
        if only_pending and _ready_deployment_case(workflow["id"], case)[1] is not None:
            continue
        group_id = case.get("deployment_group_id") or case["id"]
        plan_key = f"{group_id}:{case['prepared_plan_id']}" if case.get("prepared_plan_id") else None
        target_ns = validated.get(plan_key) if plan_key and plan_key in validated else validated.get(group_id)
        if target_ns:
            case["target_namespace"] = target_ns
            case["namespace_claim_id"] = (workflow.get("namespace_claim_ids") or {}).get(
                plan_key if plan_key in validated else group_id
            )
    return validated


def _deployment_group_permission_targets(
    workflow: dict,
    *,
    requested_namespaces: Mapping[str, str] | None = None,
    include_prepared_plans: bool = True,
    only_pending: bool = False,
) -> list[Any]:
    from llm_d_lens.configuration.disaggregated_set import disaggregated_sets
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
    from llm_d_lens.deploy.prepared_plans import plan_documents

    targets: list[Any] = []
    seen_dedupe: set[str] = set()
    seen_target_keys: set[str] = set()
    requested = requested_namespaces or {}

    for case in _ordered_evaluation_cases(workflow.get("cases", [])):
        if case.get("baseline_type") == "kubernetes-service" or case.get("status") == "succeeded":
            continue
        if only_pending and _ready_deployment_case(workflow["id"], case)[1] is not None:
            continue
        plan_id = case.get("prepared_plan_id")
        if plan_id and not include_prepared_plans:
            continue
        group_id = case.get("deployment_group_id") or case["id"]
        dedupe_key = f"prepared:{plan_id}" if plan_id else group_id
        if dedupe_key in seen_dedupe:
            continue
        seen_dedupe.add(dedupe_key)
        target_key = group_id if group_id not in seen_target_keys else f"{group_id}:{plan_id}"
        seen_target_keys.add(target_key)

        configuration = _case_configuration(workflow, case)
        deployment_name = configuration.provenance.get("deployment_name")
        provider_ref = configuration.provider_ref
        content = configuration.content or {}
        official_guide = content.get("officialGuide") if isinstance(content.get("officialGuide"), Mapping) else {}

        if plan_id:
            plan = DeploymentPlanDao().get(plan_id)
            if plan is None:
                raise HTTPException(status_code=409, detail="Prepared Evaluation plan is unavailable")
            artifacts = (plan.payload or {}).get("artifacts") or []
            entry = artifacts[0] if artifacts else {}
            frozen_ns = (entry.get("context") or {}).get("namespace")
            explicit_ns = requested.get(target_key) or requested.get(group_id)
            if explicit_ns and frozen_ns and explicit_ns != frozen_ns:
                raise DeploymentCapabilityValidationError(
                    f"target_namespaces[{target_key!r}] does not match prepared plan namespace {frozen_ns!r}",
                    code="invalid_namespace",
                    status_code=422,
                )
            contract = (entry.get("artifact") or {}).get("deployment_contract") or {}
            bundle = contract.get("deploymentBundle")
            runtime = (entry.get("context") or {}).get("runtime") or {}
            storage_volume_id = runtime.get("storageVolumeId")
            uses_storage = bool(storage_volume_id or contract.get("preparedStorage"))
            documents = plan_documents(plan, 0) if artifacts else []
            uses_lws = bool(disaggregated_sets(documents)) or any(
                doc.get("kind") == "LeaderWorkerSet" for doc in documents
            )
            manifest_parts = [entry.get("manifest") or ""]
            if bundle:
                frozen_manifest = (bundle.get("frozen") or {}).get("manifest")
                if frozen_manifest:
                    manifest_parts.append(frozen_manifest)
                for asset in bundle.get("resources") or ():
                    if asset.get("content"):
                        manifest_parts.append(asset["content"])
            combined_manifest = "\n---\n".join(part for part in manifest_parts if part.strip()) or None
            prepared_ns = contract.get("preparedNamespace") or {}
            prepared_labels = (prepared_ns.get("metadata") or {}).get("labels") or {}
            prepared_request_id = prepared_labels.get("lens.io/prepared-request")
            namespace_labels = prepared_labels or (
                runtime.get("namespaceLabels") if isinstance(runtime.get("namespaceLabels"), Mapping) else None
            )
            epp_service_accounts = _epp_service_accounts_from_bundle(bundle) or _epp_service_accounts_from_bundle(
                official_guide.get("deploymentBundle")
            )
            targets.append(
                capabilities.DeploymentPermissionTarget(
                    key=target_key,
                    namespace=frozen_ns or explicit_ns,
                    deployment_name=str(deployment_name) if deployment_name else None,
                    provider_ref=provider_ref,
                    prepared_plan_id=plan_id,
                    prepared_request_id=prepared_request_id,
                    uses_storage=uses_storage,
                    storage_volume_id=storage_volume_id,
                    uses_lws=uses_lws,
                    uses_router=bool(bundle),
                    epp_service_accounts=epp_service_accounts,
                    manifest=combined_manifest,
                    namespace_labels=dict(namespace_labels) if isinstance(namespace_labels, Mapping) else None,
                )
            )
            continue

        runtime = content.get("runtime") if isinstance(content.get("runtime"), Mapping) else {}
        manifest_parts = [official_guide.get("renderedManifest") or ""]
        bundle = official_guide.get("deploymentBundle")
        if isinstance(bundle, Mapping):
            frozen = bundle.get("frozen")
            frozen_manifest = frozen.get("manifest") if isinstance(frozen, Mapping) else None
            if isinstance(frozen_manifest, str) and frozen_manifest.strip():
                manifest_parts.append(frozen_manifest)
            for asset in bundle.get("resources") or ():
                if isinstance(asset, Mapping) and isinstance(asset.get("content"), str):
                    manifest_parts.append(asset["content"])
        manifest = "\n---\n".join(part for part in manifest_parts if part.strip()) or None
        storage_volume_id = runtime.get("storageVolumeId")
        explicit_namespace = requested.get(target_key) or requested.get(group_id)
        namespace = explicit_namespace or case.get("target_namespace")
        if (
            namespace
            and not explicit_namespace
            and not _pool_claim_held(workflow, str(namespace), case.get("namespace_claim_id"))
        ):
            # A previous attempt's namespace is reusable only while this workflow still holds its claim.
            namespace = None
        namespace_labels = runtime.get("namespaceLabels")
        targets.append(
            capabilities.DeploymentPermissionTarget(
                key=target_key,
                namespace=namespace,
                deployment_name=str(deployment_name) if deployment_name else None,
                provider_ref=provider_ref,
                prepared_plan_id=None,
                prepared_request_id=None,
                uses_storage=bool(storage_volume_id),
                storage_volume_id=storage_volume_id,
                uses_lws=_manifest_has_lws(manifest),
                uses_router=provider_ref != "baseline-vllm",
                epp_service_accounts=_epp_service_accounts_from_bundle(official_guide.get("deploymentBundle")),
                manifest=manifest,
                namespace_labels=dict(namespace_labels) if isinstance(namespace_labels, Mapping) else None,
            )
        )
    return targets


def _has_stale_bootstrap_marker(report: Mapping[str, Any] | None) -> bool:
    """Return True when a permission report or any target carries a stale bootstrap marker."""
    if not isinstance(report, Mapping):
        return False
    marker = report.get("marker")
    if isinstance(marker, Mapping) and marker.get("status") == "stale":
        return True
    for item in report.get("targets") or ():
        if not isinstance(item, Mapping):
            continue
        item_marker = item.get("marker")
        if isinstance(item_marker, Mapping) and item_marker.get("status") == "stale":
            return True
    return False


async def _preflight_evaluation_permissions(
    workflow: dict,
    *,
    cluster_id: str | None,
    owner_user_id: str | None,
    requested_namespaces: Mapping[str, str] | None = None,
    include_prepared_plans: bool = True,
    only_pending: bool = False,
) -> dict[str, str]:
    validated = _validate_requested_target_namespaces(
        requested_namespaces,
        cluster_id=cluster_id,
        cases=workflow.get("cases", []),
        owner_user_id=owner_user_id,
        claim_ids=workflow.get("namespace_claim_ids"),
    )
    if not cluster_id or cluster_registry.get_cluster(cluster_id) is None:
        return _apply_requested_target_namespaces(
            workflow,
            validated,
            cluster_id=cluster_id,
            include_prepared_plans=include_prepared_plans,
            only_pending=only_pending,
        )
    targets = _deployment_group_permission_targets(
        workflow,
        requested_namespaces=validated,
        include_prepared_plans=include_prepared_plans,
        only_pending=only_pending,
    )
    # Only the simultaneous requirement is checked up front. One probe namespace is kept for the
    # next group to deploy; every later group acquires and permission-checks its own namespace at
    # deploy time so sequential evaluations do not hold a Lease per group.
    from llm_d_lens.deploy.namespace_pool import ensure_capacity

    unbound = [target for target in targets if not (target.namespace and target.namespace.strip())]
    reserved: list[tuple[str, str]] = []
    kept: tuple[str, str] | None = None
    if unbound:
        required = _simultaneous_namespace_requirement(workflow, unbound)
        await ensure_capacity(cluster_id, required)
        reserved = await _acquire_probe_namespaces(workflow, required, cluster_id=str(cluster_id))
        kept = reserved[0]
        _assign_group_namespace(workflow, str(unbound[0].key), kept[0], kept[1])
        unbound[0].namespace = kept[0]
    probe_targets = unbound[1:]
    probe_ids = {id(target) for target in probe_targets}
    bound_targets = [target for target in targets if id(target) not in probe_ids]
    if not bound_targets and not probe_targets:
        return {}
    try:
        reports: list[dict[str, Any]] = []
        if bound_targets:
            reports.append(
                await capabilities.check_deployment_permissions(
                    capabilities.DeploymentPermissionCheckRequest(cluster_id=cluster_id, targets=bound_targets)
                )
            )
        for index, target in enumerate(probe_targets):
            probe_namespace = reserved[index % len(reserved)][0]
            probe = target.model_copy(update={"namespace": probe_namespace})
            reports.append(
                await capabilities.check_deployment_permissions(
                    capabilities.DeploymentPermissionCheckRequest(cluster_id=cluster_id, targets=[probe])
                )
            )
        report = _merge_permission_reports(reports)
        if not report.get("sufficient") or _has_stale_bootstrap_marker(report):
            raise DeploymentAdminSetupRequiredError(report)
    except BaseException:
        await _release_reserved_namespaces(str(cluster_id), reserved)
        raise
    # Reservations beyond the first group are only probes; later groups re-acquire at deploy time.
    await _release_reserved_namespaces(str(cluster_id), [item for item in reserved if item != kept])

    resolved_by_key = {
        item["key"]: item["namespace"]
        for item in (report.get("targets") or [])
        if isinstance(item, Mapping) and item.get("key") and item.get("namespace")
    }
    if not resolved_by_key and len(targets) == 1 and report.get("namespace"):
        resolved_by_key = {targets[0].key: report["namespace"]}

    for case in workflow.get("cases", []):
        if case.get("baseline_type") == "kubernetes-service" or case.get("status") == "succeeded":
            continue
        if only_pending and _ready_deployment_case(workflow["id"], case)[1] is not None:
            continue
        plan_id = case.get("prepared_plan_id")
        if plan_id and not include_prepared_plans:
            continue
        group_id = case.get("deployment_group_id") or case["id"]
        plan_key = f"{group_id}:{plan_id}" if plan_id else None
        resolved_ns = (
            resolved_by_key.get(plan_key) if plan_key and plan_key in resolved_by_key else resolved_by_key.get(group_id)
        )
        if not resolved_ns:
            continue
        explicitly_requested = group_id in validated or (plan_key is not None and plan_key in validated)
        if plan_id or explicitly_requested:
            case["target_namespace"] = resolved_ns
            if plan_id:
                capabilities.record_verified_namespace(
                    cluster_id,
                    resolved_ns,
                    owner_user_id=owner_user_id,
                    prepared_plan_id=plan_id,
                )
            elif explicitly_requested:
                capabilities.record_verified_namespace(
                    cluster_id,
                    resolved_ns,
                    owner_user_id=owner_user_id,
                    agentic_deployment_run_id=f"eval:{workflow['id']}:{case['id']}",
                )
    return resolved_by_key


async def _execute_shared_pods_baseline_case(workflow: dict, case: dict) -> None:
    """Benchmark a `kubernetes-service` baseline by reusing its sibling Guide case's already-
    ready deployment execution and hitting the Guide's registered baseline endpoint (a plain
    Kubernetes Service bypassing the routing layer) instead of provisioning a second deployment.

    This only works for Guide providers that expose `endpoint.baseline_url` on readiness
    (currently precise-prefix-cache-routing) -- reusing the same, already-warmed pods is the
    only way to match a Guide's own "vs a stock Kubernetes Service" benchmark methodology; a
    separately-deployed baseline would start from unrelated cache state and cost a second
    deployment's worth of accelerators. Never owns a deployment, so the shared cleanup guard
    (`_should_cleanup_deployment`) naturally leaves the reused deployment alone.
    """
    guide_case = next(
        (
            item
            for item in workflow["cases"]
            if item["id"] == case.get("dependent_guide_case_id") or case["id"] in (item.get("baseline_case_ids") or [])
        ),
        None,
    )
    if guide_case is None or not guide_case.get("execution_id"):
        case.update(
            status="failed",
            error="no ready Guide deployment is available to reuse for this baseline",
            finished_at=_now(),
        )
        _save(workflow)
        return
    execution = _store.get_execution(guide_case["execution_id"])
    if execution is None or execution.status != DeploymentStatus.READY or execution.endpoint is None:
        case.update(status="failed", error="the reused Guide deployment execution is not ready", finished_at=_now())
        _save(workflow)
        return
    if not execution.endpoint.baseline_url:
        case.update(
            status="failed",
            error="this Guide does not expose a kubernetes-service baseline endpoint for comparison",
            finished_at=_now(),
        )
        _save(workflow)
        return
    case.update(
        status="benchmarking",
        started_at=case.get("started_at") or _now(),
        execution_id=guide_case["execution_id"],
        namespace=execution.namespace,
        endpoint=execution.endpoint.baseline_url,
        endpoint_kind="kubernetes-service",
        error=None,
    )
    workflow["active_case_id"] = case["id"]
    _save(workflow)
    try:
        await _run_case_benchmark(workflow, case, guide_case["execution_id"], use_baseline_endpoint=True)
    finally:
        # The candidate deliberately retains ownership until this dependent baseline finishes.
        # Clean exactly once here unless the user explicitly requested preservation.
        deployment_run_id = guide_case.get("deployment_run_id")
        deployment_case_id = guide_case.get("deployment_case_id")
        if (
            not case.get("cancel_requested")
            and not guide_case.get("preserve_deployment")
            and deployment_run_id
            and deployment_case_id
        ):
            try:
                with _deployment_cleanup_guard(guide_case["execution_id"]):
                    await deployment_run_manager.worker_for_run(deployment_run_id).delete_case_execution(
                        deployment_run_id,
                        deployment_case_id,
                        remove_records_on_phase1_handoff=True,
                    )
            except DeploymentCleanupPermissionDenied as cleanup_handoff_error:
                _record_case_cleanup_handoff(workflow, guide_case, cleanup_handoff_error)
                _save(workflow)
            except Exception as cleanup_error:
                guide_case["cleanup_error"] = str(cleanup_error)
                _save(workflow)


def _evaluation_deployment_request(workflow: dict, case: dict) -> DeploymentRunCreateRequest:
    configuration = _case_configuration(workflow, case)
    runtime_binding = _runtime_binding(workflow)
    target_ns = case.get("target_namespace")
    provenance: dict[str, Any] = {
        "cluster_session_id": workflow["cluster_session_id"],
        "cluster_server_id": workflow.get("cluster_id"),
        "deployment_source": {"kind": "evaluation-cluster-source"},
        "evaluate_workflow": True,
        "evaluation_id": workflow["id"],
        "evaluation_case_id": case["id"],
        "preserve_deployment": bool(case.get("preserve_deployment")),
    }
    if (
        isinstance(target_ns, str)
        and target_ns.strip()
        and not case.get("prepared_plan_id")
        and _pool_claim_held(workflow, target_ns.strip(), case.get("namespace_claim_id"))
    ):
        provenance["target_namespace"] = target_ns.strip()
        provenance["namespace_claim_id"] = case.get("namespace_claim_id")
    return DeploymentRunCreateRequest(
        configurations=[configuration],
        runtime_binding=runtime_binding,
        prepared_plan_id=case.get("prepared_plan_id"),
        expected_plan_digest=case.get("prepared_plan_digest"),
        acknowledge_unknown=bool(workflow.get("acknowledge_unknown")),
        provenance=provenance,
    )


def _evaluation_group_id(case: Mapping[str, Any]) -> str:
    return str(case.get("deployment_group_id") or case["id"])


def _case_needs_prepared_plan(case: Mapping[str, Any]) -> bool:
    return not (
        case.get("baseline_type") == "kubernetes-service"
        or case.get("status") == "succeeded"
        or (case.get("status") == "benchmarking" and case.get("execution_id"))
    )


def _evaluation_prepared_plan_claim(plan: Any) -> tuple[str, str] | None:
    """Return the pool namespace and Lease draft id a single-case prepared plan locked."""
    payload = getattr(plan, "payload", None) or {}
    artifacts = payload.get("artifacts") or []
    run_cases = (payload.get("run") or {}).get("cases") or []
    if len(artifacts) != 1 or len(run_cases) != 1:
        return None
    namespace = (artifacts[0].get("context") or {}).get("namespace")
    create_request = run_cases[0].get("create_request") or {}
    provenance = create_request.get("provenance") or {}
    draft = provenance.get("namespace_claim_id") or create_request.get("request_id")
    if not isinstance(namespace, str) or not namespace.strip():
        return None
    if not isinstance(draft, str) or not draft.strip():
        return None
    return namespace.strip(), draft.strip()


def _evaluation_plan_deployment_request(workflow: dict, case: dict, plan: Any) -> DeploymentRunCreateRequest:
    """Rebuild the exact reviewed create request so any sibling may consume a group plan once.

    Prepared-plan consumption compares the request identity, which includes the case's
    configuration provenance. Siblings in one deployment group have different case ids,
    so the plan is consumed with the request of the case it was prepared from.
    """
    plan_cases = (plan.payload.get("run") or {}).get("cases") or []
    plan_provenance = ((plan_cases[0] or {}).get("create_request") or {}).get("provenance") or {} if plan_cases else {}
    representative_id = plan_provenance.get("evaluation_case_id")
    representative = next(
        (item for item in workflow.get("cases", []) if item.get("id") == representative_id),
        case,
    )
    request = _evaluation_deployment_request(workflow, representative)
    if plan_provenance.get("namespace_claim_id") and not request.provenance.get("namespace_claim_id"):
        request.provenance["namespace_claim_id"] = plan_provenance["namespace_claim_id"]
    return request.model_copy(
        update={
            "prepared_plan_id": plan.id,
            "expected_plan_digest": case.get("prepared_plan_digest") or plan.digest,
            "acknowledge_unknown": bool(workflow.get("acknowledge_unknown")),
        }
    )


async def _release_prepared_plan_claim(plan: Any) -> None:
    """Release an unconsumed prepared plan's locked pool namespace."""
    from llm_d_lens.deploy import namespace_pool

    claim = _evaluation_prepared_plan_claim(plan)
    if claim is None or not namespace_pool.is_pool_namespace(claim[0]):
        return
    namespace, draft = claim
    try:
        await namespace_pool.release_after_cleanup(str(plan.cluster_id), namespace, cleaned_up=True, draft_id=draft)
    except Exception:  # noqa: BLE001 - stale-plan cleanup must not block the request
        logger.warning("Could not release prepared Evaluation plan namespace %s", namespace, exc_info=True)


async def _release_unconsumed_evaluation_claims(workflow: dict, cases: list[dict] | None = None) -> None:
    """Return pool namespaces still owned by the selected queued/prepared Evaluation cases."""
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
    from llm_d_lens.deploy import namespace_pool

    cluster_id = workflow.get("cluster_id")
    if not cluster_id:
        return
    selected = list(cases) if cases is not None else list(workflow.get("cases", []))
    selected_ids = {id(case) for case in selected}
    seen: set[tuple[str, str]] = set()

    def _still_used_by_other_case(*, claim_id: Any = None, plan_id: Any = None) -> bool:
        for other in workflow.get("cases", []):
            if id(other) in selected_ids or other.get("status") in _TERMINAL_EVALUATE_STATUSES:
                continue
            if claim_id is not None and other.get("namespace_claim_id") == claim_id:
                return True
            if plan_id is not None and other.get("prepared_plan_id") == plan_id:
                return True
        return False

    async def _release(namespace: Any, draft: Any) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            return
        if not namespace_pool.is_pool_namespace(namespace) or not isinstance(draft, str) or not draft.strip():
            return
        if _still_used_by_other_case(claim_id=draft):
            return
        key = (namespace, draft)
        if key in seen:
            return
        seen.add(key)
        try:
            await namespace_pool.release_after_cleanup(str(cluster_id), namespace, cleaned_up=True, draft_id=draft)
        except Exception:  # noqa: BLE001 - cancellation/delete must still complete
            logger.warning("Could not release Evaluation namespace %s", namespace, exc_info=True)

    plan_ids = {case.get("prepared_plan_id") for case in selected if case.get("prepared_plan_id")}
    if cases is None:
        plan_ids.update(item.get("id") for item in workflow.get("prepared_plans") or [] if item.get("id"))
    dao = DeploymentPlanDao()
    for plan_id in plan_ids:
        if _still_used_by_other_case(plan_id=plan_id):
            continue
        plan = dao.get(plan_id)
        if plan is None or getattr(plan, "run_id", None) is not None:
            continue
        claim = _evaluation_prepared_plan_claim(plan)
        if claim is not None:
            await _release(*claim)
    for case in selected:
        if case.get("deployment_run_id") or case.get("prepared_plan_id"):
            continue
        await _release(case.get("target_namespace"), case.get("namespace_claim_id"))


async def _renew_prepared_plan_claim(workflow: dict, plan: Any) -> None:
    """Extend (or recover) a prepared plan's namespace claim before its long wait ends."""
    from llm_d_lens.deploy import namespace_pool

    claim = _evaluation_prepared_plan_claim(plan)
    cluster_id = workflow.get("cluster_id")
    if claim is None or not cluster_id or not namespace_pool.is_pool_namespace(claim[0]):
        return
    namespace, draft = claim
    result = await namespace_pool.renew(str(cluster_id), draft, owner_user_id=workflow.get("owner_user_id"))
    if result.get("reallocated"):
        raise namespace_pool.NamespacePoolError(
            f"The prepared deployment namespace {namespace} was lost; prepare and review the deployment again."
        )


async def _ensure_case_namespace_claim(workflow: dict, case: dict, *, cluster_id: str) -> None:
    """Renew the next group's held claim, or acquire one when the group deploys."""
    from llm_d_lens.deploy import namespace_pool

    namespace = case.get("target_namespace")
    claim = case.get("namespace_claim_id")
    if (
        isinstance(namespace, str)
        and namespace.strip()
        and isinstance(claim, str)
        and claim.strip()
        and namespace_pool.is_pool_namespace(namespace)
    ):
        try:
            result = await namespace_pool.renew(str(cluster_id), claim, owner_user_id=workflow.get("owner_user_id"))
        except namespace_pool.NamespacePoolError:
            logger.warning("Evaluation namespace claim %s is no longer held; acquiring another", namespace)
            case.pop("target_namespace", None)
            case.pop("namespace_claim_id", None)
        except Exception:  # noqa: BLE001 - a transient read failure must not discard a live claim
            logger.warning("Could not renew Evaluation namespace claim %s; using the cached claim", namespace)
            return
        else:
            if result.get("reallocated"):
                case["target_namespace"] = result.get("namespace")
                workflow.setdefault("namespace_claim_ids", {})[_evaluation_group_id(case)] = claim
            return
    entry = await namespace_pool.acquire(str(cluster_id), owner_user_id=workflow.get("owner_user_id"))
    draft = str(entry.holder_draft_id or "")
    case["target_namespace"] = entry.namespace
    case["namespace_claim_id"] = draft
    workflow.setdefault("namespace_claim_ids", {})[_evaluation_group_id(case)] = draft


async def _check_evaluation_case_permission(
    workflow: dict,
    case: dict,
    *,
    cluster_id: str,
    namespace: str,
    binding_id: str | None = None,
) -> None:
    """Run the shared deployment permission check for the namespace a group is about to use."""
    targets = _deployment_group_permission_targets(
        {**workflow, "cases": [case]},
        requested_namespaces={_evaluation_group_id(case): namespace},
        include_prepared_plans=bool(case.get("prepared_plan_id")),
    )
    report = await capabilities.check_deployment_permissions(
        capabilities.DeploymentPermissionCheckRequest(cluster_id=cluster_id, targets=targets)
    )
    if not report.get("sufficient") or _has_stale_bootstrap_marker(report):
        raise DeploymentAdminSetupRequiredError(report)
    if binding_id:
        capabilities.record_verified_namespace(
            cluster_id,
            namespace,
            owner_user_id=workflow.get("owner_user_id"),
            agentic_deployment_run_id=binding_id,
        )


def _simultaneous_namespace_requirement(workflow: dict, unbound_targets: list[Any]) -> int:
    """Namespaces the workflow can need at the same time, accounting for preserved deployments."""
    groups = [str(target.key) for target in unbound_targets]
    if not groups:
        return 0
    preserved = {
        group
        for group in groups
        if any(
            _evaluation_group_id(case) == group and case.get("preserve_deployment")
            for case in workflow.get("cases", [])
        )
    }
    if len(preserved) == len(groups):
        return len(groups)
    return len(preserved) + 1


def _assign_group_namespace(workflow: dict, group_id: str, namespace: str, draft: str) -> None:
    workflow.setdefault("namespace_claim_ids", {})[group_id] = draft
    for case in workflow.get("cases", []):
        if case.get("prepared_plan_id") or _evaluation_group_id(case) != group_id:
            continue
        case["target_namespace"] = namespace
        case["namespace_claim_id"] = draft


async def _acquire_probe_namespaces(workflow: dict, count: int, *, cluster_id: str) -> list[tuple[str, str]]:
    """Lock only the simultaneous namespaces needed to validate preflight before queueing."""
    from llm_d_lens.deploy import namespace_pool

    acquired: list[tuple[str, str]] = []
    try:
        for _ in range(count):
            entry = await namespace_pool.acquire(str(cluster_id), owner_user_id=workflow.get("owner_user_id"))
            acquired.append((entry.namespace, str(entry.holder_draft_id or "")))
    except BaseException:
        await _release_reserved_namespaces(cluster_id, acquired)
        raise
    return acquired


async def _release_reserved_namespaces(cluster_id: str, reserved: list[tuple[str, str]]) -> None:
    from llm_d_lens.deploy import namespace_pool

    for namespace, draft in reserved:
        try:
            await namespace_pool.release_after_cleanup(str(cluster_id), namespace, cleaned_up=True, draft_id=draft)
        except Exception:  # noqa: BLE001 - preflight rollback must not mask the real error
            logger.warning("Could not release preflight namespace %s", namespace, exc_info=True)


def _dedupe_report_items(items: list[Any]) -> list[Any]:
    seen: set[str] = set()
    unique: list[Any] = []
    for item in items:
        key = json.dumps(item, sort_keys=True, default=str) if not isinstance(item, str) else item
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _merge_permission_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-namespace probes into one 403 handoff payload."""
    if len(reports) == 1:
        return reports[0]
    targets = [item for report in reports for item in (report.get("targets") or ()) if isinstance(item, Mapping)]
    sufficient = all(bool(report.get("sufficient")) for report in reports)
    warnings = _dedupe_report_items(
        [warning for report in reports for warning in (report.get("warnings") or ()) if isinstance(warning, str)]
    )
    first = reports[0] if reports else {}
    return {
        "status": "sufficient" if sufficient else "admin_required",
        "sufficient": sufficient,
        "canCreateNamespaces": any(bool(report.get("canCreateNamespaces")) for report in reports),
        "clusterId": first.get("clusterId"),
        "namespace": (targets[0].get("namespace") if targets else first.get("namespace")),
        "namespaces": list(dict.fromkeys(str(item["namespace"]) for item in targets if item.get("namespace"))),
        "identity": first.get("identity"),
        "adminOperations": _dedupe_report_items(
            [item for report in reports for item in (report.get("adminOperations") or ())]
        ),
        "userOperations": _dedupe_report_items(
            [item for report in reports for item in (report.get("userOperations") or ())]
        ),
        "missing": _dedupe_report_items([item for report in reports for item in (report.get("missing") or ())]),
        "warnings": warnings,
        "targets": targets,
    }


def _prepared_plan_reusable(workflow: dict, case: dict, plan: Any) -> bool:
    """Reuse only a plan whose reviewed request still matches and whose pool claim is still held."""
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy.prepared_plans import request_identity

    if getattr(plan, "run_id", None) is not None:
        return False
    payload = getattr(plan, "payload", None) or {}
    if not payload.get("requestIdentity"):
        return False
    plan_cases = (payload.get("run") or {}).get("cases") or []
    plan_provenance = (plan_cases[0].get("create_request") or {}).get("provenance") or {} if plan_cases else {}
    plan_case_id = plan_provenance.get("evaluation_case_id")
    representative = next((item for item in workflow.get("cases", []) if item.get("id") == plan_case_id), case)
    probe = dict(representative)
    probe["prepared_plan_id"] = None
    request = _evaluation_deployment_request(workflow, probe)
    if plan_provenance.get("namespace_claim_id") and not request.provenance.get("namespace_claim_id"):
        request.provenance["namespace_claim_id"] = plan_provenance["namespace_claim_id"]
    try:
        identity = request_identity(request)
    except Exception:  # noqa: BLE001 - an unreproducible request must be prepared again
        return False
    if identity != payload.get("requestIdentity"):
        return False
    claim = _evaluation_prepared_plan_claim(plan)
    if claim is not None:
        try:
            namespace_pool.validate_claim(
                str(plan.cluster_id),
                claim[0],
                owner_user_id=workflow.get("owner_user_id"),
                claim_id=claim[1],
            )
        except namespace_pool.NamespacePoolError:
            return False
    return True


async def _prepare_evaluation_plans(workflow: dict) -> None:
    """Prepare one immutable plan per deployment group and reuse it across its scenarios."""
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
    from llm_d_lens.deploy.prepared_plans import prepare, public_plan, requires_prepared_plan

    groups: dict[str, list[dict]] = {}
    for case in workflow["cases"]:
        if not _case_needs_prepared_plan(case):
            continue
        groups.setdefault(_evaluation_group_id(case), []).append(case)

    dao = DeploymentPlanDao()
    reviewed: list[dict] = []
    reviewed_ids: set[str] = set()
    created_plans: list[Any] = []
    try:
        for group_id, cases in groups.items():
            configuration = _case_configuration(workflow, cases[0])
            group_plan_ids = {
                case.get("prepared_plan_id")
                for case in workflow["cases"]
                if _evaluation_group_id(case) == group_id and case.get("prepared_plan_id")
            }
            if not requires_prepared_plan([configuration]):
                for case in cases:
                    case.pop("prepared_plan_id", None)
                    case.pop("prepared_plan_digest", None)
                for plan_id in group_plan_ids:
                    stale = dao.get(plan_id)
                    if stale is not None and getattr(stale, "run_id", None) is None:
                        await _release_prepared_plan_claim(stale)
                continue
            for case in cases:
                case["deployment_configuration"] = configuration.model_dump(mode="json")
            plan = None
            for case in cases:
                plan_id = case.get("prepared_plan_id")
                if not plan_id:
                    continue
                candidate = dao.get(plan_id)
                if (
                    candidate is not None
                    and getattr(candidate, "cluster_id", None) == workflow.get("cluster_id")
                    and getattr(candidate, "owner_user_id", None) == workflow.get("owner_user_id")
                    and _prepared_plan_reusable(workflow, case, candidate)
                ):
                    plan = candidate
                    break
            if plan is None:
                # Release replaced plans first so their namespaces can satisfy this prepare.
                for plan_id in group_plan_ids:
                    stale = dao.get(plan_id)
                    if stale is not None and getattr(stale, "run_id", None) is None:
                        await _release_prepared_plan_claim(stale)
                plan = await prepare(
                    deployment_run_manager,
                    _evaluation_deployment_request(workflow, cases[0]),
                    owner_user_id=workflow.get("owner_user_id"),
                )
                created_plans.append(plan)
            else:
                for plan_id in group_plan_ids - {plan.id}:
                    stale = dao.get(plan_id)
                    if stale is not None and getattr(stale, "run_id", None) is None:
                        await _release_prepared_plan_claim(stale)
            for case in cases:
                case.update(prepared_plan_id=plan.id, prepared_plan_digest=plan.digest)
            if plan.id not in reviewed_ids:
                reviewed_ids.add(plan.id)
                reviewed.append({"case_id": cases[0]["id"], **public_plan(plan)})
        if reviewed:
            workflow.update(status="awaiting_review", prepared_plans=reviewed, acknowledge_unknown=False)
        else:
            workflow.pop("prepared_plans", None)
    except BaseException:
        # Plans created before a later group failed are abandoned; release every claim they hold.
        for plan in created_plans:
            await _release_prepared_plan_claim(plan)
        raise


@owned_execution("workflow")
async def _execute_evaluation(workflow_id: str) -> None:
    workflow = _get("workflow", workflow_id)
    if workflow is None or workflow.get("status") in {*_TERMINAL_EVALUATE_STATUSES, "awaiting_review"}:
        return
    current_task = asyncio.current_task()
    registered_task = _workflow_tasks.get(workflow_id)
    if registered_task is not None and registered_task is not current_task and not registered_task.done():
        return
    _active_workflows[workflow_id] = workflow
    workflow["status"] = "running"
    workflow.pop("failed_stage", None)
    workflow.pop("pool_exhausted", None)
    workflow.pop("admin_handoff", None)
    for item in workflow["cases"]:
        if item["status"] != "succeeded":
            item.pop("failed_stage", None)
            item.pop("pool_exhausted", None)
            item.pop("admin_handoff", None)
    workflow["started_at"] = workflow.get("started_at") or _now()
    _save(workflow)
    try:
        for case in _ordered_evaluation_cases(workflow["cases"]):
            if case["status"] in {"succeeded", "cancelled"} or case.get("cancel_requested"):
                continue
            workflow["active_case_id"] = case["id"]
            _save(workflow)
            if case["kind"] == "baseline" and case.get("baseline_type") == "kubernetes-service":
                await _execute_shared_pods_baseline_case(workflow, case)
                continue
            deployment = None
            ready_case = None
            owns_deployment = False
            benchmark_succeeded = False
            if case.get("deployment_run_id") and case.get("cleanup_status") != "pending_admin_cleanup":
                deployment = _store.get_run(case["deployment_run_id"])
                if deployment is not None:
                    ready_cases = [
                        item
                        for item in deployment.cases
                        if item.status.value == "ready"
                        and item.execution_id
                        and (execution := _store.get_execution(item.execution_id)) is not None
                        and execution.status == DeploymentStatus.READY
                        and not _has_phase1_cleanup(execution)
                    ]
                    ready_case = max(ready_cases, key=lambda item: item.attempt, default=None)
                    if ready_case is not None:
                        owns_deployment = True
                        execution = _store.get_execution(ready_case.execution_id)
                        case.update(
                            status="benchmarking",
                            deployment_case_id=ready_case.id,
                            execution_id=ready_case.execution_id,
                            namespace=execution.namespace if execution else None,
                            endpoint=execution.endpoint.url if execution and execution.endpoint else None,
                            endpoint_kind="direct" if ready_case.provider_ref == "baseline-vllm" else "routed",
                            error=None,
                        )
                    elif deployment.status.value not in {"failed", "cancelled", "cleaned"}:
                        owns_deployment = True
                        deployment_run_manager.resume_run(deployment.id)
                        case.update(status="deploying", error=None)
                        _save(workflow)
                        _deployment, ready_case = await _wait_for_deployment(deployment.id)
                        execution = _store.get_execution(ready_case.execution_id)
                        case.update(
                            status="benchmarking",
                            deployment_case_id=ready_case.id,
                            execution_id=ready_case.execution_id,
                            namespace=execution.namespace if execution else None,
                            endpoint=execution.endpoint.url if execution and execution.endpoint else None,
                            endpoint_kind="direct" if ready_case.provider_ref == "baseline-vllm" else "routed",
                        )
            if ready_case is None:
                case.update(status="deploying", started_at=_now(), error=None)
            workflow["active_case_id"] = case["id"]
            _save(workflow)
            try:
                if ready_case is None:
                    cluster_id = workflow.get("cluster_id")
                    cluster_ready = bool(cluster_id and cluster_registry.get_cluster(cluster_id) is not None)
                    binding_id: str | None = None
                    target_ns: str | None = None
                    if case.get("prepared_plan_id"):
                        from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao

                        prepared_plan = DeploymentPlanDao().get(case["prepared_plan_id"])
                        if prepared_plan is not None and getattr(prepared_plan, "run_id", None) is None:
                            # Confirm can precede a long queue; extend the frozen plan's claim and
                            # consume it with the exact request it was prepared from.
                            await _renew_prepared_plan_claim(workflow, prepared_plan)
                            deploy_req = _evaluation_plan_deployment_request(workflow, case, prepared_plan)
                            claim = _evaluation_prepared_plan_claim(prepared_plan)
                            target_ns = claim[0] if claim is not None else case.get("target_namespace")
                        else:
                            deploy_req = _evaluation_deployment_request(workflow, case)
                            target_ns = case.get("target_namespace")
                    else:
                        if cluster_ready:
                            # Sequential groups normally hold no Lease between deployments.
                            await _ensure_case_namespace_claim(workflow, case, cluster_id=str(cluster_id))
                        deploy_req = _evaluation_deployment_request(workflow, case)
                        target_ns = case.get("target_namespace")
                        if (
                            isinstance(target_ns, str)
                            and target_ns.strip()
                            and cluster_ready
                            and _pool_claim_held(workflow, target_ns.strip(), case.get("namespace_claim_id"))
                        ):
                            target_ns = target_ns.strip()
                            binding_id = f"eval:{workflow['id']}:{case['id']}"
                            deploy_req.provenance["agentic_deployment_run_id"] = binding_id
                            deploy_req.provenance["target_namespace"] = target_ns
                    if isinstance(target_ns, str) and target_ns.strip() and cluster_ready:
                        await _check_evaluation_case_permission(
                            workflow,
                            case,
                            cluster_id=str(cluster_id),
                            namespace=target_ns.strip(),
                            binding_id=binding_id,
                        )
                    deployment = await deployment_run_manager.start_run(
                        deploy_req,
                        owner_user_id=workflow.get("owner_user_id"),
                    )
                    owns_deployment = True
                    case["deployment_run_id"] = deployment.id
                    _share_suite_deployment(workflow, case, deployment.id)
                    _save(workflow)
                    _deployment, ready_case = await _wait_for_deployment(deployment.id)
                    execution = _store.get_execution(ready_case.execution_id)
                    case.update(
                        status="benchmarking",
                        deployment_case_id=ready_case.id,
                        execution_id=ready_case.execution_id,
                        namespace=execution.namespace if execution else None,
                        endpoint=execution.endpoint.url if execution and execution.endpoint else None,
                        endpoint_kind="direct" if ready_case.provider_ref == "baseline-vllm" else "routed",
                    )
                _save(workflow)
                if case.get("prepared_plan_id"):
                    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao
                    from llm_d_lens.deploy.executions import find_execution_context
                    from llm_d_lens.deploy.prepared_plans import plan_documents
                    from llm_d_lens.deploy.runtime_verification import verify_execution

                    prepared = DeploymentPlanDao().get(case["prepared_plan_id"])
                    evidence = await verify_execution(
                        find_execution_context(ready_case.execution_id), plan_documents(prepared), smoke=True
                    )
                    case["runtime_verification"] = evidence
                    _save(workflow)
                    if any(evidence[dimension]["status"] == "fail" for dimension in ("kubernetes", "placement")):
                        raise ValueError("Actual deployment readiness or Slice placement failed verification")
                await _run_case_benchmark(workflow, case, ready_case.execution_id)
                benchmark_succeeded = True
            finally:
                has_same_pod_baseline = case["kind"] == "guide" and any(
                    item.get("baseline_type") == "kubernetes-service"
                    and item.get("dependent_guide_case_id") == case["id"]
                    and item.get("status") != "succeeded"
                    for item in workflow["cases"]
                )
                if (
                    not case.get("cancel_requested")
                    and _should_cleanup_deployment(
                        owns_deployment=owns_deployment,
                        benchmark_succeeded=benchmark_succeeded,
                        case=case,
                    )
                    and not (benchmark_succeeded and has_same_pod_baseline)
                    and not (benchmark_succeeded and _has_pending_suite_scenario(workflow, case))
                    and deployment is not None
                ):
                    try:
                        if ready_case is not None:
                            with _deployment_cleanup_guard(ready_case.execution_id):
                                await deployment_run_manager.worker_for_run(deployment.id).delete_case_execution(
                                    deployment.id,
                                    ready_case.id,
                                    remove_records_on_phase1_handoff=True,
                                )
                        else:
                            # The deployment failed before a ready case existed. Clean the failed
                            # run now so its namespace claim and any partial resources are released.
                            await deployment_run_manager.worker_for_run(deployment.id).cancel_evaluation_deployment(
                                deployment.id
                            )
                    except DeploymentCleanupPermissionDenied as cleanup_handoff_error:
                        _record_case_cleanup_handoff(workflow, case, cleanup_handoff_error)
                        _save(workflow)
                    except Exception as cleanup_error:
                        case["cleanup_error"] = str(cleanup_error)
                        _save(workflow)
        if workflow.get("status") != "succeeded":
            workflow.update(
                status="cancelled" if any(case.get("cancel_requested") for case in workflow["cases"]) else "succeeded",
                report=_comparison_report(workflow),
                active_case_id=None,
                finished_at=_now(),
            )
    except asyncio.CancelledError:
        if workflow.get("status") != "succeeded":
            workflow.update(
                status="cancelling" if workflow.get("status") == "cancelling" else "cancelled",
                active_case_id=None,
                finished_at=_now(),
            )
        await _release_unconsumed_evaluation_claims(workflow)
        raise
    except DeploymentAdminSetupRequiredError as error:
        active = next((case for case in workflow["cases"] if case["id"] == workflow.get("active_case_id")), None)
        handoff = {"code": error.code, **error.to_response_payload()}
        if active and active["status"] not in {"failed", "cancelled"}:
            active.update(
                failed_stage=active["status"],
                status="failed",
                error=str(error),
                admin_handoff=handoff,
                finished_at=_now(),
            )
        workflow.update(
            status="failed",
            failed_stage=(active.get("failed_stage") if active else None),
            error=str(error),
            admin_handoff=handoff,
            active_case_id=None,
            finished_at=_now(),
        )
        await _release_unconsumed_evaluation_claims(workflow)
    except Exception as error:
        from llm_d_lens.deploy.namespace_pool import NamespacePoolExhaustedError

        active = next((case for case in workflow["cases"] if case["id"] == workflow.get("active_case_id")), None)
        if active and active["status"] not in {"failed", "cancelled"}:
            active.update(failed_stage=active["status"], status="failed", error=str(error), finished_at=_now())
        if isinstance(error, NamespacePoolExhaustedError):
            # Keep the administrator expansion payload instead of only str(error) so the
            # details page can open the existing NamespacePoolHandoff.
            pool_exhausted = {"code": error.code, **dict(error.payload)}
            if active is not None:
                active["pool_exhausted"] = pool_exhausted
            workflow["pool_exhausted"] = pool_exhausted
        workflow.update(
            status="failed",
            failed_stage=(active.get("failed_stage") or ("benchmarking" if active.get("evaluation_run_id") else None))
            if active
            else None,
            error=str(error),
            active_case_id=None,
            finished_at=_now(),
        )
        await _release_unconsumed_evaluation_claims(workflow)
    finally:
        _save(workflow)
        _workflow_tasks.pop(workflow_id, None)
        _active_workflows.pop(workflow_id, None)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _run_is_collecting(run: Mapping[str, Any] | None) -> bool:
    return bool(run) and (bool(run.get("computing")) or run.get("phase") == "collecting")


def _identifier(value: str) -> str:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise ValueError("evaluate run id is invalid") from error
    if str(parsed) != value:
        raise ValueError("evaluate run id is invalid")
    return value


def _directory(kind: str) -> Path:
    if kind == "benchmark":
        return _benchmark_directory
    if kind == "workflow":
        return _workflow_directory
    raise ValueError("evaluate record kind is invalid")


def _path(kind: str, run_id: str) -> Path:
    path = (_directory(kind) / f"{_identifier(run_id)}.json").resolve()
    if path.parent != _directory(kind):
        raise ValueError("evaluate run path is invalid")
    return path


def _save(record: dict) -> None:
    kind = record["kind"]
    record_id = _identifier(record["id"])
    if kind == "benchmark" and record.get("status") in _TERMINAL_EVALUATE_STATUSES:
        _register_evaluation_artifacts(record)
    payload = dict(record, id=record_id)
    if kind == "benchmark":
        _benchmark_records.save(EvaluateRunRecord.model_validate(payload))
        if record.get("status") in _TERMINAL_EVALUATE_STATUSES:
            report = ingest_evaluate_run(payload)
            record["benchmark_evidence"] = report
            _benchmark_records.save(EvaluateRunRecord.model_validate(dict(record, id=record_id)))
        return
    if kind == "workflow":
        _workflow_records.save(EvaluateWorkflowRecord.model_validate(payload))
        return
    raise ValueError("evaluate record kind is invalid")


def _evaluation_output(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("evaluation artifact id is invalid")
    output = _results_root / run_id
    if output.is_symlink() or not output.resolve().is_relative_to(_results_root.resolve()):
        raise ValueError("evaluation artifact directory is outside its root or a symlink")
    return output


def _register_evaluation_artifacts(record: dict) -> None:
    """Publish native reports and a result snapshot before the metadata reference."""
    output = _evaluation_output(record["id"])
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {key: value for key, value in record.items() if key not in {"artifact_manifest", "artifact_ref"}}
    temporary = output / f".evaluation-record.{uuid4()}.tmp"
    temporary.write_text(json.dumps(snapshot, ensure_ascii=True, indent=2), encoding="utf-8")
    os.replace(temporary, output / "evaluation-record.json")
    runtime = record.get("benchmark_runtime") or {}
    source = {
        "benchmark": {
            "ref": runtime.get("ref") or "unknown",
            "commit": runtime.get("commit") or "unknown",
            "resolved_from": runtime.get("resolved_from") or "unknown",
        },
        "lens": os.environ.get("LENS_SOURCE_VERSION") or "unknown",
    }
    configuration = record.get("configuration") or {}
    provenance = (record.get("deployment_configuration") or {}).get("provenance") or {}
    configuration_ids = sorted(
        {
            value
            for value in (
                record.get("configuration_artifact_id"),
                configuration.get("configuration_artifact_id"),
                provenance.get("configuration_artifact_id"),
                provenance.get("derived_from_configuration_artifact_id"),
                *(record.get("configuration_artifact_ids") or []),
            )
            if isinstance(value, str) and value
        }
    )
    # Older saved tails have unknown completeness; conservatively label them.
    truncated = any(record.get(f"{stream}_truncated", bool(record.get(stream))) for stream in ("stdout", "stderr"))
    files = {
        path.relative_to(output).as_posix(): {"truncated": False}
        for path in output.rglob("*")
        if path.is_file()
        and path.name != "manifest.json"
        and not any(part.startswith(".") for part in path.relative_to(output).parts)
        and not path.name.endswith((".tmp", ".lock"))
    }
    files["evaluation-record.json"] = {"truncated": truncated, "kind": "result-snapshot"}
    for name in ("stdout", "stderr"):
        log = f"process.{name}.log"
        if log in files:
            files[log] = {"truncated": bool(record.get("process_logs_incomplete")), "kind": "process-log"}
    manifest = register_artifacts(
        output,
        owner_type="evaluation",
        owner_id=record["id"],
        source_version=source,
        configuration_ids=configuration_ids,
        retention_class="evidence",
        status=record["status"],
        truncated=truncated,
        files=files,
    )
    record["artifact_manifest"] = manifest
    record["artifact_ref"] = manifest["uri"]


def _get(kind: str, run_id: str) -> dict | None:
    record_id = _identifier(run_id)
    if kind == "benchmark":
        record = _benchmark_records.get(record_id)
        return record.to_record_dict() if record else None
    if kind == "workflow":
        record = _workflow_records.get(record_id)
        return record.to_record_dict() if record else None
    raise ValueError("evaluate record kind is invalid")


def _records(kind: str) -> list[dict]:
    if kind == "benchmark":
        return [record.to_record_dict() for record in _benchmark_records.list()]
    if kind == "workflow":
        return [record.to_record_dict() for record in _workflow_records.list()]
    raise ValueError("evaluate record kind is invalid")


def _evaluate_record_readable(principal, record: dict, *, permission: str, resource_type: str) -> bool:
    """Owner/cluster/share-aware visibility for evaluate's persisted records.

    End-user reads are self-scoped, so the creator's own records must stay
    visible even though they hold only a cluster binding; maintainers/admins
    keep cluster-wide visibility.
    """
    if principal is None:
        return True
    return resource_readable(
        principal,
        permission=permission,
        resource_type=resource_type,
        resource_id=str(record.get("id")),
        cluster_id=record.get("cluster_id"),
        owner_user_id=record.get("owner_user_id"),
    )


def _require_evaluate_record(principal, record: dict, *, permission: str, resource_type: str, detail: str) -> None:
    if not _evaluate_record_readable(principal, record, permission=permission, resource_type=resource_type):
        raise HTTPException(status_code=403, detail=detail)


def _require_workflow_action_access(
    principal,
    workflow: dict,
    *,
    permission: str,
    detail: str,
) -> None:
    cluster_id = workflow.get("cluster_id")
    require_cluster_access(principal, cluster_id)
    if principal is None or not principal.role_permissions:
        return
    if cluster_id and not authorize(principal, permission, target_cluster_id=cluster_id).allowed:
        raise ForbiddenError("cluster is not accessible")
    _require_evaluate_record(
        principal,
        workflow,
        permission=permission,
        resource_type="evaluate_workflow",
        detail=detail,
    )


# Legacy records are migrated only by the explicit storage migration command.
def _delete(kind: str, run_id: str) -> None:
    record_id = _identifier(run_id)
    if kind == "benchmark":
        _benchmark_records.delete(record_id)
        return
    if kind == "workflow":
        _workflow_records.delete(record_id)
        return
    raise ValueError("evaluate record kind is invalid")


@contextlib.contextmanager
def _deployment_cleanup_guard(execution_id: str):
    with evaluation_lock("deployment", execution_id) as acquired:
        if not acquired:
            raise ValueError("Deployment still has an active benchmark; cleanup deferred")
        _ensure_benchmark_consumers_finished(execution_id)
        # The case that is being cleaned up is still unfinished here when it failed by exception, so
        # the evaluate usage probe would block its own cleanup. Other consumers still apply.
        with exempt_usage("evaluate"):
            yield


def _ensure_benchmark_consumers_finished(execution_id: str) -> None:
    for record in _records("benchmark"):
        if record.get("deployment_execution_id") != execution_id:
            continue
        with evaluation_lock("benchmark", record["id"]) as idle:
            current = _get("benchmark", record["id"])
            if not idle or (current and current.get("status") not in _TERMINAL_EVALUATE_STATUSES):
                raise ValueError(f"Deployment is still used by benchmark {record['id']}; cleanup deferred")


def _deployment_usage_reason(execution_id: str) -> str | None:
    """Report why a deployment must not be deleted yet, if anything still uses it.

    Only unfinished work blocks deletion. Finished benchmarks keep their
    ``deployment_execution_id`` purely as a historical reference and stay
    readable after the deployment record is gone.
    """
    for record in _records("benchmark"):
        if (
            record.get("deployment_execution_id") == execution_id
            and record.get("status") not in _TERMINAL_EVALUATE_STATUSES
        ):
            return f"benchmark run {record['id']} is {record.get('status')} against this deployment"
    for workflow in _records("workflow"):
        if workflow.get("status") in _TERMINAL_EVALUATE_STATUSES:
            continue
        for case in workflow.get("cases", []):
            if case.get("execution_id") == execution_id and case.get("status") not in _TERMINAL_EVALUATE_STATUSES:
                return f"evaluation {workflow['id']} is {workflow.get('status')} against this deployment"
    return None


register_usage_probe("evaluate", _deployment_usage_reason)


def _standardized_lifecycle_payload(report: dict) -> dict:
    """Adapt collected benchmark-report YAML to the inference-perf lifecycle schema.

    v0.1 retains the client measurement duration. v0.2+ run.time includes
    harness setup, so it must not be substituted for that duration.
    """
    version = str(report.get("version", ""))
    if version == "0.1":
        metrics = report.get("metrics") or {}
        throughput = metrics.get("throughput") or {}
    elif version in {"0.2", "0.2.1"}:
        metrics = ((report.get("results") or {}).get("request_performance") or {}).get("aggregate") or {}
        rates = metrics.get("throughput") or {}
        throughput = {
            target: (rates.get(source) or {}).get("mean")
            for target, source in {
                "output_tokens_per_sec": "output_token_rate",
                "input_tokens_per_sec": "input_token_rate",
                "total_tokens_per_sec": "total_token_rate",
                "requests_per_sec": "request_rate",
            }.items()
        }
    else:
        return {}
    if not metrics:
        return {}
    requests = metrics.get("requests") or {}
    total, failures = requests.get("total"), requests.get("failures")
    if not isinstance(total, int) or not isinstance(failures, int) or not 0 <= failures <= total:
        return {}
    latency = {}
    for name, values in (metrics.get("latency") or {}).items():
        unit = values.get("units", "s")
        if unit not in {"s", "s/token", "ms", "ms/token"}:
            continue
        scale = 0.001 if unit.startswith("ms") else 1
        latency[name] = {
            ("median" if key == "p50" else key): value * scale
            for key, value in values.items()
            if isinstance(value, (int, float))
        }

    def lengths(name):
        return {
            ("median" if key == "p50" else key): value
            for key, value in (requests.get(name) or {}).items()
            if isinstance(value, (int, float))
        }

    return {
        "successes": {
            "count": total - failures,
            "throughput": throughput,
            "latency": latency,
            "prompt_len": lengths("input_length"),
            "output_len": lengths("output_length"),
        },
        "failures": {"count": failures},
        "benchmark_time_seconds": (metrics.get("time") or {}).get("duration"),
    }


def _metric_summary(result_root: Path, pattern: str = "summary_lifecycle_metrics.json") -> dict:
    """Read one native loose/archived lifecycle report before falling back to standardized YAML."""
    summaries = list(result_root.rglob(pattern))
    if summaries:
        summary_file = max(summaries, key=lambda item: item.stat().st_mtime)
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
    else:
        # The collector may retain standardized YAML reports instead of raw JSON.
        # Match the exact lifecycle suffix so stages and summary never mix.
        reports = list(result_root.rglob(f"benchmark_report*,_{pattern}.yaml"))
        reports.sort(
            key=lambda item: (
                item.name.startswith("benchmark_report,_") or item.name.startswith("benchmark_report_v0.1,_"),
                item.stat().st_mtime,
                item.name,
            ),
            reverse=True,
        )
        payload = {}
        for summary_file in reports:
            native = read_lifecycle_artifact(summary_file, pattern)
            payload = (
                json.loads(native)
                if native is not None
                else _standardized_lifecycle_payload(yaml.safe_load(summary_file.read_text(encoding="utf-8")) or {})
            )
            if payload:
                break
        if not payload:
            if pattern == "summary_lifecycle_metrics.json":
                from llm_d_lens.simulation.backends.aiperf import summarize_aiperf_evaluation_dir

                return summarize_aiperf_evaluation_dir(result_root)
            return {}
    return summarize_lifecycle(payload, summary_file)


def _backfill_metric_summary(record: dict) -> bool:
    """Fill missing client metrics from persisted reports, preserving stage scope."""
    changed = False

    def fill(target: dict, expanded: dict) -> None:
        nonlocal changed
        for key, value in expanded.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                fill(target[key], value)
            elif target.get(key) in (None, {}, []) and value not in (None, {}, []):
                target[key] = value
                changed = True

    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return False
    summary_path = metrics.get("summary_path")
    if isinstance(summary_path, str) and Path(summary_path).is_file():
        fill(metrics, _metric_summary(Path(summary_path).parent))
    output = record.get("result_output") or record.get("output")
    if not isinstance(output, str) or not Path(output).is_dir():
        return changed
    root = Path(output)
    matrix = record.get("matrix_results") or []
    if matrix:
        for index, point in enumerate(matrix):
            point_root = root / f"matrix-{index}"
            fill(point.setdefault("metrics", {}), _metric_summary(point_root))
            for stage_index, stage in enumerate(point.get("stage_metrics") or []):
                fill(stage.setdefault("metrics", {}), _stage_metric_summary(point_root, stage_index))
    else:
        fill(metrics, _metric_summary(root))
        for index, stage in enumerate(record.get("rate_stage_results") or []):
            fill(stage.setdefault("metrics", {}), _stage_metric_summary(root, index))
    return changed


def _stage_metric_summary(result_root: Path, stage_index: int) -> dict:
    """Read one closed-loop concurrency stage's results out of a matrix-point run directory."""
    return _metric_summary(result_root, pattern=f"stage_{stage_index}_lifecycle_metrics.json")


def _with_local_storage(workload: dict) -> dict:
    """Ensure the profile has the storage block llm-d-benchmark's wrapper rewrites.

    The harness sets ``storage.local_storage.path`` to its results directory
    before starting inference-perf, so the value here is only a placeholder.
    """
    storage = workload.setdefault("storage", {})
    if isinstance(storage, dict):
        local = storage.setdefault("local_storage", {})
        if isinstance(local, dict):
            local.setdefault("path", "/workspace")
    return workload


def _inference_server_config(model: str, endpoint_url: str, api_key: str | None, *, ignore_eos: bool = True) -> dict:
    """inference-perf ``server`` block; carries ``api_key`` when routed by a Gateway."""
    server = {"type": "vllm", "model_name": model, "base_url": endpoint_url, "ignore_eos": bool(ignore_eos)}
    if api_key:
        server["api_key"] = api_key
    return server


def _token_distribution_config(
    mean_tokens: int,
    stdev: int | None = None,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, int]:
    spread = int(stdev or 0)
    if spread == 0 and min_tokens is None and max_tokens is None:
        return {"min": mean_tokens, "max": mean_tokens, "mean": mean_tokens, "std_dev": 0}
    lo = int(min_tokens) if min_tokens is not None else max(1, mean_tokens - 2 * spread)
    hi = int(max_tokens) if max_tokens is not None else max(mean_tokens, mean_tokens + 2 * spread)
    return {"min": lo, "max": hi, "mean": mean_tokens, "std_dev": spread}


def _streaming_api_config(api_type: str, headers: dict[str, str] | None) -> dict[str, Any]:
    config = {"type": "chat" if api_type == "chat" else "completion", "streaming": True}
    if headers:
        config.update(
            headers=dict(headers),
            slo_unit="ms",
            slo_ttft_header="x-llm-d-slo-ttft-ms",
            slo_tpot_header="x-llm-d-slo-tpot-ms",
        )
    return config


def _matrix_workload_yaml(
    point: WorkloadMatrixPoint,
    stages: list[ConcurrencyStage],
    model: str,
    endpoint_url: str,
    targets: dict | None = None,
    api_key: str | None = None,
    tokenizer_model: str | None = None,
    *,
    api_type: str = "completion",
    ignore_eos: bool = True,
    dataset_seed: int | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Build a closed-loop inference-perf workload for one ISL/OSL matrix point."""
    data_block: dict[str, Any] = {
        "type": "random",
        "input_distribution": _token_distribution_config(point.isl, point.isl_stdev, point.isl_min, point.isl_max),
        "output_distribution": _token_distribution_config(point.osl, point.osl_stdev, point.osl_min, point.osl_max),
    }
    if dataset_seed is not None:
        data_block["seed"] = int(dataset_seed)
    api_block = _streaming_api_config(api_type, headers)
    workload = {
        "load": {
            "type": "concurrent",
            "stages": [
                {"concurrency_level": stage.concurrency, "num_requests": stage.num_requests} for stage in stages
            ],
        },
        "api": api_block,
        "server": _inference_server_config(model, endpoint_url, api_key, ignore_eos=ignore_eos),
        "tokenizer": {"pretrained_model_name_or_path": tokenizer_model or model},
        "data": data_block,
        "report": {
            "request_lifecycle": {"summary": True, "per_stage": True, "per_request": False},
        },
    }
    return yaml.safe_dump(_with_local_storage(enable_request_reports(workload, targets or {})), sort_keys=False)


def _shared_prefix_workload_yaml(
    spec: SharedPrefixWorkloadSpec,
    model: str,
    endpoint_url: str,
    targets: dict | None = None,
    api_key: str | None = None,
    tokenizer_model: str | None = None,
    *,
    api_type: str = "completion",
    ignore_eos: bool = True,
    dataset_seed: int | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Build an open-loop, shared-system-prompt inference-perf workload."""
    shared_cfg: dict[str, Any] = {
        "num_groups": spec.num_groups,
        "num_prompts_per_group": spec.num_prompts_per_group,
        "system_prompt_len": spec.system_prompt_len,
        "question_len": spec.question_len,
        "output_len": spec.output_len,
        "enable_multi_turn_chat": spec.enable_multi_turn_chat,
    }
    if spec.prefix_buckets:
        shared_cfg["prefix_buckets"] = [bucket.model_dump() for bucket in spec.prefix_buckets]
    data_block: dict[str, Any] = {
        "type": "shared_prefix",
        "shared_prefix": shared_cfg,
    }
    if dataset_seed is not None:
        data_block["seed"] = int(dataset_seed)
    api_block = _streaming_api_config(api_type, headers)
    workload = {
        "load": {
            "type": "poisson",
            "interval": 0,  # Generated rate stages run without an extra pause.
            "stages": [{"rate": stage.rate, "duration": stage.duration} for stage in spec.stages],
            # Bound client-side fanout so stalled requests cannot leave the
            # harness waiting indefinitely while the service is already idle.
            "num_workers": 1,
            "worker_max_concurrency": 8,
            "worker_max_tcp_connections": 32,
            "request_timeout": 120,
        },
        "api": api_block,
        "server": _inference_server_config(model, endpoint_url, api_key, ignore_eos=ignore_eos),
        "tokenizer": {"pretrained_model_name_or_path": tokenizer_model or model},
        "data": data_block,
        "report": {
            "request_lifecycle": {"summary": True, "per_stage": True, "per_request": False},
        },
    }
    return yaml.safe_dump(_with_local_storage(enable_request_reports(workload, targets or {})), sort_keys=False)


def _sharegpt_workload_yaml(
    dataset: DatasetSourceSpec,
    model: str,
    endpoint_url: str,
    targets: dict | None = None,
    api_key: str | None = None,
    tokenizer_model: str | None = None,
    *,
    concurrency: int | None = None,
    num_requests: int | None = None,
    rate: float | None = None,
    duration: int | None = None,
    ignore_eos: bool = False,
) -> str:
    """Build an inference-perf ShareGPT real-conversation workload."""
    eff_conc = concurrency or dataset.concurrency
    eff_reqs = num_requests or dataset.num_requests
    if eff_conc is not None:
        load_block: dict[str, Any] = {
            "type": "concurrent",
            "stages": [{"concurrency_level": int(eff_conc), "num_requests": int(eff_reqs or max(20, eff_conc * 8))}],
        }
    else:
        load_block = {
            "type": "poisson",
            "interval": 0,
            "stages": [{"rate": float(rate or 2.0), "duration": int(duration or dataset.duration_seconds)}],
        }
    data_block: dict[str, Any] = {"type": "shareGPT"}
    if dataset.min_input_tokens is not None or dataset.max_input_tokens is not None:
        data_block["input_distribution"] = {
            **({"min": dataset.min_input_tokens} if dataset.min_input_tokens is not None else {}),
            **({"max": dataset.max_input_tokens} if dataset.max_input_tokens is not None else {}),
        }
    if dataset.max_output_tokens is not None:
        data_block["output_distribution"] = {"max": dataset.max_output_tokens}
    workload = {
        "load": load_block,
        "api": {"type": "chat", "streaming": True},
        "server": _inference_server_config(model, endpoint_url, api_key, ignore_eos=ignore_eos),
        "tokenizer": {"pretrained_model_name_or_path": tokenizer_model or model},
        "data": data_block,
        "report": {
            "request_lifecycle": {"summary": True, "per_stage": True, "per_request": False},
        },
    }
    return yaml.safe_dump(_with_local_storage(enable_request_reports(workload, targets or {})), sort_keys=False)


def _inline_workload_yaml(
    content: str, model: str, endpoint_url: str, targets: dict | None = None, api_key: str | None = None
) -> str:
    """Bind a user-authored inference-perf workload to the selected deployment."""
    workload = validate_inline_workload(content)
    workload["server"] = _inference_server_config(model, endpoint_url, api_key)
    return yaml.safe_dump(_with_local_storage(enable_request_reports(workload, targets or {})), sort_keys=False)


async def _kubectl_json(arguments: list[str], environment: dict[str, str]) -> dict | None:
    from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled

    if sdk_enabled():
        result = await execute_sdk_command(
            ["kubectl", *arguments, "-o", "json"],
            kubeconfig=environment.get("KUBECONFIG") or os.environ.get("KUBECONFIG"),
            timeout=5,
        )
        if result is not None:
            return json.loads(result.stdout) if result.returncode == 0 else None
    process = await asyncio.create_subprocess_exec(
        "kubectl",
        *arguments,
        "-o",
        "json",
        env={**os.environ, **environment},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        return None
    if process.returncode:
        return None
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return None


async def _kubectl_raw(path: str, environment: dict[str, str]) -> str | None:
    from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled

    if sdk_enabled():
        result = await execute_sdk_command(
            ["kubectl", "get", "--raw", path],
            kubeconfig=environment.get("KUBECONFIG") or os.environ.get("KUBECONFIG"),
            timeout=5,
        )
        if result is not None:
            return result.stdout if result.returncode == 0 else None
    process = await asyncio.create_subprocess_exec(
        "kubectl",
        "get",
        "--raw",
        path,
        env={**os.environ, **environment},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5)
    except TimeoutError:
        process.kill()
        await process.wait()
        return None
    return stdout.decode() if process.returncode == 0 else None


def _parse_xpumd_metrics(payload: str | None, profile=None) -> dict | None:
    """Compatibility name; callers must supply the target hardware profile."""
    return parse_device_metrics(payload, profile)


def _normalize_ksm_resource_name(raw_name: str, profiles_list: list) -> str:
    cleaned = str(raw_name or "").strip()
    if not cleaned:
        return ""
    if resolve_by_resource(cleaned) is not None:
        return cleaned
    sanitized = re.sub(r"[^A-Za-z0-9]", "_", cleaned).lower()
    for profile in profiles_list:
        candidates: list[str] = []
        if profile.deployment.resource_name:
            candidates.append(profile.deployment.resource_name)
        for mode in (profile.deployment.modes or {}).values():
            candidates.extend(mode.get("resource_names") or [])
        for prefix in profile.resource_prefixes or []:
            if not prefix.endswith("/"):
                candidates.append(prefix)
        for candidate in candidates:
            if re.sub(r"[^A-Za-z0-9]", "_", candidate).lower() == sanitized:
                return candidate
        for prefix in profile.resource_prefixes or []:
            norm_prefix = re.sub(r"[^A-Za-z0-9]", "_", prefix).lower()
            if norm_prefix and sanitized.startswith(norm_prefix):
                suffix = cleaned[len(norm_prefix) :].lstrip("_")
                if prefix.endswith("/"):
                    return f"{prefix}{suffix}" if suffix else prefix.rstrip("/")
                return f"{prefix}/{suffix}" if suffix else prefix
    return cleaned


def _prom_sample_float(entry: dict) -> float | None:
    value = entry.get("value")
    if not isinstance(value, list | tuple) or len(value) < 2:
        return None
    try:
        parsed = float(value[1])
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


async def _prometheus_profile_device_snapshot(client: Any, profile: Any) -> dict | None:
    telemetry = getattr(profile, "telemetry", None)
    if telemetry is None or not telemetry.device_metric_sources:
        return None
    sources = [(semantic, source) for semantic, source in telemetry.device_metric_sources.items() if source.metric]
    if not sources:
        return None
    query_results = await asyncio.gather(
        *(query_vector(client, source.metric + _selector(source.match)) for _, source in sources)
    )
    labels_schema = telemetry.label_schema or {}
    node_label_keys = telemetry.allocation.get("node_labels") or [labels_schema.get("node", "")]
    devices: dict[tuple[str, str], dict[str, Any]] = {}
    for (semantic, source), rows in zip(sources, query_results, strict=True):
        for entry in rows:
            val = _prom_sample_float(entry)
            if val is None:
                continue
            labels = entry.get("metric") or {}
            identity = next(
                (
                    str(labels.get(labels_schema.get(key, "")))
                    for key in ("pci", "uuid", "fallback_device", "device")
                    if labels.get(labels_schema.get(key, ""))
                ),
                None,
            )
            if not identity:
                continue
            node = next(
                (str(labels.get(k)) for k in node_label_keys if k and labels.get(k)),
                str(labels.get(labels_schema.get("node", ""), "") or ""),
            )
            dev_obj = devices.setdefault(
                (node, identity),
                {
                    "id": identity,
                    "node": node,
                    "name": labels.get(labels_schema.get("name", "")),
                    "metrics": {},
                },
            )
            tile = str(labels.get(labels_schema.get("device", ""), "") or "")
            dev_obj["metrics"].setdefault(semantic, {})[tile] = val * source.scale

    if not devices:
        return None

    fields = {
        "framebuffer_used": "memory_used_bytes",
        "vram": "memory_total_bytes",
        "power": "power_watts",
        "temperature": "temperature_celsius",
    }
    results = []
    for device in devices.values():
        for semantic, tiles in device.pop("metrics").items():
            source = telemetry.device_metric_sources[semantic]
            values = [tiles[""]] if "" in tiles else list(tiles.values())
            agg_val = (
                sum(values)
                if source.tile_aggregation == "sum"
                else max(values)
                if source.tile_aggregation == "max"
                else sum(values) / len(values)
            )
            if semantic in {"utilization", "memory_utilization", "memory_bandwidth_utilization"}:
                device[semantic + "_ratio"] = agg_val / 100 if source.output_unit == "percent" else agg_val
            else:
                device[fields.get(semantic, semantic)] = agg_val
        results.append(device)

    utilization = [item["utilization_ratio"] for item in results if "utilization_ratio" in item]
    return {
        "source": telemetry.provider_id,
        "hardware_profile": profile.id,
        "captured_at": _now(),
        "scope": "cluster-device",
        "device_count": len(results),
        "devices": results,
        "average_utilization_ratio": sum(utilization) / len(utilization) if utilization else None,
        "maximum_utilization_ratio": max(utilization) if utilization else None,
    }


def _profile_primary_resource_key(profile: Any) -> str:
    if profile.deployment.resource_name:
        return profile.deployment.resource_name
    for mode in (profile.deployment.modes or {}).values():
        names = mode.get("resource_names") or []
        if names:
            return str(names[0])
    for prefix in profile.resource_prefixes or []:
        return str(prefix).rstrip("/") or profile.id
    return profile.id


async def _kubernetes_resource_snapshot(
    session_id: str | None,
    namespace: str | None,
    hardware_profile: str | None = None,
    *,
    cluster_id: str | None = None,
) -> dict | None:
    """Return configured allocation/capacity, falling back to Prometheus HTTP API on non-admin 403."""
    if not session_id and not cluster_id:
        return None
    environment: dict[str, str] | None = None
    if session_id:
        try:
            environment = deployment_runtime_overrides(session_id)
        except ValueError:
            if not cluster_id:
                return None
    resolved_cluster_id = cluster_id
    if not resolved_cluster_id and session_id:
        with contextlib.suppress(Exception):
            sess = sessions.get_session(session_id)
            if sess is not None and getattr(sess, "server_id", None):
                resolved_cluster_id = str(sess.server_id)

    pods = (
        await _kubectl_json(["get", "pods", "-n", namespace], environment)
        if (namespace and environment is not None)
        else None
    )
    nodes = await _kubectl_json(["get", "nodes"], environment) if environment is not None else None
    profiles: dict[str, Any] = {}
    for node in (nodes or {}).get("items", []):
        for key in node.get("status", {}).get("allocatable") or {}:
            profile = resolve_by_resource(key)
            if profile:
                profiles[profile.id] = profile
        profile = resolve_by_node_label(node.get("metadata", {}).get("labels") or {})
        if profile:
            profiles[profile.id] = profile
    for pod in (pods or {}).get("items", []):
        for container in pod.get("spec", {}).get("containers", []):
            resources = container.get("resources") or {}
            for key in {**(resources.get("requests") or {}), **(resources.get("limits") or {})}:
                profile = resolve_by_resource(key)
                if profile:
                    profiles[profile.id] = profile
        node_sel = pod.get("spec", {}).get("nodeSelector") or {}
        if node_sel:
            profile = resolve_by_node_label(node_sel)
            if profile:
                profiles[profile.id] = profile
    if hardware_profile:
        selected = resolve_by_accelerator_key(hardware_profile)
        profiles = {selected.id: selected} if selected else {}

    snapshots = []
    if environment is not None:
        for profile in profiles.values():
            if profile.telemetry and profile.telemetry.scrape_path:
                snapshot = parse_device_metrics(
                    await _kubectl_raw(profile.telemetry.scrape_path, environment),
                    profile,
                )
                if snapshot:
                    snapshots.append(snapshot)

    pod_allocations = []
    requested_gpus = 0
    for pod in (pods or {}).get("items", []):
        containers = []
        for container in pod.get("spec", {}).get("containers", []):
            resources = container.get("resources") or {}
            requests = resources.get("requests") or {}
            limits = resources.get("limits") or {}
            requested_gpus += sum(
                int(value)
                for key, value in {**requests, **limits}.items()
                if (profile := resolve_by_resource(key))
                and not any(key.endswith(suffix) for suffix in profile.monitor_resource_suffixes)
                and str(value).isdigit()
            )
            containers.append({"name": container.get("name"), "requests": requests, "limits": limits})
        pod_allocations.append(
            {
                "name": pod.get("metadata", {}).get("name"),
                "phase": pod.get("status", {}).get("phase"),
                "node": pod.get("spec", {}).get("nodeName"),
                "containers": containers,
            }
        )

    node_capacity = []
    allocatable_gpus = 0
    for node in (nodes or {}).get("items", []):
        allocatable = node.get("status", {}).get("allocatable") or {}
        gpu_resources = {
            key: value
            for key, value in allocatable.items()
            if (profile := resolve_by_resource(key))
            and not any(key.endswith(suffix) for suffix in profile.monitor_resource_suffixes)
        }
        allocatable_gpus += sum(int(value) for value in gpu_resources.values() if str(value).isdigit())
        node_capacity.append(
            {
                "name": node.get("metadata", {}).get("name"),
                "cpu": allocatable.get("cpu"),
                "memory": allocatable.get("memory"),
                "gpus": gpu_resources,
            }
        )

    need_prom_fallback = resolved_cluster_id and (nodes is None or not snapshots or (namespace and pods is None))
    if need_prom_fallback:
        prom_endpoint = await resolve_prometheus_endpoint(resolved_cluster_id, allow_port_forward=True)
        if prom_endpoint is not None:
            registered_profiles = list(all_profiles())
            try:
                async with create_prometheus_client(prom_endpoint, timeout=5.0) as client:
                    if pods is None and namespace:
                        try:
                            safe_ns = validate_namespace(namespace)
                        except ValueError:
                            safe_ns = None
                        if safe_ns:
                            info_rows, phase_rows, req_rows, lim_rows = await asyncio.gather(
                                query_vector(client, f'kube_pod_info{{namespace="{safe_ns}"}}'),
                                query_vector(client, f'kube_pod_status_phase{{namespace="{safe_ns}"}} == 1'),
                                query_vector(client, f'kube_pod_container_resource_requests{{namespace="{safe_ns}"}}'),
                                query_vector(client, f'kube_pod_container_resource_limits{{namespace="{safe_ns}"}}'),
                            )
                            pod_nodes = {
                                str((e.get("metric") or {}).get("pod")): (e.get("metric") or {}).get("node")
                                for e in info_rows
                                if (e.get("metric") or {}).get("pod")
                            }
                            pod_phases = {
                                str((e.get("metric") or {}).get("pod")): (e.get("metric") or {}).get("phase")
                                for e in phase_rows
                                if (e.get("metric") or {}).get("pod") and (_prom_sample_float(e) or 0) > 0
                            }
                            containers_map: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
                            for kind_key, rows in (("requests", req_rows), ("limits", lim_rows)):
                                for entry in rows:
                                    val = _prom_sample_float(entry)
                                    if val is None:
                                        continue
                                    labels = entry.get("metric") or {}
                                    pod_name = str(labels.get("pod") or "").strip()
                                    raw_res = str(labels.get("resource") or "").strip()
                                    if not pod_name or not raw_res:
                                        continue
                                    cname = str(labels.get("container") or "modelserver")
                                    norm_res = _normalize_ksm_resource_name(raw_res, registered_profiles)
                                    c_dict = containers_map.setdefault(pod_name, {}).setdefault(
                                        cname, {"requests": {}, "limits": {}}
                                    )
                                    c_dict[kind_key][norm_res] = str(int(val)) if float(val).is_integer() else str(val)
                            all_pod_names = sorted(set(pod_nodes) | set(pod_phases) | set(containers_map))
                            for pod_name in all_pod_names:
                                c_list = []
                                for cname, res_pair in sorted((containers_map.get(pod_name) or {}).items()):
                                    reqs = res_pair["requests"]
                                    lims = res_pair["limits"]
                                    for key, value in {**reqs, **lims}.items():
                                        prof = resolve_by_resource(key)
                                        if prof:
                                            if not hardware_profile:
                                                profiles[prof.id] = prof
                                            if (
                                                not any(key.endswith(s) for s in prof.monitor_resource_suffixes)
                                                and str(value).isdigit()
                                            ):
                                                requested_gpus += int(value)
                                    c_list.append({"name": cname, "requests": reqs, "limits": lims})
                                pod_allocations.append(
                                    {
                                        "name": pod_name,
                                        "phase": pod_phases.get(pod_name),
                                        "node": pod_nodes.get(pod_name),
                                        "containers": c_list,
                                    }
                                )

                    if nodes is None:
                        alloc_rows = await query_vector(client, "kube_node_status_allocatable")
                        by_node: dict[str, dict[str, str]] = {}
                        for entry in alloc_rows:
                            val = _prom_sample_float(entry)
                            if val is None:
                                continue
                            labels = entry.get("metric") or {}
                            node_name = str(labels.get("node") or "").strip()
                            raw_res = str(labels.get("resource") or "").strip()
                            if not node_name or not raw_res:
                                continue
                            norm_res = _normalize_ksm_resource_name(raw_res, registered_profiles)
                            formatted = str(int(val)) if float(val).is_integer() else str(val)
                            by_node.setdefault(node_name, {})[norm_res] = formatted
                        for node_name, allocatable in sorted(by_node.items()):
                            gpu_resources = {}
                            for key, value in allocatable.items():
                                prof = resolve_by_resource(key)
                                if prof:
                                    if not hardware_profile:
                                        profiles[prof.id] = prof
                                    if not any(key.endswith(s) for s in prof.monitor_resource_suffixes):
                                        gpu_resources[key] = value
                            allocatable_gpus += sum(
                                int(value) for value in gpu_resources.values() if str(value).isdigit()
                            )
                            node_capacity.append(
                                {
                                    "name": node_name,
                                    "cpu": allocatable.get("cpu"),
                                    "memory": allocatable.get("memory"),
                                    "gpus": gpu_resources,
                                }
                            )

                    if not snapshots:
                        candidates = list(profiles.values()) if profiles else registered_profiles
                        prom_snaps = await asyncio.gather(
                            *(_prometheus_profile_device_snapshot(client, prof) for prof in candidates)
                        )
                        for prof, snap in zip(candidates, prom_snaps, strict=True):
                            if snap:
                                snapshots.append(snap)
                                if not hardware_profile:
                                    profiles[prof.id] = prof

                    if not node_capacity and snapshots:
                        inferred_nodes: dict[str, dict[str, int]] = {}
                        for snap in snapshots:
                            prof = profiles.get(snap["hardware_profile"]) or resolve_by_accelerator_key(
                                snap["hardware_profile"]
                            )
                            res_key = _profile_primary_resource_key(prof) if prof else snap["hardware_profile"]
                            for dev in snap.get("devices") or []:
                                node_name = str(dev.get("node") or "").strip()
                                if node_name:
                                    node_gpus = inferred_nodes.setdefault(node_name, {})
                                    node_gpus[res_key] = node_gpus.get(res_key, 0) + 1
                        for node_name, gpus_counts in sorted(inferred_nodes.items()):
                            gpu_str_map = {k: str(v) for k, v in gpus_counts.items()}
                            allocatable_gpus += sum(gpus_counts.values())
                            node_capacity.append(
                                {
                                    "name": node_name,
                                    "cpu": None,
                                    "memory": None,
                                    "gpus": gpu_str_map,
                                }
                            )
            except Exception:
                logger.debug("Prometheus resource snapshot fallback failed", exc_info=True)

    gpu_telemetry = snapshots[0] if len(snapshots) == 1 else None
    if pods is None and nodes is None and not pod_allocations and not node_capacity and not snapshots:
        return None
    return {
        "source": "kubernetes-api" if (pods is not None or nodes is not None) else "prometheus",
        "captured_at": _now(),
        "namespace": namespace,
        "requested_gpus": requested_gpus,
        "allocatable_gpus": allocatable_gpus,
        "pods": pod_allocations,
        "nodes": node_capacity,
        "utilization_available": gpu_telemetry is not None,
        "gpu_telemetry": gpu_telemetry,
        "hardware_telemetry": snapshots,
    }


def _benchmark_python_floor(root: Path) -> tuple[int, int] | None:
    """Read the checkout's ``requires-python >=X.Y`` floor, when declared."""
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r'(?m)^\s*requires-python\s*=\s*"([^"]+)"', text)
    if not match:
        return None
    floor = re.search(r">=\s*(\d+)\.(\d+)", match.group(1))
    return (int(floor.group(1)), int(floor.group(2))) if floor else None


def _python_version(executable: str | Path) -> tuple[int, int] | None:
    try:
        result = subprocess.run(
            [
                str(executable),
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.fullmatch(r"(\d+)\.(\d+)\s*", getattr(result, "stdout", "") or "")
    return (int(match.group(1)), int(match.group(2))) if result.returncode == 0 and match else None


def _benchmark_interpreter(root: Path) -> tuple[str | None, str | None]:
    """Resolve a Python/uv pair that satisfies the benchmark checkout."""
    floor = _benchmark_python_floor(root) or (3, 11)
    override = os.environ.get("LENS_BENCHMARK_PYTHON", "").strip()
    if override:
        if (_python_version(override) or (0, 0)) < floor:
            raise RuntimeError(
                f"LENS_BENCHMARK_PYTHON={override} does not satisfy Python "
                f">={floor[0]}.{floor[1]} required by llm-d-benchmark"
            )
        return override, None
    executable = shutil.which(f"python{floor[0]}.{floor[1]}")
    if executable and (_python_version(executable) or (0, 0)) >= floor:
        return executable, None
    if (_python_version(sys.executable) or (0, 0)) >= floor:
        return sys.executable, None
    uv = shutil.which("uv")
    if uv:
        return None, uv
    raise RuntimeError(
        f"llm-d-benchmark requires Python >={floor[0]}.{floor[1]}; install "
        f"python{floor[0]}.{floor[1]} or uv (or set LENS_BENCHMARK_PYTHON)"
    )


def _benchmark_ready(root: Path) -> bool:
    """True when the managed benchmark install is present *and* executable.

    A venv is not relocatable: its console scripts embed an absolute shebang. If the
    venv was ever moved after install, the script still exists but its interpreter
    points at a deleted path. Validate the shebang so such a broken install is
    detected and rebuilt rather than surfaced as a confusing ENOENT at exec time.
    """
    script = current_host().venv_executable(root / ".venv", "llmdbenchmark")
    if not script.is_file():
        return False
    try:
        lines = script.read_text(encoding="utf-8").splitlines()
        shebang = lines[0]
    except (OSError, IndexError):
        return False
    if not shebang.startswith("#!"):
        return False
    interpreter = shebang[2:].strip()
    if interpreter == "/bin/sh":
        if len(lines) < 2 or not lines[1].startswith("'''exec' "):
            return False
        try:
            command = shlex.split(lines[1].removeprefix("'''exec' "))
        except ValueError:
            return False
        if len(command) != 3 or command[1:] != ["$0", "$@"]:
            return False
        interpreter = command[0]
        if Path(interpreter) != current_host().venv_executable(root / ".venv", "python"):
            return False
    if not interpreter or not Path(interpreter).exists():
        return False
    floor = _benchmark_python_floor(root)
    return floor is None or (_python_version(interpreter) or (0, 0)) >= floor


async def _prepare_benchmark_runtime(source: dict | None = None) -> tuple[str, Path]:
    resolved_repository = str((source or {}).get("resolved_repository") or "").strip()
    if resolved_repository:
        root = Path(resolved_repository).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"cluster llm-d-benchmark source path is unavailable: {root}")
        if not _benchmark_ready(root):
            async with _benchmark_install_lock:
                if not _benchmark_ready(root):
                    await asyncio.to_thread(_install_benchmark_checkout, root)
        # Cheap and idempotent: re-check on every call (not just right after a
        # fresh install) so checkouts installed before this patch existed --
        # or reinstalled/upgraded later -- still get it applied.
        await asyncio.to_thread(_patch_kubernetes_client_no_proxy_bug, root / ".venv")
        await asyncio.to_thread(_patch_harness_kubernetes_no_proxy, root)
        return str(current_host().venv_executable(root / ".venv", "llmdbenchmark")), root
    raise ValueError(
        "Cluster llm-d-benchmark source is required. Configure and download its Software Versions before benchmarking."
    )


def _install_benchmark_checkout(root: Path) -> None:
    """Install the CLI in the cluster-owned checkout without cloning another source tree."""
    lock_path = root.parent / f".{root.name}.install.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        current_host().try_lock(lock)
        if _benchmark_ready(root):
            return
        venv = root / ".venv"
        shutil.rmtree(venv, ignore_errors=True)
        floor = _benchmark_python_floor(root)
        interpreter, uv = _benchmark_interpreter(root) if floor else (sys.executable, None)
        if uv:
            minimum = floor or (3, 11)
            subprocess.run(
                [uv, "venv", "--python", f"{minimum[0]}.{minimum[1]}", str(venv)],
                timeout=300,
                check=True,
            )
        else:
            subprocess.run([interpreter, "-m", "venv", str(venv)], timeout=120, check=True)
        # Newer checkouts split reports into a workspace distribution which may
        # not yet be published on PyPI. Resolve it from the same source revision
        # in the same pip transaction; older checkouts have no separate package.
        report = root / "benchmark-report"
        workspace_packages = [str(report)] if (report / "pyproject.toml").is_file() else []
        if uv:
            install_command = [uv, "pip", "install", "--python", str(current_host().venv_executable(venv, "python"))]
        else:
            install_command = [str(current_host().venv_executable(venv, "python")), "-m", "pip", "install"]
        install = subprocess.run(
            [*install_command, "-e", str(root), *workspace_packages, _BENCHMARK_PLANNER],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        if install.returncode:
            shutil.rmtree(venv, ignore_errors=True)
            raise RuntimeError(install.stderr.strip()[-2000:] or "benchmark dependency installation failed")
        verify = subprocess.run(
            [
                str(current_host().venv_executable(venv, "python")),
                "-c",
                "import llmdbenchmark; from planner.capacity_planner import model_memory_req",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if verify.returncode:
            shutil.rmtree(venv, ignore_errors=True)
            raise RuntimeError(verify.stderr.strip()[-2000:] or "benchmark dependency verification failed")


# kubernetes==35.0.0's generated Configuration.__init__ reads NO_PROXY/no_proxy
# from the environment and then, a few lines later, unconditionally resets
# ``self.no_proxy = None`` -- a duplicate-assignment artifact of its OpenAPI
# generator, not intentional behavior. That silently makes NO_PROXY a no-op
# for every Kubernetes API call the harness process makes: any corporate
# HTTP(S)_PROXY set for external network access (model/package downloads)
# also gets applied to the cluster's own API server, so node
# auto-detection fails with a proxy 403 even though NO_PROXY correctly lists
# the API server host. Patch it out in-place; best-effort/idempotent so it
# quietly no-ops if a future kubernetes version changes or fixes this.
_KUBERNETES_NO_PROXY_BUG_PATTERN = (
    '        if os.getenv("no_proxy"): self.no_proxy = os.getenv("no_proxy")\n'
    '        """Proxy URL\n'
    '        """\n'
    "        self.no_proxy = None\n"
    '        """bypass proxy for host in the no_proxy list.\n'
    '        """\n'
)
_KUBERNETES_NO_PROXY_BUG_REPLACEMENT = (
    '        if os.getenv("no_proxy"): self.no_proxy = os.getenv("no_proxy")\n'
    '        """Proxy URL\n'
    '        """\n'
    '        """bypass proxy for host in the no_proxy list.\n'
    '        """\n'
)


def _patch_kubernetes_client_no_proxy_bug(venv: Path) -> None:
    """Work around kubernetes-python-client's Configuration clobbering no_proxy.

    See ``_KUBERNETES_NO_PROXY_BUG_PATTERN`` above for the bug this fixes.
    """
    for configuration_file in venv.glob("lib/python*/site-packages/kubernetes/client/configuration.py"):
        try:
            text = configuration_file.read_text(encoding="utf-8")
        except OSError:
            continue
        if _KUBERNETES_NO_PROXY_BUG_PATTERN in text:
            configuration_file.write_text(
                text.replace(_KUBERNETES_NO_PROXY_BUG_PATTERN, _KUBERNETES_NO_PROXY_BUG_REPLACEMENT, 1),
                encoding="utf-8",
            )


def _harness_kubernetes_no_proxy_command() -> str:
    """Repair the affected image's client before any harness/report process imports it."""
    script = (
        "import sys; from pathlib import Path; "
        "from kubernetes.client import configuration; "
        "path = Path(configuration.__file__); "
        "text = path.read_text(encoding='utf-8'); "
        f"pattern = {_KUBERNETES_NO_PROXY_BUG_PATTERN!r}; "
        f"replacement = {_KUBERNETES_NO_PROXY_BUG_REPLACEMENT!r}; "
        "path.write_text(text.replace(pattern, replacement, 1), encoding='utf-8') if pattern in text else None; "
        "print('[Lens] Kubernetes NO_PROXY compatibility patch: ' + "
        "('applied' if pattern in text else 'pattern absent; client unchanged'), file=sys.stderr)"
    )
    return f"python -c {shlex.quote(script)} || exit $?;"


def _harness_sharegpt_chat_command() -> str:
    loop = "            for conversation in data[self.data_key]:\n"
    role = '                role = SHAREGPT_HF_CHAT_ROLE_MAP.get(conversation[self.role_key], "user")'
    original = loop + role
    normalized = (
        loop
        + "                if isinstance(conversation, str):\n"
        + "                    import json\n"
        + "                    conversation = json.loads(conversation)\n"
        + role
    )
    script = (
        "from importlib.util import find_spec; from pathlib import Path; "
        "path = Path(find_spec('inference_perf').origin).parent / 'datagen/dataset/hf_sharegpt_datagen.py'; "
        "text = path.read_text(encoding='utf-8') if path.is_file() else ''; "
        f"before = {original!r}; after = {normalized!r}; "
        "path.write_text(text.replace(before, after, 1), encoding='utf-8') if text.count(before) == 1 else None"
    )
    quoted = shlex.quote(script)
    return f'if [ "${{LLMDBENCH_HARNESS_NAME:-}}" = inference-perf ]; then python -c {quoted} || exit $?; fi;'


def _patch_harness_kubernetes_no_proxy(root: Path) -> None:
    """Carry the SDK compatibility fix into newly rendered harness Pods."""
    template = root / "config/templates/jinja/20_harness_pod.yaml.j2"
    anchor = "{{ harness_command }}"
    marker = "{# Lens: preserve Kubernetes client NO_PROXY in the harness image. #}\n"
    sharegpt_marker = "{# Lens: normalize serialized ShareGPT chat turns in inference-perf. #}\n"
    with template.open("r+", encoding="utf-8") as stream:
        current_host().try_lock(stream)
        text = stream.read()
        if marker in text and sharegpt_marker in text:
            return
        if text.count(anchor) != 1:
            raise ValueError("Benchmark harness template has no unique harness_command; cannot install proxy fix")
        patched = text
        if marker not in patched:
            patched = marker + patched.replace(anchor, f"{_harness_kubernetes_no_proxy_command()} {anchor}", 1)
        patched = sharegpt_marker + patched.replace(anchor, f"{_harness_sharegpt_chat_command()} {anchor}", 1)
        stream.seek(0)
        stream.write(patched)
        stream.truncate()


def _harness_proxy_environment(run: dict, *, kubeconfig_path: str | None = None) -> dict[str, str]:
    """Add harness bypass entries without dropping backend cluster connectivity."""
    environment: dict[str, str] = {}
    http_proxy = str(
        run.get("http_proxy") or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or ""
    ).strip()
    https_proxy = str(
        run.get("https_proxy") or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    ).strip()
    # Run settings are intended for the harness and Helm. Preserve the
    # backend's API-server IPs/CIDRs for their cluster requests;
    # cluster-local DNS suffixes alone do not bypass an IP-based API endpoint.
    no_proxy_entries: list[str] = []
    for value in (run.get("no_proxy"), os.environ.get("NO_PROXY"), os.environ.get("no_proxy")):
        for raw_entry in str(value or "").split(","):
            entry = raw_entry.strip()
            if entry and entry not in no_proxy_entries:
                no_proxy_entries.append(entry)
    for entry in ("localhost", "127.0.0.1", ".svc", ".cluster.local"):
        if entry not in no_proxy_entries:
            no_proxy_entries.append(entry)
    # The cluster's own API server (often an internal IP a corporate proxy
    # can't/won't tunnel to -- see the "warm-up run failed ... ProxyError"
    # class of bug) must always bypass the proxy, regardless of whether the
    # backend's own NO_PROXY happens to include it.
    api_server = api_server_host(kubeconfig_path)
    if api_server and api_server not in no_proxy_entries:
        no_proxy_entries.append(api_server)
    if http_proxy:
        environment.update(HTTP_PROXY=http_proxy, http_proxy=http_proxy)
    if https_proxy:
        environment.update(HTTPS_PROXY=https_proxy, https_proxy=https_proxy)
    if no_proxy_entries:
        normalized_no_proxy = ",".join(no_proxy_entries)
        environment.update(NO_PROXY=normalized_no_proxy, no_proxy=normalized_no_proxy)
    return environment


def _install_helm_proxy_wrapper(output: Path, environment: dict[str, str], proxy_environment: dict[str, str]) -> None:
    """Give Helm external-network proxy settings without proxying Kubernetes clients."""
    helm = shutil.which("helm", path=environment.get("PATH"))
    proxies = {
        name: value
        for name, value in proxy_environment.items()
        if name in {"HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy"}
    }
    if not helm or not any(name.lower() in {"http_proxy", "https_proxy"} for name in proxies):
        return
    wrapper_directory = output / ".bin"
    wrapper_directory.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper_directory / "helm"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"os.environ.update(json.loads({json.dumps(proxies)!r}))\n"
        f"os.execv({helm!r}, [{helm!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    current_host().make_executable(wrapper, private=True)
    environment["PATH"] = f"{wrapper_directory}{os.pathsep}{environment.get('PATH', '')}"


def _harness_proxy_override(proxy_environment: dict[str, str]) -> str | None:
    """Build the legacy-compatible proxy and harness env override for benchmark harnesses."""
    items = [
        {"name": name, "value": proxy_environment[name]}
        for name in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "OPENAI_API_KEY",
            "LLMDBENCH_VLLM_MODELSERVICE_GAIE_PRESETS_CONFIG",
        )
        if name in proxy_environment
    ]
    return f"harness.extraEnvVars={json.dumps(items, separators=(',', ':'))}" if items else None


_STORAGE_CLASS_NAME_RE = re.compile(r"^[a-z0-9]([-.a-z0-9]*[a-z0-9])?\Z")
_EXTENDED_RESOURCE_NAME_RE = re.compile(
    r"^(?:[a-z0-9]([-.a-z0-9]*[a-z0-9])?/)?[A-Za-z0-9]([-_.A-Za-z0-9]*[A-Za-z0-9])?\Z"
)
_INTERNAL_BENCHMARK_STORAGE_CLASSES = frozenset({"prism-benchmark-local", "lens-model-cache-static"})
_BENCHMARK_TOKEN_KV_RE = re.compile(r"(?i)\b(HF_TOKEN|OPENAI_API_KEY)\b(\s*[:=]\s*)\S+")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")


def _is_valid_k8s_subdomain(value: str) -> bool:
    return bool(value and len(value) <= 253 and _STORAGE_CLASS_NAME_RE.fullmatch(value))


def _is_valid_extended_resource_name(value: str) -> bool:
    return bool(value and len(value) <= 253 and _EXTENDED_RESOURCE_NAME_RE.fullmatch(value))


def _redact_benchmark_error(text: str) -> str:
    cleaned = redact_monitoring_error(text, max_len=0)
    cleaned = _BENCHMARK_TOKEN_KV_RE.sub(r"\1\2[REDACTED]", cleaned)
    return _HF_TOKEN_RE.sub("[REDACTED]", cleaned)


def _file_contains_token(path: Path, token: str) -> bool:
    try:
        return path.is_file() and token in path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def _benchmark_supports_no_pvc(benchmark_root: Path) -> bool:
    return _file_contains_token(benchmark_root / "llmdbenchmark/cli.py", "--no-pvc") and _file_contains_token(
        benchmark_root / "config/templates/jinja/20_harness_pod.yaml.j2", "no_pvc"
    )


def _benchmark_supports_no_prism(benchmark_root: Path) -> bool:
    return (benchmark_root / "llmdbenchmark/run/steps/step_02b_deploy_prism.py").is_file() and _file_contains_token(
        benchmark_root / "llmdbenchmark/cli.py", "--no-prism"
    )


def _benchmark_supports_non_admin(benchmark_root: Path) -> bool:
    return _file_contains_token(benchmark_root / "llmdbenchmark/cli.py", "--non-admin")


def _benchmark_supports_step_filter(benchmark_root: Path) -> bool:
    return _file_contains_token(benchmark_root / "llmdbenchmark/interface/run.py", "--step")


def _is_valid_resource_request(req: dict, selected_hardware: Any | None) -> bool:
    device_class = req.get("device_class")
    if device_class is not None and str(device_class):
        dc = str(device_class)
        if not _is_valid_k8s_subdomain(dc):
            return False
        allowed_classes = getattr(selected_hardware, "device_classes", ()) or ()
        if allowed_classes and dc not in allowed_classes:
            return False
    resource_name = req.get("resource_name")
    if resource_name is not None and str(resource_name) and not _is_valid_extended_resource_name(str(resource_name)):
        return False
    for name in req.get("resource_names") or ():
        if name and not _is_valid_extended_resource_name(str(name)):
            return False
    return True


def _execution_resource_request(execution, selected_hardware: Any | None) -> dict | None:
    if selected_hardware is None:
        return None
    for artifact in getattr(execution, "configuration_artifacts", None) or ():
        try:
            content = json.loads(artifact.content or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(content, dict):
            continue
        try:
            req = configuration_resource_request(content, selected_hardware)
        except ValueError:
            continue
        if _is_valid_resource_request(req, selected_hardware):
            return req
    try:
        return deployment_mode(selected_hardware)
    except ValueError:
        return None


def _cluster_resource_overrides(
    accelerator_profile: str | None,
    selected_hardware: Any | None,
    resource_request: dict | None = None,
) -> list[str]:
    """Resolve all ClusterResourceResolver.has_unresolved() fields without nodes:list."""
    if accelerator_profile and not _is_valid_k8s_subdomain(accelerator_profile):
        raise ValueError("Invalid accelerator_profile")
    req = resource_request
    if req is None and selected_hardware is not None:
        try:
            req = deployment_mode(selected_hardware)
        except (AttributeError, ValueError):
            req = None

    overrides = [f"accelerator.profile={accelerator_profile or ''}"]
    deployment = getattr(selected_hardware, "deployment", None)
    if req and req.get("request_model") == "dra" and req.get("device_class"):
        device_class = str(req["device_class"])
        if not _is_valid_k8s_subdomain(device_class):
            raise ValueError("Invalid DRA device_class")
        allowed_classes = getattr(selected_hardware, "device_classes", ()) or ()
        if allowed_classes and device_class not in allowed_classes:
            raise ValueError("DRA device_class does not match selected hardware profile")
        overrides.append("accelerator.resource=")
        overrides.append(f"accelerator.draDriver={device_class}")
    elif req and req.get("request_model") == "extended-resource":
        resource_name = str(
            req.get("resource_name")
            or next(iter(req.get("resource_names") or ()), "")
            or (getattr(deployment, "resource_name", None) or "")
        )
        if resource_name and not _is_valid_extended_resource_name(resource_name):
            raise ValueError("Invalid accelerator resource name")
        overrides.append(f"accelerator.resource={resource_name}")
    elif req is None and deployment is not None:
        resource_name = str(getattr(deployment, "resource_name", None) or "")
        if resource_name and not _is_valid_extended_resource_name(resource_name):
            raise ValueError("Invalid accelerator resource name")
        overrides.append(f"accelerator.resource={resource_name}")
    else:
        overrides.append("accelerator.resource=")

    overrides.extend(
        [
            "vllmCommon.networkResource=",
            "vllmCommon.networkNr=",
            "affinity.nodeSelector={}",
            "decode.acceleratorType.labelValue=",
            "prefill.acceleratorType.labelValue=",
            "standalone.acceleratorType.labelValue=",
        ]
    )
    return overrides


def _harness_resource_overrides(run: dict, benchmark_root: Path) -> list[str]:
    """Override accelerator overlays that size the load generator for smoke tests.

    Older benchmark templates use memory for both request and limit. Newer ones
    have a separate memoryLimit, which must also override the XPU overlay's 8Gi.
    """
    memory = f"{run.get('harness_memory_gib', 32)}Gi"
    overrides = [f"harness.resources.memory={memory}"]
    template = benchmark_root / "config/templates/jinja/20_harness_pod.yaml.j2"
    if template.is_file() and "harness.resources.memoryLimit" in template.read_text(encoding="utf-8"):
        overrides.append(f"harness.resources.memoryLimit={memory}")
    return overrides


def _benchmark_failure_message(message: str, run: dict) -> str:
    # Exit 137 alone is also possible for other SIGKILL causes; require the
    # Kubernetes OOM reason and the harness container identity before classifying.
    if re.search(r"(?:[^\s/]+/harness\s+\(terminated:\s*OOMKilled\b|harness:\s*OOMKilled\s+\(exit\s+137\))", message):
        memory = run.get("harness_memory_gib", 32)
        return (
            f"Benchmark load generator (harness) was OOMKilled: its host memory budget was {memory} GiB "
            "per worker. Increase harness_memory_gib in Benchmark > Advanced or reduce the workload's "
            "request rate, concurrency, or dataset size. This is not a model GPU out-of-memory error.\n\n" + message
        )
    return message


def _execution_model(execution) -> str:
    if execution.endpoint and execution.endpoint.model_ref:
        return execution.endpoint.model_ref
    for artifact in execution.configuration_artifacts:
        try:
            model = json.loads(artifact.content or "{}").get("model") or {}
            if isinstance(model.get("name"), str) and model["name"]:
                return model["name"]
        except json.JSONDecodeError:
            continue
    raise ValueError("deployment execution does not define a benchmark model")


def _execution_accelerator_profile(execution, configured: str | None = None) -> str | None:
    """Use the deployment's recorded hardware identity across benchmark stages."""
    profiles = {}
    for artifact in execution.configuration_artifacts:
        try:
            profile = resolve_configuration_profile(json.loads(artifact.content or "{}"))
        except json.JSONDecodeError:
            continue
        if profile:
            profiles[profile.id] = profile
    if len(profiles) > 1:
        raise ValueError("Benchmark execution has ambiguous hardware profiles")
    profile = next(iter(profiles.values()), None)
    if configured:
        selected = resolve_by_accelerator_key(configured)
        if selected is None or (profile and selected.id != profile.id):
            raise ValueError("Benchmark hardware profile does not match the deployment")
        profile = selected
    return profile.benchmark_profile if profile else None


async def _terminate_process_group(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    host = current_host()
    host.signal_group(process.pid, force=False)
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        host.signal_group(process.pid, force=True)
        await process.wait()


async def _benchmark_kubectl_json(environment: dict[str, str], *arguments: str, stdin: bytes | None = None) -> dict:
    kubectl = environment.get("LLM_D_BENCH_KUBECTL_PATH") or shutil.which("kubectl")
    if not kubectl:
        raise RuntimeError("kubectl is required to prepare benchmark storage")
    process = await asyncio.create_subprocess_exec(
        kubectl,
        *arguments,
        env=environment,
        stdin=asyncio.subprocess.PIPE if stdin is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate(stdin)
    if process.returncode:
        raise RuntimeError(stderr.decode(errors="replace").strip() or "kubectl command failed")
    return json.loads(stdout or b"{}") if stdout.strip() else {}


def _is_valid_storage_class_name(value: str) -> bool:
    return _is_valid_k8s_subdomain(value) and value not in _INTERNAL_BENCHMARK_STORAGE_CLASSES


async def _discover_storage_class_via_prometheus(
    cluster_id: str | None,
    namespace: str,
) -> str | None:
    if not cluster_id:
        return None
    endpoint = await resolve_prometheus_endpoint(cluster_id, allow_port_forward=True)
    if endpoint is None:
        return None
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        safe_ns = None
    try:
        async with create_prometheus_client(endpoint, timeout=5.0) as client:
            queries = [
                'kube_storageclass_annotations{annotation_storageclass_kubernetes_io_is_default_class="true"}',
                'kube_storageclass_annotations{annotation_storageclass_beta_kubernetes_io_is_default_class="true"}',
            ]
            if safe_ns:
                queries.append(f'kube_persistentvolumeclaim_info{{namespace="{safe_ns}"}}')
            queries.append("kube_storageclass_info")
            results = await asyncio.gather(*(query_vector(client, q) for q in queries))
    except Exception:
        logger.debug("Prometheus storageclass discovery failed for cluster %s", cluster_id, exc_info=True)
        return None

    sc_metadata: dict[str, tuple[str, str]] = {}
    info_candidates: list[tuple[str, str]] = []
    for entry in results[-1]:
        if (_prom_sample_float(entry) or 0) <= 0:
            continue
        metric = entry.get("metric") or {}
        sc_name = str(metric.get("storageclass") or "").strip()
        if not _is_valid_storage_class_name(sc_name):
            continue
        provisioner = str(metric.get("provisioner") or "").strip()
        binding_mode = str(metric.get("volume_binding_mode") or "").strip()
        sc_metadata[sc_name] = (provisioner, binding_mode)
        if provisioner == "kubernetes.io/no-provisioner":
            continue
        info_candidates.append((sc_name, binding_mode))

    for rows in results[:-1]:
        for entry in rows:
            if (_prom_sample_float(entry) or 0) <= 0:
                continue
            sc_name = str((entry.get("metric") or {}).get("storageclass") or "").strip()
            if not _is_valid_storage_class_name(sc_name):
                continue
            provisioner, _ = sc_metadata.get(sc_name, ("", ""))
            if provisioner == "kubernetes.io/no-provisioner":
                continue
            return sc_name

    for sc_name, binding_mode in info_candidates:
        if binding_mode != "WaitForFirstConsumer":
            return sc_name
    return info_candidates[0][0] if info_candidates else None


async def _discover_storage_class_from_namespace_pvcs(
    namespace: str,
    environment: dict[str, str],
) -> str | None:
    try:
        pvcs = await _benchmark_kubectl_json(environment, "get", "pvc", "-n", namespace, "-o", "json")
    except (OSError, RuntimeError, ValueError):
        return None
    for item in (pvcs or {}).get("items", []):
        sc_name = str((item.get("spec") or {}).get("storageClassName") or "").strip()
        if _is_valid_storage_class_name(sc_name):
            return sc_name
    return None


async def _prepare_benchmark_storage(
    run_id: str,
    namespace: str,
    environment: dict[str, str],
    configured_storage_class: str | None,
    *,
    cluster_id: str | None = None,
) -> tuple[str, str | None]:
    if configured_storage_class:
        if not _is_valid_k8s_subdomain(configured_storage_class):
            raise ValueError("Invalid configured storage class name")
        return configured_storage_class, None
    try:
        storage_classes = await _benchmark_kubectl_json(environment, "get", "storageclass", "-o", "json")
    except RuntimeError as error:
        if not is_forbidden_error(str(error)):
            raise
        prom_sc = await _discover_storage_class_via_prometheus(cluster_id, namespace)
        if prom_sc:
            return prom_sc, None
        ns_sc = await _discover_storage_class_from_namespace_pvcs(namespace, environment)
        if ns_sc:
            return ns_sc, None
        logger.warning(
            "Benchmark %s skipped cluster-scoped StorageClass query on non-admin cluster; "
            "relying on cluster DefaultStorageClass admission in namespace %s",
            run_id,
            namespace,
        )
        return "", None

    for item in storage_classes.get("items", []):
        annotations = (item.get("metadata") or {}).get("annotations") or {}
        if (
            annotations.get("storageclass.kubernetes.io/is-default-class") == "true"
            or annotations.get("storageclass.beta.kubernetes.io/is-default-class") == "true"
        ):
            return str(item["metadata"]["name"]), None
    target_node = os.environ.get("PRISM_K8S_TARGET_NODE", "").strip()
    storage_class = "prism-benchmark-local"
    volume_name = f"prism-benchmark-{run_id}"
    persistent_volume_spec = {
        "capacity": {"storage": "20Gi"},
        # The benchmark harness creates its workload PVC as ReadWriteMany; a PV
        # must support every mode the claim requests, so list both (a hostPath
        # PV is node-local anyway). ReadWriteOnce-only left the PVC Pending
        # until the harness timed out.
        "accessModes": ["ReadWriteOnce", "ReadWriteMany"],
        "persistentVolumeReclaimPolicy": "Delete",
        "storageClassName": storage_class,
        "claimRef": {"namespace": namespace, "name": "workload-pvc"},
        "hostPath": {
            # Per-run node-local storage for the benchmark PV, not a host temp-file write.
            "path": f"/var/tmp/llm-d-prism/benchmarks/{run_id}",  # noqa: S108
            "type": "DirectoryOrCreate",
        },
    }
    if target_node:
        persistent_volume_spec["nodeAffinity"] = {
            "required": {
                "nodeSelectorTerms": [
                    {
                        "matchExpressions": [
                            {
                                "key": "kubernetes.io/hostname",
                                "operator": "In",
                                "values": [target_node],
                            }
                        ]
                    }
                ]
            }
        }
    manifest = {
        "apiVersion": "v1",
        "kind": "List",
        "items": [
            {
                "apiVersion": "storage.k8s.io/v1",
                "kind": "StorageClass",
                "metadata": {"name": storage_class},
                "provisioner": "kubernetes.io/no-provisioner",
                "reclaimPolicy": "Delete",
                "volumeBindingMode": "Immediate",
            },
            {
                "apiVersion": "v1",
                "kind": "PersistentVolume",
                "metadata": {"name": volume_name},
                "spec": persistent_volume_spec,
            },
        ],
    }
    try:
        await _benchmark_kubectl_json(
            environment,
            "apply",
            "--filename=-",
            "--output=json",
            stdin=json.dumps(manifest).encode(),
        )
    except RuntimeError as error:
        if not is_forbidden_error(str(error)):
            raise
        prom_sc = await _discover_storage_class_via_prometheus(cluster_id, namespace)
        if prom_sc:
            return prom_sc, None
        ns_sc = await _discover_storage_class_from_namespace_pvcs(namespace, environment)
        if ns_sc:
            return ns_sc, None
        return "", None
    return storage_class, volume_name


async def _can_get_namespace(namespace: str, environment: dict[str, str]) -> bool:
    try:
        await _benchmark_kubectl_json(environment, "get", "namespace", namespace, "-o", "json")
    except RuntimeError as error:
        return not is_forbidden_error(str(error))
    return True


def _deep_merge_dicts(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_benchmark_values(benchmark_root: Path, accelerator_profile: str | None = None) -> dict[str, Any]:
    values: dict[str, Any] = {}
    defaults_path = benchmark_root / "config/templates/values/defaults.yaml"
    if defaults_path.is_file():
        try:
            loaded = yaml.safe_load(defaults_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                values = loaded
        except (OSError, yaml.YAMLError):
            values = {}
    if accelerator_profile and "/" not in accelerator_profile and "\\" not in accelerator_profile:
        overlays_dir = (benchmark_root / "config/templates/values/overlays").resolve()
        overlay_path = (overlays_dir / f"{accelerator_profile}.yaml").resolve()
        if overlay_path.parent == overlays_dir and overlay_path.is_file():
            try:
                overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
                if isinstance(overlay, dict):
                    values = _deep_merge_dicts(values, overlay)
            except (OSError, yaml.YAMLError):
                pass
    return values


async def _prepare_non_admin_harness_pvc(
    namespace: str,
    storage_class: str,
    benchmark_root: Path,
    environment: dict[str, str],
    *,
    accelerator_profile: str | None = None,
    wait_timeout: int | float = 300,
) -> None:
    namespace = validate_namespace(namespace)
    values = _load_benchmark_values(benchmark_root, accelerator_profile)
    storage_cfg = (values.get("storage") or {}).get("workloadPvc") or {}
    pvc_name = str(storage_cfg.get("name") or "workload-pvc")
    if not _is_valid_k8s_subdomain(pvc_name):
        raise ValueError("Invalid workload PVC name")
    pvc_size = str(storage_cfg.get("size") or "20Gi")
    access_modes = list(storage_cfg.get("accessModes") or ["ReadWriteMany"])
    if storage_class == "local-path":
        access_modes = ["ReadWriteOnce"]

    images_cfg = (values.get("images") or {}).get("benchmark") or {}
    image_repo = str(images_cfg.get("repository") or "ghcr.io/llm-d/llm-d-benchmark")
    image_tag = str(images_cfg.get("tag") or "v1.0.0")
    pull_policy = str(images_cfg.get("pullPolicy") or "IfNotPresent")

    data_access_cfg = values.get("dataAccess") or {}
    labels_cfg = values.get("labels") or {}
    vllm_common_cfg = values.get("vllmCommon") or {}
    rsync_port = int(data_access_cfg.get("rsyncPort") or 20873)
    app_label = str(labels_cfg.get("app") or "llm-d-benchmark-harness")

    existing_pvc: dict | None = None
    try:
        existing_pvc = await _benchmark_kubectl_json(environment, "get", "pvc", pvc_name, "-n", namespace, "-o", "json")
    except RuntimeError as error:
        error_lower = str(error).lower()
        if "notfound" not in error_lower and "not found" not in error_lower:
            raise

    if not (existing_pvc and (existing_pvc.get("status") or {}).get("phase") == "Bound"):
        pvc_spec: dict[str, Any] = {
            "accessModes": access_modes,
            "resources": {"requests": {"storage": pvc_size}},
        }
        if storage_class and storage_class not in {"auto", "default"}:
            pvc_spec["storageClassName"] = storage_class
        pvc_manifest = {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {"name": pvc_name, "namespace": namespace},
            "spec": pvc_spec,
        }
        try:
            await _benchmark_kubectl_json(
                environment,
                "apply",
                "--filename=-",
                "--output=json",
                stdin=json.dumps(pvc_manifest).encode(),
            )
        except RuntimeError as error:
            if not (existing_pvc is not None and "immutable" in str(error).lower()):
                raise

    pod_name = "access-to-harness-data-workload-pvc"
    container_spec: dict[str, Any] = {
        "name": "rsync",
        "image": f"{image_repo}:{image_tag}",
        "imagePullPolicy": pull_policy,
        "command": [
            "sh",
            "-c",
            (
                f"command -v rsync >/dev/null 2>&1 && exec rsync --daemon --no-detach "
                f"--port={rsync_port} --log-file=/dev/stdout || exec sleep infinity"
            ),
        ],
        "volumeMounts": [{"name": "requests", "mountPath": "/requests"}],
    }
    run_as_user = data_access_cfg.get("runAsUser")
    if run_as_user is not None:
        container_spec["securityContext"] = {"runAsUser": int(run_as_user)}
    resources_cfg = data_access_cfg.get("resources")
    if isinstance(resources_cfg, dict) and resources_cfg:
        limits = {
            k: str(v)
            for k, v in (("cpu", resources_cfg.get("limitsCpu")), ("memory", resources_cfg.get("limitsMemory")))
            if v is not None
        }
        requests = {
            k: str(v)
            for k, v in (("cpu", resources_cfg.get("requestsCpu")), ("memory", resources_cfg.get("requestsMemory")))
            if v is not None
        }
        if limits or requests:
            container_spec["resources"] = {
                **({"limits": limits} if limits else {}),
                **({"requests": requests} if requests else {}),
            }

    pod_spec: dict[str, Any] = {
        "containers": [container_spec],
        "volumes": [{"name": "requests", "persistentVolumeClaim": {"claimName": pvc_name}}],
    }
    if data_access_cfg.get("serviceAccount"):
        pod_spec["serviceAccountName"] = str(data_access_cfg["serviceAccount"])
    if isinstance(data_access_cfg.get("nodeSelector"), dict) and data_access_cfg["nodeSelector"]:
        pod_spec["nodeSelector"] = {str(k): str(v) for k, v in data_access_cfg["nodeSelector"].items()}
    if isinstance(data_access_cfg.get("tolerations"), list) and data_access_cfg["tolerations"]:
        pod_spec["tolerations"] = data_access_cfg["tolerations"]
    if vllm_common_cfg.get("pullSecret"):
        pod_spec["imagePullSecrets"] = [{"name": str(vllm_common_cfg["pullSecret"])}]

    pod_manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": namespace,
            "labels": {"app": app_label, "role": "llm-d-benchmark-data-access"},
        },
        "spec": pod_spec,
    }
    try:
        await _benchmark_kubectl_json(
            environment,
            "apply",
            "--filename=-",
            "--output=json",
            stdin=json.dumps(pod_manifest).encode(),
        )
    except RuntimeError as error:
        error_lower = str(error).lower()
        if not any(marker in error_lower for marker in ("immutable", "pod updates may not change", "invalid")):
            raise
        await _benchmark_kubectl_json(
            environment,
            "delete",
            "pod",
            pod_name,
            "--namespace",
            namespace,
            "--ignore-not-found=true",
            "--wait=true",
            "--output=json",
        )
        await _benchmark_kubectl_json(
            environment,
            "apply",
            "--filename=-",
            "--output=json",
            stdin=json.dumps(pod_manifest).encode(),
        )

    deadline = asyncio.get_running_loop().time() + max(1.0, float(wait_timeout))
    poll_interval = min(2.0, max(0.05, float(wait_timeout) / 10.0))
    while True:
        pod = await _benchmark_kubectl_json(environment, "get", "pod", pod_name, "-n", namespace, "-o", "json")
        status = pod.get("status") or {}
        conditions = status.get("conditions") or []
        if status.get("phase") == "Running" and any(
            isinstance(cond, dict) and cond.get("type") == "Ready" and cond.get("status") == "True"
            for cond in conditions
        ):
            return
        if status.get("phase") == "Failed":
            raise RuntimeError(f"Pod {pod_name} in namespace {namespace} entered Failed phase")
        if asyncio.get_running_loop().time() >= deadline:
            raise RuntimeError(f"Timed out waiting for Pod {pod_name} in namespace {namespace} to become Ready")
        await asyncio.sleep(poll_interval)


async def _cleanup_benchmark_storage(
    namespace: str,
    volume_name: str | None,
    environment: dict[str, str],
    *,
    cleanup_pvc_resources: bool = False,
) -> None:
    if cleanup_pvc_resources:
        try:
            safe_namespace = validate_namespace(namespace)
        except ValueError:
            safe_namespace = None
        if safe_namespace:
            with contextlib.suppress(json.JSONDecodeError, RuntimeError):
                await _benchmark_kubectl_json(
                    environment,
                    "delete",
                    "pod",
                    "access-to-harness-data-workload-pvc",
                    "--namespace",
                    safe_namespace,
                    "--ignore-not-found=true",
                    "--wait=false",
                    "--output=json",
                )
            with contextlib.suppress(json.JSONDecodeError, RuntimeError):
                await _benchmark_kubectl_json(
                    environment,
                    "delete",
                    "pvc",
                    "workload-pvc",
                    "--namespace",
                    safe_namespace,
                    "--ignore-not-found=true",
                    "--wait=false",
                    "--output=json",
                )
    if not volume_name:
        return
    if not cleanup_pvc_resources:
        with contextlib.suppress(json.JSONDecodeError, RuntimeError):
            await _benchmark_kubectl_json(
                environment,
                "delete",
                "pvc",
                "workload-pvc",
                "--namespace",
                namespace,
                "--ignore-not-found=true",
                "--wait=false",
                "--output=json",
            )
    with contextlib.suppress(json.JSONDecodeError, RuntimeError):
        await _benchmark_kubectl_json(
            environment,
            "delete",
            "persistentvolume",
            volume_name,
            "--ignore-not-found=true",
            "--wait=false",
            "--output=json",
        )


async def _stream_benchmark_process(
    process, run: dict, phase: str = "benchmark", *, namespace: str = "", environment: dict | None = None
) -> tuple[bytes, bytes]:
    """Drain both pipes while publishing bounded output and a liveness heartbeat."""
    tails = {"stdout": b"", "stderr": b""}
    output = _evaluation_output(run["id"]) if run.get("id") else None
    log_paths = {name: output / f"process.{name}.log" for name in tails} if output and output.is_dir() else {}
    for path in log_paths.values():
        if path.is_symlink():
            raise ValueError("evaluation process log must not be a symlink")
    run.update(phase=phase, phase_started_at=_now())
    run.setdefault("benchmark_started_at", run["phase_started_at"])

    async def drain(stream, name):
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            if name in log_paths:
                with log_paths[name].open("ab") as log:
                    log.write(chunk)
            run[f"{name}_truncated"] = bool(run.get(f"{name}_truncated")) or len(tails[name]) + len(chunk) > 32768
            tails[name] = (tails[name] + chunk)[-32768:]
            run[name] = tails[name].decode(errors="replace")
            run["last_log_at"] = _now()

    async def heartbeat():
        while True:
            run["heartbeat_at"] = _now()
            _save(run)
            await asyncio.sleep(2)

    beat = asyncio.create_task(heartbeat())
    streams = asyncio.gather(drain(process.stdout, "stdout"), drain(process.stderr, "stderr"), process.wait())
    watcher = asyncio.create_task(watch_harness(run, namespace, environment or {}, _save, _now)) if namespace else None
    try:
        pending = {streams, watcher} if watcher else {streams}
        done, _ = await asyncio.wait(
            pending, timeout=run.get("wait_timeout_seconds", 7200), return_when=asyncio.FIRST_COMPLETED
        )
        if not done:
            raise RuntimeError(
                f"Benchmark exceeded its configured execution timeout ({run.get('wait_timeout_seconds', 7200)}s) "
                f"during {phase}. Reduce the workload or select automatic/a longer timeout and retry."
            )
        if watcher and watcher in done:
            await watcher
        await streams
    except BaseException:
        run["process_logs_incomplete"] = True
        await _terminate_process_group(process)
        raise
    finally:
        for task in (beat, watcher, streams):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(task for task in (beat, watcher, streams) if task is not None), return_exceptions=True)
        _save(run)
    return tails["stdout"], tails["stderr"]


_EPP_INTERNAL_PORTS = frozenset({9002, 9090})
_DEFAULT_GAIE_PRESETS_CONFIG_YAML = "plugins: []\n"
_DEFAULT_GAIE_PRESETS_CONFIG_B64 = base64.b64encode(_DEFAULT_GAIE_PRESETS_CONFIG_YAML.encode("utf-8")).decode("ascii")
_STANDUP_CM_NAME = "llm-d-benchmark-standup-parameters"
_STANDUP_CM_MANAGED_LABEL = "lens.llm-d.ai/managed-standup-parameters"
_standup_configmap_refs: dict[tuple[str, str], int] = {}
_standup_configmap_lock = asyncio.Lock()


def _eval_k8s_env(environment: Mapping[str, str]) -> dict[str, str]:
    """Merge os.environ with caller environment without re-injecting stripped external proxies."""
    base = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    return {**base, **environment}


def _standup_ref_key(environment: Mapping[str, str], namespace: str) -> tuple[str, str]:
    target = (environment.get("KUBECONFIG") or environment.get("KUBERNETES_SERVICE_HOST") or "").strip()
    return target, namespace


def _has_k8s_cluster_target(environment: Mapping[str, str]) -> bool:
    """True only when an explicit kubeconfig file exists on disk or running in-cluster."""
    kc = (environment.get("KUBECONFIG") or "").strip()
    if kc and any(Path(part.strip()).is_file() for part in kc.split(os.pathsep) if part.strip()):
        return True
    return bool((environment.get("KUBERNETES_SERVICE_HOST") or "").strip())


async def _eval_k8s_json(arguments: list[str], environment: dict[str, str]) -> dict[str, Any] | None:
    """Execute a read-only kubectl JSON query via SDK with process.spawn fallback."""
    if not _has_k8s_cluster_target(environment):
        return None
    from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled

    if sdk_enabled():
        try:
            result = await execute_sdk_command(
                ["kubectl", *arguments, "-o", "json"],
                kubeconfig=environment.get("KUBECONFIG") or None,
                timeout=5,
            )
        except Exception:  # noqa: BLE001
            logger.debug("SDK k8s query failed for %s", arguments, exc_info=True)
            return None
        if result is not None:
            if result.returncode != 0:
                return None
            try:
                parsed = json.loads(result.stdout)
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    try:
        proc = await _process_spawn(
            ["kubectl", *arguments, "-o", "json"],
            env=_eval_k8s_env(environment),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (CommandNotFoundError, OSError):
        return None
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(OSError):
            await proc.wait()
        return None
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(stdout)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


async def _eval_k8s_apply(manifest: dict[str, Any], environment: dict[str, str]) -> bool:
    """Apply a namespace-scoped manifest via SDK/client-side apply."""
    if not _has_k8s_cluster_target(environment):
        return False
    payload = json.dumps(manifest).encode("utf-8")
    from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled, sdk_writes_enabled

    if sdk_enabled():
        try:
            result = await execute_sdk_command(
                ["kubectl", "apply", "--filename=-", "--output=json"],
                kubeconfig=environment.get("KUBECONFIG") or None,
                timeout=10,
                stdin_data=payload,
                allow_writes=sdk_writes_enabled(),
            )
        except Exception:  # noqa: BLE001
            logger.debug("SDK k8s apply failed", exc_info=True)
            return False
        if result is not None:
            return result.returncode == 0
    try:
        proc = await _process_spawn(
            ["kubectl", "apply", "--filename=-", "--output=json"],
            env=_eval_k8s_env(environment),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (CommandNotFoundError, OSError):
        return False
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(payload), timeout=10)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(OSError):
            await proc.wait()
        return False
    if proc.returncode != 0:
        logger.debug("kubectl apply failed: %s", _redact_benchmark_error(stderr.decode(errors="replace").strip()))
        return False
    return True


async def _eval_k8s_delete(resource: str, name: str, namespace: str, environment: dict[str, str]) -> bool:
    """Delete a namespace-scoped resource safely via SDK with process.spawn fallback."""
    if not _has_k8s_cluster_target(environment):
        return False
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        return False
    if not _is_valid_k8s_subdomain(name):
        return False
    argv = ["kubectl", "delete", resource, name, "-n", safe_ns, "--ignore-not-found=true"]
    from llm_d_lens.infrastructure.kubernetes.commands import execute_sdk_command, sdk_enabled, sdk_writes_enabled

    if sdk_enabled():
        try:
            result = await execute_sdk_command(
                argv,
                kubeconfig=environment.get("KUBECONFIG") or None,
                timeout=10,
                allow_writes=sdk_writes_enabled(),
            )
        except Exception:  # noqa: BLE001
            logger.debug("SDK k8s delete failed for %s/%s", resource, name, exc_info=True)
            return False
        if result is not None:
            return result.returncode == 0
    try:
        proc = await _process_spawn(
            argv,
            env=_eval_k8s_env(environment),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (CommandNotFoundError, OSError):
        return False
    try:
        await asyncio.wait_for(proc.communicate(), timeout=10)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(OSError):
            await proc.wait()
        return False
    return proc.returncode == 0


def _parse_in_cluster_service_url(url: str, default_ns: str) -> tuple[str, str, int] | None:
    """Extract (service_name, namespace, port) from *.svc / *.svc.cluster.local URLs."""
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    parts = parsed.hostname.rstrip(".").lower().split(".")
    if (len(parts) == 5 and parts[2:] == ["svc", "cluster", "local"]) or (len(parts) == 3 and parts[2] == "svc"):
        svc_name, ns = parts[0], parts[1]
    else:
        return None
    resolved_ns = ns or default_ns
    try:
        safe_ns = validate_namespace(resolved_ns)
    except ValueError:
        return None
    if not _is_valid_k8s_subdomain(svc_name):
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return svc_name, safe_ns, port


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").rstrip(".").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _selector_matches(selector: Mapping[str, Any], labels: Mapping[str, Any]) -> bool:
    return bool(selector) and all(labels.get(k) == v for k, v in selector.items())


def _is_pod_ready_and_running(pod: Mapping[str, Any]) -> bool:
    metadata = pod.get("metadata") or {}
    if metadata.get("deletionTimestamp"):
        return False
    status = pod.get("status") or {}
    if status.get("phase") != "Running":
        return False
    conditions = status.get("conditions")
    if isinstance(conditions, list):
        ready_conds = [c for c in conditions if isinstance(c, dict) and c.get("type") == "Ready"]
        if ready_conds:
            return any(c.get("status") == "True" for c in ready_conds)
    container_statuses = status.get("containerStatuses")
    if isinstance(container_statuses, list) and container_statuses:
        return any(isinstance(cs, dict) and cs.get("ready") is True for cs in container_statuses)
    return True


def _deployment_available(dep: Mapping[str, Any]) -> bool:
    status = dep.get("status")
    if isinstance(status, Mapping):
        if "availableReplicas" in status:
            return int(status.get("availableReplicas") or 0) > 0
        if "readyReplicas" in status:
            return int(status.get("readyReplicas") or 0) > 0
    replicas = (dep.get("spec") or {}).get("replicas")
    return replicas is None or int(replicas) > 0


def _workload_pod_spec(workload: Mapping[str, Any]) -> dict[str, Any]:
    spec = workload.get("spec") or {}
    template = spec.get("template")
    if isinstance(template, Mapping):
        pod_spec = template.get("spec")
        return dict(pod_spec) if isinstance(pod_spec, Mapping) else {}
    return dict(spec) if isinstance(spec, Mapping) else {}


def _workload_name(workload: Mapping[str, Any]) -> str:
    return str(((workload.get("metadata") or {}).get("name")) or "")


def _is_epp_container(container: Mapping[str, Any]) -> bool:
    if container.get("name") == "epp":
        return True
    tokens = [str(x) for x in [*(container.get("command") or []), *(container.get("args") or [])]]
    return any(tok.startswith(("--pool-name", "--grpc-health-port")) for tok in tokens)


def _is_envoy_proxy_container(container: Mapping[str, Any]) -> bool:
    name = str(container.get("name") or "").lower()
    image = str(container.get("image") or "").lower()
    return (
        name in {"envoy-proxy", "envoy", "agentgateway"}
        or "envoy" in name
        or "agentgateway" in name
        or "envoy" in image
    )


def _infer_modelserver_port(container: Mapping[str, Any], workload_name: str) -> int:
    """Infer modelserver serving port from --port (via manifest_facts) or raw tokens, defaulting to 8000."""
    try:
        tokens = _invocation_tokens(dict(container), workload_name)
        port_raw = _option(tokens, {"--port"}, workload_name)
        if port_raw is not None:
            return int(port_raw)
    except (ValueError, TypeError):
        raw_tokens = [str(x) for x in [*(container.get("command") or []), *(container.get("args") or [])]]
        for idx, tok in enumerate(raw_tokens):
            name, sep, attached = tok.partition("=")
            if name == "--port":
                candidate = attached if sep else (raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else "")
                if candidate.isdigit():
                    return int(candidate)
    return 8000


def _container_tcp_ports(container: Mapping[str, Any], workload_name: str) -> tuple[set[int], dict[str, int]]:
    numeric: set[int] = set()
    named: dict[str, int] = {}
    ports = container.get("ports")
    if isinstance(ports, list) and ports:
        for entry in ports:
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("protocol") or "TCP").upper() != "TCP":
                continue
            cport = entry.get("containerPort")
            if cport is None:
                continue
            port_num = int(cport)
            numeric.add(port_num)
            if entry.get("name"):
                named[str(entry["name"])] = port_num
        return numeric, named
    if container.get("name") in {"modelserver", "model-server"}:
        inferred = _infer_modelserver_port(container, workload_name)
        numeric.add(inferred)
    return numeric, named


def _resolve_service_port_target(
    svc_port: Mapping[str, Any],
    containers: list[dict[str, Any]],
    workload_name: str,
) -> int | None:
    """Match ServicePort.targetPort (defaulting to port, supporting named targetPort) against containers."""
    if str(svc_port.get("protocol") or "TCP").upper() != "TCP":
        return None
    raw_port = svc_port.get("port")
    if raw_port is None:
        return None
    port_num = int(raw_port)
    target = svc_port.get("targetPort")
    if target is None:
        target = port_num
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        numeric, named = _container_tcp_ports(container, workload_name)
        if isinstance(target, int) or (isinstance(target, str) and target.isdigit()):
            tp_num = int(target)
            if tp_num in _EPP_INTERNAL_PORTS:
                continue
            if tp_num in numeric:
                return tp_num
        elif isinstance(target, str) and target in named:
            tp_num = named[target]
            if tp_num not in _EPP_INTERNAL_PORTS:
                return tp_num
    return None


def _detect_envoy_epp_mismatch(deployment: Mapping[str, Any], envoy_yaml: str) -> str | None:
    """Detect TLS vs plaintext mismatches between Envoy's ext_proc cluster and the EPP container."""
    pod_spec = _workload_pod_spec(deployment)
    containers = [c for c in (pod_spec.get("containers") or []) if isinstance(c, Mapping)]
    epp_container = next((c for c in containers if _is_epp_container(c)), None)
    if epp_container is None:
        return None
    tokens = [str(x) for x in [*(epp_container.get("command") or []), *(epp_container.get("args") or [])]]
    secure_serving: bool | None = None
    for idx, token in enumerate(tokens):
        lower = token.lower()
        if lower in {"--secure-serving=false", "--secure-serving=0"}:
            secure_serving = False
        elif lower in {"--secure-serving=true", "--secure-serving=1"}:
            secure_serving = True
        elif lower == "--secure-serving" and idx + 1 < len(tokens):
            val = tokens[idx + 1].lower()
            if val in {"false", "0"}:
                secure_serving = False
            elif val in {"true", "1"}:
                secure_serving = True
    epp_plaintext = secure_serving is False

    try:
        envoy_doc = yaml.safe_load(envoy_yaml)
    except yaml.YAMLError:
        return None
    if not isinstance(envoy_doc, Mapping):
        return None
    clusters = (envoy_doc.get("static_resources") or {}).get("clusters") or []
    ext_proc = next((c for c in clusters if isinstance(c, Mapping) and c.get("name") == "ext_proc"), None)
    if ext_proc is None:
        return None
    transport_socket = ext_proc.get("transport_socket")
    health_checks = ext_proc.get("health_checks") or []
    envoy_uses_tls = (
        isinstance(transport_socket, Mapping) and transport_socket.get("name") == "envoy.transport_sockets.tls"
    ) or any(isinstance(hc, Mapping) and "tls_options" in hc for hc in health_checks)
    if epp_plaintext and envoy_uses_tls:
        return "envoy_ext_proc_tls_mismatch_epp_plaintext"
    if not epp_plaintext and not envoy_uses_tls:
        return "envoy_ext_proc_plaintext_mismatch_epp_tls"
    return None


def _envoy_configmap_names(workload: Mapping[str, Any]) -> list[str]:
    pod_spec = _workload_pod_spec(workload)
    cm_by_vol = {
        str(v["name"]): str(v["configMap"]["name"])
        for v in (pod_spec.get("volumes") or [])
        if isinstance(v, Mapping)
        and v.get("name")
        and isinstance(v.get("configMap"), Mapping)
        and v["configMap"].get("name")
    }
    names: list[str] = []
    for container in pod_spec.get("containers") or []:
        if not isinstance(container, Mapping) or not _is_envoy_proxy_container(container):
            continue
        for vm in container.get("volumeMounts") or []:
            if isinstance(vm, Mapping) and vm.get("name") in cm_by_vol:
                cm_name = cm_by_vol[str(vm["name"])]
                if _is_valid_k8s_subdomain(cm_name) and cm_name not in names:
                    names.append(cm_name)
    return names


async def _check_target_service_health(
    target_svc_name: str,
    target_port: int,
    services: list[dict[str, Any]],
    deployments: list[dict[str, Any]],
    get_cm_fn: Callable[[str], Any] | None = None,
    *,
    pods: list[dict[str, Any]] | None = None,
) -> str | None:
    """Verify Service existence, port mapping, backing readiness, listening targetPort, and Envoy/EPP TLS parity."""
    target_svc = next((s for s in services if _workload_name(s) == target_svc_name), None)
    if target_svc is None:
        return "service_not_found"
    svc_spec = target_svc.get("spec") or {}
    svc_ports = [p for p in (svc_spec.get("ports") or []) if isinstance(p, Mapping)]
    matching_port = next(
        (
            p
            for p in svc_ports
            if p.get("port") is not None
            and int(p["port"]) == target_port
            and str(p.get("protocol") or "TCP").upper() == "TCP"
        ),
        None,
    )
    if matching_port is None:
        return "service_port_not_found"

    selector = svc_spec.get("selector") or {}
    if not isinstance(selector, Mapping) or not selector:
        return None

    matching_deps = [
        dep
        for dep in deployments
        if _selector_matches(
            selector, ((dep.get("spec") or {}).get("template") or {}).get("metadata", {}).get("labels") or {}
        )
    ]
    matching_pods = [
        pod for pod in (pods or []) if _selector_matches(selector, (pod.get("metadata") or {}).get("labels") or {})
    ]
    ready_pods = [pod for pod in matching_pods if _is_pod_ready_and_running(pod)]

    if matching_deps:
        if not any(_deployment_available(dep) for dep in matching_deps):
            return "backing_deployment_unavailable"
        active_workloads: list[dict[str, Any]] = [dep for dep in matching_deps if _deployment_available(dep)]
    else:
        if not ready_pods:
            return "backing_deployment_unavailable"
        active_workloads = ready_pods

    port_listening = any(
        _resolve_service_port_target(
            matching_port,
            _workload_pod_spec(w).get("containers") or [],
            _workload_name(w),
        )
        is not None
        for w in active_workloads
    )
    if not port_listening:
        return "proxy_target_port_not_listening"

    if get_cm_fn is not None:
        for workload in active_workloads:
            containers = [c for c in (_workload_pod_spec(workload).get("containers") or []) if isinstance(c, Mapping)]
            if not any(_is_epp_container(c) for c in containers):
                continue
            for cm_name in _envoy_configmap_names(workload):
                cm = get_cm_fn(cm_name)
                if inspect.isawaitable(cm):
                    cm = await cm
                if not isinstance(cm, Mapping):
                    continue
                data = cm.get("data") or {}
                envoy_yaml = data.get("envoy.yaml")
                if not isinstance(envoy_yaml, str):
                    envoy_yaml = next(
                        (v for v in data.values() if isinstance(v, str) and "ext_proc" in v),
                        None,
                    )
                if isinstance(envoy_yaml, str):
                    mismatch = _detect_envoy_epp_mismatch(workload, envoy_yaml)
                    if mismatch:
                        return mismatch
    return None


def _discover_namespace_inference_endpoints(
    services: list[dict[str, Any]],
    deployments: list[dict[str, Any]],
    namespace: str,
    *,
    pods: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str | None]:
    """Discover (router_url, direct_modelserver_url) in namespace from Services/Deployments/Pods."""
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        return None, None
    router_candidates: list[tuple[tuple[int, int, str], str]] = []
    direct_candidates: list[tuple[tuple[int, int, int, str], str]] = []

    for svc in services:
        svc_name = _workload_name(svc)
        if not svc_name or not _is_valid_k8s_subdomain(svc_name):
            continue
        svc_spec = svc.get("spec") or {}
        selector = svc_spec.get("selector") or {}
        if not isinstance(selector, Mapping) or not selector:
            continue
        matching_deps = [
            dep
            for dep in deployments
            if _selector_matches(
                selector, ((dep.get("spec") or {}).get("template") or {}).get("metadata", {}).get("labels") or {}
            )
        ]
        if matching_deps:
            available_workloads: list[dict[str, Any]] = [d for d in matching_deps if _deployment_available(d)]
        else:
            available_workloads = [
                p
                for p in (pods or [])
                if _selector_matches(selector, (p.get("metadata") or {}).get("labels") or {})
                and _is_pod_ready_and_running(p)
            ]
        if not available_workloads:
            continue

        is_headless = svc_spec.get("clusterIP") == "None"
        svc_ports = [p for p in (svc_spec.get("ports") or []) if isinstance(p, Mapping)]

        for workload in available_workloads:
            w_name = _workload_name(workload)
            containers = [c for c in (_workload_pod_spec(workload).get("containers") or []) if isinstance(c, Mapping)]
            proxy_containers = [c for c in containers if _is_envoy_proxy_container(c)]
            model_containers = [c for c in containers if c.get("name") in {"modelserver", "model-server"}]

            for sp in svc_ports:
                if sp.get("port") is None:
                    continue
                port_num = int(sp["port"])
                if port_num in _EPP_INTERNAL_PORTS:
                    continue
                protocol = "https" if port_num == 443 or str(sp.get("name") or "").lower() == "https" else "http"
                url = f"{protocol}://{svc_name}.{safe_ns}.svc.cluster.local:{port_num}"
                if proxy_containers and _resolve_service_port_target(sp, proxy_containers, w_name) is not None:
                    port_rank = 0 if port_num in {80, 8080} else 1
                    router_candidates.append(((1 if is_headless else 0, port_rank, svc_name), url))
                if model_containers and _resolve_service_port_target(sp, model_containers, w_name) is not None:
                    name_lower = svc_name.lower()
                    name_rank = (
                        0
                        if name_lower.endswith(("-baseline", "-model-servers", "-modelserver"))
                        else 1
                        if ("modelserver" in name_lower or "model-server" in name_lower)
                        else 2
                    )
                    port_rank = 0 if port_num == 8000 else 1
                    direct_candidates.append(((1 if is_headless else 0, name_rank, port_rank, svc_name), url))

    router_candidates.sort(key=lambda item: item[0])
    direct_candidates.sort(key=lambda item: item[0])
    return (
        router_candidates[0][1] if router_candidates else None,
        direct_candidates[0][1] if direct_candidates else None,
    )


async def _fetch_namespace_resources(
    namespace: str,
    environment: dict[str, str],
    cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Fetch services, deployments, and pods once per namespace, caching on the shared dict."""
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        return [], [], [], False
    if cache is not None and safe_ns in cache:
        entry = cache[safe_ns]
        return entry["services"], entry["deployments"], entry["pods"], entry["ok"]
    services_doc, deployments_doc, pods_doc = await asyncio.gather(
        _eval_k8s_json(["get", "services", "-n", safe_ns], environment),
        _eval_k8s_json(["get", "deployments", "-n", safe_ns], environment),
        _eval_k8s_json(["get", "pods", "-n", safe_ns], environment),
    )
    ok = services_doc is not None and (deployments_doc is not None or pods_doc is not None)
    services = list((services_doc or {}).get("items") or [])
    deployments = list((deployments_doc or {}).get("items") or [])
    pods = list((pods_doc or {}).get("items") or [])
    if cache is not None:
        cache[safe_ns] = {"services": services, "deployments": deployments, "pods": pods, "ok": ok}
    return services, deployments, pods, ok


async def _resolve_benchmark_endpoint(
    run: dict[str, Any],
    execution: Any,
    environment: dict[str, str],
    *,
    namespace_cache: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Resolve the in-cluster benchmark endpoint with proxy preflight and fallback."""
    endpoint_url = execution.endpoint.url
    baseline_url = getattr(execution.endpoint, "baseline_url", None)
    namespace = execution.namespace or "default"

    if run.get("use_baseline_endpoint"):
        if not baseline_url:
            raise ValueError(
                "this Guide deployment does not expose a kubernetes-service baseline endpoint for comparison"
            )
        return baseline_url

    if run.get("model_service_group_id") or deployment_uses_shared_gateway(execution):
        # An "existing endpoint" run always targets a published Model Service:
        # its HTTPRoute reaches the InferencePool directly, regardless of what
        # data plane the underlying deployment happened to resolve at deploy
        # time. Design Configuration runs (no model_service_group_id) fall back
        # to the deployment's recorded data plane.
        cluster_id = (execution.provenance or {}).get("cluster_server_id")
        if cluster_id:
            from llm_d_lens.model_service.gateway_ops import GatewayOpsService  # noqa: PLC0415

            blocker = await GatewayOpsService().traffic_blocker(cluster_id)
            if blocker is not None and blocker.get("code") == "authz_repair_required":
                handoff = blocker.get("handoff")
                if isinstance(handoff, Mapping):
                    filename = str(handoff.get("filename") or "")
                    instructions = str(handoff.get("instructions") or "")
                else:
                    filename = str(getattr(handoff, "filename", "") or "")
                    instructions = str(getattr(handoff, "instructions", "") or "")
                detail = f"{blocker.get('reason')} Run {filename}.".strip()
                if instructions:
                    detail = f"{detail} {instructions}".strip()
                raise ValueError(detail)
        gateway_endpoint = await _cluster_gateway_endpoint(cluster_id)
        if gateway_endpoint:
            return gateway_endpoint
        return endpoint_url

    is_loopback = bool(endpoint_url and _is_loopback_url(endpoint_url))
    parsed_svc = _parse_in_cluster_service_url(endpoint_url, namespace) if endpoint_url and not is_loopback else None
    if not is_loopback and parsed_svc is None:
        return endpoint_url

    target_ns = parsed_svc[1] if parsed_svc is not None else namespace
    services, deployments, pods, k8s_ok = await _fetch_namespace_resources(target_ns, environment, namespace_cache)

    if not k8s_ok:
        if is_loopback:
            return baseline_url or f"http://optimized-baseline-epp.{namespace}.svc:80"
        return endpoint_url

    cm_cache: dict[str, dict[str, Any] | None] = {}

    async def get_cm(cm_name: str) -> dict[str, Any] | None:
        if not _is_valid_k8s_subdomain(cm_name):
            return None
        if cm_name not in cm_cache:
            cm_cache[cm_name] = await _eval_k8s_json(["get", "configmap", cm_name, "-n", target_ns], environment)
        return cm_cache[cm_name]

    async def _healthy_baseline() -> str | None:
        if not baseline_url:
            return None
        parsed_base = _parse_in_cluster_service_url(baseline_url, target_ns)
        if parsed_base is None:
            return baseline_url
        b_svc, b_ns, b_port = parsed_base
        if b_ns != target_ns:
            return baseline_url
        reason = await _check_target_service_health(b_svc, b_port, services, deployments, get_cm, pods=pods)
        return baseline_url if reason is None else None

    router_url, direct_url = _discover_namespace_inference_endpoints(services, deployments, target_ns, pods=pods)

    if is_loopback:
        router_reason = "no_healthy_router_service"
        if router_url:
            parsed_router = _parse_in_cluster_service_url(router_url, target_ns)
            if parsed_router is not None:
                router_reason = (
                    await _check_target_service_health(
                        parsed_router[0], parsed_router[2], services, deployments, get_cm, pods=pods
                    )
                    or ""
                )
                if not router_reason:
                    return router_url
        fallback = await _healthy_baseline() or direct_url
        if fallback:
            logger.warning(
                "Loopback endpoint %s fell back to %s (reason=%s)",
                endpoint_url,
                fallback,
                router_reason or "router_unhealthy",
            )
            run["endpoint_fallback"] = {
                "original_endpoint": endpoint_url,
                "resolved_endpoint": fallback,
                "reason": router_reason or "router_unhealthy",
            }
            return fallback
        return baseline_url or f"http://optimized-baseline-epp.{namespace}.svc:80"

    assert parsed_svc is not None
    target_svc, _, target_port = parsed_svc
    reason = await _check_target_service_health(target_svc, target_port, services, deployments, get_cm, pods=pods)
    if reason is None:
        return endpoint_url

    fallback = await _healthy_baseline() or direct_url
    if fallback and fallback != endpoint_url:
        logger.warning(
            "Target service %s:%s failed preflight (%s); falling back to %s",
            target_svc,
            target_port,
            reason,
            fallback,
        )
        run["endpoint_fallback"] = {
            "original_endpoint": endpoint_url,
            "resolved_endpoint": fallback,
            "reason": reason,
        }
        return fallback
    logger.warning(
        "Target service %s:%s failed preflight (%s) with no healthy direct fallback; keeping %s",
        target_svc,
        target_port,
        reason,
        endpoint_url,
    )
    return endpoint_url


def _profile_from_namespace_workloads(
    deployments: list[dict[str, Any]],
    pods: list[dict[str, Any]],
    claim_templates: list[dict[str, Any]] | None = None,
) -> Any | None:
    """Resolve HardwareProfile from namespace workloads/claims without node access."""
    profiles = list(all_profiles())
    for item in [*(pods or []), *(deployments or [])]:
        pod_spec = _workload_pod_spec(item)
        for claim in pod_spec.get("resourceClaims") or []:
            if not isinstance(claim, Mapping):
                continue
            dc = str(claim.get("deviceClassName") or "")
            if dc and (profile := resolve_by_device_class(dc)):
                return profile
        for container in pod_spec.get("containers") or []:
            if not isinstance(container, Mapping):
                continue
            resources = container.get("resources") or {}
            for section in ("limits", "requests"):
                for res_key in resources.get(section) or {}:
                    profile = resolve_by_resource(str(res_key))
                    if profile and not any(str(res_key).endswith(s) for s in profile.monitor_resource_suffixes):
                        return profile
    for tmpl in claim_templates or []:
        devices = ((tmpl.get("spec") or {}).get("spec") or {}).get("devices") or {}
        for req in devices.get("requests") or []:
            if not isinstance(req, Mapping):
                continue
            dc = str(req.get("deviceClassName") or ((req.get("exactly") or {}).get("deviceClassName")) or "")
            if dc and (profile := resolve_by_device_class(dc)):
                return profile
    for item in [*(pods or []), *(deployments or [])]:
        pod_spec = _workload_pod_spec(item)
        for container in pod_spec.get("containers") or []:
            if not isinstance(container, Mapping):
                continue
            image = str(container.get("image") or "")
            if not image:
                continue
            no_digest = image.split("@", 1)[0]
            repo = no_digest.rsplit(":", 1)[0] if ":" in no_digest.rsplit("/", 1)[-1] else no_digest
            for profile in profiles:
                if repo in profile.deployment.managed_image_repositories:
                    return profile
    return None


async def _resolve_standup_accelerator_model(
    selected_hardware: Any | None,
    *,
    cluster_id: str | None,
    namespace: str,
    environment: dict[str, str],
    deployments: list[dict[str, Any]],
    pods: list[dict[str, Any]],
) -> str:
    """Resolve concrete accelerator_model purely from hardware profile telemetry/metadata (zero list_node)."""
    profile = selected_hardware
    if profile is None:
        profile = _profile_from_namespace_workloads(deployments, pods)
        if profile is None and _has_k8s_cluster_target(environment):
            try:
                safe_ns = validate_namespace(namespace)
            except ValueError:
                safe_ns = ""
            if safe_ns:
                rcts = await _eval_k8s_json(["get", "resourceclaimtemplates", "-n", safe_ns], environment)
                profile = _profile_from_namespace_workloads(deployments, pods, list((rcts or {}).get("items") or []))

    telemetry = getattr(profile, "telemetry", None) if profile is not None else None
    if profile is not None and telemetry is not None and cluster_id:
        model_label_keys = list(
            dict.fromkeys(
                key
                for key in (
                    (telemetry.label_schema or {}).get("model"),
                    (telemetry.label_schema or {}).get("name"),
                )
                if key
            )
        )
        node_label_keys = list(
            dict.fromkeys(
                str(key)
                for key in [
                    *((telemetry.allocation or {}).get("node_labels") or ()),
                    (telemetry.label_schema or {}).get("node") or "",
                ]
                if key
            )
        )
        expr: str | None = (telemetry.device_metrics or {}).get("device_info") or (telemetry.device_metrics or {}).get(
            "gpu_info"
        )
        if not expr:
            for source in (telemetry.device_metric_sources or {}).values():
                if getattr(source, "metric", ""):
                    expr = f"{source.metric}{_selector(source.match)}"
                    break

        if expr and model_label_keys:
            model_nodes = {
                str((pod.get("spec") or {}).get("nodeName") or "").strip()
                for pod in pods
                if (pod.get("spec") or {}).get("nodeName")
                and any(
                    isinstance(c, Mapping) and c.get("name") == "modelserver"
                    for c in ((pod.get("spec") or {}).get("containers") or [])
                )
            }
            if not model_nodes:
                model_nodes = {
                    str((pod.get("spec") or {}).get("nodeName") or "").strip()
                    for pod in pods
                    if (pod.get("spec") or {}).get("nodeName")
                }
            try:
                endpoint = await resolve_prometheus_endpoint(cluster_id, allow_port_forward=True)
                if endpoint is not None:
                    async with create_prometheus_client(endpoint, timeout=5.0) as client:
                        rows = await query_vector(client, expr)
                    fallback_model: str | None = None
                    for entry in rows:
                        if _prom_sample_float(entry) is None:
                            continue
                        metric = entry.get("metric") or {}
                        model_val = next(
                            (str(metric.get(k)).strip() for k in model_label_keys if metric.get(k)),
                            "",
                        )
                        if not model_val:
                            continue
                        if model_nodes and any(
                            str(metric.get(nk) or "").strip() in model_nodes for nk in node_label_keys
                        ):
                            return model_val
                        if fallback_model is None:
                            fallback_model = model_val
                    if fallback_model:
                        return fallback_model
            except Exception:  # noqa: BLE001
                logger.debug("Prometheus accelerator model lookup failed for %s", profile.id, exc_info=True)

    if profile is not None:
        return str(profile.display_name or profile.id or "unknown")
    return "unknown"


def _extract_parallelism_from_container(
    container: Mapping[str, Any],
    workload_name: str,
) -> tuple[int | None, int | None, int | None]:
    tp: int | None = None
    dp: int | None = None
    dp_local: int | None = None
    try:
        tokens = _invocation_tokens(dict(container), workload_name)
    except ValueError:
        tokens = [str(x) for x in [*(container.get("command") or []), *(container.get("args") or [])]]
    for names, target in (
        ({"--tensor-parallel-size", "-tp"}, "tp"),
        ({"--data-parallel-size", "-dp"}, "dp"),
        ({"--data-parallel-size-local"}, "dp_local"),
    ):
        try:
            raw = _option(tokens, names, workload_name)
        except ValueError:
            raw = None
        if raw is not None and str(raw).isdigit():
            val = int(raw)
            if target == "tp":
                tp = val
            elif target == "dp":
                dp = val
            else:
                dp_local = val
    return tp, dp, dp_local


def _build_standup_parameters_data(
    execution: Any,
    *,
    model_name: str,
    namespace: str,
    accelerator_model: str,
    deployments: list[dict[str, Any]],
    gateway_class: str = "",
) -> dict[str, str]:
    """Build strictly stringified ConfigMap data keys consumed by native_to_br0_2._ev_dict_from_params."""
    counts = {
        "decode": {"replicas": 1, "tensor": 1, "data": 1, "data_local": 1, "workers": 1},
        "prefill": {"replicas": 0, "tensor": 1, "data": 1, "data_local": 1, "workers": 1},
    }
    multinode_enabled = False
    found_structured = False
    found_manifest = False

    for artifact in getattr(execution, "configuration_artifacts", None) or ():
        try:
            content = json.loads(artifact.content or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(content, Mapping):
            continue
        for role_key, cfg in (
            ("decode", content.get("decode") or content.get("serving")),
            ("prefill", content.get("prefill")),
        ):
            if not isinstance(cfg, Mapping) or not cfg:
                continue
            found_structured = True
            if cfg.get("replicaCount") is not None:
                counts[role_key]["replicas"] = int(cfg["replicaCount"])
            if cfg.get("tensorParallelSize") is not None:
                counts[role_key]["tensor"] = int(cfg["tensorParallelSize"])
            if cfg.get("dataParallelSize") is not None:
                counts[role_key]["data"] = int(cfg["dataParallelSize"])
            if cfg.get("dataLocalParallelSize") is not None:
                counts[role_key]["data_local"] = int(cfg["dataLocalParallelSize"])
            workers = cfg.get("workerCount") or cfg.get("workers")
            if workers is not None:
                counts[role_key]["workers"] = int(workers)
            if cfg.get("multinode"):
                multinode_enabled = True
        if content.get("multinodeEnabled") or content.get("multinode"):
            multinode_enabled = True

        manifest_text = ((content.get("officialGuide") or {}).get("renderedManifest")) or ""
        if isinstance(manifest_text, str) and manifest_text.strip():
            try:
                docs = [d for d in yaml.safe_load_all(manifest_text) if isinstance(d, dict)]
            except yaml.YAMLError:
                docs = []
            for workload in workload_roles(docs):
                containers = workload["pod"].get("containers") or []
                ms = next((c for c in containers if isinstance(c, Mapping) and c.get("name") == "modelserver"), None)
                if ms is None:
                    continue
                found_manifest = True
                role_key = "prefill" if workload.get("role") == "prefill" else "decode"
                if not found_structured and workload.get("replicas") is not None:
                    counts[role_key]["replicas"] = int(workload["replicas"])
                tp, dp, dp_local = _extract_parallelism_from_container(ms, str(workload.get("name") or role_key))
                if tp is not None and not found_structured:
                    counts[role_key]["tensor"] = tp
                if dp is not None and not found_structured:
                    counts[role_key]["data"] = dp
                if dp_local is not None and not found_structured:
                    counts[role_key]["data_local"] = dp_local
                slices = int(workload.get("slices") or 1)
                lws_size = int(((workload.get("spec") or {}).get("leaderWorkerTemplate") or {}).get("size") or 1)
                if workload.get("kind") in {"LeaderWorkerSet", "DisaggregatedSet"} and (slices > 1 or lws_size > 1):
                    multinode_enabled = True
                    counts[role_key]["workers"] = max(counts[role_key]["workers"], lws_size)

    if not found_structured and not found_manifest:
        for dep in deployments:
            pod_spec = _workload_pod_spec(dep)
            containers = pod_spec.get("containers") or []
            ms = next((c for c in containers if isinstance(c, Mapping) and c.get("name") == "modelserver"), None)
            if ms is None:
                continue
            labels = (dep.get("metadata") or {}).get("labels") or {}
            dep_name = _workload_name(dep)
            role_key = (
                "prefill" if labels.get("llm-d.ai/role") == "prefill" or "prefill" in dep_name.lower() else "decode"
            )
            replicas = (dep.get("spec") or {}).get("replicas")
            if replicas is not None:
                counts[role_key]["replicas"] = int(replicas)
            tp, dp, dp_local = _extract_parallelism_from_container(ms, dep_name or role_key)
            if tp is not None:
                counts[role_key]["tensor"] = tp
            if dp is not None:
                counts[role_key]["data"] = dp
            if dp_local is not None:
                counts[role_key]["data_local"] = dp_local

    return {
        "model_name": str(model_name or ""),
        "namespace": str(namespace or "default"),
        "accelerator_model": str(accelerator_model or "unknown"),
        "decode_replicas": str(counts["decode"]["replicas"]),
        "prefill_replicas": str(counts["prefill"]["replicas"]),
        "decode_tensor_parallelism": str(counts["decode"]["tensor"]),
        "decode_data_parallelism": str(counts["decode"]["data"]),
        "decode_data_local_parallelism": str(counts["decode"]["data_local"]),
        "decode_workers_parallelism": str(counts["decode"]["workers"]),
        "prefill_tensor_parallelism": str(counts["prefill"]["tensor"]),
        "prefill_data_parallelism": str(counts["prefill"]["data"]),
        "prefill_data_local_parallelism": str(counts["prefill"]["data_local"]),
        "prefill_workers_parallelism": str(counts["prefill"]["workers"]),
        "gateway_class": str(gateway_class or ""),
        "multinode_enabled": "true" if multinode_enabled else "false",
    }


async def _prepare_standup_parameters_configmap(
    run: dict[str, Any],
    execution: Any,
    *,
    model_name: str,
    namespace: str,
    environment: dict[str, str],
    selected_hardware: Any | None,
    cluster_id: str | None,
    deployments: list[dict[str, Any]],
    pods: list[dict[str, Any]],
) -> bool:
    """Create or refcount managed ConfigMap/llm-d-benchmark-standup-parameters, preserving user ConfigMaps."""
    del run
    if not _has_k8s_cluster_target(environment):
        return False
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        return False
    ref_key = _standup_ref_key(environment, safe_ns)
    try:
        async with _standup_configmap_lock:
            existing = await _eval_k8s_json(["get", "configmap", _STANDUP_CM_NAME, "-n", safe_ns], environment)
            if existing is not None:
                labels = (existing.get("metadata") or {}).get("labels") or {}
                if labels.get(_STANDUP_CM_MANAGED_LABEL) != "true":
                    return False
                if _standup_configmap_refs.get(ref_key, 0) > 0:
                    _standup_configmap_refs[ref_key] += 1
                    return True

            accelerator_model = await _resolve_standup_accelerator_model(
                selected_hardware,
                cluster_id=cluster_id,
                namespace=safe_ns,
                environment=environment,
                deployments=deployments,
                pods=pods,
            )
            data = _build_standup_parameters_data(
                execution,
                model_name=model_name,
                namespace=safe_ns,
                accelerator_model=accelerator_model,
                deployments=deployments,
            )
            manifest = {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": _STANDUP_CM_NAME,
                    "namespace": safe_ns,
                    "labels": {_STANDUP_CM_MANAGED_LABEL: "true"},
                },
                "data": {str(k): str(v) for k, v in data.items() if v is not None},
            }
            if not await _eval_k8s_apply(manifest, environment):
                return False
            _standup_configmap_refs[ref_key] = _standup_configmap_refs.get(ref_key, 0) + 1
            return True
    except Exception:  # noqa: BLE001
        logger.warning("Best-effort standup-parameters ConfigMap preparation failed in %s", namespace, exc_info=True)
        return False


async def _cleanup_standup_parameters_configmap(namespace: str, environment: dict[str, str]) -> None:
    """Decrement refcount and delete managed ConfigMap/llm-d-benchmark-standup-parameters when count hits 0."""
    try:
        safe_ns = validate_namespace(namespace)
    except ValueError:
        return
    ref_key = _standup_ref_key(environment, safe_ns)
    try:
        async with _standup_configmap_lock:
            current = _standup_configmap_refs.get(ref_key, 0)
            if current > 1:
                _standup_configmap_refs[ref_key] = current - 1
                return
            _standup_configmap_refs.pop(ref_key, None)
            existing = await _eval_k8s_json(["get", "configmap", _STANDUP_CM_NAME, "-n", safe_ns], environment)
            if existing is not None:
                labels = (existing.get("metadata") or {}).get("labels") or {}
                if labels.get(_STANDUP_CM_MANAGED_LABEL) != "true":
                    return
            await _eval_k8s_delete("configmap", _STANDUP_CM_NAME, safe_ns, environment)
    except Exception:  # noqa: BLE001
        logger.warning("Best-effort standup-parameters ConfigMap cleanup failed in %s", namespace, exc_info=True)


def _is_valid_epp_config_yaml(text: str, *, require_kind: bool = False) -> bool:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    if not isinstance(doc, Mapping) or not isinstance(doc.get("plugins"), list):
        return False
    return not (require_kind and doc.get("kind") != "EndpointPickerConfig")


def _extract_epp_config_yaml_from_configmap(cm: Mapping[str, Any], preferred_key: str | None = None) -> str | None:
    data = cm.get("data") or {}
    if not isinstance(data, Mapping):
        return None
    if preferred_key and isinstance(data.get(preferred_key), str) and _is_valid_epp_config_yaml(data[preferred_key]):
        return str(data[preferred_key])
    for value in data.values():
        if isinstance(value, str) and _is_valid_epp_config_yaml(value, require_kind=True):
            return value
    return None


def _epp_config_file_hints(workloads: list[Mapping[str, Any]]) -> tuple[str | None, list[str]]:
    """Find the active EPP --config-file basename and mounted ConfigMap names."""
    preferred_key: str | None = None
    cm_names: list[str] = []
    for workload in workloads:
        pod_spec = _workload_pod_spec(workload)
        cm_by_vol = {
            str(v["name"]): str(v["configMap"]["name"])
            for v in (pod_spec.get("volumes") or [])
            if isinstance(v, Mapping)
            and v.get("name")
            and isinstance(v.get("configMap"), Mapping)
            and v["configMap"].get("name")
        }
        for container in pod_spec.get("containers") or []:
            if not isinstance(container, Mapping) or not _is_epp_container(container):
                continue
            tokens = [str(x) for x in [*(container.get("command") or []), *(container.get("args") or [])]]
            for idx, tok in enumerate(tokens):
                name, sep, attached = tok.partition("=")
                if name in {"--config-file", "--configFile"}:
                    cfg_path = attached if sep else (tokens[idx + 1] if idx + 1 < len(tokens) else "")
                    if cfg_path:
                        preferred_key = Path(cfg_path).name
            for vm in container.get("volumeMounts") or []:
                if isinstance(vm, Mapping) and vm.get("name") in cm_by_vol:
                    cm_name = cm_by_vol[str(vm["name"])]
                    if _is_valid_k8s_subdomain(cm_name) and cm_name not in cm_names:
                        cm_names.append(cm_name)
    return preferred_key, cm_names


async def _resolve_gaie_presets_config_b64(
    execution: Any,
    namespace: str,
    environment: dict[str, str],
    *,
    deployments: list[dict[str, Any]] | None = None,
    get_cm_fn: Callable[[str], Any] | None = None,
) -> str:
    """Resolve base64 EndpointPickerConfig YAML (containing plugins list) for harness extraEnvVars."""
    artifact_docs: list[dict[str, Any]] = []
    for artifact in getattr(execution, "configuration_artifacts", None) or ():
        try:
            content = json.loads(artifact.content or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        manifest_text = ((content.get("officialGuide") or {}).get("renderedManifest")) or ""
        if isinstance(manifest_text, str) and manifest_text.strip():
            try:
                artifact_docs.extend(d for d in yaml.safe_load_all(manifest_text) if isinstance(d, dict))
            except yaml.YAMLError:
                continue

    artifact_deployments = [d for d in artifact_docs if d.get("kind") == "Deployment"]
    preferred_key, cm_names = _epp_config_file_hints([*(deployments or []), *artifact_deployments])

    for doc in artifact_docs:
        if doc.get("kind") == "EndpointPickerConfig" and isinstance(doc.get("plugins"), list):
            return base64.b64encode(yaml.safe_dump(doc, sort_keys=False).encode("utf-8")).decode("ascii")
        if doc.get("kind") == "ConfigMap":
            found = _extract_epp_config_yaml_from_configmap(doc, preferred_key)
            if found:
                return base64.b64encode(found.encode("utf-8")).decode("ascii")

    try:
        safe_ns: str | None = validate_namespace(namespace)
    except ValueError:
        safe_ns = None

    async def _fetch_cm(name: str) -> Mapping[str, Any] | None:
        if not _is_valid_k8s_subdomain(name):
            return None
        if get_cm_fn is not None:
            res = get_cm_fn(name)
            return await res if inspect.isawaitable(res) else res
        if not safe_ns:
            return None
        return await _eval_k8s_json(["get", "configmap", name, "-n", safe_ns], environment)

    if cm_names and (get_cm_fn is not None or (safe_ns and _has_k8s_cluster_target(environment))):
        for cm_name in cm_names:
            cm = await _fetch_cm(cm_name)
            if isinstance(cm, Mapping):
                found = _extract_epp_config_yaml_from_configmap(cm, preferred_key)
                if found:
                    return base64.b64encode(found.encode("utf-8")).decode("ascii")

    if safe_ns and _has_k8s_cluster_target(environment):
        cms = await _eval_k8s_json(["get", "configmaps", "-n", safe_ns], environment)
        for cm in (cms or {}).get("items") or []:
            if isinstance(cm, Mapping):
                found = _extract_epp_config_yaml_from_configmap(cm, preferred_key)
                if found:
                    return base64.b64encode(found.encode("utf-8")).decode("ascii")

    return _DEFAULT_GAIE_PRESETS_CONFIG_B64


async def _cluster_gateway_endpoint(cluster_id: str | None) -> str | None:
    """The cluster's shared-Gateway base URL (no ``/v1``) for benchmark traffic.

    Gateway Mode deployments disable their own proxy, so the in-cluster harness
    reaches a deployment's EPP through the shared Gateway. Returns ``None`` when
    the cluster has no ready Gateway, so callers fall back to the stored endpoint.
    """
    if not cluster_id:
        return None
    try:
        from llm_d_lens.model_service.gateway_ops import GatewayOpsService

        base = await GatewayOpsService().cluster_gateway_base_url(cluster_id)
    except Exception:  # noqa: BLE001 - evaluation must not fail on a gateway lookup
        return None
    return base.removesuffix("/v1") if base else None


async def _run_auto_tune_sweep(
    spec: AutoTuneSpec,
    targets: dict,
    measure_point: Callable[[float, int, str], Any],
) -> tuple[list[dict], dict]:
    """Adaptive geometric-bracket + bisection search over concurrency or request rate."""
    loop = asyncio.get_running_loop()
    start_mono = loop.time()
    slo_configured = _has_explicit_slo(targets)
    target_success = targets.get("success_rate_min_percent")
    if target_success is None:
        target_success = 99.0
    effective_targets = {**targets, "success_rate_min_percent": target_success}

    def _passes(knob: float, m: dict) -> bool:
        sla = _sla_evaluation(m, effective_targets)
        achieved = m.get("throughput_rps")
        load_ok = achieved >= knob * 0.95 if (spec.axis == "rate" and isinstance(achieved, (int, float))) else True
        if spec.axis == "rate" and achieved is None and m.get("success_rate") is None:
            return False
        return sla["met"] is True and load_ok

    def _tot_tps(m: dict) -> float:
        tot = m.get("total_throughput_tps")
        if isinstance(tot, (int, float)):
            return float(tot)
        return float(m.get("throughput_tps") or 0.0) + float(m.get("input_throughput_tps") or 0.0)

    knob = float(int(spec.lower_bound)) if spec.axis == "concurrency" else float(spec.lower_bound)
    sequence = 0
    measured: dict[float, dict] = {}
    last_pass: float | None = None
    first_fail: float | None = None
    best_tps = -1.0
    decline_streak = 0
    stop_reason = "converged"

    while True:
        if sequence >= spec.max_points:
            stop_reason = "budget_points"
            break
        if sequence > 0 and (loop.time() - start_mono) >= spec.max_total_seconds:
            stop_reason = "budget_seconds"
            break
        norm_knob: int | float = int(round(knob)) if spec.axis == "concurrency" else round(knob, 3)
        if float(norm_knob) in measured:
            break
        sequence += 1
        entry = await measure_point(norm_knob, sequence, "expand")
        entry.update(sequence=sequence, search_phase="expand")
        measured[float(norm_knob)] = entry
        m = entry.get("metrics") or {}
        passed = _passes(float(norm_knob), m)
        tps = _tot_tps(m)

        if slo_configured:
            if passed:
                last_pass = float(norm_knob)
                if spec.stop_on_saturation and best_tps > 0:
                    if tps < best_tps * 0.85:
                        decline_streak += 1
                        if decline_streak >= 2:
                            stop_reason = "throughput_decline"
                            break
                    elif (tps - best_tps) / best_tps < 0.03 and sequence >= 3:
                        stop_reason = "capacity_plateau"
                        break
                    else:
                        decline_streak = 0
                best_tps = max(best_tps, tps)
            else:
                first_fail = float(norm_knob)
                break
        else:
            if best_tps > 0:
                if tps < best_tps * 0.90:
                    stop_reason = "throughput_decline"
                    break
                if spec.stop_on_saturation and (tps - best_tps) / best_tps < 0.05 and sequence >= 3:
                    stop_reason = "throughput_plateau"
                    break
            best_tps = max(best_tps, tps)

        if float(norm_knob) >= float(spec.upper_bound):
            stop_reason = "upper_bound"
            break
        if spec.axis == "concurrency":
            next_knob = float(min(int(spec.upper_bound), max(int(norm_knob) + 1, int(norm_knob) * 2)))
        else:
            next_knob = round(min(float(spec.upper_bound), float(norm_knob) * 2.0), 3)
        knob = next_knob

    if slo_configured and last_pass is not None and first_fail is not None:
        lo, hi = last_pass, first_fail
        while True:
            if spec.axis == "concurrency":
                if int(hi) - int(lo) <= 1:
                    stop_reason = "converged"
                    break
                mid: int | float = (int(lo) + int(hi)) // 2
            else:
                if (hi - lo) / max(1.0, lo) <= 0.05:
                    stop_reason = "converged"
                    break
                mid = round((lo + hi) / 2.0, 2)
            if float(mid) in measured:
                stop_reason = "converged"
                break
            if sequence >= spec.max_points:
                stop_reason = "budget_points"
                break
            if (loop.time() - start_mono) >= spec.max_total_seconds:
                stop_reason = "budget_seconds"
                break
            sequence += 1
            entry = await measure_point(mid, sequence, "refine")
            entry.update(sequence=sequence, search_phase="refine")
            measured[float(mid)] = entry
            if _passes(float(mid), entry.get("metrics") or {}):
                lo = float(mid)
                last_pass = float(mid)
            else:
                hi = float(mid)
                first_fail = float(mid)

    load_field = "concurrency" if spec.axis == "concurrency" else "rate"
    ordered_stages = sorted(measured.values(), key=lambda item: float(item.get(load_field) or 0))
    ramp_facts = {
        "axis": spec.axis,
        "stop_reason": stop_reason,
        "slo_bracket": [last_pass, first_fail] if slo_configured else None,
        "points_measured": len(measured),
    }
    return ordered_stages, ramp_facts


async def _execute_aiperf_invocation(
    *,
    run: dict,
    workspace: Path,
    args: list[str],
    namespace: str,
    cluster_id: str | None,
    environment: Mapping[str, str],
) -> tuple[int, str, str]:
    """Execute one AIPerf measurement inside the deployment namespace Pod (or locally in host-only mode)."""
    from llm_d_lens.simulation.backends.aiperf import AIPerfBackend
    from llm_d_lens.simulation.incluster import execute_command_in_pod
    from llm_d_lens.simulation.process import RunContext, execute_command

    workspace.mkdir(parents=True, exist_ok=True)
    artifact_dir = workspace / "artifacts" / "aiperf"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(line: str) -> None:
        log_lines.append(line)
        run["harness_logs"] = "\n".join(log_lines[-120:])[-8000:]

    context = RunContext(cancel_event=asyncio.Event(), log=_log, progress=lambda _percent, message: _log(message))
    timeout = int(run.get("wait_timeout_seconds") or 1800)
    if _has_k8s_cluster_target(dict(environment)) and namespace:
        result = await execute_command_in_pod(
            namespace=namespace,
            cluster_id=cluster_id,
            task_dir=workspace,
            executable="aiperf",
            args=args,
            artifact_dir=artifact_dir,
            timeout_seconds=timeout,
            context=context,
        )
    else:
        executable = await AIPerfBackend().prepare_executable(context)
        result = await execute_command(
            executable=executable,
            args=args,
            artifact_dir=artifact_dir,
            timeout_seconds=timeout,
            context=context,
        )
    stdout = result.stdout_path.read_text(encoding="utf-8", errors="replace") if result.stdout_path.is_file() else ""
    stderr = result.stderr_path.read_text(encoding="utf-8", errors="replace") if result.stderr_path.is_file() else ""
    return result.return_code, stdout[-4000:], stderr[-4000:]


async def _execute_aiperf_run(
    run: dict,
    *,
    output: Path,
    model_name: str,
    tokenizer_model: str,
    endpoint_url: str,
    api_key: str | None,
    namespace: str,
    cluster_id: str | None,
    environment: Mapping[str, str],
) -> None:
    """Run an Evaluation workload natively through AIPerf."""
    from llm_d_lens.simulation.backends.aiperf import (
        build_evaluation_aiperf_args,
        summarize_aiperf_evaluation_dir,
    )

    api_type = run.get("api_type", "chat")
    base_seed = run.get("dataset_seed")
    seed_inc = run.get("dataset_seed_increment", True) is not False
    warmup = int(run.get("warmup_requests", 2) or 0)
    auto_tune_raw = run.get("auto_tune")
    auto_tune = (
        AutoTuneSpec(**auto_tune_raw) if isinstance(auto_tune_raw, dict) and auto_tune_raw.get("enabled") else None
    )

    def _seed_for(step: int) -> int | None:
        if base_seed is None:
            return None
        return int(base_seed) + (step if seed_inc else 0)

    if run.get("dataset_source"):
        ds = DatasetSourceSpec(**run["dataset_source"]).model_dump()
        if auto_tune and auto_tune.axis == "concurrency":

            async def _measure_ds_conc(knob: float, seq: int, phase: str) -> dict:
                conc = int(knob)
                reqs = max(auto_tune.min_requests, conc * auto_tune.requests_per_unit)
                pt_dir = output / f"autotune-{seq}-c{conc}"
                args = build_evaluation_aiperf_args(
                    model_name=model_name,
                    endpoint_url=endpoint_url,
                    artifact_dir=pt_dir / "artifacts" / "aiperf",
                    api_type="chat",
                    api_key=api_key,
                    tokenizer=tokenizer_model,
                    random_seed=_seed_for(seq - 1),
                    warmup_requests=warmup if seq == 1 else 0,
                    concurrency=conc,
                    num_requests=reqs,
                    dataset_source=ds,
                )
                run.update(phase="matrix-0", phase_started_at=_now())
                _save(run)
                rc, out_txt, err_txt = await _execute_aiperf_invocation(
                    run=run,
                    workspace=pt_dir,
                    args=args,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    environment=environment,
                )
                if rc != 0:
                    raise RuntimeError(f"AIPerf auto-tune point c={conc} failed: {err_txt or out_txt}")
                return {"concurrency": conc, "num_requests": reqs, "metrics": summarize_aiperf_evaluation_dir(pt_dir)}

            stages, ramp_facts = await _run_auto_tune_sweep(auto_tune, run.get("sla_targets") or {}, _measure_ds_conc)
            run["ramp_facts"] = ramp_facts
            run["matrix_results"] = [
                {
                    "isl": ds.get("max_input_tokens") or 512,
                    "osl": ds.get("max_output_tokens") or 256,
                    "status": "succeeded",
                    "ramp_facts": ramp_facts,
                    "metrics": stages[-1]["metrics"] if stages else {},
                    "stage_metrics": stages,
                }
            ]
            run["metrics"] = stages[-1]["metrics"] if stages else {}
        else:
            args = build_evaluation_aiperf_args(
                model_name=model_name,
                endpoint_url=endpoint_url,
                artifact_dir=output / "artifacts" / "aiperf",
                api_type=api_type,
                api_key=api_key,
                tokenizer=tokenizer_model,
                random_seed=_seed_for(0),
                warmup_requests=warmup,
                dataset_source=ds,
            )
            run.update(phase="benchmark", phase_started_at=_now())
            _save(run)
            rc, out_txt, err_txt = await _execute_aiperf_invocation(
                run=run,
                workspace=output,
                args=args,
                namespace=namespace,
                cluster_id=cluster_id,
                environment=environment,
            )
            run["stdout"], run["stderr"] = out_txt, err_txt
            if rc != 0:
                raise RuntimeError(err_txt or out_txt or "aiperf dataset run failed")
            run["metrics"] = summarize_aiperf_evaluation_dir(output)
        run["command"] = ["aiperf", "profile", "--model", model_name, "--url", "<deployment-endpoint>"]
        run["output"] = str(output)
        return

    if run.get("shared_prefix"):
        spec = SharedPrefixWorkloadSpec(**run["shared_prefix"])
        prefix_dict = spec.model_dump()
        if auto_tune and auto_tune.axis == "rate":

            async def _measure_rate(knob: float, seq: int, phase: str) -> dict:
                rate = float(knob)
                dur = auto_tune.stage_duration_seconds
                st_dir = output / f"autotune-{seq}-r{rate:g}"
                args = build_evaluation_aiperf_args(
                    model_name=model_name,
                    endpoint_url=endpoint_url,
                    artifact_dir=st_dir / "artifacts" / "aiperf",
                    api_type=api_type,
                    api_key=api_key,
                    tokenizer=tokenizer_model,
                    random_seed=_seed_for(seq - 1),
                    warmup_requests=warmup if seq == 1 else 0,
                    request_rate=rate,
                    duration_seconds=dur,
                    shared_prefix=prefix_dict,
                )
                run.update(phase="benchmark", phase_started_at=_now())
                _save(run)
                rc, out_txt, err_txt = await _execute_aiperf_invocation(
                    run=run,
                    workspace=st_dir,
                    args=args,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    environment=environment,
                )
                if rc != 0:
                    raise RuntimeError(f"AIPerf rate={rate} failed: {err_txt or out_txt}")
                return {"rate": rate, "duration": dur, "metrics": summarize_aiperf_evaluation_dir(st_dir)}

            rate_stages, ramp_facts = await _run_auto_tune_sweep(auto_tune, run.get("sla_targets") or {}, _measure_rate)
            run["ramp_facts"] = ramp_facts
            run["rate_stage_results"] = rate_stages
        else:
            rate_stages = []
            for idx, stage in enumerate(spec.stages):
                st_dir = output / f"stage-{idx}"
                args = build_evaluation_aiperf_args(
                    model_name=model_name,
                    endpoint_url=endpoint_url,
                    artifact_dir=st_dir / "artifacts" / "aiperf",
                    api_type=api_type,
                    api_key=api_key,
                    tokenizer=tokenizer_model,
                    random_seed=_seed_for(idx),
                    warmup_requests=warmup if idx == 0 else 0,
                    request_rate=stage.rate,
                    duration_seconds=stage.duration,
                    shared_prefix=prefix_dict,
                )
                run.update(phase="benchmark", phase_started_at=_now())
                _save(run)
                rc, out_txt, err_txt = await _execute_aiperf_invocation(
                    run=run,
                    workspace=st_dir,
                    args=args,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    environment=environment,
                )
                if rc != 0:
                    raise RuntimeError(f"AIPerf stage {idx} failed: {err_txt or out_txt}")
                rate_stages.append(
                    {
                        "rate": stage.rate,
                        "duration": stage.duration,
                        "sequence": idx + 1,
                        "metrics": summarize_aiperf_evaluation_dir(st_dir),
                    }
                )
            run["rate_stage_results"] = rate_stages
        run["metrics"] = rate_stages[-1]["metrics"] if rate_stages else {}
        run["command"] = ["aiperf", "profile", "--model", model_name, "--url", "<deployment-endpoint>"]
        run["output"] = str(output)
        return

    raw_points = run.get("matrix") or [{"isl": 512, "osl": 128}]
    stages_cfg = [ConcurrencyStage(**s) for s in (run.get("concurrency_stages") or [])] or list(
        _DEFAULT_CONCURRENCY_STAGES
    )
    matrix_results: list[dict] = []
    for pt_idx, raw_pt in enumerate(raw_points):
        pt = WorkloadMatrixPoint(**raw_pt)
        pt_dict = pt.model_dump()
        pt_root = output / f"matrix-{pt_idx}"
        if auto_tune and auto_tune.axis == "concurrency":

            async def _measure_conc(
                knob: float, seq: int, phase: str, _pt=pt_dict, _root=pt_root, _pidx=pt_idx
            ) -> dict:
                conc = int(knob)
                reqs = max(auto_tune.min_requests, conc * auto_tune.requests_per_unit)
                st_dir = _root / f"autotune-{seq}-c{conc}"
                args = build_evaluation_aiperf_args(
                    model_name=model_name,
                    endpoint_url=endpoint_url,
                    artifact_dir=st_dir / "artifacts" / "aiperf",
                    api_type=api_type,
                    api_key=api_key,
                    tokenizer=tokenizer_model,
                    random_seed=_seed_for(_pidx * 100 + seq - 1),
                    warmup_requests=warmup if (_pidx == 0 and seq == 1) else 0,
                    concurrency=conc,
                    num_requests=reqs,
                    synthetic_point=_pt,
                )
                run.update(phase=f"matrix-{_pidx}", phase_started_at=_now())
                _save(run)
                rc, out_txt, err_txt = await _execute_aiperf_invocation(
                    run=run,
                    workspace=st_dir,
                    args=args,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    environment=environment,
                )
                if rc != 0:
                    raise RuntimeError(f"AIPerf matrix point isl={_pt['isl']} c={conc} failed: {err_txt or out_txt}")
                return {"concurrency": conc, "num_requests": reqs, "metrics": summarize_aiperf_evaluation_dir(st_dir)}

            stage_entries, ramp_facts = await _run_auto_tune_sweep(
                auto_tune, run.get("sla_targets") or {}, _measure_conc
            )
            if pt_idx == 0:
                run["ramp_facts"] = ramp_facts
        else:
            stage_entries = []
            ramp_facts = None
            for st_idx, st in enumerate(stages_cfg):
                st_dir = pt_root / f"stage-{st_idx}"
                args = build_evaluation_aiperf_args(
                    model_name=model_name,
                    endpoint_url=endpoint_url,
                    artifact_dir=st_dir / "artifacts" / "aiperf",
                    api_type=api_type,
                    api_key=api_key,
                    tokenizer=tokenizer_model,
                    random_seed=_seed_for(pt_idx * 100 + st_idx),
                    warmup_requests=warmup if (pt_idx == 0 and st_idx == 0) else 0,
                    concurrency=st.concurrency,
                    num_requests=st.num_requests,
                    synthetic_point=pt_dict,
                )
                run.update(phase=f"matrix-{pt_idx}", phase_started_at=_now())
                _save(run)
                rc, out_txt, err_txt = await _execute_aiperf_invocation(
                    run=run,
                    workspace=st_dir,
                    args=args,
                    namespace=namespace,
                    cluster_id=cluster_id,
                    environment=environment,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"AIPerf matrix point isl={pt.isl} c={st.concurrency} failed: {err_txt or out_txt}"
                    )
                stage_entries.append(
                    {
                        "concurrency": st.concurrency,
                        "num_requests": st.num_requests,
                        "sequence": st_idx + 1,
                        "metrics": summarize_aiperf_evaluation_dir(st_dir),
                    }
                )
        pt_result: dict[str, Any] = {
            "isl": pt.isl,
            "osl": pt.osl,
            "status": "succeeded",
            "metrics": stage_entries[-1]["metrics"] if stage_entries else {},
            "stage_metrics": stage_entries,
        }
        if ramp_facts is not None:
            pt_result["ramp_facts"] = ramp_facts
        matrix_results.append(pt_result)
        run["matrix_results"] = matrix_results
        _save(run)
    run["metrics"] = matrix_results[-1]["metrics"] if matrix_results else {}
    run["command"] = ["aiperf", "profile", "--model", model_name, "--url", "<deployment-endpoint>"]
    run["output"] = str(output)


@owned_execution("benchmark")
async def _execute(run_id: str) -> None:
    run = _get("benchmark", run_id)
    if run is None or run.get("status") in _TERMINAL_EVALUATE_STATUSES:
        return
    # Shared consumers exclude automatic deployment deletion, including the
    # interval between checking durable records and deleting cluster resources.
    with evaluation_lock("deployment", run.get("deployment_execution_id"), shared=True) as acquired:
        if not acquired:
            run.update(status="failed", error="Deployment cleanup is in progress", finished_at=_now())
            _save(run)
            return
        await _execute_owned(run_id)


async def _execute_owned(run_id: str) -> None:
    run = _get("benchmark", run_id)
    if run is None or run.get("status") in _TERMINAL_EVALUATE_STATUSES:
        return
    run.update(status="running", started_at=_now(), phase="preparing", phase_started_at=_now())
    _save(run)
    process: asyncio.subprocess.Process | None = None
    benchmark_volume: str | None = None
    cleanup_pvc_resources = False
    managed_standup_cm = False
    benchmark_namespace = ""
    environment: dict[str, str] = {}
    observability_started_at: str | None = None
    kv_capture = None
    kv_workspace = None
    # The record stays non-terminal until post-run observability and reporting
    # have finished; the real outcome is committed in the final ``finally``.
    terminal_status = "failed"
    try:
        output = _evaluation_output(run_id)
        output.mkdir(parents=True, exist_ok=True)
        run["output"] = str(output)
        if run.get("workload_yaml"):
            validate_inline_workload(run["workload_yaml"])
        execution = _store.get_execution(run["deployment_execution_id"])
        if execution is None or execution.status != DeploymentStatus.READY or execution.endpoint is None:
            raise ValueError("deployment execution is not ready for evaluation")
        run.update(phase="preparing-monitoring", phase_started_at=_now())
        await _prepare_benchmark_monitoring(run)
        session_id = execution.provenance.get("cluster_session_id")
        environment = {**os.environ, **deployment_runtime_overrides(session_id)} if session_id else dict(os.environ)
        harness_environment = _harness_proxy_environment(run, kubeconfig_path=environment.get("KUBECONFIG"))
        api_key = _run_api_keys.pop(run_id, None)
        if api_key:
            # Shared-Gateway deployments need the user's model access token in
            # the harness Pod; it is injected via harness.extraEnvVars below.
            harness_environment["OPENAI_API_KEY"] = api_key
        # The CLI's independent Kubernetes SDK must not inherit external-network
        # proxies. Pass Pod settings as values instead of --envvarspod, which
        # couples Pod downloads to the control-plane client's environment.
        environment = {
            name: value
            for name, value in environment.items()
            if name.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        namespace_k8s_cache: dict[str, dict[str, Any]] = {}
        endpoint_url = await _resolve_benchmark_endpoint(
            run, execution, environment, namespace_cache=namespace_k8s_cache
        )
        # A Model Service run must request the group's published name, not the
        # execution's underlying model_ref: the Gateway's HTTPRoute only matches
        # the BASE_MODEL_HEADER that ext_authz injects after validating that name.
        model_name = run.get("model_service_published_name") or _execution_model(execution)
        tokenizer_model = _execution_model(execution) or model_name
        run.update(endpoint_used=endpoint_url, namespace=execution.namespace, model=model_name)
        run.update(phase="preparing-runtime", phase_started_at=_now())
        _save(run)
        benchmark_namespace = execution.namespace or "default"
        run_cluster_id = _resolve_run_cluster_id(run, run["deployment_execution_id"])
        from llm_d_lens.deploy.runtime.composition import ensure_cluster_hf_secret  # noqa: PLC0415

        await ensure_cluster_hf_secret(benchmark_namespace, run_cluster_id)
        if run.get("harness") == "aiperf":
            accelerator_profile = _execution_accelerator_profile(execution, run.get("accelerator_profile"))
            selected_hardware = resolve_by_accelerator_key(accelerator_profile) if accelerator_profile else None
            if selected_hardware:
                run["hardware_profile"] = selected_hardware.to_dict()
            await capture_benchmark_context(run)
            _save(run)
            observability_started_at = _now()
            await _execute_aiperf_run(
                run,
                output=output,
                model_name=model_name,
                tokenizer_model=tokenizer_model,
                endpoint_url=endpoint_url,
                api_key=api_key,
                namespace=benchmark_namespace,
                cluster_id=run_cluster_id,
                environment=environment,
            )
            terminal_status = "succeeded"
            return
        cli, benchmark_root = await _prepare_benchmark_runtime(run.get("benchmark_runtime"))
        try:
            revision = await asyncio.to_thread(
                subprocess.run,
                ["git", "-C", str(benchmark_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if revision.returncode == 0:
                run.setdefault("benchmark_runtime", {})["commit"] = revision.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass  # Explicit unknown versions cover non-Git installs.
        _install_helm_proxy_wrapper(output, environment, harness_environment)
        accelerator_profile = _execution_accelerator_profile(execution, run.get("accelerator_profile"))
        selected_hardware = resolve_by_accelerator_key(accelerator_profile) if accelerator_profile else None
        resource_request = _execution_resource_request(execution, selected_hardware)
        if selected_hardware:
            run["hardware_profile"] = selected_hardware.to_dict()
        run.update(phase="preparing-storage", phase_started_at=_now())
        _save(run)
        supports_no_pvc = _benchmark_supports_no_pvc(benchmark_root)
        supports_no_prism = _benchmark_supports_no_prism(benchmark_root)
        supports_non_admin = _benchmark_supports_non_admin(benchmark_root)
        supports_step_filter = _benchmark_supports_step_filter(benchmark_root)
        use_no_pvc = not run.get("storage_class_name") and run.get("harness") != "eval-containers" and supports_no_pvc
        skip_step_02 = False
        if use_no_pvc:
            storage_class, benchmark_volume = "", None
            skip_step_02 = supports_step_filter
        else:
            storage_class, benchmark_volume = await _prepare_benchmark_storage(
                run_id,
                benchmark_namespace,
                environment,
                run.get("storage_class_name"),
                cluster_id=_resolve_run_cluster_id(run, run["deployment_execution_id"]),
            )
            if supports_step_filter and not await _can_get_namespace(benchmark_namespace, environment):
                cleanup_pvc_resources = True
                await _prepare_non_admin_harness_pvc(
                    benchmark_namespace,
                    storage_class,
                    benchmark_root,
                    environment,
                    accelerator_profile=accelerator_profile,
                    wait_timeout=min(int(run.get("wait_timeout_seconds", 300) or 300), 300),
                )
                skip_step_02 = True
        await capture_benchmark_context(run)
        if _has_k8s_cluster_target(environment):
            _, ns_deployments, ns_pods, _ = await _fetch_namespace_resources(
                benchmark_namespace, environment, namespace_k8s_cache
            )
        else:
            ns_deployments, ns_pods = [], []
        managed_standup_cm = await _prepare_standup_parameters_configmap(
            run,
            execution,
            model_name=model_name,
            namespace=benchmark_namespace,
            environment=environment,
            selected_hardware=selected_hardware,
            cluster_id=_resolve_run_cluster_id(run, run["deployment_execution_id"]),
            deployments=ns_deployments,
            pods=ns_pods,
        )
        harness_environment["LLMDBENCH_VLLM_MODELSERVICE_GAIE_PRESETS_CONFIG"] = await _resolve_gaie_presets_config_b64(
            execution,
            benchmark_namespace,
            environment,
            deployments=ns_deployments,
        )
        _save(run)
        observability_started_at = _now()

        def _base_command(workspace: Path) -> list[str]:
            # Upstream cleanup, wait and rendering all consume this label. A
            # fresh identity also isolates warmup and successive matrix points.
            run["harness_pod_label"] = f"lens-harness-{uuid4().hex}"
            run.pop("harness_logs", None)
            run.pop("harness_pods", None)
            command = [
                cli,
                "--spec",
                run["specification_file"],
                "--workspace",
                str(workspace),
                "run",
                "--endpoint-url",
                endpoint_url,
                "--model",
                model_name,
                "--namespace",
                execution.namespace or "default",
                "--kubeconfig",
                environment.get("KUBECONFIG", ""),
                "--harness",
                run["harness"],
                "--parallelism",
                str(run["parallelism"]),
                "--wait-timeout",
                str(run["wait_timeout_seconds"]),
                "--output",
                "local",
            ]
            if supports_non_admin:
                command.append("--non-admin")
            if use_no_pvc:
                command.append("--no-pvc")
            if supports_no_prism:
                command.append("--no-prism")
            if skip_step_02:
                command.extend(["--step", "0,1,3-20"])
            command.extend(["--set", f"harness.podLabel={run['harness_pod_label']}"])
            proxy_override = _harness_proxy_override(harness_environment)
            if proxy_override:
                command.extend(["--set", proxy_override])
            for cluster_override in _cluster_resource_overrides(
                accelerator_profile,
                selected_hardware,
                resource_request=resource_request,
            ):
                command.extend(["--set", cluster_override])
            if selected_hardware and selected_hardware.telemetry:
                defaults_path = benchmark_root / "config/templates/values/defaults.yaml"
                defaults = yaml.safe_load(defaults_path.read_text(encoding="utf-8")) if defaults_path.is_file() else {}
                metrics = list((defaults or {}).get("monitoring", {}).get("timeSeriesMetrics") or [])
                metrics = list(
                    dict.fromkeys(
                        [
                            *metrics,
                            *(
                                source.metric
                                for source in selected_hardware.telemetry.device_metric_sources.values()
                                if source.metric
                            ),
                        ]
                    )
                )
                command.extend(["--set", "monitoring.timeSeriesMetrics=" + json.dumps(metrics)])
            if storage_class and not use_no_pvc:
                command.extend(["--set", f"storage.workloadPvc.storageClassName={storage_class}"])
            for resource_override in _harness_resource_overrides(run, benchmark_root):
                command.extend(["--set", resource_override])
            for version_override in _BENCHMARK_VERSION_OVERRIDES:
                command.extend(["--set", version_override])
            if not environment.get("KUBECONFIG"):
                command = [item for item in command if item != "--kubeconfig" and item != ""]
            return command

        def _display_command(workload_flag: str, workload_value: str, *, include_overrides: bool = False) -> list[str]:
            display = [
                "llmdbenchmark",
                "--spec",
                run["specification_file"],
                "run",
                "--endpoint-url",
                "<deployment-endpoint>",
                "--model",
                model_name,
                "--namespace",
                execution.namespace or "default",
                "--harness",
                run["harness"],
                workload_flag,
                workload_value,
            ]
            if supports_non_admin:
                display.append("--non-admin")
            if use_no_pvc:
                display.append("--no-pvc")
            if supports_no_prism:
                display.append("--no-prism")
            if skip_step_02:
                display.extend(["--step", "0,1,3-20"])
            if include_overrides:
                if accelerator_profile:
                    display.extend(["--set", f"accelerator.profile={accelerator_profile}"])
                if storage_class and not use_no_pvc:
                    display.extend(["--set", f"storage.workloadPvc.storageClassName={storage_class}"])
            return display

        kv_capture = KVTraceCollector(
            benchmark_namespace,
            environment,
            enabled=True,
            unsupported_reason="Automatic KV collection requires one benchmark worker (parallelism=1)."
            if run.get("parallelism", 1) != 1
            else None,
        )
        matrix_points = run.get("matrix") or []
        if not matrix_points:
            kv_workspace = output
            await kv_capture.begin(output)
        if matrix_points:
            # ISL x OSL matrix: one llmdbenchmark invocation per (isl, osl) point, against a
            # generated exact-length workload whose concurrency stages are read back
            # individually afterwards (see _stage_metric_summary). Never touches the shared
            # llm-d-benchmark checkout's bundled workload/profiles files.
            stages = [ConcurrencyStage(**stage) for stage in (run.get("concurrency_stages") or [])] or list(
                _DEFAULT_CONCURRENCY_STAGES
            )

            async def _run_workload(workspace: Path, workload_path: Path) -> tuple[int, str, str]:
                nonlocal process, kv_workspace
                if workspace.name != "warmup":
                    kv_workspace = workspace
                    await kv_capture.begin(workspace)
                command = _base_command(workspace) + ["--workload-file-path", str(workload_path)]
                point_process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=str(benchmark_root),
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **current_host().group_spawn_kwargs(),
                )
                process = (
                    point_process  # so a cancelled evaluation can terminate the in-flight matrix/warm-up subprocess
                )
                point_stdout, point_stderr = await _stream_benchmark_process(
                    point_process,
                    run,
                    "warmup" if workspace.name == "warmup" else workspace.name,
                    namespace=benchmark_namespace,
                    environment=environment,
                )
                if workspace.name != "warmup":
                    await kv_capture.finish(workspace, _metric_summary(workspace), point_process.returncode == 0)
                for name, value in (("stdout", point_stdout), ("stderr", point_stderr)):
                    run[f"{name}_truncated"] = (
                        bool(run.get(f"{name}_truncated")) or len(value.decode(errors="replace")) > 4000
                    )
                return (
                    point_process.returncode,
                    point_stdout.decode(errors="replace")[-4000:],
                    point_stderr.decode(errors="replace")[-4000:],
                )

            warmup_requests = int(run.get("warmup_requests", 2) or 0)
            if warmup_requests > 0:
                # One uncounted pass at the first point's ISL/OSL, low concurrency, so the
                # first *measured* point isn't the one paying for JIT/torch-compile cold start.
                # This does not clear prefix/KV cache state between matrix points -- it only
                # protects the first point from an unfair cold-start penalty relative to the
                # rest of the sweep.
                warmup_point = WorkloadMatrixPoint(**matrix_points[0])
                warmup_workspace = output / "warmup"
                warmup_workspace.mkdir(parents=True, exist_ok=True)
                warmup_workload_path = warmup_workspace / "workload.yaml"
                warmup_workload_path.write_text(
                    _matrix_workload_yaml(
                        warmup_point,
                        [ConcurrencyStage(concurrency=1, num_requests=warmup_requests)],
                        model_name,
                        endpoint_url,
                        api_key=api_key,
                        tokenizer_model=tokenizer_model,
                        api_type=run.get("api_type", "completion"),
                        ignore_eos=run.get("ignore_eos", True),
                        dataset_seed=run.get("dataset_seed"),
                        headers=run.get("headers"),
                    ),
                    encoding="utf-8",
                )
                warmup_returncode, warmup_stdout, warmup_stderr = await _run_workload(
                    warmup_workspace, warmup_workload_path
                )
                run["warmup"] = {
                    "isl": warmup_point.isl,
                    "osl": warmup_point.osl,
                    "num_requests": warmup_requests,
                    "status": "failed" if warmup_returncode else "succeeded",
                    "stdout": warmup_stdout,
                    "stderr": warmup_stderr,
                }
                _save(run)
                if warmup_returncode:
                    raise RuntimeError(
                        f"warm-up run failed: {warmup_stderr or warmup_stdout or 'llmdbenchmark failed'}"
                    )

            auto_tune_cfg = (
                AutoTuneSpec(**run["auto_tune"])
                if isinstance(run.get("auto_tune"), dict)
                and run["auto_tune"].get("enabled")
                and run["auto_tune"].get("axis", "concurrency") == "concurrency"
                else None
            )
            base_seed = run.get("dataset_seed")
            seed_inc = run.get("dataset_seed_increment", True) is not False
            matrix_results: list[dict] = run.setdefault("matrix_results", [])
            for index, raw_point in enumerate(matrix_points):
                point = WorkloadMatrixPoint(**raw_point)
                point_workspace = output / f"matrix-{index}"
                point_workspace.mkdir(parents=True, exist_ok=True)
                if auto_tune_cfg is not None:

                    async def _measure_matrix_conc(
                        knob: float, seq: int, phase: str, _pt=point, _ws=point_workspace, _idx=index
                    ) -> dict:
                        conc = int(knob)
                        reqs = max(auto_tune_cfg.min_requests, conc * auto_tune_cfg.requests_per_unit)
                        step_ws = _ws / f"autotune-{seq}-c{conc}"
                        step_ws.mkdir(parents=True, exist_ok=True)
                        wl_path = step_ws / "workload.yaml"
                        pt_seed = (
                            (int(base_seed) + (_idx * 100 + seq if seed_inc else 0)) if base_seed is not None else None
                        )
                        wl_path.write_text(
                            _matrix_workload_yaml(
                                _pt,
                                [ConcurrencyStage(concurrency=conc, num_requests=reqs)],
                                model_name,
                                endpoint_url,
                                run.get("sla_targets"),
                                api_key=api_key,
                                tokenizer_model=tokenizer_model,
                                api_type=run.get("api_type", "completion"),
                                ignore_eos=run.get("ignore_eos", True),
                                dataset_seed=pt_seed,
                                headers=run.get("headers"),
                            ),
                            encoding="utf-8",
                        )
                        rc, out_s, err_s = await _run_workload(step_ws, wl_path)
                        if rc:
                            msg = err_s or out_s or "llmdbenchmark failed"
                            raise RuntimeError(f"auto-tune point isl={_pt.isl} c={conc} failed: {msg}")
                        return {
                            "concurrency": conc,
                            "num_requests": reqs,
                            "metrics": _stage_metric_summary(step_ws, 0) or _metric_summary(step_ws),
                        }

                    stage_entries, ramp_facts = await _run_auto_tune_sweep(
                        auto_tune_cfg, run.get("sla_targets") or {}, _measure_matrix_conc
                    )
                    if index == 0:
                        run["ramp_facts"] = ramp_facts
                    point_result = {
                        "isl": point.isl,
                        "osl": point.osl,
                        "status": "succeeded",
                        "ramp_facts": ramp_facts,
                        "metrics": stage_entries[-1]["metrics"] if stage_entries else {},
                        "stage_metrics": stage_entries,
                    }
                    matrix_results.append(point_result)
                    run["matrix_results"] = matrix_results
                    _save(run)
                    continue

                workload_path = point_workspace / "workload.yaml"
                pt_seed = (int(base_seed) + (index if seed_inc else 0)) if base_seed is not None else None
                workload_path.write_text(
                    _matrix_workload_yaml(
                        point,
                        stages,
                        model_name,
                        endpoint_url,
                        run.get("sla_targets"),
                        api_key=api_key,
                        tokenizer_model=tokenizer_model,
                        api_type=run.get("api_type", "completion"),
                        ignore_eos=run.get("ignore_eos", True),
                        dataset_seed=pt_seed,
                        headers=run.get("headers"),
                    ),
                    encoding="utf-8",
                )
                point_returncode, point_stdout, point_stderr = await _run_workload(point_workspace, workload_path)
                point_result = {
                    "isl": point.isl,
                    "osl": point.osl,
                    "stdout": point_stdout,
                    "stderr": point_stderr,
                }
                if point_returncode:
                    point_result["status"] = "failed"
                    matrix_results.append(point_result)
                    run["matrix_results"] = matrix_results
                    raise RuntimeError(
                        f"matrix point isl={point.isl} osl={point.osl} failed: "
                        f"{point_result['stderr'] or point_result['stdout'] or 'llmdbenchmark failed'}"
                    )
                point_result.update(
                    status="succeeded",
                    metrics=_metric_summary(point_workspace),
                    stage_metrics=[
                        {
                            "concurrency": stage.concurrency,
                            "num_requests": stage.num_requests,
                            "sequence": stage_index + 1,
                            "metrics": _stage_metric_summary(point_workspace, stage_index),
                        }
                        for stage_index, stage in enumerate(stages)
                    ],
                )
                matrix_results.append(point_result)
                run["matrix_results"] = matrix_results
                _save(run)
            run["command"] = _display_command("--workload-file-path", "<generated-per-matrix-point>")
            run["output"] = str(output)
            terminal_status = "succeeded"
        elif run.get("shared_prefix"):
            spec = SharedPrefixWorkloadSpec(**run["shared_prefix"])
            rate_auto_tune = (
                AutoTuneSpec(**run["auto_tune"])
                if isinstance(run.get("auto_tune"), dict)
                and run["auto_tune"].get("enabled")
                and run["auto_tune"].get("axis") == "rate"
                else None
            )
            if rate_auto_tune is not None:
                base_seed = run.get("dataset_seed")
                seed_inc = run.get("dataset_seed_increment", True) is not False

                async def _measure_prefix_rate(knob: float, seq: int, phase: str) -> dict:
                    rate = float(knob)
                    dur = rate_auto_tune.stage_duration_seconds
                    step_ws = output / f"autotune-{seq}-r{rate:g}"
                    step_ws.mkdir(parents=True, exist_ok=True)
                    step_spec = spec.model_copy(update={"stages": [RateStage(rate=rate, duration=dur)]})
                    wl_path = step_ws / "workload.yaml"
                    st_seed = (int(base_seed) + (seq - 1 if seed_inc else 0)) if base_seed is not None else None
                    wl_path.write_text(
                        _shared_prefix_workload_yaml(
                            step_spec,
                            model_name,
                            endpoint_url,
                            run.get("sla_targets"),
                            api_key=api_key,
                            tokenizer_model=tokenizer_model,
                            api_type=run.get("api_type", "completion"),
                            ignore_eos=run.get("ignore_eos", True),
                            dataset_seed=st_seed,
                            headers=run.get("headers"),
                        ),
                        encoding="utf-8",
                    )
                    cmd = _base_command(step_ws) + ["--workload-file-path", str(wl_path)]
                    st_proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(benchmark_root),
                        env=environment,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        **current_host().group_spawn_kwargs(),
                    )
                    nonlocal process
                    process = st_proc
                    st_out, st_err = await _stream_benchmark_process(
                        st_proc, run, namespace=benchmark_namespace, environment=environment
                    )
                    if st_proc.returncode:
                        raise RuntimeError(
                            st_err.decode(errors="replace")[-4000:]
                            or st_out.decode(errors="replace")[-4000:]
                            or "llmdbenchmark failed"
                        )
                    return {
                        "rate": rate,
                        "duration": dur,
                        "metrics": _stage_metric_summary(step_ws, 0) or _metric_summary(step_ws),
                    }

                rate_stages, ramp_facts = await _run_auto_tune_sweep(
                    rate_auto_tune, run.get("sla_targets") or {}, _measure_prefix_rate
                )
                run["ramp_facts"] = ramp_facts
                run["rate_stage_results"] = rate_stages
                run["command"] = _display_command("--workload-file-path", "<generated-autotune-shared-prefix>")
                run["output"] = str(output)
                run.update(
                    status="succeeded",
                    metrics=rate_stages[-1]["metrics"] if rate_stages else {},
                    finished_at=_now(),
                )
            else:
                workload_path = output / "workload.yaml"
                workload_path.write_text(
                    _shared_prefix_workload_yaml(
                        spec,
                        model_name,
                        endpoint_url,
                        run.get("sla_targets"),
                        api_key=api_key,
                        tokenizer_model=tokenizer_model,
                        api_type=run.get("api_type", "completion"),
                        ignore_eos=run.get("ignore_eos", True),
                        dataset_seed=run.get("dataset_seed"),
                        headers=run.get("headers"),
                    ),
                    encoding="utf-8",
                )
                command = _base_command(output) + ["--workload-file-path", str(workload_path)]
                process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=str(benchmark_root),
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **current_host().group_spawn_kwargs(),
                )
                stdout, stderr = await _stream_benchmark_process(
                    process, run, namespace=benchmark_namespace, environment=environment
                )
                run["command"] = _display_command("--workload-file-path", "<generated-shared-prefix-workload>")
                run["output"] = str(output)
                for name, value in (("stdout", stdout), ("stderr", stderr)):
                    run[f"{name}_truncated"] = (
                        bool(run.get(f"{name}_truncated")) or len(value.decode(errors="replace")) > 12000
                    )
                run["stdout"] = stdout.decode(errors="replace")[-12000:]
                run["stderr"] = stderr.decode(errors="replace")[-12000:]
                if process.returncode:
                    raise RuntimeError(run["stderr"] or run["stdout"] or "llmdbenchmark failed")
                run["rate_stage_results"] = [
                    {
                        "rate": stage.rate,
                        "duration": stage.duration,
                        "metrics": _stage_metric_summary(output, stage_index),
                    }
                    for stage_index, stage in enumerate(spec.stages)
                ]
                run.update(metrics=_metric_summary(output))
                terminal_status = "succeeded"
        elif run.get("dataset_source"):
            dataset_spec = DatasetSourceSpec(**run["dataset_source"])
            workload_path = output / "workload.yaml"
            workload_path.write_text(
                _sharegpt_workload_yaml(
                    dataset_spec,
                    model_name,
                    endpoint_url,
                    run.get("sla_targets"),
                    api_key=api_key,
                    tokenizer_model=tokenizer_model,
                    ignore_eos=run.get("ignore_eos", False),
                ),
                encoding="utf-8",
            )
            command = _base_command(output) + ["--workload-file-path", str(workload_path)]
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(benchmark_root),
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **current_host().group_spawn_kwargs(),
            )
            stdout, stderr = await _stream_benchmark_process(
                process, run, namespace=benchmark_namespace, environment=environment
            )
            run["command"] = _display_command("--workload-file-path", "<generated-sharegpt-workload>")
            run["output"] = str(output)
            for name, value in (("stdout", stdout), ("stderr", stderr)):
                run[f"{name}_truncated"] = (
                    bool(run.get(f"{name}_truncated")) or len(value.decode(errors="replace")) > 12000
                )
            run["stdout"] = stdout.decode(errors="replace")[-12000:]
            run["stderr"] = stderr.decode(errors="replace")[-12000:]
            if process.returncode:
                raise RuntimeError(run["stderr"] or run["stdout"] or "llmdbenchmark failed")
            run.update(metrics=_metric_summary(output))
            terminal_status = "succeeded"
        elif run.get("workload_yaml"):
            workload_path = output / "workload.yaml"
            workload_path.write_text(
                _inline_workload_yaml(
                    run["workload_yaml"],
                    model_name,
                    endpoint_url,
                    run.get("sla_targets"),
                    api_key=api_key,
                ),
                encoding="utf-8",
            )
            command = _base_command(output) + ["--workload-file-path", str(workload_path)]
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(benchmark_root),
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **current_host().group_spawn_kwargs(),
            )
            stdout, stderr = await _stream_benchmark_process(
                process, run, namespace=benchmark_namespace, environment=environment
            )
            run["command"] = _display_command("--workload-file-path", "<inline-workload.yaml>")
            run["output"] = str(output)
            for name, value in (("stdout", stdout), ("stderr", stderr)):
                run[f"{name}_truncated"] = (
                    bool(run.get(f"{name}_truncated")) or len(value.decode(errors="replace")) > 12000
                )
            run["stdout"] = stdout.decode(errors="replace")[-12000:]
            run["stderr"] = stderr.decode(errors="replace")[-12000:]
            if process.returncode:
                raise RuntimeError(run["stderr"] or run["stdout"] or "llmdbenchmark failed")
            run.update(metrics=_metric_summary(output))
            terminal_status = "succeeded"
        else:
            command = _base_command(output) + ["--workload", run["workload"]]
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(benchmark_root),
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **current_host().group_spawn_kwargs(),
            )
            stdout, stderr = await _stream_benchmark_process(
                process, run, namespace=benchmark_namespace, environment=environment
            )
            run["command"] = _display_command("--workload", run["workload"], include_overrides=True)
            run["output"] = str(output)
            for name, value in (("stdout", stdout), ("stderr", stderr)):
                run[f"{name}_truncated"] = (
                    bool(run.get(f"{name}_truncated")) or len(value.decode(errors="replace")) > 12000
                )
            run["stdout"] = stdout.decode(errors="replace")[-12000:]
            run["stderr"] = stderr.decode(errors="replace")[-12000:]
            if process.returncode:
                raise RuntimeError(run["stderr"] or run["stdout"] or "llmdbenchmark failed")
            run.update(metrics=_metric_summary(output))
            terminal_status = "succeeded"
    except asyncio.CancelledError:
        if process is not None and process.returncode is None:
            await _terminate_process_group(process)
        terminal_status = "cancelled"
        raise
    except Exception as error:
        run["error"] = _redact_benchmark_error(_benchmark_failure_message(str(error), run))
    finally:
        terminal_finished_at = _now()
        # Publish an explicit collecting signal while the record remains non-terminal.
        run["computing"] = True
        run["phase"] = "collecting"
        _save(run)
        try:
            if kv_capture is not None and kv_capture.session is not None and kv_workspace is not None:
                try:
                    kv_metrics = _metric_summary(kv_workspace)
                except (OSError, ValueError):
                    kv_metrics = {}  # An interrupted report must not prevent probe shutdown.
                try:
                    await asyncio.wait_for(
                        kv_capture.finish(kv_workspace, kv_metrics, terminal_status == "succeeded"),
                        timeout=_KV_CAPTURE_FINISH_TIMEOUT,
                    )
                except TimeoutError:
                    message = "KV capture finalization timed out; continuing without its evidence"
                    logger.warning("Evaluation run %s: %s", run_id, message)
                    _record_benchmark_warning(run, message)
            # Setup failures must not suppress reads from an already monitored endpoint.
            if observability_started_at:
                observability_finished_at = terminal_finished_at
                try:
                    observability = await asyncio.wait_for(
                        collect_benchmark_observability(
                            run["deployment_execution_id"],
                            observability_started_at,
                            observability_finished_at,
                        ),
                        timeout=_OBSERVABILITY_COLLECT_TIMEOUT,
                    )
                    _attach_rate_stage_observability(run, observability)
                    normalized_metrics = run.setdefault("metrics", {})
                    normalized_metrics["observability"] = observability
                    observability_summary = observability.get("summary") or {}
                    observability_derived = observability.get("derived") or {}
                    router_summary = observability.get("router") or {}

                    def router_mean(key: str) -> Any:
                        return (router_summary.get(key) or {}).get("mean")

                    def observed_mean(key: str) -> Any:
                        return (observability_summary.get(key) or {}).get("mean")

                    derived_evidence = observability.get("evidence") or {}
                    role_summary = observability_derived.get("role_summary") or {}
                    prefill_role = role_summary.get("prefill") or {}
                    decode_role = role_summary.get("decode") or {}
                    prefill_pressure = (
                        (prefill_role.get("waiting_requests") or 0) + (prefill_role.get("running_requests") or 0)
                        if prefill_role
                        else None
                    )
                    decode_pressure = (
                        (decode_role.get("waiting_requests") or 0) + (decode_role.get("running_requests") or 0)
                        if decode_role
                        else None
                    )
                    balance_indicator = (
                        (
                            "prefill-bound"
                            if prefill_pressure > decode_pressure
                            else "decode-bound"
                            if decode_pressure > prefill_pressure
                            else "balanced"
                        )
                        if isinstance(prefill_pressure, (int, float)) and isinstance(decode_pressure, (int, float))
                        else None
                    )
                    mechanism_metrics = {
                        key: value
                        for key, value in {
                            "prefix_cache_hit_rate": (observability_summary.get("prefix_cache_hit_percent") or {}).get(
                                "mean"
                            ),
                            "effective_prefix_hit_rate": next(
                                (
                                    value
                                    for value in (
                                        observability_derived.get("avoided_prefill_ratio"),
                                        (observability_summary.get("external_prefix_cache_hit_percent") or {}).get(
                                            "mean"
                                        ),
                                        (observability_summary.get("prefix_cache_hit_percent") or {}).get("mean"),
                                    )
                                    if isinstance(value, (int, float))
                                ),
                                None,
                            ),
                            "hbm_hit_rate": observed_mean("prefix_cache_hit_percent"),
                            "lower_tier_hit_rate": observed_mean("external_prefix_cache_hit_percent"),
                            "miss_rate": next(
                                (
                                    100 - value
                                    for value in (
                                        observability_derived.get("avoided_prefill_ratio"),
                                        observed_mean("external_prefix_cache_hit_percent"),
                                        observed_mean("prefix_cache_hit_percent"),
                                    )
                                    if isinstance(value, (int, float))
                                ),
                                None,
                            ),
                            "effective_cached_prompt_fraction": observability_derived.get("avoided_prefill_ratio"),
                            "cached_prompt_fraction": observability_derived.get("avoided_prefill_ratio"),
                            "prefill_recomputation_avoided": observability_derived.get("avoided_prefill_ratio"),
                            "recomputed_prompt_tokens": observability_derived.get("recomputed_prefill_tokens"),
                            "recomputed_prefill_tokens": observability_derived.get("recomputed_prefill_tokens"),
                            "pd_decision_ratio": observability_derived.get("pd_decision_ratio"),
                            "kv_transfer_success_rate": observability_derived.get("kv_transfer_success_rate"),
                            "kv_transfer_failure_rate": observed_mean("nixl_failed_transfer_rate_rps"),
                            "kv_transfer_success_failure": {
                                key: value
                                for key, value in {
                                    "success_rate_percent": observability_derived.get("kv_transfer_success_rate"),
                                    "failed_transfers_per_second": observed_mean("nixl_failed_transfer_rate_rps"),
                                    "failed_notifications_per_second": observed_mean(
                                        "nixl_failed_notification_rate_rps"
                                    ),
                                }.items()
                                if isinstance(value, (int, float))
                            },
                            "kv_transfer_timeout_errors": observed_mean("nixl_expired_request_rate_rps"),
                            "kv_handoff_status": "active · successful transfers observed"
                            if isinstance(observed_mean("nixl_transfer_rate_rps"), (int, float))
                            and observed_mean("nixl_transfer_rate_rps") > 0
                            else None,
                            "transfer_latency_p50_p95_p99": {
                                key: value
                                for key, value in {
                                    "p50_ms": observed_mean("nixl_transfer_latency_p50_ms"),
                                    "p95_ms": observed_mean("nixl_transfer_latency_p95_ms"),
                                    "p99_ms": observed_mean("nixl_transfer_latency_p99_ms"),
                                }.items()
                                if isinstance(value, (int, float))
                            },
                            "transfer_bandwidth": observed_mean("nixl_transfer_bytes_per_second"),
                            "prefill_endpoint_distribution": observability_derived.get("prefill_endpoint_distribution"),
                            "decode_endpoint_distribution": observability_derived.get("decode_endpoint_distribution"),
                            "index_admissions": router_mean("index_admissions_per_second"),
                            "index_evictions": router_mean("index_evictions_per_second"),
                            "index_lookups": router_mean("index_lookups_per_second"),
                            "matched_blocks_lookup": observability_derived.get("matched_blocks_per_lookup"),
                            "index_lookup_latency": router_mean("index_lookup_latency_p95_ms"),
                            "index_entry_count": router_mean("index_entry_count"),
                            "kv_event_rate": router_mean("kv_event_rate_rps"),
                            "kv_event_errors": router_mean("kv_event_error_rate_rps"),
                            "kv_event_subscriber_coverage": observability_derived.get("kv_event_subscriber_coverage"),
                            "active_subscribers": router_mean("active_subscribers"),
                            "subscriber_recovery": router_mean("subscriber_reconnect_rate_rps"),
                            "precise_index_health": (
                                "healthy · lookup activity observed"
                                if isinstance(router_mean("index_lookups_per_second"), (int, float))
                                and router_mean("index_lookups_per_second") > 0
                                and not (
                                    isinstance(router_mean("kv_event_error_rate_rps"), (int, float))
                                    and router_mean("kv_event_error_rate_rps") > 0
                                )
                                else None
                            ),
                            "offloaded_bytes": observability_derived.get("offloaded_bytes"),
                            "restored_bytes": observability_derived.get("restored_bytes"),
                            "offload_bandwidth": observed_mean("kv_offload_bytes_per_second"),
                            "restore_bandwidth": observed_mean("kv_restore_bytes_per_second"),
                            "hbm_cache_utilization": observed_mean("gpu_cache_usage_percent")
                            or observed_mean("kv_cache_usage_percent"),
                            "cpu_cache_utilization": observed_mean("cpu_cache_usage_percent"),
                            "epp_scheduler_latency": router_mean("scheduler_latency_p95_ms"),
                            "plugin_latency": router_mean("plugin_latency_p95_ms"),
                        }.items()
                        if value not in (None, [], {})
                    }
                    system_metrics = {
                        key: value
                        for key, value in {
                            "per_pod_requests_s": observability.get("per_pod"),
                            "per_pod_output_tokens_s": observability.get("per_pod"),
                            "in_flight_tokens": observability.get("per_endpoint"),
                            "recomputed_tokens_s": observability_derived.get("recomputed_token_rate_tps"),
                            "prefill_accelerator_utilization": prefill_role.get("gpu_utilization_percent"),
                            "prefill_running_requests": prefill_role.get("running_requests"),
                            "prefill_queue": prefill_role.get("waiting_requests"),
                            "prefill_pressure": prefill_pressure,
                            "decode_accelerator_utilization": decode_role.get("gpu_utilization_percent"),
                            "decode_active_requests": decode_role.get("running_requests"),
                            "decode_kv_utilization": decode_role.get("kv_cache_usage_percent"),
                            "decode_pressure": decode_pressure,
                            "pd_balance_gap": abs(prefill_pressure - decode_pressure)
                            if isinstance(prefill_pressure, (int, float)) and isinstance(decode_pressure, (int, float))
                            else None,
                            "prefill_bound_decode_bound_indicator": balance_indicator,
                            "accelerator_utilization": observed_mean("gpu_utilization_percent"),
                            "hbm_usage": observed_mean("gpu_memory_usage_bytes")
                            or observed_mean("gpu_framebuffer_used_bytes"),
                            "cpu_memory_usage": observed_mean("cpu_memory_usage_bytes"),
                            "cpu_cache_usage": observed_mean("cpu_cache_usage_percent"),
                            "cpu_utilization": observability.get("per_pod"),
                            "transfer_bandwidth": observed_mean("nixl_transfer_bytes_per_second"),
                            "filesystem_read_write_latency": observability.get("per_pod"),
                            "queue_depth": observed_mean("queue_depth"),
                            "restore_traffic": observed_mean("kv_restore_bytes_per_second"),
                        }.items()
                        if value not in (None, [], {})
                    }
                    normalized_metrics.update(
                        {
                            key: value
                            for key, value in {
                                "prefix_cache_hit_rate": (
                                    observability_summary.get("prefix_cache_hit_percent") or {}
                                ).get("mean"),
                                "token_load_cv": observability_derived.get("token_load_cv"),
                                "request_destination_distribution": observability_derived.get(
                                    "request_destination_distribution"
                                ),
                                "avoided_prefill_ratio": observability_derived.get("avoided_prefill_ratio"),
                                "recomputed_prefill_tokens": observability_derived.get("recomputed_prefill_tokens"),
                                "per_pod": observability.get("per_pod"),
                                "per_endpoint": observability.get("per_endpoint"),
                                "routing_evidence": {
                                    "router": observability.get("router") or {},
                                    "availability": observability.get("availability") or {},
                                    "metric_sources": observability.get("metric_sources") or {},
                                },
                                "evidence_contract": derived_evidence,
                                "mechanism_metrics": mechanism_metrics,
                                "system_metrics": system_metrics,
                            }.items()
                            if value not in (None, [], {})
                        }
                    )
                    run["monitoring"] = {
                        **run.get("monitoring", {}),
                        "preparation": dict(run.get("monitoring", {})),
                        "status": "partial"
                        if observability["status"] == "available" and observability.get("flow_status") == "unavailable"
                        else observability["status"],
                        "window": observability["window"],
                        "message": observability.get("flow_reason") or observability.get("reason"),
                    }
                except Exception as monitoring_error:
                    run["monitoring"] = {
                        **run.get("monitoring", {}),
                        "status": "unavailable",
                        "message": str(monitoring_error) or "Benchmark observability collection timed out",
                    }
            if run.get("monitoring"):
                run.setdefault("metrics", {}).setdefault(
                    "observability",
                    {
                        "status": "unavailable",
                        "reason": run["monitoring"].get("message"),
                        "series": [],
                        "summary": {},
                    },
                )
            # Persist historical evidence before releasing any benchmark storage.
            # Deployment/PVC cleanup failures must not discard collected monitoring.
            if observability_started_at:
                snapshot_cluster_id = _resolve_run_cluster_id(run, run.get("deployment_execution_id") or "")
                if run.get("cluster_session_id") or snapshot_cluster_id:
                    try:
                        run["resource_snapshot"] = await asyncio.wait_for(
                            _kubernetes_resource_snapshot(
                                run.get("cluster_session_id"),
                                benchmark_namespace,
                                (run.get("hardware_profile") or {}).get("id"),
                                cluster_id=snapshot_cluster_id,
                            ),
                            timeout=30.0,
                        )
                    except Exception as snapshot_error:
                        run["resource_snapshot_error"] = (
                            _redact_benchmark_error(str(snapshot_error)) or "Resource snapshot timed out"
                        )
            run["status"] = terminal_status
            run["finished_at"] = terminal_finished_at
            run.pop("computing", None)
            run["phase"] = terminal_status
            try:
                # Copy on the event loop; a timed-out worker must never read the
                # live record while the loop continues mutating/saving it.
                candidate = deepcopy(run)
                enriched = await asyncio.wait_for(
                    asyncio.to_thread(_enriched_benchmark_snapshot, candidate),
                    timeout=_BENCHMARK_ENRICH_TIMEOUT,
                )
                run.clear()
                run.update(enriched)
            except TimeoutError:
                message = "Benchmark result enrichment timed out; saving unenriched evidence"
                logger.warning("Evaluation run %s: %s", run_id, message)
                _record_benchmark_warning(run, message)
            try:
                await asyncio.wait_for(
                    verify_benchmark_context(run),
                    timeout=_BENCHMARK_VERIFY_TIMEOUT,
                )
            except TimeoutError:
                message = "Benchmark context verification timed out; saving the terminal result"
                logger.warning("Evaluation run %s: %s", run_id, message)
                _record_benchmark_warning(run, message)
        except asyncio.CancelledError:
            logger.info("Post-run collection was cancelled for evaluation run %s", run_id)
        except Exception:
            # Reporting/enrichment failures must not leave the record non-terminal.
            logger.exception("Post-run finalization failed for evaluation run %s", run_id)
        finally:
            run["status"] = terminal_status
            run["finished_at"] = terminal_finished_at
            run.pop("computing", None)
            run["phase"] = terminal_status
            _save(run)
        if managed_standup_cm and benchmark_namespace and environment:
            await _cleanup_standup_parameters_configmap(benchmark_namespace, environment)
        if benchmark_namespace and environment:
            if cleanup_pvc_resources:
                await _cleanup_benchmark_storage(
                    benchmark_namespace,
                    benchmark_volume,
                    environment,
                    cleanup_pvc_resources=True,
                )
            else:
                await _cleanup_benchmark_storage(benchmark_namespace, benchmark_volume, environment)
        _tasks.pop(run_id, None)


@owned_execution("workflow")
async def _execute_workflow(workflow_id: str) -> None:
    workflow = _get("workflow", workflow_id)
    if workflow is None or workflow.get("status") in _TERMINAL_EVALUATE_STATUSES:
        return
    _active_workflows[workflow_id] = workflow
    try:
        while True:
            deployment = _store.get_run(workflow["deployment_run_id"])
            if deployment is None:
                raise ValueError("deployment run is no longer available")
            ready_case = next(
                (case for case in deployment.cases if case.status.value == "ready" and case.execution_id), None
            )
            if ready_case:
                evaluation_id = workflow.get("evaluation_run_id")
                if not evaluation_id:
                    evaluation = await create_run(
                        EvaluateRunRequest(
                            deployment_execution_id=ready_case.execution_id,
                            harness=workflow["harness"],
                            workload=workflow["workload"],
                            parallelism=workflow["parallelism"],
                            benchmark_source=workflow.get("benchmark_source"),
                        )
                    )
                    _link_evaluation_benchmark(workflow, workflow, evaluation)
                    evaluation_id = evaluation["id"]
                    workflow.update(status="benchmarking", evaluation_run_id=evaluation_id)
                    _save(workflow)
                while True:
                    evaluated = _get("benchmark", evaluation_id)
                    if evaluated is None:
                        raise ValueError("evaluation run is no longer available")
                    if evaluated and evaluated["status"] in _TERMINAL_EVALUATE_STATUSES:
                        workflow.update(
                            status=evaluated["status"],
                            metrics=evaluated.get("metrics", {}),
                            error=evaluated.get("error"),
                            finished_at=_now(),
                        )
                        return
                    await asyncio.sleep(3)
            if deployment.status.value in {"failed", "cancelled", "cleaned"}:
                raise ValueError(f"deployment ended with status {deployment.status.value}")
            await asyncio.sleep(3)
    except asyncio.CancelledError:
        workflow.update(
            status="cancelling" if workflow.get("status") == "cancelling" else "cancelled", finished_at=_now()
        )
        raise
    except Exception as error:
        workflow.update(status="failed", error=str(error), finished_at=_now())
    finally:
        _save(workflow)
        _workflow_tasks.pop(workflow_id, None)
        _active_workflows.pop(workflow_id, None)


@router.post(
    "/runs",
    status_code=202,
    summary="Start a benchmark run against a ready deployment execution or a published Model Service.",
    description=(
        "Start a benchmark using the same runner, monitoring, KV collection and analysis as deployment workflows. "
        "Set exactly one of deployment_execution_id (a specific deployment) or model_service_group_id (a published "
        "Model Service; resolves to one of its currently healthy, authorized members and routes through the "
        "cluster's shared Gateway using its published name and api_key, the same path real clients use -- "
        "404 if missing, 409 if no member is currently healthy/authorized). "
        "Requires a ready execution and its active cluster session (404 if missing; 409 if not ready or the session "
        "is invalid). Requires healthy serving scrapes before traffic, reusing existing targets or enabling monitors. "
        "Preparation uses wait_timeout_seconds (600 seconds when unset); failure stops the run before traffic. "
        "Reads existing KV instrumentation "
        "when supported; never installs probes or redeploys the model. Persists deployment facts and completion-time "
        "resources without taking lifecycle ownership of an existing deployment. Returns the queued run with HTTP 202."
    ),
    operation_id="create_evaluate_run",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
    response_model=BenchmarkRunResponse,
    response_model_exclude_unset=True,
)
async def create_run(request: EvaluateRunRequest, http_request: Request = None) -> dict:
    model_service_published_name: str | None = None
    deployment_execution_id = request.deployment_execution_id
    if request.model_service_group_id:
        deployment_execution_id, model_service_published_name = resolve_model_service_target(
            request.model_service_group_id, http_request
        )
    execution = _store.get_execution(deployment_execution_id)
    if execution is None:
        raise HTTPException(status_code=404, detail="deployment execution not found")
    if execution.status != DeploymentStatus.READY or execution.endpoint is None:
        raise HTTPException(status_code=409, detail="deployment execution must be ready before evaluation")
    session_id = execution.provenance.get("cluster_session_id")
    if request.cluster_session_id and request.cluster_session_id != session_id:
        raise HTTPException(status_code=409, detail="evaluation session must match the deployment session")
    try:
        if session_id:
            deployment_runtime_overrides(session_id)
            benchmark_runtime = _cluster_benchmark_runtime(session_id)
        else:
            raise ValueError("benchmark requires an explicit active cluster session")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    run = {
        "kind": "benchmark",
        "id": str(uuid4()),
        "status": "queued",
        "created_at": _now(),
        **request.model_dump(),
        "deployment_execution_id": deployment_execution_id,
        "model_service_published_name": model_service_published_name,
        "cluster_session_id": session_id,
        "deployment_ownership": "existing-endpoint",
        "cluster_id": execution.provenance.get("cluster_server_id") or sessions.get_session(session_id).server_id,
        "owner_user_id": owner_for_create(current_principal(http_request)),
        # The request's repository/revision is retained as user intent for
        # compatibility, but execution always uses the cluster-owned checkout.
        "benchmark_runtime": benchmark_runtime,
    }
    run["benchmark"] = request.model_dump(include=set(BenchmarkSpec.model_fields))
    run["timing"] = benchmark_timing(request)
    run["wait_timeout_seconds"] = run["timing"]["timeout_seconds"]
    if request.api_key:
        # Run-only, in-memory: never part of the persisted run dict.
        _run_api_keys[run["id"]] = request.api_key
    _hydrate_benchmark_context(run)
    if "specification_file" not in request.model_fields_set:
        run["specification_file"] = os.environ.get("LLM_D_BENCH_SPECIFICATION_FILE") or _guide_benchmark_specification(
            run.get("guide")
        )
    run["benchmark"]["specification_file"] = run["specification_file"]
    _save(run)
    _tasks[run["id"]] = asyncio.create_task(_execute(run["id"]))
    return run


@router.post(
    "/timing-estimate",
    summary="Estimate benchmark time and resolve its automatic execution budget",
    operation_id="estimate_benchmark_timing",
    response_model=BenchmarkTimingResponse,
    responses=evaluation_problem_responses(401, 403, 422),
)
async def estimate_benchmark_timing(request: BenchmarkSpec) -> dict:
    """Preview a configuration-only estimate without reading or creating cluster resources."""
    return benchmark_timing(request)


@router.post(
    "/workflow-runs",
    status_code=202,
    summary=(
        "Start a simple deployment-plus-benchmark workflow that first creates an optimized baseline deployment, "
        "then benchmarks it."
    ),
    description=(
        "Start a simple deployment-plus-benchmark workflow that first creates an optimized baseline deployment, "
        "then benchmarks it. Use this for quick end-to-end workflow tests."
    ),
    operation_id="create_evaluate_workflow_run",
    responses=evaluation_problem_responses(401, 403, 409, 422),
    response_model=EvaluationWorkflowResponse,
    response_model_exclude_unset=True,
)
async def create_workflow_run(request: EvaluateWorkflowRequest, http_request: Request = None) -> dict:
    try:
        deployment_runtime_overrides(request.cluster_session_id)
        benchmark_runtime = _cluster_benchmark_runtime(request.cluster_session_id)
        content = {
            "model": {"name": request.model},
            "decode": {"replicaCount": request.replicas, "tensorParallelSize": request.tensor_parallel_size},
            "runtime": {**({"image": request.image} if request.image else {})},
        }
        configuration = DeployableConfiguration(
            type="optimized-baseline",
            provider_ref="optimized-baseline",
            format="helm",
            content=content,
            checksum=configuration_checksum(content),
        )
        deployment = await deployment_run_manager.start_run(
            DeploymentRunCreateRequest(
                configurations=[configuration],
                provenance={"cluster_session_id": request.cluster_session_id, "evaluate_workflow": True},
            ),
            owner_user_id=owner_for_create(current_principal(http_request)),
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    workflow = {
        "kind": "workflow",
        "deployment_ownership": "evaluation",
        "id": str(uuid4()),
        "status": "deploying",
        "created_at": _now(),
        "deployment_run_id": deployment.id,
        "cluster_id": getattr(require_active_session(request.cluster_session_id), "server_id", None),
        "owner_user_id": owner_for_create(current_principal(http_request)),
        "model": request.model,
        "harness": request.harness,
        "workload": request.workload,
        "parallelism": request.parallelism,
        "benchmark_runtime": benchmark_runtime,
    }
    _save(workflow)
    _workflow_tasks[workflow["id"]] = asyncio.create_task(_execute_workflow(workflow["id"]))
    return workflow


@router.post(
    "/evaluations",
    status_code=202,
    summary=(
        "Start a multi-configuration evaluation workflow that can deploy, benchmark, compare, and optionally "
        "baseline several published configuration artifacts."
    ),
    description=(
        "Queue deployment, benchmarking and comparison of published configuration artifacts. Independently deployed "
        "DS cases instead return awaiting_review with frozen prepared_plans; "
        "confirm their exact digests before any deployment starts. "
        "PD baselines default to the total prefill plus decode GPU budget divided by the effective baseline TP "
        "(source decode TP unless overridden). Explicit baseline replicas take precedence, including unequal budgets; "
        "same-pod Kubernetes Service comparisons do not create replicas. Returns 409 before queueing if an automatic "
        "PD budget cannot be represented exactly with 1-32 replicas; existing evaluation snapshots are unchanged."
    ),
    operation_id="create_evaluation",
    responses=evaluation_problem_responses(401, 403, 409, 422, 503),
    response_model=EvaluationWorkflowResponse,
    response_model_exclude_unset=True,
)
async def create_evaluation(request: EvaluationCreateRequest, http_request: Request = None) -> dict:
    try:
        deployment_runtime_overrides(request.cluster_session_id)
        session = require_active_session(request.cluster_session_id)
        principal = current_principal(http_request)
        cluster_id = getattr(session, "server_id", None)
        require_cluster_access(principal, cluster_id)
        if (
            principal is not None
            and principal.role_permissions
            and cluster_id
            and not authorize(principal, "evaluate:workflow:create", target_cluster_id=cluster_id).allowed
        ):
            raise ForbiddenError("cluster is not accessible")
        deployment_source = cluster_deployment_source(session)
        benchmark_runtime = _cluster_benchmark_runtime(request.cluster_session_id)
        artifacts = {}
        for plan in request.benchmark_plans:
            artifact_id = plan.configuration_artifact_id
            artifact = get_configuration_artifact(artifact_id)
            if artifact is None:
                raise ValueError(f"configuration artifact is not available for benchmark plan {plan.id}")
            _validate_evaluation_capacity(artifact.deployable_configuration)
            if "kubernetes-service" in plan.baseline_types and not provider_supports(
                artifact.deployable_configuration.provider_ref, "supports_kubernetes_service_baseline"
            ):
                raise ValueError(
                    f"kubernetes-service baseline is not supported for "
                    f"{artifact.deployable_configuration.provider_ref} configurations"
                )
            artifacts[artifact_id] = artifact
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    workflow = {
        "kind": "workflow",
        "deployment_ownership": "evaluation",
        "id": str(uuid4()),
        "name": request.name,
        "status": "queued",
        "created_at": _now(),
        "cluster_session_id": request.cluster_session_id,
        "cluster_id": getattr(session, "server_id", None),
        "owner_user_id": owner_for_create(current_principal(http_request)),
        "benchmark_runtime": benchmark_runtime,
        "deployment_source": deployment_source,
        "runtime": request.runtime.model_dump(mode="json"),
        "configuration_artifacts": {
            artifact_id: artifact.deployable_configuration.checksum for artifact_id, artifact in artifacts.items()
        },
        "benchmark_plans": [plan.model_dump(mode="json") for plan in request.benchmark_plans],
        "compare_configurations": request.compare_configurations,
        "cases": _evaluation_cases(request, artifacts),
        "report": None,
    }
    for case in workflow["cases"]:
        if case["kind"] != "baseline":
            continue
        if case.get("baseline_type") == "kubernetes-service":
            # Reuses its sibling Guide case's own deployment execution instead of
            # provisioning a second stack -- see _execute_shared_pods_baseline_case.
            continue
        source_plan = next(
            plan
            for plan in request.benchmark_plans
            if plan.id == case.get("benchmark_plan_id") or plan.id in case["workload_ids"]
        )
        source_artifact_id = source_plan.configuration_artifact_id
        source_artifact = artifacts[source_artifact_id]
        try:
            baseline = baseline_configuration(
                source_artifact.deployable_configuration,
                case.get("baseline_type", "direct-vllm"),
                case["workload_ids"],
                source_artifact_id,
                case.get("baseline_parameters"),
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        case["deployment_configuration"] = baseline.model_dump(mode="json")
    try:
        workflow["namespace_claim_ids"] = request.namespace_claim_ids
        _apply_requested_target_namespaces(
            workflow,
            request.target_namespaces,
            cluster_id=workflow.get("cluster_id"),
            include_prepared_plans=False,
        )
        await _prepare_evaluation_plans(workflow)
        if workflow["status"] != "awaiting_review":
            await _preflight_evaluation_permissions(
                workflow,
                cluster_id=workflow.get("cluster_id"),
                owner_user_id=workflow.get("owner_user_id"),
                requested_namespaces=request.target_namespaces,
                include_prepared_plans=False,
            )
        _save(workflow)
        if workflow["status"] != "awaiting_review":
            _workflow_tasks[workflow["id"]] = asyncio.create_task(_execute_evaluation(workflow["id"]))
    except Exception as error:
        handled = _permission_preflight_error_response(error)
        if handled is not None:
            return handled
        if isinstance(error, (OSError, RuntimeError, TypeError, ValueError)):
            raise HTTPException(status_code=503, detail=f"evaluation could not be queued: {error}") from error
        raise
    return workflow


@router.post(
    "/evaluations/{workflow_id}/confirm",
    status_code=202,
    operation_id="confirm_evaluation_plans",
    summary="Confirm frozen Evaluation deployment plans",
    description=(
        "Confirm all reviewed plan digests for an owner-accessible awaiting_review Evaluation. Explicitly acknowledge "
        "unknown scheduling constraints. Queues the existing sequential workflow; every deployment rechecks its "
        "frozen plan before cluster mutation. Missing, changed or failed plans return 409. "
        "This does not reserve resources or certify KV transfer."
    ),
    response_model=EvaluationWorkflowResponse,
    response_model_exclude_unset=True,
    responses=evaluation_problem_responses(401, 403, 404, 409, 422, 503),
)
@owned_control("workflow")
async def confirm_evaluation_plans(workflow_id: str, request: EvaluationPlanConfirmation, http_request: Request):
    from llm_d_lens.db.dao.deployment_plan import DeploymentPlanDao

    stored = _get("workflow", workflow_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    workflow = deepcopy(stored)
    principal = current_principal(http_request)
    if workflow.get("owner_user_id") != owner_for_create(principal):
        raise HTTPException(status_code=403, detail="Only the plan owner can confirm this Evaluation")
    cluster_id = workflow.get("cluster_id")
    require_cluster_access(principal, cluster_id)
    if (
        principal is not None
        and principal.role_permissions
        and cluster_id
        and not authorize(principal, "evaluate:workflow:create", target_cluster_id=cluster_id).allowed
    ):
        raise ForbiddenError("cluster is not accessible")
    _require_evaluate_record(
        principal,
        workflow,
        permission="evaluate:workflow:create",
        resource_type="evaluate_workflow",
        detail="Evaluation is not accessible",
    )
    if workflow["status"] != "awaiting_review":
        raise HTTPException(status_code=409, detail="Evaluation is not awaiting plan review")
    required = {item["id"]: item["digest"] for item in workflow.get("prepared_plans", [])}
    if not required or request.plan_digests != required:
        raise HTTPException(status_code=409, detail="Reviewed Evaluation plan digests do not match")
    for plan_id, digest in required.items():
        plan = DeploymentPlanDao().get(plan_id)
        if (
            plan is None
            or plan.digest != digest
            or plan.owner_user_id != workflow.get("owner_user_id")
            or plan.cluster_id != workflow.get("cluster_id")
        ):
            raise HTTPException(status_code=409, detail="Prepared Evaluation plan is unavailable")
        if (
            plan.preflight["status"] == "fail"
            or plan.preflight["status"] == "unknown"
            and not request.acknowledge_unknown
        ):
            raise HTTPException(status_code=409, detail="Preflight failed or unknown constraints were not acknowledged")
    try:
        workflow["namespace_claim_ids"] = {**(workflow.get("namespace_claim_ids") or {}), **request.namespace_claim_ids}
        # Confirmation can happen long after preparation; extend every still-unconsumed plan
        # claim before the workflow waits for execution.
        for plan_id in {item["id"] for item in workflow.get("prepared_plans", [])}:
            plan = DeploymentPlanDao().get(plan_id)
            if plan is not None and getattr(plan, "run_id", None) is None:
                await _renew_prepared_plan_claim(workflow, plan)
        await _preflight_evaluation_permissions(
            workflow,
            cluster_id=workflow.get("cluster_id"),
            owner_user_id=workflow.get("owner_user_id"),
            requested_namespaces=request.target_namespaces,
            include_prepared_plans=True,
        )
    except Exception as error:
        handled = _permission_preflight_error_response(error)
        if handled is not None:
            return handled
        raise
    workflow.update(status="queued", acknowledge_unknown=request.acknowledge_unknown)
    _save(workflow)
    _workflow_tasks[workflow_id] = asyncio.create_task(_execute_evaluation(workflow_id))
    return workflow


_DEFAULT_EVALUATION_RETRY_REQUEST = EvaluationRetryRequest()


@router.post(
    "/workflow-runs/{workflow_id}/retry",
    status_code=202,
    summary="Retry a failed or cancelled multi-workload evaluation workflow.",
    description=(
        "Retry a failed or cancelled multi-workload evaluation workflow. "
        "Retain succeeded cases and reusable Ready executions. Cases needing a new reviewed deployment receive "
        "fresh plans and return in awaiting_review; confirm their exact digests before execution. Otherwise the "
        "workflow is queued. Preparation failure returns 409 without replacing the historical workflow."
    ),
    operation_id="retry_evaluation_workflow",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422, 503),
    response_model=EvaluationWorkflowResponse,
    response_model_exclude_unset=True,
)
@owned_control("workflow")
async def retry_workflow_run(
    workflow_id: str,
    request: Annotated[EvaluationRetryRequest, Body()] = _DEFAULT_EVALUATION_RETRY_REQUEST,
    http_request: Request = None,
) -> dict:
    workflow = deepcopy(_get("workflow", workflow_id))
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    principal = current_principal(http_request)
    if not workflow.get("cluster_id") and workflow.get("cluster_session_id"):
        bound_session = sessions.get_session(workflow["cluster_session_id"])
        if bound_session and getattr(bound_session, "server_id", None):
            workflow["cluster_id"] = bound_session.server_id
    if workflow.get("cluster_id"):
        _require_workflow_action_access(
            principal,
            workflow,
            permission="evaluate:run:retry",
            detail="evaluate workflow run is not accessible",
        )
    if workflow.get("status") not in {"failed", "cancelled"} or "cases" not in workflow:
        raise HTTPException(
            status_code=409, detail="only failed or cancelled multi-workload evaluations can be retried"
        )
    try:
        _rebind_retry_session(workflow)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=f"Evaluation cannot be retried: {error}") from error
    if not workflow.get("cluster_id") and workflow.get("cluster_session_id"):
        rebound = sessions.get_session(workflow["cluster_session_id"])
        if rebound and getattr(rebound, "server_id", None):
            workflow["cluster_id"] = rebound.server_id
    _require_workflow_action_access(
        principal,
        workflow,
        permission="evaluate:run:retry",
        detail="evaluate workflow run is not accessible",
    )
    retry_request = request if isinstance(request, EvaluationRetryRequest) else EvaluationRetryRequest()
    workflow["namespace_claim_ids"] = {
        **(workflow.get("namespace_claim_ids") or {}),
        **retry_request.namespace_claim_ids,
    }
    try:
        requested_namespaces = _validate_requested_target_namespaces(
            retry_request.target_namespaces,
            cluster_id=workflow.get("cluster_id"),
            cases=workflow.get("cases", []),
            owner_user_id=workflow.get("owner_user_id"),
            claim_ids=workflow["namespace_claim_ids"],
        )
    except Exception as error:
        handled = _permission_preflight_error_response(error)
        if handled is not None:
            return handled
        raise
    for case in workflow["cases"]:
        case.pop("cancel_requested", None)
        case.pop("pool_exhausted", None)
        case.pop("admin_handoff", None)
    workflow.pop("pool_exhausted", None)
    workflow.pop("admin_handoff", None)
    # Validate every retried configuration before deleting any previous deployment.
    for case in workflow["cases"]:
        if case["status"] == "succeeded" or (
            case.get("kind") == "baseline" and case.get("baseline_type") == "kubernetes-service"
        ):
            continue
        if not case.get("deployment_run_id"):
            continue
        try:
            _case_configuration(workflow, case)
        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Case {case['id']} cannot be retried: {error}. "
                    "Publish the intended configuration again and create a new evaluation; "
                    "the historical run has not been changed."
                ),
            ) from error
    # A failed same-pod baseline can only resume without rerunning its candidate when that
    # candidate's execution was explicitly preserved and is still Ready. Otherwise reset both
    # cases so retry recreates the pods, reruns the routed candidate, then performs the genuine
    # Kubernetes Service round-robin comparison on that new identical execution.
    cleaned_previous_deployments: set[str] = set()
    for baseline in (
        item
        for item in workflow["cases"]
        if item.get("baseline_type") == "kubernetes-service" and item.get("status") != "succeeded"
    ):
        guide = next(
            (item for item in workflow["cases"] if item["id"] == baseline.get("dependent_guide_case_id")),
            None,
        )
        execution = _store.get_execution(guide.get("execution_id")) if guide and guide.get("execution_id") else None
        if guide and (
            execution is None or execution.status != DeploymentStatus.READY or _has_phase1_cleanup(execution)
        ):
            previous_run_id = guide.get("deployment_run_id")
            if previous_run_id and previous_run_id not in cleaned_previous_deployments:
                cleaned_previous_deployments.add(previous_run_id)
                await _delete_previous_evaluation_deployment(workflow, guide, previous_run_id)
            _clear_owned_case_namespace(workflow, guide, requested_namespaces)
            guide.update(
                status="queued",
                cancel_requested=False,
                error=None,
                deployment_run_id=None,
                evaluation_run_id=None,
                deployment_case_id=None,
                execution_id=None,
                namespace=None,
                endpoint=None,
            )
    for case in workflow["cases"]:
        if case["status"] == "succeeded":
            continue
        if case["kind"] == "baseline" and case.get("baseline_type") == "kubernetes-service":
            # Reuses its sibling Guide case's deployment execution -- nothing to resolve here;
            # _execute_shared_pods_baseline_case re-derives it fresh on the next run.
            case.update(
                status="queued",
                error=None,
                evaluation_run_id=None,
                execution_id=None,
                namespace=None,
                endpoint=None,
            )
            continue
        deployment, ready_case = _ready_deployment_case(workflow_id, case)
        if ready_case is not None:
            case.update(
                status="benchmarking",
                error=None,
                evaluation_run_id=None,
                deployment_run_id=deployment.id,
                deployment_case_id=ready_case.id,
                execution_id=ready_case.execution_id,
            )
        else:
            previous_run_id = case.get("deployment_run_id")
            if previous_run_id and previous_run_id not in cleaned_previous_deployments:
                cleaned_previous_deployments.add(previous_run_id)
                await _delete_previous_evaluation_deployment(workflow, case, previous_run_id)
            try:
                _case_configuration(workflow, case)
            except ValueError as error:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Case {case['id']} cannot be retried: {error}. "
                        "Publish the intended configuration again and create a new evaluation; "
                        "the historical run has not been changed."
                    ),
                ) from error
            _clear_owned_case_namespace(workflow, case, requested_namespaces)
            case.update(
                status="queued",
                cancel_requested=False,
                error=None,
                deployment_run_id=None,
                evaluation_run_id=None,
                deployment_case_id=None,
                execution_id=None,
                namespace=None,
                endpoint=None,
            )
    workflow.update(status="queued", error=None, report=None, finished_at=None)
    try:
        _apply_requested_target_namespaces(
            workflow,
            requested_namespaces,
            cluster_id=workflow.get("cluster_id"),
            include_prepared_plans=False,
            only_pending=True,
        )
        await _prepare_evaluation_plans(workflow)
        if workflow["status"] != "awaiting_review":
            await _preflight_evaluation_permissions(
                workflow,
                cluster_id=workflow.get("cluster_id"),
                owner_user_id=workflow.get("owner_user_id"),
                requested_namespaces=requested_namespaces,
                include_prepared_plans=False,
                only_pending=True,
            )
    except Exception as error:
        handled = _permission_preflight_error_response(error)
        if handled is not None:
            return handled
        if isinstance(error, ValueError):
            raise HTTPException(status_code=409, detail=f"Evaluation retry requires a new plan: {error}") from error
        raise
    _save(workflow)
    if workflow["status"] != "awaiting_review":
        _workflow_tasks[workflow_id] = asyncio.create_task(_execute_evaluation(workflow_id))
    return workflow


_cancellation_locks: dict[str, asyncio.Lock] = {}


def _deployment_owned(workflow: dict, case: dict) -> bool:
    # Standalone /runs always borrow endpoints, even if that service was originally
    # created by some other evaluation. Only this workflow's recorded links own it.
    return (
        workflow.get("deployment_ownership", "evaluation") == "evaluation"
        and case.get("deployment_ownership", "evaluation") == "evaluation"
    )


def _cancel_targets(workflow: dict, case_id: str | None) -> list[dict]:
    cases = workflow.get("cases") or [workflow]
    if case_id is None:
        return cases
    selected = next((case for case in cases if case["id"] == case_id), None)
    if selected is None:
        raise HTTPException(status_code=404, detail="evaluation case not found")
    targets = [selected]
    # Same-pod baselines and suite scenarios cannot keep using a removed service.
    while True:
        ids = {case["id"] for case in targets}
        deployments = {case.get("deployment_run_id") for case in targets if _deployment_owned(workflow, case)} - {None}
        linked = [
            case
            for case in cases
            if case not in targets
            and (
                case.get("dependent_guide_case_id") in ids
                or case["id"] in {item.get("dependent_guide_case_id") for item in targets}
                or (_deployment_owned(workflow, case) and case.get("deployment_run_id") in deployments)
            )
        ]
        if not linked:
            return targets
        targets.extend(linked)


@owned_control("workflow")
async def _cancel_evaluation(workflow: dict, case_id: str | None = None) -> dict:
    async with _cancellation_locks.setdefault(workflow["id"], asyncio.Lock()):
        workflow = _active_workflows.get(workflow["id"]) or _get("workflow", workflow["id"]) or workflow
        _restore_deployment_links(workflow)
        targets = _cancel_targets(workflow, case_id)
        for target_case in targets:
            run_id = target_case.get("evaluation_run_id")
            if run_id and _run_is_collecting(_get("benchmark", run_id)):
                # A linked benchmark is finalizing its own outcome; leave the
                # workflow and that run untouched, matching simulation.
                return {"id": case_id or workflow["id"], "status": "already_finalizing"}
        parent = _workflow_tasks.get(workflow["id"])
        interrupt_parent = (
            case_id is None
            or workflow.get("active_case_id") in {case["id"] for case in targets}
            or (workflow.get("status") == "cancelling" and workflow.get("cancellation_scope") == case_id)
        )
        if interrupt_parent:
            workflow["cancellation_scope"] = case_id
        was_running = parent is not None and not parent.done()
        workflow["status"] = "cancelling" if interrupt_parent else workflow["status"]
        tasks = []
        for case in targets:
            case["cancel_requested"] = True
            if case.get("status") not in _TERMINAL_EVALUATE_STATUSES:
                case["status"] = "cancelling"
            run_id = case.get("evaluation_run_id")
            run = _get("benchmark", run_id) if run_id else None
            if run and run.get("status") not in _TERMINAL_EVALUATE_STATUSES:
                run["status"] = "cancelling"
                _save(run)
            task = _tasks.get(run_id)
            if task and not task.done():
                task.cancel()
                tasks.append(task)
        if interrupt_parent and was_running:
            parent.cancel()
            tasks.append(parent)
        _save(workflow)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        _restore_deployment_links(workflow)
        targets = _cancel_targets(workflow, case_id)
        for case in targets:
            case["cancel_requested"] = True
        # Re-read links after awaiting provisioning cancellation: creation can finish
        # while the cancellation request is arriving.
        deployment_ids = {case.get("deployment_run_id") for case in targets if _deployment_owned(workflow, case)} - {
            None
        }
        errors = []
        for deployment_id in deployment_ids:
            matching_owned_cases = [
                case
                for case in targets
                if case.get("deployment_run_id") == deployment_id and _deployment_owned(workflow, case)
            ]
            if (
                matching_owned_cases
                and any(case.get("cleanup_status") == "pending_admin_cleanup" for case in matching_owned_cases)
                and _store.get_run(deployment_id) is None
            ):
                continue
            try:
                # The cancelling cases and runs are still unfinished here and would make the evaluate
                # usage probe block the very cleanup this cancellation performs.
                with exempt_usage("evaluate"):
                    await deployment_run_manager.worker_for_run(deployment_id).cancel_evaluation_deployment(
                        deployment_id
                    )
            except DeploymentCleanupPermissionDenied as cleanup_handoff_error:
                matching_cases = [
                    case
                    for case in targets
                    if case.get("deployment_run_id") == deployment_id
                    and case.get("baseline_type") != "kubernetes-service"
                ]
                for target_case in matching_cases or targets[:1]:
                    _record_case_cleanup_handoff(workflow, target_case, cleanup_handoff_error)
            except Exception as error:
                errors.append(f"{deployment_id}: {error}")
        for case in targets:
            run_id = case.get("evaluation_run_id")
            run = _get("benchmark", run_id) if run_id else None
            if run and run.get("status") not in _TERMINAL_EVALUATE_STATUSES:
                run.update(status="cancelled", finished_at=_now())
                _save(run)
            if case.get("status") not in _TERMINAL_EVALUATE_STATUSES:
                case.update(status="cancelling" if errors else "cancelled", finished_at=None if errors else _now())
        # Prepared plans and queued cases own pool Leases that no deployment consumed.
        await _release_unconsumed_evaluation_claims(workflow, targets)
        if errors:
            workflow["cancellation_error"] = "; ".join(errors)
            _save(workflow)
            raise HTTPException(
                status_code=409,
                detail=f"Benchmark stopped; deployment cleanup must be retried: {workflow['cancellation_error']}",
            )
        workflow.pop("cancellation_error", None)
        workflow.pop("cancellation_scope", None)
        if interrupt_parent:
            workflow.update(status="cancelled", active_case_id=None, finished_at=_now())
            if case_id is not None and any(
                case.get("status") not in _TERMINAL_EVALUATE_STATUSES for case in workflow.get("cases", [])
            ):
                workflow.update(status="running", finished_at=None)
                _workflow_tasks[workflow["id"]] = asyncio.create_task(_execute_evaluation(workflow["id"]))
        _save(workflow)
        return {"id": case_id or workflow["id"], "status": "cancelled"}


@router.post(
    "/workflow-runs/{workflow_id}/cases/{case_id}/cancel",
    summary="Cancel an evaluation case and clean up its owned deployments.",
    description=(
        "Stop the selected case and linked cases that depend on or share its owned deployment, "
        "cancel their benchmarks, "
        "and clean up evaluation-owned deployments. Borrowed endpoints are preserved. Unrelated pending cases can "
        "continue. A 409 response means deployment cleanup needs to be retried."
    ),
    operation_id="cancel_evaluation_case",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
    response_model=EvaluationCancelResponse,
    response_model_exclude_unset=True,
)
async def cancel_evaluation_case(workflow_id: str, case_id: str) -> dict:
    workflow = _get("workflow", workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    return await _cancel_evaluation(workflow, case_id)


@router.post(
    "/workflow-runs/{workflow_id}/cancel",
    summary="Cancel an evaluation workflow and clean up its owned deployments.",
    description=(
        "Cancel the workflow and its child benchmarks, then clean up evaluation-owned deployments while preserving "
        "borrowed endpoints. Returns cancelled after successful cleanup; a 409 response means cleanup must be retried."
    ),
    operation_id="cancel_evaluation_workflow",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
    response_model=EvaluationCancelResponse,
    response_model_exclude_unset=True,
)
async def cancel_workflow_run(workflow_id: str) -> dict:
    workflow = _get("workflow", workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    return await _cancel_evaluation(workflow)


@router.delete(
    "/workflow-runs/{workflow_id}",
    status_code=204,
    summary="Delete a terminal evaluation workflow and any retained child benchmark records it owns.",
    description=(
        "Delete a terminal evaluation workflow and any retained child benchmark records it owns. "
        "Use this after the workflow is finished and its history is no longer needed."
    ),
    operation_id="delete_evaluation_workflow",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
)
@owned_control("workflow")
async def delete_workflow_run(workflow_id: str, request: Request = None) -> None:
    workflow = _get("workflow", workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    _require_evaluate_record(
        current_principal(request),
        workflow,
        permission="evaluate:run:delete",
        resource_type="evaluate_workflow",
        detail="evaluate workflow run is not accessible",
    )
    if workflow.get("status") not in _TERMINAL_EVALUATE_STATUSES:
        raise HTTPException(status_code=409, detail="active evaluation must be cancelled before deletion")
    cleanup_task = _workflow_tasks.get(workflow_id)
    if cleanup_task is not None and not cleanup_task.done():
        await asyncio.shield(cleanup_task)
    deployment_run_ids = {
        deployment_run_id
        for deployment_run_id in [
            workflow.get("deployment_run_id"),
            *(case.get("deployment_run_id") for case in workflow.get("cases", [])),
        ]
        if deployment_run_id
    }
    for deployment_run_id in deployment_run_ids:
        if _store.get_run(deployment_run_id) is None:
            continue
        try:
            await deployment_run_manager.worker_for_run(deployment_run_id).delete_run(deployment_run_id)
        except DeploymentCleanupPermissionDenied as cleanup_handoff_error:
            return problem(
                409,
                "Deployment cleanup requires Orchestration administrator action",
                str(cleanup_handoff_error),
                "deployment_cleanup_permission_denied",
                extra=cleanup_handoff_error.payload,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=f"deployment {deployment_run_id} could not be deleted: {error}",
            ) from error
    evaluation_ids = _linked_benchmark_ids(workflow)
    # Retried attempts also belong to the task, even after its case points to a newer run.
    evaluation_ids.update(
        run["id"] for run in _records("benchmark") if run.get("evaluation_workflow_id") == workflow_id
    )
    for evaluation_id in evaluation_ids:
        _delete_benchmark_history(evaluation_id)
    await _release_unconsumed_evaluation_claims(workflow)
    _delete("workflow", workflow_id)
    return None


@router.on_event("startup")
async def reconcile_evaluate_runs() -> None:
    """Reconcile persisted work whose in-memory task was lost on restart."""
    active_statuses = {"queued", "running", "cancelling", "deploying", "benchmarking"}
    benchmark_records = _records("benchmark")
    parents = {
        case.get("evaluation_run_id"): workflow["id"]
        for workflow in _records("workflow")
        for case in workflow.get("cases") or [workflow]
        if case.get("evaluation_run_id")
    }
    for record in benchmark_records:
        parent_id = record.get("evaluation_workflow_id") or parents.get(record["id"])
        with contextlib.ExitStack() as locks:
            if parent_id and not locks.enter_context(evaluation_lock("workflow", parent_id)):
                continue
            if not locks.enter_context(evaluation_lock("benchmark", record["id"])):
                continue
            # The listing may predate another executor finishing. Re-read under ownership.
            record = _get("benchmark", record["id"])
            if record is None or record.get("status") not in active_statuses:
                continue
            interrupted_status = "cancelled" if record.get("status") == "cancelling" else "failed"
            record.pop("computing", None)
            record.update(
                status=interrupted_status,
                phase=interrupted_status,
                error="evaluation process was interrupted by a service restart",
                process_logs_incomplete=True,
                finished_at=_now(),
            )
            _save(record)
    for workflow in _records("workflow"):
        with evaluation_lock("workflow", workflow["id"]) as acquired:
            if not acquired:
                continue
            workflow = _get("workflow", workflow["id"])
            if workflow is None:
                continue
            if workflow.get("status") == "cancelling":
                # The persisted cancellation error remains visible and retryable.
                with contextlib.suppress(HTTPException):
                    await _cancel_evaluation(workflow, workflow.get("cancellation_scope"))
                continue
            if "cases" in workflow:
                if workflow.get("status") in {"queued", "running", "deploying", "benchmarking"}:
                    _workflow_tasks[workflow["id"]] = asyncio.create_task(_execute_evaluation(workflow["id"]))
                continue
            if workflow.get("status") not in {"deploying", "benchmarking"}:
                continue
            deployment = _store.get_run(workflow["deployment_run_id"])
            if deployment is None:
                workflow.update(
                    status="failed", error="deployment run was unavailable after service restart", finished_at=_now()
                )
                _save(workflow)
                continue
            if deployment.status.value == "queued":
                deployment_run_manager.resume_run(deployment.id)
            elif deployment.status.value == "running" and not any(case.execution_id for case in deployment.cases):
                workflow.update(
                    status="failed",
                    error="deployment was interrupted before creating an execution",
                    finished_at=_now(),
                )
                _save(workflow)
                continue
            _workflow_tasks[workflow["id"]] = asyncio.create_task(_execute_workflow(workflow["id"]))


@router.get(
    "/runs",
    summary="List one-off benchmark runs Lens Evaluate has recorded.",
    description="List one-off benchmark runs Lens Evaluate has recorded.",
    operation_id="list_evaluate_runs",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=BenchmarkRunListResponse,
    response_model_exclude_unset=True,
)
async def list_runs(request: Request = None) -> dict:
    principal = current_principal(request)
    records = [
        run
        for run in _records("benchmark")
        if _evaluate_record_readable(principal, run, permission="evaluate:run:read", resource_type="evaluate_run")
    ]
    items = []
    for run in sorted(records, key=lambda run: run["created_at"], reverse=True):
        execution = (
            _store.get_execution(run.get("deployment_execution_id")) if run.get("deployment_execution_id") else None
        )
        enriched = dict(run)
        if execution:
            enriched.setdefault(
                "model",
                getattr(execution, "model", None)
                or getattr(execution, "model_name", None)
                or (getattr(execution, "provenance", {}) or {}).get("model"),
            )
            enriched.setdefault("endpoint", execution.forwarded_endpoint or execution.endpoint)
            enriched.setdefault(
                "deployment",
                {
                    "name": run.get("deployment_execution_id"),
                    "namespace": execution.namespace,
                    "endpoint": execution.forwarded_endpoint or execution.endpoint,
                },
            )
        items.append(enriched)
    return {"items": items}


def _linked_benchmark_ids(workflow: dict) -> set[str]:
    return {
        run_id
        for run_id in [
            workflow.get("evaluation_run_id"),
            *(case.get("evaluation_run_id") for case in workflow.get("cases", [])),
        ]
        if run_id
    }


def _delete_benchmark_history(run_id: str) -> None:
    # Delete only the run-owned directory, never a path supplied by an artifact.
    output = _results_root / _identifier(run_id)
    if output.is_symlink():
        output.unlink()
    elif output.exists():
        shutil.rmtree(output)
    _delete("benchmark", run_id)


@router.delete(
    "/runs/{run_id}",
    status_code=204,
    summary="Delete a terminal standalone benchmark and its saved results.",
    description=(
        "Delete a completed, failed, or cancelled standalone benchmark and its saved results directory. Active runs "
        "and runs linked to an evaluation workflow return 409; delete the owning workflow to remove its benchmark "
        "history."
    ),
    operation_id="delete_evaluate_run",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
)
@owned_control("benchmark")
async def delete_benchmark_run(run_id: str, request: Request = None) -> None:
    try:
        run = _get("benchmark", run_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail="evaluate run not found")
    _require_evaluate_record(
        current_principal(request),
        run,
        permission="evaluate:run:delete",
        resource_type="evaluate_run",
        detail="evaluate run is not accessible",
    )
    if run.get("status") not in _TERMINAL_EVALUATE_STATUSES:
        raise HTTPException(status_code=409, detail="active benchmark must be cancelled before deletion")
    if any(
        run_id in _linked_benchmark_ids(workflow) or run.get("evaluation_workflow_id") == workflow["id"]
        for workflow in _records("workflow")
    ):
        raise HTTPException(
            status_code=409, detail="benchmark history belongs to an evaluation task; delete the task instead"
        )
    _delete_benchmark_history(run_id)


@router.get(
    "/runs/{run_id}",
    summary="Get benchmark results and read-only deployment evidence.",
    description=(
        "Return the benchmark record with its existing top-level fields plus saved configuration/model/namespace and "
        "deployment_cases for read-only live links. Terminal results use the same client-metric, request-evidence, "
        "capacity, mechanism and diagnosis enrichment as workflow cases. Resource snapshots are captured at benchmark "
        "completion, not reconstructed from live resources on GET. Legacy runs can recover configuration and derived "
        "results when source evidence still exists, but missing historical telemetry or KV traces are not fabricated. "
        "Invalid identifiers return 422 and missing runs return 404. This endpoint does not grant deployment lifecycle "
        "ownership."
    ),
    operation_id="get_evaluate_run",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=BenchmarkRunResponse,
    response_model_exclude_unset=True,
)
async def get_run(run_id: str, request: Request = None) -> dict:
    try:
        run = _get("benchmark", run_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail="evaluate run not found")
    _require_evaluate_record(
        current_principal(request),
        run,
        permission="evaluate:run:read",
        resource_type="evaluate_run",
        detail="evaluate run is not accessible",
    )
    changed = _hydrate_benchmark_context(run)
    if run.get("status") in _TERMINAL_EVALUATE_STATUSES:
        changed = _enrich_benchmark_result(run) or changed
    if changed:
        _save(run)
    return _benchmark_response(run)


def _artifact_directories(run: dict) -> dict[str, Path]:
    """Report directories of a run: ``""`` for its own report and ``matrix-N`` for each matrix point."""
    directories = {}
    own = (run.get("metrics") or {}).get("summary_path")
    if isinstance(own, str):
        directories[""] = Path(own).parent
    for index, point in enumerate(run.get("matrix_results") or []):
        summary = (point.get("metrics") or {}).get("summary_path")
        if isinstance(summary, str):
            directories[f"matrix-{index}"] = Path(summary).parent
    return directories


def _readable_benchmark_run(run_id: str, request: Request) -> dict:
    try:
        run = _get("benchmark", run_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail="evaluate run not found")
    _require_evaluate_record(
        current_principal(request),
        run,
        permission="evaluate:run:read",
        resource_type="evaluate_run",
        detail="evaluate run is not accessible",
    )
    return run


@router.get(
    "/runs/{run_id}/artifacts",
    summary="List the native benchmark reports saved for a run.",
    description=(
        "List the lifecycle reports the benchmark harness saved for this run: summary, per-stage and per-request "
        "files and the harness config. Matrix runs prefix each point's files with matrix-N/. Reports kept only in a "
        "workspace archive are not listed individually; their directories appear in archived_in and the standard "
        "names can still be downloaded."
    ),
    operation_id="list_evaluate_run_artifacts",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=BenchmarkArtifactListResponse,
)
async def list_run_artifacts(run_id: str, request: Request = None) -> dict:
    run = _readable_benchmark_run(run_id, request)
    items = []
    archived_in = []
    for prefix, directory in _artifact_directories(run).items():
        for path in sorted(directory.glob("*")):
            if path.is_file() and LIFECYCLE_ARTIFACT_NAME.fullmatch(path.name):
                items.append(
                    {"name": f"{prefix}/{path.name}" if prefix else path.name, "size_bytes": path.stat().st_size}
                )
        if (directory / "workspace.tar.zst").is_file():
            archived_in.append(prefix or ".")
    return {"items": items, "archived_in": archived_in}


@router.get(
    "/runs/{run_id}/artifacts/{name:path}",
    summary="Download one native benchmark report of a run.",
    description=(
        "Return the raw report bytes, for example per_request_lifecycle_metrics.json for the individual request "
        "records of a run. Files up to 64 MiB are served, from the loose file or the run's workspace archive. Names "
        "outside the lifecycle report set return 422; a report that was not saved or cannot be read returns 404."
    ),
    operation_id="get_evaluate_run_artifact",
    responses={
        **evaluation_problem_responses(401, 403, 404, 422),
        200: {"content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}},
    },
    response_class=Response,
)
async def get_run_artifact(run_id: str, name: str, request: Request = None) -> Response:
    run = _readable_benchmark_run(run_id, request)
    prefix, _, filename = name.rpartition("/")
    if not LIFECYCLE_ARTIFACT_NAME.fullmatch(filename):
        raise HTTPException(status_code=422, detail="name is not a benchmark report")
    directory = _artifact_directories(run).get(prefix)
    if directory is None:
        raise HTTPException(status_code=404, detail="evaluate run has no reports at this path")
    try:
        content = read_lifecycle_artifact(directory / "summary_lifecycle_metrics.json", filename)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=f"report is not readable: {error}") from error
    if content is None:
        raise HTTPException(status_code=404, detail="report was not saved for this run")
    return Response(content, media_type="application/yaml" if filename.endswith(".yaml") else "application/json")


@router.get(
    "/workflow-runs",
    summary=(
        "List evaluation workflow runs Lens has recorded, including multi-configuration evaluations and simple "
        "deployment-plus-benchmark workflows."
    ),
    description=(
        "List evaluation workflow runs Lens has recorded, including multi-configuration evaluations and simple "
        "deployment-plus-benchmark workflows."
    ),
    operation_id="list_evaluation_workflows",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=EvaluationWorkflowListResponse,
    response_model_exclude_unset=True,
)
async def list_workflow_runs(request: Request = None) -> dict:
    principal = current_principal(request)
    allowed = [
        run
        for run in _records("workflow")
        if _evaluate_record_readable(principal, run, permission="evaluate:run:read", resource_type="evaluate_workflow")
    ]
    records = sorted(allowed, key=lambda run: run["created_at"], reverse=True)
    items = []
    for workflow in records:
        response = dict(workflow)
        if "cases" in workflow:
            response["cases"] = [{**case, "configuration": _configuration_facts(case)} for case in workflow["cases"]]
        items.append(response)
    return {"items": items}


@router.get(
    "/workflow-runs/{workflow_id}",
    summary="Get the current top-level record for one evaluation workflow run.",
    description="Get the current top-level record for one evaluation workflow run.",
    operation_id="get_evaluation_workflow",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=EvaluationWorkflowResponse,
    response_model_exclude_unset=True,
)
async def get_workflow_run(workflow_id: str, request: Request = None) -> dict:
    try:
        workflow = _get("workflow", workflow_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    _require_evaluate_record(
        current_principal(request),
        workflow,
        permission="evaluate:run:read",
        resource_type="evaluate_workflow",
        detail="evaluate workflow run is not accessible",
    )
    return workflow


@router.get(
    "/workflow-runs/{workflow_id}/details",
    summary="Get expanded evaluation workflow results and deployment links.",
    description=(
        "Return workflow cases, linked benchmark records, deployment evidence and comparison reports. Benchmark "
        "records and case results use the same client-metric, request-evidence, capacity, mechanism and diagnosis "
        "pipeline as standalone runs. Case resource snapshots are saved benchmark-completion evidence; "
        "deployment_cases "
        "may additionally contain current Kubernetes snapshots. Missing historical telemetry is not reconstructed from "
        "current samples. Missing workflows return 404; malformed identifiers return 422."
    ),
    operation_id="get_evaluation_workflow_details",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=EvaluationDetailsResponse,
    response_model_exclude_unset=True,
)
async def get_workflow_run_details(workflow_id: str, request: Request = None) -> dict:
    from llm_d_lens.deploy.executions import _recorded_namespace_release
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    try:
        workflow = _get("workflow", workflow_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    _require_evaluate_record(
        current_principal(request),
        workflow,
        permission="evaluate:run:read",
        resource_type="evaluate_workflow",
        detail="evaluate workflow run is not accessible",
    )
    if "cases" in workflow:
        workflow_terminal = workflow.get("status") in _TERMINAL_EVALUATE_STATUSES
        metrics_changed = False
        for case in workflow["cases"]:
            metrics_changed = _enrich_benchmark_result(case) or metrics_changed
        if metrics_changed or _comparison_report_needs_refresh(workflow.get("report")):
            workflow["report"] = _comparison_report(workflow)
            _save(workflow)
        if not workflow_terminal and _restore_deployment_links(workflow):
            _save(workflow)
        for evaluation_case in workflow["cases"] if not workflow_terminal else []:
            if evaluation_case.get("error") != "The linked deployment record was deleted":
                continue
            for dependent_case in workflow["cases"]:
                if dependent_case is evaluation_case or dependent_case.get("status") not in {"queued", "deploying"}:
                    continue
                dependent_case.update(
                    status="cancelled",
                    error="Not started because a required deployment record was deleted",
                )
                _save(workflow)
        case_details = []
        for evaluation_case in workflow["cases"]:
            response_case = dict(evaluation_case)
            if "spec" not in evaluation_case:
                response_case["configuration"] = _configuration_facts(evaluation_case)
            deployment = (
                _store.get_run(evaluation_case["deployment_run_id"])
                if evaluation_case.get("deployment_run_id")
                else None
            )
            deployment_warning = None
            if evaluation_case.get("deployment_run_id") and deployment is None:
                deployment_warning = (
                    "The linked deployment record is no longer available; the recorded evaluation result is unchanged."
                )
            deployment_cases = []
            if deployment:
                for case in deployment.cases:
                    execution = _store.get_execution(case.execution_id) if case.execution_id else None
                    resource_snapshot = await _kubernetes_resource_snapshot(
                        workflow.get("cluster_session_id"),
                        execution.namespace if execution else None,
                        cluster_id=_resolve_run_cluster_id(workflow, case.execution_id or ""),
                    )
                    resource_snapshot = resource_snapshot or evaluation_case.get("resource_snapshot")
                    deployment_cases.append(
                        {
                            "id": case.id,
                            "status": case.status,
                            "guide": case.provider_ref,
                            "attempt": case.attempt,
                            "failure": case.failure,
                            "execution_id": case.execution_id,
                            "namespace": execution.namespace if execution else None,
                            "namespace_pool": bool(execution and is_pool_namespace(execution.namespace)),
                            "namespace_released": _recorded_namespace_release(execution),
                            "endpoint": execution.endpoint.url if execution and execution.endpoint else None,
                            "execution_status": execution.status if execution else None,
                            "monitoring_setup": execution.monitoring_setup if execution else None,
                            "diagnostics": execution.diagnostics if execution else None,
                            "resource_snapshot": resource_snapshot,
                        }
                    )
            benchmark = (
                _get("benchmark", evaluation_case["evaluation_run_id"])
                if evaluation_case.get("evaluation_run_id")
                else None
            )
            if benchmark:
                benchmark = await get_run(benchmark["id"])
            case_details.append(
                {
                    "case": response_case,
                    "deployment": deployment,
                    "deployment_cases": deployment_cases,
                    "deployment_warning": deployment_warning,
                    "evaluation": benchmark,
                }
            )
        return {"workflow": workflow, "cases": case_details, "report": workflow.get("report")}
    deployment = _store.get_run(workflow["deployment_run_id"])
    deployment_cases = []
    if deployment is not None:
        for case in deployment.cases:
            execution = _store.get_execution(case.execution_id) if case.execution_id else None
            resource_snapshot = await _kubernetes_resource_snapshot(
                workflow.get("cluster_session_id"),
                execution.namespace if execution else None,
                cluster_id=_resolve_run_cluster_id(workflow, case.execution_id or ""),
            )
            resource_snapshot = resource_snapshot or workflow.get("resource_snapshot")
            deployment_cases.append(
                {
                    "id": case.id,
                    "status": case.status,
                    "guide": case.provider_ref,
                    "attempt": case.attempt,
                    "failure": case.failure,
                    "execution_id": case.execution_id,
                    "namespace": execution.namespace if execution else None,
                    "namespace_pool": bool(execution and is_pool_namespace(execution.namespace)),
                    "namespace_released": _recorded_namespace_release(execution),
                    "endpoint": execution.endpoint.url if execution and execution.endpoint else None,
                    "execution_status": execution.status if execution else None,
                    "monitoring_setup": execution.monitoring_setup if execution else None,
                    "diagnostics": execution.diagnostics if execution else None,
                    "resource_snapshot": resource_snapshot,
                }
            )
    evaluation = _get("benchmark", workflow["evaluation_run_id"]) if workflow.get("evaluation_run_id") else None
    if evaluation:
        evaluation = await get_run(evaluation["id"])
    return {
        "workflow": workflow,
        "deployment": {
            "id": deployment.id,
            "status": deployment.status,
            "created_at": deployment.created_at,
            "started_at": deployment.started_at,
            "finished_at": deployment.finished_at,
            "cases": deployment_cases,
        }
        if deployment
        else None,
        "evaluation": evaluation,
    }


@router.post(
    "/runs/{run_id}/cancel",
    summary="Cancel an active one-off benchmark run.",
    description=(
        "Cancel an active one-off benchmark run. Use this when a benchmark should stop before its normal completion."
    ),
    operation_id="cancel_evaluate_run",
    responses=evaluation_problem_responses(401, 403, 404, 409, 422),
    response_model=EvaluationCancelResponse,
    response_model_exclude_unset=True,
)
@owned_control("benchmark")
async def cancel_run(run_id: str) -> dict:
    task = _tasks.get(run_id)
    try:
        run = _get("benchmark", run_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail="evaluate run not found")
    for workflow in _records("workflow"):
        for case in workflow.get("cases") or [workflow]:
            if case.get("evaluation_run_id") == run_id:
                return await _cancel_evaluation(workflow, case["id"] if "cases" in workflow else None)
    async with _cancellation_locks.setdefault(f"benchmark:{run_id}", asyncio.Lock()):
        run = _get("benchmark", run_id) or run
        task = _tasks.get(run_id)
        if _run_is_collecting(run):
            # Post-run observability owns the outcome now; cancelling cannot change it.
            return {"id": run_id, "status": "already_finalizing"}
        if run.get("status") == "cancelled":
            return {"id": run_id, "status": "cancelled"}
        if task is None or task.done():
            raise HTTPException(status_code=409, detail="evaluate run is not active")
        run["status"] = "cancelling"
        _save(run)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        run = _get("benchmark", run_id) or run
        run.update(status="cancelled", finished_at=_now())
        _save(run)
        return {"id": run_id, "status": "cancelled"}


_MAX_EVALUATION_AI_EVIDENCE_CHARS = 28_000
_EVALUATION_AI_MIN_TIMEOUT_SECONDS = 180.0
_EVALUATION_AI_SYSTEM_PROMPT = (
    "You are an expert LLM inference performance and Kubernetes cluster systems engineer for llm-d Lens. "
    "Analyze the provided JSON Telemetry & Hardware Evidence Pack strictly using recorded measurements and "
    "hardware topology facts. Never invent unmeasured metrics, never recommend RDMA flags if the recorded "
    "interconnect path is TCP-only, and never recommend exceeding available cluster accelerators unless explicitly "
    "discussing capacity expansion. Give a prioritized action plan grounded in the evidence. "
    "Where appropriate, recommend concrete vLLM flags (`--max-num-seqs`, `--gpu-memory-utilization`, "
    "`--max-num-batched-tokens`), EPP routing scorer weights, P/D replica ratios, or Guide selection changes."
)


def _redact_evidence_text(text: str) -> str:
    scrubbed = re.sub(r"lens-mk-[A-Za-z0-9._-]+", "[REDACTED_TOKEN]", text)
    return re.sub(
        r"(?i)(api[_ -]?key|authorization|bearer|token)\s*[:=]\s*(?:bearer\s+)?"
        r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,}]+)""",
        r"\1=[REDACTED]",
        scrubbed,
    )


def _extract_case_hardware_context(case_or_run: Mapping[str, Any]) -> dict[str, Any]:
    metrics = case_or_run.get("metrics") if isinstance(case_or_run.get("metrics"), Mapping) else {}
    obs = metrics.get("observability") if isinstance(metrics.get("observability"), Mapping) else {}
    cache_cfg = obs.get("cache_config") if isinstance(obs.get("cache_config"), Mapping) else {}
    mechanism = metrics.get("mechanism_metrics") if isinstance(metrics.get("mechanism_metrics"), Mapping) else {}
    bench_ctx = (
        case_or_run.get("benchmark_context") if isinstance(case_or_run.get("benchmark_context"), Mapping) else {}
    )
    snap = case_or_run.get("resource_snapshot") if isinstance(case_or_run.get("resource_snapshot"), Mapping) else {}
    hw_profile = case_or_run.get("hardware_profile") if isinstance(case_or_run.get("hardware_profile"), Mapping) else {}
    devices = (
        ((snap.get("gpu_telemetry") or {}).get("devices") or [])
        if isinstance(snap.get("gpu_telemetry"), Mapping)
        else []
    )
    mem_bytes = next(
        (
            d.get("memory_total_bytes")
            for d in devices
            if isinstance(d, Mapping) and (d.get("memory_total_bytes") or 0) > 0
        ),
        None,
    )
    nodes = sorted({str(p.get("node")) for p in (snap.get("pods") or []) if isinstance(p, Mapping) and p.get("node")})
    out: dict[str, Any] = {}
    if bench_ctx.get("hardware"):
        out["serving_snapshot_hardware"] = bench_ctx["hardware"]
    if hw_profile.get("id"):
        out["hardware_profile_id"] = hw_profile["id"]
    if mem_bytes:
        out["per_device_vram_gib"] = round(float(mem_bytes) / (1024**3), 2)
    if nodes:
        out["serving_nodes"] = nodes[:8]
    if mechanism.get("rdma_tcp_ucx_path"):
        out["kv_interconnect_path"] = mechanism["rdma_tcp_ucx_path"]
    if mechanism.get("cache_topology"):
        out["cache_topology"] = mechanism["cache_topology"]
    kv_hierarchy = {
        k: cache_cfg.get(k)
        for k in ("hbm_capacity_tokens", "cpu_capacity_tokens", "effective_capacity_tokens")
        if cache_cfg.get(k) is not None
    }
    if mechanism.get("cpu_cache_capacity"):
        kv_hierarchy["configured_cpu_cache"] = mechanism["cpu_cache_capacity"]
    if kv_hierarchy:
        out["kv_memory_hierarchy"] = kv_hierarchy
    return out


def _summarize_case_for_ai(case_record: Mapping[str, Any], *, focused: bool) -> dict[str, Any]:
    facts = _configuration_facts(dict(case_record))
    metrics = case_record.get("metrics") if isinstance(case_record.get("metrics"), Mapping) else {}
    forensics = metrics.get("forensics") if isinstance(metrics.get("forensics"), Mapping) else {}
    ops = metrics.get("operating_points") if isinstance(metrics.get("operating_points"), Mapping) else {}
    validity = metrics.get("validity") if isinstance(metrics.get("validity"), Mapping) else {}
    lat = metrics.get("latency_distributions") if isinstance(metrics.get("latency_distributions"), Mapping) else {}
    compact_lat = {
        fam: {k: v for k, v in dist.items() if k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")}
        for fam, dist in lat.items()
        if isinstance(dist, Mapping) and dist
    }
    return {
        "case_id": case_record.get("id"),
        "kind": case_record.get("kind") or "benchmark",
        "baseline_type": case_record.get("baseline_type"),
        "status": case_record.get("status"),
        "configuration": {
            k: facts.get(k)
            for k in (
                "model",
                "guide",
                "guide_variant",
                "accelerator",
                "replicas",
                "tensor_parallel_size",
                "prefill_replicas",
                "prefill_tensor_parallel_size",
                "decode_replicas",
                "decode_tensor_parallel_size",
            )
            if facts.get(k) is not None
        },
        "sla_targets": case_record.get("sla_targets") or None,
        "operating_points": ops or None,
        "validity": validity or None,
        "summary_kpis": {
            k: metrics.get(k)
            for k in (
                "throughput_tps",
                "input_throughput_tps",
                "total_throughput_tps",
                "throughput_rps",
                "success_rate",
                "error_rate",
                "prefix_cache_hit_rate",
                "token_load_cv",
            )
            if metrics.get(k) is not None
        },
        "latency_distributions": compact_lat or None,
        "forensics": dict(forensics) if forensics else None,
        "mechanism_metrics": dict(metrics.get("mechanism_metrics") or {}) if focused else None,
        "hardware_context": _extract_case_hardware_context(case_record) or None,
    }


def _serialize_evaluation_evidence_pack(
    pack: dict[str, Any], max_chars: int = _MAX_EVALUATION_AI_EVIDENCE_CHARS
) -> str:
    """7-step progressive compressor that preserves valid JSON and top verdicts/hardware facts."""

    def _redact(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                _redact_evidence_text(str(key)): (
                    "[REDACTED]"
                    if re.fullmatch(r"api[_ -]?key|authorization|bearer|token", str(key), re.I)
                    else _redact(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_redact(item) for item in value]
        if value is None or isinstance(value, (bool, float, int)):
            return value
        return _redact_evidence_text(str(value))

    def _dump(obj: dict[str, Any]) -> str:
        return json.dumps(obj, separators=(",", ":"), ensure_ascii=True)

    if max_chars < 2:
        raise ValueError("An evidence object requires at least two characters")
    working = _redact(pack)
    rendered = _dump(working)
    if len(rendered) <= max_chars:
        return rendered

    def step_1() -> None:
        for c in working.get("cases") or []:
            fr = c.get("forensics")
            if isinstance(fr, dict) and isinstance(fr.get("findings"), list) and len(fr["findings"]) > 5:
                fr["findings"] = fr["findings"][:5]

    def step_2() -> None:
        for c in working.get("cases") or []:
            c.pop("mechanism_metrics", None)
            fr = c.get("forensics")
            if isinstance(fr, dict):
                fr.pop("pod_skew", None)

    def step_3() -> None:
        comp = working.get("comparative_report")
        if isinstance(comp, list) and len(comp) > 6:
            working["comparative_report"] = comp[:6]

    def step_4() -> None:
        focused_id = working.get("focused_case_id")
        for c in working.get("cases") or []:
            if focused_id and c.get("case_id") != focused_id:
                c.pop("latency_distributions", None)
                fr = c.get("forensics")
                if isinstance(fr, dict):
                    fr.pop("stage_latency_breakdown", None)

    def step_5() -> None:
        cases = working.get("cases")
        if isinstance(cases, list) and len(cases) > 6:
            focused_id = working.get("focused_case_id")
            kept = [c for c in cases if c.get("case_id") == focused_id]
            others = [c for c in cases if c.get("case_id") != focused_id]
            working["cases"] = [*kept, *others[: max(1, 6 - len(kept))]]
            working["cases_truncated"] = True

    def step_6() -> None:
        working.pop("comparative_report", None)
        for c in working.get("cases") or []:
            fr = c.get("forensics")
            if isinstance(fr, dict) and isinstance(fr.get("findings"), list):
                fr["findings"] = fr["findings"][:2]

    def step_7() -> None:
        focused_id = working.get("focused_case_id")
        for c in working.get("cases") or []:
            c.pop("latency_distributions", None)
            c.pop("validity", None)
            fr = c.get("forensics")
            if isinstance(fr, dict) and focused_id and c.get("case_id") != focused_id:
                fr.pop("findings", None)
                fr.pop("stage_latency_breakdown", None)

    for step in (step_1, step_2, step_3, step_4, step_5, step_6, step_7):
        step()
        rendered = _dump(working)
        if len(rendered) <= max_chars:
            return rendered

    fallback = _dump({"truncated": True})
    return fallback if len(fallback) <= max_chars else "{}"


async def _execute_evaluation_ai_diagnosis(
    record: dict,
    *,
    record_kind: Literal["workflow", "benchmark"],
    body: EvaluationAIDiagnosisRequest,
    http_request: Request | None,
) -> dict[str, Any]:
    from llm_d_lens.ai_providers.client import AIProviderClientError, build_client
    from llm_d_lens.ai_providers.service import default_service as ai_provider_service

    principal = current_principal(http_request)
    if not authorize(principal, "ai-provider:provider:chat"):
        raise ForbiddenError("Missing permission: ai-provider:provider:chat")

    provider = ai_provider_service().get(body.provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"AI provider not found: {body.provider_id}")

    if record_kind == "workflow" and "cases" in record:
        changed = False
        for c in record["cases"]:
            changed = _enrich_benchmark_result(c) or changed
        if changed or _comparison_report_needs_refresh(record.get("report")):
            record["report"] = _comparison_report(record)
            _save(record)
        all_cases = list(record["cases"])
    else:
        _hydrate_benchmark_context(record)
        _enrich_benchmark_result(record)
        all_cases = [record]

    selected_case = None
    if body.case_id:
        selected_case = next((c for c in all_cases if str(c.get("id")) == body.case_id), None)
        if selected_case is None:
            raise HTTPException(status_code=404, detail=f"evaluation case not found: {body.case_id}")
    elif len(all_cases) == 1:
        selected_case = all_cases[0]

    focused_finding = None
    if body.finding_id:
        search_pool = [selected_case] if selected_case is not None else all_cases
        for c in search_pool:
            findings = ((c.get("metrics") or {}).get("forensics") or {}).get("findings") or []
            match = next(
                (f for f in findings if f.get("id") == body.finding_id or f.get("code") == body.finding_id), None
            )
            if match is not None:
                focused_finding = match
                selected_case = c
                break
        if focused_finding is None:
            raise HTTPException(status_code=404, detail=f"forensics finding not found: {body.finding_id}")

    scope: Literal["finding", "case", "comparison"] = (
        "finding" if focused_finding is not None else ("case" if selected_case is not None else "comparison")
    )
    is_cacheable = not body.messages and not (body.question or "").strip()
    cache_key = f"{provider.id}:{selected_case.get('id') if selected_case else 'all'}:{body.finding_id or scope}"
    saved_cache = record.get("ai_diagnoses") if isinstance(record.get("ai_diagnoses"), dict) else {}
    if is_cacheable and not body.force_refresh and cache_key in saved_cache:
        cached_entry = saved_cache[cache_key]
        if isinstance(cached_entry, dict) and cached_entry.get("answer"):
            return {
                "scope": scope,
                "provider_id": provider.id,
                "provider_name": provider.name,
                "model": cached_entry.get("model") or provider.model,
                "cached": True,
                "generated_at": cached_entry.get("generated_at") or _now(),
                "cache_key": cache_key,
                "telemetry_scope": cached_entry.get("telemetry_scope") or "recorded",
                "answer": cached_entry["answer"],
            }

    has_prom = any(
        (((c.get("metrics") or {}).get("observability") or {}).get("status") == "available") for c in all_cases
    )
    telemetry_scope = "client_and_prometheus" if has_prom else "client_only"

    comparative_rows = []
    for comp in ((record.get("report") or {}).get("comparisons") or []) if record_kind == "workflow" else []:
        comparative_rows.append(
            {
                "guide_case_id": comp.get("guide_case_id"),
                "baseline_case_id": comp.get("baseline_case_id"),
                "guide": comp.get("guide"),
                "baseline_type": comp.get("baseline_type"),
                "parity": comp.get("parity"),
                "delta_percent": comp.get("delta_percent"),
                "differential_forensics": comp.get("differential_forensics"),
            }
        )

    pack: dict[str, Any] = {
        "evaluation_id": record.get("id"),
        "evaluation_name": record.get("name"),
        "scope": scope,
        "telemetry_scope": telemetry_scope,
        "focused_case_id": selected_case.get("id") if selected_case else None,
        "focused_finding": focused_finding,
        "cases": [
            _summarize_case_for_ai(c, focused=(selected_case is None or c.get("id") == selected_case.get("id")))
            for c in all_cases
        ],
        **({"comparative_report": comparative_rows} if comparative_rows else {}),
    }
    evidence_json = _serialize_evaluation_evidence_pack(pack)

    user_parts = [f"Telemetry & Hardware Evidence Pack (JSON, secret-redacted):\n```json\n{evidence_json}\n```"]
    if body.messages:
        turns = [f"[{m.role.upper()}]: {_redact_evidence_text(m.content.strip())}" for m in body.messages]
        user_parts.append("Conversation History:\n" + "\n\n".join(turns))
    if (body.question or "").strip():
        user_parts.append(f"Current Question:\n{_redact_evidence_text(body.question.strip())}")
    elif focused_finding is not None:
        user_parts.append(
            f"Explain the root cause and exact remediation steps for finding '{focused_finding['title']}' "
            f"(code={focused_finding['code']}) on case '{selected_case.get('id')}'."
        )
    elif scope == "comparison":
        user_parts.append(
            "Compare all evaluated candidate configurations and baselines in this Evaluation. "
            "Recommend which configuration to deploy to production and what next tuning step to run."
        )
    else:
        user_parts.append("Provide a hardware-grounded bottleneck diagnosis and prioritized tuning plan for this run.")

    effective_provider = provider.model_copy(
        update={"timeout_seconds": max(float(provider.timeout_seconds or 30), _EVALUATION_AI_MIN_TIMEOUT_SECONDS)}
    )
    client = build_client(effective_provider)
    try:
        raw_answer = await client.complete(
            system_prompt=_EVALUATION_AI_SYSTEM_PROMPT,
            user_content="\n\n".join(user_parts),
            max_tokens=2048,
            temperature=0.1,
        )
    except AIProviderClientError as error:
        safe_msg = _redact_evidence_text(str(error))
        if provider.api_key:
            safe_msg = safe_msg.replace(provider.api_key, "[REDACTED]")
        raise HTTPException(status_code=502, detail=f"AI provider diagnosis failed: {safe_msg}") from error

    answer = _redact_evidence_text(raw_answer.strip())
    generated_at = _now()
    if is_cacheable:
        record.setdefault("ai_diagnoses", {})[cache_key] = {
            "scope": scope,
            "provider_id": provider.id,
            "provider_name": provider.name,
            "model": provider.model,
            "generated_at": generated_at,
            "telemetry_scope": telemetry_scope,
            "answer": answer,
        }
        _save(record)

    return {
        "scope": scope,
        "provider_id": provider.id,
        "provider_name": provider.name,
        "model": provider.model,
        "cached": False,
        "generated_at": generated_at,
        "cache_key": cache_key,
        "telemetry_scope": telemetry_scope,
        "answer": answer,
    }


@router.post(
    "/workflow-runs/{workflow_id}/ai-diagnosis",
    summary="Generate or retrieve a hardware-grounded AI bottleneck diagnosis or multi-configuration recommendation.",
    description=(
        "Analyze an Evaluation workflow's persisted client metrics, multi-stage latency decomposition, role-aware pod "
        "skew, hardware/KV hierarchy context, and comparative parity report using a saved External AI Provider. "
        "Requires evaluate:run:read on the workflow and ai-provider:provider:chat. Initial per-finding, per-case, "
        "and cross-configuration diagnoses are cached on the workflow unless force_refresh=true or follow-up "
        "messages/question are supplied."
    ),
    operation_id="diagnose_evaluation_workflow_with_ai",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=EvaluationAIDiagnosisResponse,
    response_model_exclude_unset=True,
)
async def diagnose_workflow_with_ai(
    workflow_id: str,
    body: EvaluationAIDiagnosisRequest,
    request: Request = None,
) -> dict[str, Any]:
    try:
        workflow = _get("workflow", workflow_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if workflow is None:
        raise HTTPException(status_code=404, detail="evaluate workflow run not found")
    _require_evaluate_record(
        current_principal(request),
        workflow,
        permission="evaluate:run:read",
        resource_type="evaluate_workflow",
        detail="evaluate workflow run is not accessible",
    )
    return await _execute_evaluation_ai_diagnosis(
        workflow,
        record_kind="workflow",
        body=body,
        http_request=request,
    )


@router.post(
    "/runs/{run_id}/ai-diagnosis",
    summary="Generate or retrieve a hardware-grounded AI bottleneck diagnosis for a benchmark run.",
    description=(
        "Analyze a standalone Evaluation benchmark run's persisted client metrics, multi-stage latency decomposition, "
        "role-aware pod skew, and hardware/KV hierarchy context using a saved External AI Provider. "
        "Requires evaluate:run:read on the run and ai-provider:provider:chat. Initial diagnoses are cached on the "
        "run record unless force_refresh=true or follow-up messages/question are supplied."
    ),
    operation_id="diagnose_evaluate_run_with_ai",
    responses=evaluation_problem_responses(401, 403, 404, 422),
    response_model=EvaluationAIDiagnosisResponse,
    response_model_exclude_unset=True,
)
async def diagnose_run_with_ai(
    run_id: str,
    body: EvaluationAIDiagnosisRequest,
    request: Request = None,
) -> dict[str, Any]:
    run = _readable_benchmark_run(run_id, request)
    return await _execute_evaluation_ai_diagnosis(
        run,
        record_kind="benchmark",
        body=body,
        http_request=request,
    )
