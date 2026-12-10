"""Execution-scoped view of Deploy-owned deployments.

``execution_id`` is the only deployment identifier Deploy exposes to other
modules. Simulation, Monitoring, and the frontend reference a deployment solely
by that id; the ``run_id``/``case_id`` pair stays inside Deploy where it belongs
to run orchestration and audit.

This module owns the reverse lookup from an execution to its owning run/case and
the projection of a deployment into the facts other modules need (namespace,
cluster, endpoints, serving metadata).
"""

from __future__ import annotations

import asyncio
import copy
import difflib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from llm_d_lens.deploy.contracts import (
    DeploymentMetadata,
    DeploymentMetadataUpdateRequest,
    DeploymentRuntimeConfigUpdateRequest,
    DeploymentScaleRequest,
    DeploymentStatus,
    utcnow,
)
from llm_d_lens.deploy.data_plane import deployment_uses_shared_gateway
from llm_d_lens.deploy.usage import DeploymentInUseError, active_usage_reason
from llm_d_lens.infrastructure import yaml_dumps_all
from llm_d_lens.infrastructure.kubernetes import run_kubectl

_store: Any = None
logger = logging.getLogger(__name__)
# Serializes user-driven mutations of one deployment so a metadata edit and a
# delete never interleave their read-modify-write cycles.
_execution_locks: dict[str, asyncio.Lock] = {}


def _get_run_manager():
    manager = globals().get("deployment_run_manager")
    if manager is not None:
        return manager
    from llm_d_lens.deploy.application import deployment_run_manager as manager

    globals()["deployment_run_manager"] = manager
    return manager


def _get_store():
    return _store if _store is not None else _get_run_manager().store


def __getattr__(name: str) -> Any:
    if name == "deployment_run_manager":
        return _get_run_manager()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class DeploymentExecutionNotFoundError(Exception):
    """Raised when no deployment execution matches the requested id."""


class DeploymentExecutionConflictError(Exception):
    """Raised when a deployment cannot be changed in its current state."""

    def __init__(self, message: str, code: str = "deployment_conflict") -> None:
        super().__init__(message)
        self.code = code


class DeploymentCleanupPermissionDenied(DeploymentExecutionConflictError):  # noqa: N818 - name locked by design spec
    """Raised when namespace/ClusterRoleBinding deletion requires Orchestration administrator action."""

    def __init__(self, message: str, *, payload: dict[str, Any]) -> None:
        super().__init__(message, code="deployment_cleanup_permission_denied")
        self.payload = payload


class DeploymentScaleError(Exception):
    """Raised when model-server replicas cannot be read or changed."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "deployment_scale_failed",
        status_code: int = 422,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _execution_lock(execution_id: str) -> asyncio.Lock:
    lock = _execution_locks.get(execution_id)
    if lock is None:
        lock = asyncio.Lock()
        _execution_locks[execution_id] = lock
    return lock


@dataclass(frozen=True)
class DeploymentExecutionContext:
    """Deployment facts other modules may consume, keyed by ``execution_id``.

    ``run_id`` and ``case_id`` are carried for Deploy-internal callers only and
    are deliberately excluded from the HTTP projection.
    """

    execution_id: str
    run_id: str
    case_id: str
    status: str
    cluster_id: str | None
    cluster_session_id: str | None
    namespace: str | None
    name: str | None
    display_name: str
    description: str
    model: str | None
    backend: str | None
    guide: str | None
    endpoint: str | None
    forwarded_endpoint: str | None
    replicas: int | None
    tensor_parallel_size: int | None
    image: str | None
    preserve_deployment: bool
    created_at: Any
    updated_at: Any = None
    max_model_len: int | None = None
    gpu_memory_utilization: Any = None
    enable_prefix_caching: Any = None
    max_num_seqs: Any = None
    max_num_batched_tokens: Any = None
    storage_type: str | None = None
    storage_volume_id: str | None = None
    mount_path: str | None = None
    pvc_name: str | None = None
    failure: dict[str, Any] | None = None
    custom_parameters: list[dict[str, Any]] | None = None
    baseline_endpoint: str | None = None
    service_ref: str | None = None
    #: True when an evaluation created this ephemeral deployment for benchmarking.
    evaluate_owned: bool = False
    #: True when a benchmark must reach this deployment through the shared Gateway.
    uses_shared_gateway: bool = False
    configuration_artifact_ids: tuple[str, ...] = ()
    scale: dict[str, Any] | None = None
    #: Recorded release of the pool namespace; ``None`` when no release was recorded.
    namespace_released: bool | None = None

    @property
    def expected_model_pods(self) -> int:
        if self.scale:
            slices = int(self.scale.get("slices") or 1)
            total = slices * (int(self.scale.get("prefillReplicas") or 0) + int(self.scale.get("decodeReplicas") or 0))
            if total > 0:
                return total
        return max(int(self.replicas or 1), 1)

    def api_payload(self) -> dict[str, Any]:
        """Project the execution for HTTP clients without leaking run/case ids."""
        from llm_d_lens.deploy.namespace_pool import is_pool_namespace  # noqa: PLC0415

        created_at = self.created_at
        return {
            "execution_id": self.execution_id,
            "status": self.status,
            "cluster_id": self.cluster_id,
            "cluster_session_id": self.cluster_session_id,
            "namespace": self.namespace,
            # Pool namespaces are reused, never deleted; clients hide the
            # "delete namespace" choice for them.
            "namespace_pool": is_pool_namespace(self.namespace),
            "namespace_released": self.namespace_released,
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "model": self.model,
            "backend": self.backend,
            "guide": self.guide,
            "endpoint": self.endpoint,
            "forwarded_endpoint": self.forwarded_endpoint,
            "replicas": self.replicas,
            "tensor_parallel_size": self.tensor_parallel_size,
            "image": self.image,
            "preserve_deployment": self.preserve_deployment,
            "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else created_at,
            "updated_at": _isoformat(self.updated_at),
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "enable_prefix_caching": self.enable_prefix_caching,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "storage_type": self.storage_type,
            "storage_volume_id": self.storage_volume_id,
            "mount_path": self.mount_path,
            "pvc_name": self.pvc_name,
            "failure": self.failure,
            "custom_parameters": self.custom_parameters or [],
            "baseline_endpoint": self.baseline_endpoint,
            "service_ref": self.service_ref,
            "scale": self.scale,
        }

    def search_haystack(self) -> str:
        """Lower-cased text a deployment can be searched by."""
        return " ".join(
            value.lower()
            for value in (
                self.execution_id,
                self.display_name,
                self.description,
                self.name,
                self.model,
                self.namespace,
                self.guide,
                self.backend,
                self.status,
            )
            if value
        )


def _isoformat(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _rendered_serving_metadata(execution) -> dict[str, Any]:
    if execution is None:
        return {}
    from llm_d_lens.configuration.manifest_facts import vllm_argument_value, workload_roles

    try:
        workloads = workload_roles(_execution_manifest_documents(execution))
    except (OSError, DeploymentScaleError):
        return {}
    metadata: dict[str, Any] = {}
    for workload in workloads:
        role = workload["role"]
        if role not in {"serving", "decode", "prefill"}:
            continue
        for container in workload["pod"].get("containers") or []:
            if container.get("name") != "modelserver":
                continue
            try:
                values = {
                    field: vllm_argument_value(container, {"--" + field.replace("_", "-")}, workload["name"])
                    for field in (
                        "tensor_parallel_size",
                        "max_model_len",
                        "gpu_memory_utilization",
                        "max_num_seqs",
                        "max_num_batched_tokens",
                        "enable_prefix_caching",
                    )
                }
                for field in ("tensor_parallel_size", "max_model_len"):
                    if values[field] is not None:
                        values[field] = int(values[field])
                prefix_caching = values["enable_prefix_caching"]
                values["enable_prefix_caching"] = (
                    {"": True, "true": True, "false": False}.get(prefix_caching.lower())
                    if prefix_caching is not None
                    else None
                )
                if vllm_argument_value(container, {"--no-enable-prefix-caching"}, workload["name"]) is not None:
                    values["enable_prefix_caching"] = False
            except ValueError:
                continue
            if role == "prefill":
                metadata["prefill_replicas"] = workload["replicas"]
            elif "replicas" not in metadata:
                metadata.update(values)
                metadata.update(backend="vLLM", image=container.get("image"), replicas=workload["replicas"])
    return metadata


def serving_metadata(case, execution) -> dict[str, Any]:
    """Read serving details out of a case's rendered configuration artifact.

    Shared by the execution projection and the deployment payloads returned by
    the run/case routes so a deployment reports the same serving facts wherever
    it is observed.
    """
    content: Any = {}
    if case and case.create_request.configuration_artifacts:
        try:
            content = json.loads(case.create_request.configuration_artifacts[0].content or "{}")
        except json.JSONDecodeError:
            content = {}
    model = content.get("model") if isinstance(content, dict) else {}
    decode = content.get("decode") if isinstance(content, dict) else {}
    prefill = content.get("prefill") if isinstance(content, dict) else {}
    runtime = content.get("runtime") if isinstance(content, dict) else {}
    custom_params = (
        content.get("customParameters")
        if isinstance(content, dict) and isinstance(content.get("customParameters"), list)
        else []
    )

    params_map = {}
    for p in custom_params:
        if isinstance(p, dict) and p.get("name"):
            params_map[p["name"]] = p.get("value")

    manifest_ref = str(execution.artifact.manifest_ref or "") if execution else ""
    provider_ref = case.provider_ref if case else ""
    policy = case.create_request.deployment_policy.value if case else {}
    deployment_name = str((policy or {}).get("deployment_name") or "") or provider_ref
    backend = (
        "sglang"
        if "sglang" in manifest_ref or "sglang" in provider_ref
        else "vLLM"
        if "vllm" in manifest_ref or provider_ref == "optimized-baseline"
        else None
    )
    storage_type = (
        runtime.get("storageType")
        or (
            "model-cache"
            if "storageVolumeId" in runtime
            else "pvc"
            if "pvcName" in runtime
            else "local-cache"
            if "mountPath" in runtime
            else None
        )
        if isinstance(runtime, dict)
        else None
    )
    metadata = {
        "name": deployment_name or None,
        "guide": provider_ref or None,
        "backend": backend,
        "model_name": model.get("name") if isinstance(model, dict) else None,
        "replicas": decode.get("replicaCount") if isinstance(decode, dict) else None,
        "prefill_replicas": prefill.get("replicaCount") if isinstance(prefill, dict) else None,
        "tensor_parallel_size": decode.get("tensorParallelSize") if isinstance(decode, dict) else None,
        "max_model_len": decode.get("maxModelLen") if isinstance(decode, dict) else None,
        "image": runtime.get("image") if isinstance(runtime, dict) else None,
        "storage_type": storage_type,
        "storage_volume_id": runtime.get("storageVolumeId") if isinstance(runtime, dict) else None,
        "mount_path": runtime.get("mountPath") if isinstance(runtime, dict) else None,
        "pvc_name": runtime.get("pvcName") if isinstance(runtime, dict) else None,
        "gpu_memory_utilization": params_map.get("gpu-memory-utilization"),
        "enable_prefix_caching": params_map.get("enable-prefix-caching"),
        "max_num_seqs": params_map.get("max-num-seqs"),
        "max_num_batched_tokens": params_map.get("max-num-batched-tokens"),
        "custom_parameters": custom_params,
    }
    for field, value in _rendered_serving_metadata(execution).items():
        if metadata.get(field) is None:
            metadata[field] = value
    return metadata


def _manifest_disaggregated_set_slices(execution: Any | None) -> int | None:
    if execution is None:
        return None
    artifact = getattr(execution, "artifact", None)
    reference = Path(getattr(artifact, "manifest_ref", None) or "")
    if reference.is_dir():
        reference = reference / "manifest.yaml"
    if not reference.is_file():
        return None
    try:
        manifest = reference.read_text(encoding="utf-8")
    except OSError:
        return None
    if "kind: DisaggregatedSet" not in manifest:
        return None
    try:
        for document in yaml.safe_load_all(manifest):
            if not isinstance(document, dict) or document.get("kind") != "DisaggregatedSet":
                continue
            spec = document.get("spec")
            if isinstance(spec, dict):
                slices = spec.get("slices")
                if isinstance(slices, int) and slices >= 1:
                    return slices
    except yaml.YAMLError:
        return None
    return None


def _scale_projection(serving: dict[str, Any], execution: Any | None) -> dict[str, Any] | None:
    provenance = getattr(execution, "provenance", None) or {}
    manual = provenance.get("manual_scale") if isinstance(provenance, dict) else None
    manual = manual if isinstance(manual, dict) else {}
    decode = manual.get("decodeReplicas")
    if decode is None:
        decode = serving.get("replicas")
    prefill = manual.get("prefillReplicas")
    if prefill is None:
        prefill = serving.get("prefill_replicas")
    if decode is None and prefill is None:
        return None
    slices = manual.get("slices")
    if slices is None:
        contract = {}
        artifact = getattr(execution, "artifact", None)
        payload = getattr(artifact, "rendered_payload", None)
        value = getattr(payload, "value", None)
        if isinstance(value, dict) and isinstance(value.get("deployment_contract"), dict):
            contract = value["deployment_contract"]
        disaggregated_set = contract.get("disaggregatedSet")
        if isinstance(disaggregated_set, dict):
            slices = disaggregated_set.get("slices")
    if slices is None:
        slices = _manifest_disaggregated_set_slices(execution)
    try:
        slices = max(int(slices or 1), 1)
    except (TypeError, ValueError):
        slices = 1
    return {
        "prefillReplicas": prefill,
        "decodeReplicas": decode,
        "slices": slices,
        "manual": bool(manual),
    }


def _recorded_namespace_release(execution: Any) -> bool | None:
    """Read whether the execution record says its pool namespace was released."""
    diagnostics = getattr(execution, "diagnostics", None)
    diagnostics_value = getattr(diagnostics, "value", None)
    if isinstance(diagnostics_value, dict):
        record = diagnostics_value.get("namespace_pool")
        if isinstance(record, dict) and isinstance(record.get("released"), bool):
            return record["released"]
    return None


def _context(run, case, execution) -> DeploymentExecutionContext:
    serving = serving_metadata(case, execution)
    scale = _scale_projection(serving, execution)
    metadata = getattr(execution, "metadata", None) or DeploymentMetadata()
    exec_prov = getattr(execution, "provenance", {}) or {}
    run_prov = getattr(run, "provenance", {}) or {}
    cluster_id = _optional_str(exec_prov.get("cluster_server_id")) or _optional_str(run_prov.get("cluster_server_id"))
    cluster_session_id = _optional_str(exec_prov.get("cluster_session_id")) or _optional_str(
        run_prov.get("cluster_session_id")
    )

    failure_obj = getattr(case, "failure", None)
    failure_dict = None
    if failure_obj:
        failure_dict = {
            "title": getattr(failure_obj, "title", None),
            "detail": getattr(failure_obj, "detail", None),
            "code": getattr(failure_obj, "code", None),
            "status": getattr(failure_obj, "status", None),
        }

    endpoint_obj = getattr(execution, "endpoint", None)
    baseline_endpoint = getattr(endpoint_obj, "baseline_url", None) if endpoint_obj else None
    service_ref = getattr(endpoint_obj, "service_ref", None) if endpoint_obj else None

    return DeploymentExecutionContext(
        configuration_artifact_ids=tuple(
            getattr(getattr(execution, "artifact", None), "configuration_artifact_ids", ())
        ),
        execution_id=execution.execution_id,
        run_id=run.id if run else "",
        case_id=case.id if case else "",
        status=execution.status.value if hasattr(execution.status, "value") else str(execution.status),
        cluster_id=cluster_id,
        cluster_session_id=cluster_session_id,
        namespace=execution.namespace,
        namespace_released=_recorded_namespace_release(execution),
        name=serving["name"],
        display_name=metadata.display_name,
        description=metadata.description,
        model=serving["model_name"],
        backend=serving["backend"],
        guide=serving["guide"],
        endpoint=execution.endpoint.url if execution.endpoint else None,
        forwarded_endpoint=execution.forwarded_endpoint,
        replicas=(scale or {}).get("decodeReplicas") or serving["replicas"],
        tensor_parallel_size=serving["tensor_parallel_size"],
        image=serving["image"],
        preserve_deployment=bool(execution.provenance.get("preserve_deployment")),
        created_at=getattr(execution, "created_at", None) or getattr(run, "created_at", None),
        updated_at=getattr(execution, "updated_at", None),
        max_model_len=serving["max_model_len"],
        gpu_memory_utilization=serving["gpu_memory_utilization"],
        enable_prefix_caching=serving["enable_prefix_caching"],
        max_num_seqs=serving["max_num_seqs"],
        max_num_batched_tokens=serving["max_num_batched_tokens"],
        storage_type=serving["storage_type"],
        storage_volume_id=serving["storage_volume_id"],
        mount_path=serving["mount_path"],
        pvc_name=serving["pvc_name"],
        failure=failure_dict,
        custom_parameters=serving["custom_parameters"],
        baseline_endpoint=baseline_endpoint,
        service_ref=service_ref,
        evaluate_owned=bool(
            exec_prov.get("evaluate_workflow")
            or exec_prov.get("evaluation_id")
            or exec_prov.get("evaluation_case_id")
            or run_prov.get("evaluate_workflow")
            or run_prov.get("evaluation_id")
        ),
        uses_shared_gateway=deployment_uses_shared_gateway(execution),
        scale=scale,
    )


def _optional_str(value: object | None) -> str | None:
    return str(value) if value else None


def list_execution_contexts(
    *,
    status: DeploymentStatus | None = None,
    statuses: list[DeploymentStatus] | None = None,
    cluster_id: str = "",
    query: str = "",
    limit: int | None = None,
    allowed_cluster_ids: set[str] | None = None,
) -> list[DeploymentExecutionContext]:
    """List deployment executions without creating endpoint port-forwards."""
    wanted = {item for item in (statuses or []) if item is not None}
    if status is not None:
        wanted.add(status)
    needle = query.strip().lower()
    contexts: list[DeploymentExecutionContext] = []
    executions_by_request_id = {}
    store = _get_store()
    if hasattr(store, "list_executions"):
        try:
            executions_by_request_id = {
                e.request_id: e for e in store.list_executions() if getattr(e, "request_id", None)
            }
        except Exception:
            executions_by_request_id = {}

    for run in reversed(store.list_runs()):
        if cluster_id and str(run.provenance.get("cluster_server_id") or "") != cluster_id:
            continue
        if (
            allowed_cluster_ids is not None
            and str(run.provenance.get("cluster_server_id") or "") not in allowed_cluster_ids
        ):
            continue
        for case in run.cases:
            if (
                not case.execution_id
                and case.create_request
                and case.create_request.request_id in executions_by_request_id
            ):
                case.execution_id = executions_by_request_id[case.create_request.request_id].execution_id
            if not case.execution_id:
                continue
            execution = store.get_execution(case.execution_id)
            if execution is None or (wanted and execution.status not in wanted):
                continue
            context = _context(run, case, execution)
            if needle and needle not in context.search_haystack():
                continue
            contexts.append(context)
    contexts.sort(key=lambda context: context.execution_id)
    contexts.sort(key=lambda context: str(context.created_at or ""), reverse=True)
    return contexts[:limit] if limit is not None else contexts


def find_execution_context(execution_id: str) -> DeploymentExecutionContext | None:
    """Resolve one deployment execution and its owning run/case."""
    store = _get_store()
    execution = store.get_execution(execution_id)
    if execution is None and execution_id.startswith("pending:"):
        parts = execution_id.split(":", 2)
        if len(parts) == 3:
            run_id, case_id = parts[1], parts[2]
            case = store.get_case(run_id, case_id)
            if case:
                if case.execution_id:
                    execution = store.get_execution(case.execution_id)
                    if execution:
                        execution_id = case.execution_id
                if execution is None and case.create_request and hasattr(store, "list_executions"):
                    req_id = case.create_request.request_id
                    try:
                        execution = next(
                            (e for e in store.list_executions() if getattr(e, "request_id", None) == req_id), None
                        )
                    except Exception:
                        execution = None
                    if execution:
                        case.execution_id = execution.execution_id
                        execution_id = execution.execution_id

    if execution is not None:
        for run in reversed(store.list_runs()):
            for case in run.cases:
                if case.execution_id == execution_id or (
                    case.create_request and case.create_request.request_id == execution.request_id
                ):
                    if not case.execution_id:
                        case.execution_id = execution.execution_id
                    return _context(run, case, execution)
        serving = serving_metadata(None, execution)
        scale = _scale_projection(serving, execution)
        metadata = getattr(execution, "metadata", None) or DeploymentMetadata()
        return DeploymentExecutionContext(
            configuration_artifact_ids=tuple(
                getattr(getattr(execution, "artifact", None), "configuration_artifact_ids", ())
            ),
            execution_id=execution.execution_id,
            run_id="",
            case_id="",
            status=execution.status.value if hasattr(execution.status, "value") else str(execution.status),
            cluster_id=_optional_str(execution.provenance.get("cluster_server_id")),
            cluster_session_id=_optional_str(execution.provenance.get("cluster_session_id")),
            namespace=execution.namespace,
            namespace_released=_recorded_namespace_release(execution),
            name=serving["name"],
            display_name=metadata.display_name,
            description=metadata.description,
            model=serving["model_name"],
            backend=serving["backend"],
            guide=serving["guide"],
            endpoint=execution.endpoint.url if execution.endpoint else None,
            forwarded_endpoint=execution.forwarded_endpoint,
            replicas=(scale or {}).get("decodeReplicas") or serving["replicas"],
            tensor_parallel_size=serving["tensor_parallel_size"],
            image=serving["image"],
            preserve_deployment=bool(execution.provenance.get("preserve_deployment")),
            created_at=getattr(execution, "created_at", None),
            updated_at=getattr(execution, "updated_at", None),
            scale=scale,
        )

    if execution_id.startswith("pending:"):
        parts = execution_id.split(":", 2)
        if len(parts) == 3:
            run_id, case_id = parts[1], parts[2]
            run = store.get_run(run_id)
            case = store.get_case(run_id, case_id)
            if run and case:
                provenance = case.create_request.provenance or run.provenance or {}
                serving = serving_metadata(case, None)
                scale = _scale_projection(serving, None)
                metadata = DeploymentMetadata(description=str(provenance.get("description") or "").strip())
                return DeploymentExecutionContext(
                    execution_id=execution_id,
                    run_id=run.id,
                    case_id=case.id,
                    status=case.status.value if hasattr(case.status, "value") else str(case.status),
                    cluster_id=_optional_str(provenance.get("cluster_server_id")),
                    cluster_session_id=_optional_str(provenance.get("cluster_session_id")),
                    namespace=_optional_str(provenance.get("deployment_namespace")),
                    name=serving["name"] or provenance.get("deployment_name"),
                    display_name=metadata.display_name or str(provenance.get("deployment_name") or ""),
                    description=metadata.description,
                    model=serving["model_name"],
                    backend=serving["backend"],
                    guide=serving["guide"],
                    endpoint=None,
                    forwarded_endpoint=None,
                    replicas=(scale or {}).get("decodeReplicas") or serving["replicas"],
                    tensor_parallel_size=serving["tensor_parallel_size"],
                    image=serving["image"],
                    preserve_deployment=bool(provenance.get("preserve_deployment")),
                    created_at=getattr(run, "created_at", None),
                    updated_at=getattr(run, "finished_at", None),
                    scale=scale,
                )

    return None


def resolve_legacy_execution_id(run_id: str | None, case_id: str | None) -> str | None:
    """Translate a historical ``run_id``/``case_id`` pair into an execution id.

    Only for reading records persisted before ``execution_id`` became the sole
    cross-module deployment reference.
    """
    if not run_id or not case_id:
        return None
    case = _get_store().get_case(run_id, case_id)
    return case.execution_id if case else None


_TERMINAL_STATUSES = {DeploymentStatus.CLEANED, DeploymentStatus.CLEANED_UP}


def list_storage_volume_usage(volume_id: str) -> list[str]:
    """Return execution ids of non-terminal executions referencing a storage volume.

    Used by the Storage module to reject deleting a volume that is still
    mounted by a deployment. This is a read-only cross-module query (the
    inverse of ``deploy.usage``'s probe registry: here Storage queries Deploy
    directly since Deploy already depends on Storage for mount resolution).
    """
    matches: list[str] = []
    store = _get_store()
    for run in store.list_runs():
        for case in run.cases:
            if not case.execution_id:
                continue
            execution = store.get_execution(case.execution_id)
            if execution is None or execution.status in _TERMINAL_STATUSES:
                continue
            runtime = _case_runtime(case)
            if str(runtime.get("storageVolumeId") or "") == volume_id:
                matches.append(case.execution_id)
    return matches


def list_namespace_usage(
    namespace: str,
    *,
    cluster_id: str | None = None,
    exclude_execution_id: str | None = None,
) -> list[str]:
    """Return execution ids of non-terminal executions referencing ``namespace``.

    A pool namespace must not be reported/allowed as available while a
    non-deleted execution still points at it, even if the Lease was released.
    Pool namespace names repeat across clusters, so callers must pass
    ``cluster_id`` to avoid one cluster blocking another.
    """
    matches: list[str] = []
    store = _get_store()
    for run in store.list_runs():
        run_provenance = getattr(run, "provenance", None) or {}
        for case in run.cases:
            if not case.execution_id or case.execution_id == exclude_execution_id:
                continue
            execution = store.get_execution(case.execution_id)
            if execution is None or execution.status in _TERMINAL_STATUSES:
                continue
            if cluster_id is not None:
                execution_provenance = getattr(execution, "provenance", None) or {}
                owner_cluster = str(
                    execution_provenance.get("cluster_server_id") or run_provenance.get("cluster_server_id") or ""
                )
                if owner_cluster != cluster_id:
                    continue
            if execution.namespace == namespace:
                matches.append(case.execution_id)
    return matches


def _case_runtime(case) -> dict[str, Any]:
    if not case.create_request.configuration_artifacts:
        return {}
    try:
        content = json.loads(case.create_request.configuration_artifacts[0].content or "{}")
    except json.JSONDecodeError:
        return {}
    runtime = content.get("runtime") if isinstance(content, dict) else None
    return runtime if isinstance(runtime, dict) else {}


def get_execution_context(execution_id: str) -> DeploymentExecutionContext:
    """Resolve a deployment execution or raise :class:`DeploymentExecutionNotFoundError`.

    This is the supported entry point for other backend modules (Monitoring,
    Simulation) that need deployment facts. Callers must not read the Deploy run
    store directly.
    """
    context = find_execution_context(execution_id)
    if context is None:
        raise DeploymentExecutionNotFoundError(f"deployment execution not found: {execution_id}")
    return context


def execution_deployment_plan(context: DeploymentExecutionContext) -> dict[str, Any]:
    """Return the stored configuration plan and rendered manifest of one execution."""
    store = _get_store()
    case = store.get_case(context.run_id, context.case_id) if context.run_id and context.case_id else None
    artifacts = case.create_request.configuration_artifacts if case and case.create_request else []
    execution = None if context.execution_id.startswith("pending:") else store.get_execution(context.execution_id)
    manifest = None
    if execution is not None:
        reference = Path(getattr(execution.artifact, "manifest_ref", None) or "")
        if reference.is_dir():
            reference = reference / "manifest.yaml"
        if reference.is_file():
            manifest = _redact_manifest_secrets(reference.read_text(encoding="utf-8"))
    return {
        "execution_id": context.execution_id,
        "namespace": context.namespace,
        "configuration_artifacts": [
            {
                "artifact_id": artifact.artifact_id,
                "kind": artifact.kind,
                "provider_ref": artifact.provider_ref,
                "schema_version": artifact.schema_version,
                "media_type": artifact.media_type,
                "content": _redact_artifact_content(artifact.content),
            }
            for artifact in artifacts
        ],
        "manifest": manifest,
    }


def _redact_manifest_secrets(manifest: str) -> str | None:
    """Redact Secret values, including Secrets nested in ``List.items``; None when unparsable."""
    try:
        documents = list(yaml.safe_load_all(manifest))
    except yaml.YAMLError:
        return None
    redacted = False
    for document in documents:
        redacted = _redact_secret_values(document) or redacted
    if not redacted:
        return manifest
    return yaml_dumps_all([document for document in documents if document is not None], sort_keys=False)


def _redact_secret_values(document: Any) -> bool:
    if not isinstance(document, dict):
        return False
    redacted = False
    if document.get("kind") == "Secret":
        for field in ("data", "stringData"):
            if isinstance(document.get(field), dict) and document[field]:
                document[field] = dict.fromkeys(document[field], "<redacted>")
                redacted = True
    items = document.get("items")
    if isinstance(items, list):
        for item in items:
            redacted = _redact_secret_values(item) or redacted
    return redacted


def _redact_artifact_content(content: str | None) -> str | None:
    if not content or "Secret" not in content:
        return content
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return _redact_manifest_secrets(content) if _is_secret_text(content) else content
    return json.dumps(_redact_embedded_manifests(value))


def _redact_embedded_manifests(value: Any) -> Any:
    if isinstance(value, dict):
        _redact_secret_values(value)
        return {key: _redact_embedded_manifests(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_embedded_manifests(item) for item in value]
    if isinstance(value, str) and _is_secret_text(value):
        return _redact_manifest_secrets(value) or "<redacted>"
    return value


def _is_secret_text(value: str) -> bool:
    return re.search(r"\bkind['\"]?\s*:\s*['\"]?Secret\b", value) is not None


def execution_cluster_id(execution) -> str | None:
    """Cluster an execution runs on, read from its provenance (``None`` when unrecorded)."""
    provenance = getattr(execution, "provenance", None) or {}
    cluster_ref = provenance.get("cluster_ref")
    if isinstance(cluster_ref, dict) and cluster_ref.get("id"):
        return str(cluster_ref["id"])
    return _optional_str(provenance.get("cluster_server_id"))


def _execution_cluster_id(execution) -> str | None:
    return execution_cluster_id(execution)


def _scale_role(role: str) -> str | None:
    if role == "serving":
        return "decode"
    return role if role in {"prefill", "decode"} else None


def _has_model_server(pod: dict[str, Any]) -> bool:
    for container in pod.get("containers") or []:
        name = str(container.get("name") or "").lower()
        if name in {"modelserver", "model-server", "vllm", "sglang"} or name.startswith("modelserver"):
            return True
        command = container.get("command") or []
        args = container.get("args") or []
        if isinstance(command, str):
            command = [command]
        if isinstance(args, str):
            args = [args]
        invocation = " ".join(str(item) for item in [*command, *args]).lower()
        if "vllm serve" in invocation or "sglang" in invocation:
            return True
    return False


def _execution_manifest_documents(execution) -> list[dict[str, Any]]:
    reference = Path(execution.artifact.manifest_ref or "")
    if reference.is_dir():
        reference = reference / "manifest.yaml"
    if not reference.is_file():
        return []
    try:
        return [
            document
            for document in yaml.safe_load_all(reference.read_text(encoding="utf-8"))
            if isinstance(document, dict)
        ]
    except yaml.YAMLError as error:
        raise DeploymentScaleError(f"rendered deployment manifest is invalid YAML: {error}") from error


async def _live_deployments(execution) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cluster_id = _execution_cluster_id(execution)
    if not execution.namespace or not cluster_id:
        return [], {}
    try:
        result = await run_kubectl(
            ["get", "deployments", "--namespace", execution.namespace, "--output", "json"],
            timeout=10,
            cluster_id=cluster_id,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return [], {}
    if result.returncode != 0:
        return [], {}
    try:
        items = json.loads(result.stdout or "{}").get("items") or []
    except (TypeError, ValueError):
        return [], {}
    replicas: dict[str, int] = {}
    for item in items:
        name = str((item.get("metadata") or {}).get("name") or "")
        value = (item.get("spec") or {}).get("replicas")
        if name and isinstance(value, int):
            replicas[name] = value
    return items, replicas


async def _live_disaggregated_sets(execution, names: set[str]) -> dict[str, dict[str, Any]]:
    cluster_id = _execution_cluster_id(execution)
    if not execution.namespace or not cluster_id:
        return {}
    result: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        try:
            response = await run_kubectl(
                ["get", "disaggregatedset", name, "--namespace", execution.namespace, "--output", "json"],
                timeout=10,
                cluster_id=cluster_id,
            )
        except (FileNotFoundError, TimeoutError, OSError):
            continue
        if response.returncode != 0:
            continue
        try:
            document = json.loads(response.stdout or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(document, dict) and document.get("kind") == "DisaggregatedSet":
            result[name] = document
    return result


def _scale_workloads(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from llm_d_lens.configuration.manifest_facts import workload_roles

    workloads: list[dict[str, Any]] = []
    unsupported: list[str] = []
    for item in workload_roles(documents):
        if not _has_model_server(item.get("pod") or {}):
            continue
        role = _scale_role(str(item.get("role") or ""))
        if role is None:
            continue
        name = str(item.get("name") or "")
        kind = str(item.get("kind") or "")
        if not name:
            continue
        if kind not in {"Deployment", "DisaggregatedSet"}:
            unsupported.append(f"{kind}/{name}")
            continue
        role_document = item.get("role_document") or {}
        scaling = role_document.get("scaling") if isinstance(role_document, dict) else None
        workloads.append(
            {
                "role": role,
                "name": name,
                "kind": kind,
                "manifestReplicas": item.get("replicas"),
                "roleIndex": item.get("role_index"),
                "slices": item.get("slices", 1),
                "scalingMode": (scaling or {}).get("mode", "Static") if isinstance(scaling, dict) else "Static",
            }
        )
    if unsupported:
        raise DeploymentScaleError(
            "Manual scaling supports Deployment and DisaggregatedSet model servers; "
            f"unsupported workloads: {', '.join(unsupported)}.",
            code="deployment_scale_unsupported",
        )
    return workloads


def _role_replicas(workloads: list[dict[str, Any]]) -> int | None:
    values = [
        workload["currentReplicas"]
        for workload in workloads
        if isinstance(workload.get("currentReplicas"), int) and workload["currentReplicas"] >= 0
    ]
    return max(values) if values else None


async def _build_scale_plan(execution) -> dict[str, Any]:
    if execution.status not in {DeploymentStatus.READY, DeploymentStatus.FAILED}:
        raise DeploymentScaleError(
            "Deployment must be ready or failed before replicas can be scaled.",
            code="deployment_scale_conflict",
            status_code=409,
        )
    if not execution.namespace or not _execution_cluster_id(execution):
        raise DeploymentScaleError(
            "Deployment namespace or cluster is unavailable.",
            code="deployment_scale_unsupported",
        )
    documents = _execution_manifest_documents(execution)
    live_items, live_replicas = await _live_deployments(execution)
    if not documents:
        documents = live_items
    workloads = _scale_workloads(documents)
    disaggregated_sets = sorted({workload["name"] for workload in workloads if workload["kind"] == "DisaggregatedSet"})
    if len(disaggregated_sets) > 1:
        raise DeploymentScaleError(
            "Manual scaling supports one DisaggregatedSet per execution.",
            code="deployment_scale_unsupported",
        )
    live_sets = await _live_disaggregated_sets(execution, set(disaggregated_sets))
    resolved: list[dict[str, Any]] = []
    for workload in workloads:
        if workload["kind"] != "DisaggregatedSet":
            workload["currentReplicas"] = live_replicas.get(str(workload["name"]), workload.get("manifestReplicas"))
            resolved.append(workload)
    for name in disaggregated_sets:
        live_document = live_sets.get(name)
        if live_document is not None:
            resolved.extend(
                workload for workload in _scale_workloads([live_document]) if workload["kind"] == "DisaggregatedSet"
            )
        else:
            resolved.extend(
                workload
                for workload in workloads
                if workload["kind"] == "DisaggregatedSet" and workload["name"] == name
            )
    for workload in resolved:
        if workload["kind"] == "DisaggregatedSet":
            workload["currentReplicas"] = workload.get("manifestReplicas")
    kinds = {workload["kind"] for workload in resolved}
    if len(kinds) > 1:
        raise DeploymentScaleError(
            "Manual scaling cannot mix Deployment and DisaggregatedSet workloads.",
            code="deployment_scale_unsupported",
        )
    by_role: dict[str, list[dict[str, Any]]] = {"prefill": [], "decode": []}
    for workload in resolved:
        by_role[workload["role"]].append(workload)
    prefill = by_role["prefill"]
    decode = by_role["decode"]
    if not prefill and not decode:
        raise DeploymentScaleError(
            "No scalable model-server workload was found for this execution.",
            code="deployment_scale_unsupported",
        )
    kind = next(iter(kinds), "Deployment")
    slices = 1
    if kind == "DisaggregatedSet":
        slice_counts = {
            int(workload.get("slices") or 1) for workload in resolved if workload["kind"] == "DisaggregatedSet"
        }
        if len(slice_counts) > 1:
            raise DeploymentScaleError(
                "DisaggregatedSet roles report inconsistent slice counts.",
                code="deployment_scale_unsupported",
            )
        slices = next(iter(slice_counts), 1)
    manual = (execution.provenance or {}).get("manual_scale") or {}
    return {
        "kind": kind,
        "slices": slices,
        "disaggregatedSet": disaggregated_sets[0] if disaggregated_sets else None,
        "externalRoles": sorted(
            {workload["role"] for workload in resolved if workload.get("scalingMode") == "External"}
        ),
        "prefillReplicas": _role_replicas(prefill),
        "decodeReplicas": _role_replicas(decode),
        "workloads": resolved,
        "manual": bool(manual),
    }


async def deployment_scale_plan(execution_id: str) -> dict[str, Any]:
    """Return the current scalable model-server roles for one execution."""
    execution = _get_store().get_execution(execution_id)
    if execution is None:
        raise DeploymentExecutionNotFoundError(f"deployment execution not found: {execution_id}")
    return await _build_scale_plan(execution)


def _scale_order(changes: dict[str, int], plan: dict[str, Any]) -> list[str]:
    decreasing = any(target < (plan.get(f"{role}Replicas") or 0) for role, target in changes.items())
    return ["decode", "prefill"] if decreasing else ["prefill", "decode"]


async def scale_deployment_execution(
    execution_id: str,
    request: DeploymentScaleRequest,
    *,
    actor: str | None = None,
) -> DeploymentExecutionContext:
    """Scale live model-server Deployments and record the desired replica counts."""
    async with _execution_lock(execution_id):
        store = _get_store()
        execution = store.get_execution(execution_id)
        if execution is None:
            raise DeploymentExecutionNotFoundError(f"deployment execution not found: {execution_id}")
        plan = await _build_scale_plan(execution)
        workloads = plan["workloads"]
        changes: dict[str, int] = {}
        if request.prefill_replicas is not None:
            if plan.get("prefillReplicas") is None:
                raise DeploymentScaleError(
                    "This deployment has no Prefill workload to scale.",
                    code="deployment_scale_unsupported",
                )
            changes["prefill"] = request.prefill_replicas
        if request.decode_replicas is not None:
            if plan.get("decodeReplicas") is None:
                raise DeploymentScaleError(
                    "This deployment has no Decode workload to scale.",
                    code="deployment_scale_unsupported",
                )
            changes["decode"] = request.decode_replicas
        changes = {role: target for role, target in changes.items() if target != plan.get(f"{role}Replicas")}
        if not changes:
            return get_execution_context(execution_id)
        external_roles = set(plan.get("externalRoles") or [])
        blocked = sorted(set(changes) & external_roles)
        if blocked:
            raise DeploymentScaleError(
                f"Externally managed roles cannot be scaled manually: {', '.join(blocked)}.",
                code="deployment_scale_unsupported",
            )
        cluster_id = _execution_cluster_id(execution)
        successes: dict[str, int] = {}
        failures: list[str] = []
        if plan["kind"] == "DisaggregatedSet":
            name = str(plan.get("disaggregatedSet") or "")
            if not name:
                raise DeploymentScaleError(
                    "DisaggregatedSet name is unavailable.",
                    code="deployment_scale_unsupported",
                )
            operations: list[dict[str, Any]] = []
            for role, target in changes.items():
                role_workloads = [
                    workload
                    for workload in workloads
                    if workload["role"] == role and workload["kind"] == "DisaggregatedSet"
                ]
                for workload in role_workloads:
                    operations.append(
                        {
                            "op": "add",
                            "path": f"/spec/roles/{workload['roleIndex']}/spec/replicas",
                            "value": target,
                        }
                    )
            try:
                result = await run_kubectl(
                    [
                        "patch",
                        "disaggregatedset",
                        name,
                        "--namespace",
                        str(execution.namespace),
                        "--type=json",
                        "--patch",
                        json.dumps(operations, separators=(",", ":")),
                    ],
                    timeout=60,
                    cluster_id=cluster_id,
                )
            except (FileNotFoundError, TimeoutError, OSError) as error:
                failures.append(f"DisaggregatedSet/{name}: {error}")
            else:
                if result.returncode != 0:
                    failures.append(
                        f"DisaggregatedSet/{name}: {(result.stderr or result.stdout or 'scale failed').strip()}"
                    )
                else:
                    successes.update(changes)
        else:
            for role in _scale_order(changes, plan):
                target = changes.get(role)
                if target is None:
                    continue
                role_workloads = [workload for workload in workloads if workload["role"] == role]
                role_failed = False
                for workload in role_workloads:
                    try:
                        result = await run_kubectl(
                            [
                                "scale",
                                "deployment",
                                str(workload["name"]),
                                "--namespace",
                                str(execution.namespace),
                                f"--replicas={target}",
                            ],
                            timeout=60,
                            cluster_id=cluster_id,
                        )
                    except (FileNotFoundError, TimeoutError, OSError) as error:
                        failures.append(f"{role} {workload['name']}: {error}")
                        role_failed = True
                        continue
                    if result.returncode != 0:
                        failures.append(
                            f"{role} {workload['name']}: {(result.stderr or result.stdout or 'scale failed').strip()}"
                        )
                        role_failed = True
                if not role_failed:
                    successes[role] = target
                if failures:
                    break

        provenance = dict(execution.provenance or {})
        manual = dict(provenance.get("manual_scale") or {})
        decode = successes.get("decode", manual.get("decodeReplicas", plan.get("decodeReplicas")))
        prefill = successes.get("prefill", manual.get("prefillReplicas", plan.get("prefillReplicas")))
        if decode is not None:
            manual["decodeReplicas"] = decode
        if prefill is not None:
            manual["prefillReplicas"] = prefill
        manual["kind"] = plan["kind"]
        manual["slices"] = plan["slices"]
        manual["updatedAt"] = utcnow().isoformat()
        manual["updatedBy"] = actor or ""
        provenance["manual_scale"] = manual
        store.update_execution_provenance(execution_id, provenance)
        if failures:
            raise DeploymentScaleError(
                "Deployment scale was partially applied: " + "; ".join(failures),
                code="deployment_scale_failed",
                status_code=502,
            )
        return get_execution_context(execution_id)


async def update_execution_metadata(
    execution_id: str, request: DeploymentMetadataUpdateRequest
) -> DeploymentExecutionContext:
    """Edit only a deployment's descriptive metadata.

    Runtime facts (model, namespace, image, topology, endpoint, cluster, status)
    are produced by Deploy and stay immutable here.
    """
    async with _execution_lock(execution_id):
        get_execution_context(execution_id)
        _get_store().update_execution_metadata(execution_id, request)
        return get_execution_context(execution_id)


_STANDARD_K8S_RESOURCES = {"cpu", "memory", "ephemeral-storage"}


def _find_model_server_container(pod_spec: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    containers = pod_spec.get("containers")
    if not isinstance(containers, list) or not containers:
        return None
    for idx, container in enumerate(containers):
        if isinstance(container, dict) and container.get("name") in {"modelserver", "vllm", "model-server"}:
            return idx, container
    for idx, container in enumerate(containers):
        if isinstance(container, dict):
            return idx, container
    return None


def _detect_accelerator_resource(container: dict[str, Any]) -> tuple[str | None, int | None]:
    resources = container.get("resources") if isinstance(container.get("resources"), dict) else {}
    for section in ("limits", "requests"):
        mapping = resources.get(section)
        if not isinstance(mapping, dict):
            continue
        for key, raw in mapping.items():
            if key in _STANDARD_K8S_RESOURCES or str(key).startswith("hugepages-"):
                continue
            try:
                count = int(str(raw).strip())
            except (TypeError, ValueError):
                continue
            if count > 0:
                return str(key), count
    return None, None


def _parse_int_flag(args: list[str], names: tuple[str, ...]) -> int | None:
    for idx, token in enumerate(args):
        for flag in names:
            if token == flag and idx + 1 < len(args):
                try:
                    return int(args[idx + 1])
                except ValueError:
                    return None
            if token.startswith(f"{flag}="):
                try:
                    return int(token.split("=", 1)[1])
                except ValueError:
                    return None
    return None


def _set_tp_in_args(args: list[str], tp: int) -> list[str]:
    updated = list(args)
    for idx, token in enumerate(updated):
        if token in {"--tensor-parallel-size", "-tp"} and idx + 1 < len(updated):
            updated[idx + 1] = str(tp)
            return updated
        if token.startswith("--tensor-parallel-size="):
            updated[idx] = f"--tensor-parallel-size={tp}"
            return updated
        if token.startswith("-tp="):
            updated[idx] = f"-tp={tp}"
            return updated
    updated.extend(["--tensor-parallel-size", str(tp)])
    return updated


def _split_container_env(container: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    raw_env = container.get("env")
    if not isinstance(raw_env, list):
        return [], []
    editable: list[dict[str, str]] = []
    protected: list[dict[str, Any]] = []
    for entry in raw_env:
        if not isinstance(entry, dict) or not entry.get("name"):
            continue
        if "valueFrom" in entry:
            protected.append(copy.deepcopy(entry))
        else:
            editable.append({"name": str(entry["name"]), "value": str(entry.get("value") or "")})
    return editable, protected


def _extract_runtime_workloads(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from llm_d_lens.configuration.manifest_facts import workload_roles

    workloads: list[dict[str, Any]] = []
    for item in workload_roles(documents):
        pod = item.get("pod") or {}
        if not _has_model_server(pod):
            continue
        role = _scale_role(str(item.get("role") or ""))
        if role is None:
            continue
        kind = str(item.get("kind") or "")
        name = str(item.get("name") or "")
        if kind not in {"Deployment", "DisaggregatedSet"} or not name:
            continue
        found = _find_model_server_container(pod)
        if found is None:
            continue
        container_index, container = found
        raw_args = [str(a) for a in (container.get("args") or []) if a is not None]
        editable_env, protected_env = _split_container_env(container)
        accel_key, accel_count = _detect_accelerator_resource(container)
        tp = _parse_int_flag(raw_args, ("--tensor-parallel-size", "-tp"))
        if tp is None and accel_count is not None:
            tp = accel_count
        pp = _parse_int_flag(raw_args, ("--pipeline-parallel-size", "-pp")) or 1
        replicas = item.get("replicas")
        raw_pod_ptr = str(item.get("pod_pointer") or "")
        pod_path = re.sub(r"^/documents/\d+", "", raw_pod_ptr) or (
            f"/spec/roles/{item.get('role_index')}/spec/leaderWorkerTemplate/workerTemplate/spec"
            if kind == "DisaggregatedSet"
            else "/spec/template/spec"
        )
        raw_rep_ptr = str(item.get("replicas_pointer") or "")
        replicas_path = re.sub(r"^/documents/\d+", "", raw_rep_ptr) or (
            f"/spec/roles/{item.get('role_index')}/spec/replicas" if kind == "DisaggregatedSet" else "/spec/replicas"
        )
        workloads.append(
            {
                "role": role,
                "name": name,
                "kind": kind,
                "roleIndex": item.get("role_index"),
                "podPath": pod_path,
                "replicasPath": replicas_path,
                "slices": int(item.get("slices") or 1),
                "containerIndex": container_index,
                "containerName": str(container.get("name") or "modelserver"),
                "replicas": int(replicas) if isinstance(replicas, int) and replicas >= 0 else 1,
                "tensor_parallel_size": int(tp) if isinstance(tp, int) and tp >= 1 else 1,
                "pipeline_parallel_size": int(pp) if isinstance(pp, int) and pp >= 1 else 1,
                "args": raw_args,
                "env": editable_env,
                "protected_env": protected_env,
                "protected_env_names": [str(e["name"]) for e in protected_env],
                "accelerator_resource": accel_key,
                "resources": copy.deepcopy(container.get("resources") or {}),
                "has_env_field": "env" in container,
                "has_args_field": "args" in container,
                "has_resources_field": "resources" in container,
            }
        )
    return workloads


async def _load_runtime_workloads(execution: Any) -> tuple[list[dict[str, Any]], str]:
    if execution.status not in {DeploymentStatus.READY, DeploymentStatus.FAILED}:
        raise DeploymentScaleError(
            "Deployment must be ready or failed before runtime configuration can be edited.",
            code="deployment_runtime_update_conflict",
            status_code=409,
        )
    if not execution.namespace or not _execution_cluster_id(execution):
        raise DeploymentScaleError(
            "Deployment namespace or cluster is unavailable.",
            code="deployment_runtime_update_unsupported",
        )
    manifest_docs = _execution_manifest_documents(execution)
    manifest_workloads = _extract_runtime_workloads(manifest_docs) if manifest_docs else []
    live_deployments, _ = await _live_deployments(execution)
    disagg_names = sorted({w["name"] for w in manifest_workloads if w["kind"] == "DisaggregatedSet"})
    live_sets = await _live_disaggregated_sets(execution, set(disagg_names)) if disagg_names else {}

    live_docs: list[dict[str, Any]] = []
    if disagg_names:
        for name in disagg_names:
            if name in live_sets:
                live_docs.append(live_sets[name])
    elif live_deployments:
        live_docs.extend(live_deployments)

    source = "live" if live_docs else "manifest"
    workloads = _extract_runtime_workloads(live_docs) if live_docs else manifest_workloads
    if not workloads:
        raise DeploymentScaleError(
            "No editable Deployment or DisaggregatedSet model-server workload was found for this execution.",
            code="deployment_runtime_update_unsupported",
        )
    return workloads, source


def _public_workload_runtime(workload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": workload["role"],
        "name": workload["name"],
        "kind": workload["kind"],
        "slices": workload["slices"],
        "container_name": workload["containerName"],
        "replicas": workload["replicas"],
        "tensor_parallel_size": workload["tensor_parallel_size"],
        "args": list(workload["args"]),
        "env": [dict(item) for item in workload["env"]],
        "protected_env_names": list(workload["protected_env_names"]),
        "accelerator_resource": workload["accelerator_resource"],
    }


def _runtime_snapshot_yaml(workloads: list[dict[str, Any]]) -> str:
    summary = {
        w["role"]: {
            "workload": f"{w['kind']}/{w['name']}",
            "replicas": w["replicas"],
            "tensor_parallel_size": w["tensor_parallel_size"],
            "args": w["args"],
            "env": {item["name"]: item["value"] for item in w["env"]},
        }
        for w in workloads
    }
    return yaml.safe_dump(summary, sort_keys=False, allow_unicode=True)


async def get_deployment_runtime_config(execution_id: str) -> dict[str, Any]:
    """Return the live editable runtime parameters, environment variables, and topology for a deployment."""
    execution = _get_store().get_execution(execution_id)
    if execution is None:
        raise DeploymentExecutionNotFoundError(f"deployment execution not found: {execution_id}")
    workloads, source = await _load_runtime_workloads(execution)
    return {
        "execution_id": execution_id,
        "namespace": execution.namespace,
        "source": source,
        "workloads": [_public_workload_runtime(w) for w in workloads],
    }


async def update_deployment_runtime_config(
    execution_id: str,
    request: DeploymentRuntimeConfigUpdateRequest,
    *,
    actor: str | None = None,
) -> dict[str, Any]:
    """Preview diff (dry_run=True) or patch live Kubernetes workloads to trigger a rolling update."""
    async with _execution_lock(execution_id):
        store = _get_store()
        execution = store.get_execution(execution_id)
        if execution is None:
            raise DeploymentExecutionNotFoundError(f"deployment execution not found: {execution_id}")
        workloads, _source = await _load_runtime_workloads(execution)
        by_role: dict[str, list[dict[str, Any]]] = {}
        for workload in workloads:
            by_role.setdefault(workload["role"], []).append(workload)

        before_public = [_public_workload_runtime(w) for w in workloads]
        updated_workloads = copy.deepcopy(workloads)
        updated_by_role: dict[str, list[dict[str, Any]]] = {}
        for workload in updated_workloads:
            updated_by_role.setdefault(workload["role"], []).append(workload)

        changes: list[dict[str, Any]] = []
        touched_roles: set[str] = set()
        for patch in request.workloads:
            targets = updated_by_role.get(patch.role)
            if not targets:
                raise DeploymentScaleError(
                    f"This deployment has no {patch.role} workload to update.",
                    code="deployment_runtime_update_unsupported",
                )
            for target in targets:
                role_diff: dict[str, Any] = {
                    "role": target["role"],
                    "name": target["name"],
                    "kind": target["kind"],
                    "fields": [],
                }
                if patch.replicas is not None and patch.replicas != target["replicas"]:
                    role_diff["fields"].append(
                        {"field": "replicas", "before": target["replicas"], "after": patch.replicas}
                    )
                    target["replicas"] = patch.replicas
                if patch.args is not None:
                    new_args = [str(a) for a in patch.args]
                    if new_args != target["args"]:
                        role_diff["fields"].append({"field": "args", "before": target["args"], "after": new_args})
                        target["args"] = new_args
                        parsed_tp = _parse_int_flag(new_args, ("--tensor-parallel-size", "-tp"))
                        if parsed_tp is not None and parsed_tp >= 1:
                            target["tensor_parallel_size"] = parsed_tp
                if (
                    patch.tensor_parallel_size is not None
                    and patch.tensor_parallel_size != target["tensor_parallel_size"]
                ):
                    role_diff["fields"].append(
                        {
                            "field": "tensor_parallel_size",
                            "before": target["tensor_parallel_size"],
                            "after": patch.tensor_parallel_size,
                        }
                    )
                    target["tensor_parallel_size"] = patch.tensor_parallel_size
                    target["args"] = _set_tp_in_args(target["args"], patch.tensor_parallel_size)
                    accel_key = target.get("accelerator_resource")
                    if accel_key:
                        gpu_count = str(patch.tensor_parallel_size * target.get("pipeline_parallel_size", 1))
                        resources = target.setdefault("resources", {})
                        for section in ("limits", "requests"):
                            if isinstance(resources.get(section), dict) and accel_key in resources[section]:
                                resources[section][accel_key] = gpu_count
                if patch.env is not None:
                    seen_names: set[str] = set()
                    new_env: list[dict[str, str]] = []
                    for item in patch.env:
                        if item.name in seen_names:
                            raise DeploymentScaleError(
                                f"Duplicate environment variable name: {item.name}",
                                code="deployment_runtime_update_invalid",
                                status_code=422,
                            )
                        if item.name in target["protected_env_names"]:
                            raise DeploymentScaleError(
                                f"Environment variable '{item.name}' is managed by a secret "
                                "or field reference and cannot be overwritten.",
                                code="deployment_runtime_update_invalid",
                                status_code=422,
                            )
                        seen_names.add(item.name)
                        new_env.append({"name": item.name, "value": item.value})
                    if new_env != target["env"]:
                        role_diff["fields"].append({"field": "env", "before": target["env"], "after": new_env})
                        target["env"] = new_env
                if role_diff["fields"]:
                    changes.append(role_diff)
                    touched_roles.add(target["role"])

        after_public = [_public_workload_runtime(w) for w in updated_workloads]
        before_yaml = _runtime_snapshot_yaml(before_public)
        after_yaml = _runtime_snapshot_yaml(after_public)
        diff_text = "".join(
            difflib.unified_diff(
                before_yaml.splitlines(keepends=True),
                after_yaml.splitlines(keepends=True),
                fromfile="current",
                tofile="proposed",
            )
        )
        has_changes = bool(changes)
        if request.dry_run or not has_changes:
            payload: dict[str, Any] = {
                "dry_run": request.dry_run,
                "has_changes": has_changes,
                "diff": diff_text,
                "changes": changes,
                "workloads": after_public,
            }
            if not request.dry_run:
                payload["execution"] = get_execution_context(execution_id).api_payload()
            return payload

        cluster_id = _execution_cluster_id(execution)
        failures: list[str] = []
        changed_targets = [w for w in updated_workloads if w["role"] in touched_roles]
        disagg_targets = [w for w in changed_targets if w["kind"] == "DisaggregatedSet"]
        deploy_targets = [w for w in changed_targets if w["kind"] == "Deployment"]

        if disagg_targets:
            by_set: dict[str, list[dict[str, Any]]] = {}
            for target in disagg_targets:
                by_set.setdefault(target["name"], []).append(target)
            for set_name, targets in by_set.items():
                ops: list[dict[str, Any]] = []
                for target in targets:
                    c_idx = target["containerIndex"]
                    pod_path = target["podPath"]
                    replicas_path = target["replicasPath"]
                    merged_env = [dict(item) for item in target["env"]] + list(target["protected_env"])
                    ops.append({"op": "add", "path": replicas_path, "value": target["replicas"]})
                    ops.append(
                        {
                            "op": "add",
                            "path": f"{pod_path}/containers/{c_idx}/args",
                            "value": target["args"],
                        }
                    )
                    ops.append(
                        {
                            "op": "add",
                            "path": f"{pod_path}/containers/{c_idx}/env",
                            "value": merged_env,
                        }
                    )
                    if target.get("resources"):
                        ops.append(
                            {
                                "op": "add",
                                "path": f"{pod_path}/containers/{c_idx}/resources",
                                "value": target["resources"],
                            }
                        )
                try:
                    result = await run_kubectl(
                        [
                            "patch",
                            "disaggregatedset",
                            set_name,
                            "--namespace",
                            str(execution.namespace),
                            "--type=json",
                            "--patch",
                            json.dumps(ops, separators=(",", ":")),
                        ],
                        timeout=60,
                        cluster_id=cluster_id,
                    )
                except (FileNotFoundError, TimeoutError, OSError) as error:
                    failures.append(f"DisaggregatedSet/{set_name}: {error}")
                else:
                    if result.returncode != 0:
                        failures.append(
                            f"DisaggregatedSet/{set_name}: {(result.stderr or result.stdout or 'patch failed').strip()}"
                        )

        for target in deploy_targets:
            c_idx = target["containerIndex"]
            merged_env = [dict(item) for item in target["env"]] + list(target["protected_env"])
            ops = [
                {"op": "add", "path": "/spec/replicas", "value": target["replicas"]},
                {"op": "add", "path": f"/spec/template/spec/containers/{c_idx}/args", "value": target["args"]},
                {"op": "add", "path": f"/spec/template/spec/containers/{c_idx}/env", "value": merged_env},
            ]
            if target.get("resources"):
                ops.append(
                    {
                        "op": "add",
                        "path": f"/spec/template/spec/containers/{c_idx}/resources",
                        "value": target["resources"],
                    }
                )
            try:
                result = await run_kubectl(
                    [
                        "patch",
                        "deployment",
                        str(target["name"]),
                        "--namespace",
                        str(execution.namespace),
                        "--type=json",
                        "--patch",
                        json.dumps(ops, separators=(",", ":")),
                    ],
                    timeout=60,
                    cluster_id=cluster_id,
                )
            except (FileNotFoundError, TimeoutError, OSError) as error:
                failures.append(f"Deployment/{target['name']}: {error}")
            else:
                if result.returncode != 0:
                    failures.append(
                        f"Deployment/{target['name']}: {(result.stderr or result.stdout or 'patch failed').strip()}"
                    )

        if failures:
            raise DeploymentScaleError(
                "Rolling update patch failed: " + "; ".join(failures),
                code="deployment_runtime_update_failed",
                status_code=502,
            )

        provenance = dict(execution.provenance or {})
        manual_scale = dict(provenance.get("manual_scale") or {})
        for w in updated_workloads:
            if w["role"] == "decode":
                manual_scale["decodeReplicas"] = w["replicas"]
            elif w["role"] == "prefill":
                manual_scale["prefillReplicas"] = w["replicas"]
        manual_scale["updatedAt"] = utcnow().isoformat()
        manual_scale["updatedBy"] = actor or ""
        provenance["manual_scale"] = manual_scale
        provenance["runtime_update"] = {
            "updatedAt": utcnow().isoformat(),
            "updatedBy": actor or "",
            "roles": sorted(touched_roles),
            "workloads": [
                {
                    "role": w["role"],
                    "name": w["name"],
                    "replicas": w["replicas"],
                    "tensor_parallel_size": w["tensor_parallel_size"],
                }
                for w in updated_workloads
            ],
        }
        store.update_execution_provenance(execution_id, provenance)
        return {
            "dry_run": False,
            "has_changes": True,
            "diff": diff_text,
            "changes": changes,
            "workloads": after_public,
            "execution": get_execution_context(execution_id).api_payload(),
        }


def _auth_error_types() -> tuple[type[BaseException], ...]:
    from llm_d_lens.deploy import slice_capacity
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

    types: list[type[BaseException]] = [DeploymentClusterAuthError]
    inv_auth = getattr(slice_capacity, "ClusterInventoryAuthError", None)
    if isinstance(inv_auth, type) and issubclass(inv_auth, BaseException):
        types.append(inv_auth)
    return tuple(types)


def _stored_cleanup_digest(execution: Any) -> str | None:
    diagnostics = getattr(execution, "diagnostics", None)
    diag_val = getattr(diagnostics, "value", None) if diagnostics else None
    if not isinstance(diag_val, dict):
        return None
    cleanup = diag_val.get("cleanup")
    if not isinstance(cleanup, dict):
        return None
    phase1 = cleanup.get("phase1")
    if not isinstance(phase1, dict):
        return None
    admin_cleanup = phase1.get("adminCleanup")
    if not isinstance(admin_cleanup, dict):
        return None
    digest = admin_cleanup.get("cleanupDigest")
    return digest.strip() if isinstance(digest, str) and digest.strip() else None


async def _stop_execution_port_forward(context: Any) -> None:
    """Stop the host-side tunnel bound to an execution's endpoint, if any."""
    from urllib.parse import urlparse

    from llm_d_lens.infrastructure.kubernetes import stop_port_forward_for

    endpoint = getattr(context, "endpoint", None)
    raw = getattr(endpoint, "url", endpoint) or getattr(context, "forwarded_endpoint", None)
    namespace = getattr(context, "namespace", None)
    cluster_id = getattr(context, "cluster_id", None)
    if cluster_id is None:
        provenance = getattr(context, "provenance", None) or {}
        if isinstance(provenance, dict):
            cluster_id = provenance.get("cluster_server_id")
    if not raw or not namespace:
        return
    parsed = urlparse(str(raw))
    service = (parsed.hostname or "").split(".", 1)[0]
    if not service or not parsed.port:
        return
    try:
        await stop_port_forward_for(
            str(namespace),
            service,
            parsed.port,
            address=None,
            cluster_id=str(cluster_id) if cluster_id else None,
        )
    except Exception:  # noqa: BLE001 - tunnel cleanup must not block record deletion
        logger.debug(
            "Could not stop port-forward for execution %s",
            getattr(context, "execution_id", None),
            exc_info=True,
        )


async def _pool_namespace_no_longer_owned(context: DeploymentExecutionContext, execution: Any) -> bool:
    """True when the pool namespace positively belongs to another claim or execution.

    A failed or cancelled deployment can release its Lease while its record
    survives, and another Lens claim may then own the pool namespace. Cleaning
    (or releasing) a namespace we no longer own would touch that claim's
    resources, so drop only the record when ownership is clearly someone else's.
    That includes a foreign live claim and a namespace still referenced by another
    non-terminal execution. Any unreadable/unknown Lease state keeps the previous
    fail-closed behaviour.
    """
    from llm_d_lens.db.dao.cluster import DeploymentNamespaceDao  # noqa: PLC0415
    from llm_d_lens.deploy.namespace_pool import (  # noqa: PLC0415
        NAMESPACE_HELD_BY_OTHER_DETAIL,
        NAMESPACE_STILL_REFERENCED_PREFIX,
        pool_namespace_owned_by,
    )
    from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

    namespace = context.namespace
    cluster_id = context.cluster_id
    provenance = getattr(execution, "provenance", None) or {}
    draft_id = str(provenance.get("namespace_claim_id") or getattr(execution, "request_id", "") or "").strip()
    if not namespace or not cluster_id or not draft_id:
        return False
    try:
        entry = DeploymentNamespaceDao().get(cluster_id, namespace)
        if entry is not None and str(entry.holder_draft_id or "") == draft_id:
            # The local pool still records this draft as the holder: release it normally.
            return False
        runner = scoped_runner(cluster_id)
        owned, detail = await pool_namespace_owned_by(
            cluster_id,
            namespace,
            draft_id=draft_id,
            execution_id=context.execution_id,
            runner=runner,
        )
        if owned or not detail:
            return False
        # A readable foreign/other owner: never clean it; record-only delete is safe.
        return detail in (NAMESPACE_HELD_BY_OTHER_DETAIL,) or detail.startswith(NAMESPACE_STILL_REFERENCED_PREFIX)
    except Exception:  # noqa: BLE001 - an unreadable pool state stays fail-closed
        logger.debug("Could not verify released pool claim for %s", namespace, exc_info=True)
        return False


async def _delete_execution_records(
    context: DeploymentExecutionContext,
    *,
    delete_namespace: bool,
    store: Any | None = None,
    clean_pool_namespace: bool = True,
) -> None:
    from types import SimpleNamespace

    from llm_d_lens.deploy.namespace_pool import is_pool_namespace
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    target_store = store if store is not None else _get_store()
    # A pool namespace always belongs to its deployment: deleting the record
    # must clean the workloads and release the Lease even when the caller
    # asked to keep the namespace. The flag only controls non-pool namespaces.
    pool_cleanup = bool(clean_pool_namespace and context.namespace and is_pool_namespace(context.namespace))
    pool_released = False
    if pool_cleanup:
        get_execution = getattr(target_store, "get_execution", None)
        execution = get_execution(context.execution_id) if callable(get_execution) else None
        if execution is not None and _recorded_namespace_release(execution) is True:
            # The failed deployment already returned this namespace to the pool;
            # another claim may own it now, so drop only the record.
            pool_released = True
        elif execution is not None:
            pool_released = await _pool_namespace_no_longer_owned(context, execution)
        if pool_released:
            # Never clean or release a namespace another Lens installation now owns.
            logger.info(
                "event=deployment_pool_claim_released_skip_cleanup execution_id=%s namespace=%s",
                context.execution_id,
                context.namespace,
            )
            pool_cleanup = False
    cleanup_required = pool_cleanup or (delete_namespace and not pool_released)
    if not context.run_id and not cleanup_required:
        target_store.delete_execution(context.execution_id)
        DeploymentRunWorker._revoke_execution_shares([context.execution_id])
        await _stop_execution_port_forward(context)
        return
    if not context.run_id:
        raise ValueError("deployment pool namespace cleanup requires an active deployment run")
    manager = _get_run_manager()
    if cleanup_required:
        worker = manager.worker_for_run(context.run_id)
    else:
        local_delete = getattr(manager, "worker_for_local_delete", None)
        worker = (
            local_delete(context.run_id, store=target_store)
            if callable(local_delete)
            else DeploymentRunWorker(target_store, SimpleNamespace())
        )
    await worker.delete_case_execution(context.run_id, context.case_id, delete_namespace=cleanup_required)
    await _stop_execution_port_forward(context)


async def delete_execution(execution_id: str, *, delete_namespace: bool = True) -> None:
    """Remove a deployment's Prism records, optionally cleaning its cluster resources first.

    A deployment still used by another module is never destroyed, and cleanup
    failures keep the records so the delete can be retried. Deleting a
    deployment in a pool namespace always cleans its workloads and releases
    the claim Lease while keeping the namespace, whichever value
    ``delete_namespace`` takes. A failed deployment that already returned its
    pool namespace (recorded at release time) is deleted record-only, without
    touching a namespace another claim may now own. For any other namespace, a
    false ``delete_namespace`` leaves the Kubernetes namespace and its workloads
    running and only drops Prism's own records.
    """
    from llm_d_lens.deploy.runtime.composition import RuntimeConfigurationError

    auth_errors = _auth_error_types()
    async with _execution_lock(execution_id):
        context = get_execution_context(execution_id)
        reason = active_usage_reason(execution_id)
        if reason:
            raise DeploymentExecutionConflictError(reason, code="deployment_in_use")
        try:
            await _delete_execution_records(context, delete_namespace=delete_namespace)
        except auth_errors:
            raise
        except RuntimeConfigurationError as error:
            raise DeploymentExecutionConflictError(
                f"deployment runtime is unavailable, so cluster resources cannot be cleaned: {error}",
                code="deployment_runtime_unavailable",
            ) from error
        except DeploymentInUseError as error:
            raise DeploymentExecutionConflictError(str(error), code="deployment_in_use") from error
        except ValueError as error:
            raise DeploymentExecutionConflictError(str(error)) from error
    _execution_locks.pop(execution_id, None)


async def verify_execution_cleanup(
    execution_id: str,
    *,
    cleanup_digest: str | None = None,
    delete_record_on_verify: bool = True,
    force_delete_record: bool = False,
) -> dict[str, Any]:
    """Verify Phase-2 Orchestration administrator namespace cleanup and optionally delete Lens records."""
    from llm_d_lens.deploy.orphans import OrphanCleanupError, verify_deployment_cleanup

    auth_errors = _auth_error_types()
    async with _execution_lock(execution_id):
        store = _get_store()
        context = get_execution_context(execution_id)
        reason = active_usage_reason(execution_id)
        if reason:
            raise DeploymentExecutionConflictError(reason, code="deployment_in_use")
        if not context.namespace or not context.cluster_id:
            if delete_record_on_verify or force_delete_record:
                try:
                    await _delete_execution_records(
                        context, delete_namespace=False, store=store, clean_pool_namespace=False
                    )
                except auth_errors:
                    raise
                except DeploymentInUseError as error:
                    raise DeploymentExecutionConflictError(str(error), code="deployment_in_use") from error
                except ValueError as error:
                    raise DeploymentExecutionConflictError(str(error)) from error
                _execution_locks.pop(execution_id, None)
                return {
                    "verified": True,
                    "deleted": True,
                    "status": "deleted",
                    "message": "Deployment record deleted.",
                    "remainingOperations": [],
                    "marker": {"namespace": None, "name": None, "status": "missing", "verified": True},
                    "canVerifyMarker": False,
                    "warnings": [],
                }
            return {
                "verified": True,
                "deleted": False,
                "status": "verified",
                "message": "Deployment has no namespace to clean.",
                "remainingOperations": [],
                "marker": {"namespace": None, "name": None, "status": "missing", "verified": True},
                "canVerifyMarker": False,
                "warnings": [],
            }

        execution = None if execution_id.startswith("pending:") else store.get_execution(execution_id)
        stored_digest = _stored_cleanup_digest(execution)
        cleaned_input_digest = (
            cleanup_digest.strip() if isinstance(cleanup_digest, str) and cleanup_digest.strip() else None
        )
        if cleaned_input_digest and stored_digest and cleaned_input_digest != stored_digest:
            raise DeploymentExecutionConflictError(
                "Provided cleanupDigest does not match the recorded Phase-1 cleanup digest.",
                code="deployment_cleanup_invalid",
            )
        effective_digest = cleaned_input_digest or stored_digest

        try:
            verification = await verify_deployment_cleanup(
                execution_id=execution_id,
                cluster_id=context.cluster_id,
                namespace=context.namespace,
                cleanup_digest=effective_digest,
            )
        except auth_errors:
            raise
        except OrphanCleanupError as error:
            raise DeploymentExecutionConflictError(str(error), code="deployment_cleanup_invalid") from error

        if force_delete_record and verification["canVerifyMarker"]:
            raise DeploymentExecutionConflictError(
                "Orchestration administrator cleanup marker verification is required before deleting this record.",
                code="cleanup_marker_verification_required",
            )

        should_delete = (verification["verified"] and delete_record_on_verify) or (
            force_delete_record and not verification["canVerifyMarker"]
        )
        if not should_delete:
            return {**verification, "deleted": False}

        try:
            await _delete_execution_records(context, delete_namespace=False, store=store, clean_pool_namespace=False)
        except auth_errors:
            raise
        except DeploymentInUseError as error:
            raise DeploymentExecutionConflictError(str(error), code="deployment_in_use") from error
        except ValueError as error:
            raise DeploymentExecutionConflictError(str(error)) from error
    _execution_locks.pop(execution_id, None)
    return {
        **verification,
        "verified": True,
        "deleted": True,
        "status": "deleted",
        "message": f"Deployment {execution_id} deleted after Orchestration administrator cleanup verification.",
    }


async def ensure_execution_endpoint(execution_id: str):
    """Ensure a host-reachable endpoint exists for a deployment execution.

    Reuses a healthy port-forward or rebuilds a dead one, then returns the
    resolved endpoint. Imported lazily so this module stays importable from the
    endpoint resolver itself.
    """
    from llm_d_lens.deploy.endpoint import resolve_deployment_endpoint

    context = get_execution_context(execution_id)
    return await resolve_deployment_endpoint(context.run_id, context.case_id)
