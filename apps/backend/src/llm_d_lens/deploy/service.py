"""Deploy service backed by registered legacy GuideAdapter providers."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import threading
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from llm_d_lens.cluster.gateway_crds import ensure_router_crds
from llm_d_lens.core.hashing import stable_hash
from llm_d_lens.deploy.contracts import (
    ConfigurationArtifact,
    DeploymentArtifact,
    DeploymentCleanupNotAttemptedError,
    DeploymentCreateRequest,
    DeploymentEndpoint,
    DeploymentExecution,
    DeploymentKillRequest,
    DeploymentLogEntry,
    DeploymentLogPage,
    DeploymentLogRequest,
    DeploymentMetadata,
    DeploymentStatus,
    VersionedPayload,
)
from llm_d_lens.deploy.data_plane import resolve_data_plane
from llm_d_lens.deploy.providers.guide_adapter import GuideAdapter, GuideDeploymentArtifact
from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
from llm_d_lens.deploy.providers.hardware_profile import pin_runtime_image, resolve_cluster_vllm_image
from llm_d_lens.infrastructure.artifacts.store import register_artifacts
from llm_d_lens.infrastructure.storage.paths import storage_path
from llm_d_lens.versions import router_chart_version

logger = logging.getLogger(__name__)

NamespaceFactory = Callable[[DeploymentCreateRequest], str | Awaitable[str]]

#: Providers whose deployment contract either omits ``data_plane_kind`` (saved
#: Configuration manifests) or renders the llm-d router chart, so their EPP
#: needs the pinned router CRDs before it starts.
_ROUTER_PROVIDER_REFS = frozenset(
    {
        "optimized-baseline",
        "pd-disaggregation",
        "precise-prefix-cache-routing",
        "predicted-latency-routing",
        "predicted-latency-routing-slo",
        "tiered-prefix-cache",
    }
)

# Workers build separate service instances for polling. Creation owns readiness
# until deploy and its initial readiness check finish; polling must not race it.
_creating_executions: dict[str, DeploymentExecution] = {}


async def _occupy_pool_namespace(
    request: DeploymentCreateRequest, namespace: str | None, *, prepared: bool
) -> str | None:
    """Mark the deployment's pool namespace ``occupied`` once its resources are about to be created.

    A backend-allocated namespace whose Lease was lost is replaced by another
    one; a reviewed plan or a user-claimed namespace fails instead so the user
    sees the change before deploying.
    """
    from llm_d_lens.deploy.namespace_pool import NamespaceClaimLostError, acquire, is_pool_namespace, occupy

    cluster_id = str((request.provenance or {}).get("cluster_server_id") or "").strip()
    if not cluster_id or not is_pool_namespace(namespace):
        return namespace
    assert namespace is not None
    claim_id = (request.provenance or {}).get("namespace_claim_id")
    try:
        await occupy(
            cluster_id,
            namespace,
            draft_id=claim_id or request.request_id,
            claimed=bool(claim_id),
        )
        return namespace
    except NamespaceClaimLostError:
        policy = (request.deployment_policy.value or {}).get("namespace_policy") or {}
        if prepared or claim_id or (isinstance(policy, dict) and policy.get("exact")):
            raise
    owner_user_id = (request.provenance or {}).get("_owner_user_id")
    entry = await acquire(
        cluster_id,
        draft_id=request.request_id,
        owner_user_id=str(owner_user_id) if owner_user_id else None,
        occupied=True,
    )
    logger.warning("Deployment namespace %s was lost before creation; reallocated %s", namespace, entry.namespace)
    return entry.namespace


def _execution_storage_volume_id(execution: DeploymentExecution) -> str | None:
    """The storage volume mounted by this execution, if its configuration records one."""
    if not execution.configuration_artifacts:
        return None
    try:
        content = json.loads(execution.configuration_artifacts[0].content or "{}")
    except ValueError:
        return None
    runtime = content.get("runtime") if isinstance(content, dict) else None
    if isinstance(runtime, dict) and isinstance(runtime.get("storageVolumeId"), str):
        return runtime["storageVolumeId"].strip() or None
    return None


async def _release_pool_namespace(
    execution: DeploymentExecution,
    *,
    cleaned_up: bool,
    manifest: str | None = None,
    helm_releases: Sequence[str] = (),
    cleanup_diagnostics: dict[str, Any] | None = None,
    skip_cluster_rbac: bool = False,
) -> str | None:
    """Delete this deployment's namespace Lease and return a warning when the namespace is not reusable."""
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace, release_after_cleanup

    cluster_id = str((execution.provenance or {}).get("cluster_server_id") or "").strip()
    if not cluster_id or not is_pool_namespace(execution.namespace):
        return None
    try:
        extra_kwargs: dict[str, Any] = {}
        release_sig = inspect.signature(release_after_cleanup)
        if "manifest" in release_sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in release_sig.parameters.values()
        ):
            extra_kwargs = {
                "manifest": manifest,
                "helm_releases": helm_releases,
                "cleanup_diagnostics": cleanup_diagnostics,
                "skip_cluster_rbac": skip_cluster_rbac,
            }
        return await release_after_cleanup(
            cluster_id,
            str(execution.namespace),
            cleaned_up=cleaned_up,
            draft_id=(execution.provenance or {}).get("namespace_claim_id") or execution.request_id,
            exclude_execution_id=execution.execution_id,
            **extra_kwargs,
        )
    except Exception as error:  # the deployment delete must not fail on pool bookkeeping
        logger.warning("Releasing deployment namespace %s failed: %s", execution.namespace, error)
        return f"Namespace {execution.namespace} could not be returned to the pool: {error}"


def _record_namespace_pool_release(
    execution: DeploymentExecution | None,
    *,
    namespace: str | None,
    warning: str | None,
) -> None:
    """Record whether a failed deployment returned its pool namespace to the pool.

    Best-effort like ``_release_pool_namespace``: a bookkeeping failure must not
    mask the create/kill/clean outcome, so the marker is simply omitted on error.
    """
    try:
        if execution is None or not namespace:
            return
        from llm_d_lens.deploy.namespace_pool import is_pool_namespace, pool_managed  # noqa: PLC0415

        if not is_pool_namespace(namespace):
            return
        cluster_id = str((execution.provenance or {}).get("cluster_server_id") or "").strip()
        if not cluster_id or not pool_managed(cluster_id):
            return
        diagnostics = execution.diagnostics
        if diagnostics is None:
            return
        value = dict(diagnostics.value or {})
        value["namespace_pool"] = {
            "namespace": namespace,
            "released": warning is None,
            **({"warning": warning} if warning else {}),
        }
        diagnostics.value = value
    except Exception:  # noqa: BLE001 - release bookkeeping must not fail the operation
        logger.debug("Could not record pool namespace release for %s", namespace, exc_info=True)


def _initial_metadata(request: DeploymentCreateRequest) -> DeploymentMetadata:
    return DeploymentMetadata(description=str(request.provenance.get("description") or "").strip())


def _apply_runtime_image_policy(overrides: dict[str, Any], request: DeploymentCreateRequest) -> None:
    """Resolve runtime.image for deploy-time rendered configs without mutating officialGuide manifests."""
    if isinstance(overrides.get("officialGuide"), dict):
        return
    cluster_vllm_image = resolve_cluster_vllm_image(request.provenance.get("cluster_server_id"))
    runtime = overrides.get("runtime")
    if runtime is None:
        if cluster_vllm_image:
            overrides["runtime"] = {"image": cluster_vllm_image}
        return
    if not isinstance(runtime, dict):
        return
    explicit_override = bool(runtime.get("imageOverride") or runtime.get("runtimeImageOverride"))
    current = runtime.get("image")
    if isinstance(current, str) and current.strip():
        runtime["image"] = pin_runtime_image(
            current,
            accelerator=overrides.get("hardware_profile"),
            cluster_vllm_image=cluster_vllm_image,
            explicit_override=explicit_override,
        )
    elif cluster_vllm_image:
        runtime["image"] = cluster_vllm_image


def _with_default_model_secret(
    deployment_policy: dict[str, Any] | None, model_token: str | None, cluster_id: object
) -> dict[str, Any] | None:
    """Fall back to the plan's HF_TOKEN Secret when the configuration didn't
    request one explicitly (see the ``cache.hf-secret`` operation and the
    cluster's recorded secret coordinates). Without this, guides
    whose ``HF_TOKEN`` env is ``optional: true`` deploy successfully but
    later fail at inference/benchmark time for gated models -- see the
    "warm-up run failed ... llm-d-hf-token" class of bug this fixes.

    ``mode: "none"`` (or an empty/missing ``model_secret``) means the caller did
    not choose a token source, so the cluster's recorded secret still applies.
    Only a concrete source (``existing-secret`` / ``host``) or a per-request
    ``model_token`` is left untouched.
    """
    if not isinstance(deployment_policy, dict) or model_token:
        return deployment_policy
    existing = deployment_policy.get("model_secret")
    if existing and (not isinstance(existing, dict) or existing.get("mode") not in (None, "", "none")):
        return deployment_policy
    from llm_d_lens.cluster import registry

    cluster = registry.get_cluster(str(cluster_id)) if cluster_id else None
    if cluster is None or not cluster.hf_token_secret_namespace or not cluster.hf_token_secret_name:
        return deployment_policy
    return {
        **deployment_policy,
        "model_secret": {
            "mode": "existing-secret",
            "sourceNamespace": cluster.hf_token_secret_namespace,
            "sourceName": cluster.hf_token_secret_name,
        },
    }


class ExecutionLogArchive:
    """Append-only deployment diagnostics retained independently of Kubernetes."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._legacy_layout = base_dir is not None
        self._logs_dir = (
            Path(base_dir) / "logs" if base_dir is not None else storage_path("data", "artifacts", "deployments")
        )
        self._contexts: dict[str, dict[str, Any]] = {}
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append_snapshot(self, execution_id: str, phase: str, snapshot: dict[str, Any]) -> None:
        entries = {
            "workload": snapshot.get("modelserver_logs"),
            "events": snapshot.get("events"),
        }
        timestamp = datetime.now(UTC).isoformat()
        with self._lock:
            archive = self._archive_path(execution_id)
            archive.parent.mkdir(parents=True, exist_ok=True)
            existing = self._recorded_messages(archive)
            with archive.open("a", encoding="utf-8") as handle:
                for source, message in entries.items():
                    if not message:
                        continue
                    rendered_message = str(message)
                    if (source, rendered_message) in existing:
                        continue
                    record = {
                        "timestamp": timestamp,
                        "phase": phase,
                        "source": source,
                        "message": rendered_message,
                    }
                    handle.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._register(execution_id)

    def read_entries(self, execution_id: str) -> list[DeploymentLogEntry]:
        archive = self._archive_path(execution_id)
        if not archive.is_file():
            return []
        entries: list[DeploymentLogEntry] = []
        for line in archive.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                entries.append(
                    DeploymentLogEntry(
                        timestamp=datetime.fromisoformat(record["timestamp"]),
                        source=str(record["source"]),
                        message=str(record["message"]),
                    )
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return entries

    def has_entries(self, execution_id: str) -> bool:
        archive = self._archive_path(execution_id)
        return archive.is_file() and archive.stat().st_size > 0

    @staticmethod
    def evidence_ref(execution_id: str) -> str:
        return f"deployment-log://{execution_id}/archive"

    def _archive_path(self, execution_id: str) -> Path:
        if not execution_id or Path(execution_id).name != execution_id or execution_id in {".", ".."}:
            raise ValueError("invalid deployment execution id")
        owner = self._logs_dir / execution_id
        if owner.is_symlink():
            raise ValueError("deployment archive owner symlinks are not supported")
        root = owner.resolve()
        if not root.is_relative_to(self._logs_dir.resolve()):
            raise ValueError("deployment logs escape archive root")
        path = root / "entries.jsonl" if self._legacy_layout else root / "logs" / "entries.jsonl"
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("deployment archive symlinks are not supported")
        return path

    def register_execution(self, execution: DeploymentExecution) -> None:
        """Attach lifecycle provenance to persisted, partial diagnostic snapshots."""
        with self._lock:
            self._contexts[execution.execution_id] = {
                "source_version": {
                    "source_ref": execution.artifact.source_ref,
                    "lens": os.environ.get("LENS_SOURCE_VERSION") or "unknown",
                },
                "configuration_ids": execution.artifact.configuration_artifact_ids,
                "status": execution.status.value,
            }
            archive = self._archive_path(execution.execution_id)
            root = archive.parent if self._legacy_layout else archive.parent.parent
            root.mkdir(parents=True, exist_ok=True)
            if execution.diagnostics:
                target = root / "diagnostics.json"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(execution.diagnostics.model_dump_json(indent=2), encoding="utf-8")
                temporary.replace(target)
            self._register(execution.execution_id)

    def _register(self, execution_id: str) -> None:
        archive = self._archive_path(execution_id)
        root = archive.parent if self._legacy_layout else archive.parent.parent
        register_artifacts(
            root,
            owner_type="deployment",
            owner_id=execution_id,
            retention_class="diagnostic",
            truncated=True,
            **self._contexts.get(execution_id, {"status": "running"}),
        )

    @staticmethod
    def _recorded_messages(archive: Path) -> set[tuple[str, str]]:
        if not archive.is_file():
            return set()
        records = set()
        for line in archive.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                records.add((str(record["source"]), str(record["message"])))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return records


def _resource_wait_reason(reasons: list[str]) -> bool:
    markers = (
        "insufficient ",
        "waiting for resourceclaim",
        "waiting for resource claim",
        "resourceclaim is not allocated",
        "resource claim is not allocated",
        "cannot allocate all claims",
    )
    return any(marker in reason.lower() for reason in reasons for marker in markers)


def _pods_are_starting(diagnostics: dict) -> bool:
    """Honor container probe budgets from actual start, not time spent unscheduled."""
    pods = diagnostics.get("pod_statuses") or []
    starting = False
    now = datetime.now(UTC)
    for pod in pods:
        if pod.get("deleting") or pod.get("status", {}).get("phase") != "Running":
            return False
        containers = pod.get("containers") or []
        statuses = {item["name"]: item for item in pod.get("status", {}).get("containerStatuses") or []}
        if not containers:
            return False
        for container in containers:
            status = statuses.get(container["name"]) or {}
            if status.get("ready"):
                continue
            probe = container.get("startupProbe", container.get("readinessProbe"))
            started_at = (status.get("state", {}).get("running") or {}).get("startedAt")
            if probe is None or not started_at or status.get("restartCount", 0):
                return False
            budget = probe.get("initialDelaySeconds", 0) + probe.get("failureThreshold", 3) * max(
                probe.get("periodSeconds", 10), probe.get("timeoutSeconds", 1)
            )
            elapsed = (now - datetime.fromisoformat(started_at.replace("Z", "+00:00"))).total_seconds()
            if not 0 <= elapsed < budget:
                return False
            starting = True
    return starting


def _readiness_is_transient(reasons: list[str], diagnostics: dict | None = None) -> bool:
    """Return true for errors that reflect a temporary inability to reach the
    cluster/control-plane rather than an actual workload failure, so a brief
    network blip doesn't permanently flag a healthy deployment as failed."""
    timeout_markers = (
        "kubectl command timed out",
        "helm command timed out",
    )
    connectivity_markers = (
        "was refused",
        "connection refused",
        "connection reset",
        "no route to host",
        "i/o timeout",
        "dial tcp",
        "eof",
        "tls handshake timeout",
        "unable to connect to the server",
        "client.timeout exceeded",
        "context deadline exceeded",
    )
    evidence = list(reasons)
    if diagnostics:
        # Rollout timeouts hide scheduler reasons. Current Pending pods together
        # with allocation events distinguish resource waits from startup failures.
        pods = str(diagnostics.get("pods") or "")
        events = str(diagnostics.get("events") or "")
        evidence.append(pods)
        for pod in diagnostics.get("pod_statuses") or []:
            status = pod.get("status") or {}
            for container in [*(status.get("containerStatuses") or []), *(status.get("initContainerStatuses") or [])]:
                state = container.get("state") or {}
                evidence.append(str((state.get("waiting") or {}).get("reason") or ""))
                terminated = state.get("terminated") or {}
                if terminated.get("exitCode", 0) != 0:
                    return False
        if "pending" in pods.lower():
            reasons = [*reasons, pods, events]
    workload_failures = ("crashloopbackoff", "imagepullbackoff", "errimagepull", "oomkilled", "invalid image")
    if any(marker in reason.lower() for reason in evidence for marker in workload_failures):
        return False
    # Failed observation is not evidence that a running workload should be
    # deleted. The adapter logs and retains the query error in diagnostics.
    if (
        diagnostics
        and reasons
        and all(
            "exceeded its progress deadline" in reason.lower() or "exceeded progress deadline" in reason.lower()
            for reason in reasons
        )
        and (diagnostics.get("pod_statuses_error") or _pods_are_starting(diagnostics))
    ):
        return True
    markers = timeout_markers + connectivity_markers
    if _resource_wait_reason(reasons) or any(any(marker in reason.lower() for marker in markers) for reason in reasons):
        return True
    # Kubernetes may acknowledge apply before a following read observes the
    # new Deployment.  Only that exact ``rollout status`` response is treated
    # as transient; other "not found" errors (Secret, PVC, ConfigMap in
    # events) are genuine configuration failures.
    return any(_deployment_not_found(reason) for reason in reasons)


def _deployment_not_found(message: str) -> bool:
    normalized = message.lower()
    return "deployments.apps" in normalized and "not found" in normalized


async def _cleanup_failed_deployment(
    adapter: GuideAdapter,
    provider_execution: dict[str, Any],
    provider_artifact: GuideDeploymentArtifact,
    *,
    cluster_id: str | None,
    namespace: str | None,
    execution_id: str | None = None,
    draft_id: str | None = None,
) -> dict[str, Any]:
    """Run adapter cleanup and fall back to Phase-1 in-namespace deletion on 403 namespace delete."""
    if execution_id:
        provider_execution.setdefault("_lens_execution_id", execution_id)
    if draft_id:
        provider_execution.setdefault("_lens_draft_id", draft_id)
    cleanup = await adapter.cleanup(provider_execution, provider_artifact)
    if not isinstance(cleanup, dict) or cleanup.get("cleaned_up", False):
        return cleanup
    if not cluster_id or not namespace:
        return cleanup

    from llm_d_lens.cluster.service import _is_forbidden_output
    from llm_d_lens.deploy.orphans import (
        cleanup_in_namespace_resources,
        is_deletable_deployment_namespace,
    )
    from llm_d_lens.infrastructure.process import CommandResult

    error_text = str(cleanup.get("error") or cleanup.get("output") or "")
    error_res = CommandResult(argv=("kubectl",), returncode=1, stdout="", stderr=error_text)
    if not (_is_forbidden_output(error_res) and is_deletable_deployment_namespace(namespace, cluster_id=cluster_id)):
        return cleanup
    try:
        deleted_in_namespace = await cleanup_in_namespace_resources(cluster_id, namespace)
    except Exception as in_ns_error:
        return {
            **cleanup,
            "in_namespace_cleaned": False,
            "in_namespace_error": str(in_ns_error),
        }
    return {
        **cleanup,
        "cleaned_up": False,
        "in_namespace_cleaned": True,
        "deleted_in_namespace": deleted_in_namespace,
    }


class DeploymentService(Protocol):
    """Public deploy command and observation boundary."""

    async def create(
        self,
        request: DeploymentCreateRequest,
        *,
        model_token: str | None = None,
        on_initial_execution: Any | None = None,
    ) -> DeploymentExecution: ...

    async def kill(
        self,
        request: DeploymentKillRequest,
        execution: DeploymentExecution,
    ) -> DeploymentExecution: ...

    async def get(self, execution_id: str) -> DeploymentExecution: ...

    def restore_execution(self, execution: DeploymentExecution) -> None: ...

    async def get_logs(self, request: DeploymentLogRequest) -> DeploymentLogPage: ...

    async def refresh_diagnostics(self, execution: DeploymentExecution) -> DeploymentExecution: ...

    async def stop(self, execution: DeploymentExecution) -> DeploymentExecution: ...

    async def clean(self, execution: DeploymentExecution) -> DeploymentExecution: ...


class DeploymentCreationCancelled(asyncio.CancelledError):
    """Cancellation that retains the deployment execution cleaned during create."""

    def __init__(self, execution: DeploymentExecution) -> None:
        super().__init__("deployment creation cancelled")
        self.execution = execution


class GuideAdapterDeploymentService:
    """Compatibility service that delegates deployment lifecycle to GuideAdapter."""

    def __init__(
        self,
        catalog: GuideCatalog,
        namespace_factory: NamespaceFactory,
        log_archive: ExecutionLogArchive | None = None,
    ) -> None:
        self._catalog = catalog
        self._namespace_factory = namespace_factory
        self._log_archive = log_archive or ExecutionLogArchive()
        self._executions: dict[str, DeploymentExecution] = {}
        self._provider_executions: dict[str, tuple[GuideAdapter, GuideDeploymentArtifact, dict[str, Any]]] = {}

    async def _resolve_namespace(self, request: DeploymentCreateRequest) -> str:
        namespace = self._namespace_factory(request)
        if inspect.isawaitable(namespace):
            namespace = await namespace
        return namespace

    async def prepare(self, request: DeploymentCreateRequest) -> tuple[GuideDeploymentArtifact, dict]:
        from llm_d_lens.deploy.providers.storage_mount import require_cached_model

        artifact_input = self._single_provider_artifact(request.configuration_artifacts)
        adapter = self._catalog.get_adapter(artifact_input.provider_ref)
        if adapter is None or not callable(getattr(adapter, "prepare_router", None)):
            raise ValueError("Deployment provider does not support prepared plans")
        definition = adapter.discover()
        overrides = self._compatibility_overrides(artifact_input)
        _apply_runtime_image_policy(overrides, request)
        validation = adapter.validate_inputs(
            definition, request.cluster_snapshot.value if request.cluster_snapshot else {}, overrides
        )
        if not validation.accepted:
            raise ValueError("; ".join(validation.reasons))
        namespace = await self._resolve_namespace(request)
        overrides.update(
            {
                "_deployment_namespace": namespace,
                "_cluster_id": request.provenance.get("cluster_server_id"),
                "_placement": request.deployment_policy.value.get("placement"),
                "_runtime_class_policy": request.deployment_policy.value.get("runtime_class", {"mode": "auto"}),
            }
        )
        await require_cached_model(
            overrides, cluster_id=overrides["_cluster_id"], provider_id=artifact_input.provider_ref
        )
        artifact = await adapter.render(definition, overrides)
        if not artifact.manifest_ref or not Path(artifact.manifest_ref).is_file():
            raise ValueError("Prepared plans require a fully rendered Kubernetes manifest file")
        data_plane, warning = await resolve_data_plane(
            artifact.deployment_contract.get("data_plane_kind") or "external",
            provenance=request.provenance,
            cluster_id=overrides["_cluster_id"],
        )
        context = {
            "namespace": namespace,
            "data_plane": data_plane,
            "data_plane_warning": warning,
            "runtime": overrides.get("runtime") or {},
            "provenance": request.provenance,
            "deployment_policy": request.deployment_policy.value,
        }
        artifact = await adapter.prepare_router(artifact, context)
        from dataclasses import replace

        artifact = replace(
            artifact,
            deployment_contract={
                **artifact.deployment_contract,
                "preparedNamespace": {
                    "apiVersion": "v1",
                    "kind": "Namespace",
                    "metadata": {"name": namespace, "labels": {"lens.io/prepared-request": request.request_id}},
                },
            },
        )
        return artifact, context

    async def create(
        self,
        request: DeploymentCreateRequest,
        *,
        model_token: str | None = None,
        on_initial_execution: Any | None = None,
    ) -> DeploymentExecution:
        execution_id = str(uuid4())
        metadata = _initial_metadata(request)
        artifact_input = self._single_provider_artifact(request.configuration_artifacts)
        adapter = self._catalog.get_adapter(artifact_input.provider_ref)
        artifact = self._deployment_artifact(request, artifact_input)
        prepared_artifact, prepared_context = None, None
        if request.provenance.get("_prepared_plan_id"):
            from llm_d_lens.deploy.prepared_plans import execution_artifact

            prepared_artifact, prepared_context = await execution_artifact(request)
        if adapter is None:
            return self._store(
                DeploymentExecution(
                    execution_id=execution_id,
                    request_id=request.request_id,
                    status=DeploymentStatus.FAILED,
                    artifact=artifact,
                    configuration_artifacts=request.configuration_artifacts,
                    provenance=request.provenance,
                    metadata=metadata,
                    diagnostics=VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={"reason": "unsupported_deployment_provider"},
                    ),
                )
            )

        definition = None if prepared_artifact else adapter.discover()
        overrides = self._compatibility_overrides(artifact_input)
        # Apply cluster/profile image policy for deploy-time rendered configs;
        # immutable pre-rendered officialGuide manifests keep their embedded image.
        if not prepared_artifact:
            _apply_runtime_image_policy(overrides, request)
        cluster_snapshot = request.cluster_snapshot.value if request.cluster_snapshot else {}
        validation = None if prepared_artifact else adapter.validate_inputs(definition, cluster_snapshot, overrides)
        if validation is not None and not validation.accepted:
            return self._store(
                DeploymentExecution(
                    execution_id=execution_id,
                    request_id=request.request_id,
                    status=DeploymentStatus.FAILED,
                    artifact=artifact,
                    configuration_artifacts=request.configuration_artifacts,
                    provenance=request.provenance,
                    metadata=metadata,
                    diagnostics=VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={"reasons": validation.reasons},
                    ),
                )
            )

        provider_artifact: GuideDeploymentArtifact | None = None
        provider_execution: dict[str, Any] | None = None
        namespace: str | None = (
            prepared_context["namespace"] if prepared_context else await self._resolve_namespace(request)
        )
        occupied = False
        try:
            from llm_d_lens.deploy.providers.storage_mount import require_cached_model

            namespace = await _occupy_pool_namespace(request, namespace, prepared=prepared_context is not None)
            occupied = True
            cluster_id = request.provenance.get("cluster_server_id")
            effective_deployment_policy = _with_default_model_secret(
                request.deployment_policy.value, model_token, cluster_id
            )
            from llm_d_lens.deploy.runtime.composition import ensure_cluster_hf_secret  # noqa: PLC0415

            await ensure_cluster_hf_secret(
                namespace,
                cluster_id,
                deployment_policy=effective_deployment_policy,
                model_token=model_token,
            )

            overrides["_deployment_namespace"] = namespace
            overrides["_cluster_id"] = cluster_id
            overrides["_placement"] = request.deployment_policy.value.get("placement")
            overrides["_runtime_class_policy"] = request.deployment_policy.value.get("runtime_class", {"mode": "auto"})
            await require_cached_model(
                overrides, cluster_id=overrides["_cluster_id"], provider_id=artifact_input.provider_ref
            )
            provider_artifact = prepared_artifact or await adapter.render(definition, overrides)
            if prepared_context:
                overrides["runtime"] = prepared_context["runtime"]
            # The framework resolves the data plane (shared Gateway vs the
            # deployment's own proxy) so providers do not inspect cluster state.
            data_plane, data_plane_warning = await resolve_data_plane(
                provider_artifact.deployment_contract.get("data_plane_kind") or "external",
                provenance=request.provenance,
                cluster_id=request.provenance.get("cluster_server_id"),
            )
            if prepared_context:
                if data_plane != prepared_context["data_plane"]:
                    raise ValueError("Data plane changed after plan review; prepare a new plan")
                await adapter.validate_prepared_router(
                    provider_artifact,
                    namespace,
                    cluster_id=request.provenance.get("cluster_server_id"),
                )
            if data_plane_warning:
                logger.warning("Deployment %s: %s", execution_id, data_plane_warning)
            artifact = self._deployment_artifact(request, artifact_input, provider_artifact)
            initial_execution = DeploymentExecution(
                execution_id=execution_id,
                request_id=request.request_id,
                status=DeploymentStatus.DEPLOYING,
                artifact=artifact,
                namespace=namespace,
                configuration_artifacts=request.configuration_artifacts,
                provenance=request.provenance,
                metadata=metadata,
            )
            self._store(initial_execution)
            _creating_executions[execution_id] = initial_execution
            if callable(on_initial_execution):
                with contextlib.suppress(Exception):
                    on_initial_execution(initial_execution)
            router_backed = data_plane in {"shared_gateway", "standalone_router"} or (
                artifact_input.provider_ref in _ROUTER_PROVIDER_REFS
            )
            if router_backed and cluster_id and not prepared_artifact:
                # The EPP registers the InferenceModelRewrite GVK at startup, so
                # the pinned router CRDs must exist before the deployment runs.
                # Fail closed: a missing/failed CRD install stops the deploy.
                bundle = provider_artifact.deployment_contract.get("deploymentBundle") or {}
                helm_bundle = bundle.get("helm") if isinstance(bundle, dict) else None
                saved_router_version = helm_bundle.get("version") if isinstance(helm_bundle, dict) else None
                if saved_router_version and saved_router_version != router_chart_version():
                    logger.warning(
                        "Deployment %s: saved router version %s is not managed by this CRD preflight "
                        "(pinned %s); skipping the llm-d router CRD install",
                        execution_id,
                        saved_router_version,
                        router_chart_version(),
                    )
                else:
                    router_crds = await ensure_router_crds(cluster_id)
                    if not router_crds.get("ok"):
                        from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output
                        from llm_d_lens.deploy.capabilities import redact_kubectl_error
                        from llm_d_lens.infrastructure.kubernetes import scoped_runner
                        from llm_d_lens.infrastructure.process import CommandResult

                        crd_msg = redact_kubectl_error(str(router_crds.get("message") or "unknown error"))

                        crd_res = CommandResult(argv=("kubectl",), returncode=1, stdout="", stderr=crd_msg)
                        if _is_unauthorized_output(crd_res):
                            raise RuntimeError(
                                "llm-d router CRDs check failed due to unauthorized kubeconfig credentials"
                            )
                        router_served = False
                        if _is_forbidden_output(crd_res):
                            try:
                                probe = await scoped_runner(cluster_id).run(
                                    ["kubectl", "get", "--raw", "/apis/llm-d.ai/v1alpha2"],
                                    timeout=30,
                                )
                                if _is_unauthorized_output(probe):
                                    raise RuntimeError(
                                        "Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized)"
                                    )
                                if probe.returncode == 0 and probe.stdout:
                                    resources = json.loads(probe.stdout).get("resources") or []
                                    router_served = any(
                                        isinstance(item, dict) and item.get("name") == "inferencemodelrewrites"
                                        for item in resources
                                    )
                            except RuntimeError:
                                raise
                            except Exception:
                                router_served = False
                        if not router_served:
                            raise RuntimeError(
                                "llm-d router CRDs are not ready "
                                f"({crd_msg}); "
                                "install them from the cluster's CRDs action before deploying"
                            )
            if prepared_artifact:
                provider_execution = {
                    "namespace": namespace,
                    "provenance": dict(request.provenance or {}),
                    "_artifact": provider_artifact,
                }
            provider_execution = await adapter.deploy(
                provider_artifact,
                {
                    "namespace": namespace,
                    "deployment_policy": effective_deployment_policy,
                    "model_token": model_token,
                    "provenance": request.provenance,
                    "runtime": overrides.get("runtime") or {},
                    "data_plane": data_plane,
                    "data_plane_warning": data_plane_warning,
                },
            )
            provider_execution.setdefault("provenance", dict(request.provenance or {}))
            provider_execution["_artifact"] = provider_artifact
            deployment_snapshot = await adapter.diagnostics(provider_execution)
            self._log_archive.append_snapshot(execution_id, "deployed", deployment_snapshot)
            readiness = await adapter.readiness(provider_execution)
            if not readiness.accepted:
                diagnostics = await adapter.diagnostics(provider_execution)
                self._log_archive.append_snapshot(execution_id, "readiness_failed", diagnostics)
                still_deploying = _readiness_is_transient(readiness.reasons, diagnostics)
                cleanup = (
                    None
                    if still_deploying
                    else await _cleanup_failed_deployment(
                        adapter,
                        provider_execution,
                        provider_artifact,
                        cluster_id=cluster_id,
                        namespace=namespace,
                        execution_id=execution_id,
                        draft_id=(request.provenance or {}).get("namespace_claim_id") or request.request_id,
                    )
                )
                execution = DeploymentExecution(
                    execution_id=execution_id,
                    request_id=request.request_id,
                    status=DeploymentStatus.DEPLOYING if still_deploying else DeploymentStatus.FAILED,
                    artifact=artifact,
                    namespace=namespace,
                    configuration_artifacts=request.configuration_artifacts,
                    provenance=request.provenance,
                    data_plane=data_plane,
                    metadata=metadata,
                    evidence_refs=list(provider_execution.get("evidence_refs") or []),
                    diagnostics=VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={
                            "reasons": readiness.reasons,
                            "snapshot": diagnostics,
                            "cleanup": cleanup,
                        },
                    ),
                )
            else:
                diagnostics = await adapter.diagnostics(provider_execution)
                self._log_archive.append_snapshot(execution_id, "ready", diagnostics)
                endpoint_url = str(provider_execution.get("endpoint_url") or "")
                if not endpoint_url:
                    raise RuntimeError("provider readiness completed without an endpoint")
                baseline_endpoint_url = str(provider_execution.get("baseline_endpoint_url") or "") or None
                execution = DeploymentExecution(
                    execution_id=execution_id,
                    request_id=request.request_id,
                    status=DeploymentStatus.READY,
                    artifact=artifact,
                    endpoint=DeploymentEndpoint(url=endpoint_url, baseline_url=baseline_endpoint_url),
                    namespace=namespace,
                    configuration_artifacts=request.configuration_artifacts,
                    provenance=request.provenance,
                    data_plane=data_plane,
                    metadata=metadata,
                    evidence_refs=list(provider_execution.get("evidence_refs") or []),
                    diagnostics=VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={
                            "snapshot": diagnostics,
                            "data_plane": data_plane,
                            **({"data_plane_warning": data_plane_warning} if data_plane_warning else {}),
                        },
                    ),
                )
            if execution.status == DeploymentStatus.FAILED and occupied:
                # Readiness failed after resources existed: cleanup already ran above, so the
                # namespace claim must not stay occupied and non-expiring.
                warning = await _release_pool_namespace(execution, cleaned_up=bool((cleanup or {}).get("cleaned_up")))
                _record_namespace_pool_release(execution, namespace=namespace, warning=warning)
                if warning:
                    execution.diagnostics.value["cleanup"] = {
                        **(cleanup or {}),
                        "namespace_pool_warning": warning,
                    }
            execution = self._store(execution)
            self._provider_executions[execution.execution_id] = (adapter, provider_artifact, provider_execution)
            return execution
        except BaseException as error:
            diagnostics: dict[str, Any] | None = None
            cleanup: dict[str, Any] | None = None
            if provider_artifact is not None and provider_execution is not None:
                try:
                    diagnostics = await adapter.diagnostics(provider_execution)
                    self._log_archive.append_snapshot(execution_id, "create_failed", diagnostics)
                    cleanup = await _cleanup_failed_deployment(
                        adapter,
                        provider_execution,
                        provider_artifact,
                        cluster_id=request.provenance.get("cluster_server_id"),
                        namespace=namespace,
                        execution_id=execution_id,
                        draft_id=(request.provenance or {}).get("namespace_claim_id") or request.request_id,
                    )
                except Exception as cleanup_error:
                    cleanup = {"cleaned_up": False, "error": str(cleanup_error)}
            failed = self._store(
                DeploymentExecution(
                    execution_id=execution_id,
                    request_id=request.request_id,
                    status=DeploymentStatus.FAILED,
                    artifact=artifact,
                    namespace=namespace,
                    configuration_artifacts=request.configuration_artifacts,
                    provenance=request.provenance,
                    metadata=metadata,
                    diagnostics=VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={"reason": str(error), "snapshot": diagnostics, "cleanup": cleanup},
                    ),
                )
            )
            if occupied:
                # The execution failed before (or while) creating resources. Release the
                # namespace once cleanup has run so a failed deployment never keeps an
                # occupied, non-expiring Lease; when cleanup was incomplete the namespace
                # is marked unavailable instead of reusable. Cancellation also releases.
                warning = await _release_pool_namespace(failed, cleaned_up=bool(cleanup and cleanup.get("cleaned_up")))
                _record_namespace_pool_release(failed, namespace=namespace, warning=warning)
                failed = self._store(failed)
            if isinstance(error, asyncio.CancelledError):
                raise DeploymentCreationCancelled(failed) from error
            return failed
        finally:
            _creating_executions.pop(execution_id, None)

    async def kill(
        self,
        request: DeploymentKillRequest,
        execution: DeploymentExecution,
    ) -> DeploymentExecution:
        if request.execution_id != execution.execution_id:
            raise ValueError("kill request does not match deployment execution")
        if request.expected_namespace is not None and request.expected_namespace != execution.namespace:
            raise ValueError("kill request namespace does not match deployment execution")
        provider_state = self._provider_executions.get(execution.execution_id)
        if provider_state is None:
            raise ValueError("deployment execution is not managed by this service")
        adapter, provider_artifact, provider_execution = provider_state
        diagnostics: dict[str, Any] | None = None
        try:
            diagnostics = await adapter.diagnostics(provider_execution)
            self._archive_snapshot(execution.execution_id, "killed", diagnostics)
            cleanup = await _cleanup_failed_deployment(
                adapter,
                provider_execution,
                provider_artifact,
                cluster_id=(execution.provenance or {}).get("cluster_server_id"),
                namespace=execution.namespace,
                execution_id=execution.execution_id,
                draft_id=(execution.provenance or {}).get("namespace_claim_id") or execution.request_id,
            )
        except Exception as error:
            return self._store(
                execution.model_copy(
                    update={
                        "status": DeploymentStatus.FAILED,
                        "diagnostics": VersionedPayload(
                            schema_version="deploy-diagnostics.v1",
                            value={
                                "snapshot": diagnostics,
                                "cleanup": {"cleaned_up": False, "error": str(error)},
                                "reason": request.reason,
                            },
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        status = DeploymentStatus.CLEANED_UP if cleanup.get("cleaned_up", False) else DeploymentStatus.FAILED
        # A killed deployment no longer owns its pool namespace, so release the
        # Lease after the cleanup attempt even when resource removal was only
        # partial; the namespace is marked unavailable until it is empty again.
        warning = await _release_pool_namespace(execution, cleaned_up=bool(cleanup.get("cleaned_up", False)))
        if warning:
            cleanup = {**cleanup, "namespace_pool_warning": warning}
        updated = execution.model_copy(
            update={
                "status": status,
                "diagnostics": VersionedPayload(
                    schema_version="deploy-diagnostics.v1",
                    value={"snapshot": diagnostics, "cleanup": cleanup, "reason": request.reason},
                ),
                "updated_at": datetime.now(UTC),
            }
        )
        _record_namespace_pool_release(updated, namespace=execution.namespace, warning=warning)
        self._provider_executions.pop(execution.execution_id, None)
        return self._store(updated)

    @staticmethod
    def _has_provider_context(execution: DeploymentExecution) -> bool:
        """True when the execution has the state needed to reach cluster resources."""
        return execution.namespace is not None and bool(execution.configuration_artifacts)

    async def stop(self, execution: DeploymentExecution) -> DeploymentExecution:
        provider_state = self._provider_executions.get(execution.execution_id)
        if provider_state is None and not self._has_provider_context(execution):
            # The execution failed before any cluster resource was created.
            return self._store(
                execution.model_copy(
                    update={
                        "status": DeploymentStatus.ROLLED_BACK,
                        "diagnostics": VersionedPayload(
                            schema_version="deploy-diagnostics.v1",
                            value={"stop": {"stopped": True, "reason": "no_provider_context"}},
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        if provider_state is None:
            adapter, artifact, provider_execution = self._restored_provider_state(execution)
        else:
            adapter, artifact, provider_execution = provider_state
        diagnostics = await adapter.diagnostics(provider_execution)
        self._archive_snapshot(execution.execution_id, "stopped", diagnostics)
        provider_execution.setdefault("_lens_execution_id", execution.execution_id)
        provider_execution.setdefault(
            "_lens_draft_id",
            (execution.provenance or {}).get("namespace_claim_id") or execution.request_id,
        )
        stopped = await adapter.stop(provider_execution, artifact)
        return self._store(
            execution.model_copy(
                update={
                    "status": DeploymentStatus.ROLLED_BACK,
                    "diagnostics": VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value={"snapshot": diagnostics, "stop": stopped},
                    ),
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    async def clean(
        self, execution: DeploymentExecution, *, preserve_rendered_overlay: bool = False
    ) -> DeploymentExecution:
        from llm_d_lens.deploy.executions import (  # noqa: PLC0415
            _recorded_namespace_release,
            _stop_execution_port_forward,
        )

        if _recorded_namespace_release(execution) is True:
            # The failed deployment already returned this pool namespace to the
            # pool; another claim may own it now, so never read or clean it again.
            self._provider_executions.pop(execution.execution_id, None)
            await _stop_execution_port_forward(execution)
            existing_diagnostics = execution.diagnostics
            existing_value = (
                existing_diagnostics.value
                if existing_diagnostics is not None and isinstance(existing_diagnostics.value, dict)
                else {}
            )
            return self._store(
                execution.model_copy(
                    update={
                        "status": DeploymentStatus.CLEANED,
                        "diagnostics": VersionedPayload(
                            schema_version="deploy-diagnostics.v1",
                            value={
                                **existing_value,
                                "cleanup": {
                                    "cleaned_up": True,
                                    "reason": "namespace_pool_already_released",
                                },
                            },
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        provider_state = self._provider_executions.get(execution.execution_id)
        if provider_state is None and not self._has_provider_context(execution):
            # The execution failed before any cluster resource was created, so
            # there is nothing to clean; release any namespace claim and drop the record.
            self._provider_executions.pop(execution.execution_id, None)
            await _release_pool_namespace(execution, cleaned_up=True)
            return self._store(
                execution.model_copy(
                    update={
                        "status": DeploymentStatus.CLEANED,
                        "diagnostics": VersionedPayload(
                            schema_version="deploy-diagnostics.v1",
                            value={"cleanup": {"cleaned_up": True, "reason": "no_provider_context"}},
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        if provider_state is None:
            adapter, artifact, provider_execution = self._restored_provider_state(execution)
        else:
            adapter, artifact, provider_execution = provider_state
        diagnostics = await adapter.diagnostics(provider_execution)
        self._archive_snapshot(execution.execution_id, "cleanup", diagnostics)
        provider_execution.setdefault("_lens_execution_id", execution.execution_id)
        provider_execution.setdefault(
            "_lens_draft_id",
            (execution.provenance or {}).get("namespace_claim_id") or execution.request_id,
        )
        try:
            cleanup = await adapter.cleanup(provider_execution, artifact, force=True)
        except DeploymentCleanupNotAttemptedError:
            # Ownership/verification failed before any resource was touched.
            # Keep the namespace Lease and pool state intact so the caller can
            # fix the real condition and retry instead of losing the claim.
            raise
        except BaseException:
            # Release the namespace Lease even when resource cleanup fails (the
            # namespace is then marked unavailable until it is empty again).
            warning = await _release_pool_namespace(execution, cleaned_up=False)
            _record_namespace_pool_release(execution, namespace=execution.namespace, warning=warning)
            try:
                self._store(execution.model_copy())
            except Exception:  # noqa: BLE001 - bookkeeping must not mask the original error
                logger.debug("Could not persist pool release marker for %s", execution.execution_id, exc_info=True)
            raise
        # Resources were cleaned (even if only partially): the old local tunnel
        # must not survive a later record-deletion failure.
        await _stop_execution_port_forward(execution)
        cluster_id = str((execution.provenance or {}).get("cluster_server_id") or "") or None
        pool_namespace = False
        if cluster_id and execution.namespace:
            from llm_d_lens.deploy.namespace_pool import is_pool_namespace  # noqa: PLC0415

            pool_namespace = is_pool_namespace(execution.namespace)
            if not pool_namespace:
                # Pool namespaces keep their Bound satellite PVC/PV as baseline
                # storage for reuse; only volume deletion removes those objects.
                from llm_d_lens.deploy.orphans import delete_satellite_pv  # noqa: PLC0415

                cleanup = {
                    **cleanup,
                    "satellite_pv": await delete_satellite_pv(
                        cluster_id,
                        execution.namespace,
                        _execution_storage_volume_id(execution),
                    ),
                }
        router_manifest = provider_execution.get("router_rendered_manifest")
        router_release = provider_execution.get("router_release_name")
        helm_releases = [router_release] if isinstance(router_release, str) and router_release else []
        manifest_text = router_manifest if isinstance(router_manifest, str) else None
        rbac_already_cleaned = False
        if cleanup.get("cleaned_up", False) and cluster_id and execution.namespace:
            # Deleting the deployment namespace does not delete the cluster-scoped
            # Router EPP RBAC. Remove only objects this deployment provably owns
            # while this deployment still holds its namespace Lease.
            from llm_d_lens.deploy.orphans import cleanup_namespace_cluster_rbac  # noqa: PLC0415
            from llm_d_lens.infrastructure.kubernetes import scoped_runner  # noqa: PLC0415

            try:
                cleanup = {
                    **cleanup,
                    "cluster_rbac": await cleanup_namespace_cluster_rbac(
                        scoped_runner(cluster_id),
                        execution.namespace,
                        manifest=manifest_text,
                        helm_releases=helm_releases,
                    ),
                }
            except Exception as error:  # noqa: BLE001 - cluster RBAC cleanup must not block record deletion
                logger.debug("Could not clean deployment cluster RBAC for %s", execution.execution_id, exc_info=True)
                cleanup = {**cleanup, "cluster_rbac": {"deleted": [], "reason": str(error)}}
            rbac_already_cleaned = True
        release_diagnostics: dict[str, Any] = {}
        release_sig = inspect.signature(_release_pool_namespace)
        if "manifest" in release_sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in release_sig.parameters.values()
        ):
            pool_warning = await _release_pool_namespace(
                execution,
                cleaned_up=bool(cleanup.get("cleaned_up", False)),
                manifest=manifest_text,
                helm_releases=helm_releases,
                cleanup_diagnostics=release_diagnostics,
                skip_cluster_rbac=rbac_already_cleaned,
            )
        else:
            pool_warning = await _release_pool_namespace(execution, cleaned_up=bool(cleanup.get("cleaned_up", False)))
        if "cluster_rbac" in release_diagnostics:
            cleanup = {**cleanup, "cluster_rbac": release_diagnostics["cluster_rbac"]}
        if pool_warning:
            cleanup = {**cleanup, "namespace_pool_warning": pool_warning}
        elif pool_namespace and cluster_id and not cleanup.get("cleaned_up", False):
            # Pool cleanup keeps the namespace, so the provider's namespace-delete
            # failure is not an administrator handoff: releasing the Lease already
            # removed this deployment's resources and returned the namespace.
            from llm_d_lens.deploy.namespace_pool import pool_managed  # noqa: PLC0415

            if pool_managed(cluster_id):
                cleanup = {
                    **cleanup,
                    "cleaned_up": True,
                    "namespace_kept": True,
                    "namespace_pool_released": True,
                }
        if not cleanup.get("cleaned_up", False):
            from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output
            from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError, redact_kubectl_error
            from llm_d_lens.deploy.executions import DeploymentCleanupPermissionDenied
            from llm_d_lens.deploy.orphans import (
                is_deletable_deployment_namespace,
                prepare_deployment_cleanup_handoff,
            )
            from llm_d_lens.infrastructure.process import CommandResult

            error_text = str(cleanup.get("error") or cleanup.get("output") or "")
            error_res = CommandResult(argv=("kubectl",), returncode=1, stdout="", stderr=error_text)
            if _is_unauthorized_output(error_res):
                raise DeploymentClusterAuthError(
                    "Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized)."
                )
            sanitized_cleanup = {
                **cleanup,
                **(
                    {"error": redact_kubectl_error(str(cleanup["error"]))}
                    if isinstance(cleanup.get("error"), str)
                    else {}
                ),
                **(
                    {"output": redact_kubectl_error(str(cleanup["output"]))}
                    if isinstance(cleanup.get("output"), str)
                    else {}
                ),
            }
            if (
                _is_forbidden_output(error_res)
                and cluster_id
                and execution.namespace
                and is_deletable_deployment_namespace(execution.namespace, cluster_id=cluster_id)
            ):
                existing_diag = (
                    execution.diagnostics.value
                    if execution.diagnostics is not None and isinstance(execution.diagnostics.value, dict)
                    else {}
                )
                existing_cleanup = (
                    existing_diag.get("cleanup") if isinstance(existing_diag.get("cleanup"), dict) else {}
                )
                existing_phase1 = (
                    existing_cleanup.get("phase1") if isinstance(existing_cleanup.get("phase1"), dict) else None
                )
                if (
                    existing_phase1 is not None
                    and existing_phase1.get("phase1Completed") is True
                    and existing_phase1.get("namespace") == execution.namespace
                    and existing_phase1.get("clusterId") == cluster_id
                    and isinstance(existing_phase1.get("adminCleanup"), dict)
                ):
                    if execution.status not in {
                        DeploymentStatus.ROLLED_BACK,
                        DeploymentStatus.CLEANED,
                        DeploymentStatus.CLEANED_UP,
                    }:
                        self._store(
                            execution.model_copy(
                                update={
                                    "status": DeploymentStatus.ROLLED_BACK,
                                    "endpoint": None,
                                    "updated_at": datetime.now(UTC),
                                }
                            )
                        )
                    detail = str(
                        existing_phase1["adminCleanup"].get("detail")
                        or "Namespace cleanup requires Orchestration administrator privileges."
                    )
                    raise DeploymentCleanupPermissionDenied(detail, payload=existing_phase1)
                storage_volume_id = _execution_storage_volume_id(execution)
                router_rbac = (artifact.deployment_contract or {}).get("routerRbac") or ()
                handoff = await prepare_deployment_cleanup_handoff(
                    execution_id=execution.execution_id,
                    cluster_id=cluster_id,
                    namespace=execution.namespace,
                    router_rbac=router_rbac,
                    router_manifest=router_manifest if isinstance(router_manifest, str) else None,
                    storage_volume_id=storage_volume_id,
                )
                phase1_completed = handoff.get("phase1Completed") is True
                self._store(
                    execution.model_copy(
                        update={
                            "status": (
                                DeploymentStatus.ROLLED_BACK
                                if phase1_completed
                                and execution.status not in {DeploymentStatus.CLEANED, DeploymentStatus.CLEANED_UP}
                                else execution.status
                            ),
                            "endpoint": None if phase1_completed else execution.endpoint,
                            "diagnostics": VersionedPayload(
                                schema_version="deploy-diagnostics.v1",
                                value={"snapshot": diagnostics, "cleanup": {**sanitized_cleanup, "phase1": handoff}},
                            ),
                            "updated_at": datetime.now(UTC),
                        }
                    )
                )
                raise DeploymentCleanupPermissionDenied(
                    handoff["adminCleanup"]["detail"],
                    payload=handoff,
                )
        overlay_removed = False
        if cleanup.get("cleaned_up", False) and not preserve_rendered_overlay:
            remove_overlay = getattr(adapter, "remove_rendered_overlay", None)
            if callable(remove_overlay):
                overlay_removed = bool(remove_overlay(artifact))
        cleanup["rendered_overlay_preserved"] = preserve_rendered_overlay
        cleanup["rendered_overlay_removed"] = overlay_removed
        status = DeploymentStatus.CLEANED if cleanup.get("cleaned_up", False) else execution.status
        self._provider_executions.pop(execution.execution_id, None)
        updated = execution.model_copy(
            update={
                "status": status,
                "diagnostics": VersionedPayload(
                    schema_version="deploy-diagnostics.v1",
                    value={"snapshot": diagnostics, "cleanup": cleanup},
                ),
                "updated_at": datetime.now(UTC),
            }
        )
        _record_namespace_pool_release(updated, namespace=execution.namespace, warning=pool_warning)
        return self._store(updated)

    async def get(self, execution_id: str) -> DeploymentExecution:
        try:
            return self._executions[execution_id]
        except KeyError as error:
            raise KeyError(f"unknown deployment execution: {execution_id}") from error

    def restore_execution(self, execution: DeploymentExecution) -> None:
        """Restore durable execution state needed for post-restart log reads."""
        self._executions[execution.execution_id] = execution

    def _restored_provider_state(
        self, execution: DeploymentExecution
    ) -> tuple[GuideAdapter, GuideDeploymentArtifact, dict[str, Any]]:
        if execution.namespace is None or not execution.configuration_artifacts:
            raise ValueError("deployment execution has no persisted provider context")
        provider_ref = execution.configuration_artifacts[0].provider_ref
        adapter = self._catalog.get_adapter(provider_ref)
        if adapter is None:
            raise ValueError("deployment provider is no longer registered")
        register_namespace = getattr(adapter, "register_restored_namespace", None)
        if callable(register_namespace):
            register_namespace(execution.namespace)
        artifact = GuideDeploymentArtifact(
            guide_id=provider_ref,
            artifact_hash=execution.artifact.artifact_hash,
            manifest_ref=execution.artifact.manifest_ref,
            manifest_checksum=execution.artifact.manifest_checksum,
            source_ref=execution.artifact.source_ref,
            deployment_contract=dict(execution.artifact.rendered_payload.value.get("deployment_contract") or {}),
        )
        snapshot = (execution.diagnostics.value.get("snapshot") or {}) if execution.diagnostics else {}
        provider_context = {
            key: value
            for key, value in snapshot.items()
            if key.startswith(("router_", "calibration_"))
            or key in {"model", "calibrated_peak_prefill_throughput", "tokenizer_deployments"}
        }
        if execution.endpoint:
            provider_context["endpoint_url"] = execution.endpoint.url
            provider_context["baseline_endpoint_url"] = execution.endpoint.baseline_url
        return (
            adapter,
            artifact,
            {
                **provider_context,
                "namespace": execution.namespace,
                "provenance": dict(execution.provenance or {}),
                "_artifact": artifact,
            },
        )

    async def refresh_diagnostics(self, execution: DeploymentExecution) -> DeploymentExecution:
        if execution.execution_id in _creating_executions:
            return _creating_executions[execution.execution_id]
        provider_state = self._provider_executions.get(execution.execution_id)
        if provider_state is None:
            if execution.namespace is None or not execution.configuration_artifacts:
                return execution
            adapter, _artifact, provider_execution = self._restored_provider_state(execution)
        else:
            adapter, _artifact, provider_execution = provider_state
        readiness = await adapter.readiness(provider_execution)
        diagnostics = await adapter.diagnostics(provider_execution)
        self._archive_snapshot(execution.execution_id, "refreshed", diagnostics)
        endpoint = execution.endpoint
        status = execution.status
        if readiness.accepted:
            endpoint_url = str(provider_execution.get("endpoint_url") or "")
            if endpoint_url:
                baseline_endpoint_url = str(provider_execution.get("baseline_endpoint_url") or "") or (
                    execution.endpoint.baseline_url if execution.endpoint else None
                )
                endpoint = DeploymentEndpoint(
                    url=endpoint_url,
                    baseline_url=baseline_endpoint_url,
                )
                status = DeploymentStatus.READY
        elif self._namespace_was_deleted(readiness.reasons):
            status = DeploymentStatus.CLEANED
        elif _readiness_is_transient(readiness.reasons, diagnostics):
            # A transient blip (command timeout, or the control-plane being
            # briefly unreachable) says nothing about the workload itself --
            # leave the previously observed status (e.g. READY) untouched
            # instead of downgrading a healthy deployment.
            if status == DeploymentStatus.FAILED and (
                (
                    "pending" in str(diagnostics.get("pods") or "").lower()
                    and _resource_wait_reason([str(diagnostics.get("events") or "")])
                )
                or _pods_are_starting(diagnostics)
            ):
                status = DeploymentStatus.DEPLOYING
        elif execution.status not in {DeploymentStatus.CLEANED, DeploymentStatus.CLEANED_UP}:
            status = DeploymentStatus.FAILED
        value: dict[str, Any] = {"snapshot": diagnostics, "readiness": readiness.reasons}
        previous_diagnostics = execution.diagnostics
        if (
            status == DeploymentStatus.FAILED
            and previous_diagnostics is not None
            and isinstance(previous_diagnostics.value, dict)
        ):
            namespace_pool = previous_diagnostics.value.get("namespace_pool")
            if isinstance(namespace_pool, dict):
                # The release marker describes the record, not the last snapshot:
                # a readiness refresh must not make a released pool claim look owned.
                value["namespace_pool"] = namespace_pool
        return self._store(
            execution.model_copy(
                update={
                    "status": status,
                    "endpoint": endpoint,
                    "diagnostics": VersionedPayload(
                        schema_version="deploy-diagnostics.v1",
                        value=value,
                    ),
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    async def get_logs(self, request: DeploymentLogRequest) -> DeploymentLogPage:
        execution = await self.get(request.execution_id)
        archived_entries = self._log_archive.read_entries(execution.execution_id)
        if archived_entries:
            return self._log_page(execution, request, archived_entries)
        diagnostics = execution.diagnostics.value if execution.diagnostics else {}
        snapshot = diagnostics.get("snapshot") if isinstance(diagnostics, dict) else None
        snapshot = snapshot if isinstance(snapshot, dict) else {}
        if not snapshot:
            provider_state = self._provider_executions.get(execution.execution_id)
            if provider_state is None:
                adapter, _artifact, provider_execution = self._restored_provider_state(execution)
            else:
                adapter, _artifact, provider_execution = provider_state
            snapshot = await adapter.diagnostics(provider_execution)
            self._archive_snapshot(execution.execution_id, "queried", snapshot)
            execution = self._store(
                execution.model_copy(
                    update={
                        "diagnostics": VersionedPayload(
                            schema_version="deploy-diagnostics.v1",
                            value={"snapshot": snapshot},
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        source_map = {
            "workload": snapshot.get("modelserver_logs"),
            "events": snapshot.get("events"),
        }
        sources = request.sources or list(source_map)
        entries = [
            DeploymentLogEntry(
                timestamp=datetime.now(UTC),
                source=source,
                message=str(source_map[source]),
            )
            for source in sources
            if source_map[source]
        ]
        return self._log_page(execution, request, entries)

    def _log_page(
        self,
        execution: DeploymentExecution,
        request: DeploymentLogRequest,
        entries: list[DeploymentLogEntry],
    ) -> DeploymentLogPage:
        sources = request.sources or ["workload", "events"]
        unsupported = [source for source in sources if source not in {"workload", "events"}]
        if unsupported:
            raise ValueError(f"unsupported deployment log sources: {', '.join(unsupported)}")
        entries = [entry for entry in entries if entry.source in sources]
        offset = self._log_offset(request.cursor)
        page_entries = entries[offset : offset + request.limit]
        next_offset = offset + len(page_entries)
        next_cursor = str(next_offset) if next_offset < len(entries) else None
        evidence_refs = [ref for ref in execution.evidence_refs if ref.startswith("deployment-log://")]
        archive_ref = self._log_archive.evidence_ref(execution.execution_id)
        if self._log_archive.has_entries(execution.execution_id) and archive_ref not in evidence_refs:
            evidence_refs.append(archive_ref)
        return DeploymentLogPage(
            execution_id=execution.execution_id,
            complete=not request.follow,
            evidence_refs=evidence_refs,
            entries=page_entries,
            next_cursor=next_cursor,
        )

    def _archive_snapshot(self, execution_id: str, phase: str, snapshot: dict[str, Any] | None) -> None:
        if snapshot:
            self._log_archive.append_snapshot(execution_id, phase, snapshot)

    @staticmethod
    def _namespace_was_deleted(reasons: list[str]) -> bool:
        return any("namespaces" in reason.lower() and "not found" in reason.lower() for reason in reasons)

    @staticmethod
    def _log_offset(cursor: str | None) -> int:
        if cursor is None:
            return 0
        try:
            offset = int(cursor)
        except ValueError as error:
            raise ValueError("deployment log cursor must be a non-negative integer") from error
        if offset < 0:
            raise ValueError("deployment log cursor must be a non-negative integer")
        return offset

    @staticmethod
    def _single_provider_artifact(artifacts: list[ConfigurationArtifact]) -> ConfigurationArtifact:
        if len(artifacts) != 1:
            raise ValueError("GuideAdapter compatibility requires exactly one configuration artifact")
        provider_refs = {artifact.provider_ref for artifact in artifacts}
        if len(provider_refs) != 1:
            raise ValueError("a deployment create request must use one deployment provider")
        return artifacts[0]

    @staticmethod
    def _compatibility_overrides(artifact: ConfigurationArtifact) -> dict[str, Any]:
        if artifact.media_type != "application/json" or artifact.content is None:
            raise ValueError("GuideAdapter compatibility requires inline JSON configuration")
        parsed = json.loads(artifact.content)
        if not isinstance(parsed, dict):
            raise ValueError("GuideAdapter compatibility configuration must be a JSON object")
        return parsed

    @staticmethod
    def _deployment_artifact(
        request: DeploymentCreateRequest,
        configuration_artifact: ConfigurationArtifact,
        provider_artifact: GuideDeploymentArtifact | None = None,
    ) -> DeploymentArtifact:
        return DeploymentArtifact(
            artifact_hash=provider_artifact.artifact_hash
            if provider_artifact
            else stable_hash({"request_id": request.request_id, "checksum": configuration_artifact.checksum}),
            configuration_artifact_ids=[item.artifact_id for item in request.configuration_artifacts],
            source_ref=provider_artifact.source_ref if provider_artifact else None,
            manifest_ref=provider_artifact.manifest_ref if provider_artifact else None,
            manifest_checksum=provider_artifact.manifest_checksum if provider_artifact else None,
            values_checksum=provider_artifact.values_checksum if provider_artifact else None,
            rendered_payload=VersionedPayload(
                schema_version="deploy-rendered-artifact.v1",
                value={
                    "provider_ref": configuration_artifact.provider_ref,
                    "deployment_contract": provider_artifact.deployment_contract if provider_artifact else {},
                },
            ),
        )

    def _store(self, execution: DeploymentExecution) -> DeploymentExecution:
        self._log_archive.register_execution(execution)
        self._executions[execution.execution_id] = execution
        return execution
