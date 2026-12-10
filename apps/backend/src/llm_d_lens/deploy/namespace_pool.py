"""Deployment namespace pool: fixed ``lens-deploy-NN`` namespaces locked with in-cluster Leases.

Every Lens deployment runs in one namespace taken from a per-cluster pool of
fixed, cluster-global names (``lens-deploy-01`` ... ``lens-deploy-20``, then
expanded ten at a time). Several Lens instances or cluster registrations can
share one Kubernetes cluster, so the lock lives in the cluster: a
``coordination.k8s.io/v1`` Lease named ``lens-namespace-claim`` inside the pool
namespace. The Lens database only caches the last observed state.

Lease protocol (in namespace number order):

* no Lease: ``create`` it; a 409 means someone else won, try the next one;
* a ``locked`` Lease whose ``renewTime + leaseDurationSeconds`` passed: take it
  over with an update guarded by ``resourceVersion`` (conflict: next one);
* an unexpired or ``occupied`` Lease: next one;
* after locking, the namespace must still be empty, otherwise release it.

``locked`` Leases expire; the configuration page renews them. Submitting a
deployment turns the Lease ``occupied`` (no expiry). Deleting a deployment
cleans only its resources, keeps the namespace, its RBAC and marker, then
deletes the Lease and re-checks that the namespace is empty.

Every decision that depends on what the kubeconfig may do is taken from
SelfSubjectAccessReview answers. With a cluster-admin kubeconfig Lens creates
and authorizes pool namespaces itself; otherwise it renders one Orchestration
administrator script that creates and/or grants only what is missing. Access an
administrator granted by hand (namespace, RoleBinding, broader ClusterRole or
EPP auth-delegator binding) is recognized and never re-scripted.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState
from llm_d_lens.infrastructure import yaml_dumps
from llm_d_lens.infrastructure.process import CommandResult

logger = logging.getLogger(__name__)

POOL_PREFIX = "lens-deploy-"
INITIAL_POOL_SIZE = 20
#: Synthetic operation id the permission report uses for pool-only administrator work.
POOL_ADMIN_OPERATION_ID = "namespace-pool.admin"
EXPANSION_BATCH_SIZE = 10
TOTAL_WARNING_THRESHOLD = 100
DEFAULT_LEASE_DURATION_SECONDS = 1800
DEFAULT_LOW_WATERMARK = 3
LEASE_NAME = "lens-namespace-claim"
#: Detail returned when the kubeconfig cannot read the pool claim Lease; callers must fail closed.
LEASE_UNREADABLE_DETAIL = "The kubeconfig cannot read the pool claim Lease."
#: Detail returned when a live Lease belongs to another Lens claim.
NAMESPACE_HELD_BY_OTHER_DETAIL = "The pool namespace is held by another Lens claim."
#: Prefix of the detail returned when another non-terminal execution references the namespace.
NAMESPACE_STILL_REFERENCED_PREFIX = "The pool namespace is still referenced by "
CLAIM_STATE_ANNOTATION = "lens.llm-d.ai/claim-state"
POOL_NAMESPACE_LABEL = "lens.llm-d.ai/deployment-pool"
CLAIM_LOCKED = "locked"
CLAIM_OCCUPIED = "occupied"
LEASE_DURATION_ENV = "LENS_DEPLOY_NAMESPACE_LEASE_SECONDS"
LOW_WATERMARK_ENV = "LENS_DEPLOY_NAMESPACE_LOW_WATERMARK"
INSTANCE_ID_ENV = "LENS_INSTANCE_ID"

_POOL_NAME_RE = re.compile(r"^lens-deploy-(\d{2,})$")
_TIMEOUT = 30
#: Namespaced types never counted as deployment content: transient or derived from other objects.
_IGNORED_TYPES = frozenset(
    {
        "events",
        "events.events.k8s.io",
        "localsubjectaccessreviews.authorization.k8s.io",
        "bindings",
    }
)
#: Deleted last: their controllers are removed first so nothing recreates them.
_DELETE_LAST_KINDS = frozenset({"job.batch", "replicaset.apps", "pod", "persistentvolumeclaim"})

_cluster_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_instance_id: str | None = None


class NamespacePoolError(ValueError):
    """A pool operation cannot complete; carries a stable code and JSON payload for the API."""

    code = "namespace_pool_error"
    status_code = 409

    def __init__(self, message: str, *, payload: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = dict(payload or {})

    def to_response_payload(self) -> dict[str, Any]:
        return {**self.payload, "code": self.code, "detail": str(self)}


class NamespacePoolExhaustedError(NamespacePoolError):
    """No pool namespace is available and Lens cannot expand the pool itself."""

    code = "namespace_pool_exhausted"


class NamespaceClaimLostError(NamespacePoolError):
    """The namespace Lease is no longer held by this deployment draft."""

    code = "namespace_claim_lost"


class NamespaceClaimNotFoundError(NamespacePoolError):
    code = "namespace_claim_not_found"
    status_code = 404


# ---------------------------------------------------------------------------
# Names, identity and configuration
# ---------------------------------------------------------------------------


def pool_namespace_name(number: int) -> str:
    if number < 1:
        raise ValueError("pool namespace numbers start at 1")
    return f"{POOL_PREFIX}{number:02d}"


def pool_number(namespace: str | None) -> int | None:
    """Return the pool number of a canonical ``lens-deploy-NN`` name, else None."""
    if not isinstance(namespace, str):
        return None
    match = _POOL_NAME_RE.fullmatch(namespace)
    if match is None:
        return None
    number = int(match.group(1))
    return number if number >= 1 and pool_namespace_name(number) == namespace else None


def is_pool_namespace(namespace: str | None) -> bool:
    return pool_number(namespace) is not None


def _positive_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, raw)
        return default
    return value if value > 0 else default


def lease_duration_seconds() -> int:
    return _positive_env(LEASE_DURATION_ENV, DEFAULT_LEASE_DURATION_SECONDS)


def low_watermark() -> int:
    return _positive_env(LOW_WATERMARK_ENV, DEFAULT_LOW_WATERMARK)


def lens_instance_id() -> str:
    """Stable identity of this Lens installation, used in Lease holder identities.

    ``LENS_INSTANCE_ID`` wins; otherwise a UUID is generated once and kept under
    ``DATA/metadata/deployments/lens-instance-id`` so occupied Leases remain
    releasable after a restart.
    """
    global _instance_id
    configured = os.environ.get(INSTANCE_ID_ENV, "").strip()
    if configured:
        return configured
    if _instance_id:
        return _instance_id
    from llm_d_lens.infrastructure.storage.paths import storage_path

    path = storage_path("data", "metadata", "deployments", "lens-instance-id")
    try:
        existing = path.read_text(encoding="utf-8").strip()
    except OSError:
        existing = ""
    if not existing:
        existing = str(uuid4())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(existing + "\n", encoding="utf-8")
        except OSError:
            logger.warning("Could not persist the Lens instance id; Lease ownership will not survive a restart")
    _instance_id = existing
    return existing


def holder_identity(cluster_id: str, draft_id: str) -> str:
    return f"{lens_instance_id()}/{cluster_id}/{draft_id}"


def _holder_prefix(cluster_id: str) -> str:
    return f"{lens_instance_id()}/{cluster_id}/"


def claim_holder_prefix(cluster_id: str) -> str:
    """Public prefix identifying this Lens instance's Leases for ``cluster_id``.

    Cluster deletion renders an administrator script that must release only the
    Leases this Lens installation holds; the script embeds this prefix so it can
    skip a namespace another Lens installation claimed.
    """
    return _holder_prefix(cluster_id)


def _cluster_lock(cluster_id: str) -> asyncio.Lock:
    lock = _cluster_locks.get(cluster_id)
    if lock is None:
        lock = asyncio.Lock()
        _cluster_locks[cluster_id] = lock
    return lock


def pool_managed(cluster_id: str | None) -> bool:
    """The pool exists only for registered clusters (sessions resolve to a registered cluster id)."""
    if not cluster_id:
        return False
    from llm_d_lens.cluster import registry as cluster_registry

    return cluster_registry.get_cluster(cluster_id) is not None


def _runner_for(cluster_id: str, runner: Any = None) -> Any:
    if runner is not None:
        return runner
    from llm_d_lens.infrastructure.kubernetes import scoped_runner

    return scoped_runner(cluster_id)


def _dao():
    from llm_d_lens.db.dao.cluster import DeploymentNamespaceDao

    return DeploymentNamespaceDao()


def standard_pool_namespaces(cluster_id: str | None) -> list[str]:
    """The fixed ``lens-deploy-NN`` names the pool ensures for this cluster.

    Uses the initial pool size even before the registry is populated, plus any
    higher numbers an expansion already recorded. This is the plan's stable
    target set for storage satellites, independent of whether Lens or an
    administrator has created the namespace yet.
    """
    entries = _dao().list(cluster_id) if cluster_id else []
    highest = max((entry.number for entry in entries), default=0)
    total = max(INITIAL_POOL_SIZE, highest)
    return [pool_namespace_name(number) for number in range(1, total + 1)]


# ---------------------------------------------------------------------------
# Kubernetes command helpers
# ---------------------------------------------------------------------------


def _reason(result: CommandResult) -> str:
    text = f"{result.stdout}\n{result.stderr}".lower()
    if "alreadyexists" in text or "already exists" in text:
        return "AlreadyExists"
    if "conflict" in text or "the object has been modified" in text:
        return "Conflict"
    if "unauthorized" in text:
        return "Unauthorized"
    if "forbidden" in text:
        return "Forbidden"
    if "notfound" in text or "not found" in text:
        return "NotFound"
    return "Error"


def _raise_if_unauthorized(result: CommandResult) -> None:
    if result.returncode != 0 and _reason(result) == "Unauthorized":
        from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

        raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")


async def _run(runner: Any, argv: list[str], *, stdin: str | None = None, timeout: float = _TIMEOUT) -> CommandResult:
    try:
        if stdin is None:
            result = await runner.run(argv, timeout=timeout)
        else:
            result = await runner.run(argv, input=stdin, timeout=timeout)
    except (FileNotFoundError, TimeoutError, OSError) as error:
        return CommandResult(tuple(argv), 1, "", str(error) or type(error).__name__)
    _raise_if_unauthorized(result)
    return result


def _micro_time(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


# ---------------------------------------------------------------------------
# Lease primitives
# ---------------------------------------------------------------------------


class LeaseView:
    """Read-only view of one ``lens-namespace-claim`` Lease."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        metadata = document.get("metadata") or {}
        spec = document.get("spec") or {}
        self.resource_version = str(metadata.get("resourceVersion") or "")
        self.holder = str(spec.get("holderIdentity") or "")
        self.state = str((metadata.get("annotations") or {}).get(CLAIM_STATE_ANNOTATION) or CLAIM_LOCKED)
        self.acquire_time = _parse_time(spec.get("acquireTime"))
        self.renew_time = _parse_time(spec.get("renewTime")) or self.acquire_time
        try:
            self.duration = int(spec.get("leaseDurationSeconds") or lease_duration_seconds())
        except (TypeError, ValueError):
            self.duration = lease_duration_seconds()

    @property
    def occupied(self) -> bool:
        return self.state == CLAIM_OCCUPIED

    def expired(self, now: datetime | None = None) -> bool:
        """Only ``locked`` Leases expire; time is judged by the holder-written renewTime."""
        if self.occupied:
            return False
        if self.renew_time is None:
            return True
        return (now or datetime.now(UTC)) >= self.renew_time + timedelta(seconds=self.duration)

    def expires_at(self) -> str | None:
        if self.occupied or self.renew_time is None:
            return None
        return (self.renew_time + timedelta(seconds=self.duration)).isoformat()


class _ForbiddenError(Exception):
    """The kubeconfig may not perform the Lease operation in this namespace."""


class _NamespaceNotFoundError(NamespacePoolError):
    """The namespace disappeared after it was observed."""


async def read_lease(runner: Any, namespace: str) -> LeaseView | None:
    result = await _run(
        runner,
        ["kubectl", "get", "lease", LEASE_NAME, "--namespace", namespace, "--ignore-not-found=true", "-o", "json"],
    )
    if result.returncode != 0:
        if _reason(result) == "NotFound":
            return None
        if _reason(result) == "Forbidden":
            raise _ForbiddenError(namespace)
        raise NamespacePoolError(f"Could not read the claim Lease in {namespace}: {_redact(result)}")
    if not (result.stdout or "").strip():
        return None
    try:
        document = json.loads(result.stdout)
    except ValueError as error:
        raise NamespacePoolError(f"Claim Lease in {namespace} returned invalid JSON") from error
    return LeaseView(document) if isinstance(document, dict) else None


def _lease_manifest(namespace: str, holder: str, state: str, now: datetime) -> dict[str, Any]:
    return {
        "apiVersion": "coordination.k8s.io/v1",
        "kind": "Lease",
        "metadata": {
            "name": LEASE_NAME,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/managed-by": "lens"},
            "annotations": {CLAIM_STATE_ANNOTATION: state},
        },
        "spec": {
            "holderIdentity": holder,
            "acquireTime": _micro_time(now),
            "renewTime": _micro_time(now),
            "leaseDurationSeconds": lease_duration_seconds(),
        },
    }


async def _create_lease(runner: Any, namespace: str, holder: str, state: str) -> bool:
    """Create the Lease; False when another holder created it first (409)."""
    body = json.dumps(_lease_manifest(namespace, holder, state, datetime.now(UTC)))
    result = await _run(runner, ["kubectl", "create", "-f", "-", "-o", "json"], stdin=body)
    if result.returncode == 0:
        return True
    reason = _reason(result)
    if reason in {"AlreadyExists", "Conflict"}:
        return False
    if reason == "Forbidden":
        raise _ForbiddenError(namespace)
    if reason == "NotFound":
        raise _NamespaceNotFoundError(f"Namespace {namespace} no longer exists")
    raise NamespacePoolError(f"Could not create the claim Lease in {namespace}: {_redact(result)}")


async def _update_lease(
    runner: Any,
    namespace: str,
    lease: LeaseView,
    *,
    holder: str | None = None,
    state: str | None = None,
    acquire: bool = False,
) -> bool:
    """Update the Lease guarded by its resourceVersion; False on a lost race."""
    now = _micro_time(datetime.now(UTC))
    spec: dict[str, Any] = {"renewTime": now, "leaseDurationSeconds": lease_duration_seconds()}
    if holder is not None:
        spec["holderIdentity"] = holder
    if acquire:
        spec["acquireTime"] = now
    metadata: dict[str, Any] = {"resourceVersion": lease.resource_version}
    if state is not None:
        metadata["annotations"] = {CLAIM_STATE_ANNOTATION: state}
    patch = json.dumps({"metadata": metadata, "spec": spec}, separators=(",", ":"))
    result = await _run(
        runner,
        ["kubectl", "patch", "lease", LEASE_NAME, "--namespace", namespace, "--type", "merge", "-p", patch],
    )
    if result.returncode == 0:
        return True
    reason = _reason(result)
    if reason in {"Conflict", "NotFound"}:
        return False
    if reason == "Forbidden":
        raise _ForbiddenError(namespace)
    raise NamespacePoolError(f"Could not update the claim Lease in {namespace}: {_redact(result)}")


async def _delete_lease(runner: Any, namespace: str, lease: LeaseView) -> bool:
    """Delete the claim Lease after a resourceVersion-guarded ownership extension.

    ``kubectl delete --raw`` does not send the DeleteOptions body (so its
    ``preconditions`` are silently dropped). Instead, extend/renew the Lease
    under the same resourceVersion CAS used by acquire/renew, then delete the
    now-live Lease. Between the CAS patch and the delete no other holder can
    take the Lease because it is live and not expired.
    """
    if not lease.resource_version:
        return False
    if not await _update_lease(runner, namespace, lease):
        return False
    result = await _run(
        runner,
        ["kubectl", "delete", "lease", LEASE_NAME, "--namespace", namespace, "--ignore-not-found=true"],
    )
    return result.returncode == 0 or _reason(result) == "NotFound"


def _redact(result: CommandResult) -> str:
    from llm_d_lens.deploy.capabilities import redact_kubectl_error

    return redact_kubectl_error((result.stderr or result.stdout or "kubectl failed").strip())[:300]


# ---------------------------------------------------------------------------
# Namespace contents ("empty") and cleanup
# ---------------------------------------------------------------------------


def _only_metrics_discovery_failures(stderr: str) -> bool:
    """A failed aggregated metrics APIService cannot hide deployment content."""
    failures = stderr.partition("unable to retrieve the complete list of server APIs: ")[2]
    if not failures.strip():
        return False
    return all(
        re.fullmatch(r"(?:[\w.-]+\.)?metrics\.k8s\.io(?:/v[\w]+)?: [^,\n]+", part.strip())
        for part in failures.strip().split(",")
    )


async def discover_namespaced_types(runner: Any) -> tuple[list[str] | None, str | None]:
    """Discover listable namespaced types and explain an incomplete discovery.

    ``kubectl`` prints the groups it could reach even when one aggregated API is
    broken, so stdout is always parsed. A broken APIService for anything other
    than a metrics API means unknown namespaced types may hold deployment
    content: the inventory is incomplete and the namespace must not be
    allocated. Metrics APIs are ignored because deployments never create them.
    """
    result = await _run(
        runner, ["kubectl", "api-resources", "--namespaced=true", "--verbs=list", "-o", "name"], timeout=60
    )
    types = []
    for line in (result.stdout or "").splitlines():
        name = line.strip()
        if not name or name in _IGNORED_TYPES or name.endswith(".metrics.k8s.io"):
            continue
        types.append(name)
    discovered = sorted(set(types)) or None
    if result.returncode != 0 and not _only_metrics_discovery_failures(result.stderr):
        reason = f"Namespaced resource discovery is incomplete: {_redact(result)}"
        logger.warning(reason)
        return None, reason
    if discovered is None:
        return None, "Namespaced resource discovery returned no listable types"
    return discovered, None


async def namespaced_resource_types(runner: Any) -> list[str] | None:
    """Discover persistent listable types; None when the inventory would be incomplete."""
    return (await discover_namespaced_types(runner))[0]


def _labels(item: Mapping[str, Any]) -> Mapping[str, Any]:
    return (item.get("metadata") or {}).get("labels") or {}


def _helm_managed(item: Mapping[str, Any]) -> bool:
    annotations = (item.get("metadata") or {}).get("annotations") or {}
    return _labels(item).get("app.kubernetes.io/managed-by") == "Helm" or "meta.helm.sh/release-name" in annotations


def _is_satellite_pvc(item: Mapping[str, Any]) -> bool:
    """Whether a namespaced PVC is a Lens Model Cache satellite.

    Satellites carry both the storage-volume id and the mount namespace they
    serve. They are pool baseline owned by a storage volume whether or not its
    record is registered yet and whether the PVC is Bound, Pending or Released —
    only storage-volume deletion may remove them.
    """
    kind = str(item.get("kind") or "")
    if kind and kind != "PersistentVolumeClaim":
        return False
    metadata = item.get("metadata") or {}
    labels = metadata.get("labels") or {}
    mount_namespace = str(labels.get("prism.ai/storage-mount-namespace") or "")
    return (
        bool(labels.get("prism.ai/storage-volume-id"))
        and bool(mount_namespace)
        and (mount_namespace == str(metadata.get("namespace") or ""))
    )


def _is_live_bound_satellite_pvc(item: Mapping[str, Any], volume_id: str) -> bool:
    """Whether a namespace PVC is the Bound satellite of an existing ready Lens volume.

    Satellite PVCs are Lens baseline storage of a deployment namespace: deleting
    the deployment must not delete them, otherwise the Retain satellite PV goes
    Released and every redeploy needs a cluster-scoped PV reset. A Pending/Lost
    PVC, or one whose volume was deleted/not ready, is a removable leftover.
    """
    from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumeStatus
    from llm_d_lens.storage.service import _satellite_pv_name
    from llm_d_lens.storage.store import default_store

    volume = default_store().get(volume_id)
    metadata = item.get("metadata") or {}
    namespace = str(metadata.get("namespace") or "")
    spec = item.get("spec") or {}
    if (
        volume is None
        or volume.status != StorageVolumeStatus.READY
        or volume.kind not in {StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS}
        or not namespace
    ):
        return False
    expected_pv = _satellite_pv_name(volume, namespace=namespace)
    if str(spec.get("volumeName") or "") != expected_pv:
        return False
    return str((item.get("status") or {}).get("phase") or "") == "Bound"


def is_baseline_object(item: Mapping[str, Any], *, claimed_at: datetime | None = None) -> bool:
    """True for objects that do not make a pool namespace "non-empty".

    Kubernetes creates the ``default`` ServiceAccount, its token Secret and the
    ``kube-root-ca.crt`` ConfigMap. Lens keeps its marker ConfigMap and claim
    Lease. Roles and RoleBindings are the namespace's authorization (by Lens or
    an administrator) unless Helm installed them or, when the claim time is
    known, they were created by the deployment after the claim. A Bound
    satellite PVC of a live ready Lens volume is baseline storage of the
    namespace, not deployment content.
    """
    from llm_d_lens.deploy.capabilities import (
        DEPLOY_ROLE_NAME,
        is_cluster_baseline_object,
    )

    kind = str(item.get("kind") or "")
    metadata = item.get("metadata") or {}
    name = str(metadata.get("name") or "")
    if is_cluster_baseline_object(item):
        return True
    if kind == "Lease":
        return name == LEASE_NAME
    if kind == "PersistentVolumeClaim":
        if _is_satellite_pvc(item):
            # Satellite removal belongs only to storage-volume deletion; a
            # Pending/Released satellite is not workload residue and must not be
            # deleted by pool self-heal or claim refresh.
            return True
        volume_id = str(_labels(item).get("prism.ai/storage-volume-id") or "")
        return _is_live_bound_satellite_pvc(item, volume_id) if volume_id else False
    if kind in {"Role", "RoleBinding"}:
        if name == DEPLOY_ROLE_NAME or _labels(item).get("app.kubernetes.io/managed-by") == "lens":
            return True
        if _helm_managed(item):
            return False
        created = _parse_time(metadata.get("creationTimestamp"))
        return claimed_at is None or created is None or created < claimed_at
    return False


class _InventoryError(NamespacePoolError):
    def __init__(self, message: str, *, forbidden: bool = False):
        super().__init__(message)
        self.state = PoolNamespaceState.PENDING_AUTHORIZATION if forbidden else PoolNamespaceState.UNAVAILABLE


async def _list_objects(runner: Any, namespace: str, types: Sequence[str]) -> list[dict[str, Any]]:
    result = await _run(
        runner,
        ["kubectl", "get", ",".join(types), "--namespace", namespace, "-o", "json"],
        timeout=60,
    )
    if result.returncode != 0:
        raise _InventoryError(
            f"Namespace inventory failed: {_redact(result)}", forbidden=_reason(result) == "Forbidden"
        )
    try:
        payload = json.loads(result.stdout or "{}")
    except ValueError as error:
        raise _InventoryError("Namespace inventory returned invalid JSON") from error
    items = payload.get("items") if isinstance(payload, dict) else None
    if (
        (payload.get("metadata") or {}).get("continue")
        or not isinstance(items, list)
        or not all(isinstance(item, dict) and item.get("kind") for item in items)
    ):
        raise _InventoryError("Namespace inventory returned an incomplete list")
    return items


def _object_ref(item: Mapping[str, Any]) -> str:
    return f"{str(item.get('kind') or 'object').lower()}/{(item.get('metadata') or {}).get('name') or ''}"


async def namespace_blockers(
    runner: Any,
    namespace: str,
    *,
    types: Sequence[str] | None = None,
    claimed_at: datetime | None = None,
) -> list[str] | None:
    """Return objects that make ``namespace`` non-empty, or None when its contents cannot be read."""
    try:
        return await _checked_blockers(runner, namespace, types=types, claimed_at=claimed_at)
    except _InventoryError:
        return None


async def _checked_blockers(runner, namespace, *, types=None, claimed_at=None, discovery_error=None):
    if types is None:
        types, discovered_error = await discover_namespaced_types(runner)
        discovery_error = discovered_error
    if not types:
        raise _InventoryError(
            discovery_error or "Namespaced resource discovery is incomplete",
            forbidden=bool(discovery_error and "forbidden" in discovery_error.lower()),
        )
    items = await _list_objects(runner, namespace, types)
    return sorted({_object_ref(item) for item in items if not is_baseline_object(item, claimed_at=claimed_at)})


def deployment_reference(
    cluster_id: str,
    namespace: str,
    *,
    exclude_execution_id: str | None = None,
) -> str | None:
    """Name a non-terminal Deploy execution still referencing ``namespace``."""
    try:
        from llm_d_lens.deploy.executions import list_namespace_usage  # noqa: PLC0415

        refs = list_namespace_usage(
            namespace,
            cluster_id=cluster_id,
            exclude_execution_id=exclude_execution_id,
        )
    except Exception:  # noqa: BLE001 - an unreadable Deploy store must fail closed
        logger.warning("Deployment execution lookup failed for %s", namespace, exc_info=True)
        return "unverified deployment execution"
    return f"deployment execution {refs[0]}" if refs else None


async def pool_namespace_owned_by(
    cluster_id: str,
    namespace: str,
    *,
    draft_id: str | None,
    execution_id: str | None = None,
    runner: Any = None,
) -> tuple[bool, str]:
    """Whether a pool namespace's claim/lease belongs to this deployment run.

    Pool ownership is the claim Lease, not the per-bootstrap marker: an admin
    bootstrap may have written the marker for an earlier deployment in the same
    reused namespace. A live Lease held by another draft is a hard refusal. When
    the Lease is absent/expired, ownership is accepted only if no other
    non-terminal execution references the namespace.
    """
    active = _runner_for(cluster_id, runner)
    try:
        lease = await read_lease(active, namespace)
    except _ForbiddenError:
        return False, LEASE_UNREADABLE_DETAIL
    except NamespacePoolError as error:
        return False, str(error)
    if lease is not None and (lease.occupied or not lease.expired()):
        if draft_id and lease.holder == holder_identity(cluster_id, draft_id):
            return True, ""
        return False, NAMESPACE_HELD_BY_OTHER_DETAIL
    other = deployment_reference(cluster_id, namespace, exclude_execution_id=execution_id)
    if other is not None:
        return False, f"{NAMESPACE_STILL_REFERENCED_PREFIX}{other}."
    return True, ""


def model_service_reference(cluster_id: str, namespace: str) -> str | None:
    """Name the model service member that still routes to ``namespace``, if any."""
    try:
        from llm_d_lens.db.dao.model_service_member import ModelServiceMemberDao

        members = ModelServiceMemberDao().list_by_cluster(cluster_id)
    except Exception:
        logger.warning("Model service membership lookup failed for %s", namespace, exc_info=True)
        return "unverified model service membership"
    for member in members:
        if getattr(member, "target_namespace", None) == namespace:
            return f"model service member {getattr(member, 'id', '')}".strip()
    return None


def _is_lens_storage_leftover(item: Mapping[str, Any]) -> bool:
    """True for a Lens storage object a pool self-heal may clean up.

    Satellite PVCs are deliberately excluded: they are baseline storage of the
    pool namespace and only storage-volume deletion removes them (see
    :func:`_is_satellite_pvc`).
    """
    if _is_satellite_pvc(item):
        return False
    labels = _labels(item)
    return bool(labels.get("prism.ai/storage-volume-id") or labels.get("prism.ai/storage-mount-namespace"))


async def clean_namespace_resources(
    runner: Any,
    namespace: str,
    *,
    lens_only: bool = False,
) -> dict[str, Any]:
    """Delete one deployment's resources from a pool namespace and keep the namespace itself.

    The namespace, its authorization, the bootstrap marker and the claim Lease
    are kept; the caller releases the Lease afterwards. ``lens_only`` restricts
    deletion to Lens-labelled satellite storage objects so a self-heal never
    removes foreign (unlabelled) resources that keep the namespace unavailable.
    """
    if not is_pool_namespace(namespace):
        raise NamespacePoolError(f"{namespace!r} is not a deployment pool namespace")
    types, discovery_error = await discover_namespaced_types(runner)
    if not types:
        return {
            "cleaned_up": False,
            "deleted": [],
            "error": discovery_error or "namespaced resource types could not be discovered",
        }
    lease: LeaseView | None
    try:
        lease = await read_lease(runner, namespace)
    except (_ForbiddenError, NamespacePoolError):
        lease = None
    claimed_at = lease.acquire_time if lease is not None else None
    try:
        items = await _list_objects(runner, namespace, types)
    except _InventoryError as error:
        return {"cleaned_up": False, "deleted": [], "error": str(error)}
    refs = sorted(
        {
            _delete_ref(item)
            for item in items
            if not is_baseline_object(item, claimed_at=claimed_at)
            and (not lens_only or _is_lens_storage_leftover(item))
        },
        key=lambda ref: (ref.split("/", 1)[0] in _DELETE_LAST_KINDS, ref),
    )
    deleted: list[str] = []
    errors: list[str] = []
    for ref in refs:
        result = await _run(
            runner, ["kubectl", "delete", ref, "--namespace", namespace, "--ignore-not-found=true"], timeout=120
        )
        if result.returncode == 0:
            deleted.append(ref)
        else:
            errors.append(f"{ref}: {_redact(result)}")
    return {
        "cleaned_up": not errors,
        "deleted": deleted,
        "output": f"Cleaned {len(deleted)} resources in pool namespace {namespace}; the namespace is kept.",
        **({"error": "; ".join(errors)} if errors else {}),
    }


def _delete_ref(item: Mapping[str, Any]) -> str:
    """kubectl ``kind.group/name`` reference for one listed object."""
    api_version = str(item.get("apiVersion") or "")
    group = api_version.split("/", 1)[0] if "/" in api_version else ""
    kind = str(item.get("kind") or "").lower()
    return (
        f"{kind}.{group}/{(item.get('metadata') or {}).get('name')}"
        if group
        else f"{kind}/{(item.get('metadata') or {}).get('name')}"
    )


# ---------------------------------------------------------------------------
# Access (SelfSubjectAccessReview) and EPP auth-delegator coverage
# ---------------------------------------------------------------------------


def deployment_access_keys(namespace: str) -> list[tuple[str, ...]]:
    """SSAR keys for one complete deployment, model-service publishing and Lease locking in ``namespace``.

    An empty ``namespace`` asks for the same access in every namespace, which a
    cluster administrator has.
    """
    from llm_d_lens.deploy.capabilities import _ssar_key, _ssar_operation_specs

    specs = _ssar_operation_specs(
        namespace=namespace or "all",
        uses_storage=True,
        uses_router=True,
        uses_lws=True,
        namespace_exists=True,
        marker={},
        epp_service_accounts=(),
        satellite_storage=None,
    )
    keys = [key for spec in specs if spec["id"] == "deploy.rbac" for key in spec["keys"]]
    keys = [(*key[:3], namespace, *key[4:]) for key in keys]
    keys.extend(_ssar_key(verb, "coordination.k8s.io", "leases", namespace) for verb in lease_verbs())
    # Emptiness inventory lists every namespaced type, including third-party CRDs. The pool Role
    # grants read on all of them; asking for the wildcard avoids discovering every type per check.
    keys.append(_ssar_key("list", "*", "*", namespace))
    return list(dict.fromkeys(keys))


def lease_verbs() -> tuple[str, ...]:
    return ("get", "create", "update", "patch", "delete")


async def _ssar(runner: Any, keys: Sequence[tuple[str, ...]]) -> dict[tuple[str, ...], bool]:
    from llm_d_lens.deploy.capabilities import _run_ssar_checks

    return await _run_ssar_checks(keys, runner=runner)


async def _cluster_capabilities(runner: Any) -> dict[str, bool]:
    from llm_d_lens.deploy.capabilities import _ssar_key

    create_ns = _ssar_key("create", "", "namespaces")
    create_crb = _ssar_key("create", "rbac.authorization.k8s.io", "clusterrolebindings")
    everywhere = deployment_access_keys("")
    answers = await _ssar(runner, [create_ns, create_crb, *everywhere])
    return {
        "createNamespaces": bool(answers.get(create_ns)),
        "createClusterRoleBindings": bool(answers.get(create_crb)),
        "accessEverywhere": all(answers.get(key) for key in everywhere),
    }


async def _namespace_access(runner: Any, namespaces: Sequence[str]) -> dict[str, bool]:
    keys_by_ns = {namespace: deployment_access_keys(namespace) for namespace in namespaces}
    answers = await _ssar(runner, [key for keys in keys_by_ns.values() for key in keys])
    return {namespace: all(answers.get(key) for key in keys) for namespace, keys in keys_by_ns.items()}


async def epp_delegated_namespaces(runner: Any) -> set[str] | None:
    """Namespaces whose ServiceAccounts already hold ``system:auth-delegator``; None when unreadable.

    Any ClusterRoleBinding counts, including one an administrator created by hand.
    """
    from llm_d_lens.deploy.capabilities import epp_auth_delegator_coverage

    coverage = await epp_auth_delegator_coverage(runner)
    if coverage is None:
        return None
    if "*" in coverage.get("", set()):
        return _EveryNamespace()
    return {namespace for namespace, subjects in coverage.items() if namespace and "*" in subjects}


class _EveryNamespace(set):
    """Coverage granted to every ServiceAccount in the cluster."""

    def __contains__(self, item: object) -> bool:
        return True


async def _existing_namespaces(runner: Any, namespaces: Sequence[str]) -> dict[str, bool | None]:
    """Existence per namespace; None when the kubeconfig cannot tell."""
    result = await _run(runner, ["kubectl", "get", "namespaces", "-o", "json"])
    if result.returncode == 0:
        try:
            names = {
                (item.get("metadata") or {}).get("name") for item in json.loads(result.stdout or "{}").get("items", [])
            }
        except (ValueError, AttributeError):
            names = None
        if names is not None:
            return {namespace: namespace in names for namespace in namespaces}
    limit = asyncio.Semaphore(5)

    async def exists(namespace):
        async with limit:
            probe = await _run(
                runner, ["kubectl", "get", "serviceaccount", "default", "--namespace", namespace, "-o", "name"]
            )
        if probe.returncode == 0:
            return namespace, True
        return namespace, False if _reason(probe) == "NotFound" else None

    return dict(await asyncio.gather(*(exists(namespace) for namespace in namespaces)))


# ---------------------------------------------------------------------------
# Pool state
# ---------------------------------------------------------------------------


def _entry(
    cluster_id: str,
    namespace: str,
    state: PoolNamespaceState,
    *,
    exists: bool = True,
    detail: str | None = None,
    holder_draft_id: str | None = None,
    owner_user_id: str | None = None,
) -> DeploymentPoolNamespace:
    return DeploymentPoolNamespace(
        cluster_id=cluster_id,
        namespace=namespace,
        number=pool_number(namespace) or 0,
        state=state,
        exists=exists,
        detail=detail,
        holder_draft_id=holder_draft_id,
        owner_user_id=owner_user_id,
    )


def _draft_from_holder(cluster_id: str, holder: str) -> str | None:
    prefix = _holder_prefix(cluster_id)
    return holder[len(prefix) :] if holder.startswith(prefix) else None


async def _observe(
    cluster_id: str,
    namespaces: Sequence[str],
    runner: Any,
    *,
    capabilities: Mapping[str, bool] | None = None,
) -> dict[str, DeploymentPoolNamespace]:
    """Read the cluster state of ``namespaces`` and cache it."""
    dao = _dao()
    previous = {entry.namespace: entry for entry in dao.list(cluster_id)}
    caps = capabilities or await _cluster_capabilities(runner)
    existence = await _existing_namespaces(runner, namespaces)
    present = [namespace for namespace in namespaces if existence.get(namespace) is not False]
    access = dict.fromkeys(present, True) if caps["accessEverywhere"] else await _namespace_access(runner, present)
    delegated = await epp_delegated_namespaces(runner)
    types: list[str] | None = None
    discovery_error: str | None = None
    if present:
        types, discovery_error = await discover_namespaced_types(runner)
    limit = asyncio.Semaphore(5)

    async def observe(namespace: str):
        old = previous.get(namespace)
        exists = existence.get(namespace)
        if exists is False:
            entry = _entry(
                cluster_id,
                namespace,
                PoolNamespaceState.PENDING_AUTHORIZATION,
                exists=False,
                detail="Namespace does not exist yet",
            )
        elif not access.get(namespace):
            entry = _entry(
                cluster_id,
                namespace,
                PoolNamespaceState.PENDING_AUTHORIZATION,
                exists=bool(exists),
                detail="The kubeconfig lacks complete deployment access in this namespace",
            )
        else:
            entry = await _observe_accessible(
                cluster_id, namespace, runner, types=types, discovery_error=discovery_error, old=old
            )
            if entry.state == PoolNamespaceState.AVAILABLE and (
                (delegated is None and not await _marker_grants_epp(runner, namespace, cluster_id))
                or (delegated is not None and namespace not in delegated and not caps["createClusterRoleBindings"])
            ):
                entry = _entry(
                    cluster_id,
                    namespace,
                    PoolNamespaceState.PENDING_AUTHORIZATION,
                    detail="EPP system:auth-delegator binding is missing",
                )
        return namespace, dao.save(entry)

    async def bounded(namespace):
        async with limit:
            return await observe(namespace)

    return dict(await asyncio.gather(*(bounded(namespace) for namespace in namespaces)))


async def _marker_grants_epp(runner: Any, namespace: str, cluster_id: str) -> bool:
    from llm_d_lens.deploy.capabilities import bootstrap_marker_authorizes, read_bootstrap_marker

    marker = await read_bootstrap_marker(cluster_id, namespace, runner=runner)
    # Availability only knows that some EPP identity was granted, not which
    # ServiceAccount a later deployment will use; the permission preflight
    # checks the deployment's own accounts against live bindings.
    return bootstrap_marker_authorizes(marker, namespace=namespace, cluster_id=cluster_id, require_epp=True)


async def _observe_accessible(
    cluster_id: str,
    namespace: str,
    runner: Any,
    *,
    types: Sequence[str] | None,
    discovery_error: str | None = None,
    old: DeploymentPoolNamespace | None,
) -> DeploymentPoolNamespace:
    try:
        lease = await read_lease(runner, namespace)
    except _ForbiddenError:
        return _entry(
            cluster_id,
            namespace,
            PoolNamespaceState.PENDING_AUTHORIZATION,
            detail="The kubeconfig cannot read Leases in this namespace",
        )
    except NamespacePoolError as error:
        return _entry(cluster_id, namespace, PoolNamespaceState.UNAVAILABLE, detail=str(error))
    if lease is not None and (lease.occupied or not lease.expired()):
        draft = _draft_from_holder(cluster_id, lease.holder)
        return _entry(
            cluster_id,
            namespace,
            PoolNamespaceState.OCCUPIED if lease.occupied else PoolNamespaceState.LOCKED,
            holder_draft_id=draft,
            owner_user_id=old.owner_user_id if old is not None and draft and old.holder_draft_id == draft else None,
            detail=None if draft else "Held by another Lens instance or cluster registration",
        )
    try:
        blockers = await _checked_blockers(runner, namespace, types=types, discovery_error=discovery_error)
    except _InventoryError as error:
        return _entry(cluster_id, namespace, error.state, detail=str(error))
    reference = model_service_reference(cluster_id, namespace)
    deployment_ref = deployment_reference(cluster_id, namespace)
    if blockers or reference or deployment_ref:
        detail = (
            f"Namespace is not empty: {', '.join(blockers[:5])}"
            if blockers
            else f"Still used by {reference}"
            if reference
            else f"Still referenced by {deployment_ref}"
        )
        return _entry(cluster_id, namespace, PoolNamespaceState.UNAVAILABLE, detail=detail)
    return _entry(cluster_id, namespace, PoolNamespaceState.AVAILABLE)


def _target_numbers(entries: Iterable[DeploymentPoolNamespace], minimum_total: int) -> list[int]:
    numbers = {entry.number for entry in entries if entry.number}
    highest = max([INITIAL_POOL_SIZE, minimum_total, *numbers])
    return list(range(1, highest + 1))


def known_pool_namespaces(cluster_id: str) -> list[str]:
    """Pool namespace names Lens knows for a cluster without a cluster-wide namespace list.

    The database cache covers namespaces Lens expanded beyond the initial pool;
    the initial ``lens-deploy-01`` .. ``lens-deploy-20`` names are always
    included so a fresh installation is scanned even before the first refresh.
    Cached entries known not to exist or not to be authorized are omitted so a
    pending expansion does not make the whole scan unreadable.
    """
    entries = _dao().list(cluster_id)
    by_namespace = {entry.namespace: entry for entry in entries}
    names = set()
    for number in _target_numbers(entries, INITIAL_POOL_SIZE):
        name = pool_namespace_name(number)
        entry = by_namespace.get(name)
        if entry is not None and (not entry.exists or entry.state == PoolNamespaceState.PENDING_AUTHORIZATION):
            continue
        names.add(name)
    return sorted(names, key=lambda name: (pool_number(name) or 0, name))


async def refresh_pool(cluster_id: str, *, runner: Any = None) -> list[DeploymentPoolNamespace]:
    """Re-read the pool under the cluster lock and self-heal Lens storage leftovers."""
    active = _runner_for(cluster_id, runner)
    async with _cluster_lock(cluster_id):
        return await _refresh_pool_locked(cluster_id, active)


async def _refresh_pool_locked(cluster_id: str, active: Any) -> list[DeploymentPoolNamespace]:
    """Re-read every known pool namespace (at least the initial 20) from the cluster.

    An unavailable namespace that is not held by a live Lease and has no
    deployment/model-service reference is self-healed by deleting only
    Lens-labelled satellite storage leftovers before the live re-observation.
    Foreign (unlabelled) leftovers stay and keep it unavailable.
    """
    entries = _dao().list(cluster_id)
    numbers = _target_numbers(entries, INITIAL_POOL_SIZE)
    namespaces = [pool_namespace_name(number) for number in numbers]
    # Observe first so a namespace cached as available but actually holding a
    # leftover is classified unavailable in this same call.
    await _observe(cluster_id, namespaces, active)
    cleaned: list[str] = []
    for entry in _dao().list(cluster_id):
        if entry.state != PoolNamespaceState.UNAVAILABLE or not entry.exists:
            continue
        try:
            lease = await read_lease(active, entry.namespace)
        except Exception:  # noqa: BLE001 - the observation below reports an unreadable namespace
            logger.debug("Could not read the claim Lease in %s during pool self-heal", entry.namespace, exc_info=True)
            continue
        if lease is not None and (lease.occupied or not lease.expired()):
            continue
        # A deployment may be created before its Lease is visible, and a model
        # service may route here without a Lease: never self-heal those.
        if deployment_reference(cluster_id, entry.namespace) or model_service_reference(cluster_id, entry.namespace):
            continue
        try:
            result = await clean_namespace_resources(active, entry.namespace, lens_only=True)
            if result.get("deleted"):
                cleaned.append(entry.namespace)
        except Exception as error:  # noqa: BLE001 - re-observation below reports the state
            logger.warning("Could not self-heal Lens storage leftovers in %s: %s", entry.namespace, error)
    if cleaned:
        await _observe(cluster_id, cleaned, active)
    return _dao().list(cluster_id)


async def _create_pool_namespace(
    runner: Any, cluster_id: str, namespace: str, *, caps: Mapping[str, bool], delegated: set[str] | None
) -> None:
    """Create and authorize one pool namespace with the kubeconfig's own permissions."""
    from llm_d_lens.deploy.capabilities import (
        BOOTSTRAP_MARKER_NAME,
        _epp_auth_delegator_crb_manifest,
    )

    body = json.dumps(
        {
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {
                "name": namespace,
                "labels": {"app.kubernetes.io/managed-by": "lens", POOL_NAMESPACE_LABEL: "true"},
            },
        }
    )
    result = await _run(runner, ["kubectl", "create", "-f", "-", "-o", "json"], stdin=body)
    if result.returncode != 0 and _reason(result) != "AlreadyExists":
        raise NamespacePoolError(f"Could not create namespace {namespace}: {_redact(result)}")
    epp_applied = delegated is not None and namespace in delegated
    if not epp_applied and caps.get("createClusterRoleBindings"):
        crb = yaml_dumps(_epp_auth_delegator_crb_manifest(namespace, ()), sort_keys=False)
        applied = await _run(runner, ["kubectl", "apply", "-f", "-"], stdin=crb)
        epp_applied = applied.returncode == 0
    marker = json.dumps(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": BOOTSTRAP_MARKER_NAME,
                "namespace": namespace,
                "labels": {"app.kubernetes.io/managed-by": "lens", POOL_NAMESPACE_LABEL: "true"},
            },
            "data": {
                "clusterId": cluster_id,
                "namespace": namespace,
                "eppAuthDelegator": "applied" if epp_applied else "not_applied",
                "eppSubjectScope": "namespace_serviceaccounts" if epp_applied else "none",
                "eppServiceAccounts": "",
                "satelliteStorage": "not_required",
                "preparedRequest": "",
                "pool": "true",
                "status": "completed",
                "completedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        }
    )
    await _run(runner, ["kubectl", "create", "-f", "-", "-o", "json"], stdin=marker)
    # The pool namespace now exists; pre-create the Model Cache satellites for
    # every ready volume so a later deployment never needs an administrator
    # just to bind the claim here. Best-effort: the deploy bootstrap remains.
    from llm_d_lens.storage.service import (  # noqa: PLC0415 - optional module dependency
        invalidate_satellite_readiness_cache,
        model_cache_volumes_for_cluster,
        precreate_satellites,
    )

    invalidate_satellite_readiness_cache(cluster_id)
    for volume in model_cache_volumes_for_cluster(cluster_id):
        try:
            await precreate_satellites(volume, cluster_id=cluster_id, namespaces=[namespace])
        except Exception:  # noqa: BLE001 - pool creation must not fail on satellite pre-creation
            logger.warning(
                "Could not pre-create Model Cache satellites for volume %s in %s",
                volume.id,
                namespace,
                exc_info=True,
            )


async def _ensure_pool_locked(
    cluster_id: str,
    *,
    minimum_total: int = INITIAL_POOL_SIZE,
    active: Any,
    include_script: bool = True,
) -> dict[str, Any]:
    entries = _dao().list(cluster_id)
    numbers = _target_numbers(entries, minimum_total)
    namespaces = [pool_namespace_name(number) for number in numbers]
    caps = await _cluster_capabilities(active)
    observed = await _observe(cluster_id, namespaces, active, capabilities=caps)
    missing = [ns for ns, entry in observed.items() if not entry.exists]
    if missing and caps["createNamespaces"]:
        delegated = await epp_delegated_namespaces(active)
        for namespace in missing:
            try:
                await _create_pool_namespace(active, cluster_id, namespace, caps=caps, delegated=delegated)
            except NamespacePoolError as error:
                # One failure leaves that namespace pending for the administrator script; the rest continue.
                logger.warning("Creating pool namespace %s failed: %s", namespace, error)
        await _observe(cluster_id, missing, active, capabilities=caps)
    return await pool_status(cluster_id, runner=active, include_script=include_script)


async def ensure_pool(
    cluster_id: str,
    *,
    minimum_total: int = INITIAL_POOL_SIZE,
    runner: Any = None,
    include_script: bool = True,
) -> dict[str, Any]:
    """Make the pool cover ``minimum_total`` numbers, creating what the kubeconfig may create.

    Namespaces Lens cannot create or authorize are left ``pending_authorization``
    and listed in the returned Orchestration administrator script.
    """
    active = _runner_for(cluster_id, runner)
    async with _cluster_lock(cluster_id):
        return await _ensure_pool_locked(
            cluster_id, minimum_total=minimum_total, active=active, include_script=include_script
        )


def _expansion_total(entries: Sequence[DeploymentPoolNamespace]) -> int:
    highest = max((entry.number for entry in entries), default=0)
    return max(highest, INITIAL_POOL_SIZE) + EXPANSION_BATCH_SIZE


async def _expand_pool_locked(cluster_id: str, *, active: Any, include_script: bool = True) -> dict[str, Any]:
    entries = _dao().list(cluster_id)
    return await _ensure_pool_locked(
        cluster_id, minimum_total=_expansion_total(entries), active=active, include_script=include_script
    )


async def expand_pool(cluster_id: str, *, runner: Any = None, include_script: bool = True) -> dict[str, Any]:
    """Add the next ten pool numbers (skipping existing non-empty namespaces)."""
    active = _runner_for(cluster_id, runner)
    async with _cluster_lock(cluster_id):
        return await _expand_pool_locked(cluster_id, active=active, include_script=include_script)


def _summary(cluster_id: str, entries: Sequence[DeploymentPoolNamespace]) -> dict[str, Any]:
    counts = {state.value: 0 for state in PoolNamespaceState}
    for entry in entries:
        counts[entry.state.value] += 1
    available = counts[PoolNamespaceState.AVAILABLE.value]
    warnings: list[str] = []
    watermark = low_watermark()
    usable_total = len(entries)
    if entries and available < watermark:
        warnings.append(
            f"Only {available} deployment namespace(s) are available (warning threshold {watermark}). "
            f"Consider expanding the pool by {EXPANSION_BATCH_SIZE}."
        )
    if usable_total > TOTAL_WARNING_THRESHOLD:
        warnings.append(
            f"The deployment namespace pool has {usable_total} namespaces, more than {TOTAL_WARNING_THRESHOLD}."
        )
    return {
        "clusterId": cluster_id,
        "prefix": POOL_PREFIX,
        "total": len(entries),
        "counts": counts,
        "available": available,
        "lowWatermark": watermark,
        "leaseDurationSeconds": lease_duration_seconds(),
        "warnings": warnings,
        "namespaces": [
            {
                "namespace": entry.namespace,
                "number": entry.number,
                "state": entry.state.value,
                "exists": entry.exists,
                "detail": entry.detail,
                "heldByThisLens": bool(entry.holder_draft_id),
                "updatedAt": entry.updated_at.isoformat(),
            }
            for entry in entries
        ],
    }


async def pool_status(
    cluster_id: str,
    *,
    runner: Any = None,
    include_script: bool = False,
    subject_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    entries = _dao().list(cluster_id)
    payload = _summary(cluster_id, entries)
    pending = [entry for entry in entries if entry.state == PoolNamespaceState.PENDING_AUTHORIZATION]
    payload["adminRequired"] = bool(pending)
    if include_script and pending:
        payload["adminScript"] = await render_pool_admin_script(
            cluster_id, pending, runner=_runner_for(cluster_id, runner), subject_override=subject_override
        )
    return payload


# ---------------------------------------------------------------------------
# Orchestration administrator script (create + grant / grant only)
# ---------------------------------------------------------------------------


def _bash_alternation(names: Iterable[str]) -> str:
    # Hyphens are literal outside a character class; keeping them readable also
    # matters because the generated script is inspected by operators/tests.
    return "|".join(re.escape(name).replace("\\-", "-") for name in sorted(names))


def _live_satellite_pvc_refs() -> list[str]:
    """Satellite PVC names of existing ready Lens volumes, for the bash baseline."""
    try:
        from llm_d_lens.storage.contracts import StorageVolumeKind, StorageVolumeStatus
        from llm_d_lens.storage.service import _pvc_name
        from llm_d_lens.storage.store import default_store

        volumes = default_store().list()
    except Exception:  # noqa: BLE001 - a DB-less unit test or startup failure has no baseline storage
        return []
    return [
        f"persistentvolumeclaim/{_pvc_name(volume)}"
        for volume in volumes
        if volume.status == StorageVolumeStatus.READY
        and volume.kind in {StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS}
    ]


def _bash_baseline_objects_pattern(extra_entries: Iterable[str] = ()) -> str:
    from llm_d_lens.deploy.capabilities import (  # noqa: PLC0415
        BASELINE_CONFIGMAP_NAMES,
        BASELINE_SERVICE_ACCOUNT_NAMES,
        baseline_object_entries,
    )

    entries = [
        *(f"serviceaccount/{name}" for name in BASELINE_SERVICE_ACCOUNT_NAMES),
        *(f"configmap/{name}" for name in BASELINE_CONFIGMAP_NAMES),
        *(f"{kind}/{name}" for kind, name in baseline_object_entries()),
        f"lease.coordination.k8s.io/{LEASE_NAME}",
        *extra_entries,
    ]
    return "^(" + _bash_alternation(entries) + "|secret/(default|builder|deployer)-(token|dockercfg)-.*)$"


#: Types an administrator script ignores when deciding whether a namespace is in use (RBAC is the grant itself).
_BASH_SKIPPED_TYPES = (
    "^("
    + _bash_alternation([*_IGNORED_TYPES, "roles.rbac.authorization.k8s.io", "rolebindings.rbac.authorization.k8s.io"])
    + "|.*\\.metrics\\.k8s\\.io)$"
)
_BASH_TYPES = (
    'discovered="$(kubectl api-resources --namespaced=true --verbs=list -o name)" || exit 1\n'
    f'types="$(printf \'%s\\n\' "$discovered" | grep -Ev {shlex.quote(_BASH_SKIPPED_TYPES)}'
    ' | paste -sd, -)" || exit 1\n'
    '[ -n "$types" ] || exit 1'
)


_BASH_SATELLITE_PVC_HELPER = (
    "# Satellite PVCs are baseline storage of a storage volume whether or not its\n"
    "# record is registered yet; only storage-volume deletion removes them.\n"
    "lens_satellite_pvc_refs() {\n"
    '  kubectl get persistentvolumeclaim --namespace "$1" \\\n'
    "    -l 'prism.ai/storage-volume-id,prism.ai/storage-mount-namespace' \\\n"
    '    -o jsonpath=\'{range .items[*]}{.metadata.labels.prism\\.ai/storage-mount-namespace}{"|"}'
    '{.metadata.name}{"\\n"}{end}\' \\\n'
    "    2>/dev/null | awk -F'|' -v ns=\"$1\" '$1 == ns { print \"persistentvolumeclaim/\" $2 }' || true\n"
    "}"
)


def _bash_helpers(extra_baseline: Iterable[str] = ()) -> str:
    pattern = shlex.quote(_bash_baseline_objects_pattern(extra_baseline))
    return "\n".join(
        [
            f"BASELINE_OBJECTS_RE={pattern}",
            _BASH_SATELLITE_PVC_HELPER,
            "lens_namespace_exists() {",
            '  kubectl get namespace "$1" >/dev/null 2>&1',
            "}",
            "",
            "# A pool namespace is in use when it holds anything beyond Kubernetes defaults and Lens authorization.",
            "lens_namespace_in_use() {",
            "  local types objects satellites",
            f"  {_BASH_TYPES}",
            '  [ -n "$types" ] || return 1',
            '  objects="$(kubectl get "$types" --namespace "$1" -o name)" || exit 1',
            '  objects="$(printf \'%s\\n\' "$objects" | grep -Ev "$BASELINE_OBJECTS_RE" || true)"',
            '  satellites="$(lens_satellite_pvc_refs "$1")"',
            '  if [ -n "$satellites" ]; then',
            '    objects="$(printf \'%s\\n\' "$objects" | grep -Fvx -f <(printf \'%s\\n\' "$satellites") || true)"',
            "  fi",
            '  [ -n "$objects" ]',
            "}",
            "",
        ]
    )


async def render_pool_admin_script(
    cluster_id: str,
    entries: Sequence[DeploymentPoolNamespace],
    *,
    runner: Any,
    subject_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render one idempotent script that creates (if absent) and authorizes pending pool namespaces."""
    from llm_d_lens.deploy.capabilities import (
        BOOTSTRAP_MARKER_NAME,
        _assert_no_secret_leak,
        _build_target_bootstrap_spec,
        _sanitize_cluster_label,
        _single_line_text,
        _unique_heredoc_delimiter,
        _validate_bootstrap_identity,
        detect_kubeconfig_identity,
    )

    cluster_id = _single_line_text(cluster_id, "cluster_id")
    identity = await detect_kubeconfig_identity(cluster_id, subject_override=subject_override, runner=runner)
    if identity.get("overrideRequired") or identity.get("kind") not in {"ServiceAccount", "User", "Group"}:
        return {
            "script": "",
            "identity": identity,
            "subjectRequired": True,
            "namespaces": [entry.namespace for entry in entries],
            "instructions": "Specify the Kubernetes subject Lens uses before generating the administrator script.",
        }
    validated = _validate_bootstrap_identity(identity)
    access = await _namespace_access(runner, [entry.namespace for entry in entries if entry.exists])
    lines = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator script for the deployment namespace pool.",
        f"# cluster: {cluster_id}",
        "#",
        "# Creates each listed namespace when absent and grants the Lens identity deployment access.",
        "# Existing non-empty namespaces are skipped. Every target is attempted; failures are reported",
        "# together and the script exits non-zero at the end. Idempotent and secret-free.",
        "",
        "set -uo pipefail",
        "set -f",
        "umask 077",
        "",
        "FAILED_TARGETS=()",
        "",
        f"CLUSTER_ID={shlex.quote(cluster_id)}",
        f"CLUSTER_LABEL={shlex.quote(_sanitize_cluster_label(cluster_id))}",
        f"MARKER_NAME={shlex.quote(BOOTSTRAP_MARKER_NAME)}",
        f"SUBJECT_KIND={shlex.quote(validated['kind'])}",
        f"SUBJECT_NAME={shlex.quote(validated['subject'])}",
        "",
        _bash_helpers(_live_satellite_pvc_refs()),
    ]
    from llm_d_lens.deploy.capabilities import _satellite_storage_bash  # noqa: PLC0415
    from llm_d_lens.storage.service import (  # noqa: PLC0415 - optional module dependency
        _accepted_satellite_owner_ids,
        _pvc_name,
        model_cache_volumes_for_cluster,
        pvc_namespace,
        satellite_manifests_for_namespaces,
    )

    satellite_volumes = [
        (volume, sorted(_accepted_satellite_owner_ids(volume)))
        for volume in model_cache_volumes_for_cluster(cluster_id)
    ]
    digests: dict[str, str] = {}
    for entry in entries:
        entry_satellites = [
            (volume, accepted, manifests)
            for volume, accepted in satellite_volumes
            if (manifests := satellite_manifests_for_namespaces(volume, [entry.namespace], cluster_id=cluster_id))
        ]
        spec = _build_target_bootstrap_spec(
            clean_cluster_id=cluster_id,
            validated_identity=validated,
            namespace=entry.namespace,
            namespace_labels={POOL_NAMESPACE_LABEL: "true"},
            uses_router=True,
            uses_lws=True,
            uses_storage=True,
        )
        digests[entry.namespace] = spec["bootstrapDigest"]
        mode = "grant only" if entry.exists else "create if absent + grant"
        target_lines = [
            f"# {entry.namespace} ({mode})",
            f"TARGET_NAMESPACE={shlex.quote(entry.namespace)}",
            f"BOOTSTRAP_DIGEST={shlex.quote(spec['bootstrapDigest'])}",
            f"BOOTSTRAP_DIGEST16={shlex.quote(spec['bootstrapDigest'][:16])}",
            'if lens_namespace_exists "$TARGET_NAMESPACE" && lens_namespace_in_use "$TARGET_NAMESPACE"; then',
            "printf 'Skipping %s: namespace exists and is not empty\\n' \"$TARGET_NAMESPACE\"",
            "exit 0",
            "else",
            'if ! lens_namespace_exists "$TARGET_NAMESPACE"; then',
        ]
        ns_delim = _unique_heredoc_delimiter("LENS_NS_EOF", spec["nsYaml"])
        target_lines.extend([f"kubectl apply -f - <<'{ns_delim}'", spec["nsYaml"].rstrip("\n"), ns_delim, "fi"])
        if not access.get(entry.namespace) or (entry.detail or "").startswith("Namespace inventory failed:"):
            rbac_delim = _unique_heredoc_delimiter("LENS_RBAC_EOF", spec["rbacYaml"])
            target_lines.extend([f"kubectl apply -f - <<'{rbac_delim}'", spec["rbacYaml"].rstrip("\n"), rbac_delim])
        # Always re-apply the namespace Group EPP binding: the marker below records
        # eppAuthDelegator=applied, so it must be true for every script run even when
        # a previous bootstrap already granted it.
        if spec["eppYaml"]:
            epp_delim = _unique_heredoc_delimiter("LENS_EPP_EOF", spec["eppYaml"])
            target_lines.extend([f"kubectl apply -f - <<'{epp_delim}'", spec["eppYaml"].rstrip("\n"), epp_delim])
        for volume, accepted_owner_ids, manifests in entry_satellites:
            pv_manifest = next((item for item in manifests if item.get("kind") == "PersistentVolume"), None)
            pvc_manifest = next((item for item in manifests if item.get("kind") == "PersistentVolumeClaim"), None)
            if pv_manifest is None or pvc_manifest is None:
                continue
            recovery = _satellite_storage_bash(
                {
                    "volumeId": volume.id,
                    "acceptedOwnerIds": accepted_owner_ids,
                    "pvManifest": pv_manifest,
                    "pvcManifest": pvc_manifest,
                    "homePvcName": volume.pvc_name or _pvc_name(volume),
                    "homePvcNamespace": pvc_namespace(volume),
                }
            )
            satellite_json = json.dumps(
                {"apiVersion": "v1", "kind": "List", "items": manifests},
                indent=2,
            )
            satellite_delim = _unique_heredoc_delimiter("LENS_POOL_SATELLITES_EOF", satellite_json)
            target_lines.extend(
                [
                    f"# Pre-create the Model Cache satellite PV/PVC for {volume.id} in {entry.namespace}",
                    'if kubectl get namespace "$TARGET_NAMESPACE" >/dev/null 2>&1; then',
                    '  TARGET_PHASE="$(kubectl get namespace "$TARGET_NAMESPACE" '
                    "-o jsonpath='{.status.phase}' 2>/dev/null || true)\"",
                    '  if [ "$TARGET_PHASE" != "Terminating" ]; then',
                    "    (",
                    *recovery,
                    f"      kubectl apply -f - <<'{satellite_delim}'",
                    satellite_json.rstrip("\n"),
                    satellite_delim,
                    "    )",
                    "  fi",
                    "fi",
                ]
            )
        target_lines.extend(
            [
                'kubectl create configmap "$MARKER_NAME" \\',
                '  --namespace "$TARGET_NAMESPACE" \\',
                '  --from-literal="clusterId=$CLUSTER_ID" \\',
                '  --from-literal="namespace=$TARGET_NAMESPACE" \\',
                '  --from-literal="bootstrapDigest=$BOOTSTRAP_DIGEST" \\',
                '  --from-literal="subjectKind=$SUBJECT_KIND" \\',
                '  --from-literal="subjectName=$SUBJECT_NAME" \\',
                '  --from-literal="eppAuthDelegator=applied" \\',
                '  --from-literal="eppSubjectScope=namespace_serviceaccounts" \\',
                '  --from-literal="eppServiceAccounts=" \\',
                '  --from-literal="satelliteStorage=not_required" \\',
                '  --from-literal="preparedRequest=" \\',
                '  --from-literal="pool=true" \\',
                '  --from-literal="status=completed" \\',
                '  --from-literal="completedAt=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \\',
                "  --dry-run=client -o yaml | \\",
                "kubectl label --local -f - \\",
                '  "app.kubernetes.io/managed-by=lens" \\',
                '  "lens.llm-d.ai/cluster=$CLUSTER_LABEL" \\',
                '  "lens.llm-d.ai/bootstrap-digest=$BOOTSTRAP_DIGEST16" \\',
                "  --overwrite -o yaml | \\",
                'kubectl apply --namespace "$TARGET_NAMESPACE" -f - >/dev/null',
                "fi",
                "",
            ]
        )
        lines.extend(
            [
                "(",
                "set -e",
                *target_lines,
                ")",
                "if [ $? -ne 0 ]; then",
                f'  printf "Lens deployment pool namespace %s failed\\n" {shlex.quote(entry.namespace)} >&2',
                f"  FAILED_TARGETS+=({shlex.quote(entry.namespace)})",
                "else",
                f'  printf "Lens deployment pool namespace %s processed\\n" {shlex.quote(entry.namespace)}',
                "fi",
                "",
            ]
        )
    lines.extend(
        [
            'if [ "${#FAILED_TARGETS[@]}" -ne 0 ]; then',
            '  printf "Lens deployment pool bootstrap failed for: %s\\n" "${FAILED_TARGETS[*]}" >&2',
            "  exit 1",
            "fi",
            f"printf 'Lens deployment pool bootstrap completed for {len(entries)} namespace(s)\\n'",
            "",
        ]
    )
    script = "\n".join(lines)
    _assert_no_secret_leak(script)
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()
    filename = f"lens-deploy-pool-{_sanitize_cluster_label(cluster_id)}.sh"
    return {
        "script": script,
        "filename": filename,
        "scriptFilename": filename,
        "digest": digest,
        "identity": identity,
        "subjectRequired": False,
        "namespaces": [entry.namespace for entry in entries],
        "operations": [
            {"namespace": entry.namespace, "mode": "grant" if entry.exists else "create_and_grant"} for entry in entries
        ],
        "instructions": (
            "Ask an Orchestration administrator to run this idempotent script once, then verify the pool in Lens."
        ),
    }


# ---------------------------------------------------------------------------
# Claims: acquire, renew, occupy, release
# ---------------------------------------------------------------------------


async def _try_lock(runner: Any, cluster_id: str, namespace: str, holder: str, state: str) -> LeaseView | None | bool:
    """Lock ``namespace`` following the Lease protocol; True when this holder now owns it."""
    lease = await read_lease(runner, namespace)
    if lease is None:
        return await _create_lease(runner, namespace, holder, state)
    if lease.holder == holder:
        if lease.occupied:
            return lease
        return await _update_lease(runner, namespace, lease, state=state)
    if lease.occupied or not lease.expired():
        return False
    return await _update_lease(runner, namespace, lease, holder=holder, state=state, acquire=True)


async def _release_if_held(
    runner: Any, cluster_id: str, namespace: str, *, draft_id: str | None, locked_only: bool = False
) -> bool:
    """Delete the Lease when it belongs to this Lens instance and cluster (and draft, when known)."""
    try:
        lease = await read_lease(runner, namespace)
    except _ForbiddenError:
        return False
    if lease is None:
        return True
    owned = (
        lease.holder == holder_identity(cluster_id, draft_id)
        if draft_id
        else lease.holder.startswith(_holder_prefix(cluster_id))
    )
    if not owned or (locked_only and lease.occupied):
        return False
    return await _delete_lease(runner, namespace, lease)


def _lease_owned_by(lease: LeaseView | None, cluster_id: str, draft_id: str | None) -> bool:
    if lease is None:
        return False
    if draft_id:
        return lease.holder == holder_identity(cluster_id, draft_id)
    return lease.holder.startswith(_holder_prefix(cluster_id))


async def _create_or_hold_guard_lease(runner: Any, namespace: str, holder: str) -> tuple[LeaseView | None, str | None]:
    """Create the claim Lease for cleanup; ``None`` plus a reason when another holder won."""
    if not await _create_lease(runner, namespace, holder, CLAIM_LOCKED):
        lease = await read_lease(runner, namespace)
        if lease is not None and lease.holder == holder:
            return lease, None
        # Never return the winner's LeaseView: callers must fail closed without
        # cleaning or deleting another deployment's Lease.
        return None, NAMESPACE_HELD_BY_OTHER_DETAIL
    lease = await read_lease(runner, namespace)
    if lease is None:
        return None, "Could not hold the claim Lease for cleanup."
    return lease, None


async def _guard_claim_for_cleanup(
    runner: Any, cluster_id: str, namespace: str, draft_id: str | None, *, locked_only: bool = False
) -> tuple[LeaseView | None, bool, str | None]:
    """Hold (or renew) the claim Lease so cleanup cannot race a new acquire.

    A release must not delete another deployment's resources. When the Lease is
    absent the caller still owns the cached claim, so a fresh Lease is created
    for the duration of the cleanup; if another holder won the create race the
    caller must not clean or overwrite the pool state. Cleanup never runs
    without a held Lease: a missing/conflicting Lease fails closed.
    """
    holder = holder_identity(cluster_id, draft_id) if draft_id else None
    try:
        lease = await read_lease(runner, namespace)
    except _ForbiddenError:
        return None, False, "The kubeconfig cannot manage the claim Lease."
    if lease is None:
        if holder is None:
            return None, False, "The claim Lease is missing and the caller has no claim id."
        lease, reason = await _create_or_hold_guard_lease(runner, namespace, holder)
        return lease, lease is not None and reason is None, reason
    if locked_only and lease.occupied:
        return lease, False, "The namespace is occupied by a submitted deployment; delete the deployment instead."
    if not _lease_owned_by(lease, cluster_id, draft_id):
        return lease, False, NAMESPACE_HELD_BY_OTHER_DETAIL
    if not await _update_lease(runner, namespace, lease):
        # A concurrent heartbeat may have renewed it: re-read and only continue
        # when this claim still holds the Lease.
        lease = await read_lease(runner, namespace)
        if lease is None:
            if holder is None:
                return None, False, "The claim Lease disappeared during cleanup; no guard could be re-established."
            lease, reason = await _create_or_hold_guard_lease(runner, namespace, holder)
            return lease, lease is not None and reason is None, reason
        if locked_only and lease.occupied:
            return lease, False, "The namespace is occupied by a submitted deployment; delete the deployment instead."
        if not _lease_owned_by(lease, cluster_id, draft_id):
            return lease, False, NAMESPACE_HELD_BY_OTHER_DETAIL
        return lease, True, None
    lease = await read_lease(runner, namespace)
    if lease is None:
        if holder is None:
            return None, False, "The claim Lease disappeared during cleanup; no guard could be re-established."
        lease, reason = await _create_or_hold_guard_lease(runner, namespace, holder)
        return lease, lease is not None and reason is None, reason
    if locked_only and lease.occupied:
        return lease, False, "The namespace is occupied by a submitted deployment; delete the deployment instead."
    if not _lease_owned_by(lease, cluster_id, draft_id):
        return lease, False, NAMESPACE_HELD_BY_OTHER_DETAIL
    return lease, True, None


async def _release_guard_lease(
    runner: Any, cluster_id: str, namespace: str, draft_id: str | None, lease: LeaseView | None
) -> tuple[bool, bool]:
    """Delete the guard Lease; return ``(released, taken_over)``."""
    if lease is None:
        return True, False
    try:
        if await _delete_lease(runner, namespace, lease):
            return True, False
        latest = await read_lease(runner, namespace)
        if latest is None:
            return True, False
        if not _lease_owned_by(latest, cluster_id, draft_id):
            return False, True
        if await _delete_lease(runner, namespace, latest):
            return True, False
        latest = await read_lease(runner, namespace)
        if latest is None:
            return True, False
        return False, not _lease_owned_by(latest, cluster_id, draft_id)
    except (NamespacePoolError, _ForbiddenError):
        logger.warning("Could not delete the claim Lease in %s after cleanup", namespace, exc_info=True)
        return False, False


async def release_own_claim(cluster_id: str, namespace: str, *, runner: Any = None) -> dict[str, Any]:
    """Delete this Lens installation's claim Lease without touching another holder's.

    Returns ``{"released": bool, "heldByOther": bool, "forbidden": bool}`` so a
    caller can tell "nothing left to do" from "the kubeconfig may not release
    our own Lease". A Lease held by another Lens installation is never deleted.
    """
    active = _runner_for(cluster_id, runner)
    try:
        lease = await read_lease(active, namespace)
    except _ForbiddenError:
        return {"released": False, "heldByOther": False, "forbidden": True}
    except NamespacePoolError as error:
        return {"released": False, "heldByOther": False, "forbidden": False, "error": str(error)}
    if lease is None:
        return {"released": True, "heldByOther": False, "forbidden": False}
    if not lease.holder.startswith(_holder_prefix(cluster_id)):
        return {"released": True, "heldByOther": True, "forbidden": False}
    released = await _delete_lease(active, namespace, lease)
    return {"released": released, "heldByOther": False, "forbidden": not released}


async def _lock_candidate(
    runner: Any,
    cluster_id: str,
    entry: DeploymentPoolNamespace,
    *,
    draft_id: str,
    owner_user_id: str | None,
    state: str,
    types: Sequence[str] | None,
    discovery_error: str | None = None,
) -> DeploymentPoolNamespace | None:
    if types is None and discovery_error is not None:
        # Never lock (or allocate) a namespace whose emptiness cannot be inventoried.
        failure_state = (
            PoolNamespaceState.PENDING_AUTHORIZATION
            if "forbidden" in discovery_error.lower()
            else PoolNamespaceState.UNAVAILABLE
        )
        _dao().save(entry.model_copy(update={"state": failure_state, "detail": discovery_error}))
        return None
    holder = holder_identity(cluster_id, draft_id)
    try:
        locked = await _try_lock(runner, cluster_id, entry.namespace, holder, state)
    except _ForbiddenError:
        _dao().save(
            entry.model_copy(
                update={
                    "state": PoolNamespaceState.PENDING_AUTHORIZATION,
                    "detail": "The kubeconfig cannot manage Leases here",
                }
            )
        )
        return None
    except NamespacePoolError as error:
        missing = isinstance(error, _NamespaceNotFoundError)
        _dao().save(
            entry.model_copy(
                update={
                    "state": PoolNamespaceState.PENDING_AUTHORIZATION if missing else PoolNamespaceState.UNAVAILABLE,
                    "exists": not missing,
                    "detail": str(error),
                }
            )
        )
        return None
    if isinstance(locked, LeaseView):
        return _dao().save(
            entry.model_copy(
                update={
                    "state": PoolNamespaceState.OCCUPIED,
                    "holder_draft_id": draft_id,
                    "owner_user_id": owner_user_id,
                }
            )
        )
    if locked is not True:
        return None
    failure_state = PoolNamespaceState.UNAVAILABLE
    inventory_error = None
    try:
        blockers = await _checked_blockers(runner, entry.namespace, types=types)
    except _InventoryError as error:
        blockers, failure_state, inventory_error = None, error.state, str(error)
    reference = model_service_reference(cluster_id, entry.namespace)
    deployment_ref = deployment_reference(cluster_id, entry.namespace)
    if blockers is None or blockers or reference or deployment_ref:
        await _release_if_held(runner, cluster_id, entry.namespace, draft_id=draft_id)
        detail = (
            inventory_error
            if blockers is None
            else f"Namespace is not empty: {', '.join(blockers[:5])}"
            if blockers
            else f"Still used by {reference}"
            if reference
            else f"Still referenced by {deployment_ref}"
        )
        _dao().save(
            entry.model_copy(
                update={
                    "state": failure_state,
                    "detail": detail,
                    "holder_draft_id": None,
                    "owner_user_id": None,
                }
            )
        )
        return None
    return _dao().save(
        entry.model_copy(
            update={
                "state": PoolNamespaceState.OCCUPIED if state == CLAIM_OCCUPIED else PoolNamespaceState.LOCKED,
                "holder_draft_id": draft_id,
                "owner_user_id": owner_user_id,
                "detail": None,
            }
        )
    )


async def acquire(
    cluster_id: str,
    *,
    draft_id: str | None = None,
    owner_user_id: str | None = None,
    occupied: bool = False,
    runner: Any = None,
    exclude: Iterable[str] = (),
) -> DeploymentPoolNamespace:
    """Lock the first allocatable pool namespace in number order.

    An empty pool is initialized first. When nothing is allocatable the pool
    is re-read, then expanded by Lens itself when SSAR allows it; otherwise
    ``NamespacePoolExhaustedError`` carries the administrator expansion script.
    """
    active = _runner_for(cluster_id, runner)
    draft = draft_id or str(uuid4())
    state = CLAIM_OCCUPIED if occupied else CLAIM_LOCKED
    skipped = set(exclude)
    async with _cluster_lock(cluster_id):
        if not _dao().list(cluster_id):
            await _ensure_pool_locked(cluster_id, active=active, include_script=False)
        types, discovery_error = await discover_namespaced_types(active)
        for attempt in range(3):
            if attempt > 0 and (discovery_error or not types):
                types, discovery_error = await discover_namespaced_types(active)
            candidates = [
                entry
                for entry in _dao().list(cluster_id)
                if entry.namespace not in skipped
                and entry.exists
                and (
                    entry.state in {PoolNamespaceState.AVAILABLE, PoolNamespaceState.LOCKED}
                    or entry.holder_draft_id == draft
                )
            ]
            candidates.sort(key=lambda entry: entry.holder_draft_id != draft)
            for entry in candidates:
                claimed = await _lock_candidate(
                    active,
                    cluster_id,
                    entry,
                    draft_id=draft,
                    owner_user_id=owner_user_id,
                    state=state,
                    types=types,
                    discovery_error=discovery_error,
                )
                if claimed is not None:
                    return claimed
            if attempt == 0:
                await _refresh_pool_locked(cluster_id, active)
            elif attempt == 1:
                caps = await _cluster_capabilities(active)
                if not caps["createNamespaces"]:
                    break
                await _expand_pool_locked(cluster_id, active=active, include_script=False)
        raise await _exhausted_error(cluster_id, active)


async def _exhausted_error(cluster_id: str, runner: Any) -> NamespacePoolExhaustedError:
    """Build the mandatory-expansion error: pending namespaces plus the next ten numbers, as one admin script."""
    entries = _dao().list(cluster_id)
    status = _summary(cluster_id, entries)
    pending = [entry for entry in entries if entry.state == PoolNamespaceState.PENDING_AUTHORIZATION]
    highest = max((entry.number for entry in entries), default=0)
    # Numbers still waiting for a previous expansion script are re-scripted, not extended again.
    waiting = any(not entry.exists for entry in pending)
    new_entries = (
        []
        if waiting
        else [
            _entry(cluster_id, pool_namespace_name(number), PoolNamespaceState.PENDING_AUTHORIZATION, exists=False)
            for number in range(highest + 1, _expansion_total(entries) + 1)
        ]
    )
    script = await render_pool_admin_script(cluster_id, [*pending, *new_entries], runner=runner)
    for item in new_entries:
        _dao().save(item.model_copy(update={"detail": "Waiting for the administrator expansion script"}))
    return NamespacePoolExhaustedError(
        "No deployment namespace is available. An Orchestration administrator must run the pool expansion "
        "script, then verify the pool to continue.",
        payload={"clusterId": cluster_id, "pool": status, "adminScript": script},
    )


def _available_count(cluster_id: str) -> int:
    return sum(1 for entry in _dao().list(cluster_id) if entry.state == PoolNamespaceState.AVAILABLE)


async def ensure_capacity(cluster_id: str, count: int = 1, *, runner: Any = None) -> None:
    """Fail fast before a backend-driven deployment when the pool cannot supply ``count`` namespaces.

    Lens expands the pool itself when SSAR allows creating namespaces; otherwise
    the error carries the administrator expansion script.
    """
    if count < 1:
        return
    active = _runner_for(cluster_id, runner)
    async with _cluster_lock(cluster_id):
        if not _dao().list(cluster_id):
            await _ensure_pool_locked(cluster_id, active=active, include_script=False)
        if _available_count(cluster_id) >= count:
            return
        await _refresh_pool_locked(cluster_id, active)
        if _available_count(cluster_id) >= count:
            return
        caps = await _cluster_capabilities(active)
        for _ in range(max(1, -(-count // EXPANSION_BATCH_SIZE))):
            if not caps["createNamespaces"] or _available_count(cluster_id) >= count:
                break
            await _expand_pool_locked(cluster_id, active=active, include_script=False)
        if _available_count(cluster_id) >= count:
            return
        raise await _exhausted_error(cluster_id, active)


async def verify_pool(cluster_id: str, *, runner: Any = None) -> dict[str, Any]:
    """Re-read the pool after an administrator script ran."""
    active = _runner_for(cluster_id, runner)
    async with _cluster_lock(cluster_id):
        await _refresh_pool_locked(cluster_id, active)
    status = await pool_status(cluster_id, runner=active)
    status["verified"] = status["available"] > 0
    return status


def _claim_entry(cluster_id: str, draft_id: str) -> DeploymentPoolNamespace:
    entry = _dao().find_by_draft(cluster_id, draft_id)
    if entry is None:
        raise NamespaceClaimNotFoundError("The namespace claim was not found; it may have been released.")
    return entry


def _claim_payload(entry: DeploymentPoolNamespace, lease: LeaseView | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "claimId": entry.holder_draft_id,
        "clusterId": entry.cluster_id,
        "namespace": entry.namespace,
        "state": entry.state.value,
        "leaseDurationSeconds": lease_duration_seconds(),
        "expiresAt": lease.expires_at() if lease is not None else None,
        **extra,
    }


async def claim(cluster_id: str, *, owner_user_id: str | None, runner: Any = None) -> dict[str, Any]:
    """Lock a namespace for a deployment that the user started configuring."""
    active = _runner_for(cluster_id, runner)
    entry = await acquire(cluster_id, owner_user_id=owner_user_id, runner=active)
    status = _summary(cluster_id, _dao().list(cluster_id))
    return _claim_payload(
        entry, await read_lease(active, entry.namespace), warnings=status["warnings"], available=status["available"]
    )


async def _sync_renewed_occupied(
    cluster_id: str, entry: DeploymentPoolNamespace, draft_id: str
) -> DeploymentPoolNamespace:
    async with _cluster_lock(cluster_id):
        latest = _dao().get(cluster_id, entry.namespace) or entry
        if latest.holder_draft_id in (None, draft_id):
            return _dao().save(
                latest.model_copy(
                    update={
                        "state": PoolNamespaceState.OCCUPIED,
                        "holder_draft_id": draft_id,
                        "owner_user_id": latest.owner_user_id or entry.owner_user_id,
                    }
                )
            )
        return latest


async def renew(cluster_id: str, draft_id: str, *, owner_user_id: str | None, runner: Any = None) -> dict[str, Any]:
    """Heartbeat: extend the claim, re-lock it, or move it to another namespace when it was lost."""
    active = _runner_for(cluster_id, runner)
    entry = _claim_entry(cluster_id, draft_id)
    _require_owner(entry, owner_user_id)
    holder = holder_identity(cluster_id, draft_id)
    try:
        lease = await read_lease(active, entry.namespace)
        if lease is not None and lease.holder == holder:
            if lease.occupied or await _update_lease(active, entry.namespace, lease):
                if lease.occupied and entry.state != PoolNamespaceState.OCCUPIED:
                    entry = await _sync_renewed_occupied(cluster_id, entry, draft_id)
                return _claim_payload(entry, await read_lease(active, entry.namespace), reallocated=False)
            # Our own occupy or a concurrent renew won the resourceVersion race. As long as the
            # holder is still this draft the claim is ours: extend it or report it, never clear
            # the cache and lock a second namespace.
            lease = await read_lease(active, entry.namespace)
            if lease is not None and lease.holder == holder:
                if lease.occupied and entry.state != PoolNamespaceState.OCCUPIED:
                    entry = await _sync_renewed_occupied(cluster_id, entry, draft_id)
                return _claim_payload(entry, lease, reallocated=False)
        if lease is None or (not lease.occupied and lease.expired()):
            # The Lease disappeared (re-read after a conflict included) or expired: relock this namespace.
            async with _cluster_lock(cluster_id):
                latest = _dao().get(cluster_id, entry.namespace) or entry
                if latest.holder_draft_id not in (None, draft_id):
                    relocked = None
                else:
                    relocked = await _lock_candidate(
                        active,
                        cluster_id,
                        latest,
                        draft_id=draft_id,
                        owner_user_id=owner_user_id,
                        state=CLAIM_LOCKED,
                        types=None,
                    )
            if relocked is not None:
                return _claim_payload(
                    relocked, await read_lease(active, relocked.namespace), reallocated=False, relocked=True
                )
    except _ForbiddenError as error:
        raise NamespacePoolError(f"Could not establish ownership of the claim in {entry.namespace}") from error
    async with _cluster_lock(cluster_id):
        latest = _dao().get(cluster_id, entry.namespace)
        if latest is not None and latest.holder_draft_id == draft_id:
            _dao().save(latest.model_copy(update={"holder_draft_id": None, "owner_user_id": None}))
    moved = await acquire(
        cluster_id, draft_id=draft_id, owner_user_id=owner_user_id, runner=active, exclude=[entry.namespace]
    )
    return _claim_payload(
        moved,
        await read_lease(active, moved.namespace),
        reallocated=True,
        previousNamespace=entry.namespace,
        message=(
            f"The lock on {entry.namespace} was lost; this deployment now uses {moved.namespace}. "
            "Review the plan again before deploying."
        ),
    )


def _require_owner(entry: DeploymentPoolNamespace, owner_user_id: str | None) -> None:
    # Legacy/backend-managed entries may have no recorded owner; the claim id is then the
    # ownership proof (matching validate_claim). An owned entry still requires the same user.
    if entry.owner_user_id is not None and entry.owner_user_id != owner_user_id:
        raise NamespaceClaimNotFoundError("The namespace claim was not found; it may have been released.")


async def release_claim(
    cluster_id: str, draft_id: str, *, owner_user_id: str | None, runner: Any = None
) -> dict[str, Any]:
    """Cancel a configuration: clean while holding the Lease, then delete it."""
    active = _runner_for(cluster_id, runner)
    try:
        entry = _claim_entry(cluster_id, draft_id)
    except NamespaceClaimNotFoundError:
        return {"released": False, "claimId": draft_id}
    _require_owner(entry, owner_user_id)
    if entry.state == PoolNamespaceState.OCCUPIED:
        return {
            "released": False,
            "claimId": draft_id,
            "namespace": entry.namespace,
            "detail": "The namespace is occupied by a submitted deployment; delete the deployment instead.",
        }
    lease, held, reason = await _guard_claim_for_cleanup(
        active, cluster_id, entry.namespace, draft_id, locked_only=True
    )
    if not held:
        return {
            "released": False,
            "claimId": draft_id,
            "namespace": entry.namespace,
            "detail": reason or NAMESPACE_HELD_BY_OTHER_DETAIL,
        }
    released = False
    taken_over = False
    try:
        claimed_at = lease.acquire_time if lease is not None else None
        # A cancelled configuration may still have a satellite PVC/materialized
        # token Secret from an administrator bootstrap that ran before the
        # deployment was submitted. Remove Lens-labelled leftovers and only return
        # the namespace when the live inventory is empty.
        cleanup_error: str | None = None
        try:
            result = await clean_namespace_resources(active, entry.namespace, lens_only=True)
            if not result.get("cleaned_up"):
                cleanup_error = str(result.get("error") or "cleanup failed")[:300]
        except Exception as error:  # noqa: BLE001 - the inventory check below decides availability
            cleanup_error = str(error)[:300]
        try:
            blockers = await _checked_blockers(active, entry.namespace, claimed_at=claimed_at)
        except _InventoryError as error:
            blockers = None
            cleanup_error = str(error)[:300]
        reference = model_service_reference(cluster_id, entry.namespace)
        deployment_ref = deployment_reference(cluster_id, entry.namespace)
        if blockers is None or blockers or reference or deployment_ref:
            detail = (
                cleanup_error
                if blockers is None
                else f"Namespace is not empty after cleanup: {', '.join(blockers[:5])}"
                if blockers
                else f"Still used by {reference}"
                if reference
                else f"Still referenced by {deployment_ref}"
            )
            update = {
                "state": PoolNamespaceState.UNAVAILABLE,
                "detail": detail,
                "holder_draft_id": None,
                "owner_user_id": None,
            }
            payload = {
                "released": True,
                "claimId": draft_id,
                "namespace": entry.namespace,
                "available": False,
                "detail": f"Namespace {entry.namespace} was not returned to the pool: {detail}.",
            }
        else:
            update = {
                "state": PoolNamespaceState.AVAILABLE,
                "holder_draft_id": None,
                "owner_user_id": None,
                "detail": None,
            }
            payload = {"released": True, "claimId": draft_id, "namespace": entry.namespace, "available": True}
    finally:
        released, taken_over = await _release_guard_lease(active, cluster_id, entry.namespace, draft_id, lease)

    def _taken_over_result() -> dict[str, Any]:
        return {
            "released": False,
            "claimId": draft_id,
            "namespace": entry.namespace,
            "detail": (
                "Another deployment acquired the namespace before cleanup finished; its state was left untouched."
            ),
        }

    if taken_over:
        return _taken_over_result()
    if not released:
        return {
            "released": False,
            "claimId": draft_id,
            "namespace": entry.namespace,
            "detail": "The namespace was cleaned but its claim Lease could not be deleted.",
        }
    async with _cluster_lock(cluster_id):
        latest = _dao().get(cluster_id, entry.namespace)
        if latest is not None and latest.holder_draft_id not in (None, draft_id):
            return _taken_over_result()
        _dao().save((latest or entry).model_copy(update=update))
    return payload


def validate_claim(cluster_id: str, namespace: str, *, owner_user_id: str | None, claim_id: str | None = None) -> str:
    """Return ``namespace`` when this claim id proves the caller locked it.

    The claim id is an unguessable value returned only to the claimer, so it is
    the ownership proof. A recorded owner must also match; entries without an
    owner (auth disabled, backend-managed drafts) accept the matching claim id.
    """
    if not is_pool_namespace(namespace):
        raise NamespaceClaimLostError(f"{namespace!r} is not a deployment pool namespace.")
    if not pool_managed(cluster_id):
        return namespace
    entry = _dao().get(cluster_id, namespace)
    if entry is None or not claim_id or entry.holder_draft_id != claim_id or entry.state != PoolNamespaceState.LOCKED:
        raise NamespaceClaimLostError(
            f"Namespace {namespace} is not claimed by this deployment; reopen the deployment to claim one."
        )
    if entry.owner_user_id is not None and entry.owner_user_id != owner_user_id:
        raise NamespaceClaimLostError(f"Namespace {namespace} is claimed by another user.")
    return namespace


def resolve_claim(cluster_id: str, claim_id: str | None, *, owner_user_id: str | None) -> str:
    """Resolve a supplied claim id to its pool namespace.

    The claim id is the ownership proof returned to the claimer, so a request
    that supplies one must use exactly that namespace. A missing, released,
    expired or foreign claim raises a 409 ``NamespaceClaimLostError``; the
    caller must never silently allocate or take over another namespace.
    """
    if not claim_id:
        raise NamespaceClaimLostError("The deployment namespace claim is missing; claim a namespace and retry.")
    if not pool_managed(cluster_id):
        raise NamespaceClaimLostError(
            "A namespace claim id was supplied, but this cluster does not use the deployment namespace pool."
        )
    entry = _dao().find_by_draft(cluster_id, claim_id)
    if entry is None or entry.holder_draft_id != claim_id or not is_pool_namespace(entry.namespace):
        raise NamespaceClaimLostError(
            f"Namespace claim {claim_id} was not found; it may have been released. Claim a namespace and retry."
        )
    if entry.state not in {PoolNamespaceState.LOCKED, PoolNamespaceState.OCCUPIED}:
        raise NamespaceClaimLostError(f"Namespace claim {claim_id} is no longer active; claim a namespace and retry.")
    if entry.owner_user_id is not None and entry.owner_user_id != owner_user_id:
        raise NamespaceClaimLostError(f"Namespace {entry.namespace} is claimed by another user.")
    return entry.namespace


async def occupy(
    cluster_id: str,
    namespace: str,
    *,
    draft_id: str,
    runner: Any = None,
    claimed: bool = False,
) -> None:
    """Turn this Lens's claim on ``namespace`` into ``occupied`` when the deployment is submitted.

    A lost but still free backend-allocated namespace is re-locked while the
    caller's own Lease still matches. When the caller supplied an explicit claim
    (``claimed=True``), a missing or foreign Lease is a hard refusal: never take
    over another holder's Lease as a side effect of a claimed deployment.
    """
    if runner is None and not pool_managed(cluster_id):
        return
    active = _runner_for(cluster_id, runner)
    draft = draft_id
    async with _cluster_lock(cluster_id):
        entry = _dao().get(cluster_id, namespace)
        try:
            lease = await read_lease(active, namespace)
            holder = holder_identity(cluster_id, draft)
            if lease is not None and lease.holder == holder:
                if lease.occupied or await _update_lease(active, namespace, lease, state=CLAIM_OCCUPIED):
                    _save_occupied(cluster_id, namespace, draft, entry)
                    return
            elif lease is None or (not lease.occupied and lease.expired()):
                if claimed and (lease is None or lease.holder != holder):
                    raise NamespaceClaimLostError(
                        f"The Lease on namespace {namespace} is missing or held by another deployment; "
                        "claim a namespace again."
                    )
                base = entry or _entry(cluster_id, namespace, PoolNamespaceState.AVAILABLE)
                relocked = await _lock_candidate(
                    active,
                    cluster_id,
                    base,
                    draft_id=draft,
                    owner_user_id=base.owner_user_id,
                    state=CLAIM_OCCUPIED,
                    types=None,
                )
                if relocked is not None:
                    return
        except _ForbiddenError as error:
            raise NamespaceClaimLostError(f"The kubeconfig cannot manage the claim Lease in {namespace}.") from error
    raise NamespaceClaimLostError(
        f"The lock on namespace {namespace} expired and was taken by another deployment. "
        "Prepare the deployment again to allocate another namespace."
    )


def _save_occupied(cluster_id: str, namespace: str, draft: str, entry: DeploymentPoolNamespace | None) -> None:
    base = entry or _entry(cluster_id, namespace, PoolNamespaceState.OCCUPIED)
    _dao().save(
        base.model_copy(update={"state": PoolNamespaceState.OCCUPIED, "holder_draft_id": draft, "detail": None})
    )


async def allocate_for_request(request: Any) -> str:
    """Namespace for a deployment request: its claimed pool namespace, or a newly locked one.

    Backend-driven callers (evaluation, benchmark trials, MCP, batch deployments)
    have no browser heartbeat; their namespace is locked here and turned
    ``occupied`` as soon as the execution is created.
    """
    from llm_d_lens.deploy.capabilities import validate_deployment_namespace

    provenance = request.provenance if isinstance(getattr(request, "provenance", None), Mapping) else {}
    cluster_id = str(provenance.get("cluster_server_id") or "").strip()
    owner_user_id = provenance.get("_owner_user_id")
    policy = (request.deployment_policy.value or {}).get("namespace_policy") or {}
    exact = policy.get("exact") if isinstance(policy, Mapping) else None
    if exact is not None and not isinstance(exact, str):
        raise NamespacePoolError("deployment namespace policy exact value is invalid")
    claim_id = provenance.get("namespace_claim_id")
    if claim_id:
        # An explicit claim pins the namespace; never fall back to a fresh
        # acquire (which could take over a different, expired Lease). The lock
        # keeps the active-execution check atomic with the claim state read.
        async with _cluster_lock(cluster_id):
            resolved = resolve_claim(
                cluster_id, str(claim_id), owner_user_id=str(owner_user_id) if owner_user_id else None
            )
            entry = _dao().find_by_draft(cluster_id, str(claim_id))
            if entry is not None and entry.state == PoolNamespaceState.OCCUPIED:
                in_use = deployment_reference(cluster_id, resolved)
                if in_use is not None:
                    raise NamespaceClaimLostError(
                        f"Namespace {resolved} is already used by an active deployment ({in_use})."
                    )
            if exact is not None and exact != resolved:
                raise NamespaceClaimLostError(
                    f"Namespace claim {claim_id} belongs to {resolved}, not the requested namespace {exact}."
                )
        return resolved
    if exact is not None:
        return validate_deployment_namespace(exact, cluster_id=cluster_id or None)
    if not pool_managed(cluster_id):
        raise NamespacePoolError("A deployment namespace can only be allocated for a registered cluster")
    entry = await acquire(
        cluster_id,
        draft_id=request.request_id,
        owner_user_id=str(owner_user_id) if owner_user_id else None,
    )
    return entry.namespace


async def release_after_cleanup(
    cluster_id: str,
    namespace: str,
    *,
    cleaned_up: bool,
    draft_id: str | None = None,
    exclude_execution_id: str | None = None,
    runner: Any = None,
    manifest: str | None = None,
    helm_releases: Sequence[str] = (),
    cleanup_diagnostics: dict[str, Any] | None = None,
    skip_cluster_rbac: bool = False,
) -> str | None:
    """Clean while holding this Lens's Lease, then delete it and re-check the namespace.

    Runs even when resource cleanup failed so no lock is left behind; a
    namespace that is not empty afterwards is marked unavailable and a warning
    is returned. The Lease is renewed before cleanup so a concurrent acquire
    cannot start new resources that this cleanup would delete.
    """
    if not is_pool_namespace(namespace) or not pool_managed(cluster_id):
        return None
    active = _runner_for(cluster_id, runner)
    entry = _dao().get(cluster_id, namespace)
    guard_draft = draft_id or (entry.holder_draft_id if entry is not None else None)
    lease, held, reason = await _guard_claim_for_cleanup(active, cluster_id, namespace, guard_draft)
    if not held:
        # Someone else holds the namespace now (or the Lease could not be held): cache what the cluster says.
        logger.warning("The claim Lease in %s is held by another holder or could not be held: %s", namespace, reason)
        async with _cluster_lock(cluster_id):
            latest = _dao().get(cluster_id, namespace)
            if latest is not None and latest.holder_draft_id not in (None, guard_draft):
                return (
                    f"Namespace {namespace} was acquired by another deployment before cleanup finished; "
                    "its state was left untouched."
                )
            observed_entry = await _observe_accessible(cluster_id, namespace, active, types=None, old=latest or entry)
            latest_after = _dao().get(cluster_id, namespace)
            if latest_after is not None and latest_after.holder_draft_id not in (None, guard_draft):
                return (
                    f"Namespace {namespace} was acquired by another deployment before cleanup finished; "
                    "its state was left untouched."
                )
            observed = _dao().save(observed_entry)
        if observed.state == PoolNamespaceState.AVAILABLE:
            return None
        return f"Namespace {namespace} was not returned to the pool: {observed.detail or observed.state.value}."
    claimed_at = lease.acquire_time if lease is not None else None
    lease_draft = _draft_from_holder(cluster_id, lease.holder) if lease is not None else None
    active_draft = guard_draft or lease_draft or None
    # Release means the namespace is no longer owned by a deployment. Remove
    # Lens-labelled storage leftovers first (safe even after a partial cleanup),
    # then run the full non-baseline cleanup when the caller could not.
    released = False
    taken_over = False
    try:
        cleanup_error: str | None = None
        try:
            await clean_namespace_resources(active, namespace, lens_only=True)
        except Exception as error:  # noqa: BLE001 - re-check below reports the blockers
            logger.warning("Could not clean Lens storage leftovers in %s: %s", namespace, error)
            cleanup_error = str(error)
        if not cleaned_up:
            try:
                result = await clean_namespace_resources(active, namespace)
                cleaned_up = bool(result.get("cleaned_up"))
                if not cleaned_up:
                    cleanup_error = str(result.get("error") or "cleanup failed")[:300]
            except Exception as error:  # noqa: BLE001 - re-check below reports the blockers
                logger.warning("Could not clean deployment leftovers in %s: %s", namespace, error)
                cleanup_error = str(error)
        if cleanup_diagnostics is not None:
            cleanup_diagnostics["cleaned_up"] = cleaned_up
            if cleanup_error is not None:
                cleanup_diagnostics["cleanup_error"] = cleanup_error
        if cleaned_up and not skip_cluster_rbac:
            # Deleting namespace contents and releasing the Lease does not remove
            # cluster-scoped Router/EPP RBAC. Delete only bindings whose subjects
            # live in this namespace; the pool's EPP auth-delegator is kept for
            # reuse. An edit identity cannot delete cluster-scoped objects; that
            # is expected and the administrator bootstrap path owns it, so it
            # must not block returning the namespace to the pool.
            try:
                from llm_d_lens.deploy.orphans import cleanup_namespace_cluster_rbac  # noqa: PLC0415

                cluster_rbac = await cleanup_namespace_cluster_rbac(
                    active,
                    namespace,
                    manifest=manifest,
                    helm_releases=helm_releases,
                )
                if cleanup_diagnostics is not None:
                    cleanup_diagnostics["cluster_rbac"] = cluster_rbac
                if cluster_rbac.get("errors"):
                    logger.warning(
                        "Could not clean cluster-scoped RBAC for %s: %s",
                        namespace,
                        "; ".join(cluster_rbac.get("errors") or ()),
                    )
            except Exception as error:  # noqa: BLE001 - the re-check below reports blockers
                logger.warning("Could not clean cluster-scoped RBAC for %s: %s", namespace, error)
                if cleanup_diagnostics is not None:
                    cleanup_diagnostics["cluster_rbac"] = {"deleted": [], "reason": str(error)}
        failure_state = PoolNamespaceState.UNAVAILABLE
        inventory_error = None
        try:
            blockers = await _checked_blockers(active, namespace, claimed_at=claimed_at)
        except _InventoryError as error:
            blockers, failure_state, inventory_error = None, error.state, str(error)
        reference = model_service_reference(cluster_id, namespace)
        deployment_ref = deployment_reference(
            cluster_id,
            namespace,
            exclude_execution_id=exclude_execution_id,
        )
        base = entry or _entry(cluster_id, namespace, PoolNamespaceState.AVAILABLE)
        # Reuse needs both a successful cleanup and an empty inventory: cluster-scoped leftovers (Router
        # RBAC) are not visible in the namespace listing but still belong to this deployment.
        if blockers is None or blockers or reference or deployment_ref or not cleaned_up:
            detail = (
                inventory_error
                if blockers is None
                else f"Namespace is not empty after cleanup: {', '.join(blockers[:5])}"
                if blockers
                else f"Still used by {reference}"
                if reference
                else f"Still referenced by {deployment_ref}"
                if deployment_ref
                else f"Deployment resource cleanup failed: {cleanup_error}"
                if cleanup_error
                else "Deployment resource cleanup failed"
            )
            update = {
                "state": failure_state,
                "detail": detail,
                "holder_draft_id": None,
                "owner_user_id": None,
            }
            warning: str | None = f"Namespace {namespace} was not returned to the pool: {detail}."
        else:
            update = {
                "state": PoolNamespaceState.AVAILABLE,
                "detail": None,
                "holder_draft_id": None,
                "owner_user_id": None,
            }
            warning = None
    finally:
        released, taken_over = await _release_guard_lease(active, cluster_id, namespace, guard_draft, lease)
    if taken_over:
        return (
            f"Namespace {namespace} was acquired by another deployment before cleanup finished; "
            "its state was left untouched."
        )
    if not released:
        return f"Namespace {namespace} was cleaned but its claim Lease could not be deleted."
    async with _cluster_lock(cluster_id):
        latest = _dao().get(cluster_id, namespace)
        foreign_takeover = (
            latest is not None
            and latest.holder_draft_id is None
            and latest.state in {PoolNamespaceState.LOCKED, PoolNamespaceState.OCCUPIED}
            and (
                active_draft is not None
                or entry is None
                or entry.holder_draft_id is not None
                or entry.state not in {PoolNamespaceState.LOCKED, PoolNamespaceState.OCCUPIED}
            )
        )
        if latest is not None and (latest.holder_draft_id not in (None, active_draft) or foreign_takeover):
            return (
                f"Namespace {namespace} was acquired by another deployment before cleanup finished; "
                "its state was left untouched."
            )
        _dao().save((latest or base).model_copy(update=update))
    return warning


def bash_namespace_cleanup_lines(namespace: str) -> list[str]:
    """Shell lines an administrator runs to delete one deployment's resources but keep the namespace.

    Roles and RoleBindings are kept: they are the namespace's authorization.
    """
    if not is_pool_namespace(namespace):
        raise NamespacePoolError(f"{namespace!r} is not a deployment pool namespace")
    baseline_re = shlex.quote(_bash_baseline_objects_pattern(_live_satellite_pvc_refs()))
    return [
        f"POOL_NAMESPACE={shlex.quote(namespace)}",
        f"BASELINE_OBJECTS_RE={baseline_re}",
        _BASH_SATELLITE_PVC_HELPER,
        _BASH_TYPES,
        'if [ -n "$types" ]; then',
        '  objects="$(kubectl get "$types" --namespace "$POOL_NAMESPACE" -o name)"',
        '  satellites="$(lens_satellite_pvc_refs "$POOL_NAMESPACE")"',
        "  while IFS= read -r object; do",
        '    [ -n "$object" ] || continue',
        '    [[ "$object" =~ $BASELINE_OBJECTS_RE ]] && continue',
        '    if [ -n "$satellites" ] && printf \'%s\\n\' "$satellites" | grep -Fxq "$object"; then continue; fi',
        '    kubectl delete "$object" --namespace "$POOL_NAMESPACE" --ignore-not-found=true',
        '  done <<< "$objects"',
        "fi",
    ]
