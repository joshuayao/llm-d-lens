"""Detect and clean deployment pool namespaces whose resources Lens no longer tracks.

A deployment's namespace is the only handle Lens keeps on its cluster
resources. When the Lens record is removed without cleanup (or the database is
rebuilt), the InferencePool/EPP/model server are left behind in their
``lens-deploy-NN`` pool namespace with nothing pointing at them. This module
finds pool namespaces that no v1 execution references, that hold resources and
no Lens engine instance, and whose claim Lease is absent or held by this Lens
installation and cluster. Cleaning removes the resources and this Lens's Lease;
pool namespaces themselves are never deleted. Uncheckable namespaces are never
cleaned.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import yaml

from llm_d_lens.infrastructure.kubernetes import scoped_runner
from llm_d_lens.infrastructure.process import CommandResult

if TYPE_CHECKING:
    from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

# Inventory contract: apps/lens/lens/inventory.py and apps/lens/lens/model.py.
ENGINE_INVENTORY_SELECTOR = "lens.llm-d.ai/role=inventory,app.kubernetes.io/managed-by=llm-d-lens"


class OrphanCleanupError(Exception):
    """Orphan namespace scan or cleanup failed."""


class OrphanScanPermissionDeniedError(OrphanCleanupError):
    """Cluster-wide namespace listing was denied (403 Forbidden)."""


@dataclass(frozen=True)
class OrphanNamespace:
    name: str
    created_at: str | None = None
    phase: str | None = None

    def api_payload(self) -> dict:
        return {"name": self.name, "createdAt": self.created_at, "phase": self.phase}


def namespace_prefix() -> str:
    """The deployment namespace pool prefix (``lens-deploy-``)."""
    from llm_d_lens.deploy.namespace_pool import POOL_PREFIX

    return POOL_PREFIX


def known_namespaces(store: JsonDeploymentRunStore | None = None, *, cluster_id: str | None = None) -> set[str]:
    """Namespaces currently referenced by a Lens deployment execution record."""
    if store is None:
        from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

        store = JsonDeploymentRunStore()
    namespaces: set[str] = set()
    for execution in store.list_executions():
        namespace = getattr(execution, "namespace", None)
        if not namespace:
            continue
        if cluster_id:
            provenance = getattr(execution, "provenance", None)
            exec_cluster = (
                str(provenance.get("cluster_server_id") or "").strip() if isinstance(provenance, Mapping) else ""
            )
            if exec_cluster and exec_cluster != cluster_id:
                continue
        namespaces.add(namespace)
    return namespaces


def _redact_error(text: str) -> str:
    from llm_d_lens.deploy.capabilities import redact_kubectl_error

    return redact_kubectl_error(text)


def _single_line_cleanup_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise OrphanCleanupError(f"{field} must be a non-empty string")
    if "\n" in value or "\r" in value or "\x00" in value:
        raise OrphanCleanupError(f"{field} must not contain line breaks or NUL bytes")
    cleaned = value.strip()
    if not cleaned:
        raise OrphanCleanupError(f"{field} must be a non-empty string")
    return cleaned


async def _engine_instance_namespaces(
    cluster_id: str, namespaces: set[str], *, stop_on_failure: bool = False
) -> tuple[set[str], dict[str, str]]:
    """Find engine inventories, falling back to namespace-scoped checks on failure."""
    if not namespaces:
        return set(), {}
    runner = scoped_runner(cluster_id)

    async def query(scope: list[str]) -> list[dict]:
        try:
            result = await runner.run(
                ["kubectl", "get", "configmaps", *scope, "-l", ENGINE_INVENTORY_SELECTOR, "-o", "json"], timeout=30
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            raise OrphanCleanupError(f"kubectl unavailable: {_redact_error(str(error))}") from error
        if result.returncode != 0:
            raise OrphanCleanupError(_redact_error((result.stderr or result.stdout or "kubectl failed").strip()))
        try:
            payload = json.loads(result.stdout or "")
            if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
                raise ValueError("expected a ConfigMap list")
            items = payload["items"]
            if any(not isinstance(item, dict) or not (item.get("metadata") or {}).get("namespace") for item in items):
                raise ValueError("missing ConfigMap namespace")
        except (ValueError, AttributeError) as error:
            raise OrphanCleanupError("invalid configmaps JSON") from error
        return items

    try:
        items = await query(["-A"])
    except OrphanCleanupError:
        pass
    else:
        return {item["metadata"]["namespace"] for item in items} & namespaces, {}

    protected: set[str] = set()
    failed: dict[str, str] = {}
    for name in sorted(namespaces):
        try:
            items = await query(["-n", name])
        except OrphanCleanupError as error:
            failed[name] = str(error)
            if stop_on_failure:
                break
        else:
            if items:
                protected.add(name)
    return protected, failed


def _orphan_lease_refusal(cluster_id: str, lease: Any) -> str | None:
    """Return a refusal reason when ``lease`` protects the namespace from orphan cleanup."""
    from llm_d_lens.deploy import namespace_pool

    if lease is None:
        return None
    if not lease.holder.startswith(namespace_pool._holder_prefix(cluster_id)):
        return "namespace is claimed by another Lens installation"
    if not lease.occupied and not lease.expired():
        return "namespace has an active deployment claim"
    return None


def _orphan_reference_refusal(cluster_id: str, namespace: str) -> str | None:
    """Return a refusal reason when pool DAO state, a model service, or a deployment references ``namespace``."""
    from llm_d_lens.deploy import namespace_pool

    pool_entry = namespace_pool._dao().get(cluster_id, namespace)
    if pool_entry is not None and (
        pool_entry.state in {namespace_pool.PoolNamespaceState.LOCKED, namespace_pool.PoolNamespaceState.OCCUPIED}
        or bool(pool_entry.holder_draft_id)
    ):
        return "namespace has an active deployment claim"
    model_service_ref = namespace_pool.model_service_reference(cluster_id, namespace)
    if model_service_ref:
        return f"namespace is still used by {model_service_ref}"
    deployment_ref = namespace_pool.deployment_reference(cluster_id, namespace)
    if deployment_ref:
        return f"namespace is still referenced by {deployment_ref}"
    return None


async def _foreign_or_empty(cluster_id: str, names: set[str], runner: Any) -> set[str]:
    """Pool namespaces that are not orphans: claimed by another Lens holder, empty, or unreadable."""
    from llm_d_lens.deploy import namespace_pool

    skip: set[str] = set()
    types = await namespace_pool.namespaced_resource_types(runner)
    for name in names:
        if _orphan_reference_refusal(cluster_id, name) is not None:
            skip.add(name)
            continue
        try:
            lease = await namespace_pool.read_lease(runner, name)
        except Exception:
            skip.add(name)
            continue
        if _orphan_lease_refusal(cluster_id, lease) is not None:
            skip.add(name)
            continue
        blockers = await namespace_pool.namespace_blockers(runner, name, types=types)
        if not blockers:
            skip.add(name)
    return skip


async def _scan_pool_namespaces_without_cluster_list(
    cluster_id: str,
    known: set[str],
    runner: Any,
) -> list[OrphanNamespace]:
    """Find orphan pool namespaces using only namespace-scoped reads.

    A non-admin kubeconfig cannot list namespaces cluster-wide, but the pool
    names are known (``lens-deploy-NN`` plus the database cache), so reading
    each namespace's Lease and inventory is enough to detect leftovers.
    """
    from llm_d_lens.deploy import namespace_pool

    types, discovery_error = await namespace_pool.discover_namespaced_types(runner)
    if not types:
        if discovery_error and "forbidden" in discovery_error.lower():
            raise OrphanScanPermissionDeniedError(
                "Namespace-scoped resource discovery is forbidden; orphan namespace scanning requires "
                "permission to list resources inside the deployment pool namespaces."
            )
        raise OrphanCleanupError(
            f"could not discover namespaced resources: {_redact_error(discovery_error or 'no listable types')}"
        )
    orphans: list[OrphanNamespace] = []
    forbidden: list[str] = []
    errors: list[str] = []
    readable = 0
    for name in namespace_pool.known_pool_namespaces(cluster_id):
        if name in known or not is_deletable_deployment_namespace(name, cluster_id=cluster_id):
            continue
        if _orphan_reference_refusal(cluster_id, name) is not None:
            continue
        try:
            lease = await namespace_pool.read_lease(runner, name)
        except namespace_pool._ForbiddenError:
            forbidden.append(name)
            continue
        except namespace_pool.NamespacePoolError as error:
            errors.append(f"{name}: {_redact_error(str(error))}")
            continue
        if _orphan_lease_refusal(cluster_id, lease) is not None:
            continue
        try:
            blockers = await namespace_pool._checked_blockers(runner, name, types=types)
        except namespace_pool._InventoryError as error:
            text = str(error).lower()
            if error.state == namespace_pool.PoolNamespaceState.PENDING_AUTHORIZATION:
                forbidden.append(name)
            elif "not found" in text or "notfound" in text:
                # The pool namespace does not exist in this cluster.
                pass
            else:
                errors.append(f"{name}: {_redact_error(str(error))}")
            continue
        readable += 1
        if blockers:
            orphans.append(OrphanNamespace(name=name))
    if errors:
        raise OrphanCleanupError(f"could not scan deployment pool namespaces: {errors[0]}")
    if forbidden and readable == 0:
        raise OrphanScanPermissionDeniedError(
            "Reading deployment pool namespaces is forbidden (403); orphan namespace scanning requires "
            "namespace-scoped access to the pool namespaces."
        )
    return orphans


async def scan_orphan_namespaces(
    cluster_id: str, *, store: JsonDeploymentRunStore | None = None
) -> list[OrphanNamespace]:
    """List pool namespaces holding untracked resources of this Lens installation; fail if uncheckable."""
    known = known_namespaces(store, cluster_id=cluster_id)
    runner = scoped_runner(cluster_id)
    try:
        result = await runner.run(["kubectl", "get", "namespaces", "-o", "json"], timeout=30)
    except (FileNotFoundError, TimeoutError, OSError) as error:
        raise OrphanCleanupError(f"kubectl unavailable: {_redact_error(str(error))}") from error
    if result.returncode != 0:
        from llm_d_lens.cluster.service import _is_forbidden_output

        _raise_if_unauthorized(result)
        if _is_forbidden_output(result):
            # Pool namespaces are known by name; do not require cluster-wide
            # namespace listing for a non-admin kubeconfig.
            orphans = await _scan_pool_namespaces_without_cluster_list(cluster_id, known, runner)
        else:
            raise OrphanCleanupError(_redact_error((result.stderr or result.stdout or "kubectl failed").strip()))
    else:
        try:
            items = json.loads(result.stdout or "{}").get("items", [])
        except json.JSONDecodeError as error:
            raise OrphanCleanupError("invalid namespaces JSON") from error
        orphans = []
        for item in items:
            metadata = item.get("metadata") or {}
            name = metadata.get("name")
            if not name or name in known or not is_deletable_deployment_namespace(name, cluster_id=cluster_id):
                continue
            orphans.append(
                OrphanNamespace(
                    name=name,
                    created_at=metadata.get("creationTimestamp"),
                    phase=(item.get("status") or {}).get("phase"),
                )
            )
    protected, failed = await _engine_instance_namespaces(
        cluster_id, {orphan.name for orphan in orphans}, stop_on_failure=True
    )
    if failed:
        name, error = next(iter(failed.items()))
        raise OrphanCleanupError(f"could not check for Lens engine instances in namespace {name}: {error}")
    candidates = {orphan.name for orphan in orphans} - protected
    skip = await _foreign_or_empty(cluster_id, candidates, runner) if candidates else set()
    return sorted(
        (orphan for orphan in orphans if orphan.name in candidates and orphan.name not in skip),
        key=lambda orphan: orphan.created_at or "",
    )


async def clean_orphan_namespaces(
    cluster_id: str, namespaces: list[str], *, store: JsonDeploymentRunStore | None = None
) -> tuple[list[str], list[dict]]:
    """Clean the resources of the named orphan pool namespaces, returning (cleaned, failures).

    Names outside the pool, still referenced by a Lens record, holding a Lens
    engine instance or claimed by another Lens holder are refused. Pool
    namespaces are kept; only their resources and this Lens's Lease are removed.
    """
    from llm_d_lens.deploy import namespace_pool

    known = known_namespaces(store, cluster_id=cluster_id)
    runner = scoped_runner(cluster_id)
    cleaned: list[str] = []
    failed: list[dict] = []
    candidates = {
        name
        for name in namespaces
        if name not in known and is_deletable_deployment_namespace(name, cluster_id=cluster_id)
    }
    protected, check_failures = await _engine_instance_namespaces(cluster_id, candidates)
    for name in dict.fromkeys(namespaces):
        if not namespace_pool.is_pool_namespace(name):
            failed.append({"name": name, "error": "namespace is outside the deployment namespace pool"})
            continue
        if not is_deletable_deployment_namespace(name, cluster_id=cluster_id):
            failed.append({"name": name, "error": "namespace is protected"})
            continue
        if name in known:
            failed.append({"name": name, "error": "namespace is still tracked by a Lens deployment"})
            continue
        if name in protected:
            failed.append({"name": name, "error": "namespace holds a Lens engine instance"})
            continue
        if name in check_failures:
            failed.append({"name": name, "error": f"could not check for Lens engine instances: {check_failures[name]}"})
            continue
        try:
            lease = await namespace_pool.read_lease(runner, name)
        except Exception as error:
            failed.append({"name": name, "error": f"could not read the namespace claim: {_redact_error(str(error))}"})
            continue
        lease_refusal = _orphan_lease_refusal(cluster_id, lease)
        if lease_refusal is not None:
            failed.append({"name": name, "error": lease_refusal})
            continue
        ref_refusal = _orphan_reference_refusal(cluster_id, name)
        if ref_refusal is not None:
            failed.append({"name": name, "error": ref_refusal})
            continue
        if namespace_pool.pool_managed(cluster_id):
            prefix = namespace_pool._holder_prefix(cluster_id)
            if lease is not None:
                parsed_draft = lease.holder[len(prefix) :] if lease.holder.startswith(prefix) else ""
                guard_draft: str | None = parsed_draft or None
            else:
                guard_draft = f"orphan-cleanup-{uuid4()}"
            details: dict[str, Any] = {}
            release_sig = inspect.signature(namespace_pool.release_after_cleanup)
            if "cleanup_diagnostics" in release_sig.parameters:
                warning = await namespace_pool.release_after_cleanup(
                    cluster_id,
                    name,
                    cleaned_up=False,
                    draft_id=guard_draft,
                    runner=runner,
                    cleanup_diagnostics=details,
                )
                was_cleaned = bool(details.get("cleaned_up"))
                cleanup_error = details.get("cleanup_error")
            else:
                result = await namespace_pool.clean_namespace_resources(runner, name)
                warning = await namespace_pool.release_after_cleanup(
                    cluster_id,
                    name,
                    cleaned_up=bool(result.get("cleaned_up")),
                    draft_id=guard_draft,
                    runner=runner,
                )
                was_cleaned = bool(result.get("cleaned_up"))
                cleanup_error = result.get("error")
        else:
            result = await namespace_pool.clean_namespace_resources(runner, name)
            warning = None
            was_cleaned = bool(result.get("cleaned_up"))
            cleanup_error = result.get("error")
        if was_cleaned:
            cleaned.append(name)
            if warning:
                failed.append({"name": name, "error": warning})
        else:
            failed.append(
                {"name": name, "error": _redact_error(str(cleanup_error or warning or "cleanup failed"))[:300]}
            )
    return cleaned, failed


# ---------------------------------------------------------------------------
# Two-phase deployment deletion & Orchestration administrator namespace cleanup script handoff
# ---------------------------------------------------------------------------

PROTECTED_DEPLOYMENT_NAMESPACES = frozenset(
    {
        "default",
        "kube-system",
        "kube-public",
        "kube-node-lease",
        "istio-system",
        "envoy-gateway-system",
        "envoy-ai-gateway-system",
        "agentgateway-system",
        "lens-edit",
        "llm-d-monitoring",
        "llm-d-bench-storage",
    }
)

_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_K8S_NAME_RE = re.compile(r"^[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def protected_deployment_namespaces(cluster_id: str | None = None) -> frozenset[str]:
    """Return all namespaces that must never be deleted by deployment cleanup."""
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster.remediation import PROTECTED_NAMESPACES as _CLUSTER_PROTECTED_NAMESPACES

    protected = set(PROTECTED_DEPLOYMENT_NAMESPACES) | set(_CLUSTER_PROTECTED_NAMESPACES)
    if cluster_id:
        cluster = cluster_registry.get_cluster(cluster_id)
        if cluster is not None:
            for attr in ("hf_token_secret_namespace", "gateway_namespace"):
                value = getattr(cluster, attr, None)
                if isinstance(value, str) and value.strip():
                    protected.add(value.strip())
        try:
            kubeconfig_ns = cluster_registry.cluster_kubeconfig_namespace(cluster_id)
        except Exception:
            kubeconfig_ns = None
        if isinstance(kubeconfig_ns, str) and kubeconfig_ns.strip():
            protected.add(kubeconfig_ns.strip())
    return frozenset(protected)


def is_deletable_deployment_namespace(namespace: str | None, *, cluster_id: str | None = None) -> bool:
    """True only for valid DNS-1123 deployment namespaces under the configured prefix."""
    if not isinstance(namespace, str) or not namespace:
        return False
    if not _DNS1123_LABEL_RE.fullmatch(namespace):
        return False
    if namespace in protected_deployment_namespaces(cluster_id):
        return False
    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    return is_pool_namespace(namespace)


def _require_deletable_namespace(namespace: str | None, *, cluster_id: str | None = None) -> str:
    if not is_deletable_deployment_namespace(namespace, cluster_id=cluster_id):
        raise OrphanCleanupError(f"refusing to clean protected or non-prefixed namespace {namespace!r}")
    assert namespace is not None
    return namespace


def deployment_cleanup_marker_name(execution_id: str, namespace: str) -> str:
    """Return the deterministic DNS-1123 ConfigMap name for cleanup verification."""
    digest = hashlib.sha256(f"{execution_id}:{namespace}".encode()).hexdigest()[:16]
    return f"lens-deploy-cleanup-{digest}"


def _sanitize_cluster_label(cluster_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", cluster_id).strip(".-_")[:63].strip(".-_")
    if cleaned and re.fullmatch(r"^[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?$", cleaned):
        return cleaned
    return hashlib.sha256(cluster_id.encode("utf-8")).hexdigest()[:16]


def _raise_if_unauthorized(result: CommandResult) -> None:
    from llm_d_lens.cluster.service import _is_unauthorized_output

    if _is_unauthorized_output(result):
        from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

        raise DeploymentClusterAuthError("Kubernetes cluster rejected kubeconfig credentials (401 Unauthorized).")


async def cleanup_in_namespace_resources(
    cluster_id: str,
    namespace: str,
    *,
    runner: Any = None,
) -> list[str]:
    """Phase 1: delete all permitted in-namespace resources using namespace-scoped RBAC.

    Pool namespaces keep their authorization, marker and claim Lease.
    """
    from llm_d_lens.deploy.namespace_pool import clean_namespace_resources

    target_ns = _require_deletable_namespace(namespace, cluster_id=cluster_id)
    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    result = await clean_namespace_resources(active_runner, target_ns)
    return sorted({ref.split("/", 1)[0] for ref in result.get("deleted") or ()})


async def delete_satellite_pv(
    cluster_id: str,
    namespace: str,
    storage_volume_id: str | None,
    *,
    runner: Any = None,
) -> dict[str, Any]:
    """Best-effort delete of one deployment namespace's Lens-created satellite PV.

    A non-admin kubeconfig gets a permission error; the PV then stays Released
    and the next bootstrap (or ``ensure_mount_in_namespace``) resets it. Only a
    PV carrying the volume's Lens label is ever named here.
    """
    if not storage_volume_id:
        return {"deleted": False, "reason": "no_storage_volume"}
    from llm_d_lens.storage.contracts import StorageVolumeKind
    from llm_d_lens.storage.service import _satellite_pv_name
    from llm_d_lens.storage.store import default_store

    volume = default_store().get(storage_volume_id)
    if volume is None or volume.cluster_id != cluster_id:
        return {"deleted": False, "reason": "storage_volume_not_found"}
    if volume.kind not in {StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS}:
        return {"deleted": False, "reason": "satellite_not_applicable"}
    pv_name = _satellite_pv_name(volume, namespace=namespace)
    active = runner or scoped_runner(cluster_id)
    try:
        result = await active.run(
            ["kubectl", "delete", "pv", pv_name, "--ignore-not-found=true"],
            timeout=30,
        )
    except (FileNotFoundError, TimeoutError, OSError) as error:
        return {"deleted": False, "pvName": pv_name, "reason": f"unreachable: {error}"}
    if result.returncode == 0:
        return {"deleted": True, "pvName": pv_name}
    detail = (result.stderr or result.stdout or "").strip()
    _raise_if_unauthorized(result)
    from llm_d_lens.cluster.service import _is_forbidden_output

    if _is_forbidden_output(result):
        return {"deleted": False, "pvName": pv_name, "reason": "permission_denied", "error": detail}
    return {"deleted": False, "pvName": pv_name, "reason": "delete_failed", "error": detail}


def _cluster_rbac_owned_by_deployment(
    item: Mapping[str, Any],
    namespace: str,
    helm_releases: set[str],
) -> bool:
    """Whether a cluster-scoped RBAC object carries this deployment's ownership marks."""
    metadata = item.get("metadata") or {}
    annotations = metadata.get("annotations") or {}
    labels = metadata.get("labels") or {}
    if not isinstance(annotations, Mapping) or not isinstance(labels, Mapping):
        return False
    helm_owned = (
        annotations.get("meta.helm.sh/release-namespace") == namespace
        and bool(helm_releases)
        and annotations.get("meta.helm.sh/release-name") in helm_releases
    )
    lens_owned = (
        labels.get("app.kubernetes.io/managed-by") == "llm-d-prism"
        and labels.get("llm-d-prism.io/namespace") == namespace
    )
    return bool(helm_owned or lens_owned)


def _all_binding_subjects_in_namespace(item: Mapping[str, Any], namespace: str) -> bool:
    """True only when every binding subject is a ServiceAccount in ``namespace``.

    A binding that also grants a role to another namespace, a Group or a User is
    never treated as this deployment's object.
    """
    subjects = item.get("subjects")
    return (
        isinstance(subjects, list)
        and bool(subjects)
        and all(
            isinstance(subject, Mapping)
            and subject.get("kind") == "ServiceAccount"
            and subject.get("namespace") == namespace
            for subject in subjects
        )
    )


async def cleanup_namespace_cluster_rbac(
    runner: Any,
    namespace: str,
    *,
    manifest: str | None = None,
    helm_releases: Sequence[str] = (),
) -> dict[str, Any]:
    """Delete cluster-scoped RBAC provably owned by a deployment namespace.

    Ownership is limited to objects named in the deployment's captured Router
    manifest, Helm objects whose release namespace/name match this deployment,
    or Lens objects labelled for this namespace. A ClusterRoleBinding is only
    deleted when *every* subject is a ServiceAccount in the namespace; shared,
    admin-created and multi-namespace bindings are left alone. ClusterRoles are
    deleted only when owned by the same rules and no remaining binding uses them.
    """
    target_ns = namespace if isinstance(namespace, str) else ""
    if not target_ns or not _DNS1123_LABEL_RE.fullmatch(target_ns):
        raise OrphanCleanupError(f"refusing to clean cluster RBAC for invalid namespace {namespace!r}")
    release_names = {str(name) for name in helm_releases if str(name).strip()}
    manifest_resources = cluster_scoped_rbac_from_manifest(manifest, target_ns)
    manifest_bindings = {
        resource["name"] for resource in manifest_resources if resource["kind"] == "clusterrolebinding"
    }
    manifest_roles = {resource["name"] for resource in manifest_resources if resource["kind"] == "clusterrole"}
    deleted: list[dict[str, str]] = []
    errors: list[str] = []

    try:
        listed = await runner.run(["kubectl", "get", "clusterrolebindings", "-o", "json"], timeout=30)
    except (FileNotFoundError, TimeoutError, OSError) as error:
        return {"deleted": [], "reason": f"unreachable: {error}"}
    if listed.returncode != 0:
        from llm_d_lens.cluster.service import _is_forbidden_output

        if _is_forbidden_output(listed):
            return {"deleted": [], "permission_denied": True}
        return {"deleted": [], "reason": "clusterrolebindings_unreadable"}

    try:
        items = json.loads(listed.stdout or "{}").get("items") or []
    except (ValueError, AttributeError):
        return {"deleted": [], "reason": "invalid_clusterrolebinding_list"}
    if not isinstance(items, list):
        return {"deleted": [], "reason": "invalid_clusterrolebinding_list"}

    from llm_d_lens.deploy.namespace_pool import is_pool_namespace

    keep_pool_authz = is_pool_namespace(target_ns)
    pool_authz_binding = f"llm-d-prism-epp-auth-delegator-{target_ns}"
    binding_items = [item for item in items if isinstance(item, Mapping)]
    listed_bindings = {str((item.get("metadata") or {}).get("name") or ""): item for item in binding_items}
    bindings_to_delete: dict[str, Mapping[str, Any]] = {}
    for name, item in listed_bindings.items():
        if not _K8S_NAME_RE.fullmatch(name):
            continue
        if keep_pool_authz and name == pool_authz_binding:
            # A pool namespace keeps its EPP auth-delegator binding for reuse.
            continue
        owned = name in manifest_bindings or _cluster_rbac_owned_by_deployment(item, target_ns, release_names)
        if owned and _all_binding_subjects_in_namespace(item, target_ns):
            bindings_to_delete[name] = item
    # A manifest name that is already absent is a safe idempotent no-op; a live
    # object with the same name that failed the ownership rules is left alone.
    for name in manifest_bindings - set(listed_bindings):
        if _K8S_NAME_RE.fullmatch(name):
            bindings_to_delete[name] = {}

    for name in sorted(bindings_to_delete):
        try:
            result = await runner.run(
                ["kubectl", "delete", "clusterrolebinding", name, "--ignore-not-found=true"],
                timeout=30,
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            errors.append(f"clusterrolebinding/{name}: {error}")
            continue
        if result.returncode == 0:
            deleted.append({"kind": "clusterrolebinding", "name": name})
        else:
            from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output

            if _is_forbidden_output(result) or _is_unauthorized_output(result):
                return {
                    "deleted": deleted,
                    "permission_denied": True,
                    "error": (result.stderr or result.stdout or "").strip(),
                }
            errors.append(f"clusterrolebinding/{name}: {(result.stderr or result.stdout or '').strip()}")

    remaining_bindings = [item for name, item in listed_bindings.items() if name not in bindings_to_delete]
    referenced_roles = {
        str((item.get("roleRef") or {}).get("name") or "")
        for item in remaining_bindings
        if (item.get("roleRef") or {}).get("kind") == "ClusterRole"
    }
    owned_roles = set(manifest_roles)
    try:
        roles_result = await runner.run(["kubectl", "get", "clusterroles", "-o", "json"], timeout=30)
    except (FileNotFoundError, TimeoutError, OSError):
        roles_result = None
    if roles_result is not None and roles_result.returncode == 0:
        try:
            role_items = json.loads(roles_result.stdout or "{}").get("items") or []
        except (ValueError, AttributeError):
            role_items = []
        for item in role_items if isinstance(role_items, list) else []:
            if not isinstance(item, Mapping):
                continue
            name = str((item.get("metadata") or {}).get("name") or "")
            if _K8S_NAME_RE.fullmatch(name) and _cluster_rbac_owned_by_deployment(item, target_ns, release_names):
                owned_roles.add(name)
    for name in sorted(owned_roles):
        if name.startswith("system:") or not _K8S_NAME_RE.fullmatch(name) or name in referenced_roles:
            continue
        try:
            result = await runner.run(
                ["kubectl", "delete", "clusterrole", name, "--ignore-not-found=true"],
                timeout=30,
            )
        except (FileNotFoundError, TimeoutError, OSError) as error:
            errors.append(f"clusterrole/{name}: {error}")
            continue
        if result.returncode == 0:
            deleted.append({"kind": "clusterrole", "name": name})
        else:
            from llm_d_lens.cluster.service import _is_forbidden_output, _is_unauthorized_output

            if _is_forbidden_output(result) or _is_unauthorized_output(result):
                return {
                    "deleted": deleted,
                    "permission_denied": True,
                    "error": (result.stderr or result.stdout or "").strip(),
                }
            errors.append(f"clusterrole/{name}: {(result.stderr or result.stdout or '').strip()}")

    return {"deleted": deleted, "errors": errors}


def cluster_scoped_rbac_from_manifest(manifest: str | None, namespace: str) -> list[dict[str, str]]:
    """ClusterRole/ClusterRoleBinding resources the deployment's Router manifest created.

    Used to build the administrator cleanup script when the edit identity cannot
    list cluster-scoped resources. A binding is returned only when every subject
    is a ServiceAccount in the deployment namespace, and its name is tied to the
    namespace; a role is returned only when its name is tied to the namespace.
    """
    if not isinstance(manifest, str) or not manifest.strip():
        return []
    try:
        documents = list(yaml.safe_load_all(manifest))
    except yaml.YAMLError:
        return []
    tied_name = re.compile(rf"(?:^|[-.]){re.escape(namespace)}(?:[-.]|$)")
    resources: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for document in documents:
        if not isinstance(document, Mapping):
            continue
        kind = str(document.get("kind") or "")
        if kind not in {"ClusterRole", "ClusterRoleBinding"}:
            continue
        metadata = document.get("metadata") or {}
        name = str(metadata.get("name") or "")
        if not _K8S_NAME_RE.fullmatch(name) or not tied_name.search(name):
            continue
        if kind == "ClusterRoleBinding" and not _all_binding_subjects_in_namespace(document, namespace):
            continue
        key = (kind.lower(), name)
        if key not in seen:
            seen.add(key)
            resources.append({"kind": kind.lower(), "name": name})
    return resources


async def detect_cluster_cleanup_targets(
    cluster_id: str,
    namespace: str,
    *,
    router_rbac: Sequence[Mapping[str, Any]] = (),
    router_manifest: str | None = None,
    storage_volume_id: str | None = None,
    runner: Any = None,
) -> list[dict[str, Any]]:
    """Build ordered cluster-scoped cleanup targets for ``namespace``."""
    target_ns = _require_deletable_namespace(namespace, cluster_id=cluster_id)
    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    operations: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add_op(op_id: str, title: str, kind: str, name: str) -> None:
        if not _K8S_NAME_RE.fullmatch(name):
            return
        key = (kind, name)
        if key in seen:
            return
        seen.add(key)
        operations.append(
            {
                "id": op_id,
                "title": title,
                "kind": kind,
                "name": name,
                "namespace": None,
            }
        )

    # Pool namespaces keep their EPP auth-delegator binding and the Namespace itself.

    for entry in router_rbac:
        if not isinstance(entry, Mapping):
            continue
        raw_kind = str(entry.get("kind") or "").lower()
        raw_name = str(entry.get("name") or "")
        if raw_kind in {"clusterrole", "clusterrolebinding"} and re.fullmatch(
            rf"{re.escape(target_ns)}-router-auth-[a-f0-9]{{12}}", raw_name
        ):
            add_op(
                f"cleanup.router_{raw_kind}_{raw_name}",
                f"Delete {entry.get('kind')} {raw_name}",
                raw_kind,
                raw_name,
            )

    # Helm Router charts also create cluster-scoped EPP RBAC named after the
    # release and deployment namespace. It is not part of the source-composition
    # routerRbac contract, so use the manifest captured at install time.
    for entry in cluster_scoped_rbac_from_manifest(router_manifest, target_ns):
        add_op(
            f"cleanup.router_{entry['kind']}_{entry['name']}",
            f"Delete {entry['kind']} {entry['name']}",
            entry["kind"],
            entry["name"],
        )

    if storage_volume_id:
        try:
            from llm_d_lens.storage.contracts import StorageVolumeKind
            from llm_d_lens.storage.service import _satellite_pv_name, get_ready_volume

            volume = await get_ready_volume(storage_volume_id, cluster_id=cluster_id)
            if volume.kind in {StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS}:
                pv_name = _satellite_pv_name(volume, namespace=target_ns)
                add_op(
                    "cleanup.satellite_pv",
                    f"Delete satellite PersistentVolume {pv_name}",
                    "persistentvolume",
                    pv_name,
                )
        except Exception as storage_err:
            import logging

            logging.getLogger(__name__).debug("Skipping satellite PV probe for %s: %s", target_ns, storage_err)

    try:
        pv_res = await active_runner.run(
            [
                "kubectl",
                "get",
                "pv",
                "-l",
                f"prism.ai/storage-mount-namespace={target_ns}",
                "-o",
                "json",
            ],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        pv_res = None
    if isinstance(pv_res, CommandResult):
        _raise_if_unauthorized(pv_res)
        if pv_res.returncode == 0 and pv_res.stdout:
            try:
                for item in json.loads(pv_res.stdout).get("items") or ():
                    pv_name = (item.get("metadata") or {}).get("name")
                    if isinstance(pv_name, str) and pv_name:
                        add_op(
                            f"cleanup.pv.{pv_name}",
                            f"Delete satellite PersistentVolume {pv_name}",
                            "persistentvolume",
                            pv_name,
                        )
            except (ValueError, AttributeError):
                pass

    add_op(
        "cleanup.namespace_contents",
        f"Delete remaining deployment resources in Namespace {target_ns} (the namespace is kept)",
        "namespace-contents",
        target_ns,
    )
    return operations


async def _ssar_can_get_configmaps(cluster_id: str, namespace: str, *, runner: Any) -> bool:
    review = json.dumps(
        {
            "apiVersion": "authorization.k8s.io/v1",
            "kind": "SelfSubjectAccessReview",
            "spec": {
                "resourceAttributes": {
                    "verb": "get",
                    "group": "",
                    "resource": "configmaps",
                    "namespace": namespace,
                }
            },
        }
    )
    try:
        res = await runner.run(["kubectl", "create", "-o", "json", "-f", "-"], input=review, timeout=15)
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not isinstance(res, CommandResult):
        return False
    _raise_if_unauthorized(res)
    if res.returncode != 0 or not res.stdout:
        return False
    try:
        payload = json.loads(res.stdout)
        return bool((payload.get("status") or {}).get("allowed") is True)
    except (ValueError, AttributeError):
        return False


async def select_cleanup_marker_namespace(
    cluster_id: str,
    target_namespace: str,
    *,
    runner: Any = None,
) -> str | None:
    """Find a non-deletable namespace where the caller's kubeconfig passes SSAR get configmaps."""
    from llm_d_lens.cluster import registry as cluster_registry

    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    candidates: list[str] = []
    kube_ns = cluster_registry.cluster_kubeconfig_namespace(cluster_id)
    if isinstance(kube_ns, str) and kube_ns.strip():
        candidates.append(kube_ns.strip())
    cluster = cluster_registry.get_cluster(cluster_id)
    if cluster is not None and getattr(cluster, "lens_namespace", None):
        candidates.append(str(cluster.lens_namespace))
    if (
        cluster is not None
        and isinstance(cluster.hf_token_secret_namespace, str)
        and cluster.hf_token_secret_namespace.strip()
    ):
        candidates.append(cluster.hf_token_secret_namespace.strip())

    for candidate in dict.fromkeys(candidates):
        if candidate == target_namespace or not _DNS1123_LABEL_RE.fullmatch(candidate):
            continue
        if is_deletable_deployment_namespace(candidate, cluster_id=cluster_id):
            continue
        if await _ssar_can_get_configmaps(cluster_id, candidate, runner=active_runner):
            return candidate
    return None


def render_deployment_cleanup_script(
    *,
    execution_id: str,
    cluster_id: str,
    namespace: str,
    operations: Sequence[Mapping[str, Any]],
    completed_operations: Sequence[Mapping[str, Any]] = (),
    marker_namespace: str | None = None,
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    """Render an idempotent bash Orchestration administrator namespace cleanup script."""
    clean_execution_id = _single_line_cleanup_text(execution_id, "execution_id")
    clean_cluster_id = _single_line_cleanup_text(cluster_id, "cluster_id")
    target_ns = _require_deletable_namespace(namespace, cluster_id=clean_cluster_id)
    if marker_namespace is not None and (
        not _DNS1123_LABEL_RE.fullmatch(marker_namespace) or marker_namespace == target_ns
    ):
        raise OrphanCleanupError(f"invalid cleanup marker namespace {marker_namespace!r}")

    normalized_ops: list[dict[str, Any]] = []
    for item in operations:
        kind = str(item.get("kind") or "")
        name = str(item.get("name") or "")
        if kind not in {"clusterrolebinding", "clusterrole", "persistentvolume", "namespace-contents"}:
            raise OrphanCleanupError(f"unsupported deployment cleanup resource kind {kind!r}")
        if kind == "namespace-contents":
            if name != _require_deletable_namespace(name, cluster_id=clean_cluster_id) or name != target_ns:
                raise OrphanCleanupError(f"invalid cleanup namespace {name!r}")
        elif not _K8S_NAME_RE.fullmatch(name):
            raise OrphanCleanupError(f"invalid cleanup resource name {name!r}")
        op_id = _single_line_cleanup_text(item.get("id") or f"cleanup.{kind}.{name}", "operations[].id")
        op_title = _single_line_cleanup_text(item.get("title") or f"Delete {kind}/{name}", "operations[].title")
        normalized_ops.append(
            {
                "id": op_id,
                "title": op_title,
                "kind": kind,
                "name": name,
                "namespace": None,
            }
        )
    if not normalized_ops:
        normalized_ops.append(
            {
                "id": "cleanup.namespace_contents",
                "title": f"Delete remaining deployment resources in Namespace {target_ns} (the namespace is kept)",
                "kind": "namespace-contents",
                "name": target_ns,
                "namespace": None,
            }
        )

    digest = hashlib.sha256(
        json.dumps(
            {
                "executionId": clean_execution_id,
                "clusterId": clean_cluster_id,
                "namespace": target_ns,
                "operations": normalized_ops,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    marker_name = deployment_cleanup_marker_name(clean_execution_id, target_ns)
    can_verify = marker_namespace is not None
    warning_list = list(dict.fromkeys(str(w) for w in warnings if w))
    if not can_verify:
        warning_list.append(
            "No non-deletable marker namespace readable by this kubeconfig is available; "
            "after running this script, use Confirm & Delete Record in Lens."
        )

    lines = [
        "#!/usr/bin/env bash",
        "# Lens Orchestration administrator deployment namespace cleanup script.",
        f"# executionId: {clean_execution_id}",
        f"# cluster: {clean_cluster_id}",
        f"# namespace: {target_ns}",
        f"# cleanupDigest: {digest}",
        "#",
        "# Run once with an Orchestration administrator kubeconfig. Idempotent and secret-free.",
        "",
        "set -euo pipefail",
        "set -f",
        "umask 077",
        "",
        f"EXECUTION_ID={shlex.quote(clean_execution_id)}",
        f"CLUSTER_ID={shlex.quote(clean_cluster_id)}",
        f"CLUSTER_LABEL={shlex.quote(_sanitize_cluster_label(clean_cluster_id))}",
        f"TARGET_NAMESPACE={shlex.quote(target_ns)}",
        f"CLEANUP_DIGEST={shlex.quote(digest)}",
        f"CLEANUP_DIGEST16={shlex.quote(digest[:16])}",
        "",
    ]
    for op in normalized_ops:
        lines.append(f"# {op['title']}")
        if op["kind"] == "namespace-contents":
            from llm_d_lens.deploy.namespace_pool import bash_namespace_cleanup_lines

            lines.extend(bash_namespace_cleanup_lines(op["name"]))
        else:
            delete_command = " ".join(
                shlex.quote(part) for part in ("kubectl", "delete", op["kind"], op["name"], "--ignore-not-found=true")
            )
            if op["kind"] == "clusterrole":
                # A role is only removed once no remaining binding references it.
                # If bindings cannot be listed, leave the role in place.
                role_query = shlex.quote('{range .items[*]}{.roleRef.name}{"\\n"}{end}')
                lines.extend(
                    [
                        "if kubectl get clusterrolebindings >/dev/null 2>&1; then",
                        f"  if ! kubectl get clusterrolebindings -o {role_query} 2>/dev/null "
                        f"| grep -qxF {shlex.quote(op['name'])}; then",
                        f"    {delete_command}",
                        "  fi",
                        "fi",
                    ]
                )
            else:
                lines.append(delete_command)
        lines.append("")

    if can_verify and marker_namespace is not None:
        lines.extend(
            [
                "# Record non-secret cleanup completion marker ConfigMap",
                f"MARKER_NAMESPACE={shlex.quote(marker_namespace)}",
                f"MARKER_NAME={shlex.quote(marker_name)}",
                'COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
                'kubectl create configmap "$MARKER_NAME" \\',
                '  --namespace "$MARKER_NAMESPACE" \\',
                '  --from-literal="executionId=$EXECUTION_ID" \\',
                '  --from-literal="clusterId=$CLUSTER_ID" \\',
                '  --from-literal="namespace=$TARGET_NAMESPACE" \\',
                '  --from-literal="cleanupDigest=$CLEANUP_DIGEST" \\',
                '  --from-literal="status=completed" \\',
                '  --from-literal="completedAt=$COMPLETED_AT" \\',
                "  --dry-run=client -o yaml | \\",
                "kubectl label --local -f - \\",
                '  "app.kubernetes.io/managed-by=lens" \\',
                '  "lens.llm-d.ai/cluster=$CLUSTER_LABEL" \\',
                '  "lens.llm-d.ai/cleanup-digest=$CLEANUP_DIGEST16" \\',
                "  --overwrite -o yaml | \\",
                'kubectl apply --namespace "$MARKER_NAMESPACE" -f - >/dev/null',
                "",
            ]
        )

    lines.extend(
        [
            "printf 'Lens Orchestration administrator deployment cleanup completed for %s (digest %s)\\n' "
            '"$TARGET_NAMESPACE" "$CLEANUP_DIGEST"',
            "",
        ]
    )
    filename = f"lens-deploy-cleanup-{target_ns}.sh"
    instructions = (
        "Ask an Orchestration administrator to run this idempotent cleanup script once, "
        "then click Re-check & Delete in Lens."
        if can_verify
        else "Ask an Orchestration administrator to run this idempotent cleanup script once, "
        "then use Confirm & Delete Record in Lens."
    )
    detail = (
        f"Some deployment resources in pool namespace {target_ns} or its cluster-scoped resources require "
        "Orchestration administrator privileges to delete. The namespace itself is kept for reuse."
    )
    from llm_d_lens.deploy.capabilities import _assert_no_secret_leak

    script_text = "\n".join(lines)
    _assert_no_secret_leak(script_text)
    return {
        "clusterId": clean_cluster_id,
        "namespace": target_ns,
        "cleanupDigest": digest,
        "operations": normalized_ops,
        "completedOperations": list(completed_operations),
        "script": script_text,
        "scriptFilename": filename,
        "filename": filename,
        "instructions": instructions,
        "marker": {
            "namespace": marker_namespace,
            "name": marker_name,
            "status": "pending" if can_verify else "unconfirmed",
            "verified": False,
        },
        "canVerifyMarker": can_verify,
        "confirmRequired": not can_verify,
        "warnings": warning_list,
        "detail": detail,
    }


async def prepare_deployment_cleanup_handoff(
    *,
    execution_id: str,
    cluster_id: str,
    namespace: str,
    router_rbac: Sequence[Mapping[str, Any]] = (),
    router_manifest: str | None = None,
    storage_volume_id: str | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Execute Phase 1 in-namespace deletion and build Phase 2 Orchestration administrator cleanup script payload."""
    active_runner = runner if runner is not None else scoped_runner(cluster_id)
    deleted_in_ns = await cleanup_in_namespace_resources(cluster_id, namespace, runner=active_runner)
    completed_ops = [
        {
            "id": f"cleanup.in_namespace.{rtype}",
            "title": f"Deleted {rtype} in {namespace}",
            "kind": rtype,
            "name": "*",
            "namespace": namespace,
        }
        for rtype in deleted_in_ns
    ]
    targets = await detect_cluster_cleanup_targets(
        cluster_id,
        namespace,
        router_rbac=router_rbac,
        router_manifest=router_manifest,
        storage_volume_id=storage_volume_id,
        runner=active_runner,
    )
    marker_ns = await select_cleanup_marker_namespace(cluster_id, namespace, runner=active_runner)
    admin_cleanup = render_deployment_cleanup_script(
        execution_id=execution_id,
        cluster_id=cluster_id,
        namespace=namespace,
        operations=targets,
        completed_operations=completed_ops,
        marker_namespace=marker_ns,
    )
    return {
        "executionId": execution_id,
        "clusterId": cluster_id,
        "namespace": namespace,
        "phase1Completed": True,
        "deletedInNamespace": deleted_in_ns,
        "adminCleanup": admin_cleanup,
    }


async def verify_deployment_cleanup(
    *,
    execution_id: str,
    cluster_id: str,
    namespace: str,
    cleanup_digest: str | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Verify whether Orchestration administrator namespace cleanup has completed."""
    from llm_d_lens.cluster.service import _is_forbidden_output, _is_not_found_output

    clean_execution_id = _single_line_cleanup_text(execution_id, "execution_id")
    clean_cluster_id = _single_line_cleanup_text(cluster_id, "cluster_id")
    target_ns = _require_deletable_namespace(namespace, cluster_id=clean_cluster_id)
    if cleanup_digest is not None and cleanup_digest.strip():
        cleaned_digest = cleanup_digest.strip()
        if not _DIGEST_RE.fullmatch(cleaned_digest):
            raise OrphanCleanupError("invalid cleanupDigest format")
    else:
        cleaned_digest = None

    active_runner = runner if runner is not None else scoped_runner(clean_cluster_id)
    marker_ns = await select_cleanup_marker_namespace(clean_cluster_id, target_ns, runner=active_runner)
    can_verify_marker = marker_ns is not None
    marker_name = deployment_cleanup_marker_name(clean_execution_id, target_ns)
    marker_info: dict[str, Any] = {
        "namespace": marker_ns,
        "name": marker_name,
        "status": "missing" if can_verify_marker else "unconfirmed",
        "verified": False,
    }
    warnings: list[str] = []

    from llm_d_lens.deploy.namespace_pool import namespace_blockers, release_after_cleanup

    remaining_op = {
        "id": "cleanup.namespace_contents",
        "title": f"Delete remaining deployment resources in Namespace {target_ns} (the namespace is kept)",
        "kind": "namespace-contents",
        "name": target_ns,
        "namespace": None,
    }
    blockers = await namespace_blockers(active_runner, target_ns)
    # A pending administrator handoff also covers cluster-scoped resources (Router RBAC, retained PVs)
    # that this namespace inventory cannot see; content emptiness alone must not verify it.
    pending_handoff = can_verify_marker or cleaned_digest is not None
    if blockers == [] and not pending_handoff:
        await release_after_cleanup(clean_cluster_id, target_ns, cleaned_up=True, runner=active_runner)
        return {
            "verified": True,
            "status": "verified",
            "message": f"Deployment resources in namespace {target_ns} are gone; the namespace returned to the pool.",
            "remainingOperations": [],
            "marker": {**marker_info, "status": "completed", "verified": True},
            "canVerifyMarker": can_verify_marker,
            "warnings": warnings,
        }
    if blockers:
        return {
            "verified": False,
            "status": "pending_admin_cleanup",
            "message": f"Namespace {target_ns} still holds deployment resources: {', '.join(blockers[:5])}.",
            "remainingOperations": [remaining_op],
            "marker": {**marker_info, "status": "still_present", "verified": False},
            "canVerifyMarker": can_verify_marker,
            "warnings": warnings,
        }

    # Namespace contents cannot be listed with this kubeconfig: rely on the marker.
    marker_verified = False
    if can_verify_marker and marker_ns is not None:
        try:
            cm_res = await active_runner.run(
                [
                    "kubectl",
                    "get",
                    "configmap",
                    marker_name,
                    "--namespace",
                    marker_ns,
                    "--ignore-not-found=true",
                    "-o",
                    "json",
                ],
                timeout=15,
            )
        except (FileNotFoundError, TimeoutError, OSError):
            cm_res = None
        if isinstance(cm_res, CommandResult):
            _raise_if_unauthorized(cm_res)
            if cm_res.returncode == 0 and (cm_res.stdout or "").strip():
                try:
                    cm_doc = json.loads(cm_res.stdout)
                    data = cm_doc.get("data") if isinstance(cm_doc, Mapping) else {}
                    if isinstance(data, Mapping):
                        status_val = data.get("status")
                        ns_val = data.get("namespace")
                        exec_val = data.get("executionId")
                        cluster_val = data.get("clusterId")
                        digest_val = data.get("cleanupDigest")
                        digest_ok = cleaned_digest is None or digest_val == cleaned_digest
                        exec_ok = (exec_val is None or exec_val == "") or (
                            isinstance(exec_val, str) and exec_val == clean_execution_id
                        )
                        cluster_ok = (cluster_val is None or cluster_val == "") or (
                            isinstance(cluster_val, str) and cluster_val == clean_cluster_id
                        )
                        if status_val == "completed" and ns_val == target_ns and digest_ok and exec_ok and cluster_ok:
                            marker_verified = True
                            marker_info = {
                                "namespace": marker_ns,
                                "name": marker_name,
                                "status": "completed",
                                "verified": True,
                                "cleanupDigest": digest_val if isinstance(digest_val, str) else None,
                            }
                        elif status_val == "completed" and not (
                            ns_val == target_ns and digest_ok and exec_ok and cluster_ok
                        ):
                            marker_info["status"] = "stale"
                            warnings.append("Cleanup completion marker does not match the current cleanup plan.")
                except ValueError:
                    pass

    pods_gone = False
    try:
        pods_res = await active_runner.run(
            ["kubectl", "get", "pods", "--namespace", target_ns, "-o", "json"],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        pods_res = None
    if isinstance(pods_res, CommandResult):
        _raise_if_unauthorized(pods_res)
        if pods_res.returncode != 0 and (_is_not_found_output(pods_res) or _is_forbidden_output(pods_res)):
            pods_gone = True
        elif pods_res.returncode == 0 and pods_res.stdout:
            try:
                pods_doc = json.loads(pods_res.stdout)
                items = pods_doc.get("items") if isinstance(pods_doc, Mapping) else None
                pods_gone = isinstance(items, list) and len(items) == 0
            except (ValueError, TypeError, AttributeError):
                pods_gone = False

    if marker_verified and pods_gone:
        await release_after_cleanup(clean_cluster_id, target_ns, cleaned_up=True, runner=active_runner)
        return {
            "verified": True,
            "status": "verified",
            "message": f"Orchestration administrator cleanup verified for namespace {target_ns}.",
            "remainingOperations": [],
            "marker": marker_info,
            "canVerifyMarker": can_verify_marker,
            "warnings": warnings,
        }

    return {
        "verified": False,
        "status": "pending_admin_cleanup",
        "message": (
            f"Waiting for Orchestration administrator cleanup script completion for namespace {target_ns}."
            if can_verify_marker
            else f"Cannot verify the cleanup of namespace {target_ns} automatically; "
            "confirm after running the cleanup script."
        ),
        "remainingOperations": [remaining_op],
        "marker": marker_info,
        "canVerifyMarker": can_verify_marker,
        "warnings": warnings,
    }
