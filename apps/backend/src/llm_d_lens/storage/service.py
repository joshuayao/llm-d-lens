"""Kubernetes object lifecycle for Storage volumes.

All ``kubectl`` calls are scoped to a cluster via
``llm_d_lens.infrastructure.kubernetes.scoped_runner``/``list_resources``, following the
same subprocess-based convention as the rest of the codebase (no
``kubernetes`` Python client dependency). Static PV/PVC manifests follow the
precedent set by ``llm_d_lens/evaluation/router.py::_prepare_benchmark_storage``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
import shlex
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from aiohttp import ClientError
from kubernetes.aio.client.exceptions import ApiException

from llm_d_lens.infrastructure.kubernetes import (
    BASELINE_CONTROL_PLANE_TOLERATIONS,
    CONTROL_PLANE_TAINT_KEYS,
    extract_node_conditions,
    extract_node_taints,
    is_kubelet_condition_taint,
    kubeconfig_environment,
    list_resources,
    merge_tolerations,
    namespace_exists,
    scoped_runner,
    static_tolerations_for_node,
    taint_to_toleration,
)
from llm_d_lens.infrastructure.kubernetes.api import query_resource
from llm_d_lens.infrastructure.kubernetes.auth import CliAuthenticationRequiredError
from llm_d_lens.infrastructure.kubernetes.commands import sdk_enabled
from llm_d_lens.infrastructure.kubernetes.reads import supports_resource
from llm_d_lens.infrastructure.process import CommandRunner
from llm_d_lens.storage.contracts import (
    DynamicPvcSpec,
    LocalDiskSpec,
    NfsSpec,
    StorageClassSummary,
    StorageCreateVerifyResponse,
    StorageDeleteVerifyResponse,
    StorageNodeSummary,
    StoragePermissionRule,
    StorageVolume,
    StorageVolumeCreateRequest,
    StorageVolumeCreateVerifyRequest,
    StorageVolumeDeleteVerifyRequest,
    StorageVolumeKind,
    StorageVolumePurpose,
    StorageVolumeStatus,
    _validate_optional_namespace,
)
from llm_d_lens.storage.store import StorageVolumeStore, StorageVolumeStoreError, default_store

if TYPE_CHECKING:
    from llm_d_lens.cluster.capabilities import CheckRule
    from llm_d_lens.cluster.plan import ProvisioningPlan

logger = logging.getLogger(__name__)

_VERIFY_PVC_WAIT_SECONDS = 6.0
_VERIFY_PVC_POLL_INTERVAL = 1.0
_VERIFY_DELETE_PV_WAIT_SECONDS = 2.0
_VERIFY_DELETE_PV_POLL_INTERVAL = 1.0

_DEFAULT_LIST_RESOURCES = list_resources
_DEFAULT_SCOPED_RUNNER = scoped_runner

_UNAUTHORIZED_KEYWORDS = (
    "unauthorized",
    "must be logged in",
    "invalid bearer token",
    "token has expired",
    "certificate has expired",
    "system:anonymous",
)


class StorageVolumeProvisionError(Exception):
    """Raised when the underlying Kubernetes objects for a volume cannot be created."""


class StorageUnauthorizedError(Exception):
    """Raised when Kubernetes rejects credentials with 401 Unauthorized."""


class StoragePermissionError(Exception):
    """Raised when Kubernetes rejects an operation with 403 Forbidden."""


class StorageVolumeConflictError(Exception):
    """Raised when a storage volume id or name conflicts with an existing record."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "storage_volume_id_conflict",
        title: str = "Storage volume conflict",
    ) -> None:
        self.code = code
        self.title = title
        super().__init__(message)


class StorageVolumeInUseError(Exception):
    """Raised when a volume delete is rejected because a deployment still references it.

    Model Cache entries no longer block a delete outright (see ``delete()``):
    they are cascade-deleted instead, per the caller's "keep files?" choice.
    """

    def __init__(self, execution_ids: list[str]) -> None:
        self.execution_ids = execution_ids
        super().__init__(f"storage volume is in use by {len(execution_ids)} deployment(s)")


_BEARER_RE = re.compile(r"(?i)\bBearer\s+\S+")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(token|password|client-key-data|client-certificate-data|certificate-authority-data)\s*([:=])\s*\S+"
)
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@")
_KUBECONFIG_PATH_RE = re.compile(r'(?:config file\s+"[^"]+"|/[^\s"\']*(?:kubeconfig|kube-cache)[^\s"\']*)')


def _redact_storage_error(text: str | None, *, max_len: int = 500) -> str:
    """Redact credentials, URL userinfo, and local kubeconfig paths from error strings."""
    cleaned = str(text or "")
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", cleaned)
    cleaned = _KUBECONFIG_PATH_RE.sub("[REDACTED_KUBECONFIG_PATH]", cleaned)
    cleaned = cleaned.strip()
    if max_len > 0 and len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _is_unauthorized_error_text(text: str | None) -> bool:
    lowered = (text or "").lower()
    return any(keyword in lowered for keyword in _UNAUTHORIZED_KEYWORDS)


def _is_forbidden_error_text(text: str | None) -> bool:
    return "forbidden" in (text or "").lower()


async def _list_cluster_resources_strict(
    resource: str,
    *,
    cluster_id: str,
    namespace: str | None = None,
    selector: str | None = None,
    all_namespaces: bool = False,
) -> list[dict[str, Any]]:
    """List Kubernetes resources, classifying 401/403 instead of returning ``[]``."""
    if list_resources is not _DEFAULT_LIST_RESOURCES:
        try:
            return await list_resources(
                resource,
                namespace=namespace,
                selector=selector,
                all_namespaces=all_namespaces,
                cluster_id=cluster_id,
            )
        except (StorageUnauthorizedError, StoragePermissionError):
            raise
        except Exception as exc:
            message = str(exc)
            if _is_unauthorized_error_text(message):
                raise StorageUnauthorizedError(_redact_storage_error(message)) from exc
            if _is_forbidden_error_text(message):
                raise StoragePermissionError(_redact_storage_error(message)) from exc
            raise

    if sdk_enabled() and supports_resource(resource):
        environment = kubeconfig_environment(cluster_id, strict=True)
        try:
            result = await query_resource(
                resource,
                kubeconfig=environment.get("KUBECONFIG"),
                namespace=namespace,
                selector=selector,
                all_namespaces=all_namespaces,
                timeout=15.0,
            )
            return result.get("items") or []
        except CliAuthenticationRequiredError:
            logger.info("Kubernetes resource read uses CLI for dynamic authentication")
        except ApiException as error:
            if error.status == 401:
                raise StorageUnauthorizedError(
                    f"Kubernetes API returned 401 Unauthorized reading {resource}"
                ) from error
            if error.status == 403:
                raise StoragePermissionError(f"Kubernetes API returned 403 Forbidden reading {resource}") from error
            logger.warning("Kubernetes SDK list failed: resource=%s category=api status=%s", resource, error.status)
            return []
        except (TimeoutError, ClientError, ValueError) as error:
            logger.warning("Kubernetes SDK list failed: resource=%s error=%s", resource, type(error).__name__)
            return []

    argv = ["kubectl", "get", resource]
    if all_namespaces:
        argv.append("--all-namespaces")
    elif namespace:
        argv += ["-n", namespace]
    if selector:
        argv += ["-l", selector]
    argv += ["-o", "json"]
    result = await scoped_runner(cluster_id).run(argv, timeout=15.0)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if _is_unauthorized_error_text(detail):
            raise StorageUnauthorizedError(_redact_storage_error(detail) or f"kubectl unauthorized reading {resource}")
        if _is_forbidden_error_text(detail):
            raise StoragePermissionError(_redact_storage_error(detail) or f"kubectl forbidden reading {resource}")
        return []
    try:
        return json.loads(result.stdout or "{}").get("items") or []
    except json.JSONDecodeError:
        return []


def _pv_name(volume: StorageVolume) -> str:
    """The volume's PersistentVolume name.

    A recorded name wins: adoption reuses retained PV/PVC objects whose names
    need not match ``prism-storage-<volume id>``. Deriving a fresh name here
    would make satellites and the deploy mount disagree with the recorded
    objects (and re-apply a cluster-scoped PV the edit identity cannot touch).
    """
    return str(volume.pv_name or f"prism-storage-{volume.id}")


def _pvc_name(volume: StorageVolume) -> str:
    """The volume's PersistentVolumeClaim name; a recorded (adopted) name wins."""
    return str(volume.pvc_name or f"prism-storage-{volume.id}")


def _validated_dns1123_namespace(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return _validate_optional_namespace(value)
    except ValueError:
        return None


def cluster_kubeconfig_namespace(cluster_id: str) -> str | None:
    """Return the kubeconfig's namespace hint for ``cluster_id``, if any."""
    from llm_d_lens.cluster.registry import cluster_kubeconfig_namespace as _registry_kubeconfig_namespace

    try:
        return _registry_kubeconfig_namespace(cluster_id)
    except FileNotFoundError:
        return None


def storage_namespace_for_cluster(cluster_id: str) -> str:
    """Return the cluster's unified lens namespace, where storage objects live."""
    from llm_d_lens.cluster import registry  # noqa: PLC0415 - avoid an import cycle
    from llm_d_lens.cluster.plan import default_lens_namespace  # noqa: PLC0415

    try:
        cluster = registry.get_cluster(cluster_id)
    except Exception:  # noqa: BLE001 - storage can resolve without a registered cluster
        cluster = None
    lens_namespace = getattr(cluster, "lens_namespace", None) if cluster is not None else None
    return str(lens_namespace or default_lens_namespace(cluster_id))


def _request_storage_namespace(request: StorageVolumeCreateRequest) -> str:
    """Resolve the namespace a create request writes to."""
    if request.dynamic_pvc is not None:
        return request.dynamic_pvc.namespace
    if request.local_disk is not None and request.local_disk.namespace:
        return request.local_disk.namespace
    if request.nfs is not None and request.nfs.namespace:
        return request.nfs.namespace
    return storage_namespace_for_cluster(request.cluster_id)


def resolve_create_request_namespace(request: StorageVolumeCreateRequest) -> StorageVolumeCreateRequest:
    """Fill a create request's missing namespace with the cluster's lens namespace."""
    default_namespace = storage_namespace_for_cluster(request.cluster_id)
    updates: dict[str, Any] = {}
    if request.local_disk is not None and not request.local_disk.namespace:
        updates["local_disk"] = request.local_disk.model_copy(update={"namespace": default_namespace})
    if request.nfs is not None and not request.nfs.namespace:
        updates["nfs"] = request.nfs.model_copy(update={"namespace": default_namespace})
    return request.model_copy(update=updates) if updates else request


def pvc_namespace(volume: StorageVolume) -> str:
    if volume.kind == StorageVolumeKind.DYNAMIC_PVC and volume.dynamic_pvc:
        return volume.dynamic_pvc.namespace
    if volume.kind == StorageVolumeKind.LOCAL_DISK and volume.local_disk and volume.local_disk.namespace:
        return volume.local_disk.namespace
    if volume.kind == StorageVolumeKind.NFS and volume.nfs and volume.nfs.namespace:
        return volume.nfs.namespace
    return storage_namespace_for_cluster(volume.cluster_id)


#: Backward-compatible alias for callers that imported the old private name.
_pvc_namespace = pvc_namespace

_STORAGE_NS_PREFIX = "lens-storage-"
_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?\Z")


def is_deletable_storage_namespace(namespace: str) -> bool:
    """Return ``True`` iff ``namespace`` is a Lens-created ``lens-storage-<id>`` namespace safe to remove."""
    if (
        not isinstance(namespace, str)
        or len(namespace) <= len(_STORAGE_NS_PREFIX)
        or len(namespace) > 63
        or not namespace.startswith(_STORAGE_NS_PREFIX)
        or not _DNS1123_LABEL_RE.fullmatch(namespace)
    ):
        return False
    from llm_d_lens.cluster.remediation import PROTECTED_NAMESPACES  # noqa: PLC0415

    protected = PROTECTED_NAMESPACES | {"lens-gateway", "llm-d-bench-storage", "lens-storage"}
    return namespace not in protected


def _has_sibling_volumes_in_namespace(
    volume: StorageVolume,
    *,
    store: StorageVolumeStore | None = None,
) -> bool:
    """Return ``True`` if any other volume on ``volume.cluster_id`` shares ``pvc_namespace(volume)``."""
    active_store = store or default_store()
    target_ns = pvc_namespace(volume)
    return any(
        item.id != volume.id and item.cluster_id == volume.cluster_id and pvc_namespace(item) == target_ns
        for item in active_store.list()
    )


def reusable_volume(volume: StorageVolume | None, request: StorageVolumeCreateRequest) -> bool:
    """Whether an existing record is the same volume this request describes.

    The name is matched by the caller; this helper compares the full spec so a
    plan-scoped retry or a plan reusing an old volume never adopts an unrelated
    record with the same display name.
    """

    if volume is None or volume.status not in (StorageVolumeStatus.READY, StorageVolumeStatus.PENDING):
        return False
    if volume.cluster_id != request.cluster_id:
        return False
    if volume.kind != request.kind or volume.capacity != request.capacity:
        return False
    if volume.read_only != request.read_only:
        return False
    if sorted(purpose.value for purpose in volume.purposes) != sorted(purpose.value for purpose in request.purposes):
        return False
    if request.kind == StorageVolumeKind.LOCAL_DISK:
        if request.local_disk is None or volume.local_disk is None:
            return False
        return volume.local_disk.host_path == request.local_disk.host_path and pvc_namespace(
            volume
        ) == _request_storage_namespace(request)
    if request.kind == StorageVolumeKind.NFS:
        if request.nfs is None or volume.nfs is None:
            return False
        return (
            volume.nfs.server == request.nfs.server
            and volume.nfs.path == request.nfs.path
            and pvc_namespace(volume) == _request_storage_namespace(request)
        )
    if request.kind == StorageVolumeKind.DYNAMIC_PVC:
        return volume.dynamic_pvc == request.dynamic_pvc
    return True


def pv_manifest(
    volume: StorageVolume,
    *,
    name: str | None = None,
    pvc_name: str | None = None,
    namespace: str | None = None,
) -> dict | None:
    """Build the static PersistentVolume manifest for local-disk/nfs volumes.

    ``dynamic-pvc`` volumes are provisioned by a CSI driver and never get a
    Prism-managed PV, so this returns ``None`` for that kind. Callers may pass
    existing ``name``/``pvc_name``/``namespace`` values so a reused record keeps
    its original resource names.
    """
    pv_name = name or _pv_name(volume)
    namespace = namespace or pvc_namespace(volume)
    claim_name = pvc_name or _pvc_name(volume)
    if volume.kind == StorageVolumeKind.LOCAL_DISK:
        assert volume.local_disk is not None
        # No nodeAffinity: the hostPath directory is expected to exist with
        # identical content on every node, so Pods mounting this volume are
        # not pinned to a single node (see design doc section 5.1).
        spec: dict = {
            "hostPath": {"path": volume.local_disk.host_path, "type": "DirectoryOrCreate"},
        }
    elif volume.kind == StorageVolumeKind.NFS:
        assert volume.nfs is not None
        spec = {"nfs": {"server": volume.nfs.server, "path": volume.nfs.path}}
    else:
        return None
    spec.update(
        {
            "capacity": {"storage": volume.capacity},
            # ReadWriteMany for local-disk too: since the directory is replicated
            # per-node rather than node-pinned, Pods on different nodes may mount
            # it concurrently without a real cross-node data path.
            "accessModes": ["ReadWriteMany"],
            "persistentVolumeReclaimPolicy": "Retain",
            "storageClassName": "",
            "claimRef": {"namespace": namespace, "name": claim_name},
        }
    )
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolume",
        "metadata": {"name": pv_name, "labels": {"prism.ai/storage-volume-id": volume.id}},
        "spec": spec,
    }


#: Backward-compatible alias for callers that imported the old private name.
_pv_manifest = pv_manifest

#: PVC annotations recording the static source. They let a later reuse inspect
#: recover hostPath/NFS coordinates even when the edit identity cannot read the
#: cluster-scoped PersistentVolume and the Lens storage record is gone.
STORAGE_SOURCE_KIND_ANNOTATION = "prism.ai/storage-source-kind"
STORAGE_SOURCE_HOST_PATH_ANNOTATION = "prism.ai/storage-source-host-path"
STORAGE_SOURCE_NFS_SERVER_ANNOTATION = "prism.ai/storage-source-nfs-server"
STORAGE_SOURCE_NFS_PATH_ANNOTATION = "prism.ai/storage-source-nfs-path"


def storage_source_annotations(volume: StorageVolume) -> dict[str, str]:
    """The source annotations for a static local-disk/nfs volume."""
    if volume.kind == StorageVolumeKind.LOCAL_DISK:
        host_path = str(volume.local_disk.host_path or "") if volume.local_disk is not None else ""
        if host_path:
            return {
                STORAGE_SOURCE_KIND_ANNOTATION: "local-disk",
                STORAGE_SOURCE_HOST_PATH_ANNOTATION: host_path,
            }
        return {}
    if volume.kind == StorageVolumeKind.NFS and volume.nfs is not None:
        server = str(volume.nfs.server or "")
        path = str(volume.nfs.path or "")
        if server and path:
            return {
                STORAGE_SOURCE_KIND_ANNOTATION: "nfs",
                STORAGE_SOURCE_NFS_SERVER_ANNOTATION: server,
                STORAGE_SOURCE_NFS_PATH_ANNOTATION: path,
            }
    return {}


def storage_source_annotations_from_pv_spec(spec: Mapping[str, Any] | None) -> dict[str, str]:
    """The verified source annotations read from a live PersistentVolume spec."""
    if not isinstance(spec, Mapping):
        return {}
    if "hostPath" in spec:
        host_path = str((spec.get("hostPath") or {}).get("path") or "")
        if host_path:
            return {
                STORAGE_SOURCE_KIND_ANNOTATION: "local-disk",
                STORAGE_SOURCE_HOST_PATH_ANNOTATION: host_path,
            }
        return {}
    if "nfs" in spec:
        nfs = spec.get("nfs") or {}
        server = str(nfs.get("server") or "")
        path = str(nfs.get("path") or "")
        if server and path:
            return {
                STORAGE_SOURCE_KIND_ANNOTATION: "nfs",
                STORAGE_SOURCE_NFS_SERVER_ANNOTATION: server,
                STORAGE_SOURCE_NFS_PATH_ANNOTATION: path,
            }
    return {}


def storage_source_from_annotations(
    annotations: Mapping[str, Any] | None,
) -> tuple[str, str | None, str | None, str | None] | None:
    """Read ``(kind, hostPath, nfsServer, nfsPath)`` from source annotations."""
    if not isinstance(annotations, Mapping):
        return None
    kind = str(annotations.get(STORAGE_SOURCE_KIND_ANNOTATION) or "").strip()
    if kind == "local-disk":
        host_path = str(annotations.get(STORAGE_SOURCE_HOST_PATH_ANNOTATION) or "").strip()
        return ("local-disk", host_path or None, None, None) if host_path else None
    if kind == "nfs":
        server = str(annotations.get(STORAGE_SOURCE_NFS_SERVER_ANNOTATION) or "").strip()
        path = str(annotations.get(STORAGE_SOURCE_NFS_PATH_ANNOTATION) or "").strip()
        return ("nfs", None, server or None, path or None) if server and path else None
    return None


def storage_source_guard_bash(
    expected: Mapping[str, Any] | None,
    *,
    home_pvc_name: str,
    home_pvc_namespace: str,
    annotate: bool = True,
) -> list[str]:
    """Bash guard that verifies a home PVC/PV source before any satellite write.

    ``expected`` uses the source-annotation keys. When the home PVC exists,
    the block reads its real PersistentVolume and exits non-zero before any
    modification if the PV is unreadable or its hostPath/NFS coordinates differ
    from the plan. Annotations are only written from the verified PV values.
    """
    if not isinstance(expected, Mapping) or not home_pvc_name or not home_pvc_namespace:
        return []
    kind = str(expected.get(STORAGE_SOURCE_KIND_ANNOTATION) or "")
    host_path = _sanitize_bash_comment(expected.get(STORAGE_SOURCE_HOST_PATH_ANNOTATION))
    nfs_server = _sanitize_bash_comment(expected.get(STORAGE_SOURCE_NFS_SERVER_ANNOTATION))
    nfs_path = _sanitize_bash_comment(expected.get(STORAGE_SOURCE_NFS_PATH_ANNOTATION))
    if kind == "local-disk" and not host_path:
        return []
    if kind == "nfs" and not (nfs_server and nfs_path):
        return []
    if kind not in {"local-disk", "nfs"}:
        return []

    q_name = shlex.quote(home_pvc_name)
    q_namespace = shlex.quote(home_pvc_namespace)
    q_kind = shlex.quote(kind)
    q_host = shlex.quote(host_path)
    q_server = shlex.quote(nfs_server)
    q_path = shlex.quote(nfs_path)
    lines = [
        f"LENS_HOME_PVC_NAME={q_name}",
        f"LENS_HOME_PVC_NAMESPACE={q_namespace}",
        ('if kubectl get pvc "$LENS_HOME_PVC_NAME" --namespace "$LENS_HOME_PVC_NAMESPACE" >/dev/null 2>&1; then'),
        (
            '  LENS_HOME_PV_NAME="$(kubectl get pvc "$LENS_HOME_PVC_NAME" --namespace '
            '"$LENS_HOME_PVC_NAMESPACE" -o jsonpath=\'{.spec.volumeName}\' 2>/dev/null || true)"'
        ),
        '  if [ -z "$LENS_HOME_PV_NAME" ]; then',
        (
            '    echo "Refusing to modify satellite storage: cannot determine the PersistentVolume '
            'for $LENS_HOME_PVC_NAMESPACE/$LENS_HOME_PVC_NAME." >&2'
        ),
        "    exit 1",
        "  fi",
        ('  if ! LENS_HOME_PV_PROBE="$(kubectl get pv "$LENS_HOME_PV_NAME" -o name 2>&1)"; then'),
        (
            '    echo "Refusing to modify satellite storage: cannot read home PersistentVolume '
            '$LENS_HOME_PV_NAME to verify its source: $LENS_HOME_PV_PROBE" >&2'
        ),
        "    exit 1",
        "  fi",
        (
            '  LENS_LIVE_HOST_PATH="$(kubectl get pv "$LENS_HOME_PV_NAME" '
            "-o jsonpath='{.spec.hostPath.path}' 2>/dev/null || true)\""
        ),
        (
            '  LENS_LIVE_NFS_SERVER="$(kubectl get pv "$LENS_HOME_PV_NAME" '
            "-o jsonpath='{.spec.nfs.server}' 2>/dev/null || true)\""
        ),
        (
            '  LENS_LIVE_NFS_PATH="$(kubectl get pv "$LENS_HOME_PV_NAME" '
            "-o jsonpath='{.spec.nfs.path}' 2>/dev/null || true)\""
        ),
        '  LENS_LIVE_KIND=""',
        '  if [ -n "$LENS_LIVE_HOST_PATH" ]; then',
        '    LENS_LIVE_KIND="local-disk"',
        '  elif [ -n "$LENS_LIVE_NFS_SERVER" ] && [ -n "$LENS_LIVE_NFS_PATH" ]; then',
        '    LENS_LIVE_KIND="nfs"',
        "  fi",
        '  if [ -z "$LENS_LIVE_KIND" ]; then',
        (
            '    echo "Refusing to modify satellite storage: cannot determine the source of home '
            'PersistentVolume $LENS_HOME_PV_NAME." >&2'
        ),
        "    exit 1",
        "  fi",
        '  if [ "$LENS_LIVE_KIND" != ' + q_kind + " ]; then",
        (
            '    echo "Refusing to modify satellite storage: home PersistentVolume source kind '
            "$LENS_LIVE_KIND does not match the plan (" + kind + ')." >&2'
        ),
        "    exit 1",
        "  fi",
        '  if [ "$LENS_LIVE_KIND" = "local-disk" ]; then',
        '    if [ "$LENS_LIVE_HOST_PATH" != ' + q_host + " ]; then",
        (
            '      echo "Refusing to modify satellite storage: home PersistentVolume hostPath '
            '$LENS_LIVE_HOST_PATH does not match the plan source." >&2'
        ),
        "      exit 1",
        "    fi",
        "  else",
        '    if [ "$LENS_LIVE_NFS_SERVER" != ' + q_server + ' ] || [ "$LENS_LIVE_NFS_PATH" != ' + q_path + " ]; then",
        (
            '      echo "Refusing to modify satellite storage: home PersistentVolume NFS '
            'server/path does not match the plan source." >&2'
        ),
        "      exit 1",
        "    fi",
        "  fi",
    ]
    if annotate:
        lines.extend(
            [
                '  if [ "$LENS_LIVE_KIND" = "local-disk" ]; then',
                (
                    '    kubectl annotate pvc "$LENS_HOME_PVC_NAME" --namespace "$LENS_HOME_PVC_NAMESPACE" '
                    '--overwrite "prism.ai/storage-source-kind=local-disk" '
                    '"prism.ai/storage-source-host-path=$LENS_LIVE_HOST_PATH" >/dev/null 2>&1 || true'
                ),
                "  else",
                (
                    '    kubectl annotate pvc "$LENS_HOME_PVC_NAME" --namespace "$LENS_HOME_PVC_NAMESPACE" '
                    '--overwrite "prism.ai/storage-source-kind=nfs" '
                    '"prism.ai/storage-source-nfs-server=$LENS_LIVE_NFS_SERVER" '
                    '"prism.ai/storage-source-nfs-path=$LENS_LIVE_NFS_PATH" >/dev/null 2>&1 || true'
                ),
                "  fi",
            ]
        )
    lines.append("fi")
    return lines


def storage_source_annotate_bash(volume: StorageVolume) -> list[str]:
    """Verify the retained home PV and annotate the PVC from its live source."""
    return storage_source_guard_bash(
        storage_source_annotations(volume),
        home_pvc_name=volume.pvc_name or _pvc_name(volume),
        home_pvc_namespace=pvc_namespace(volume),
        annotate=True,
    )


async def annotate_retained_pvc_source(
    volume: StorageVolume,
    *,
    runner: CommandRunner | None = None,
    cluster_id: str | None = None,
    namespace: str | None = None,
    pvc_name: str | None = None,
) -> bool:
    """Best-effort source annotation for an existing Lens-owned PVC.

    The live PersistentVolume is authoritative: the PVC is annotated only when
    the PV is readable and its source matches the volume record. A mismatch or
    unreadable PV leaves the existing annotations untouched.
    """
    annotations = storage_source_annotations(volume)
    if not annotations:
        return False
    active = runner
    if active is None:
        try:
            active = scoped_runner(cluster_id or volume.cluster_id)
        except FileNotFoundError:
            return False
    target_namespace = namespace or pvc_namespace(volume)
    target_pvc = pvc_name or volume.pvc_name or _pvc_name(volume)
    try:
        pvc_result = await active.run(
            ["kubectl", "get", "pvc", target_pvc, "--namespace", target_namespace, "-o", "json"],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not getattr(pvc_result, "ok", False):
        return False
    try:
        pvc_payload = json.loads(pvc_result.stdout or "{}")
    except (TypeError, ValueError):
        return False
    if not isinstance(pvc_payload, Mapping):
        return False
    pvc_metadata = pvc_payload.get("metadata") or {}
    labels = pvc_metadata.get("labels") or {}
    if not str(labels.get("prism.ai/storage-volume-id") or "").strip():
        return False
    home_pv_name = str((pvc_payload.get("spec") or {}).get("volumeName") or "").strip()
    if not home_pv_name:
        return False
    try:
        pv_result = await active.run(
            ["kubectl", "get", "pv", home_pv_name, "-o", "json"],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not getattr(pv_result, "ok", False):
        return False
    try:
        pv_payload = json.loads(pv_result.stdout or "{}")
    except (TypeError, ValueError):
        return False
    live_annotations = storage_source_annotations_from_pv_spec((pv_payload or {}).get("spec"))
    if not live_annotations:
        return False
    if live_annotations != annotations:
        logger.warning(
            "Not annotating storage source on PVC %s/%s: the live PersistentVolume source does not match "
            "the recorded storage volume",
            target_namespace,
            target_pvc,
        )
        return False
    try:
        result = await active.run(
            [
                "kubectl",
                "annotate",
                "pvc",
                target_pvc,
                "--namespace",
                target_namespace,
                "--overwrite",
                *[f"{key}={value}" for key, value in sorted(live_annotations.items())],
            ],
            timeout=20,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not getattr(result, "ok", False):
        logger.debug("Could not annotate storage source on PVC %s/%s", target_namespace, target_pvc)
        return False
    return True


def pvc_manifest(
    volume: StorageVolume,
    *,
    name: str | None = None,
    namespace: str | None = None,
    pv_name: str | None = None,
) -> dict:
    namespace = namespace or pvc_namespace(volume)
    claim_name = name or _pvc_name(volume)
    spec: dict = {
        "accessModes": ["ReadWriteMany"],
        "resources": {"requests": {"storage": volume.capacity}},
    }
    if volume.kind == StorageVolumeKind.DYNAMIC_PVC:
        assert volume.dynamic_pvc is not None
        spec["accessModes"] = [volume.dynamic_pvc.access_mode]
        spec["storageClassName"] = volume.dynamic_pvc.storage_class
    else:
        spec["storageClassName"] = ""
        spec["volumeName"] = pv_name or _pv_name(volume)
    metadata: dict[str, Any] = {
        "name": claim_name,
        "namespace": namespace,
        "labels": {"prism.ai/storage-volume-id": volume.id},
    }
    annotations = storage_source_annotations(volume)
    if annotations:
        metadata["annotations"] = annotations
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": metadata,
        "spec": spec,
    }


#: Backward-compatible alias for callers that imported the old private name.
_pvc_manifest = pvc_manifest


async def _ensure_namespace(namespace: str, *, cluster_id: str) -> None:
    from llm_d_lens.infrastructure.kubernetes import create_namespace, namespace_exists

    if not await namespace_exists(namespace, cluster_id=cluster_id):
        await create_namespace(namespace, cluster_id=cluster_id)


async def _kubectl_apply_list(manifests: list[dict], *, cluster_id: str) -> None:
    manifest = {"apiVersion": "v1", "kind": "List", "items": manifests}
    result = await scoped_runner(cluster_id).run(
        ["kubectl", "apply", "--filename=-", "--output=json"],
        input=json.dumps(manifest),
        timeout=30,
    )
    if not result.ok:
        raise StorageVolumeProvisionError(
            _redact_storage_error(result.stderr or result.stdout or "kubectl apply failed")
        )


async def _wait_for_pvc_bound(pvc_name: str, namespace: str, *, cluster_id: str, timeout: float = 60.0) -> None:
    """Wait until a satellite PVC is Bound before a Deployment references it."""
    runner = scoped_runner(cluster_id)
    deadline = time.monotonic() + timeout
    message = ""
    while time.monotonic() < deadline:
        result = await runner.run(
            ["kubectl", "get", "pvc", pvc_name, "--namespace", namespace, "-o", "jsonpath={.status.phase}"],
            timeout=15,
        )
        message = (result.stderr or result.stdout or "").strip()
        if result.ok and message == "Bound":
            return
        await asyncio.sleep(2)
    redacted_message = _redact_storage_error(message)
    raise StorageVolumeProvisionError(
        f"PVC {namespace}/{pvc_name} did not become Bound within {timeout:g}s"
        + (f": {redacted_message}" if redacted_message else "")
    )


def _storage_items(result: Any) -> list[dict[str, Any]]:
    if not getattr(result, "ok", False):
        return []
    try:
        payload = json.loads(getattr(result, "stdout", "") or "{}")
    except (TypeError, ValueError):
        return []
    items = payload.get("items") if isinstance(payload, Mapping) else None
    return [item for item in (items or []) if isinstance(item, dict)]


def _pvc_spec_matches(existing: Mapping[str, Any], desired: Mapping[str, Any]) -> bool:
    existing_spec = existing.get("spec") or {}
    desired_spec = desired.get("spec") or {}
    return bool(
        (existing_spec.get("storageClassName") or "") == (desired_spec.get("storageClassName") or "")
        and sorted(existing_spec.get("accessModes") or []) == sorted(desired_spec.get("accessModes") or [])
        and _quantities_equal(
            ((existing_spec.get("resources") or {}).get("requests") or {}).get("storage"),
            ((desired_spec.get("resources") or {}).get("requests") or {}).get("storage"),
        )
    )


def _storage_owner_aliases(cluster_id: str, volume_id: str) -> list[str]:
    """Original PV owner ids recorded when this volume adopted a retained pair."""
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    try:
        stored = ClusterDao().get_component_detections(cluster_id) or {}
    except Exception:  # noqa: BLE001 - alias reuse is an optimisation
        return []
    mapping = stored.get("storageOwnerAliases")
    if not isinstance(mapping, Mapping):
        return []
    raw = mapping.get(volume_id)
    if not isinstance(raw, (list, tuple, set)):
        return []
    return sorted({str(item) for item in raw if item and str(item) != volume_id})


def _record_storage_owner_aliases(cluster_id: str, volume_id: str, aliases: Iterable[str]) -> None:
    from llm_d_lens.db.dao.cluster import ClusterDao  # noqa: PLC0415

    values = sorted({str(item) for item in aliases if item and str(item) != volume_id})
    if not values:
        return

    def _merge(stored: dict | None) -> dict:
        updated = dict(stored) if isinstance(stored, Mapping) else {}
        mapping = updated.get("storageOwnerAliases")
        mapping = dict(mapping) if isinstance(mapping, Mapping) else {}
        current = mapping.get(volume_id)
        current_values = {str(item) for item in current} if isinstance(current, (list, tuple, set)) else set()
        mapping[volume_id] = sorted(current_values | set(values))
        updated["storageOwnerAliases"] = mapping
        return updated

    try:
        ClusterDao().mutate_component_detections(cluster_id, _merge)
    except Exception:  # noqa: BLE001 - deletion ownership is still guarded by live records
        logger.warning("Could not record storage owner aliases for %s", volume_id, exc_info=True)


def _live_volume_exclusions(
    volume: StorageVolume,
    store: StorageVolumeStore | None = None,
) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Ids, PV names and (namespace, PVC name) keys still owned by other live volumes."""
    live_volumes = [item for item in (store or default_store()).list() if item.id != volume.id]
    live_ids = {item.id for item in live_volumes}
    live_pv_names = {name for item in live_volumes for name in (item.pv_name, _pv_name(item)) if name}
    live_pvc_keys = {(pvc_namespace(item), item.pvc_name or _pvc_name(item)) for item in live_volumes}
    return live_ids, live_pv_names, live_pvc_keys


def _accepted_owner_selector(volume: StorageVolume, store: StorageVolumeStore | None = None) -> str:
    """Label selector matching this volume id and its recorded adoption aliases.

    Only aliases recorded for this volume are accepted, and any id still owned by
    another live volume is excluded.
    """
    accepted = _accepted_satellite_owner_ids(volume, store)
    values = sorted(item for item in accepted if item)
    if len(values) == 1:
        return f"prism.ai/storage-volume-id={values[0]}"
    return "prism.ai/storage-volume-id in (" + ",".join(values) + ")"


async def _adopt_retained_storage_objects(
    volume: StorageVolume,
    *,
    cluster_id: str,
    runner: Any = None,
    store: StorageVolumeStore | None = None,
) -> tuple[str, str] | None:
    """Adopt an existing Lens-labelled PV/PVC pair when its spec still matches.

    A volume record can be deleted with ``keepKubernetesObjects`` while the
    retaining PV/PVC stay in Kubernetes. A later registration creates a new
    volume id, so adoption must not look up the old deterministic names: it
    scans Lens-labelled objects, matches the same source path/server, capacity,
    access mode and namespace, verifies the pair references each other, and
    re-labels the pair for the new record.

    Objects still named by another live Storage volume are never adopted. The
    PVC list is scoped to the target namespace so namespace-scoped identities
    work; when the cluster-scoped PV list is forbidden, a Bound Lens-labelled
    PVC is adopted from its ``volumeName`` without verifying the PV object.
    """
    desired_pv = _pv_manifest(volume)
    if desired_pv is None:
        return None
    desired_pvc = _pvc_manifest(volume)
    namespace = pvc_namespace(volume)
    active = runner or scoped_runner(cluster_id)
    live_ids, live_pv_names, live_pvc_keys = _live_volume_exclusions(volume, store)

    def _owned_elsewhere(
        labels: Mapping[str, Any],
        *,
        pv_name: str | None = None,
        pvc_name: str | None = None,
    ) -> bool:
        label_id = str(labels.get("prism.ai/storage-volume-id") or "")
        if label_id and label_id in live_ids:
            return True
        if pv_name and pv_name in live_pv_names:
            return True
        return bool(pvc_name and (namespace, pvc_name) in live_pvc_keys)

    pv_objects: list[dict[str, Any]] = []
    pv_unverifiable = False
    try:
        pv_result = await active.run(
            ["kubectl", "get", "pv", "-l", "prism.ai/storage-volume-id", "-o", "json"],
            timeout=20,
        )
    except (StoragePermissionError, StorageUnauthorizedError, FileNotFoundError, TimeoutError):
        pv_result = None
    if pv_result is not None and getattr(pv_result, "ok", False):
        pv_objects = _storage_items(pv_result)
    else:
        detail = (getattr(pv_result, "stderr", "") or getattr(pv_result, "stdout", "") or "").strip()
        if _is_unauthorized_error_text(detail) or _is_forbidden_error_text(detail):
            pv_unverifiable = True
        else:
            return None

    try:
        pvc_result = await active.run(
            ["kubectl", "get", "pvc", "-n", namespace, "-l", "prism.ai/storage-volume-id", "-o", "json"],
            timeout=20,
        )
    except (StoragePermissionError, StorageUnauthorizedError, FileNotFoundError, TimeoutError):
        return None
    if not getattr(pvc_result, "ok", False):
        return None

    pvcs = _storage_items(pvc_result)
    matches: dict[tuple[str, str], tuple[dict[str, Any] | None, dict[str, Any]]] = {}
    for pv in pv_objects:
        pv_meta = pv.get("metadata") or {}
        pv_labels = pv_meta.get("labels") or {}
        if "prism.ai/storage-volume-id" not in pv_labels or pv_labels.get("prism.ai/storage-mount-namespace"):
            continue
        if not _satellite_spec_matches(pv, desired_pv):
            continue
        pv_name = str(pv_meta.get("name") or "")
        if _owned_elsewhere(pv_labels, pv_name=pv_name):
            continue
        claim_ref = (pv.get("spec") or {}).get("claimRef") or {}
        for pvc in pvcs:
            pvc_meta = pvc.get("metadata") or {}
            pvc_labels = pvc_meta.get("labels") or {}
            if pvc_meta.get("namespace") != namespace:
                continue
            if "prism.ai/storage-volume-id" not in pvc_labels or pvc_labels.get("prism.ai/storage-mount-namespace"):
                continue
            pvc_name = str(pvc_meta.get("name") or "")
            if pvc.get("spec", {}).get("volumeName") != pv_name:
                continue
            if claim_ref.get("name") not in (None, "", pvc_name):
                continue
            if claim_ref.get("namespace") not in (None, "", namespace):
                continue
            if not _pvc_spec_matches(pvc, desired_pvc):
                continue
            if _owned_elsewhere(pvc_labels, pv_name=pv_name, pvc_name=pvc_name):
                continue
            matches[(pvc_name, pv_name)] = (pv, pvc)

    if pv_unverifiable:
        for pvc in pvcs:
            pvc_meta = pvc.get("metadata") or {}
            pvc_labels = pvc_meta.get("labels") or {}
            if pvc_meta.get("namespace") != namespace:
                continue
            if "prism.ai/storage-volume-id" not in pvc_labels or pvc_labels.get("prism.ai/storage-mount-namespace"):
                continue
            pvc_name = str(pvc_meta.get("name") or "")
            pv_name = str((pvc.get("spec") or {}).get("volumeName") or "")
            if not pv_name or str((pvc.get("status") or {}).get("phase") or "") != "Bound":
                continue
            if not _pvc_spec_matches(pvc, desired_pvc):
                continue
            if _owned_elsewhere(pvc_labels, pv_name=pv_name, pvc_name=pvc_name):
                continue
            matches[(pvc_name, pv_name)] = (None, pvc)

    if not matches:
        return None
    if len(matches) > 1:
        raise StorageVolumeProvisionError(
            "Multiple Lens-labelled PersistentVolume/PersistentVolumeClaim pairs match this storage spec; "
            "delete the extras before registering it again."
        )
    (pvc_name, pv_name), (pv_object, pvc_object) = next(iter(matches.items()))
    patches: list[tuple[str, dict[str, Any]]] = []
    if pv_object is not None:
        patches.append(("pv", pv_object))
    patches.append(("pvc", pvc_object))
    for kind, k8s_object in patches:
        argv = ["kubectl", "patch", kind]
        argv.extend([pv_name] if kind == "pv" else [pvc_name, "--namespace", namespace])
        argv.extend(
            [
                "--type",
                "merge",
                "-p",
                json.dumps(_adoption_label_patch(k8s_object, volume.id)),
            ]
        )
        result = await active.run(argv, timeout=20)
        if not result.ok:
            detail = _redact_storage_error((result.stderr or result.stdout or "kubectl patch failed").strip())
            raise StorageVolumeProvisionError(
                f"Could not adopt the retained {kind.upper()} {pvc_name if kind == 'pvc' else pv_name} "
                f"for volume {volume.id}; another registration may have adopted it: {detail}"
            )
    # Record the readable source on the retained claim itself so a later reuse
    # inspect does not depend on the (possibly later deleted) storage record.
    await annotate_retained_pvc_source(volume, runner=active, namespace=namespace, pvc_name=pvc_name)
    aliases: set[str] = set()
    for adopted_object in (pv_object, pvc_object):
        if not isinstance(adopted_object, Mapping):
            continue
        labels = (adopted_object.get("metadata") or {}).get("labels") or {}
        label_id = str(labels.get("prism.ai/storage-volume-id") or "").strip()
        if label_id:
            aliases.add(label_id)
    _record_storage_owner_aliases(volume.cluster_id, volume.id, aliases)
    logger.info(
        "event=storage_volume_adopted volume_id=%s pv=%s pvc=%s/%s pv_verified=%s",
        volume.id,
        pv_name,
        namespace,
        pvc_name,
        pv_object is not None,
    )
    return pvc_name, pv_name


def _adoption_label_patch(k8s_object: Mapping[str, Any], volume_id: str) -> dict[str, Any]:
    metadata = k8s_object.get("metadata") or {}
    patch: dict[str, Any] = {"metadata": {"labels": {"prism.ai/storage-volume-id": volume_id}}}
    resource_version = metadata.get("resourceVersion")
    if resource_version:
        patch["metadata"]["resourceVersion"] = resource_version
    return patch


async def create_volume_objects(
    volume: StorageVolume,
    *,
    cluster_id: str,
    store: StorageVolumeStore | None = None,
) -> StorageVolume:
    """Create the Kubernetes objects backing a volume and return it updated in-place.

    On success ``status`` becomes ``ready`` with ``pvc_name``/``pv_name`` filled
    in; on failure ``status`` becomes ``failed`` with ``failure_detail`` set.
    Errors are swallowed into the returned volume rather than raised so callers
    running this from a background task do not need a try/except.
    """
    try:
        if volume.adopted_foreign:
            # The administrator's PVC/PV are reused as-is: never create a
            # Namespace, relabel, annotate or replace them.
            volume.status = StorageVolumeStatus.READY
            volume.failure_detail = None
            return volume
        await _ensure_namespace(_pvc_namespace(volume), cluster_id=cluster_id)
        adopted = await _adopt_retained_storage_objects(volume, cluster_id=cluster_id, store=store)
        if adopted is not None:
            volume.pvc_name, volume.pv_name = adopted
        else:
            pv_manifest = _pv_manifest(volume)
            manifests = ([pv_manifest] if pv_manifest else []) + [_pvc_manifest(volume)]
            await _kubectl_apply_list(manifests, cluster_id=cluster_id)
            volume.pvc_name = _pvc_name(volume)
            volume.pv_name = _pv_name(volume) if pv_manifest else None
    except (StorageVolumeProvisionError, FileNotFoundError, TimeoutError) as error:
        volume.status = StorageVolumeStatus.FAILED
        volume.failure_detail = _redact_storage_error(str(error))
        return volume
    volume.status = StorageVolumeStatus.READY
    volume.failure_detail = None
    # Best-effort: pre-create any missing satellite PV/PVCs in the pool
    # namespaces so deployment-time mounting never needs an administrator.
    try:
        await precreate_satellites(volume, cluster_id=cluster_id)
    except Exception:  # noqa: BLE001 - satellite pre-creation must not fail the volume
        logger.warning("Satellite pre-creation failed for storage volume %s", volume.id, exc_info=True)
    invalidate_satellite_readiness_cache(cluster_id)
    if volume.kind == StorageVolumeKind.LOCAL_DISK:
        try:
            volume.known_nodes = await _ready_schedulable_node_names(cluster_id)
        except (FileNotFoundError, TimeoutError, StoragePermissionError, StorageUnauthorizedError):
            # Best-effort: a transient node-listing failure shouldn't fail
            # the volume itself, which already successfully applied its
            # PV/PVC. Node drift just can't be detected until the next
            # successful baseline capture (e.g. via acknowledge_nodes).
            volume.known_nodes = []
    return volume


def _pv_source(spec: dict) -> dict | None:
    """Summarize what a PV actually points at, for display in the Storage UI."""
    if "nfs" in spec:
        nfs = spec["nfs"] or {}
        return {"type": "nfs", "detail": f"{nfs.get('server', '')}:{nfs.get('path', '')}"}
    if "hostPath" in spec:
        return {"type": "hostPath", "detail": (spec["hostPath"] or {}).get("path", "")}
    if "csi" in spec:
        csi = spec["csi"] or {}
        return {"type": "csi", "detail": csi.get("driver", "")}
    if "local" in spec:
        return {"type": "local", "detail": (spec["local"] or {}).get("path", "")}
    return None


def _resource_status(item: dict) -> dict:
    """Project a PVC/PV Kubernetes object into the fields the Storage table needs.

    ``volumeName`` on a PVC is used by ``storage_resource_statuses`` to nest
    the matching PV inline, since PVs are cluster-scoped and multiple can
    otherwise share a Storage volume's label (satellites, filtered out
    before this point -- see ``ensure_mount_in_namespace``).
    """
    metadata = item.get("metadata") or {}
    spec = item.get("spec") or {}
    capacity = (item.get("status") or {}).get("capacity") or spec.get("capacity") or {}
    status = {
        "name": metadata.get("name", ""),
        "namespace": metadata.get("namespace"),
        "phase": (item.get("status") or {}).get("phase") or "Unknown",
        "capacity": capacity.get("storage"),
        "accessModes": spec.get("accessModes") or [],
        "storageClassName": spec.get("storageClassName") or None,
        "volumeMode": spec.get("volumeMode"),
        "createdAt": metadata.get("creationTimestamp"),
        "uid": metadata.get("uid"),
    }
    if item.get("kind") == "PersistentVolumeClaim":
        status["volumeName"] = spec.get("volumeName")
    if item.get("kind") == "PersistentVolume":
        status["reclaimPolicy"] = spec.get("persistentVolumeReclaimPolicy")
        status["source"] = _pv_source(spec)
    return status


def _format_k8s_storage_bytes(raw: Any) -> str | None:
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    for suffix, divisor in (("Ti", 1024**4), ("Gi", 1024**3), ("Mi", 1024**2)):
        if value % divisor == 0:
            return f"{value // divisor}{suffix}"
    return str(value)


def _vector_count_positive(rows: Iterable[Mapping[str, Any]] | None) -> bool:
    """Whether a Prometheus ``count(...)`` result has a positive sample."""
    for row in rows or ():
        value = (row.get("value") or [None, None])[1]
        try:
            if float(value) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _prom_regex_for_names(names: Iterable[str]) -> str:
    escaped: list[str] = []
    for name in sorted(set(names)):
        if not name:
            continue
        regex_escaped = re.sub(r"([.\\+*?()\[\]{}|^$])", r"\\\1", name)
        promql_escaped = (
            regex_escaped.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        escaped.append(promql_escaped)
    return "|".join(escaped)


def _pv_source_from_volume(volume: StorageVolume) -> dict | None:
    if volume.kind == StorageVolumeKind.LOCAL_DISK and volume.local_disk is not None:
        return {"type": "hostPath", "detail": volume.local_disk.host_path}
    if volume.kind == StorageVolumeKind.NFS and volume.nfs is not None:
        return {"type": "nfs", "detail": f"{volume.nfs.server}:{volume.nfs.path}"}
    return None


async def _probe_prometheus_storage_statuses(
    cluster_id: str,
    volumes: list[StorageVolume],
    *,
    check_ksm_presence: bool = False,
) -> tuple[bool, bool, dict[str, dict], set[str], bool]:
    """Query KSM PVC/PV metrics via Prometheus when K8s reads are forbidden.

    Returns ``(prom_reachable, ksm_present, statuses, found_pvs,
    pv_metric_present)``. ``pv_metric_present`` is positive proof that KSM
    serves ``kube_persistentvolume_info`` at all, so an empty ``found_pvs`` is
    only evidence a specific PV is gone when this is true.
    """
    if not volumes:
        return False, False, {}, set(), False

    from llm_d_lens.monitoring.prometheus import (
        check_prometheus_health,
        create_prometheus_client,
        query_vector,
        resolve_prometheus_endpoint,
    )

    endpoint = await resolve_prometheus_endpoint(cluster_id, allow_port_forward=True)
    if endpoint is None:
        return False, False, {}, set(), False

    async with create_prometheus_client(endpoint, timeout=5.0) as client:
        if not await check_prometheus_health(endpoint, client=client, timeout=3.0):
            return False, False, {}, set(), False

        pvc_names = [(volume.pvc_name or _pvc_name(volume)) for volume in volumes]
        static_pv_names = [
            (volume.pv_name or _pv_name(volume)) for volume in volumes if volume.kind != StorageVolumeKind.DYNAMIC_PVC
        ]
        pvc_re = _prom_regex_for_names(pvc_names)
        if not pvc_re:
            return True, False, {}, set(), False

        stage1_queries = [
            f'kube_persistentvolumeclaim_status_phase{{persistentvolumeclaim=~"{pvc_re}"}} == 1',
            f'kube_persistentvolumeclaim_info{{persistentvolumeclaim=~"{pvc_re}"}}',
            f'kube_persistentvolumeclaim_resource_requests_storage_bytes{{persistentvolumeclaim=~"{pvc_re}"}}',
        ]
        if check_ksm_presence:
            stage1_queries.append("count(kube_persistentvolumeclaim_info) or count(kube_persistentvolume_info)")
            # Separate probe: KSM can serve PVC metrics while the PV collector
            # is disabled, which must not be read as "every PV is gone".
            stage1_queries.append("count(kube_persistentvolume_info)")

        stage1_results = await asyncio.gather(*(query_vector(client, expr) for expr in stage1_queries))
        pvc_phase_rows, pvc_info_rows, pvc_bytes_rows = stage1_results[:3]
        ksm_present = bool(
            (check_ksm_presence and stage1_results[3]) or pvc_phase_rows or pvc_info_rows or pvc_bytes_rows
        )
        pv_metric_present = bool(
            check_ksm_presence and len(stage1_results) > 4 and _vector_count_positive(stage1_results[4])
        )

        pv_name_candidates: set[str] = {name for name in static_pv_names if name}
        pvc_info: dict[tuple[str, str], dict[str, str]] = {}
        for row in pvc_info_rows:
            metric = row.get("metric") or {}
            ns = str(metric.get("namespace") or "")
            name = str(metric.get("persistentvolumeclaim") or "")
            if ns and name:
                pvc_info[(ns, name)] = {
                    "volumename": str(metric.get("volumename") or ""),
                    "storageclass": str(metric.get("storageclass") or ""),
                }
                if metric.get("volumename"):
                    pv_name_candidates.add(str(metric["volumename"]))

        pv_phase_rows: list[dict] = []
        pv_bytes_rows: list[dict] = []
        pv_re = _prom_regex_for_names(pv_name_candidates)
        if pv_re:
            pv_phase_rows, pv_bytes_rows = await asyncio.gather(
                query_vector(client, f'kube_persistentvolume_status_phase{{persistentvolume=~"{pv_re}"}} == 1'),
                query_vector(client, f'kube_persistentvolume_capacity_bytes{{persistentvolume=~"{pv_re}"}}'),
            )

    pvc_phase: dict[tuple[str, str], str] = {}
    for row in pvc_phase_rows:
        metric = row.get("metric") or {}
        ns = str(metric.get("namespace") or "")
        name = str(metric.get("persistentvolumeclaim") or "")
        phase = str(metric.get("phase") or "")
        if ns and name and phase:
            pvc_phase[(ns, name)] = phase

    pvc_bytes: dict[tuple[str, str], str] = {}
    for row in pvc_bytes_rows:
        metric = row.get("metric") or {}
        ns = str(metric.get("namespace") or "")
        name = str(metric.get("persistentvolumeclaim") or "")
        value = (row.get("value") or [None, None])[1]
        formatted = _format_k8s_storage_bytes(value)
        if ns and name and formatted:
            pvc_bytes[(ns, name)] = formatted

    pv_phase: dict[str, str] = {}
    for row in pv_phase_rows:
        metric = row.get("metric") or {}
        name = str(metric.get("persistentvolume") or "")
        phase = str(metric.get("phase") or "")
        if name and phase:
            pv_phase[name] = phase

    pv_bytes: dict[str, str] = {}
    for row in pv_bytes_rows:
        metric = row.get("metric") or {}
        name = str(metric.get("persistentvolume") or "")
        value = (row.get("value") or [None, None])[1]
        formatted = _format_k8s_storage_bytes(value)
        if name and formatted:
            pv_bytes[name] = formatted

    found_pvs = set(pv_phase) | set(pv_bytes)
    if check_ksm_presence and found_pvs:
        ksm_present = True

    statuses: dict[str, dict] = {}
    for volume in volumes:
        home_ns = _pvc_namespace(volume)
        target_pvc = volume.pvc_name or _pvc_name(volume)
        key = (home_ns, target_pvc)
        if key not in pvc_phase and key not in pvc_info and key not in pvc_bytes:
            continue
        info = pvc_info.get(key, {})
        bound_pv_name = info.get("volumename") or ""
        access_modes = (
            [volume.dynamic_pvc.access_mode]
            if volume.kind == StorageVolumeKind.DYNAMIC_PVC and volume.dynamic_pvc is not None
            else ["ReadWriteMany"]
        )
        storage_class = info.get("storageclass") or None if volume.kind == StorageVolumeKind.DYNAMIC_PVC else None
        pv_dict: dict | None = None
        if bound_pv_name and (bound_pv_name in pv_phase or bound_pv_name in pv_bytes):
            pv_dict = {
                "name": bound_pv_name,
                "namespace": None,
                "phase": pv_phase.get(bound_pv_name, "Unknown"),
                "capacity": pv_bytes.get(bound_pv_name) or volume.capacity,
                "accessModes": access_modes,
                "storageClassName": storage_class,
                "volumeMode": "Filesystem",
                "createdAt": None,
                "uid": None,
                "reclaimPolicy": "Retain" if volume.kind != StorageVolumeKind.DYNAMIC_PVC else None,
                "source": _pv_source_from_volume(volume),
            }
        pvc_dict = {
            "name": target_pvc,
            "namespace": home_ns,
            "phase": pvc_phase.get(key, "Unknown"),
            "capacity": pvc_bytes.get(key) or volume.capacity,
            "accessModes": access_modes,
            "storageClassName": storage_class,
            "volumeMode": "Filesystem",
            "createdAt": None,
            "uid": None,
            "volumeName": bound_pv_name or None,
            "persistentVolume": pv_dict,
        }
        statuses[volume.id] = {"persistentVolumeClaims": [pvc_dict], "statusSource": "prometheus"}

    return True, ksm_present, statuses, found_pvs, pv_metric_present


async def _prometheus_storage_resource_statuses(cluster_id: str, volumes: list[StorageVolume]) -> dict[str, dict]:
    _, _, statuses, _, _ = await _probe_prometheus_storage_statuses(cluster_id, volumes)
    return statuses


async def _get_cluster_resource(resource: str, name: str, *, cluster_id: str) -> dict[str, Any] | None:
    """Best-effort single cluster-scoped object read (``kubectl get <resource> <name>``).

    Used when the edit identity cannot list PersistentVolumes: a get on the
    bound PV name is often allowed even when the cluster-wide list is forbidden.
    """
    try:
        result = await scoped_runner(cluster_id).run(["kubectl", "get", resource, name, "-o", "json"], timeout=15)
    except (StoragePermissionError, StorageUnauthorizedError, FileNotFoundError, TimeoutError, OSError):
        return None
    except Exception:  # noqa: BLE001 - a single read is best-effort
        return None
    if not getattr(result, "ok", False):
        return None
    try:
        payload = json.loads(getattr(result, "stdout", "") or "{}")
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


async def storage_resource_statuses(volumes: list[StorageVolume]) -> dict[str, dict]:
    """Return live PVC status (with its bound PV nested inline) per Storage volume.

    Only the volume's *own* PVC/PV are surfaced here: PVCs are filtered down
    to the volume's home namespace (``_pvc_namespace``) and PVs exclude the
    ``prism.ai/storage-mount-namespace``-labelled satellites created per
    deployment namespace by ``ensure_mount_in_namespace``. Those satellites
    bind a same-named-but-different-namespace PVC and are not part of what
    Storage itself manages, so listing them here would misleadingly suggest
    they back the single PVC shown for this volume.
    """
    home_namespace_by_id = {volume.id: _pvc_namespace(volume) for volume in volumes}
    pvc_name_by_id = {volume.id: _pvc_name(volume) for volume in volumes}
    pv_name_by_id = {volume.id: _pv_name(volume) for volume in volumes}
    statuses = {volume.id: {"persistentVolumeClaims": []} for volume in volumes}
    by_cluster: dict[str, list[StorageVolume]] = {}
    for volume in volumes:
        by_cluster.setdefault(volume.cluster_id, []).append(volume)

    async def collect(cluster_id: str, cluster_volumes: list[StorageVolume]) -> None:
        volume_ids = {volume.id for volume in cluster_volumes}
        # One model resolves live objects to a volume: the volume id plus every
        # accepted owner alias, or the recorded PVC/PV name when the retained
        # object has no Lens label (adopted from an administrator-prepared set).
        owner_to_volume: dict[str, str] = {}
        for volume in cluster_volumes:
            for owner in _accepted_satellite_owner_ids(volume):
                owner_to_volume[owner] = volume.id
        pv_name_to_volume = {pv_name_by_id[volume.id]: volume.id for volume in cluster_volumes}
        pvc_name_to_volume = {
            (home_namespace_by_id[volume.id], pvc_name_by_id[volume.id]): volume.id for volume in cluster_volumes
        }

        def resolve_volume(item: Mapping[str, Any], *, kind: str) -> str | None:
            metadata = item.get("metadata") or {}
            label = str((metadata.get("labels") or {}).get("prism.ai/storage-volume-id") or "")
            if label:
                return owner_to_volume.get(label)
            if kind == "pv":
                return pv_name_to_volume.get(str(metadata.get("name") or ""))
            return pvc_name_to_volume.get((str(metadata.get("namespace") or ""), str(metadata.get("name") or "")))

        distinct_namespaces = sorted({home_namespace_by_id[vid] for vid in volume_ids if home_namespace_by_id[vid]})
        pv_task = _list_cluster_resources_strict(
            "persistentvolumes",
            selector="prism.ai/storage-volume-id,!prism.ai/storage-mount-namespace",
            cluster_id=cluster_id,
        )
        pvc_tasks = [
            _list_cluster_resources_strict(
                "persistentvolumeclaims",
                namespace=ns,
                cluster_id=cluster_id,
            )
            for ns in distinct_namespaces
        ]
        pv_res, *pvc_results = await asyncio.gather(pv_task, *pvc_tasks, return_exceptions=True)
        if isinstance(pv_res, StorageUnauthorizedError) or any(
            isinstance(res, StorageUnauthorizedError) for res in pvc_results
        ):
            logger.warning("event=storage_resource_statuses_unauthorized cluster_id=%s", cluster_id)
            return

        pv_forbidden = isinstance(pv_res, StoragePermissionError)
        if isinstance(pv_res, BaseException) and not pv_forbidden:
            return

        pvs: list[dict[str, Any]] = pv_res if isinstance(pv_res, list) else []
        pvcs: list[dict[str, Any]] = []
        forbidden_namespaces: set[str] = set()
        for ns, res in zip(distinct_namespaces, pvc_results, strict=True):
            if isinstance(res, StoragePermissionError):
                forbidden_namespaces.add(ns)
            elif isinstance(res, list):
                pvcs.extend(res)
        # ``prism.ai/storage-mount-namespace`` is excluded by the PV selector;
        # keep the client-side guard for clusters that ignore selectors.
        pvs = [
            item
            for item in pvs
            if not ((item.get("metadata") or {}).get("labels") or {}).get("prism.ai/storage-mount-namespace")
        ]

        pvs_by_volume: dict[str, list[dict]] = {}
        labeled_pv_names: set[str] = set()
        for item in pvs:
            labeled_pv_names.add(str((item.get("metadata") or {}).get("name") or ""))
            volume_id = resolve_volume(item, kind="pv")
            if volume_id is not None and volume_id in volume_ids:
                pvs_by_volume.setdefault(volume_id, []).append(_resource_status(item))

        for item in pvcs:
            volume_id = resolve_volume(item, kind="pvc")
            if volume_id is None or volume_id not in volume_ids:
                continue
            namespace = (item.get("metadata") or {}).get("namespace")
            if namespace != home_namespace_by_id.get(volume_id):
                continue
            pvc_status = _resource_status(item)
            bound_pv = next(
                (pv for pv in pvs_by_volume.get(volume_id, []) if pv["name"] == pvc_status.get("volumeName")),
                None,
            )
            pvc_status["persistentVolume"] = bound_pv
            statuses[volume_id]["persistentVolumeClaims"].append(pvc_status)

        # Unlabelled adopted pairs are never in the label-selected PV list, and
        # a namespace-scoped identity cannot list PVs at all. Fetch only the
        # named PV (its recorded name or the claim's volumeName) in those cases.
        for volume in cluster_volumes:
            if volume.id in pvs_by_volume and not pv_forbidden:
                continue
            claims = statuses[volume.id]["persistentVolumeClaims"]
            pv_name = str(volume.pv_name or (claims[0].get("volumeName") if claims else "") or "")
            if not pv_name or pv_name in labeled_pv_names:
                continue
            pv_item = await _get_cluster_resource("pv", pv_name, cluster_id=cluster_id)
            if pv_item is None:
                continue
            pvs_by_volume.setdefault(volume.id, []).append(_resource_status(pv_item))
            if claims and claims[0].get("persistentVolume") is None:
                claims[0]["persistentVolume"] = _resource_status(pv_item)

        needs_prom_fallback: list[StorageVolume] = []
        for volume in cluster_volumes:
            ns = home_namespace_by_id[volume.id]
            pvc_denied = ns in forbidden_namespaces
            claims = statuses[volume.id]["persistentVolumeClaims"]
            if (pvc_denied or pv_forbidden) and (
                not claims or (pv_forbidden and claims[0].get("persistentVolume") is None)
            ):
                needs_prom_fallback.append(volume)

        if needs_prom_fallback:
            try:
                prom_statuses = await _prometheus_storage_resource_statuses(cluster_id, needs_prom_fallback)
            except Exception:
                logger.debug(
                    "event=storage_resource_statuses_prom_fallback_failed cluster_id=%s",
                    cluster_id,
                    exc_info=True,
                )
                prom_statuses = {}
            for volume in needs_prom_fallback:
                prom_entry = prom_statuses.get(volume.id)
                prom_claims = (prom_entry or {}).get("persistentVolumeClaims") or []
                if prom_claims:
                    if not statuses[volume.id]["persistentVolumeClaims"]:
                        statuses[volume.id] = prom_entry  # type: ignore[assignment]
                    else:
                        prom_pv = prom_claims[0].get("persistentVolume")
                        if prom_pv is not None:
                            statuses[volume.id]["persistentVolumeClaims"][0]["persistentVolume"] = prom_pv
                            statuses[volume.id]["statusSource"] = "prometheus"
                        elif pv_forbidden:
                            statuses[volume.id]["statusSource"] = "unverified"
                elif not statuses[volume.id]["persistentVolumeClaims"]:
                    statuses[volume.id] = {"persistentVolumeClaims": [], "statusSource": "unverified"}
                elif pv_forbidden and statuses[volume.id]["persistentVolumeClaims"][0].get("persistentVolume") is None:
                    statuses[volume.id]["statusSource"] = "unverified"

    await asyncio.gather(*(collect(cluster_id, cluster_volumes) for cluster_id, cluster_volumes in by_cluster.items()))
    return statuses


def _satellite_pv_name(volume: StorageVolume, *, namespace: str) -> str:
    # PVs are cluster-scoped, so the target namespace must be baked into the
    # name to avoid colliding with satellites created for other namespaces
    # (or with the volume's own PV, see ``_pv_name``). Derive from the volume's
    # recorded PVC name so an adopted volume's satellite PV, satellite PVC and
    # rendered claimName all agree.
    return f"{_pvc_name(volume)}-mnt-{namespace}"[:253].rstrip("-")


def volume_source_unknown(volume: StorageVolume) -> bool:
    """Whether an adopted volume has no readable hostPath/NFS source spec."""
    return (volume.kind == StorageVolumeKind.LOCAL_DISK and volume.local_disk is None) or (
        volume.kind == StorageVolumeKind.NFS and volume.nfs is None
    )


def _unknown_volume_source_error(volume: StorageVolume) -> StorageVolumeProvisionError:
    return StorageVolumeProvisionError(
        f"storage volume {volume.id} reuses the retained claim {volume.pvc_name!r}, but its "
        "PersistentVolume source (hostPath or NFS server/path) is unknown with this kubeconfig. "
        "Provide the source on the adopted volume, or ask an Orchestration administrator to create "
        "the namespace-local satellite."
    )


def _satellite_pv_manifest(volume: StorageVolume, *, namespace: str, cluster_id: str | None = None) -> dict:
    """A second static PV pointing at the exact same hostPath/nfs location as
    the volume's own PV, bound (via ``claimRef``) to a same-named PVC created
    in ``namespace``. See ``ensure_mount_in_namespace`` for why this is
    needed and why it's only safe for ``local-disk``/``nfs`` volumes.
    """
    if volume.kind == StorageVolumeKind.LOCAL_DISK:
        if volume.local_disk is None:
            raise _unknown_volume_source_error(volume)
        spec: dict = {"hostPath": {"path": volume.local_disk.host_path, "type": "DirectoryOrCreate"}}
    else:
        if volume.kind != StorageVolumeKind.NFS or volume.nfs is None:
            raise _unknown_volume_source_error(volume)
        spec = {"nfs": {"server": volume.nfs.server, "path": volume.nfs.path}}
    spec.update(
        {
            "capacity": {"storage": volume.capacity},
            "accessModes": ["ReadWriteMany"],
            "persistentVolumeReclaimPolicy": "Retain",
            "storageClassName": "",
            "claimRef": {"namespace": namespace, "name": _pvc_name(volume)},
        }
    )
    labels = {"prism.ai/storage-volume-id": volume.id, "prism.ai/storage-mount-namespace": namespace}
    if cluster_id:
        labels["lens.llm-d.ai/cluster"] = str(cluster_id)
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolume",
        "metadata": {
            "name": _satellite_pv_name(volume, namespace=namespace),
            "labels": labels,
        },
        "spec": spec,
    }


def _satellite_pvc_manifest(volume: StorageVolume, *, namespace: str, cluster_id: str | None = None) -> dict:
    labels = {"prism.ai/storage-volume-id": volume.id, "prism.ai/storage-mount-namespace": namespace}
    if cluster_id:
        labels["lens.llm-d.ai/cluster"] = str(cluster_id)
    metadata: dict[str, Any] = {
        "name": _pvc_name(volume),
        "namespace": namespace,
        "labels": labels,
    }
    annotations = storage_source_annotations(volume)
    if annotations:
        metadata["annotations"] = annotations
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": metadata,
        "spec": {
            "accessModes": ["ReadWriteMany"],
            "resources": {"requests": {"storage": volume.capacity}},
            "storageClassName": "",
            "volumeName": _satellite_pv_name(volume, namespace=namespace),
        },
    }


def pool_namespaces_for_cluster(cluster_id: str | None) -> list[str]:
    """Existing deployment-pool namespaces known to this cluster's pool registry."""
    if not cluster_id:
        return []
    try:
        from llm_d_lens.db.dao.cluster import DeploymentNamespaceDao  # noqa: PLC0415

        entries = DeploymentNamespaceDao().list(cluster_id)
    except Exception:  # noqa: BLE001 - satellite pre-creation is best-effort
        return []
    return [str(entry.namespace) for entry in entries if entry.exists and entry.namespace]


def satellite_manifests_for_namespaces(
    volume: StorageVolume,
    namespaces: Iterable[str],
    *,
    cluster_id: str | None = None,
) -> list[dict]:
    """Satellite PV/PVC manifests for one static Lens storage volume.

    Only ``local-disk``/``nfs`` volumes with a known source are mirrorable into
    another namespace. An adopted volume whose PV source is unreadable has no
    manifest to render, so the caller must skip it with a warning.
    """
    if volume.kind not in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
        return []
    if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
        return []
    if volume_source_unknown(volume):
        return []
    manifests: list[dict] = []
    seen: set[str] = set()
    for namespace in namespaces:
        target = str(namespace or "").strip()
        if not target or target in seen:
            continue
        seen.add(target)
        manifests.append(_satellite_pv_manifest(volume, namespace=target, cluster_id=cluster_id))
        manifests.append(_satellite_pvc_manifest(volume, namespace=target, cluster_id=cluster_id))
    return manifests


def model_cache_volumes_for_cluster(cluster_id: str) -> list[StorageVolume]:
    """Ready static model-cache volumes registered for one cluster."""
    try:
        volumes = default_store().list()
    except Exception:  # noqa: BLE001 - a DB-less unit test has no volumes
        return []
    return [
        volume
        for volume in volumes
        if volume.cluster_id == cluster_id
        and volume.status == StorageVolumeStatus.READY
        and volume.kind in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS)
        and StorageVolumePurpose.MODEL_CACHE in volume.purposes
    ]


async def _satellite_pvc_bound_to_expected_pv(
    volume: StorageVolume,
    *,
    namespace: str,
    cluster_id: str,
    runner: Any = None,
) -> bool:
    """Whether ``namespace`` already has the satellite PVC Bound to its expected PV.

    An edit identity may not read the cluster-scoped PersistentVolume, so this
    check only reads the namespaced claim. A claim that is Bound to a different
    PV is not skipped: ``reconcile_satellite_volume`` must repair or reject it.
    """
    active = runner or scoped_runner(cluster_id)
    expected_pv = _satellite_pv_name(volume, namespace=namespace)
    try:
        existing = await _get_cluster_object(
            active,
            [
                "kubectl",
                "get",
                "pvc",
                _pvc_name(volume),
                "--namespace",
                namespace,
                "--ignore-not-found=true",
                "-o",
                "json",
            ],
        )
    except (StoragePermissionError, StorageUnauthorizedError, StorageVolumeProvisionError):
        return False
    if not existing:
        return False
    phase = str((existing.get("status") or {}).get("phase") or "")
    bound_pv = str((existing.get("spec") or {}).get("volumeName") or "")
    return phase == "Bound" and bound_pv == expected_pv


async def precreate_satellites(
    volume: StorageVolume,
    *,
    cluster_id: str,
    namespaces: Iterable[str] | None = None,
    best_effort: bool = True,
) -> list[str]:
    """Apply satellite PV/PVCs for every target pool namespace; returns the namespaces applied.

    A volume with an unknown PV source is skipped with a warning (its
    deployment-time mount still fails with the explicit source-unknown error).
    Best-effort failures never fail the volume registration; the deploy-time
    administrator bootstrap remains the fallback.
    """
    if volume.kind not in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
        return []
    if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
        return []
    if volume_source_unknown(volume):
        logger.warning(
            "Skipping satellite pre-creation for storage volume %s: its PersistentVolume source is unknown",
            volume.id,
        )
        return []
    targets = [
        str(namespace)
        for namespace in (namespaces if namespaces is not None else pool_namespaces_for_cluster(cluster_id))
    ]
    applied: list[str] = []
    forbidden: list[str] = []
    for target in targets:
        if not target:
            continue
        manifests = satellite_manifests_for_namespaces(volume, [target], cluster_id=cluster_id)
        if not manifests:
            continue
        if await _satellite_pvc_bound_to_expected_pv(volume, namespace=target, cluster_id=cluster_id):
            # Already provisioned: applying again is unnecessary and an edit
            # identity cannot read the cluster-scoped PV that reconcile needs.
            continue
        try:
            # Recover a Released satellite PV / stale claimRef / mismatched
            # Lens-owned PV before applying, exactly like the deploy bootstrap.
            await reconcile_satellite_volume(
                volume,
                namespace=target,
                cluster_id=cluster_id,
            )
            await _kubectl_apply_list(manifests, cluster_id=cluster_id)
        except StorageUnauthorizedError as error:
            if not best_effort:
                raise
            logger.warning(
                "Could not pre-create satellites in %s for storage volume %s: %s",
                target,
                volume.id,
                error,
            )
            continue
        except StoragePermissionError:
            if not best_effort:
                raise
            forbidden.append(target)
            continue
        except (
            StorageVolumeProvisionError,
            FileNotFoundError,
            TimeoutError,
            OSError,
        ) as error:
            if not best_effort:
                raise
            # A missing/terminating namespace (or a namespace this identity
            # cannot write) is skipped; the deploy-time fallback handles it.
            logger.warning(
                "Could not pre-create satellites in %s for storage volume %s: %s",
                target,
                volume.id,
                error,
            )
            continue
        applied.append(target)
    if forbidden:
        logger.warning(
            "Skipped satellite pre-creation in %d namespace(s) for storage volume %s: this kubeconfig "
            "cannot read the cluster-scoped PersistentVolumes (Forbidden); the deployment bootstrap "
            "applies the satellites when needed.",
            len(forbidden),
            volume.id,
        )
    invalidate_satellite_readiness_cache(cluster_id)
    return applied


_SAT_READINESS_TTL_SECONDS = 10.0
_SAT_READINESS_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
_SAT_READINESS_CLUSTER_CONCURRENCY = 4
_SAT_READINESS_NAMESPACE_CONCURRENCY = 8


def invalidate_satellite_readiness_cache(cluster_id: str | None = None) -> None:
    """Drop the short satellite-readiness cache (all clusters, or one)."""
    if cluster_id is None:
        _SAT_READINESS_CACHE.clear()
    else:
        _SAT_READINESS_CACHE.pop(cluster_id, None)


def _accepted_satellite_owner_ids(
    volume: StorageVolume,
    store: StorageVolumeStore | None = None,
) -> set[str]:
    """The volume id plus only the aliases recorded for this volume.

    An id still owned by another live volume is never accepted, even when it was
    recorded as an alias here (for example after a manual re-registration).
    """
    accepted = {volume.id, *_storage_owner_aliases(volume.cluster_id, volume.id)}
    live_ids, _live_pv_names, _live_pvc_keys = _live_volume_exclusions(volume, store)
    accepted -= live_ids
    accepted.add(volume.id)
    return accepted


def _count_ready_satellites(
    items: Sequence[Mapping[str, Any]],
    *,
    pool: set[str],
    alias_to_volume: Mapping[str, str],
) -> dict[str, int]:
    ready_by_id: dict[str, int] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        metadata = item.get("metadata") or {}
        if str(metadata.get("namespace") or "") not in pool:
            continue
        owner = str((metadata.get("labels") or {}).get("prism.ai/storage-volume-id") or "")
        volume_id = alias_to_volume.get(owner)
        if volume_id and str((item.get("status") or {}).get("phase") or "") == "Bound":
            ready_by_id[volume_id] = ready_by_id.get(volume_id, 0) + 1
    return ready_by_id


async def _readiness_for_cluster(cluster_id: str, volumes: Sequence[StorageVolume]) -> dict[str, dict[str, Any]]:
    pool = set(pool_namespaces_for_cluster(cluster_id))
    if not pool:
        return {}
    alias_to_volume: dict[str, str] = {}
    for volume in volumes:
        for owner in _accepted_satellite_owner_ids(volume):
            alias_to_volume[owner] = volume.id
    selector = "prism.ai/storage-volume-id"
    try:
        items = await _list_cluster_resources_strict(
            "persistentvolumeclaims",
            cluster_id=cluster_id,
            all_namespaces=True,
            selector=selector,
        )
    except StorageUnauthorizedError:
        raise
    except Exception as error:  # noqa: BLE001 - fall back to namespace-scoped reads
        logger.debug("Cluster-wide satellite readiness list failed for %s: %s", cluster_id, error)
        semaphore = asyncio.Semaphore(_SAT_READINESS_NAMESPACE_CONCURRENCY)

        async def _one(namespace: str):
            async with semaphore:
                try:
                    return await _list_cluster_resources_strict(
                        "persistentvolumeclaims",
                        cluster_id=cluster_id,
                        namespace=namespace,
                        selector=selector,
                    )
                except StorageUnauthorizedError:
                    raise
                except Exception:  # noqa: BLE001 - an unreadable namespace stays unknown
                    return []

        results = await asyncio.gather(*(_one(namespace) for namespace in sorted(pool)))
        items = [item for group in results for item in group]
    ready_by_id = _count_ready_satellites(items, pool=pool, alias_to_volume=alias_to_volume)
    return {
        volume.id: {"ready": min(ready_by_id.get(volume.id, 0), len(pool)), "total": len(pool)} for volume in volumes
    }


async def satellite_readiness(volumes: Sequence[StorageVolume]) -> dict[str, dict[str, Any]]:
    """Best-effort Bound/total satellite counts per model-cache volume.

    Probes at most a few clusters concurrently and caches each cluster's answer
    briefly (invalidated on create/delete/pool mutations). A kubeconfig that
    cannot list PVCs across namespaces falls back to bounded per-namespace
    reads over the pool namespaces.
    """
    by_cluster: dict[str, list[StorageVolume]] = {}
    for volume in volumes:
        if volume.kind not in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
            continue
        if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
            continue
        if volume_source_unknown(volume):
            continue
        by_cluster.setdefault(volume.cluster_id, []).append(volume)
    if not by_cluster:
        return {}
    clusters = sorted(by_cluster)
    now = time.monotonic()
    results: dict[str, dict[str, dict[str, Any]]] = {}
    pending: list[str] = []
    for cluster_id in clusters:
        cached = _SAT_READINESS_CACHE.get(cluster_id)
        if cached is not None and now - cached[0] <= _SAT_READINESS_TTL_SECONDS:
            results[cluster_id] = cached[1]
        else:
            pending.append(cluster_id)
    if pending:
        semaphore = asyncio.Semaphore(_SAT_READINESS_CLUSTER_CONCURRENCY)

        async def _probe(cluster_id: str):
            async with semaphore:
                return cluster_id, await _readiness_for_cluster(cluster_id, by_cluster[cluster_id])

        probed = await asyncio.gather(*(_probe(cluster_id) for cluster_id in pending), return_exceptions=True)
        for outcome in probed:
            if isinstance(outcome, BaseException):
                if isinstance(outcome, StorageUnauthorizedError):
                    raise outcome
                logger.debug("Satellite readiness probe failed: %s", outcome)
                continue
            cluster_id, readiness = outcome
            _SAT_READINESS_CACHE[cluster_id] = (now, readiness)
            results[cluster_id] = readiness
    merged: dict[str, dict[str, Any]] = {}
    for readiness in results.values():
        merged.update(readiness)
    return merged


_QUANTITY_UNIT_BYTES = {
    "Ki": 1024,
    "Mi": 1024**2,
    "Gi": 1024**3,
    "Ti": 1024**4,
    "Pi": 1024**5,
    "Ei": 1024**6,
}


def _quantity_bytes(value: Any) -> int | None:
    """Parse a Kubernetes binary-suffix quantity (``200Gi``, ``102400Mi``) into bytes."""
    match = re.fullmatch(r"(\d+)(Ki|Mi|Gi|Ti|Pi|Ei)?", str(value or "").strip())
    if not match:
        return None
    return int(match.group(1)) * _QUANTITY_UNIT_BYTES.get(match.group(2) or "", 1)


def _canonical_quantity(value: Any) -> str:
    """Return the canonical form Kubernetes stores for the quantity (bash parity)."""
    raw = str(value or "").strip()
    total = _quantity_bytes(raw)
    if total is None:
        return raw
    for unit in ("Ei", "Pi", "Ti", "Gi", "Mi", "Ki"):
        factor = _QUANTITY_UNIT_BYTES[unit]
        if total and total % factor == 0:
            return f"{total // factor}{unit}"
    return str(total)


def _quantities_equal(left: Any, right: Any) -> bool:
    if str(left or "") == str(right or ""):
        return True
    left_bytes = _quantity_bytes(left)
    right_bytes = _quantity_bytes(right)
    return left_bytes is not None and right_bytes is not None and left_bytes == right_bytes


def _satellite_spec_matches(existing: Mapping[str, Any], desired: Mapping[str, Any]) -> bool:
    """Whether an existing satellite PV still points at the desired source/size/access mode.

    Real PVs omit empty optional fields (``storageClassName``), and the API
    server canonicalizes quantities and may reorder access modes, so compare
    normalized values instead of the raw manifest strings.
    """
    existing_spec = existing.get("spec") or {}
    desired_spec = desired.get("spec") or {}
    if not _quantities_equal(
        (existing_spec.get("capacity") or {}).get("storage"),
        (desired_spec.get("capacity") or {}).get("storage"),
    ):
        return False
    if sorted(existing_spec.get("accessModes") or []) != sorted(desired_spec.get("accessModes") or []):
        return False
    if (existing_spec.get("storageClassName") or "") != (desired_spec.get("storageClassName") or ""):
        return False
    if existing_spec.get("persistentVolumeReclaimPolicy") != desired_spec.get("persistentVolumeReclaimPolicy"):
        return False
    if "nfs" in desired_spec:
        existing_nfs = existing_spec.get("nfs") or {}
        desired_nfs = desired_spec["nfs"]
        return existing_nfs.get("server") == desired_nfs.get("server") and existing_nfs.get("path") == desired_nfs.get(
            "path"
        )
    if "hostPath" in desired_spec:
        return (existing_spec.get("hostPath") or {}).get("path") == desired_spec["hostPath"].get("path")
    return False


def _pv_source_matches_volume(volume: StorageVolume, spec: Mapping[str, Any] | None) -> bool:
    """Whether a live PV spec still points at the volume's recorded source."""
    if not isinstance(spec, Mapping):
        return False
    if volume.kind == StorageVolumeKind.LOCAL_DISK:
        if volume.local_disk is None:
            return False
        return str((spec.get("hostPath") or {}).get("path") or "") == str(volume.local_disk.host_path)
    if volume.kind == StorageVolumeKind.NFS:
        if volume.nfs is None:
            return False
        nfs = spec.get("nfs") or {}
        return str(nfs.get("server") or "") == str(volume.nfs.server) and str(nfs.get("path") or "") == str(
            volume.nfs.path
        )
    return False


async def _home_pv_source_matches(volume: StorageVolume, *, runner: Any) -> bool:
    """Read the home PVC's PV and confirm it points at the recorded source.

    Lens never creates or resets a satellite from a source it cannot verify
    against the real home PersistentVolume (for example an annotation written
    by an edit identity).
    """
    if volume.kind not in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
        return False
    pvc_name = volume.pvc_name or _pvc_name(volume)
    namespace = pvc_namespace(volume)
    try:
        pvc_result = await runner.run(
            ["kubectl", "get", "pvc", pvc_name, "--namespace", namespace, "-o", "json"],
            timeout=15,
        )
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not getattr(pvc_result, "ok", False):
        return False
    try:
        pvc_payload = json.loads(pvc_result.stdout or "{}")
    except (TypeError, ValueError):
        return False
    pv_name = str(((pvc_payload or {}).get("spec") or {}).get("volumeName") or "").strip()
    if not pv_name:
        return False
    try:
        pv_result = await runner.run(["kubectl", "get", "pv", pv_name, "-o", "json"], timeout=15)
    except (FileNotFoundError, TimeoutError, OSError):
        return False
    if not getattr(pv_result, "ok", False):
        return False
    try:
        pv_payload = json.loads(pv_result.stdout or "{}")
    except (TypeError, ValueError):
        return False
    return _pv_source_matches_volume(volume, (pv_payload or {}).get("spec"))


async def _get_cluster_object(runner: Any, argv: Sequence[str]) -> dict[str, Any] | None:
    result = await runner.run(list(argv), timeout=15)
    if not result.ok:
        detail = (result.stderr or result.stdout or "").strip()
        if _is_unauthorized_error_text(detail):
            raise StorageUnauthorizedError(_redact_storage_error(detail))
        if _is_forbidden_error_text(detail):
            raise StoragePermissionError(_redact_storage_error(detail))
        raise StorageVolumeProvisionError(_redact_storage_error(detail or "kubectl get failed"))
    text = (result.stdout or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except ValueError as error:
        raise StorageVolumeProvisionError("Kubernetes returned invalid JSON") from error
    return payload if isinstance(payload, dict) else None


async def satellite_storage_status(
    volume: StorageVolume,
    *,
    namespace: str,
    cluster_id: str,
    runner: Any = None,
) -> dict[str, Any]:
    """Inspect the satellite PV/PVC and explain whether it can bind or needs a reset.

    The PV is Lens-owned only when it carries this volume's
    ``prism.ai/storage-volume-id`` label. A Released PV (or one whose claimRef
    UID no longer matches the live PVC) is the pool-reuse failure mode: the
    claimRef must be cleared before Kubernetes can bind the new PVC.

    An already-Bound satellite PVC is accepted without reading the PV or its
    source: a reused namespace may keep its satellite while the adopted PV's
    source stays unreadable to the edit identity. An unbound satellite for an
    adopted volume whose source is unknown is reported (``sourceUnknown``) with
    a clear reason instead of raising.
    """
    active = runner or scoped_runner(cluster_id)
    pv_name = _satellite_pv_name(volume, namespace=namespace)
    pvc_name = _pvc_name(volume)
    source_unknown = volume_source_unknown(volume)
    pv_forbidden = False
    pvc_forbidden = False
    try:
        existing_pvc = await _get_cluster_object(
            active,
            ["kubectl", "get", "pvc", pvc_name, "--namespace", namespace, "--ignore-not-found=true", "-o", "json"],
        )
    except StoragePermissionError:
        existing_pvc = None
        pvc_forbidden = True
    pvc_phase = str((existing_pvc or {}).get("status", {}).get("phase") or "") or None
    pvc_volume_name = str(((existing_pvc or {}).get("spec") or {}).get("volumeName") or "") or None
    if pvc_phase == "Bound":
        # The satellite exists and is usable; the (possibly unreadable) PV source
        # is irrelevant for mounting it.
        return {
            "pvName": pv_name,
            "pvcName": pvc_name,
            "pvPhase": None,
            "pvcPhase": pvc_phase,
            "pvcBound": True,
            "pvcExists": True,
            "pvcNeedsRecreate": False,
            "pvNeedsReset": False,
            "pvExists": True,
            "pvNeedsClaimClear": False,
            "pvSpecMatches": True,
            "foreign": False,
            "pvForbidden": False,
            "pvcForbidden": pvc_forbidden,
            "sourceUnknown": source_unknown,
            "reason": None,
        }
    if source_unknown:
        return {
            "pvName": pv_name,
            "pvcName": pvc_name,
            "pvPhase": None,
            "pvcPhase": pvc_phase,
            "pvcBound": False,
            "pvcExists": existing_pvc is not None,
            "pvcNeedsRecreate": False,
            "pvNeedsReset": False,
            "pvExists": False,
            "pvNeedsClaimClear": False,
            "pvSpecMatches": True,
            "foreign": False,
            "pvForbidden": False,
            "pvcForbidden": pvc_forbidden,
            "sourceUnknown": True,
            "reason": str(_unknown_volume_source_error(volume)),
        }
    desired_pv = _satellite_pv_manifest(volume, namespace=namespace)
    try:
        existing_pv = await _get_cluster_object(
            active, ["kubectl", "get", "pv", pv_name, "--ignore-not-found=true", "-o", "json"]
        )
    except StoragePermissionError:
        existing_pv = None
        pv_forbidden = True
    pv_phase = str((existing_pv or {}).get("status", {}).get("phase") or "") or None
    pvc_uid = str(((existing_pvc or {}).get("metadata") or {}).get("uid") or "") or None
    claim_ref = ((existing_pv or {}).get("spec") or {}).get("claimRef") or {}
    claim_uid = str(claim_ref.get("uid") or "") or None
    pv_labels = ((existing_pv or {}).get("metadata") or {}).get("labels") or {}
    pvc_labels = ((existing_pvc or {}).get("metadata") or {}).get("labels") or {}
    foreign = False
    spec_matches = True
    needs_reset = False
    claim_needs_clear = False
    reason: str | None = None
    # A reused/adopted namespace may still carry satellites labelled with the
    # retained volume's prior id (recorded here as an owner alias).
    accepted_owner_ids = _accepted_satellite_owner_ids(volume)
    if existing_pv is not None and pv_labels.get("prism.ai/storage-volume-id") not in accepted_owner_ids:
        foreign = True
        reason = (
            f"PersistentVolume {pv_name} exists but is not labelled as Lens storage volume {volume.id}; "
            "refusing to modify it."
        )
    elif existing_pvc is not None and pvc_labels.get("prism.ai/storage-volume-id") not in accepted_owner_ids:
        foreign = True
        reason = (
            f"PersistentVolumeClaim {namespace}/{pvc_name} exists but is not labelled as Lens storage volume "
            f"{volume.id}; refusing to modify it."
        )
    elif existing_pv is not None:
        spec_matches = _satellite_spec_matches(existing_pv, desired_pv)
        if not spec_matches:
            needs_reset = True
            reason = (
                f"Satellite PersistentVolume {pv_name} no longer matches the requested source/capacity/access "
                "mode; Lens will delete and recreate it."
            )
        else:
            stale_claim = (
                pv_phase == "Released"
                or bool(claim_uid and pvc_uid and claim_uid != pvc_uid)
                or bool(claim_uid and not pvc_uid)
            )
            if stale_claim:
                needs_reset = True
                claim_needs_clear = True
                reason = (
                    f"Satellite PersistentVolume {pv_name} is {pv_phase or 'stale'} and its claimRef "
                    f"UID {claim_uid or '<none>'} does not match the live PVC UID {pvc_uid or '<missing>'}; "
                    "it must be reset before the PVC can bind."
                )
    pvc_bound = pvc_phase == "Bound" and pvc_volume_name == pv_name
    pvc_needs_recreate = False
    if existing_pvc is not None and not foreign:
        if pvc_volume_name and pvc_volume_name != pv_name:
            pvc_needs_recreate = True
            needs_reset = True
            reason = (
                f"PersistentVolumeClaim {namespace}/{pvc_name} points at {pvc_volume_name}, not {pv_name}; "
                "Lens will recreate it."
            )
        elif pvc_phase == "Lost":
            pvc_needs_recreate = True
            needs_reset = True
            reason = f"PersistentVolumeClaim {namespace}/{pvc_name} is Lost; Lens will recreate it."
    if pv_forbidden and reason is None:
        reason = (
            f"The kubeconfig cannot read PersistentVolume {pv_name}; the Orchestration administrator bootstrap "
            "script will inspect and reset it if needed."
        )
    if pvc_forbidden and reason is None:
        reason = (
            f"The kubeconfig cannot read PersistentVolumeClaim {namespace}/{pvc_name}; the Orchestration "
            "administrator bootstrap script will inspect and bind it."
        )
    return {
        "pvName": pv_name,
        "pvcName": pvc_name,
        "pvPhase": pv_phase,
        "pvcPhase": pvc_phase,
        "pvcBound": pvc_bound,
        "pvcExists": existing_pvc is not None,
        "pvcNeedsRecreate": pvc_needs_recreate,
        "pvNeedsReset": needs_reset,
        "pvExists": existing_pv is not None,
        "pvNeedsClaimClear": claim_needs_clear,
        "pvSpecMatches": spec_matches,
        "foreign": foreign,
        "pvForbidden": pv_forbidden,
        "pvcForbidden": pvc_forbidden,
        "sourceUnknown": False,
        "reason": reason,
    }


async def reconcile_satellite_volume(
    volume: StorageVolume,
    *,
    namespace: str,
    cluster_id: str,
    runner: Any = None,
) -> dict[str, Any]:
    """Make a reused namespace's satellite PV/PVC bindable again.

    A Released satellite PV keeps the previous deployment's claimRef UID, and
    ``kubectl apply`` alone is a no-op on it, so the new PVC stays Pending
    forever. Clear the stale claimRef when the spec still matches; delete and
    recreate Lens-owned objects when the spec differs. Foreign PVs/PVCs are
    never touched.
    """
    status = await satellite_storage_status(volume, namespace=namespace, cluster_id=cluster_id, runner=runner)
    if status["foreign"]:
        raise StorageVolumeProvisionError(str(status["reason"]))
    if status.get("sourceUnknown") and not status.get("pvcBound"):
        raise _unknown_volume_source_error(volume)
    active = runner or scoped_runner(cluster_id)
    if not status.get("pvcBound") and not await _home_pv_source_matches(volume, runner=active):
        raise StorageVolumeProvisionError(
            f"Refusing to create or reset satellite storage for volume {volume.id}: its home "
            "PersistentVolume is unreadable or does not point at the recorded hostPath/NFS source."
        )
    pv_name = str(status["pvName"])
    pvc_name = str(status["pvcName"])
    pv_exists = bool(status.get("pvExists", True))
    spec_matches = bool(status["pvSpecMatches"])
    if pv_exists and not spec_matches:
        # Recreate both objects from the desired manifests.
        await _delete_satellite_object(active, "pvc", pvc_name, namespace=namespace)
        await _delete_satellite_object(active, "pv", pv_name)
    else:
        if status.get("pvcNeedsRecreate"):
            await _delete_satellite_object(active, "pvc", pvc_name, namespace=namespace)
        if pv_exists and status.get("pvNeedsClaimClear"):
            patch = json.dumps({"spec": {"claimRef": None}})
            result = await active.run(
                ["kubectl", "patch", "pv", pv_name, "--type=merge", "-p", patch],
                timeout=15,
            )
            if not result.ok:
                raise StorageVolumeProvisionError(
                    _redact_storage_error(result.stderr or result.stdout or "kubectl patch pv failed")
                )
    return status


async def _delete_satellite_object(runner: Any, kind: str, name: str, *, namespace: str | None = None) -> None:
    argv = ["kubectl", "delete", kind, name, "--ignore-not-found=true"]
    if namespace:
        argv += ["--namespace", namespace]
    result = await runner.run(argv, timeout=30)
    if not result.ok:
        detail = (result.stderr or result.stdout or "").strip()
        if _is_unauthorized_error_text(detail):
            raise StorageUnauthorizedError(_redact_storage_error(detail))
        if _is_forbidden_error_text(detail):
            raise StoragePermissionError(_redact_storage_error(detail))
        raise StorageVolumeProvisionError(_redact_storage_error(detail or f"kubectl delete {kind}/{name} failed"))


async def ensure_mount_in_namespace(volume: StorageVolume, *, namespace: str, cluster_id: str) -> str:
    """Make ``volume`` mountable by a Pod in ``namespace``; returns the PVC name to use.

    PersistentVolumeClaims are namespace-scoped, but every Deploy provider
    runs each deployment in its own dynamically-created namespace (see
    ``deploy/service.py``'s ``namespace_factory``), which is virtually never
    the cluster's lens namespace (see ``_pvc_namespace``) that the volume's
    own PVC/PV were registered into by Storage. A Pod cannot reference a PVC
    from a different namespace, so
    without this, any Deploy that mounts a Storage volume fails scheduling
    with "persistentvolumeclaim ... not found" (reproduced live on the
    sprocean cluster, 2026-09-04, for an ``nfs`` Model Cache volume).

    For ``local-disk``/``nfs`` volumes the backing storage (a directory
    replicated to every node, or a network share) isn't exclusively owned by
    the original PV, so a second, satellite PV pointing at the exact same
    location is created cheaply and bound to a same-named PVC in the target
    namespace (``_satellite_pv_manifest``/``_satellite_pvc_manifest``). This
    is idempotent: re-deploying to the same namespace re-applies an identical
    manifest. Cleaned up by ``delete_volume_objects`` alongside the volume's
    own PV/PVC (both share the ``prism.ai/storage-volume-id`` label).

    ``dynamic-pvc`` volumes cannot be mirrored this way: the CSI driver
    provisions one real volume exclusively for the original PVC, so a second
    PVC anywhere (even with the same StorageClass) would silently bind to a
    brand-new, empty volume rather than the cached data the user registered
    -- this raises ``StorageVolumeProvisionError`` instead of letting a
    Deploy silently mount an empty cache.
    """
    home_namespace = _pvc_namespace(volume)
    if namespace == home_namespace:
        return volume.pvc_name
    if volume.kind == StorageVolumeKind.DYNAMIC_PVC:
        raise StorageVolumeProvisionError(
            f"storage volume {volume.id} is a dynamic-pvc volume provisioned in namespace "
            f"'{home_namespace}'; it cannot be mounted by a deployment in a different "
            f"namespace ('{namespace}') because each dynamically-provisioned PVC is bound "
            "to its own distinct underlying volume, so a second PVC would be empty."
        )
    await _ensure_namespace(namespace, cluster_id=cluster_id)
    # An already-Bound satellite is usable even when the adopted PV source is
    # unreadable; reconcile raises the clear source-unknown error only when a
    # new satellite would have to be created.
    status = await reconcile_satellite_volume(volume, namespace=namespace, cluster_id=cluster_id)
    if status.get("pvcBound"):
        return volume.pvc_name
    manifests = [
        _satellite_pv_manifest(volume, namespace=namespace, cluster_id=volume.cluster_id),
        _satellite_pvc_manifest(volume, namespace=namespace, cluster_id=volume.cluster_id),
    ]
    await _kubectl_apply_list(manifests, cluster_id=cluster_id)
    await _wait_for_pvc_bound(volume.pvc_name, namespace, cluster_id=cluster_id)
    return volume.pvc_name


def _pv_may_be_deleted_by_name(
    pv: Mapping[str, Any],
    volume: StorageVolume,
    *,
    store: StorageVolumeStore | None = None,
) -> bool:
    """Whether a named PV is still this volume's to delete.

    A PVC-first adoption records ``volumeName`` without ever reading the PV.
    Deleting that name unconditionally could remove another live volume's PV
    or a PV rebound to a different claim, so require the Lens label and a
    claimRef that is absent or points at this volume's home PVC.
    """
    labels = (pv.get("metadata") or {}).get("labels") or {}
    label_id = str(labels.get("prism.ai/storage-volume-id") or "")
    if not label_id:
        return False
    accepted_ids = {volume.id, *_storage_owner_aliases(volume.cluster_id, volume.id)}
    if label_id not in accepted_ids:
        return False
    live_ids, live_pv_names, _live_pvc_keys = _live_volume_exclusions(volume, store)
    if label_id in live_ids:
        return False
    pv_name = str((pv.get("metadata") or {}).get("name") or "")
    if pv_name in live_pv_names:
        return False
    claim_ref = (pv.get("spec") or {}).get("claimRef")
    if claim_ref:
        expected_namespace = pvc_namespace(volume)
        expected_name = volume.pvc_name or _pvc_name(volume)
        if claim_ref.get("namespace") not in (None, "", expected_namespace):
            return False
        if claim_ref.get("name") not in (None, "", expected_name):
            return False
    return True


async def delete_volume_objects(
    volume: StorageVolume,
    *,
    cluster_id: str,
    runner: CommandRunner | None = None,
    store: StorageVolumeStore | None = None,
    keep_kubernetes_objects: bool = False,
) -> None:
    """Delete the Kubernetes objects backing a volume (idempotent, best-effort).

    ``keep_kubernetes_objects`` leaves the PV/PVC (and their data) in place so
    the same Lens-labelled objects can be adopted by a later registration.

    ``reclaimPolicy`` is ``Retain`` (see ``_pv_manifest``) so the underlying
    data is never deleted by this call, only the PVC/PV Kubernetes objects.

    If ``cluster_id`` no longer resolves to a registered cluster (e.g. it was
    deregistered while this volume's record still referenced it, reproduced
    live: deleting a volume after its cluster was removed raised
    ``FileNotFoundError`` from deep in the ``kubectl`` plumbing and surfaced
    as a 500), there is nothing left to clean up remotely -- the volume can
    simply be forgotten so its Storage record doesn't become permanently
    undeletable.
    """
    invalidate_satellite_readiness_cache(cluster_id)
    if keep_kubernetes_objects:
        if volume.adopted_foreign:
            # The retained object is administrator-owned; never annotate it.
            return
        # The record is about to be removed, but the retained PVC keeps its
        # source annotations so a later reuse inspect can recover hostPath/NFS
        # coordinates without reading the cluster-scoped PV.
        try:
            keep_runner = runner or scoped_runner(cluster_id)
        except FileNotFoundError:
            return
        await annotate_retained_pvc_source(volume, runner=keep_runner)
        return
    if runner is None:
        try:
            runner = scoped_runner(cluster_id)
        except FileNotFoundError:
            return
    owner_selector = _accepted_owner_selector(volume, store)
    # Model Cache download/delete Jobs only self-clean after their 1h TTL, so
    # a volume that was ever used for Model Cache can have long-finished Jobs
    # whose (also finished, but not yet garbage-collected) Pods still show up
    # as PVC consumers -- Kubernetes then refuses to let the PVC actually
    # leave "Terminating", making this call hang until every leftover Job ages
    # out on its own (up to 1h). Clear them first so the PVC delete below can
    # complete immediately. Lazy import mirrors ``list_model_cache_refs``
    # above: Storage must not have a module-level dependency on Model Cache.
    from llm_d_lens.model_cache.jobs import delete_jobs_for_volume

    await delete_jobs_for_volume(volume, cluster_id=cluster_id, runner=runner)
    if volume.pvc_name:
        # Selector (not just the volume's own namespace/name) so this also
        # removes any per-namespace satellite PVCs created by
        # ``ensure_mount_in_namespace`` for cross-namespace Deploy mounts.
        pvc_result = await runner.run(
            [
                "kubectl",
                "delete",
                "pvc",
                "--all-namespaces",
                "--ignore-not-found=true",
                "--selector",
                owner_selector,
            ],
            timeout=30,
        )
        if not pvc_result.ok:
            detail = (pvc_result.stderr or pvc_result.stdout or "").strip()
            if _is_unauthorized_error_text(detail):
                raise StorageUnauthorizedError(_redact_storage_error(detail))
            if _is_forbidden_error_text(detail):
                ns_result = await runner.run(
                    [
                        "kubectl",
                        "delete",
                        "pvc",
                        "--namespace",
                        _pvc_namespace(volume),
                        "--ignore-not-found=true",
                        "--selector",
                        owner_selector,
                    ],
                    timeout=30,
                )
                if not ns_result.ok:
                    ns_detail = (ns_result.stderr or ns_result.stdout or "").strip()
                    if _is_unauthorized_error_text(ns_detail):
                        raise StorageUnauthorizedError(_redact_storage_error(ns_detail))
                    if _is_forbidden_error_text(ns_detail):
                        raise StoragePermissionError(_redact_storage_error(ns_detail))
    if volume.pv_name:
        # Selector so satellite PVs created by ``ensure_mount_in_namespace``
        # for other namespaces are cleaned up alongside the volume's own PV.
        pv_result = await runner.run(
            [
                "kubectl",
                "delete",
                "pv",
                "--ignore-not-found=true",
                "--selector",
                owner_selector,
            ],
            timeout=30,
        )
        if not pv_result.ok:
            detail = (pv_result.stderr or pv_result.stdout or "").strip()
            if _is_unauthorized_error_text(detail):
                raise StorageUnauthorizedError(_redact_storage_error(detail))
            if _is_forbidden_error_text(detail):
                raise StoragePermissionError(_redact_storage_error(detail))
        # Also delete the recorded PV name, but only after proving ownership:
        # PVC-first adoption may have recorded a PV this identity never read.
        # Administrator-provided (foreign) objects are never deleted by name.
        named_pv = (
            None
            if volume.adopted_foreign
            else await _get_cluster_object(
                runner,
                ["kubectl", "get", "pv", volume.pv_name, "--ignore-not-found=true", "-o", "json"],
            )
        )
        if named_pv is not None and _pv_may_be_deleted_by_name(named_pv, volume, store=store):
            named_pv_result = await runner.run(
                ["kubectl", "delete", "pv", "--ignore-not-found=true", "--", volume.pv_name],
                timeout=30,
            )
            if not named_pv_result.ok:
                detail = (named_pv_result.stderr or named_pv_result.stdout or "").strip()
                if _is_unauthorized_error_text(detail):
                    raise StorageUnauthorizedError(_redact_storage_error(detail))
                if _is_forbidden_error_text(detail):
                    raise StoragePermissionError(_redact_storage_error(detail))
    ns = _pvc_namespace(volume)
    # The storage operator Role is namespace-level (lens-storage-operator); it
    # is kept with the namespace so a later Lens cluster reusing it does not
    # need a new administrator grant. Deleting the namespace removes it.
    if (
        not volume.adopted_foreign
        and is_deletable_storage_namespace(ns)
        and not _has_sibling_volumes_in_namespace(volume, store=store)
    ):
        try:
            remaining_pvcs = await runner.run(
                ["kubectl", "get", "pvc", "-n", ns, "-o", "name"],
                timeout=15,
            )
            if not remaining_pvcs.ok:
                rem_detail = (remaining_pvcs.stderr or remaining_pvcs.stdout or "").strip()
                if _is_unauthorized_error_text(rem_detail):
                    raise StorageUnauthorizedError(_redact_storage_error(rem_detail))
            elif not (remaining_pvcs.stdout or "").strip():
                ns_del_result = await runner.run(
                    ["kubectl", "delete", "namespace", ns, "--ignore-not-found=true"],
                    timeout=30,
                )
                if not ns_del_result.ok:
                    ns_del_detail = (ns_del_result.stderr or ns_del_result.stdout or "").strip()
                    if _is_unauthorized_error_text(ns_del_detail):
                        raise StorageUnauthorizedError(_redact_storage_error(ns_del_detail))
        except StorageUnauthorizedError:
            raise
        except Exception:
            logger.debug(
                "event=storage_volume_namespace_cleanup_skipped volume_id=%s namespace=%s",
                volume.id,
                ns,
                exc_info=True,
            )
    invalidate_satellite_readiness_cache(cluster_id)


async def discover_storage_classes(cluster_id: str) -> list[StorageClassSummary]:
    try:
        items = await _list_cluster_resources_strict("storageclasses", cluster_id=cluster_id)
    except StoragePermissionError:
        return []
    summaries = []
    for item in items:
        annotations = (item.get("metadata") or {}).get("annotations") or {}
        is_default = (
            annotations.get("storageclass.kubernetes.io/is-default-class") == "true"
            or annotations.get("storageclass.beta.kubernetes.io/is-default-class") == "true"
        )
        summaries.append(
            StorageClassSummary(
                name=str((item.get("metadata") or {}).get("name") or ""),
                provisioner=str(item.get("provisioner") or ""),
                isDefault=is_default,
            )
        )
    return [summary for summary in summaries if summary.name]


_PRESSURE_FIELD_TO_CONDITION = (
    ("diskPressure", "DiskPressure"),
    ("memoryPressure", "MemoryPressure"),
    ("pidPressure", "PIDPressure"),
    ("networkUnavailable", "NetworkUnavailable"),
)
_PRESSURE_TAINT_TO_CONDITION = {
    "node.kubernetes.io/disk-pressure": "DiskPressure",
    "node.kubernetes.io/memory-pressure": "MemoryPressure",
    "node.kubernetes.io/pid-pressure": "PIDPressure",
    "node.kubernetes.io/network-unavailable": "NetworkUnavailable",
}


def _normalize_taint_list(raw_taints: Any) -> list[dict[str, str]]:
    if not isinstance(raw_taints, Sequence) or isinstance(raw_taints, (str, bytes)):
        return []
    taints: list[dict[str, str]] = []
    for taint in raw_taints:
        if not isinstance(taint, Mapping):
            continue
        key = str(taint.get("key") or "").strip()
        if not key:
            continue
        raw_value = taint.get("value")
        value = "" if raw_value is None else str(raw_value)
        effect = str(taint.get("effect") or "").strip()
        taints.append({"key": key, "value": value, "effect": effect})
    return taints


def _build_prometheus_storage_node_summary(node: Mapping[str, Any]) -> StorageNodeSummary:
    name = str(node["name"])
    ready = bool(node.get("ready", False))
    cordoned = bool(node.get("schedulingDisabled", False))
    raw_pressure = node.get("pressureConditions")
    pressure_conditions = (
        [str(cond) for cond in raw_pressure if str(cond)]
        if isinstance(raw_pressure, Sequence) and not isinstance(raw_pressure, (str, bytes))
        else []
    )
    taints = _normalize_taint_list(node.get("taints"))
    condition_taints = _normalize_taint_list(node.get("conditionTaints"))
    all_taints = [*taints, *condition_taints]
    for taint in all_taints:
        mapped_pressure = _PRESSURE_TAINT_TO_CONDITION.get(taint["key"])
        if mapped_pressure and mapped_pressure not in pressure_conditions:
            pressure_conditions.append(mapped_pressure)
        if taint["key"] == "node.kubernetes.io/unschedulable":
            cordoned = True
    has_control_plane_taint = any(
        taint["key"] in CONTROL_PLANE_TAINT_KEYS and taint["effect"] in ("NoSchedule", "NoExecute") for taint in taints
    )
    has_condition_taint = any(is_kubelet_condition_taint(taint["key"]) for taint in all_taints)
    legacy_control_plane = node.get("role") == "control-plane" and node.get("taints") is None
    schedulable = (
        not has_control_plane_taint
        and not legacy_control_plane
        and not cordoned
        and not pressure_conditions
        and not has_condition_taint
    )
    static_tolerations = merge_tolerations(
        [tol for taint in taints if (tol := taint_to_toleration(taint)) is not None],
        strip_kubelet_conditions=True,
    )
    return StorageNodeSummary(
        name=name,
        ready=ready,
        schedulable=schedulable,
        cordoned=cordoned,
        pressureConditions=pressure_conditions,
        staticTolerations=static_tolerations,
    )


async def discover_nodes(cluster_id: str) -> list[StorageNodeSummary]:
    try:
        items = await _list_cluster_resources_strict("nodes", cluster_id=cluster_id)
    except StoragePermissionError:
        from llm_d_lens.cluster.service import fetch_prometheus_node_inventory

        inventory = await fetch_prometheus_node_inventory(cluster_id)
        if not inventory.reachable:
            return []
        return [_build_prometheus_storage_node_summary(node) for node in inventory.all_nodes if node.get("name")]
    nodes = []
    for item in items:
        name = str((item.get("metadata") or {}).get("name") or "")
        if not name:
            continue
        conds = extract_node_conditions(item)
        taints = extract_node_taints(item)
        ready = conds["ready"]
        cordoned = conds["unschedulable"]
        pressure_conditions = [
            cond_label for field_name, cond_label in _PRESSURE_FIELD_TO_CONDITION if conds[field_name]
        ]
        # A control-plane-only node is tainted NoSchedule/NoExecute so that
        # untolerated Pods never land there; single-node dev clusters (kind,
        # minikube) remove that taint so the control-plane node can also run
        # workloads ("both a control node and a worker"). Also mark nodes
        # unschedulable when cordoned, under Kubelet pressure, or bearing any
        # active ``node.kubernetes.io/*`` condition taint.
        has_control_plane_taint = any(
            taint["key"] in CONTROL_PLANE_TAINT_KEYS and taint["effect"] in ("NoSchedule", "NoExecute")
            for taint in taints
        )
        has_condition_taint = any(is_kubelet_condition_taint(taint["key"]) for taint in taints)
        schedulable = (
            not has_control_plane_taint and not cordoned and not pressure_conditions and not has_condition_taint
        )
        nodes.append(
            StorageNodeSummary(
                name=name,
                ready=ready,
                schedulable=schedulable,
                cordoned=cordoned,
                pressureConditions=pressure_conditions,
                staticTolerations=static_tolerations_for_node(item),
            )
        )
    return nodes


async def _ready_schedulable_node_names(cluster_id: str) -> list[str]:
    nodes = await discover_nodes(cluster_id)
    return sorted(node.name for node in nodes if node.ready and node.schedulable)


async def compute_node_drift(volumes: list[StorageVolume]) -> dict[str, list[str]]:
    """Return, per ``local-disk`` volume, cluster nodes that appeared *after*
    its ``known_nodes`` baseline was captured (see ``create_volume_objects``).

    Since a ``local-disk`` volume's hostPath content is expected to be
    identical on every node, a node that joined the cluster later has never
    had that content written to it -- Pods scheduled there would see an
    incomplete/missing cache. Volumes with no baseline yet (not ``ready``,
    or created before this field existed) are skipped rather than reported,
    since there is nothing to diff against. Node *removal* is intentionally
    not reported here: a node leaving the cluster does not make the volume
    any less usable on the nodes that remain.
    """
    candidates = [volume for volume in volumes if volume.kind == StorageVolumeKind.LOCAL_DISK and volume.known_nodes]
    if not candidates:
        return {}
    nodes_by_cluster: dict[str, list[str]] = {}
    drift: dict[str, list[str]] = {}
    for volume in candidates:
        if volume.cluster_id not in nodes_by_cluster:
            try:
                nodes_by_cluster[volume.cluster_id] = await _ready_schedulable_node_names(volume.cluster_id)
            except (FileNotFoundError, TimeoutError, StoragePermissionError, StorageUnauthorizedError):
                nodes_by_cluster[volume.cluster_id] = []
        current = nodes_by_cluster[volume.cluster_id]
        added = sorted(set(current) - set(volume.known_nodes))
        if added:
            drift[volume.id] = added
    return drift


def list_execution_refs(volume_id: str) -> list[str]:
    """Return execution ids of non-terminal Deploy executions referencing a volume."""
    from llm_d_lens.deploy.executions import list_storage_volume_usage

    return list_storage_volume_usage(volume_id)


def list_model_cache_refs(volume_id: str) -> list[str]:
    """Return Model Cache entry ids that still reference a volume (see design doc section 11)."""
    from llm_d_lens.model_cache.service import list_entries_for_volume

    return [entry.id for entry in list_entries_for_volume(volume_id)]


def model_cache_cleanup_preview(volume_id: str) -> dict[str, Any]:
    """Entry count plus the owned model directories a volume delete would remove."""
    from llm_d_lens.model_cache.service import cleanup_preview

    return cleanup_preview(volume_id)


async def delete_model_cache_entries_for_volume(volume_id: str, *, keep_model_files: bool) -> None:
    """Cascade-delete every Model Cache entry referencing a volume being deleted.

    Lazy import mirrors ``list_model_cache_refs`` above: Storage must not have
    a module-level dependency on Model Cache. ``keep_model_files=True`` drops
    each entry's record without touching files on the underlying storage;
    ``keep_model_files=False`` actually deletes the model files first, one
    entry at a time, waiting (best-effort, bounded) for each to finish.
    """
    from llm_d_lens.model_cache.service import delete_entries_for_volume

    await delete_entries_for_volume(volume_id, keep_files=keep_model_files)


@dataclass(frozen=True)
class StorageModelScanResult:
    """Outcome of a Storage volume model scan, including per-node detail."""

    imported: int = 0
    nodes: tuple[Any, ...] = ()
    skipped: bool = False
    reason: str | None = None


async def import_existing_models_for_volume(volume: StorageVolume) -> StorageModelScanResult:
    """Auto-register Model Cache entries for model files already on a newly-ready volume.

    Lazy import mirrors ``list_model_cache_refs`` above. Best-effort: failures
    are logged and swallowed since this is a discovery convenience layered on
    top of volume creation, not something that should fail it. Returns the
    created-entry count and per-node scan outcomes so a manual re-scan can
    report timeouts/failures instead of silently showing no models.
    """
    from llm_d_lens.model_cache import service as model_cache_service

    import_fn = getattr(model_cache_service, "import_existing_models_with_outcomes", None)
    if import_fn is None:
        import_fn = model_cache_service.import_existing_models
    bypass_ssar = (
        list_resources is not _DEFAULT_LIST_RESOURCES
        or getattr(import_fn, "__module__", "") != "llm_d_lens.model_cache.service"
        or getattr(import_fn, "__name__", "") not in {"import_existing_models_with_outcomes", "import_existing_models"}
    )
    if not bypass_ssar:
        try:
            can_scan = await can_run_storage_scan_jobs(volume.cluster_id, pvc_namespace(volume))
        except StorageUnauthorizedError:
            logger.info(
                "event=storage_volume_model_scan_skipped_unauthorized volume_id=%s cluster_id=%s",
                volume.id,
                volume.cluster_id,
            )
            return StorageModelScanResult(skipped=True, reason="unauthorized")
        if not can_scan:
            logger.info(
                "event=storage_volume_model_scan_skipped_permission volume_id=%s cluster_id=%s",
                volume.id,
                volume.cluster_id,
            )
            return StorageModelScanResult(skipped=True, reason="permission_denied")

    try:
        result = await import_fn(volume)
    except Exception:
        logger.exception("event=storage_volume_model_scan_failed volume_id=%s", volume.id)
        return StorageModelScanResult(skipped=True, reason="scan_failed")
    entries = getattr(result, "entries", None)
    if entries is None:
        # Backward compatibility with callers/mocks that still return a list.
        entries = result if isinstance(result, list) else []
    nodes = tuple(getattr(result, "nodes", ()) or ())
    if entries:
        logger.info(
            "event=storage_volume_model_scan_imported volume_id=%s count=%d",
            volume.id,
            len(entries),
        )
    return StorageModelScanResult(imported=len(entries), nodes=nodes)


def _mark_planned_storage_deleted(volume: StorageVolume, *, store: StorageVolumeStore | None = None) -> None:
    """Clear the finalized cluster's ``provisioning_plan.storage`` so backfill never resurrects a deleted volume."""
    from llm_d_lens.db.dao.cluster import ClusterDao

    active_store = store or default_store()
    dao = ClusterDao()
    cluster = dao.get(volume.cluster_id)
    if cluster is None or cluster.draft:
        return
    raw_plan = dao.get_provisioning_plan(volume.cluster_id)
    if not isinstance(raw_plan, Mapping) or not isinstance(raw_plan.get("storage"), Mapping):
        return
    storage_raw = raw_plan["storage"]
    planned_kind = storage_raw.get("kind")
    if planned_kind in (None, "", "none"):
        return
    planned_id = str(storage_raw.get("volumeId") or f"storage-{volume.cluster_id}").strip()
    model_cache_raw = raw_plan.get("modelCache")
    ref_name = ""
    if isinstance(model_cache_raw, Mapping):
        ref_name = str(model_cache_raw.get("storageVolumeRef") or "").strip().lower()
    matches_id = planned_id == volume.id
    matches_reused = active_store.get(planned_id) is None and bool(ref_name) and ref_name == volume.name.strip().lower()
    if not matches_id and not matches_reused:
        return
    updated = dict(raw_plan)
    updated["storage"] = {
        "kind": "none",
        "volumeId": None,
        "namespace": None,
        "namespaceMode": "existing",
        "capacity": None,
        "storageClass": None,
        "accessMode": None,
        "readOnly": False,
        "purposes": [],
        "hostPath": None,
        "nfsServer": None,
        "nfsPath": None,
    }
    if isinstance(model_cache_raw, Mapping):
        mc_copy = dict(model_cache_raw)
        mc_copy["enabled"] = False
        updated["modelCache"] = mc_copy
    dao.set_provisioning_plan(volume.cluster_id, updated, invalidate_execution=False)


class StorageVolumeService:
    """Facade combining the store and Kubernetes provisioning for the router."""

    def __init__(self, store: StorageVolumeStore | None = None) -> None:
        self._store = store or default_store()

    def list(self) -> list[StorageVolume]:
        return self._store.list()

    def get(self, volume_id: str) -> StorageVolume | None:
        return self._store.get(volume_id)

    def register_pending(self, volume: StorageVolume) -> StorageVolume:
        return self._store.create(volume)

    async def reconcile_planned_volumes(self, *, cluster_ids: Iterable[str] | None = None) -> list[StorageVolume]:
        """Idempotently backfill planned storage volumes for finalized clusters missing from the store."""
        from llm_d_lens.cluster.plan import ProvisioningPlan
        from llm_d_lens.db.dao.cluster import ClusterDao

        allowed_ids = set(cluster_ids) if cluster_ids is not None else None
        if allowed_ids is not None and not allowed_ids:
            return []

        dao = ClusterDao()
        clusters = dao.list(include_drafts=False)
        if allowed_ids is not None:
            clusters = [cluster for cluster in clusters if cluster.id in allowed_ids]

        reconciled: list[StorageVolume] = []
        for cluster in clusters:
            raw_plan = dao.get_provisioning_plan(cluster.id)
            if not isinstance(raw_plan, Mapping):
                continue
            storage_raw = raw_plan.get("storage")
            if not isinstance(storage_raw, Mapping):
                continue
            if storage_raw.get("kind") in (None, "", "none"):
                continue
            volume_id = str(storage_raw.get("volumeId") or f"storage-{cluster.id}").strip()
            if self._store.get(volume_id) is not None:
                continue
            try:
                plan = ProvisioningPlan.model_validate(raw_plan)
            except Exception:
                logger.warning("event=storage_plan_backfill_invalid_plan cluster_id=%s", cluster.id, exc_info=True)
                continue
            synced = await sync_planned_storage_for_cluster(
                cluster.id,
                plan,
                store=self._store,
                run_model_scan=False,
            )
            if synced is not None:
                reconciled.append(synced)
        return reconciled

    async def provision(self, volume_id: str) -> None:
        volume = self._store.get(volume_id)
        if volume is None:
            return
        volume = await create_volume_objects(volume, cluster_id=volume.cluster_id, store=self._store)
        self._store.save(volume)

    async def delete(self, volume_id: str) -> StorageVolume:
        """Mark a volume ``deleting`` (synchronous, fast) after checking it is unused.

        Deployments still block a delete outright -- there's no safe way to
        remove storage a running execution depends on. Model Cache entries no
        longer block it: the caller (``storage.router``) fires
        ``finish_delete`` as a background task to actually cascade-delete
        them (per the user's "keep files?" choice) before tearing down the
        volume's own Kubernetes objects, since that can take a while.
        """
        volume = self._store.get(volume_id)
        if volume is None:
            raise StorageVolumeStoreError(f"storage volume not found: {volume_id}")
        refs = list_execution_refs(volume_id)
        if refs:
            raise StorageVolumeInUseError(refs)
        volume.status = StorageVolumeStatus.DELETING
        self._store.save(volume)
        return volume

    async def finish_delete(
        self,
        volume_id: str,
        *,
        keep_model_files: bool,
        keep_kubernetes_objects: bool = False,
    ) -> None:
        """Cascade-delete a volume's Model Cache entries, then the volume itself.

        Called as a background task by ``storage.router`` right after
        ``delete()`` synchronously flips the volume to ``deleting``.
        """
        volume = self._store.get(volume_id)
        if volume is None:
            return
        try:
            await delete_model_cache_entries_for_volume(volume_id, keep_model_files=keep_model_files)
            del_params = inspect.signature(delete_volume_objects).parameters
            del_kwargs: dict[str, Any] = {
                "cluster_id": volume.cluster_id,
                "keep_kubernetes_objects": keep_kubernetes_objects,
            }
            if "store" in del_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in del_params.values()):
                del_kwargs["store"] = self._store
            await delete_volume_objects(volume, **del_kwargs)
        except (StoragePermissionError, StorageUnauthorizedError) as error:
            # The edit identity cannot inspect/delete a cluster-scoped object.
            # Keep the record usable so the UI can run the administrator
            # cleanup handoff instead of leaving a permanently failed volume.
            volume.status = StorageVolumeStatus.READY
            volume.failure_detail = _redact_storage_error(f"Kubernetes cleanup requires an administrator: {error}")
            self._store.save(volume)
            raise
        except Exception as error:
            volume.status = StorageVolumeStatus.FAILED
            volume.failure_detail = _redact_storage_error(str(error))
            self._store.save(volume)
            raise
        _mark_planned_storage_deleted(volume, store=self._store)
        self._store.delete(volume_id)

    async def acknowledge_nodes(self, volume_id: str) -> StorageVolume:
        """Reset a ``local-disk`` volume's node-drift baseline to the current cluster.

        Used once an operator has manually confirmed/replicated the hostPath
        content onto whatever nodes ``compute_node_drift`` flagged as new,
        clearing the warning until the node topology changes again.
        """
        volume = self._store.get(volume_id)
        if volume is None:
            raise StorageVolumeStoreError(f"storage volume not found: {volume_id}")
        if volume.kind == StorageVolumeKind.LOCAL_DISK:
            nodes = await _ready_schedulable_node_names(volume.cluster_id)
            if nodes or not volume.known_nodes:
                volume.known_nodes = nodes
                self._store.save(volume)
        return volume


def default_service() -> StorageVolumeService:
    return StorageVolumeService(default_store())


async def get_ready_volume(volume_id: str, *, cluster_id: str | None = None) -> StorageVolume:
    """Look up a volume for mount resolution, raising if it is not usable.

    Used by ``deploy/providers/storage_mount.py`` at Deployment render time.
    """
    volume = default_store().get(volume_id)
    if volume is None:
        await default_service().reconcile_planned_volumes(cluster_ids=[cluster_id] if cluster_id else None)
        volume = default_store().get(volume_id)
    if volume is None:
        raise ValueError(f"storage volume not found: {volume_id}")
    if cluster_id and volume.cluster_id != cluster_id:
        raise ValueError(f"storage volume {volume_id} belongs to a different cluster")
    if volume.status != StorageVolumeStatus.READY or not volume.pvc_name:
        raise ValueError(f"storage volume {volume_id} is not ready (status={volume.status.value})")
    return volume


def _previous_storage_name(cluster_id: str, adopt: Any) -> str | None:
    """Name of the same cluster's retained Lens storage record, if one matches.

    The adoption prefill may carry only the retained PVC/PV or its old owner id;
    matching the live Lens record recovers the human name the administrator saw
    instead of the wizard's ``storage-<kind>`` placeholder.
    """
    try:
        records = default_store().list()
    except Exception:  # noqa: BLE001 - the name is a presentation preference
        return None
    pvc_name = str(getattr(adopt, "pvc_name", "") or "")
    pv_name = str(getattr(adopt, "pv_name", "") or "")
    owner_id = str(getattr(adopt, "owner_id", "") or "")
    for record in records:
        if record.cluster_id != cluster_id:
            continue
        if owner_id and record.id == owner_id:
            return record.name
        if pvc_name and record.pvc_name == pvc_name:
            return record.name
        if pv_name and record.pv_name == pv_name:
            return record.name
    return None


def build_storage_volume_from_plan(
    plan: ProvisioningPlan,
    *,
    cluster_id: str,
    existing_names: set[str] | None = None,
    known_nodes: list[str] | None = None,
) -> StorageVolume | None:
    """Convert a finalized cluster's ``ProvisioningPlan`` into a ``StorageVolume`` DTO."""
    if plan.storage.kind == "none":
        return None
    kind = StorageVolumeKind(plan.storage.kind)
    volume_id = (plan.storage.volume_id or f"storage-{cluster_id}").strip()
    adopt = plan.storage.adopt_existing
    raw_ref = (plan.model_cache.storage_volume_ref or "").strip()
    auto_ref = not raw_ref or raw_ref in {f"storage-{plan.storage.kind}", volume_id}
    if adopt is not None and auto_ref:
        # The wizard autofills ``storage-<kind>``; for an adopted pair prefer
        # the previous volume's name (Lens DB record matched by the retained
        # PVC/PV or old owner id), then the retained PVC name.
        raw_name = (
            getattr(adopt, "storage_name", None)
            or _previous_storage_name(cluster_id, adopt)
            or adopt.pvc_name
            or volume_id
        )[:63]
    else:
        raw_name = (raw_ref or volume_id)[:63]
    taken = {item.strip().lower() for item in (existing_names or set()) if item}
    name = f"{raw_name[:54]}-{volume_id[-8:]}"[:63] if raw_name.lower() in taken else raw_name

    pvc_name = adopt.pvc_name if adopt is not None else f"prism-storage-{volume_id}"
    pv_name = None if kind == StorageVolumeKind.DYNAMIC_PVC else (adopt.pv_name if adopt is not None else pvc_name)

    target_namespace = plan.storage.namespace or plan.lens_namespace or storage_namespace_for_cluster(cluster_id)
    local_disk = (
        LocalDiskSpec(hostPath=plan.storage.host_path, namespace=target_namespace)
        if kind == StorageVolumeKind.LOCAL_DISK and plan.storage.host_path
        else None
    )
    nfs = (
        NfsSpec(server=plan.storage.nfs_server, path=plan.storage.nfs_path, namespace=target_namespace)
        if kind == StorageVolumeKind.NFS and plan.storage.nfs_server and plan.storage.nfs_path
        else None
    )
    dynamic_pvc = (
        DynamicPvcSpec(
            storageClass=plan.storage.storage_class,
            namespace=target_namespace,
            accessMode=plan.storage.access_mode or "ReadWriteOnce",
        )
        if kind == StorageVolumeKind.DYNAMIC_PVC and plan.storage.storage_class
        else None
    )
    nodes = list(known_nodes or []) if kind == StorageVolumeKind.LOCAL_DISK else []
    return StorageVolume(
        id=volume_id,
        clusterId=cluster_id,
        name=name,
        kind=kind,
        status=StorageVolumeStatus.READY,
        capacity=plan.storage.capacity or "100Gi",
        readOnly=plan.storage.read_only,
        purposes=[StorageVolumePurpose(purpose) for purpose in plan.storage.purposes],
        localDisk=local_disk,
        nfs=nfs,
        dynamicPvc=dynamic_pvc,
        pvcName=pvc_name,
        pvName=pv_name,
        adoptedForeign=bool(adopt is not None and not adopt.owner_id),
        knownNodes=nodes,
    )


async def _submit_storage_ssar(cluster_id: str, rules: list[CheckRule]) -> dict[tuple[str, ...], bool]:
    """Run batched SelfSubjectAccessReview checks via ``cluster.evaluator``."""
    from llm_d_lens.cluster import evaluator

    if not rules:
        return {}
    keys = list(
        dict.fromkeys(
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None) for rule in rules
        )
    )
    runner = (
        scoped_runner(cluster_id)
        if scoped_runner is not _DEFAULT_SCOPED_RUNNER
        else evaluator._default_runner(cluster_id)
    )
    try:
        return await evaluator._run_checks(
            keys,
            runner=runner,
            kubeconfig_path=None,
            deadline=time.monotonic() + 30.0,
        )
    except evaluator.CapabilityCheckUnavailable as exc:
        detail = str(exc)
        if _is_unauthorized_error_text(detail):
            raise StorageUnauthorizedError(_redact_storage_error(detail)) from exc
        raise


def _rule_to_permission_rule(rule: CheckRule) -> StoragePermissionRule:
    return StoragePermissionRule(
        verb=rule.verb,
        apiGroup=rule.api_group,
        resource=rule.resource,
        scope=rule.scope,
        namespace=rule.namespace,
        subresource=rule.subresource,
        name=rule.name,
    )


def _storage_operator_check_rules(namespace: str) -> list[CheckRule]:
    """The storage-operator Role's checks, scoped to ``namespace``.

    ``cluster/evaluator.py`` derives the Role and these SSAR checks from one
    grant specification so a preflight can never pass while the installed Role
    is missing a permission.
    """
    from llm_d_lens.cluster.evaluator import storage_operator_check_rules  # noqa: PLC0415

    return list(storage_operator_check_rules(namespace))


def _storage_scan_job_rules(namespace: str) -> list[CheckRule]:
    """Job/Pod checks used by model-cache download, delete and scan flows."""
    return [rule for rule in _storage_operator_check_rules(namespace) if rule.resource in {"jobs", "pods"}]


def _storage_delete_rules(namespace: str) -> list[CheckRule]:
    """Namespaced cleanup checks: PVC list/delete plus the Job/Pod rights."""
    rules: list[CheckRule] = []
    for rule in _storage_operator_check_rules(namespace):
        if rule.resource == "secrets":
            continue
        if rule.resource == "persistentvolumeclaims" and rule.verb not in {"list", "delete"}:
            continue
        rules.append(rule)
    return rules


async def can_run_storage_scan_jobs(cluster_id: str, namespace: str) -> bool:
    """Return whether the cluster kubeconfig may run Model Cache scan Jobs in ``namespace``."""
    rules = _storage_scan_job_rules(namespace)
    try:
        answers = await _submit_storage_ssar(cluster_id, rules)
    except StorageUnauthorizedError:
        raise
    except Exception:
        return False
    return bool(answers) and all(answers.values())


def _set_model_cache_entry_owner(entry_id: str, owner_user_id: str | None) -> None:
    if not owner_user_id:
        return
    from sqlalchemy.exc import IntegrityError

    from llm_d_lens.db.dao.model_cache_entry import ModelCacheEntryDao
    from llm_d_lens.db.models.model_cache_entry import ModelCacheEntryRow

    dao = ModelCacheEntryDao()
    try:
        with dao._transaction() as session:
            row = session.get(ModelCacheEntryRow, entry_id)
            if row is not None and row.owner_user_id != owner_user_id:
                row.owner_user_id = owner_user_id
                session.flush()
    except IntegrityError:
        return


def _ensure_planned_model_cache_entry(
    plan: ProvisioningPlan,
    *,
    cluster_id: str,
    volume: StorageVolume,
    owner_user_id: str | None = None,
) -> None:
    repo_id = (plan.model_cache.repo_id or "").strip()
    if not plan.model_cache.enabled or not repo_id:
        return
    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelCacheOrigin,
        ModelSource,
        ModelSourceKind,
        NodeDownloadStatus,
        TokenSource,
        TokenSourceMode,
        hf_cache_path,
    )
    from llm_d_lens.model_cache.store import ModelCacheStoreError
    from llm_d_lens.model_cache.store import default_store as default_model_cache_store

    mc_store = default_model_cache_store()
    entry_id = (plan.model_cache.entry_id or f"model-cache-{cluster_id}").strip()
    source = ModelSource(
        kind=ModelSourceKind.HUGGINGFACE,
        huggingface=HuggingFaceSource(repoId=repo_id, revision=plan.model_cache.revision or "main"),
    )
    if (
        mc_store.get(entry_id) is not None
        or mc_store.find_by_volume_and_source(volume.id, source.display_name()) is not None
    ):
        return
    secret_name = (plan.hf_token_secret.secret_name or "").strip()
    secret_namespace = (plan.hf_token_secret.secret_namespace or "").strip()
    token_source_mode = (plan.hf_token_secret.token_source or "").strip()
    if token_source_mode != "none" and secret_name and secret_namespace:  # noqa: S105 - mode name, not a secret
        token_source = TokenSource(
            mode=TokenSourceMode.EXISTING_SECRET,
            namespace=secret_namespace,
            name=secret_name,
        )
    else:
        token_source = TokenSource(mode=TokenSourceMode.NONE)
    node_progress = (
        [NodeDownloadStatus(node=node, status="ready") for node in volume.known_nodes]
        if volume.kind == StorageVolumeKind.LOCAL_DISK
        else []
    )
    adopted_storage = getattr(getattr(plan, "storage", None), "adopt_existing", None) is not None
    entry = ModelCacheEntry(
        id=entry_id,
        clusterId=cluster_id,
        storageVolumeId=volume.id,
        source=source,
        tokenSource=token_source,
        cachePath=hf_cache_path(repo_id),
        status=ModelCacheEntryStatus.READY,
        nodeProgress=node_progress,
        origin=ModelCacheOrigin.IMPORTED if adopted_storage else ModelCacheOrigin.DOWNLOADED,
    )
    try:
        created = mc_store.create(entry)
    except ModelCacheStoreError:
        return
    _set_model_cache_entry_owner(created.id, owner_user_id)


async def sync_planned_storage_for_cluster(
    cluster_id: str,
    plan: ProvisioningPlan,
    *,
    store: StorageVolumeStore | None = None,
    run_model_scan: bool = False,
) -> StorageVolume | None:
    """Register the planned ``StorageVolume`` (and planned ``ModelCacheEntry``) idempotently."""
    if plan.storage.kind == "none":
        return None
    from llm_d_lens.db.dao.cluster import ClusterDao

    active_store = store or default_store()
    cluster = ClusterDao().get(cluster_id)
    owner_user_id = cluster.owner_user_id if cluster is not None else None
    volume_id = (plan.storage.volume_id or f"storage-{cluster_id}").strip()

    async def _precreate(volume: StorageVolume) -> None:
        try:
            await precreate_satellites(volume, cluster_id=cluster_id)
        except Exception:  # noqa: BLE001 - pre-creation is best-effort
            logger.warning("Satellite pre-creation failed for storage volume %s", volume.id, exc_info=True)

    adopt = plan.storage.adopt_existing
    if adopt is not None and adopt.owner_id:
        # Keep recognising the retained PV/PVC label as this volume's owner.
        _record_storage_owner_aliases(cluster_id, volume_id, [adopt.owner_id])

    existing = active_store.get(volume_id)
    if existing is not None:
        if existing.cluster_id != cluster_id:
            return None
        _ensure_planned_model_cache_entry(plan, cluster_id=cluster_id, volume=existing, owner_user_id=owner_user_id)
        await _precreate(existing)
        return existing

    raw_name = ((plan.model_cache.storage_volume_ref or "").strip() or volume_id)[:63]
    cluster_volumes = [item for item in active_store.list() if item.cluster_id == cluster_id]
    candidate_probe = build_storage_volume_from_plan(plan, cluster_id=cluster_id)
    # An adopted PV may be unreadable (no source spec), so there is no full
    # create request to compare against other records; the adopted names are
    # authoritative.
    if candidate_probe is not None and adopt is None:
        probe_request = StorageVolumeCreateRequest(
            clusterId=cluster_id,
            name=raw_name,
            kind=candidate_probe.kind,
            capacity=candidate_probe.capacity,
            readOnly=candidate_probe.read_only,
            purposes=candidate_probe.purposes,
            localDisk=candidate_probe.local_disk,
            nfs=candidate_probe.nfs,
            dynamicPvc=candidate_probe.dynamic_pvc,
        )
        for item in cluster_volumes:
            if item.name.strip().lower() == raw_name.lower() and reusable_volume(item, probe_request):
                _ensure_planned_model_cache_entry(plan, cluster_id=cluster_id, volume=item, owner_user_id=owner_user_id)
                await _precreate(item)
                return item

    known_nodes: list[str] = []
    if plan.storage.kind == StorageVolumeKind.LOCAL_DISK.value:
        try:
            known_nodes = await _ready_schedulable_node_names(cluster_id)
        except Exception:
            known_nodes = []

    existing_names = {item.name.strip().lower() for item in cluster_volumes if item.id != volume_id}
    built = build_storage_volume_from_plan(
        plan,
        cluster_id=cluster_id,
        existing_names=existing_names,
        known_nodes=known_nodes,
    )
    if built is None:
        return None
    try:
        persisted = active_store.create(built)
    except StorageVolumeStoreError:
        persisted = active_store.get(volume_id)
        if persisted is None:
            raise
        if persisted.cluster_id != cluster_id:
            return None
    else:
        if owner_user_id:
            active_store.set_owner(persisted.id, owner_user_id)

    _ensure_planned_model_cache_entry(plan, cluster_id=cluster_id, volume=persisted, owner_user_id=owner_user_id)
    await _precreate(persisted)
    if run_model_scan:
        try:
            can_scan = await can_run_storage_scan_jobs(cluster_id, pvc_namespace(persisted))
        except StorageUnauthorizedError:
            can_scan = False
        if can_scan:
            asyncio.create_task(import_existing_models_for_volume(persisted))
    return persisted


async def _namespace_has_service_account(cluster_id: str, namespace: str) -> bool:
    """Return whether ``namespace`` exists by listing namespaced ServiceAccounts (best-effort)."""
    try:
        items = await _list_cluster_resources_strict(
            "serviceaccounts",
            namespace=namespace,
            cluster_id=cluster_id,
        )
    except StorageUnauthorizedError:
        raise
    except Exception:
        return False
    return bool(items)


async def check_create_volume_permissions(
    cluster_id: str,
    volume: StorageVolume,
) -> tuple[bool, list[StoragePermissionRule], list[str]]:
    """Run batched SSAR to verify whether the kubeconfig can provision ``volume`` directly."""
    from llm_d_lens.cluster import evaluator
    from llm_d_lens.cluster.capabilities import CheckRule

    ns = pvc_namespace(volume)
    storage_rules = _storage_operator_check_rules(ns)
    if volume.kind not in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
        storage_rules = [rule for rule in storage_rules if rule.resource == "persistentvolumeclaims"]
    pvc_rules = [rule for rule in storage_rules if rule.resource == "persistentvolumeclaims"]
    satellite_pvc_rules: list[CheckRule] = []
    pv_rules = (
        [
            CheckRule(verb="get", api_group="", resource="persistentvolumes", scope="cluster"),
            CheckRule(verb="create", api_group="", resource="persistentvolumes", scope="cluster"),
            CheckRule(verb="patch", api_group="", resource="persistentvolumes", scope="cluster"),
        ]
        if volume.kind in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS)
        else []
    )
    satellite_namespaces: list[str] = []
    if (
        volume.kind in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS)
        and StorageVolumePurpose.MODEL_CACHE in volume.purposes
        and not volume_source_unknown(volume)
    ):
        # The setup script embeds the satellite recovery block for every pool
        # namespace, and that block may delete a stale Lens-owned PVC/PV.
        from llm_d_lens.deploy.namespace_pool import standard_pool_namespaces  # noqa: PLC0415

        satellite_namespaces = [
            namespace
            for namespace in standard_pool_namespaces(cluster_id)
            if satellite_manifests_for_namespaces(volume, [namespace], cluster_id=cluster_id)
        ]
        for namespace in satellite_namespaces:
            satellite_pvc_rules.append(
                CheckRule(
                    verb="delete",
                    api_group="",
                    resource="persistentvolumeclaims",
                    scope="namespace",
                    namespace=namespace,
                )
            )
        pv_rules.append(CheckRule(verb="delete", api_group="", resource="persistentvolumes", scope="cluster"))
    try:
        ns_exists = await namespace_exists(ns, cluster_id=cluster_id)
    except FileNotFoundError:
        raise
    except Exception:
        ns_exists = False
    ns_rule = CheckRule(verb="create", api_group="", resource="namespaces", scope="cluster") if not ns_exists else None
    all_rules = [
        *storage_rules,
        *satellite_pvc_rules,
        *pv_rules,
        *([ns_rule] if ns_rule is not None else []),
    ]

    try:
        answers = await _submit_storage_ssar(cluster_id, all_rules)
    except (StorageUnauthorizedError, FileNotFoundError):
        raise
    except Exception:
        return (
            False,
            [_rule_to_permission_rule(rule) for rule in all_rules],
            [
                "Kubernetes API server could not be reached for permission preflight; "
                "have an Orchestration administrator run the Orchestration administrator setup script "
                "and verify creation below."
            ],
        )

    def _allowed(rule: CheckRule) -> bool:
        key = evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None)
        return answers.get(key) is True

    pvc_allowed = all(_allowed(rule) for rule in pvc_rules)
    if not ns_exists and pvc_allowed:
        kubeconfig_ns = _validated_dns1123_namespace(cluster_kubeconfig_namespace(cluster_id))
        if ns == kubeconfig_ns or await _namespace_has_service_account(cluster_id, ns):
            ns_exists = True

    missing: list[StoragePermissionRule] = []
    for rule in [*storage_rules, *satellite_pvc_rules, *pv_rules]:
        if not _allowed(rule):
            missing.append(_rule_to_permission_rule(rule))
    if not ns_exists and ns_rule is not None and not _allowed(ns_rule):
        missing.append(_rule_to_permission_rule(ns_rule))
    return (len(missing) == 0, missing, [])


async def check_delete_volume_permissions(
    cluster_id: str,
    volume: StorageVolume,
    *,
    keep_model_files: bool,
    keep_kubernetes_objects: bool = False,
    store: StorageVolumeStore | None = None,
) -> tuple[bool, list[StoragePermissionRule], list[str]]:
    """Run batched SSAR to verify whether the kubeconfig can delete ``volume``'s K8s objects."""
    from llm_d_lens.cluster import evaluator
    from llm_d_lens.cluster.capabilities import CheckRule

    if keep_kubernetes_objects:
        # Keeping the PV/PVC means only the Lens record (and optionally the
        # model-cache records) is removed: no Kubernetes delete permission is
        # needed.
        return True, [], []
    if volume.pvc_name is None and volume.pv_name is None:
        return True, [], []

    ns = pvc_namespace(volume)
    rules: list[CheckRule] = []
    if volume.pvc_name:
        rules.extend([rule for rule in _storage_delete_rules(ns) if rule.resource == "persistentvolumeclaims"])
    if volume.pvc_name and volume.kind in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS):
        # Satellite PVCs live in deployment pool namespaces; the actual cleanup
        # lists/deletes by volume label across all namespaces.
        rules.extend(
            [
                CheckRule(verb="list", api_group="", resource="persistentvolumeclaims", scope="cluster"),
                CheckRule(verb="delete", api_group="", resource="persistentvolumeclaims", scope="cluster"),
            ]
        )
    if not keep_model_files and list_model_cache_refs(volume.id):
        rules.extend([rule for rule in _storage_delete_rules(ns) if rule.resource in {"jobs", "pods"}])
    if volume.pv_name and not volume.adopted_foreign:
        rules.extend(
            [
                CheckRule(verb="get", api_group="", resource="persistentvolumes", scope="cluster"),
                CheckRule(verb="delete", api_group="", resource="persistentvolumes", scope="cluster"),
                CheckRule(verb="list", api_group="", resource="persistentvolumes", scope="cluster"),
            ]
        )
    if (
        not volume.adopted_foreign
        and is_deletable_storage_namespace(ns)
        and not _has_sibling_volumes_in_namespace(volume, store=store)
    ):
        rules.append(CheckRule(verb="delete", api_group="", resource="namespaces", scope="cluster"))
    if not rules:
        return True, [], []

    try:
        answers = await _submit_storage_ssar(cluster_id, rules)
    except StorageUnauthorizedError:
        raise
    except FileNotFoundError:
        return True, [], []
    except Exception:
        return (
            False,
            [],
            [
                "Kubernetes API server could not be reached for permission preflight; "
                "run the Orchestration administrator cleanup script and confirm deletion below."
            ],
        )

    missing = [
        _rule_to_permission_rule(rule)
        for rule in rules
        if answers.get(evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None)) is not True
    ]
    return (len(missing) == 0, missing, [])


def _sanitize_bash_comment(value: Any) -> str:
    """Strip newlines and control characters before interpolating values into bash comments."""
    return "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in str(value or "")).strip()


def render_storage_create_script(
    volume: StorageVolume,
    *,
    pv_only: bool = False,
    subject: Mapping[str, Any] | None = None,
) -> str:
    """Render an idempotent Orchestration administrator setup script for one storage volume."""
    ns = pvc_namespace(volume)
    pvc_name = volume.pvc_name or _pvc_name(volume)
    pv_name = volume.pv_name or _pv_name(volume)
    pv = pv_manifest(volume, name=pv_name, pvc_name=pvc_name, namespace=ns)
    safe_id = _sanitize_bash_comment(volume.id)
    safe_name = _sanitize_bash_comment(volume.name)
    safe_kind = _sanitize_bash_comment(volume.kind.value)
    # Pre-create the satellite PV/PVC in every pool namespace the cluster will
    # have, so a deployment never has to ask the administrator just to bind the
    # Model Cache claim in lens-deploy-NN. Missing namespaces are skipped.
    from llm_d_lens.deploy.namespace_pool import standard_pool_namespaces  # noqa: PLC0415

    pool_namespaces = standard_pool_namespaces(volume.cluster_id)
    satellite_lines: list[str] = []
    satellite_manifests_by_namespace = {
        target: satellite_manifests_for_namespaces(volume, [target], cluster_id=volume.cluster_id)
        for target in pool_namespaces
    }
    if any(satellite_manifests_by_namespace.values()):
        satellite_lines = [
            "",
            "# Pre-create the Model Cache satellite PV/PVC in the existing deployment pool namespaces",
            "# so deployment-time binding never needs an administrator. Idempotent; missing or",
            "# terminating namespaces are skipped.",
        ]
        delimiter = (
            "LENS_STORAGE_SATELLITES_"
            + hashlib.sha256(f"{volume.id}:{','.join(pool_namespaces)}".encode()).hexdigest()[:12].upper()
        )
        from llm_d_lens.deploy.capabilities import _satellite_storage_bash  # noqa: PLC0415

        accepted_owner_ids = sorted(_accepted_satellite_owner_ids(volume))
        for target, manifests in satellite_manifests_by_namespace.items():
            if not manifests:
                continue
            satellite_pv = next((item for item in manifests if item.get("kind") == "PersistentVolume"), None)
            satellite_pvc = next((item for item in manifests if item.get("kind") == "PersistentVolumeClaim"), None)
            if satellite_pv is None or satellite_pvc is None:
                continue
            # Reuse the deploy bootstrap recovery so a Released satellite PV with
            # a stale claimRef is reset before apply; a non-Lens PV/PVC aborts
            # the script instead of being touched.
            recovery = _satellite_storage_bash(
                {
                    "volumeId": volume.id,
                    "acceptedOwnerIds": accepted_owner_ids,
                    "pvManifest": satellite_pv,
                    "pvcManifest": satellite_pvc,
                    "homePvcName": pvc_name,
                    "homePvcNamespace": ns,
                }
            )
            body = json.dumps({"apiVersion": "v1", "kind": "List", "items": manifests}, indent=2)
            satellite_lines.extend(
                [
                    f"SATELLITE_NS={shlex.quote(target)}",
                    'if kubectl get namespace "$SATELLITE_NS" >/dev/null 2>&1; then',
                    '  SATELLITE_PHASE="$(kubectl get namespace "$SATELLITE_NS" '
                    "-o jsonpath='{.status.phase}' 2>/dev/null || true)\"",
                    '  if [ "$SATELLITE_PHASE" != "Terminating" ]; then',
                    '    TARGET_NAMESPACE="$SATELLITE_NS"',
                    "    (",
                    *recovery,
                    f"      kubectl apply -f - <<'{delimiter}'",
                    body,
                    delimiter,
                    "    )",
                    "  fi",
                    "fi",
                ]
            )
    if pv_only and pv is not None:
        pv_list_json = json.dumps({"apiVersion": "v1", "kind": "List", "items": [pv]}, indent=2)
        lines = [
            "#!/usr/bin/env bash",
            f"# Lens Orchestration administrator setup script (PV-only) for storage volume {safe_id}",
            f"# Volume name: {safe_name} ({safe_kind})",
            "# Creates only the cluster-scoped PersistentVolume pre-bound to $NAMESPACE/$PVC_NAME;",
            "# Lens creates the PVC in $NAMESPACE using your kubeconfig when you click Re-check.",
            "set -euo pipefail",
            "",
            f"NAMESPACE={shlex.quote(ns)}",
            f"PVC_NAME={shlex.quote(pvc_name)}",
            f"PV_NAME={shlex.quote(pv_name)}",
            "",
            "kubectl apply -f - <<'EOF'",
            pv_list_json,
            "EOF",
            *storage_source_annotate_bash(volume),
            *satellite_lines,
            "",
            'kubectl get "pv/$PV_NAME" >/dev/null 2>&1',
            (
                'echo "PersistentVolume $PV_NAME created for $NAMESPACE/$PVC_NAME. '
                'Click Re-check in Lens to create and bind the PVC."'
            ),
        ]
        return "\n".join(lines) + "\n"

    role_manifest: dict[str, Any] | None = None
    binding_manifest: dict[str, Any] | None = None
    role_name = ""
    q_role = ""
    unknown_subject_comment_lines: list[str] = []
    if subject is not None:
        from llm_d_lens.cluster.evaluator import (  # noqa: PLC0415
            storage_operator_role_binding_manifest,
            storage_operator_role_manifest,
            storage_operator_role_name,
        )

        role_name = storage_operator_role_name(volume.cluster_id)
        role_manifest = storage_operator_role_manifest(ns, name=role_name)
        q_role = shlex.quote(role_name)
        try:
            binding_manifest = storage_operator_role_binding_manifest(ns, subject, name=role_name)
        except ValueError:
            binding_manifest = None
        if binding_manifest is None:
            unknown_subject_comment_lines = [
                "# Subject could not be auto-detected from the kubeconfig; bind the Role manually:",
                f'# kubectl -n "$NAMESPACE" create rolebinding {q_role} --role={q_role} '
                "--serviceaccount=<sa-namespace>:<sa-name>",
                "# (or --user=<username> / --group=<groupname> for User/Group subjects)",
            ]

    pvc = pvc_manifest(volume, name=pvc_name, namespace=ns, pv_name=pv_name)
    manifest_list = {
        "apiVersion": "v1",
        "kind": "List",
        "items": [*([role_manifest] if role_manifest is not None else []), *([pv] if pv is not None else []), pvc],
    }
    manifest_json = json.dumps(manifest_list, indent=2)
    lines = [
        "#!/usr/bin/env bash",
        f"# Lens Orchestration administrator setup script for storage volume {safe_id}",
        f"# Volume name: {safe_name} ({safe_kind})",
        (
            "# Run with Orchestration administrator / storage-provisioning Kubernetes permissions, "
            "then click Re-check in Lens."
        ),
        "set -euo pipefail",
        "",
        f"NAMESPACE={shlex.quote(ns)}",
        f"PVC_NAME={shlex.quote(pvc_name)}",
        "",
        'kubectl get "namespace/$NAMESPACE" >/dev/null 2>&1 || kubectl create namespace "$NAMESPACE"',
        "kubectl apply -f - <<'LENS_STORAGE_EOF'",
        manifest_json,
        "LENS_STORAGE_EOF",
        *storage_source_annotate_bash(volume),
        *satellite_lines,
    ]
    if binding_manifest is not None:
        binding_json = json.dumps(
            {"apiVersion": "v1", "kind": "List", "items": [binding_manifest]},
            indent=2,
        )
        lines.extend(
            [
                "# A hand-made RoleBinding with this name may carry extra subjects; never",
                "# clobber it. Create our binding only when it is absent.",
                f'if kubectl get rolebinding {q_role} --namespace "$NAMESPACE" >/dev/null 2>&1; then',
                (f'  echo "RoleBinding {role_name} already exists in $NAMESPACE; leaving its subjects untouched."'),
                "else",
                "  kubectl apply -f - <<'LENS_STORAGE_RBAC_EOF'",
                binding_json,
                "LENS_STORAGE_RBAC_EOF",
                "fi",
            ]
        )
    lines.extend(
        [
            *unknown_subject_comment_lines,
            "",
            'echo "Waiting for PVC $NAMESPACE/$PVC_NAME to become Bound..."',
            "for _ in $(seq 1 30); do",
            '  phase="$(kubectl -n "$NAMESPACE" get pvc'
            ' -o jsonpath=\'{.status.phase}\' -- "$PVC_NAME" 2>/dev/null || true)"',
            '  if [ "$phase" = "Bound" ]; then',
            '    echo "PVC $NAMESPACE/$PVC_NAME is Bound."',
            "    exit 0",
            "  fi",
            "  sleep 2",
            "done",
            'echo "Timed out waiting for PVC $NAMESPACE/$PVC_NAME to bind (last phase: ${phase:-unknown})." >&2',
            "exit 1",
        ]
    )
    return "\n".join(lines) + "\n"


_SAFE_CACHE_PATH_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")


def _safe_relative_cache_path(raw: str) -> str | None:
    cleaned = (raw or "").strip()
    if not cleaned or not _SAFE_CACHE_PATH_RE.fullmatch(cleaned):
        return None
    if any(segment in {".", ".."} or segment.startswith("-") for segment in cleaned.split("/")):
        return None
    return cleaned


def _bash_guarded_pv_delete(*, wait: bool = False) -> list[str]:
    """Bash lines that delete ``$PV_NAME`` only when it is still this volume's PV."""
    delete = 'kubectl delete "pv/$PV_NAME"'
    if wait:
        delete += " --wait=false"
    delete += " --ignore-not-found=true"
    return [
        'PV_INFO=""',
        'if ! PV_INFO="$(kubectl get "pv/$PV_NAME" '
        "-o jsonpath='{.metadata.labels.prism\\.ai/storage-volume-id}"
        '{"|"}{.spec.claimRef.namespace}{"|"}{.spec.claimRef.name}\' 2>/dev/null)"; then',
        '  PV_INFO="||"',
        "fi",
        'IFS="|" read -r PV_LABEL PV_CLAIM_NS PV_CLAIM_NAME <<< "$PV_INFO"',
        "PV_OWNED=false",
        "PV_OTHER=false",
        'if [ -n "$PV_LABEL" ]; then',
        '  for accepted in $ACCEPTED_PV_OWNER_IDS; do if [ "$PV_LABEL" = "$accepted" ]; then PV_OWNED=true; fi; done',
        '  for other in $OTHER_VOLUME_IDS; do if [ "$PV_LABEL" = "$other" ]; then PV_OTHER=true; fi; done',
        '  if [ "$PV_OWNED" = true ] && [ "$PV_OTHER" = false ]; then',
        '    if [ -z "$PV_CLAIM_NS$PV_CLAIM_NAME" ] '
        '|| { [ "$PV_CLAIM_NS" = "$NAMESPACE" ] && [ "$PV_CLAIM_NAME" = "$PVC_NAME" ]; }; then',
        f"      {delete}",
        "    else",
        '      echo "Keeping PersistentVolume $PV_NAME: it is bound to another claim." >&2',
        "    fi",
        "  fi",
        "fi",
    ]


def render_storage_cleanup_script(
    volume: StorageVolume,
    *,
    keep_model_files: bool,
    keep_kubernetes_objects: bool = False,
    pv_only: bool = False,
    extra_tolerations: Sequence[Mapping[str, Any]] | None = None,
    live_volume_ids: Iterable[str] | None = None,
) -> str:
    """Render an idempotent Orchestration administrator cleanup script for one storage volume."""
    if keep_kubernetes_objects:
        return (
            "#!/usr/bin/env bash\n"
            f"# No Kubernetes cleanup is needed for storage volume {volume.id}: keepKubernetesObjects is set.\n"
            'echo "Keeping the PersistentVolume/PersistentVolumeClaim for this storage volume."\n'
        )
    if volume.adopted_foreign:
        # Administrator-owned home PVC/PV are never deleted or relabelled; only
        # the per-namespace satellites Lens created carry the Lens label.
        foreign_ns = pvc_namespace(volume)
        safe_id = _sanitize_bash_comment(volume.id)
        owner_selector = f"prism.ai/storage-volume-id={volume.id}"
        return (
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f"# Lens cleanup for administrator-adopted storage volume {safe_id}",
                    "# The home PVC/PV were not created by Lens and are kept, together with their files.",
                    "set -euo pipefail",
                    f"NAMESPACE={shlex.quote(foreign_ns)}",
                    f"OWNER_SELECTOR={shlex.quote(owner_selector)}",
                    'kubectl delete jobs -n "$NAMESPACE" --ignore-not-found=true -l "$OWNER_SELECTOR" || true',
                    'kubectl delete pvc --all-namespaces --ignore-not-found=true -l "$OWNER_SELECTOR" || true',
                    'kubectl delete pv --ignore-not-found=true -l "$OWNER_SELECTOR" || true',
                    'echo "Kept the administrator-owned PVC/PV and their files."',
                ]
            )
            + "\n"
        )
    ns = pvc_namespace(volume)
    pvc_name = volume.pvc_name or _pvc_name(volume)
    pv_name = volume.pv_name or (_pv_name(volume) if volume.kind != StorageVolumeKind.DYNAMIC_PVC else "")
    if live_volume_ids is None:
        live_volume_ids = [item.id for item in default_store().list() if item.id != volume.id]
    other_volume_ids = sorted({str(item) for item in live_volume_ids if item and str(item) != volume.id})
    accepted_owner_ids = sorted(
        ({volume.id, *_storage_owner_aliases(volume.cluster_id, volume.id)}) - set(other_volume_ids)
    )
    safe_id = _sanitize_bash_comment(volume.id)
    safe_name = _sanitize_bash_comment(volume.name)
    safe_kind = _sanitize_bash_comment(volume.kind.value)

    lines = [
        "#!/usr/bin/env bash",
        f"# Lens Orchestration administrator cleanup script for storage volume {safe_id}",
        f"# Volume name: {safe_name} ({safe_kind})",
        "# Note: PersistentVolumes use persistentVolumeReclaimPolicy: Retain, so deleting Kubernetes PVC/PV objects",
        "# leaves underlying files on disk unless removed before deleting the claim/volume.",
    ]
    if volume.kind == StorageVolumeKind.LOCAL_DISK and volume.local_disk is not None:
        lines.append(f"# Backing hostPath: {_sanitize_bash_comment(volume.local_disk.host_path)}")
        if not keep_model_files:
            lines.append(
                "# Note: for multi-node local-disk volumes, the Orchestration administrator may also remove replicated "
                "hostPath copies on individual nodes if needed."
            )
    elif volume.kind == StorageVolumeKind.NFS and volume.nfs is not None:
        safe_server = _sanitize_bash_comment(volume.nfs.server)
        safe_path = _sanitize_bash_comment(volume.nfs.path)
        lines.append(f"# Backing NFS export: {safe_server}:{safe_path}")

    lines.extend(
        [
            "set -euo pipefail",
            "",
            f"VOLUME_ID={shlex.quote(volume.id)}",
            f"NAMESPACE={shlex.quote(ns)}",
            f"PVC_NAME={shlex.quote(pvc_name)}",
            f"PV_NAME={shlex.quote(pv_name)}",
            f"OTHER_VOLUME_IDS={shlex.quote(' '.join(other_volume_ids))}",
            f"ACCEPTED_PV_OWNER_IDS={shlex.quote(' '.join(accepted_owner_ids))}",
            f"ACCEPTED_OWNER_IDS={shlex.quote(' '.join(accepted_owner_ids))}",
            "OWNER_SELECTOR=\"prism.ai/storage-volume-id in ($(printf '%s' \"$ACCEPTED_OWNER_IDS\" | tr ' ' ','))\"",
            "",
        ]
    )

    if pv_only and pv_name:
        lines.extend(
            [
                "# PV-only cleanup: Lens deletes model files (if requested), Model Cache Jobs, and the PVC",
                "# in $NAMESPACE using your kubeconfig when you click Re-check & Delete, after which Kubernetes",
                "# releases kubernetes.io/pv-protection and removes the PersistentVolume.",
                ('kubectl delete pv --wait=false --ignore-not-found=true -l "$OWNER_SELECTOR" || true'),
                *_bash_guarded_pv_delete(wait=True),
                (
                    'echo "PersistentVolume deletion requested for storage volume $VOLUME_ID. '
                    'Click Re-check & Delete in Lens."'
                ),
            ]
        )
        return "\n".join(lines) + "\n"

    if not keep_model_files:
        from llm_d_lens.model_cache.jobs import _downloader_image
        from llm_d_lens.model_cache.service import file_cleanup_targets

        # Only Lens-downloaded directories on an unshared source are listed; the
        # targets are grouped by node so local-disk deletes are never unpinned.
        targets = file_cleanup_targets(volume)
        cleanup_tolerations = merge_tolerations(
            BASELINE_CONTROL_PLANE_TOLERATIONS,
            extra_tolerations or (),
            strip_kubelet_conditions=True,
        )
        for node, cache_paths in targets.items():
            safe_paths = [path for cache_path in cache_paths if (path := _safe_relative_cache_path(cache_path))]
            if not safe_paths:
                continue
            suffix = "" if node == "*" else f"-{node.replace('.', '-').lower()[:20]}"
            cleanup_job_name = f"lens-storage-cleanup-{volume.id}{suffix}"[:63].rstrip("-")
            pod_spec: dict[str, Any] = {
                "restartPolicy": "Never",
                "tolerations": cleanup_tolerations,
                "containers": [
                    {
                        "name": "cleanup",
                        "image": _downloader_image(),
                        "command": ["rm", "-rf", "--", *[f"/mnt/models/{path}" for path in safe_paths]],
                        "volumeMounts": [{"name": "model-cache", "mountPath": "/mnt/models"}],
                    }
                ],
                "volumes": [{"name": "model-cache", "persistentVolumeClaim": {"claimName": pvc_name}}],
            }
            if node != "*":
                pod_spec["nodeSelector"] = {"kubernetes.io/hostname": node}
            cleanup_job = {
                "apiVersion": "batch/v1",
                "kind": "Job",
                "metadata": {
                    "name": cleanup_job_name,
                    "namespace": ns,
                    "labels": {
                        "prism.ai/storage-volume-id": volume.id,
                        "prism.ai/model-cache-action": "cleanup",
                    },
                },
                "spec": {
                    "backoffLimit": 1,
                    "ttlSecondsAfterFinished": 600,
                    "template": {
                        "metadata": {"labels": {"prism.ai/storage-volume-id": volume.id}},
                        "spec": pod_spec,
                    },
                },
            }
            lines.extend(
                [
                    f"CLEANUP_JOB_NAME={shlex.quote(cleanup_job_name)}",
                    'if kubectl -n "$NAMESPACE" get "pvc/$PVC_NAME" >/dev/null 2>&1; then',
                    '  kubectl -n "$NAMESPACE" delete "job/$CLEANUP_JOB_NAME" --ignore-not-found=true',
                    "  kubectl apply -f - <<'EOF'",
                    json.dumps(cleanup_job, indent=2),
                    "EOF",
                    '  kubectl -n "$NAMESPACE" wait --for=condition=complete --timeout=120s'
                    ' -- "job/$CLEANUP_JOB_NAME" || true',
                    '  kubectl -n "$NAMESPACE" delete "job/$CLEANUP_JOB_NAME" --ignore-not-found=true',
                    "fi",
                    "",
                ]
            )

    lines.extend(
        [
            'kubectl delete jobs -n "$NAMESPACE" --ignore-not-found=true -l "$OWNER_SELECTOR"',
            'kubectl delete pvc --all-namespaces --ignore-not-found=true -l "$OWNER_SELECTOR" || true',
        ]
    )
    if volume.pvc_name:
        lines.append('kubectl -n "$NAMESPACE" delete "pvc/$PVC_NAME" --ignore-not-found=true')
    if pv_name:
        lines.extend(
            [
                'kubectl delete pv --ignore-not-found=true -l "$OWNER_SELECTOR" || true',
                *_bash_guarded_pv_delete(wait=False),
            ]
        )
    # The namespace-level storage operator Role is kept with the namespace for
    # reuse; deleting the namespace removes it.
    if not pv_only and is_deletable_storage_namespace(ns):
        lines.extend(
            [
                'if [ -z "$(kubectl -n "$NAMESPACE" get pvc -o name 2>/dev/null || true)" ]; then',
                '  kubectl delete "namespace/$NAMESPACE" --ignore-not-found=true',
                "fi",
            ]
        )
    lines.append('echo "Cleanup complete for storage volume $VOLUME_ID."')
    return "\n".join(lines) + "\n"


async def _probe_k8s_pvc_and_pv(
    cluster_id: str,
    volume: StorageVolume,
) -> tuple[dict[str, Any] | None, bool, dict[str, Any] | None, bool]:
    """Probe PVC and PV independently so cluster-scoped PV 403 does not discard PVC status."""
    pvc_name = volume.pvc_name or _pvc_name(volume)
    pv_name = (
        volume.pv_name
        if volume.pv_name is not None
        else (_pv_name(volume) if volume.kind != StorageVolumeKind.DYNAMIC_PVC else None)
    )
    pvc_obj: dict[str, Any] | None = None
    pvc_forbidden = False
    try:
        pvcs = await _list_cluster_resources_strict(
            "persistentvolumeclaims",
            namespace=pvc_namespace(volume),
            cluster_id=cluster_id,
        )
        pvc_obj = next((item for item in pvcs if (item.get("metadata") or {}).get("name") == pvc_name), None)
    except (StorageUnauthorizedError, FileNotFoundError):
        raise
    except StoragePermissionError:
        pvc_forbidden = True

    pv_obj: dict[str, Any] | None = None
    pv_forbidden = False
    if pv_name:
        try:
            pvs = await _list_cluster_resources_strict("persistentvolumes", cluster_id=cluster_id)
            pv_obj = next((item for item in pvs if (item.get("metadata") or {}).get("name") == pv_name), None)
        except (StorageUnauthorizedError, FileNotFoundError):
            raise
        except StoragePermissionError:
            pv_forbidden = True
    return pvc_obj, pvc_forbidden, pv_obj, pv_forbidden


async def _can_manage_pvc_in_namespace(cluster_id: str, namespace: str) -> bool:
    """Return whether kubeconfig can get/create/patch PVCs in ``namespace`` (best-effort)."""
    from llm_d_lens.cluster.capabilities import CheckRule

    rules = [
        CheckRule(verb="get", api_group="", resource="persistentvolumeclaims", scope="namespace", namespace=namespace),
        CheckRule(
            verb="create",
            api_group="",
            resource="persistentvolumeclaims",
            scope="namespace",
            namespace=namespace,
        ),
        CheckRule(
            verb="patch",
            api_group="",
            resource="persistentvolumeclaims",
            scope="namespace",
            namespace=namespace,
        ),
    ]
    try:
        answers = await _submit_storage_ssar(cluster_id, rules)
    except StorageUnauthorizedError:
        raise
    except Exception:
        return False
    return bool(answers) and all(answers.values())


async def verify_create_volume(
    request: StorageVolumeCreateVerifyRequest,
    *,
    service: StorageVolumeService,
    owner_user_id: str | None = None,
) -> StorageCreateVerifyResponse:
    """Verify Orchestration administrator setup for a new volume and register it in Lens."""
    assert request.volume_id is not None  # validated by StorageVolumeCreateVerifyRequest
    request = resolve_create_request_namespace(request)
    existing = service.get(request.volume_id)
    if existing is not None:
        if reusable_volume(existing, request):
            return StorageCreateVerifyResponse(
                verified=True,
                status="verified",
                verificationSource="kubernetes",
                canConfirmManually=False,
                pvcPhase="Bound" if existing.status == StorageVolumeStatus.READY else None,
                pvPhase="Bound" if (existing.pv_name and existing.status == StorageVolumeStatus.READY) else None,
                message=f"Storage volume '{existing.name}' is already registered.",
                volume=existing.api_payload(in_use_count=len(list_execution_refs(existing.id))),
            )
        raise StorageVolumeConflictError(
            f"Storage volume id '{request.volume_id}' already exists with a different spec.",
            code="storage_volume_id_conflict",
            title="Storage volume id conflict",
        )

    existing_same_cluster = [item for item in service.list() if item.cluster_id == request.cluster_id]
    existing_names = {item.name.strip().lower() for item in existing_same_cluster}
    requested_name = request.name.strip()
    if requested_name:
        if requested_name.lower() in existing_names:
            raise StorageVolumeConflictError(
                f"A storage volume named '{requested_name}' already exists on this cluster. Choose a different name.",
                code="storage_volume_name_conflict",
                title="Storage name already in use",
            )
        name = requested_name
    else:
        name = f"storage-{request.kind.value}"
        if name.lower() in existing_names:
            suffix = 2
            while f"{name}-{suffix}".lower() in existing_names:
                suffix += 1
            name = f"{name}-{suffix}"

    pvc_name = f"prism-storage-{request.volume_id}"
    pv_name = None if request.kind == StorageVolumeKind.DYNAMIC_PVC else pvc_name
    candidate = StorageVolume(
        id=request.volume_id,
        clusterId=request.cluster_id,
        name=name,
        kind=request.kind,
        status=StorageVolumeStatus.READY,
        capacity=request.capacity,
        readOnly=request.read_only,
        purposes=request.purposes,
        localDisk=request.local_disk,
        nfs=request.nfs,
        dynamicPvc=request.dynamic_pvc,
        pvcName=pvc_name,
        pvName=pv_name,
    )

    async def _persist_ready(
        source: Literal["kubernetes", "prometheus", "manual"],
        *,
        pvc_phase: str | None = None,
        pv_phase: str | None = None,
        message: str,
    ) -> StorageCreateVerifyResponse:
        if candidate.kind == StorageVolumeKind.LOCAL_DISK:
            try:
                candidate.known_nodes = await _ready_schedulable_node_names(request.cluster_id)
            except Exception:
                candidate.known_nodes = []
        try:
            saved = service._store.create(candidate)
        except StorageVolumeStoreError as error:
            raced = service.get(request.volume_id)
            if raced is not None and reusable_volume(raced, request):
                return StorageCreateVerifyResponse(
                    verified=True,
                    status="verified",
                    verificationSource=source,
                    canConfirmManually=False,
                    pvcPhase=pvc_phase,
                    pvPhase=pv_phase,
                    message=message,
                    volume=raced.api_payload(in_use_count=len(list_execution_refs(raced.id))),
                )
            raise StorageVolumeConflictError(
                str(error),
                code="storage_volume_id_conflict",
                title="Storage volume id conflict",
            ) from error
        if owner_user_id:
            service._store.set_owner(saved.id, owner_user_id)
        return StorageCreateVerifyResponse(
            verified=True,
            status="verified",
            verificationSource=source,
            canConfirmManually=False,
            pvcPhase=pvc_phase,
            pvPhase=pv_phase,
            message=message,
            volume=saved.api_payload(in_use_count=len(list_execution_refs(saved.id))),
        )

    target_ns = pvc_namespace(candidate)
    pvc_obj, pvc_forbidden, pv_obj, pv_forbidden = await _probe_k8s_pvc_and_pv(request.cluster_id, candidate)
    if not pvc_forbidden:
        just_applied_pvc = False
        if (
            pvc_obj is None
            and candidate.kind in (StorageVolumeKind.LOCAL_DISK, StorageVolumeKind.NFS)
            and await _can_manage_pvc_in_namespace(request.cluster_id, target_ns)
        ):
            try:
                await _kubectl_apply_list([pvc_manifest(candidate)], cluster_id=request.cluster_id)
                just_applied_pvc = True
            except (StorageVolumeProvisionError, TimeoutError):
                logger.debug(
                    "event=verify_create_pvc_apply_failed volume_id=%s namespace=%s",
                    candidate.id,
                    target_ns,
                    exc_info=True,
                )
        initial_phase = str((pvc_obj.get("status") or {}).get("phase") or "Unknown") if pvc_obj else None
        if just_applied_pvc or (pvc_obj is not None and initial_phase == "Pending"):
            deadline = time.monotonic() + _VERIFY_PVC_WAIT_SECONDS
            while True:
                try:
                    pvcs = await _list_cluster_resources_strict(
                        "persistentvolumeclaims",
                        namespace=target_ns,
                        cluster_id=request.cluster_id,
                    )
                except (StorageUnauthorizedError, FileNotFoundError):
                    raise
                except StoragePermissionError:
                    break
                polled = next(
                    (item for item in pvcs if (item.get("metadata") or {}).get("name") == pvc_name),
                    None,
                )
                if polled is not None:
                    pvc_obj = polled
                    if str((pvc_obj.get("status") or {}).get("phase") or "") == "Bound":
                        break
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(_VERIFY_PVC_POLL_INTERVAL)
            if (
                not pv_forbidden
                and pv_name
                and pvc_obj is not None
                and str((pvc_obj.get("status") or {}).get("phase") or "") == "Bound"
                and (pv_obj is None or str((pv_obj.get("status") or {}).get("phase") or "") != "Bound")
            ):
                try:
                    pvs = await _list_cluster_resources_strict("persistentvolumes", cluster_id=request.cluster_id)
                    pv_obj = next((item for item in pvs if (item.get("metadata") or {}).get("name") == pv_name), None)
                except (StorageUnauthorizedError, FileNotFoundError):
                    raise
                except StoragePermissionError:
                    pv_forbidden = True

        pvc_phase = str((pvc_obj.get("status") or {}).get("phase") or "Unknown") if pvc_obj else None
        pv_phase = str((pv_obj.get("status") or {}).get("phase") or "Unknown") if pv_obj else None
        bound_volume_name = str((pvc_obj.get("spec") or {}).get("volumeName") or "") if pvc_obj else ""
        pv_mismatch_message: str | None = None
        if candidate.kind == StorageVolumeKind.DYNAMIC_PVC:
            pv_ok = True
        elif pv_forbidden:
            pv_ok = bound_volume_name == pv_name
            if pvc_phase == "Bound" and not pv_ok:
                pv_mismatch_message = f"PVC {pvc_name} is Bound to a different PersistentVolume; expected '{pv_name}'."
        else:
            claim_ref = (pv_obj.get("spec") or {}).get("claimRef") if pv_obj is not None else None
            claim_ref_ok = not (isinstance(claim_ref, Mapping) and claim_ref) or (
                claim_ref.get("namespace") == target_ns and claim_ref.get("name") == pvc_name
            )
            pv_ok = bound_volume_name == pv_name and pv_obj is not None and pv_phase == "Bound" and claim_ref_ok
            if pvc_phase == "Bound" and not pv_ok:
                if bound_volume_name != pv_name:
                    pv_mismatch_message = (
                        f"PVC {pvc_name} is Bound to a different PersistentVolume; expected '{pv_name}'."
                    )
                elif not claim_ref_ok:
                    pv_mismatch_message = (
                        f"PersistentVolume '{pv_name}' claimRef does not match '{target_ns}/{pvc_name}' "
                        "(Bound to a different PersistentVolume claim)."
                    )
                else:
                    pv_mismatch_message = f"PVC {pvc_name} is Bound, waiting for PersistentVolume '{pv_name}' to bind."

        if pvc_obj is not None and pvc_phase == "Bound" and pv_ok:
            return await _persist_ready(
                "kubernetes",
                pvc_phase=pvc_phase,
                pv_phase=pv_phase,
                message=f"Verified PVC {pvc_name} is Bound in Kubernetes.",
            )
        if pvc_obj is not None:
            if pvc_phase == "Bound" and not pv_ok:
                pending_message = pv_mismatch_message or (
                    f"PVC {pvc_name} is Bound, waiting for PersistentVolume '{pv_name}' to bind."
                )
            else:
                pending_message = f"PVC {pvc_name} exists in namespace '{target_ns}' with phase '{pvc_phase}', " + (
                    f"waiting for PersistentVolume '{pv_name}' to bind." if pv_name else "waiting for it to bind."
                )
            return StorageCreateVerifyResponse(
                verified=False,
                status="pending",
                verificationSource="kubernetes",
                canConfirmManually=False,
                pvcPhase=pvc_phase,
                pvPhase=pv_phase,
                message=pending_message,
            )
        return StorageCreateVerifyResponse(
            verified=False,
            status="not_found",
            verificationSource="kubernetes",
            canConfirmManually=False,
            pvcPhase=None,
            pvPhase=pv_phase,
            message=f"PVC {pvc_name} was not found in namespace '{target_ns}'.",
        )

    assert pvc_forbidden
    prom_reachable, _, prom_statuses, _, _ = await _probe_prometheus_storage_statuses(request.cluster_id, [candidate])
    prom_entry = prom_statuses.get(candidate.id)
    prom_claims = (prom_entry or {}).get("persistentVolumeClaims") or []
    if prom_claims:
        pvc_dict = prom_claims[0]
        pvc_phase = pvc_dict.get("phase")
        pv_dict = pvc_dict.get("persistentVolume")
        pv_phase = pv_dict.get("phase") if pv_dict else None
        if candidate.kind == StorageVolumeKind.DYNAMIC_PVC:
            pv_ok = True
        else:
            pv_ok = pv_phase == "Bound" and pvc_dict.get("volumeName") == pv_name
        if pvc_phase == "Bound" and pv_ok:
            return await _persist_ready(
                "prometheus",
                pvc_phase=pvc_phase,
                pv_phase=pv_phase,
                message=f"Verified PVC {pvc_name} is Bound via Prometheus metrics.",
            )
        if pvc_phase == "Pending" or (pvc_phase == "Bound" and not pv_ok):
            prom_message = (
                f"PVC {pvc_name} is Bound to '{pvc_dict.get('volumeName')}' in Prometheus metrics; "
                f"expected PersistentVolume '{pv_name}'."
                if (
                    candidate.kind != StorageVolumeKind.DYNAMIC_PVC
                    and pvc_phase == "Bound"
                    and pvc_dict.get("volumeName")
                    and pvc_dict.get("volumeName") != pv_name
                )
                else (
                    f"PVC {pvc_name} is currently '{pvc_phase}' in Prometheus metrics; "
                    "wait for it to bind and re-check."
                )
            )
            return StorageCreateVerifyResponse(
                verified=False,
                status="pending",
                verificationSource="prometheus",
                canConfirmManually=False,
                pvcPhase=pvc_phase,
                pvPhase=pv_phase,
                message=prom_message,
            )

    if request.force_register:
        logger.info(
            "event=storage_volume_manual_create_confirmed volume_id=%s cluster_id=%s",
            candidate.id,
            candidate.cluster_id,
        )
        return await _persist_ready(
            "manual",
            message=(
                "Registered storage volume after confirmation that an Orchestration administrator ran the setup script."
            ),
        )

    if prom_reachable:
        return StorageCreateVerifyResponse(
            verified=False,
            status="not_found",
            verificationSource="prometheus",
            canConfirmManually=True,
            message=(
                f"PVC {pvc_name} was not yet observed in Prometheus metrics. Wait ~30s for the next Prometheus scrape "
                "and re-check, or confirm that an Orchestration administrator has run the "
                "Orchestration administrator setup script."
            ),
        )
    return StorageCreateVerifyResponse(
        verified=False,
        status="unverifiable",
        verificationSource="unavailable",
        canConfirmManually=True,
        message=(
            "Kubernetes reads are restricted and Prometheus metrics are unavailable. Confirm that an Orchestration "
            "administrator has run the Orchestration administrator setup script to register this volume in Lens."
        ),
    )


async def _can_run_user_scoped_delete(
    cluster_id: str,
    volume: StorageVolume,
    *,
    keep_model_files: bool,
) -> bool:
    """Return whether kubeconfig can clean up the volume's namespaced Jobs and PVC."""
    ns = pvc_namespace(volume)
    rules = []
    if volume.pvc_name:
        rules.extend([rule for rule in _storage_delete_rules(ns) if rule.resource == "persistentvolumeclaims"])
    if not keep_model_files and list_model_cache_refs(volume.id):
        rules.extend([rule for rule in _storage_delete_rules(ns) if rule.resource in {"jobs", "pods"}])
    if not rules:
        return False
    try:
        answers = await _submit_storage_ssar(cluster_id, rules)
    except StorageUnauthorizedError:
        raise
    except Exception:
        return False
    return bool(answers) and all(answers.values())


async def storage_objects_removed(volume: StorageVolume) -> bool:
    """Read-only check that the volume's PVC/PV are verifiably gone.

    Uses the same two sources as :func:`verify_delete_volume`: direct
    Kubernetes reads where the kubeconfig permits them, and Prometheus
    storage metrics for objects it cannot read. Returns ``False`` whenever
    absence cannot be proven, so a caller never deletes the record on a guess.
    """
    if volume.pvc_name is None and volume.pv_name is None:
        return True
    try:
        pvc_obj, pvc_forbidden, pv_obj, pv_forbidden = await _probe_k8s_pvc_and_pv(volume.cluster_id, volume)
    except StorageUnauthorizedError:
        raise
    except FileNotFoundError:
        return True
    pv_name = volume.pv_name or (_pv_name(volume) if volume.kind != StorageVolumeKind.DYNAMIC_PVC else "")
    if not pvc_forbidden and pvc_obj is not None:
        return False
    if not pv_forbidden and pv_obj is not None:
        return False
    if not pvc_forbidden and not pv_forbidden:
        return True
    try:
        (
            prom_reachable,
            ksm_present,
            prom_statuses,
            found_pvs,
            pv_metric_present,
        ) = await _probe_prometheus_storage_statuses(
            volume.cluster_id,
            [volume],
            check_ksm_presence=True,
        )
    except StorageUnauthorizedError:
        raise
    except Exception:  # noqa: BLE001 - unverifiable means "not proven gone"
        return False
    if not (prom_reachable and ksm_present):
        return False
    if pv_forbidden and not pv_metric_present:
        # KSM can serve PVC metrics while its PV collector is disabled; an
        # empty found_pvs is then not evidence the PV is gone.
        return False
    pvc_present = (
        False
        if (not pvc_forbidden and pvc_obj is None)
        else bool((prom_statuses.get(volume.id) or {}).get("persistentVolumeClaims"))
    )
    pv_present = bool(pv_name and pv_name in found_pvs)
    return not pvc_present and not pv_present


async def _delete_namespaced_volume_objects(
    volume: StorageVolume,
    *,
    cluster_id: str,
    delete_pvc: bool,
) -> None:
    """Delete Model Cache Jobs and optionally the volume's home PVC in ``pvc_namespace(volume)``."""
    from llm_d_lens.model_cache.jobs import delete_jobs_for_volume

    try:
        runner = scoped_runner(cluster_id)
    except FileNotFoundError:
        return
    await delete_jobs_for_volume(volume, cluster_id=cluster_id, runner=runner)
    if delete_pvc and volume.pvc_name:
        pvc_result = await runner.run(
            [
                "kubectl",
                "delete",
                "pvc",
                volume.pvc_name,
                "--namespace",
                pvc_namespace(volume),
                "--ignore-not-found=true",
            ],
            timeout=30,
        )
        if not pvc_result.ok:
            detail = (pvc_result.stderr or pvc_result.stdout or "").strip()
            if _is_unauthorized_error_text(detail):
                raise StorageUnauthorizedError(_redact_storage_error(detail))


async def verify_delete_volume(
    volume_id: str,
    request: StorageVolumeDeleteVerifyRequest,
    *,
    service: StorageVolumeService,
) -> StorageDeleteVerifyResponse:
    """Verify Orchestration administrator cleanup and remove the Lens storage volume record."""
    volume = service._store.get(volume_id)
    if volume is None:
        raise StorageVolumeStoreError(f"storage volume not found: {volume_id}")
    refs = list_execution_refs(volume_id)
    if refs:
        raise StorageVolumeInUseError(refs)

    async def _finalize_verified_delete(
        source: Literal["kubernetes", "prometheus", "manual"],
        message: str,
    ) -> StorageDeleteVerifyResponse:
        try:
            await delete_model_cache_entries_for_volume(volume_id, keep_model_files=True)
        except FileNotFoundError:
            from llm_d_lens.model_cache.store import default_store as default_mc_store

            mc_store = default_mc_store()
            for entry in mc_store.list_for_volume(volume_id):
                mc_store.delete(entry.id)
        _mark_planned_storage_deleted(volume, store=service._store)
        service._store.delete(volume_id)
        return StorageDeleteVerifyResponse(
            verified=True,
            deleted=True,
            status="deleted",
            verificationSource=source,
            canConfirmManually=False,
            message=message,
        )

    if volume.pvc_name is None and volume.pv_name is None:
        return await _finalize_verified_delete(
            "kubernetes",
            f"Deleted storage volume '{volume.name}' (no Kubernetes PVC or PV objects were registered).",
        )

    if request.keeps_kubernetes_objects:
        try:
            keep_runner = scoped_runner(volume.cluster_id)
        except FileNotFoundError:
            keep_runner = None
        if keep_runner is not None:
            await annotate_retained_pvc_source(volume, runner=keep_runner)
        return await _finalize_verified_delete(
            "kubernetes",
            f"Deleted the Lens storage record for '{volume.name}'; its PersistentVolume and "
            "PersistentVolumeClaim were kept in Kubernetes.",
        )

    try:
        pvc_obj, pvc_forbidden, pv_obj, pv_forbidden = await _probe_k8s_pvc_and_pv(volume.cluster_id, volume)
    except StorageUnauthorizedError:
        raise
    except FileNotFoundError:
        return await _finalize_verified_delete(
            "kubernetes",
            f"Deleted storage volume '{volume.name}' (cluster registration was removed).",
        )

    if not pvc_forbidden and await _can_run_user_scoped_delete(
        volume.cluster_id,
        volume,
        keep_model_files=request.keep_model_files,
    ):
        pvc_phase = str((pvc_obj.get("status") or {}).get("phase") or "") if pvc_obj is not None else None
        if (
            pvc_obj is not None
            and pvc_phase == "Bound"
            and not request.keep_model_files
            and list_model_cache_refs(volume.id)
        ):
            await delete_model_cache_entries_for_volume(volume_id, keep_model_files=False)
        had_pvc = pvc_obj is not None
        await _delete_namespaced_volume_objects(
            volume,
            cluster_id=volume.cluster_id,
            delete_pvc=had_pvc,
        )
        pvc_obj, pvc_forbidden, pv_obj, pv_forbidden = await _probe_k8s_pvc_and_pv(volume.cluster_id, volume)
        if (
            had_pvc
            and not pv_forbidden
            and pv_obj is not None
            and (pv_obj.get("metadata") or {}).get("deletionTimestamp")
        ):
            deadline = time.monotonic() + _VERIFY_DELETE_PV_WAIT_SECONDS
            while time.monotonic() < deadline:
                await asyncio.sleep(_VERIFY_DELETE_PV_POLL_INTERVAL)
                pvc_obj, pvc_forbidden, pv_obj, pv_forbidden = await _probe_k8s_pvc_and_pv(
                    volume.cluster_id,
                    volume,
                )
                if pv_forbidden or pv_obj is None:
                    break

    pv_name = volume.pv_name or (_pv_name(volume) if volume.kind != StorageVolumeKind.DYNAMIC_PVC else "")
    if not pvc_forbidden and not pv_forbidden:
        if pvc_obj is None and pv_obj is None:
            return await _finalize_verified_delete(
                "kubernetes",
                f"Verified Kubernetes PVC/PV resources are removed and deleted '{volume.name}'.",
            )
        remaining = []
        if pvc_obj is not None:
            remaining.append(f"PVC {volume.pvc_name or _pvc_name(volume)}")
        if pv_obj is not None:
            remaining.append(f"PV {volume.pv_name or _pv_name(volume)}")
        return StorageDeleteVerifyResponse(
            verified=False,
            deleted=False,
            status="still_present",
            verificationSource="kubernetes",
            canConfirmManually=False,
            message=(
                f"Kubernetes resources are still present ({', '.join(remaining)}). "
                "Have an Orchestration administrator run the Orchestration administrator cleanup script, "
                "then re-check."
            ),
        )

    if not pvc_forbidden and pvc_obj is not None:
        return StorageDeleteVerifyResponse(
            verified=False,
            deleted=False,
            status="still_present",
            verificationSource="kubernetes",
            canConfirmManually=False,
            message=(
                f"Kubernetes resources are still present (PVC {volume.pvc_name or _pvc_name(volume)}). "
                "Have an Orchestration administrator run the Orchestration administrator cleanup script, "
                "then re-check."
            ),
        )

    prom_reachable, ksm_present, prom_statuses, found_pvs, pv_metric_present = await _probe_prometheus_storage_statuses(
        volume.cluster_id,
        [volume],
        check_ksm_presence=True,
    )
    pvc_present = (
        False
        if (not pvc_forbidden and pvc_obj is None)
        else bool((prom_statuses.get(volume.id) or {}).get("persistentVolumeClaims"))
    )
    pv_present = bool(pv_name and pv_name in found_pvs)
    # An unreadable PV is only "gone" when KSM actually serves PV metrics.
    pv_absence_proven = not pv_forbidden or pv_metric_present

    if prom_reachable and ksm_present and pv_absence_proven and not pvc_present and not pv_present:
        return await _finalize_verified_delete(
            "prometheus",
            f"Verified via Prometheus metrics that PVC/PV resources are gone and deleted '{volume.name}'.",
        )

    if request.confirm_cleanup:
        logger.info(
            "event=storage_volume_manual_delete_confirmed volume_id=%s cluster_id=%s",
            volume.id,
            volume.cluster_id,
        )
        return await _finalize_verified_delete(
            "manual",
            f"Deleted storage volume '{volume.name}' from Lens after Orchestration administrator cleanup confirmation.",
        )

    if prom_reachable and (pvc_present or pv_present):
        return StorageDeleteVerifyResponse(
            verified=False,
            deleted=False,
            status="still_present",
            verificationSource="prometheus",
            canConfirmManually=True,
            message=(
                "Prometheus still reports PVC/PV series for this volume. Wait ~30s for the next scrape after "
                "running the Orchestration administrator cleanup script, or confirm cleanup below."
            ),
        )

    return StorageDeleteVerifyResponse(
        verified=False,
        deleted=False,
        status="unverifiable",
        verificationSource="unavailable",
        canConfirmManually=True,
        message=(
            "Kubernetes reads are restricted and Prometheus storage metrics are unavailable to verify deletion. "
            "Confirm that an Orchestration administrator has run the Orchestration administrator cleanup script "
            "to delete this Lens record."
        ),
    )
