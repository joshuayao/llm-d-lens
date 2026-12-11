"""Service layer wiring Model Cache requests to the store, storage volumes, and Jobs.

See ``docs/fern/pages/api-reference/model-cache.mdx`` for the full request
flow and the Storage-module delete guard this module exposes
(``list_entries_for_volume``).
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from llm_d_lens.model_cache import jobs
from llm_d_lens.model_cache.contracts import (
    HuggingFaceSource,
    ModelCacheCreateRequest,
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
from llm_d_lens.model_cache.jobs import ModelCacheJobError
from llm_d_lens.model_cache.store import ModelCacheStore, ModelCacheStoreError, default_store
from llm_d_lens.storage.contracts import StorageVolume, StorageVolumeKind, StorageVolumePurpose, StorageVolumeStatus
from llm_d_lens.storage.service import get_ready_volume

# Bounds on how long a Storage volume delete cascade waits for each Model
# Cache entry's own delete Job to actually finish removing files before
# moving on to the next entry / the volume's own PV/PVC teardown. Best-effort
# only: ``delete_volume_objects`` force-deletes any still-running Jobs before
# it deletes the PVC regardless, so a timeout here never blocks the volume
# delete forever -- it just means that entry's files may not be fully gone
# yet when the volume disappears.
_DELETE_WAIT_TIMEOUT_SECONDS = 300
_DELETE_WAIT_POLL_SECONDS = 2

_FAILURE_STATUSES = frozenset({"failed"})
_IN_PROGRESS_STATUSES = frozenset({"pending", "downloading"})
_STALE_SCAN_FAILURE_DETAIL = "model files not found on storage volume during scan"
_LOG_ERROR_PATTERN = re.compile(
    r"PermissionError|OSError|Permission denied|Read-only file system|No space left on device|"
    r"401 Client Error|403 Client Error|404 Client Error|GatedRepo|RepositoryNotFound|"
    r"ConnectionError|TimeoutError|Error:|Exception:",
    re.I,
)
_NO_LOGS_PREFIX = "no logs available"
_SECRET_PATTERNS = (
    (re.compile(r"hf_[A-Za-z0-9]{10,}"), "hf_***"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1***"),
    (re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@"), r"\1***:***@"),
)


def _redact_log_line(line: str) -> str:
    redacted = line
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _extract_log_error(logs: str) -> str | None:
    """Return the most informative single-line error from a failed Job's pod logs."""
    lines = [line.strip() for line in (logs or "").splitlines() if line.strip()]
    if not lines:
        return None
    if len(lines) == 1 and lines[0].lower().startswith(_NO_LOGS_PREFIX):
        return None
    for line in reversed(lines):
        if _LOG_ERROR_PATTERN.search(line):
            return _redact_log_line(line)[:240]
    last = lines[-1]
    if last.lower().startswith(_NO_LOGS_PREFIX):
        return None
    return _redact_log_line(last)[:240]


async def _build_failure_detail(
    entry: ModelCacheEntry,
    *,
    volume: StorageVolume,
    action: str,
    failed_nodes: list[str],
) -> str:
    sorted_nodes = sorted(failed_nodes)
    base = f"failed on node(s): {', '.join(sorted_nodes)}" if sorted_nodes else "failed"
    if sorted_nodes:
        try:
            logs = await jobs.tail_logs(entry, volume=volume, node=sorted_nodes[0], action=action, tail_lines=40)
        except Exception:  # noqa: BLE001 - log tailing is best-effort enrichment on status poll
            logs = ""
        excerpt = _extract_log_error(logs)
        if excerpt:
            return f"{base} — {excerpt}"[:500]
    node_detail = next(
        (
            progress.failure_detail.strip()
            for progress in entry.node_progress
            if progress.status == "failed"
            and progress.failure_detail
            and progress.failure_detail.strip().lower() != "job failed"
        ),
        None,
    )
    if node_detail:
        return f"{base} — {node_detail}"[:500]
    return base


# Entries in these lifecycle states already have a Job actively mutating
# node_progress; a node-drift check/fix would race with it, so they're
# skipped by both the read-time drift check and the sync actions below.
_BUSY_STATUSES = frozenset(
    {
        ModelCacheEntryStatus.PENDING,
        ModelCacheEntryStatus.DOWNLOADING,
        ModelCacheEntryStatus.DELETING,
    }
)

_DELETE_OWNERSHIP_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


def _delete_ownership_lock() -> asyncio.Lock:
    """Return the in-process delete-ownership lock for the active event loop."""
    loop = asyncio.get_running_loop()
    lock = _DELETE_OWNERSHIP_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _DELETE_OWNERSHIP_LOCKS[loop] = lock
    return lock


def _cluster_token_source(cluster_id: str) -> TokenSource:
    """The HF token saved with the cluster at creation time (wizard HF_TOKEN step).

    Model cache downloads follow the cluster's token so the caller never has to
    pick one; falls back to unauthenticated when the cluster has none recorded.
    """
    from llm_d_lens.cluster.registry import get_cluster  # noqa: PLC0415

    cluster = get_cluster(cluster_id)
    namespace = getattr(cluster, "hf_token_secret_namespace", None) if cluster else None
    name = getattr(cluster, "hf_token_secret_name", None) if cluster else None
    if namespace and name:
        return TokenSource(mode=TokenSourceMode.EXISTING_SECRET, namespace=namespace, name=name)
    return TokenSource(mode=TokenSourceMode.NONE)


@dataclass(frozen=True)
class ModelCacheImportResult:
    """Entries created by a volume scan plus the per-node scan outcomes."""

    entries: list[ModelCacheEntry]
    nodes: tuple[jobs.NodeScanOutcome, ...] = ()


class ModelCacheNotFoundError(Exception):
    """Raised when a model cache entry does not exist."""


class ModelCatalogNotSupportedError(Exception):
    """Raised when a request names the not-yet-implemented Model Catalog source."""


class ModelCacheVolumePurposeError(Exception):
    """Raised when a volume is ready but not tagged for model-cache use."""


class ModelCacheInvalidStateError(Exception):
    """Raised when an operation is attempted against an entry in the wrong status."""


class ModelCacheEntryExistsError(Exception):
    """Raised when the chosen storage volume already holds the requested model.

    Carries the existing entry so the API can tell the caller what is already
    there (downloaded, in flight, or failed) and let a human decide whether to
    download it again with ``force``.
    """

    def __init__(self, entry: ModelCacheEntry) -> None:
        self.entry = entry
        super().__init__(f"'{entry.source.display_name()}' is already on this storage volume (status: {entry.status})")


def _is_missing_entry_error(store: ModelCacheStore, entry_id: str, error: ModelCacheStoreError) -> bool:
    """Return True when a store save failure reflects a concurrently deleted record."""
    if "model cache entry not found" in str(error).lower():
        return True
    try:
        return store.get(entry_id) is None
    except Exception:
        return False


def _save_if_present(store: ModelCacheStore, entry: ModelCacheEntry) -> ModelCacheEntry | None:
    """Save ``entry`` unless it was concurrently removed from ``store``."""
    if store.get(entry.id) is None:
        return None
    try:
        saved = store.save(entry)
    except ModelCacheStoreError as error:
        if _is_missing_entry_error(store, entry.id, error):
            return None
        raise
    return entry if saved is None else saved


def _overall_status(entry: ModelCacheEntry) -> ModelCacheEntryStatus:
    statuses = {progress.status for progress in entry.node_progress}
    if not statuses:
        return entry.status
    if statuses <= {"ready"}:
        return ModelCacheEntryStatus.READY
    if statuses & _FAILURE_STATUSES and not (statuses & _IN_PROGRESS_STATUSES):
        return ModelCacheEntryStatus.FAILED
    return entry.status


async def _refresh(entry: ModelCacheEntry, *, store: ModelCacheStore) -> ModelCacheEntry | None:
    """Refresh an in-progress entry from its live Job(s); called lazily on read.

    Returns ``None`` if a delete Job finished successfully or the entry was
    concurrently deleted from the store while polling Jobs. Also self-heals a
    ``deleting`` entry whose delete Job was never actually created (see
    ``jobs.ensure_delete_started``), which would otherwise be stuck forever
    since the frontend disables its own Delete button once an entry is
    already ``deleting``.
    """
    before = entry.model_copy(deep=True)
    if entry.status == ModelCacheEntryStatus.READY and any(
        progress.status in _IN_PROGRESS_STATUSES for progress in entry.node_progress
    ):
        # Repairs entries saved as ready while their download Jobs were still running.
        entry.status = ModelCacheEntryStatus.DOWNLOADING
    if entry.status not in (ModelCacheEntryStatus.DOWNLOADING, ModelCacheEntryStatus.DELETING):
        return entry
    volume = get_or_none_volume(entry.storage_volume_id)
    if volume is None:
        return entry
    poll_status = entry.status
    expected_db_statuses = {before.status, poll_status}
    action = "delete" if poll_status == ModelCacheEntryStatus.DELETING else "download"
    if poll_status == ModelCacheEntryStatus.DELETING:
        async with _delete_ownership_lock():
            latest = store.get(entry.id)
            if latest is None:
                return None
            if latest.status not in expected_db_statuses:
                return latest
            if not _files_owned(entry, volume, entries_for_volume=store.list_for_volume):
                store.delete(entry.id)
                return None
        try:
            entry = await jobs.ensure_delete_started(entry, volume=volume)
        except ModelCacheJobError as error:
            latest = store.get(entry.id)
            if latest is None:
                return None
            if latest.status not in expected_db_statuses:
                return latest
            entry.status = ModelCacheEntryStatus.FAILED
            entry.failure_detail = f"delete failed: {str(error)[:480]}"
            return _save_if_present(store, entry)
        latest = store.get(entry.id)
        if latest is None:
            return None
        if latest.status not in expected_db_statuses:
            return latest
    entry = await jobs.poll_progress(entry, volume=volume, action=action)
    latest = store.get(entry.id)
    if latest is None:
        return None
    if latest.status not in expected_db_statuses:
        # Guard against overwriting a concurrent lifecycle transition (e.g.
        # DOWNLOADING -> DELETING) with stale Job polling state.
        return latest
    status = _overall_status(entry)
    if status == ModelCacheEntryStatus.READY and entry.status == ModelCacheEntryStatus.DELETING:
        store.delete(entry.id)
        return None
    if status != entry.status:
        entry.status = status
        if status == ModelCacheEntryStatus.FAILED:
            failed_nodes = [progress.node for progress in entry.node_progress if progress.status == "failed"]
            entry.failure_detail = await _build_failure_detail(
                entry, volume=volume, action=action, failed_nodes=failed_nodes
            )
    if entry == before:
        return entry
    return _save_if_present(store, entry)


def get_or_none_volume(volume_id: str) -> StorageVolume | None:
    from llm_d_lens.storage.service import default_service

    return default_service().get(volume_id)


_DELETABLE_NODE_STATUSES = frozenset({"ready", "downloading"})


def _physical_cluster_identity(cluster_id: str | None, cache: dict[str, str | None] | None = None) -> str | None:
    """API-server identity shared by cluster records; ``None`` when it cannot be proven."""
    if not cluster_id:
        return None
    if cache is not None and cluster_id in cache:
        return cache[cluster_id]
    identity: str | None = None
    try:
        from llm_d_lens.cluster import registry

        cluster = registry.get_cluster(cluster_id)
        if cluster is not None:
            identity = registry.kubeconfig_server_identity(registry.read_kubeconfig(cluster_id))
    except Exception:  # noqa: BLE001 - unknown identity must block shared-source deletion
        identity = None
    if cache is not None:
        cache[cluster_id] = identity
    return identity


def _volume_source_identity(
    volume: StorageVolume | None,
    *,
    cluster_identities: dict[str, str | None] | None = None,
) -> tuple[str, ...] | None:
    """Stable identity of the physical directory a volume exposes."""
    if volume is None:
        return None
    if volume.kind == StorageVolumeKind.LOCAL_DISK and volume.local_disk is not None:
        return (
            "local-disk",
            _physical_cluster_identity(volume.cluster_id, cluster_identities),
            os.path.normpath(volume.local_disk.host_path),
        )
    if volume.kind == StorageVolumeKind.NFS and volume.nfs is not None:
        return (
            "nfs",
            volume.nfs.server.strip().lower(),
            os.path.normpath(volume.nfs.path),
        )
    if volume.kind == StorageVolumeKind.DYNAMIC_PVC:
        # Dedicated claim: no other volume can expose the same directory.
        return ("dynamic-pvc", volume.id)
    return None


def _same_physical_source(left: tuple[str, ...] | None, right: tuple[str, ...] | None) -> bool:
    """Whether two source identities denote the same directory.

    Local-disk identity is shared whenever the normalized hostPath matches and
    either physical cluster identity is unknown; only two known, different
    clusters are treated as different physical directories.
    """
    if left is None or right is None or left[0] != right[0]:
        return False
    if left[0] == "local-disk":
        if left[2] != right[2]:
            return False
        return not (left[1] is not None and right[1] is not None and left[1] != right[1])
    if left[0] == "nfs":
        return left[1] == right[1] and left[2] == right[2]
    if left[0] == "dynamic-pvc":
        return left[1] == right[1]
    return False


def _present_cache_nodes(entry: ModelCacheEntry) -> list[str]:
    """Nodes where Lens has evidence this entry's directory exists."""
    return sorted(
        {
            progress.node
            for progress in entry.node_progress
            if progress.node != "*" and progress.status in _DELETABLE_NODE_STATUSES
        }
    )


def _cleanup_scope(
    volume: StorageVolume,
    *,
    entries_for_volume,
) -> tuple[tuple[str, ...] | None, tuple[tuple[tuple[str, ...], list[ModelCacheEntry]], ...]]:
    """Resolve the source volumes and per-cluster identities once per cleanup decision."""
    from llm_d_lens.storage.store import default_store as default_storage_store

    cluster_identities: dict[str, str | None] = {}
    target_identity = _volume_source_identity(volume, cluster_identities=cluster_identities)
    if target_identity is None:
        return None, ()
    matches: list[tuple[tuple[str, ...], list[ModelCacheEntry]]] = []
    for other in default_storage_store().list():
        if other.id == volume.id:
            continue
        other_identity = _volume_source_identity(other, cluster_identities=cluster_identities)
        if _same_physical_source(target_identity, other_identity):
            assert other_identity is not None
            surviving_entries = [
                other_entry
                for other_entry in entries_for_volume(other.id)
                if other_entry.status != ModelCacheEntryStatus.DELETING
            ]
            matches.append((other_identity, surviving_entries))
    return target_identity, tuple(matches)


def _files_owned(
    entry: ModelCacheEntry,
    volume: StorageVolume | None,
    *,
    entries_for_volume,
    scope: tuple[tuple[str, ...] | None, tuple[tuple[tuple[str, ...], list[ModelCacheEntry]], ...]] | None = None,
) -> bool:
    """Only Lens-downloaded files on an unshared source are safe to delete."""
    if entry.origin != ModelCacheOrigin.DOWNLOADED or volume is None or volume.adopted_foreign:
        return False
    target_identity, other_sources = (
        scope if scope is not None else _cleanup_scope(volume, entries_for_volume=entries_for_volume)
    )
    if target_identity is None:
        return False
    if any(
        other_entry.cache_path == entry.cache_path and other_entry.status != ModelCacheEntryStatus.DELETING
        for _, entries in other_sources
        for other_entry in entries
    ):
        return False
    return not (volume.kind == StorageVolumeKind.LOCAL_DISK and not _present_cache_nodes(entry))


def _volume_and_cluster_are_live(volume: StorageVolume) -> bool:
    """A background scan must not resurrect entries for a deleted volume/cluster."""
    from llm_d_lens.cluster.registry import get_cluster

    current = get_or_none_volume(volume.id)
    if current is None or current.cluster_id != volume.cluster_id:
        return False
    if current.status == StorageVolumeStatus.DELETING:
        return False
    return get_cluster(volume.cluster_id) is not None


def _require_model_cache_purpose(volume) -> None:
    if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
        raise ModelCacheVolumePurposeError(f"storage volume {volume.id} is not configured for model-cache purpose")


class ModelCacheService:
    """Facade combining the store, storage-volume lookups, and Job orchestration."""

    def __init__(self, store: ModelCacheStore | None = None) -> None:
        self._store = store or default_store()

    async def list(
        self, *, cluster_id: str | None = None, storage_volume_id: str | None = None
    ) -> list[ModelCacheEntry]:
        entries = []
        for entry in self._store.list():
            refreshed = await _refresh(entry, store=self._store)
            if refreshed is None:
                continue
            entries.append(refreshed)
        if cluster_id:
            entries = [entry for entry in entries if entry.cluster_id == cluster_id]
        if storage_volume_id:
            entries = [entry for entry in entries if entry.storage_volume_id == storage_volume_id]
        return entries

    async def get(self, entry_id: str) -> ModelCacheEntry:
        entry = self._store.get(entry_id)
        if entry is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        refreshed = await _refresh(entry, store=self._store)
        if refreshed is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        return refreshed

    async def request_download(self, request: ModelCacheCreateRequest) -> ModelCacheEntry:
        """Validate the request and register a pending entry (Jobs start async, see ``provision``)."""
        if request.source.kind == ModelSourceKind.MODEL_CATALOG:
            raise ModelCatalogNotSupportedError("model-catalog sources are not implemented yet")
        volume = await get_ready_volume(request.storage_volume_id, cluster_id=request.cluster_id)
        _require_model_cache_purpose(volume)
        source_display = request.source.display_name()
        existing = self._store.find_by_volume_and_source(volume.id, source_display)
        if existing and not request.force:
            raise ModelCacheEntryExistsError(existing)
        if existing and existing.status in (ModelCacheEntryStatus.PENDING, ModelCacheEntryStatus.DOWNLOADING):
            # A Job is already fetching exactly this model here; confirming the
            # prompt joins that download rather than starting a second one.
            return existing
        assert request.source.huggingface is not None  # enforced by ModelSourceKind check above
        # Downloads always use the cluster's saved HF token (never a user choice).
        token_source = _cluster_token_source(request.cluster_id)
        cache_path = hf_cache_path(request.source.huggingface.repo_id)
        if existing:
            existing.source = request.source
            existing.token_source = token_source
            existing.cache_path = cache_path
            existing.status = ModelCacheEntryStatus.PENDING
            existing.failure_detail = None
            existing.node_progress = []
            return self._store.save(existing)
        entry = ModelCacheEntry(
            clusterId=request.cluster_id,
            storageVolumeId=volume.id,
            source=request.source,
            tokenSource=token_source,
            cachePath=cache_path,
            origin=ModelCacheOrigin.DOWNLOADED,
        )
        return self._store.create(entry)

    async def provision(self, entry_id: str) -> None:
        """Kick off the download Job(s) for a pending entry (fire-and-forget background task)."""
        entry = self._store.get(entry_id)
        if entry is None or entry.status != ModelCacheEntryStatus.PENDING:
            return
        volume = get_or_none_volume(entry.storage_volume_id)
        if volume is None:
            entry.status = ModelCacheEntryStatus.FAILED
            entry.failure_detail = "storage volume no longer exists"
            _save_if_present(self._store, entry)
            return
        if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
            entry.status = ModelCacheEntryStatus.FAILED
            entry.failure_detail = "storage volume is not configured for model-cache purpose"
            _save_if_present(self._store, entry)
            return
        entry.status = ModelCacheEntryStatus.DOWNLOADING
        saved = _save_if_present(self._store, entry)
        if saved is None:
            return
        entry = saved
        # ``retry()`` trims node_progress down to only the previously-failed
        # nodes before flipping the entry back to PENDING; forward that
        # restriction here so a retry only re-downloads on those nodes
        # instead of re-targeting every ready node from scratch.
        retry_nodes = [progress.node for progress in entry.node_progress] or None
        try:
            updated = await jobs.start_download(entry, volume=volume, nodes=retry_nodes)
            error_detail = None
        except ModelCacheJobError as error:
            updated = entry
            error_detail = str(error)[:500]
        latest = self._store.get(entry_id)
        if latest is None or latest.status != ModelCacheEntryStatus.DOWNLOADING:
            return
        if error_detail is not None:
            updated.status = ModelCacheEntryStatus.FAILED
            updated.failure_detail = error_detail
        _save_if_present(self._store, updated)

    def retry(self, entry_id: str) -> ModelCacheEntry:
        entry = self._store.get(entry_id)
        if entry is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        if entry.status != ModelCacheEntryStatus.FAILED:
            raise ModelCacheInvalidStateError("only failed entries can be retried")
        volume = get_or_none_volume(entry.storage_volume_id)
        if volume is not None:
            _require_model_cache_purpose(volume)
        failed_nodes = [progress.node for progress in entry.node_progress if progress.status == "failed"]
        entry.node_progress = [progress for progress in entry.node_progress if progress.node in failed_nodes]
        entry.status = ModelCacheEntryStatus.PENDING
        entry.failure_detail = None
        return self._store.save(entry)

    async def request_delete(self, entry_id: str, *, keep_files: bool = False) -> ModelCacheEntry | None:
        """Delete an entry, skipping the mount-dependent cleanup Job when safe.

        An entry that never reached ``ready`` on any node has no confirmed
        data written to the shared cache path (it's still ``pending``,
        mid-``downloading``, or ``failed`` before ever completing), so there
        is nothing on the volume that requires mounting it to clean up.
        Removing it immediately (after best-effort deleting any of its
        download Jobs, which is a plain Kubernetes-API object delete and
        never itself requires the volume to mount) avoids forcing the user
        to wait on a delete Job that would mount the same volume a failed
        download Job already couldn't -- e.g. an NFS server rejecting the
        node. Only an entry that has actually written data (``ready`` on at
        least one node) goes through the ``deleting`` + ``provision_delete``
        Job flow, since that's the only case where real cleanup is needed.

        ``keep_files=True`` (the Storage volume delete flow's "keep model
        files" choice) takes the same immediate-removal path regardless of
        ``ever_ready``: the Model Cache *record* is dropped, but no cleanup
        Job that would ``rm -rf`` the model's files on the shared
        NFS/hostPath storage is ever created.

        Returns ``None`` when the entry was removed synchronously here.
        """
        volume_for_job_cleanup: StorageVolume | None = None
        deleted_entry: ModelCacheEntry | None = None
        async with _delete_ownership_lock():
            entry = self._store.get(entry_id)
            if entry is None:
                raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
            ever_ready = entry.status == ModelCacheEntryStatus.READY or any(
                progress.status == "ready" for progress in entry.node_progress
            )
            volume = get_or_none_volume(entry.storage_volume_id)
            delete_files = (
                not keep_files
                and ever_ready
                and volume is not None
                and _files_owned(entry, volume, entries_for_volume=self.list_entries_for_volume)
            )
            if not delete_files:
                # Imported/legacy/shared-source entries and entries with no proven
                # per-node copy are released from the registry only -- never deleted
                # from the shared underlying storage.
                self._store.delete(entry.id)
                deleted_entry = entry
                volume_for_job_cleanup = volume
            elif entry.status == ModelCacheEntryStatus.DELETING:
                return entry
            else:
                entry.status = ModelCacheEntryStatus.DELETING
                entry.failure_detail = None
                return _save_if_present(self._store, entry)
        if volume_for_job_cleanup is not None and deleted_entry is not None:
            await jobs.delete_jobs_for_entry(deleted_entry, volume=volume_for_job_cleanup)
        return None

    async def provision_delete(self, entry_id: str) -> None:
        async with _delete_ownership_lock():
            entry = self._store.get(entry_id)
            if entry is None or entry.status != ModelCacheEntryStatus.DELETING:
                return
            volume = get_or_none_volume(entry.storage_volume_id)
            if volume is None:
                # Storage volume is already gone; nothing left to clean up on disk.
                self._store.delete(entry.id)
                return
            if not _files_owned(entry, volume, entries_for_volume=self.list_entries_for_volume):
                # Ownership/sharing changed since request_delete (or this is a legacy
                # row): keep the files and drop only the registry record.
                self._store.delete(entry.id)
                return
        try:
            updated = await jobs.start_delete(entry, volume=volume)
            error_detail = None
        except ModelCacheJobError as error:
            updated = entry
            error_detail = f"delete failed: {str(error)[:480]}"
        latest = self._store.get(entry_id)
        if latest is None or latest.status != ModelCacheEntryStatus.DELETING:
            return
        if error_detail is not None:
            updated.status = ModelCacheEntryStatus.FAILED
            updated.failure_detail = error_detail
        _save_if_present(self._store, updated)

    async def compute_pending_sync(self, entries: list[ModelCacheEntry]) -> dict[str, list[str]]:
        """Return, per entry, cluster nodes never targeted by its downloads.

        Skips entries that already have a Job in flight (``_BUSY_STATUSES``)
        and volumes that are not ``local-disk`` (no per-node concept there).
        Node listings are cached per cluster id within this call so a batch
        of entries on the same cluster only pays for one ``kubectl get
        nodes`` regardless of how many entries/volumes it covers.
        """
        pending: dict[str, list[str]] = {}
        volume_cache: dict[str, StorageVolume | None] = {}
        node_cache: dict[str, list[str]] = {}
        for entry in entries:
            if entry.status in _BUSY_STATUSES:
                continue
            if entry.storage_volume_id not in volume_cache:
                volume_cache[entry.storage_volume_id] = get_or_none_volume(entry.storage_volume_id)
            volume = volume_cache[entry.storage_volume_id]
            if volume is None or volume.kind != StorageVolumeKind.LOCAL_DISK:
                continue
            if entry.cluster_id not in node_cache:
                node_cache[entry.cluster_id] = await jobs.target_nodes(entry.cluster_id, volume)
            missing = await jobs.missing_nodes(entry, volume, target_nodes=node_cache[entry.cluster_id])
            if missing:
                pending[entry.id] = missing
        return pending

    async def sync_nodes(self, entry_id: str) -> ModelCacheEntry:
        """Flip an entry back to DOWNLOADING if it has unsynced cluster nodes.

        The actual Job creation happens in ``provision_new_nodes`` (fired as
        a background task by the router, mirroring ``request_download``),
        so this only needs to do the synchronous state transition.
        """
        entry = self._store.get(entry_id)
        if entry is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        if entry.status in _BUSY_STATUSES:
            return entry
        volume = get_or_none_volume(entry.storage_volume_id)
        if volume is None or volume.kind != StorageVolumeKind.LOCAL_DISK:
            return entry
        if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
            return entry
        missing = await jobs.missing_nodes(entry, volume)
        latest = self._store.get(entry_id)
        if latest is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        if latest.status in _BUSY_STATUSES:
            return latest
        if not missing:
            return latest
        latest.status = ModelCacheEntryStatus.DOWNLOADING
        saved = _save_if_present(self._store, latest)
        if saved is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        return saved

    async def provision_new_nodes(self, entry_id: str) -> None:
        entry = self._store.get(entry_id)
        if entry is None or entry.status != ModelCacheEntryStatus.DOWNLOADING:
            return
        volume = get_or_none_volume(entry.storage_volume_id)
        if volume is None:
            entry.status = ModelCacheEntryStatus.FAILED
            entry.failure_detail = "storage volume no longer exists"
            _save_if_present(self._store, entry)
            return
        if StorageVolumePurpose.MODEL_CACHE not in volume.purposes:
            entry.status = ModelCacheEntryStatus.FAILED
            entry.failure_detail = "storage volume is not configured for model-cache purpose"
            _save_if_present(self._store, entry)
            return
        try:
            updated = await jobs.start_download_for_new_nodes(entry, volume=volume)
            error_detail = None
        except ModelCacheJobError as error:
            updated = None
            error_detail = str(error)[:500]
        latest = self._store.get(entry_id)
        if latest is None or latest.status != ModelCacheEntryStatus.DOWNLOADING:
            return
        if error_detail is not None:
            latest.status = ModelCacheEntryStatus.FAILED
            latest.failure_detail = error_detail
            _save_if_present(self._store, latest)
            return
        # ``updated`` is None if another reader already synced this entry's
        # nodes between ``sync_nodes`` and here (or it had nothing to sync
        # after all); restore it to whatever _refresh() would compute next
        # read rather than leaving it stuck at DOWNLOADING with no Jobs,
        # without clobbering any downloading nodes added concurrently to ``latest``.
        if updated is None:
            overall = _overall_status(latest)
            if overall != latest.status:
                latest.status = overall
                _save_if_present(self._store, latest)
            return
        _save_if_present(self._store, updated)

    async def sync_all_nodes(self, *, cluster_id: str | None = None) -> list[ModelCacheEntry]:
        """One-click fix for every entry whose volume gained cluster nodes it
        was never synced to. Flips each affected entry to DOWNLOADING
        synchronously; callers are expected to fire ``provision_new_nodes``
        for each returned entry as a background task, exactly like a single
        ``sync_nodes`` call.
        """
        changed: list[ModelCacheEntry] = []
        for entry in self._store.list():
            if cluster_id and entry.cluster_id != cluster_id:
                continue
            try:
                synced = await self.sync_nodes(entry.id)
            except ModelCacheNotFoundError:
                continue
            if synced.status == ModelCacheEntryStatus.DOWNLOADING:
                changed.append(synced)
        return changed

    def list_entries_for_volume(self, storage_volume_id: str) -> list[ModelCacheEntry]:
        """Used by ``storage.service.delete`` to reject deleting a volume still in use."""
        return self._store.list_for_volume(storage_volume_id)

    def file_cleanup_targets(self, volume: StorageVolume) -> dict[str, list[str]]:
        """Owned model paths to delete, grouped by node (``*`` for shared NFS)."""
        scope = _cleanup_scope(volume, entries_for_volume=self.list_entries_for_volume)
        targets: dict[str, set[str]] = {}
        for entry in self.list_entries_for_volume(volume.id):
            if not _files_owned(entry, volume, entries_for_volume=self.list_entries_for_volume, scope=scope):
                continue
            nodes = _present_cache_nodes(entry) if volume.kind == StorageVolumeKind.LOCAL_DISK else ["*"]
            for node in nodes:
                targets.setdefault(node, set()).add(entry.cache_path)
        return {node: sorted(paths) for node, paths in sorted(targets.items())}

    def cleanup_preview(self, storage_volume_id: str) -> dict[str, Any]:
        """API-facing summary: every entry, but only owned paths are deletable."""
        volume = get_or_none_volume(storage_volume_id)
        entries = self.list_entries_for_volume(storage_volume_id)
        owned_paths = sorted(
            {path for paths in self.file_cleanup_targets(volume).values() for path in paths} if volume else []
        )
        return {"entryCount": len(entries), "ownedPaths": owned_paths}

    async def _wait_until_removed(self, entry_id: str) -> None:
        """Best-effort wait for a ``deleting`` entry's cleanup Job to finish removing it.

        Polls ``get()`` (which itself polls the live delete Job via
        ``_refresh``/``jobs.poll_progress`` and removes the store record once
        the Job succeeds) until the entry disappears or ``_DELETE_WAIT_TIMEOUT_SECONDS``
        elapses. Used by ``delete_entries_for_volume`` so a Storage volume
        delete gives each Model Cache entry's real file cleanup a fair chance
        to finish before the volume's own PV/PVC are torn down -- but never
        blocks the volume delete forever, since ``delete_volume_objects``
        force-deletes any still-running Jobs before it deletes the PVC anyway.
        """
        elapsed = 0.0
        while elapsed < _DELETE_WAIT_TIMEOUT_SECONDS:
            try:
                current = await self.get(entry_id)
            except ModelCacheNotFoundError:
                return
            if current.status != ModelCacheEntryStatus.DELETING:
                return
            await asyncio.sleep(_DELETE_WAIT_POLL_SECONDS)
            elapsed += _DELETE_WAIT_POLL_SECONDS

    async def delete_entries_for_volume(self, storage_volume_id: str, *, keep_files: bool) -> None:
        """Cascade-delete every Model Cache entry on a volume being deleted.

        ``keep_files=True`` removes each entry's record without touching the
        model files on the underlying NFS/hostPath storage (see
        ``request_delete``). ``keep_files=False`` actually deletes the model
        files first (one entry at a time, waiting for each to finish) before
        the caller (``storage.service.delete``) tears down the volume itself.
        """
        async with _delete_ownership_lock():
            entries = self.list_entries_for_volume(storage_volume_id)
        for entry in entries:
            try:
                remaining = await self.request_delete(entry.id, keep_files=keep_files)
            except ModelCacheNotFoundError:
                continue
            if remaining is not None:
                await self.provision_delete(remaining.id)
                await self._wait_until_removed(remaining.id)

    async def import_existing_models_with_outcomes(self, volume: StorageVolume) -> ModelCacheImportResult:
        """Auto-register Model Cache entries for model files already present on a volume.

        Called once a Storage volume becomes ``ready`` (and can be re-run any
        time, e.g. after files were added to an NFS export out-of-band): scans
        the volume for ``hub/models--org--name`` directories (the same layout
        ``request_download`` writes into, see ``hf_cache_path``) and creates a
        ``ready`` entry for each repo id found that isn't already tracked.

        For a ``local-disk`` volume where only some nodes have the files
        (e.g. content was only ever copied onto a subset of hosts), the new
        entry's ``node_progress`` only lists the nodes that actually have it;
        the existing node-drift/"Sync new nodes" machinery
        (``compute_pending_sync``/``sync_nodes``) then detects the other
        cluster nodes are missing it and lets the user backfill them with the
        same one-click action used for regular downloads. The model's exact
        revision cannot be recovered from the directory layout alone, so
        imported entries default to ``revision="main"``.

        When the scan covers a node successfully, tracked Hugging Face entries
        are reconciled against what was actually found (see
        ``_reconcile_scanned_entries``): a ``ready`` entry whose files are gone
        becomes ``failed`` instead of staying falsely ready.
        """
        if not _volume_and_cluster_are_live(volume):
            return ModelCacheImportResult(entries=[], nodes=())
        scan = await jobs.scan_existing_models(volume, cluster_id=volume.cluster_id)
        found = scan.found if isinstance(scan, jobs.ModelScanResult) else scan
        nodes = scan.nodes if isinstance(scan, jobs.ModelScanResult) else ()
        if not _volume_and_cluster_are_live(volume):
            return ModelCacheImportResult(entries=[], nodes=nodes)
        created: list[ModelCacheEntry] = []
        for repo_id, nodes_with_it in found.items():
            if not _volume_and_cluster_are_live(volume):
                break
            source = ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId=repo_id))
            source_display = source.display_name()
            if self._store.find_by_volume_and_source(volume.id, source_display) is not None:
                continue
            node_progress = (
                [NodeDownloadStatus(node=node, status="ready") for node in sorted(nodes_with_it)]
                if volume.kind == StorageVolumeKind.LOCAL_DISK
                else []
            )
            entry = ModelCacheEntry(
                clusterId=volume.cluster_id,
                storageVolumeId=volume.id,
                source=source,
                cachePath=hf_cache_path(repo_id),
                status=ModelCacheEntryStatus.READY,
                nodeProgress=node_progress,
                origin=ModelCacheOrigin.IMPORTED,
            )
            created.append(self._store.create(entry))
        scanned_nodes = {outcome.node for outcome in nodes if outcome.status == "ready"}
        if scanned_nodes and _volume_and_cluster_are_live(volume):
            self._reconcile_scanned_entries(volume, found=found, scanned_nodes=scanned_nodes)
        return ModelCacheImportResult(entries=created, nodes=nodes)

    async def import_existing_models(self, volume: StorageVolume) -> list[ModelCacheEntry]:
        """Backward-compatible wrapper returning only the created entries."""
        result = await self.import_existing_models_with_outcomes(volume)
        return result.entries

    def _reconcile_scanned_entries(
        self,
        volume: StorageVolume,
        *,
        found: dict[str, list[str]],
        scanned_nodes: set[str],
    ) -> None:
        """Mark stale READY entries whose files disappeared and, for NFS, heal reappeared ones.

        Self-heal (``failed`` -> ``ready``) applies to shared NFS volumes only:
        a single scan covers the whole export, so a repo that reappears is
        genuinely back. ``local-disk`` volumes are only marked ``failed`` when
        every node that claimed ``ready`` was scanned successfully and none of
        them still has the files; they are never healed here because a partial
        or per-node scan cannot prove the files are back everywhere.
        """
        for existing in self._store.list_for_volume(volume.id):
            if existing.source.kind != ModelSourceKind.HUGGINGFACE or existing.source.huggingface is None:
                continue
            repo_id = existing.source.huggingface.repo_id
            if volume.kind != StorageVolumeKind.LOCAL_DISK:
                if "*" not in scanned_nodes:
                    continue
                if existing.status == ModelCacheEntryStatus.READY and repo_id not in found:
                    existing.status = ModelCacheEntryStatus.FAILED
                    existing.failure_detail = _STALE_SCAN_FAILURE_DETAIL
                    _save_if_present(self._store, existing)
                elif (
                    existing.status == ModelCacheEntryStatus.FAILED
                    and existing.failure_detail == _STALE_SCAN_FAILURE_DETAIL
                    and repo_id in found
                ):
                    existing.status = ModelCacheEntryStatus.READY
                    existing.failure_detail = None
                    _save_if_present(self._store, existing)
                continue
            ready_nodes = {p.node for p in existing.node_progress if p.status == "ready"}
            found_nodes = set(found.get(repo_id, ()))
            if (
                existing.status == ModelCacheEntryStatus.READY
                and ready_nodes
                and ready_nodes <= scanned_nodes
                and not (ready_nodes & found_nodes)
            ):
                existing.status = ModelCacheEntryStatus.FAILED
                existing.failure_detail = _STALE_SCAN_FAILURE_DETAIL
                _save_if_present(self._store, existing)

    async def get_logs(self, entry_id: str, *, node: str | None = None) -> str:
        """Return the tail of the most relevant Job's logs for an entry.

        Defaults to the first node's Job (or the shared ``*`` Job for
        nfs/dynamic-pvc volumes) when ``node`` is not given.
        """
        entry = self._store.get(entry_id)
        if entry is None:
            raise ModelCacheNotFoundError(f"model cache entry not found: {entry_id}")
        volume = get_or_none_volume(entry.storage_volume_id)
        if volume is None:
            raise ModelCacheNotFoundError(f"storage volume no longer exists: {entry.storage_volume_id}")
        target_node = node or (entry.node_progress[0].node if entry.node_progress else "*")
        action = "delete" if entry.status == ModelCacheEntryStatus.DELETING else "download"
        return await jobs.tail_logs(entry, volume=volume, node=target_node, action=action)


def default_service() -> ModelCacheService:
    return ModelCacheService(default_store())


def list_entries_for_volume(storage_volume_id: str) -> list[ModelCacheEntry]:
    """Module-level convenience wrapper so ``storage/service.py`` need not build a facade."""
    return default_service().list_entries_for_volume(storage_volume_id)


async def delete_entries_for_volume(storage_volume_id: str, *, keep_files: bool) -> None:
    """Module-level convenience wrapper used by ``storage.service.finish_delete``."""
    await default_service().delete_entries_for_volume(storage_volume_id, keep_files=keep_files)


def cleanup_preview(storage_volume_id: str) -> dict[str, Any]:
    """Module-level wrapper for the storage delete preview."""
    return default_service().cleanup_preview(storage_volume_id)


def file_cleanup_targets(volume: StorageVolume) -> dict[str, list[str]]:
    """Module-level wrapper for the storage administrator cleanup script."""
    return default_service().file_cleanup_targets(volume)


async def import_existing_models(volume: StorageVolume) -> list[ModelCacheEntry]:
    """Module-level convenience wrapper used by ``storage.router`` after a volume becomes ready."""
    return await default_service().import_existing_models(volume)


async def import_existing_models_with_outcomes(volume: StorageVolume) -> ModelCacheImportResult:
    """Module-level wrapper returning created entries and per-node scan outcomes."""
    return await default_service().import_existing_models_with_outcomes(volume)
