"""Tests for the Model Cache service layer."""

import asyncio
from types import SimpleNamespace

import pytest

from llm_d_lens.model_cache import jobs as jobs_module
from llm_d_lens.model_cache import service as service_module
from llm_d_lens.model_cache.contracts import (
    HuggingFaceSource,
    ModelCacheCreateRequest,
    ModelCacheEntry,
    ModelCacheEntryStatus,
    ModelCacheOrigin,
    ModelSource,
    ModelSourceKind,
    NodeDownloadStatus,
    TokenSourceMode,
)
from llm_d_lens.model_cache.service import (
    ModelCacheEntryExistsError,
    ModelCacheInvalidStateError,
    ModelCacheNotFoundError,
    ModelCacheService,
    ModelCacheVolumePurposeError,
    ModelCatalogNotSupportedError,
)
from llm_d_lens.model_cache.store import ModelCacheStore, ModelCacheStoreError
from llm_d_lens.storage.contracts import (
    LocalDiskSpec,
    NfsSpec,
    StorageVolume,
    StorageVolumeKind,
    StorageVolumePurpose,
    StorageVolumeStatus,
)


def _volume(**overrides) -> StorageVolume:
    defaults = {
        "clusterId": "cluster-1",
        "name": "qwen-cache",
        "kind": StorageVolumeKind.LOCAL_DISK,
        "status": StorageVolumeStatus.READY,
        "capacity": "100Gi",
        "readOnly": False,
        "localDisk": LocalDiskSpec(hostPath="/data/models"),
        "pvcName": "prism-storage-abc",
        "purposes": [StorageVolumePurpose.MODEL_CACHE],
    }
    defaults.update(overrides)
    return StorageVolume(**defaults)


def _shared_volume(**overrides) -> StorageVolume:
    """NFS volume with a real shared source identity for ownership sharing checks."""
    defaults = {
        "kind": StorageVolumeKind.NFS,
        "localDisk": None,
        "nfs": NfsSpec(server="nfs.example", path="/exports/models"),
    }
    defaults.update(overrides)
    return _volume(**defaults)


def _request(**overrides) -> ModelCacheCreateRequest:
    defaults = {
        "clusterId": "cluster-1",
        "storageVolumeId": "vol-1",
        "source": ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
    }
    defaults.update(overrides)
    return ModelCacheCreateRequest(**defaults)


def _local_disk_entry_with_nodes(volume, *, repo_id: str, nodes: tuple[str, ...]) -> ModelCacheEntry:
    return ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId=repo_id)),
        cachePath=f"models--{repo_id.replace('/', '--')}",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node=node, status="ready") for node in nodes],
    )


@pytest.fixture()
def service(tmp_path) -> ModelCacheService:
    return ModelCacheService(ModelCacheStore(tmp_path))


@pytest.mark.asyncio
async def test_request_download_rejects_model_catalog(service):
    request = _request(source=ModelSource(kind=ModelSourceKind.MODEL_CATALOG, modelCatalog={"catalogEntryId": "abc"}))
    with pytest.raises(ModelCatalogNotSupportedError):
        await service.request_download(request)


@pytest.mark.asyncio
async def test_request_download_validates_volume_readiness(monkeypatch, service):
    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        raise ValueError(f"storage volume {volume_id} is not ready (status=pending)")

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    with pytest.raises(ValueError, match="not ready"):
        await service.request_download(_request())


@pytest.mark.asyncio
async def test_request_download_requires_model_cache_purpose(monkeypatch, service):
    volume = _volume(purposes=[])

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    with pytest.raises(ModelCacheVolumePurposeError, match="not configured for model-cache"):
        await service.request_download(_request(storageVolumeId=volume.id))


@pytest.mark.asyncio
async def test_request_download_creates_pending_entry(monkeypatch, service):
    volume = _volume()

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    entry = await service.request_download(_request(storageVolumeId=volume.id))
    assert entry.status == ModelCacheEntryStatus.PENDING
    assert entry.cache_path == "hub/models--org--model"
    assert entry.storage_volume_id == volume.id


@pytest.mark.asyncio
async def test_request_download_reports_a_model_the_volume_already_holds(monkeypatch, service):
    volume = _volume()

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    first = await service.request_download(_request(storageVolumeId=volume.id))
    with pytest.raises(ModelCacheEntryExistsError) as caught:
        await service.request_download(_request(storageVolumeId=volume.id))
    assert caught.value.entry.id == first.id
    assert "org/model@main" in str(caught.value)
    assert len(service._store.list()) == 1


@pytest.mark.asyncio
async def test_request_download_reports_a_model_already_downloaded(monkeypatch, service):
    volume = _volume()

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    entry = await service.request_download(_request(storageVolumeId=volume.id))
    entry.status = ModelCacheEntryStatus.READY
    service._store.save(entry)
    with pytest.raises(ModelCacheEntryExistsError) as caught:
        await service.request_download(_request(storageVolumeId=volume.id))
    assert caught.value.entry.status == ModelCacheEntryStatus.READY


@pytest.mark.asyncio
async def test_forced_request_joins_an_in_progress_download(monkeypatch, service):
    volume = _volume()

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    first = await service.request_download(_request(storageVolumeId=volume.id))
    second = await service.request_download(_request(storageVolumeId=volume.id, force=True))
    assert first.id == second.id
    assert second.status == ModelCacheEntryStatus.PENDING
    assert len(service._store.list()) == 1


@pytest.mark.asyncio
async def test_forced_request_redownloads_a_ready_entry_in_place(monkeypatch, service):
    volume = _volume()

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    entry = await service.request_download(_request(storageVolumeId=volume.id))
    entry.status = ModelCacheEntryStatus.READY
    entry.failure_detail = "stale"
    entry.node_progress = [NodeDownloadStatus(node="node-a", status="ready")]
    service._store.save(entry)
    again = await service.request_download(_request(storageVolumeId=volume.id, force=True))
    assert again.id == entry.id
    assert again.status == ModelCacheEntryStatus.PENDING
    assert again.failure_detail is None
    assert again.node_progress == []
    assert len(service._store.list()) == 1


@pytest.mark.asyncio
async def test_provision_starts_download_job_and_marks_downloading(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_start_download(entry, *, volume, nodes=None):
        entry.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return entry

    monkeypatch.setattr(jobs_module, "start_download", fake_start_download)

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    entry = await service.request_download(_request(storageVolumeId=volume.id))
    await service.provision(entry.id)
    saved = service._store.get(entry.id)
    assert saved.status == ModelCacheEntryStatus.DOWNLOADING
    assert saved.node_progress[0].node == "*"


@pytest.mark.asyncio
async def test_provision_marks_failed_on_job_error(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_start_download(entry, *, volume, nodes=None):
        raise jobs_module.ModelCacheJobError("boom")

    monkeypatch.setattr(jobs_module, "start_download", fake_start_download)

    async def fake_get_ready_volume(volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(service_module, "get_ready_volume", fake_get_ready_volume)
    entry = await service.request_download(_request(storageVolumeId=volume.id))
    await service.provision(entry.id)
    saved = service._store.get(entry.id)
    assert saved.status == ModelCacheEntryStatus.FAILED
    assert "boom" in saved.failure_detail


@pytest.mark.asyncio
async def test_get_refreshes_downloading_entry_to_ready(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_poll_progress(entry, *, volume, action):
        entry.node_progress = [NodeDownloadStatus(node="*", status="ready")]
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)
    refreshed = await service.get(entry.id)
    assert refreshed.status == ModelCacheEntryStatus.READY


@pytest.mark.asyncio
async def test_get_repairs_ready_entry_with_downloading_nodes(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[
            NodeDownloadStatus(node="node-a", status="downloading"),
            NodeDownloadStatus(node="node-b", status="downloading"),
        ],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)
    finished = set()

    async def fake_poll_progress(entry, *, volume, action):
        for progress in entry.node_progress:
            if progress.node in finished:
                progress.status = "ready"
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)
    finished.add("node-a")
    assert (await service.get(entry.id)).status == ModelCacheEntryStatus.DOWNLOADING
    finished.add("node-b")
    assert (await service.get(entry.id)).status == ModelCacheEntryStatus.READY


@pytest.mark.asyncio
async def test_get_raises_not_found(service):
    with pytest.raises(ModelCacheNotFoundError):
        await service.get("does-not-exist")


@pytest.mark.asyncio
async def test_request_delete_then_provision_delete_removes_entry(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.DOWNLOADED,
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_start_delete(entry, *, volume):
        entry.node_progress = [NodeDownloadStatus(node="node-1", status="downloading")]
        return entry

    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)

    await service.request_delete(entry.id)
    assert service._store.get(entry.id).status == ModelCacheEntryStatus.DELETING
    await service.provision_delete(entry.id)
    assert service._store.get(entry.id).node_progress[0].status == "downloading"


@pytest.mark.asyncio
async def test_request_delete_removes_pending_entry_immediately_without_a_job(monkeypatch, service):
    """An entry that never reached ``ready`` on any node has nothing written
    to the shared volume yet, so deleting it must not depend on mounting
    that volume (e.g. via a delete Job) -- it should be removed synchronously.
    Reproduces a real report: a brand-new entry whose download Job's Pod was
    stuck ``ContainerCreating`` (NFS server rejecting the mount) could not be
    deleted because the old code always started a delete Job that needed the
    exact same broken mount.
    """
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    delete_jobs_calls = []

    async def fake_delete_jobs_for_entry(entry, *, volume):
        delete_jobs_calls.append(entry.id)

    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", fake_delete_jobs_for_entry)

    result = await service.request_delete(entry.id)

    assert result is None
    assert service._store.get(entry.id) is None
    assert delete_jobs_calls == [entry.id]


@pytest.mark.asyncio
async def test_request_delete_with_keep_files_removes_ready_entry_without_a_delete_job(monkeypatch, service):
    """``keep_files=True`` (the Storage volume "keep model files" choice) must
    drop the record without ever creating a delete Job -- even for an entry
    that reached ``ready`` and would normally go through the mount-dependent
    ``deleting`` + ``provision_delete`` flow.
    """
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    start_delete_calls = []

    async def fake_start_delete(entry, *, volume):
        start_delete_calls.append(entry.id)
        return entry

    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)

    async def fake_delete_jobs_for_entry(entry, *, volume):
        return None

    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", fake_delete_jobs_for_entry)

    result = await service.request_delete(entry.id, keep_files=True)

    assert result is None
    assert service._store.get(entry.id) is None
    assert start_delete_calls == []  # no cleanup Job that would rm -rf the files


@pytest.mark.asyncio
async def test_delete_entries_for_volume_keeps_files_for_every_entry(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    ready_entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/ready-model")),
        cachePath="models--org--ready-model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="*", status="ready")],
    )
    pending_entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/pending-model")),
        cachePath="models--org--pending-model",
        status=ModelCacheEntryStatus.PENDING,
    )
    service._store.create(ready_entry)
    service._store.create(pending_entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)
    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", lambda entry, *, volume: _noop())

    await service.delete_entries_for_volume(volume.id, keep_files=True)

    assert service._store.get(ready_entry.id) is None
    assert service._store.get(pending_entry.id) is None


async def _noop():
    return None


@pytest.mark.asyncio
async def test_delete_entries_for_volume_deletes_files_and_waits_for_completion(monkeypatch, service):
    """``keep_files=False`` must actually run the delete Job flow and wait
    for it to finish removing the entry before returning."""
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.DOWNLOADED,
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)
    monkeypatch.setattr(service_module, "_DELETE_WAIT_POLL_SECONDS", 0)

    async def fake_start_delete(entry, *, volume):
        entry.node_progress = [NodeDownloadStatus(node="node-1", status="downloading")]
        return entry

    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)

    async def fake_ensure_delete_started(entry, *, volume):
        # Simulate the delete Job having already been created by provision_delete.
        return entry

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    poll_calls = {"count": 0}

    async def fake_poll_progress(entry, *, volume, action="download"):
        poll_calls["count"] += 1
        # Finish the delete Job on the second poll so the wait loop actually exercises >1 iteration.
        if poll_calls["count"] >= 2:
            entry.node_progress = [NodeDownloadStatus(node="node-1", status="ready")]
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

    await service.delete_entries_for_volume(volume.id, keep_files=False)

    assert service._store.get(entry.id) is None
    assert poll_calls["count"] >= 2


@pytest.mark.asyncio
async def test_delete_entries_never_removes_files_on_an_administrator_adopted_volume(monkeypatch, service):
    volume = _volume(adoptedForeign=True)
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.DOWNLOADED,
    )
    service._store.create(entry)

    async def fail_start_delete(*_args, **_kwargs):
        raise AssertionError("administrator-adopted storage must never start a file-deleting Job")

    monkeypatch.setattr(jobs_module, "start_delete", fail_start_delete)

    assert service.file_cleanup_targets(volume) == {}
    await service.delete_entries_for_volume(volume.id, keep_files=False)

    assert service._store.get(entry.id) is None


@pytest.mark.asyncio
async def test_import_existing_models_creates_ready_entries_for_discovered_repos(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)

    async def fake_scan(volume, *, cluster_id):
        return {"org/model-a": ["*"], "org/model-b": ["*"]}

    monkeypatch.setattr(jobs_module, "scan_existing_models", fake_scan)

    created = await service.import_existing_models(volume)

    assert {entry.source.huggingface.repo_id for entry in created} == {"org/model-a", "org/model-b"}
    for entry in created:
        assert entry.status == ModelCacheEntryStatus.READY
        assert entry.storage_volume_id == volume.id


@pytest.mark.asyncio
async def test_import_existing_models_reports_partial_local_disk_coverage(monkeypatch, service):
    """A local-disk volume with the model only on some nodes must record only
    those nodes as ``ready`` so the existing node-drift/"Sync new nodes" flow
    detects the other cluster nodes are still missing it."""
    volume = _volume()  # local-disk, per _volume()'s defaults
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)

    async def fake_scan(volume, *, cluster_id):
        return {"org/model": ["node-a"]}

    monkeypatch.setattr(jobs_module, "scan_existing_models", fake_scan)

    created = await service.import_existing_models(volume)

    assert len(created) == 1
    entry = created[0]
    assert [progress.node for progress in entry.node_progress] == ["node-a"]
    assert entry.status == ModelCacheEntryStatus.READY


@pytest.mark.asyncio
async def test_import_existing_models_skips_already_tracked_repos(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    existing = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(existing)

    async def fake_scan(volume, *, cluster_id):
        return {"org/model": ["*"]}

    monkeypatch.setattr(jobs_module, "scan_existing_models", fake_scan)

    created = await service.import_existing_models(volume)

    assert created == []
    assert len(service._store.list_for_volume(volume.id)) == 1


@pytest.mark.asyncio
async def test_import_existing_models_marks_missing_ready_entries_failed_and_heals_when_restored(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    existing = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/deleted-model")),
        cachePath="models--org--deleted-model",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(existing)

    async def empty_scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(found={}, nodes=(jobs_module.NodeScanOutcome(node="*", status="ready"),))

    monkeypatch.setattr(jobs_module, "scan_existing_models", empty_scan)
    await service.import_existing_models(volume)
    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.FAILED
    assert "not found on storage volume" in (reconciled.failure_detail or "")

    async def restored_scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={"org/deleted-model": ["*"]},
            nodes=(jobs_module.NodeScanOutcome(node="*", status="ready"),),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", restored_scan)
    await service.import_existing_models(volume)
    healed = service._store.get(existing.id)
    assert healed is not None
    assert healed.status == ModelCacheEntryStatus.READY
    assert healed.failure_detail is None


@pytest.mark.asyncio
async def test_import_existing_models_marks_local_disk_entry_failed_when_all_claiming_nodes_scanned_without_files(
    monkeypatch, service
):
    volume = _volume()
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = _local_disk_entry_with_nodes(volume, repo_id="org/model", nodes=("node-a", "node-b"))
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={},
            nodes=(
                jobs_module.NodeScanOutcome(node="node-a", status="ready"),
                jobs_module.NodeScanOutcome(node="node-b", status="ready"),
            ),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    await service.import_existing_models(volume)

    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.FAILED
    assert reconciled.failure_detail == "model files not found on storage volume during scan"


@pytest.mark.asyncio
async def test_import_existing_models_keeps_local_disk_entry_ready_when_a_claiming_node_was_not_scanned(
    monkeypatch, service
):
    volume = _volume()
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = _local_disk_entry_with_nodes(volume, repo_id="org/model", nodes=("node-a", "node-b"))
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={},
            nodes=(jobs_module.NodeScanOutcome(node="node-a", status="ready"),),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    await service.import_existing_models(volume)

    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.READY
    assert reconciled.failure_detail is None


@pytest.mark.asyncio
async def test_import_existing_models_keeps_local_disk_entry_ready_when_files_found_on_a_claiming_node(
    monkeypatch, service
):
    volume = _volume()
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = _local_disk_entry_with_nodes(volume, repo_id="org/model", nodes=("node-a", "node-b"))
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={"org/model": ["node-a"]},
            nodes=(
                jobs_module.NodeScanOutcome(node="node-a", status="ready"),
                jobs_module.NodeScanOutcome(node="node-b", status="ready"),
            ),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    await service.import_existing_models(volume)

    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.READY
    assert reconciled.failure_detail is None


@pytest.mark.asyncio
async def test_import_existing_models_skips_reconciliation_when_no_node_scanned_successfully(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/stale-model")),
        cachePath="models--org--stale-model",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={},
            nodes=(
                jobs_module.NodeScanOutcome(node="*", status="failed"),
                jobs_module.NodeScanOutcome(node="node-a", status="timeout"),
            ),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    await service.import_existing_models(volume)

    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.READY
    assert reconciled.failure_detail is None


@pytest.mark.asyncio
async def test_import_existing_models_skips_local_disk_reconciliation_when_all_claiming_nodes_failed_or_timed_out(
    monkeypatch, service
):
    volume = _volume()
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = _local_disk_entry_with_nodes(volume, repo_id="org/model", nodes=("node-a", "node-b"))
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return jobs_module.ModelScanResult(
            found={},
            nodes=(
                jobs_module.NodeScanOutcome(node="node-a", status="failed"),
                jobs_module.NodeScanOutcome(node="node-b", status="timeout"),
            ),
        )

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    await service.import_existing_models(volume)

    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.READY
    assert reconciled.failure_detail is None


@pytest.mark.asyncio
async def test_import_existing_models_skips_reconciliation_for_dict_scan_result(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: True)
    existing = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/stale-model")),
        cachePath="models--org--stale-model",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(existing)

    async def scan(volume, *, cluster_id):
        return {"org/new-model": ["*"]}

    monkeypatch.setattr(jobs_module, "scan_existing_models", scan)
    created = await service.import_existing_models(volume)

    assert [entry.source.display_name() for entry in created] == ["org/new-model@main"]
    reconciled = service._store.get(existing.id)
    assert reconciled is not None
    assert reconciled.status == ModelCacheEntryStatus.READY
    assert reconciled.failure_detail is None


@pytest.mark.asyncio
async def test_failed_download_includes_pod_log_error_in_failure_detail(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    from llm_d_lens.model_cache.contracts import ModelCacheEntry, NodeDownloadStatus

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _vid: volume)

    async def fake_poll(e, *, volume, action="download"):
        e.node_progress = [NodeDownloadStatus(node="*", status="failed", failureDetail="BackoffLimitExceeded")]
        return e

    async def fake_tail(_e, *, volume, node, action="download", tail_lines=120):
        return (
            "Traceback:\n"
            "PermissionError: [Errno 13] Permission denied via https://alice:secretpass@proxy.local "
            "using token hf_AbCdEfGhIjKlMnOpQrSt"
        )

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll)
    monkeypatch.setattr(jobs_module, "tail_logs", fake_tail)

    refreshed = await service.get(entry.id)
    assert refreshed is not None
    assert refreshed.status == ModelCacheEntryStatus.FAILED
    assert "PermissionError" in (refreshed.failure_detail or "")
    assert "secretpass" not in (refreshed.failure_detail or "")
    assert "hf_AbCdEfGhIjKlMnOpQrSt" not in (refreshed.failure_detail or "")


@pytest.mark.asyncio
async def test_get_after_delete_job_succeeds_raises_not_found(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DELETING,
        nodeProgress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_ensure_delete_started(entry, *, volume):
        return entry

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    async def fake_poll_progress(entry, *, volume, action):
        entry.node_progress = [NodeDownloadStatus(node="*", status="ready")]
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)
    with pytest.raises(ModelCacheNotFoundError):
        await service.get(entry.id)
    assert service._store.get(entry.id) is None


@pytest.mark.asyncio
async def test_get_self_heals_delete_that_never_started(monkeypatch, service):
    """Reproduces a real stuck-forever bug: request_delete() flips status to
    DELETING synchronously, but if the fire-and-forget provision_delete()
    background task never runs (e.g. backend process restart), no delete Job
    is ever created and node_progress is left with stale pre-delete values.
    The frontend disables its Delete button once status is already
    "deleting", so the only way to recover is for a GET/list to detect the
    missing Job and re-trigger start_delete() automatically.
    """
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DELETING,
        # Stale statuses left over from before the delete was requested --
        # the delete Job was never actually created for these nodes.
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.DOWNLOADED,
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_ensure_delete_started(entry, *, volume):
        # Simulates jobs.ensure_delete_started() detecting no delete Job
        # exists yet and (re-)creating it via start_delete().
        entry.node_progress = [NodeDownloadStatus(node="node-1", status="downloading")]
        return entry

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    async def fake_poll_progress(entry, *, volume, action):
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

    refreshed = await service.get(entry.id)
    assert refreshed.status == ModelCacheEntryStatus.DELETING
    assert refreshed.node_progress[0].status == "downloading"


@pytest.mark.asyncio
async def test_get_marks_failed_when_delete_self_heal_raises(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DELETING,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.DOWNLOADED,
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_ensure_delete_started(entry, *, volume):
        raise jobs_module.ModelCacheJobError("kubectl apply failed")

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    refreshed = await service.get(entry.id)
    assert refreshed.status == ModelCacheEntryStatus.FAILED
    assert "delete failed" in refreshed.failure_detail


def test_retry_rejects_non_failed_entries(service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId="vol-1",
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(entry)
    with pytest.raises(ModelCacheInvalidStateError):
        service.retry(entry.id)


def test_retry_resets_only_failed_nodes(service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId="vol-1",
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.FAILED,
        nodeProgress=[
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="failed"),
        ],
    )
    service._store.create(entry)
    retried = service.retry(entry.id)
    assert retried.status == ModelCacheEntryStatus.PENDING
    assert [progress.node for progress in retried.node_progress] == ["node-2"]


@pytest.mark.asyncio
async def test_provision_after_retry_only_targets_previously_failed_nodes(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.FAILED,
        nodeProgress=[
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="failed"),
        ],
    )
    service._store.create(entry)
    service.retry(entry.id)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    seen_nodes = {}

    async def fake_start_download(entry, *, volume, nodes=None):
        seen_nodes["nodes"] = nodes
        entry.node_progress = [NodeDownloadStatus(node=node, status="downloading") for node in nodes]
        return entry

    monkeypatch.setattr(jobs_module, "start_download", fake_start_download)

    await service.provision(entry.id)

    assert seen_nodes["nodes"] == ["node-2"]
    saved = service._store.get(entry.id)
    assert [progress.node for progress in saved.node_progress] == ["node-2"]


def test_list_entries_for_volume(service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry1 = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId="vol-1",
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
    )
    entry2 = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId="vol-2",
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model2")),
        cachePath="models--org--model2",
    )
    service._store.create(entry1)
    service._store.create(entry2)
    assert [entry.id for entry in service.list_entries_for_volume("vol-1")] == [entry1.id]


@pytest.mark.asyncio
async def test_get_logs_returns_tail_from_jobs(monkeypatch, service):
    volume = _volume()
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="downloading")],
    )
    service._store.create(entry)

    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_tail_logs(entry, *, volume, node, action, tail_lines=120):
        assert node == "node-1"
        assert action == "download"
        return "log output"

    monkeypatch.setattr(jobs_module, "tail_logs", fake_tail_logs)
    logs = await service.get_logs(entry.id)
    assert logs == "log output"


@pytest.mark.asyncio
async def test_get_logs_raises_not_found(service):
    with pytest.raises(ModelCacheNotFoundError):
        await service.get_logs("does-not-exist")


@pytest.mark.asyncio
async def test_compute_pending_sync_reports_missing_nodes(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_target_nodes(cluster_id, volume):
        return ["node-2"]

    async def fake_missing_nodes(entry, volume, *, target_nodes=None):
        return ["node-2"]

    monkeypatch.setattr(jobs_module, "target_nodes", fake_target_nodes)
    monkeypatch.setattr(jobs_module, "missing_nodes", fake_missing_nodes)
    pending = await service.compute_pending_sync([entry])
    assert pending == {entry.id: ["node-2"]}


@pytest.mark.asyncio
async def test_compute_pending_sync_lists_cluster_nodes_once(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entries = []
    for index in range(5):
        entry = ModelCacheEntry(
            clusterId="cluster-1",
            storageVolumeId=volume.id,
            source=ModelSource(
                kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId=f"org/model-{index}")
            ),
            cachePath=f"models--org--model-{index}",
            status=ModelCacheEntryStatus.READY,
            nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        )
        service._store.create(entry)
        entries.append(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    calls: list[str] = []

    async def fake_target_nodes(cluster_id, volume):
        calls.append(cluster_id)
        return ["node-1", "node-2"]

    async def fake_missing_nodes(entry, volume, *, target_nodes=None):
        known = {progress.node for progress in entry.node_progress}
        return [node for node in (target_nodes or []) if node not in known]

    monkeypatch.setattr(jobs_module, "target_nodes", fake_target_nodes)
    monkeypatch.setattr(jobs_module, "missing_nodes", fake_missing_nodes)
    pending = await service.compute_pending_sync(entries)
    assert calls == ["cluster-1"]
    assert all(pending[entry.id] == ["node-2"] for entry in entries)


@pytest.mark.asyncio
async def test_compute_pending_sync_skips_busy_entries(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="downloading")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fail_missing_nodes(entry, volume, *, target_nodes=None):
        raise AssertionError("missing_nodes should not be called for busy entries")

    monkeypatch.setattr(jobs_module, "missing_nodes", fail_missing_nodes)
    pending = await service.compute_pending_sync([entry])
    assert pending == {}


@pytest.mark.asyncio
async def test_sync_nodes_flips_to_downloading_when_nodes_missing(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)
    monkeypatch.setattr(jobs_module, "missing_nodes", lambda entry, volume: _async_result(["node-2"]))

    updated = await service.sync_nodes(entry.id)
    assert updated.status == ModelCacheEntryStatus.DOWNLOADING
    assert service._store.get(entry.id).status == ModelCacheEntryStatus.DOWNLOADING


@pytest.mark.asyncio
async def test_sync_nodes_is_noop_when_nothing_missing(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)
    monkeypatch.setattr(jobs_module, "missing_nodes", lambda entry, volume: _async_result([]))

    updated = await service.sync_nodes(entry.id)
    assert updated.status == ModelCacheEntryStatus.READY


@pytest.mark.asyncio
async def test_sync_nodes_raises_not_found(service):
    with pytest.raises(ModelCacheNotFoundError):
        await service.sync_nodes("does-not-exist")


@pytest.mark.asyncio
async def test_provision_new_nodes_creates_jobs_for_missing_nodes_only(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
        cachePath="models--org--model",
        status=ModelCacheEntryStatus.DOWNLOADING,
        nodeProgress=[
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="pending"),
        ],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_start_download_for_new_nodes(entry, *, volume):
        entry.node_progress = [
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="downloading"),
        ]
        return entry

    monkeypatch.setattr(jobs_module, "start_download_for_new_nodes", fake_start_download_for_new_nodes)
    await service.provision_new_nodes(entry.id)
    saved = service._store.get(entry.id)
    assert {progress.node: progress.status for progress in saved.node_progress} == {
        "node-1": "ready",
        "node-2": "downloading",
    }


@pytest.mark.asyncio
async def test_sync_all_nodes_only_returns_changed_entries(monkeypatch, service):
    from llm_d_lens.model_cache.contracts import ModelCacheEntry

    volume = _volume()
    stale_entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model-a")),
        cachePath="models--org--model-a",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    synced_entry = ModelCacheEntry(
        clusterId="cluster-1",
        storageVolumeId=volume.id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model-b")),
        cachePath="models--org--model-b",
        status=ModelCacheEntryStatus.READY,
        nodeProgress=[
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="ready"),
        ],
    )
    service._store.create(stale_entry)
    service._store.create(synced_entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volume)

    async def fake_missing_nodes(entry, volume):
        return ["node-2"] if entry.id == stale_entry.id else []

    monkeypatch.setattr(jobs_module, "missing_nodes", fake_missing_nodes)
    changed = await service.sync_all_nodes()
    assert [entry.id for entry in changed] == [stale_entry.id]
    assert service._store.get(stale_entry.id).status == ModelCacheEntryStatus.DOWNLOADING
    assert service._store.get(synced_entry.id).status == ModelCacheEntryStatus.READY


async def _async_result(value):
    return value


def test_cluster_token_source_uses_saved_cluster_secret(monkeypatch):
    import llm_d_lens.cluster.registry as registry

    monkeypatch.setattr(
        registry,
        "get_cluster",
        lambda _cid: SimpleNamespace(
            hf_token_secret_namespace="ns",  # noqa: S106 - namespace is not a credential
            hf_token_secret_name="llm-d-hf-token",  # noqa: S106
        ),
    )
    source = service_module._cluster_token_source("cluster-a")
    assert source.mode == TokenSourceMode.EXISTING_SECRET
    assert (source.namespace, source.name) == ("ns", "llm-d-hf-token")


def test_cluster_token_source_falls_back_when_cluster_has_none(monkeypatch):
    import llm_d_lens.cluster.registry as registry

    monkeypatch.setattr(
        registry, "get_cluster", lambda _cid: SimpleNamespace(hf_token_secret_namespace=None, hf_token_secret_name=None)
    )
    assert service_module._cluster_token_source("cluster-a").mode == TokenSourceMode.NONE


def _make_entry(
    *,
    entry_id: str = "model-cache-test01",
    volume_id: str = "vol-1",
    repo_id: str = "org/model",
    status: ModelCacheEntryStatus = ModelCacheEntryStatus.READY,
    node_progress: list[NodeDownloadStatus] | None = None,
    origin: ModelCacheOrigin = ModelCacheOrigin.DOWNLOADED,
) -> ModelCacheEntry:
    return ModelCacheEntry(
        id=entry_id,
        clusterId="cluster-1",
        storageVolumeId=volume_id,
        source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId=repo_id)),
        cachePath=f"hub/models--{repo_id.replace('/', '--')}",
        status=status,
        nodeProgress=node_progress or [],
        origin=origin,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_status", [ModelCacheEntryStatus.DOWNLOADING, ModelCacheEntryStatus.DELETING])
async def test_refresh_concurrent_delete_during_poll_progress_is_clean(monkeypatch, service, initial_status):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    monkeypatch.setattr(service_module, "_DELETE_WAIT_POLL_SECONDS", 0)

    async def fake_ensure_delete_started(entry, *, volume):
        return entry

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    async def fake_poll_progress(entry, *, volume, action):
        # Simulate another poll/delete removing the entry while kubectl was in flight.
        service._store.delete(entry.id)
        entry.node_progress = [NodeDownloadStatus(node="*", status="failed")]
        return entry

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

    # 1) Direct _refresh returns None without raising ModelCacheStoreError.
    entry = _make_entry(
        entry_id="model-cache-race-1",
        volume_id=volume.id,
        repo_id="org/m1",
        status=initial_status,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)
    assert await service_module._refresh(entry, store=service._store) is None
    assert service._store.get(entry.id) is None

    # 2) get() raises ModelCacheNotFoundError.
    entry_get = _make_entry(
        entry_id="model-cache-race-2",
        volume_id=volume.id,
        repo_id="org/m2",
        status=initial_status,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry_get)
    with pytest.raises(ModelCacheNotFoundError):
        await service.get(entry_get.id)

    # 3) list() skips the concurrently deleted entry cleanly.
    entry_list = _make_entry(
        entry_id="model-cache-race-3",
        volume_id=volume.id,
        repo_id="org/m3",
        status=initial_status,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry_list)
    assert await service.list() == []

    # 4) _wait_until_removed returns cleanly with 0 errors.
    entry_wait = _make_entry(
        entry_id="model-cache-race-4",
        volume_id=volume.id,
        repo_id="org/m4",
        status=initial_status,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry_wait)
    await service._wait_until_removed(entry_wait.id)
    assert service._store.get(entry_wait.id) is None


@pytest.mark.asyncio
async def test_refresh_concurrent_delete_during_ensure_delete_started_error_path(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    monkeypatch.setattr(service_module, "_DELETE_WAIT_POLL_SECONDS", 0)

    async def fake_ensure_delete_started(entry, *, volume):
        service._store.delete(entry.id)
        raise jobs_module.ModelCacheJobError("delete job disappeared")

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    entry = _make_entry(
        entry_id="model-cache-eds-1",
        volume_id=volume.id,
        repo_id="org/eds-1",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)
    assert await service_module._refresh(entry, store=service._store) is None

    entry_get = _make_entry(
        entry_id="model-cache-eds-2",
        volume_id=volume.id,
        repo_id="org/eds-2",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_get)
    with pytest.raises(ModelCacheNotFoundError):
        await service.get(entry_get.id)

    entry_list = _make_entry(
        entry_id="model-cache-eds-3",
        volume_id=volume.id,
        repo_id="org/eds-3",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_list)
    assert await service.list() == []

    entry_wait = _make_entry(
        entry_id="model-cache-eds-4",
        volume_id=volume.id,
        repo_id="org/eds-4",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_wait)
    await service._wait_until_removed(entry_wait.id)
    assert service._store.get(entry_wait.id) is None


@pytest.mark.asyncio
async def test_refresh_skips_redundant_save_and_does_not_clobber_deleting(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    entry = _make_entry(
        entry_id="model-cache-save-1",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.DOWNLOADING,
        node_progress=[
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="downloading"),
        ],
    )
    service._store.create(entry)

    save_calls = []
    real_save = service._store.save

    def spy_save(item):
        save_calls.append(item.status)
        return real_save(item)

    monkeypatch.setattr(service._store, "save", spy_save)

    async def noop_poll_progress(current, *, volume, action):
        return current

    monkeypatch.setattr(jobs_module, "poll_progress", noop_poll_progress)
    refreshed = await service.get(entry.id)
    assert refreshed.status == ModelCacheEntryStatus.DOWNLOADING
    assert save_calls == []

    # Now simulate a concurrent request_delete() flipping the entry to DELETING
    # while a download poll_progress is in flight and observes all nodes ready.
    async def clobbering_poll_progress(current, *, volume, action):
        await service.request_delete(current.id, keep_files=False)
        current.node_progress = [
            NodeDownloadStatus(node="node-1", status="ready"),
            NodeDownloadStatus(node="node-2", status="ready"),
        ]
        return current

    monkeypatch.setattr(jobs_module, "poll_progress", clobbering_poll_progress)
    save_calls.clear()
    refreshed_after_delete = await service_module._refresh(service._store.get(entry.id), store=service._store)
    assert refreshed_after_delete is not None
    assert refreshed_after_delete.status == ModelCacheEntryStatus.DELETING
    assert service._store.get(entry.id).status == ModelCacheEntryStatus.DELETING
    # Only request_delete saved DELETING; _refresh did NOT overwrite it.
    assert save_calls == [ModelCacheEntryStatus.DELETING]


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_files", [False, True])
async def test_delete_entries_for_volume_ignores_concurrent_removal_before_request_delete(
    monkeypatch, service, keep_files
):
    volume = _volume()
    entry = _make_entry(
        entry_id="model-cache-vol-race",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    real_list_for_volume = service.list_entries_for_volume

    def list_then_delete(volume_id):
        items = real_list_for_volume(volume_id)
        for item in items:
            service._store.delete(item.id)
        return items

    monkeypatch.setattr(service, "list_entries_for_volume", list_then_delete)
    await service.delete_entries_for_volume(volume.id, keep_files=keep_files)
    assert service._store.list_for_volume(volume.id) == []


@pytest.mark.asyncio
async def test_request_delete_missing_id_raises_and_race_before_save_returns_none(monkeypatch, service):
    with pytest.raises(ModelCacheNotFoundError):
        await service.request_delete("missing-id")
    with pytest.raises(ModelCacheNotFoundError):
        await service.request_delete("missing-id", keep_files=True)

    entry = _make_entry(
        entry_id="model-cache-req-race",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)

    def racing_save(item):
        service._store.delete(item.id)
        raise ModelCacheStoreError(f"model cache entry not found: {item.id}")

    monkeypatch.setattr(service._store, "save", racing_save)
    result = await service.request_delete(entry.id, keep_files=False)
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_job_error", [False, True])
async def test_provision_delete_handles_concurrent_deletion(monkeypatch, service, raise_job_error):
    volume = _volume()
    entry = _make_entry(
        entry_id="model-cache-pd-race",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    async def fake_start_delete(current, *, volume):
        service._store.delete(current.id)
        if raise_job_error:
            raise jobs_module.ModelCacheJobError("delete failed")
        current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return current

    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)
    await service.provision_delete(entry.id)
    assert service._store.get(entry.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_job_error", [False, True])
async def test_provision_handles_concurrent_deletion_and_deleting_transition(monkeypatch, service, raise_job_error):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    # 1) Concurrent deletion during start_download.
    deleted_entry = _make_entry(
        entry_id="model-cache-prov-del",
        volume_id=volume.id,
        repo_id="org/prov-del",
        status=ModelCacheEntryStatus.PENDING,
    )
    service._store.create(deleted_entry)

    async def start_download_then_delete(current, *, volume, nodes=None):
        service._store.delete(current.id)
        if raise_job_error:
            raise jobs_module.ModelCacheJobError("boom")
        current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return current

    monkeypatch.setattr(jobs_module, "start_download", start_download_then_delete)
    await service.provision(deleted_entry.id)
    assert service._store.get(deleted_entry.id) is None

    # 2) Concurrent transition to DELETING during start_download must not be clobbered.
    deleting_entry = _make_entry(
        entry_id="model-cache-prov-deleting",
        volume_id=volume.id,
        repo_id="org/prov-deleting",
        status=ModelCacheEntryStatus.PENDING,
    )
    service._store.create(deleting_entry)

    async def start_download_then_flip_deleting(current, *, volume, nodes=None):
        stored = service._store.get(current.id)
        stored.status = ModelCacheEntryStatus.DELETING
        service._store.save(stored)
        if raise_job_error:
            raise jobs_module.ModelCacheJobError("boom")
        current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return current

    monkeypatch.setattr(jobs_module, "start_download", start_download_then_flip_deleting)
    await service.provision(deleting_entry.id)
    assert service._store.get(deleting_entry.id).status == ModelCacheEntryStatus.DELETING


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["updated", "none", "error"])
async def test_provision_new_nodes_handles_concurrent_deletion_and_deleting(monkeypatch, service, outcome):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    # 1) Concurrent deletion during start_download_for_new_nodes.
    deleted_entry = _make_entry(
        entry_id=f"model-cache-pnn-del-{outcome}",
        volume_id=volume.id,
        repo_id=f"org/pnn-del-{outcome}",
        status=ModelCacheEntryStatus.DOWNLOADING,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(deleted_entry)

    async def start_new_nodes_then_delete(current, *, volume):
        service._store.delete(current.id)
        if outcome == "error":
            raise jobs_module.ModelCacheJobError("boom")
        if outcome == "none":
            return None
        current.node_progress.append(NodeDownloadStatus(node="node-2", status="downloading"))
        return current

    monkeypatch.setattr(jobs_module, "start_download_for_new_nodes", start_new_nodes_then_delete)
    await service.provision_new_nodes(deleted_entry.id)
    assert service._store.get(deleted_entry.id) is None

    # 2) Concurrent DELETING transition must not be clobbered.
    deleting_entry = _make_entry(
        entry_id=f"model-cache-pnn-deleting-{outcome}",
        volume_id=volume.id,
        repo_id=f"org/pnn-deleting-{outcome}",
        status=ModelCacheEntryStatus.DOWNLOADING,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(deleting_entry)

    async def start_new_nodes_then_request_delete(current, *, volume):
        await service.request_delete(current.id, keep_files=False)
        if outcome == "error":
            raise jobs_module.ModelCacheJobError("boom")
        if outcome == "none":
            return None
        current.node_progress.append(NodeDownloadStatus(node="node-2", status="downloading"))
        return current

    monkeypatch.setattr(jobs_module, "start_download_for_new_nodes", start_new_nodes_then_request_delete)
    await service.provision_new_nodes(deleting_entry.id)
    assert service._store.get(deleting_entry.id).status == ModelCacheEntryStatus.DELETING


@pytest.mark.asyncio
async def test_sync_nodes_and_sync_all_nodes_handle_concurrent_deletion(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    gone_entry = _make_entry(
        entry_id="model-cache-sync-gone",
        volume_id=volume.id,
        repo_id="org/sync-gone",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    live_entry = _make_entry(
        entry_id="model-cache-sync-live",
        volume_id=volume.id,
        repo_id="org/sync-live",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(gone_entry)
    service._store.create(live_entry)

    async def fake_missing_nodes(current, _volume):
        if current.id == gone_entry.id:
            service._store.delete(current.id)
        return ["node-2"]

    monkeypatch.setattr(jobs_module, "missing_nodes", fake_missing_nodes)

    changed = await service.sync_all_nodes()
    assert [item.id for item in changed] == [live_entry.id]
    assert service._store.get(live_entry.id).status == ModelCacheEntryStatus.DOWNLOADING

    # Direct sync_nodes on a concurrently deleted entry raises ModelCacheNotFoundError.
    direct_gone = _make_entry(
        entry_id="model-cache-sync-direct",
        volume_id=volume.id,
        repo_id="org/sync-direct",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(direct_gone)

    async def missing_then_delete(current, _volume):
        service._store.delete(current.id)
        return ["node-2"]

    monkeypatch.setattr(jobs_module, "missing_nodes", missing_then_delete)
    with pytest.raises(ModelCacheNotFoundError):
        await service.sync_nodes(direct_gone.id)


@pytest.mark.asyncio
async def test_real_non_not_found_store_errors_are_reraised(monkeypatch, service):
    volume = _shared_volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    entry = _make_entry(
        entry_id="model-cache-real-err",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.DOWNLOADING,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry)

    def fail_save(_item):
        raise ModelCacheStoreError("database disk full")

    monkeypatch.setattr(service._store, "save", fail_save)

    async def finish_poll(current, *, volume, action):
        current.node_progress = [NodeDownloadStatus(node="*", status="ready")]
        return current

    monkeypatch.setattr(jobs_module, "poll_progress", finish_poll)
    with pytest.raises(ModelCacheStoreError, match="database disk full"):
        await service_module._refresh(entry, store=service._store)

    entry_pd = _make_entry(
        entry_id="model-cache-real-err-pd",
        volume_id=volume.id,
        repo_id="org/real-err-pd",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_pd)

    async def fake_start_delete(current, *, volume):
        current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return current

    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)
    with pytest.raises(ModelCacheStoreError, match="database disk full"):
        await service.provision_delete(entry_pd.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("race_phase", ["provision_delete", "wait_until_removed"])
async def test_delete_entries_for_volume_planned_entry_concurrent_poll_race_e2e(monkeypatch, service, race_phase):
    """End-to-end simulation of deleting a volume with a planned
    ``model-cache-<cluster_id>`` entry while a concurrent ``list()``/``get()``
    poll observes the finished delete Job and removes the store record.
    """
    volume = _shared_volume(clusterId="ca37ffce")
    planned_entry = _make_entry(
        entry_id="model-cache-ca37ffce",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(planned_entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    monkeypatch.setattr(service_module, "_DELETE_WAIT_POLL_SECONDS", 0)

    delete_entered_target = asyncio.Event()
    poll_removed_entry = asyncio.Event()

    async def fake_ensure_delete_started(current, *, volume):
        return current

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    if race_phase == "provision_delete":

        async def fake_start_delete(current, *, volume):
            delete_entered_target.set()
            await poll_removed_entry.wait()
            current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
            return current

        async def fake_poll_progress(current, *, volume, action):
            current.node_progress = [NodeDownloadStatus(node="*", status="ready")]
            return current

        monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)
        monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

        async def concurrent_poll():
            await delete_entered_target.wait()
            items = await service.list()
            assert items == []
            poll_removed_entry.set()

        await asyncio.gather(
            service.delete_entries_for_volume(volume.id, keep_files=False),
            concurrent_poll(),
        )
    else:

        async def fake_start_delete(current, *, volume):
            current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
            return current

        poll_calls = {"count": 0}

        async def fake_poll_progress(current, *, volume, action):
            poll_calls["count"] += 1
            if poll_calls["count"] == 1:
                # _wait_until_removed's first get() call pauses here while a
                # concurrent list()/get() poll completes the deletion.
                delete_entered_target.set()
                await poll_removed_entry.wait()
                return current
            current.node_progress = [NodeDownloadStatus(node="*", status="ready")]
            return current

        monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)
        monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

        async def concurrent_poll():
            await delete_entered_target.wait()
            with pytest.raises(ModelCacheNotFoundError):
                await service.get(planned_entry.id)
            poll_removed_entry.set()

        await asyncio.gather(
            service.delete_entries_for_volume(volume.id, keep_files=False),
            concurrent_poll(),
        )

    assert service._store.get(planned_entry.id) is None


@pytest.mark.asyncio
async def test_void_save_fake_store_compatibility(monkeypatch):
    class _VoidSaveStore:
        def __init__(self):
            self._entries: dict[str, ModelCacheEntry] = {}

        def create(self, item: ModelCacheEntry) -> ModelCacheEntry:
            self._entries[item.id] = item.model_copy(deep=True)
            return item

        def get(self, entry_id: str) -> ModelCacheEntry | None:
            found = self._entries.get(entry_id)
            return found.model_copy(deep=True) if found is not None else None

        def list(self) -> list[ModelCacheEntry]:
            return [item.model_copy(deep=True) for item in self._entries.values()]

        def save(self, item: ModelCacheEntry) -> None:
            self._entries[item.id] = item.model_copy(deep=True)

        def delete(self, entry_id: str) -> None:
            self._entries.pop(entry_id, None)

    store = _VoidSaveStore()
    svc = ModelCacheService(store)
    volume = _shared_volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    # 1) provision() must not abort when store.save() returns None.
    pending = _make_entry(
        entry_id="model-cache-void-1",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.PENDING,
    )
    store.create(pending)
    start_download_calls = []

    async def fake_start_download(current, *, volume, nodes=None):
        start_download_calls.append(current.id)
        current.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return current

    monkeypatch.setattr(jobs_module, "start_download", fake_start_download)
    await svc.provision(pending.id)
    assert start_download_calls == [pending.id]
    assert store.get(pending.id).status == ModelCacheEntryStatus.DOWNLOADING

    # 2) _refresh() via get() must return the updated entry instead of 404.
    async def fake_poll_progress(current, *, volume, action):
        current.node_progress = [NodeDownloadStatus(node="*", status="ready")]
        return current

    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)
    refreshed = await svc.get(pending.id)
    assert refreshed.status == ModelCacheEntryStatus.READY

    # 3) request_delete() must return the DELETING entry instead of None.
    requested = await svc.request_delete(pending.id, keep_files=False)
    assert requested is not None
    assert requested.status == ModelCacheEntryStatus.DELETING


@pytest.mark.asyncio
async def test_provision_new_nodes_none_preserves_concurrent_downloading_nodes(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    entry = _make_entry(
        entry_id="model-cache-pnn-preserve",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.DOWNLOADING,
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(entry)

    async def fake_start_new_nodes(current, *, volume):
        # Simulate another concurrent sync adding node-2 as downloading in the store.
        latest = service._store.get(current.id)
        latest.node_progress.append(NodeDownloadStatus(node="node-2", status="downloading"))
        service._store.save(latest)

    monkeypatch.setattr(jobs_module, "start_download_for_new_nodes", fake_start_new_nodes)
    await service.provision_new_nodes(entry.id)

    saved = service._store.get(entry.id)
    assert saved.status == ModelCacheEntryStatus.DOWNLOADING
    assert [p.node for p in saved.node_progress] == ["node-1", "node-2"]
    assert saved.node_progress[1].status == "downloading"


@pytest.mark.asyncio
async def test_wait_until_removed_exits_immediately_when_entry_leaves_deleting(monkeypatch, service):
    volume = _shared_volume()
    entry = _make_entry(
        entry_id="model-cache-wait-failed",
        volume_id=volume.id,
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)

    async def fake_ensure_delete_started(current, *, volume):
        raise jobs_module.ModelCacheJobError("kubectl failed")

    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)

    sleep_calls = []

    async def fail_if_slept(seconds):
        sleep_calls.append(seconds)
        raise AssertionError("_wait_until_removed should not sleep once status leaves DELETING")

    monkeypatch.setattr(service_module.asyncio, "sleep", fail_if_slept)

    await service._wait_until_removed(entry.id)
    assert sleep_calls == []
    assert service._store.get(entry.id).status == ModelCacheEntryStatus.FAILED


@pytest.mark.asyncio
async def test_import_existing_models_ignores_a_deleted_volume_or_cluster(monkeypatch, service):
    volume = _volume(kind=StorageVolumeKind.NFS, localDisk=None)
    monkeypatch.setattr(service_module, "_volume_and_cluster_are_live", lambda _volume: False)
    scan_calls = []

    async def fake_scan(volume, *, cluster_id):
        scan_calls.append(volume.id)
        return {"org/model": ["*"]}

    monkeypatch.setattr(jobs_module, "scan_existing_models", fake_scan)
    created = await service.import_existing_models(volume)
    assert created == []
    assert scan_calls == []
    assert service._store.list_for_volume(volume.id) == []


def _patch_storage_volumes(monkeypatch, *volumes):
    from llm_d_lens.storage import store as storage_store

    monkeypatch.setattr(storage_store, "default_store", lambda: SimpleNamespace(list=lambda: list(volumes)))


def test_cleanup_preview_lists_only_lens_downloaded_paths(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    _patch_storage_volumes(monkeypatch, volume)
    owned = _make_entry(
        entry_id="model-cache-owned",
        volume_id=volume.id,
        repo_id="org/owned",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    imported = _make_entry(
        entry_id="model-cache-imported",
        volume_id=volume.id,
        repo_id="org/imported",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.IMPORTED,
    )
    legacy = _make_entry(
        entry_id="model-cache-legacy",
        volume_id=volume.id,
        repo_id="org/legacy",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.UNKNOWN,
    )
    for entry in (owned, imported, legacy):
        service._store.create(entry)

    preview = service.cleanup_preview(volume.id)

    assert preview["entryCount"] == 3
    assert preview["ownedPaths"] == [owned.cache_path]
    assert service.file_cleanup_targets(volume) == {"node-1": [owned.cache_path]}


def test_shared_source_with_another_live_volume_skips_file_cleanup(monkeypatch, service):
    target = _volume(id="vol-target")
    other = _volume(id="vol-other")
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)
    _patch_storage_volumes(monkeypatch, target, other)
    target_entry = _make_entry(
        entry_id="model-cache-target",
        volume_id=target.id,
        repo_id="org/shared",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    other_entry = _make_entry(
        entry_id="model-cache-other",
        volume_id=other.id,
        repo_id="org/shared",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
    )
    service._store.create(target_entry)
    service._store.create(other_entry)

    assert service.file_cleanup_targets(target) == {}
    assert service.cleanup_preview(target.id)["ownedPaths"] == []


@pytest.mark.asyncio
async def test_legacy_entry_without_origin_is_released_without_deleting_files(monkeypatch, service):
    volume = _volume()
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    _patch_storage_volumes(monkeypatch, volume)
    entry = _make_entry(
        entry_id="model-cache-legacy-delete",
        volume_id=volume.id,
        repo_id="org/legacy-delete",
        node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
        origin=ModelCacheOrigin.UNKNOWN,
    )
    service._store.create(entry)
    deleted_jobs = []

    async def record_delete_jobs(current, *, volume):
        deleted_jobs.append(current.id)

    async def fail_start_delete(*_args, **_kwargs):
        raise AssertionError("legacy entries must never start a file-deleting Job")

    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", record_delete_jobs)
    monkeypatch.setattr(jobs_module, "start_delete", fail_start_delete)

    result = await service.request_delete(entry.id, keep_files=False)

    assert result is None
    assert service._store.get(entry.id) is None
    assert deleted_jobs == [entry.id]


@pytest.mark.asyncio
async def test_local_disk_delete_never_creates_an_unpinned_job(monkeypatch):
    volume = _volume()
    entry = _make_entry(
        entry_id="model-cache-unpinned",
        volume_id=volume.id,
        repo_id="org/unpinned",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[],
    )
    applied = []

    async def record_apply(*args, **kwargs):
        applied.append((args, kwargs))

    monkeypatch.setattr(jobs_module, "_apply_job", record_apply)

    result = await jobs_module.start_delete(entry, volume=volume)

    assert result is entry
    assert applied == []


def test_local_disk_shared_source_uses_physical_cluster_identity(monkeypatch, service):
    from llm_d_lens.cluster import registry

    monkeypatch.setattr(registry, "get_cluster", lambda cluster_id: SimpleNamespace(id=cluster_id))
    monkeypatch.setattr(registry, "read_kubeconfig", lambda cluster_id: cluster_id)
    monkeypatch.setattr(
        registry,
        "kubeconfig_server_identity",
        lambda text: "https://api.example:6443" if text in {"cluster-a", "cluster-a-alias"} else text,
    )
    target = _volume(id="vol-a", clusterId="cluster-a")
    other = _volume(id="vol-b", clusterId="cluster-a-alias")
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)
    _patch_storage_volumes(monkeypatch, target, other)
    for entry_id, volume in (("model-cache-pa", target), ("model-cache-pb", other)):
        service._store.create(
            _make_entry(
                entry_id=entry_id,
                volume_id=volume.id,
                repo_id="org/shared",
                node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
            )
        )

    assert service.file_cleanup_targets(target) == {}


def test_nfs_shared_source_ignores_cluster_id_and_normalizes_paths(monkeypatch, service):
    target = _shared_volume(id="vol-nfs-a", clusterId="cluster-a")
    other = _shared_volume(
        id="vol-nfs-b",
        clusterId="cluster-b",
        nfs=NfsSpec(server="NFS.Example", path="/exports/./models"),
    )
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)
    _patch_storage_volumes(monkeypatch, target, other)
    for entry_id, volume in (("model-cache-na", target), ("model-cache-nb", other)):
        service._store.create(
            _make_entry(
                entry_id=entry_id,
                volume_id=volume.id,
                repo_id="org/shared-nfs",
                status=ModelCacheEntryStatus.READY,
            )
        )

    assert service.file_cleanup_targets(target) == {}


def test_dynamic_pvc_downloaded_entry_remains_deletable(monkeypatch, service):
    from llm_d_lens.storage.contracts import DynamicPvcSpec

    volume = _volume(
        id="vol-dynamic",
        kind=StorageVolumeKind.DYNAMIC_PVC,
        localDisk=None,
        dynamicPvc=DynamicPvcSpec(storageClass="fast", namespace="lens"),
    )
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: volume)
    _patch_storage_volumes(monkeypatch, volume)
    entry = _make_entry(
        entry_id="model-cache-dynamic",
        volume_id=volume.id,
        repo_id="org/dynamic",
        status=ModelCacheEntryStatus.READY,
    )
    service._store.create(entry)

    assert service.file_cleanup_targets(volume) == {"*": [entry.cache_path]}

    imported = _make_entry(
        entry_id="model-cache-dynamic-imported",
        volume_id=volume.id,
        repo_id="org/dynamic-imported",
        status=ModelCacheEntryStatus.READY,
        origin=ModelCacheOrigin.IMPORTED,
    )
    service._store.create(imported)
    assert service.file_cleanup_targets(volume) == {"*": [entry.cache_path]}


def test_local_disk_unknown_physical_identity_blocks_source_sharing_deletion(monkeypatch, service):
    target = _volume(id="vol-unknown-a", clusterId="cluster-a")
    other = _volume(id="vol-unknown-b", clusterId="cluster-b")
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)
    _patch_storage_volumes(monkeypatch, target, other)
    monkeypatch.setattr(service_module, "_physical_cluster_identity", lambda *_a, **_k: None)
    for entry_id, volume in (("model-cache-ua", target), ("model-cache-ub", other)):
        service._store.create(
            _make_entry(
                entry_id=entry_id,
                volume_id=volume.id,
                repo_id="org/shared-unknown",
                node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
            )
        )

    assert service.file_cleanup_targets(target) == {}


def test_local_disk_known_different_clusters_do_not_share_a_host_path(monkeypatch, service):
    from llm_d_lens.cluster import registry

    monkeypatch.setattr(registry, "get_cluster", lambda cluster_id: SimpleNamespace(id=cluster_id))
    monkeypatch.setattr(registry, "read_kubeconfig", lambda cluster_id: cluster_id)
    monkeypatch.setattr(registry, "kubeconfig_server_identity", lambda text: f"https://{text}.example:6443")
    target = _volume(id="vol-diff-a", clusterId="cluster-a")
    other = _volume(id="vol-diff-b", clusterId="cluster-b")
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)
    _patch_storage_volumes(monkeypatch, target, other)
    for entry_id, volume in (("model-cache-da", target), ("model-cache-db", other)):
        service._store.create(
            _make_entry(
                entry_id=entry_id,
                volume_id=volume.id,
                repo_id="org/different",
                node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
            )
        )

    assert service.file_cleanup_targets(target) == {"node-1": ["hub/models--org--different"]}


def test_cleanup_scope_resolves_each_cluster_identity_once(monkeypatch, service):
    from llm_d_lens.cluster import registry

    monkeypatch.setattr(registry, "get_cluster", lambda cluster_id: SimpleNamespace(id=cluster_id))
    monkeypatch.setattr(registry, "read_kubeconfig", lambda cluster_id: cluster_id)
    identity_calls = []

    def count_identity(text):
        identity_calls.append(text)
        return f"https://{text}.example:6443"

    monkeypatch.setattr(registry, "kubeconfig_server_identity", count_identity)
    target = _volume(id="vol-memo-a", clusterId="cluster-a")
    other_one = _volume(id="vol-memo-b", clusterId="cluster-a")
    other_two = _volume(id="vol-memo-c", clusterId="cluster-a")
    _patch_storage_volumes(monkeypatch, target, other_one, other_two)
    for entry_id, volume in (
        ("model-cache-ma", target),
        ("model-cache-mb", other_one),
        ("model-cache-mc", other_two),
    ):
        service._store.create(
            _make_entry(
                entry_id=entry_id,
                volume_id=volume.id,
                repo_id="org/memo",
                node_progress=[NodeDownloadStatus(node="node-1", status="ready")],
            )
        )

    service.file_cleanup_targets(target)

    assert identity_calls == ["cluster-a"]


@pytest.mark.asyncio
async def test_shared_source_with_deleting_sibling_volume_prevents_file_cleanup(monkeypatch, service):
    target = _shared_volume(id="vol-del-target")
    other = _shared_volume(id="vol-del-other", status=StorageVolumeStatus.DELETING)
    volumes = {target.id: target, other.id: other}
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volumes.get(volume_id))
    _patch_storage_volumes(monkeypatch, target, other)

    entry_target = _make_entry(
        entry_id="model-cache-del-target",
        volume_id=target.id,
        repo_id="org/shared",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    entry_other = _make_entry(
        entry_id="model-cache-del-other",
        volume_id=other.id,
        repo_id="org/shared",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_target)
    service._store.create(entry_other)

    assert service.file_cleanup_targets(target) == {}
    assert service.cleanup_preview(target.id)["ownedPaths"] == []

    start_delete_calls = []

    async def fail_start_delete(entry, *, volume):
        start_delete_calls.append(entry.id)
        return entry

    monkeypatch.setattr(jobs_module, "start_delete", fail_start_delete)
    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", lambda *_a, **_k: _noop())

    # request_delete must release only the record without wiping shared files.
    result = await service.request_delete(entry_target.id, keep_files=False)
    assert result is None
    assert service._store.get(entry_target.id) is None
    assert service._store.get(entry_other.id) is not None
    assert start_delete_calls == []

    # provision_delete must also re-check ownership against DELETING siblings with surviving entries.
    late_entry = _make_entry(
        entry_id="model-cache-del-late",
        volume_id=target.id,
        repo_id="org/shared",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(late_entry)
    await service.provision_delete(late_entry.id)
    assert service._store.get(late_entry.id) is None
    assert start_delete_calls == []


def test_shared_source_ignores_sibling_entry_already_deleting(monkeypatch, service):
    target = _shared_volume(id="vol-ign-target")
    other = _shared_volume(id="vol-ign-other", status=StorageVolumeStatus.DELETING)
    _patch_storage_volumes(monkeypatch, target, other)
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: target)

    entry_target = _make_entry(
        entry_id="model-cache-ign-target",
        volume_id=target.id,
        repo_id="org/shared",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    entry_other = _make_entry(
        entry_id="model-cache-ign-other",
        volume_id=other.id,
        repo_id="org/shared",
        status=ModelCacheEntryStatus.DELETING,
        node_progress=[NodeDownloadStatus(node="*", status="downloading")],
    )
    service._store.create(entry_target)
    service._store.create(entry_other)

    assert service.file_cleanup_targets(target) == {"*": [entry_target.cache_path]}
    assert service.cleanup_preview(target.id)["ownedPaths"] == [entry_target.cache_path]


@pytest.mark.asyncio
async def test_concurrent_shared_volume_deletes_only_wipe_files_once_across_service_instances(monkeypatch, service):
    vol_a = _shared_volume(id="vol-race-a", status=StorageVolumeStatus.DELETING)
    vol_b = _shared_volume(id="vol-race-b", status=StorageVolumeStatus.DELETING)
    volumes = {vol_a.id: vol_a, vol_b.id: vol_b}
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volumes.get(volume_id))
    _patch_storage_volumes(monkeypatch, vol_a, vol_b)
    monkeypatch.setattr(service_module, "_DELETE_WAIT_POLL_SECONDS", 0)

    entry_a = _make_entry(
        entry_id="model-cache-race-a",
        volume_id=vol_a.id,
        repo_id="org/shared-race",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    entry_b = _make_entry(
        entry_id="model-cache-race-b",
        volume_id=vol_b.id,
        repo_id="org/shared-race",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_a)
    service._store.create(entry_b)

    started_deletes = []
    job_cleanups = []

    async def fake_delete_jobs(entry, *, volume):
        await asyncio.sleep(0)
        job_cleanups.append(entry.id)

    async def fake_start_delete(entry, *, volume):
        await asyncio.sleep(0)
        started_deletes.append(entry.id)
        entry.node_progress = [NodeDownloadStatus(node="*", status="downloading")]
        return entry

    async def fake_ensure_delete_started(entry, *, volume):
        return entry

    async def fake_poll_progress(entry, *, volume, action="download"):
        entry.node_progress = [NodeDownloadStatus(node="*", status="ready")]
        return entry

    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", fake_delete_jobs)
    monkeypatch.setattr(jobs_module, "start_delete", fake_start_delete)
    monkeypatch.setattr(jobs_module, "ensure_delete_started", fake_ensure_delete_started)
    monkeypatch.setattr(jobs_module, "poll_progress", fake_poll_progress)

    svc_a = ModelCacheService(service._store)
    svc_b = ModelCacheService(service._store)
    await asyncio.gather(
        svc_a.delete_entries_for_volume(vol_a.id, keep_files=False),
        svc_b.delete_entries_for_volume(vol_b.id, keep_files=False),
    )

    assert service._store.get(entry_a.id) is None
    assert service._store.get(entry_b.id) is None
    assert len(started_deletes) == 1
    assert len(job_cleanups) == 1
    assert set(started_deletes + job_cleanups) == {entry_a.id, entry_b.id}


@pytest.mark.asyncio
async def test_concurrent_request_delete_on_shared_volumes_releases_first_and_deletes_second(monkeypatch, service):
    vol_a = _shared_volume(id="vol-req-a")
    vol_b = _shared_volume(id="vol-req-b")
    volumes = {vol_a.id: vol_a, vol_b.id: vol_b}
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda volume_id: volumes.get(volume_id))
    _patch_storage_volumes(monkeypatch, vol_a, vol_b)
    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", lambda *_a, **_k: _noop())

    entry_a = _make_entry(
        entry_id="model-cache-req-a",
        volume_id=vol_a.id,
        repo_id="org/shared-req",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    entry_b = _make_entry(
        entry_id="model-cache-req-b",
        volume_id=vol_b.id,
        repo_id="org/shared-req",
        status=ModelCacheEntryStatus.READY,
        node_progress=[NodeDownloadStatus(node="*", status="ready")],
    )
    service._store.create(entry_a)
    service._store.create(entry_b)

    svc_a = ModelCacheService(service._store)
    svc_b = ModelCacheService(service._store)
    res_a, res_b = await asyncio.gather(
        svc_a.request_delete(entry_a.id, keep_files=False),
        svc_b.request_delete(entry_b.id, keep_files=False),
    )

    results = [res_a, res_b]
    assert sum(1 for item in results if item is None) == 1
    deleting = [item for item in results if item is not None]
    assert len(deleting) == 1
    assert deleting[0].status == ModelCacheEntryStatus.DELETING


def test_delete_ownership_lock_works_across_multiple_event_loops(monkeypatch, service):
    vol = _shared_volume(id="vol-loops")
    monkeypatch.setattr(service_module, "get_or_none_volume", lambda _volume_id: vol)
    _patch_storage_volumes(monkeypatch, vol)
    monkeypatch.setattr(jobs_module, "delete_jobs_for_entry", lambda *_a, **_k: _noop())

    for idx in range(2):
        entry = _make_entry(
            entry_id=f"model-cache-loop-{idx}",
            volume_id=vol.id,
            repo_id=f"org/loop-{idx}",
            status=ModelCacheEntryStatus.READY,
            node_progress=[NodeDownloadStatus(node="*", status="ready")],
        )
        service._store.create(entry)
        result = asyncio.run(service.request_delete(entry.id, keep_files=False))
        assert result is not None
        assert result.status == ModelCacheEntryStatus.DELETING
