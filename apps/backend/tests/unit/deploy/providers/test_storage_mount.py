"""Tests for the shared storage-volume mount resolver used by Deploy providers."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_d_lens.deploy.providers.storage_mount import (
    require_cached_model,
    resolve_mount,
    validate_cached_model_arguments,
)
from llm_d_lens.storage import service as storage_service
from llm_d_lens.storage.contracts import (
    LocalDiskSpec,
    NfsSpec,
    StorageVolume,
    StorageVolumeKind,
    StorageVolumePurpose,
    StorageVolumeStatus,
)


@pytest.fixture
def cached_model(monkeypatch):
    from llm_d_lens.model_cache import service

    entry = SimpleNamespace(
        status="ready",
        source=SimpleNamespace(huggingface=SimpleNamespace(repo_id="org/model", revision="main")),
    )
    cache = SimpleNamespace(list=AsyncMock(return_value=[entry]), compute_pending_sync=AsyncMock(return_value={}))
    volume = SimpleNamespace(purposes=["model-cache"], kind=StorageVolumeKind.NFS)
    monkeypatch.setattr(service, "default_service", lambda: cache)
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))
    return cache, volume


@pytest.mark.asyncio
async def test_source_composition_keeps_readonly_cache_and_shared_preflight(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume", "modelSource": "cached-readonly"},
    }
    with pytest.raises(ValueError, match="auto-cache"):
        await require_cached_model(deepcopy(overrides), cluster_id="cluster", provider_id="optimized-baseline")
    await require_cached_model(overrides, cluster_id="cluster", provider_id="source-composition")
    assert overrides["runtime"]["modelSource"] == "cached-readonly"
    assert overrides["runtime"]["cacheOffline"] is True
    cached_model[0].compute_pending_sync.return_value = {"entry": ["new-node"]}
    with pytest.raises(ValueError, match="sync"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="source-composition")


@pytest.mark.asyncio
async def test_require_cached_model_normalizes_offline_source(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume", "cacheOffline": False, "mountPath": "/old/path", "pvcName": "old-pvc"},
    }
    await require_cached_model(overrides, cluster_id="cluster")
    assert overrides["runtime"]["modelSource"] == "auto-cache"
    assert overrides["runtime"]["cacheOffline"] is True
    assert "mountPath" not in overrides["runtime"]
    assert "pvcName" not in overrides["runtime"]
    cached_model[0].list.assert_awaited_once_with(cluster_id="cluster", storage_volume_id="volume")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runtime",
    [{}, {"mountPath": "/cache"}, {"pvcName": "cache"}, {"storageVolumeId": "volume", "modelSource": "huggingface"}],
)
async def test_require_cached_model_rejects_non_cache_sources(runtime):
    with pytest.raises(ValueError, match="Model Cache|auto-cache"):
        await require_cached_model({"model": {"name": "org/model"}, "runtime": runtime}, cluster_id="cluster")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pending", "downloading", "failed", "deleting"])
async def test_require_cached_model_rejects_unready_entries(cached_model, status):
    cached_model[0].list.return_value[0].status = status
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(
            {"model": {"name": "org/model"}, "runtime": {"storageVolumeId": "volume"}}, cluster_id="cluster"
        )


@pytest.mark.asyncio
async def test_require_cached_model_rejects_wrong_model_and_revision(cached_model):
    overrides = {"model": {"name": "other/model"}, "runtime": {"storageVolumeId": "volume"}}
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(overrides, cluster_id="cluster")
    overrides["model"]["name"] = "org/model"
    overrides["customParameters"] = [{"kind": "argument", "name": "revision", "value": "v2", "target": "both"}]
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(overrides, cluster_id="cluster")
    cached_model[0].list.return_value[0].source.huggingface.revision = "v2"
    await require_cached_model(overrides, cluster_id="cluster")


@pytest.mark.asyncio
async def test_require_cached_model_rejects_unsynced_nodes(cached_model):
    cached_model[0].compute_pending_sync.return_value = {"entry": ["new-node"]}
    with pytest.raises(ValueError, match="sync it in Model Cache"):
        await require_cached_model(
            {"model": {"name": "org/model"}, "runtime": {"storageVolumeId": "volume"}}, cluster_id="cluster"
        )


@pytest.mark.asyncio
async def test_preflight_ignores_revision_for_inactive_role(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "argument", "name": "revision", "value": "v2", "target": "prefill"}],
    }
    await require_cached_model(overrides, cluster_id="cluster", provider_id="baseline-vllm")
    cached_model[0].list.return_value[0].source.huggingface.revision = "v2"
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="baseline-vllm")


@pytest.mark.asyncio
async def test_preflight_requires_default_revision_for_other_pd_role(cached_model):
    cached_model[0].list.return_value[0].source.huggingface.revision = "v2"
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "argument", "name": "revision", "value": "v2", "target": "prefill"}],
    }
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="pd-disaggregation")


@pytest.mark.asyncio
async def test_preflight_requires_independent_tokenizer_cache(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "argument", "name": "tokenizer", "value": "other/tokenizer", "target": "decode"}],
    }
    with pytest.raises(ValueError, match="not ready"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="baseline-vllm")


@pytest.mark.asyncio
async def test_require_cached_model_rejects_custom_hf_environment(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "environment", "name": "HF_HUB_OFFLINE", "value": "0", "target": "both"}],
    }
    with pytest.raises(ValueError, match="managed Hugging Face"):
        await require_cached_model(overrides, cluster_id="cluster")


@pytest.mark.asyncio
@pytest.mark.parametrize("tokenizer_revision", [None, "tokenizer-v3"])
async def test_preflight_checks_tokenizer_revision_and_node_sync(cached_model, tokenizer_revision):
    cache = cached_model[0]
    cache.list.return_value[0].source.huggingface.revision = "v2"
    tokenizer_entry = deepcopy(cache.list.return_value[0])
    tokenizer_entry.source.huggingface.repo_id = "other/tokenizer"
    tokenizer_entry.source.huggingface.revision = tokenizer_revision or "v2"
    cache.list.return_value.append(tokenizer_entry)
    custom = [
        {"kind": "argument", "name": "revision", "value": "v2", "target": "decode"},
        {"kind": "argument", "name": "tokenizer", "value": "other/tokenizer", "target": "both"},
    ]
    if tokenizer_revision:
        custom.append(
            {"kind": "argument", "name": "tokenizer-revision", "value": tokenizer_revision, "target": "decode"}
        )
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": custom,
    }
    await require_cached_model(overrides, cluster_id="cluster")
    cache.compute_pending_sync.assert_awaited_once_with(cache.list.return_value)
    cache.compute_pending_sync.return_value = {"tokenizer": ["new-node"]}
    with pytest.raises(ValueError, match="sync it in Model Cache"):
        await require_cached_model(overrides, cluster_id="cluster")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_id", ["baseline-vllm", "pd-disaggregation", "tiered-prefix-cache", "precise-prefix-cache-routing"]
)
async def test_preflight_rejects_conflicting_dependency_arguments(cached_model, provider_id):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [
            {"kind": "argument", "name": "revision", "value": "v2", "target": "both"},
            {"kind": "argument", "name": "revision", "value": "main", "target": "decode"},
        ],
    }
    with pytest.raises(ValueError, match="conflicting --revision"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id=provider_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["revision", "tokenizer", "tokenizer-revision"])
async def test_preflight_rejects_ignored_optimized_dependencies(cached_model, name):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "argument", "name": name, "value": "main", "target": "decode"}],
    }
    with pytest.raises(ValueError, match="does not apply custom"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="optimized-baseline")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["model", "model-path", "code-revision", "hf-config-path", "config", "download-dir"])
async def test_preflight_rejects_unsupported_dependency_overrides(cached_model, name):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume"},
        "customParameters": [{"kind": "argument", "name": name, "value": "other/model", "target": "decode"}],
    }
    with pytest.raises(ValueError, match="does not support"):
        await require_cached_model(overrides, cluster_id="cluster")


@pytest.mark.asyncio
async def test_preflight_rejects_configuration_source_model_override(cached_model):
    overrides = {
        "model": {"name": "org/model"},
        "runtime": {"storageVolumeId": "volume", "configurationSource": {"mode": "suggested-yaml"}},
    }
    with pytest.raises(ValueError, match="configurationSource"):
        await require_cached_model(overrides, cluster_id="cluster", provider_id="optimized-baseline")


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [False, True])
async def test_rendered_argument_validation_checks_role_and_tokenizer(cached_model, shell):
    import yaml

    overrides = {"model": {"name": "org/model"}, "runtime": {"storageVolumeId": "volume"}}
    await require_cached_model(overrides, cluster_id="cluster", provider_id="pd-disaggregation")
    documents = [
        {
            "kind": "Deployment",
            "metadata": {"name": f"model-{role}"},
            "spec": {
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "modelserver",
                                "command": ["sh", "-c"] if shell else ["vllm", "serve"],
                                "args": ["exec vllm serve org/model"] if shell else ["org/model"],
                            }
                        ]
                    }
                }
            },
        }
        for role in ("prefill", "decode")
    ]
    validate_cached_model_arguments(overrides, yaml.safe_dump_all(documents))
    with pytest.raises(ValueError, match="missing model-server roles"):
        validate_cached_model_arguments(overrides, yaml.safe_dump_all(documents[:1]))
    args = documents[1]["spec"]["template"]["spec"]["containers"][0]["args"]
    if shell:
        args[0] += " --tokenizer=other/tokenizer"
    else:
        args.append("--tokenizer=other/tokenizer")
    with pytest.raises(ValueError, match="does not match Model Cache preflight"):
        validate_cached_model_arguments(overrides, yaml.safe_dump_all(documents))


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class _ReadOnlyRunner:
    def __init__(
        self,
        *,
        pvc=None,
        pv=None,
        pvc_result: _Result | None = None,
        pv_result: _Result | None = None,
        exc: BaseException | None = None,
    ):
        self.pvc = pvc
        self.pv = pv
        self.pvc_result = pvc_result
        self.pv_result = pv_result
        self.exc = exc
        self.calls: list[list[str]] = []

    async def run(self, argv, timeout=15):
        self.calls.append([str(item) for item in argv])
        if self.exc is not None:
            raise self.exc
        if argv[:3] == ["kubectl", "get", "pvc"]:
            if self.pvc_result is not None:
                return self.pvc_result
            return _Result(0, json.dumps(self.pvc) if self.pvc is not None else "")
        if argv[:3] == ["kubectl", "get", "pv"]:
            if self.pv_result is not None:
                return self.pv_result
            return _Result(0, json.dumps(self.pv) if self.pv is not None else "")
        raise AssertionError(f"unexpected kubectl call: {argv}")


def _volume(**overrides):
    defaults = {
        "clusterId": "cluster-1",
        "name": "cache",
        "kind": StorageVolumeKind.LOCAL_DISK,
        "status": StorageVolumeStatus.READY,
        "capacity": "100Gi",
        "readOnly": True,
        "purposes": [StorageVolumePurpose.MODEL_CACHE],
        "localDisk": LocalDiskSpec(hostPath="/data/models"),
        "pvcName": "prism-storage-abc",
    }
    defaults.update(overrides)
    return StorageVolume(**defaults)


def _pvc_payload(volume, *, annotations=None, volume_name="prism-pv-abc"):
    metadata = {"name": volume.pvc_name, "namespace": "llm-d-bench-storage"}
    if annotations:
        metadata["annotations"] = annotations
    return {"metadata": metadata, "spec": {"volumeName": volume_name}}


def _pv_payload(*, spec):
    return {"metadata": {"name": "prism-pv-abc"}, "spec": spec}


@pytest.mark.asyncio
async def test_resolve_mount_returns_none_without_storage_volume_id():
    assert await resolve_mount({}, cluster_id="cluster-1") is None
    assert await resolve_mount({"storageVolumeId": ""}, cluster_id="cluster-1") is None


@pytest.mark.asyncio
async def test_resolve_mount_local_disk_returns_verified_inline_hostpath_without_writes(monkeypatch):
    volume = _volume()
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"hostPath": {"path": "/data/models"}}),
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)

    result = await resolve_mount(
        {"storageVolumeId": volume.id}, cluster_id="cluster-1", namespace="llmd-optimized-baseline-1-1-xyz"
    )

    assert result == {
        "volume_source": {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}},
        "mount_path": "/model-cache",
        "read_only": True,
        "model_source": "shared-path",
    }
    assert [call[:3] for call in runner.calls] == [["kubectl", "get", "pvc"], ["kubectl", "get", "pv"]]


@pytest.mark.asyncio
async def test_resolve_mount_nfs_inline_body_and_read_only_semantics(monkeypatch):
    volume = _volume(
        kind=StorageVolumeKind.NFS,
        readOnly=False,
        localDisk=None,
        nfs=NfsSpec(server="nfs.example.com", path="/export/shared"),
    )
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"nfs": {"server": "nfs.example.com", "path": "/export/shared"}}),
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=volume))
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)

    result = await resolve_mount({"storageVolumeId": volume.id}, cluster_id="cluster-1")
    assert result["volume_source"] == {"nfs": {"server": "nfs.example.com", "path": "/export/shared"}}
    assert result["model_source"] == "auto-cache"
    assert result["read_only"] is False

    result = await resolve_mount({"storageVolumeId": volume.id, "modelSource": "auto-cache"}, cluster_id="cluster-1")
    assert result["volume_source"] == {"nfs": {"server": "nfs.example.com", "path": "/export/shared"}}
    assert result["model_source"] == "auto-cache"
    assert result["read_only"] is True
    assert all(call[:3] in (["kubectl", "get", "pvc"], ["kubectl", "get", "pv"]) for call in runner.calls)


@pytest.mark.asyncio
async def test_resolve_mount_rejects_dynamic_pvc_and_non_model_cache_volumes(monkeypatch):
    dynamic = _volume(
        kind=StorageVolumeKind.DYNAMIC_PVC,
        localDisk=None,
        dynamicPvc={"storageClass": "standard", "namespace": "llm-d-bench-storage"},
    )
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=dynamic))
    with pytest.raises(ValueError, match="dynamic-pvc"):
        await resolve_mount({"storageVolumeId": dynamic.id}, cluster_id="cluster-1")

    other = _volume(purposes=[])
    monkeypatch.setattr(storage_service, "get_ready_volume", AsyncMock(return_value=other))
    with pytest.raises(ValueError, match="model cache"):
        await resolve_mount({"storageVolumeId": other.id}, cluster_id="cluster-1")


@pytest.mark.asyncio
async def test_resolve_mount_source_verifies_match_and_uses_live_source(monkeypatch):
    volume = _volume()
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"hostPath": {"path": "/data/models"}}),
    )

    resolution = await storage_service.resolve_mount_source(
        volume, cluster_id="cluster-1", runner=runner, model_source="auto-cache"
    )

    assert resolution.status == "verified_match"
    assert resolution.source_origin == "persistent-volume"
    assert resolution.volume_source == {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}
    assert resolution.read_only is True
    assert resolution.warning is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _Result(1, stderr="Error from server (Forbidden): pvc is forbidden"),
        _Result(1, stderr="Error from server (NotFound): pvc not found"),
        _Result(0, stdout="{not-json"),
        _Result(0, stdout="[]"),
    ],
)
async def test_resolve_mount_source_unverifiable_falls_back_to_recorded_source(failure):
    volume = _volume()
    runner = _ReadOnlyRunner(pvc=None, pv=None, pvc_result=failure)

    resolution = await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)

    assert resolution.status == "unverifiable"
    assert resolution.source_origin == "storage-record"
    assert resolution.volume_source == {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}
    assert resolution.read_only is True
    assert resolution.warning
    assert len(runner.calls) == 1


@pytest.mark.asyncio
async def test_resolve_mount_source_unverifiable_on_pv_read_or_transport_failure():
    volume = _volume()
    pvc = _pvc_payload(volume)
    pv_forbidden = _ReadOnlyRunner(
        pvc=pvc,
        pv_result=_Result(1, stderr="Error from server (Forbidden): pv is forbidden"),
    )
    resolution = await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=pv_forbidden)
    assert resolution.status == "unverifiable"
    assert resolution.source_origin == "storage-record"
    assert resolution.volume_source == {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}

    transport = _ReadOnlyRunner(exc=TimeoutError("timed out"))
    resolution = await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=transport)
    assert resolution.status == "unverifiable"
    assert resolution.source_origin == "storage-record"


@pytest.mark.asyncio
async def test_resolve_mount_source_unauthorized_propagates():
    from llm_d_lens.deploy.slice_capacity import ClusterInventoryAuthError

    volume = _volume()
    runner = _ReadOnlyRunner(pvc_result=_Result(1, stderr="Unauthorized"))

    with pytest.raises(ClusterInventoryAuthError):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_verified_mismatch_fails_closed():
    volume = _volume()
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"hostPath": {"path": "/different/models"}}),
    )

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="does not match"):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_readable_csi_pv_fails_closed():
    volume = _volume()
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"csi": {"driver": "csi.example.com", "volumeHandle": "handle"}}),
    )

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="no supported"):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_without_readable_or_recorded_source_fails_closed():
    volume = _volume(localDisk=None)
    runner = _ReadOnlyRunner(pvc_result=_Result(1, stderr="Forbidden"))

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="source.*unknown"):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_annotation_only_with_unverifiable_pv_fails_closed():
    volume = _volume(localDisk=None)
    annotations = {
        storage_service.STORAGE_SOURCE_KIND_ANNOTATION: "local-disk",
        storage_service.STORAGE_SOURCE_HOST_PATH_ANNOTATION: "/annotated/models",
    }
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume, annotations=annotations),
        pv_result=_Result(1, stderr="Forbidden"),
    )

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="source.*unknown"):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_adopted_foreign_accepts_operator_source_with_warning():
    volume = _volume(adoptedForeign=True)
    runner = _ReadOnlyRunner(pvc_result=_Result(1, stderr="Forbidden"))

    resolution = await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)

    assert resolution.status == "unverifiable"
    assert resolution.source_origin == "storage-record"
    assert resolution.volume_source == {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}
    assert "Operator-supplied" in (resolution.warning or "")

    mismatch_runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume),
        pv=_pv_payload(spec={"hostPath": {"path": "/other/models"}}),
    )
    with pytest.raises(storage_service.StorageVolumeProvisionError, match="does not match"):
        await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=mismatch_runner)


@pytest.mark.asyncio
async def test_resolve_mount_source_ignores_pvc_annotation_mismatch_when_live_pv_is_readable():
    volume = _volume()
    annotations = {
        storage_service.STORAGE_SOURCE_KIND_ANNOTATION: "local-disk",
        storage_service.STORAGE_SOURCE_HOST_PATH_ANNOTATION: "/spoofed/models",
    }
    runner = _ReadOnlyRunner(
        pvc=_pvc_payload(volume, annotations=annotations),
        pv=_pv_payload(spec={"hostPath": {"path": "/data/models"}}),
    )

    resolution = await storage_service.resolve_mount_source(volume, cluster_id="cluster-1", runner=runner)

    assert resolution.status == "verified_match"
    assert resolution.source_origin == "persistent-volume"
    assert resolution.volume_source == {"hostPath": {"path": "/data/models", "type": "DirectoryOrCreate"}}
    assert resolution.warning is None
