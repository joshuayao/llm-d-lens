"""Tests for storage volume provisioning/deletion service logic."""

import json
import subprocess
from dataclasses import dataclass

import pytest

from llm_d_lens.infrastructure.process import CommandResult
from llm_d_lens.storage import service as storage_service
from llm_d_lens.storage.contracts import (
    DynamicPvcSpec,
    LocalDiskSpec,
    NfsSpec,
    StorageVolume,
    StorageVolumeKind,
    StorageVolumePurpose,
    StorageVolumeStatus,
)
from llm_d_lens.storage.service import (
    StorageVolumeInUseError,
    StorageVolumeService,
    _pv_manifest,
    _pvc_manifest,
    compute_node_drift,
    create_volume_objects,
    delete_volume_objects,
    discover_nodes,
    discover_storage_classes,
    get_ready_volume,
)
from llm_d_lens.storage.store import StorageVolumeStore


@dataclass
class FakeResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class FakeRunner:
    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.calls: list[list[str]] = []

    async def run(self, argv, **kwargs):
        self.calls.append(list(argv))
        if self.ok and list(argv[:3]) == ["kubectl", "get", "pvc"]:
            return FakeResult(0, stdout="Bound" if "jsonpath" in " ".join(str(arg) for arg in argv) else "")
        return FakeResult(0 if self.ok else 1, stderr="" if self.ok else "boom")


async def _home_source_matches(*_args, **_kwargs) -> bool:
    return True


def _local_disk_volume(**overrides) -> StorageVolume:
    defaults = {
        "clusterId": "cluster-1",
        "name": "qwen-cache",
        "kind": StorageVolumeKind.LOCAL_DISK,
        "capacity": "100Gi",
        "readOnly": True,
        "localDisk": LocalDiskSpec(hostPath="/data/models", namespace="llm-d-bench-storage"),
    }
    defaults.update(overrides)
    return StorageVolume(**defaults)


def _nfs_volume(**overrides) -> StorageVolume:
    defaults = {
        "clusterId": "cluster-1",
        "name": "shared-cache",
        "kind": StorageVolumeKind.NFS,
        "capacity": "10Gi",
        "readOnly": False,
        "nfs": NfsSpec(server="nfs.example.com", path="/export/shared-cache", namespace="llm-d-bench-storage"),
    }
    defaults.update(overrides)
    return StorageVolume(**defaults)


def _dynamic_pvc_volume(**overrides) -> StorageVolume:
    defaults = {
        "clusterId": "cluster-1",
        "name": "dynamic-cache",
        "kind": StorageVolumeKind.DYNAMIC_PVC,
        "capacity": "50Gi",
        "readOnly": True,
        "dynamicPvc": DynamicPvcSpec(storageClass="standard", namespace="llm-d-bench-storage"),
    }
    defaults.update(overrides)
    return StorageVolume(**defaults)


def test_pv_manifest_local_disk_has_no_node_affinity_and_is_rwx():
    manifest = _pv_manifest(_local_disk_volume())
    assert "nodeAffinity" not in manifest["spec"]
    assert manifest["spec"]["hostPath"] == {"path": "/data/models", "type": "DirectoryOrCreate"}
    assert manifest["spec"]["accessModes"] == ["ReadWriteMany"]
    assert manifest["spec"]["persistentVolumeReclaimPolicy"] == "Retain"


def test_pv_manifest_nfs_has_no_node_affinity():
    manifest = _pv_manifest(_nfs_volume())
    assert "nodeAffinity" not in manifest["spec"]
    assert manifest["spec"]["nfs"] == {"server": "nfs.example.com", "path": "/export/shared-cache"}


def test_pv_manifest_dynamic_pvc_is_none():
    assert _pv_manifest(_dynamic_pvc_volume()) is None


def test_pvc_manifest_dynamic_pvc_references_storage_class():
    manifest = _pvc_manifest(_dynamic_pvc_volume())
    assert manifest["spec"]["storageClassName"] == "standard"
    assert manifest["metadata"]["namespace"] == "llm-d-bench-storage"


def test_pvc_manifest_local_disk_binds_to_static_pv():
    volume = _local_disk_volume()
    manifest = _pvc_manifest(volume)
    assert manifest["spec"]["volumeName"] == f"prism-storage-{volume.id}"
    assert manifest["spec"]["storageClassName"] == ""


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_returns_pvc_name_unchanged_when_already_home_namespace(monkeypatch):
    """No satellite is needed (and no kubectl calls happen) when the Deploy
    namespace already matches where Storage registered the volume's PVC."""
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    volume = _local_disk_volume(pvcName="prism-storage-abc")

    result = await storage_service.ensure_mount_in_namespace(
        volume, namespace="llm-d-bench-storage", cluster_id="cluster-1"
    )
    assert result == "prism-storage-abc"
    assert runner.calls == []


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_creates_satellite_pv_and_pvc_for_nfs(monkeypatch):
    """Reproduces the sprocean-cluster incident: a Deploy namespace different
    from Storage's fixed namespace must get its own PV/PVC pair pointing at
    the same NFS export, or the Pod fails scheduling with
    'persistentvolumeclaim ... not found'.
    """
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    monkeypatch.setattr(storage_service, "_home_pv_source_matches", _home_source_matches)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    volume = _nfs_volume(pvcName="prism-storage-abc")
    result = await storage_service.ensure_mount_in_namespace(
        volume, namespace="llmd-optimized-baseline-1-1-xyz", cluster_id="cluster-1"
    )
    assert result == "prism-storage-abc"
    assert any(call[:2] == ["kubectl", "apply"] for call in runner.calls)
    assert any(call[:3] == ["kubectl", "get", "pvc"] for call in runner.calls)


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_resets_a_released_satellite_pv(monkeypatch):
    """Pool reuse: a Released satellite PV must be reset before the new PVC can bind."""
    volume = _nfs_volume(pvcName="prism-storage-abc")
    namespace = "lens-deploy-01"
    pv_name = storage_service._satellite_pv_name(volume, namespace=namespace)
    desired = storage_service._satellite_pv_manifest(volume, namespace=namespace)
    released = {
        **desired,
        "metadata": {
            **desired["metadata"],
            "uid": "pv-uid",
        },
        "spec": {
            **desired["spec"],
            "claimRef": {"namespace": namespace, "name": "prism-storage-abc", "uid": "old-uid"},
        },
        "status": {"phase": "Released"},
    }
    pvc_pending = {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": "prism-storage-abc",
            "namespace": namespace,
            "uid": "new-uid",
            "labels": {"prism.ai/storage-volume-id": volume.id},
        },
        "spec": {
            "volumeName": pv_name,
            "accessModes": ["ReadWriteMany"],
            "resources": {"requests": {"storage": volume.capacity}},
        },
        "status": {"phase": "Pending"},
    }
    state = {"patched": False, "applied": False, "deleted": []}

    class ReleasedRunner:
        async def run(self, argv, **kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(0, stdout=json.dumps(released))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                if "jsonpath" in " ".join(argv):
                    return FakeResult(0, stdout="Bound")
                return FakeResult(0, stdout=json.dumps(pvc_pending))
            if argv[:2] == ["kubectl", "patch"]:
                state["patched"] = True
                return FakeResult(0, stdout="patched")
            if argv[:2] == ["kubectl", "apply"]:
                state["applied"] = True
                return FakeResult(0, stdout="applied")
            if argv[:2] == ["kubectl", "delete"]:
                state["deleted"].append(argv[2])
                return FakeResult(0)
            return FakeResult(0)

    runner = ReleasedRunner()
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    monkeypatch.setattr(storage_service, "_home_pv_source_matches", _home_source_matches)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    await storage_service.ensure_mount_in_namespace(volume, namespace=namespace, cluster_id="cluster-1")

    assert state["patched"] is True
    assert state["applied"] is True
    assert state["deleted"] == []


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_recreates_a_spec_mismatched_satellite_pv(monkeypatch):
    volume = _nfs_volume(pvcName="prism-storage-abc", capacity="10Gi")
    namespace = "lens-deploy-01"
    desired = storage_service._satellite_pv_manifest(volume, namespace=namespace)
    mismatched = {
        **desired,
        "metadata": {**desired["metadata"], "uid": "pv-uid"},
        "spec": {**desired["spec"], "capacity": {"storage": "999Gi"}},
        "status": {"phase": "Released"},
    }
    state = {"deleted": [], "applied": False}

    class MismatchRunner:
        async def run(self, argv, **kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(0, stdout=json.dumps(mismatched))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                if "jsonpath" in " ".join(argv):
                    return FakeResult(0, stdout="Bound")
                return FakeResult(0, stdout="")
            if argv[:2] == ["kubectl", "delete"]:
                state["deleted"].append(argv[2])
                return FakeResult(0)
            if argv[:2] == ["kubectl", "apply"]:
                state["applied"] = True
                return FakeResult(0, stdout="applied")
            return FakeResult(0)

    runner = MismatchRunner()
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    monkeypatch.setattr(storage_service, "_home_pv_source_matches", _home_source_matches)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    await storage_service.ensure_mount_in_namespace(volume, namespace=namespace, cluster_id="cluster-1")

    assert state["deleted"] == ["pvc", "pv"]
    assert state["applied"] is True


def test_satellite_spec_matches_normalizes_api_defaults():
    volume = _nfs_volume(capacity="100Gi")
    desired = storage_service._satellite_pv_manifest(volume, namespace="lens-deploy-01")
    existing = {**desired, "spec": {**desired["spec"]}}
    # The API server omits an empty storageClassName and canonicalizes 102400Mi.
    existing["spec"].pop("storageClassName")
    existing["spec"]["capacity"] = {"storage": "102400Mi"}
    existing["spec"]["accessModes"] = ["ReadWriteMany"]

    assert storage_service._canonical_quantity("102400Mi") == "100Gi"
    assert storage_service._satellite_spec_matches(existing, desired) is True


@pytest.mark.asyncio
async def test_reconcile_satellite_volume_does_not_patch_a_missing_pv(monkeypatch):
    """A PVC-only reset must not attempt to patch a PV that no longer exists."""
    volume = _nfs_volume()
    status = {
        "pvName": storage_service._satellite_pv_name(volume, namespace="lens-deploy-01"),
        "pvcName": storage_service._pvc_name(volume),
        "pvPhase": None,
        "pvcPhase": "Lost",
        "pvcBound": False,
        "pvcNeedsRecreate": True,
        "pvNeedsReset": True,
        "pvExists": False,
        "pvNeedsClaimClear": False,
        "pvSpecMatches": True,
        "foreign": False,
        "pvForbidden": False,
        "pvcForbidden": False,
        "reason": "PersistentVolumeClaim is Lost; Lens will recreate it.",
    }

    async def _status(*_args, **_kwargs):
        return dict(status)

    monkeypatch.setattr(storage_service, "satellite_storage_status", _status)
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)
    monkeypatch.setattr(storage_service, "_home_pv_source_matches", _home_source_matches)

    result = await storage_service.reconcile_satellite_volume(
        volume, namespace="lens-deploy-01", cluster_id="cluster-1"
    )

    assert result["pvNeedsReset"] is True
    assert not any(call[:2] == ["kubectl", "patch"] for call in runner.calls)
    assert [
        "kubectl",
        "delete",
        "pvc",
        storage_service._pvc_name(volume),
        "--ignore-not-found=true",
        "--namespace",
        "lens-deploy-01",
    ] in runner.calls


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_rejects_dynamic_pvc_cross_namespace(monkeypatch):
    """A dynamic-pvc volume's PVC is bound 1:1 to one real CSI-provisioned
    volume; mirroring it into another namespace would silently create a
    brand-new, empty volume, so this must raise instead of a Deploy that
    appears to succeed but serves an empty cache.
    """
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    volume = _dynamic_pvc_volume(pvcName="prism-storage-abc")

    with pytest.raises(storage_service.StorageVolumeProvisionError):
        await storage_service.ensure_mount_in_namespace(
            volume, namespace="llmd-optimized-baseline-1-1-xyz", cluster_id="cluster-1"
        )
    assert runner.calls == []


@pytest.mark.asyncio
async def test_storage_resource_statuses_nests_bound_pv_under_pvc(monkeypatch):
    volume = _local_disk_volume(id="storage-abc")

    async def fake_list_resources(resource, **kwargs):
        assert kwargs["cluster_id"] == "cluster-1"
        if resource == "persistentvolumeclaims":
            assert kwargs.get("namespace") == "llm-d-bench-storage"
            assert kwargs.get("all_namespaces") is not True
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "prism-storage-storage-abc",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": volume.id},
                        "creationTimestamp": "2026-09-01T00:00:00Z",
                        "uid": "pvc-uid",
                    },
                    "spec": {
                        "accessModes": ["ReadWriteMany"],
                        "volumeName": "prism-storage-storage-abc",
                        "storageClassName": "",
                        "volumeMode": "Filesystem",
                    },
                    "status": {"phase": "Bound", "capacity": {"storage": "100Gi"}},
                }
            ]
        assert "prism.ai/storage-volume-id" in str(kwargs.get("selector") or "")
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {
                    "name": "prism-storage-storage-abc",
                    "labels": {"prism.ai/storage-volume-id": volume.id},
                    "creationTimestamp": "2026-09-01T00:00:00Z",
                    "uid": "pv-uid",
                },
                "spec": {
                    "accessModes": ["ReadWriteMany"],
                    "capacity": {"storage": "100Gi"},
                    "claimRef": {"namespace": "llm-d-bench-storage", "name": "prism-storage-storage-abc"},
                    "persistentVolumeReclaimPolicy": "Retain",
                    "volumeMode": "Filesystem",
                    "hostPath": {"path": "/mnt/models"},
                },
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([volume])

    assert statuses == {
        volume.id: {
            "persistentVolumeClaims": [
                {
                    "name": "prism-storage-storage-abc",
                    "namespace": "llm-d-bench-storage",
                    "phase": "Bound",
                    "capacity": "100Gi",
                    "accessModes": ["ReadWriteMany"],
                    "storageClassName": None,
                    "volumeMode": "Filesystem",
                    "createdAt": "2026-09-01T00:00:00Z",
                    "uid": "pvc-uid",
                    "volumeName": "prism-storage-storage-abc",
                    "persistentVolume": {
                        "name": "prism-storage-storage-abc",
                        "namespace": None,
                        "phase": "Bound",
                        "capacity": "100Gi",
                        "accessModes": ["ReadWriteMany"],
                        "storageClassName": None,
                        "volumeMode": "Filesystem",
                        "createdAt": "2026-09-01T00:00:00Z",
                        "uid": "pv-uid",
                        "reclaimPolicy": "Retain",
                        "source": {"type": "hostPath", "detail": "/mnt/models"},
                    },
                }
            ],
        }
    }


@pytest.mark.asyncio
async def test_storage_resource_statuses_excludes_satellite_pvcs_and_pvs(monkeypatch):
    """Deployment-namespace satellites (a same-named PVC bound to a
    ``prism.ai/storage-mount-namespace``-labelled PV, see
    ``ensure_mount_in_namespace``) must never appear in the Storage table:
    only the home-namespace PVC and its own PV are this volume's resources.
    """
    volume = _nfs_volume(id="storage-abc")

    async def fake_list_resources(resource, **kwargs):
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "prism-storage-storage-abc",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": volume.id},
                    },
                    "spec": {"volumeName": "prism-storage-storage-abc"},
                    "status": {"phase": "Bound"},
                },
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "prism-storage-storage-abc",
                        "namespace": "llmd-optimized-baseline-1-1-xyz",
                        "labels": {"prism.ai/storage-volume-id": volume.id},
                    },
                    "spec": {"volumeName": "prism-storage-storage-abc-mnt-llmd-optimized-baseline-1-1-xyz"},
                    "status": {"phase": "Bound"},
                },
            ]
        # The satellite PV selector excludes anything labelled
        # storage-mount-namespace, so kubectl would never return it here.
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {"name": "prism-storage-storage-abc", "labels": {"prism.ai/storage-volume-id": volume.id}},
                "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "prism-storage-storage-abc"}},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([volume])
    claims = statuses[volume.id]["persistentVolumeClaims"]

    assert len(claims) == 1
    assert claims[0]["namespace"] == "llm-d-bench-storage"
    assert claims[0]["persistentVolume"]["name"] == "prism-storage-storage-abc"


@pytest.mark.asyncio
async def test_storage_resource_statuses_resolves_an_alias_labelled_adopted_pair(monkeypatch):
    volume = _local_disk_volume(id="storage-new", pvcName="retained-pvc", pvName="retained-pv")
    monkeypatch.setattr(
        storage_service,
        "_accepted_satellite_owner_ids",
        lambda item, store=None: {item.id, "storage-old"},
    )

    async def fake_list_resources(resource, **kwargs):
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "retained-pvc",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": "storage-old"},
                    },
                    "spec": {"volumeName": "retained-pv"},
                    "status": {"phase": "Bound"},
                }
            ]
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {"name": "retained-pv", "labels": {"prism.ai/storage-volume-id": "storage-old"}},
                "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "retained-pvc"}},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([volume])

    claims = statuses[volume.id]["persistentVolumeClaims"]
    assert len(claims) == 1
    assert claims[0]["name"] == "retained-pvc"
    assert claims[0]["persistentVolume"]["name"] == "retained-pv"


@pytest.mark.asyncio
async def test_storage_resource_statuses_resolves_an_unlabelled_adopted_pvc_by_name(monkeypatch):
    volume = _local_disk_volume(id="storage-new", pvcName="retained-pvc", pvName="retained-pv")

    async def fake_list_resources(resource, **kwargs):
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {"name": "retained-pvc", "namespace": "llm-d-bench-storage"},
                    "spec": {"volumeName": "retained-pv"},
                    "status": {"phase": "Bound"},
                }
            ]
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {"name": "retained-pv"},
                "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "retained-pvc"}},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([volume])

    claims = statuses[volume.id]["persistentVolumeClaims"]
    assert len(claims) == 1
    assert claims[0]["name"] == "retained-pvc"
    assert claims[0]["persistentVolume"]["name"] == "retained-pv"


@pytest.mark.asyncio
async def test_storage_resource_statuses_does_not_attribute_another_volumes_objects(monkeypatch):
    first = _local_disk_volume(id="storage-a", pvcName="pvc-a", pvName="pv-a")
    second = _local_disk_volume(id="storage-b", pvcName="pvc-b", pvName="pv-b")

    async def fake_list_resources(resource, **kwargs):
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "pvc-b",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": "storage-b"},
                    },
                    "spec": {"volumeName": "pv-b"},
                    "status": {"phase": "Bound"},
                }
            ]
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {"name": "pv-b", "labels": {"prism.ai/storage-volume-id": "storage-b"}},
                "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "pvc-b"}},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([first, second])

    assert statuses[first.id]["persistentVolumeClaims"] == []
    assert len(statuses[second.id]["persistentVolumeClaims"]) == 1


@pytest.mark.asyncio
async def test_storage_resource_statuses_degrades_for_a_namespace_scoped_identity(monkeypatch):
    volume = _local_disk_volume(id="storage-new", pvcName="retained-pvc", pvName="retained-pv")

    async def fake_list_resources(resource, **kwargs):
        if resource == "persistentvolumeclaims":
            if kwargs.get("all_namespaces"):
                raise storage_service.StoragePermissionError("forbidden")
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {"name": "retained-pvc", "namespace": "llm-d-bench-storage"},
                    "spec": {"volumeName": "retained-pv"},
                    "status": {"phase": "Bound"},
                }
            ]
        raise storage_service.StoragePermissionError("forbidden")

    class _Runner:
        async def run(self, argv, *, timeout=None):
            assert list(argv[:3]) == ["kubectl", "get", "pv"]
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {
                        "kind": "PersistentVolume",
                        "metadata": {"name": "retained-pv"},
                        "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "retained-pvc"}},
                        "status": {"phase": "Bound"},
                    }
                ),
                "",
            )

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    statuses = await storage_service.storage_resource_statuses([volume])

    claims = statuses[volume.id]["persistentVolumeClaims"]
    assert len(claims) == 1
    assert claims[0]["name"] == "retained-pvc"
    assert claims[0]["persistentVolume"]["name"] == "retained-pv"


@pytest.mark.asyncio
async def test_storage_resource_statuses_scopes_listing_and_gets_only_unlabelled_pvs(monkeypatch):
    labeled = _local_disk_volume(id="storage-labeled", pvcName="pvc-labeled", pvName="pv-labeled")
    adopted = _local_disk_volume(id="storage-adopted", pvcName="pvc-adopted", pvName="pv-adopted")
    calls: list[tuple[str, str | None, str | None]] = []
    gets: list[str] = []

    async def fake_list_resources(resource, **kwargs):
        calls.append((resource, kwargs.get("namespace"), kwargs.get("selector")))
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "pvc-labeled",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": labeled.id},
                    },
                    "spec": {"volumeName": "pv-labeled"},
                    "status": {"phase": "Bound"},
                },
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {"name": "pvc-adopted", "namespace": "llm-d-bench-storage"},
                    "spec": {"volumeName": "pv-adopted"},
                    "status": {"phase": "Bound"},
                },
            ]
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {"name": "pv-labeled", "labels": {"prism.ai/storage-volume-id": labeled.id}},
                "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "pvc-labeled"}},
                "status": {"phase": "Bound"},
            }
        ]

    class _Runner:
        async def run(self, argv, *, timeout=None):
            gets.append(str(argv[3]))
            return CommandResult(
                tuple(argv),
                0,
                json.dumps(
                    {
                        "kind": "PersistentVolume",
                        "metadata": {"name": "pv-adopted"},
                        "spec": {"claimRef": {"namespace": "llm-d-bench-storage", "name": "pvc-adopted"}},
                        "status": {"phase": "Bound"},
                    }
                ),
                "",
            )

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    statuses = await storage_service.storage_resource_statuses([labeled, adopted])

    pvc_calls = [call for call in calls if call[0] == "persistentvolumeclaims"]
    pv_calls = [call for call in calls if call[0] == "persistentvolumes"]
    assert len(pvc_calls) == 1
    assert pvc_calls[0][1] == "llm-d-bench-storage"
    assert len(pv_calls) == 1
    assert "prism.ai/storage-volume-id" in str(pv_calls[0][2])
    assert gets == ["pv-adopted"]
    assert statuses[labeled.id]["persistentVolumeClaims"][0]["persistentVolume"]["name"] == "pv-labeled"
    assert statuses[adopted.id]["persistentVolumeClaims"][0]["persistentVolume"]["name"] == "pv-adopted"


@pytest.mark.asyncio
async def test_storage_resource_statuses_isolates_cluster_failures(monkeypatch):
    """A volume whose cluster can no longer be resolved (e.g. it was
    deregistered while the volume record still references its id --
    reproduced live: ``kubeconfig_environment`` raising ``FileNotFoundError``
    for a stale ``cluster_id``) must not blank out the live status of
    volumes on other, healthy clusters requested in the same call.
    """
    healthy = _local_disk_volume(id="storage-healthy", clusterId="cluster-ok")
    stale = _local_disk_volume(id="storage-stale", clusterId="cluster-gone")

    async def fake_list_resources(resource, **kwargs):
        if kwargs["cluster_id"] == "cluster-gone":
            raise FileNotFoundError("cluster 'cluster-gone' not found")
        if resource == "persistentvolumeclaims":
            return [
                {
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": "prism-storage-storage-healthy",
                        "namespace": "llm-d-bench-storage",
                        "labels": {"prism.ai/storage-volume-id": healthy.id},
                    },
                    "spec": {"volumeName": "prism-storage-storage-healthy"},
                    "status": {"phase": "Bound"},
                }
            ]
        return [
            {
                "kind": "PersistentVolume",
                "metadata": {
                    "name": "prism-storage-storage-healthy",
                    "labels": {"prism.ai/storage-volume-id": healthy.id},
                },
                "spec": {},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    statuses = await storage_service.storage_resource_statuses([healthy, stale])

    assert len(statuses[healthy.id]["persistentVolumeClaims"]) == 1
    assert (
        statuses[healthy.id]["persistentVolumeClaims"][0]["persistentVolume"]["name"] == "prism-storage-storage-healthy"
    )
    assert statuses[stale.id]["persistentVolumeClaims"] == []


@pytest.mark.asyncio
async def test_create_volume_objects_captures_known_nodes_baseline(monkeypatch):
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        assert resource == "nodes"
        return [
            {"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
            {"metadata": {"name": "node-2"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)

    volume = _local_disk_volume()
    result = await create_volume_objects(volume, cluster_id="cluster-1")
    assert result.status == StorageVolumeStatus.READY
    assert result.known_nodes == ["node-1", "node-2"]


@pytest.mark.asyncio
async def test_create_volume_objects_skips_known_nodes_for_nfs(monkeypatch):
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    volume = _nfs_volume()
    result = await create_volume_objects(volume, cluster_id="cluster-1")
    assert result.status == StorageVolumeStatus.READY
    assert result.known_nodes == []


@pytest.mark.asyncio
async def test_compute_node_drift_reports_new_nodes(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        return [
            {"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
            {"metadata": {"name": "node-2"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    volume = _local_disk_volume(knownNodes=["node-1"])
    drift = await compute_node_drift([volume])
    assert drift == {volume.id: ["node-2"]}


@pytest.mark.asyncio
async def test_compute_node_drift_ignores_removed_nodes(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        return [{"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    volume = _local_disk_volume(knownNodes=["node-1", "node-2"])
    drift = await compute_node_drift([volume])
    assert drift == {}


@pytest.mark.asyncio
async def test_compute_node_drift_skips_volumes_without_baseline(monkeypatch):
    called = False

    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    volume = _local_disk_volume()  # known_nodes defaults to []
    drift = await compute_node_drift([volume])
    assert drift == {}
    assert called is False


@pytest.mark.asyncio
async def test_compute_node_drift_skips_non_local_disk_kinds(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        return [{"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    volume = _nfs_volume()
    drift = await compute_node_drift([volume])
    assert drift == {}


@pytest.mark.asyncio
async def test_acknowledge_nodes_rebaselines_local_disk_volume(monkeypatch, tmp_path):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        return [
            {"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
            {"metadata": {"name": "node-2"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume(knownNodes=["node-1"])
    store.create(volume)
    service = StorageVolumeService(store)
    updated = await service.acknowledge_nodes(volume.id)
    assert updated.known_nodes == ["node-1", "node-2"]


@pytest.mark.asyncio
async def test_create_volume_objects_marks_ready_on_success(monkeypatch):
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    volume = _local_disk_volume()
    result = await create_volume_objects(volume, cluster_id="cluster-1")
    assert result.status == StorageVolumeStatus.READY
    assert result.pvc_name == f"prism-storage-{volume.id}"
    assert result.pv_name == f"prism-storage-{volume.id}"
    assert [call[:2] for call in runner.calls] == [
        ["kubectl", "get"],
        ["kubectl", "get"],
        ["kubectl", "apply"],
    ]


@pytest.mark.asyncio
async def test_create_volume_objects_marks_failed_on_kubectl_error(monkeypatch):
    runner = FakeRunner(ok=False)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)

    volume = _local_disk_volume()
    result = await create_volume_objects(volume, cluster_id="cluster-1")
    assert result.status == StorageVolumeStatus.FAILED
    assert "boom" in (result.failure_detail or "")


@pytest.mark.asyncio
async def test_delete_volume_objects_deletes_pvc_and_pv(monkeypatch):
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    # delete_volume_objects also clears leftover Model Cache Jobs for the
    # volume (see delete_jobs_for_volume) via its own scoped_runner() call.
    import llm_d_lens.model_cache.jobs as model_cache_jobs

    monkeypatch.setattr(model_cache_jobs, "scoped_runner", lambda cluster_id: runner)

    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    volume.pv_name = "prism-storage-abc"
    await delete_volume_objects(volume, cluster_id="cluster-1")
    assert any(call[:3] == ["kubectl", "delete", "job"] for call in runner.calls)
    assert any(call[:3] == ["kubectl", "delete", "pvc"] for call in runner.calls)
    assert any(call[:3] == ["kubectl", "delete", "pv"] for call in runner.calls)
    # Satellites are removed by the volume-id selector in every namespace.
    assert any(
        call[:3] == ["kubectl", "delete", "pvc"]
        and "--all-namespaces" in call
        and f"prism.ai/storage-volume-id={volume.id}" in call
        for call in runner.calls
    )
    assert any(
        call[:3] == ["kubectl", "delete", "pv"] and f"prism.ai/storage-volume-id={volume.id}" in call
        for call in runner.calls
    )


@pytest.mark.asyncio
async def test_delete_volume_objects_is_noop_when_cluster_no_longer_exists(monkeypatch):
    """Deleting a volume whose cluster was deregistered must not raise --
    reproduced live: deleting a ``local-disk`` volume after its cluster was
    removed surfaced ``FileNotFoundError`` from ``scoped_runner`` as a 500,
    leaving the volume permanently undeletable via the API.
    """

    def _raise_missing_cluster(cluster_id):
        raise FileNotFoundError(f"cluster {cluster_id!r} not found")

    monkeypatch.setattr(storage_service, "scoped_runner", _raise_missing_cluster)

    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    volume.pv_name = "prism-storage-abc"

    await delete_volume_objects(volume, cluster_id="cluster-gone")


@pytest.mark.asyncio
async def test_discover_storage_classes_reports_default(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        assert resource == "storageclasses"
        return [
            {
                "metadata": {
                    "name": "standard",
                    "annotations": {"storageclass.kubernetes.io/is-default-class": "true"},
                },
                "provisioner": "kubernetes.io/aws-ebs",
            },
            {"metadata": {"name": "manual"}, "provisioner": "kubernetes.io/no-provisioner"},
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    classes = await discover_storage_classes("cluster-1")
    assert {item.name: item.is_default for item in classes} == {"standard": True, "manual": False}


@pytest.mark.asyncio
async def test_discover_nodes_reports_ready(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        assert resource == "nodes"
        return [
            {"metadata": {"name": "node-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
            {"metadata": {"name": "node-2"}, "status": {"conditions": [{"type": "Ready", "status": "False"}]}},
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    nodes = await discover_nodes("cluster-1")
    assert {node.name: node.ready for node in nodes} == {"node-1": True, "node-2": False}
    assert all(node.schedulable for node in nodes)


@pytest.mark.asyncio
async def test_discover_nodes_reports_schedulable_from_control_plane_taints(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        return [
            {
                "metadata": {"name": "control-plane-tainted"},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                "spec": {"taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}]},
            },
            {
                "metadata": {"name": "master-tainted"},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                "spec": {"taints": [{"key": "node-role.kubernetes.io/master", "effect": "NoExecute"}]},
            },
            {
                "metadata": {"name": "single-node-control-plane"},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                "spec": {"taints": []},
            },
            {
                "metadata": {"name": "worker-1"},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                "spec": {},
            },
            {
                "metadata": {"name": "other-taint"},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                "spec": {"taints": [{"key": "some.other/taint", "effect": "NoSchedule"}]},
            },
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    nodes = await discover_nodes("cluster-1")
    assert {node.name: node.schedulable for node in nodes} == {
        "control-plane-tainted": False,
        "master-tainted": False,
        "single-node-control-plane": True,
        "worker-1": True,
        "other-taint": True,
    }


@pytest.mark.asyncio
async def test_get_ready_volume_rejects_not_ready(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    store.create(volume)
    monkeypatch.setattr(storage_service, "default_store", lambda: store)
    with pytest.raises(ValueError, match="not ready"):
        await get_ready_volume(volume.id, cluster_id="cluster-1")


@pytest.mark.asyncio
async def test_get_ready_volume_rejects_wrong_cluster(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)
    monkeypatch.setattr(storage_service, "default_store", lambda: store)
    with pytest.raises(ValueError, match="different cluster"):
        await get_ready_volume(volume.id, cluster_id="cluster-2")


@pytest.mark.asyncio
async def test_get_ready_volume_returns_ready_volume(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)
    monkeypatch.setattr(storage_service, "default_store", lambda: store)
    resolved = await get_ready_volume(volume.id, cluster_id="cluster-1")
    assert resolved.pvc_name == "prism-storage-abc"


@pytest.mark.asyncio
async def test_service_delete_rejects_when_in_use(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)
    monkeypatch.setattr(storage_service, "list_execution_refs", lambda volume_id: ["exec-1"])

    service = StorageVolumeService(store)
    with pytest.raises(StorageVolumeInUseError):
        await service.delete(volume.id)
    assert store.get(volume.id) is not None
    assert store.get(volume.id).status == StorageVolumeStatus.READY


@pytest.mark.asyncio
async def test_service_delete_marks_deleting_even_when_model_cache_entries_reference_it(monkeypatch, tmp_path):
    """Model Cache entries no longer block a delete -- they get cascade-deleted by ``finish_delete``."""
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)
    monkeypatch.setattr(storage_service, "list_execution_refs", lambda volume_id: [])

    service = StorageVolumeService(store)
    updated = await service.delete(volume.id)
    assert updated.status == StorageVolumeStatus.DELETING
    assert store.get(volume.id).status == StorageVolumeStatus.DELETING


@pytest.mark.asyncio
async def test_service_delete_succeeds_when_unused(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.READY
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)
    monkeypatch.setattr(storage_service, "list_execution_refs", lambda volume_id: [])

    service = StorageVolumeService(store)
    await service.delete(volume.id)
    assert store.get(volume.id).status == StorageVolumeStatus.DELETING


@pytest.mark.asyncio
async def test_service_finish_delete_removes_volume_and_cascades_model_cache(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.DELETING
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)

    cascade_calls = []

    async def fake_delete_entries_for_volume(volume_id, *, keep_model_files):
        cascade_calls.append((volume_id, keep_model_files))

    async def _no_op_delete(volume, *, cluster_id, keep_kubernetes_objects=False):
        return None

    monkeypatch.setattr(storage_service, "delete_model_cache_entries_for_volume", fake_delete_entries_for_volume)
    monkeypatch.setattr(storage_service, "delete_volume_objects", _no_op_delete)

    service = StorageVolumeService(store)
    await service.finish_delete(volume.id, keep_model_files=True)
    assert cascade_calls == [(volume.id, True)]
    assert store.get(volume.id) is None


@pytest.mark.asyncio
async def test_service_finish_delete_marks_failed_on_cascade_error(monkeypatch, tmp_path):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume()
    volume.status = StorageVolumeStatus.DELETING
    volume.pvc_name = "prism-storage-abc"
    store.create(volume)

    async def _boom(volume_id, *, keep_model_files):
        raise RuntimeError("delete job failed")

    monkeypatch.setattr(storage_service, "delete_model_cache_entries_for_volume", _boom)

    service = StorageVolumeService(store)
    with pytest.raises(RuntimeError):
        await service.finish_delete(volume.id, keep_model_files=False)
    updated = store.get(volume.id)
    assert updated is not None
    assert updated.status == StorageVolumeStatus.FAILED


@pytest.mark.asyncio
async def test_build_storage_volume_from_plan_and_disambiguation():
    from llm_d_lens.cluster.plan import ProvisioningPlan

    assert storage_service.build_storage_volume_from_plan(ProvisioningPlan(), cluster_id="c1") is None

    plan = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "local-disk",
                "volumeId": "storage-c1abcd12",
                "capacity": "100Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": "/mnt/models",
            },
            "modelCache": {
                "enabled": True,
                "repoId": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "main",
                "storageVolumeRef": "Shared Cache",
            },
        }
    )
    vol = storage_service.build_storage_volume_from_plan(
        plan,
        cluster_id="c1",
        existing_names={"shared cache"},
        known_nodes=["node-a", "node-b"],
    )
    assert vol is not None
    assert vol.id == "storage-c1abcd12"
    assert vol.name == "Shared Cache-c1abcd12"
    assert vol.pvc_name == "prism-storage-storage-c1abcd12"
    assert vol.pv_name == "prism-storage-storage-c1abcd12"
    assert vol.known_nodes == ["node-a", "node-b"]

    dyn_plan = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "dynamic-pvc",
                "volumeId": "storage-dyn1",
                "namespace": "team-ns",
                "storageClass": "fast-ssd",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
            }
        }
    )
    dyn_vol = storage_service.build_storage_volume_from_plan(dyn_plan, cluster_id="c1", known_nodes=["node-a"])
    assert dyn_vol is not None
    assert dyn_vol.pv_name is None
    assert dyn_vol.known_nodes == []


def test_build_storage_volume_prefers_the_previous_name_for_an_adopted_pair(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster.plan import ProvisioningPlan

    previous = _nfs_volume(id="storage-old", name="team-models", pvcName="retained-pvc", pvName="retained-pv")
    monkeypatch.setattr(storage_service, "default_store", lambda: SimpleNamespace(list=lambda: [previous]))
    plan = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "nfs",
                "volumeId": "storage-new",
                "capacity": "10Gi",
                "purposes": ["model-cache"],
                "nfsServer": "nfs.example.com",
                "nfsPath": "/export/models",
                "adoptExisting": {"pvcName": "retained-pvc", "pvName": "retained-pv"},
            },
            "modelCache": {"enabled": True, "storageVolumeRef": "storage-nfs"},
        }
    )

    volume = storage_service.build_storage_volume_from_plan(plan, cluster_id="cluster-1")

    assert volume is not None
    assert volume.name == "team-models"
    assert volume.pvc_name == "retained-pvc"


@pytest.mark.asyncio
async def test_reconcile_planned_volumes_backfills_finalized_and_tombstones_on_delete(monkeypatch, tmp_path):
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.cluster import registry
    from llm_d_lens.cluster.plan import normalize_plan
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.user import UserDao
    from llm_d_lens.model_cache.contracts import TokenSourceMode
    from llm_d_lens.model_cache.store import default_store as default_mc_store

    owner = UserDao().create(UserRecord(username="backfill-owner"))
    finalized = registry.create_cluster("live-283db094", "", "kubeconfig: {}", draft=False, owner_user_id=owner.id)
    draft_cluster = registry.create_cluster("draft-cluster", "", "kubeconfig: {}", draft=True)

    plan = normalize_plan(
        {
            "gateway": {"provider": "gke", "namespace": "lens-gateway", "name": "lens-gateway"},
            "accelerators": [],
            "storage": {
                "kind": "local-disk",
                "volumeId": f"storage-{finalized.id}",
                "capacity": "500Gi",
                "readOnly": False,
                "purposes": ["model-cache"],
                "hostPath": "/mnt/models",
            },
            "hfTokenSecret": {"tokenSource": "create-secret", "secretNamespace": "lens-gateway"},
            "modelCache": {
                "enabled": True,
                "entryId": f"model-cache-{finalized.id}",
                "repoId": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "main",
                "storageVolumeRef": "Local NVMe",
            },
            "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
            "runtime": {"inotifyEnabled": False},
            "spec": {"replicas": 1},
        },
        cluster_id=finalized.id,
    )
    ClusterDao().set_provisioning_plan(finalized.id, plan.model_dump(mode="json", by_alias=True))
    draft_plan = normalize_plan(
        {
            "gateway": {"provider": "gke", "namespace": "lens-gateway", "name": "lens-gateway"},
            "accelerators": [],
            "storage": {
                "kind": "nfs",
                "volumeId": f"storage-{draft_cluster.id}",
                "capacity": "100Gi",
                "nfsServer": "10.0.0.10",
                "nfsPath": "/export",
            },
            "hfTokenSecret": {"tokenSource": "create-secret", "secretNamespace": "lens-gateway"},
            "modelCache": {"enabled": False},
            "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
            "runtime": {"inotifyEnabled": False},
            "spec": {"replicas": 1},
        },
        cluster_id=draft_cluster.id,
    )
    ClusterDao().set_provisioning_plan(draft_cluster.id, draft_plan.model_dump(mode="json", by_alias=True))

    async def fake_list_resources(resource, **_kwargs):
        if resource == "nodes":
            return [{"metadata": {"name": "worker-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}]
        return []

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    store = StorageVolumeStore(tmp_path)
    monkeypatch.setattr(storage_service, "default_store", lambda: store)
    service = StorageVolumeService(store)

    reconciled = await service.reconcile_planned_volumes()
    assert [vol.id for vol in reconciled] == [f"storage-{finalized.id}"]
    vol = store.get(f"storage-{finalized.id}")
    assert vol is not None
    assert vol.known_nodes == ["worker-1"]
    assert store.get_owner(vol.id) == owner.id

    mc_entry = default_mc_store().get(f"model-cache-{finalized.id}")
    assert mc_entry is not None
    assert mc_entry.token_source.mode == TokenSourceMode.EXISTING_SECRET

    # Second reconcile hits O(1) skip and creates nothing.
    assert await service.reconcile_planned_volumes() == []

    # get_ready_volume lazily backfills when volume wasn't in store yet.
    store.delete(vol.id)
    ready = await get_ready_volume(vol.id, cluster_id=finalized.id)
    assert ready.id == vol.id

    # Deleting via finish_delete tombstones the plan so it is never resurrected.
    async def _noop_del(*_args, **_kwargs):
        return None

    monkeypatch.setattr(storage_service, "delete_model_cache_entries_for_volume", _noop_del)
    monkeypatch.setattr(storage_service, "delete_volume_objects", _noop_del)
    await service.finish_delete(vol.id, keep_model_files=True)
    assert store.get(vol.id) is None
    assert await service.reconcile_planned_volumes() == []
    updated_raw = ClusterDao().get_provisioning_plan(finalized.id)
    assert updated_raw["storage"]["kind"] == "none"
    assert updated_raw["modelCache"]["enabled"] is False
    normalize_plan(updated_raw, cluster_id=finalized.id)


@pytest.mark.asyncio
async def test_can_run_storage_scan_jobs_and_403_guard(monkeypatch):
    from llm_d_lens.cluster.evaluator import CapabilityCheckUnavailable

    async def _all_allowed(keys, **_kwargs):
        return dict.fromkeys(keys, True)

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._run_checks", _all_allowed)
    monkeypatch.setattr("llm_d_lens.cluster.evaluator._default_runner", lambda _cid: object())
    assert await storage_service.can_run_storage_scan_jobs("c1", "llm-d-bench-storage") is True

    async def _one_denied(keys, **_kwargs):
        answers = dict.fromkeys(keys, True)
        answers[keys[0]] = False
        return answers

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._run_checks", _one_denied)
    assert await storage_service.can_run_storage_scan_jobs("c1", "llm-d-bench-storage") is False

    async def _unavailable(_keys, **_kwargs):
        raise CapabilityCheckUnavailable("unreachable")

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._run_checks", _unavailable)
    assert await storage_service.can_run_storage_scan_jobs("c1", "llm-d-bench-storage") is False

    # 401 unauthorized must propagate from can_run_storage_scan_jobs, while best-effort callers skip cleanly.
    async def _unauthorized(_keys, **_kwargs):
        raise CapabilityCheckUnavailable("Unauthorized: token expired")

    monkeypatch.setattr("llm_d_lens.cluster.evaluator._run_checks", _unauthorized)
    with pytest.raises(storage_service.StorageUnauthorizedError):
        await storage_service.can_run_storage_scan_jobs("c1", "llm-d-bench-storage")

    await storage_service.import_existing_models_for_volume(_local_disk_volume(pvcName="pvc-1"))

    # import_existing_models_for_volume must not call model_cache scan when SSAR denies.
    called = False

    async def _fake_can_run(_cid, _ns):
        return False

    monkeypatch.setattr(storage_service, "can_run_storage_scan_jobs", _fake_can_run)
    import llm_d_lens.model_cache.jobs as mc_jobs

    async def _fail_scan(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(mc_jobs, "scan_existing_models", _fail_scan)
    await storage_service.import_existing_models_for_volume(_local_disk_volume(pvcName="pvc-1"))
    assert called is False


@pytest.mark.asyncio
async def test_non_admin_401_vs_403_across_discovery_and_status(monkeypatch, tmp_path):
    from llm_d_lens.cluster.service import PrometheusNodeInventory
    from llm_d_lens.monitoring import prometheus as prom_mod

    # 1. 401 propagates from discover_nodes & discover_storage_classes
    async def _raise_401(*_args, **_kwargs):
        raise storage_service.StorageUnauthorizedError("401 unauthorized")

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", _raise_401)
    with pytest.raises(storage_service.StorageUnauthorizedError):
        await discover_nodes("cluster-1")
    with pytest.raises(storage_service.StorageUnauthorizedError):
        await discover_storage_classes("cluster-1")

    # 2. 403 triggers Prometheus fallback for nodes and [] for storage classes
    async def _raise_403(*_args, **_kwargs):
        raise storage_service.StoragePermissionError("403 forbidden")

    async def _fake_prom_inventory(_cluster_id):
        return PrometheusNodeInventory(
            reachable=True,
            all_nodes=[
                {"name": "worker-prom-1", "ready": True, "role": "worker", "schedulingDisabled": False},
                {"name": "cp-prom", "ready": True, "role": "control-plane", "schedulingDisabled": True},
            ],
        )

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", _raise_403)
    monkeypatch.setattr("llm_d_lens.cluster.service.fetch_prometheus_node_inventory", _fake_prom_inventory)

    nodes = await discover_nodes("cluster-1")
    assert [(n.name, n.ready, n.schedulable) for n in nodes] == [
        ("worker-prom-1", True, True),
        ("cp-prom", True, False),
    ]
    assert await discover_storage_classes("cluster-1") == []

    # compute_node_drift handles 403/401 cleanly
    vol_local = _local_disk_volume(id="vol-local", knownNodes=["worker-prom-1"])
    assert await compute_node_drift([vol_local]) == {}

    # acknowledge_nodes preserves baseline when 403+unreachable returns []
    async def _unreachable_prom(_cluster_id):
        return PrometheusNodeInventory(reachable=False)

    monkeypatch.setattr("llm_d_lens.cluster.service.fetch_prometheus_node_inventory", _unreachable_prom)
    store = StorageVolumeStore(tmp_path)
    store.create(vol_local)
    service = StorageVolumeService(store)
    acked = await service.acknowledge_nodes(vol_local.id)
    assert acked.known_nodes == ["worker-prom-1"]

    # 3. storage_resource_statuses K8s 403 -> two-stage PromQL fallback (static + dynamic-pvc CSI)
    dyn_vol = _dynamic_pvc_volume(id="vol-dyn", pvcName="prism-storage-vol-dyn")
    static_vol = _local_disk_volume(
        id="vol-static",
        pvcName="prism-storage-vol-static",
        pvName="prism-storage-vol-static",
    )

    class _DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def _fake_query_vector(_client, expr):
        if "kube_persistentvolumeclaim_status_phase" in expr:
            return [
                {
                    "metric": {
                        "namespace": "llm-d-bench-storage",
                        "persistentvolumeclaim": "prism-storage-vol-dyn",
                        "phase": "Bound",
                    },
                    "value": [0, "1"],
                },
                {
                    "metric": {
                        "namespace": "llm-d-bench-storage",
                        "persistentvolumeclaim": "prism-storage-vol-static",
                        "phase": "Bound",
                    },
                    "value": [0, "1"],
                },
            ]
        if "kube_persistentvolumeclaim_info" in expr:
            return [
                {
                    "metric": {
                        "namespace": "llm-d-bench-storage",
                        "persistentvolumeclaim": "prism-storage-vol-dyn",
                        "storageclass": "standard",
                        "volumename": "pvc-csi-1234",
                    },
                    "value": [0, "1"],
                },
                {
                    "metric": {
                        "namespace": "llm-d-bench-storage",
                        "persistentvolumeclaim": "prism-storage-vol-static",
                        "storageclass": "",
                        "volumename": "prism-storage-vol-static",
                    },
                    "value": [0, "1"],
                },
            ]
        if "kube_persistentvolumeclaim_resource_requests_storage_bytes" in expr:
            return [
                {
                    "metric": {
                        "namespace": "llm-d-bench-storage",
                        "persistentvolumeclaim": "prism-storage-vol-static",
                    },
                    "value": [0, str(500000 * 1024**3)],
                }
            ]
        if "kube_persistentvolume_status_phase" in expr:
            assert "pvc-csi-1234" in expr
            return [
                {"metric": {"persistentvolume": "pvc-csi-1234", "phase": "Bound"}, "value": [0, "1"]},
                {"metric": {"persistentvolume": "prism-storage-vol-static", "phase": "Bound"}, "value": [0, "1"]},
            ]
        if "kube_persistentvolume_capacity_bytes" in expr:
            return [
                {"metric": {"persistentvolume": "pvc-csi-1234"}, "value": [0, str(50 * 1024**3)]},
                {"metric": {"persistentvolume": "prism-storage-vol-static"}, "value": [0, str(500000 * 1024**3)]},
            ]
        return []

    monkeypatch.setattr(
        prom_mod,
        "resolve_prometheus_endpoint",
        lambda *_a, **_kw: _async_val(prom_mod.PrometheusEndpoint(base_url="http://127.0.0.1:9090", source="explicit")),
    )
    monkeypatch.setattr(prom_mod, "create_prometheus_client", lambda *_a, **_kw: _DummyClient())
    monkeypatch.setattr(prom_mod, "check_prometheus_health", lambda *_a, **_kw: _async_val(True))
    monkeypatch.setattr(prom_mod, "query_vector", _fake_query_vector)

    statuses = await storage_service.storage_resource_statuses([static_vol, dyn_vol])
    assert statuses[static_vol.id]["statusSource"] == "prometheus"
    assert statuses[static_vol.id]["persistentVolumeClaims"][0]["capacity"] == "500000Gi"
    assert (
        statuses[static_vol.id]["persistentVolumeClaims"][0]["persistentVolume"]["name"] == "prism-storage-vol-static"
    )
    assert statuses[dyn_vol.id]["statusSource"] == "prometheus"
    assert statuses[dyn_vol.id]["persistentVolumeClaims"][0]["persistentVolume"]["name"] == "pvc-csi-1234"

    # K8s 403 + Prometheus unavailable -> statusSource == "unverified"
    monkeypatch.setattr(prom_mod, "resolve_prometheus_endpoint", lambda *_a, **_kw: _async_val(None))
    unverified = await storage_service.storage_resource_statuses([static_vol])
    assert unverified[static_vol.id] == {"persistentVolumeClaims": [], "statusSource": "unverified"}


@pytest.mark.asyncio
async def test_delete_volume_objects_retries_namespace_pvc_and_raises_on_403():
    class _ForbiddenRunner:
        def __init__(self):
            self.calls = []

        async def run(self, argv, **_kwargs):
            self.calls.append(list(argv))
            return FakeResult(1, stderr="Error from server (Forbidden): persistentvolumeclaims is forbidden")

    runner = _ForbiddenRunner()
    vol = _local_disk_volume(pvcName="prism-storage-v1", pvName="prism-storage-v1")
    import llm_d_lens.model_cache.jobs as mc_jobs

    old_delete_jobs = mc_jobs.delete_jobs_for_volume

    async def _noop_jobs(*_a, **_kw):
        return None

    mc_jobs.delete_jobs_for_volume = _noop_jobs
    try:
        with pytest.raises(storage_service.StoragePermissionError):
            await delete_volume_objects(vol, cluster_id="cluster-1", runner=runner)
    finally:
        mc_jobs.delete_jobs_for_volume = old_delete_jobs
    assert any("--all-namespaces" in call for call in runner.calls)
    assert any("--namespace" in call and "llm-d-bench-storage" in call for call in runner.calls)


@pytest.mark.asyncio
async def test_handoff_preflight_scripts_and_verify_create_delete(monkeypatch, tmp_path):
    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelCacheOrigin,
        ModelSource,
        ModelSourceKind,
        NodeDownloadStatus,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.monitoring import prometheus as prom_mod
    from llm_d_lens.storage.contracts import (
        StorageVolumeCreateVerifyRequest,
        StorageVolumeDeleteVerifyRequest,
    )

    vol = _local_disk_volume(
        id="storage-handoff1", pvcName="prism-storage-storage-handoff1", pvName="prism-storage-storage-handoff1"
    )

    # 1. Script terminology (#546) + cleanup job when keep_model_files=False
    create_script = storage_service.render_storage_create_script(vol)
    assert "Orchestration administrator setup script" in create_script
    assert "Administrator setup script" not in create_script

    mc_entry = default_mc_store().create(
        ModelCacheEntry(
            clusterId="cluster-1",
            storageVolumeId=vol.id,
            source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/model")),
            cachePath="hub/models--org--model",
            status=ModelCacheEntryStatus.READY,
            origin=ModelCacheOrigin.DOWNLOADED,
            nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
        )
    )
    bad_entry = default_mc_store().create(
        ModelCacheEntry(
            clusterId="cluster-1",
            storageVolumeId=vol.id,
            source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/bad")),
            cachePath="../escape",
            status=ModelCacheEntryStatus.READY,
        )
    )
    cleanup_script = storage_service.render_storage_cleanup_script(vol, keep_model_files=False)
    assert "Orchestration administrator cleanup script" in cleanup_script
    assert "Administrator cleanup script" not in cleanup_script
    assert "/mnt/models/hub/models--org--model" in cleanup_script
    assert '"kubernetes.io/hostname": "node-1"' in cleanup_script
    assert "../escape" not in cleanup_script
    assert cleanup_script.index("lens-storage-cleanup-") < cleanup_script.index("kubectl delete pvc")
    default_mc_store().delete(bad_entry.id)

    # 2. Create & Delete preflight
    monkeypatch.setattr(storage_service, "namespace_exists", lambda *_a, **_kw: _async_val(False))
    monkeypatch.setattr(storage_service, "_submit_storage_ssar", lambda _cid, rules: _async_val({}))
    allowed, missing, _ = await storage_service.check_create_volume_permissions("cluster-1", vol)
    assert allowed is False
    assert any(rule.resource == "persistentvolumeclaims" for rule in missing)
    assert any(rule.resource == "persistentvolumes" for rule in missing)
    assert any(rule.resource == "namespaces" for rule in missing)

    # Dead record fast-path delete preflight
    dead_vol = _local_disk_volume(id="storage-dead", pvcName=None, pvName=None)
    del_allowed, del_missing, _ = await storage_service.check_delete_volume_permissions(
        "cluster-1", dead_vol, keep_model_files=False
    )
    assert del_allowed is True and del_missing == []

    # 3. verify_create_volume: K8s 403 -> Prom unavailable -> forceRegister=True -> idempotent re-check
    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    req = StorageVolumeCreateVerifyRequest(
        clusterId="cluster-1",
        volumeId="storage-handoff1",
        name="handoff-cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
    )

    async def _raise_403(*_a, **_kw):
        raise storage_service.StoragePermissionError("403")

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", _raise_403)
    monkeypatch.setattr(prom_mod, "resolve_prometheus_endpoint", lambda *_a, **_kw: _async_val(None))

    res_unverifiable = await storage_service.verify_create_volume(req, service=service)
    assert res_unverifiable.verified is False
    assert res_unverifiable.status == "unverifiable"
    assert res_unverifiable.can_confirm_manually is True

    req_manual = req.model_copy(update={"force_register": True})
    res_manual = await storage_service.verify_create_volume(req_manual, service=service)
    assert res_manual.verified is True
    assert res_manual.verification_source == "manual"
    assert store.get("storage-handoff1") is not None

    # Re-check on already-registered matching volume is idempotent (no 409)
    res_idempotent = await storage_service.verify_create_volume(req, service=service)
    assert res_idempotent.verified is True

    # Mismatched spec raises StorageVolumeConflictError
    bad_req = req.model_copy(update={"capacity": "200Gi"})
    with pytest.raises(storage_service.StorageVolumeConflictError):
        await storage_service.verify_create_volume(bad_req, service=service)

    # 4. verify_delete_volume: K8s 403 -> Prom unavailable -> confirmCleanup=True removes record + MC entry
    monkeypatch.setattr(storage_service, "list_execution_refs", lambda _vid: [])
    del_unverifiable = await storage_service.verify_delete_volume(
        "storage-handoff1",
        StorageVolumeDeleteVerifyRequest(keepModelFiles=False, confirmCleanup=False),
        service=service,
    )
    assert del_unverifiable.verified is False
    assert del_unverifiable.can_confirm_manually is True
    assert store.get("storage-handoff1") is not None

    del_confirmed = await storage_service.verify_delete_volume(
        "storage-handoff1",
        StorageVolumeDeleteVerifyRequest(keepModelFiles=False, confirmCleanup=True),
        service=service,
    )
    assert del_confirmed.verified is True
    assert del_confirmed.deleted is True
    assert del_confirmed.verification_source == "manual"
    assert store.get("storage-handoff1") is None
    assert default_mc_store().get(mc_entry.id) is None

    # 5. Unknown cluster_id must propagate FileNotFoundError (404) in preflight & verify_create_volume.
    async def _raise_not_found(*_a, **_kw):
        raise FileNotFoundError("cluster 'missing-cluster' not found")

    monkeypatch.setattr(storage_service, "namespace_exists", _raise_not_found)
    with pytest.raises(FileNotFoundError):
        await storage_service.check_create_volume_permissions("missing-cluster", vol)

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", _raise_not_found)
    missing_req = req.model_copy(update={"cluster_id": "missing-cluster", "force_register": True})
    with pytest.raises(FileNotFoundError):
        await storage_service.verify_create_volume(missing_req, service=service)
    assert store.get("storage-handoff1") is None


@pytest.mark.asyncio
async def test_security_injection_promql_and_redaction_guards(monkeypatch):
    from pydantic import ValidationError

    from llm_d_lens.storage.contracts import StorageVolumeCreateRequest

    # 1. Contract validation rejects newlines/control chars/whitespace/leading '-'
    with pytest.raises(ValidationError):
        StorageVolumeCreateRequest(
            clusterId="cluster-1",
            name="bad\nrm -rf /",
            kind=StorageVolumeKind.LOCAL_DISK,
            capacity="10Gi",
            localDisk=LocalDiskSpec(hostPath="/mnt/data"),
        )
    with pytest.raises(ValidationError):
        NfsSpec(server="-bad.example.com", path="/export")
    with pytest.raises(ValidationError):
        NfsSpec(server="nfs.example.com\nrm", path="/export")
    with pytest.raises(ValidationError):
        DynamicPvcSpec(storageClass="fast ssd", namespace="ns")
    with pytest.raises(ValidationError):
        DynamicPvcSpec(storageClass="fast", namespace="-bad-ns")

    # 2. Script comment sanitization & direct-argv cleanup Job (no sh -c)
    crafted_vol = StorageVolume.model_construct(
        id="storage-sec1",
        cluster_id="cluster-1",
        name="vol\nid",
        kind=StorageVolumeKind.NFS,
        status=StorageVolumeStatus.READY,
        capacity="10Gi",
        read_only=False,
        purposes=[],
        local_disk=None,
        nfs=NfsSpec.model_construct(server="nfs.example.com\necho pwned", path="/export\nline"),
        dynamic_pvc=None,
        pvc_name="prism-storage-storage-sec1",
        pv_name="prism-storage-storage-sec1",
        known_nodes=[],
    )
    create_script = storage_service.render_storage_create_script(crafted_vol)
    for line in create_script.splitlines():
        if line.startswith("# Volume name:"):
            assert "vol id" in line
    assert "\necho pwned" not in create_script
    assert 'kubectl create namespace "$NAMESPACE"' in create_script

    # _safe_relative_cache_path rejects backslash, shell metacharacters, leading '-'
    for bad_path in (
        "hub\\models--org--name",
        "hub/models;rm -rf /",
        "hub/$(id)",
        "hub/a b",
        "-rf/models",
        "hub/../secret",
    ):
        assert storage_service._safe_relative_cache_path(bad_path) is None
    assert storage_service._safe_relative_cache_path("hub/models--org--name") == "hub/models--org--name"

    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelCacheOrigin,
        ModelSource,
        ModelSourceKind,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store

    good_entry = default_mc_store().create(
        ModelCacheEntry(
            clusterId="cluster-1",
            storageVolumeId=crafted_vol.id,
            source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/safe")),
            cachePath="hub/models--org--safe",
            status=ModelCacheEntryStatus.READY,
            origin=ModelCacheOrigin.DOWNLOADED,
        )
    )
    bad_entry = default_mc_store().create(
        ModelCacheEntry(
            clusterId="cluster-1",
            storageVolumeId=crafted_vol.id,
            source=ModelSource(kind=ModelSourceKind.HUGGINGFACE, huggingface=HuggingFaceSource(repoId="org/bad2")),
            cachePath="hub\\bad;echo",
            status=ModelCacheEntryStatus.READY,
        )
    )
    cleanup_script = storage_service.render_storage_cleanup_script(crafted_vol, keep_model_files=False)
    default_mc_store().delete(good_entry.id)
    default_mc_store().delete(bad_entry.id)
    assert "\necho pwned" not in cleanup_script
    assert '"sh"' not in cleanup_script
    assert '"/mnt/models/hub/models--org--safe"' in cleanup_script
    assert "bad;echo" not in cleanup_script
    assert 'kubectl -n "$NAMESPACE" delete "pvc/$PVC_NAME" --ignore-not-found=true' in cleanup_script
    assert 'kubectl delete "pv/$PV_NAME" --ignore-not-found=true' in cleanup_script

    # 3. PromQL string escaping & empty pvc_re guard
    escaped = storage_service._prom_regex_for_names(['foo"bar\nbaz\t1'])
    assert '\\"' in escaped
    assert "\\n" in escaped
    assert "\\t" in escaped
    assert "\n" not in escaped
    assert storage_service._prom_regex_for_names([]) == ""

    # 4. Credential and kubeconfig path redaction on errors and failure_detail
    raw_err = (
        "Unauthorized: Bearer secret-tok-123 at https://user:pass@10.0.0.1:6443 "
        'using config file "/tmp/kubeconfig-abc" token=rawtok password=rawpw'
    )
    redacted = storage_service._redact_storage_error(raw_err)
    assert "secret-tok-123" not in redacted
    assert "user:pass" not in redacted
    assert "/tmp/kubeconfig-abc" not in redacted
    assert "rawtok" not in redacted
    assert "rawpw" not in redacted
    assert "Bearer [REDACTED]" in redacted
    assert "[REDACTED_KUBECONFIG_PATH]" in redacted

    class _SecretFailRunner:
        async def run(self, *_a, **_kw):
            return FakeResult(1, stderr=raw_err)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _SecretFailRunner())
    monkeypatch.setattr(storage_service, "_ensure_namespace", lambda *_a, **_kw: _async_val(None))
    failed_vol = await create_volume_objects(_local_disk_volume(), cluster_id="cluster-1")
    assert failed_vol.status == StorageVolumeStatus.FAILED
    assert "secret-tok-123" not in (failed_vol.failure_detail or "")
    assert "rawtok" not in (failed_vol.failure_detail or "")
    assert "Bearer [REDACTED]" in (failed_vol.failure_detail or "")

    # _list_cluster_resources_strict classifies 401 before redacting Bearer/paths
    monkeypatch.setattr("llm_d_lens.storage.service.sdk_enabled", lambda: False)
    with pytest.raises(storage_service.StorageUnauthorizedError) as exc_info:
        await storage_service._list_cluster_resources_strict("nodes", cluster_id="cluster-1")
    assert "secret-tok-123" not in str(exc_info.value)
    assert "Bearer [REDACTED]" in str(exc_info.value)


async def _async_val(value):
    return value


@pytest.mark.asyncio
async def test_pvc_namespace_manifests_reusable_and_build_from_plan_honor_namespace():
    from llm_d_lens.cluster.plan import ProvisioningPlan
    from llm_d_lens.storage.contracts import StorageVolumeCreateRequest

    local_default = _local_disk_volume(
        id="vol-def",
        localDisk=LocalDiskSpec(hostPath="/data/models"),
    )
    local_custom = _local_disk_volume(
        id="vol-custom",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"),
    )
    nfs_custom = _nfs_volume(
        id="vol-nfs",
        nfs=NfsSpec(server="nfs.example.com", path="/exports", namespace="team-inference"),
    )

    assert storage_service.pvc_namespace(local_default) == "lens-system-cluster-1"
    assert storage_service.pvc_namespace(local_custom) == "lens-storage-283db094"
    assert storage_service.pvc_namespace(nfs_custom) == "team-inference"

    assert _pv_manifest(local_custom)["spec"]["claimRef"]["namespace"] == "lens-storage-283db094"
    assert _pvc_manifest(local_custom)["metadata"]["namespace"] == "lens-storage-283db094"
    assert _pv_manifest(nfs_custom)["spec"]["claimRef"]["namespace"] == "team-inference"
    assert _pvc_manifest(nfs_custom)["metadata"]["namespace"] == "team-inference"

    # reusable_volume matches an omitted namespace to the cluster lens namespace,
    # and distinguishes an explicit lens-storage-283db094 request.
    req_default = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="qwen-cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
    )
    req_custom = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="qwen-cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"),
    )
    assert storage_service.reusable_volume(local_default, req_default) is True
    assert storage_service.reusable_volume(local_default, req_custom) is False
    assert storage_service.reusable_volume(local_custom, req_custom) is True
    assert storage_service.reusable_volume(local_custom, req_default) is False

    nfs_req_default = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="shared-cache",
        kind=StorageVolumeKind.NFS,
        capacity="10Gi",
        readOnly=False,
        nfs=NfsSpec(server="nfs.example.com", path="/exports"),
    )
    nfs_req_custom = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="shared-cache",
        kind=StorageVolumeKind.NFS,
        capacity="10Gi",
        readOnly=False,
        nfs=NfsSpec(server="nfs.example.com", path="/exports", namespace="team-inference"),
    )
    assert storage_service.reusable_volume(nfs_custom, nfs_req_custom) is True
    assert storage_service.reusable_volume(nfs_custom, nfs_req_default) is False

    plan_local = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "local-disk",
                "volumeId": "storage-c1cust",
                "namespace": "lens-storage-283db094",
                "namespaceMode": "create",
                "capacity": "100Gi",
                "hostPath": "/mnt/models",
            }
        }
    )
    built_local = storage_service.build_storage_volume_from_plan(plan_local, cluster_id="c1")
    assert built_local is not None and built_local.local_disk.namespace == "lens-storage-283db094"

    plan_nfs = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "nfs",
                "volumeId": "storage-c1nfs",
                "capacity": "50Gi",
                "nfsServer": "10.0.0.5",
                "nfsPath": "/exports",
            }
        }
    )
    built_nfs = storage_service.build_storage_volume_from_plan(plan_nfs, cluster_id="c1")
    assert built_nfs is not None and built_nfs.nfs.namespace == "lens-system-c1"


def test_pvc_namespace_resolves_registered_cluster_lens_namespace(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster import registry

    monkeypatch.setattr(registry, "get_cluster", lambda _cid: SimpleNamespace(lens_namespace="team-lens"))

    volume = _local_disk_volume(localDisk=LocalDiskSpec(hostPath="/data/models"))

    assert storage_service.pvc_namespace(volume) == "team-lens"
    assert _pvc_manifest(volume)["metadata"]["namespace"] == "team-lens"
    assert _pv_manifest(volume)["spec"]["claimRef"]["namespace"] == "team-lens"


def test_resolve_create_request_namespace_fills_the_cluster_lens_namespace(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster import registry
    from llm_d_lens.storage.contracts import StorageVolumeCreateRequest

    monkeypatch.setattr(registry, "get_cluster", lambda _cid: SimpleNamespace(lens_namespace="team-lens"))

    local = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="local",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="10Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models"),
    )
    nfs = StorageVolumeCreateRequest(
        clusterId="cluster-1",
        name="nfs",
        kind=StorageVolumeKind.NFS,
        capacity="10Gi",
        readOnly=False,
        nfs=NfsSpec(server="nfs.example.com", path="/exports"),
    )

    resolved_local = storage_service.resolve_create_request_namespace(local)
    resolved_nfs = storage_service.resolve_create_request_namespace(nfs)

    assert resolved_local.local_disk is not None and resolved_local.local_disk.namespace == "team-lens"
    assert resolved_nfs.nfs is not None and resolved_nfs.nfs.namespace == "team-lens"
    # The original request is left untouched.
    assert local.local_disk is not None and local.local_disk.namespace is None
    assert nfs.nfs is not None and nfs.nfs.namespace is None


@pytest.mark.asyncio
async def test_check_create_volume_permissions_targets_the_cluster_lens_namespace(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.cluster import evaluator, registry

    monkeypatch.setattr(registry, "get_cluster", lambda _cid: SimpleNamespace(lens_namespace="team-lens"))
    monkeypatch.setattr(storage_service, "namespace_exists", lambda *_a, **_kw: _async_val(False))
    captured: list[object] = []

    async def ssar(_cid, rules):
        captured.extend(rules)
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): True for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar)
    volume = _local_disk_volume(localDisk=LocalDiskSpec(hostPath="/data/models"))

    allowed, missing, warnings = await storage_service.check_create_volume_permissions("cluster-1", volume)

    assert allowed is True
    assert missing == []
    assert warnings == []
    namespaced_rules = [rule for rule in captured if rule.scope == "namespace"]
    assert namespaced_rules
    assert all(rule.namespace == "team-lens" for rule in namespaced_rules)


@pytest.mark.asyncio
async def test_check_create_volume_permissions_keeps_satellite_rules_separate_from_the_home_pvc_gate(monkeypatch):
    from llm_d_lens.cluster import evaluator
    from llm_d_lens.deploy import namespace_pool

    monkeypatch.setattr(namespace_pool, "standard_pool_namespaces", lambda _cid: ["lens-deploy-01"])
    monkeypatch.setattr(
        storage_service,
        "satellite_manifests_for_namespaces",
        lambda *_args, **_kwargs: [{"kind": "PersistentVolume"}],
    )
    monkeypatch.setattr(storage_service, "namespace_exists", lambda *_a, **_kw: _async_val(False))
    monkeypatch.setattr(storage_service, "_namespace_has_service_account", lambda *_a, **_kw: _async_val(True))
    captured: list[object] = []

    async def ssar(_cid, rules):
        captured.extend(rules)
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): not (
                rule.resource == "persistentvolumeclaims"
                and rule.scope == "namespace"
                and rule.namespace == "lens-deploy-01"
                and rule.verb == "delete"
            )
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar)
    volume = _local_disk_volume(
        localDisk=LocalDiskSpec(hostPath="/data/models"),
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )

    allowed, missing, _warnings = await storage_service.check_create_volume_permissions("cluster-1", volume)

    assert allowed is False
    assert any(
        rule.resource == "persistentvolumeclaims" and rule.scope == "namespace" and rule.namespace == "lens-deploy-01"
        for rule in captured
    )
    assert any(rule.resource == "persistentvolumeclaims" and rule.namespace == "lens-deploy-01" for rule in missing)
    # The denied satellite rule must not flip pvc_allowed and re-request
    # namespace-create permission for an existing kubeconfig namespace.
    assert not any(rule.resource == "namespaces" for rule in missing)


@pytest.mark.asyncio
async def test_model_cache_scan_ssar_succeeds_with_the_storage_operator_role(monkeypatch):
    from llm_d_lens.cluster import evaluator
    from llm_d_lens.cluster.evaluator import storage_operator_role_manifest

    role = storage_operator_role_manifest("team-lens")

    def allowed(rule) -> bool:
        target = f"{rule.resource}/{rule.subresource}" if rule.subresource else rule.resource
        for candidate in role["rules"]:
            if rule.api_group not in candidate["apiGroups"] or target not in candidate["resources"]:
                continue
            if rule.verb not in candidate["verbs"]:
                continue
            names = candidate.get("resourceNames")
            if names and rule.name not in names:
                continue
            return True
        return False

    async def ssar(_cid, rules):
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): allowed(rule)
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar)

    assert await storage_service.can_run_storage_scan_jobs("cluster-1", "team-lens") is True


@pytest.mark.asyncio
async def test_check_create_volume_permissions_handles_403_namespace_get_with_writable_namespace(monkeypatch):
    from llm_d_lens.cluster import evaluator

    monkeypatch.setattr(storage_service, "namespace_exists", lambda *_a, **_kw: _async_val(False))
    monkeypatch.setattr(storage_service, "cluster_kubeconfig_namespace", lambda _cid: "team-inference")

    async def ssar_edit_role(_cid, rules):
        answers = {}
        for rule in rules:
            key = evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None)
            answers[key] = rule.resource in ("persistentvolumeclaims", "jobs", "pods", "secrets")
        return answers

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_edit_role)

    local_team = _local_disk_volume(localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"))
    allowed, missing, _ = await storage_service.check_create_volume_permissions("cluster-1", local_team)
    assert allowed is False
    assert [r.resource for r in missing] == ["persistentvolumes", "persistentvolumes", "persistentvolumes"]

    # PVC-only namespace without batch/jobs + pods access reports RBAC gap for local-disk/nfs
    async def ssar_pvc_only(_cid, rules):
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): (
                rule.resource == "persistentvolumeclaims"
            )
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_pvc_only)
    gap_allowed, gap_missing, _ = await storage_service.check_create_volume_permissions("cluster-1", local_team)
    assert gap_allowed is False
    gap_resources = {r.resource for r in gap_missing}
    assert {"persistentvolumes", "jobs", "pods"} <= gap_resources
    assert any(r.resource == "pods" and r.subresource == "log" for r in gap_missing)

    # cluster-admin passes all rules -> allowed=True, missing=[]
    async def ssar_cluster_admin(_cid, rules):
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): True for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_cluster_admin)
    admin_vol = _local_disk_volume(localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"))
    admin_allowed, admin_missing, _ = await storage_service.check_create_volume_permissions("cluster-1", admin_vol)
    assert admin_allowed is True
    assert admin_missing == []

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_pvc_only)
    dyn_team = _dynamic_pvc_volume(dynamicPvc=DynamicPvcSpec(storageClass="standard", namespace="team-inference"))
    dyn_allowed, dyn_missing, _ = await storage_service.check_create_volume_permissions("cluster-1", dyn_team)
    assert dyn_allowed is True
    assert dyn_missing == []

    # Different namespace confirmed via ServiceAccounts list -> namespaces NOT missing.
    other_vol = _dynamic_pvc_volume(dynamicPvc=DynamicPvcSpec(storageClass="standard", namespace="team-ns"))
    monkeypatch.setattr(
        storage_service,
        "_list_cluster_resources_strict",
        lambda *_a, **_kw: _async_val([{"metadata": {"name": "default"}}]),
    )
    other_allowed, other_missing, _ = await storage_service.check_create_volume_permissions("cluster-1", other_vol)
    assert other_allowed is True and other_missing == []

    # Nonexistent namespace without ServiceAccounts -> create namespaces still missing.
    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", lambda *_a, **_kw: _async_val([]))
    no_sa_allowed, no_sa_missing, _ = await storage_service.check_create_volume_permissions("cluster-1", other_vol)
    assert no_sa_allowed is False
    assert [r.resource for r in no_sa_missing] == ["namespaces"]


def test_render_create_and_cleanup_scripts_pv_only_and_full_modes():
    import json

    vol = _local_disk_volume(
        id="storage-team1",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"),
        pvcName="prism-storage-storage-team1",
        pvName="prism-storage-storage-team1",
    )
    pv_only_create = storage_service.render_storage_create_script(vol, pv_only=True)
    assert "PV-only" in pv_only_create
    assert '"namespace": "team-inference"' in pv_only_create
    assert "kubectl create namespace" not in pv_only_create
    assert '"kind": "PersistentVolumeClaim"' not in pv_only_create
    assert "Waiting for PVC" not in pv_only_create

    full_create = storage_service.render_storage_create_script(vol, pv_only=False)
    assert "kubectl create namespace" in full_create
    assert "kubectl apply -f - <<'LENS_STORAGE_EOF'" in full_create
    assert '"kind": "PersistentVolumeClaim"' in full_create
    assert '"kind": "Role"' not in full_create

    # Managed namespace with ServiceAccount, User, and unknown subject
    managed_vol = _local_disk_volume(
        id="storage-283db094",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"),
        pvcName="prism-storage-storage-283db094",
        pvName="prism-storage-storage-283db094",
    )
    sa_script = storage_service.render_storage_create_script(
        managed_vol,
        pv_only=False,
        subject={"kind": "ServiceAccount", "name": "lens-sa", "namespace": "team-inference"},
    )
    assert "kubectl apply -f - <<'LENS_STORAGE_EOF'" in sa_script
    heredoc_body = sa_script.split("<<'LENS_STORAGE_EOF'\n", 1)[1].split("\nLENS_STORAGE_EOF", 1)[0]
    parsed_sa = json.loads(heredoc_body)
    assert [item["kind"] for item in parsed_sa["items"]] == [
        "Role",
        "PersistentVolume",
        "PersistentVolumeClaim",
    ]
    from llm_d_lens.cluster.evaluator import storage_operator_role_name

    managed_role = storage_operator_role_name(managed_vol.cluster_id)
    assert managed_role == "lens-storage-operator"
    assert parsed_sa["items"][0]["metadata"] == {
        "name": managed_role,
        "namespace": "lens-storage-283db094",
        "labels": {"app.kubernetes.io/managed-by": "lens"},
    }
    assert f'if kubectl get rolebinding {managed_role} --namespace "$NAMESPACE" >/dev/null 2>&1; then' in sa_script
    binding_body = sa_script.split("<<'LENS_STORAGE_RBAC_EOF'\n", 1)[1].split("\nLENS_STORAGE_RBAC_EOF", 1)[0]
    parsed_binding = json.loads(binding_body)
    assert [item["kind"] for item in parsed_binding["items"]] == ["RoleBinding"]
    assert parsed_binding["items"][0]["subjects"] == [
        {"kind": "ServiceAccount", "name": "lens-sa", "namespace": "team-inference"}
    ]
    assert "ClusterRole" not in sa_script

    user_script = storage_service.render_storage_create_script(
        managed_vol,
        pv_only=False,
        subject={"kind": "User", "name": "alice@example.com"},
    )
    parsed_user = json.loads(user_script.split("<<'LENS_STORAGE_EOF'\n", 1)[1].split("\nLENS_STORAGE_EOF", 1)[0])
    assert [item["kind"] for item in parsed_user["items"]] == [
        "Role",
        "PersistentVolume",
        "PersistentVolumeClaim",
    ]
    user_binding_body = user_script.split("<<'LENS_STORAGE_RBAC_EOF'\n", 1)[1].split("\nLENS_STORAGE_RBAC_EOF", 1)[0]
    parsed_user_binding = json.loads(user_binding_body)
    assert parsed_user_binding["items"][0]["subjects"] == [
        {"kind": "User", "name": "alice@example.com", "apiGroup": "rbac.authorization.k8s.io"}
    ]

    unknown_script = storage_service.render_storage_create_script(
        managed_vol,
        pv_only=False,
        subject={"kind": "unknown", "name": None, "namespace": None, "overrideRequired": True},
    )
    parsed_unknown = json.loads(unknown_script.split("<<'LENS_STORAGE_EOF'\n", 1)[1].split("\nLENS_STORAGE_EOF", 1)[0])
    assert [item["kind"] for item in parsed_unknown["items"]] == [
        "Role",
        "PersistentVolume",
        "PersistentVolumeClaim",
    ]
    assert f'# kubectl -n "$NAMESPACE" create rolebinding {managed_role} --role={managed_role}' in unknown_script

    pv_only_cleanup = storage_service.render_storage_cleanup_script(managed_vol, keep_model_files=False, pv_only=True)
    assert "kubectl delete pv --wait=false" in pv_only_cleanup
    assert "kubectl delete pvc" not in pv_only_cleanup
    assert "kubectl delete jobs" not in pv_only_cleanup
    assert "kubectl delete namespace" not in pv_only_cleanup

    # Full cleanup on lens-storage-283db094 conditionally removes RBAC + empty namespace
    managed_cleanup = storage_service.render_storage_cleanup_script(managed_vol, keep_model_files=True, pv_only=False)
    assert "kubectl delete pvc --all-namespaces --ignore-not-found=true" in managed_cleanup
    assert '-l "$OWNER_SELECTOR"' in managed_cleanup
    assert 'kubectl delete pv --ignore-not-found=true -l "$OWNER_SELECTOR"' in managed_cleanup
    assert 'if [ -z "$(kubectl -n "$NAMESPACE" get pvc -o name 2>/dev/null || true)" ]; then' in managed_cleanup
    # The namespace-level storage Role is kept with the namespace; the
    # namespace deletion removes it.
    assert "delete rolebinding" not in managed_cleanup
    assert "delete role " not in managed_cleanup
    assert 'kubectl delete "namespace/$NAMESPACE" --ignore-not-found=true' in managed_cleanup
    assert managed_cleanup.index('kubectl delete "pv/$PV_NAME" --ignore-not-found=true') < managed_cleanup.index(
        'kubectl delete "namespace/$NAMESPACE" --ignore-not-found=true'
    )

    # Custom/legacy/bare namespaces are NEVER deleted by render_storage_cleanup_script
    for protected_ns in ("team-inference", "llm-d-bench-storage", "lens-storage", "lens-gateway", "default"):
        p_vol = _local_disk_volume(
            id="storage-prot",
            localDisk=LocalDiskSpec(hostPath="/data/models", namespace=protected_ns),
            pvcName="prism-storage-storage-prot",
            pvName="prism-storage-storage-prot",
        )
        p_cleanup = storage_service.render_storage_cleanup_script(p_vol, keep_model_files=True, pv_only=False)
        assert "delete namespace" not in p_cleanup
        # The namespace-level storage Role is kept with the namespace.
        assert "delete rolebinding" not in p_cleanup
        assert "delete role " not in p_cleanup


def test_storage_cleanup_keeps_namespace_role_in_kept_namespace(monkeypatch):
    from llm_d_lens.cluster.evaluator import storage_operator_role_name

    volume = _local_disk_volume(
        id="storage-keep1",
        clusterId="cluster-1",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-e2e-q"),
    )
    role = storage_operator_role_name(volume.cluster_id)
    assert role == "lens-storage-operator"

    class _Store:
        def __init__(self, volumes):
            self._volumes = volumes

        def list(self):
            return list(self._volumes)

    monkeypatch.setattr(storage_service, "default_store", lambda: _Store([volume]))
    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=True)
    assert "delete namespace" not in script
    # The namespace-level Role is kept for a later cluster reusing the namespace.
    assert "delete rolebinding" not in script
    assert "delete role " not in script

    sibling = _local_disk_volume(
        id="storage-keep2",
        clusterId="cluster-1",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-e2e-q"),
    )
    monkeypatch.setattr(storage_service, "default_store", lambda: _Store([volume, sibling]))
    sibling_script = storage_service.render_storage_cleanup_script(volume, keep_model_files=True)
    assert "delete rolebinding" not in sibling_script
    assert "delete role " not in sibling_script


@pytest.mark.asyncio
async def test_delete_volume_objects_keeps_namespace_role_in_kept_namespace(tmp_path):
    volume = _local_disk_volume(
        id="storage-del1",
        clusterId="cluster-1",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-e2e-q"),
        pvcName="prism-storage-storage-del1",
        pvName="prism-storage-storage-del1",
    )

    class _Runner:
        def __init__(self):
            self.calls: list[list[str]] = []

        async def run(self, argv, **_kwargs):
            cmd = [str(x) for x in argv]
            self.calls.append(cmd)
            return FakeResult(0)

    runner = _Runner()
    await storage_service.delete_volume_objects(
        volume,
        cluster_id=volume.cluster_id,
        runner=runner,
        store=StorageVolumeStore(tmp_path),
    )

    # The namespace-level Role is kept with the namespace for reuse.
    assert not any(
        cmd[:3] in (["kubectl", "delete", "role"], ["kubectl", "delete", "rolebinding"]) for cmd in runner.calls
    )
    # The namespace is kept because it is not a Lens-created storage namespace.
    assert not any(cmd[:3] == ["kubectl", "delete", "namespace"] for cmd in runner.calls)


@pytest.mark.asyncio
async def test_verify_create_volume_non_admin_applies_pvc_and_polls_until_bound(monkeypatch, tmp_path):
    from llm_d_lens.storage.contracts import StorageVolumeCreateVerifyRequest

    monkeypatch.setattr(storage_service, "_VERIFY_PVC_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(storage_service, "_VERIFY_PVC_POLL_INTERVAL", 0.0)

    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    req = StorageVolumeCreateVerifyRequest(
        clusterId="cluster-1",
        volumeId="storage-edit1",
        name="edit-vol",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"),
    )

    pvc_polls = {"count": 0}
    applied_manifests = []

    async def fake_list(resource, *, namespace=None, cluster_id=None, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        if resource == "nodes":
            return [{"metadata": {"name": "worker-1"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}]
        assert namespace == "team-inference"
        pvc_polls["count"] += 1
        if pvc_polls["count"] == 1:
            return []
        phase = "Pending" if pvc_polls["count"] == 2 else "Bound"
        return [
            {
                "metadata": {"name": "prism-storage-storage-edit1", "namespace": "team-inference"},
                "spec": {"volumeName": "prism-storage-storage-edit1"},
                "status": {"phase": phase},
            }
        ]

    async def fake_apply(manifests, *, cluster_id):
        applied_manifests.append(manifests)

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", fake_list)
    monkeypatch.setattr(storage_service, "_can_manage_pvc_in_namespace", lambda _cid, _ns: _async_val(True))
    monkeypatch.setattr(storage_service, "_kubectl_apply_list", fake_apply)

    res = await storage_service.verify_create_volume(req, service=service)
    assert res.verified is True
    assert res.verification_source == "kubernetes"
    assert res.pvc_phase == "Bound"
    assert len(applied_manifests) == 1
    assert applied_manifests[0][0]["metadata"]["namespace"] == "team-inference"
    saved = store.get("storage-edit1")
    assert saved is not None and saved.local_disk.namespace == "team-inference"

    # Existing Pending PVC that stays Pending returns status="pending".
    req2 = req.model_copy(update={"volume_id": "storage-edit2", "name": "edit-vol-2"})

    async def always_pending(resource, *, namespace=None, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        return [
            {
                "metadata": {"name": "prism-storage-storage-edit2", "namespace": "team-inference"},
                "spec": {},
                "status": {"phase": "Pending"},
            }
        ]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", always_pending)
    pending_res = await storage_service.verify_create_volume(req2, service=service)
    assert pending_res.verified is False
    assert pending_res.status == "pending"
    assert "team-inference" in pending_res.message


@pytest.mark.asyncio
async def test_storage_resource_statuses_per_namespace_fallback_and_unverified_pv_forbidden(monkeypatch):
    from llm_d_lens.monitoring import prometheus as prom_mod

    vol = _local_disk_volume(
        id="storage-edit1",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"),
        pvcName="prism-storage-storage-edit1",
        pvName="prism-storage-storage-edit1",
    )

    pvc_item = {
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": "prism-storage-storage-edit1",
            "namespace": "lens-storage-283db094",
            "labels": {"prism.ai/storage-volume-id": vol.id},
        },
        "spec": {"accessModes": ["ReadWriteMany"], "volumeName": "prism-storage-storage-edit1"},
        "status": {"phase": "Bound", "capacity": {"storage": "100Gi"}},
    }

    # Case 1: all_namespaces=True raises 403, per-namespace succeeds, PV is 403, Prometheus unavailable -> unverified
    async def list_403_all(resource, *, namespace=None, all_namespaces=False, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        if all_namespaces:
            raise storage_service.StoragePermissionError("403 all pvc")
        assert namespace == "lens-storage-283db094"
        return [pvc_item]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_403_all)
    monkeypatch.setattr(prom_mod, "resolve_prometheus_endpoint", lambda *_a, **_kw: _async_val(None))

    statuses = await storage_service.storage_resource_statuses([vol])
    assert statuses[vol.id]["statusSource"] == "unverified"
    assert statuses[vol.id]["persistentVolumeClaims"][0]["phase"] == "Bound"
    assert statuses[vol.id]["persistentVolumeClaims"][0]["persistentVolume"] is None

    # Case 2: all_namespaces=True returns [] (swallowed), per-namespace discovers PVC, Prometheus has PVC without PV
    async def list_empty_all(resource, *, namespace=None, all_namespaces=False, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        if all_namespaces:
            return []
        assert namespace == "lens-storage-283db094"
        return [pvc_item]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_empty_all)
    monkeypatch.setattr(
        storage_service,
        "_prometheus_storage_resource_statuses",
        lambda *_a, **_kw: _async_val(
            {
                vol.id: {
                    "persistentVolumeClaims": [{"phase": "Bound", "persistentVolume": None}],
                    "statusSource": "prometheus",
                }
            }
        ),
    )

    statuses2 = await storage_service.storage_resource_statuses([vol])
    assert statuses2[vol.id]["statusSource"] == "unverified"
    assert statuses2[vol.id]["persistentVolumeClaims"][0]["phase"] == "Bound"


@pytest.mark.asyncio
async def test_verify_delete_volume_hybrid_cleanup_and_hang_guard(monkeypatch, tmp_path):
    from llm_d_lens.model_cache import jobs as mc_jobs
    from llm_d_lens.storage.contracts import StorageVolumeDeleteVerifyRequest

    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    vol = _local_disk_volume(
        id="storage-del-edit",
        status=StorageVolumeStatus.READY,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"),
        pvcName="prism-storage-storage-del-edit",
        pvName="prism-storage-storage-del-edit",
    )
    store.create(vol)

    monkeypatch.setattr(storage_service, "list_execution_refs", lambda _vid: [])
    monkeypatch.setattr(storage_service, "list_model_cache_refs", lambda _vid: ["mc-1"])
    monkeypatch.setattr(storage_service, "_can_run_user_scoped_delete", lambda *_a, **_kw: _async_val(True))

    cascade_calls: list[tuple[str, bool]] = []

    async def fake_delete_mc(vid, *, keep_model_files):
        cascade_calls.append((vid, keep_model_files))

    monkeypatch.setattr(storage_service, "delete_model_cache_entries_for_volume", fake_delete_mc)

    runner_calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, **_kw):
            runner_calls.append(list(argv))
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())
    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", lambda *_a, **_kw: _async_val(None))

    # Hang guard: when PVC is Pending, keep_model_files=False must NOT spawn file-deletion Job.
    async def list_pending_pvc(resource, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        return [{"metadata": {"name": vol.pvc_name}, "status": {"phase": "Pending"}}]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_pending_pvc)
    monkeypatch.setattr(
        storage_service,
        "_probe_prometheus_storage_statuses",
        lambda *_a, **_kw: _async_val((True, True, {}, {vol.pv_name}, True)),
    )

    pending_del = await storage_service.verify_delete_volume(
        vol.id,
        StorageVolumeDeleteVerifyRequest(keepModelFiles=False),
        service=service,
    )
    assert pending_del.verified is False
    assert cascade_calls == []
    assert any(
        call[:4] == ["kubectl", "delete", "pvc", vol.pvc_name] and "team-inference" in call for call in runner_calls
    )

    # When PVC is Bound, keep_model_files=False runs file-deletion Job, deletes PVC, and Prometheus verifies PV gone.
    runner_calls.clear()
    probe_state = {"deleted_pvc": False}

    async def list_bound_then_gone(resource, **_kw):
        if resource == "persistentvolumes":
            raise storage_service.StoragePermissionError("403 pv")
        if probe_state["deleted_pvc"]:
            return []
        return [{"metadata": {"name": vol.pvc_name}, "status": {"phase": "Bound"}}]

    class _DeletingRunner:
        async def run(self, argv, **_kw):
            runner_calls.append(list(argv))
            if argv[:3] == ["kubectl", "delete", "pvc"]:
                probe_state["deleted_pvc"] = True
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_bound_then_gone)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _DeletingRunner())
    monkeypatch.setattr(
        storage_service,
        "_probe_prometheus_storage_statuses",
        lambda *_a, **_kw: _async_val((True, True, {}, set(), True)),
    )

    verified_del = await storage_service.verify_delete_volume(
        vol.id,
        StorageVolumeDeleteVerifyRequest(keepModelFiles=False),
        service=service,
    )
    assert verified_del.verified is True
    assert verified_del.deleted is True
    assert verified_del.verification_source == "prometheus"
    assert cascade_calls == [(vol.id, False), (vol.id, True)]
    assert store.get(vol.id) is None


@pytest.mark.asyncio
async def test_sync_planned_storage_for_cluster_rejects_cross_cluster_volume_id(monkeypatch, tmp_path):
    from llm_d_lens.cluster.plan import ProvisioningPlan
    from llm_d_lens.model_cache.store import default_store as default_mc_store

    store = StorageVolumeStore(tmp_path)
    cluster_a_vol = store.create(
        _local_disk_volume(
            id="storage-shared-id",
            clusterId="cluster-a",
            name="cluster-a-cache",
            status=StorageVolumeStatus.READY,
            pvcName="prism-storage-storage-shared-id",
            pvName="prism-storage-storage-shared-id",
        )
    )
    scan_calls: list[str] = []

    async def fail_scan(vol):
        scan_calls.append(vol.id)

    monkeypatch.setattr(storage_service, "import_existing_models_for_volume", fail_scan)
    monkeypatch.setattr(storage_service, "can_run_storage_scan_jobs", lambda *_a, **_kw: _async_val(True))

    attacker_plan = ProvisioningPlan.model_validate(
        {
            "storage": {
                "kind": "local-disk",
                "volumeId": cluster_a_vol.id,
                "namespace": "team-inference",
                "namespaceMode": "existing",
                "capacity": "100Gi",
                "purposes": ["model-cache"],
                "hostPath": "/data/models",
            },
            "modelCache": {
                "enabled": True,
                "entryId": "mc-cluster-b",
                "repoId": "org/model",
                "revision": "main",
            },
        }
    )

    synced = await storage_service.sync_planned_storage_for_cluster(
        "cluster-b",
        attacker_plan,
        store=store,
        run_model_scan=True,
    )
    assert synced is None
    assert default_mc_store().get("mc-cluster-b") is None
    assert default_mc_store().list_for_volume(cluster_a_vol.id) == []
    assert scan_calls == []


@pytest.mark.asyncio
async def test_verify_create_volume_rejects_wrong_pv_and_wrong_claim_ref_in_k8s_and_prometheus(monkeypatch, tmp_path):
    from llm_d_lens.monitoring import prometheus as prom_mod
    from llm_d_lens.storage.contracts import StorageVolumeCreateVerifyRequest

    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    req = StorageVolumeCreateVerifyRequest(
        clusterId="cluster-1",
        volumeId="storage-spoof1",
        name="spoof-vol",
        kind=StorageVolumeKind.LOCAL_DISK,
        capacity="100Gi",
        readOnly=True,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-storage-283db094"),
    )
    expected_name = "prism-storage-storage-spoof1"

    # 1. Kubernetes (not pv_forbidden): PVC bound to dynamic CSI PV while static PV is Bound elsewhere -> rejected
    async def list_wrong_vol_name(resource, *, namespace=None, **_kw):
        if resource == "persistentvolumes":
            return [
                {
                    "metadata": {"name": expected_name},
                    "spec": {"claimRef": {"namespace": "other-ns", "name": expected_name}},
                    "status": {"phase": "Bound"},
                }
            ]
        assert namespace == "lens-storage-283db094"
        return [
            {
                "metadata": {"name": expected_name, "namespace": "lens-storage-283db094"},
                "spec": {"volumeName": "pvc-csi-uuid"},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_wrong_vol_name)
    res_wrong_pv = await storage_service.verify_create_volume(req, service=service)
    assert res_wrong_pv.verified is False
    assert res_wrong_pv.status == "pending"
    assert "Bound to a different PersistentVolume" in res_wrong_pv.message
    assert store.get(req.volume_id) is None

    # 2. Kubernetes (not pv_forbidden): PVC volumeName matches, but PV claimRef points to another namespace -> rejected
    async def list_wrong_claim_ref(resource, *, namespace=None, **_kw):
        if resource == "persistentvolumes":
            return [
                {
                    "metadata": {"name": expected_name},
                    "spec": {"claimRef": {"namespace": "other-ns", "name": expected_name}},
                    "status": {"phase": "Bound"},
                }
            ]
        assert namespace == "lens-storage-283db094"
        return [
            {
                "metadata": {"name": expected_name, "namespace": "lens-storage-283db094"},
                "spec": {"volumeName": expected_name},
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_wrong_claim_ref)
    res_wrong_ref = await storage_service.verify_create_volume(req, service=service)
    assert res_wrong_ref.verified is False
    assert res_wrong_ref.status == "pending"
    assert "claimRef" in res_wrong_ref.message
    assert store.get(req.volume_id) is None

    # 3. Prometheus fallback (pvc_forbidden): wrong volumename or missing volumename in KSM info -> rejected
    async def list_403(*_a, **_kw):
        raise storage_service.StoragePermissionError("403")

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", list_403)

    class _DummyPromClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    ksm_mode = {"mode": "wrong_pv"}

    async def fake_prom_query(_client, expr):
        if "kube_persistentvolumeclaim_status_phase" in expr:
            return [
                {
                    "metric": {
                        "namespace": "lens-storage-283db094",
                        "persistentvolumeclaim": expected_name,
                        "phase": "Bound",
                    },
                    "value": [0, "1"],
                }
            ]
        if "kube_persistentvolumeclaim_info" in expr:
            if ksm_mode["mode"] == "missing_info":
                return []
            vol_label = "pvc-csi-uuid" if ksm_mode["mode"] == "wrong_pv" else expected_name
            return [
                {
                    "metric": {
                        "namespace": "lens-storage-283db094",
                        "persistentvolumeclaim": expected_name,
                        "volumename": vol_label,
                    },
                    "value": [0, "1"],
                }
            ]
        if "kube_persistentvolume_status_phase" in expr:
            return [
                {"metric": {"persistentvolume": expected_name, "phase": "Bound"}, "value": [0, "1"]},
                {"metric": {"persistentvolume": "pvc-csi-uuid", "phase": "Bound"}, "value": [0, "1"]},
            ]
        return []

    monkeypatch.setattr(
        prom_mod,
        "resolve_prometheus_endpoint",
        lambda *_a, **_kw: _async_val(prom_mod.PrometheusEndpoint(base_url="http://127.0.0.1:9090", source="explicit")),
    )
    monkeypatch.setattr(prom_mod, "create_prometheus_client", lambda *_a, **_kw: _DummyPromClient())
    monkeypatch.setattr(prom_mod, "check_prometheus_health", lambda *_a, **_kw: _async_val(True))
    monkeypatch.setattr(prom_mod, "query_vector", fake_prom_query)

    res_prom_wrong = await storage_service.verify_create_volume(req, service=service)
    assert res_prom_wrong.verified is False
    assert res_prom_wrong.status == "pending"
    assert res_prom_wrong.verification_source == "prometheus"
    assert store.get(req.volume_id) is None

    ksm_mode["mode"] = "missing_info"
    res_prom_missing = await storage_service.verify_create_volume(req, service=service)
    assert res_prom_missing.verified is False
    assert res_prom_missing.status == "pending"
    assert res_prom_missing.verification_source == "prometheus"
    assert store.get(req.volume_id) is None

    ksm_mode["mode"] = "valid"
    res_prom_ok = await storage_service.verify_create_volume(req, service=service)
    assert res_prom_ok.verified is True
    assert res_prom_ok.verification_source == "prometheus"
    assert store.get(req.volume_id) is not None


@pytest.mark.asyncio
async def test_can_run_user_scoped_delete_aligns_with_keep_model_files(monkeypatch):
    from llm_d_lens.cluster import evaluator

    vol = _local_disk_volume(
        id="storage-del-perm",
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"),
        pvcName="prism-storage-storage-del-perm",
        pvName="prism-storage-storage-del-perm",
    )
    monkeypatch.setattr(storage_service, "list_model_cache_refs", lambda _vid: ["mc-1"])

    checked_resources: list[list[str]] = []

    async def ssar_pvc_only(_cid, rules):
        checked_resources.append([rule.resource for rule in rules])
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): (
                rule.resource == "persistentvolumeclaims"
            )
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_pvc_only)

    assert await storage_service._can_run_user_scoped_delete("cluster-1", vol, keep_model_files=True) is True
    assert checked_resources[-1] == ["persistentvolumeclaims", "persistentvolumeclaims"]

    assert await storage_service._can_run_user_scoped_delete("cluster-1", vol, keep_model_files=False) is False
    assert "jobs" in checked_resources[-1]


def test_is_deletable_storage_namespace_protection_rules():
    from llm_d_lens.cluster.remediation import PROTECTED_NAMESPACES

    assert storage_service.is_deletable_storage_namespace("lens-storage-283db094") is True
    assert storage_service.is_deletable_storage_namespace("lens-storage-a") is True
    assert storage_service.is_deletable_storage_namespace("lens-storage-" + "a" * 50) is True  # 63 chars

    for blocked in (
        "",
        "lens-storage",
        "lens-storage-",
        "lens-storage--bad-",
        "lens-storage-" + "a" * 51,  # 64 chars
        "LENS-STORAGE-283db094",
        "lens-storage-283db094\n",
        " lens-storage-283db094",
        "llm-d-bench-storage",
        "lens-gateway",
        "team-inference",
        *PROTECTED_NAMESPACES,
    ):
        assert storage_service.is_deletable_storage_namespace(blocked) is False, blocked


@pytest.mark.asyncio
async def test_sole_vs_sibling_volume_namespace_cleanup_permissions_and_delete(monkeypatch, tmp_path):
    from llm_d_lens.cluster import evaluator
    from llm_d_lens.model_cache import jobs as mc_jobs

    store = StorageVolumeStore(tmp_path)
    monkeypatch.setattr(storage_service, "default_store", lambda: store)
    monkeypatch.setattr(storage_service, "list_model_cache_refs", lambda _vid: [])
    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", lambda *_a, **_kw: _async_val(None))

    v1 = store.create(
        _local_disk_volume(
            id="storage-sole1",
            clusterId="cluster-1",
            name="vol-1",
            status=StorageVolumeStatus.READY,
            localDisk=LocalDiskSpec(hostPath="/data/v1", namespace="lens-storage-283db094"),
            pvcName="prism-storage-storage-sole1",
            pvName="prism-storage-storage-sole1",
        )
    )
    other_cluster_vol = store.create(
        _local_disk_volume(
            id="storage-other-cluster",
            clusterId="cluster-2",
            name="vol-other",
            status=StorageVolumeStatus.READY,
            localDisk=LocalDiskSpec(hostPath="/data/v-other", namespace="lens-storage-283db094"),
            pvcName="prism-storage-storage-other-cluster",
            pvName="prism-storage-storage-other-cluster",
        )
    )
    assert storage_service._has_sibling_volumes_in_namespace(v1, store=store) is False

    # 1. Non-Admin delete permissions: sole volume in lens-storage-283db094 checks delete namespaces
    async def ssar_non_admin(_cid, rules):
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): (
                rule.resource == "persistentvolumeclaims"
            )
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar_non_admin)
    allowed_sole, missing_sole, _ = await storage_service.check_delete_volume_permissions(
        "cluster-1",
        v1,
        keep_model_files=True,
        store=store,
    )
    assert allowed_sole is False
    assert [r.resource for r in missing_sole] == [
        "persistentvolumes",
        "persistentvolumes",
        "persistentvolumes",
        "namespaces",
    ]

    # 2. Adding a sibling volume on the SAME cluster + namespace suppresses namespace delete check
    v2 = store.create(
        _local_disk_volume(
            id="storage-sib2",
            clusterId="cluster-1",
            name="vol-2",
            status=StorageVolumeStatus.READY,
            localDisk=LocalDiskSpec(hostPath="/data/v2", namespace="lens-storage-283db094"),
            pvcName="prism-storage-storage-sib2",
            pvName="prism-storage-storage-sib2",
        )
    )
    assert storage_service._has_sibling_volumes_in_namespace(v1, store=store) is True
    allowed_sib, missing_sib, _ = await storage_service.check_delete_volume_permissions(
        "cluster-1",
        v1,
        keep_model_files=True,
        store=store,
    )
    assert allowed_sib is False
    assert [r.resource for r in missing_sib] == ["persistentvolumes", "persistentvolumes", "persistentvolumes"]

    # 3. Admin delete_volume_objects: with sibling present, does NOT delete namespace
    calls: list[list[str]] = []
    pvc_list_stdout = {"value": ""}
    ns_delete_result = {"result": FakeResult(0)}

    class _DeleteRunner:
        async def run(self, argv, **_kw):
            cmd = list(argv)
            calls.append(cmd)
            if cmd[:3] == ["kubectl", "get", "pvc"]:
                return FakeResult(0, stdout=pvc_list_stdout["value"])
            if cmd[:3] == ["kubectl", "delete", "namespace"]:
                return ns_delete_result["result"]
            return FakeResult(0)

    runner = _DeleteRunner()
    await delete_volume_objects(v1, cluster_id="cluster-1", runner=runner, store=store)
    assert not any(c[:3] == ["kubectl", "delete", "namespace"] for c in calls)

    # 4. Remove sibling -> sole volume with leftover PVC in namespace still preserves namespace
    store.delete(v2.id)
    calls.clear()
    pvc_list_stdout["value"] = "persistentvolumeclaim/user-extra-pvc\n"
    await delete_volume_objects(v1, cluster_id="cluster-1", runner=runner, store=store)
    assert any(c == ["kubectl", "get", "pvc", "-n", "lens-storage-283db094", "-o", "name"] for c in calls)
    assert not any(c[:3] == ["kubectl", "delete", "namespace"] for c in calls)

    # 5. Sole volume + empty namespace -> deletes lens-storage-283db094
    calls.clear()
    pvc_list_stdout["value"] = ""
    await delete_volume_objects(v1, cluster_id="cluster-1", runner=runner, store=store)
    assert ["kubectl", "delete", "namespace", "lens-storage-283db094", "--ignore-not-found=true"] in calls

    # 6. 403 on namespace delete is swallowed (best-effort), while 401 raises StorageUnauthorizedError
    calls.clear()
    ns_delete_result["result"] = FakeResult(1, stderr="Error from server (Forbidden): namespaces is forbidden")
    await delete_volume_objects(v1, cluster_id="cluster-1", runner=runner, store=store)

    ns_delete_result["result"] = FakeResult(1, stderr="Unauthorized: token has expired")
    with pytest.raises(storage_service.StorageUnauthorizedError):
        await delete_volume_objects(v1, cluster_id="cluster-1", runner=runner, store=store)

    # 7. Custom/protected namespaces never trigger kubectl get pvc -o name or delete namespace
    ns_delete_result["result"] = FakeResult(0)
    calls.clear()
    team_vol = store.create(
        _local_disk_volume(
            id="storage-team",
            clusterId="cluster-1",
            name="vol-team",
            status=StorageVolumeStatus.READY,
            localDisk=LocalDiskSpec(hostPath="/data/team", namespace="team-inference"),
            pvcName="prism-storage-storage-team",
            pvName="prism-storage-storage-team",
        )
    )
    await delete_volume_objects(team_vol, cluster_id="cluster-1", runner=runner, store=store)
    assert not any(c[:3] == ["kubectl", "get", "pvc"] for c in calls)
    assert not any(c[:3] == ["kubectl", "delete", "namespace"] for c in calls)
    del other_cluster_vol


@pytest.mark.asyncio
async def test_discover_nodes_populates_cordoned_pressure_and_static_tolerations(monkeypatch):
    async def fake_list_resources(resource, *, cluster_id=None, **kwargs):
        assert resource == "nodes"
        return [
            {
                "metadata": {"name": "cordoned-worker"},
                "spec": {
                    "unschedulable": True,
                    "taints": [{"key": "dedicated", "value": "gpu", "effect": "NoSchedule"}],
                },
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
            },
            {
                "metadata": {"name": "pressured-worker"},
                "spec": {
                    "taints": [
                        {"key": "node.kubernetes.io/disk-pressure", "effect": "NoSchedule"},
                        {"key": "custom/evict", "effect": "NoExecute"},
                    ]
                },
                "status": {
                    "conditions": [
                        {"type": "Ready", "status": "True"},
                        {"type": "DiskPressure", "status": "True"},
                    ]
                },
            },
            {
                "metadata": {"name": "gpu-worker"},
                "spec": {
                    "taints": [
                        {"key": "nvidia.com/gpu", "value": "present", "effect": "NoSchedule"},
                        {"key": "custom/evict", "effect": "NoExecute"},
                    ]
                },
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
            },
            {
                "metadata": {"name": "cp-node"},
                "spec": {"taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}]},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
            },
        ]

    monkeypatch.setattr(storage_service, "list_resources", fake_list_resources)
    nodes = {n.name: n for n in await discover_nodes("cluster-1")}

    assert nodes["cordoned-worker"].schedulable is False
    assert nodes["cordoned-worker"].cordoned is True
    assert nodes["cordoned-worker"].static_tolerations == [
        {"key": "dedicated", "operator": "Equal", "value": "gpu", "effect": "NoSchedule"}
    ]

    assert nodes["pressured-worker"].schedulable is False
    assert nodes["pressured-worker"].pressure_conditions == ["DiskPressure"]
    assert nodes["pressured-worker"].static_tolerations == []

    assert nodes["gpu-worker"].schedulable is True
    assert nodes["gpu-worker"].cordoned is False
    assert nodes["gpu-worker"].pressure_conditions == []
    assert nodes["gpu-worker"].static_tolerations == [
        {"key": "nvidia.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"}
    ]

    assert nodes["cp-node"].schedulable is False
    assert nodes["cp-node"].static_tolerations == [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists", "effect": "NoSchedule"}
    ]


@pytest.mark.asyncio
async def test_discover_nodes_prometheus_fallback_computes_pressure_cordoned_and_tolerations(monkeypatch):
    from llm_d_lens.cluster.service import PrometheusNodeInventory

    async def _raise_403(*_args, **_kwargs):
        raise storage_service.StoragePermissionError("403 forbidden")

    async def _fake_prom_inventory(_cluster_id):
        return PrometheusNodeInventory(
            reachable=True,
            all_nodes=[
                {
                    "name": "gpu-prom",
                    "ready": True,
                    "role": "worker",
                    "schedulingDisabled": False,
                    "pressureConditions": [],
                    "conditionTaints": [],
                    "taints": [{"key": "nvidia.com/gpu", "value": "", "effect": "NoSchedule"}],
                },
                {
                    "name": "pressured-prom",
                    "ready": True,
                    "role": "worker",
                    "schedulingDisabled": False,
                    "pressureConditions": ["DiskPressure"],
                    "conditionTaints": [
                        {"key": "node.kubernetes.io/disk-pressure", "value": "", "effect": "NoSchedule"}
                    ],
                    "taints": [{"key": "node.kubernetes.io/disk-pressure", "value": "", "effect": "NoSchedule"}],
                },
                {
                    "name": "cp-prom",
                    "ready": True,
                    "role": "control-plane",
                    "schedulingDisabled": False,
                    "pressureConditions": [],
                    "conditionTaints": [],
                    "taints": [{"key": "node-role.kubernetes.io/control-plane", "value": "", "effect": "NoSchedule"}],
                },
            ],
        )

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", _raise_403)
    monkeypatch.setattr("llm_d_lens.cluster.service.fetch_prometheus_node_inventory", _fake_prom_inventory)

    nodes = {n.name: n for n in await discover_nodes("cluster-1")}
    assert nodes["gpu-prom"].schedulable is True
    assert nodes["gpu-prom"].cordoned is False
    assert nodes["gpu-prom"].pressure_conditions == []
    assert nodes["gpu-prom"].static_tolerations == [
        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    ]

    assert nodes["pressured-prom"].schedulable is False
    assert nodes["pressured-prom"].pressure_conditions == ["DiskPressure"]
    assert nodes["pressured-prom"].static_tolerations == []

    assert nodes["cp-prom"].schedulable is False
    assert nodes["cp-prom"].static_tolerations == [
        {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists", "effect": "NoSchedule"}
    ]


def test_render_storage_cleanup_script_includes_baseline_and_extra_tolerations_without_conditions(monkeypatch):
    import json as json_module

    vol = _nfs_volume(
        id="storage-cleanup-tols",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-cleanup-tols",
        pvName="prism-storage-storage-cleanup-tols",
    )
    monkeypatch.setattr(
        "llm_d_lens.model_cache.service.file_cleanup_targets",
        lambda _volume: {"*": ["hub/models--org--demo"]},
    )
    script = storage_service.render_storage_cleanup_script(
        vol,
        keep_model_files=False,
        extra_tolerations=[
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"},
            {"key": "node.kubernetes.io/disk-pressure", "operator": "Exists", "effect": "NoSchedule"},
        ],
    )
    marker = "kubectl apply -f - <<'EOF'\n"
    start = script.index(marker) + len(marker)
    end = script.index("\nEOF\n", start)
    job_manifest = json_module.loads(script[start:end])
    tolerations = job_manifest["spec"]["template"]["spec"]["tolerations"]
    assert {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists"} in tolerations
    assert {"key": "node-role.kubernetes.io/master", "operator": "Exists"} in tolerations
    assert {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"} in tolerations
    assert all(not str(t.get("key") or "").startswith("node.kubernetes.io/") for t in tolerations)


@pytest.mark.asyncio
async def test_delete_preflight_checks_cluster_wide_pvc_for_satellites(monkeypatch):
    from llm_d_lens.cluster import evaluator

    monkeypatch.setattr(storage_service, "list_model_cache_refs", lambda _vid: [])
    captured = []

    async def ssar(_cid, rules):
        captured.extend(rules)
        return {
            evaluator._resource_key(rule, rule.namespace if rule.scope == "namespace" else None): False
            for rule in rules
        }

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", ssar)
    volume = _local_disk_volume(
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="team-inference"),
        pvcName="prism-storage-storage-sat",
        pvName="prism-storage-storage-sat",
    )

    allowed, missing, _ = await storage_service.check_delete_volume_permissions(
        "cluster-1",
        volume,
        keep_model_files=True,
    )

    assert allowed is False
    cluster_pvc = [rule for rule in captured if rule.resource == "persistentvolumeclaims" and rule.scope == "cluster"]
    assert {rule.verb for rule in cluster_pvc} == {"list", "delete"}
    assert any(
        rule["resource"] == "persistentvolumeclaims" and rule["scope"] == "cluster"
        for rule in [item.model_dump(by_alias=True) for item in missing]
    )


@pytest.mark.asyncio
async def test_delete_volume_objects_can_keep_kubernetes_objects(monkeypatch):
    volume = _local_disk_volume(
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-abc",
        pvName="prism-storage-abc",
    )

    class KeepRunner:
        def __init__(self):
            self.calls: list[list[str]] = []

        async def run(self, argv, **_kwargs):
            self.calls.append(list(argv))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return FakeResult(
                    0,
                    stdout=json.dumps(
                        {
                            "metadata": {
                                "name": "prism-storage-abc",
                                "labels": {"prism.ai/storage-volume-id": volume.id},
                            },
                            "spec": {"volumeName": "prism-storage-abc"},
                        }
                    ),
                )
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(
                    0,
                    stdout=json.dumps(
                        {
                            "metadata": {"name": "prism-storage-abc"},
                            "spec": {"hostPath": {"path": "/data/models"}},
                        }
                    ),
                )
            return FakeResult(0)

    runner = KeepRunner()
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    await delete_volume_objects(volume, cluster_id="cluster-1", keep_kubernetes_objects=True)
    # The retained PVC keeps its source annotations even though the record is
    # about to be deleted; no Kubernetes object is deleted.
    annotate_calls = [call for call in runner.calls if call[:3] == ["kubectl", "annotate", "pvc"]]
    assert annotate_calls
    assert "prism.ai/storage-source-kind=local-disk" in annotate_calls[0]
    assert "prism.ai/storage-source-host-path=/data/models" in annotate_calls[0]
    assert not any(call[:3] == ["kubectl", "delete", "pvc"] for call in runner.calls)
    assert not any(call[:3] == ["kubectl", "delete", "pv"] for call in runner.calls)


@pytest.mark.asyncio
async def test_delete_preflight_keep_kubernetes_objects_needs_no_cluster_delete_permission(monkeypatch):
    volume = _local_disk_volume(
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-abc",
        pvName="prism-storage-abc",
    )

    async def _unexpected(*_args, **_kwargs):
        raise AssertionError("SSAR must not run when Kubernetes objects are kept")

    monkeypatch.setattr(storage_service, "_submit_storage_ssar", _unexpected)
    allowed, missing, warnings = await storage_service.check_delete_volume_permissions(
        "cluster-1",
        volume,
        keep_model_files=True,
        keep_kubernetes_objects=True,
    )
    assert allowed is True
    assert missing == []
    assert warnings == []


@pytest.mark.asyncio
async def test_verify_delete_volume_keeping_kubernetes_objects_removes_only_the_record(monkeypatch, tmp_path):
    from llm_d_lens.storage.contracts import StorageVolumeDeleteVerifyRequest

    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    vol = _local_disk_volume(
        id="storage-keep-objects",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-keep-objects",
        pvName="prism-storage-storage-keep-objects",
    )
    store.create(vol)
    monkeypatch.setattr(storage_service, "list_execution_refs", lambda _vid: [])
    monkeypatch.setattr(storage_service, "list_model_cache_refs", lambda _vid: [])
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: FakeRunner(ok=True))

    async def _unexpected_probe(*_args, **_kwargs):
        raise AssertionError("Kubernetes storage must not be probed when objects are kept")

    monkeypatch.setattr(storage_service, "_probe_k8s_pvc_and_pv", _unexpected_probe)

    result = await storage_service.verify_delete_volume(
        vol.id,
        StorageVolumeDeleteVerifyRequest(keepKubernetesObjects=True),
        service=service,
    )
    assert result.verified is True
    assert result.deleted is True
    assert store.get(vol.id) is None
    assert "kept" in result.message.lower()


@pytest.mark.asyncio
async def test_create_volume_objects_adopts_a_kept_lens_pv_pvc_pair_with_a_new_volume_id(tmp_path, monkeypatch):
    import json

    store = StorageVolumeStore(tmp_path)
    old_volume = _local_disk_volume(id="storage-old")
    volume = _local_disk_volume(id="storage-new")
    pv = _pv_manifest(old_volume)
    pvc = _pvc_manifest(old_volume)
    pv["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pvc["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, **_kwargs):
            calls.append(list(argv))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(0, stdout=json.dumps({"items": [pv]}))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return FakeResult(0, stdout=json.dumps({"items": [pvc]}))
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())
    detections: dict = {}

    def _get_detections(_self, _cluster_id):
        return detections

    def _mutate_detections(_self, _cluster_id, mutate):
        detections.update(mutate(detections))
        return detections

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao.get_component_detections", _get_detections)
    monkeypatch.setattr("llm_d_lens.db.dao.cluster.ClusterDao.mutate_component_detections", _mutate_detections)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    result = await create_volume_objects(volume, cluster_id="cluster-1", store=store)
    assert result.status == StorageVolumeStatus.READY
    assert result.pv_name == pv["metadata"]["name"]
    assert result.pvc_name == pvc["metadata"]["name"]
    assert not any(call[:2] == ["kubectl", "apply"] for call in calls)
    patches = [call for call in calls if call[:2] == ["kubectl", "patch"]]
    assert len(patches) == 2
    assert all(volume.id in " ".join(call) for call in patches)
    assert storage_service._storage_owner_aliases(volume.cluster_id, volume.id) == ["storage-old"]
    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=True)
    assert "storage-old" in script
    assert "ACCEPTED_PV_OWNER_IDS=" in script


@pytest.mark.asyncio
async def test_create_volume_objects_does_not_adopt_a_kept_pv_with_a_different_spec(tmp_path, monkeypatch):
    import json

    store = StorageVolumeStore(tmp_path)
    old_volume = _local_disk_volume(id="storage-old")
    volume = _local_disk_volume(id="storage-new")
    pv = _pv_manifest(old_volume)
    pvc = _pvc_manifest(old_volume)
    pv["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pvc["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pv["spec"]["capacity"]["storage"] = "1Gi"

    class _Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(0, stdout=json.dumps({"items": [pv]}))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return FakeResult(0, stdout=json.dumps({"items": [pvc]}))
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    result = await create_volume_objects(volume, cluster_id="cluster-1", store=store)
    assert result.status == StorageVolumeStatus.READY
    assert result.pv_name == f"prism-storage-{volume.id}"
    assert result.pvc_name == f"prism-storage-{volume.id}"


@pytest.mark.asyncio
async def test_create_volume_objects_does_not_adopt_a_pair_owned_by_a_live_volume(tmp_path, monkeypatch):
    import json

    store = StorageVolumeStore(tmp_path)
    live = _local_disk_volume(
        id="storage-live",
        pvcName="prism-storage-storage-live",
        pvName="prism-storage-storage-live",
    )
    store.create(live)
    volume = _local_disk_volume(id="storage-new")
    pv = _pv_manifest(live)
    pvc = _pvc_manifest(live)
    calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, **_kwargs):
            calls.append(list(argv))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(0, stdout=json.dumps({"items": [pv]}))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return FakeResult(0, stdout=json.dumps({"items": [pvc]}))
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    result = await create_volume_objects(volume, cluster_id="cluster-1", store=store)
    assert result.status == StorageVolumeStatus.READY
    assert result.pv_name == f"prism-storage-{volume.id}"
    assert result.pvc_name == f"prism-storage-{volume.id}"
    assert any(call[:2] == ["kubectl", "apply"] for call in calls)
    assert not any(call[:2] == ["kubectl", "patch"] for call in calls)


@pytest.mark.asyncio
async def test_create_volume_objects_adopts_with_a_namespace_scoped_identity(tmp_path, monkeypatch):
    import json

    store = StorageVolumeStore(tmp_path)
    old_volume = _local_disk_volume(id="storage-old")
    volume = _local_disk_volume(id="storage-new")
    pvc = _pvc_manifest(old_volume)
    pvc["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pvc["status"] = {"phase": "Bound"}
    calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, **_kwargs):
            calls.append(list(argv))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                return FakeResult(1, stderr="persistentvolumes is forbidden: User cannot list resource")
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc":
                return FakeResult(0, stdout=json.dumps({"items": [pvc]}))
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    result = await create_volume_objects(volume, cluster_id="cluster-1", store=store)
    assert result.status == StorageVolumeStatus.READY
    assert result.pv_name == pvc["spec"]["volumeName"]
    assert result.pvc_name == pvc["metadata"]["name"]
    assert not any("--all-namespaces" in call for call in calls)
    patches = [call for call in calls if call[:2] == ["kubectl", "patch"]]
    assert len(patches) == 1
    assert patches[0][2] == "pvc"
    assert "-n" in patches[0] or "--namespace" in patches[0]


@pytest.mark.asyncio
async def test_concurrent_adoptions_cannot_both_claim_the_same_pair(tmp_path, monkeypatch):
    import asyncio
    import json

    store = StorageVolumeStore(tmp_path)
    old_volume = _local_disk_volume(id="storage-old")
    pv = _pv_manifest(old_volume)
    pvc = _pvc_manifest(old_volume)
    pv["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pvc["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-old"}
    pv["metadata"]["resourceVersion"] = "1"
    pvc["metadata"]["resourceVersion"] = "1"
    pv_barrier = asyncio.Barrier(2)
    pvc_barrier = asyncio.Barrier(2)
    resource_versions: dict[tuple[str, str], str] = {}

    class _Runner:
        async def run(self, argv, **_kwargs):
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pv":
                await pv_barrier.wait()
                return FakeResult(0, stdout=json.dumps({"items": [pv]}))
            if argv[:2] == ["kubectl", "get"] and argv[2] == "pvc" and "-l" in argv:
                await pvc_barrier.wait()
                return FakeResult(0, stdout=json.dumps({"items": [pvc]}))
            if argv[:2] == ["kubectl", "patch"]:
                payload = json.loads(argv[argv.index("-p") + 1])
                metadata = payload.get("metadata") or {}
                key = (argv[2], argv[3])
                await asyncio.sleep(0)
                current = resource_versions.setdefault(key, "1")
                if metadata.get("resourceVersion") != current:
                    return FakeResult(1, stderr="the object has been modified; please apply your changes")
                resource_versions[key] = "2"
                return FakeResult(0)
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    first = _local_disk_volume(
        id="storage-new-a", **{"localDisk": LocalDiskSpec(hostPath="/data/models", namespace="llm-d-bench-storage")}
    )
    second = _local_disk_volume(id="storage-new-b")
    results = await asyncio.gather(
        create_volume_objects(first, cluster_id="cluster-1", store=store),
        create_volume_objects(second, cluster_id="cluster-1", store=store),
    )
    statuses = sorted(result.status.value for result in results)
    assert statuses == ["failed", "ready"]
    failed = next(result for result in results if result.status == StorageVolumeStatus.FAILED)
    assert "adopt" in (failed.failure_detail or "").lower()


def _named_pv(volume, *, label_id=None, claim_namespace=None, claim_name=None):
    pv = _pv_manifest(volume)
    if label_id is None:
        label_id = volume.id
    pv["metadata"]["labels"] = {**({"prism.ai/storage-volume-id": label_id} if label_id else {})}
    if claim_namespace is not None or claim_name is not None:
        pv["spec"]["claimRef"] = {
            "namespace": (
                claim_namespace if claim_namespace is not None else _pvc_manifest(volume)["metadata"]["namespace"]
            ),
            "name": claim_name
            if claim_name is not None
            else (volume.pvc_name or _pvc_manifest(volume)["metadata"]["name"]),
        }
    return pv


async def _noop_delete_jobs(*_args, **_kwargs):
    return None


def _named_pv_runner(pv):
    class _Runner:
        def __init__(self):
            self.calls: list[list[str]] = []

        async def run(self, argv, **_kwargs):
            self.calls.append(list(argv))
            if argv[:3] == ["kubectl", "get", "pv"]:
                return FakeResult(0, stdout=json.dumps(pv))
            return FakeResult(0)

    return _Runner()


@pytest.mark.asyncio
async def test_delete_volume_objects_deletes_a_named_pv_it_owns(monkeypatch):
    from llm_d_lens.model_cache import jobs as mc_jobs

    volume = _local_disk_volume(
        id="storage-del-owned",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-del-owned",
        pvName="prism-storage-storage-del-owned",
    )
    runner = _named_pv_runner(_named_pv(volume))
    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", _noop_delete_jobs)
    await delete_volume_objects(volume, cluster_id="cluster-1", runner=runner)
    assert [call for call in runner.calls if call[:3] == ["kubectl", "delete", "pv"] and call[-1] == volume.pv_name]


@pytest.mark.asyncio
async def test_delete_volume_objects_keeps_foreign_or_rebound_named_pvs(monkeypatch):
    from llm_d_lens.model_cache import jobs as mc_jobs

    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", _noop_delete_jobs)
    cases = [
        _named_pv(_local_disk_volume(id="storage-del-a"), label_id=None),
        _named_pv(_local_disk_volume(id="storage-del-b"), claim_namespace="other-ns", claim_name="other-claim"),
    ]
    for pv in cases:
        volume = _local_disk_volume(
            id="storage-del-foreign",
            status=StorageVolumeStatus.READY,
            pvcName="prism-storage-storage-del-foreign",
            pvName="prism-storage-storage-del-foreign",
        )
        runner = _named_pv_runner(pv)
        await delete_volume_objects(volume, cluster_id="cluster-1", runner=runner)
        assert not [
            call for call in runner.calls if call[:3] == ["kubectl", "delete", "pv"] and call[-1] == volume.pv_name
        ]


@pytest.mark.asyncio
async def test_delete_volume_objects_never_deletes_an_administrator_adopted_pair(monkeypatch):
    from llm_d_lens.model_cache import jobs as mc_jobs

    volume = _local_disk_volume(
        id="storage-admin-adopted",
        status=StorageVolumeStatus.READY,
        adoptedForeign=True,
        pvcName="admin-pvc",
        pvName="admin-pv",
    )
    calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, *, timeout=None):
            calls.append([str(item) for item in argv])
            return FakeResult(0)

    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", _noop_delete_jobs)

    await delete_volume_objects(volume, cluster_id="cluster-1", runner=_Runner())

    assert not [call for call in calls if call[:3] == ["kubectl", "delete", "pvc"] and "admin-pvc" in call]
    assert not [call for call in calls if call[:3] == ["kubectl", "delete", "pv"] and "admin-pv" in call]
    assert not [call for call in calls if call[:3] == ["kubectl", "delete", "namespace"]]


@pytest.mark.asyncio
async def test_create_volume_objects_does_not_write_for_a_foreign_adopted_volume(monkeypatch):
    volume = _local_disk_volume(
        id="storage-admin-adopted",
        status=StorageVolumeStatus.PENDING,
        adoptedForeign=True,
        pvcName="admin-pvc",
        pvName="admin-pv",
    )
    calls: list[list[str]] = []

    class _Runner:
        async def run(self, argv, *, timeout=None):
            calls.append([str(item) for item in argv])
            return FakeResult(0)

    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: _Runner())

    result = await create_volume_objects(volume, cluster_id="cluster-1")

    assert result.status == StorageVolumeStatus.READY
    assert calls == []
    assert result.pvc_name == "admin-pvc"
    assert result.pv_name == "admin-pv"


def test_storage_cleanup_script_keeps_administrator_adopted_objects():
    volume = _local_disk_volume(
        id="storage-admin-adopted",
        status=StorageVolumeStatus.READY,
        adoptedForeign=True,
        pvcName="admin-pvc",
        pvName="admin-pv",
    )

    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=False)

    assert "Kept the administrator-owned PVC/PV" in script
    assert "PVC_NAME=" not in script
    assert "PV_NAME=" not in script
    assert "delete namespace" not in script
    subprocess.run(["bash", "-n", "-"], input=script, text=True, check=True)


@pytest.mark.asyncio
async def test_delete_volume_objects_keeps_a_named_pv_owned_by_another_live_volume(tmp_path, monkeypatch):
    from llm_d_lens.model_cache import jobs as mc_jobs

    store = StorageVolumeStore(tmp_path)
    live = _local_disk_volume(
        id="storage-live",
        pvcName="prism-storage-storage-live",
        pvName="prism-storage-storage-live",
    )
    store.create(live)
    volume = _local_disk_volume(
        id="storage-del-new",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-del-new",
        pvName="prism-storage-storage-del-new",
    )
    runner = _named_pv_runner(_named_pv(live))
    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", _noop_delete_jobs)
    await delete_volume_objects(volume, cluster_id="cluster-1", runner=runner, store=store)
    assert not [call for call in runner.calls if call[:3] == ["kubectl", "delete", "pv"] and call[-1] == volume.pv_name]


@pytest.mark.asyncio
async def test_delete_volume_objects_routes_an_unreadable_named_pv_to_the_admin_script(monkeypatch):
    from llm_d_lens.model_cache import jobs as mc_jobs

    class _Runner:
        async def run(self, argv, **_kwargs):
            if argv[:3] == ["kubectl", "get", "pv"]:
                return FakeResult(1, stderr="persistentvolumes is forbidden: User cannot get resource")
            return FakeResult(0)

    volume = _local_disk_volume(
        id="storage-del-unreadable",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-del-unreadable",
        pvName="prism-storage-storage-del-unreadable",
    )
    monkeypatch.setattr(mc_jobs, "delete_jobs_for_volume", _noop_delete_jobs)
    with pytest.raises(storage_service.StoragePermissionError):
        await delete_volume_objects(volume, cluster_id="cluster-1", runner=_Runner())
    script = storage_service.render_storage_cleanup_script(
        volume,
        keep_model_files=True,
        live_volume_ids=["storage-live"],
    )
    assert "PV_OWNED=false" in script
    assert "for other in $OTHER_VOLUME_IDS" in script
    assert 'kubectl delete "pv/$PV_NAME" --ignore-not-found=true' in script
    assert "OTHER_VOLUME_IDS=storage-live" in script


def test_storage_cleanup_script_guards_the_named_pv_delete_in_pv_only_and_full_modes():
    volume = _local_disk_volume(
        id="storage-script-del",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-script-del",
        pvName="prism-storage-storage-script-del",
    )
    for pv_only in (True, False):
        script = storage_service.render_storage_cleanup_script(
            volume,
            keep_model_files=True,
            pv_only=pv_only,
            live_volume_ids=["storage-live"],
        )
        assert "PV_OWNED=false" in script
        assert "for other in $OTHER_VOLUME_IDS" in script
        assert "it is bound to another claim" in script
        assert "OTHER_VOLUME_IDS=storage-live" in script
        assert 'kubectl delete "pv/$PV_NAME" --ignore-not-found=true' in script or (
            'kubectl delete "pv/$PV_NAME" --wait=false --ignore-not-found=true' in script
        )


@pytest.mark.asyncio
async def test_finish_delete_permission_failure_restores_a_ready_record(tmp_path, monkeypatch):
    store = StorageVolumeStore(tmp_path)
    service = StorageVolumeService(store)
    volume = _local_disk_volume(
        id="storage-del-permission",
        status=StorageVolumeStatus.DELETING,
        pvcName="prism-storage-storage-del-permission",
        pvName="prism-storage-storage-del-permission",
    )
    store.create(volume)

    async def _noop_cache(_volume_id, *, keep_model_files):
        return None

    async def _forbidden(*_args, **_kwargs):
        raise storage_service.StoragePermissionError("persistentvolumes is forbidden")

    monkeypatch.setattr(storage_service, "delete_model_cache_entries_for_volume", _noop_cache)
    monkeypatch.setattr(storage_service, "delete_volume_objects", _forbidden)
    with pytest.raises(storage_service.StoragePermissionError):
        await service.finish_delete(volume.id, keep_model_files=True)
    kept = store.get(volume.id)
    assert kept is not None
    assert kept.status == StorageVolumeStatus.READY
    assert "administrator" in (kept.failure_detail or "").lower()


def test_rendered_pv_guard_uses_kubectl_35_compatible_syntax(tmp_path):
    import os
    import re
    import shutil
    import subprocess

    kubectl = shutil.which("kubectl")
    if kubectl is None:
        pytest.skip("kubectl is not installed")
    volume = _local_disk_volume(
        id="storage-kubectl-syntax",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-kubectl-syntax",
        pvName="prism-storage-storage-kubectl-syntax",
    )
    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=True)
    guard = next(line.strip() for line in script.splitlines() if line.strip().startswith("if ! PV_INFO="))
    match = re.search(r"\$\((kubectl get .*?) 2>/dev/null\)", guard)
    assert match is not None, guard
    command = match.group(1)
    empty_kubeconfig = tmp_path / "empty-kubeconfig"
    empty_kubeconfig.write_text("")
    completed = subprocess.run(
        ["bash", "-c", f'PV_NAME="test-pv"; {command}'],
        env={**os.environ, "KUBECONFIG": str(empty_kubeconfig)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    output = f"{completed.stdout}\n{completed.stderr}".lower()
    assert completed.returncode != 0
    assert "no need to specify a resource type" not in output
    assert any(
        token in output
        for token in ("connection refused", "unable to connect", "couldn't get current server", "no such host")
    )


def test_named_pv_delete_requires_an_accepted_owner_and_no_live_conflict(monkeypatch):
    volume = _local_disk_volume(
        id="storage-guard-new",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-guard-new",
        pvName="prism-storage-storage-guard-new",
    )
    pv = _pv_manifest(volume)
    pv["metadata"]["labels"] = {"prism.ai/storage-volume-id": "storage-other"}
    pv["spec"]["claimRef"] = {
        "namespace": "llm-d-bench-storage",
        "name": "prism-storage-storage-guard-new",
    }

    monkeypatch.setattr(storage_service, "_storage_owner_aliases", lambda *_args: [])
    assert storage_service._pv_may_be_deleted_by_name(pv, volume) is False

    monkeypatch.setattr(storage_service, "_storage_owner_aliases", lambda *_args: ["storage-other"])
    assert storage_service._pv_may_be_deleted_by_name(pv, volume) is True


def test_cleanup_script_drops_live_aliases_and_requires_no_live_conflict(monkeypatch):
    volume = _local_disk_volume(
        id="storage-script-alias",
        status=StorageVolumeStatus.READY,
        pvcName="prism-storage-storage-script-alias",
        pvName="prism-storage-storage-script-alias",
    )
    monkeypatch.setattr(
        storage_service,
        "_storage_owner_aliases",
        lambda *_args: ["storage-script-alias", "storage-live"],
    )
    script = storage_service.render_storage_cleanup_script(
        volume,
        keep_model_files=True,
        live_volume_ids=["storage-live"],
    )
    assert "ACCEPTED_PV_OWNER_IDS=storage-script-alias" in script
    assert "storage-live" in script  # only as OTHER_VOLUME_IDS, not accepted
    assert "ACCEPTED_PV_OWNER_IDS='storage-script-alias storage-live'" not in script
    assert '[ "$PV_OWNED" = true ] && [ "$PV_OTHER" = false ]' in script


def test_adopted_volume_satellite_names_follow_the_recorded_pvc():
    # Adoption reuses retained objects whose names need not be prism-storage-<id>.
    volume = _nfs_volume(
        id="storage-562d1887",
        pvcName="prism-storage-storage-955fe625",
        pvName="prism-storage-storage-955fe625",
    )
    namespace = "lens-deploy-01"
    pv = storage_service._satellite_pv_manifest(volume, namespace=namespace)
    pvc = storage_service._satellite_pvc_manifest(volume, namespace=namespace)

    assert pvc["metadata"]["name"] == "prism-storage-storage-955fe625"
    assert pv["metadata"]["name"] == "prism-storage-storage-955fe625-mnt-lens-deploy-01"
    assert pv["spec"]["claimRef"] == {"namespace": namespace, "name": "prism-storage-storage-955fe625"}
    assert pvc["spec"]["volumeName"] == pv["metadata"]["name"]
    assert storage_service._pvc_name(volume) == "prism-storage-storage-955fe625"
    assert storage_service._pv_name(volume) == "prism-storage-storage-955fe625"


@pytest.mark.asyncio
async def test_ensure_mount_in_namespace_uses_adopted_names_for_the_satellite(monkeypatch):
    runner = FakeRunner(ok=True)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda cluster_id: runner)
    monkeypatch.setattr(storage_service, "_home_pv_source_matches", _home_source_matches)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    applied: list[list[dict]] = []

    async def _capture(manifests, *, cluster_id):
        applied.append(manifests)

    monkeypatch.setattr(storage_service, "_kubectl_apply_list", _capture)
    volume = _nfs_volume(
        id="storage-562d1887",
        pvcName="prism-storage-storage-955fe625",
        pvName="prism-storage-storage-955fe625",
    )

    result = await storage_service.ensure_mount_in_namespace(volume, namespace="lens-deploy-01", cluster_id="cluster-1")

    assert result == "prism-storage-storage-955fe625"
    assert len(applied) == 1
    pv, pvc = applied[0]
    assert pvc["metadata"]["name"] == "prism-storage-storage-955fe625"
    assert pv["metadata"]["name"] == "prism-storage-storage-955fe625-mnt-lens-deploy-01"
    assert pv["spec"]["claimRef"]["name"] == "prism-storage-storage-955fe625"


@pytest.mark.asyncio
async def test_sync_planned_storage_registers_an_adopted_volume_without_writes(monkeypatch, tmp_path):
    from llm_d_lens.cluster import registry
    from llm_d_lens.cluster.plan import normalize_plan
    from llm_d_lens.storage.store import StorageVolumeStore

    cluster = registry.create_cluster("adopt-sync-1", "", "kubeconfig: {}", draft=True)
    cluster_id = cluster.id
    store = StorageVolumeStore(tmp_path)
    plan = normalize_plan(
        {
            "lensNamespace": f"lens-system-{cluster_id}",
            "gateway": {"provider": "istio", "name": "lens-gateway"},
            "accelerators": [],
            "storage": {
                "kind": "local-disk",
                "namespaceMode": "existing",
                "capacity": "50Gi",
                "accessMode": "ReadWriteMany",
                "purposes": ["model-cache"],
                "adoptExisting": {
                    "pvcName": "prism-storage-storage-07754e68",
                    "pvName": "prism-storage-storage-07754e68",
                    "ownerId": "storage-07754e68",
                    "capacity": "50Gi",
                    "accessMode": "ReadWriteMany",
                },
            },
            "hfTokenSecret": {"tokenSource": "existing-secret:shared-hf-token", "secretNamespace": "lens-edit"},
            "modelCache": {
                "enabled": True,
                "entryId": "mc-adopt-1",
                "repoId": "org/model",
                "revision": "main",
                "storageVolumeRef": "lens-models",
            },
            "stack": {"lwsEnabled": False, "crdsEnabled": False, "imagePrepullEnabled": False},
            "runtime": {"inotifyEnabled": False},
            "monitoring": {"mode": "existing", "prometheusUrl": "http://10.0.0.5:9090"},
        },
        cluster_id=cluster_id,
    )

    synced = await storage_service.sync_planned_storage_for_cluster(cluster_id, plan, store=store)

    assert synced is not None
    assert synced.pvc_name == "prism-storage-storage-07754e68"
    assert synced.pv_name == "prism-storage-storage-07754e68"
    assert synced.local_disk is None
    assert synced.capacity == "50Gi"
    assert storage_service._storage_owner_aliases(cluster_id, synced.id) == ["storage-07754e68"]


@pytest.mark.asyncio
async def test_cross_namespace_mount_of_an_unreadable_adopted_volume_asks_an_administrator(monkeypatch):
    volume = _local_disk_volume(
        id="storage-adopt-unknown",
        pvcName="prism-storage-storage-07754e68",
        pvName="prism-storage-storage-07754e68",
        localDisk=None,
        status=StorageVolumeStatus.READY,
    )
    runner = _SatelliteRunner(pvc=None)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="source.*unknown"):
        await storage_service.ensure_mount_in_namespace(volume, namespace="lens-deploy-01", cluster_id="cluster-1")


def _adopted_unknown_source_volume(**overrides) -> StorageVolume:
    defaults = {
        "id": "storage-adopt-unknown",
        "pvcName": "prism-storage-storage-07754e68",
        "pvName": "prism-storage-storage-07754e68",
        "localDisk": None,
        "status": StorageVolumeStatus.READY,
    }
    defaults.update(overrides)
    return _local_disk_volume(**defaults)


class _SatelliteRunner:
    def __init__(self, *, pvc: dict | None) -> None:
        self.pvc = pvc
        self.calls: list[list[str]] = []

    async def run(self, argv, **kwargs):
        cmd = [str(item) for item in argv]
        self.calls.append(cmd)
        if cmd[:3] == ["kubectl", "get", "pvc"]:
            if self.pvc is None:
                return FakeResult(0, stdout="")
            return FakeResult(0, stdout=json.dumps(self.pvc))
        if cmd[:3] == ["kubectl", "get", "pv"]:
            return FakeResult(1, stderr="Forbidden")
        return FakeResult(0, stdout="")

    @property
    def applied(self) -> bool:
        return any(cmd[:2] == ["kubectl", "apply"] for cmd in self.calls)


def _bound_satellite(volume: StorageVolume) -> dict:
    return {
        "metadata": {
            "name": volume.pvc_name,
            "namespace": "lens-deploy-01",
            "labels": {"prism.ai/storage-volume-id": volume.id},
        },
        "spec": {"volumeName": "prism-storage-storage-07754e68-mnt-lens-deploy-01"},
        "status": {"phase": "Bound"},
    }


@pytest.mark.asyncio
async def test_satellite_status_accepts_a_bound_satellite_for_an_unknown_source():
    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=_bound_satellite(volume))

    status = await storage_service.satellite_storage_status(
        volume, namespace="lens-deploy-01", cluster_id="cluster-1", runner=runner
    )

    assert status["pvcBound"] is True
    assert status["pvcForbidden"] is False
    assert status["reason"] is None
    assert status["sourceUnknown"] is True


@pytest.mark.asyncio
async def test_satellite_status_reports_unknown_source_without_raising():
    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=None)

    status = await storage_service.satellite_storage_status(
        volume, namespace="lens-deploy-01", cluster_id="cluster-1", runner=runner
    )

    assert status["pvcBound"] is False
    assert status["sourceUnknown"] is True
    assert "source" in (status["reason"] or "")
    assert "unknown" in (status["reason"] or "")


@pytest.mark.asyncio
async def test_ensure_mount_accepts_a_bound_satellite_without_the_pv_source(monkeypatch):
    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=_bound_satellite(volume))

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)

    result = await storage_service.ensure_mount_in_namespace(volume, namespace="lens-deploy-01", cluster_id="cluster-1")

    assert result == "prism-storage-storage-07754e68"
    assert runner.applied is False


@pytest.mark.asyncio
async def test_ensure_mount_reports_a_clear_error_when_the_source_is_unknown(monkeypatch):
    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=None)

    async def _no_op_namespace(namespace, *, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "_ensure_namespace", _no_op_namespace)
    monkeypatch.setattr(storage_service, "scoped_runner", lambda _cid: runner)

    with pytest.raises(storage_service.StorageVolumeProvisionError, match="source.*unknown"):
        await storage_service.ensure_mount_in_namespace(volume, namespace="lens-deploy-01", cluster_id="cluster-1")
    assert runner.applied is False


def test_user_supplied_source_flows_into_the_satellite_manifest():
    volume = _adopted_unknown_source_volume(
        localDisk=LocalDiskSpec(hostPath="/mnt/data/huggingface-cache"),
    )

    manifest = storage_service._satellite_pv_manifest(volume, namespace="lens-deploy-01")

    assert manifest["spec"]["hostPath"] == {
        "path": "/mnt/data/huggingface-cache",
        "type": "DirectoryOrCreate",
    }
    assert manifest["metadata"]["name"] == "prism-storage-storage-07754e68-mnt-lens-deploy-01"


@pytest.mark.asyncio
async def test_resolve_satellite_storage_accepts_a_bound_satellite_and_skips_manifests(monkeypatch):
    from llm_d_lens.deploy import capabilities as caps

    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=_bound_satellite(volume))

    async def _get_ready(_volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(storage_service, "get_ready_volume", _get_ready)

    status = await caps._resolve_satellite_storage("cluster-1", volume.id, "lens-deploy-01", runner=runner)

    assert status is not None
    assert status["pvcBound"] is True
    assert status["sourceUnknown"] is True
    assert status["pvManifest"] is None
    assert status["pvcManifest"] is None
    assert status["reason"] is None


@pytest.mark.asyncio
async def test_resolve_satellite_storage_reports_an_unknown_source_without_manifests(monkeypatch):
    from llm_d_lens.deploy import capabilities as caps

    volume = _adopted_unknown_source_volume()
    runner = _SatelliteRunner(pvc=None)

    async def _get_ready(_volume_id, *, cluster_id=None):
        return volume

    monkeypatch.setattr(storage_service, "get_ready_volume", _get_ready)

    status = await caps._resolve_satellite_storage("cluster-1", volume.id, "lens-deploy-01", runner=runner)

    assert status is not None
    assert status["pvcBound"] is False
    assert status["sourceUnknown"] is True
    assert status["pvManifest"] is None
    assert status["pvcManifest"] is None
    assert "unknown" in (status["reason"] or "")


@pytest.mark.asyncio
async def test_storage_objects_removed_requires_the_pv_metric_before_accepting_an_unreadable_pv(monkeypatch):
    volume = _local_disk_volume(pvName="prism-storage-abc", pvcName="prism-storage-abc")

    async def pvc_gone_pv_forbidden(_cluster_id, _volume):
        return None, False, None, True

    monkeypatch.setattr(storage_service, "_probe_k8s_pvc_and_pv", pvc_gone_pv_forbidden)

    async def no_pv_metric(*_args, **_kwargs):
        return True, True, {}, set(), False

    monkeypatch.setattr(storage_service, "_probe_prometheus_storage_statuses", no_pv_metric)

    assert await storage_service.storage_objects_removed(volume) is False

    async def pv_metric_served(*_args, **_kwargs):
        return True, True, {}, set(), True

    monkeypatch.setattr(storage_service, "_probe_prometheus_storage_statuses", pv_metric_served)

    assert await storage_service.storage_objects_removed(volume) is True


@pytest.mark.asyncio
async def test_satellite_readiness_caches_falls_back_and_accepts_owner_aliases(monkeypatch):
    volume = _local_disk_volume(
        id="storage-ready1",
        pvcName="prism-storage-storage-ready1",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    monkeypatch.setattr(
        storage_service,
        "pool_namespaces_for_cluster",
        lambda _cluster_id: ["lens-deploy-01", "lens-deploy-02"],
    )
    monkeypatch.setattr(
        storage_service,
        "_storage_owner_aliases",
        lambda _cluster_id, _volume_id: ["storage-prior"],
    )
    calls: list[tuple[str | None, bool]] = []

    async def fake_list(resource, *, cluster_id, namespace=None, selector=None, all_namespaces=False):
        calls.append((namespace, all_namespaces))
        if all_namespaces:
            raise storage_service.StoragePermissionError("forbidden")
        return [
            {
                "metadata": {
                    "name": "prism-storage-storage-ready1",
                    "namespace": namespace,
                    "labels": {"prism.ai/storage-volume-id": "storage-prior"},
                },
                "status": {"phase": "Bound"},
            }
        ]

    monkeypatch.setattr(storage_service, "_list_cluster_resources_strict", fake_list)
    storage_service.invalidate_satellite_readiness_cache()

    first = await storage_service.satellite_readiness([volume])

    assert first[volume.id] == {"ready": 2, "total": 2}
    assert (None, True) in calls  # cluster-wide attempt, then the per-namespace fallback
    assert ("lens-deploy-01", False) in calls

    before = len(calls)
    cached = await storage_service.satellite_readiness([volume])
    assert cached == first
    assert len(calls) == before  # short-TTL cache

    storage_service.invalidate_satellite_readiness_cache(volume.cluster_id)
    refreshed = await storage_service.satellite_readiness([volume])
    assert refreshed == first
    assert len(calls) > before


def test_satellite_owner_aliases_never_accept_another_live_volume_id(tmp_path, monkeypatch):
    store = StorageVolumeStore(tmp_path)
    volume = _local_disk_volume(
        id="storage-current",
        name="current-cache",
        pvcName="prism-storage-storage-current",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    other = _local_disk_volume(
        id="storage-other",
        name="other-cache",
        pvcName="prism-storage-storage-other",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    store.create(volume)
    store.create(other)
    monkeypatch.setattr(
        storage_service,
        "_storage_owner_aliases",
        lambda _cluster_id, _volume_id: ["storage-other", "storage-prior"],
    )

    accepted = storage_service._accepted_satellite_owner_ids(volume, store)

    assert accepted == {"storage-current", "storage-prior"}
    assert "storage-other" not in storage_service._accepted_owner_selector(volume, store)


def test_storage_create_script_precreates_satellites_in_pool_namespaces(monkeypatch):
    volume = _local_disk_volume(
        id="storage-sat1",
        pvcName="prism-storage-storage-sat1",
        capacity="50Gi",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    monkeypatch.setattr(
        "llm_d_lens.deploy.namespace_pool.standard_pool_namespaces",
        lambda _cluster_id: ["lens-deploy-01", "lens-deploy-02"],
    )

    script = storage_service.render_storage_create_script(volume)

    assert "LENS_STORAGE_SATELLITES_" in script
    assert "prism-storage-storage-sat1-mnt-lens-deploy-01" in script
    assert "prism-storage-storage-sat1-mnt-lens-deploy-02" in script
    assert '"namespace": "lens-deploy-01"' in script
    assert '"namespace": "lens-deploy-02"' in script
    # A Released satellite PV is reset before the apply, reusing the deploy
    # bootstrap recovery and never touching a non-Lens PV.
    assert 'kubectl patch pv "$PV_NAME" --type=merge -p \'{"spec":{"claimRef":null}}\'' in script
    assert "ACCEPTED_STORAGE_VOLUME_IDS=" in script
    assert 'TARGET_NAMESPACE="$SATELLITE_NS"' in script


def test_satellite_manifests_skip_an_unknown_source():
    volume = _local_disk_volume(
        id="storage-adopt-sat",
        pvcName="prism-storage-storage-adopt-sat",
        localDisk=None,
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )

    assert storage_service.satellite_manifests_for_namespaces(volume, ["lens-deploy-01"]) == []


@pytest.mark.asyncio
async def test_precreate_satellites_skips_an_unknown_source_with_a_warning(monkeypatch, caplog):
    volume = _local_disk_volume(
        id="storage-adopt-sat2",
        pvcName="prism-storage-storage-adopt-sat2",
        localDisk=None,
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )

    async def boom(*_args, **_kwargs):
        raise AssertionError("must not apply satellites without a source")

    monkeypatch.setattr(storage_service, "_kubectl_apply_list", boom)

    with caplog.at_level("WARNING"):
        applied = await storage_service.precreate_satellites(volume, cluster_id="cluster-1")

    assert applied == []
    assert "source is unknown" in caplog.text


@pytest.mark.asyncio
async def test_precreate_satellites_applies_every_pool_namespace(monkeypatch):
    volume = _local_disk_volume(
        id="storage-sat2",
        pvcName="prism-storage-storage-sat2",
        capacity="50Gi",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    monkeypatch.setattr(
        storage_service,
        "pool_namespaces_for_cluster",
        lambda _cluster_id: ["lens-deploy-01", "lens-deploy-02"],
    )
    applied_manifests: list[dict] = []

    async def fake_apply(manifests, *, cluster_id):
        assert cluster_id == "cluster-1"
        applied_manifests.extend(manifests)

    async def _not_bound(_volume, *, namespace, cluster_id, runner=None):
        return False

    monkeypatch.setattr(storage_service, "_satellite_pvc_bound_to_expected_pv", _not_bound)

    async def _already_bound(_volume, *, namespace, cluster_id):
        return None

    monkeypatch.setattr(storage_service, "reconcile_satellite_volume", _already_bound)
    monkeypatch.setattr(storage_service, "_kubectl_apply_list", fake_apply)

    applied = await storage_service.precreate_satellites(volume, cluster_id="cluster-1")

    assert applied == ["lens-deploy-01", "lens-deploy-02"]
    names = {manifest["metadata"]["name"] for manifest in applied_manifests}
    assert "prism-storage-storage-sat2-mnt-lens-deploy-01" in names
    assert "prism-storage-storage-sat2-mnt-lens-deploy-02" in names


@pytest.mark.asyncio
async def test_precreate_satellites_skips_an_already_bound_namespace(monkeypatch):
    volume = _local_disk_volume(
        id="storage-sat-bound",
        pvcName="prism-storage-storage-sat-bound",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    monkeypatch.setattr(
        storage_service,
        "pool_namespaces_for_cluster",
        lambda _cluster_id: ["lens-deploy-01", "lens-deploy-02"],
    )
    reconciled: list[str] = []
    applied: list[str] = []

    async def fake_bound(_volume, *, namespace, cluster_id, runner=None):
        return namespace == "lens-deploy-01"

    async def fake_reconcile(_volume, *, namespace, cluster_id):
        reconciled.append(namespace)

    async def fake_apply(_manifests, *, cluster_id):
        applied.append(cluster_id)

    monkeypatch.setattr(storage_service, "_satellite_pvc_bound_to_expected_pv", fake_bound)
    monkeypatch.setattr(storage_service, "reconcile_satellite_volume", fake_reconcile)
    monkeypatch.setattr(storage_service, "_kubectl_apply_list", fake_apply)

    result = await storage_service.precreate_satellites(volume, cluster_id="cluster-1")

    assert result == ["lens-deploy-02"]
    assert reconciled == ["lens-deploy-02"]
    assert applied == ["cluster-1"]


@pytest.mark.asyncio
async def test_precreate_satellites_summarizes_forbidden_cluster_pv_reads(monkeypatch, caplog):
    volume = _local_disk_volume(
        id="storage-sat-forbidden",
        pvcName="prism-storage-storage-sat-forbidden",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    monkeypatch.setattr(
        storage_service,
        "pool_namespaces_for_cluster",
        lambda _cluster_id: ["lens-deploy-01", "lens-deploy-02"],
    )

    async def fake_bound(_volume, *, namespace, cluster_id, runner=None):
        return False

    async def forbidden(_volume, *, namespace, cluster_id):
        raise storage_service.StoragePermissionError("persistentvolumes is forbidden")

    monkeypatch.setattr(storage_service, "_satellite_pvc_bound_to_expected_pv", fake_bound)
    monkeypatch.setattr(storage_service, "reconcile_satellite_volume", forbidden)

    with caplog.at_level("WARNING"):
        applied = await storage_service.precreate_satellites(volume, cluster_id="cluster-1")

    assert applied == []
    assert caplog.text.count("Skipped satellite pre-creation") == 1
    assert "Could not pre-create satellites in lens-deploy-01" not in caplog.text
    assert "Could not pre-create satellites in lens-deploy-02" not in caplog.text


@pytest.mark.asyncio
async def test_precreate_satellites_recovers_a_released_pv_before_apply(monkeypatch):
    """Lens reuses the deploy bootstrap reset so a Released satellite PV can bind."""
    volume = _local_disk_volume(
        id="storage-sat-reset",
        pvcName="prism-storage-storage-sat-reset",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )
    calls: list[tuple[str, str]] = []

    async def fake_reconcile(_volume, *, namespace, cluster_id):
        assert cluster_id == "cluster-1"
        calls.append(("reconcile", namespace))

    async def fake_apply(manifests, *, cluster_id):
        calls.append(("apply", cluster_id))

    async def _not_bound(_volume, *, namespace, cluster_id, runner=None):
        return False

    monkeypatch.setattr(storage_service, "_satellite_pvc_bound_to_expected_pv", _not_bound)
    monkeypatch.setattr(storage_service, "reconcile_satellite_volume", fake_reconcile)
    monkeypatch.setattr(storage_service, "_kubectl_apply_list", fake_apply)
    monkeypatch.setattr(
        storage_service,
        "satellite_manifests_for_namespaces",
        lambda _volume, _namespaces, cluster_id=None: [{"kind": "PersistentVolume", "metadata": {"name": "pv"}}],
    )

    applied = await storage_service.precreate_satellites(volume, cluster_id="cluster-1", namespaces=["lens-deploy-01"])

    assert applied == ["lens-deploy-01"]
    assert calls == [("reconcile", "lens-deploy-01"), ("apply", "cluster-1")]


def test_storage_cleanup_script_deletes_satellites_by_ownership():
    volume = _local_disk_volume(
        id="storage-clean-sat",
        pvcName="prism-storage-storage-clean-sat",
        capacity="50Gi",
        purposes=[StorageVolumePurpose.MODEL_CACHE],
    )

    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=True)

    assert "kubectl delete pvc --all-namespaces" in script
    assert 'kubectl delete pv --ignore-not-found=true -l "$OWNER_SELECTOR"' in script
    assert 'OWNER_SELECTOR="prism.ai/storage-volume-id in (' in script
    assert "ACCEPTED_OWNER_IDS=" in script


def test_storage_cleanup_script_lists_only_owned_model_paths_per_node(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelCacheOrigin,
        ModelSource,
        ModelSourceKind,
        NodeDownloadStatus,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.storage import store as storage_store

    monkeypatch.setattr(storage_store, "default_store", lambda: SimpleNamespace(list=lambda: []))
    volume = _local_disk_volume(id="storage-owned-script")
    entries = [
        ("org/owned", "hub/models--org--owned", ModelCacheOrigin.DOWNLOADED, "node-1"),
        ("org/imported", "hub/models--org--imported", ModelCacheOrigin.IMPORTED, "node-1"),
        ("org/legacy", "hub/models--org--legacy", ModelCacheOrigin.UNKNOWN, "node-1"),
    ]
    created = []
    for repo_id, cache_path, origin, node in entries:
        created.append(
            default_mc_store().create(
                ModelCacheEntry(
                    clusterId="cluster-1",
                    storageVolumeId=volume.id,
                    source=ModelSource(
                        kind=ModelSourceKind.HUGGINGFACE,
                        huggingface=HuggingFaceSource(repoId=repo_id),
                    ),
                    cachePath=cache_path,
                    status=ModelCacheEntryStatus.READY,
                    origin=origin,
                    nodeProgress=[NodeDownloadStatus(node=node, status="ready")],
                )
            )
        )

    from llm_d_lens.model_cache.service import file_cleanup_targets

    assert file_cleanup_targets(volume) == {"node-1": ["hub/models--org--owned"]}
    script = storage_service.render_storage_cleanup_script(volume, keep_model_files=False)

    assert "/mnt/models/hub/models--org--owned" in script
    assert "/mnt/models/hub/models--org--imported" not in script
    assert "/mnt/models/hub/models--org--legacy" not in script
    assert '"kubernetes.io/hostname": "node-1"' in script
    for entry in created:
        default_mc_store().delete(entry.id)


def test_storage_cleanup_script_skips_a_path_shared_with_another_live_volume(monkeypatch):
    from llm_d_lens.model_cache.contracts import (
        HuggingFaceSource,
        ModelCacheEntry,
        ModelCacheEntryStatus,
        ModelCacheOrigin,
        ModelSource,
        ModelSourceKind,
        NodeDownloadStatus,
    )
    from llm_d_lens.model_cache.store import default_store as default_mc_store
    from llm_d_lens.storage.store import default_store as default_storage_store

    target = _local_disk_volume(id="storage-shared-target")
    other = _local_disk_volume(id="storage-shared-other")
    default_storage_store().create(other)
    shared_path = "hub/models--org--shared"
    for volume in (target, other):
        default_mc_store().create(
            ModelCacheEntry(
                clusterId="cluster-1",
                storageVolumeId=volume.id,
                source=ModelSource(
                    kind=ModelSourceKind.HUGGINGFACE,
                    huggingface=HuggingFaceSource(repoId="org/shared"),
                ),
                cachePath=shared_path,
                status=ModelCacheEntryStatus.READY,
                origin=ModelCacheOrigin.DOWNLOADED,
                nodeProgress=[NodeDownloadStatus(node="node-1", status="ready")],
            )
        )

    script = storage_service.render_storage_cleanup_script(target, keep_model_files=False)

    assert f"/mnt/models/{shared_path}" not in script
    assert "lens-storage-cleanup-" not in script
    default_storage_store().delete(other.id)


def test_planned_model_cache_entry_for_adopted_storage_is_imported():
    from types import SimpleNamespace

    from llm_d_lens.model_cache.contracts import ModelCacheOrigin
    from llm_d_lens.model_cache.store import default_store as default_mc_store

    volume = _local_disk_volume(id="storage-adopted-plan", knownNodes=["node-1"])
    plan = SimpleNamespace(
        model_cache=SimpleNamespace(
            enabled=True,
            repo_id="org/adopted",
            entry_id="model-cache-adopted-plan",
            revision="main",
        ),
        storage=SimpleNamespace(adopt_existing=SimpleNamespace(pvc_name="retained-pvc")),
        hf_token_secret=SimpleNamespace(secret_name="", secret_namespace="", token_source=None),
    )

    storage_service._ensure_planned_model_cache_entry(plan, cluster_id="cluster-1", volume=volume)

    entry = default_mc_store().get("model-cache-adopted-plan")
    assert entry is not None
    assert entry.origin == ModelCacheOrigin.IMPORTED
    default_mc_store().delete(entry.id)
