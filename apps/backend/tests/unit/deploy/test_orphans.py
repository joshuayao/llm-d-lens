"""Orphan pool-namespace scan/cleanup and two-phase deployment cleanup: pool namespaces are never deleted."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from llm_d_lens.deploy import namespace_pool as pool
from llm_d_lens.deploy import orphans

from .test_namespace_pool import CLUSTER, INSTANCE, FakeCluster, _object

OURS = f"{INSTANCE}/{CLUSTER}/draft-1"
FOREIGN = "other-instance/other-cluster/draft-9"


class _Store:
    def __init__(self, namespaces: list[str]) -> None:
        self._namespaces = namespaces

    def list_executions(self):
        return [SimpleNamespace(namespace=name) for name in self._namespaces]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.db.dao.cluster import ClusterDao

    monkeypatch.setenv(pool.INSTANCE_ID_ENV, INSTANCE)
    monkeypatch.setattr(cluster_registry, "get_cluster", lambda _cid: None)
    monkeypatch.setattr(cluster_registry, "cluster_kubeconfig_namespace", lambda _cid: "lens-edit")
    monkeypatch.setattr(pool, "pool_managed", lambda _cid: True)
    cluster_dao = ClusterDao()
    monkeypatch.setattr(cluster_dao, "_new_cluster_id", lambda _: CLUSTER)
    cluster_dao.create(CLUSTER, "", "")


def _cluster() -> FakeCluster:
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _object("Deployment", "tracked"))
    cluster.add("lens-deploy-02", _object("Deployment", "orphan"))
    cluster.put_lease("lens-deploy-02", OURS, state="occupied")
    cluster.add("lens-deploy-03", _object("Deployment", "other-lens"))
    cluster.put_lease("lens-deploy-03", FOREIGN, state="occupied")
    cluster.add("lens-deploy-04")  # empty pool namespace
    cluster.add("lens-deploy-05", _object("Service", "no-lease"))
    cluster.add("team-ns", _object("Deployment", "unrelated"))
    return cluster


@pytest.mark.asyncio
async def test_scan_lists_only_untracked_non_empty_pool_namespaces_of_this_lens(monkeypatch):
    cluster = _cluster()
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    result = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store(["lens-deploy-01"]))

    assert [orphan.name for orphan in result] == ["lens-deploy-02", "lens-deploy-05"]


@pytest.mark.asyncio
async def test_scan_excludes_engine_namespaces(monkeypatch):
    cluster = _cluster()
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    async def _engines(_cid, names, *, stop_on_failure=False):
        return {"lens-deploy-05"} & names, {}

    monkeypatch.setattr(orphans, "_engine_instance_namespaces", _engines)
    result = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))
    assert [orphan.name for orphan in result] == ["lens-deploy-01", "lens-deploy-02"]


@pytest.mark.asyncio
async def test_scan_without_cluster_wide_namespace_list_uses_known_pool_names(monkeypatch):
    cluster = _cluster()
    cluster.list_namespaces = False
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    result = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store(["lens-deploy-01"]))

    assert [orphan.name for orphan in result] == ["lens-deploy-02", "lens-deploy-05"]


@pytest.mark.asyncio
async def test_scan_skips_cached_pending_and_missing_pool_namespaces(monkeypatch):
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    cluster = _cluster()
    cluster.list_namespaces = False
    cluster.add("lens-deploy-19", _object("Deployment", "pending-authorization"))
    cluster.add("lens-deploy-25", _object("Deployment", "cached-missing"))
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-19",
            number=19,
            state=PoolNamespaceState.PENDING_AUTHORIZATION,
            exists=True,
        )
    )
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-25",
            number=25,
            state=PoolNamespaceState.AVAILABLE,
            exists=False,
        )
    )
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    result = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store(["lens-deploy-01"]))

    assert [orphan.name for orphan in result] == ["lens-deploy-02", "lens-deploy-05"]


@pytest.mark.asyncio
async def test_scan_skips_one_unauthorized_pool_namespace_when_others_are_readable(monkeypatch):
    cluster = FakeCluster(admin=False, accessible={"lens-deploy-02"}, list_namespaces=False)
    cluster.add("lens-deploy-02", _object("Deployment", "orphan"))
    cluster.add("lens-deploy-05", _object("Deployment", "unreadable"))
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    result = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))

    assert [orphan.name for orphan in result] == ["lens-deploy-02"]


@pytest.mark.asyncio
async def test_scan_reports_generic_namespace_errors_not_permission_denied(monkeypatch):
    cluster = _cluster()
    cluster.list_namespaces = False
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)
    real_read_lease = pool.read_lease

    async def flaky_read_lease(runner, namespace):
        if namespace == "lens-deploy-05":
            raise pool.NamespacePoolError("lease read timed out")
        return await real_read_lease(runner, namespace)

    monkeypatch.setattr(pool, "read_lease", flaky_read_lease)

    with pytest.raises(orphans.OrphanCleanupError) as exc:
        await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))
    assert not isinstance(exc.value, orphans.OrphanScanPermissionDeniedError)
    assert "timed out" in str(exc.value)


@pytest.mark.asyncio
async def test_scan_surfaces_403_and_401(monkeypatch):
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError

    class _Denied:
        def __init__(self, stderr):
            self.stderr = stderr

        async def run(self, argv, **_kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr=self.stderr)

    monkeypatch.setattr(
        orphans, "scoped_runner", lambda _cid: _Denied('namespaces is forbidden: cannot list "namespaces"')
    )
    with pytest.raises(orphans.OrphanScanPermissionDeniedError, match="forbidden"):
        await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))
    monkeypatch.setattr(
        orphans, "scoped_runner", lambda _cid: _Denied("You must be logged in to the server (Unauthorized)")
    )
    with pytest.raises(DeploymentClusterAuthError):
        await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))


@pytest.mark.asyncio
async def test_clean_removes_resources_and_own_lease_but_never_the_namespace(monkeypatch):
    cluster = _cluster()
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    cleaned, failed = await orphans.clean_orphan_namespaces(
        CLUSTER,
        ["lens-deploy-02", "lens-deploy-01", "lens-deploy-03", "team-ns", "lens-deploy-02"],
        store=_Store(["lens-deploy-01"]),
    )

    assert cleaned == ["lens-deploy-02"]
    assert failed == [
        {"name": "lens-deploy-01", "error": "namespace is still tracked by a Lens deployment"},
        {"name": "lens-deploy-03", "error": "namespace is claimed by another Lens installation"},
        {"name": "team-ns", "error": "namespace is outside the deployment namespace pool"},
    ]
    assert "lens-deploy-02" in cluster.namespaces
    assert cluster.lease("lens-deploy-02") is None
    assert {o["kind"] for o in cluster.namespaces["lens-deploy-02"]} == {"ServiceAccount", "ConfigMap"}
    assert cluster.lease("lens-deploy-03")["spec"]["holderIdentity"] == FOREIGN
    assert not any(argv[1:3] == ["delete", "namespace"] for argv in cluster.calls)


@pytest.mark.asyncio
async def test_clean_refuses_engine_namespace_and_unverifiable_engine_check(monkeypatch):
    cluster = _cluster()
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    async def _engines(_cid, names, *, stop_on_failure=False):
        return {"lens-deploy-02"} & names, {"lens-deploy-05": "forbidden"}

    monkeypatch.setattr(orphans, "_engine_instance_namespaces", _engines)
    cleaned, failed = await orphans.clean_orphan_namespaces(
        CLUSTER, ["lens-deploy-02", "lens-deploy-05"], store=_Store([])
    )
    assert cleaned == []
    assert failed == [
        {"name": "lens-deploy-02", "error": "namespace holds a Lens engine instance"},
        {"name": "lens-deploy-05", "error": "could not check for Lens engine instances: forbidden"},
    ]


@pytest.mark.asyncio
async def test_two_phase_cleanup_refuses_protected_and_non_pool_namespaces(monkeypatch):
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setattr(
        cluster_registry,
        "get_cluster",
        lambda _cid: SimpleNamespace(hf_token_secret_namespace="custom-hf-ns", gateway_namespace="custom-gw"),  # noqa: S106
    )
    for bad_ns in (
        "default",
        "kube-system",
        "lens-edit",
        "custom-hf-ns",
        "custom-gw",
        "other-ns",
        "lens-deploy-",
        "llmd-x",
    ):
        assert not orphans.is_deletable_deployment_namespace(bad_ns, cluster_id=CLUSTER)
        with pytest.raises(orphans.OrphanCleanupError, match="protected or non-prefixed"):
            await orphans.cleanup_in_namespace_resources(CLUSTER, bad_ns)
    assert orphans.is_deletable_deployment_namespace("lens-deploy-07", cluster_id=CLUSTER)


@pytest.mark.asyncio
async def test_two_phase_cleanup_keeps_pool_namespace_and_verifies_by_contents():
    namespace = "lens-deploy-06"
    cluster = FakeCluster(admin=True)
    cluster.add(namespace, _object("Deployment", "model"), _object("Service", "model"))
    cluster.add("lens-edit")

    handoff = await orphans.prepare_deployment_cleanup_handoff(
        execution_id="exec-1", cluster_id=CLUSTER, namespace=namespace, runner=cluster
    )

    assert handoff["phase1Completed"] is True
    assert "deployment.apps" in handoff["deletedInNamespace"]
    admin = handoff["adminCleanup"]
    script = admin["script"]
    assert f"kubectl delete namespace {namespace}" not in script
    assert f"llm-d-prism-epp-auth-delegator-{namespace}" not in script
    assert f"POOL_NAMESPACE={namespace}" in script
    assert [op["kind"] for op in admin["operations"]] == ["namespace-contents"]
    assert admin["marker"]["namespace"] == "lens-edit"

    pending = await orphans.verify_deployment_cleanup(
        execution_id="exec-1", cluster_id=CLUSTER, namespace=namespace, runner=cluster
    )
    # The handoff is still pending: empty namespace contents alone must not verify it.
    assert pending["verified"] is False
    assert pending["status"] == "pending_admin_cleanup"

    cluster.add(
        "lens-edit",
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": orphans.deployment_cleanup_marker_name("exec-1", namespace)},
            "data": {
                "status": "completed",
                "namespace": namespace,
                "executionId": "exec-1",
                "clusterId": CLUSTER,
                "cleanupDigest": admin["cleanupDigest"],
            },
        },
    )
    verified = await orphans.verify_deployment_cleanup(
        execution_id="exec-1",
        cluster_id=CLUSTER,
        namespace=namespace,
        cleanup_digest=admin["cleanupDigest"],
        runner=cluster,
    )
    assert verified["verified"] is True

    cluster.add(namespace, _object("Pod", "stuck"))
    pending = await orphans.verify_deployment_cleanup(
        execution_id="exec-1", cluster_id=CLUSTER, namespace=namespace, runner=cluster
    )
    assert pending["verified"] is False
    assert pending["remainingOperations"][0]["kind"] == "namespace-contents"


@pytest.mark.asyncio
async def test_pending_handoff_requires_marker_even_when_namespace_contents_are_gone():
    namespace = "lens-deploy-09"
    cluster = FakeCluster(admin=True)
    cluster.add(namespace)
    cluster.add("lens-edit")
    payload = orphans.render_deployment_cleanup_script(
        execution_id="exec-1", cluster_id=CLUSTER, namespace=namespace, operations=[], marker_namespace="lens-edit"
    )
    assert payload["cleanupDigest"]

    pending = await orphans.verify_deployment_cleanup(
        execution_id="exec-1",
        cluster_id=CLUSTER,
        namespace=namespace,
        cleanup_digest=payload["cleanupDigest"],
        runner=cluster,
    )
    assert pending["verified"] is False
    assert pending["status"] == "pending_admin_cleanup"
    assert pool._dao().get(CLUSTER, namespace) is None

    cluster.add(
        "lens-edit",
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": orphans.deployment_cleanup_marker_name("exec-1", namespace)},
            "data": {
                "status": "completed",
                "namespace": namespace,
                "executionId": "exec-1",
                "clusterId": CLUSTER,
                "cleanupDigest": payload["cleanupDigest"],
            },
        },
    )
    verified = await orphans.verify_deployment_cleanup(
        execution_id="exec-1",
        cluster_id=CLUSTER,
        namespace=namespace,
        cleanup_digest=payload["cleanupDigest"],
        runner=cluster,
    )
    assert verified["verified"] is True
    assert pool._dao().get(CLUSTER, namespace).state.value == "available"


@pytest.mark.asyncio
async def test_unreadable_namespace_cleanup_verifies_with_marker(monkeypatch):
    namespace = "lens-deploy-08"
    cluster = FakeCluster(admin=False, accessible={"lens-edit"})
    cluster.add(namespace, _object("Deployment", "model"))
    cluster.add("lens-edit")
    payload = orphans.render_deployment_cleanup_script(
        execution_id="exec-1", cluster_id=CLUSTER, namespace=namespace, operations=[], marker_namespace="lens-edit"
    )
    cluster.add(
        "lens-edit",
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": orphans.deployment_cleanup_marker_name("exec-1", namespace)},
            "data": {
                "status": "completed",
                "namespace": namespace,
                "executionId": "exec-1",
                "clusterId": CLUSTER,
                "cleanupDigest": payload["cleanupDigest"],
            },
        },
    )
    result = await orphans.verify_deployment_cleanup(
        execution_id="exec-1",
        cluster_id=CLUSTER,
        namespace=namespace,
        cleanup_digest=payload["cleanupDigest"],
        runner=cluster,
    )
    assert result["verified"] is True
    assert result["marker"]["verified"] is True


def test_cleanup_script_security_hardening():
    from llm_d_lens.deploy import capabilities as caps

    with pytest.raises(orphans.OrphanCleanupError):
        orphans.render_deployment_cleanup_script(
            execution_id="exec-1\nrm -rf /", cluster_id=CLUSTER, namespace="lens-deploy-01", operations=[]
        )
    with pytest.raises(orphans.OrphanCleanupError):
        orphans.render_deployment_cleanup_script(
            execution_id="exec-1",
            cluster_id=CLUSTER,
            namespace="lens-deploy-01",
            operations=[{"kind": "namespace", "name": "lens-deploy-01", "title": "Delete namespace"}],
        )
    with pytest.raises(orphans.OrphanCleanupError):
        orphans.render_deployment_cleanup_script(
            execution_id="exec-1",
            cluster_id=CLUSTER,
            namespace="lens-deploy-01",
            operations=[{"kind": "namespace-contents", "name": "lens-deploy-02", "title": "Other namespace"}],
        )
    with pytest.raises(caps.DeploymentCapabilityValidationError):
        orphans.render_deployment_cleanup_script(
            execution_id="exec-1",
            cluster_id=CLUSTER,
            namespace="lens-deploy-01",
            operations=[{"kind": "clusterrole", "name": "x", "title": "Delete HF_TOKEN secret"}],
        )
    payload = orphans.render_deployment_cleanup_script(
        execution_id="exec-1", cluster_id=CLUSTER, namespace="lens-deploy-01", operations=[]
    )
    assert "set -f\n" in payload["script"]
    assert payload["confirmRequired"] is True
    assert json.dumps(payload)


@pytest.mark.asyncio
async def test_delete_satellite_pv_deletes_lens_owned_pv_and_tolerates_forbidden() -> None:
    from llm_d_lens.infrastructure.process import CommandResult
    from llm_d_lens.storage.contracts import LocalDiskSpec, StorageVolume, StorageVolumeKind, StorageVolumeStatus
    from llm_d_lens.storage.service import _satellite_pv_name
    from llm_d_lens.storage.store import default_store

    volume = StorageVolume(
        id="storage-sat-del",
        clusterId=CLUSTER,
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="10Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-sat-del",
    )
    default_store().create(volume)
    pv_name = _satellite_pv_name(volume, namespace="lens-deploy-01")

    class Runner:
        def __init__(self, *, forbidden: bool = False) -> None:
            self.forbidden = forbidden
            self.calls: list[list[str]] = []

        async def run(self, argv, **_kwargs):
            self.calls.append([str(arg) for arg in argv])
            if self.forbidden:
                return CommandResult(
                    tuple(argv), 1, "", "Error from server (Forbidden): persistentvolumes is forbidden"
                )
            return CommandResult(tuple(argv), 0, "", "")

    allowed = Runner()
    result = await orphans.delete_satellite_pv(CLUSTER, "lens-deploy-01", volume.id, runner=allowed)
    assert result == {"deleted": True, "pvName": pv_name}
    assert allowed.calls == [["kubectl", "delete", "pv", pv_name, "--ignore-not-found=true"]]

    denied = Runner(forbidden=True)
    result = await orphans.delete_satellite_pv(CLUSTER, "lens-deploy-01", volume.id, runner=denied)
    assert result["deleted"] is False
    assert result["reason"] == "permission_denied"


def test_cluster_scoped_rbac_from_manifest_keeps_only_namespace_owned_objects():
    manifest = """
kind: ClusterRole
metadata: {name: optimized-baseline-lens-deploy-01-epp}
---
kind: ClusterRoleBinding
metadata: {name: optimized-baseline-lens-deploy-01-epp}
subjects: [{kind: ServiceAccount, name: optimized-baseline-epp, namespace: lens-deploy-01}]
---
kind: ClusterRole
metadata: {name: shared-metrics-reader}
---
kind: ClusterRoleBinding
metadata: {name: shared-metrics-reader}
subjects: [{kind: ServiceAccount, name: prometheus, namespace: monitoring}]
"""
    resources = orphans.cluster_scoped_rbac_from_manifest(manifest, "lens-deploy-01")
    assert resources == [
        {"kind": "clusterrole", "name": "optimized-baseline-lens-deploy-01-epp"},
        {"kind": "clusterrolebinding", "name": "optimized-baseline-lens-deploy-01-epp"},
    ]


@pytest.mark.asyncio
async def test_cleanup_namespace_cluster_rbac_removes_router_rbac_not_shared_bindings():
    from llm_d_lens.infrastructure.process import CommandResult

    chart_role = "optimized-baseline-lens-deploy-01-epp"
    crbs = [
        {
            "metadata": {"name": chart_role},
            "roleRef": {"kind": "ClusterRole", "name": chart_role},
            "subjects": [{"kind": "ServiceAccount", "name": "optimized-baseline-epp", "namespace": "lens-deploy-01"}],
        },
        {
            "metadata": {"name": "llm-d-prism-metrics-reader"},
            "roleRef": {"kind": "ClusterRole", "name": "llm-d-prism-metrics-reader"},
            "subjects": [{"kind": "ServiceAccount", "name": "prometheus", "namespace": "monitoring"}],
        },
        {
            "metadata": {"name": "another-deploy-lens-deploy-02-epp"},
            "roleRef": {"kind": "ClusterRole", "name": "another-deploy-lens-deploy-02-epp"},
            "subjects": [{"kind": "ServiceAccount", "name": "epp", "namespace": "lens-deploy-02"}],
        },
        {
            # Admin-created binding that merely names a ServiceAccount in the
            # released namespace: it carries none of this deployment's marks.
            "metadata": {"name": "admin-created-lens-deploy-01"},
            "roleRef": {"kind": "ClusterRole", "name": "admin"},
            "subjects": [{"kind": "ServiceAccount", "name": "admin-sa", "namespace": "lens-deploy-01"}],
        },
        {
            # A multi-namespace binding is never this deployment's object.
            "metadata": {"name": "multi-namespace-lens-deploy-01"},
            "roleRef": {"kind": "ClusterRole", "name": "view"},
            "subjects": [
                {"kind": "ServiceAccount", "name": "epp", "namespace": "lens-deploy-01"},
                {"kind": "ServiceAccount", "name": "epp", "namespace": "other-ns"},
            ],
        },
    ]

    class Runner:
        def __init__(self) -> None:
            self.deleted: list[tuple[str, str]] = []

        async def run(self, argv, **_kwargs):
            argv = [str(arg) for arg in argv]
            if argv[1:3] == ["get", "clusterrolebindings"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": crbs}), "")
            if argv[1:3] == ["get", "clusterroles"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[1:3] == ["delete", "clusterrolebinding"]:
                self.deleted.append(("clusterrolebinding", argv[3]))
                return CommandResult(tuple(argv), 0, "", "")
            if argv[1:3] == ["delete", "clusterrole"]:
                self.deleted.append(("clusterrole", argv[3]))
                return CommandResult(tuple(argv), 0, "", "")
            raise AssertionError(argv)

    runner = Runner()
    manifest = f"""
kind: ClusterRole
metadata: {{name: {chart_role}}}
---
kind: ClusterRoleBinding
metadata: {{name: {chart_role}}}
subjects: [{{kind: ServiceAccount, name: optimized-baseline-epp, namespace: lens-deploy-01}}]
"""
    result = await orphans.cleanup_namespace_cluster_rbac(runner, "lens-deploy-01", manifest=manifest)

    assert ("clusterrolebinding", chart_role) in runner.deleted
    assert ("clusterrole", chart_role) in runner.deleted
    assert ("clusterrolebinding", "llm-d-prism-metrics-reader") not in runner.deleted
    assert ("clusterrolebinding", "another-deploy-lens-deploy-02-epp") not in runner.deleted
    assert ("clusterrolebinding", "admin-created-lens-deploy-01") not in runner.deleted
    assert ("clusterrolebinding", "multi-namespace-lens-deploy-01") not in runner.deleted
    assert result["deleted"]


@pytest.mark.asyncio
async def test_cleanup_namespace_cluster_rbac_deletes_only_matching_helm_release():
    from llm_d_lens.infrastructure.process import CommandResult

    namespace = "lens-deploy-01"
    crbs = [
        {
            "metadata": {
                "name": "router-epp",
                "annotations": {
                    "meta.helm.sh/release-name": "optimized-baseline",
                    "meta.helm.sh/release-namespace": namespace,
                },
                "labels": {"app.kubernetes.io/managed-by": "Helm"},
            },
            "roleRef": {"kind": "ClusterRole", "name": "router-epp"},
            "subjects": [{"kind": "ServiceAccount", "name": "optimized-baseline-epp", "namespace": namespace}],
        },
        {
            "metadata": {
                "name": "other-release",
                "annotations": {
                    "meta.helm.sh/release-name": "another-release",
                    "meta.helm.sh/release-namespace": namespace,
                },
                "labels": {"app.kubernetes.io/managed-by": "Helm"},
            },
            "roleRef": {"kind": "ClusterRole", "name": "other-release"},
            "subjects": [{"kind": "ServiceAccount", "name": "other-epp", "namespace": namespace}],
        },
    ]

    class Runner:
        def __init__(self) -> None:
            self.deleted: list[tuple[str, str]] = []

        async def run(self, argv, **_kwargs):
            argv = [str(arg) for arg in argv]
            if argv[1:3] == ["get", "clusterrolebindings"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": crbs}), "")
            if argv[1:3] == ["get", "clusterroles"]:
                return CommandResult(tuple(argv), 0, json.dumps({"items": []}), "")
            if argv[1:3] in (["delete", "clusterrolebinding"], ["delete", "clusterrole"]):
                self.deleted.append((argv[2], argv[3]))
                return CommandResult(tuple(argv), 0, "", "")
            raise AssertionError(argv)

    runner = Runner()
    await orphans.cleanup_namespace_cluster_rbac(runner, namespace, helm_releases=["optimized-baseline"])
    assert ("clusterrolebinding", "router-epp") in runner.deleted
    assert ("clusterrolebinding", "other-release") not in runner.deleted


@pytest.mark.asyncio
async def test_cleanup_namespace_cluster_rbac_reports_permission_denied_without_deleting():
    from llm_d_lens.infrastructure.process import CommandResult

    class Runner:
        async def run(self, argv, **_kwargs):
            return CommandResult(tuple(argv), 1, "", "Error from server (Forbidden): clusterrolebindings is forbidden")

    result = await orphans.cleanup_namespace_cluster_rbac(Runner(), "lens-deploy-01")
    assert result["permission_denied"] is True
    assert result["deleted"] == []


@pytest.mark.asyncio
async def test_detect_cluster_cleanup_targets_includes_helm_router_rbac_from_manifest():
    manifest = """
kind: ClusterRole
metadata: {name: optimized-baseline-lens-deploy-07-epp}
---
kind: ClusterRoleBinding
metadata: {name: optimized-baseline-lens-deploy-07-epp}
subjects: [{kind: ServiceAccount, name: optimized-baseline-epp, namespace: lens-deploy-07}]
"""
    targets = await orphans.detect_cluster_cleanup_targets(
        CLUSTER, "lens-deploy-07", router_manifest=manifest, runner=FakeCluster(admin=True)
    )
    kinds = {(target["kind"], target["name"]) for target in targets}
    assert ("clusterrole", "optimized-baseline-lens-deploy-07-epp") in kinds
    assert ("clusterrolebinding", "optimized-baseline-lens-deploy-07-epp") in kinds


def test_cleanup_script_guards_clusterrole_against_referencing_bindings():
    import subprocess

    payload = orphans.render_deployment_cleanup_script(
        execution_id="exec-1",
        cluster_id=CLUSTER,
        namespace="lens-deploy-07",
        operations=[
            {
                "id": "cleanup.router_clusterrole_optimized-baseline-lens-deploy-07-epp",
                "title": "Delete ClusterRole optimized-baseline-lens-deploy-07-epp",
                "kind": "clusterrole",
                "name": "optimized-baseline-lens-deploy-07-epp",
            }
        ],
        marker_namespace="lens-edit",
    )
    assert "grep -qxF" in payload["script"]
    assert "if kubectl get clusterrolebindings" in payload["script"]
    subprocess.run(["bash", "-n"], input=payload["script"], text=True, check=True)


@pytest.mark.asyncio
async def test_scan_and_clean_scope_known_namespaces_by_cluster_id(monkeypatch):
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _object("Deployment", "other-cluster-tracked"))
    cluster.add("lens-deploy-02", _object("Deployment", "same-cluster-tracked"))
    cluster.add("lens-deploy-03", _object("Deployment", "legacy-no-cluster"))
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    class _ProvenanceStore:
        def list_executions(self):
            return [
                SimpleNamespace(namespace="lens-deploy-01", provenance={"cluster_server_id": "cluster-other"}),
                SimpleNamespace(namespace="lens-deploy-02", provenance={"cluster_server_id": CLUSTER}),
                SimpleNamespace(namespace="lens-deploy-03", provenance={}),
            ]

    store = _ProvenanceStore()
    found = await orphans.scan_orphan_namespaces(CLUSTER, store=store)
    assert [item.name for item in found] == ["lens-deploy-01"]

    cleaned, failed = await orphans.clean_orphan_namespaces(
        CLUSTER, ["lens-deploy-01", "lens-deploy-02", "lens-deploy-03"], store=store
    )
    assert cleaned == ["lens-deploy-01"]
    assert failed == [
        {"name": "lens-deploy-02", "error": "namespace is still tracked by a Lens deployment"},
        {"name": "lens-deploy-03", "error": "namespace is still tracked by a Lens deployment"},
    ]


@pytest.mark.asyncio
async def test_scan_and_clean_protect_unexpired_locked_lease_and_references(monkeypatch):
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _object("Deployment", "active-draft"))
    cluster.put_lease("lens-deploy-01", f"{INSTANCE}/{CLUSTER}/draft-active", state="locked")
    cluster.add("lens-deploy-02", _object("Deployment", "expired-draft"))
    cluster.put_lease(
        "lens-deploy-02",
        f"{INSTANCE}/{CLUSTER}/draft-expired",
        state="locked",
        renewed=datetime.now(UTC) - timedelta(hours=2),
    )
    cluster.add("lens-deploy-03", _object("Deployment", "model-service-ns"))
    cluster.add("lens-deploy-04", _object("Deployment", "deploy-ref-ns"))
    cluster.add("lens-deploy-05", _object("Deployment", "dao-occupied-ns"))
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-05",
            number=5,
            state=PoolNamespaceState.OCCUPIED,
            holder_draft_id="draft-dao",
            exists=True,
        )
    )
    cluster.add("lens-deploy-06", _object("Deployment", "foreign-cached-in-dao"))
    cluster.put_lease("lens-deploy-06", FOREIGN, state="occupied")
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-06",
            number=6,
            state=PoolNamespaceState.OCCUPIED,
            holder_draft_id=None,
            exists=True,
        )
    )
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)
    monkeypatch.setattr(
        pool,
        "model_service_reference",
        lambda _cid, ns: "model service member ms-1" if ns == "lens-deploy-03" else None,
    )
    monkeypatch.setattr(
        pool,
        "deployment_reference",
        lambda _cid, ns, **_kw: "deployment execution exec-9" if ns == "lens-deploy-04" else None,
    )

    # Admin cluster-list scan skips active locked Lease, references, active DAO entry, and foreign Lease.
    found_admin = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))
    assert [item.name for item in found_admin] == ["lens-deploy-02"]

    # Non-admin namespace-scoped scan enforces the exact same protections.
    cluster.list_namespaces = False
    found_non_admin = await orphans.scan_orphan_namespaces(CLUSTER, store=_Store([]))
    assert [item.name for item in found_non_admin] == ["lens-deploy-02"]

    cleaned, failed = await orphans.clean_orphan_namespaces(
        CLUSTER,
        ["lens-deploy-01", "lens-deploy-02", "lens-deploy-03", "lens-deploy-04", "lens-deploy-05", "lens-deploy-06"],
        store=_Store([]),
    )
    assert cleaned == ["lens-deploy-02"]
    assert failed == [
        {"name": "lens-deploy-01", "error": "namespace has an active deployment claim"},
        {"name": "lens-deploy-03", "error": "namespace is still used by model service member ms-1"},
        {"name": "lens-deploy-04", "error": "namespace is still referenced by deployment execution exec-9"},
        {"name": "lens-deploy-05", "error": "namespace has an active deployment claim"},
        {"name": "lens-deploy-06", "error": "namespace is claimed by another Lens installation"},
    ]
    assert cluster.lease("lens-deploy-01") is not None
    assert cluster.lease("lens-deploy-02") is None


@pytest.mark.asyncio
async def test_clean_orphan_namespaces_guards_lease_before_cleanup_and_handles_non_pool_fallback(monkeypatch):
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-05", _object("Service", "no-lease"))
    cluster.add("lens-deploy-06", _object("Service", "raced-ns"))
    monkeypatch.setattr(orphans, "scoped_runner", lambda _cid: cluster)

    observed_lease_during_clean: list[bool] = []
    cleaned_namespaces: list[str] = []
    original_clean = pool.clean_namespace_resources
    original_guard = pool._guard_claim_for_cleanup

    async def _recording_clean(runner, ns, *, lens_only=False):
        if not lens_only:
            observed_lease_during_clean.append(cluster.lease(ns) is not None)
            cleaned_namespaces.append(ns)
        return await original_clean(runner, ns, lens_only=lens_only)

    async def _raced_guard(runner, cluster_id, ns, draft_id, *, locked_only=False):
        if ns == "lens-deploy-06":
            cluster.put_lease(ns, f"{INSTANCE}/{CLUSTER}/new-winner", state="locked")
            return None, False, "The pool namespace is held by another Lens claim."
        return await original_guard(runner, cluster_id, ns, draft_id, locked_only=locked_only)

    monkeypatch.setattr(pool, "clean_namespace_resources", _recording_clean)
    monkeypatch.setattr(pool, "_guard_claim_for_cleanup", _raced_guard)

    cleaned, failed = await orphans.clean_orphan_namespaces(
        CLUSTER, ["lens-deploy-05", "lens-deploy-06"], store=_Store([])
    )
    assert cleaned == ["lens-deploy-05"]
    assert observed_lease_during_clean == [True]
    assert "lens-deploy-06" not in cleaned_namespaces
    assert len(failed) == 1 and failed[0]["name"] == "lens-deploy-06"
    assert cluster.lease("lens-deploy-05") is None

    # Fallback when pool_managed(cluster_id) is False runs clean_namespace_resources directly.
    cluster.add("lens-deploy-07", _object("Service", "unmanaged-orphan"))
    monkeypatch.setattr(pool, "pool_managed", lambda _cid: False)
    cleaned_fallback, failed_fallback = await orphans.clean_orphan_namespaces(
        CLUSTER, ["lens-deploy-07"], store=_Store([])
    )
    assert cleaned_fallback == ["lens-deploy-07"]
    assert failed_fallback == []
