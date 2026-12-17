"""Deployment namespace pool: Lease locking, admin and non-admin initialization, cleanup and release."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from llm_d_lens.deploy import namespace_pool as pool
from llm_d_lens.infrastructure.process import CommandResult

CLUSTER = "cluster-a"
INSTANCE = "lens-test-instance"
NAMESPACED_TYPES = [
    "configmaps",
    "deployments.apps",
    "leases.coordination.k8s.io",
    "persistentvolumeclaims",
    "pods",
    "rolebindings.rbac.authorization.k8s.io",
    "roles.rbac.authorization.k8s.io",
    "secrets",
    "serviceaccounts",
    "services",
]
_PLURAL = {
    "ConfigMap": "configmaps",
    "Deployment": "deployments.apps",
    "Lease": "leases.coordination.k8s.io",
    "PersistentVolumeClaim": "persistentvolumeclaims",
    "Pod": "pods",
    "RoleBinding": "rolebindings.rbac.authorization.k8s.io",
    "Role": "roles.rbac.authorization.k8s.io",
    "Secret": "secrets",
    "ServiceAccount": "serviceaccounts",
    "Service": "services",
}
_API = {
    "Deployment": "apps/v1",
    "Lease": "coordination.k8s.io/v1",
    "RoleBinding": "rbac.authorization.k8s.io/v1",
    "Role": "rbac.authorization.k8s.io/v1",
}


def _object(kind: str, name: str, **metadata) -> dict:
    return {"apiVersion": _API.get(kind, "v1"), "kind": kind, "metadata": {"name": name, **metadata}}


def _baseline() -> list[dict]:
    return [_object("ServiceAccount", "default"), _object("ConfigMap", "kube-root-ca.crt")]


def _result(argv, code=0, stdout="", stderr="") -> CommandResult:
    return CommandResult(tuple(argv), code, stdout, stderr)


class FakeCluster:
    """In-memory Kubernetes answering the kubectl argv shapes used by the namespace pool."""

    def __init__(self, *, admin: bool = True, accessible=(), crbs=(), list_namespaces: bool = True) -> None:
        self.admin = admin
        self.accessible = set(accessible)
        self.namespaces: dict[str, list[dict]] = {}
        self.crbs = list(crbs) if crbs is not None else None  # None: ClusterRoleBindings are not readable
        self.list_namespaces = list_namespaces
        self.calls: list[list[str]] = []
        self.version = 0
        self.fail_lease_create: set[str] = set()
        self.fail_lease_get: set[str] = set()
        self.forbidden_types: dict[str, set[str]] = {}

    def add(self, namespace: str, *objects: dict) -> None:
        self.namespaces.setdefault(namespace, _baseline()).extend(objects)

    def lease(self, namespace: str) -> dict | None:
        return next((item for item in self.namespaces.get(namespace, []) if item["kind"] == "Lease"), None)

    def put_lease(self, namespace: str, holder: str, *, state: str = "locked", renewed: datetime | None = None):
        moment = (renewed or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        self.version += 1
        lease = _object(
            "Lease",
            pool.LEASE_NAME,
            namespace=namespace,
            resourceVersion=str(self.version),
            annotations={pool.CLAIM_STATE_ANNOTATION: state},
        )
        lease["spec"] = {
            "holderIdentity": holder,
            "acquireTime": moment,
            "renewTime": moment,
            "leaseDurationSeconds": 1800,
        }
        self.namespaces.setdefault(namespace, _baseline())
        self.namespaces[namespace] = [item for item in self.namespaces[namespace] if item["kind"] != "Lease"]
        self.namespaces[namespace].append(lease)
        return lease

    def _allowed(self, attrs: dict) -> bool:
        if self.admin:
            return True
        namespace = attrs.get("namespace")
        return bool(namespace) and namespace in self.accessible

    def _can_read(self, namespace: str) -> bool:
        return self.admin or namespace in self.accessible

    async def run(self, argv, *, input=None, timeout=10, cwd=None, env=None):  # noqa: A002
        argv = list(argv)
        self.calls.append(argv)
        verb = argv[1]
        if verb == "create" and input:
            body = json.loads(input)
            kind = body.get("kind")
            if kind == "List":
                items = [
                    {**item, "status": {"allowed": self._allowed(item["spec"]["resourceAttributes"])}}
                    for item in body["items"]
                ]
                return _result(argv, stdout=json.dumps({"kind": "List", "items": items}))
            if kind == "SelfSubjectAccessReview":
                allowed = self._allowed(body["spec"]["resourceAttributes"])
                return _result(argv, stdout=json.dumps({**body, "status": {"allowed": allowed}}))
            if kind == "SelfSubjectReview":
                return _result(argv, stdout=json.dumps({"status": {"userInfo": {"username": "dev-user"}}}))
            if kind == "Namespace":
                if not self.admin:
                    return _result(argv, 1, stderr="Error from server (Forbidden): namespaces is forbidden")
                name = body["metadata"]["name"]
                if name in self.namespaces:
                    return _result(argv, 1, stderr="Error from server (AlreadyExists): already exists")
                self.namespaces[name] = _baseline()
                return _result(argv, stdout=json.dumps(body))
            namespace = body["metadata"]["namespace"]
            if not self._can_read(namespace):
                return _result(argv, 1, stderr="Error from server (Forbidden): forbidden")
            if kind == "Lease":
                if namespace not in self.namespaces:
                    return _result(argv, 1, stderr="Error from server (NotFound): namespace not found")
                if namespace in self.fail_lease_create:
                    # Another holder created the Lease between our read and our create.
                    self.fail_lease_create.discard(namespace)
                    self.put_lease(namespace, "racer-instance/other/draft")
                    return _result(argv, 1, stderr="Error from server (AlreadyExists): leases already exists")
                if self.lease(namespace) is not None:
                    return _result(argv, 1, stderr="Error from server (AlreadyExists): leases already exists")
                self.version += 1
                body["metadata"]["resourceVersion"] = str(self.version)
            self.namespaces.setdefault(namespace, _baseline()).append(body)
            return _result(argv, stdout=json.dumps(body))
        if argv[1:3] == ["get", "namespaces"]:
            if not self.list_namespaces:
                return _result(argv, 1, stderr="Error from server (Forbidden): namespaces is forbidden")
            items = [{"metadata": {"name": name}} for name in self.namespaces]
            return _result(argv, stdout=json.dumps({"items": items}))
        if argv[1:4] == ["get", "serviceaccount", "default"]:
            namespace = argv[5]
            if namespace not in self.namespaces:
                return _result(argv, 1, stderr='Error from server (NotFound): namespaces "x" not found')
            if not self._can_read(namespace):
                return _result(argv, 1, stderr="Error from server (Forbidden): forbidden")
            return _result(argv, stdout="serviceaccount/default")
        if argv[1:3] == ["get", "clusterrolebindings"]:
            if self.crbs is None:
                return _result(argv, 1, stderr="Error from server (Forbidden): forbidden")
            return _result(argv, stdout=json.dumps({"items": self.crbs}))
        if verb == "api-resources":
            return _result(argv, stdout="\n".join(NAMESPACED_TYPES))
        if verb == "apply":
            return _result(argv, stdout="applied")
        if argv[1:3] == ["delete", "--raw"]:
            namespace = argv[3].split("/")[5]
            lease = self.lease(namespace)
            if lease and json.loads(input)["preconditions"]["resourceVersion"] != lease["metadata"]["resourceVersion"]:
                return _result(argv, 1, stderr="Conflict")
            self.namespaces[namespace] = [o for o in self.namespaces[namespace] if o["kind"] != "Lease"]
            return _result(argv)
        namespace = argv[argv.index("--namespace") + 1] if "--namespace" in argv else None
        if namespace is not None and namespace not in self.namespaces:
            if verb == "get" and "--ignore-not-found=true" in argv:
                return _result(argv, stdout="" if argv[2] in {"lease", "configmap"} else json.dumps({"items": []}))
            return _result(argv, 1, stderr="Error from server (NotFound): not found")
        if namespace is not None and not self._can_read(namespace):
            return _result(argv, 1, stderr="Error from server (Forbidden): forbidden")
        objects = self.namespaces.get(namespace or "", [])
        if argv[1:4] == ["get", "lease", pool.LEASE_NAME]:
            if namespace in self.fail_lease_get:
                return _result(argv, 1, stderr="Error from server (Timeout): request timed out")
            lease = self.lease(namespace)
            return _result(argv, stdout=json.dumps(lease) if lease else "")
        if argv[1:3] == ["get", "configmap"]:
            item = next((o for o in objects if o["kind"] == "ConfigMap" and o["metadata"]["name"] == argv[3]), None)
            return _result(argv, stdout=json.dumps(item) if item else "")
        if verb == "get":
            types = set(argv[2].split(","))
            if types & self.forbidden_types.get(namespace, set()):
                return _result(argv, 1, stderr="Forbidden: cannot list resourcequotas")
            items = [item for item in objects if _PLURAL.get(item["kind"]) in types]
            return _result(argv, stdout=json.dumps({"items": items}))
        if argv[1:3] == ["patch", "lease"]:
            patch = json.loads(argv[argv.index("-p") + 1])
            lease = self.lease(namespace)
            if lease is None:
                return _result(argv, 1, stderr="Error from server (NotFound): not found")
            if patch["metadata"].get("resourceVersion") != lease["metadata"]["resourceVersion"]:
                return _result(argv, 1, stderr="Error from server (Conflict): the object has been modified")
            self.version += 1
            lease["metadata"]["resourceVersion"] = str(self.version)
            lease["metadata"].setdefault("annotations", {}).update(patch["metadata"].get("annotations") or {})
            lease["spec"].update(patch["spec"])
            return _result(argv, stdout="lease patched")
        if argv[1:3] == ["delete", "lease"]:
            self.namespaces[namespace] = [o for o in objects if o["kind"] != "Lease"]
            return _result(argv)
        if verb == "delete":
            kind_name = argv[2]
            kind, name = kind_name.split("/", 1)
            self.namespaces[namespace] = [
                o for o in objects if not (o["kind"].lower() == kind.split(".", 1)[0] and o["metadata"]["name"] == name)
            ]
            return _result(argv)
        raise AssertionError(f"unexpected kubectl call: {argv}")


@pytest.fixture(autouse=True)
def _instance(monkeypatch):
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.user import UserDao

    dao = ClusterDao()
    monkeypatch.setattr(dao, "_new_cluster_id", lambda _: CLUSTER)
    dao.create(CLUSTER, "", "")
    UserDao().create(UserRecord(id="alice", username="alice"))
    monkeypatch.setenv(pool.INSTANCE_ID_ENV, INSTANCE)
    monkeypatch.setattr(pool, "pool_managed", lambda cluster_id: bool(cluster_id))
    pool._cluster_locks.clear()


def _states() -> dict[str, str]:
    return {entry.namespace: entry.state.value for entry in pool._dao().list(CLUSTER)}


def test_pool_names_are_fixed_zero_padded_and_continue_past_99():
    assert pool.pool_namespace_name(1) == "lens-deploy-01"
    assert pool.pool_namespace_name(20) == "lens-deploy-20"
    assert pool.pool_namespace_name(100) == "lens-deploy-100"
    assert pool.pool_number("lens-deploy-07") == 7
    assert pool.pool_number("lens-deploy-100") == 100
    for name in ("lens-deploy-7", "lens-deploy-007", "lens-deploy-00", "llmd-qwen", "lens-deploy-", None):
        assert not pool.is_pool_namespace(name)


def test_only_locked_leases_expire():
    old = (datetime.now(UTC) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    spec = {"holderIdentity": "x", "renewTime": old, "leaseDurationSeconds": 1800}
    locked = pool.LeaseView({"metadata": {"annotations": {pool.CLAIM_STATE_ANNOTATION: "locked"}}, "spec": spec})
    occupied = pool.LeaseView({"metadata": {"annotations": {pool.CLAIM_STATE_ANNOTATION: "occupied"}}, "spec": spec})
    assert locked.expired() is True
    assert occupied.expired() is False


@pytest.mark.asyncio
async def test_admin_kubeconfig_creates_the_initial_pool_without_a_script():
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-03", _object("Deployment", "someone-else"))
    cluster.add("lens-deploy-05")  # created by an administrator by hand, empty, no Lens labels

    status = await pool.ensure_pool(CLUSTER, runner=cluster)

    states = _states()
    assert len(states) == 20
    assert states["lens-deploy-03"] == "unavailable"
    assert states["lens-deploy-05"] == "available"
    assert sum(1 for value in states.values() if value == "available") == 19
    assert status["adminRequired"] is False
    assert "adminScript" not in status
    assert "lens-deploy-20" in cluster.namespaces
    marker = next(
        o for o in cluster.namespaces["lens-deploy-20"] if o["metadata"]["name"] == "lens-deployment-bootstrap"
    )
    assert marker["data"]["pool"] == "true"


@pytest.mark.asyncio
async def test_non_admin_pool_scripts_only_missing_access_and_recognizes_hand_made_access():
    crbs = [
        {
            "roleRef": {"kind": "ClusterRole", "name": "system:auth-delegator"},
            "subjects": [{"kind": "Group", "name": "system:serviceaccounts:lens-deploy-02"}],
        }
    ]
    cluster = FakeCluster(admin=False, accessible={"lens-deploy-02"}, crbs=crbs)
    cluster.add("lens-deploy-01")  # exists but this kubeconfig has no access: grant only
    cluster.add("lens-deploy-02")  # an administrator already granted access and the EPP binding by hand

    status = await pool.ensure_pool(CLUSTER, runner=cluster)

    states = _states()
    assert states["lens-deploy-02"] == "available"
    assert states["lens-deploy-01"] == "pending_authorization"
    assert states["lens-deploy-03"] == "pending_authorization"
    script = status["adminScript"]
    operations = {item["namespace"]: item["mode"] for item in script["operations"]}
    assert "lens-deploy-02" not in operations
    assert operations["lens-deploy-01"] == "grant"
    assert operations["lens-deploy-03"] == "create_and_grant"
    assert "# lens-deploy-01 (grant only)" in script["script"]
    assert "kind: RoleBinding" in script["script"]
    # The completion marker claims the EPP binding is applied, so every pool run re-applies it.
    assert "llm-d-prism-epp-auth-delegator-lens-deploy-01" in script["script"]
    assert "HF_TOKEN" not in script["script"]
    assert not any(argv[1] == "create" and "Namespace" in str(argv) for argv in cluster.calls)
    syntax = subprocess.run(["bash", "-n"], input=script["script"], text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


@pytest.mark.asyncio
async def test_pool_admin_script_does_not_create_satellites():
    cluster = FakeCluster(admin=False, accessible=set(), crbs=[])
    cluster.add("lens-deploy-01")

    status = await pool.ensure_pool(CLUSTER, runner=cluster)

    script = status["adminScript"]["script"]
    assert "LENS_POOL_SATELLITES_EOF" not in script
    assert "prism-storage-storage-sat-mnt-lens-deploy-01" not in script
    assert "Pre-create the Model Cache satellite" not in script
    assert "kubectl patch pv" not in script
    assert "kind: PersistentVolume" not in script
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


@pytest.mark.asyncio
async def test_acquire_follows_the_lease_protocol_in_number_order():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    cluster.fail_lease_create.add("lens-deploy-01")  # another Lens instance won the create race (409)
    other = "other-instance/other-cluster/draft"
    cluster.put_lease("lens-deploy-02", other, state="occupied")
    cluster.put_lease("lens-deploy-03", other, renewed=datetime.now(UTC) - timedelta(hours=1))  # expired lock
    cluster.put_lease("lens-deploy-04", other)  # live lock

    first = await pool.acquire(CLUSTER, draft_id="draft-1", runner=cluster)
    assert first.namespace == "lens-deploy-03"
    assert cluster.lease("lens-deploy-03")["spec"]["holderIdentity"] == f"{INSTANCE}/{CLUSTER}/draft-1"

    second = await pool.acquire(CLUSTER, draft_id="draft-2", runner=cluster)
    assert second.namespace == "lens-deploy-05"


@pytest.mark.asyncio
async def test_acquire_releases_and_skips_a_namespace_that_is_not_empty():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    cluster.add("lens-deploy-01", _object("Service", "leftover"))

    claimed = await pool.acquire(CLUSTER, draft_id="draft-1", runner=cluster)

    assert claimed.namespace == "lens-deploy-02"
    assert cluster.lease("lens-deploy-01") is None
    assert _states()["lens-deploy-01"] == "unavailable"


@pytest.mark.asyncio
async def test_pool_refresh_never_deletes_an_unregistered_satellite_pvc():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    satellite = _object(
        "PersistentVolumeClaim",
        "prism-storage-storage-unregistered",
        namespace="lens-deploy-02",
        labels={
            "prism.ai/storage-volume-id": "storage-unregistered",
            "prism.ai/storage-mount-namespace": "lens-deploy-02",
        },
    )
    satellite["status"] = {"phase": "Pending"}
    cluster.add("lens-deploy-02", satellite)
    entry = next(item for item in pool._dao().list(CLUSTER) if item.namespace == "lens-deploy-02")
    pool._dao().save(entry.model_copy(update={"state": pool.PoolNamespaceState.UNAVAILABLE, "exists": True}))

    await pool.refresh_pool(CLUSTER, runner=cluster)

    remaining = [
        item
        for item in cluster.namespaces["lens-deploy-02"]
        if item["metadata"]["name"] == "prism-storage-storage-unregistered"
    ]
    assert remaining
    assert _states()["lens-deploy-02"] == pool.PoolNamespaceState.AVAILABLE.value
    assert not any(call[:3] == ["kubectl", "delete", "persistentvolumeclaim"] for call in cluster.calls)


def test_pending_satellite_is_baseline_and_never_a_self_heal_leftover():
    satellite = _object(
        "PersistentVolumeClaim",
        "prism-storage-storage-unregistered",
        namespace="lens-deploy-02",
        labels={
            "prism.ai/storage-volume-id": "storage-unregistered",
            "prism.ai/storage-mount-namespace": "lens-deploy-02",
        },
    )
    satellite["status"] = {"phase": "Pending"}

    assert pool.is_baseline_object(satellite) is True
    assert pool._is_lens_storage_leftover(satellite) is False

    # A non-satellite Lens-labelled object stays a self-heal candidate.
    orphan = _object(
        "PersistentVolumeClaim",
        "lens-orphan",
        namespace="lens-deploy-02",
        labels={"prism.ai/storage-volume-id": "storage-orphan"},
    )
    assert pool.is_baseline_object(orphan) is False
    assert pool._is_lens_storage_leftover(orphan) is True


@pytest.mark.asyncio
async def test_pool_self_heal_deletes_other_leftovers_but_keeps_an_unregistered_satellite():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    namespace = "lens-deploy-02"
    satellite = _object(
        "PersistentVolumeClaim",
        "prism-storage-storage-unregistered",
        namespace=namespace,
        labels={
            "prism.ai/storage-volume-id": "storage-unregistered",
            "prism.ai/storage-mount-namespace": namespace,
        },
    )
    satellite["status"] = {"phase": "Pending"}
    orphan = _object(
        "PersistentVolumeClaim",
        "lens-orphan",
        namespace=namespace,
        labels={"prism.ai/storage-volume-id": "storage-orphan"},
    )
    cluster.add(namespace, satellite)
    cluster.add(namespace, orphan)
    entry = next(item for item in pool._dao().list(CLUSTER) if item.namespace == namespace)
    pool._dao().save(entry.model_copy(update={"state": pool.PoolNamespaceState.UNAVAILABLE, "exists": True}))

    await pool.refresh_pool(CLUSTER, runner=cluster)

    names = {item["metadata"]["name"] for item in cluster.namespaces[namespace]}
    assert "prism-storage-storage-unregistered" in names
    assert "lens-orphan" not in names
    assert not any(
        call[:3] == ["kubectl", "delete", "persistentvolumeclaim/prism-storage-storage-unregistered"]
        for call in cluster.calls
    )


@pytest.mark.asyncio
async def test_renew_extends_relocks_or_moves_a_lost_claim():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace, claim_id = claim["namespace"], claim["claimId"]
    version = cluster.lease(namespace)["metadata"]["resourceVersion"]

    renewed = await pool.renew(CLUSTER, claim_id, owner_user_id=None, runner=cluster)
    assert renewed["reallocated"] is False
    assert cluster.lease(namespace)["metadata"]["resourceVersion"] != version

    cluster.namespaces[namespace] = [o for o in cluster.namespaces[namespace] if o["kind"] != "Lease"]
    relocked = await pool.renew(CLUSTER, claim_id, owner_user_id=None, runner=cluster)
    assert relocked["namespace"] == namespace and relocked.get("relocked") is True

    cluster.put_lease(namespace, "other-instance/other/draft")
    moved = await pool.renew(CLUSTER, claim_id, owner_user_id=None, runner=cluster)
    assert moved["reallocated"] is True
    assert moved["previousNamespace"] == namespace
    assert moved["namespace"] != namespace
    assert cluster.lease(namespace)["spec"]["holderIdentity"] == "other-instance/other/draft"


@pytest.mark.asyncio
async def test_occupy_and_release_after_cleanup_only_touch_this_lens_lease():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]

    with pytest.raises(pool.NamespaceClaimLostError):
        pool.validate_claim(CLUSTER, "lens-deploy-19", owner_user_id=None)
    assert pool.validate_claim(CLUSTER, namespace, owner_user_id=None, claim_id=claim["claimId"]) == namespace
    await pool.occupy(CLUSTER, namespace, draft_id=claim["claimId"], runner=cluster)
    assert cluster.lease(namespace)["metadata"]["annotations"][pool.CLAIM_STATE_ANNOTATION] == "occupied"
    # A configuration cancel cannot release a submitted deployment's namespace.
    cancelled = await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)
    assert cancelled["released"] is False

    cluster.add(namespace, _object("Deployment", "model"))
    warning = await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=False, runner=cluster)
    assert cluster.lease(namespace) is None
    assert warning is None
    assert _states()[namespace] == "available"
    assert [item for item in cluster.namespaces[namespace] if item["kind"] == "Deployment"] == []

    foreign = "lens-deploy-10"
    cluster.put_lease(foreign, "other-instance/other/draft", state="occupied")
    await pool.release_after_cleanup(CLUSTER, foreign, cleaned_up=True, runner=cluster)
    assert cluster.lease(foreign) is not None


@pytest.mark.asyncio
async def test_release_after_cleanup_removes_this_namespaces_cluster_rbac():
    class _ClusterRbacRunner(FakeCluster):
        def __init__(self):
            super().__init__(admin=True, crbs=[])
            self.clusterroles: list[dict] = []
            self.cluster_deleted: list[tuple[str, str]] = []

        async def run(self, argv, *, input=None, timeout=10, cwd=None, env=None):  # noqa: A002
            argv = list(argv)
            if argv[1:3] == ["get", "clusterrolebindings"]:
                return _result(argv, stdout=json.dumps({"items": self.crbs}))
            if argv[1:3] == ["get", "clusterroles"]:
                return _result(argv, stdout=json.dumps({"items": self.clusterroles}))
            if argv[1:3] == ["delete", "clusterrolebinding"]:
                self.cluster_deleted.append(("clusterrolebinding", argv[3]))
                return _result(argv)
            if argv[1:3] == ["delete", "clusterrole"]:
                self.cluster_deleted.append(("clusterrole", argv[3]))
                return _result(argv)
            return await super().run(argv, input=input, timeout=timeout, cwd=cwd, env=env)

    cluster = _ClusterRbacRunner()
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    role_name = "lens-pool-rbac"
    labels = {"app.kubernetes.io/managed-by": "llm-d-prism", "llm-d-prism.io/namespace": namespace}
    cluster.crbs = [
        {
            "metadata": {"name": role_name, "labels": labels},
            "roleRef": {"kind": "ClusterRole", "name": role_name},
            "subjects": [{"kind": "ServiceAccount", "name": "optimized-baseline-epp", "namespace": namespace}],
        }
    ]
    cluster.clusterroles = [{"metadata": {"name": role_name, "labels": labels}}]

    warning = await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=True, runner=cluster)

    assert warning is None
    assert ("clusterrolebinding", role_name) in cluster.cluster_deleted
    assert ("clusterrole", role_name) in cluster.cluster_deleted


@pytest.mark.asyncio
async def test_occupy_raises_when_another_holder_took_the_lock():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    cluster.put_lease(claim["namespace"], "other-instance/other/draft")
    with pytest.raises(pool.NamespaceClaimLostError):
        await pool.occupy(CLUSTER, claim["namespace"], draft_id=claim["claimId"], runner=cluster)


@pytest.mark.asyncio
async def test_release_after_cleanup_keeps_namespace_used_by_a_model_service(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    monkeypatch.setattr(pool, "model_service_reference", lambda _cid, ns: "model service member m-1")

    warning = await pool.release_after_cleanup(CLUSTER, claim["namespace"], cleaned_up=True, runner=cluster)

    assert "model service member m-1" in warning
    assert _states()[claim["namespace"]] == "unavailable"


@pytest.mark.asyncio
async def test_released_namespace_with_a_foreign_pvc_is_marked_unavailable():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    cluster.add(
        namespace,
        _object("PersistentVolumeClaim", "foreign-pvc", namespace=namespace),
    )

    warning = await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=True, runner=cluster)

    assert "foreign-pvc" in (warning or "")
    assert _states()[namespace] == "unavailable"


def test_deployment_rbac_markers_make_old_objects_release_content():
    from llm_d_lens.deploy.capabilities import DEPLOY_ROLE_NAME, deployment_rbac_labels, is_deployment_rbac_owned

    namespace = "lens-deploy-04"
    old = datetime.now(UTC) - timedelta(minutes=5)
    marked = deployment_rbac_labels(namespace)
    for kind in ("Role", "RoleBinding"):
        item = _object(kind, "rel-epp", labels=marked, creationTimestamp="2025-01-01T00:00:00Z")
        assert is_deployment_rbac_owned(item, namespace=namespace) is True
        assert pool.is_baseline_object(item, namespace=namespace) is False
        assert pool.is_baseline_object(item, claimed_at=old, namespace=namespace) is False

    old_grant = _object("RoleBinding", "admin-granted", creationTimestamp="2025-01-01T00:00:00Z")
    assert pool.is_baseline_object(old_grant, claimed_at=old, namespace=namespace) is True
    lens_authz = _object(
        "RoleBinding",
        "lens-authz",
        labels={"app.kubernetes.io/managed-by": "lens"},
        creationTimestamp="2025-01-01T00:00:00Z",
    )
    assert pool.is_baseline_object(lens_authz, claimed_at=old, namespace=namespace) is True
    assert pool.is_baseline_object(_object("Role", DEPLOY_ROLE_NAME), claimed_at=old, namespace=namespace) is True
    helm = _object("RoleBinding", "chart-rbac", labels={"app.kubernetes.io/managed-by": "Helm"})
    assert pool.is_baseline_object(helm, namespace=namespace) is False
    assert pool.is_baseline_object(_object("ServiceAccount", "rel-epp"), claimed_at=old, namespace=namespace) is False

    wrong_namespace = _object(
        "RoleBinding",
        "wrong-ns",
        labels=deployment_rbac_labels("other-ns"),
        creationTimestamp="2025-01-01T00:00:00Z",
    )
    assert is_deployment_rbac_owned(wrong_namespace, namespace=namespace) is False
    assert pool.is_baseline_object(wrong_namespace, claimed_at=old, namespace=namespace) is True
    partial_managed_by = _object(
        "RoleBinding",
        "partial-managed",
        labels={"app.kubernetes.io/managed-by": "llm-d-prism"},
        creationTimestamp="2025-01-01T00:00:00Z",
    )
    assert is_deployment_rbac_owned(partial_managed_by, namespace=namespace) is False
    assert pool.is_baseline_object(partial_managed_by, claimed_at=old, namespace=namespace) is True
    only_namespace_label = _object(
        "RoleBinding",
        "only-ns",
        labels={"llm-d-prism.io/namespace": namespace},
        creationTimestamp="2025-01-01T00:00:00Z",
    )
    assert is_deployment_rbac_owned(only_namespace_label, namespace=namespace) is False
    assert pool.is_baseline_object(only_namespace_label, claimed_at=old, namespace=namespace) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [False, True])
async def test_clean_namespace_resources_deletes_marked_chart_rbac_but_keeps_authorization(held):
    from llm_d_lens.deploy.capabilities import DEPLOY_ROLE_NAME, deployment_rbac_labels

    cluster = FakeCluster(admin=True)
    namespace = "lens-deploy-04"
    labels = deployment_rbac_labels(namespace)
    old_timestamp = "2025-01-01T00:00:00Z"
    cluster.add(
        namespace,
        _object("Role", "rel-epp", labels=labels, creationTimestamp=old_timestamp),
        _object("RoleBinding", "rel-epp", labels=labels, creationTimestamp=old_timestamp),
        _object("ServiceAccount", "rel-epp", labels=labels, creationTimestamp=old_timestamp),
        _object("RoleBinding", "admin-granted", creationTimestamp=old_timestamp),
        _object(
            "RoleBinding",
            "lens-authz",
            labels={"app.kubernetes.io/managed-by": "lens"},
            creationTimestamp=old_timestamp,
        ),
        _object("Role", DEPLOY_ROLE_NAME, creationTimestamp=old_timestamp),
        _object(
            "RoleBinding",
            "chart-helm",
            labels={"app.kubernetes.io/managed-by": "Helm"},
            creationTimestamp=old_timestamp,
        ),
        _object(
            "RoleBinding",
            "wrong-namespace",
            labels=deployment_rbac_labels("other-ns"),
            creationTimestamp=old_timestamp,
        ),
        _object(
            "RoleBinding",
            "partial-marker",
            labels={"app.kubernetes.io/managed-by": "llm-d-prism"},
            creationTimestamp=old_timestamp,
        ),
        _object(
            "RoleBinding",
            "namespace-only-marker",
            labels={"llm-d-prism.io/namespace": namespace},
            creationTimestamp=old_timestamp,
        ),
    )
    if held:
        cluster.put_lease(
            namespace,
            f"{INSTANCE}/{CLUSTER}/draft",
            state="occupied",
            renewed=datetime.now(UTC) - timedelta(minutes=5),
        )

    result = await pool.clean_namespace_resources(cluster, namespace)

    assert result["cleaned_up"] is True
    remaining = {(o["kind"], o["metadata"]["name"]) for o in cluster.namespaces[namespace]}
    assert ("Role", "rel-epp") not in remaining
    assert ("RoleBinding", "rel-epp") not in remaining
    assert ("ServiceAccount", "rel-epp") not in remaining
    assert ("RoleBinding", "chart-helm") not in remaining
    assert ("RoleBinding", "admin-granted") in remaining
    assert ("RoleBinding", "lens-authz") in remaining
    assert ("Role", DEPLOY_ROLE_NAME) in remaining
    assert ("RoleBinding", "wrong-namespace") in remaining
    assert ("RoleBinding", "partial-marker") in remaining
    assert ("RoleBinding", "namespace-only-marker") in remaining


@pytest.mark.asyncio
async def test_clean_namespace_resources_keeps_namespace_authorization_and_claim():
    cluster = FakeCluster(admin=True)
    claimed_at = datetime.now(UTC) - timedelta(minutes=5)
    namespace = "lens-deploy-04"
    cluster.add(
        namespace,
        _object("ConfigMap", "lens-deployment-bootstrap"),
        _object("ConfigMap", "istio-ca-root-cert"),
        _object("ConfigMap", "istio-ca-crl"),
        _object("RoleBinding", "admin-granted", creationTimestamp="2026-01-01T00:00:00Z"),
        _object("RoleBinding", "chart-rbac", labels={"app.kubernetes.io/managed-by": "Helm"}),
        _object("Deployment", "model"),
        _object("Pod", "model-0"),
        _object("Secret", "sh.helm.release.v1.model.v1"),
    )
    cluster.put_lease(namespace, f"{INSTANCE}/{CLUSTER}/draft", state="occupied", renewed=claimed_at)

    result = await pool.clean_namespace_resources(cluster, namespace)

    assert result["cleaned_up"] is True
    remaining = {(o["kind"], o["metadata"]["name"]) for o in cluster.namespaces[namespace]}
    assert ("RoleBinding", "admin-granted") in remaining
    assert ("ConfigMap", "lens-deployment-bootstrap") in remaining
    assert ("ConfigMap", "istio-ca-root-cert") in remaining
    assert ("ConfigMap", "istio-ca-crl") in remaining
    assert ("Lease", pool.LEASE_NAME) in remaining
    assert ("Deployment", "model") not in remaining
    assert ("RoleBinding", "chart-rbac") not in remaining
    deletes = [argv[2] for argv in cluster.calls if argv[1] == "delete"]
    assert deletes.index("deployment.apps/model") < deletes.index("pod/model-0")
    with pytest.raises(pool.NamespacePoolError):
        await pool.clean_namespace_resources(cluster, "kube-system")


@pytest.mark.asyncio
async def test_exhausted_pool_requires_one_expansion_script_for_non_admin():
    cluster = FakeCluster(admin=False, accessible={"lens-deploy-01"}, crbs=None)
    cluster.add(
        "lens-deploy-01",
        {
            **_object("ConfigMap", "lens-deployment-bootstrap"),
            "data": {"status": "completed", "eppAuthDelegator": "applied"},
        },
    )
    for number in range(2, 21):
        cluster.add(pool.pool_namespace_name(number), _object("Service", "in-use"))
    await pool.ensure_pool(CLUSTER, runner=cluster)
    await pool.acquire(CLUSTER, draft_id="draft-1", runner=cluster)

    with pytest.raises(pool.NamespacePoolExhaustedError) as first:
        await pool.acquire(CLUSTER, draft_id="draft-2", runner=cluster)
    namespaces = first.value.payload["adminScript"]["namespaces"]
    # Namespaces this kubeconfig cannot read are granted only if the script finds them empty; ten new ones are added.
    assert namespaces == [pool.pool_namespace_name(number) for number in range(2, 31)]
    modes = {item["namespace"]: item["mode"] for item in first.value.payload["adminScript"]["operations"]}
    assert modes["lens-deploy-02"] == "grant" and modes["lens-deploy-21"] == "create_and_grant"
    assert "lens_namespace_in_use" in first.value.payload["adminScript"]["script"]

    with pytest.raises(pool.NamespacePoolExhaustedError) as second:
        await pool.ensure_capacity(CLUSTER, 1, runner=cluster)
    assert second.value.payload["adminScript"]["namespaces"] == namespaces


@pytest.mark.asyncio
async def test_ensure_capacity_expands_the_pool_itself_with_admin_access():
    cluster = FakeCluster(admin=True)
    for number in range(1, 21):
        cluster.add(pool.pool_namespace_name(number), _object("Service", "in-use"))

    await pool.ensure_capacity(CLUSTER, 2, runner=cluster)

    states = _states()
    assert states["lens-deploy-21"] == "available"
    assert states["lens-deploy-30"] == "available"
    summary = pool._summary(CLUSTER, pool._dao().list(CLUSTER))
    assert summary["available"] == 10


@pytest.mark.asyncio
async def test_allocate_for_request_keeps_a_claimed_namespace_and_locks_one_otherwise(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    exact = SimpleNamespace(
        request_id="req-1",
        provenance={"cluster_server_id": CLUSTER},
        deployment_policy=SimpleNamespace(value={"namespace_policy": {"exact": "lens-deploy-09"}}),
    )
    assert await pool.allocate_for_request(exact) == "lens-deploy-09"

    automatic = SimpleNamespace(
        request_id="req-2",
        provenance={"cluster_server_id": CLUSTER, "_owner_user_id": "alice"},
        deployment_policy=SimpleNamespace(value={}),
    )
    namespace = await pool.allocate_for_request(automatic)
    assert namespace == "lens-deploy-01"
    assert cluster.lease(namespace)["spec"]["holderIdentity"].endswith("/req-2")
    entry = pool._dao().get(CLUSTER, namespace)
    assert entry is not None and entry.owner_user_id == "alice"


@pytest.mark.asyncio
async def test_restricted_runner_never_creates_or_deletes_a_pool_namespace(monkeypatch, tmp_path):
    from llm_d_lens.deploy.runtime.composition import RestrictedKubectlRunner

    cleaned = []

    async def _clean(_runner, namespace):
        cleaned.append(namespace)
        return {"cleaned_up": True, "output": "cleaned", "deleted": []}

    monkeypatch.setattr(pool, "clean_namespace_resources", _clean)
    from unittest.mock import AsyncMock

    from llm_d_lens.deploy import capabilities

    monkeypatch.setattr(capabilities, "reconcile_pool_labels", AsyncMock())
    runner = RestrictedKubectlRunner(tmp_path / "kubectl", pool.POOL_PREFIX)

    assert (await runner(["kubectl", "create", "namespace", "lens-deploy-04"]))[0] == 0
    status, _out, _err = await runner(["kubectl", "delete", "namespace", "lens-deploy-04", "--ignore-not-found=true"])
    assert status == 0
    assert cleaned == ["lens-deploy-04"]


def test_bash_cleanup_lines_are_valid_and_keep_authorization():
    lines = pool.bash_namespace_cleanup_lines("lens-deploy-03")
    script = "set -euo pipefail\n" + "\n".join(lines)
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert syntax.returncode == 0, syntax.stderr
    assert "rolebindings" in script and "lens-namespace-claim" in script
    with pytest.raises(pool.NamespacePoolError):
        pool.bash_namespace_cleanup_lines("default")


@pytest.mark.asyncio
async def test_partial_inventory_blocks_acquire_and_release(monkeypatch):
    ns = "lens-deploy-01"
    cluster = FakeCluster(admin=False, accessible={ns}, crbs=None)
    cluster.add(
        ns,
        {
            **_object("ConfigMap", "lens-deployment-bootstrap"),
            "data": {"status": "completed", "eppAuthDelegator": "applied"},
        },
    )
    monkeypatch.setattr(
        __import__(__name__, fromlist=["NAMESPACED_TYPES"]), "NAMESPACED_TYPES", [*NAMESPACED_TYPES, "resourcequotas"]
    )
    cluster.forbidden_types[ns] = {"resourcequotas"}
    status = await pool.ensure_pool(CLUSTER, runner=cluster)
    assert status["available"] == 0 and _states()[ns] == "pending_authorization"
    assert "resourcequotas" in pool._dao().get(CLUSTER, ns).detail
    assert "kind: RoleBinding" in status["adminScript"]["script"]
    cluster.forbidden_types.clear()
    assert (await pool.verify_pool(CLUSTER, runner=cluster))["available"] == 1
    await pool.acquire(CLUSTER, runner=cluster)
    cluster.forbidden_types[ns] = {"resourcequotas"}
    assert await pool.release_after_cleanup(CLUSTER, ns, cleaned_up=True, runner=cluster)
    assert _states()[ns] == "pending_authorization" and cluster.lease(ns) is None


@pytest.mark.asyncio
async def test_candidate_disappeared_and_renew_raced_submit(monkeypatch):
    cluster = FakeCluster()
    await pool.ensure_pool(CLUSTER, runner=cluster)
    del cluster.namespaces["lens-deploy-01"]
    entry = await pool.acquire(CLUSTER, draft_id="draft", runner=cluster)
    assert entry.namespace == "lens-deploy-02"
    assert not pool._dao().get(CLUSTER, "lens-deploy-01").exists

    async def conflict(*_args, **_kwargs):
        cluster.put_lease(entry.namespace, pool.holder_identity(CLUSTER, "draft"), state="occupied")
        return False

    monkeypatch.setattr(pool, "_update_lease", conflict)
    result = await pool.renew(CLUSTER, "draft", owner_user_id=None, runner=cluster)
    assert result["reallocated"] is False and result["state"] == "occupied"
    assert (await pool.acquire(CLUSTER, draft_id="draft", runner=cluster)).state.value == "occupied"
    assert cluster.lease("lens-deploy-03") is None


@pytest.mark.asyncio
async def test_candidate_lease_error_is_recorded_and_does_not_abort_acquire():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    cluster.fail_lease_get.add("lens-deploy-01")

    claimed = await pool.acquire(CLUSTER, draft_id="draft-1", runner=cluster)

    assert claimed.namespace == "lens-deploy-02"
    failed = pool._dao().get(CLUSTER, "lens-deploy-01")
    assert failed.state.value == "unavailable"
    assert "timed out" in failed.detail


@pytest.mark.asyncio
async def test_renew_keeps_a_concurrently_renewed_claim(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace, claim_id = claim["namespace"], claim["claimId"]

    async def raced(*_args, **_kwargs):
        # Another heartbeat renewed the same Lease first: the update conflicts but the holder is unchanged.
        cluster.put_lease(namespace, pool.holder_identity(CLUSTER, claim_id))
        return False

    monkeypatch.setattr(pool, "_update_lease", raced)
    renewed = await pool.renew(CLUSTER, claim_id, owner_user_id=None, runner=cluster)

    assert renewed["reallocated"] is False
    assert renewed["namespace"] == namespace
    held = [name for name in cluster.namespaces if cluster.lease(name) is not None]
    assert held == [namespace]
    assert pool._dao().get(CLUSTER, namespace).holder_draft_id == claim_id


@pytest.mark.asyncio
async def test_metrics_apiservice_failure_does_not_hide_the_pool():
    cluster = FakeCluster(admin=True)
    original = cluster.run

    async def run(argv, **kwargs):
        if argv[1] == "api-resources":
            return _result(
                argv,
                1,
                stdout="\n".join(NAMESPACED_TYPES),
                stderr=(
                    "unable to retrieve the complete list of server APIs: "
                    "v1beta1.metrics.k8s.io: the server is currently unable to handle the request"
                ),
            )
        return await original(argv, **kwargs)

    cluster.run = run
    status = await pool.ensure_pool(CLUSTER, runner=cluster)

    assert status["available"] == 20
    assert all(entry.state.value == "available" for entry in pool._dao().list(CLUSTER))


def test_pool_role_reads_every_namespaced_type_for_the_emptiness_inventory():
    from llm_d_lens.deploy.capabilities import _deployment_role_manifest

    role = _deployment_role_manifest("lens-deploy-04")
    assert {
        "apiGroups": ["*"],
        "resources": ["*"],
        "verbs": ["get", "list", "watch"],
    } in role["rules"]
    core_rule = next(rule for rule in role["rules"] if rule["apiGroups"] == [""])
    assert "persistentvolumeclaims" in core_rule["resources"]
    assert "delete" in core_rule["verbs"]


@pytest.mark.asyncio
async def test_validate_claim_binds_to_claim_id_and_checks_a_recorded_owner():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id="alice", runner=cluster)
    namespace, claim_id = claim["namespace"], claim["claimId"]

    assert pool.validate_claim(CLUSTER, namespace, owner_user_id="alice", claim_id=claim_id) == namespace
    with pytest.raises(pool.NamespaceClaimLostError):
        pool.validate_claim(CLUSTER, namespace, owner_user_id="alice", claim_id="another-claim")
    with pytest.raises(pool.NamespaceClaimLostError):
        pool.validate_claim(CLUSTER, namespace, owner_user_id="bob", claim_id=claim_id)
    with pytest.raises(pool.NamespaceClaimLostError):
        pool.validate_claim(CLUSTER, namespace, owner_user_id=None, claim_id=claim_id)

    # A backend allocation has no claim id a user could supply: pins stay refused.
    backend = await pool.acquire(CLUSTER, draft_id="backend-request", runner=cluster)
    with pytest.raises(pool.NamespaceClaimLostError):
        pool.validate_claim(CLUSTER, backend.namespace, owner_user_id=None, claim_id=None)


@pytest.mark.asyncio
async def test_deleting_a_cluster_removes_cached_pool_rows():
    from llm_d_lens.db.dao.cluster import ClusterDao

    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert pool._dao().list(CLUSTER)

    assert ClusterDao().delete(CLUSTER) is True

    assert pool._dao().list(CLUSTER) == []


def test_baseline_objects_include_mesh_service_account_and_env_extensions(monkeypatch):
    injected = [
        _object("ConfigMap", "kube-root-ca.crt"),
        _object("ConfigMap", "istio-ca-root-cert"),
        _object("ConfigMap", "istio-ca-crl"),
        _object("ConfigMap", "openshift-service-ca.crt"),
        _object("ConfigMap", "lens-deployment-bootstrap"),
        _object("ServiceAccount", "default"),
        _object("ServiceAccount", "builder"),
        _object("ServiceAccount", "deployer"),
    ]
    for item in injected:
        assert pool.is_baseline_object(item) is True

    token = _object("Secret", "default-token-abc")
    token["type"] = "kubernetes.io/service-account-token"
    token["metadata"]["annotations"] = {"kubernetes.io/service-account.name": "default"}
    assert pool.is_baseline_object(token) is True

    dockercfg = _object("Secret", "builder-dockercfg-abc")
    dockercfg["type"] = "kubernetes.io/dockercfg"
    assert pool.is_baseline_object(dockercfg) is True

    assert pool.is_baseline_object(_object("ConfigMap", "user-config")) is False
    assert pool.is_baseline_object(_object("ServiceAccount", "model-runner")) is False
    user_token = _object("Secret", "user-token")
    user_token["type"] = "kubernetes.io/service-account-token"
    user_token["metadata"]["annotations"] = {"kubernetes.io/service-account.name": "model-runner"}
    assert pool.is_baseline_object(user_token) is False

    monkeypatch.setenv("LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS", "configmap/mesh-policy,secret/custom-ca")
    assert pool.is_baseline_object(_object("ConfigMap", "mesh-policy")) is True
    assert pool.is_baseline_object(_object("Secret", "custom-ca")) is True
    monkeypatch.delenv("LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS")
    assert pool.is_baseline_object(_object("ConfigMap", "mesh-policy")) is False


def test_bash_baseline_pattern_matches_python_for_mesh_and_extensions(monkeypatch):
    import re

    pattern = re.compile(pool._bash_baseline_objects_pattern())
    for ref in (
        "configmap/istio-ca-root-cert",
        "configmap/istio-ca-crl",
        "configmap/openshift-service-ca.crt",
        "serviceaccount/default",
        "serviceaccount/builder",
        "serviceaccount/deployer",
        "secret/builder-token-abc",
        "secret/deployer-dockercfg-abc",
    ):
        assert pattern.search(ref), ref
    assert not pattern.search("configmap/user-config")

    monkeypatch.setenv("LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS", "configmap/mesh-policy,secret/custom-ca")
    extended = re.compile(pool._bash_baseline_objects_pattern())
    assert extended.search("configmap/mesh-policy")
    assert extended.search("secret/custom-ca")


@pytest.mark.asyncio
async def test_namespace_blockers_ignore_mesh_injections_but_not_user_objects(monkeypatch):
    cluster = FakeCluster(admin=True)
    cluster.add(
        "lens-deploy-01",
        _object("ConfigMap", "istio-ca-root-cert"),
        _object("ConfigMap", "istio-ca-crl"),
        _object("ConfigMap", "openshift-service-ca.crt"),
    )
    assert await pool.namespace_blockers(cluster, "lens-deploy-01") == []

    cluster.add("lens-deploy-01", _object("ConfigMap", "mesh-policy"))
    assert await pool.namespace_blockers(cluster, "lens-deploy-01") == ["configmap/mesh-policy"]
    monkeypatch.setenv("LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS", "configmap/mesh-policy")
    assert await pool.namespace_blockers(cluster, "lens-deploy-01") == []

    cluster.add("lens-deploy-01", _object("ConfigMap", "user-config"))
    assert await pool.namespace_blockers(cluster, "lens-deploy-01") == ["configmap/user-config"]


@pytest.mark.asyncio
async def test_release_after_failed_attempt_deletes_lens_satellite_pvc_and_returns_available():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    cluster.add(
        namespace,
        _object(
            "PersistentVolumeClaim",
            "prism-storage-storage-sat",
            namespace=namespace,
            labels={"prism.ai/storage-volume-id": "storage-sat"},
        ),
    )
    # A failed run before an execution exists: no adapter cleanup was possible.
    warning = await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=False, runner=cluster)

    assert warning is None
    assert _states()[namespace] == "available"
    remaining = [item for item in cluster.namespaces[namespace] if item["kind"] == "PersistentVolumeClaim"]
    assert remaining == []


@pytest.mark.asyncio
async def test_refresh_pool_self_heals_a_lens_satellite_pvc_without_a_lease():
    cluster = FakeCluster(admin=True)
    cluster.add(
        "lens-deploy-01",
        _object(
            "PersistentVolumeClaim",
            "prism-storage-storage-sat",
            namespace="lens-deploy-01",
            labels={"prism.ai/storage-volume-id": "storage-sat"},
        ),
    )
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert _states()["lens-deploy-01"] == "unavailable"

    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"
    remaining = [item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"]
    assert remaining == []


@pytest.mark.asyncio
async def test_refresh_pool_keeps_a_foreign_pvc_and_marks_the_namespace_unavailable():
    cluster = FakeCluster(admin=True)
    cluster.add(
        "lens-deploy-01",
        _object("PersistentVolumeClaim", "foreign-pvc", namespace="lens-deploy-01"),
    )
    await pool.ensure_pool(CLUSTER, runner=cluster)
    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "unavailable"
    assert "foreign-pvc" in (pool._dao().get(CLUSTER, "lens-deploy-01").detail or "")
    remaining = [item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"]
    assert len(remaining) == 1


@pytest.mark.asyncio
async def test_cancel_releases_the_claim_after_deleting_lens_satellite_pvc():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    cluster.add(
        namespace,
        _object(
            "PersistentVolumeClaim",
            "prism-storage-storage-sat",
            namespace=namespace,
            labels={"prism.ai/storage-volume-id": "storage-sat"},
        ),
    )

    result = await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)

    assert result["released"] is True
    assert result["available"] is True
    assert _states()[namespace] == "available"
    remaining = [item for item in cluster.namespaces[namespace] if item["kind"] == "PersistentVolumeClaim"]
    assert remaining == []


def _ready_satellite_volume():
    from llm_d_lens.storage.contracts import LocalDiskSpec, StorageVolume, StorageVolumeKind, StorageVolumeStatus
    from llm_d_lens.storage.store import default_store

    store = default_store()
    existing = store.get("storage-base1")
    if existing is not None:
        return existing
    volume = StorageVolume(
        id="storage-base1",
        clusterId=CLUSTER,
        name="cache",
        kind=StorageVolumeKind.LOCAL_DISK,
        status=StorageVolumeStatus.READY,
        capacity="10Gi",
        readOnly=False,
        localDisk=LocalDiskSpec(hostPath="/data/models", namespace="lens-system-a"),
        pvcName="prism-storage-storage-base1",
    )
    store.create(volume)
    return volume


def _satellite_pvc(volume, *, phase: str):
    from llm_d_lens.storage.service import _pvc_name

    namespace = "lens-deploy-01"
    pvc = _object(
        "PersistentVolumeClaim",
        volume.pvc_name,
        namespace=namespace,
        labels={
            "prism.ai/storage-volume-id": volume.id,
            "prism.ai/storage-mount-namespace": namespace,
        },
    )
    pvc["spec"] = {"volumeName": f"{_pvc_name(volume)}-mnt-{namespace}"[:253].rstrip("-")}
    pvc["status"] = {"phase": phase}
    return pvc


@pytest.mark.asyncio
async def test_bound_satellite_pvc_of_a_live_volume_is_baseline_storage():
    volume = _ready_satellite_volume()
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _satellite_pvc(volume, phase="Bound"))
    await pool.ensure_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"

    cleanup = await pool.clean_namespace_resources(cluster, "lens-deploy-01")
    assert cleanup["deleted"] == []
    assert any(item["kind"] == "PersistentVolumeClaim" for item in cluster.namespaces["lens-deploy-01"])

    warning = await pool.release_after_cleanup(CLUSTER, "lens-deploy-01", cleaned_up=True, runner=cluster)
    assert warning is None
    assert _states()["lens-deploy-01"] == "available"
    assert any(item["kind"] == "PersistentVolumeClaim" for item in cluster.namespaces["lens-deploy-01"])


@pytest.mark.asyncio
async def test_satellite_pvc_of_a_deleted_volume_stays_pool_baseline():
    from llm_d_lens.storage.store import default_store

    volume = _ready_satellite_volume()
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _satellite_pvc(volume, phase="Bound"))
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert _states()["lens-deploy-01"] == "available"

    default_store().delete(volume.id)
    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"
    remaining = [item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"]
    assert len(remaining) == 1
    assert not any(call[:3] == ["kubectl", "delete", "persistentvolumeclaim"] for call in cluster.calls)


@pytest.mark.asyncio
async def test_pending_satellite_pvc_of_a_live_volume_is_baseline_storage():
    volume = _ready_satellite_volume()
    cluster = FakeCluster(admin=True)
    cluster.add("lens-deploy-01", _satellite_pvc(volume, phase="Pending"))
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert _states()["lens-deploy-01"] == "available"

    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"
    remaining = [item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"]
    assert len(remaining) == 1
    assert not any(call[:3] == ["kubectl", "delete", "persistentvolumeclaim"] for call in cluster.calls)


@pytest.mark.asyncio
async def test_one_refresh_heals_a_namespace_cached_available_with_a_lens_leftover():
    volume = _ready_satellite_volume()
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert _states()["lens-deploy-01"] == "available"
    # Simulate a Lens-labelled non-satellite leftover appearing after the cache
    # was written: it is not satellite baseline storage, so one refresh heals it.
    cluster.add(
        "lens-deploy-01",
        _object(
            "PersistentVolumeClaim",
            "lens-orphan-leftover",
            namespace="lens-deploy-01",
            labels={"prism.ai/storage-volume-id": volume.id},
        ),
    )

    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"
    assert [item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"] == []


@pytest.mark.asyncio
async def test_two_bound_satellite_pvcs_for_different_volumes_coexist_as_baseline():
    from llm_d_lens.storage.contracts import LocalDiskSpec, StorageVolume, StorageVolumeKind, StorageVolumeStatus
    from llm_d_lens.storage.store import default_store

    volume_one = _ready_satellite_volume()
    store = default_store()
    volume_two = store.get("storage-base2") or store.create(
        StorageVolume(
            id="storage-base2",
            clusterId=CLUSTER,
            name="cache-two",
            kind=StorageVolumeKind.LOCAL_DISK,
            status=StorageVolumeStatus.READY,
            capacity="10Gi",
            readOnly=False,
            localDisk=LocalDiskSpec(hostPath="/data/models2", namespace="lens-system-a"),
            pvcName="prism-storage-storage-base2",
        )
    )
    cluster = FakeCluster(admin=True)
    cluster.add(
        "lens-deploy-01",
        _satellite_pvc(volume_one, phase="Bound"),
        _satellite_pvc(volume_two, phase="Bound"),
    )
    await pool.ensure_pool(CLUSTER, runner=cluster)

    assert _states()["lens-deploy-01"] == "available"
    cleanup = await pool.clean_namespace_resources(cluster, "lens-deploy-01")
    assert cleanup["deleted"] == []
    assert len([item for item in cluster.namespaces["lens-deploy-01"] if item["kind"] == "PersistentVolumeClaim"]) == 2


@pytest.mark.asyncio
async def test_pool_namespace_ownership_uses_claim_lease_and_other_executions(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    namespace = "lens-deploy-01"
    cluster.put_lease(namespace, pool.holder_identity(CLUSTER, "draft-D"), state="occupied")

    owned, detail = await pool.pool_namespace_owned_by(
        CLUSTER, namespace, draft_id="draft-D", execution_id="exec-D", runner=cluster
    )
    assert owned is True and detail == ""

    owned, detail = await pool.pool_namespace_owned_by(
        CLUSTER, namespace, draft_id="draft-C", execution_id="exec-C", runner=cluster
    )
    assert owned is False
    assert "another Lens claim" in detail

    # Lease absent: another non-terminal execution keeps it owned elsewhere.
    cluster.namespaces[namespace] = [item for item in cluster.namespaces[namespace] if item["kind"] != "Lease"]
    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_kw: "deployment execution exec-X")
    owned, detail = await pool.pool_namespace_owned_by(
        CLUSTER, namespace, draft_id="draft-D", execution_id="exec-D", runner=cluster
    )
    assert owned is False
    assert "exec-X" in detail

    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_kw: None)
    owned, detail = await pool.pool_namespace_owned_by(
        CLUSTER, namespace, draft_id="draft-D", execution_id="exec-D", runner=cluster
    )
    assert owned is True and detail == ""


@pytest.mark.asyncio
async def test_pool_prepared_namespace_ignores_a_stale_marker_for_ownership(monkeypatch):
    from llm_d_lens.deploy.contracts import DeploymentCleanupNotAttemptedError
    from llm_d_lens.deploy.providers.configuration_manifest import ConfigurationManifestAdapter

    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    namespace = "lens-deploy-01"

    def _runner_should_not_run(*_args, **_kwargs):
        raise AssertionError("pool ownership must not read the bootstrap marker")

    adapter = ConfigurationManifestAdapter(
        None,
        _runner_should_not_run,
        "lens-deploy",
        1,
    )
    artifact = SimpleNamespace(
        deployment_contract={
            "preparedNamespace": {
                "metadata": {"labels": {"lens.io/prepared-request": "153a7416"}},
            }
        }
    )
    execution = {
        "namespace": namespace,
        "_lens_execution_id": "exec-D",
        "_lens_draft_id": "draft-D",
        "provenance": {"cluster_server_id": CLUSTER, "namespace_claim_id": "draft-D"},
    }
    cluster.put_lease(namespace, pool.holder_identity(CLUSTER, "draft-D"), state="occupied")
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: cluster)

    await adapter._check_prepared_namespace(execution, artifact)

    cluster.put_lease(namespace, pool.holder_identity(CLUSTER, "draft-C"), state="occupied")
    with pytest.raises(DeploymentCleanupNotAttemptedError):
        await adapter._check_prepared_namespace(execution, artifact)


@pytest.mark.asyncio
async def test_pool_prepared_namespace_recovers_without_a_lease_and_no_other_execution(monkeypatch):
    from llm_d_lens.deploy.providers.configuration_manifest import ConfigurationManifestAdapter

    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    namespace = "lens-deploy-01"
    adapter = ConfigurationManifestAdapter(None, lambda *_a: (_ for _ in ()).throw(AssertionError()), "lens-deploy", 1)
    artifact = SimpleNamespace(
        deployment_contract={"preparedNamespace": {"metadata": {"labels": {"lens.io/prepared-request": "old"}}}}
    )
    execution = {
        "namespace": namespace,
        "_lens_execution_id": "exec-dd34a22a",
        "_lens_draft_id": "draft-D",
        "provenance": {"cluster_server_id": CLUSTER, "namespace_claim_id": "draft-D"},
    }
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: cluster)
    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_kw: None)

    await adapter._check_prepared_namespace(execution, artifact)


@pytest.mark.asyncio
async def test_namespace_referenced_by_a_ready_execution_is_not_available(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_kw: "deployment execution exec-ready")

    await pool.refresh_pool(CLUSTER, runner=cluster)

    entry = pool._dao().get(CLUSTER, "lens-deploy-01")
    assert entry.state.value == "unavailable"
    assert "exec-ready" in (entry.detail or "")


def test_generated_bash_regex_executes_and_keeps_baseline_and_satellite_objects(monkeypatch, tmp_path):
    """The generated regex must be POSIX ERE for grep -E and bash [[ =~ ]].

    An unquoted PCRE pattern used to make grep fail (deleting everything) and
    allowed command substitution through an environment baseline entry.
    """
    marker = tmp_path / "pwned"
    monkeypatch.setattr(
        pool,
        "_live_satellite_pvc_refs",
        lambda: ["persistentvolumeclaim/prism-storage-storage-abc"],
    )
    monkeypatch.setenv(
        "LENS_DEPLOY_NAMESPACE_BASELINE_OBJECTS",
        f"configmap/mesh policy,configmap/evil $(touch {marker})",
    )
    objects = [
        "serviceaccount/default",
        "serviceaccount/builder",
        "serviceaccount/deployer",
        "configmap/kube-root-ca.crt",
        "configmap/lens-deployment-bootstrap",
        "secret/default-token-xyz",
        "secret/builder-dockercfg-abc",
        "lease.coordination.k8s.io/lens-namespace-claim",
        "persistentvolumeclaim/prism-storage-storage-abc",
        "configmap/mesh policy",
        f"configmap/evil $(touch {marker})",
        "deployment.apps/model",
        "service/model",
        # A satellite whose storage volume is not registered yet (for example a
        # fresh admin pre-creation) is still baseline storage.
        "persistentvolumeclaim/prism-storage-unregistered",
    ]
    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'case "$1" in\n'
        "  api-resources)\n"
        "    printf '%s\\n' configmaps deployments.apps leases.coordination.k8s.io "
        "persistentvolumeclaims secrets serviceaccounts services;;\n"
        "  get)\n"
        '    if [ "$2" = persistentvolumeclaim ]; then\n'
        "      printf '%s\\n' 'lens-deploy-03|prism-storage-unregistered';\n"
        "    else\n"
        "      printf '%s\\n' \"$FAKE_OBJECTS\";\n"
        "    fi;;\n"
        '  delete) printf \'%s\\n\' "$2" >> "$FAKE_DELETE_LOG";;\n'
        "  *) exit 0;;\n"
        "esac\n"
    )
    fake_kubectl.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_OBJECTS": "\n".join(objects),
        "FAKE_DELETE_LOG": str(tmp_path / "deletes.log"),
    }

    grep_script = (
        "set -euo pipefail\n"
        + pool._bash_helpers(pool._live_satellite_pvc_refs())
        + '\nprintf "%s\\n" "$FAKE_OBJECTS" | grep -Ev "$BASELINE_OBJECTS_RE" || true\n'
    )
    grep_result = subprocess.run(["bash", "-c", grep_script], env=env, text=True, capture_output=True, check=False)
    assert grep_result.returncode == 0, grep_result.stderr
    survivors = set(grep_result.stdout.splitlines())
    assert {"deployment.apps/model", "service/model"} <= survivors
    # The name regex alone does not know unregistered satellites; only the
    # label-based helper used by real self-heal/cleanup does.
    assert "persistentvolumeclaim/prism-storage-unregistered" in survivors
    for baseline in (
        "serviceaccount/default",
        "configmap/kube-root-ca.crt",
        "secret/default-token-xyz",
        "lease.coordination.k8s.io/lens-namespace-claim",
        "persistentvolumeclaim/prism-storage-storage-abc",
        "configmap/mesh policy",
        f"configmap/evil $(touch {marker})",
    ):
        assert baseline not in survivors, baseline

    cleanup_script = "set -euo pipefail\n" + "\n".join(pool.bash_namespace_cleanup_lines("lens-deploy-03"))
    cleanup_result = subprocess.run(
        ["bash", "-c", cleanup_script], env=env, text=True, capture_output=True, check=False
    )
    assert cleanup_result.returncode == 0, cleanup_result.stderr
    deleted = (tmp_path / "deletes.log").read_text().splitlines()
    assert "deployment.apps/model" in deleted
    assert "service/model" in deleted
    for baseline in objects[:11]:
        assert baseline not in deleted, baseline
    # A satellite kept in the cluster by the label selector is never deleted,
    # whether or not its storage-volume record exists yet.
    assert "persistentvolumeclaim/prism-storage-unregistered" not in deleted
    assert not marker.exists()


def test_list_namespace_usage_filters_by_cluster(monkeypatch):
    from llm_d_lens.deploy import executions
    from llm_d_lens.deploy.contracts import DeploymentStatus

    class _Store:
        def list_runs(self):
            return [
                SimpleNamespace(
                    provenance={"cluster_server_id": "cluster-a"},
                    cases=[SimpleNamespace(execution_id="exec-a")],
                )
            ]

        def get_execution(self, execution_id):
            assert execution_id == "exec-a"
            return SimpleNamespace(
                status=DeploymentStatus.READY,
                namespace="lens-deploy-01",
                provenance={"cluster_server_id": "cluster-a"},
            )

    monkeypatch.setattr(executions, "_store", _Store())

    assert executions.list_namespace_usage("lens-deploy-01", cluster_id="cluster-a") == ["exec-a"]
    assert executions.list_namespace_usage("lens-deploy-01", cluster_id="cluster-b") == []
    assert pool.deployment_reference("cluster-b", "lens-deploy-01") is None


@pytest.mark.asyncio
async def test_release_claim_cleans_while_holding_the_lease_and_uses_claim_time(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    # A Role created after the claim time is deployment content (not baseline);
    # it must keep the namespace unavailable instead of being ignored.
    cluster.add(
        namespace,
        _object(
            "Role",
            "app-created",
            creationTimestamp=(datetime.now(UTC) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    seen_leases: list[bool] = []

    async def _observe_cleanup(runner, ns, *, lens_only=False):
        seen_leases.append(cluster.lease(ns) is not None)
        return {"cleaned_up": True, "deleted": []}

    monkeypatch.setattr(pool, "clean_namespace_resources", _observe_cleanup)

    result = await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)

    assert seen_leases == [True]
    assert result["released"] is True
    assert result["available"] is False
    assert "role/app-created" in result["detail"]
    assert cluster.lease(namespace) is None
    assert _states()[namespace] == "unavailable"


@pytest.mark.asyncio
async def test_release_after_cleanup_does_not_overwrite_state_when_another_holder_wins(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]

    async def _takeover(runner, ns, lease):
        cluster.put_lease(ns, "other-instance/other-cluster/draft")
        return False

    monkeypatch.setattr(pool, "_delete_lease", _takeover)

    warning = await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=True, runner=cluster)

    assert warning and "left untouched" in warning
    entry = pool._dao().get(CLUSTER, namespace)
    assert entry.state.value == "locked"
    assert entry.holder_draft_id == claim["claimId"]


@pytest.mark.asyncio
async def test_refresh_pool_never_cleans_a_namespace_with_a_live_lease(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    namespace = "lens-deploy-01"
    cluster.put_lease(namespace, f"{INSTANCE}/{CLUSTER}/draft", state="occupied")
    cluster.add(
        namespace,
        {
            **_object("PersistentVolumeClaim", "prism-storage-orphan", namespace=namespace),
            "metadata": {
                "name": "prism-storage-orphan",
                "namespace": namespace,
                "labels": {"prism.ai/storage-volume-id": "deleted-volume"},
            },
        },
    )
    cleaned: list[str] = []

    async def _clean(runner, ns, *, lens_only=False):
        cleaned.append(ns)
        return {"cleaned_up": True, "deleted": ["pvc/prism-storage-orphan"]}

    monkeypatch.setattr(pool, "clean_namespace_resources", _clean)

    await pool.refresh_pool(CLUSTER, runner=cluster)

    assert namespace not in cleaned


@pytest.mark.asyncio
async def test_refresh_pool_skips_referenced_namespaces_and_reobserves_only_cleaned_ones(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    first, second = "lens-deploy-01", "lens-deploy-02"
    cluster.add(first, _object("Deployment", "leftover"))
    cluster.add(second, _object("Deployment", "leftover"))
    await pool._observe(CLUSTER, [first, second], cluster)
    assert _states()[first] == _states()[second] == "unavailable"
    monkeypatch.setattr(
        pool,
        "deployment_reference",
        lambda _cid, ns, **_kw: "deployment execution exec-x" if ns == first else None,
    )
    observed: list[list[str]] = []
    original_observe = pool._observe

    async def _record(cluster_id, namespaces, runner, **kwargs):
        observed.append(list(namespaces))
        return await original_observe(cluster_id, namespaces, runner, **kwargs)

    monkeypatch.setattr(pool, "_observe", _record)

    async def _clean(runner, ns, *, lens_only=False):
        return {"cleaned_up": True, "deleted": ["deployment.apps/leftover"]}

    monkeypatch.setattr(pool, "clean_namespace_resources", _clean)

    await pool.refresh_pool(CLUSTER, runner=cluster)

    # The initial observation covers the whole pool; the second covers only the
    # namespace that self-heal actually cleaned.
    assert observed[0] == [pool.pool_namespace_name(n) for n in range(1, 21)]
    assert observed[1] == [second]


@pytest.mark.asyncio
async def test_delete_lease_uses_resource_version_cas_and_never_raw_delete(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    current = await pool.read_lease(cluster, namespace)
    assert current is not None

    assert await pool._delete_lease(cluster, namespace, current) is True

    patch_calls = [argv for argv in cluster.calls if argv[:3] == ["kubectl", "patch", "lease"]]
    delete_calls = [argv for argv in cluster.calls if argv[:3] == ["kubectl", "delete", "lease"]]
    assert patch_calls
    patch_body = patch_calls[0][patch_calls[0].index("-p") + 1]
    assert current.resource_version in patch_body
    assert delete_calls and "--raw" not in delete_calls[0]
    assert cluster.lease(namespace) is None


@pytest.mark.asyncio
async def test_delete_lease_refuses_a_stale_resource_version():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    stale = await pool.read_lease(cluster, namespace)
    assert stale is not None
    # Another holder renews/takes the Lease after we read it.
    cluster.put_lease(namespace, "other-instance/other-cluster/draft")

    assert await pool._delete_lease(cluster, namespace, stale) is False
    assert cluster.lease(namespace) is not None
    assert not any(argv[:3] == ["kubectl", "delete", "lease"] for argv in cluster.calls)


@pytest.mark.asyncio
async def test_release_claim_refuses_an_occupied_lease_even_when_the_cache_is_locked():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    cluster.put_lease(namespace, f"{INSTANCE}/{CLUSTER}/{claim['claimId']}", state="occupied")

    result = await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)

    assert result["released"] is False
    assert "occupied" in result["detail"].lower()
    assert cluster.lease(namespace) is not None


@pytest.mark.asyncio
async def test_guard_recreates_a_lease_that_disappears_during_renewal(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    original_update = pool._update_lease

    async def _vanish(runner, ns, lease, **kwargs):
        cluster.namespaces[ns] = [item for item in cluster.namespaces[ns] if item["kind"] != "Lease"]
        return await original_update(runner, ns, lease, **kwargs)

    monkeypatch.setattr(pool, "_update_lease", _vanish)

    lease, held, reason = await pool._guard_claim_for_cleanup(cluster, CLUSTER, namespace, claim["claimId"])

    assert held is True and reason is None
    assert lease is not None and lease.holder.endswith(claim["claimId"])
    assert cluster.lease(namespace) is not None


@pytest.mark.asyncio
async def test_release_claim_releases_the_guard_lease_when_cleanup_raises(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)

    assert cluster.lease(namespace) is None


@pytest.mark.asyncio
async def test_release_after_cleanup_releases_the_guard_lease_when_cleanup_raises(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    monkeypatch.setattr(pool, "deployment_reference", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        await pool.release_after_cleanup(CLUSTER, namespace, cleaned_up=True, runner=cluster)

    assert cluster.lease(namespace) is None


@pytest.mark.asyncio
async def test_release_claim_losing_the_guard_create_race_does_not_clean_or_touch_the_winner(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    # The Lease disappeared, then another Lens instance won the re-create race.
    cluster.namespaces[namespace] = [item for item in cluster.namespaces[namespace] if item["kind"] != "Lease"]
    cluster.fail_lease_create.add(namespace)
    cleaned: list[str] = []

    async def _clean(_runner, ns, *, lens_only=False):
        cleaned.append(ns)
        return {"cleaned_up": True, "deleted": []}

    monkeypatch.setattr(pool, "clean_namespace_resources", _clean)

    result = await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)

    assert result["released"] is False
    assert "another Lens claim" in result["detail"]
    assert cleaned == []
    lease = cluster.lease(namespace)
    assert lease is not None and lease["spec"]["holderIdentity"] == "racer-instance/other/draft"
    entry = pool._dao().get(CLUSTER, namespace)
    assert entry.state.value == "locked"
    assert entry.holder_draft_id == claim["claimId"]


@pytest.mark.asyncio
async def test_pool_admin_script_reports_failures_and_continues_with_remaining_namespaces(monkeypatch, tmp_path):
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    cluster = FakeCluster(admin=False, accessible=set(), crbs=None)
    entries = [
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-01",
            number=1,
            state=PoolNamespaceState.PENDING_AUTHORIZATION,
            exists=False,
        ),
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace="lens-deploy-02",
            number=2,
            state=PoolNamespaceState.PENDING_AUTHORIZATION,
            exists=False,
        ),
    ]
    rendered = await pool.render_pool_admin_script(CLUSTER, entries, runner=cluster)
    script = rendered["script"]
    assert "FAILED_TARGETS=()" in script
    assert "FAILED_TARGETS+=(lens-deploy-02)" in script or "FAILED_TARGETS+=(" in script
    assert "exit 1" in script

    log = tmp_path / "kubectl.log"
    fake_kubectl = tmp_path / "kubectl"
    fake_kubectl.write_text(
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'printf "%s\\n" "$*" >> "$FAKE_KUBECTL_LOG"\n'
        'case " $* " in\n'
        '  *" lens-deploy-02 "*) exit 1;;\n'
        "esac\n"
        'if [ "$1" = "get" ] && [ "$2" = "namespace" ]; then exit 0; fi\n'
        'if [ "$1" = "create" ] && [ "$2" = "configmap" ]; then\n'
        '  printf "apiVersion: v1\\nkind: ConfigMap\\nmetadata:\\n  name: lens-deployment-bootstrap\\n"\n'
        "  exit 0\n"
        "fi\n"
        "cat >/dev/null 2>&1 || true\n"
        "exit 0\n"
    )
    fake_kubectl.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_KUBECTL_LOG": str(log),
    }
    result = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, check=False)

    assert result.returncode != 0
    assert "lens-deploy-02" in result.stderr
    calls = log.read_text()
    assert "lens-deploy-01" in calls
    assert "lens-deploy-02" in calls


@pytest.mark.asyncio
async def test_owned_pool_claim_renew_and_release_require_the_owner(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)

    entry = await pool.acquire(CLUSTER, draft_id="draft-owned", owner_user_id="alice", runner=cluster)
    assert entry.owner_user_id == "alice"

    renewed = await pool.renew(CLUSTER, "draft-owned", owner_user_id="alice", runner=cluster)
    assert renewed["reallocated"] is False
    with pytest.raises(pool.NamespaceClaimNotFoundError):
        await pool.renew(CLUSTER, "draft-owned", owner_user_id="bob", runner=cluster)
    with pytest.raises(pool.NamespaceClaimNotFoundError):
        await pool.release_claim(CLUSTER, "draft-owned", owner_user_id="bob", runner=cluster)

    released = await pool.release_claim(CLUSTER, "draft-owned", owner_user_id="alice", runner=cluster)
    assert released["released"] is True
    assert _states()[entry.namespace] == "available"


@pytest.mark.asyncio
async def test_ownerless_legacy_claim_can_be_renewed_and_released(monkeypatch):
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    namespace = "lens-deploy-05"
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace=namespace,
            number=5,
            state=PoolNamespaceState.LOCKED,
            holder_draft_id="legacy-draft",
            owner_user_id=None,
        )
    )
    cluster.put_lease(namespace, pool.holder_identity(CLUSTER, "legacy-draft"), state="locked")

    renewed = await pool.renew(CLUSTER, "legacy-draft", owner_user_id="alice", runner=cluster)
    assert renewed["reallocated"] is False
    released = await pool.release_claim(CLUSTER, "legacy-draft", owner_user_id="alice", runner=cluster)
    assert released["released"] is True


@pytest.mark.asyncio
async def test_prepare_rollback_releases_an_owned_claim_through_the_real_pool(monkeypatch):
    from types import SimpleNamespace

    from llm_d_lens.deploy import application as deploy_application
    from llm_d_lens.deploy import prepared_plans
    from llm_d_lens.deploy.contracts import (
        DeployableConfiguration,
        DeploymentPoolNamespace,
        DeploymentRunCreateRequest,
        PoolNamespaceState,
    )
    from llm_d_lens.infrastructure.artifacts.manifests import configuration_checksum

    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    namespace, draft = "lens-deploy-01", "acquired-draft"
    pool._dao().save(
        DeploymentPoolNamespace(
            cluster_id=CLUSTER,
            namespace=namespace,
            number=1,
            state=PoolNamespaceState.LOCKED,
            holder_draft_id=draft,
            owner_user_id="alice",
        )
    )
    cluster.put_lease(namespace, pool.holder_identity(CLUSTER, draft), state="locked")

    content = {"model": {"name": "demo"}}
    configuration = DeployableConfiguration(
        type="baseline",
        format="helm",
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(content),
        content=content,
        provenance={"cluster_ref": {"id": CLUSTER}},
    )
    request = DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={"cluster_session_id": "session-1", "cluster_server_id": CLUSTER},
    )
    monkeypatch.setattr(
        prepared_plans,
        "require_active_session",
        lambda _sid: SimpleNamespace(id="session-1", server_id=CLUSTER),
    )
    monkeypatch.setattr(deploy_application, "cluster_deployment_source", lambda *_: {})

    class _RunCase:
        create_request = SimpleNamespace(
            request_id=draft,
            provenance={"_owner_user_id": "alice"},
            deployment_policy=SimpleNamespace(value={}),
        )
        source_configuration_ordinal = 0

    run = SimpleNamespace(cases=[_RunCase()], provenance={"_owner_user_id": "alice"})

    class _PlanService:
        def __init__(self, _store):
            pass

        def build_run(self, _request):
            return run

    class _Worker:
        async def prepare_case(self, _case):
            raise RuntimeError("render failed")

    class _Manager:
        store = SimpleNamespace()

        def _worker(self, _run):
            return _Worker()

    monkeypatch.setattr(prepared_plans, "DeploymentPlanService", _PlanService)

    with pytest.raises(RuntimeError, match="render failed"):
        await prepared_plans.prepare(_Manager(), request, owner_user_id="alice")

    entry = pool._dao().get(CLUSTER, namespace)
    assert entry is not None and entry.state == PoolNamespaceState.AVAILABLE
    assert entry.holder_draft_id is None
    assert await pool.read_lease(cluster, namespace) is None


@pytest.mark.asyncio
async def test_concurrent_expand_pool_serializes_and_adds_two_batches(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    assert len(pool._dao().list(CLUSTER)) == pool.INITIAL_POOL_SIZE

    first_started = asyncio.Event()
    allow_first = asyncio.Event()
    calls = 0
    original_caps = pool._cluster_capabilities

    async def _gated_caps(runner):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await allow_first.wait()
        return await original_caps(runner)

    monkeypatch.setattr(pool, "_cluster_capabilities", _gated_caps)

    first = asyncio.create_task(pool.expand_pool(CLUSTER, runner=cluster))
    await first_started.wait()
    # DB still has only the initial 20 entries when the second expand_pool is spawned.
    assert len(pool._dao().list(CLUSTER)) == pool.INITIAL_POOL_SIZE
    second = asyncio.create_task(pool.expand_pool(CLUSTER, runner=cluster))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # The second expand_pool must wait on the cluster lock rather than reading highest=20 concurrently.
    assert calls == 1

    allow_first.set()
    status_first, status_second = await asyncio.gather(first, second)

    expected_total = pool.INITIAL_POOL_SIZE + 2 * pool.EXPANSION_BATCH_SIZE
    assert len(pool._dao().list(CLUSTER)) == expected_total
    assert status_second["total"] == expected_total
    assert {status_first["total"], status_second["total"]} == {
        pool.INITIAL_POOL_SIZE + pool.EXPANSION_BATCH_SIZE,
        expected_total,
    }
    assert pool.pool_namespace_name(expected_total) in cluster.namespaces


@pytest.mark.asyncio
async def test_concurrent_ensure_and_expand_with_acquire_and_occupy_preserves_owner_and_occupied(monkeypatch):
    from llm_d_lens.deploy.contracts import PoolNamespaceState

    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)

    # 1. ensure_pool paused inside _observe blocks acquire until ensure_pool releases the cluster lock.
    observe_paused = asyncio.Event()
    allow_observe = asyncio.Event()
    original_observe = pool._observe
    observe_calls = 0
    lock_candidate_calls = 0
    original_lock_candidate = pool._lock_candidate

    async def _gated_observe(cluster_id, namespaces, runner, *, capabilities=None):
        nonlocal observe_calls
        observe_calls += 1
        if observe_calls == 1:
            observe_paused.set()
            await allow_observe.wait()
        return await original_observe(cluster_id, namespaces, runner, capabilities=capabilities)

    async def _tracked_lock_candidate(*args, **kwargs):
        nonlocal lock_candidate_calls
        lock_candidate_calls += 1
        return await original_lock_candidate(*args, **kwargs)

    monkeypatch.setattr(pool, "_observe", _gated_observe)
    monkeypatch.setattr(pool, "_lock_candidate", _tracked_lock_candidate)

    ensure_task = asyncio.create_task(pool.ensure_pool(CLUSTER, runner=cluster))
    await observe_paused.wait()
    acquire_task = asyncio.create_task(pool.acquire(CLUSTER, draft_id="draft-1", owner_user_id="alice", runner=cluster))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not acquire_task.done()
    assert lock_candidate_calls == 0
    allow_observe.set()
    await ensure_task
    claimed = await acquire_task
    assert claimed.owner_user_id == "alice"

    # 2a. occupy paused BEFORE _update_lease (Lease still LOCKED) blocks expand_pool's _observe on the lock.
    update_paused = asyncio.Event()
    allow_update = asyncio.Event()
    original_update_lease = pool._update_lease
    observe_calls_before_occupy = observe_calls

    async def _gated_update_lease(runner, namespace, lease, *, state=None):
        if state == pool.CLAIM_OCCUPIED:
            update_paused.set()
            await allow_update.wait()
        return await original_update_lease(runner, namespace, lease, state=state)

    monkeypatch.setattr(pool, "_update_lease", _gated_update_lease)

    occupy_task = asyncio.create_task(pool.occupy(CLUSTER, claimed.namespace, draft_id="draft-1", runner=cluster))
    await update_paused.wait()
    expand_task = asyncio.create_task(pool.expand_pool(CLUSTER, runner=cluster))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert observe_calls == observe_calls_before_occupy
    allow_update.set()

    await asyncio.gather(occupy_task, expand_task)

    entry = pool._dao().get(CLUSTER, claimed.namespace)
    assert entry is not None
    assert entry.state == PoolNamespaceState.OCCUPIED
    assert entry.holder_draft_id == "draft-1"
    assert entry.owner_user_id == "alice"

    # 2b. Reverse order: expand_pool paused AFTER _observe_accessible read a LOCKED Lease (before dao.save)
    # blocks occupy until _observe finishes, so stale LOCKED never overwrites OCCUPIED.
    claimed_2 = await pool.acquire(CLUSTER, draft_id="draft-2", owner_user_id="alice", runner=cluster)
    monkeypatch.setattr(pool, "_update_lease", original_update_lease)

    stale_snapshot_paused = asyncio.Event()
    allow_stale_snapshot = asyncio.Event()
    original_observe_accessible = pool._observe_accessible
    occupy_update_calls = 0

    async def _gated_observe_accessible(cluster_id, namespace, runner, *, types, discovery_error=None, old):
        observed_entry = await original_observe_accessible(
            cluster_id, namespace, runner, types=types, discovery_error=discovery_error, old=old
        )
        if namespace == claimed_2.namespace and observed_entry.state == PoolNamespaceState.LOCKED:
            stale_snapshot_paused.set()
            await allow_stale_snapshot.wait()
        return observed_entry

    async def _tracked_update_lease(runner, namespace, lease, *, state=None):
        nonlocal occupy_update_calls
        if state == pool.CLAIM_OCCUPIED:
            occupy_update_calls += 1
        return await original_update_lease(runner, namespace, lease, state=state)

    monkeypatch.setattr(pool, "_observe_accessible", _gated_observe_accessible)
    monkeypatch.setattr(pool, "_update_lease", _tracked_update_lease)

    expand_task_2 = asyncio.create_task(pool.expand_pool(CLUSTER, runner=cluster))
    await stale_snapshot_paused.wait()
    occupy_task_2 = asyncio.create_task(pool.occupy(CLUSTER, claimed_2.namespace, draft_id="draft-2", runner=cluster))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert occupy_update_calls == 0
    allow_stale_snapshot.set()

    await asyncio.gather(expand_task_2, occupy_task_2)

    entry_2 = pool._dao().get(CLUSTER, claimed_2.namespace)
    assert entry_2 is not None
    assert entry_2.state == PoolNamespaceState.OCCUPIED
    assert entry_2.holder_draft_id == "draft-2"
    assert entry_2.owner_user_id == "alice"


@pytest.mark.asyncio
async def test_release_claim_does_not_hold_lock_during_cleanup_and_respects_takeover(monkeypatch):
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.db.dao.user import UserDao
    from llm_d_lens.deploy.contracts import PoolNamespaceState

    UserDao().create(UserRecord(id="bob", username="bob"))
    UserDao().create(UserRecord(id="carol", username="carol"))

    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    first = await pool.acquire(CLUSTER, draft_id="draft-1", owner_user_id="alice", runner=cluster)

    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()

    async def _slow_clean(_runner, _ns, *, lens_only=False):
        cleanup_started.set()
        await allow_cleanup.wait()
        return {"cleaned_up": True, "deleted": []}

    monkeypatch.setattr(pool, "clean_namespace_resources", _slow_clean)

    original_release_guard = pool._release_guard_lease

    async def _release_guard_then_takeover(runner, cluster_id, namespace, draft_id, lease):
        released, taken_over = await original_release_guard(runner, cluster_id, namespace, draft_id, lease)
        await pool.acquire(cluster_id, draft_id="draft-3", owner_user_id="carol", runner=runner)
        return released, taken_over

    monkeypatch.setattr(pool, "_release_guard_lease", _release_guard_then_takeover)

    release_task = asyncio.create_task(pool.release_claim(CLUSTER, "draft-1", owner_user_id="alice", runner=cluster))
    await cleanup_started.wait()

    second = await asyncio.wait_for(
        pool.acquire(CLUSTER, draft_id="draft-2", owner_user_id="bob", runner=cluster),
        timeout=1.0,
    )
    assert second.namespace != first.namespace
    assert second.holder_draft_id == "draft-2"

    allow_cleanup.set()
    result = await release_task

    assert result == {
        "released": False,
        "claimId": "draft-1",
        "namespace": first.namespace,
        "detail": ("Another deployment acquired the namespace before cleanup finished; its state was left untouched."),
    }
    latest = pool._dao().get(CLUSTER, first.namespace)
    assert latest is not None
    assert latest.state == PoolNamespaceState.LOCKED
    assert latest.holder_draft_id == "draft-3"
    assert latest.owner_user_id == "carol"
    lease = cluster.lease(first.namespace)
    assert lease is not None and lease["spec"]["holderIdentity"] == pool.holder_identity(CLUSTER, "draft-3")


def test_cluster_locks_drops_unreferenced_locks_after_gc():
    cluster_id = "ephemeral-gc-cluster"
    lock = pool._cluster_lock(cluster_id)
    assert cluster_id in pool._cluster_locks
    assert pool._cluster_lock(cluster_id) is lock

    del lock
    gc.collect()

    assert cluster_id not in pool._cluster_locks
    fresh = pool._cluster_lock(cluster_id)
    assert isinstance(fresh, asyncio.Lock)
    pool._cluster_locks.clear()
    assert cluster_id not in pool._cluster_locks


@pytest.mark.asyncio
async def test_acquire_reruns_discovery_on_retry_after_transient_failure(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    calls = 0
    original_discover = pool.discover_namespaced_types

    async def _flaky_discover(runner):
        nonlocal calls
        calls += 1
        if calls == 1:
            return None, "Namespaced resource discovery is incomplete: timeout"
        return await original_discover(runner)

    monkeypatch.setattr(pool, "discover_namespaced_types", _flaky_discover)

    entry = await pool.acquire(CLUSTER, draft_id="draft-retry-discover", owner_user_id="alice", runner=cluster)

    assert calls >= 2
    assert entry.holder_draft_id == "draft-retry-discover"
    assert entry.state == pool.PoolNamespaceState.LOCKED


@pytest.mark.asyncio
async def test_renew_locks_dao_saves_and_does_not_deadlock_or_clobber_on_reallocation(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id="alice", runner=cluster)
    first_ns = claim["namespace"]
    draft_id = claim["claimId"]

    # When a concurrent acquirer takes the namespace in cluster + DAO before renew's fallback save,
    # renew must not clobber the new holder's DAO state and must reallocate via acquire without deadlocking.
    original_read_lease = pool.read_lease

    async def _takeover_on_read(runner, ns):
        lease = await original_read_lease(runner, ns)
        if ns == first_ns:
            cluster.put_lease(ns, "other-instance/other-cluster/winner", state="occupied")
            existing = pool._dao().get(CLUSTER, ns)
            pool._dao().save(
                existing.model_copy(
                    update={
                        "state": pool.PoolNamespaceState.OCCUPIED,
                        "holder_draft_id": "winner-draft",
                        "owner_user_id": "alice",
                    }
                )
            )
            return pool.LeaseView(cluster.lease(ns))
        return lease

    monkeypatch.setattr(pool, "read_lease", _takeover_on_read)

    moved = await asyncio.wait_for(
        pool.renew(CLUSTER, draft_id, owner_user_id="alice", runner=cluster),
        timeout=2.0,
    )

    assert moved["reallocated"] is True
    assert moved["namespace"] != first_ns
    preserved = pool._dao().get(CLUSTER, first_ns)
    assert preserved is not None
    assert preserved.holder_draft_id == "winner-draft"
    assert preserved.owner_user_id == "alice"


@pytest.mark.asyncio
async def test_release_after_cleanup_protects_concurrent_acquirer_on_not_held_and_final_save(monkeypatch):
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.db.dao.user import UserDao

    UserDao().create(UserRecord(id="bob", username="bob"))
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)

    # 1. At `not held`: if another holder acquired the namespace in DAO before _observe_accessible saves,
    # release_after_cleanup must leave the new holder's DAO state (including owner_user_id) intact.
    claim_1 = await pool.claim(CLUSTER, owner_user_id="alice", runner=cluster)
    ns_1 = claim_1["namespace"]
    cluster.put_lease(ns_1, pool.holder_identity(CLUSTER, "draft-bob"), state="locked")
    entry_1 = pool._dao().get(CLUSTER, ns_1)
    pool._dao().save(entry_1.model_copy(update={"holder_draft_id": "draft-bob", "owner_user_id": "bob"}))

    warning_1 = await pool.release_after_cleanup(
        CLUSTER, ns_1, cleaned_up=True, draft_id=claim_1["claimId"], runner=cluster
    )
    assert warning_1 and "acquired by another deployment" in warning_1
    latest_1 = pool._dao().get(CLUSTER, ns_1)
    assert latest_1 is not None
    assert latest_1.holder_draft_id == "draft-bob"
    assert latest_1.owner_user_id == "bob"

    # 2. At final save after _release_guard_lease succeeds (including when draft_id=None / guard_draft=None),
    # if a concurrent acquire takes the namespace before the final DAO save, it must not be overwritten.
    ns_2 = "lens-deploy-02"
    cluster.put_lease(ns_2, f"{INSTANCE}/{CLUSTER}/", state="occupied")
    original_release_guard = pool._release_guard_lease

    async def _release_then_acquire(runner, cluster_id, ns, draft_id, lease):
        released, taken_over = await original_release_guard(runner, cluster_id, ns, draft_id, lease)
        if ns == ns_2:
            await pool.acquire(cluster_id, draft_id="draft-carol", owner_user_id="bob", runner=runner)
        return released, taken_over

    monkeypatch.setattr(pool, "_release_guard_lease", _release_then_acquire)
    # Force acquire to pick ns_2 by marking ns_1 unavailable/locked first.
    warning_2 = await pool.release_after_cleanup(CLUSTER, ns_2, cleaned_up=True, draft_id=None, runner=cluster)

    assert warning_2 and "acquired by another deployment" in warning_2
    latest_2 = pool._dao().get(CLUSTER, ns_2)
    assert latest_2 is not None
    assert latest_2.holder_draft_id == "draft-carol"
    assert latest_2.owner_user_id == "bob"

    # 3. At final save, a freshly observed foreign claim (holder_draft_id=None, state=OCCUPIED)
    # must also be preserved rather than overwritten.
    ns_3 = "lens-deploy-03"
    claim_3 = await pool.acquire(CLUSTER, draft_id="draft-erin", owner_user_id="alice", runner=cluster)
    assert claim_3.namespace == ns_3

    async def _release_then_foreign_observe(runner, cluster_id, ns, draft_id, lease):
        released, taken_over = await original_release_guard(runner, cluster_id, ns, draft_id, lease)
        if ns == ns_3:
            cluster.put_lease(ns_3, "foreign-instance/other-cluster/foreign-draft", state="occupied")
            existing_3 = pool._dao().get(cluster_id, ns_3)
            pool._dao().save(
                existing_3.model_copy(
                    update={
                        "state": pool.PoolNamespaceState.OCCUPIED,
                        "holder_draft_id": None,
                        "owner_user_id": None,
                        "detail": "Held by another Lens instance or cluster registration",
                    }
                )
            )
        return released, taken_over

    monkeypatch.setattr(pool, "_release_guard_lease", _release_then_foreign_observe)
    warning_3 = await pool.release_after_cleanup(CLUSTER, ns_3, cleaned_up=True, draft_id="draft-erin", runner=cluster)
    assert warning_3 and "acquired by another deployment" in warning_3
    latest_3 = pool._dao().get(CLUSTER, ns_3)
    assert latest_3 is not None
    assert latest_3.state == pool.PoolNamespaceState.OCCUPIED
    assert latest_3.holder_draft_id is None


@pytest.mark.asyncio
async def test_renew_restores_holder_draft_id_when_syncing_occupied_from_stale_dao(monkeypatch):
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id="alice", runner=cluster)
    ns = claim["namespace"]
    draft_id = claim["claimId"]
    cluster.put_lease(ns, pool.holder_identity(CLUSTER, draft_id), state="occupied")

    # Simulate a stale DAO get returning holder_draft_id=None while _claim_entry still found the draft.
    dao = pool._dao()
    entry = dao.get(CLUSTER, ns)
    stale_dao = SimpleNamespace(
        find_by_draft=dao.find_by_draft,
        get=lambda cid, namespace: (
            entry.model_copy(update={"holder_draft_id": None, "state": pool.PoolNamespaceState.LOCKED})
            if (cid, namespace) == (CLUSTER, ns)
            else dao.get(cid, namespace)
        ),
        save=dao.save,
    )
    monkeypatch.setattr(pool, "_dao", lambda: stale_dao)

    renewed = await pool.renew(CLUSTER, draft_id, owner_user_id="alice", runner=cluster)

    assert renewed["claimId"] == draft_id
    assert renewed["state"] == "occupied"
    saved = dao.get(CLUSTER, ns)
    assert saved is not None
    assert saved.state == pool.PoolNamespaceState.OCCUPIED
    assert saved.holder_draft_id == draft_id
    assert saved.owner_user_id == "alice"


@pytest.mark.asyncio
async def test_allocate_for_request_uses_the_supplied_claim_instead_of_acquiring(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claimed = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    other = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    assert other["namespace"] != claimed["namespace"]

    request = SimpleNamespace(
        request_id="req-claim",
        provenance={"cluster_server_id": CLUSTER, "namespace_claim_id": claimed["claimId"]},
        deployment_policy=SimpleNamespace(value={}),
    )
    assert await pool.allocate_for_request(request) == claimed["namespace"]


@pytest.mark.asyncio
async def test_allocate_for_request_rejects_a_released_claim_without_touching_another_namespace(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    await pool.release_claim(CLUSTER, claim["claimId"], owner_user_id=None, runner=cluster)
    before = {namespace: [item["kind"] for item in items] for namespace, items in cluster.namespaces.items()}

    request = SimpleNamespace(
        request_id="req-released",
        provenance={"cluster_server_id": CLUSTER, "namespace_claim_id": claim["claimId"]},
        deployment_policy=SimpleNamespace(value={}),
    )
    with pytest.raises(pool.NamespaceClaimLostError):
        await pool.allocate_for_request(request)

    after = {namespace: [item["kind"] for item in items] for namespace, items in cluster.namespaces.items()}
    assert before == after


@pytest.mark.asyncio
async def test_claimed_occupy_never_takes_over_an_expired_foreign_lease():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = claim["namespace"]
    expired = datetime.now(UTC) - timedelta(seconds=pool.lease_duration_seconds() + 60)
    cluster.put_lease(namespace, "other-instance/other/draft", renewed=expired)
    version = cluster.lease(namespace)["metadata"]["resourceVersion"]

    with pytest.raises(pool.NamespaceClaimLostError, match="held by another deployment"):
        await pool.occupy(CLUSTER, namespace, draft_id=claim["claimId"], runner=cluster, claimed=True)

    assert cluster.lease(namespace)["spec"]["holderIdentity"] == "other-instance/other/draft"
    assert cluster.lease(namespace)["metadata"]["resourceVersion"] == version


@pytest.mark.asyncio
async def test_resolve_claim_accepts_an_occupied_claim_for_the_same_draft(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    await pool.occupy(CLUSTER, claim["namespace"], draft_id=claim["claimId"], runner=cluster, claimed=True)

    assert pool._dao().get(CLUSTER, claim["namespace"]).state == pool.PoolNamespaceState.OCCUPIED
    assert pool.resolve_claim(CLUSTER, claim["claimId"], owner_user_id=None) == claim["namespace"]
    request = SimpleNamespace(
        request_id="req-resume",
        provenance={"cluster_server_id": CLUSTER, "namespace_claim_id": claim["claimId"]},
        deployment_policy=SimpleNamespace(value={}),
    )
    assert await pool.allocate_for_request(request) == claim["namespace"]

    with pytest.raises(pool.NamespaceClaimLostError):
        pool.resolve_claim(CLUSTER, "different-draft", owner_user_id=None)


@pytest.mark.asyncio
async def test_allocate_for_request_refuses_an_occupied_claim_with_an_active_execution(monkeypatch):
    cluster = FakeCluster(admin=True)
    monkeypatch.setattr(pool, "_runner_for", lambda _cid, runner=None: cluster)
    await pool.ensure_pool(CLUSTER, runner=cluster)
    claim = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    await pool.occupy(CLUSTER, claim["namespace"], draft_id=claim["claimId"], runner=cluster, claimed=True)
    monkeypatch.setattr(pool, "deployment_reference", lambda _cid, _ns: "deployment execution exec-1")
    request = SimpleNamespace(
        request_id="req-duplicate",
        provenance={"cluster_server_id": CLUSTER, "namespace_claim_id": claim["claimId"]},
        deployment_policy=SimpleNamespace(value={}),
    )

    with pytest.raises(pool.NamespaceClaimLostError, match="already used by an active deployment"):
        await pool.allocate_for_request(request)


@pytest.mark.asyncio
async def test_claimed_occupy_rejects_a_missing_or_live_foreign_lease():
    cluster = FakeCluster(admin=True)
    await pool.ensure_pool(CLUSTER, runner=cluster)

    missing = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    namespace = missing["namespace"]
    cluster.namespaces[namespace] = [item for item in cluster.namespaces[namespace] if item["kind"] != "Lease"]
    with pytest.raises(pool.NamespaceClaimLostError, match="missing or held"):
        await pool.occupy(CLUSTER, namespace, draft_id=missing["claimId"], runner=cluster, claimed=True)

    live = await pool.claim(CLUSTER, owner_user_id=None, runner=cluster)
    cluster.put_lease(live["namespace"], "other-instance/other/draft")
    with pytest.raises(pool.NamespaceClaimLostError, match="expired and was taken"):
        await pool.occupy(CLUSTER, live["namespace"], draft_id=live["claimId"], runner=cluster, claimed=True)
