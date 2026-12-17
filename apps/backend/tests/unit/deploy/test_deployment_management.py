"""Tests for the deployment management API: list, metadata edit, and delete."""

import importlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.responses import JSONResponse
from sqlalchemy import event
from sqlalchemy.orm import Session

from llm_d_lens.auth.records import GroupRecord, GroupRoleBindingRecord, RoleRecord, UserRecord, UserRoleBindingRecord
from llm_d_lens.auth.service import default_service
from llm_d_lens.db.dao.base import ConcurrentUpdateError
from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.db.dao.deployment_batch import DeploymentBatchDao
from llm_d_lens.db.dao.group import GroupDao
from llm_d_lens.db.dao.role import RoleDao
from llm_d_lens.db.dao.user import UserDao
from llm_d_lens.deploy.contracts import (
    ConfigurationArtifact,
    DeployableConfiguration,
    DeploymentArtifact,
    DeploymentCase,
    DeploymentCaseStatus,
    DeploymentCreateRequest,
    DeploymentEndpoint,
    DeploymentExecution,
    DeploymentMetadata,
    DeploymentMetadataUpdateRequest,
    DeploymentRun,
    DeploymentRunStatus,
    DeploymentScaleRequest,
    DeploymentStatus,
    VersionedPayload,
)
from llm_d_lens.deploy.run_store import JsonDeploymentRunStore

router = importlib.import_module("llm_d_lens.deploy.router")
executions = importlib.import_module("llm_d_lens.deploy.executions")
usage = importlib.import_module("llm_d_lens.deploy.usage")


class CleanFailedError(Exception):
    """Provider cleanup failure used to prove records survive a failed delete."""


class FakeDeploymentService:
    """Minimal deployment service that records cleanup calls."""

    def __init__(self, *, fail: bool = False, cleaned_up: bool = False) -> None:
        self.fail = fail
        self.cleaned_up = cleaned_up
        self.cleaned: list[str] = []

    async def clean(self, execution, *, preserve_rendered_overlay: bool = False):
        if self.fail:
            raise CleanFailedError("namespace could not be deleted")
        self.cleaned.append(execution.execution_id)
        status = DeploymentStatus.CLEANED_UP if self.cleaned_up else DeploymentStatus.CLEANED
        return execution.model_copy(update={"status": status, "endpoint": None})


def _artifact(provider_ref: str = "optimized-baseline") -> ConfigurationArtifact:
    return ConfigurationArtifact(
        schema_version="v1",
        kind="helm-values",
        provider_ref=provider_ref,
        checksum="checksum",
        content=json.dumps({"model": {"name": "Qwen/Qwen3-0.6B"}}),
    )


def _case(run_id: str, ordinal: int, execution_id: str, status: DeploymentCaseStatus) -> DeploymentCase:
    return DeploymentCase(
        id=f"case-{ordinal}",
        run_id=run_id,
        ordinal=ordinal,
        source_configuration_ordinal=ordinal,
        provider_ref="optimized-baseline",
        component="modelservice",
        create_request=DeploymentCreateRequest(
            configuration_artifacts=[_artifact()],
            deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": f"qwen-{ordinal}"}),
        ),
        status=status,
        execution_id=execution_id,
    )


def _execution(execution_id: str, status: DeploymentStatus, namespace: str) -> DeploymentExecution:
    return DeploymentExecution(
        execution_id=execution_id,
        request_id="request-1",
        status=status,
        artifact=DeploymentArtifact(
            artifact_hash="hash",
            configuration_artifact_ids=["artifact-1"],
            manifest_ref="vllm/manifest.yaml",
            rendered_payload=VersionedPayload(schema_version="v1"),
        ),
        endpoint=(
            DeploymentEndpoint(url=f"http://vllm.{namespace}.svc:8000") if status == DeploymentStatus.READY else None
        ),
        namespace=namespace,
        configuration_artifacts=[_artifact()],
        provenance={"cluster_server_id": "cluster-1", "cluster_session_id": "session-1"},
    )


@pytest.mark.parametrize(
    "prefix_args,expected_prefix",
    [
        ([], None),
        (["--enable-prefix-caching"], True),
        (["--no-enable-prefix-caching"], False),
        (["--enable-prefix-caching=false"], False),
        (["--enable-prefix-caching=unknown"], None),
    ],
)
def test_serving_metadata_reads_rendered_source_composition_parameters(tmp_path, prefix_args, expected_prefix):
    case = _case("run-source", 1, "execution-source", DeploymentCaseStatus.READY)
    case.provider_ref = "source-composition"
    execution = _execution("execution-source", DeploymentStatus.READY, "serving")
    documents = []
    for role, replicas, parallelism in [("prefill", 1, 4), ("decode", 2, 2)]:
        documents.append(
            {
                "kind": "Deployment",
                "metadata": {"name": role},
                "spec": {
                    "replicas": replicas,
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "modelserver",
                                    "image": "ghcr.io/llm-d/llm-d-xpu:v1.0.0",
                                    "command": ["vllm", "serve"],
                                    "args": [
                                        "Qwen/Qwen3-14B",
                                        f"--tensor-parallel-size={parallelism}",
                                        "--max-model-len=8192",
                                        "--max-num-seqs",
                                        "32",
                                        "--gpu-memory-utilization=0.9",
                                        *prefix_args,
                                        "--max-num-batched-tokens=8192",
                                    ],
                                }
                            ]
                        }
                    },
                },
            }
        )
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("\n---\n".join(json.dumps(document) for document in documents))
    execution.artifact.manifest_ref = str(manifest)

    metadata = executions.serving_metadata(case, execution)

    assert metadata["tensor_parallel_size"] == 2
    assert metadata["max_model_len"] == 8192
    assert metadata["max_num_seqs"] == "32"
    assert metadata["gpu_memory_utilization"] == "0.9"
    assert metadata["enable_prefix_caching"] is expected_prefix
    assert metadata["max_num_batched_tokens"] == "8192"
    assert metadata["image"] == "ghcr.io/llm-d/llm-d-xpu:v1.0.0"
    assert metadata["replicas"] == 2
    assert metadata["prefill_replicas"] == 1

    case.create_request.configuration_artifacts[0].content = json.dumps({"decode": {"maxModelLen": 16384}})
    assert executions.serving_metadata(case, execution)["max_model_len"] == 16384
    manifest.write_text("invalid: [")
    assert executions.serving_metadata(case, execution)["max_model_len"] == 16384
    assert executions.serving_metadata(case, execution)["max_num_seqs"] is None


@pytest.mark.parametrize("conflicts", [1, 2, 3])
def test_execution_save_reloads_after_concurrent_metadata_update(tmp_path, conflicts: int) -> None:
    """Retry rolled-back writes with fresh metadata, but bound persistent conflicts."""
    store = JsonDeploymentRunStore(tmp_path)
    execution = _execution("execution-race", DeploymentStatus.DEPLOYING, "serving")
    store.save_execution(execution)
    updates = []
    updating = False

    def concurrent_update(session: Session, row: object) -> None:
        nonlocal updating
        if updating or getattr(row, "__tablename__", None) != "deployment_evidences" or len(updates) >= conflicts:
            return
        updating = True
        try:
            name = f"Edited concurrently {len(updates) + 1}"
            store.update_execution_metadata(execution.execution_id, DeploymentMetadataUpdateRequest(display_name=name))
            updates.append(name)
        finally:
            updating = False

    event.listen(Session, "loaded_as_persistent", concurrent_update)
    try:
        ready = _execution(execution.execution_id, DeploymentStatus.READY, "serving")
        if conflicts == 3:
            with pytest.raises(ConcurrentUpdateError):
                store.save_execution(ready)
        else:
            saved = store.save_execution(ready)
            assert saved.status == DeploymentStatus.READY
            assert saved.metadata.display_name == updates[-1]
    finally:
        event.remove(Session, "loaded_as_persistent", concurrent_update)
    persisted = store.get_execution(execution.execution_id)
    assert len(updates) == conflicts
    assert persisted.metadata.display_name == updates[-1]
    assert persisted.status == (DeploymentStatus.DEPLOYING if conflicts == 3 else DeploymentStatus.READY)


def test_execution_provenance_patch_keeps_cluster_session(tmp_path) -> None:
    store = JsonDeploymentRunStore(tmp_path)
    execution = _execution("execution-patch", DeploymentStatus.READY, "serving")
    store.save_execution(execution)
    store.update_execution_provenance(execution.execution_id, {"runtime_verification": {"status": "pass"}})
    provenance = store.get_execution(execution.execution_id).provenance
    assert provenance["cluster_session_id"] == "session-1"
    assert provenance["runtime_verification"] == {"status": "pass"}


def test_execution_save_does_not_retry_other_persistence_errors(tmp_path) -> None:
    """Do not disguise unrelated database failures as transient version conflicts."""
    store = JsonDeploymentRunStore(tmp_path)
    execution = _execution("execution-error", DeploymentStatus.DEPLOYING, "serving")
    store.save_execution(execution)
    attempts = []

    def fail_read(session: Session, row: object) -> None:
        if getattr(row, "__tablename__", None) == "deployment_evidences":
            attempts.append(row)
            raise RuntimeError("database unavailable")

    event.listen(Session, "loaded_as_persistent", fail_read)
    try:
        with pytest.raises(RuntimeError, match="database unavailable"):
            store.save_execution(execution)
    finally:
        event.remove(Session, "loaded_as_persistent", fail_read)
    assert len(attempts) == 1
    assert store.get_execution(execution.execution_id).status == DeploymentStatus.DEPLOYING


@pytest.mark.parametrize("conflicts", [1, 2, 3])
def test_run_save_reloads_after_concurrent_owner_update(tmp_path, conflicts: int) -> None:
    """Run/job writes retry as a unit without replacing concurrently assigned ownership."""
    store = JsonDeploymentRunStore(tmp_path)
    case = _case("run-race", 0, "execution-race", DeploymentCaseStatus.DEPLOYING)
    run = store.create_run(
        DeploymentRun(
            id="run-race",
            status=DeploymentRunStatus.RUNNING,
            cases=[case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="hash"
                )
            ],
        )
    )
    owners = [UserDao().create(UserRecord(username=f"owner-{index}")) for index in range(conflicts)]
    updates = []
    updating = False

    def concurrent_update(session: Session, row: object) -> None:
        nonlocal updating
        if updating or getattr(row, "__tablename__", None) != "deployment_batches" or len(updates) >= conflicts:
            return
        updating = True
        try:
            owner = owners[len(updates)]
            DeploymentBatchDao().set_owner(run.id, owner_user_id=owner.id)
            updates.append(owner.id)
        finally:
            updating = False

    run.status = DeploymentRunStatus.SUCCEEDED
    run.cases[0].status = DeploymentCaseStatus.READY
    event.listen(Session, "loaded_as_persistent", concurrent_update)
    try:
        if conflicts == 3:
            with pytest.raises(ConcurrentUpdateError):
                store.save_run(run)
        else:
            store.save_run(run)
    finally:
        event.remove(Session, "loaded_as_persistent", concurrent_update)
    saved = store.get_run(run.id)
    assert len(updates) == conflicts
    assert DeploymentBatchDao().owner_map([run.id])[run.id][0] == owners[-1].id
    assert saved.status == (DeploymentRunStatus.RUNNING if conflicts == 3 else DeploymentRunStatus.SUCCEEDED)
    assert saved.cases[0].status == (DeploymentCaseStatus.DEPLOYING if conflicts == 3 else DeploymentCaseStatus.READY)


@pytest.fixture
def deployment_store(tmp_path, monkeypatch):
    """A real JSON store holding one run with two deployments."""
    store = JsonDeploymentRunStore(tmp_path)
    run = DeploymentRun(
        id="run-1",
        status=DeploymentRunStatus.SUCCEEDED,
        source_configurations=[
            DeployableConfiguration(
                type="optimized-baseline",
                format="helm",
                provider_ref="optimized-baseline",
                checksum="checksum",
            )
        ],
        provenance={"cluster_server_id": "cluster-1"},
    )
    run.cases = [
        _case("run-1", 0, "execution-ready", DeploymentCaseStatus.READY),
        _case("run-1", 1, "execution-cleaned", DeploymentCaseStatus.CLEANED),
    ]
    store.create_run(run)
    store.save_execution(_execution("execution-ready", DeploymentStatus.READY, "qwen-ready"))
    store.save_execution(_execution("execution-cleaned", DeploymentStatus.CLEANED, "qwen-cleaned"))
    monkeypatch.setattr(executions, "_store", store)
    executions._execution_locks.clear()
    monkeypatch.setattr(usage, "_probes", {})
    return store


@pytest.fixture
def worker_factory(monkeypatch, deployment_store):
    """Bind the real run worker to a fake provider service."""
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    created: dict[str, object] = {}

    def bind(service, lifecycle_error=None):
        worker = DeploymentRunWorker(deployment_store, service, lifecycle_error)
        created["worker"] = worker
        created["service"] = service
        monkeypatch.setattr(executions.deployment_run_manager, "worker_for_run", lambda _run_id: worker)
        return worker

    return bind


def _payload(response):
    assert isinstance(response, JSONResponse)
    return json.loads(response.body)


@pytest.mark.asyncio
async def test_list_returns_all_deployments_with_metadata_fields(deployment_store):
    response = await router.list_executions()

    identifiers = [item["execution_id"] for item in response["items"]]
    assert sorted(identifiers) == ["execution-cleaned", "execution-ready"]
    for item in response["items"]:
        assert item["display_name"] == ""
        assert item["description"] == ""
        assert item["run_id"] == "run-1"
        assert item["case_id"]
        assert item["namespace_pool"] is False
        assert item["namespace_released"] is None


@pytest.mark.asyncio
async def test_list_marks_pool_namespaces_explicitly(deployment_store):
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(execution.model_copy(update={"namespace": "lens-deploy-03"}))

    response = await router.list_executions()

    by_id = {item["execution_id"]: item for item in response["items"]}
    assert by_id["execution-ready"]["namespace_pool"] is True
    assert by_id["execution-cleaned"]["namespace_pool"] is False


@pytest.mark.asyncio
async def test_list_reports_recorded_pool_namespace_release(deployment_store):
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(
        execution.model_copy(
            update={
                "namespace": "lens-deploy-03",
                "diagnostics": VersionedPayload(
                    schema_version="deploy-diagnostics.v1",
                    value={"namespace_pool": {"namespace": "lens-deploy-03", "released": True}},
                ),
            }
        )
    )

    response = await router.list_executions()

    by_id = {item["execution_id"]: item for item in response["items"]}
    assert by_id["execution-ready"]["namespace_released"] is True
    assert by_id["execution-cleaned"]["namespace_released"] is None


@pytest.mark.asyncio
async def test_non_pool_failed_execution_has_no_pool_release_marker(deployment_store, monkeypatch):
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy.service import _record_namespace_pool_release

    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)
    execution = deployment_store.get_execution("execution-ready")
    execution = execution.model_copy(
        update={
            "namespace": "qwen-custom",
            "status": DeploymentStatus.FAILED,
            "endpoint": None,
            "diagnostics": VersionedPayload(
                schema_version="deploy-diagnostics.v1",
                value={"cleanup": {"cleaned_up": True}},
            ),
        }
    )

    _record_namespace_pool_release(execution, namespace="qwen-custom", warning=None)
    deployment_store.save_execution(execution)

    response = await router.list_executions()

    by_id = {item["execution_id"]: item for item in response["items"]}
    assert "namespace_pool" not in execution.diagnostics.value
    assert by_id["execution-ready"]["namespace_released"] is None


@pytest.mark.asyncio
async def test_execution_detail_returns_exact_case_source_configuration(deployment_store, monkeypatch):
    monkeypatch.setattr(router, "_store", deployment_store)
    payload = await router.get_execution("execution-ready")
    run = deployment_store.get_run("run-1")
    assert payload["configuration"] == run.source_configurations[0].model_dump(mode="json")
    assert payload["run_id"] == "run-1"
    assert payload["case_id"] == run.cases[0].id


@pytest.mark.asyncio
async def test_list_filters_by_query_across_metadata_and_serving_facts(deployment_store):
    await executions.update_execution_metadata(
        "execution-ready", DeploymentMetadataUpdateRequest(display_name="Nightly target")
    )

    by_display_name = await router.list_executions(query="nightly")
    by_namespace = await router.list_executions(query="qwen-cleaned")
    by_model = await router.list_executions(query="qwen3-0.6b")

    assert [item["execution_id"] for item in by_display_name["items"]] == ["execution-ready"]
    assert [item["execution_id"] for item in by_namespace["items"]] == ["execution-cleaned"]
    assert len(by_model["items"]) == 2


@pytest.mark.asyncio
async def test_list_filters_by_multiple_statuses_and_limit(deployment_store):
    both = await router.list_executions(statuses=[DeploymentStatus.READY, DeploymentStatus.CLEANED])
    ready_only = await router.list_executions(statuses=[DeploymentStatus.READY])
    limited = await router.list_executions(limit=1)

    assert len(both["items"]) == 2
    assert [item["execution_id"] for item in ready_only["items"]] == ["execution-ready"]
    assert len(limited["items"]) == 1


@pytest.mark.asyncio
async def test_plan_returns_configuration_and_redacted_manifest(deployment_store, tmp_path):
    manifest = tmp_path / "rendered" / "manifest.yaml"
    manifest.parent.mkdir()
    manifest.write_text(
        "apiVersion: v1\nkind: Secret\nmetadata:\n  name: token\nstringData:\n  HF_TOKEN: hf_secret\n"
        "---\napiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: vllm\n"
    )
    execution = deployment_store.get_execution("execution-ready")
    execution.artifact.manifest_ref = str(manifest.parent)
    deployment_store.save_execution(execution)

    plan = await router.get_execution_plan("execution-ready")

    assert plan["namespace"] == "qwen-ready"
    assert json.loads(plan["configuration_artifacts"][0]["content"])["model"]["name"] == "Qwen/Qwen3-0.6B"
    assert "hf_secret" not in plan["manifest"]
    assert "HF_TOKEN: <redacted>" in plan["manifest"]
    assert "kind: Deployment" in plan["manifest"]
    assert (await router.get_execution_plan("execution-cleaned"))["manifest"] is None


def test_plan_redaction_covers_list_items_embedded_manifests_and_parse_failures():
    from llm_d_lens.deploy import executions

    listed = "kind: List\nitems:\n- kind: Secret\n  data:\n    token: c2VjcmV0\n- kind: Service\n"
    redacted = executions._redact_manifest_secrets(listed)
    assert "c2VjcmV0" not in redacted and "token: <redacted>" in redacted
    assert executions._redact_manifest_secrets("items: [broken") is None

    manifest = "kind: Secret\nstringData:\n  HF_TOKEN: hf_secret\n"
    combined = executions._redact_manifest_secrets(manifest + "---\n" + listed)
    assert "hf_secret" not in combined and "c2VjcmV0" not in combined
    assert combined.count("<redacted>") == 2
    content = json.dumps({"officialGuide": {"renderedManifest": manifest}, "model": {"name": "m"}})
    result = json.loads(executions._redact_artifact_content(content))
    assert "hf_secret" not in result["officialGuide"]["renderedManifest"]
    assert result["model"] == {"name": "m"}
    assert executions._redact_artifact_content('{"model": "plain"}') == '{"model": "plain"}'


@pytest.mark.asyncio
async def test_patch_updates_only_supplied_fields(deployment_store):
    await router.patch_execution(
        "execution-ready",
        DeploymentMetadataUpdateRequest(display_name="  Qwen production  ", description="First"),
    )
    response = await router.patch_execution("execution-ready", DeploymentMetadataUpdateRequest(description="Second"))

    assert response["display_name"] == "Qwen production"
    assert response["description"] == "Second"
    assert deployment_store.get_execution("execution-ready").metadata.display_name == "Qwen production"


@pytest.mark.asyncio
async def test_patch_can_clear_a_field(deployment_store):
    await router.patch_execution("execution-ready", DeploymentMetadataUpdateRequest(description="temporary"))
    response = await router.patch_execution("execution-ready", DeploymentMetadataUpdateRequest(description=""))

    assert response["description"] == ""


@pytest.mark.asyncio
async def test_patch_never_changes_runtime_facts(deployment_store):
    before = deployment_store.get_execution("execution-ready")

    response = await router.patch_execution("execution-ready", DeploymentMetadataUpdateRequest(display_name="renamed"))
    after = deployment_store.get_execution("execution-ready")

    assert response["name"] == "qwen-0"
    assert response["namespace"] == "qwen-ready"
    assert response["status"] == "ready"
    assert after.namespace == before.namespace
    assert after.status == before.status
    assert after.endpoint == before.endpoint
    assert after.provenance == before.provenance


def test_patch_request_rejects_unknown_and_empty_payloads():
    with pytest.raises(ValueError):
        DeploymentMetadataUpdateRequest()
    with pytest.raises(ValueError):
        DeploymentMetadataUpdateRequest(namespace="other")
    with pytest.raises(ValueError):
        DeploymentMetadataUpdateRequest(display_name="x" * 121)


@pytest.mark.asyncio
async def test_patch_reports_missing_deployment(deployment_store):
    response = await router.patch_execution("absent", DeploymentMetadataUpdateRequest(display_name="x"))

    assert response.status_code == 404
    assert _payload(response)["code"] == "deployment_not_found"


@pytest.mark.asyncio
async def test_metadata_survives_lifecycle_execution_saves(deployment_store):
    await executions.update_execution_metadata(
        "execution-ready", DeploymentMetadataUpdateRequest(description="keep me")
    )

    refreshed = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(refreshed.model_copy(update={"metadata": DeploymentMetadata()}))

    assert deployment_store.get_execution("execution-ready").metadata.description == "keep me"


@pytest.mark.asyncio
async def test_delete_cleans_resources_then_removes_only_that_record(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)

    await executions.delete_execution("execution-ready")

    assert service.cleaned == ["execution-ready"]
    assert deployment_store.get_execution("execution-ready") is None
    assert deployment_store.get_execution("execution-cleaned") is not None
    run = deployment_store.get_run("run-1")
    assert [case.id for case in run.cases] == ["case-1"]


@pytest.mark.asyncio
async def test_delete_stops_the_execution_endpoint_port_forward(deployment_store, worker_factory, monkeypatch):
    service = FakeDeploymentService()
    worker_factory(service)
    stopped: list[tuple] = []

    async def fake_stop(namespace, service_name, remote_port, *, address=None, cluster_id=None):
        stopped.append((namespace, service_name, remote_port, address, cluster_id))

    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.stop_port_forward_for", fake_stop)

    await executions.delete_execution("execution-ready")

    assert stopped == [("qwen-ready", "vllm", 8000, None, "cluster-1")]


@pytest.mark.asyncio
async def test_delete_without_namespace_cleanup_keeps_cluster_resources(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)

    await executions.delete_execution("execution-ready", delete_namespace=False)

    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_namespace", [True, False])
async def test_delete_pool_namespace_always_cleans_and_releases_the_claim(
    deployment_store, worker_factory, delete_namespace
):
    service = FakeDeploymentService()
    worker_factory(service)
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(execution.model_copy(update={"namespace": "lens-deploy-07"}))

    await executions.delete_execution("execution-ready", delete_namespace=delete_namespace)

    assert service.cleaned == ["execution-ready"]
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
async def test_delete_pool_deployment_with_recorded_release_skips_cluster_reads(
    deployment_store, worker_factory, monkeypatch
):
    service = FakeDeploymentService()
    worker_factory(service)
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(
        execution.model_copy(
            update={
                "namespace": "lens-deploy-02",
                "diagnostics": VersionedPayload(
                    schema_version="deploy-diagnostics.v1",
                    value={"namespace_pool": {"namespace": "lens-deploy-02", "released": True}},
                ),
            }
        )
    )

    async def unexpected(*_args, **_kwargs):
        raise AssertionError("a recorded release must not read the cluster")

    monkeypatch.setattr(executions, "_pool_namespace_no_longer_owned", unexpected)

    await executions.delete_execution("execution-ready", delete_namespace=True)

    assert deployment_store.get_execution("execution-ready") is None
    assert service.cleaned == []


@pytest.mark.asyncio
async def test_delete_pool_deployment_with_released_claim_drops_only_the_record(
    deployment_store, worker_factory, monkeypatch
):
    service = FakeDeploymentService()
    worker_factory(service)
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(execution.model_copy(update={"namespace": "lens-deploy-02"}))
    checked: list[tuple[str, str]] = []

    async def released(context, checked_execution):
        checked.append((context.namespace, checked_execution.execution_id))
        return True

    monkeypatch.setattr(executions, "_pool_namespace_no_longer_owned", released)

    await executions.delete_execution("execution-ready", delete_namespace=True)

    assert checked == [("lens-deploy-02", "execution-ready")]
    # Another Lens claim owns the namespace now: never clean it, just drop the record.
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
async def test_pool_namespace_no_longer_owned_by_another_claim(monkeypatch):
    from llm_d_lens.deploy.namespace_pool import (
        LEASE_UNREADABLE_DETAIL,
        NAMESPACE_HELD_BY_OTHER_DETAIL,
        NAMESPACE_STILL_REFERENCED_PREFIX,
    )

    context = SimpleNamespace(namespace="lens-deploy-02", cluster_id="cluster-a", execution_id="exec-1")
    execution = SimpleNamespace(provenance={"namespace_claim_id": "draft-1"}, request_id="request-1")

    class _EmptyDao:
        def get(self, _cluster_id, _namespace):
            return None

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.DeploymentNamespaceDao", lambda: _EmptyDao())
    monkeypatch.setattr("llm_d_lens.infrastructure.kubernetes.scoped_runner", lambda _cid: object())

    async def unexpected_blockers(*_args, **_kwargs):
        raise AssertionError("ownership is decided by the claim detail, not namespace contents")

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.namespace_blockers", unexpected_blockers)

    # A readable foreign claim is enough to abandon cleanup even when the namespace is not empty.
    async def foreign_claim(*_args, **_kwargs):
        return False, NAMESPACE_HELD_BY_OTHER_DETAIL

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.pool_namespace_owned_by", foreign_claim)
    assert await executions._pool_namespace_no_longer_owned(context, execution) is True

    # Another non-terminal execution still references the namespace: also record-only.
    async def still_referenced(*_args, **_kwargs):
        return False, f"{NAMESPACE_STILL_REFERENCED_PREFIX}execution-other."

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.pool_namespace_owned_by", still_referenced)
    assert await executions._pool_namespace_no_longer_owned(context, execution) is True

    # An unreadable Lease keeps the fail-closed path.
    async def unreadable_claim(*_args, **_kwargs):
        return False, LEASE_UNREADABLE_DETAIL

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.pool_namespace_owned_by", unreadable_claim)
    assert await executions._pool_namespace_no_longer_owned(context, execution) is False

    # This execution still owns the claim: release it through the normal cleanup path.
    async def owned_claim(*_args, **_kwargs):
        return True, ""

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.pool_namespace_owned_by", owned_claim)
    assert await executions._pool_namespace_no_longer_owned(context, execution) is False

    # Any other Lease error/unknown state stays fail-closed.
    async def other_error(*_args, **_kwargs):
        return False, "The pool claim Lease could not be read for an unknown reason."

    monkeypatch.setattr("llm_d_lens.deploy.namespace_pool.pool_namespace_owned_by", other_error)
    assert await executions._pool_namespace_no_longer_owned(context, execution) is False

    # A claim still recorded for this draft is released through the normal cleanup path.
    class _HeldDao:
        def get(self, _cluster_id, _namespace):
            return SimpleNamespace(namespace="lens-deploy-02", holder_draft_id="draft-1")

    monkeypatch.setattr("llm_d_lens.db.dao.cluster.DeploymentNamespaceDao", lambda: _HeldDao())
    assert await executions._pool_namespace_no_longer_owned(context, execution) is False


@pytest.mark.asyncio
async def test_verify_cleanup_pool_record_removal_does_not_reclean(deployment_store, worker_factory, monkeypatch):
    from llm_d_lens.deploy import orphans

    service = FakeDeploymentService()
    worker_factory(service)
    execution = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(execution.model_copy(update={"namespace": "lens-deploy-08"}))

    async def verified_cleanup(**_kwargs):
        return {
            "verified": True,
            "status": "verified",
            "message": "cleaned",
            "remainingOperations": [],
            "marker": {"namespace": "lens-edit", "name": "m", "status": "verified", "verified": True},
            "canVerifyMarker": True,
            "warnings": [],
        }

    monkeypatch.setattr(orphans, "verify_deployment_cleanup", verified_cleanup)
    result = await executions.verify_execution_cleanup("execution-ready", delete_record_on_verify=True)

    assert result["deleted"] is True
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
async def test_delete_of_cleaned_deployment_skips_cluster_cleanup(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)

    await executions.delete_execution("execution-cleaned")

    assert service.cleaned == []
    assert deployment_store.get_execution("execution-cleaned") is None


@pytest.mark.asyncio
async def test_delete_removes_the_run_once_its_last_deployment_is_gone(deployment_store, worker_factory):
    worker_factory(FakeDeploymentService())

    await executions.delete_execution("execution-cleaned")
    await executions.delete_execution("execution-ready")

    assert deployment_store.get_run("run-1") is None


def _resource_bindings(*, role_id):
    """Seed legacy rows directly; public APIs no longer accept deployment shares."""
    service = default_service()
    suffix = uuid4().hex[:8]
    scope_cluster_id = ClusterDao().create(f"dep-{suffix}", "", "apiVersion: v1\nkind: Config").id
    user = UserDao().create(UserRecord(username=f"dep-user-{suffix}"))
    group = GroupDao().create(GroupRecord(name=f"dep-group-{suffix}"))

    def add(subject_type, resource_type, resource_id):
        kwargs = {
            "scope_type": "resource",
            "scope_cluster_id": scope_cluster_id,
            "scope_resource_type": resource_type,
            "scope_resource_id": resource_id,
        }
        if subject_type == "group":
            return service.group_binding_dao.create(
                GroupRoleBindingRecord(group_id=group.id, role_id=role_id, **kwargs)
            )
        return service.user_binding_dao.create(UserRoleBindingRecord(user_id=user.id, role_id=role_id, **kwargs))

    return service, add


@pytest.mark.asyncio
async def test_deleting_a_deployment_revokes_user_and_group_shares(deployment_store, worker_factory):
    worker_factory(FakeDeploymentService())
    role = RoleDao().create(RoleRecord(name="dep-share-role"))
    service, add = _resource_bindings(role_id=role.id)
    add("user", "deployment_execution", "execution-ready")
    add("group", "deployment_execution", "execution-ready")
    add("user", "deployment_execution", "execution-cleaned")
    add("user", "deployment_run", "run-1")

    await executions.delete_execution("execution-ready")

    # The deleted deployment's shares (user and group) are gone.
    assert service.list_resource_shares("deployment_execution", "execution-ready") == []
    # Sibling deployment and the still-existing run keep their shares.
    assert len(service.list_resource_shares("deployment_execution", "execution-cleaned")) == 1
    assert len(service.list_resource_shares("deployment_run", "run-1")) == 1


@pytest.mark.asyncio
async def test_deleting_the_last_deployment_revokes_run_and_execution_shares(deployment_store, worker_factory):
    worker_factory(FakeDeploymentService())
    role = RoleDao().create(RoleRecord(name="dep-share-role"))
    service, add = _resource_bindings(role_id=role.id)
    add("group", "deployment_run", "run-1")
    add("group", "deployment_execution", "execution-ready")

    await executions.delete_execution("execution-cleaned")
    assert len(service.list_resource_shares("deployment_run", "run-1")) == 1

    await executions.delete_execution("execution-ready")

    assert deployment_store.get_run("run-1") is None
    assert service.list_resource_shares("deployment_run", "run-1") == []
    assert service.list_resource_shares("deployment_execution", "execution-ready") == []
    assert deployment_store.list_runs() == []


@pytest.mark.asyncio
async def test_deleting_runless_execution_revokes_user_and_group_shares(deployment_store, monkeypatch):
    from llm_d_lens.deploy import orphans

    role = RoleDao().create(RoleRecord(name="dep-runless-share-role"))
    service, add = _resource_bindings(role_id=role.id)

    for exec_id, namespace in [
        ("execution-runless-delete", "ns-runless-delete"),
        ("execution-runless-verify-no-ns", ""),
        ("execution-runless-verify-ns", "ns-runless-verify"),
    ]:
        deployment_store.save_execution(_execution(exec_id, DeploymentStatus.READY, namespace))
        add("user", "deployment_execution", exec_id)
        add("group", "deployment_execution", exec_id)
    add("user", "deployment_execution", "execution-ready")

    await executions.delete_execution("execution-runless-delete", delete_namespace=False)
    assert deployment_store.get_execution("execution-runless-delete") is None
    assert service.list_resource_shares("deployment_execution", "execution-runless-delete") == []

    no_ns_result = await executions.verify_execution_cleanup(
        "execution-runless-verify-no-ns", delete_record_on_verify=True
    )
    assert no_ns_result["deleted"] is True
    assert deployment_store.get_execution("execution-runless-verify-no-ns") is None
    assert service.list_resource_shares("deployment_execution", "execution-runless-verify-no-ns") == []

    verify_calls: list[str] = []

    async def verified_cleanup(**kwargs):
        verify_calls.append(kwargs["execution_id"])
        return {
            "verified": True,
            "status": "verified",
            "message": "cleaned",
            "remainingOperations": [],
            "marker": {"namespace": "lens-edit", "name": "m", "status": "verified", "verified": True},
            "canVerifyMarker": True,
            "warnings": [],
        }

    monkeypatch.setattr(orphans, "verify_deployment_cleanup", verified_cleanup)
    ns_result = await executions.verify_execution_cleanup("execution-runless-verify-ns", delete_record_on_verify=True)
    assert verify_calls == ["execution-runless-verify-ns"]
    assert ns_result["deleted"] is True
    assert deployment_store.get_execution("execution-runless-verify-ns") is None
    assert service.list_resource_shares("deployment_execution", "execution-runless-verify-ns") == []
    assert len(service.list_resource_shares("deployment_execution", "execution-ready")) == 1


@pytest.mark.asyncio
async def test_failed_cleanup_keeps_the_deployment_records(deployment_store, worker_factory):
    worker_factory(FakeDeploymentService(fail=True))

    with pytest.raises(CleanFailedError):
        await executions.delete_execution("execution-ready")

    assert deployment_store.get_execution("execution-ready") is not None
    assert len(deployment_store.get_run("run-1").cases) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["stop", "clean", "restart", "delete_case", "delete_run"])
@pytest.mark.parametrize("probe_fails", [False, True])
async def test_worker_lifecycle_preserves_borrowed_deployments(
    deployment_store, worker_factory, operation, probe_fails
):
    service = FakeDeploymentService()
    worker = worker_factory(service)
    run = deployment_store.get_run("run-1")
    if operation == "restart":
        run.cases[0].status = DeploymentCaseStatus.FAILED
        deployment_store.save_run(run)

    def probe(_execution_id):
        if probe_fails:
            raise RuntimeError("consumer store unavailable")
        return "active benchmark"

    usage.register_usage_probe("evaluate", probe)
    with pytest.raises(usage.DeploymentInUseError):
        if operation == "delete_run":
            await worker.delete_run("run-1")
        elif operation == "delete_case":
            await worker.delete_case_execution("run-1", "case-0", delete_namespace=False)
        else:
            await getattr(worker, f"{operation}_case")("run-1", "case-0")
    assert service.cleaned == []
    assert deployment_store.get_run("run-1").cases == run.cases
    assert deployment_store.get_execution("execution-ready").status == DeploymentStatus.READY


@pytest.mark.asyncio
async def test_delete_run_preflights_every_case_before_cleanup(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker = worker_factory(service)
    usage.register_usage_probe(
        "evaluate", lambda execution_id: "active benchmark" if execution_id == "execution-cleaned" else None
    )
    with pytest.raises(usage.DeploymentInUseError):
        await worker.delete_run("run-1")
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["stop", "clean"])
async def test_case_route_reports_native_usage_conflict(deployment_store, worker_factory, monkeypatch, operation):
    worker = worker_factory(FakeDeploymentService())
    monkeypatch.setattr(router, "_store", deployment_store)
    monkeypatch.setattr(router.deployment_run_manager, "worker_for_run", lambda _run_id: worker)
    usage.register_usage_probe("evaluate", lambda _execution_id: "active benchmark")
    response = (
        await router.stop_case("run-1", "case-0")
        if operation == "stop"
        else await router.clean_case("run-1", "case-0", router.CleanCaseRequest())
    )
    assert response.status_code == 409
    assert _payload(response)["code"] == "deployment_in_use"


@pytest.mark.asyncio
async def test_delete_is_refused_when_the_cluster_session_is_gone(deployment_store, worker_factory):
    worker_factory(FakeDeploymentService(), lifecycle_error="cluster session is no longer active")

    response = await router.delete_execution("execution-ready")

    assert response.status_code == 409
    assert _payload(response)["code"] == "deployment_conflict"
    assert deployment_store.get_execution("execution-ready") is not None


@pytest.mark.asyncio
async def test_delete_is_refused_while_a_deployment_is_still_in_use(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)
    usage.register_usage_probe(
        "evaluate", lambda execution_id: "benchmark run bench-1 is running against this deployment"
    )

    response = await router.delete_execution("execution-ready")

    assert response.status_code == 409
    body = _payload(response)
    assert body["code"] == "deployment_in_use"
    assert "bench-1" in body["detail"]
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is not None


@pytest.mark.asyncio
async def test_delete_is_refused_when_usage_cannot_be_verified(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)

    def broken_probe(_execution_id):
        raise RuntimeError("store unreadable")

    usage.register_usage_probe("evaluate", broken_probe)

    response = await router.delete_execution("execution-ready")

    assert response.status_code == 409
    assert service.cleaned == []


@pytest.mark.asyncio
async def test_delete_cancels_and_cleans_up_a_deployment_still_being_created(deployment_store, worker_factory):
    """Deleting a still-deploying execution cancels the run and proceeds with
    normal cleanup instead of being rejected, so users don't have to
    separately cancel and wait before they can delete it.
    """
    service = FakeDeploymentService()
    worker_factory(service)
    run = deployment_store.get_run("run-1")
    run.status = DeploymentRunStatus.RUNNING
    deployment_store.save_run(run)

    response = await router.delete_execution("execution-ready")

    assert response.status_code == 204
    assert service.cleaned == ["execution-ready"]
    assert deployment_store.get_execution("execution-ready") is None
    remaining_run = deployment_store.get_run("run-1")
    assert remaining_run.status not in {
        DeploymentRunStatus.RUNNING,
        DeploymentRunStatus.QUEUED,
        DeploymentRunStatus.CANCELLING,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [DeploymentRunStatus.QUEUED, DeploymentRunStatus.RUNNING, DeploymentRunStatus.CANCELLING],
)
async def test_delete_cancels_every_in_progress_run_status(deployment_store, worker_factory, status):
    service = FakeDeploymentService()
    worker_factory(service)
    run = deployment_store.get_run("run-1")
    run.status = status
    deployment_store.save_run(run)

    response = await router.delete_execution("execution-ready")

    assert response.status_code == 204
    assert service.cleaned == ["execution-ready"]


@pytest.mark.asyncio
async def test_delete_reports_missing_deployment(deployment_store):
    response = await router.delete_execution("absent")

    assert response.status_code == 404
    assert _payload(response)["code"] == "deployment_not_found"


@pytest.mark.asyncio
async def test_delete_run_self_heals_a_case_whose_execution_record_is_gone(deployment_store, worker_factory):
    """A dangling case.execution_id (record removed out of band, e.g. by a

    prior cleanup that crashed before persisting) must not permanently block
    ``delete_run``: the whole point of deleting the run is to get rid of the
    stale reference, not to require it to still resolve.
    """
    service = FakeDeploymentService()
    worker = worker_factory(service)
    run = deployment_store.get_run("run-1")
    run.cases[0].execution_id = "execution-vanished"
    deployment_store.save_run(run)

    await worker.delete_run("run-1")

    assert service.cleaned == []
    assert deployment_store.get_run("run-1") is None


@pytest.mark.asyncio
async def test_delete_endpoint_can_skip_namespace_cleanup(deployment_store, worker_factory):
    service = FakeDeploymentService()
    worker_factory(service)

    response = await router.delete_execution("execution-ready", delete_namespace=False)

    assert response.status_code == 204
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is None


def test_store_delete_execution_and_atomic_write_leave_no_temporary_files(tmp_path):
    store = JsonDeploymentRunStore(tmp_path)
    store.save_execution(_execution("execution-a", DeploymentStatus.READY, "namespace-a"))
    store.save_execution(_execution("execution-b", DeploymentStatus.READY, "namespace-b"))

    store.delete_execution("execution-a")

    assert store.get_execution("execution-a") is None
    assert store.get_execution("execution-b") is not None
    assert list((tmp_path / "executions").glob("*.tmp")) == []


def test_store_metadata_update_requires_an_existing_execution(tmp_path):
    from llm_d_lens.deploy.run_store import DeploymentRunStoreError

    store = JsonDeploymentRunStore(tmp_path)

    with pytest.raises(DeploymentRunStoreError):
        store.update_execution_metadata("absent", DeploymentMetadataUpdateRequest(display_name="x"))


def test_legacy_execution_records_load_without_metadata(tmp_path):
    store = JsonDeploymentRunStore(tmp_path)
    execution = _execution("execution-legacy", DeploymentStatus.READY, "namespace")
    store.save_execution(execution.model_copy(update={"metadata": DeploymentMetadata()}))

    loaded = store.get_execution("execution-legacy")

    assert loaded is not None
    assert loaded.metadata == DeploymentMetadata()


@pytest.mark.asyncio
async def test_cancel_evaluation_removes_deployment_records(deployment_store, worker_factory):
    worker = worker_factory(FakeDeploymentService())

    await worker.cancel_evaluation_deployment("run-1")

    assert deployment_store.get_run("run-1") is None
    assert deployment_store.get_execution("execution-ready") is None
    assert deployment_store.get_execution("execution-cleaned") is None
    assert executions.list_execution_contexts() == []


@pytest.mark.asyncio
async def test_cancel_evaluation_retains_records_on_cleanup_failure(deployment_store, worker_factory):
    worker = worker_factory(FakeDeploymentService(fail=True))

    with pytest.raises(ValueError, match="namespace could not be deleted"):
        await worker.cancel_evaluation_deployment("run-1")

    assert deployment_store.get_run("run-1") is not None
    assert deployment_store.get_execution("execution-ready") is not None


def _write_scale_manifest(tmp_path, documents):
    manifest = tmp_path / "scale-manifest.yaml"
    import yaml

    manifest.write_text(yaml.safe_dump_all(documents, sort_keys=False), encoding="utf-8")
    return manifest


def _bind_scale_manifest(store, tmp_path, documents):
    execution = store.get_execution("execution-ready")
    manifest = _write_scale_manifest(tmp_path, documents)
    execution.artifact = execution.artifact.model_copy(update={"manifest_ref": str(manifest)})
    store.save_execution(execution)
    return manifest


def _deployment(name, role, replicas):
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name},
        "spec": {
            "replicas": replicas,
            "template": {
                "metadata": {"labels": {"llm-d.ai/role": role}},
                "spec": {"containers": [{"name": "modelserver", "command": ["vllm", "serve"], "args": ["model"]}]},
            },
        },
    }


def _live_get(items):
    return SimpleNamespace(returncode=0, stdout=json.dumps({"items": items}), stderr="")


def _live_items(prefill, decode):
    return [
        {"metadata": {"name": "prefill"}, "spec": {"replicas": prefill}},
        {"metadata": {"name": "decode"}, "spec": {"replicas": decode}},
    ]


@pytest.mark.asyncio
async def test_deployment_scale_plan_reads_live_replica_counts(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(
        deployment_store,
        tmp_path,
        [
            _deployment("prefill", "prefill", 1),
            _deployment("decode", "decode", 1),
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "epp"},
                "spec": {
                    "replicas": 1,
                    "template": {
                        "metadata": {"labels": {}},
                        "spec": {"containers": [{"name": "epp", "image": "router"}]},
                    },
                },
            },
        ],
    )
    calls = []

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        calls.append((command, timeout, cluster_id))
        return _live_get(_live_items(2, 3))

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    plan = await executions.deployment_scale_plan("execution-ready")

    assert plan["prefillReplicas"] == 2
    assert plan["decodeReplicas"] == 3
    assert [item["name"] for item in plan["workloads"]] == ["prefill", "decode"]
    assert calls[0][0] == ["get", "deployments", "--namespace", "qwen-ready", "--output", "json"]


@pytest.mark.asyncio
async def test_scale_deployment_uses_safe_order_and_persists_desired_replicas(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(
        deployment_store,
        tmp_path,
        [_deployment("prefill", "prefill", 1), _deployment("decode", "decode", 1)],
    )
    commands = []

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        commands.append(command)
        if command[0] == "get":
            return _live_get(_live_items(1, 2))
        return SimpleNamespace(returncode=0, stdout="scaled", stderr="")

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    context = await executions.scale_deployment_execution(
        "execution-ready",
        DeploymentScaleRequest(prefill_replicas=2, decode_replicas=3),
        actor="user-1",
    )

    assert [command[2] for command in commands[1:]] == ["prefill", "decode"]
    persisted = deployment_store.get_execution("execution-ready")
    assert persisted.provenance["manual_scale"]["prefillReplicas"] == 2
    assert persisted.provenance["manual_scale"]["decodeReplicas"] == 3
    assert persisted.provenance["manual_scale"]["updatedBy"] == "user-1"
    assert context.scale == {
        "prefillReplicas": 2,
        "decodeReplicas": 3,
        "slices": 1,
        "manual": True,
        "autoManaged": False,
    }
    assert context.replicas == 3


@pytest.mark.asyncio
async def test_scale_down_drains_decode_before_prefill(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(
        deployment_store,
        tmp_path,
        [_deployment("prefill", "prefill", 1), _deployment("decode", "decode", 1)],
    )
    commands = []

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        commands.append(command)
        if command[0] == "get":
            return _live_get(_live_items(4, 2))
        return SimpleNamespace(returncode=0, stdout="scaled", stderr="")

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    await executions.scale_deployment_execution(
        "execution-ready",
        DeploymentScaleRequest(prefill_replicas=2, decode_replicas=1),
    )

    assert [command[2] for command in commands[1:]] == ["decode", "prefill"]


@pytest.mark.asyncio
async def test_scale_rejects_unsupported_workloads(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(
        deployment_store,
        tmp_path,
        [
            {
                "apiVersion": "leaderworkerset.x-k8s.io/v1",
                "kind": "LeaderWorkerSet",
                "metadata": {"name": "lws"},
                "spec": {
                    "replicas": 1,
                    "leaderWorkerTemplate": {"workerTemplate": {"spec": {"containers": [{"name": "modelserver"}]}}},
                },
            }
        ],
    )

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        return _live_get([])

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    with pytest.raises(executions.DeploymentScaleError) as failure:
        await executions.deployment_scale_plan("execution-ready")
    assert failure.value.code == "deployment_scale_unsupported"
    assert "unsupported workloads" in str(failure.value)


@pytest.mark.asyncio
async def test_scale_rejects_prefill_for_aggregated_deployment(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(deployment_store, tmp_path, [_deployment("decode", "decode", 1)])

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        return _live_get([{"metadata": {"name": "decode"}, "spec": {"replicas": 1}}])

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    with pytest.raises(executions.DeploymentScaleError) as failure:
        await executions.scale_deployment_execution("execution-ready", DeploymentScaleRequest(prefill_replicas=2))
    assert failure.value.code == "deployment_scale_unsupported"


def _scaled_object(target_name):
    return {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": f"{target_name}-scaler"},
        "spec": {"scaleTargetRef": {"name": target_name}},
    }


@pytest.mark.asyncio
async def test_scale_rejects_keda_managed_deployment(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(deployment_store, tmp_path, [_deployment("decode", "decode", 2), _scaled_object("decode")])

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        return _live_get([{"metadata": {"name": "decode"}, "spec": {"replicas": 2}}])

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    with pytest.raises(executions.DeploymentScaleError) as failure:
        await executions.scale_deployment_execution("execution-ready", DeploymentScaleRequest(decode_replicas=5))
    assert failure.value.code == "deployment_scale_unsupported"
    assert "Externally managed roles" in str(failure.value)


@pytest.mark.asyncio
async def test_scale_projection_reports_auto_managed(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(deployment_store, tmp_path, [_deployment("decode", "decode", 2), _scaled_object("decode")])

    context = executions.get_execution_context("execution-ready")

    assert context.scale["autoManaged"] is True


@pytest.mark.asyncio
async def test_scale_route_returns_updated_execution(deployment_store, monkeypatch, tmp_path):
    _bind_scale_manifest(
        deployment_store,
        tmp_path,
        [_deployment("prefill", "prefill", 1), _deployment("decode", "decode", 1)],
    )

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        if command[0] == "get":
            return _live_get(_live_items(1, 1))
        return SimpleNamespace(returncode=0, stdout="scaled", stderr="")

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    response = await router.scale_execution("execution-ready", DeploymentScaleRequest(decode_replicas=2))

    assert response["scale"]["decodeReplicas"] == 2
    assert response["replicas"] == 2


def _disaggregated_set_document(*, slices=2, prefill=4, decode=1, external_prefill=False, external_decode=False):
    def role(name, replicas):
        value = {
            "name": name,
            "spec": {
                "replicas": replicas,
                "leaderWorkerTemplate": {
                    "workerTemplate": {
                        "spec": {"containers": [{"name": "modelserver", "image": "vllm/vllm-openai:v1"}]}
                    }
                },
            },
        }
        if (name == "prefill" and external_prefill) or (name == "decode" and external_decode):
            value["scaling"] = {"mode": "External"}
        return value

    return {
        "apiVersion": "disaggregatedset.x-k8s.io/v1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": "pd-disagg-xpu"},
        "spec": {"slices": slices, "roles": [role("prefill", prefill), role("decode", decode)]},
    }


@pytest.mark.asyncio
async def test_scale_plan_supports_disaggregated_set(deployment_store, monkeypatch, tmp_path):
    manifest_document = _disaggregated_set_document(slices=2, prefill=4, decode=1)
    _bind_scale_manifest(deployment_store, tmp_path, [manifest_document])
    live_document = _disaggregated_set_document(slices=2, prefill=5, decode=2)

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        if command[:2] == ["get", "deployments"]:
            return _live_get([])
        if command[:2] == ["get", "disaggregatedset"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(live_document), stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    plan = await executions.deployment_scale_plan("execution-ready")

    assert plan["kind"] == "DisaggregatedSet"
    assert plan["slices"] == 2
    assert plan["prefillReplicas"] == 5
    assert plan["decodeReplicas"] == 2
    assert [workload["role"] for workload in plan["workloads"]] == ["prefill", "decode"]
    assert [workload["roleIndex"] for workload in plan["workloads"]] == [0, 1]


@pytest.mark.asyncio
async def test_scale_disaggregated_set_patches_role_replicas_without_slices(deployment_store, monkeypatch, tmp_path):
    document = _disaggregated_set_document(slices=2, prefill=4, decode=1)
    _bind_scale_manifest(deployment_store, tmp_path, [document])
    commands = []

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        commands.append(command)
        if command[:2] == ["get", "deployments"]:
            return _live_get([])
        if command[:2] == ["get", "disaggregatedset"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(document), stderr="")
        if command[0] == "patch":
            return SimpleNamespace(returncode=0, stdout="patched", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    context = await executions.scale_deployment_execution(
        "execution-ready",
        DeploymentScaleRequest(prefill_replicas=6, decode_replicas=2),
    )

    patch_command = next(command for command in commands if command[0] == "patch")
    operations = json.loads(patch_command[patch_command.index("--patch") + 1])
    assert not any(operation["path"] == "/spec/slices" for operation in operations)
    assert {"op": "add", "path": "/spec/roles/0/spec/replicas", "value": 6} in operations
    assert {"op": "add", "path": "/spec/roles/1/spec/replicas", "value": 2} in operations

    persisted = deployment_store.get_execution("execution-ready")
    manual = persisted.provenance["manual_scale"]
    assert manual["kind"] == "DisaggregatedSet"
    assert manual["slices"] == 2
    assert manual["prefillReplicas"] == 6
    assert manual["decodeReplicas"] == 2
    assert context.scale == {
        "prefillReplicas": 6,
        "decodeReplicas": 2,
        "slices": 2,
        "manual": True,
        "autoManaged": False,
    }
    assert context.expected_model_pods == 16


@pytest.mark.asyncio
async def test_scale_disaggregated_set_allows_unchanged_external_role(deployment_store, monkeypatch, tmp_path):
    document = _disaggregated_set_document(slices=2, prefill=4, decode=1, external_decode=True)
    _bind_scale_manifest(deployment_store, tmp_path, [document])
    commands = []

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        commands.append(command)
        if command[:2] == ["get", "deployments"]:
            return _live_get([])
        if command[:2] == ["get", "disaggregatedset"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(document), stderr="")
        if command[0] == "patch":
            return SimpleNamespace(returncode=0, stdout="patched", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    await executions.scale_deployment_execution(
        "execution-ready",
        DeploymentScaleRequest(prefill_replicas=6, decode_replicas=1),
    )

    patch_command = next(command for command in commands if command[0] == "patch")
    operations = json.loads(patch_command[patch_command.index("--patch") + 1])
    assert operations == [{"op": "add", "path": "/spec/roles/0/spec/replicas", "value": 6}]


@pytest.mark.asyncio
async def test_scale_preserves_concurrent_status_change(deployment_store, monkeypatch, tmp_path):
    document = _disaggregated_set_document(slices=2, prefill=4, decode=1)
    _bind_scale_manifest(deployment_store, tmp_path, [document])

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        if command[:2] == ["get", "deployments"]:
            return _live_get([])
        if command[:2] == ["get", "disaggregatedset"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(document), stderr="")
        if command[0] == "patch":
            current = deployment_store.get_execution("execution-ready")
            deployment_store.save_execution(current.model_copy(update={"status": DeploymentStatus.CLEANED}))
            return SimpleNamespace(returncode=0, stdout="patched", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    await executions.scale_deployment_execution(
        "execution-ready",
        DeploymentScaleRequest(prefill_replicas=6),
    )

    persisted = deployment_store.get_execution("execution-ready")
    assert persisted.status == DeploymentStatus.CLEANED
    assert persisted.provenance["manual_scale"]["prefillReplicas"] == 6


@pytest.mark.asyncio
async def test_scale_disaggregated_set_rejects_external_role(deployment_store, monkeypatch, tmp_path):
    document = _disaggregated_set_document(external_prefill=True)
    _bind_scale_manifest(deployment_store, tmp_path, [document])

    async def fake_run_kubectl(command, timeout=10, cluster_id=None):
        if command[:2] == ["get", "deployments"]:
            return _live_get([])
        if command[:2] == ["get", "disaggregatedset"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        raise AssertionError(command)

    monkeypatch.setattr(executions, "run_kubectl", fake_run_kubectl)

    with pytest.raises(executions.DeploymentScaleError) as failure:
        await executions.scale_deployment_execution("execution-ready", DeploymentScaleRequest(prefill_replicas=6))

    assert failure.value.code == "deployment_scale_unsupported"
    assert "Externally managed roles" in str(failure.value)


@pytest.mark.asyncio
async def test_delete_execution_and_delete_run_return_409_cleanup_handoff(
    deployment_store, worker_factory, monkeypatch
):
    from llm_d_lens.deploy.executions import DeploymentCleanupPermissionDenied

    handoff_payload = {
        "executionId": "execution-ready",
        "clusterId": "cluster-1",
        "namespace": "lens-deploy-65",
        "phase1Completed": True,
        "deletedInNamespace": ["deployments.apps", "services"],
        "adminCleanup": {
            "clusterId": "cluster-1",
            "namespace": "lens-deploy-65",
            "cleanupDigest": "a" * 64,
            "operations": [
                {
                    "id": "cleanup.namespace",
                    "title": "Delete Namespace lens-deploy-65",
                    "kind": "namespace",
                    "name": "lens-deploy-65",
                    "namespace": None,
                }
            ],
            "completedOperations": [],
            "script": "#!/usr/bin/env bash\n",
            "scriptFilename": "lens-deploy-cleanup-llmd-qwen-ready.sh",
            "filename": "lens-deploy-cleanup-llmd-qwen-ready.sh",
            "instructions": "Run script",
            "marker": {
                "namespace": "lens-edit",
                "name": "lens-deploy-cleanup-1234",
                "status": "pending",
                "verified": False,
            },
            "canVerifyMarker": True,
            "confirmRequired": False,
            "warnings": [],
            "detail": "Admin cleanup required",
        },
    }

    class _CleanupDeniedService:
        async def clean(self, execution, *, preserve_rendered_overlay: bool = False):
            raise DeploymentCleanupPermissionDenied("Admin cleanup required", payload=handoff_payload)

    worker_factory(_CleanupDeniedService())
    exec_resp = await router.delete_execution("execution-ready")
    assert isinstance(exec_resp, JSONResponse)
    assert exec_resp.status_code == 409
    exec_body = json.loads(exec_resp.body)
    assert exec_body["code"] == "deployment_cleanup_permission_denied"
    assert exec_body["executionId"] == "execution-ready"
    assert exec_body["phase1Completed"] is True
    assert exec_body["adminCleanup"]["cleanupDigest"] == "a" * 64

    # Standalone manual delete retains the record AND marks execution ROLLED_BACK / case STOPPED
    retained_exec = deployment_store.get_execution("execution-ready")
    assert retained_exec is not None
    assert retained_exec.status == DeploymentStatus.ROLLED_BACK
    assert retained_exec.endpoint is None
    assert retained_exec.diagnostics.value["cleanup"]["phase1"]["phase1Completed"] is True
    retained_run = deployment_store.get_run("run-1")
    assert retained_run.cases[0].status == DeploymentCaseStatus.STOPPED
    listed = await router.list_executions()
    listed_ready = next(item for item in listed["items"] if item["execution_id"] == "execution-ready")
    assert listed_ready["status"] == "rolled_back"

    run = deployment_store.get_run("run-1")
    run.status = DeploymentRunStatus.SUCCEEDED
    deployment_store.save_run(run)
    run_resp = await router.delete_run("run-1")
    assert isinstance(run_resp, JSONResponse)
    assert run_resp.status_code == 409
    run_body = json.loads(run_resp.body)
    assert run_body["code"] == "deployment_cleanup_permission_denied"
    assert run_body["adminCleanup"]["scriptFilename"] == "lens-deploy-cleanup-llmd-qwen-ready.sh"


@pytest.mark.asyncio
async def test_cleanup_verify_rejects_force_delete_when_marker_verifiable_and_deletes_on_verify(
    deployment_store, worker_factory, monkeypatch
):
    import asyncio

    from llm_d_lens.deploy import orphans

    execution = deployment_store.get_execution("execution-ready").model_copy(
        update={"namespace": "lens-deploy-65", "provenance": {"cluster_server_id": "cluster-1"}}
    )
    deployment_store.save_execution(execution)
    service = FakeDeploymentService()
    worker_factory(service)

    monkeypatch.setattr(
        orphans,
        "verify_deployment_cleanup",
        lambda **_kwargs: asyncio.sleep(
            0,
            result={
                "verified": False,
                "status": "pending_admin_cleanup",
                "message": "pending",
                "remainingOperations": [],
                "marker": {"namespace": "lens-edit", "name": "m", "status": "missing", "verified": False},
                "canVerifyMarker": True,
                "warnings": [],
            },
        ),
    )

    resp_409 = await router.verify_deployment_execution_cleanup(
        "execution-ready",
        router.CleanupVerifyRequest(force_delete_record=True),
    )
    assert isinstance(resp_409, JSONResponse)
    assert resp_409.status_code == 409
    assert json.loads(resp_409.body)["code"] == "cleanup_marker_verification_required"

    monkeypatch.setattr(
        orphans,
        "verify_deployment_cleanup",
        lambda **_kwargs: asyncio.sleep(
            0,
            result={
                "verified": True,
                "status": "verified",
                "message": "ok",
                "remainingOperations": [],
                "marker": {"namespace": "lens-edit", "name": "m", "status": "completed", "verified": True},
                "canVerifyMarker": True,
                "warnings": [],
            },
        ),
    )

    resp_ok = await router.verify_deployment_execution_cleanup(
        "execution-ready",
        router.CleanupVerifyRequest(cleanup_digest="a" * 64, delete_record_on_verify=True),
    )
    assert resp_ok["verified"] is True
    assert resp_ok["deleted"] is True
    assert resp_ok["status"] == "deleted"
    assert service.cleaned == []
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
async def test_guide_service_clean_triggers_phase1_handoff_on_403_and_raises_on_401(tmp_path, monkeypatch):
    import asyncio

    from llm_d_lens.deploy import orphans
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError
    from llm_d_lens.deploy.executions import DeploymentCleanupPermissionDenied
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        async def diagnostics(self, _exec):
            return {}

        async def cleanup(self, _exec, _artifact, *, force=False):
            return {"cleaned_up": False, "error": self._err}

    adapter = _Adapter()
    adapter._err = 'namespaces "lens-deploy-64" is forbidden'
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-64", log_archive=None)
    monkeypatch.setattr(orphans, "is_deletable_deployment_namespace", lambda _ns, cluster_id=None: True)
    monkeypatch.setattr(
        orphans,
        "prepare_deployment_cleanup_handoff",
        lambda **_kwargs: asyncio.sleep(
            0,
            result={
                "executionId": "exec-clean",
                "clusterId": "cluster-1",
                "namespace": "lens-deploy-64",
                "phase1Completed": True,
                "deletedInNamespace": ["deployments.apps"],
                "adminCleanup": {"detail": "Admin cleanup needed"},
            },
        ),
    )

    execution = _execution("exec-clean", DeploymentStatus.READY, "lens-deploy-64")
    with pytest.raises(DeploymentCleanupPermissionDenied):
        await svc.clean(execution)

    adapter._err = "You must be logged in to the server (Unauthorized)"
    with pytest.raises(DeploymentClusterAuthError):
        await svc.clean(execution)


def test_standalone_deploy_executions_import_without_cycle() -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = "apps/backend/src"
    proc = subprocess.run(
        [sys.executable, "-c", "import llm_d_lens.deploy.executions, llm_d_lens.deploy.router"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_start_run_ignores_unverified_target_namespace_and_enforces_owner_and_active_check(
    deployment_store, monkeypatch
):
    from types import SimpleNamespace

    from llm_d_lens.deploy import application, capabilities
    from llm_d_lens.deploy.configuration_adapter import configuration_checksum
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest

    capabilities.clear_verified_namespaces()
    svc = application.DeploymentRunManager(deployment_store)
    monkeypatch.setattr(application, "require_active_session", lambda _sid: SimpleNamespace(server_id="cluster-a"))
    monkeypatch.setattr(application, "cluster_deployment_source", lambda _s, _req=None: {"kind": "upstream"})
    monkeypatch.setattr(svc, "_worker", lambda _run=None: SimpleNamespace())
    monkeypatch.setattr(svc, "_schedule_run", lambda _run_id, _worker: None)

    cfg_content = {"model": {"name": "Qwen/Qwen3-0.6B"}}
    cfg = DeployableConfiguration(
        type="optimized-baseline",
        format="helm",
        content=cfg_content,
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(cfg_content),
        provenance={"guide_id": "optimized-baseline"},
    )
    alice = UserDao().create(UserRecord(username="alice-ns-test"))
    bob = UserDao().create(UserRecord(username="bob-ns-test"))
    # 1. A target_namespace without a pool claim is rejected; a claim held by another user is refused too
    from llm_d_lens.db.dao.cluster import ClusterDao, DeploymentNamespaceDao
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    unverified_req = DeploymentRunCreateRequest(
        configurations=[cfg],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "deployment_name": "dep-1",
            "target_namespace": "lens-deploy-66",
        },
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(namespace_pool, "pool_managed", lambda _cid: True)
        with pytest.raises(namespace_pool.NamespaceClaimLostError):
            await svc.start_run(unverified_req, owner_user_id=alice.id)
        dao = ClusterDao()
        scoped.setattr(dao, "_new_cluster_id", lambda _: "cluster-a")
        dao.create("test", "", "")
        DeploymentNamespaceDao().save(
            DeploymentPoolNamespace(
                cluster_id="cluster-a",
                namespace="lens-deploy-66",
                number=66,
                state=PoolNamespaceState.LOCKED,
                holder_draft_id="claim-bob",
                owner_user_id=bob.id,
            )
        )
        unverified_req.provenance["namespace_claim_id"] = "claim-bob"
        with pytest.raises(namespace_pool.NamespaceClaimLostError, match="another user"):
            await svc.start_run(unverified_req, owner_user_id=alice.id)
        assert dao.delete("cluster-a")
        assert DeploymentNamespaceDao().list("cluster-a") == []

    # 2. Cross-user verified namespace cannot be consumed by bob
    capabilities.record_verified_namespace(
        "cluster-a",
        "lens-deploy-60",
        owner_user_id=alice.id,
        deployment_name="dep-alice",
    )
    bob_req = DeploymentRunCreateRequest(
        configurations=[cfg],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "deployment_name": "dep-alice",
        },
    )
    run_bob = await svc.start_run(bob_req, owner_user_id=bob.id)
    assert run_bob.provenance.get("target_namespace") is None

    # 3. Active namespace ownership rejects start_run for alice on the same cluster
    busy_exec = _execution("exec-busy", DeploymentStatus.READY, "lens-deploy-60")
    busy_exec.provenance["cluster_server_id"] = "cluster-a"
    deployment_store.save_execution(busy_exec)
    with pytest.raises(ValueError, match="already used by an active deployment"):
        await svc.start_run(bob_req, owner_user_id=alice.id)


def test_namespace_ownership_check_is_scoped_to_the_execution_cluster():
    """Pool namespace names repeat across clusters: another cluster must not block reuse."""
    from llm_d_lens.deploy.application import ensure_namespace_not_used_by_active_execution

    sprocean_exec = _execution("exec-sprocean", DeploymentStatus.READY, "lens-deploy-01")
    sprocean_exec.provenance = {"cluster_server_id": "sprocean"}
    store = SimpleNamespace(list_executions=lambda: [sprocean_exec])

    # Same namespace on another cluster is free for this cluster...
    ensure_namespace_not_used_by_active_execution(store, "lens-deploy-01", cluster_id="a100")

    # ...but still owned on the cluster where the execution actually runs.
    with pytest.raises(ValueError, match="already used by an active deployment"):
        ensure_namespace_not_used_by_active_execution(store, "lens-deploy-01", cluster_id="sprocean")

    # An execution without a recorded cluster keeps blocking (fail closed).
    legacy_exec = _execution("exec-legacy", DeploymentStatus.READY, "lens-deploy-01")
    legacy_exec.provenance = {}
    legacy_store = SimpleNamespace(list_executions=lambda: [legacy_exec])
    with pytest.raises(ValueError, match="already used by an active deployment"):
        ensure_namespace_not_used_by_active_execution(legacy_store, "lens-deploy-01", cluster_id="a100")


@pytest.mark.asyncio
async def test_failed_and_killed_deployments_clean_in_namespace_on_403_and_pass_cluster_id(monkeypatch, tmp_path):
    from llm_d_lens.deploy import namespace_pool, orphans, prepared_plans
    from llm_d_lens.deploy import service as service_mod
    from llm_d_lens.deploy.contracts import DeploymentKillRequest
    from llm_d_lens.deploy.providers import storage_mount
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog

    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)

    async def fake_occupy(*_args, **_kwargs):
        return None

    monkeypatch.setattr(namespace_pool, "occupy", fake_occupy)
    cleaned_namespaces: list[tuple[str, str]] = []
    validated_calls: list[tuple[str, str | None]] = []

    async def fake_in_namespace_cleanup(cluster_id: str, namespace: str, *, runner=None):
        cleaned_namespaces.append((cluster_id, namespace))
        return ["deployments.apps", "pods"]

    monkeypatch.setattr(orphans, "is_deletable_deployment_namespace", lambda _ns, cluster_id=None: True)
    monkeypatch.setattr(orphans, "cleanup_in_namespace_resources", fake_in_namespace_cleanup)
    monkeypatch.setattr(storage_mount, "require_cached_model", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(service_mod, "resolve_data_plane", lambda *_a, **_kw: _async_val(("standalone_router", None)))
    monkeypatch.setattr(service_mod, "ensure_router_crds", lambda _cid: _async_val({"ok": True}))

    async def _async_val(value):
        return value

    class _FakeAdapter:
        def __init__(self, *, mode: str) -> None:
            self.mode = mode

        def discover(self):
            return SimpleNamespace(provider_ref="optimized-baseline")

        def validate_inputs(self, _def, _snap, _ovr):
            return SimpleNamespace(accepted=True, reasons=[])

        async def render(self, _def, _ovr):
            return GuideDeploymentArtifact(
                guide_id="optimized-baseline",
                artifact_hash="hash-1",
                manifest_ref=str(tmp_path / "m.yaml"),
                manifest_checksum="sha256:abc",
                source_ref="a" * 40,
                deployment_contract={"data_plane_kind": "standalone_router"},
            )

        async def validate_prepared_router(self, _artifact, namespace: str, *, cluster_id: str | None = None):
            validated_calls.append((namespace, cluster_id))

        async def deploy(self, _artifact, ctx):
            return {"namespace": ctx["namespace"], "endpoint_url": "http://router.local"}

        async def diagnostics(self, _exec):
            return {"pods": []}

        async def readiness(self, _exec):
            if self.mode == "readiness_fail":
                return SimpleNamespace(accepted=False, reasons=["CrashLoopBackOff"])
            if self.mode == "create_exception":
                raise RuntimeError("boom during readiness")
            if self.mode == "cancel":
                import asyncio

                raise asyncio.CancelledError()
            return SimpleNamespace(accepted=True, reasons=[])

        async def cleanup(self, _exec, _artifact, *, force=False):
            if self.mode == "kill_cleanup_exception":
                raise RuntimeError("cleanup failed")
            return {"cleaned_up": False, "error": 'namespaces "lens-deploy-67" is forbidden'}

    archive = service_mod.ExecutionLogArchive(tmp_path / "logs")
    released_claims: list[bool] = []

    async def fake_release_pool_namespace(_execution, *, cleaned_up):
        released_claims.append(cleaned_up)
        return

    monkeypatch.setattr(service_mod, "_release_pool_namespace", fake_release_pool_namespace)

    # 1. Prepared plan passes cluster_id to validate_prepared_router, and readiness failure runs Phase-1 cleanup
    adapter_fail = _FakeAdapter(mode="readiness_fail")
    catalog_fail = GuideCatalog([])
    monkeypatch.setattr(catalog_fail, "get_adapter", lambda _ref: adapter_fail)
    svc_fail = service_mod.GuideAdapterDeploymentService(
        catalog_fail, lambda _req: "lens-deploy-67", log_archive=archive
    )
    prepared_artifact = await adapter_fail.render(None, {})
    monkeypatch.setattr(
        prepared_plans,
        "execution_artifact",
        lambda _req: _async_val(
            (prepared_artifact, {"namespace": "lens-deploy-67", "runtime": {}, "data_plane": "standalone_router"})
        ),
    )
    json_artifact = _artifact().model_copy(update={"media_type": "application/json"})
    req_prepared = DeploymentCreateRequest(
        configuration_artifacts=[json_artifact],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-1"}),
        provenance={"cluster_server_id": "cluster-42", "_prepared_plan_id": "plan-1"},
    )
    failed_exec = await svc_fail.create(req_prepared)
    assert validated_calls == [("lens-deploy-67", "cluster-42")]
    assert failed_exec.status == DeploymentStatus.FAILED
    release_marker = failed_exec.diagnostics.value["namespace_pool"]
    assert release_marker["released"] is True
    assert release_marker["namespace"] == "lens-deploy-67"
    cleanup_diag = failed_exec.diagnostics.value["cleanup"]
    assert cleanup_diag["cleaned_up"] is False
    assert cleanup_diag["in_namespace_cleaned"] is True
    assert cleanup_diag["deleted_in_namespace"] == ["deployments.apps", "pods"]

    # 2. Exception during create() also runs Phase-1 cleanup
    adapter_exc = _FakeAdapter(mode="create_exception")
    catalog_exc = GuideCatalog([])
    monkeypatch.setattr(catalog_exc, "get_adapter", lambda _ref: adapter_exc)
    svc_exc = service_mod.GuideAdapterDeploymentService(catalog_exc, lambda _req: "lens-deploy-62", log_archive=archive)
    req_exc = DeploymentCreateRequest(
        configuration_artifacts=[json_artifact],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-2"}),
        provenance={"cluster_server_id": "cluster-42"},
    )
    exc_exec = await svc_exc.create(req_exc)
    assert exc_exec.status == DeploymentStatus.FAILED
    exc_marker = exc_exec.diagnostics.value["namespace_pool"]
    assert exc_marker["released"] is True
    assert exc_marker["namespace"] == "lens-deploy-62"
    assert exc_exec.diagnostics.value["cleanup"]["in_namespace_cleaned"] is True
    assert exc_exec.diagnostics.value["cleanup"]["cleaned_up"] is False

    # 3. kill() on READY execution also runs Phase-1 cleanup on 403 delete namespace
    adapter_ok = _FakeAdapter(mode="ready")
    catalog_ok = GuideCatalog([])
    monkeypatch.setattr(catalog_ok, "get_adapter", lambda _ref: adapter_ok)
    svc_ok = service_mod.GuideAdapterDeploymentService(catalog_ok, lambda _req: "lens-deploy-63", log_archive=archive)
    req_ok = DeploymentCreateRequest(
        configuration_artifacts=[json_artifact],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-3"}),
        provenance={"cluster_server_id": "cluster-42"},
    )
    ready_exec = await svc_ok.create(req_ok)
    assert ready_exec.status == DeploymentStatus.READY
    killed_exec = await svc_ok.kill(
        DeploymentKillRequest(execution_id=ready_exec.execution_id, reason="cancelled"),
        ready_exec,
    )
    assert killed_exec.status == DeploymentStatus.FAILED
    killed_marker = killed_exec.diagnostics.value["namespace_pool"]
    assert killed_marker["released"] is True
    assert killed_marker["namespace"] == "lens-deploy-63"
    assert killed_exec.diagnostics.value["cleanup"]["in_namespace_cleaned"] is True
    assert killed_exec.diagnostics.value["cleanup"]["cleaned_up"] is False
    assert cleaned_namespaces == [
        ("cluster-42", "lens-deploy-67"),
        ("cluster-42", "lens-deploy-62"),
        ("cluster-42", "lens-deploy-63"),
    ]

    # 4. Cancellation during readiness still releases the pool claim before propagating.
    adapter_cancel = _FakeAdapter(mode="cancel")
    catalog_cancel = GuideCatalog([])
    monkeypatch.setattr(catalog_cancel, "get_adapter", lambda _ref: adapter_cancel)
    svc_cancel = service_mod.GuideAdapterDeploymentService(
        catalog_cancel, lambda _req: "lens-deploy-68", log_archive=archive
    )
    req_cancel = DeploymentCreateRequest(
        configuration_artifacts=[json_artifact],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-4"}),
        provenance={"cluster_server_id": "cluster-42"},
    )
    with pytest.raises(service_mod.DeploymentCreationCancelled) as cancelled:
        await svc_cancel.create(req_cancel)
    assert cancelled.value.execution.diagnostics.value["namespace_pool"]["released"] is True

    # 5. A kill whose cleanup raises returns without releasing the claim, so it records no marker.
    adapter_kill_exc = _FakeAdapter(mode="kill_cleanup_exception")
    catalog_kill_exc = GuideCatalog([])
    monkeypatch.setattr(catalog_kill_exc, "get_adapter", lambda _ref: adapter_kill_exc)
    svc_kill_exc = service_mod.GuideAdapterDeploymentService(
        catalog_kill_exc, lambda _req: "lens-deploy-69", log_archive=archive
    )
    req_kill_exc = DeploymentCreateRequest(
        configuration_artifacts=[json_artifact],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-5"}),
        provenance={"cluster_server_id": "cluster-42"},
    )
    ready_kill_exc = await svc_kill_exc.create(req_kill_exc)
    failed_kill_exc = await svc_kill_exc.kill(
        DeploymentKillRequest(execution_id=ready_kill_exc.execution_id, reason="cancelled"),
        ready_kill_exc,
    )
    assert failed_kill_exc.status == DeploymentStatus.FAILED
    assert "namespace_pool" not in failed_kill_exc.diagnostics.value

    # A failed/killed/cancelled deployment releases its pool claim even when provider resources
    # already existed; cleanup did not confirm full removal, so the namespace is not reusable.
    assert released_claims == [False, False, False, False]


@pytest.mark.asyncio
async def test_failed_deployment_records_pool_release_warning_and_delete_checks_live(
    deployment_store, worker_factory, monkeypatch, tmp_path
):
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy import service as service_mod
    from llm_d_lens.deploy.contracts import DeploymentCreateRequest
    from llm_d_lens.deploy.providers import storage_mount
    from llm_d_lens.deploy.providers.guide_adapter import GuideDeploymentArtifact
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog

    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)

    async def fake_occupy(*_args, **_kwargs):
        return None

    monkeypatch.setattr(namespace_pool, "occupy", fake_occupy)

    async def _async_val(value):
        return value

    monkeypatch.setattr(storage_mount, "require_cached_model", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(service_mod, "resolve_data_plane", lambda *_a, **_kw: _async_val(("standalone_router", None)))
    monkeypatch.setattr(service_mod, "ensure_router_crds", lambda _cid: _async_val({"ok": True}))

    class _FailingAdapter:
        def discover(self):
            return SimpleNamespace(provider_ref="optimized-baseline")

        def validate_inputs(self, _def, _snap, _ovr):
            return SimpleNamespace(accepted=True, reasons=[])

        async def render(self, _def, _ovr):
            return GuideDeploymentArtifact(
                guide_id="optimized-baseline",
                artifact_hash="hash-warn",
                manifest_ref=str(tmp_path / "warn.yaml"),
                manifest_checksum="sha256:warn",
                source_ref="b" * 40,
                deployment_contract={"data_plane_kind": "standalone_router"},
            )

        async def deploy(self, _artifact, ctx):
            return {"namespace": ctx["namespace"], "endpoint_url": "http://router.local"}

        async def diagnostics(self, _exec):
            return {"pods": []}

        async def readiness(self, _exec):
            return SimpleNamespace(accepted=False, reasons=["CrashLoopBackOff"])

        async def cleanup(self, _exec, _artifact, *, force=False):
            return {"cleaned_up": True}

    async def fake_release(_execution, *, cleaned_up):
        assert cleaned_up is True
        return "Namespace lens-deploy-72 could not be returned to the pool: forbidden"

    monkeypatch.setattr(service_mod, "_release_pool_namespace", fake_release)
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: _FailingAdapter())
    service = service_mod.GuideAdapterDeploymentService(
        catalog, lambda _req: "lens-deploy-72", log_archive=service_mod.ExecutionLogArchive(tmp_path / "logs")
    )
    request = DeploymentCreateRequest(
        configuration_artifacts=[_artifact().model_copy(update={"media_type": "application/json"})],
        deployment_policy=VersionedPayload(schema_version="v1", value={"deployment_name": "qwen-warn"}),
        provenance={"cluster_server_id": "cluster-42"},
    )

    failed = await service.create(request)

    assert failed.status == DeploymentStatus.FAILED
    marker = failed.diagnostics.value["namespace_pool"]
    assert marker["released"] is False
    assert marker["namespace"] == "lens-deploy-72"
    assert "could not be returned" in marker["warning"]

    # A recorded non-release falls through to the live pool check when deleting.
    stored = deployment_store.get_execution("execution-ready")
    deployment_store.save_execution(
        stored.model_copy(
            update={
                "namespace": "lens-deploy-72",
                "diagnostics": failed.diagnostics.model_copy(update={"value": {"namespace_pool": dict(marker)}}),
            }
        )
    )
    checked: list[str] = []

    async def live_check(_context, checked_execution):
        checked.append(checked_execution.execution_id)
        return False

    monkeypatch.setattr(executions, "_pool_namespace_no_longer_owned", live_check)
    fake_service = FakeDeploymentService()
    worker_factory(fake_service)

    await executions.delete_execution("execution-ready", delete_namespace=False)

    assert checked == ["execution-ready"]
    assert fake_service.cleaned == ["execution-ready"]
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
async def test_cleanup_verify_enforces_stored_digest_and_marker_requirement(deployment_store, monkeypatch):
    from llm_d_lens.deploy import executions as deploy_executions
    from llm_d_lens.deploy import orphans
    from llm_d_lens.deploy.capabilities import DeploymentClusterAuthError
    from llm_d_lens.deploy.executions import DeploymentExecutionConflictError

    exec_rec = _execution("exec-dig", DeploymentStatus.READY, "lens-deploy-61").model_copy(
        update={
            "provenance": {"cluster_server_id": "cluster-a"},
            "diagnostics": VersionedPayload(
                schema_version="deploy-diagnostics.v1",
                value={"cleanup": {"phase1": {"adminCleanup": {"cleanupDigest": "a" * 64}}}},
            ),
        }
    )
    deployment_store.save_execution(exec_rec)
    monkeypatch.setattr(deploy_executions, "_store", deployment_store)

    # Supplying mismatched digest returns 409
    with pytest.raises(DeploymentExecutionConflictError, match="does not match"):
        await deploy_executions.verify_execution_cleanup("exec-dig", cleanup_digest="b" * 64)

    # force_delete_record=True fails unconditionally when canVerifyMarker=True
    async def verified_true_marker(**_kwargs):
        return {
            "verified": False,
            "status": "pending_admin_cleanup",
            "message": "waiting",
            "remainingOperations": [],
            "marker": {"namespace": "lens-edit", "name": "m", "status": "missing", "verified": False},
            "canVerifyMarker": True,
            "warnings": [],
        }

    monkeypatch.setattr(orphans, "verify_deployment_cleanup", verified_true_marker)
    with pytest.raises(DeploymentExecutionConflictError) as force_err:
        await deploy_executions.verify_execution_cleanup("exec-dig", force_delete_record=True)
    assert force_err.value.code == "cleanup_marker_verification_required"

    # 401 re-raised rather than caught by ValueError -> ConflictError
    async def auth_401(**_kwargs):
        raise DeploymentClusterAuthError("Unauthorized")

    monkeypatch.setattr(orphans, "verify_deployment_cleanup", auth_401)
    with pytest.raises(DeploymentClusterAuthError):
        await deploy_executions.verify_execution_cleanup("exec-dig")


@pytest.mark.asyncio
async def test_rebind_cluster_session_rejects_foreign_cluster_session(deployment_store, monkeypatch):
    from fastapi import HTTPException

    from llm_d_lens.deploy import application

    manager = application.DeploymentRunManager(deployment_store)
    run = deployment_store.get_run("run-1")
    original_session_id = str(uuid4())
    run.provenance = {"cluster_server_id": "cluster-a", "cluster_session_id": original_session_id}
    deployment_store.save_run(run)

    foreign_session_id = str(uuid4())
    monkeypatch.setattr(
        application,
        "require_active_session",
        lambda sid: SimpleNamespace(id=sid, server_id="cluster-b"),
    )
    monkeypatch.setattr(router, "_store", deployment_store)
    monkeypatch.setattr(router, "deployment_run_manager", manager)

    with pytest.raises(
        ValueError,
        match="active cluster session is not connected to this deployment's original cluster",
    ):
        manager.rebind_cluster_session("run-1", foreign_session_id)

    with pytest.raises(HTTPException) as exc_info:
        await router.rebind_cluster_session(
            "run-1",
            router.RebindClusterSessionRequest(cluster_session_id=foreign_session_id),
        )
    assert exc_info.value.status_code == 409
    assert "active cluster session is not connected to this deployment's original cluster" in exc_info.value.detail
    persisted = deployment_store.get_run("run-1")
    assert persisted.provenance["cluster_server_id"] == "cluster-a"
    assert persisted.provenance["cluster_session_id"] == original_session_id


@pytest.mark.asyncio
async def test_delete_execution_recovers_stale_or_missing_session_from_registered_cluster(
    deployment_store, tmp_path, monkeypatch
):
    from pathlib import Path

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application

    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", tmp_path / "sessions")
    monkeypatch.setattr(
        cluster_registry,
        "cluster_settings",
        SimpleNamespace(
            session_directory=tmp_path / "sessions",
            namespace_prefix=cluster_registry.cluster_settings.namespace_prefix,
            data_directory=tmp_path / "cluster_data",
        ),
    )

    cluster = ClusterDao().create("registered-cluster", "", "apiVersion: v1\nkind: Config")
    repo_dir = tmp_path / "llm-d"
    (repo_dir / "guides").mkdir(parents=True)

    for label, stale_session_id in [("stale", str(uuid4())), ("missing", None)]:
        run_id = f"run-restart-{label}"
        exec_id = f"exec-restart-{label}"
        prov = {
            "cluster_server_id": cluster.id,
            "deployment_source": {"resolved_repository": str(repo_dir)},
        }
        if stale_session_id is not None:
            prov["cluster_session_id"] = stale_session_id
        case = _case(run_id, 0, exec_id, DeploymentCaseStatus.READY).model_copy(update={"id": f"case-{run_id}"})
        run = DeploymentRun(
            id=run_id,
            status=DeploymentRunStatus.SUCCEEDED,
            cases=[case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=prov,
        )
        deployment_store.create_run(run)
        exec_rec = _execution(exec_id, DeploymentStatus.READY, f"ns-{label}").model_copy(
            update={"provenance": dict(prov)}
        )
        deployment_store.save_execution(exec_rec)

        captured_envs: list[dict[str, str] | None] = []
        service = FakeDeploymentService()

        def build_service(env, _captured=captured_envs, _svc=service):
            _captured.append(env)
            return (_svc, None)

        manager = application.DeploymentRunManager(deployment_store)
        # Seed a stale cached worker with a lifecycle_error to prove worker_for_run refreshes it.
        manager._run_workers[run_id] = SimpleNamespace(_lifecycle_error="cluster session is no longer active")
        monkeypatch.setattr(application, "build_deployment_service_from_environment", build_service)
        monkeypatch.setattr(executions, "deployment_run_manager", manager)
        monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

        response = await router.delete_execution(exec_id)

        assert response.status_code == 204
        assert service.cleaned == [exec_id]
        assert deployment_store.get_execution(exec_id) is None
        assert deployment_store.get_run(run_id) is None
        assert len(captured_envs) == 1
        kubeconfig_path = Path(captured_envs[0]["KUBECONFIG"])
        assert kubeconfig_path.is_file()
        assert kubeconfig_path.parent == (tmp_path / "sessions").resolve()
        assert captured_envs[0]["LLM_D_ROOT"] == str(repo_dir)


@pytest.mark.asyncio
async def test_delete_execution_refuses_when_cluster_unregistered_and_session_is_gone(
    deployment_store, tmp_path, monkeypatch
):
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.executions import DeploymentExecutionConflictError

    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", tmp_path / "sessions")
    monkeypatch.setattr(
        cluster_registry,
        "cluster_settings",
        SimpleNamespace(
            session_directory=tmp_path / "sessions",
            namespace_prefix=cluster_registry.cluster_settings.namespace_prefix,
            data_directory=tmp_path / "cluster_data",
        ),
    )

    repo_dir = tmp_path / "llm-d"
    (repo_dir / "guides").mkdir(parents=True)

    run_id = "run-unregistered"
    exec_id = "exec-unregistered"
    prov = {
        "cluster_server_id": "cluster-missing",
        "cluster_session_id": str(uuid4()),
        "deployment_source": {"resolved_repository": str(repo_dir)},
    }
    case = _case(run_id, 0, exec_id, DeploymentCaseStatus.READY).model_copy(update={"id": f"case-{run_id}"})
    run = DeploymentRun(
        id=run_id,
        status=DeploymentRunStatus.SUCCEEDED,
        cases=[case],
        source_configurations=[
            DeployableConfiguration(
                type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
            )
        ],
        provenance=prov,
    )
    deployment_store.create_run(run)
    deployment_store.save_execution(
        _execution(exec_id, DeploymentStatus.READY, "ns-unreg").model_copy(update={"provenance": dict(prov)})
    )

    service = FakeDeploymentService()
    manager = application.DeploymentRunManager(deployment_store)
    monkeypatch.setattr(application, "build_deployment_service_from_environment", lambda _env: (service, None))
    monkeypatch.setattr(executions, "deployment_run_manager", manager)
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

    with pytest.raises(DeploymentExecutionConflictError, match="cluster session is no longer active"):
        await executions.delete_execution(exec_id)

    response = await router.delete_execution(exec_id)
    assert response.status_code == 409
    body = _payload(response)
    assert body["code"] == "deployment_conflict"
    assert "cluster session is no longer active" in body["detail"]
    assert service.cleaned == []
    assert deployment_store.get_execution(exec_id) is not None
    assert deployment_store.get_run(run_id) is not None

    # Dropping only the Prism record (delete_namespace=False) still succeeds without an active cluster session
    keep_ns_response = await router.delete_execution(exec_id, delete_namespace=False)
    assert keep_ns_response.status_code == 204
    assert service.cleaned == []
    assert deployment_store.get_execution(exec_id) is None
    assert deployment_store.get_run(run_id) is None


@pytest.mark.asyncio
async def test_unsafe_kubeconfig_permissions_not_swallowed_on_recovery_or_cached_worker(
    deployment_store, tmp_path, monkeypatch
):
    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.executions import DeploymentExecutionConflictError

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", sessions_dir)
    monkeypatch.setattr(
        cluster_registry,
        "cluster_settings",
        SimpleNamespace(
            session_directory=sessions_dir,
            namespace_prefix=cluster_registry.cluster_settings.namespace_prefix,
            data_directory=tmp_path / "cluster_data",
        ),
    )

    kubeconfig_text = "apiVersion: v1\nkind: Config"
    cluster = ClusterDao().create("unsafe-perm-cluster", "", kubeconfig_text)
    repo_dir = tmp_path / "llm-d"
    (repo_dir / "guides").mkdir(parents=True)

    # Durable session file on disk with unsafe 0o644 permissions
    durable_session_id = str(uuid4())
    durable_kubeconfig = cluster_sessions.session_kubeconfig_path(durable_session_id)
    durable_kubeconfig.write_text(kubeconfig_text)
    durable_kubeconfig.chmod(0o644)

    run_id = "run-unsafe"
    exec_id = "exec-unsafe"
    prov = {
        "cluster_server_id": cluster.id,
        "cluster_session_id": str(uuid4()),
        "deployment_source": {"resolved_repository": str(repo_dir)},
    }
    case = _case(run_id, 0, exec_id, DeploymentCaseStatus.READY).model_copy(update={"id": f"case-{run_id}"})
    deployment_store.create_run(
        DeploymentRun(
            id=run_id,
            status=DeploymentRunStatus.SUCCEEDED,
            cases=[case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=prov,
        )
    )
    deployment_store.save_execution(
        _execution(exec_id, DeploymentStatus.READY, "ns-unsafe").model_copy(update={"provenance": dict(prov)})
    )

    manager = application.DeploymentRunManager(deployment_store)
    monkeypatch.setattr(executions, "deployment_run_manager", manager)
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

    # 1. Registered-cluster recovery must surface unsafe permissions instead of bypassing chmod checks
    with pytest.raises(DeploymentExecutionConflictError, match="unsafe permissions"):
        await executions.delete_execution(exec_id)

    # 2. Cached worker check must also surface unsafe permissions when the cached session file becomes 0o644
    run = deployment_store.get_run(run_id)
    run.provenance["cluster_session_id"] = durable_session_id
    deployment_store.save_run(run)
    manager._run_workers[run_id] = SimpleNamespace(_lifecycle_error=None)
    with pytest.raises(ValueError, match="unsafe permissions"):
        manager.worker_for_run(run_id)


@pytest.mark.asyncio
async def test_worker_for_run_preserves_active_inflight_worker_and_delete_handles_disabled_runtime(
    deployment_store, tmp_path, monkeypatch
):
    import asyncio

    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application

    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", tmp_path / "sessions")

    run_id = "run-inflight"
    exec_id = "exec-inflight"
    prov = {
        "cluster_server_id": "cluster-missing",
        "cluster_session_id": str(uuid4()),
    }
    case = _case(run_id, 0, exec_id, DeploymentCaseStatus.READY).model_copy(update={"id": f"case-{run_id}"})
    deployment_store.create_run(
        DeploymentRun(
            id=run_id,
            status=DeploymentRunStatus.SUCCEEDED,
            cases=[case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=prov,
        )
    )
    deployment_store.save_execution(
        _execution(exec_id, DeploymentStatus.READY, "ns-inflight").model_copy(update={"provenance": dict(prov)})
    )

    manager = application.DeploymentRunManager(deployment_store)
    inflight_worker = SimpleNamespace(_lifecycle_error=None)
    manager._run_workers[run_id] = inflight_worker
    gate = asyncio.Event()
    task = asyncio.create_task(gate.wait())
    manager._run_tasks[run_id] = task
    try:
        # Session is inactive, but the run is actively executing -> keep the in-flight worker instance
        assert manager.worker_for_run(run_id) is inflight_worker
    finally:
        gate.set()
        await task

    # With runtime disabled (build_deployment_service_from_environment -> None),
    # delete_namespace=False still drops Prism records via the RuntimeConfigurationError fallback.
    manager._run_workers.clear()
    monkeypatch.setattr(application, "build_deployment_service_from_environment", lambda _env: None)
    monkeypatch.setattr(executions, "deployment_run_manager", manager)
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

    response = await router.delete_execution(exec_id, delete_namespace=False)
    assert response.status_code == 204
    assert deployment_store.get_execution(exec_id) is None
    assert deployment_store.get_run(run_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model_token", [None, "hf_test_token"])
@pytest.mark.parametrize("scenario", ["immediate_cancel", "midflight_cancel", "complete_then_evict"])
async def test_restart_case_preserves_active_worker_across_session_invalidation_and_cancels_on_delete(
    deployment_store, tmp_path, monkeypatch, model_token, scenario
):
    import asyncio

    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", tmp_path / "sessions")

    run_id = f"run-restart-{scenario}-{bool(model_token)}"
    orig_exec_id = f"exec-orig-{scenario}-{bool(model_token)}"
    retry_exec_id = f"exec-retry-{scenario}-{bool(model_token)}"
    session_id = str(uuid4())
    prov = {"cluster_server_id": "cluster-missing", "cluster_session_id": session_id}
    failed_case = _case(run_id, 0, orig_exec_id, DeploymentCaseStatus.FAILED).model_copy(
        update={"id": f"case-{run_id}"}
    )
    deployment_store.create_run(
        DeploymentRun(
            id=run_id,
            status=DeploymentRunStatus.FAILED,
            cases=[failed_case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=dict(prov),
        )
    )
    deployment_store.save_execution(
        _execution(orig_exec_id, DeploymentStatus.ROLLED_BACK, f"ns-{scenario}").model_copy(
            update={"provenance": dict(prov)}
        )
    )

    create_started = asyncio.Event()
    release_create = asyncio.Event()
    state = {"session_active": True, "cancelled": False, "killed": [], "cleaned": []}

    class ControlledRestartService:
        async def clean(self, execution, *, preserve_rendered_overlay: bool = False):
            state["cleaned"].append(execution.execution_id)
            return execution.model_copy(update={"status": DeploymentStatus.CLEANED, "endpoint": None})

        async def create(self, request, *, model_token=None, on_initial_execution=None):
            initial = _execution(retry_exec_id, DeploymentStatus.DEPLOYING, f"ns-{scenario}").model_copy(
                update={"provenance": dict(prov)}
            )
            if on_initial_execution is not None:
                on_initial_execution(initial)
            create_started.set()
            try:
                await release_create.wait()
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            return initial.model_copy(update={"status": DeploymentStatus.FAILED, "endpoint": None})

        async def kill(self, request, execution):
            state["killed"].append(execution.execution_id)
            return execution.model_copy(update={"status": DeploymentStatus.CLEANED, "endpoint": None})

    def fake_runtime_overrides(sid):
        if sid == session_id and state["session_active"]:
            return {"KUBECONFIG": str(tmp_path / "kubeconfig")}
        raise ValueError("cluster session is no longer active")

    monkeypatch.setattr(application, "deployment_runtime_overrides", fake_runtime_overrides)
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

    manager = application.DeploymentRunManager(deployment_store)
    worker = DeploymentRunWorker(deployment_store, ControlledRestartService())
    manager._run_workers[run_id] = worker
    monkeypatch.setattr(executions, "deployment_run_manager", manager)

    retry = await worker.restart_case(run_id, failed_case.id, model_token=model_token)

    # Invalidate the cluster session immediately after restart_case() returns,
    # before the event loop even starts _execute_retry.
    state["session_active"] = False
    assert manager.is_run_active(run_id) is True
    assert manager.worker_for_run(run_id) is worker

    if scenario == "immediate_cancel":
        # Cancelling immediately via delete_execution must cancel the scheduled retry task
        # and settle without waiting for the 5s _cancel_and_wait timeout.
        await asyncio.wait_for(
            executions.delete_execution(f"pending:{run_id}:{retry.id}", delete_namespace=True),
            timeout=2.0,
        )
        assert manager.is_run_active(run_id) is False
        assert deployment_store.get_case(run_id, retry.id) is None
        return

    await asyncio.wait_for(create_started.wait(), timeout=2.0)
    # Mid-flight: session is still invalid, but cached worker owns active tasks.
    assert manager.is_run_active(run_id) is True
    assert manager.worker_for_run(run_id) is worker

    # Even if _active_tasks for run_id is cleared while retry_task is still running,
    # _retry_tasks keeps is_run_active(run_id) True until retry_task finishes.
    saved_active = worker._active_tasks.pop(run_id, None)
    try:
        assert manager.is_run_active(run_id) is True
    finally:
        if saved_active is not None:
            worker._active_tasks[run_id] = saved_active

    if scenario == "midflight_cancel":
        await asyncio.wait_for(
            executions.delete_execution(retry_exec_id, delete_namespace=True),
            timeout=2.0,
        )
        assert state["cancelled"] is True
        assert retry_exec_id in state["killed"]
        assert manager.is_run_active(run_id) is False
        assert deployment_store.get_execution(retry_exec_id) is None
    else:
        retry_tasks = list(worker._retry_tasks.get(run_id, ()))
        assert retry_tasks
        release_create.set()
        await asyncio.wait_for(asyncio.gather(*retry_tasks), timeout=2.0)
        assert manager.is_run_active(run_id) is False
        # Once active restart tasks finish, worker_for_run evicts the stale cached worker.
        monkeypatch.setattr(
            application,
            "build_deployment_service_from_environment",
            lambda _env: (ControlledRestartService(), None),
        )
        rebound = manager.worker_for_run(run_id)
        assert rebound is not worker
        assert rebound._lifecycle_error is not None


@pytest.mark.asyncio
async def test_retry_done_callback_retrieves_exception_and_settles_cancelling_run(
    deployment_store, caplog, monkeypatch
):
    import asyncio
    import logging

    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    run_id = "run-retry-exc"
    orig_exec_id = "exec-orig-exc"
    retry_exec_id = "exec-retry-exc"
    prov = {"cluster_server_id": "cluster-1", "cluster_session_id": "session-1"}
    failed_case = _case(run_id, 0, orig_exec_id, DeploymentCaseStatus.FAILED).model_copy(
        update={"id": f"case-{run_id}"}
    )
    deployment_store.create_run(
        DeploymentRun(
            id=run_id,
            status=DeploymentRunStatus.FAILED,
            cases=[failed_case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=dict(prov),
        )
    )
    deployment_store.save_execution(
        _execution(orig_exec_id, DeploymentStatus.ROLLED_BACK, "ns-exc").model_copy(update={"provenance": dict(prov)})
    )

    create_started = asyncio.Event()
    release_create = asyncio.Event()

    class KillFailingRestartService:
        async def clean(self, execution, *, preserve_rendered_overlay: bool = False):
            return execution.model_copy(update={"status": DeploymentStatus.CLEANED, "endpoint": None})

        async def create(self, request, *, model_token=None, on_initial_execution=None):
            initial = _execution(retry_exec_id, DeploymentStatus.DEPLOYING, "ns-exc").model_copy(
                update={"provenance": dict(prov)}
            )
            if on_initial_execution is not None:
                on_initial_execution(initial)
            create_started.set()
            await release_create.wait()
            return initial

        async def kill(self, request, execution):
            raise RuntimeError("kill failed during cancellation")

    manager = application.DeploymentRunManager(deployment_store)
    worker = DeploymentRunWorker(deployment_store, KillFailingRestartService())
    manager._run_workers[run_id] = worker
    monkeypatch.setattr(executions, "deployment_run_manager", manager)

    retry = await worker.restart_case(run_id, failed_case.id, model_token="hf_test_token")  # noqa: S106
    await asyncio.wait_for(create_started.wait(), timeout=2.0)

    with caplog.at_level(logging.ERROR, logger="llm_d_lens.deploy.worker"):
        await asyncio.wait_for(worker._cancel_and_wait(run_id, timeout=5.0), timeout=1.5)

    assert any("Retry task for run run-retry-exc failed" in record.message for record in caplog.records)
    assert "hf_test_token" not in caplog.text
    assert manager.is_run_active(run_id) is False
    settled = deployment_store.get_run(run_id)
    assert settled.status == DeploymentRunStatus.CANCELLED
    assert deployment_store.get_case(run_id, retry.id).status == DeploymentCaseStatus.CANCELLED


@pytest.mark.asyncio
async def test_local_delete_guards_store_mismatch_and_fake_manager_without_local_delete(
    deployment_store, tmp_path, monkeypatch
):
    from llm_d_lens.deploy import application
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    other_store = JsonDeploymentRunStore(tmp_path / "other")
    manager = application.DeploymentRunManager(other_store)
    stale_worker = DeploymentRunWorker(other_store, FakeDeploymentService())
    manager._run_workers["run-1"] = stale_worker

    # Store-mismatch guard rejects cached worker belonging to a different store.
    resolved = manager.worker_for_local_delete("run-1", store=deployment_store)
    assert resolved is not stale_worker
    assert resolved._store is deployment_store

    # Fake manager lacking worker_for_local_delete still succeeds on delete_namespace=False.
    monkeypatch.setattr(
        executions,
        "deployment_run_manager",
        SimpleNamespace(worker_for_run=lambda _rid: stale_worker),
    )
    await executions.delete_execution("execution-ready", delete_namespace=False)
    assert deployment_store.get_execution("execution-ready") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_cached_worker", [True, False])
@pytest.mark.parametrize("mode", ["delete_exec", "verify_cleanup"])
async def test_local_only_delete_ignores_unsafe_kubeconfig_while_namespace_delete_rejects(
    deployment_store, tmp_path, monkeypatch, with_cached_worker, mode
):
    import asyncio

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.cluster import sessions as cluster_sessions
    from llm_d_lens.deploy import application, orphans
    from llm_d_lens.deploy.executions import DeploymentExecutionConflictError
    from llm_d_lens.deploy.worker import DeploymentRunWorker

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setattr(cluster_sessions, "_sessions", {})
    monkeypatch.setattr(cluster_sessions, "_SESSION_DIRECTORY", sessions_dir)
    monkeypatch.setattr(
        cluster_registry,
        "cluster_settings",
        SimpleNamespace(
            session_directory=sessions_dir,
            namespace_prefix=cluster_registry.cluster_settings.namespace_prefix,
            data_directory=tmp_path / "cluster_data",
        ),
    )

    kubeconfig_text = "apiVersion: v1\nkind: Config"
    cluster = ClusterDao().create(f"unsafe-local-del-{with_cached_worker}-{mode}", "", kubeconfig_text)
    repo_dir = tmp_path / "llm-d"
    (repo_dir / "guides").mkdir(parents=True)

    session_id = str(uuid4())
    kubeconfig_path = cluster_sessions.session_kubeconfig_path(session_id)
    kubeconfig_path.write_text(kubeconfig_text)
    kubeconfig_path.chmod(0o644)

    role = RoleDao().create(RoleRecord(name=f"dep-unsafe-role-{with_cached_worker}-{mode}"))
    auth_service, add_share = _resource_bindings(role_id=role.id)

    run_id = f"run-unsafe-{with_cached_worker}-{mode}"
    exec_id = f"exec-unsafe-{with_cached_worker}-{mode}"
    prov = {
        "cluster_server_id": cluster.id,
        "cluster_session_id": session_id,
        "deployment_source": {"resolved_repository": str(repo_dir)},
    }
    case = _case(run_id, 0, exec_id, DeploymentCaseStatus.READY).model_copy(update={"id": f"case-{run_id}"})
    deployment_store.create_run(
        DeploymentRun(
            id=run_id,
            status=(
                DeploymentRunStatus.RUNNING
                if (with_cached_worker and mode == "delete_exec")
                else DeploymentRunStatus.SUCCEEDED
            ),
            cases=[case],
            source_configurations=[
                DeployableConfiguration(
                    type="optimized-baseline", format="helm", provider_ref="optimized-baseline", checksum="checksum"
                )
            ],
            provenance=dict(prov),
        )
    )
    deployment_store.save_execution(
        _execution(exec_id, DeploymentStatus.READY, f"ns-{mode}").model_copy(update={"provenance": dict(prov)})
    )
    add_share("user", "deployment_execution", exec_id)
    add_share("group", "deployment_run", run_id)

    manager = application.DeploymentRunManager(deployment_store)
    monkeypatch.setattr(executions, "deployment_run_manager", manager)
    monkeypatch.setattr("llm_d_lens.cluster.service.resolve_proxy_env", lambda _cid: {})

    cancelled_flag = False
    inflight_task = None
    if with_cached_worker:
        cached_worker = DeploymentRunWorker(deployment_store, FakeDeploymentService())
        if mode == "delete_exec":
            gate = asyncio.Event()
            inflight_started = asyncio.Event()

            async def inflight():
                nonlocal cancelled_flag
                inflight_started.set()
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    cancelled_flag = True
                    raise

            inflight_task = asyncio.create_task(inflight())
            await inflight_started.wait()
            cached_worker._active_tasks[run_id] = {inflight_task}
        manager._run_workers[run_id] = cached_worker

    # Strict delete_namespace=True still fails on unsafe kubeconfig permissions even with an active cached worker.
    with pytest.raises(DeploymentExecutionConflictError, match="unsafe permissions"):
        await executions.delete_execution(exec_id, delete_namespace=True)
    assert cancelled_flag is False

    # Active usage check is still enforced for local-only deletion.
    usage.register_usage_probe("evaluate", lambda eid: "active benchmark" if eid == exec_id else None)
    with pytest.raises(DeploymentExecutionConflictError, match="active benchmark"):
        await executions.delete_execution(exec_id, delete_namespace=False)
    assert deployment_store.get_execution(exec_id) is not None
    assert len(auth_service.list_resource_shares("deployment_execution", exec_id)) == 1
    assert cancelled_flag is False

    monkeypatch.setattr(usage, "_probes", {})
    if mode == "delete_exec":
        await executions.delete_execution(exec_id, delete_namespace=False)
        if inflight_task is not None:
            assert inflight_task.done()
            assert cancelled_flag is True
    else:

        async def verified_cleanup(**_kwargs):
            return {
                "verified": True,
                "status": "verified",
                "message": "cleaned",
                "remainingOperations": [],
                "marker": {"namespace": "lens-edit", "name": "m", "status": "verified", "verified": True},
                "canVerifyMarker": True,
                "warnings": [],
            }

        monkeypatch.setattr(orphans, "verify_deployment_cleanup", verified_cleanup)
        result = await executions.verify_execution_cleanup(exec_id, delete_record_on_verify=True)
        assert result["deleted"] is True

    assert deployment_store.get_execution(exec_id) is None
    assert deployment_store.get_run(run_id) is None
    assert auth_service.list_resource_shares("deployment_execution", exec_id) == []
    assert auth_service.list_resource_shares("deployment_run", run_id) == []


@pytest.mark.asyncio
async def test_clean_refuses_to_release_pool_when_ownership_was_not_attempted(deployment_store, monkeypatch):
    from llm_d_lens.deploy import service as service_module
    from llm_d_lens.deploy.contracts import DeploymentCleanupNotAttemptedError
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        async def diagnostics(self, _exec):
            return {}

        async def cleanup(self, _exec, _artifact, *, force=False):
            raise DeploymentCleanupNotAttemptedError("Namespace is not owned by this deployment")

    adapter = _Adapter()
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-01", log_archive=None)
    released: list[bool] = []

    async def fake_release(_execution, *, cleaned_up):
        released.append(cleaned_up)

    monkeypatch.setattr(service_module, "_release_pool_namespace", fake_release)
    execution = deployment_store.get_execution("execution-ready").model_copy(update={"namespace": "lens-deploy-01"})
    deployment_store.save_execution(execution)

    with pytest.raises(DeploymentCleanupNotAttemptedError):
        await svc.clean(execution)

    assert released == []
    assert deployment_store.get_execution("execution-ready").status == DeploymentStatus.READY


@pytest.mark.asyncio
async def test_clean_treats_a_released_pool_namespace_as_cleaned(deployment_store, monkeypatch):
    from llm_d_lens.deploy import service as service_module
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        async def diagnostics(self, _exec):
            return {}

        async def cleanup(self, _exec, _artifact, *, force=False):
            return {"cleaned_up": False, "error": 'namespaces "lens-deploy-01" is forbidden'}

    adapter = _Adapter()
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-01", log_archive=None)
    svc._store = lambda execution: execution  # type: ignore[method-assign]
    svc._archive_snapshot = lambda *_a, **_kw: None  # type: ignore[method-assign]

    released: list[bool] = []

    async def fake_release(_execution, *, cleaned_up):
        released.append(cleaned_up)

    async def fake_stop(_execution):
        return None

    from llm_d_lens.deploy import namespace_pool

    monkeypatch.setattr(service_module, "_release_pool_namespace", fake_release)
    monkeypatch.setattr(executions, "_stop_execution_port_forward", fake_stop)
    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)

    execution = _execution("exec-pool-clean", DeploymentStatus.READY, "lens-deploy-01")
    svc._provider_executions[execution.execution_id] = (adapter, SimpleNamespace(), {})

    cleaned = await svc.clean(execution)

    assert released == [False]
    assert cleaned.status == DeploymentStatus.CLEANED
    assert cleaned.diagnostics.value["cleanup"]["namespace_kept"] is True
    assert cleaned.diagnostics.value["cleanup"]["namespace_pool_released"] is True
    assert cleaned.diagnostics.value["namespace_pool"] == {
        "namespace": "lens-deploy-01",
        "released": True,
    }


@pytest.mark.asyncio
async def test_clean_with_recorded_pool_release_skips_cluster(monkeypatch):
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        async def diagnostics(self, _exec):
            raise AssertionError("a recorded release must not read the cluster")

        async def cleanup(self, _exec, _artifact, *, force=False):
            raise AssertionError("a recorded release must not clean the namespace")

    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: _Adapter())
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-02", log_archive=None)
    svc._store = lambda execution: execution  # type: ignore[method-assign]
    stopped: list[str] = []

    async def fake_stop(context):
        stopped.append(context.execution_id)

    monkeypatch.setattr(executions, "_stop_execution_port_forward", fake_stop)
    execution = _execution("exec-clean-released", DeploymentStatus.FAILED, "lens-deploy-02")
    execution = execution.model_copy(
        update={
            "diagnostics": VersionedPayload(
                schema_version="deploy-diagnostics.v1",
                value={"namespace_pool": {"namespace": "lens-deploy-02", "released": True}},
            )
        }
    )

    cleaned = await svc.clean(execution)

    assert stopped == ["exec-clean-released"]
    assert cleaned.status == DeploymentStatus.CLEANED
    assert cleaned.diagnostics.value["namespace_pool"]["released"] is True
    assert cleaned.diagnostics.value["cleanup"] == {
        "cleaned_up": True,
        "reason": "namespace_pool_already_released",
    }


@pytest.mark.asyncio
async def test_clean_cleanup_exception_records_pool_release_before_reraising(monkeypatch):
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy import service as service_module
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class CleanupBoomError(Exception):
        pass

    class _Adapter:
        cleanup_calls = 0

        async def diagnostics(self, _exec):
            return {}

        async def cleanup(self, _exec, _artifact, *, force=False):
            type(self).cleanup_calls += 1
            raise CleanupBoomError("partial cleanup failed")

    adapter = _Adapter()
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-01", log_archive=None)
    stored: dict[str, DeploymentExecution] = {}

    def fake_store(saved_execution):
        stored[saved_execution.execution_id] = saved_execution
        return saved_execution

    svc._store = fake_store  # type: ignore[method-assign]
    svc._archive_snapshot = lambda *_a, **_kw: None  # type: ignore[method-assign]

    async def fake_release(_execution, *, cleaned_up):
        assert cleaned_up is False

    async def fake_stop(_execution):
        return

    monkeypatch.setattr(service_module, "_release_pool_namespace", fake_release)
    monkeypatch.setattr(executions, "_stop_execution_port_forward", fake_stop)
    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)
    execution = _execution("exec-clean-boom", DeploymentStatus.READY, "lens-deploy-01")
    execution = execution.model_copy(
        update={
            "diagnostics": VersionedPayload(
                schema_version="deploy-diagnostics.v1",
                value={"cleanup": {"cleaned_up": False}},
            )
        }
    )
    svc._provider_executions[execution.execution_id] = (adapter, SimpleNamespace(), {})

    with pytest.raises(CleanupBoomError, match="partial cleanup failed"):
        await svc.clean(execution)

    saved = stored[execution.execution_id]
    assert saved.diagnostics.value["namespace_pool"] == {
        "namespace": "lens-deploy-01",
        "released": True,
    }

    # A retry sees the recorded release and takes the record-only early branch.
    cleaned = await svc.clean(saved)

    assert adapter.cleanup_calls == 1
    assert cleaned.status == DeploymentStatus.CLEANED
    assert cleaned.diagnostics.value["cleanup"]["reason"] == "namespace_pool_already_released"


@pytest.mark.asyncio
async def test_refresh_diagnostics_keeps_pool_release_marker_only_while_failed(monkeypatch):
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        accepted = False

        async def readiness(self, _exec):
            return SimpleNamespace(accepted=self.accepted, reasons=[] if self.accepted else ["CrashLoopBackOff"])

        async def diagnostics(self, _exec):
            return {"pods": []}

    adapter = _Adapter()
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-02", log_archive=None)
    svc._store = lambda execution: execution  # type: ignore[method-assign]
    svc._archive_snapshot = lambda *_a, **_kw: None  # type: ignore[method-assign]
    marker = VersionedPayload(
        schema_version="deploy-diagnostics.v1",
        value={"namespace_pool": {"namespace": "lens-deploy-02", "released": True}},
    )

    failed = _execution("exec-refresh-failed", DeploymentStatus.FAILED, "lens-deploy-02")
    failed = failed.model_copy(update={"diagnostics": marker})
    svc._provider_executions[failed.execution_id] = (adapter, SimpleNamespace(), {"endpoint_url": "http://x"})

    refreshed = await svc.refresh_diagnostics(failed)

    assert refreshed.status == DeploymentStatus.FAILED
    assert refreshed.diagnostics.value["namespace_pool"]["released"] is True

    adapter.accepted = True
    ready = _execution("exec-refresh-ready", DeploymentStatus.READY, "lens-deploy-02")
    ready = ready.model_copy(update={"diagnostics": marker})
    svc._provider_executions[ready.execution_id] = (adapter, SimpleNamespace(), {"endpoint_url": "http://x"})

    refreshed_ready = await svc.refresh_diagnostics(ready)

    assert refreshed_ready.status == DeploymentStatus.READY
    assert "namespace_pool" not in refreshed_ready.diagnostics.value


@pytest.mark.asyncio
async def test_clean_stops_port_forward_after_a_cleanup_attempt(deployment_store, monkeypatch):
    from llm_d_lens.deploy import service as service_module
    from llm_d_lens.deploy.providers.guide_catalog import GuideCatalog
    from llm_d_lens.deploy.service import GuideAdapterDeploymentService

    class _Adapter:
        async def diagnostics(self, _exec):
            return {}

        async def cleanup(self, _exec, _artifact, *, force=False):
            return {"cleaned_up": False, "error": "partial cleanup"}

    adapter = _Adapter()
    catalog = GuideCatalog([])
    monkeypatch.setattr(catalog, "get_adapter", lambda _ref: adapter)
    svc = GuideAdapterDeploymentService(catalog, lambda _req: "lens-deploy-64", log_archive=None)
    stopped: list[str] = []

    async def fake_stop(context):
        stopped.append(context.execution_id)

    async def fake_release(_execution, *, cleaned_up):
        return None

    monkeypatch.setattr(executions, "_stop_execution_port_forward", fake_stop)
    monkeypatch.setattr(service_module, "_release_pool_namespace", fake_release)
    execution = _execution("exec-clean", DeploymentStatus.READY, "lens-deploy-64")
    deployment_store.save_execution(execution)

    await svc.clean(execution)

    assert stopped == ["exec-clean"]


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", ["lens-deploy-65", "llmd-qwen-custom"])
async def test_clean_never_reports_satellite_pv_cleanup(monkeypatch, namespace):
    from llm_d_lens.deploy import executions as execution_module
    from llm_d_lens.deploy import orphans
    from llm_d_lens.deploy import service as deploy_service

    assert not hasattr(orphans, "delete_satellite_pv")

    async def _release(execution, *, cleaned_up):
        return None

    async def _stop(_execution):
        return None

    monkeypatch.setattr(deploy_service, "_release_pool_namespace", _release)
    monkeypatch.setattr(execution_module, "_stop_execution_port_forward", _stop)

    service = deploy_service.GuideAdapterDeploymentService(None, None)
    service._store = lambda execution: execution  # type: ignore[method-assign]
    service._archive_snapshot = lambda *_a, **_kw: None  # type: ignore[method-assign]

    class _Adapter:
        async def diagnostics(self, _provider_execution):
            return {}

        async def cleanup(self, _provider_execution, _artifact, *, force):
            return {"cleaned_up": True}

    execution = _execution("execution-satellite", DeploymentStatus.READY, namespace)
    service._provider_executions[execution.execution_id] = (_Adapter(), SimpleNamespace(), {})

    cleaned = await service.clean(execution)

    cleanup = (cleaned.diagnostics.value if cleaned.diagnostics else {}).get("cleanup") or {}
    assert cleanup.get("cleaned_up") is True
    assert "satellite_pv" not in cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_cleaned_up", [True, False])
async def test_clean_runs_cluster_rbac_cleanup_before_lease_release(monkeypatch, adapter_cleaned_up):
    from llm_d_lens.deploy import executions as execution_module
    from llm_d_lens.deploy import namespace_pool, orphans
    from llm_d_lens.deploy import service as deploy_service

    events: list[tuple[str, dict]] = []
    lease_held = True
    manifest_yaml = (
        "kind: ClusterRoleBinding\nmetadata:\n  name: router-epp-rb\n"
        "subjects:\n  - kind: ServiceAccount\n    name: epp\n    namespace: lens-deploy-68\n"
    )

    async def _fake_rbac(runner, namespace, *, manifest=None, helm_releases=()):
        events.append(
            (
                "cluster_rbac",
                {
                    "lease_held": lease_held,
                    "namespace": namespace,
                    "manifest": manifest,
                    "helm_releases": list(helm_releases),
                },
            )
        )
        return {"deleted": [{"kind": "clusterrolebinding", "name": "router-epp-rb"}]}

    async def _fake_clean_resources(_runner, _ns, *, lens_only=False):
        return {"cleaned_up": True, "deleted": []}

    async def _fake_guard(_runner, _cid, _ns, _draft_id, *, locked_only=False):
        return SimpleNamespace(acquire_time=None, holder="inst/cluster-1/req"), True, None

    async def _fake_release_guard(_runner, _cid, _ns, _draft_id, _lease):
        nonlocal lease_held
        lease_held = False
        events.append(("release_guard_lease", {}))
        return True, False

    async def _fake_blockers(_runner, _ns, **_kw):
        return []

    class _FakeDao:
        def get(self, _cid, _ns):
            return None

        def save(self, entry):
            return entry

    async def _stop(_execution):
        return None

    monkeypatch.setattr(orphans, "cleanup_namespace_cluster_rbac", _fake_rbac)
    monkeypatch.setattr(namespace_pool, "clean_namespace_resources", _fake_clean_resources)
    monkeypatch.setattr(namespace_pool, "_guard_claim_for_cleanup", _fake_guard)
    monkeypatch.setattr(namespace_pool, "_release_guard_lease", _fake_release_guard)
    monkeypatch.setattr(namespace_pool, "_checked_blockers", _fake_blockers)
    monkeypatch.setattr(namespace_pool, "_dao", lambda: _FakeDao())
    monkeypatch.setattr(namespace_pool, "model_service_reference", lambda _c, _n: None)
    monkeypatch.setattr(namespace_pool, "deployment_reference", lambda _c, _n, **_kw: None)
    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _c: True)
    monkeypatch.setattr(namespace_pool, "_runner_for", lambda _c, runner=None: SimpleNamespace())
    monkeypatch.setattr(deploy_service, "scoped_runner", lambda _c: SimpleNamespace(), raising=False)
    monkeypatch.setattr(
        "llm_d_lens.infrastructure.kubernetes.scoped_runner",
        lambda _c: SimpleNamespace(),
    )
    monkeypatch.setattr(execution_module, "_stop_execution_port_forward", _stop)

    service = deploy_service.GuideAdapterDeploymentService(None, None)
    service._store = lambda execution: execution  # type: ignore[method-assign]
    service._archive_snapshot = lambda *_a, **_kw: None  # type: ignore[method-assign]

    class _Adapter:
        async def diagnostics(self, _provider_execution):
            return {}

        async def cleanup(self, _provider_execution, _artifact, *, force):
            if adapter_cleaned_up:
                return {"cleaned_up": True}
            return {"cleaned_up": False, "error": 'namespaces "lens-deploy-68" is forbidden'}

    execution = _execution("execution-rbac-order", DeploymentStatus.READY, "lens-deploy-68")
    service._provider_executions[execution.execution_id] = (
        _Adapter(),
        SimpleNamespace(),
        {"router_rendered_manifest": manifest_yaml, "router_release_name": "router-rel"},
    )

    cleaned = await service.clean(execution)

    rbac_events = [item for item in events if item[0] == "cluster_rbac"]
    assert len(rbac_events) == 1
    assert rbac_events[0][1]["lease_held"] is True
    assert rbac_events[0][1]["manifest"] == manifest_yaml
    assert rbac_events[0][1]["helm_releases"] == ["router-rel"]
    assert events.index(rbac_events[0]) < events.index(("release_guard_lease", {}))
    assert cleaned.status == DeploymentStatus.CLEANED
    assert cleaned.diagnostics.value["cleanup"]["cluster_rbac"] == {
        "deleted": [{"kind": "clusterrolebinding", "name": "router-epp-rb"}]
    }


def _claim_start_run_request(*, claim_id: str, deployment_name: str):
    from llm_d_lens.deploy.configuration_adapter import configuration_checksum
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRunCreateRequest

    content = {"model": {"name": "Qwen/Qwen3-0.6B"}}
    configuration = DeployableConfiguration(
        type="optimized-baseline",
        format="helm",
        content=content,
        provider_ref="optimized-baseline",
        checksum=configuration_checksum(content),
        provenance={"guide_id": "optimized-baseline"},
    )
    return DeploymentRunCreateRequest(
        configurations=[configuration],
        provenance={
            "cluster_session_id": "sess-1",
            "cluster_server_id": "cluster-a",
            "deployment_name": deployment_name,
            "namespace_claim_id": claim_id,
        },
    )


def _claim_start_run_environment(monkeypatch, deployment_store):
    from llm_d_lens.db.dao.cluster import ClusterDao, DeploymentNamespaceDao
    from llm_d_lens.deploy import application, capabilities, namespace_pool
    from llm_d_lens.deploy.contracts import DeploymentPoolNamespace, PoolNamespaceState

    capabilities.clear_verified_namespaces()
    svc = application.DeploymentRunManager(deployment_store)
    monkeypatch.setattr(application, "require_active_session", lambda _sid: SimpleNamespace(server_id="cluster-a"))
    monkeypatch.setattr(application, "cluster_deployment_source", lambda _s, _req=None: {"kind": "upstream"})
    monkeypatch.setattr(svc, "_worker", lambda _run=None: SimpleNamespace())
    monkeypatch.setattr(svc, "_schedule_run", lambda _run_id, _worker: None)
    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)
    dao = ClusterDao()
    monkeypatch.setattr(dao, "_new_cluster_id", lambda _: "cluster-a")
    assert dao.create("claim-start-run", "", "")
    owner = UserDao().create(UserRecord(username="claim-start-run-owner"))
    DeploymentNamespaceDao().save(
        DeploymentPoolNamespace(
            cluster_id="cluster-a",
            namespace="lens-deploy-03",
            number=3,
            state=PoolNamespaceState.LOCKED,
            holder_draft_id="claim-03",
            owner_user_id=owner.id,
        )
    )
    return svc, dao, owner, DeploymentNamespaceDao


@pytest.mark.asyncio
async def test_start_run_uses_a_claim_id_and_records_the_resolved_namespace(deployment_store, monkeypatch):
    svc, dao, owner, deployment_namespace_dao = _claim_start_run_environment(monkeypatch, deployment_store)
    request = _claim_start_run_request(claim_id="claim-03", deployment_name="dep-claim")
    try:
        run = await svc.start_run(request, owner_user_id=owner.id)
        entry_state = deployment_namespace_dao().get("cluster-a", "lens-deploy-03").state.value
    finally:
        dao.delete("cluster-a")

    assert run.provenance["namespace_claim_id"] == "claim-03"
    assert run.provenance["target_namespace"] == "lens-deploy-03"
    case = run.cases[0]
    assert case.create_request.provenance["namespace_claim_id"] == "claim-03"
    assert case.create_request.provenance["target_namespace"] == "lens-deploy-03"
    policy = (case.create_request.deployment_policy.value or {}).get("namespace_policy") or {}
    assert policy.get("exact") == "lens-deploy-03"
    assert entry_state == "locked"


@pytest.mark.asyncio
async def test_start_run_rejects_an_unknown_claim_without_allocating_another_namespace(deployment_store, monkeypatch):
    from llm_d_lens.deploy import namespace_pool

    svc, dao, owner, deployment_namespace_dao = _claim_start_run_environment(monkeypatch, deployment_store)
    request = _claim_start_run_request(claim_id="claim-gone", deployment_name="dep-gone")
    before = [entry.namespace for entry in deployment_namespace_dao().list("cluster-a")]
    try:
        with pytest.raises(namespace_pool.NamespaceClaimLostError, match="not found"):
            await svc.start_run(request, owner_user_id=owner.id)
        after = [entry.namespace for entry in deployment_namespace_dao().list("cluster-a")]
    finally:
        dao.delete("cluster-a")

    assert after == before
    assert "lens-deploy-03" in after


def test_retry_case_strips_the_consumed_claim_and_keeps_the_target_namespace():
    from llm_d_lens.deploy.contracts import DeployableConfiguration, DeploymentRun, DeploymentRunStatus
    from llm_d_lens.deploy.plan_service import DeploymentPlanService

    case = _case("run-retry", 0, "exec-1", DeploymentCaseStatus.FAILED)
    case.create_request.provenance = {
        "cluster_server_id": "cluster-a",
        "namespace_claim_id": "claim-old",
        "target_namespace": "lens-deploy-03",
    }
    case.create_request.deployment_policy = VersionedPayload(
        schema_version="v1",
        value={"deployment_name": "qwen-0", "namespace_policy": {"exact": "lens-deploy-03"}},
    )
    run = DeploymentRun(
        id="run-retry",
        status=DeploymentRunStatus.FAILED,
        source_configurations=[
            DeployableConfiguration(
                type="optimized-baseline",
                format="helm",
                content={"model": {"name": "Qwen/Qwen3-0.6B"}},
                provider_ref="optimized-baseline",
                checksum="checksum",
            )
        ],
        cases=[case],
    )
    store = SimpleNamespace(get_run=lambda _run_id: run, save_run=lambda _run: None)

    retry = DeploymentPlanService(store).retry_case(run.id, case.id)

    assert "namespace_claim_id" not in retry.create_request.provenance
    assert retry.create_request.provenance["target_namespace"] == "lens-deploy-03"
    policy = (retry.create_request.deployment_policy.value or {}).get("namespace_policy") or {}
    assert policy.get("exact") == "lens-deploy-03"


@pytest.mark.asyncio
async def test_occupy_pool_namespace_never_reallocates_a_claimed_namespace(monkeypatch):
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy import service as service_mod
    from llm_d_lens.deploy.contracts import DeploymentCreateRequest

    async def lost(*_args, **_kwargs):
        raise namespace_pool.NamespaceClaimLostError("lost")

    acquired: list[str] = []

    async def fake_acquire(*_args, **_kwargs):
        acquired.append("lens-deploy-09")
        return SimpleNamespace(namespace="lens-deploy-09")

    monkeypatch.setattr(namespace_pool, "occupy", lost)
    monkeypatch.setattr(namespace_pool, "acquire", fake_acquire)
    request = DeploymentCreateRequest(
        configuration_artifacts=[_artifact()],
        provenance={"cluster_server_id": "cluster-a", "namespace_claim_id": "claim-03"},
        deployment_policy=VersionedPayload(schema_version="v1", value={}),
    )

    with pytest.raises(namespace_pool.NamespaceClaimLostError):
        await service_mod._occupy_pool_namespace(request, "lens-deploy-03", prepared=False)
    assert acquired == []

    request.provenance.pop("namespace_claim_id")
    assert await service_mod._occupy_pool_namespace(request, "lens-deploy-03", prepared=False) == "lens-deploy-09"
    assert acquired == ["lens-deploy-09"]


@pytest.mark.asyncio
async def test_retry_target_namespace_is_accepted_after_the_claim_is_released(monkeypatch):
    from llm_d_lens.deploy import namespace_pool
    from llm_d_lens.deploy.application import resolve_bootstrapped_target_namespace

    monkeypatch.setattr(namespace_pool, "pool_managed", lambda _cid: True)
    case = SimpleNamespace(create_request=SimpleNamespace(provenance={}))
    retry = SimpleNamespace(
        provenance={"target_namespace": "lens-deploy-03", "retry_of": {"run_id": "run", "case_id": "case"}}
    )
    assert await resolve_bootstrapped_target_namespace("cluster-a", retry, case) == "lens-deploy-03"

    non_retry = SimpleNamespace(provenance={"target_namespace": "lens-deploy-03"})
    with pytest.raises(namespace_pool.NamespaceClaimLostError):
        await resolve_bootstrapped_target_namespace("cluster-a", non_retry, case)
