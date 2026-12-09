"""Tests for the model-service domain: tokens, selection, routing and usage."""

from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.auth.contracts import Principal, RoleBinding, ScopeType
from llm_d_lens.auth.records import UserRecord
from llm_d_lens.auth.service import AuthService
from llm_d_lens.db.dao.user import UserDao
from llm_d_lens.model_service.contracts import (
    AuthorizeRequest,
    GroupCreateRequest,
    GroupPublishRequest,
    GroupUpdateRequest,
    MemberCreateRequest,
    MemberUpdateRequest,
    ModelGrantRequest,
    UsageRecord,
    UsageRecordRequest,
)
from llm_d_lens.model_service.selection import (
    RandomSelection,
    RoundRobinSelection,
    WeightedSelection,
    available_policies,
    get_strategy,
    select_member,
)
from llm_d_lens.model_service.service import (
    ModelService,
    ModelServiceConflictError,
    ModelServiceNotFoundError,
    ModelServiceUnauthorizedError,
)
from llm_d_lens.model_service.tokens import ModelTokenService, generate_model_token, hash_model_token


def _create_user(username: str) -> UserRecord:
    return UserDao().create(UserRecord(username=username))


def _patch_target(
    monkeypatch, *, execution_id: str = "exec-1", cluster_id: str = "cluster-a", kind: str = "llm-d-epp"
) -> None:
    from llm_d_lens.model_service import service as service_module
    from llm_d_lens.model_service.targets import ExecutionTarget

    monkeypatch.setattr(
        service_module,
        "resolve_execution_target",
        lambda _eid: ExecutionTarget(
            execution_id=execution_id,
            cluster_id=cluster_id,
            namespace="ns",
            service="vllm",
            port=8000,
            endpoint_kind=kind,
            model_ref="Qwen/Qwen3-8B",
            status="ready",
            display_name="Qwen3 8B",
            name="qwen-qwen3-8b-202609210558",
            model="Qwen/Qwen3-8B",
        ),
    )


def _admin_principal(user_id: str, username: str) -> Principal:
    return Principal(
        user_id=user_id,
        username=username,
        bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
    )


class _StubAuth(AuthService):
    def principal_for(self, user: UserRecord) -> Principal:
        return _admin_principal(user.id, user.username)


def _service() -> ModelService:
    return ModelService(auth_service=_StubAuth())


# --- tokens ------------------------------------------------------------------


@pytest.mark.parametrize("status", ["active", "draining", "disabled"])
def test_published_member_blocks_deployment_lifecycle_until_unpublished(monkeypatch, status):
    import importlib

    router = importlib.import_module("llm_d_lens.model_service.router")
    members = [SimpleNamespace(execution_id="exec-1", group_id="model-1", status=status)]
    monkeypatch.setattr(router, "_service", SimpleNamespace(list_members=lambda: members))
    assert "unpublish" in router._deployment_usage_reason("exec-1")
    assert router._deployment_usage_reason("exec-other") is None
    members.clear()
    assert router._deployment_usage_reason("exec-1") is None


def test_generated_token_has_prefix_and_hash_is_stable():
    raw = generate_model_token()
    assert raw.startswith("lens-mk-")
    assert len(hash_model_token(raw)) == 64
    assert hash_model_token(raw) == hash_model_token(raw)


def test_token_create_validate_and_revoke():
    user = _create_user("token-owner")
    service = ModelTokenService()
    token, raw = service.create(user.id, name="laptop")
    assert token.token_hint == raw[-4:]

    validated = service.validate(raw)
    assert validated is not None and validated.id == token.id

    assert service.revoke(user.id, token.id) is True
    assert service.validate(raw) is None
    assert service.revoke(user.id, "missing") is False


def test_token_regenerate_revokes_previous_active():
    user = _create_user("regen-owner")
    service = ModelTokenService()
    first, first_raw = service.create(user.id)
    second, second_raw = service.regenerate(user.id)
    assert second.id != first.id
    assert service.validate(first_raw) is None
    assert service.validate(second_raw) is not None


# --- selection ---------------------------------------------------------------


def test_selection_registry_lists_implemented_policies():
    assert available_policies() == ["random", "round_robin", "weighted"]
    assert get_strategy("random").name == "random"
    assert get_strategy("round_robin").name == "round_robin"
    assert get_strategy("weighted").name == "weighted"
    with pytest.raises(ValueError):
        get_strategy("affinity")


def test_weighted_selection_prefers_heavier_candidates():
    class Candidate:
        def __init__(self, name, weight):
            self.name = name
            self.weight = weight

    strategy = WeightedSelection(random.Random(0))  # noqa: S311 - deterministic test seed
    light = Candidate("light", 1)
    heavy = Candidate("heavy", 9)
    picks = [strategy.select([light, heavy], user_id="u", group_id="g").name for _ in range(200)]
    assert picks.count("heavy") > picks.count("light")
    with pytest.raises(ValueError):
        strategy.select([], user_id="u", group_id="g")


def test_random_selection_returns_a_candidate():
    candidates = ["a", "b", "c"]
    assert select_member(candidates, "random", user_id="u", group_id="g") in candidates
    assert RandomSelection().select(candidates, user_id="u", group_id="g") in candidates
    with pytest.raises(ValueError):
        RandomSelection().select([], user_id="u", group_id="g")


def test_round_robin_selection_cycles_in_order():
    strategy = RoundRobinSelection()
    candidates = ["a", "b", "c"]
    picks = [strategy.select(candidates, user_id="u", group_id="g") for _ in range(6)]
    assert picks == ["a", "b", "c", "a", "b", "c"]
    # Counters are per group.
    assert strategy.select(candidates, user_id="u", group_id="other") == "a"
    with pytest.raises(ValueError):
        strategy.select([], user_id="u", group_id="g")


# --- groups / members / routing ---------------------------------------------


def test_authorize_request_selects_authorized_member(monkeypatch):
    _patch_target(monkeypatch)
    user = _create_user("router-owner")
    service = _service()
    group = service.create_group(
        GroupCreateRequest(name="qwen3-8b", model_ref="Qwen/Qwen3-8B", clusterId="cluster-a"), created_by=user.id
    )
    service.create_member(
        MemberCreateRequest(group_id=group.id, execution_id="exec-1"),
        published_by=user.id,
    )
    _, raw = service.tokens.create(user.id)

    result = service.authorize_request(AuthorizeRequest(token=raw, model="qwen3-8b"))
    assert result.user_id == user.id
    assert result.group_id == group.id
    assert result.cluster_id == "cluster-a"
    assert result.execution_id == "exec-1"
    assert result.target_service == "vllm"
    assert result.target_port == 8000

    assert [g.id for g in service.list_models_for_user(user.id)] == [group.id]


def test_authorize_request_unknown_model_and_bad_token():
    user = _create_user("router-owner-2")
    service = _service()
    service.create_group(
        GroupCreateRequest(name="known", model_ref="Known/Model", clusterId="cluster-a"), created_by=user.id
    )
    _, raw = service.tokens.create(user.id)

    with pytest.raises(ModelServiceNotFoundError):
        service.authorize_request(AuthorizeRequest(token=raw, model="unknown"))
    with pytest.raises(ModelServiceUnauthorizedError):
        service.authorize_request(AuthorizeRequest(token="lens-mk-bogus", model="known"))  # noqa: S106


@pytest.mark.parametrize("stop_model", [True, False])
def test_stopped_publication_denies_new_inference_until_resumed(monkeypatch, stop_model):
    _patch_target(monkeypatch)
    user = _create_user("publication-owner")
    service = _service()
    group = service.create_group(GroupCreateRequest(name="public", clusterId="cluster-a"), created_by=user.id)
    member = service.create_member(MemberCreateRequest(groupId=group.id, executionId="exec-1"), published_by=user.id)
    _, raw = service.tokens.create(user.id)
    request = AuthorizeRequest(token=raw, model=group.name)
    assert service.authorize_request(request).execution_id == member.execution_id
    if stop_model:
        service.update_group(group.id, GroupUpdateRequest(status="disabled"))
    else:
        service.update_member(member.id, MemberUpdateRequest(status="disabled"))
    assert service.list_models_for_user(user.id) == []
    with pytest.raises(ModelServiceNotFoundError):
        service.authorize_request(request)
    if stop_model:
        service.update_group(group.id, GroupUpdateRequest(status="active"))
    else:
        service.update_member(member.id, MemberUpdateRequest(status="active"))
    assert service.authorize_request(request).execution_id == member.execution_id


def test_plain_vllm_provider_is_rejected_for_a_model_service(monkeypatch):
    _patch_target(monkeypatch, kind="vllm")
    service = _service()
    group = service.create_group(GroupCreateRequest(name="public", clusterId="cluster-a"), created_by=None)
    with pytest.raises(ModelServiceConflictError, match="plain vLLM deployments cannot back a Model Service"):
        service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=None)
    with pytest.raises(ModelServiceConflictError, match="plain vLLM deployments cannot back a Model Service"):
        service.create_group(
            GroupCreateRequest(name="new-public", clusterId="cluster-a", executionId="exec-1"), created_by=None
        )
    assert service.list_members(group.id) == []
    assert [item.name for item in service.list_groups()] == ["public"]


def test_membership_conflict_and_update_delete(monkeypatch):
    _patch_target(monkeypatch, execution_id="exec-x", cluster_id="c1")
    user = _create_user("member-owner")
    service = _service()
    group = service.create_group(GroupCreateRequest(name="g1", model_ref="M", clusterId="c1"), created_by=user.id)
    request = MemberCreateRequest(group_id=group.id, execution_id="exec-x")
    member = service.create_member(request, published_by=user.id)
    with pytest.raises(ModelServiceConflictError):
        service.create_member(request, published_by=user.id)

    updated = service.update_member(member.id, MemberUpdateRequest(status="unhealthy"))
    assert updated.status == "unhealthy"

    service.delete_member(member.id)
    assert service.list_members(group.id) == []

    renamed = service.update_group(group.id, GroupUpdateRequest(display_name="Friendly"))
    assert renamed.display_name == "Friendly"
    service.delete_group(group.id)
    assert service.get_group(group.id) is None


# --- usage -------------------------------------------------------------------


def test_record_usage_is_idempotent_by_request_id():
    user = _create_user("usage-owner")
    service = _service()
    token, _ = service.tokens.create(user.id)
    request = UsageRecordRequest(
        request_id="req-1",
        token_id=token.id,
        group_id="g1",
        group_name="g1",
        cluster_id="c1",
        execution_id="exec-1",
        model_ref="M",
        input_tokens=10,
        cached_input_tokens=2,
        output_tokens=5,
    )
    first = service.record_usage(request)
    second = service.record_usage(request)
    assert first.id == second.id
    assert first.user_id == user.id
    assert first.input_tokens == 10 and first.output_tokens == 5
    assert service.usage.count_for_user(user.id) == 1


# --- OpenAI-compatible public surface ----------------------------------------


def test_public_models_endpoint_lists_only_authorized(monkeypatch):
    _patch_target(monkeypatch)
    user = _create_user("public-models-owner")
    service = _service()
    group = service.create_group(
        GroupCreateRequest(name="pub-model", model_ref="Pub/Model", clusterId="cluster-a"), created_by=user.id
    )
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=user.id)
    _, raw = service.tokens.create(user.id)
    from llm_d_lens.model_service import router as router_module

    monkeypatch.setattr(router_module, "_service", service)
    client = TestClient(app)

    ok = client.get("/v1/models", headers={"Authorization": f"Bearer {raw}"})
    assert ok.status_code == 200
    assert [item["id"] for item in ok.json()["data"]] == ["pub-model"]

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer lens-mk-bogus"}).status_code == 401


def test_list_model_entries_for_user_includes_cluster_name(monkeypatch):
    _patch_target(monkeypatch)
    monkeypatch.setattr(
        "llm_d_lens.cluster.registry.list_clusters",
        lambda: [SimpleNamespace(id="cluster-a", name="Cluster A")],
    )
    user = _create_user("entries-owner")
    service = _service()
    group = service.create_group(
        GroupCreateRequest(name="entries-model", model_ref="Entries/Model", clusterId="cluster-a"),
        created_by=user.id,
    )
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=user.id)

    entries = service.list_model_entries_for_user(user.id)

    assert [entry["clusterName"] for entry in entries] == ["Cluster A"]


def test_ext_authz_accepts_forwarded_methods_and_models_path():
    user = _create_user("ext-authz-owner")
    service = _service()
    _, raw = service.tokens.create(user.id)
    client = TestClient(app)

    # Envoy forwards the client method to ext_authz; GET must not be a 405.
    listed = client.get(
        "/api/v1/internal/model-gateway/authorize/cluster/cluster-a/v1/models",
        headers={"Authorization": f"Bearer {raw}"},
    )
    assert listed.status_code == 200
    assert listed.headers.get("x-lens-user-id")

    denied = client.get(
        "/api/v1/internal/model-gateway/authorize/cluster/cluster-a/v1/models",
        headers={"Authorization": "Bearer lens-mk-bogus"},
    )
    assert denied.status_code == 401


def test_usage_analytics_buckets_and_groups():
    from datetime import datetime

    from llm_d_lens.model_service.usage_analytics import build_usage_analytics

    def record(day, hour, model, user, cluster, inp, out, cached=0, request_id=None):
        return UsageRecord(
            request_id=request_id or f"r-{day}-{hour}-{model}-{user}-{inp}",
            group_id=f"g-{model}",
            group_name=model,
            user_id=user,
            cluster_id=cluster,
            created_at=datetime(2026, 9, day, hour, 0, 0),
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
        )

    records = [
        record(21, 9, "m1", "u1", "c1", 10, 5, cached=2),
        record(21, 10, "m1", "u2", "c1", 3, 1),
        record(22, 9, "m2", "u1", "c2", 4, 0),
    ]
    by_model = build_usage_analytics(records, records, interval="day", group_by="model")
    assert by_model["totals"]["requests"] == 3
    assert by_model["totals"]["tokens"] == (10 + 5 + 2) + (3 + 1) + 4
    assert [row["bucket"] for row in by_model["series"]] == ["2026-09-21", "2026-09-22"]
    groups = {group["key"]: group for group in by_model["groups"]}
    assert groups["m1"]["totals"]["requests"] == 2 and groups["m1"]["totals"]["tokens"] == 21
    assert {opt["key"] for opt in by_model["facets"]["models"]} == {"g-m1", "g-m2"}
    assert {opt["key"] for opt in by_model["facets"]["users"]} == {"u1", "u2"}

    by_hour = build_usage_analytics(records, [], interval="hour", group_by="user")
    assert [row["bucket"] for row in by_hour["series"]] == ["2026-09-21T09", "2026-09-21T10", "2026-09-22T09"]
    assert {group["key"] for group in by_hour["groups"]} == {"u1", "u2"}


# --- cluster-scoped RBAC on admin gateway endpoints --------------------------


def _cluster_principal(cluster_id: str, user_id: str = "maintainer", *, with_permissions: bool = False) -> Principal:
    from llm_d_lens.auth.permissions import BUILTIN_ROLE_MAINTAINER, BUILTIN_ROLE_PERMISSIONS

    role_permissions = {"maintainer": BUILTIN_ROLE_PERMISSIONS[BUILTIN_ROLE_MAINTAINER]} if with_permissions else {}
    return Principal(
        user_id=user_id,
        username=user_id,
        bindings=(RoleBinding("maintainer", ScopeType.CLUSTER, scope_cluster_id=cluster_id),),
        role_permissions=role_permissions,
    )


def _fake_request(principal: Principal | None):
    from starlette.requests import Request as StarletteRequest

    request = StarletteRequest({"type": "http", "headers": []})
    request.state.principal = principal
    return request


def test_admin_list_members_filters_by_reachable_cluster(monkeypatch):
    from llm_d_lens.model_service import router as router_module

    service = _service()
    group_mine = service.create_group(
        GroupCreateRequest(name="rbac-members-mine", clusterId="cluster-mine"), created_by=None
    )
    _patch_target(monkeypatch, execution_id="exec-mine", cluster_id="cluster-mine")
    service.create_member(MemberCreateRequest(group_id=group_mine.id, execution_id="exec-mine"), published_by=None)
    group_theirs = service.create_group(
        GroupCreateRequest(name="rbac-members-theirs", clusterId="cluster-theirs"), created_by=None
    )
    _patch_target(monkeypatch, execution_id="exec-theirs", cluster_id="cluster-theirs")
    service.create_member(MemberCreateRequest(group_id=group_theirs.id, execution_id="exec-theirs"), published_by=None)
    monkeypatch.setattr(router_module, "_service", service)

    request = _fake_request(_cluster_principal("cluster-mine"))
    import asyncio

    result = asyncio.run(router_module.admin_list_members(request))
    cluster_ids = {item["clusterId"] for item in result["items"]}
    assert cluster_ids == {"cluster-mine"}


def test_admin_gateway_status_filters_by_reachable_cluster(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(cluster_id="cluster-mine", cluster_name="mine", members=[]),
                GatewayStatusCluster(cluster_id="cluster-theirs", cluster_name="theirs", members=[]),
            ],
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)

    request = _fake_request(_cluster_principal("cluster-mine"))
    payload = asyncio.run(router_module.admin_gateway_status(request))
    cluster_ids = {cluster["clusterId"] for cluster in payload["clusters"]}
    assert cluster_ids == {"cluster-mine"}


def test_admin_gateway_operations_reject_unreachable_cluster(monkeypatch):
    import asyncio

    from llm_d_lens.core.exceptions import ForbiddenError
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import ClusterGatewayRequest

    request = _fake_request(_cluster_principal("cluster-mine"))
    body = ClusterGatewayRequest(clusterId="cluster-theirs")

    for coro_factory in (
        lambda: router_module.admin_gateway_preflight(body, request),
        lambda: router_module.admin_gateway_install(body, request),
    ):
        with pytest.raises(ForbiddenError):
            asyncio.run(coro_factory())


def test_admin_member_operations_reject_unreachable_cluster(monkeypatch):
    from llm_d_lens.core.exceptions import ForbiddenError
    from llm_d_lens.model_service.contracts import MemberCreateRequest, MemberUpdateRequest

    service = _service()
    group = service.create_group(
        GroupCreateRequest(name="rbac-scope", model_ref="Rbac/Model", clusterId="cluster-theirs"), created_by=None
    )
    _patch_target(monkeypatch, execution_id="exec-theirs", cluster_id="cluster-theirs")
    member = service.create_member(
        MemberCreateRequest(group_id=group.id, execution_id="exec-theirs"), published_by=None
    )

    scoped = _cluster_principal("cluster-mine", with_permissions=True)
    with pytest.raises(ForbiddenError):
        service.create_member(
            MemberCreateRequest(group_id=group.id, execution_id="exec-theirs"), published_by=None, principal=scoped
        )
    with pytest.raises(ForbiddenError):
        service.update_member(member.id, MemberUpdateRequest(status="unhealthy"), principal=scoped)
    with pytest.raises(ForbiddenError):
        service.delete_member(member.id, principal=scoped)

    # A maintainer scoped to the member's own cluster may still operate on it.
    allowed = _cluster_principal("cluster-theirs", with_permissions=True)
    updated = service.update_member(member.id, MemberUpdateRequest(status="active"), principal=allowed)
    assert updated.status == "active"
    service.delete_member(member.id, principal=allowed)
    assert service.members.get(member.id) is None


def test_usage_analytics_scopes_data_and_cascades_cluster_facets(monkeypatch):
    from llm_d_lens.db.dao.usage_record import UsageRecordDao
    from llm_d_lens.model_service.contracts import UsageRecord

    dao = UsageRecordDao()
    mine = _create_user("usage-mine")
    theirs = _create_user("usage-theirs")
    dao.create(
        UsageRecord(
            request_id="req-mine", user_id=mine.id, group_id="g-mine", group_name="Mine", cluster_id="cluster-mine"
        )
    )
    dao.create(
        UsageRecord(
            request_id="req-theirs",
            user_id=theirs.id,
            group_id="g-theirs",
            group_name="Theirs",
            cluster_id="cluster-theirs",
        )
    )
    service = _service()

    # A cluster-scoped maintainer never sees another cluster's records or facets.
    scoped = _cluster_principal("cluster-mine")
    result = service.usage_analytics(principal=scoped)
    cluster_keys = {opt["key"] for opt in result["facets"]["clusters"]}
    user_keys = {opt["key"] for opt in result["facets"]["users"]}
    model_keys = {opt["key"] for opt in result["facets"]["models"]}
    assert cluster_keys == {"cluster-mine"}
    assert user_keys == {mine.id}
    assert model_keys == {"g-mine"}
    assert result["totals"]["requests"] == 1

    # An unrestricted (global) caller sees everything, and the cluster facet
    # keeps listing every cluster even once a cluster filter narrows the data.
    unrestricted = service.usage_analytics(principal=None, cluster_ids=["cluster-mine"])
    assert unrestricted["totals"]["requests"] == 1
    assert {opt["key"] for opt in unrestricted["facets"]["clusters"]} == {"cluster-mine", "cluster-theirs"}
    assert {opt["key"] for opt in unrestricted["facets"]["users"]} == {mine.id}

    # Requesting a cluster the maintainer cannot reach yields no data (not a
    # silent fall-through to unrestricted results).
    denied = service.usage_analytics(principal=scoped, cluster_ids=["cluster-theirs"])
    assert denied["totals"]["requests"] == 0
    assert denied["facets"]["users"] == []


def test_model_service_is_scoped_to_one_cluster(monkeypatch):
    """A model service is per-cluster; providers must be in that same cluster."""
    service = _service()
    group = service.create_group(GroupCreateRequest(name="Qwen/Qwen3-0.6B", clusterId="cluster-a"), created_by=None)
    assert group.cluster_id == "cluster-a" and group.model_ref == "Qwen/Qwen3-0.6B"

    # The same public name may exist in a different cluster...
    other = service.create_group(GroupCreateRequest(name="Qwen/Qwen3-0.6B", clusterId="cluster-b"), created_by=None)
    assert other.cluster_id == "cluster-b"
    # ...but not twice in the same cluster.
    with pytest.raises(ModelServiceConflictError):
        service.create_group(GroupCreateRequest(name="Qwen/Qwen3-0.6B", clusterId="cluster-a"), created_by=None)

    # A provider from another cluster is rejected.
    _patch_target(monkeypatch, execution_id="exec-b", cluster_id="cluster-b")
    with pytest.raises(ModelServiceConflictError):
        service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-b"), published_by=None)

    # A provider in the service's own cluster is accepted.
    _patch_target(monkeypatch, execution_id="exec-a", cluster_id="cluster-a")
    member = service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-a"), published_by=None)
    assert member.group_id == group.id and member.cluster_id == "cluster-a"


def test_create_model_with_provider_derives_names_and_ownership(monkeypatch):
    _patch_target(monkeypatch, kind="llm-d-epp")
    user = _create_user("combined-owner")
    service = _service()
    group = service.create_group(
        GroupCreateRequest(
            name="public-chat",
            clusterId="cluster-a",
            executionId="exec-1",
            modelRef="ignored",
            servedName="ignored",
            baseModel="ignored",
        ),
        created_by=user.id,
        principal=Principal(
            user_id=user.id,
            username=user.username,
            bindings=(RoleBinding("publisher", ScopeType.CLUSTER, scope_cluster_id="cluster-a"),),
            role_permissions={"publisher": ("model-service:group:manage", "model-service:member:manage")},
        ),
    )
    assert group.name == "public-chat"
    assert group.model_ref == group.served_name == "Qwen/Qwen3-8B"
    assert group.base_model == "public-chat"
    assert group.created_by_user_id == user.id
    [member] = service.list_members(group.id)
    assert member.execution_id == "exec-1" and member.cluster_id == "cluster-a"
    assert member.owner_user_id == member.published_by_user_id == user.id
    assert member.target_namespace == "ns" and member.target_port == 8000
    assert member.pool_name == "ns/vllm" and member.epp_ref == "vllm"


def test_maintainer_can_publish_a_ready_deployment_without_group_manage(monkeypatch):
    _patch_target(monkeypatch)
    user = _create_user("deployment-publisher")
    principal = Principal(
        user_id=user.id,
        username=user.username,
        bindings=(RoleBinding("maintainer", ScopeType.CLUSTER, scope_cluster_id="cluster-a"),),
        role_permissions={"maintainer": ("model-service:member:manage",)},
    )
    service = _service()

    group = service.publish_group(
        GroupPublishRequest(name="public-chat", clusterId="cluster-a", executionId="exec-1"),
        created_by=user.id,
        principal=principal,
    )

    assert group.name == "public-chat"
    [member] = service.list_members(group.id)
    assert member.execution_id == "exec-1"


@pytest.mark.parametrize("change", [{"cluster_id": "cluster-b"}, {"status": "failed"}, {"model": None}])
def test_create_model_rejects_invalid_provider_without_creating_group(monkeypatch, change):
    from dataclasses import replace

    from llm_d_lens.model_service import service as service_module

    _patch_target(monkeypatch)
    target = replace(service_module.resolve_execution_target("exec-1"), **change)
    monkeypatch.setattr(service_module, "resolve_execution_target", lambda _: target)
    service = _service()
    with pytest.raises(ModelServiceConflictError):
        service.create_group(
            GroupCreateRequest(name="public-chat", clusterId="cluster-a", executionId="exec-1"), created_by=None
        )
    assert service.list_groups() == []
    assert service.list_members() == []


def test_create_model_rejects_missing_target(monkeypatch):
    from llm_d_lens.model_service import service as service_module
    from llm_d_lens.model_service.targets import ExecutionTargetError

    def missing(_execution_id):
        raise ExecutionTargetError("execution not found")

    monkeypatch.setattr(service_module, "resolve_execution_target", missing)
    service = _service()
    with pytest.raises(ModelServiceNotFoundError):
        service.create_group(
            GroupCreateRequest(name="public-chat", clusterId="cluster-a", executionId="missing"), created_by=None
        )
    assert service.list_groups() == []


@pytest.mark.parametrize(
    ("cluster_id", "permissions"),
    [
        ("cluster-b", ("model-service:group:manage", "model-service:member:manage")),
        ("cluster-a", ("model-service:group:manage",)),
        ("cluster-a", ("model-service:member:manage",)),
    ],
)
def test_create_model_requires_both_permissions_in_provider_cluster(monkeypatch, cluster_id, permissions):
    from llm_d_lens.core.exceptions import ForbiddenError

    _patch_target(monkeypatch)
    principal = Principal(
        user_id="maintainer",
        username="maintainer",
        bindings=(RoleBinding("custom", ScopeType.CLUSTER, scope_cluster_id=cluster_id),),
        role_permissions={"custom": permissions},
    )
    service = _service()
    with pytest.raises(ForbiddenError):
        service.create_group(
            GroupCreateRequest(name="public-chat", clusterId="cluster-a", executionId="exec-1"),
            created_by=None,
            principal=principal,
        )
    assert service.list_groups() == []
    assert service.list_members() == []


def test_create_model_rolls_back_group_when_member_insert_fails(monkeypatch):
    _patch_target(monkeypatch)
    service = _service()
    original = service.create_group(
        GroupCreateRequest(name="original", clusterId="cluster-a", executionId="exec-1"), created_by=None
    )
    [member] = service.list_members(original.id)
    build_member = service._member_for_target

    def duplicate_id(*args, **kwargs):
        return build_member(*args, **kwargs).model_copy(update={"id": member.id})

    monkeypatch.setattr(service, "_member_for_target", duplicate_id)
    with pytest.raises(ModelServiceConflictError):
        service.create_group(
            GroupCreateRequest(name="failed", clusterId="cluster-a", executionId="exec-1"), created_by=None
        )
    assert [group.id for group in service.list_groups()] == [original.id]
    assert [item.id for item in service.list_members()] == [member.id]


def test_create_model_duplicate_name_preserves_existing_provider(monkeypatch):
    _patch_target(monkeypatch)
    service = _service()
    body = GroupCreateRequest(name="public-chat", clusterId="cluster-a", executionId="exec-1")
    group = service.create_group(body, created_by=None)
    with pytest.raises(ModelServiceConflictError):
        service.create_group(body, created_by=None)
    assert [item.id for item in service.list_groups()] == [group.id]
    assert len(service.list_members(group.id)) == 1


def test_combined_create_route_schedules_reconciliation_after_commit(monkeypatch):
    import asyncio

    from fastapi import BackgroundTasks

    from llm_d_lens.model_service import router as router_module

    _patch_target(monkeypatch)
    service = _service()
    monkeypatch.setattr(router_module, "_service", service)
    background = BackgroundTasks()
    user = _create_user("route-publisher")
    payload = asyncio.run(
        router_module.admin_create_group(
            _fake_request(_admin_principal(user.id, user.username)),
            GroupCreateRequest(name="public-chat", clusterId="cluster-a", executionId="exec-1"),
            background,
        )
    )
    assert len(service.list_members(payload["id"])) == 1
    assert len(background.tasks) == 1
    assert background.tasks[0].func is router_module._reconcile_clusters
    assert background.tasks[0].args == (["cluster-a"],)
    schema = app.openapi()
    operation = schema["paths"]["/api/v1/model-service/admin/groups"]["post"]
    assert "one transaction" in operation["description"]
    body_schema = operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].split("/")[-1]
    assert "executionId" in schema["components"]["schemas"][body_schema]["properties"]


def test_authorize_is_scoped_to_the_request_cluster(monkeypatch):
    """A model name in cluster A is not reachable through cluster B's gateway."""
    _patch_target(monkeypatch, execution_id="exec-a", cluster_id="cluster-a")
    user = _create_user("cluster-scoped-owner")
    service = _service()
    group = service.create_group(GroupCreateRequest(name="scoped", clusterId="cluster-a"), created_by=user.id)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-a"), published_by=user.id)
    _, raw = service.tokens.create(user.id)

    ok = service.authorize_request(AuthorizeRequest(token=raw, model="scoped"), cluster_id="cluster-a")
    assert ok.group_id == group.id and ok.cluster_id == "cluster-a" and ok.execution_id == "exec-a"

    with pytest.raises(ModelServiceNotFoundError):
        service.authorize_request(AuthorizeRequest(token=raw, model="scoped"), cluster_id="cluster-b")


def test_gateway_status_reports_components_stopped_when_scaled_to_zero(monkeypatch):
    """A stopped IPP must not look like a running one.

    "Stop IPP" scales the `lens-ipp` Deployment to zero replicas, so the
    Deployment object still exists and `ippState` stays `installed`. Only
    `ippReady` distinguishes the two, so the topology can show a stopped
    processor instead of a green "running" dot.
    """
    import asyncio
    from types import SimpleNamespace

    from llm_d_lens.cluster import registry as cluster_registry
    from llm_d_lens.model_service import gateway_ops as ops_module

    ops = ops_module.GatewayOpsService()
    cluster = SimpleNamespace(
        id="cluster-1",
        name="cluster one",
        gateway_provider="istio",
        gateway_namespace="lens-gateway",
        gateway_name="lens-gateway",
        gateway_public_url=None,
        gateway_port=None,
    )
    monkeypatch.setattr(cluster_registry, "list_clusters", lambda: [cluster])
    monkeypatch.setattr(ops_module, "get_cluster", lambda _id: cluster)
    monkeypatch.setattr(ops.members, "list_all", lambda: [])
    monkeypatch.setattr(ops.groups, "list", lambda: [])
    monkeypatch.setattr(ops.operations, "latest_for_kind", lambda *args, **kwargs: None)

    async def gateway_state(*_args, **_kwargs):
        return "installed", True

    async def gateway_address(*_args, **_kwargs):
        return "http://gateway"

    async def deployment_state(_cluster_id, _namespace, _name):
        return "installed", False

    async def gateway_deployment(_cluster_id, namespace, name, _provider):
        return namespace, f"{name}-istio"

    monkeypatch.setattr(ops, "_gateway_state", gateway_state)
    monkeypatch.setattr(ops, "_gateway_address", gateway_address)
    monkeypatch.setattr(ops, "_deployment_state", deployment_state)
    monkeypatch.setattr(ops, "_gateway_deployment", gateway_deployment)

    payload = asyncio.run(ops.status()).api_payload()
    entry = payload["clusters"][0]
    assert entry["ippState"] == "installed"
    assert entry["ippReady"] is False
    # The Gateway resource is still Programmed, but its data-plane Deployment
    # has no ready replica, so the topology must show it as stopped.
    assert entry["gatewayState"] == "installed"
    assert entry["gatewayReady"] is True
    assert entry["gatewayRunning"] is False


def test_create_publish_and_member_non_admin_return_sync_handoff(monkeypatch):
    import asyncio

    from fastapi import BackgroundTasks

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayHandoffPayload, GatewayOperation

    _patch_target(monkeypatch, execution_id="exec-1", cluster_id="cluster-a")
    service = _service()
    monkeypatch.setattr(router_module, "_service", service)
    user = _create_user("nonadmin-publisher")
    principal = _admin_principal(user.id, user.username)
    handoff = GatewayHandoffPayload(
        cluster_id="cluster-a",
        access_mode="non_admin",
        reconcile_status="admin_handoff_required",
        desired_hash="a" * 64,
        marker_namespace="ns",
        marker_name="lens-ms-handoff-aaaaaaaaaaaaaaaa",
        filename="remediate.sh",
        admin_script="#!/usr/bin/env bash\n",
        instructions="Apply as an Orchestration administrator",
        pending_operations=[],
        warnings=[],
    )
    probe_calls = []

    async def fake_probe(cluster_id, **_kwargs):
        probe_calls.append(cluster_id)
        return SimpleNamespace(can_reconcile_routes=False, access_mode="non_admin", probe_conclusive=True)

    async def fake_reconcile(cluster_id, *, actor=None):
        return GatewayOperation(
            kind="reconcile-gateway",
            cluster_id=cluster_id,
            status="succeeded",
            detail_json={"reconcileStatus": "admin_handoff_required", "handoff": handoff.api_payload()},
        )

    monkeypatch.setattr(router_module._gateway_ops, "probe_capabilities", fake_probe)
    monkeypatch.setattr(router_module._gateway_ops, "reconcile_cluster", fake_reconcile)

    # Standalone create (execution_id=None) skips reconcile/probe.
    bg_empty = BackgroundTasks()
    standalone = asyncio.run(
        router_module.admin_create_group(
            _fake_request(principal),
            GroupCreateRequest(name="standalone", clusterId="cluster-a"),
            bg_empty,
        )
    )
    assert "reconcileStatus" not in standalone
    assert probe_calls == []
    assert len(bg_empty.tasks) == 0

    # Combined create on Non-Admin returns handoff synchronously without BackgroundTasks.
    bg_create = BackgroundTasks()
    created = asyncio.run(
        router_module.admin_create_group(
            _fake_request(principal),
            GroupCreateRequest(name="combined-nonadmin", clusterId="cluster-a", executionId="exec-1"),
            bg_create,
        )
    )
    assert created["reconcileStatus"] == "admin_handoff_required"
    assert created["handoff"]["desiredHash"] == "a" * 64
    assert len(bg_create.tasks) == 0

    # Publish on Non-Admin returns handoff synchronously.
    _patch_target(monkeypatch, execution_id="exec-2", cluster_id="cluster-a")
    bg_pub = BackgroundTasks()
    published = asyncio.run(
        router_module.admin_publish_group(
            _fake_request(principal),
            GroupPublishRequest(name="published-nonadmin", clusterId="cluster-a", executionId="exec-2"),
            bg_pub,
        )
    )
    assert published["reconcileStatus"] == "admin_handoff_required"
    assert len(bg_pub.tasks) == 0

    # Add member on Non-Admin returns handoff synchronously.
    _patch_target(monkeypatch, execution_id="exec-3", cluster_id="cluster-a")
    bg_mem = BackgroundTasks()
    member = asyncio.run(
        router_module.admin_create_member(
            _fake_request(principal),
            MemberCreateRequest(groupId=standalone["id"], executionId="exec-3"),
            bg_mem,
        )
    )
    assert member["reconcileStatus"] == "admin_handoff_required"
    assert len(bg_mem.tasks) == 0


def test_gateway_reconcile_filters_visible_clusters_and_splits_admin_vs_non_admin(monkeypatch):
    import asyncio

    from fastapi import BackgroundTasks

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayHandoffPayload, GatewayOperation

    service = _service()
    for cid in ("cluster-admin", "cluster-nonadmin", "cluster-hidden"):
        grp = service.create_group(GroupCreateRequest(name=f"m-{cid}", clusterId=cid), created_by=None)
        _patch_target(monkeypatch, execution_id=f"exec-{cid}", cluster_id=cid)
        service.create_member(MemberCreateRequest(groupId=grp.id, executionId=f"exec-{cid}"), published_by=None)
    monkeypatch.setattr(router_module, "_service", service)

    async def fake_probe(cluster_id, **_kwargs):
        return SimpleNamespace(
            can_reconcile_routes=(cluster_id == "cluster-admin"),
            access_mode=("admin" if cluster_id == "cluster-admin" else "non_admin"),
            probe_conclusive=True,
        )

    async def fake_reconcile(cluster_id, *, actor=None):
        handoff = GatewayHandoffPayload(
            cluster_id=cluster_id,
            access_mode="non_admin",
            reconcile_status="admin_handoff_required",
            desired_hash="b" * 64,
            marker_namespace="ns",
            marker_name="lens-ms-handoff-bbbbbbbbbbbbbbbb",
            filename="remediate.sh",
            admin_script="#!/usr/bin/env bash\n",
            instructions="Apply as an Orchestration administrator",
            pending_operations=[],
            warnings=[],
        )
        return GatewayOperation(
            kind="reconcile-gateway",
            cluster_id=cluster_id,
            status="succeeded",
            detail_json={"reconcileStatus": "admin_handoff_required", "handoff": handoff.api_payload()},
        )

    monkeypatch.setattr(router_module._gateway_ops, "probe_capabilities", fake_probe)
    monkeypatch.setattr(router_module._gateway_ops, "reconcile_cluster", fake_reconcile)

    principal = Principal(
        user_id="scoped-maintainer",
        username="scoped-maintainer",
        bindings=(
            RoleBinding("maintainer", ScopeType.CLUSTER, scope_cluster_id="cluster-admin"),
            RoleBinding("maintainer", ScopeType.CLUSTER, scope_cluster_id="cluster-nonadmin"),
        ),
    )
    background = BackgroundTasks()
    result = asyncio.run(router_module.admin_gateway_reconcile(_fake_request(principal), background))
    assert result["scheduled"] is True
    assert result["clusters"] == ["cluster-admin"]
    assert result["reconcileStatus"] == "admin_handoff_required"
    assert [item["clusterId"] for item in result["handoffs"]] == ["cluster-nonadmin"]
    assert len(background.tasks) == 1
    assert background.tasks[0].args == (["cluster-admin"],)


def test_gateway_ipp_config_and_connection_expose_handoff_and_access_mode(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import (
        GatewayHandoffPayload,
        GatewayOperation,
        GatewayStatus,
        GatewayStatusCluster,
        IppConfigRequest,
    )

    handoff = GatewayHandoffPayload(
        cluster_id="cluster-a",
        access_mode="non_admin",
        reconcile_status="admin_handoff_required",
        desired_hash="c" * 64,
        marker_namespace="ns",
        marker_name="lens-ms-handoff-cccccccccccccccc",
        filename="remediate.sh",
        admin_script="#!/usr/bin/env bash\n",
        instructions="Apply as an Orchestration administrator",
        pending_operations=[],
        warnings=[],
        mode="ipp_config",
    )

    async def fake_set_ipp(cluster_id, config, *, actor=None):
        return GatewayOperation(
            kind="install-ipp",
            cluster_id=cluster_id,
            status="succeeded",
            detail_json={"reconcileStatus": "admin_handoff_required", "handoff": handoff.api_payload()},
        )

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="cluster-a",
                    cluster_name="Cluster A",
                    reconcile_status="admin_handoff_required",
                    access_mode="non_admin",
                    gateway_ready=True,
                ),
                GatewayStatusCluster(
                    cluster_id="cluster-hidden",
                    cluster_name="Hidden",
                    reconcile_status="synced",
                    access_mode="admin",
                ),
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "set_ipp_config", fake_set_ipp)
    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)

    principal = _cluster_principal("cluster-a")
    ipp_result = asyncio.run(
        router_module.admin_gateway_ipp_config(
            IppConfigRequest(clusterId="cluster-a", config="plugins: []\n"),
            _fake_request(principal),
        )
    )
    assert ipp_result["reconcileStatus"] == "admin_handoff_required"
    assert ipp_result["handoff"]["mode"] == "ipp_config"

    req = _fake_request(principal)
    conn = asyncio.run(router_module.model_service_connection(req))
    assert len(conn["clusters"]) == 1
    assert conn["clusters"][0]["clusterId"] == "cluster-a"
    assert conn["clusters"][0]["reconcileStatus"] == "admin_handoff_required"
    assert conn["clusters"][0]["accessMode"] == "non_admin"


def test_remediation_endpoints_enforce_rbac_and_map_errors(monkeypatch):
    import asyncio
    import json

    from fastapi import HTTPException

    from llm_d_lens.auth.routes import resolve_route_permission
    from llm_d_lens.core.exceptions import ForbiddenError
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import (
        GatewayHandoffPayload,
        GatewayRemediationRequest,
        GatewayRemediationVerifyRequest,
        GatewayRemediationVerifyResult,
    )
    from llm_d_lens.model_service.gateway_ops import (
        GatewayClusterNotFoundError,
        GatewayUnauthenticatedError,
        GatewayValidationError,
    )

    assert resolve_route_permission("GET", "/api/v1/model-service/admin/gateway/remediation") == (
        True,
        ("model-service:gateway:read", "model-service:group:read", "model-service:member:manage"),
    )
    for path in (
        "/api/v1/model-service/admin/gateway/remediation",
        "/api/v1/model-service/admin/gateway/remediation/verify",
    ):
        assert resolve_route_permission("POST", path) == (
            True,
            (
                "model-service:gateway:reconcile",
                "model-service:gateway:manage",
                "model-service:member:manage",
                "model-service:group:manage",
                "model-service:group:toggle",
                "model-service:group:remove",
            ),
        )

    handoff = GatewayHandoffPayload(
        cluster_id="cluster-a",
        access_mode="non_admin",
        reconcile_status="admin_handoff_required",
        desired_hash="e" * 64,
        marker_namespace="ns",
        marker_name="lens-ms-handoff-eeeeeeeeeeeeeeee",
        filename="remediate.sh",
        admin_script="#!/usr/bin/env bash\n",
        instructions="Apply as an Orchestration administrator",
        pending_operations=[],
        warnings=[],
    )
    verify_result = GatewayRemediationVerifyResult(
        cluster_id="cluster-a",
        verified=True,
        reconcile_status="synced",
        desired_hash="e" * 64,
        observed_hash="e" * 64,
        marker_status="complete",
        marker_namespace="ns",
        marker_name="lens-ms-handoff-eeeeeeeeeeeeeeee",
        route_checks=[],
        gateway_reachable=True,
        message="Verified",
    )

    async def fake_get(cluster_id, *, mode="routes", marker_namespace=None):
        if cluster_id == "missing":
            raise GatewayClusterNotFoundError("not found")
        if cluster_id == "invalid":
            raise GatewayValidationError("bad marker namespace")
        return handoff

    async def fake_create(
        cluster_id, *, mode="routes", ipp_config=None, provider=None, marker_namespace=None, actor=None
    ):
        return handoff.model_copy(update={"mode": mode})

    async def fake_verify(cluster_id, *, expected_hash=None, marker_namespace=None, actor=None):
        if cluster_id == "unauth":
            raise GatewayUnauthenticatedError("401 unauthorized")
        return verify_result

    monkeypatch.setattr(router_module._gateway_ops, "get_remediation", fake_get)
    monkeypatch.setattr(router_module._gateway_ops, "create_remediation", fake_create)
    monkeypatch.setattr(router_module._gateway_ops, "verify_remediation", fake_verify)

    # Unreachable cluster rejected on all 3 endpoints.
    scoped = _cluster_principal("cluster-a", with_permissions=True)
    with pytest.raises(ForbiddenError):
        asyncio.run(router_module.admin_gateway_get_remediation(_fake_request(scoped), cluster_id="cluster-b"))
    with pytest.raises(ForbiddenError):
        asyncio.run(
            router_module.admin_gateway_create_remediation(
                GatewayRemediationRequest(clusterId="cluster-b", mode="routes"), _fake_request(scoped)
            )
        )
    with pytest.raises(ForbiddenError):
        asyncio.run(
            router_module.admin_gateway_verify_remediation(
                GatewayRemediationVerifyRequest(clusterId="cluster-b"), _fake_request(scoped)
            )
        )

    # Publisher without gateway:manage/reconcile may read/generate mode="routes", but not mode!="routes".
    publisher = Principal(
        user_id="pub",
        username="pub",
        bindings=(RoleBinding("pub", ScopeType.CLUSTER, scope_cluster_id="cluster-a"),),
        role_permissions={"pub": frozenset({"model-service:member:manage", "model-service:group:read"})},
    )
    routes_get = asyncio.run(
        router_module.admin_gateway_get_remediation(_fake_request(publisher), cluster_id="cluster-a", mode="routes")
    )
    assert routes_get["mode"] == "routes"
    with pytest.raises(ForbiddenError):
        asyncio.run(
            router_module.admin_gateway_get_remediation(
                _fake_request(publisher), cluster_id="cluster-a", mode="gateway_repair"
            )
        )
    routes_res = asyncio.run(
        router_module.admin_gateway_create_remediation(
            GatewayRemediationRequest(clusterId="cluster-a", mode="routes"), _fake_request(publisher)
        )
    )
    assert routes_res["mode"] == "routes"
    with pytest.raises(ForbiddenError):
        asyncio.run(
            router_module.admin_gateway_create_remediation(
                GatewayRemediationRequest(clusterId="cluster-a", mode="gateway_repair"), _fake_request(publisher)
            )
        )

    # Maintainer with gateway:manage/reconcile can generate non-routes remediation and verify.
    repair_res = asyncio.run(
        router_module.admin_gateway_create_remediation(
            GatewayRemediationRequest(clusterId="cluster-a", mode="gateway_repair"), _fake_request(scoped)
        )
    )
    assert repair_res["mode"] == "gateway_repair"
    verified = asyncio.run(
        router_module.admin_gateway_verify_remediation(
            GatewayRemediationVerifyRequest(clusterId="cluster-a"), _fake_request(scoped)
        )
    )
    assert verified["verified"] is True

    # Publisher without gateway:manage/reconcile may verify mode="routes" (or None), but NOT mode="gateway_repair"/"ipp_config".
    with pytest.raises(ForbiddenError):
        asyncio.run(
            router_module.admin_gateway_verify_remediation(
                GatewayRemediationVerifyRequest(clusterId="cluster-a", mode="gateway_repair"),
                _fake_request(publisher),
            )
        )

    verify_calls: list[dict] = []

    async def fake_verify_with_mode(cluster_id, *, mode=None, expected_hash=None, marker_namespace=None, actor=None):
        verify_calls.append({"cluster_id": cluster_id, "mode": mode, "expected_hash": expected_hash})
        return verify_result

    monkeypatch.setattr(router_module._gateway_ops, "verify_remediation", fake_verify_with_mode)
    asyncio.run(
        router_module.admin_gateway_verify_remediation(
            GatewayRemediationVerifyRequest(clusterId="cluster-a", mode="gateway_repair", expectedHash="e" * 64),
            _fake_request(scoped),
        )
    )
    assert verify_calls == [{"cluster_id": "cluster-a", "mode": "gateway_repair", "expected_hash": "e" * 64}]

    # Publisher omitting mode (body.mode=None) is pinned to mode="routes" (cannot verify gateway_repair/ipp_config).
    verify_calls.clear()
    asyncio.run(
        router_module.admin_gateway_verify_remediation(
            GatewayRemediationVerifyRequest(clusterId="cluster-a", expectedHash="e" * 64),
            _fake_request(publisher),
        )
    )
    assert verify_calls == [{"cluster_id": "cluster-a", "mode": "routes", "expected_hash": "e" * 64}]

    # admin_gateway_install and admin_gateway_scale attach reconcileStatus & handoff when handoff_from_operation returns one.
    from unittest.mock import AsyncMock

    from llm_d_lens.model_service.gateway_contracts import (
        ClusterGatewayRequest,
        ComponentScaleRequest,
        GatewayOperation,
    )

    handoff_op = GatewayOperation(
        kind="install-gateway",
        cluster_id="cluster-a",
        status="succeeded",
        detail_json={"reconcileStatus": "admin_handoff_required", "handoff": handoff.api_payload()},
    )
    monkeypatch.setattr(router_module._gateway_ops, "install_cluster_gateway", AsyncMock(return_value=handoff_op))
    monkeypatch.setattr(router_module._gateway_ops, "scale_component", AsyncMock(return_value=handoff_op))

    install_res = asyncio.run(
        router_module.admin_gateway_install(ClusterGatewayRequest(clusterId="cluster-a"), _fake_request(scoped))
    )
    assert install_res["reconcileStatus"] == "admin_handoff_required"
    assert install_res["handoff"]["desiredHash"] == "e" * 64
    scale_res = asyncio.run(
        router_module.admin_gateway_scale(
            ComponentScaleRequest(clusterId="cluster-a", namespace="ns", name="lens-ipp", replicas=0),
            _fake_request(scoped),
        )
    )
    assert scale_res["reconcileStatus"] == "admin_handoff_required"
    assert scale_res["handoff"]["desiredHash"] == "e" * 64
    monkeypatch.setattr(router_module._gateway_ops, "verify_remediation", fake_verify)

    # Error mappings (404, 400, 401).
    global_admin = _admin_principal("admin-1", "admin-1")
    with pytest.raises(HTTPException) as not_found_exc:
        asyncio.run(router_module.admin_gateway_get_remediation(_fake_request(global_admin), cluster_id="missing"))
    assert not_found_exc.value.status_code == 404

    invalid_resp = asyncio.run(
        router_module.admin_gateway_get_remediation(_fake_request(global_admin), cluster_id="invalid")
    )
    assert invalid_resp.status_code == 400
    assert json.loads(invalid_resp.body)["code"] == "model_gateway_remediation_invalid"

    unauth_resp = asyncio.run(
        router_module.admin_gateway_verify_remediation(
            GatewayRemediationVerifyRequest(clusterId="unauth"), _fake_request(global_admin)
        )
    )
    assert unauth_resp.status_code == 401
    assert json.loads(unauth_resp.body)["code"] == "cluster_unauthenticated"

    async def fake_get_ipp(_cluster_id):
        raise GatewayUnauthenticatedError("401 unauthorized")

    monkeypatch.setattr(router_module._gateway_ops, "get_ipp_config", fake_get_ipp)
    ipp_unauth_resp = asyncio.run(
        router_module.admin_gateway_get_ipp_config(_fake_request(global_admin), cluster_id="cluster-a")
    )
    assert ipp_unauth_resp.status_code == 401
    assert json.loads(ipp_unauth_resp.body)["code"] == "cluster_unauthenticated"


def test_gateway_reconcile_excludes_clusters_without_gateway_manage_permission(monkeypatch):
    import asyncio

    from fastapi import BackgroundTasks

    from llm_d_lens.auth.permissions import BUILTIN_ROLE_END_USER, BUILTIN_ROLE_MAINTAINER, BUILTIN_ROLE_PERMISSIONS
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayHandoffPayload, GatewayOperation

    service = _service()
    for cid in ("cluster-managed", "cluster-consumer-only"):
        grp = service.create_group(GroupCreateRequest(name=f"m-{cid}", clusterId=cid), created_by=None)
        _patch_target(monkeypatch, execution_id=f"exec-{cid}", cluster_id=cid)
        service.create_member(MemberCreateRequest(groupId=grp.id, executionId=f"exec-{cid}"), published_by=None)
    monkeypatch.setattr(router_module, "_service", service)

    probed = []

    async def fake_probe(cluster_id, **_kwargs):
        probed.append(cluster_id)
        return SimpleNamespace(can_reconcile_routes=False, access_mode="non_admin", probe_conclusive=True)

    async def fake_reconcile(cluster_id, *, actor=None):
        handoff = GatewayHandoffPayload(
            cluster_id=cluster_id,
            access_mode="non_admin",
            reconcile_status="admin_handoff_required",
            desired_hash="f" * 64,
            marker_namespace="ns",
            marker_name="lens-ms-handoff-ffffffffffffffff",
            filename="remediate.sh",
            admin_script="#!/usr/bin/env bash\n",
            instructions="Apply as an Orchestration administrator",
            pending_operations=[],
            warnings=[],
        )
        return GatewayOperation(
            kind="reconcile-gateway",
            cluster_id=cluster_id,
            status="succeeded",
            detail_json={"reconcileStatus": "admin_handoff_required", "handoff": handoff.api_payload()},
        )

    monkeypatch.setattr(router_module._gateway_ops, "probe_capabilities", fake_probe)
    monkeypatch.setattr(router_module._gateway_ops, "reconcile_cluster", fake_reconcile)

    principal = Principal(
        user_id="mixed-user",
        username="mixed-user",
        bindings=(
            RoleBinding("maintainer", ScopeType.CLUSTER, scope_cluster_id="cluster-managed"),
            RoleBinding("end-user", ScopeType.CLUSTER, scope_cluster_id="cluster-consumer-only"),
        ),
        role_permissions={
            "maintainer": BUILTIN_ROLE_PERMISSIONS[BUILTIN_ROLE_MAINTAINER],
            "end-user": BUILTIN_ROLE_PERMISSIONS[BUILTIN_ROLE_END_USER],
        },
    )
    background = BackgroundTasks()
    result = asyncio.run(router_module.admin_gateway_reconcile(_fake_request(principal), background))
    assert probed == ["cluster-managed"]
    assert result["clusters"] == []
    assert [item["clusterId"] for item in result["handoffs"]] == ["cluster-managed"]


def test_non_admin_delete_member_returns_204_when_handoff_already_synced(monkeypatch):
    import asyncio

    from fastapi import BackgroundTasks

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayHandoffPayload

    _patch_target(monkeypatch, execution_id="exec-sync-del", cluster_id="cluster-a")
    service = _service()
    group = service.create_group(GroupCreateRequest(name="sync-del-group", clusterId="cluster-a"), created_by=None)
    member = service.create_member(
        MemberCreateRequest(groupId=group.id, executionId="exec-sync-del"), published_by=None
    )
    monkeypatch.setattr(router_module, "_service", service)
    principal = _admin_principal("u-del", "u-del")

    synced_payload = GatewayHandoffPayload(
        cluster_id="cluster-a",
        access_mode="non_admin",
        reconcile_status="synced",
        desired_hash="0" * 64,
        marker_namespace="ns",
        marker_name="lens-ms-handoff-0000000000000000",
        filename="remediate.sh",
        admin_script="#!/usr/bin/env bash\n",
        instructions="Apply as an Orchestration administrator",
        pending_operations=[],
        warnings=[],
    )

    async def fake_record_del(*_args, **_kwargs):
        return synced_payload

    monkeypatch.setattr(router_module._gateway_ops, "record_member_deletion", fake_record_del)
    bg = BackgroundTasks()
    resp = asyncio.run(router_module.admin_delete_member(member.id, bg, _fake_request(principal)))
    assert resp.status_code == 204
    assert len(bg.tasks) == 0


def test_model_service_connection_uses_discovered_node_address_and_port(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="sprocean-min",
                    cluster_name="sprocean-min",
                    gateway_provider="istio",
                    gateway_name="lens-inference-gateway",
                    gateway_address=None,
                    gateway_node_address="10.239.11.206",
                    gateway_port=32592,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(
        router_module._gateway_ops,
        "_probe_gateway_http",
        AsyncMock(return_value=(True, 200)),
    )
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    principal = _cluster_principal("sprocean-min")
    conn = asyncio.run(router_module.model_service_connection(_fake_request(principal)))
    assert len(conn["clusters"]) == 1
    entry = conn["clusters"][0]
    assert entry["address"] == "10.239.11.206"
    assert entry["port"] == 32592
    assert entry["baseUrl"] == "http://10.239.11.206:32592/v1"
    assert entry["ready"] is True
    assert entry["reconcileStatus"] == "synced"
    assert entry["accessMode"] == "non_admin"

    # Without gateway_port, address does NOT fall back to gateway_node_address
    async def fake_status_no_port():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="sprocean-min",
                    cluster_name="sprocean-min",
                    gateway_provider="istio",
                    gateway_name="lens-inference-gateway",
                    gateway_address=None,
                    gateway_node_address="10.239.11.206",
                    gateway_port=None,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status_no_port)
    conn_no_port = asyncio.run(router_module.model_service_connection(_fake_request(principal)))
    assert conn_no_port["clusters"][0]["address"] is None
    assert conn_no_port["clusters"][0]["port"] is None


def test_model_service_connection_uses_public_url_with_discovered_port(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="sprocean-min",
                    cluster_name="sprocean-min",
                    gateway_provider="istio",
                    gateway_name="lens-inference-gateway",
                    gateway_public_url="10.112.228.229",
                    gateway_address=None,
                    gateway_node_address="10.239.11.206",
                    gateway_port=32592,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                ),
                GatewayStatusCluster(
                    cluster_id="https-cluster",
                    cluster_name="https-cluster",
                    gateway_provider="istio",
                    gateway_name="lens-inference-gateway",
                    gateway_public_url="https://gw.example.com",
                    gateway_address=None,
                    gateway_node_address=None,
                    gateway_port=None,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="admin",
                ),
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(
        router_module._gateway_ops,
        "_probe_gateway_http",
        AsyncMock(return_value=(True, 200)),
    )
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("sprocean-min"))))
    sprocean = conn["clusters"][0]
    assert sprocean["clusterId"] == "sprocean-min"
    assert sprocean["baseUrl"] == "http://10.112.228.229:32592/v1"
    assert sprocean["address"] == "10.112.228.229"
    assert sprocean["publicUrl"] == "10.112.228.229"
    assert sprocean["port"] == 32592

    conn_https = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("https-cluster"))))
    https_c = conn_https["clusters"][0]
    assert https_c["clusterId"] == "https-cluster"
    assert https_c["baseUrl"] == "https://gw.example.com/v1"
    assert https_c["address"] == "gw.example.com"
    assert https_c["port"] is None


def test_model_service_connection_handles_malformed_ipv6_public_url_without_500(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="bad-ipv6-cluster",
                    cluster_name="Bad IPv6",
                    gateway_provider="istio",
                    gateway_name="lens-inference-gateway",
                    gateway_public_url="http://[2001:db8::1",
                    gateway_port=32592,
                    gateway_ready=True,
                ),
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(
        router_module._gateway_ops,
        "_probe_gateway_http",
        AsyncMock(return_value=(True, 200)),
    )
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("bad-ipv6-cluster"))))
    entry = conn["clusters"][0]
    assert entry["address"] is None
    assert entry["baseUrl"] == ""


def test_ext_authz_empty_body_fast_path_and_json_body_precedence(monkeypatch):
    import asyncio

    from starlette.requests import Request

    from llm_d_lens.model_service import router as router_module

    _patch_target(monkeypatch)
    user = _create_user("fast-path-user")
    service = _service()
    group = service.create_group(
        GroupCreateRequest(name="fast-model", model_ref="Qwen/Fast", clusterId="cluster-a"), created_by=user.id
    )
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=user.id)
    _, header_tok = service.tokens.create(user.id, name="header")
    _, body_tok = service.tokens.create(user.id, name="body")
    monkeypatch.setattr(router_module, "_service", service)

    # 1. content-length: 0 without transfer-encoding skips request.body() / json.loads().
    async def fail_body():
        raise AssertionError("request.body() must not be awaited for content-length: 0")

    empty_scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
        "headers": [
            (b"content-length", b"0"),
            (b"authorization", f"Bearer {header_tok}".encode()),
            (b"x-lens-model", b"fast-model"),
        ],
        "client": ("127.0.0.1", 12345),
    }
    req = Request(empty_scope)
    monkeypatch.setattr(req, "body", fail_body)
    resp = asyncio.run(router_module._authorize(req, None))
    assert resp.status_code == 200
    assert resp.headers["x-lens-group"] == group.id

    # 2. JSON body takes precedence over Authorization / x-lens-model headers; empty/non-JSON falls back.
    client = TestClient(app)
    precedence = client.post(
        "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
        json={"token": body_tok, "model": "fast-model"},
        headers={"authorization": f"Bearer {header_tok}", "x-lens-model": "wrong-model"},
    )
    assert precedence.status_code == 200
    assert precedence.headers["x-lens-token"] != ""

    fallback = client.post(
        "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
        content=b"not-json",
        headers={"authorization": f"Bearer {header_tok}", "x-lens-model": "fast-model"},
    )
    assert fallback.status_code == 200


def test_ext_authz_concurrent_touch_boundary_race_free(monkeypatch, tmp_path):
    import asyncio
    from datetime import timedelta

    import httpx
    from sqlalchemy import create_engine, event

    from llm_d_lens.db import engine as db_engine
    from llm_d_lens.db.base import Base
    from llm_d_lens.db.dao.audit_log import AuditLogDao
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.contracts import utcnow

    prev_engine = db_engine.get_engine()
    wal_engine = create_engine(
        f"sqlite:///{tmp_path / 'concurrent.db'}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_size=10,
        max_overflow=5,
        isolation_level="SERIALIZABLE",
    )

    @event.listens_for(wal_engine, "connect")
    def _wal_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(wal_engine)
    db_engine.reset_engine_for_testing(wal_engine)
    try:
        _patch_target(monkeypatch)
        user = _create_user("concurrent-user")
        service = _service()
        monkeypatch.setattr(router_module, "_service", service)
        group = service.create_group(
            GroupCreateRequest(name="concurrent-model", model_ref="Qwen/Concurrent", clusterId="cluster-a"),
            created_by=user.id,
        )
        service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=user.id)
        token_record, raw = service.tokens.create(user.id)
        stale_time = utcnow() - timedelta(seconds=120)
        ModelAccessTokenDao().touch(token_record.id, when=stale_time, ip="10.0.0.1")

        async def run_burst():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await asyncio.gather(
                    *(
                        client.post(
                            "/api/v1/internal/model-gateway/authorize/cluster/cluster-a/v1/chat/completions",
                            headers={
                                "authorization": f"Bearer {raw}",
                                "x-gateway-base-model-name": "concurrent-model",
                                "content-length": "0",
                            },
                        )
                        for _ in range(16)
                    )
                )

        responses = asyncio.run(run_burst())
        assert all(resp.status_code == 200 for resp in responses), [(r.status_code, r.text) for r in responses]
        updated = ModelAccessTokenDao().get(token_record.id)
        assert updated is not None and updated.last_used_at is not None and updated.last_used_at > stale_time
        # Atomic touch skips bulk-DML audit rows on model_access_tokens.
        token_audits = [
            row
            for row in AuditLogDao().list(limit=50)
            if row.target_type == "model_access_tokens" and row.action == "update"
        ]
        assert token_audits == []
    finally:
        db_engine.reset_engine_for_testing(prev_engine)
        wal_engine.dispose()


def test_ext_authz_does_not_block_event_loop(monkeypatch):
    import asyncio
    import time

    import httpx

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.contracts import AuthorizeResult

    def slow_authorize(_req, *, cluster_id=None):
        time.sleep(0.15)
        return AuthorizeResult(
            user_id="u1",
            token_id="t1",  # noqa: S106 - test fixture id
            group_id="g1",
            group_name="m1",
            model_ref="M1",
            cluster_id=cluster_id or "c1",
            execution_id="e1",
            target_namespace="ns",
            target_service="svc",
            target_port=8000,
            endpoint_kind="llm-d-epp",
        )

    monkeypatch.setattr(router_module._service, "authorize_request", slow_authorize)

    async def run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:

            async def timed_get(path: str, headers: dict[str, str] | None = None):
                resp = await client.post(path, headers=headers) if headers else await client.get(path)
                return resp, time.monotonic()

            (auth_resp, auth_done), (health_resp, health_done) = await asyncio.gather(
                timed_get(
                    "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
                    headers={"authorization": "Bearer lens-mk-test", "x-lens-model": "m1", "content-length": "0"},
                ),
                timed_get("/api/health"),
            )
            return auth_resp, health_resp, auth_done, health_done

    auth_resp, health_resp, auth_done, health_done = asyncio.run(run_concurrent())
    assert auth_resp.status_code == 200
    assert health_resp.status_code == 200
    assert health_done < auth_done


def test_ext_authz_immediate_revocation_across_token_user_group_member_and_grant(monkeypatch):
    from llm_d_lens.auth.permissions import BUILTIN_ROLE_PERMISSIONS, BUILTIN_ROLE_SELF_SCOPED
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("revocation-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-rev", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    consumer = _create_user("revocation-consumer")
    op_user = _create_user("rev-op")
    end_user_role = auth.require_role("end-user")
    auth.add_user_binding(consumer.id, end_user_role.id, scope_type="cluster", scope_cluster_id=cluster)
    operator = Principal(
        user_id=op_user.id,
        username=op_user.username,
        bindings=(RoleBinding(role="maintainer", scope_type=ScopeType.CLUSTER, scope_cluster_id=cluster),),
        role_permissions=BUILTIN_ROLE_PERMISSIONS,
        role_self_scoped=BUILTIN_ROLE_SELF_SCOPED,
    )

    group = service.create_group(GroupCreateRequest(name="rev-model", clusterId=cluster), created_by=None)
    member = service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-rev"), published_by=None)
    grant = service.grant_access(
        group.id, ModelGrantRequest(subjectType="user", subjectId=consumer.id), principal=operator
    )
    token1, raw1 = service.tokens.create(consumer.id, name="t1")
    _, raw2 = service.tokens.create(consumer.id, name="t2")

    client = TestClient(app)

    def call_authz(raw_token: str):
        return client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            headers={"authorization": f"Bearer {raw_token}", "x-lens-model": "rev-model", "content-length": "0"},
        )

    assert call_authz(raw1).status_code == 200

    # 1. Grant removed -> immediate 404.
    service.revoke_access(group.id, grant["id"], principal=operator)
    assert call_authz(raw1).status_code == 404
    service.grant_access(group.id, ModelGrantRequest(subjectType="user", subjectId=consumer.id), principal=operator)
    assert call_authz(raw1).status_code == 200

    # 2. Member disabled -> immediate 404.
    service.update_member(member.id, MemberUpdateRequest(status="disabled"))
    assert call_authz(raw1).status_code == 404
    service.update_member(member.id, MemberUpdateRequest(status="active"))
    assert call_authz(raw1).status_code == 200

    # 3. Group disabled -> immediate 404.
    service.update_group(group.id, GroupUpdateRequest(status="disabled"))
    assert call_authz(raw1).status_code == 404
    service.update_group(group.id, GroupUpdateRequest(status="active"))
    assert call_authz(raw1).status_code == 200

    # 4. Token revoked -> immediate 401 (other token still works).
    assert service.tokens.revoke(consumer.id, token1.id) is True
    assert call_authz(raw1).status_code == 401
    assert call_authz(raw2).status_code == 200

    # 5. User disabled -> immediate 401.
    stored = auth.user_dao.get(consumer.id)
    assert stored is not None
    stored.status = "disabled"
    auth.user_dao.save(stored)
    assert call_authz(raw2).status_code == 401


def test_ext_authz_validates_the_model_token_before_the_gateway_identity(monkeypatch):
    from llm_d_lens.model_service import router as router_module

    service = _service()
    monkeypatch.setattr(router_module, "_service", service)
    client = TestClient(app)

    path = "/api/v1/internal/model-gateway/authorize/gateway/does-not-exist/v1/chat/completions"
    missing = client.post(path, headers={"x-lens-model": "m", "content-length": "0"})
    assert missing.status_code == 401

    user = _create_user("token-before-gateway")
    _, raw = service.tokens.create(user.id)
    unknown = client.post(
        path,
        headers={"authorization": f"Bearer {raw}", "x-lens-model": "m", "content-length": "0"},
    )
    assert unknown.status_code == 404
    assert unknown.headers.get("x-lens-error") == "unknown gateway"


def test_ext_authz_legacy_cluster_path_resolves_the_recorded_alias(monkeypatch):
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.cluster import registry
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("legacy-authz-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-legacy", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)
    consumer = _create_user("legacy-authz-consumer")
    end_user_role = auth.require_role("end-user")
    auth.add_user_binding(consumer.id, end_user_role.id, scope_type="cluster", scope_cluster_id=cluster)
    group = service.create_group(GroupCreateRequest(name="legacy-model", clusterId=cluster), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-legacy"), published_by=None)
    service.grant_access(
        group.id,
        ModelGrantRequest(subjectType="user", subjectId=consumer.id),
        principal=Principal(
            user_id=consumer.id,
            username=consumer.username,
            bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
        ),
    )
    _, raw = service.tokens.create(consumer.id)
    registry.record_legacy_authz_cluster_id(cluster, "deleted-old-cluster")
    registry.invalidate_legacy_authz_index()

    client = TestClient(app)

    def call(path: str, token: str | None = raw):
        headers = {"x-lens-model": "legacy-model", "content-length": "0"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        return client.post(f"{path}/v1/chat/completions", headers=headers)

    assert call("/api/v1/internal/model-gateway/authorize/cluster/deleted-old-cluster").status_code == 200
    assert call("/api/v1/internal/model-gateway/authorize/cluster/unknown-old").status_code == 404
    assert call("/api/v1/internal/model-gateway/authorize/cluster/deleted-old-cluster", token=None).status_code == 401

    # Two records claiming one alias makes resolution ambiguous.
    other = ClusterDao().create("legacy-authz-other", "", "apiVersion: v1\nkind: Config").id
    ClusterDao().mutate_component_detections(
        cluster,
        lambda stored: {**stored, "legacyAuthzClusterIds": ["shared-old"]},
    )
    ClusterDao().mutate_component_detections(
        other,
        lambda stored: {**stored, "legacyAuthzClusterIds": ["shared-old"]},
    )
    registry.invalidate_legacy_authz_index()
    assert call("/api/v1/internal/model-gateway/authorize/cluster/shared-old").status_code == 404


def test_ext_authz_gateway_uid_path_resolves_one_cluster_and_rejects_unknown_or_ambiguous(monkeypatch):
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.cluster import registry
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("gateway-uid-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-uid", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)
    consumer = _create_user("gateway-uid-consumer")
    end_user_role = auth.require_role("end-user")
    auth.add_user_binding(consumer.id, end_user_role.id, scope_type="cluster", scope_cluster_id=cluster)
    group = service.create_group(GroupCreateRequest(name="uid-model", clusterId=cluster), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-uid"), published_by=None)
    service.grant_access(
        group.id,
        ModelGrantRequest(subjectType="user", subjectId=consumer.id),
        principal=Principal(
            user_id=consumer.id,
            username=consumer.username,
            bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
        ),
    )
    _, raw = service.tokens.create(consumer.id)
    registry.record_gateway_uid(cluster, "gw-uid-1")
    registry.invalidate_gateway_uid_index()

    client = TestClient(app)

    def call(path: str):
        return client.post(
            f"{path}/v1/chat/completions",
            headers={"authorization": f"Bearer {raw}", "x-lens-model": "uid-model", "content-length": "0"},
        )

    assert call("/api/v1/internal/model-gateway/authorize/gateway/gw-uid-1").status_code == 200
    unknown = call("/api/v1/internal/model-gateway/authorize/gateway/not-known")
    assert unknown.status_code == 404
    assert unknown.headers.get("x-lens-error") == "unknown gateway"
    # Legacy cluster paths keep working.
    assert call(f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}").status_code == 200

    other = ClusterDao().create("gateway-uid-other", "", "apiVersion: v1\nkind: Config").id
    ClusterDao().mutate_component_detections(other, lambda current: {**current, "gatewayUid": "gw-uid-1"})
    registry.invalidate_gateway_uid_index()

    ambiguous = call("/api/v1/internal/model-gateway/authorize/gateway/gw-uid-1")
    assert ambiguous.status_code == 404
    assert ambiguous.headers.get("x-lens-error") == "unknown gateway"


def test_ext_authz_v1_models_closes_bypass_vectors_and_checks_gateway_identity(monkeypatch):
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.cluster import registry
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("models-bypass-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-models-bypass", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    consumer = _create_user("models-bypass-consumer")
    auth.add_user_binding(consumer.id, auth.require_role("end-user").id, scope_type="cluster", scope_cluster_id=cluster)
    group = service.create_group(GroupCreateRequest(name="allowed-list-model", clusterId=cluster), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-models-bypass"), published_by=None)
    service.grant_access(
        group.id,
        ModelGrantRequest(subjectType="user", subjectId=consumer.id),
        principal=Principal(
            user_id=consumer.id,
            username=consumer.username,
            bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
        ),
    )
    _, raw = service.tokens.create(consumer.id)

    registry.record_gateway_uid(cluster, "gw-models-uid")
    registry.invalidate_gateway_uid_index()

    client = TestClient(app)
    auth_header = {"authorization": f"Bearer {raw}"}

    import asyncio

    from starlette.requests import Request

    # Legitimate GET (via TestClient) and HEAD (via _authorize directly; auth/routes.py
    # registers GET/POST/PUT/PATCH/DELETE) on /v1/models succeed.
    for path in (
        "/api/v1/internal/model-gateway/authorize/v1/models",
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
        "/api/v1/internal/model-gateway/authorize/gateway/gw-models-uid/v1/models",
    ):
        get_resp = client.get(path, headers=auth_header)
        assert get_resp.status_code == 200, path
        assert get_resp.headers.get("x-lens-user-id")
        head_req = Request(
            {
                "type": "http",
                "method": "HEAD",
                "path": path,
                "headers": [(b"authorization", f"Bearer {raw}".encode()), (b"content-length", b"0")],
                "client": ("127.0.0.1", 12345),
            }
        )
        head_resp = asyncio.run(router_module._authorize(head_req, None))
        assert head_resp.status_code == 200, path
        assert head_resp.headers.get("x-lens-user-id")

    # POST /v1/models must not take the list-models shortcut.
    assert (
        client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models", headers=auth_header
        ).status_code
        == 401
    )
    assert (
        client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
            headers={**auth_header, "x-lens-model": "forbidden-model", "content-length": "0"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
            headers={**auth_header, "x-lens-model": "allowed-list-model", "content-length": "0"},
        ).status_code
        == 200
    )

    # GET .../v1/models carrying a model via header or body falls through to normal model authz.
    for extra_headers in (
        {"x-gateway-base-model-name": "forbidden-model"},
        {"x-lens-model": "forbidden-model"},
    ):
        resp = client.get(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
            headers={**auth_header, **extra_headers},
        )
        assert resp.status_code == 404, extra_headers

    assert (
        client.request(
            "GET",
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
            headers=auth_header,
            json={"model": "forbidden-model"},
        ).status_code
        == 404
    )

    # Empty body "model": "" cannot bypass header model checks.
    for extra_headers in (
        {"x-gateway-base-model-name": "forbidden-model"},
        {"x-lens-model": "forbidden-model"},
    ):
        resp = client.request(
            "GET",
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/models",
            headers={**auth_header, **extra_headers},
            json={"model": ""},
        )
        assert resp.status_code == 401, extra_headers

    # Spoofed suffixes must not hit the /v1/models shortcut.
    for spoofed in (
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/anythingv1/models",
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions/v1/models",
        "/api/v1/internal/model-gateway/authorize/anythingv1/models",
    ):
        assert client.get(spoofed, headers=auth_header).status_code == 401, spoofed

    # Unknown gateway UID on GET .../gateway/<uid>/v1/models checks token first, then returns 404.
    assert client.get("/api/v1/internal/model-gateway/authorize/gateway/unknown-uid/v1/models").status_code == 401
    unknown_gw = client.get(
        "/api/v1/internal/model-gateway/authorize/gateway/unknown-uid/v1/models", headers=auth_header
    )
    assert unknown_gw.status_code == 404
    assert unknown_gw.headers.get("x-lens-error") == "unknown gateway"

    # Ambiguous gateway UID or ambiguous legacy cluster id returns 404 on GET .../v1/models.
    other = ClusterDao().create("models-bypass-other", "", "apiVersion: v1\nkind: Config").id
    ClusterDao().mutate_component_detections(other, lambda current: {**current, "gatewayUid": "gw-models-uid"})
    registry.invalidate_gateway_uid_index()
    ambig_gw = client.get(
        "/api/v1/internal/model-gateway/authorize/gateway/gw-models-uid/v1/models", headers=auth_header
    )
    assert ambig_gw.status_code == 404
    assert ambig_gw.headers.get("x-lens-error") == "unknown gateway"

    ClusterDao().mutate_component_detections(
        cluster, lambda stored: {**stored, "legacyAuthzClusterIds": ["shared-models-alias"]}
    )
    ClusterDao().mutate_component_detections(
        other, lambda stored: {**stored, "legacyAuthzClusterIds": ["shared-models-alias"]}
    )
    registry.invalidate_legacy_authz_index()
    ambig_legacy = client.get(
        "/api/v1/internal/model-gateway/authorize/cluster/shared-models-alias/v1/models", headers=auth_header
    )
    assert ambig_legacy.status_code == 404
    assert ambig_legacy.headers.get("x-lens-error") == "unknown gateway"


def test_ext_authz_blocks_cross_cluster_gateway_uid_spoofing_and_preserves_cluster_recreation(monkeypatch):
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.cluster import registry
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.targets import ExecutionTarget

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster_a = ClusterDao().create("spoof-cluster-a", "", "apiVersion: v1\nkind: Config").id
    old_cluster_b = ClusterDao().create("spoof-cluster-b-old", "", "apiVersion: v1\nkind: Config").id
    ClusterDao().delete(old_cluster_b)
    cluster_b = ClusterDao().create("spoof-cluster-b-recreated", "", "apiVersion: v1\nkind: Config").id

    from llm_d_lens.model_service import service as service_module

    targets = {
        "exec-a": ExecutionTarget(
            execution_id="exec-a",
            cluster_id=cluster_a,
            namespace="ns-a",
            service="vllm-a",
            port=8000,
            endpoint_kind="llm-d-epp",
            model_ref="Qwen/A",
            status="ready",
            display_name="Qwen A",
            name="qwen-a",
            model="Qwen/A",
        ),
        "exec-b": ExecutionTarget(
            execution_id="exec-b",
            cluster_id=cluster_b,
            namespace="ns-b",
            service="vllm-b",
            port=8000,
            endpoint_kind="llm-d-epp",
            model_ref="Qwen/B",
            status="ready",
            display_name="Qwen B",
            name="qwen-b",
            model="Qwen/B",
        ),
    }
    monkeypatch.setattr(service_module, "resolve_execution_target", lambda eid: targets[eid])
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    user = _create_user("spoof-user")
    end_user_role = auth.require_role("end-user").id
    auth.add_user_binding(user.id, end_user_role, scope_type="cluster", scope_cluster_id=cluster_a)
    auth.add_user_binding(user.id, end_user_role, scope_type="cluster", scope_cluster_id=cluster_b)

    admin_principal = Principal(
        user_id=user.id,
        username=user.username,
        bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
    )
    group_a = service.create_group(GroupCreateRequest(name="model-only-a", clusterId=cluster_a), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group_a.id, execution_id="exec-a"), published_by=None)
    service.grant_access(
        group_a.id, ModelGrantRequest(subjectType="user", subjectId=user.id), principal=admin_principal
    )

    group_b = service.create_group(GroupCreateRequest(name="model-only-b", clusterId=cluster_b), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group_b.id, execution_id="exec-b"), published_by=None)
    service.grant_access(
        group_b.id, ModelGrantRequest(subjectType="user", subjectId=user.id), principal=admin_principal
    )

    _, raw = service.tokens.create(user.id)
    registry.record_gateway_uid(cluster_b, "gw-uid-b")
    registry.record_legacy_authz_cluster_id(cluster_b, old_cluster_b)
    registry.invalidate_gateway_uid_index()
    registry.invalidate_legacy_authz_index()

    client = TestClient(app)

    # Spoofing cluster B's Gateway UID under cluster A's prefix must resolve to cluster A, not cluster B.
    spoofed = client.post(
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster_a}/gateway/gw-uid-b/v1/chat/completions",
        headers={"authorization": f"Bearer {raw}", "x-lens-model": "model-only-b", "content-length": "0"},
    )
    assert spoofed.status_code == 404

    spoofed_on_a = client.post(
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster_a}/gateway/gw-uid-b/v1/chat/completions",
        headers={"authorization": f"Bearer {raw}", "x-lens-model": "model-only-a", "content-length": "0"},
    )
    assert spoofed_on_a.status_code == 200
    assert spoofed_on_a.headers["x-lens-cluster"] == cluster_a

    # Legitimate Gateway UID and recreated-cluster legacy alias continue resolving to cluster B.
    direct_uid = client.post(
        "/api/v1/internal/model-gateway/authorize/gateway/gw-uid-b/v1/chat/completions",
        headers={"authorization": f"Bearer {raw}", "x-lens-model": "model-only-b", "content-length": "0"},
    )
    assert direct_uid.status_code == 200
    assert direct_uid.headers["x-lens-cluster"] == cluster_b

    legacy_recreated = client.post(
        f"/api/v1/internal/model-gateway/authorize/cluster/{old_cluster_b}/v1/chat/completions",
        headers={"authorization": f"Bearer {raw}", "x-lens-model": "model-only-b", "content-length": "0"},
    )
    assert legacy_recreated.status_code == 200
    assert legacy_recreated.headers["x-lens-cluster"] == cluster_b


def test_read_only_scope_and_batched_member_queries_for_model_listing_and_analytics(monkeypatch):
    from datetime import timedelta

    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao import base as dao_base
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.db.engine import get_session_factory
    from llm_d_lens.model_service.contracts import UsageRecord, utcnow

    auth = default_service()
    auth.ensure_builtin_roles()
    c1 = ClusterDao().create("batch-cluster-1", "", "apiVersion: v1\nkind: Config").id
    c2 = ClusterDao().create("batch-cluster-2", "", "apiVersion: v1\nkind: Config").id
    targets = {
        "exec-b1": SimpleNamespace(
            execution_id="exec-b1",
            cluster_id=c1,
            namespace="ns1",
            service="svc-1-epp",
            port=8000,
            endpoint_kind="llm-d-epp",
            model_ref="Qwen/B1",
            status="ready",
            display_name="B1",
            name="b1",
            model="Qwen/B1",
        ),
        "exec-b2": SimpleNamespace(
            execution_id="exec-b2",
            cluster_id=c2,
            namespace="ns2",
            service="svc-2-epp",
            port=8000,
            endpoint_kind="llm-d-epp",
            model_ref="Qwen/B2",
            status="ready",
            display_name="B2",
            name="b2",
            model="Qwen/B2",
        ),
    }
    monkeypatch.setattr("llm_d_lens.model_service.service.resolve_execution_target", lambda eid: targets[eid])
    monkeypatch.setattr("llm_d_lens.model_service.targets.resolve_execution_target", lambda eid: targets[eid])

    service = ModelService(auth_service=auth)
    user = _create_user("batch-user")
    other = _create_user("no-models-user")
    op_user = _create_user("batch-op")
    end_user_role = auth.require_role("end-user")
    auth.add_user_binding(user.id, end_user_role.id, scope_type="cluster", scope_cluster_id=c1)
    auth.add_user_binding(user.id, end_user_role.id, scope_type="cluster", scope_cluster_id=c2)
    operator = Principal(
        user_id=op_user.id,
        username=op_user.username,
        bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
        role_permissions={"admin": frozenset({"model-service:group:share"})},
        role_self_scoped={"admin": frozenset()},
    )
    g1 = service.create_group(GroupCreateRequest(name="m-batch-1", clusterId=c1), created_by=None)
    g2 = service.create_group(GroupCreateRequest(name="m-batch-2", clusterId=c2), created_by=None)
    m1 = service.create_member(MemberCreateRequest(group_id=g1.id, execution_id="exec-b1"), published_by=None)
    m2 = service.create_member(MemberCreateRequest(group_id=g2.id, execution_id="exec-b2"), published_by=None)
    service.grant_access(g1.id, ModelGrantRequest(subjectType="user", subjectId=user.id), principal=operator)
    service.grant_access(g2.id, ModelGrantRequest(subjectType="user", subjectId=user.id), principal=operator)
    tok, raw = service.tokens.create(user.id)
    stale_time = utcnow() - timedelta(seconds=120)
    ModelAccessTokenDao().touch(tok.id, when=stale_time, ip="10.0.0.1")
    service.usage.create(
        UsageRecord(
            request_id="req-batch-1",
            user_id=user.id,
            token_id=tok.id,
            group_id=g1.id,
            group_name=g1.name,
            cluster_id=c1,
            input_tokens=5,
            output_tokens=7,
        )
    )

    assert service.members.list_by_groups([]) == []
    assert {m.id for m in service.members.list_by_groups([g1.id, g2.id, g1.id], status="active")} == {m1.id, m2.id}

    real_factory = get_session_factory()
    opened = 0

    def counting_factory():
        nonlocal opened
        opened += 1
        return real_factory()

    monkeypatch.setattr(dao_base, "get_session_factory", lambda: counting_factory)

    # list_models_for_user uses 1 read_only_scope checkout across multiple groups.
    opened = 0
    assert {g.id for g in service.list_models_for_user(user.id)} == {g1.id, g2.id}
    assert opened == 1

    # list_model_entries_for_user uses 1 read_only_scope checkout and skips list_clusters() when empty.
    opened = 0
    entries = service.list_model_entries_for_user(user.id)
    assert len(entries) == 2
    assert opened == 1

    cluster_list_calls = 0

    def spy_list_clusters():
        nonlocal cluster_list_calls
        cluster_list_calls += 1
        return []

    monkeypatch.setattr("llm_d_lens.cluster.registry.list_clusters", spy_list_clusters)
    opened = 0
    assert service.list_model_entries_for_user(other.id) == []
    assert opened == 1
    assert cluster_list_calls == 0

    # list_models_for_token: 1 read_only_scope checkout + 1 post-scope touch_if_stale write when stale,
    # then 1 checkout when fresh; invalid token returns None with 0 writes.
    opened = 0
    token_groups = service.list_models_for_token(raw, ip="10.0.0.2")
    assert token_groups is not None and {g.id for g in token_groups} == {g1.id, g2.id}
    assert opened == 2  # 1 read_only_scope + 1 atomic touch_if_stale update
    opened = 0
    assert service.list_models_for_token(raw, ip="10.0.0.2") is not None
    assert opened == 1  # fresh token: touch_if_stale skips DB write
    assert service.list_models_for_token("lens-mk-invalid", ip="10.0.0.2") is None

    # usage_analytics uses 1 read_only_scope checkout.
    opened = 0
    analytics = service.usage_analytics(cluster_ids=[c1])
    assert analytics["totals"]["requests"] == 1
    assert opened == 1


def test_model_service_router_handlers_do_not_block_event_loop(monkeypatch):
    import asyncio
    import time

    import httpx

    from llm_d_lens.model_service import router as router_module

    def slow_entries(_user_id: str):
        time.sleep(0.15)
        return []

    def slow_token_models(_raw: str, *, ip=None):  # noqa: ARG001
        time.sleep(0.15)
        return []

    def slow_analytics(**_kwargs):
        time.sleep(0.15)
        return {"totals": {}, "series": [], "groups": [], "facets": {}}

    monkeypatch.setattr(router_module._service, "list_model_entries_for_user", slow_entries)
    monkeypatch.setattr(router_module._service, "list_models_for_token", slow_token_models)
    monkeypatch.setattr(router_module._service, "usage_analytics", slow_analytics)

    async def run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:

            async def timed_get(path: str, headers: dict[str, str] | None = None):
                resp = await client.get(path, headers=headers)
                return resp, time.monotonic()

            (pub_resp, pub_done), (health1, h1_done) = await asyncio.gather(
                timed_get("/v1/models", headers={"authorization": "Bearer lens-mk-test"}),
                timed_get("/api/health"),
            )
            (ana_resp, ana_done), (health2, h2_done) = await asyncio.gather(
                timed_get("/api/v1/model-service/admin/usage/analytics"),
                timed_get("/api/health"),
            )
            return (pub_resp, pub_done, health1, h1_done), (ana_resp, ana_done, health2, h2_done)

    (pub_resp, pub_done, health1, h1_done), (ana_resp, ana_done, health2, h2_done) = asyncio.run(run_concurrent())
    assert pub_resp.status_code == 200 and health1.status_code == 200
    assert h1_done < pub_done
    assert ana_resp.status_code == 200 and health2.status_code == 200
    assert h2_done < ana_done


# --- delegated run tokens ----------------------------------------------------


def _decode_delegated_payload(token: str) -> dict:
    import base64
    import json

    _, payload_b64, _ = token.split(".")
    padded = payload_b64 + ("=" * ((-len(payload_b64)) % 4))
    return json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))


def test_delegated_token_mint_validate_touch_and_gateway_attribution(monkeypatch, tmp_path):
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing
    from llm_d_lens.model_service.contracts import DELEGATED_TOKEN_PREFIX

    _patch_target(monkeypatch)
    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="master-secret-1"))  # noqa: S106
    try:
        user = _create_user("delegated-owner")
        service = _service()
        group = service.create_group(
            GroupCreateRequest(name="delegated-model", model_ref="Qwen/Qwen3-8B", clusterId="cluster-a"),
            created_by=user.id,
        )
        service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-1"), published_by=user.id)
        record, _raw = service.tokens.create(user.id, name="sim-runner")

        delegated = service.tokens.mint_delegated_run_token(user.id, record.id, ttl_seconds=300)
        assert delegated.startswith(DELEGATED_TOKEN_PREFIX)
        assert len(delegated.split(".")) == 3

        validated_no_touch = service.tokens.validate(delegated, ip="10.20.30.99", touch=False)
        assert validated_no_touch is not None
        assert validated_no_touch.id == record.id
        assert validated_no_touch.last_used_at is None

        validated = service.tokens.validate(delegated, ip="10.20.30.40")
        assert validated is not None
        assert validated.id == record.id
        assert validated.user_id == user.id
        assert validated.last_used_at is not None
        assert validated.last_used_ip == "10.20.30.40"

        reloaded = service.tokens.get(record.id)
        assert reloaded is not None and reloaded.last_used_ip == "10.20.30.40"

        listed_groups = service.list_models_for_token(delegated, ip="10.20.30.42")
        assert listed_groups is not None and [g.id for g in listed_groups] == [group.id]

        auth_res = service.authorize_request(
            AuthorizeRequest(token=delegated, model="delegated-model", client_ip="10.20.30.41")
        )
        assert auth_res.user_id == user.id
        assert auth_res.token_id == record.id
    finally:
        reset_settings_override()


def test_delegated_token_supports_master_key_rotation(monkeypatch, tmp_path):
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    user = _create_user("rotation-owner")
    service = ModelTokenService()
    record, _ = service.create(user.id, name="rotate")

    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="key-v1"))  # noqa: S106
    try:
        delegated = service.mint_delegated_run_token(user.id, record.id, ttl_seconds=600)
        set_settings_for_testing(
            AuthSettings(auth_mode="local", secret_key="key-v2", old_secret_keys=("key-v1",))  # noqa: S106
        )
        assert service.validate(delegated) is not None

        set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="key-v2", old_secret_keys=()))  # noqa: S106
        assert service.validate(delegated) is None
    finally:
        reset_settings_override()


def test_delegated_token_fails_closed_when_master_key_unconfigured(monkeypatch, tmp_path):
    from llm_d_lens.auth.master_key import MasterKey, master_key_path
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing
    from llm_d_lens.model_service import tokens as tokens_module

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    user = _create_user("unconfigured-owner")
    service = ModelTokenService()
    record, _ = service.create(user.id, name="unconfigured")

    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="temp-key"))  # noqa: S106
    try:
        delegated = service.mint_delegated_run_token(user.id, record.id, ttl_seconds=600)

        monkeypatch.setattr(
            tokens_module,
            "ensure_master_key",
            lambda _settings: MasterKey(primary="", old=(), source="unconfigured"),
        )
        with pytest.raises(RuntimeError, match="Master key is unconfigured"):
            service.mint_delegated_run_token(user.id, record.id, ttl_seconds=600)

        set_settings_for_testing(AuthSettings(auth_mode="local", secret_key=""))
        ensure_calls = []
        monkeypatch.setattr(
            tokens_module,
            "ensure_master_key",
            lambda _settings: ensure_calls.append(True) or MasterKey(primary="x", old=(), source="file"),
        )
        assert service.validate(delegated) is None
        assert ensure_calls == []
        assert not master_key_path().exists()
    finally:
        reset_settings_override()


def test_delegated_token_expiry_clamping_and_expiration(monkeypatch, tmp_path):
    from datetime import timedelta

    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing
    from llm_d_lens.model_service import tokens as tokens_module
    from llm_d_lens.model_service.contracts import utcnow
    from llm_d_lens.model_service.tokens import MAX_DELEGATED_RUN_TTL_SECONDS

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="expiry-secret"))  # noqa: S106
    try:
        user = _create_user("expiry-owner")
        service = ModelTokenService()
        record, _ = service.create(user.id, name="clamped")

        with pytest.raises(ValueError):
            service.mint_delegated_run_token(user.id, record.id, ttl_seconds=0)
        with pytest.raises(ValueError):
            service.mint_delegated_run_token(user.id, record.id, ttl_seconds=True)

        # Clamped to MAX_DELEGATED_RUN_TTL_SECONDS
        long_tok = service.mint_delegated_run_token(user.id, record.id, ttl_seconds=MAX_DELEGATED_RUN_TTL_SECONDS * 10)
        long_payload = _decode_delegated_payload(long_tok)
        assert long_payload["exp"] - long_payload["iat"] == MAX_DELEGATED_RUN_TTL_SECONDS

        # Delegated token's own exp elapsed while backing token is still active (expires_at=None)
        short_tok = service.mint_delegated_run_token(user.id, record.id, ttl_seconds=10)
        assert service.validate(short_tok) is not None
        future_now = utcnow() + timedelta(seconds=30)
        with monkeypatch.context() as mp:
            mp.setattr(tokens_module, "utcnow", lambda: future_now)
            assert service.validate(short_tok) is None

        # Clamped to backing record.expires_at
        record.expires_at = utcnow() + timedelta(seconds=90)
        service._dao.save(record)
        clamped_tok = service.mint_delegated_run_token(user.id, record.id, ttl_seconds=3600)
        clamped_payload = _decode_delegated_payload(clamped_tok)
        assert 1 <= clamped_payload["exp"] - clamped_payload["iat"] <= 91

        # Already expired backing token cannot mint or validate
        record.expires_at = utcnow() - timedelta(seconds=10)
        service._dao.save(record)
        with pytest.raises(ValueError, match="expired"):
            service.require_active_owned_token(user.id, record.id)
        with pytest.raises(ValueError, match="expired"):
            service.mint_delegated_run_token(user.id, record.id, ttl_seconds=60)
        assert service.validate(long_tok) is None
    finally:
        reset_settings_override()


def test_delegated_token_revocation_cross_user_and_tampering(monkeypatch, tmp_path):
    import base64
    import json

    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing
    from llm_d_lens.model_service.contracts import DELEGATED_TOKEN_PREFIX

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="revocation-secret"))  # noqa: S106
    try:
        owner = _create_user("owner-a")
        other = _create_user("other-b")
        service = ModelTokenService()
        record, _ = service.create(owner.id, name="owned")

        delegated = service.mint_delegated_run_token(owner.id, record.id, ttl_seconds=300)
        assert service.validate(delegated) is not None

        # Cross-user and missing/revoked produce identical anti-enumeration error
        with pytest.raises(ValueError, match="not found or is inactive") as cross_exc:
            service.require_active_owned_token(other.id, record.id)
        with pytest.raises(ValueError, match="not found or is inactive") as missing_exc:
            service.require_active_owned_token(owner.id, "mat-does-not-exist")
        assert str(cross_exc.value) == str(missing_exc.value)

        with pytest.raises(ValueError, match="not found or is inactive"):
            service.mint_delegated_run_token(other.id, record.id, ttl_seconds=300)

        # Tampered payload fails signature check
        _, payload_b64, sig_b64 = delegated.split(".")
        tampered_payload = _decode_delegated_payload(delegated)
        tampered_payload["uid"] = other.id
        tampered_b64 = (
            base64.urlsafe_b64encode(json.dumps(tampered_payload, separators=(",", ":"), sort_keys=True).encode())
            .rstrip(b"=")
            .decode("ascii")
        )
        assert service.validate(f"{DELEGATED_TOKEN_PREFIX}{tampered_b64}.{sig_b64}") is None
        assert service.validate(f"{DELEGATED_TOKEN_PREFIX}{payload_b64}.bad") is None
        assert service.validate(f"{DELEGATED_TOKEN_PREFIX}{payload_b64}.{sig_b64}.extra") is None

        # Revocation immediately invalidates previously minted delegated token
        assert service.revoke(owner.id, record.id) is True
        assert service.validate(delegated) is None
    finally:
        reset_settings_override()


def test_ext_authz_layer_b_cache_hit_live_selection_expiry_and_zero_negative_caching(monkeypatch, tmp_path):
    from datetime import timedelta

    from sqlalchemy import event

    from llm_d_lens.auth.service import default_service
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.engine import get_engine
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service import tokens as tokens_module
    from llm_d_lens.model_service.contracts import utcnow

    monkeypatch.setenv("LENS_DATA_DIR", str(tmp_path))
    set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="cache-delegated-secret"))  # noqa: S106
    try:
        auth = default_service()
        auth.ensure_builtin_roles()
        cluster = ClusterDao().create("cache-cluster", "", "apiVersion: v1\nkind: Config").id
        targets = {
            "exec-rr-1": SimpleNamespace(
                execution_id="exec-rr-1",
                cluster_id=cluster,
                namespace="ns",
                service="svc-1",
                port=8000,
                endpoint_kind="llm-d-epp",
                model_ref="Qwen/Cache",
                status="ready",
                display_name="RR1",
                name="rr1",
                model="Qwen/Cache",
            ),
            "exec-rr-2": SimpleNamespace(
                execution_id="exec-rr-2",
                cluster_id=cluster,
                namespace="ns",
                service="svc-2",
                port=8000,
                endpoint_kind="llm-d-epp",
                model_ref="Qwen/Cache",
                status="ready",
                display_name="RR2",
                name="rr2",
                model="Qwen/Cache",
            ),
        }
        monkeypatch.setattr("llm_d_lens.model_service.service.resolve_execution_target", lambda eid: targets[eid])
        monkeypatch.setattr("llm_d_lens.model_service.targets.resolve_execution_target", lambda eid: targets[eid])

        service = ModelService(auth_service=auth, authz_cache_ttl_seconds=30.0)
        monkeypatch.setattr(router_module, "_service", service)

        admin_user = _create_user("cache-admin")
        admin_role = auth.require_role("admin")
        auth.add_user_binding(admin_user.id, admin_role.id, scope_type="global")

        group = service.create_group(
            GroupCreateRequest(name="cache-model", clusterId=cluster, selectionPolicy="round_robin"),
            created_by=admin_user.id,
        )
        m1 = service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-rr-1"), published_by=None)
        m2 = service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-rr-2"), published_by=None)
        tok, raw = service.tokens.create(admin_user.id, name="cache-tok")

        client = TestClient(app)

        def call_http(token_str: str, model_name: str = "cache-model"):
            return client.post(
                f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
                headers={"authorization": f"Bearer {token_str}", "x-lens-model": model_name, "content-length": "0"},
            )

        # Zero negative caching on missing model / bad token.
        assert call_http(raw, "missing-model").status_code == 404
        assert call_http("lens-mk-does-not-exist", "cache-model").status_code == 401

        # Warm the cache.
        r1 = call_http(raw)
        assert r1.status_code == 200

        # Subsequent hits emit 0 SQL queries and continue live round_robin selection.
        queries: list[str] = []

        def _count(_conn, _cursor, statement, _parameters, _context, _executemany):
            queries.append(statement)

        engine = get_engine()
        event.listen(engine, "before_cursor_execute", _count)
        try:
            queries.clear()
            r2 = call_http(raw)
            r3 = call_http(raw)
            assert r2.status_code == 200 and r3.status_code == 200
            assert queries == []
            assert {r1.headers["x-lens-member"], r2.headers["x-lens-member"]} == {m1.execution_id, m2.execution_id}
            assert r3.headers["x-lens-member"] == r1.headers["x-lens-member"]
        finally:
            event.remove(engine, "before_cursor_execute", _count)

        # Live token_expires_at enforcement even while entry is warm in Layer B cache.
        exp_tok, exp_raw = service.tokens.create(admin_user.id, name="exp-tok")
        exp_tok.expires_at = utcnow() + timedelta(seconds=30)
        service.tokens._dao.save(exp_tok)
        assert call_http(exp_raw).status_code == 200
        future = utcnow() + timedelta(seconds=60)
        with monkeypatch.context() as mp:
            mp.setattr(tokens_module, "utcnow", lambda: future)
            assert call_http(exp_raw).status_code == 401

        # Live delegated token HMAC + exp enforcement on Layer B cache hits.
        delegated = service.tokens.mint_delegated_run_token(admin_user.id, tok.id, ttl_seconds=30)
        assert call_http(delegated).status_code == 200
        with monkeypatch.context() as mp:
            mp.setattr(tokens_module, "utcnow", lambda: utcnow() + timedelta(seconds=60))
            assert call_http(delegated).status_code == 401
        set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="rotated-only", old_secret_keys=()))  # noqa: S106
        assert call_http(delegated).status_code == 401

        # Weighted distribution remains live across cached hits.
        set_settings_for_testing(AuthSettings(auth_mode="local", secret_key="cache-delegated-secret"))  # noqa: S106
        service.update_group(group.id, GroupUpdateRequest(selectionPolicy="weighted"))
        service.members.save_traffic(
            group.id,
            [m1.model_copy(update={"weight": 100}), m2.model_copy(update={"weight": 1})],
            {m1.execution_id: 1, m2.execution_id: 1},
        )
        seen_members = [call_http(raw).headers["x-lens-member"] for _ in range(30)]
        assert seen_members.count(m1.execution_id) > seen_members.count(m2.execution_id)
    finally:
        reset_settings_override()


def test_ext_authz_complete_revocation_matrix_including_cluster_cascade_and_end_user_self_scope(monkeypatch):
    from datetime import timedelta

    from llm_d_lens.auth.permissions import BUILTIN_ROLE_PERMISSIONS, BUILTIN_ROLE_SELF_SCOPED
    from llm_d_lens.auth.records import GroupRecord, GroupRoleBindingRecord, RoleRecord, UserGroupRecord
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.group import GroupDao, GroupRoleBindingDao, UserGroupDao
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.db.dao.role import RoleDao, RolePermissionDao
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.contracts import utcnow

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("matrix-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-matrix", cluster_id=cluster)
    service = ModelService(auth_service=auth, authz_cache_ttl_seconds=30.0)
    monkeypatch.setattr(router_module, "_service", service)

    consumer = _create_user("matrix-consumer")
    op_user = _create_user("matrix-op")
    end_user_role = auth.require_role("end-user")
    auth.add_user_binding(consumer.id, end_user_role.id, scope_type="cluster", scope_cluster_id=cluster)
    operator = Principal(
        user_id=op_user.id,
        username=op_user.username,
        bindings=(RoleBinding(role="maintainer", scope_type=ScopeType.CLUSTER, scope_cluster_id=cluster),),
        role_permissions=BUILTIN_ROLE_PERMISSIONS,
        role_self_scoped=BUILTIN_ROLE_SELF_SCOPED,
    )

    group = service.create_group(GroupCreateRequest(name="matrix-model", clusterId=cluster), created_by=None)
    member = service.create_member(
        MemberCreateRequest(group_id=group.id, execution_id="exec-matrix"), published_by=None
    )
    tok, raw = service.tokens.create(consumer.id, name="matrix-tok")

    client = TestClient(app)

    def call_authz(token_str: str = raw, model_name: str = "matrix-model"):
        return client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            headers={"authorization": f"Bearer {token_str}", "x-lens-model": model_name, "content-length": "0"},
        )

    # 1. end-user with cluster binding but NO model grant -> 404 (self-scoped enforced on collapsed path!).
    assert call_authz().status_code == 404

    # Even with unseeded role_permissions in DB, BUILTIN_ROLE_PERMISSIONS fallback + role_self_scoped still blocks!
    RolePermissionDao().set_for_role(end_user_role.id, set())
    assert call_authz().status_code == 404
    RolePermissionDao().set_for_role(end_user_role.id, BUILTIN_ROLE_PERMISSIONS["end-user"])

    # 2. Expired token on nonexistent model -> 401 (not 404) and does NOT touch last_used_at.
    stale_time = utcnow() - timedelta(seconds=120)
    ModelAccessTokenDao().touch(tok.id, when=stale_time, ip="10.0.0.1")
    expired_tok, expired_raw = service.tokens.create(consumer.id, name="expired-on-missing")
    expired_tok.expires_at = utcnow() - timedelta(seconds=10)
    ModelAccessTokenDao().save(expired_tok)
    assert call_authz(expired_raw, "nonexistent-model").status_code == 401
    assert ModelAccessTokenDao().get(expired_tok.id).last_used_at is None

    # Active token on nonexistent model -> 404 AND touches last_used_at.
    assert call_authz(raw, "nonexistent-model").status_code == 404
    touched = ModelAccessTokenDao().get(tok.id)
    assert touched is not None and touched.last_used_at is not None and touched.last_used_at > stale_time

    # 3. Grant via auth group + custom role -> 200, then immediate revocation via group membership,
    #    role permission edit, health flip, and finally ClusterDao.delete FK cascade!
    custom_role = RoleDao().create(RoleRecord(name="matrix-infer-role"))
    RolePermissionDao().set_for_role(custom_role.id, {"model-service:inference:use"})
    auth_group = GroupDao().create(GroupRecord(name="matrix-team"))
    UserGroupDao().add(UserGroupRecord(user_id=consumer.id, group_id=auth_group.id))
    grb = GroupRoleBindingDao().create(
        GroupRoleBindingRecord(
            group_id=auth_group.id,
            role_id=custom_role.id,
            scope_type="cluster",
            scope_cluster_id=cluster,
        )
    )
    assert call_authz().status_code == 200

    # Group membership removed -> immediate 404.
    UserGroupDao().remove(consumer.id, auth_group.id)
    assert call_authz().status_code == 404
    UserGroupDao().add(UserGroupRecord(user_id=consumer.id, group_id=auth_group.id))
    assert call_authz().status_code == 200

    # Role permission removed -> immediate 404.
    RolePermissionDao().set_for_role(custom_role.id, set())
    assert call_authz().status_code == 404
    RolePermissionDao().set_for_role(custom_role.id, {"model-service:inference:use"})
    assert call_authz().status_code == 200

    # Member health flip active -> unhealthy -> immediate 404; back to active -> 200.
    member.status = "unhealthy"
    service.members.save_health(member)
    assert call_authz().status_code == 404
    member.status = "active"
    service.members.save_health(member)
    assert call_authz().status_code == 200

    # Replace group binding with explicit model grant for end-user, then delete cluster -> FK cascade -> 404!
    GroupRoleBindingDao().delete(grb.id)
    assert call_authz().status_code == 404
    service.grant_access(group.id, ModelGrantRequest(subjectType="user", subjectId=consumer.id), principal=operator)
    assert call_authz().status_code == 200
    assert ClusterDao().delete(cluster) is True
    assert call_authz().status_code == 404


def test_ext_authz_json_smuggling_oversized_bodies_and_client_disconnect(monkeypatch):
    import asyncio
    import json

    from starlette.requests import ClientDisconnect, Request

    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("smuggle-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-smuggle", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    admin_user = _create_user("smuggle-admin")
    auth.add_user_binding(admin_user.id, auth.require_role("admin").id, scope_type="global")
    group = service.create_group(GroupCreateRequest(name="real-model", clusterId=cluster), created_by=admin_user.id)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-smuggle"), published_by=None)
    _, raw = service.tokens.create(admin_user.id)

    client = TestClient(app)

    def post_raw(body: bytes, *, extra_headers: dict[str, str] | None = None):
        headers = {"authorization": f"Bearer {raw}", "content-type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        return client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            content=body,
            headers=headers,
        )

    # 1. "model" inside messages string literal is ignored.
    smuggle_string = json.dumps(
        {
            "messages": [{"role": "user", "content": '{"model": "forbidden-model"}'}],
            "model": "real-model",
        }
    ).encode()
    resp_string = post_raw(smuggle_string)
    assert resp_string.status_code == 200
    assert resp_string.headers["x-ai-eg-model"] == "real-model"

    # 2. Nested object {"extra": {"model": "evil"}, "model": "real"} picks top-level "real".
    smuggle_nested = json.dumps({"extra": {"model": "evil-model"}, "model": "real-model"}).encode()
    assert post_raw(smuggle_nested).status_code == 200

    # 3. Duplicate top-level keys obey RFC-8259 last-key-wins ("real-model" then "forbidden" -> 404).
    dup_forbidden = b'{"model": "real-model", "model": "forbidden-model"}'
    assert post_raw(dup_forbidden).status_code == 404
    dup_allowed = b'{"model": "forbidden-model", "model": "real-model"}'
    assert post_raw(dup_allowed).status_code == 200

    # 4. Unicode-escaped top-level key and UTF-8 BOM work cleanly.
    unicode_body = b'{"\\u006d\\u006f\\u0064\\u0065\\u006c": "real-model"}'
    assert post_raw(unicode_body).status_code == 200
    bom_body = b'\xef\xbb\xbf{"model": "real-model"}'
    assert post_raw(bom_body).status_code == 200

    # 5. Non-object JSON falls back cleanly to headers.
    assert post_raw(b"[1, 2, 3]", extra_headers={"x-lens-model": "real-model"}).status_code == 200

    # 6. Oversized Content-Length -> 413 without reading stream.
    async def _fail_stream():
        raise AssertionError("stream should not be read when content-length exceeds cap")
        yield b""  # pragma: no cover

    oversized_cl_req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
            "headers": [(b"content-length", str(router_module.MAX_EXT_AUTHZ_BODY_BYTES + 1).encode())],
            "client": ("127.0.0.1", 1234),
        }
    )
    monkeypatch.setattr(oversized_cl_req, "stream", _fail_stream)
    assert asyncio.run(router_module._authorize(oversized_cl_req, None)).status_code == 413

    # 7. Oversized streaming body without Content-Length -> 413.
    async def _oversized_stream():
        half = (router_module.MAX_EXT_AUTHZ_BODY_BYTES // 2) + 10
        yield b"x" * half
        yield b"y" * half

    chunked_req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
            "headers": [(b"transfer-encoding", b"chunked")],
            "client": ("127.0.0.1", 1234),
        }
    )
    monkeypatch.setattr(chunked_req, "stream", _oversized_stream)
    assert asyncio.run(router_module._authorize(chunked_req, None)).status_code == 413

    # 8. Malformed Content-Length + oversized stream -> 413.
    malformed_cl_req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
            "headers": [(b"content-length", b"not-an-int")],
            "client": ("127.0.0.1", 1234),
        }
    )
    monkeypatch.setattr(malformed_cl_req, "stream", _oversized_stream)
    assert asyncio.run(router_module._authorize(malformed_cl_req, None)).status_code == 413

    # 9. ClientDisconnect during stream -> 499 (not 500).
    async def _disconnect_stream():
        raise ClientDisconnect()
        yield b""  # pragma: no cover

    disconnect_req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/internal/model-gateway/authorize/cluster/cluster-a",
            "headers": [(b"transfer-encoding", b"chunked")],
            "client": ("127.0.0.1", 1234),
        }
    )
    monkeypatch.setattr(disconnect_req, "stream", _disconnect_stream)
    assert asyncio.run(router_module._authorize(disconnect_req, None)).status_code == 499


def test_touch_coalescer_concurrent_single_write_and_utc_clock_control(monkeypatch, tmp_path):
    import asyncio
    from datetime import timedelta

    import httpx
    from sqlalchemy import create_engine, event

    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db import engine as db_engine
    from llm_d_lens.db.base import Base
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service import tokens as tokens_module
    from llm_d_lens.model_service.contracts import utcnow

    prev_engine = db_engine.get_engine()
    wal_engine = create_engine(
        f"sqlite:///{tmp_path / 'coalescer.db'}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_size=10,
        max_overflow=5,
        isolation_level="SERIALIZABLE",
    )

    @event.listens_for(wal_engine, "connect")
    def _wal_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(wal_engine)
    db_engine.reset_engine_for_testing(wal_engine)
    try:
        auth = default_service()
        auth.ensure_builtin_roles()
        cluster = ClusterDao().create("coalesce-cluster", "", "apiVersion: v1\nkind: Config").id
        _patch_target(monkeypatch, execution_id="exec-coalesce", cluster_id=cluster)
        service = ModelService(auth_service=auth)
        monkeypatch.setattr(router_module, "_service", service)

        admin_user = _create_user("coalesce-admin")
        auth.add_user_binding(admin_user.id, auth.require_role("admin").id, scope_type="global")
        group = service.create_group(GroupCreateRequest(name="coalesce-model", clusterId=cluster), created_by=None)
        service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-coalesce"), published_by=None)
        tok, raw = service.tokens.create(admin_user.id)

        stale_time = utcnow() - timedelta(seconds=120)
        ModelAccessTokenDao().touch(tok.id, when=stale_time, ip="10.0.0.1")

        touch_updates: list[str] = []

        def _count_updates(_conn, _cursor, statement, _parameters, _context, _executemany):
            if statement.lstrip().upper().startswith("UPDATE MODEL_ACCESS_TOKENS"):
                touch_updates.append(statement)

        event.listen(wal_engine, "before_cursor_execute", _count_updates)
        try:

            async def run_burst():
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    return await asyncio.gather(
                        *(
                            client.post(
                                f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
                                headers={
                                    "authorization": f"Bearer {raw}",
                                    "x-lens-model": "coalesce-model",
                                    "content-length": "0",
                                },
                            )
                            for _ in range(16)
                        )
                    )

            responses = asyncio.run(run_burst())
            assert all(resp.status_code == 200 for resp in responses)
            assert len(touch_updates) == 1

            # Forward monkeypatched tokens.utcnow past LAST_USED_TOUCH_SECONDS triggers exactly 1 more UPDATE.
            future = utcnow() + timedelta(seconds=120)
            with monkeypatch.context() as mp:
                mp.setattr(tokens_module, "utcnow", lambda: future)
                service.authorize_request(AuthorizeRequest(token=raw, model="coalesce-model"), cluster_id=cluster)
                assert len(touch_updates) == 2

            # Direct ModelAccessTokenDao.touch invalidates _TouchCoalescer so the next request touches again.
            ModelAccessTokenDao().touch(tok.id, when=utcnow() - timedelta(seconds=120), ip="10.0.0.2")
            assert len(touch_updates) == 3
            service.authorize_request(AuthorizeRequest(token=raw, model="coalesce-model"), cluster_id=cluster)
            assert len(touch_updates) == 4
        finally:
            event.remove(wal_engine, "before_cursor_execute", _count_updates)
    finally:
        db_engine.reset_engine_for_testing(prev_engine)
        wal_engine.dispose()


def test_model_service_collaborator_monkeypatch_guard_fallback(monkeypatch):
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("guard-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-guard", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    admin_user = _create_user("guard-admin")
    auth.add_user_binding(admin_user.id, auth.require_role("admin").id, scope_type="global")
    group = service.create_group(GroupCreateRequest(name="guard-model", clusterId=cluster), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-guard"), published_by=None)
    _, raw = service.tokens.create(admin_user.id)

    client = TestClient(app)
    assert (
        client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            headers={"authorization": f"Bearer {raw}", "x-lens-model": "guard-model", "content-length": "0"},
        ).status_code
        == 200
    )

    # Monkeypatching service.groups.list_active_by_name disables collapsed/cached fast-path and honors stub.
    monkeypatch.setattr(service.groups, "list_active_by_name", lambda _name, cluster_id=None: [])
    assert service._can_use_collapsed_authz_path() is False
    assert (
        client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            headers={"authorization": f"Bearer {raw}", "x-lens-model": "guard-model", "content-length": "0"},
        ).status_code
        == 404
    )


def test_ext_authz_cross_model_smuggling_and_overlong_model(monkeypatch):
    from llm_d_lens.auth.permissions import BUILTIN_ROLE_PERMISSIONS, BUILTIN_ROLE_SELF_SCOPED
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.model_service import router as router_module

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("smuggle-v2-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-smuggle-v2", cluster_id=cluster)
    service = ModelService(auth_service=auth)
    monkeypatch.setattr(router_module, "_service", service)

    end_user = _create_user("smuggle-end-user")
    op_user = _create_user("smuggle-op-user")
    auth.add_user_binding(end_user.id, auth.require_role("end-user").id, scope_type="cluster", scope_cluster_id=cluster)
    operator = Principal(
        user_id=op_user.id,
        username=op_user.username,
        bindings=(RoleBinding(role="maintainer", scope_type=ScopeType.CLUSTER, scope_cluster_id=cluster),),
        role_permissions=BUILTIN_ROLE_PERMISSIONS,
        role_self_scoped=BUILTIN_ROLE_SELF_SCOPED,
    )

    allowed_group = service.create_group(GroupCreateRequest(name="allowed-model", clusterId=cluster), created_by=None)
    service.create_member(
        MemberCreateRequest(group_id=allowed_group.id, execution_id="exec-smuggle-v2"), published_by=None
    )
    service.grant_access(
        allowed_group.id, ModelGrantRequest(subjectType="user", subjectId=end_user.id), principal=operator
    )

    forbidden_group = service.create_group(
        GroupCreateRequest(name="forbidden-model", clusterId=cluster), created_by=None
    )
    _patch_target(monkeypatch, execution_id="exec-smuggle-v2-forbidden", cluster_id=cluster)
    service.create_member(
        MemberCreateRequest(group_id=forbidden_group.id, execution_id="exec-smuggle-v2-forbidden"),
        published_by=None,
    )

    _, raw = service.tokens.create(end_user.id)
    client = TestClient(app)

    def post_raw(body: bytes, *, extra_headers: dict[str, str] | None = None):
        headers = {"authorization": f"Bearer {raw}", "content-type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        return client.post(
            f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
            content=body,
            headers=headers,
        )

    # Vector 1: null / falsy / non-string / empty model or token must fail closed (401), never fall back to headers.
    for bad_body in (
        b'{"model": "forbidden-model", "model": null}',
        b'{"model": false}',
        b'{"model": 0}',
        b'{"model": []}',
        b'{"model": {}}',
        b'{"model": ""}',
        b'{"model": "   "}',
        b'{"token": null, "model": "allowed-model"}',
        b'{"token": 123, "model": "allowed-model"}',
    ):
        resp = post_raw(bad_body, extra_headers={"x-lens-model": "allowed-model"})
        assert resp.status_code == 401, (bad_body, resp.text)

    # Vector 2: invalid UTF-8 byte in JSON string decodes with U+FFFD replacement like Go encoding/json.
    assert (
        post_raw(
            b'{"prompt": "\xff", "model": "forbidden-model"}',
            extra_headers={"x-lens-model": "allowed-model"},
        ).status_code
        == 404
    )
    assert post_raw(b'{"prompt": "\xff", "model": "allowed-model"}').status_code == 200
    assert (
        post_raw(
            b'{"prompt": "\xff", "model": null}',
            extra_headers={"x-lens-model": "allowed-model"},
        ).status_code
        == 401
    )

    # Vector 3: case-variant "Model" / unicode escape is extracted; conflicting case variants fail closed (401).
    assert (
        post_raw(
            b'{"Model": "forbidden-model"}',
            extra_headers={"x-lens-model": "allowed-model"},
        ).status_code
        == 404
    )
    assert (
        post_raw(
            b'{"\\u004dodel": "forbidden-model"}',
            extra_headers={"x-lens-model": "allowed-model"},
        ).status_code
        == 404
    )
    assert post_raw(b'{"model": "allowed-model", "Model": "forbidden-model"}').status_code == 401
    assert post_raw(b'{"model": "allowed-model", "Model": " allowed-model "}').status_code == 200

    # Vector 4: header fallback rejects conflicting headers and prefers x-gateway-base-model-name.
    assert (
        post_raw(
            b"",
            extra_headers={"x-gateway-base-model-name": "forbidden-model", "x-lens-model": "allowed-model"},
        ).status_code
        == 401
    )
    assert (
        post_raw(
            b"",
            extra_headers={"x-gateway-base-model-name": "allowed-model", "x-lens-model": "forbidden-model"},
        ).status_code
        == 401
    )
    assert post_raw(b"", extra_headers={"x-gateway-base-model-name": "allowed-model"}).status_code == 200
    assert post_raw(b"", extra_headers={"x-gateway-base-model-name": "forbidden-model"}).status_code == 404
    assert (
        post_raw(
            b"",
            extra_headers={"x-gateway-base-model-name": "allowed-model", "x-lens-model": "allowed-model"},
        ).status_code
        == 200
    )

    # Overlong model (>100 chars): expired/invalid token -> 401 (zero touch), valid token -> 404 (with touch), never 500.
    from datetime import timedelta

    from llm_d_lens.model_service.contracts import utcnow

    overlong_model = "m" * 150
    expired_rec, expired_raw = service.tokens.create(end_user.id, name="expired-overlong")
    expired_rec.expires_at = utcnow() - timedelta(seconds=10)
    ModelAccessTokenDao().save(expired_rec)

    bad_overlong = client.post(
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
        json={"model": overlong_model},
        headers={"authorization": f"Bearer {expired_raw}"},
    )
    assert bad_overlong.status_code == 401
    assert ModelAccessTokenDao().get(expired_rec.id).last_used_at is None

    fresh_rec, fresh_raw = service.tokens.create(end_user.id, name="fresh-overlong")
    assert ModelAccessTokenDao().get(fresh_rec.id).last_used_at is None
    ok_overlong = client.post(
        f"/api/v1/internal/model-gateway/authorize/cluster/{cluster}/v1/chat/completions",
        json={"model": overlong_model},
        headers={"authorization": f"Bearer {fresh_raw}"},
    )
    assert ok_overlong.status_code == 404
    assert ModelAccessTokenDao().get(fresh_rec.id).last_used_at is not None

    # Fallback path also handles len(model) > 100 cleanly without invoking list_active_by_name.
    monkeypatch.setattr(
        service.groups,
        "list_active_by_name",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("list_active_by_name should be short-circuited")),
    )
    assert post_raw(f'{{"model": "{overlong_model}"}}'.encode()).status_code == 404


def test_ext_authz_delegated_token_expires_during_single_flight(monkeypatch):
    import threading
    import time
    from datetime import UTC, datetime

    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import tokens as tokens_module
    from llm_d_lens.model_service.tokens import verify_delegated_envelope

    auth = default_service()
    auth.ensure_builtin_roles()
    cluster = ClusterDao().create("sf-delegated-cluster", "", "apiVersion: v1\nkind: Config").id
    _patch_target(monkeypatch, execution_id="exec-sf-del", cluster_id=cluster)
    service = ModelService(auth_service=auth)

    user = _create_user("sf-delegated-user")
    auth.add_user_binding(user.id, auth.require_role("admin").id, scope_type="global")
    group = service.create_group(GroupCreateRequest(name="sf-model", clusterId=cluster), created_by=None)
    service.create_member(MemberCreateRequest(group_id=group.id, execution_id="exec-sf-del"), published_by=None)
    _, _ = service.tokens.create(user.id)
    tok_rec = service.tokens.list_for_user(user.id)[0]

    delegated = service.tokens.mint_delegated_run_token(user.id, tok_rec.id, ttl_seconds=10)
    envelope = verify_delegated_envelope(delegated)
    assert envelope is not None
    _tid, _uid, exp = envelope

    # Case 1: Leader populates cache before exp, but delegated exp elapses before waiter wakes.
    before_exp = datetime.fromtimestamp(exp - 2, tz=UTC)
    after_exp = datetime.fromtimestamp(exp + 1, tz=UTC)
    waiter_tid: int | None = None
    waiter_calls = 0
    leader_entered = threading.Event()
    waiter_called_key = threading.Event()

    def controlled_utcnow():
        nonlocal waiter_calls
        if threading.get_ident() == waiter_tid:
            waiter_calls += 1
            if waiter_calls == 1:
                waiter_called_key.set()
                return before_exp
            return after_exp
        return before_exp

    monkeypatch.setattr(tokens_module, "utcnow", controlled_utcnow)

    orig_load = service.groups.load_authz_snapshot

    def slow_load(*args, **kwargs):
        leader_entered.set()
        waiter_called_key.wait(timeout=2.0)
        time.sleep(0.05)
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(service.groups, "load_authz_snapshot", slow_load)

    results: list[object] = []
    errors: list[BaseException] = []

    def run_leader():
        try:
            results.append(
                service.authorize_request(AuthorizeRequest(token=delegated, model="sf-model"), cluster_id=cluster)
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def run_waiter():
        nonlocal waiter_tid
        waiter_tid = threading.get_ident()
        leader_entered.wait(timeout=2.0)
        try:
            service.authorize_request(AuthorizeRequest(token=delegated, model="sf-model"), cluster_id=cluster)
            errors.append(AssertionError("waiter should have rejected expired delegated token"))
        except ModelServiceUnauthorizedError as exc:
            results.append(exc)

    t1 = threading.Thread(target=run_leader)
    t2 = threading.Thread(target=run_waiter)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert errors == []
    assert len(results) == 2
    assert waiter_calls == 2
    assert any(isinstance(item, ModelServiceUnauthorizedError) for item in results)
    assert any(not isinstance(item, ModelServiceUnauthorizedError) for item in results)

    # Case 2: Leader itself sees delegated exp elapse during load_authz_snapshot -> fails closed (401).
    service._authz_cache.clear()
    leader_now = [before_exp]
    monkeypatch.setattr(tokens_module, "utcnow", lambda: leader_now[0])

    def expiring_load(*args, **kwargs):
        res = orig_load(*args, **kwargs)
        leader_now[0] = after_exp
        return res

    monkeypatch.setattr(service.groups, "load_authz_snapshot", expiring_load)
    with pytest.raises(ModelServiceUnauthorizedError):
        service.authorize_request(AuthorizeRequest(token=delegated, model="sf-model"), cluster_id=cluster)


def test_model_service_connection_ready_requires_a_reachable_gateway(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="sprocean-min",
                    cluster_name="sprocean-min",
                    gateway_provider="envoy-ai-gateway",
                    gateway_name="lens-inference-gateway",
                    gateway_address=None,
                    gateway_node_address="10.239.11.206",
                    gateway_port=31871,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
            ]
        )

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(
        router_module._gateway_ops,
        "_probe_gateway_http",
        AsyncMock(return_value=(False, None)),
    )
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("sprocean-min"))))
    entry = conn["clusters"][0]
    assert entry["baseUrl"] == "http://10.239.11.206:31871/v1"
    assert entry["ready"] is False


def test_model_service_connection_skips_probe_when_gateway_not_ready(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="stopped",
                    cluster_name="Stopped",
                    gateway_provider="envoy-ai-gateway",
                    gateway_name="lens-inference-gateway",
                    gateway_address=None,
                    gateway_node_address="10.239.11.206",
                    gateway_port=31871,
                    gateway_ready=False,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
            ]
        )

    probe = AsyncMock(side_effect=AssertionError("unready cluster must not be probed"))
    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(router_module._gateway_ops, "_probe_gateway_http", probe)
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("stopped"))))
    entry = conn["clusters"][0]
    assert entry["baseUrl"] == "http://10.239.11.206:31871/v1"
    assert entry["ready"] is False
    probe.assert_not_awaited()


def test_model_service_connection_probes_clusters_concurrently(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id=cluster_id,
                    cluster_name=cluster_id,
                    gateway_provider="envoy-ai-gateway",
                    gateway_name="lens-inference-gateway",
                    gateway_address=None,
                    gateway_node_address=f"10.239.11.{index}",
                    gateway_port=31871,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
                for index, cluster_id in enumerate(("cluster-a", "cluster-b"), start=1)
            ]
        )

    started = 0
    both_started = asyncio.Event()

    async def probe(_url, **_kwargs):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return (True, 200)

    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(router_module._gateway_ops, "_probe_gateway_http", probe)
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    principal = _cluster_principal("cluster-a")
    monkeypatch.setattr(router_module, "visible_cluster_ids", lambda _principal: None)
    conn = asyncio.run(router_module.model_service_connection(_fake_request(principal)))
    assert [entry["clusterId"] for entry in conn["clusters"]] == ["cluster-a", "cluster-b"]
    assert all(entry["ready"] is True for entry in conn["clusters"])


def test_model_service_connection_not_ready_without_a_known_serving_port(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    async def fake_status():
        return GatewayStatus(
            clusters=[
                GatewayStatusCluster(
                    cluster_id="pre-handoff",
                    cluster_name="Pre-handoff",
                    gateway_provider="envoy-ai-gateway",
                    gateway_name="lens-inference-gateway",
                    gateway_address="10.112.228.229",
                    gateway_node_address=None,
                    gateway_port=None,
                    gateway_public_url=None,
                    gateway_ready=True,
                    reconcile_status="synced",
                    access_mode="non_admin",
                )
            ]
        )

    kubeconfig = "apiVersion: v1\nkind: Config\nclusters: [{name: c, cluster: {server: https://10.112.228.229:6443}}]\n"
    from llm_d_lens.model_service import gateway_ops as gateway_ops_module

    monkeypatch.setattr(gateway_ops_module, "read_kubeconfig", lambda _cid: kubeconfig)
    probe = AsyncMock(side_effect=AssertionError("portless address must not be probed as ready"))
    monkeypatch.setattr(router_module._gateway_ops, "status", fake_status)
    monkeypatch.setattr(router_module._gateway_ops, "_probe_gateway_http", probe)
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("pre-handoff"))))
    entry = conn["clusters"][0]
    assert entry["baseUrl"] == ""
    assert entry["ready"] is False
    assert entry["port"] is None
    probe.assert_not_awaited()


def test_model_service_connection_keeps_the_api_server_host_nodeport_candidate(monkeypatch):
    import asyncio

    from llm_d_lens.model_service import gateway_ops as gateway_ops_module
    from llm_d_lens.model_service import router as router_module
    from llm_d_lens.model_service.gateway_contracts import GatewayStatus, GatewayStatusCluster

    def status(port):
        async def fake_status():
            return GatewayStatus(
                clusters=[
                    GatewayStatusCluster(
                        cluster_id="api-host",
                        cluster_name="API host",
                        gateway_provider="envoy-ai-gateway",
                        gateway_name="lens-inference-gateway",
                        gateway_address="10.112.228.229",
                        gateway_node_address=None,
                        gateway_port=port,
                        gateway_public_url=None,
                        gateway_ready=True,
                        reconcile_status="synced",
                        access_mode="non_admin",
                    )
                ]
            )

        return fake_status

    kubeconfig = "apiVersion: v1\nkind: Config\nclusters: [{name: c, cluster: {server: https://10.112.228.229:6443}}]\n"
    monkeypatch.setattr(gateway_ops_module, "read_kubeconfig", lambda _cid: kubeconfig)
    monkeypatch.setattr(
        router_module._gateway_ops,
        "_probe_gateway_http",
        AsyncMock(return_value=(True, 200)),
    )
    monkeypatch.delenv("LENS_MODEL_GATEWAY_PUBLIC_URL", raising=False)
    monkeypatch.delenv("LENS_PUBLIC_HOST", raising=False)

    # A discovered NodePort with an explicit port is retained even when its node
    # is the API-server host.
    monkeypatch.setattr(router_module._gateway_ops, "status", status(32317))
    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("api-host"))))
    entry = conn["clusters"][0]
    assert entry["baseUrl"] == "http://10.112.228.229:32317/v1"
    assert entry["ready"] is True

    # Without a port, the bare unconfigured API-host address is still dropped.
    monkeypatch.setattr(router_module._gateway_ops, "status", status(None))
    conn = asyncio.run(router_module.model_service_connection(_fake_request(_cluster_principal("api-host"))))
    entry = conn["clusters"][0]
    assert entry["baseUrl"] == ""
    assert entry["ready"] is False
