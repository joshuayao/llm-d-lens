"""DAO-layer tests for the auth tables (design section 4)."""

from __future__ import annotations

from datetime import timedelta

from llm_d_lens.auth.records import (
    AuditLogRecord,
    GroupRecord,
    GroupRoleBindingRecord,
    IdentityGroupMappingRecord,
    IdentityProviderRecord,
    RoleRecord,
    SessionRecord,
    UserGroupRecord,
    UserRecord,
    UserRoleBindingRecord,
    utcnow,
)
from llm_d_lens.db.dao.audit_log import AuditLogDao
from llm_d_lens.db.dao.cluster import ClusterDao
from llm_d_lens.db.dao.group import GroupDao, GroupRoleBindingDao, UserGroupDao
from llm_d_lens.db.dao.identity_provider import IdentityGroupMappingDao, IdentityProviderDao
from llm_d_lens.db.dao.role import RoleDao, RolePermissionDao, UserRoleBindingDao
from llm_d_lens.db.dao.session import SessionDao
from llm_d_lens.db.dao.user import UserDao


def _cluster() -> str:
    return ClusterDao().create("auth-test", "", "apiVersion: v1\nkind: Config").id


def test_user_crud_and_case_insensitive_lookup():
    dao = UserDao()
    user = dao.create(UserRecord(username="Alice", display_name="Alice A"))
    assert dao.get(user.id).username == "Alice"
    assert dao.get_by_username("alice").id == user.id
    assert dao.get_by_username("missing") is None

    user.display_name = "Alice B"
    user.status = "disabled"
    saved = dao.save(user)
    assert saved.display_name == "Alice B"
    assert [u.id for u in dao.list(status="disabled")] == [user.id]
    assert [u.id for u in dao.list(query="alice")] == [user.id]

    dao.bump_principal_version(user.id)
    assert dao.get(user.id).principal_version == user.principal_version + 1

    dao.delete(user.id)
    assert dao.get(user.id) is None


def test_user_external_lookup_and_login_mark():
    dao = UserDao()
    dao.create(UserRecord(username="bob", auth_source="ldap", provider_id=None, external_id="uid=bob,dc=x"))
    found = dao.get_by_username("bob")
    # provider_id is null here; lookup by external needs a real provider, so create one.
    assert found.external_id == "uid=bob,dc=x"
    dao.mark_login(found.id)
    reloaded = dao.get(found.id)
    assert reloaded.last_login_at is not None
    assert reloaded.failed_login_count == 0


def test_roles_permissions_and_user_bindings():
    roles = RoleDao()
    role = roles.create(RoleRecord(name="custom-reviewer", description="review"))
    assert roles.get_by_name("CUSTOM-REVIEWER").id == role.id

    permissions = RolePermissionDao()
    permissions.set_for_role(role.id, {"deployment:run:read", "model-service:group:share"})
    assert {p.permission for p in permissions.list_for_role(role.id)} == {
        "deployment:run:read",
        "model-service:group:share",
    }
    permissions.set_for_role(role.id, {"deployment:run:read"})
    assert {p.permission for p in permissions.list_for_role(role.id)} == {"deployment:run:read"}
    assert permissions.permissions_for_roles([role.id])[role.id] == frozenset({"deployment:run:read"})

    user = UserDao().create(UserRecord(username="carol"))
    bindings = UserRoleBindingDao()
    cluster_id = _cluster()
    binding = bindings.create(
        UserRoleBindingRecord(user_id=user.id, role_id=role.id, scope_type="cluster", scope_cluster_id=cluster_id)
    )
    assert [b.id for b in bindings.list_for_user(user.id)] == [binding.id]
    bindings.delete(binding.id)
    assert bindings.list_for_user(user.id) == []


def test_groups_membership_and_bindings():
    groups = GroupDao()
    group = groups.create(GroupRecord(name="team-a"))
    assert groups.get_by_name("TEAM-A").id == group.id
    assert groups.get(group.id).authz_version == 1
    groups.bump_authz_version(group.id)
    assert groups.get(group.id).authz_version == 2

    user = UserDao().create(UserRecord(username="dave"))
    members = UserGroupDao()
    members.add(UserGroupRecord(user_id=user.id, group_id=group.id, source="manual"))
    assert [m.user_id for m in members.list_for_group(group.id)] == [user.id]
    members.remove(user.id, group.id)
    assert members.list_for_group(group.id) == []

    members.set_members(group.id, {user.id})
    assert {m.user_id for m in members.list_for_group(group.id)} == {user.id}

    role = RoleDao().create(RoleRecord(name="team-role"))
    bindings = GroupRoleBindingDao()
    cluster_id = _cluster()
    record = bindings.create(
        GroupRoleBindingRecord(group_id=group.id, role_id=role.id, scope_type="cluster", scope_cluster_id=cluster_id)
    )
    assert [b.id for b in bindings.list_for_group(group.id)] == [record.id]
    assert GroupRoleBindingDao().list_all()[0].id == record.id
    bindings.delete(record.id)


def test_sessions_lifecycle_and_sweep():
    user = UserDao().create(UserRecord(username="erin"))
    dao = SessionDao()
    now = utcnow()
    active = dao.create(
        SessionRecord(
            user_id=user.id,
            token_hash="a" * 64,
            created_at=now,
            last_seen_at=now,
            expires_at=now + timedelta(hours=12),
            idle_expires_at=now + timedelta(hours=8),
        )
    )
    assert dao.get_by_token_hash("a" * 64).id == active.id
    assert dao.count_active_for_user(user.id) == 1

    dao.touch(active.id, idle_expires_at=now + timedelta(hours=9), last_seen_at=now)
    assert dao.get(active.id).idle_expires_at > now

    dao.revoke(active.id)
    assert dao.list_for_user(user.id) == []
    assert len(dao.list_for_user(user.id, include_revoked=True)) == 1
    assert dao.list_all() == []
    assert [row.id for row in dao.list_all(include_revoked=True)] == [active.id]

    expired = dao.create(
        SessionRecord(
            user_id=user.id,
            token_hash="b" * 64,
            created_at=now,
            last_seen_at=now,
            expires_at=now - timedelta(minutes=1),
            idle_expires_at=now - timedelta(minutes=1),
        )
    )
    deleted = dao.sweep(now=now + timedelta(minutes=1), revoked_retention_seconds=0)
    assert deleted == 2
    assert dao.get(expired.id) is None


def test_session_per_user_cap():
    user = UserDao().create(UserRecord(username="frank"))
    dao = SessionDao()
    now = utcnow()
    for index in range(3):
        dao.create(
            SessionRecord(
                user_id=user.id,
                token_hash=f"{index:064d}",
                created_at=now + timedelta(seconds=index),
                last_seen_at=now,
                expires_at=now + timedelta(hours=12),
                idle_expires_at=now + timedelta(hours=8),
            )
        )
    dao.trim_user_sessions(user.id, max_keep=1)
    assert dao.count_active_for_user(user.id) == 1


def test_revoke_all_sessions():
    user = UserDao().create(UserRecord(username="gina"))
    dao = SessionDao()
    now = utcnow()
    for index in range(2):
        dao.create(
            SessionRecord(
                user_id=user.id,
                token_hash=f"{index:064d}",
                created_at=now,
                last_seen_at=now,
                expires_at=now + timedelta(hours=12),
                idle_expires_at=now + timedelta(hours=8),
            )
        )
    dao.revoke_user_sessions(user.id)
    assert dao.count_active_for_user(user.id) == 0


def test_identity_provider_and_mappings():
    providers = IdentityProviderDao()
    provider = providers.create(
        IdentityProviderRecord(type="ldap", name="corp-ldap", enabled=True, config={"server_url": "ldaps://x"})
    )
    assert providers.get_by_name("corp-ldap").id == provider.id
    assert [p.id for p in providers.list_enabled()] == [provider.id]

    provider.is_default = True
    assert providers.save(provider).is_default is True

    group = GroupDao().create(GroupRecord(name="ldap-team"))
    mappings = IdentityGroupMappingDao()
    mapping = mappings.create(
        IdentityGroupMappingRecord(provider_id=provider.id, external_group="cn=team", group_id=group.id)
    )
    assert [m.id for m in mappings.list_for_provider(provider.id)] == [mapping.id]
    mappings.delete(mapping.id)
    assert mappings.list_for_provider(provider.id) == []


def test_audit_log_append_list_and_retention():
    dao = AuditLogDao()
    now = utcnow()
    old = dao.append(
        AuditLogRecord(event_type="login", actor_username="u", created_at=now - timedelta(days=400), result="success")
    )
    dao.append(AuditLogRecord(event_type="mutation", actor_username="u", created_at=now, result="success"))
    assert len(dao.list(event_type="mutation")) == 1
    assert len(dao.list()) == 2

    deleted = dao.delete_before(dao.retention_cutoff(180))
    assert deleted == 1
    assert dao.list()[0].id != old.id


def test_audit_log_dao_append_clamps_all_string_columns_and_preserves_truncated_detail():
    from sqlalchemy import String

    from llm_d_lens.db.base import audit_string_column_limits
    from llm_d_lens.db.models.audit_log import AuditLogRow

    dao = AuditLogDao()
    expected_columns = {
        column.name: column.type.length
        for column in AuditLogRow.__table__.columns
        if isinstance(column.type, String) and column.type.length is not None
    }
    assert audit_string_column_limits() == expected_columns

    oversized = {name: f"{name}-" + ("x" * (length + 25)) for name, length in expected_columns.items()}
    oversized["actor_user_id"] = "external-idp-subject-" + ("z" * 30)
    saved = dao.append(
        AuditLogRecord(
            **oversized,
            detail={"password": "super-secret-value", "note": "kept"},
        )
    )

    for name, max_len in expected_columns.items():
        value = getattr(saved, name)
        if name == "actor_user_id":
            assert value is None
        else:
            assert isinstance(value, str)
            assert len(value) == max_len
            assert value == oversized[name][:max_len]
        assert saved.detail["truncatedFields"][name] == oversized[name]

    assert saved.detail["password"] == "[REDACTED]"  # noqa: S105
    assert saved.detail["note"] == "kept"

    # A valid <=36-char actor_user_id is preserved unchanged.
    actor = UserDao().create(UserRecord(username="valid-actor"))
    with_valid_actor = dao.append(
        AuditLogRecord(event_type="auth.valid", actor_user_id=actor.id, actor_username=actor.username)
    )
    assert with_valid_actor.actor_user_id == actor.id

    # When detail is None and truncation occurs, detail is initialized to hold truncatedFields.
    truncated_without_detail = dao.append(
        AuditLogRecord(
            event_type="auth.test",
            actor_username="alice",
            permission="p" * 150,
            detail=None,
        )
    )
    assert len(truncated_without_detail.permission) == 100
    assert truncated_without_detail.detail == {"truncatedFields": {"permission": "p" * 150}}

    # When detail is None and nothing is truncated, nullable columns stay None and detail stays None.
    clean = dao.append(AuditLogRecord(event_type="auth.clean", actor_username="bob", detail=None))
    assert clean.detail is None
    assert clean.permission is None
    assert clean.actor_user_id is None
    assert clean.target_name is None
    assert clean.user_agent is None


def test_automatic_orm_audit_before_flush_clamps_all_fields_and_preserves_target_and_user_agent():
    from llm_d_lens.auth.context import AuditContext, _audit_context
    from llm_d_lens.db.base import audit_string_column_limits

    limits = audit_string_column_limits()
    oversized_actor_user_id = "external-idp-subject-" + ("a" * 30)
    oversized_target_id = "grp-" + ("i" * (limits["target_id"] + 20))
    oversized_name = "team-" + ("n" * (limits["target_name"] + 40))
    oversized_ua = "Mozilla/5.0 " + ("u" * (limits["user_agent"] + 40))
    oversized_perm = " | ".join(
        [
            "model-service:gateway:reconcile",
            "model-service:gateway:manage",
            "model-service:member:manage",
            "model-service:group:manage",
            "model-service:group:toggle",
            "model-service:group:remove",
        ]
    )
    assert len(oversized_perm) == 179

    ctx = AuditContext(
        request_id="req-" + ("r" * 80),
        trace_id="trc-" + ("t" * 80),
        parent_request_id="prt-" + ("p" * 80),
        actor_user_id=oversized_actor_user_id,
        actor_username="actor-" + ("u" * 170),
        source="source-" + ("s" * 20),
        method="PATCH_LONG",
        path="/api/" + ("x" * 520),
        ip="127.0.0.1-" + ("0" * 70),
        user_agent=oversized_ua,
        permission=oversized_perm,
        event_type="evt-" + ("e" * 110),
        action="act-" + ("c" * 20),
        cluster_id="cls-" + ("k" * 40),
        required_permissions=tuple(oversized_perm.split(" | ")),
    )
    token = _audit_context.set(ctx)
    try:
        GroupDao().create(GroupRecord(id=oversized_target_id, name=oversized_name, description="desc"))
    finally:
        _audit_context.reset(token)

    rows = AuditLogDao().list(limit=10)
    assert len(rows) == 1
    row = rows[0]

    for col_name, max_len in limits.items():
        val = getattr(row, col_name)
        if col_name == "actor_user_id":
            assert val is None
        else:
            assert val is not None
            assert len(val) <= max_len

    assert len(row.permission) == 100
    assert len(row.target_name) == 256
    assert len(row.user_agent) == 512
    assert row.detail["truncatedFields"]["actor_user_id"] == oversized_actor_user_id
    assert row.detail["truncatedFields"]["permission"] == oversized_perm
    assert row.detail["truncatedFields"]["target_name"] == oversized_name
    assert row.detail["truncatedFields"]["target_id"] == oversized_target_id
    assert row.detail["truncatedFields"]["user_agent"] == oversized_ua
    assert row.detail["truncatedFields"]["path"] == ctx.path
    assert row.detail["truncatedFields"]["actor_username"] == ctx.actor_username
    assert row.detail["requiredPermissions"] == oversized_perm.split(" | ")


def test_read_only_scope_reuses_same_thread_session_isolates_threads_and_keeps_writes_independent():
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    from llm_d_lens.db.dao.base import BaseDao, read_only_scope
    from llm_d_lens.db.engine import get_session_factory

    dao = BaseDao()
    factory = get_session_factory()
    opened = 0

    def counting_factory():
        nonlocal opened
        opened += 1
        return factory()

    counting_dao = BaseDao(session_factory=counting_factory)

    with read_only_scope(counting_factory) as outer:
        with read_only_scope(counting_factory) as inner:
            assert inner is outer
        with counting_dao._read_only() as dao_session:
            assert dao_session is outer

        # A copied ContextVar on another thread must not share the parent thread's Session.
        ctx = contextvars.copy_context()

        def worker():
            with read_only_scope(counting_factory) as child, counting_dao._read_only() as child_dao:
                return child is outer, child is child_dao

        with ThreadPoolExecutor(max_workers=1) as pool:
            same_as_outer, same_inside_child = pool.submit(ctx.run, worker).result()
        assert same_as_outer is False
        assert same_inside_child is True

    assert opened == 2

    # Write transactions remain strictly independent of an active read_only_scope.
    with read_only_scope() as read_session:
        with dao._transaction() as write_session:
            assert write_session is not read_session
        created = UserDao().create(UserRecord(username="scope-writer"))
    assert UserDao().get(created.id) is not None


def test_closing_a_reader_session_does_not_roll_back_another_sessions_write():
    # Pins that each Session gets its own connection: a second Session opened
    # while a writer transaction is uncommitted must not see the uncommitted
    # row and closing it must not roll the writer's INSERT back. The TestClient
    # lifespan background tasks open such concurrent Sessions; a shared
    # StaticPool connection let one Session's ROLLBACK discard another
    # Session's flushed-but-uncommitted write.
    from sqlalchemy import select

    from llm_d_lens.db.engine import get_session_factory
    from llm_d_lens.db.models.role import RoleRow

    factory = get_session_factory()
    role_id = "concurrent-session-role"
    with factory() as writer:
        transaction = writer.begin()
        writer.add(RoleRow(id=role_id, name="Concurrent Session Role"))
        writer.flush()
        # The writer's INSERT is uncommitted on its connection.
        with factory() as reader:
            assert reader.scalar(select(RoleRow.id).where(RoleRow.id == role_id)) is None
        transaction.commit()
    with factory() as check:
        assert check.scalar(select(RoleRow.id).where(RoleRow.id == role_id)) == role_id


def test_batch_daos_and_indexed_model_service_group_lookup():
    groups = GroupDao()
    g1 = groups.create(GroupRecord(name="batch-g1"))
    g2 = groups.create(GroupRecord(name="batch-g2"))
    assert groups.list_by_ids([]) == []
    assert {g.id for g in groups.list_by_ids([g1.id, g2.id, g1.id])} == {g1.id, g2.id}

    roles = RoleDao()
    r1 = roles.create(RoleRecord(name="batch-r1"))
    r2 = roles.create(RoleRecord(name="batch-r2"))
    assert roles.list_by_ids([]) == []
    assert {r.id for r in roles.list_by_ids([r1.id, r2.id, r1.id])} == {r1.id, r2.id}

    bindings = GroupRoleBindingDao()
    assert bindings.list_for_groups([]) == []
    cluster_id = _cluster()
    b1 = bindings.create(
        GroupRoleBindingRecord(group_id=g1.id, role_id=r1.id, scope_type="cluster", scope_cluster_id=cluster_id)
    )
    b2 = bindings.create(
        GroupRoleBindingRecord(group_id=g2.id, role_id=r2.id, scope_type="cluster", scope_cluster_id=cluster_id)
    )
    assert [b.id for b in bindings.list_for_groups([g1.id, g2.id])] == [b1.id, b2.id]

    from llm_d_lens.db.dao.model_service_group import ModelServiceGroupDao
    from llm_d_lens.model_service.contracts import ModelServiceGroup

    msg_dao = ModelServiceGroupDao()
    active_a = msg_dao.create(
        ModelServiceGroup(name="shared-model", modelRef="Qwen/Qwen3", clusterId="c-a", status="active")
    )
    active_b = msg_dao.create(
        ModelServiceGroup(name="shared-model", modelRef="Qwen/Qwen3", clusterId="c-b", status="active")
    )
    msg_dao.create(
        ModelServiceGroup(name="shared-model", modelRef="Qwen/Qwen3", clusterId="c-disabled", status="disabled")
    )
    assert [g.id for g in msg_dao.list_active_by_name("shared-model")] == [active_a.id, active_b.id]
    assert [g.id for g in msg_dao.list_active_by_name("shared-model", cluster_id="c-b")] == [active_b.id]


def test_model_access_token_touch_is_atomic_preserves_ip_and_skips_audit():
    from llm_d_lens.auth.context import AuditContext, _audit_context
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.model_service.contracts import ModelAccessToken

    user = UserDao().create(UserRecord(username="token-touch-user"))
    dao = ModelAccessTokenDao()
    t1 = utcnow()
    active = dao.create(
        ModelAccessToken(userId=user.id, name="t1", tokenHash="h" * 64, tokenHint="1234", lastUsedIp="10.0.0.1")
    )
    revoked = dao.create(
        ModelAccessToken(
            userId=user.id,
            name="t2",
            tokenHash="j" * 64,
            tokenHint="5678",
            status="revoked",
            lastUsedIp="10.0.0.2",
        )
    )

    ctx = AuditContext(
        request_id="req-touch-audit",
        trace_id=None,
        actor_user_id=user.id,
        actor_username=user.username,
        source="api",
        method="POST",
        path="/api/v1/internal/model-gateway/authorize",
        ip="127.0.0.1",
        user_agent="pytest",
    )
    audit_token = _audit_context.set(ctx)
    try:
        # ip=None preserves existing last_used_ip and emits no audit row.
        dao.touch(active.id, when=t1, ip=None)
        reloaded = dao.get(active.id)
        assert reloaded is not None
        assert reloaded.last_used_at is not None
        assert reloaded.last_used_ip == "10.0.0.1"

        # Non-empty ip updates last_used_ip.
        t2 = t1 + timedelta(minutes=2)
        dao.touch(active.id, when=t2, ip="10.0.0.9")
        reloaded2 = dao.get(active.id)
        assert reloaded2 is not None
        assert reloaded2.last_used_ip == "10.0.0.9"

        # Revoked token is untouched.
        dao.touch(revoked.id, when=t2, ip="10.0.0.9")
        reloaded_revoked = dao.get(revoked.id)
        assert reloaded_revoked is not None
        assert reloaded_revoked.last_used_at is None
        assert reloaded_revoked.last_used_ip == "10.0.0.2"
    finally:
        _audit_context.reset(audit_token)

    assert AuditLogDao().list(request_id="req-touch-audit") == []


def test_model_service_group_load_authz_snapshot_and_epoch_hooks():
    from sqlalchemy import event

    from llm_d_lens.db.dao.base import (
        model_authz_epoch,
        token_touch_reset_epoch,
    )
    from llm_d_lens.db.dao.model_access_token import ModelAccessTokenDao
    from llm_d_lens.db.dao.model_service_group import ModelServiceGroupDao
    from llm_d_lens.db.dao.model_service_member import ModelServiceMemberDao
    from llm_d_lens.db.engine import get_engine, reset_engine_for_testing
    from llm_d_lens.model_service.contracts import ModelAccessToken, ModelServiceGroup, ModelServiceMember

    engine = get_engine()
    sql_statements: list[str] = []

    def _before_exec(_conn, _cursor, statement, _parameters, _context, _executemany):
        sql_statements.append(statement)

    cluster_id = _cluster()
    user_dao = UserDao()
    group_dao = GroupDao()
    user_group_dao = UserGroupDao()
    group_binding_dao = GroupRoleBindingDao()
    role_dao = RoleDao()
    perm_dao = RolePermissionDao()
    user_binding_dao = UserRoleBindingDao()
    token_dao = ModelAccessTokenDao()
    msg_dao = ModelServiceGroupDao()
    msm_dao = ModelServiceMemberDao()

    def _assert_bumps(fn):
        before = model_authz_epoch()
        result = fn()
        assert model_authz_epoch() > before
        return result

    def _assert_no_bump(fn):
        before = model_authz_epoch()
        result = fn()
        assert model_authz_epoch() == before
        return result

    user = _assert_bumps(lambda: user_dao.create(UserRecord(username="snap-user")))
    user.display_name = "Snap Updated"
    user = _assert_bumps(lambda: user_dao.save(user))
    _assert_bumps(lambda: user_dao.bump_principal_version(user.id))
    _assert_no_bump(lambda: user_dao.mark_login(user.id))

    role1 = _assert_bumps(lambda: role_dao.create(RoleRecord(name="snap-role-1")))
    role1.description = "updated"
    role1 = _assert_bumps(lambda: role_dao.save(role1))
    _assert_bumps(lambda: perm_dao.set_for_role(role1.id, {"model-service:inference:use"}))

    role2 = _assert_bumps(lambda: role_dao.create(RoleRecord(name="snap-role-2")))
    _assert_bumps(lambda: perm_dao.set_for_role(role2.id, {"model-service:inference:use"}))

    auth_group = _assert_bumps(lambda: group_dao.create(GroupRecord(name="snap-auth-group")))
    auth_group.description = "updated"
    auth_group = _assert_bumps(lambda: group_dao.save(auth_group))
    _assert_bumps(lambda: group_dao.bump_authz_version(auth_group.id))
    _assert_bumps(lambda: user_group_dao.add(UserGroupRecord(user_id=user.id, group_id=auth_group.id)))

    gb = _assert_bumps(
        lambda: group_binding_dao.create(
            GroupRoleBindingRecord(
                group_id=auth_group.id,
                role_id=role1.id,
                scope_type="cluster",
                scope_cluster_id=cluster_id,
            )
        )
    )

    msg = _assert_bumps(
        lambda: msg_dao.create(
            ModelServiceGroup(name="snap-model", modelRef="Qwen/Snap", clusterId=cluster_id, status="active")
        )
    )
    msg.description = "updated"
    msg = _assert_bumps(lambda: msg_dao.save(msg))

    ub = _assert_bumps(
        lambda: user_binding_dao.create(
            UserRoleBindingRecord(
                user_id=user.id,
                role_id=role2.id,
                scope_type="resource",
                scope_cluster_id=cluster_id,
                scope_resource_type="model_service_group",
                scope_resource_id=msg.id,
            )
        )
    )

    m_active = _assert_bumps(
        lambda: msm_dao.create(
            ModelServiceMember(
                group_id=msg.id,
                execution_id="exec-snap-1",
                cluster_id=cluster_id,
                target_namespace="ns",
                target_service="svc-1",
                target_port=8000,
                endpoint_kind="llm-d-epp",
                status="active",
                weight=2,
            )
        )
    )
    _assert_bumps(
        lambda: msm_dao.create(
            ModelServiceMember(
                group_id=msg.id,
                execution_id="exec-snap-disabled",
                cluster_id=cluster_id,
                target_namespace="ns",
                target_service="svc-2",
                target_port=8000,
                endpoint_kind="llm-d-epp",
                status="disabled",
                weight=1,
            )
        )
    )
    _assert_bumps(
        lambda: msm_dao.create(
            ModelServiceMember(
                group_id=msg.id,
                execution_id="exec-snap-zero",
                cluster_id=cluster_id,
                target_namespace="ns",
                target_service="svc-3",
                target_port=8000,
                endpoint_kind="llm-d-epp",
                status="active",
                weight=0,
            )
        )
    )

    tok = _assert_bumps(
        lambda: token_dao.create(
            ModelAccessToken(userId=user.id, name="snap-tok", tokenHash="s" * 64, tokenHint="ssss")
        )
    )
    expired_tok = _assert_bumps(
        lambda: token_dao.create(
            ModelAccessToken(
                userId=user.id,
                name="expired-tok",
                tokenHash="e" * 64,
                tokenHint="eeee",
                expiresAt=utcnow() - timedelta(seconds=10),
            )
        )
    )

    # Collapsed snapshot query verification (<=4 queries on hit, 1 on expired, 2 on missing model)
    event.listen(engine, "before_cursor_execute", _before_exec)
    try:
        sql_statements.clear()
        snap = msg_dao.load_authz_snapshot(token_hash="s" * 64, model_name="snap-model", cluster_id=cluster_id)
        assert len(sql_statements) <= 4
        assert snap.token_user is not None
        assert snap.token_user.token_id == tok.id
        assert snap.token_user.user_id == user.id
        assert len(snap.groups) == 1
        assert [m.id for m in snap.groups[0].members] == [m_active.id]
        assert {b.role_id for b in snap.bindings} == {role1.id, role2.id}
        assert snap.role_permissions[role1.id] == frozenset({"model-service:inference:use"})

        # Expired token short-circuits in 1 SQL query.
        sql_statements.clear()
        expired_snap = msg_dao.load_authz_snapshot(token_hash="e" * 64, model_name="snap-model", cluster_id=cluster_id)
        assert len(sql_statements) == 1
        assert expired_snap.token_user is None

        # Active token + missing model returns token_user with empty groups in 2 SQL queries.
        sql_statements.clear()
        missing_snap = msg_dao.load_authz_snapshot(token_hash="s" * 64, model_name="nonexistent", cluster_id=cluster_id)
        assert len(sql_statements) == 2
        assert missing_snap.token_user is not None
        assert missing_snap.groups == ()
    finally:
        event.remove(engine, "before_cursor_execute", _before_exec)

    # touch(..., invalidate_touch_cache=True) bumps only touch epoch; False bumps neither.
    authz_before = model_authz_epoch()
    touch_before = token_touch_reset_epoch()
    token_dao.touch(tok.id, when=utcnow(), ip="1.2.3.4", invalidate_touch_cache=False)
    assert model_authz_epoch() == authz_before
    assert token_touch_reset_epoch() == touch_before

    token_dao.touch(tok.id, when=utcnow(), ip="1.2.3.4")
    assert model_authz_epoch() == authz_before
    assert token_touch_reset_epoch() == touch_before + 1

    # save_health: no bump when status unchanged; bumps on active <-> unhealthy flip.
    m_active.last_health_at = utcnow()
    _assert_no_bump(lambda: msm_dao.save_health(m_active))
    m_active.status = "unhealthy"
    _assert_bumps(lambda: msm_dao.save_health(m_active))
    m_active.status = "active"
    _assert_bumps(lambda: msm_dao.save_health(m_active))

    # Remaining DAO mutations bump model_authz_epoch.
    m_active.health_json = {"ok": True}
    _assert_bumps(lambda: msm_dao.save(m_active))
    _assert_bumps(
        lambda: msm_dao.save_traffic(
            msg.id,
            [
                m.model_copy(update={"weight": 3 if m.id == m_active.id else m.weight})
                for m in msm_dao.list_by_group(msg.id)
            ],
            {m.execution_id: m.weight for m in msm_dao.list_by_group(msg.id)},
        )
    )
    _assert_bumps(
        lambda: msm_dao.set_group_status(
            msg.id,
            "disabled",
            {m.id: m.status for m in msm_dao.list_by_group(msg.id)},
        )
    )
    for m in msm_dao.list_by_group(msg.id):
        _assert_bumps(lambda mid=m.id: msm_dao.delete(mid))
    _assert_bumps(lambda: msg_dao.delete(msg.id))

    tok.name = "renamed"
    tok = _assert_bumps(lambda: token_dao.save(tok))
    _assert_bumps(lambda: token_dao.delete(tok.id))
    _assert_bumps(lambda: token_dao.delete(expired_tok.id))

    _assert_bumps(lambda: user_binding_dao.delete(ub.id))
    _assert_bumps(lambda: group_binding_dao.delete(gb.id))
    _assert_bumps(lambda: user_group_dao.remove(user.id, auth_group.id))
    _assert_bumps(lambda: user_group_dao.set_members(auth_group.id, {user.id}))
    _assert_bumps(lambda: group_dao.delete(auth_group.id))
    _assert_bumps(lambda: role_dao.delete(role1.id))
    _assert_bumps(lambda: role_dao.delete(role2.id))
    _assert_bumps(lambda: user_dao.delete(user.id))

    # ClusterDao.delete bumps only when deleted=True.
    assert _assert_no_bump(lambda: ClusterDao().delete("nonexistent-cluster")) is False
    assert _assert_bumps(lambda: ClusterDao().delete(cluster_id)) is True

    # reset_engine_for_testing bumps both epochs.
    a_before = model_authz_epoch()
    t_before = token_touch_reset_epoch()
    reset_engine_for_testing(engine)
    assert model_authz_epoch() > a_before
    assert token_touch_reset_epoch() > t_before
