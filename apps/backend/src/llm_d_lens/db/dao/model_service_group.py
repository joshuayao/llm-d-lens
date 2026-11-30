"""DAO for model-service routing groups.

Design reference: docs/design/model-service-design.md#6-domain-model
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import and_, select, union_all

from llm_d_lens.db.dao.base import BaseDao, invalidate_model_authz_cache
from llm_d_lens.db.models.group import GroupRoleBindingRow, UserGroupRow
from llm_d_lens.db.models.model_access_token import ModelAccessTokenRow
from llm_d_lens.db.models.model_service_group import ModelServiceGroupRow
from llm_d_lens.db.models.model_service_member import ModelServiceMemberRow
from llm_d_lens.db.models.role import RolePermissionRow, RoleRow, UserRoleBindingRow
from llm_d_lens.db.models.user import UserRow
from llm_d_lens.model_service.contracts import (
    AuthzCandidateGroup,
    AuthzCandidateMember,
    AuthzLoadResult,
    AuthzPrincipalBindingRow,
    AuthzTokenUserSnapshot,
    ModelServiceGroup,
    ModelServiceMember,
    utcnow,
)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class ModelServiceGroupDaoError(Exception):
    """Raised for group-repository failures that aren't already a domain error."""


class ModelServiceGroupDao(BaseDao):
    def create(self, group: ModelServiceGroup, *, member: ModelServiceMember | None = None) -> ModelServiceGroup:
        """Insert a group and optional initial member in one transaction."""
        if member is not None and (member.group_id != group.id or member.cluster_id != group.cluster_id):
            raise ModelServiceGroupDaoError("initial member must belong to the new group and its cluster")
        with self._transaction() as session:
            if session.get(ModelServiceGroupRow, group.id) is not None:
                raise ModelServiceGroupDaoError(f"group already exists: {group.id}")
            # One model service per public name per cluster; a service is scoped
            # to its own cluster and only serves providers from that cluster.
            stmt = select(ModelServiceGroupRow).where(
                ModelServiceGroupRow.name == group.name,
                ModelServiceGroupRow.cluster_id == group.cluster_id,
            )
            existing = session.scalars(stmt).first()
            if existing is not None:
                raise ModelServiceGroupDaoError(
                    f"model service name already in use in cluster {group.cluster_id}: {group.name}"
                )
            row = ModelServiceGroupRow.from_dto(group)
            session.add(row)
            session.flush()
            if member is not None:
                session.add(ModelServiceMemberRow.from_dto(member))
                session.flush()
            created = row.to_dto()
        invalidate_model_authz_cache()
        return created

    def get(self, group_id: str) -> ModelServiceGroup | None:
        with self._read_only() as session:
            row = session.get(ModelServiceGroupRow, group_id)
            return row.to_dto() if row else None

    def get_by_name(self, name: str) -> ModelServiceGroup | None:
        with self._read_only() as session:
            stmt = select(ModelServiceGroupRow).where(ModelServiceGroupRow.name == name)
            row = session.scalars(stmt).first()
            return row.to_dto() if row else None

    def list_active_by_name(self, name: str, *, cluster_id: str | None = None) -> list[ModelServiceGroup]:
        with self._read_only() as session:
            stmt = select(ModelServiceGroupRow).where(
                ModelServiceGroupRow.name == name,
                ModelServiceGroupRow.status == "active",
            )
            if cluster_id is not None:
                stmt = stmt.where(ModelServiceGroupRow.cluster_id == cluster_id)
            stmt = stmt.order_by(ModelServiceGroupRow.created_at, ModelServiceGroupRow.id)
            return [row.to_dto() for row in session.scalars(stmt)]

    def list(self) -> list[ModelServiceGroup]:
        with self._read_only() as session:
            stmt = select(ModelServiceGroupRow).order_by(ModelServiceGroupRow.created_at, ModelServiceGroupRow.id)
            return [row.to_dto() for row in session.scalars(stmt)]

    def save(self, group: ModelServiceGroup) -> ModelServiceGroup:
        with self._transaction() as session:
            row = session.get(ModelServiceGroupRow, group.id)
            if row is None:
                raise ModelServiceGroupDaoError(f"group not found: {group.id}")
            row.sync_from_dto(group)
            session.flush()
            saved = row.to_dto()
        invalidate_model_authz_cache()
        return saved

    def delete(self, group_id: str) -> None:
        deleted = False
        with self._transaction() as session:
            row = session.scalar(
                select(ModelServiceGroupRow).where(ModelServiceGroupRow.id == group_id).with_for_update()
            )
            if row is not None:
                if session.scalar(select(ModelServiceMemberRow.id).where(ModelServiceMemberRow.group_id == group_id)):
                    raise ModelServiceGroupDaoError("remove every provider from the model before removing it")
                session.delete(row)
                deleted = True
        if deleted:
            invalidate_model_authz_cache()

    def load_authz_snapshot(
        self,
        *,
        token_hash: str | None = None,
        token_id: str | None = None,
        expected_user_id: str | None = None,
        model_name: str,
        cluster_id: str | None = None,
        now: datetime | None = None,
        include_rbac: bool = True,
    ) -> AuthzLoadResult:
        """Load token/user, active group+member candidates, and RBAC grants in <=4 Core SQL queries."""
        if token_hash is None and token_id is None:
            return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})
        current = _as_utc(now) or utcnow()
        with self._read_only() as session:
            # Query 1: Token + User LEFT JOIN
            token_stmt = (
                select(
                    ModelAccessTokenRow.id,
                    ModelAccessTokenRow.user_id,
                    ModelAccessTokenRow.status,
                    ModelAccessTokenRow.expires_at,
                    ModelAccessTokenRow.last_used_at,
                    ModelAccessTokenRow.last_used_ip,
                    UserRow.id.label("matched_user_id"),
                    UserRow.username,
                    UserRow.status.label("user_status"),
                    UserRow.principal_version,
                    UserRow.must_change_password,
                )
                .select_from(ModelAccessTokenRow)
                .outerjoin(UserRow, UserRow.id == ModelAccessTokenRow.user_id)
            )
            if token_hash is not None:
                token_stmt = token_stmt.where(ModelAccessTokenRow.token_hash == token_hash)
            else:
                token_stmt = token_stmt.where(ModelAccessTokenRow.id == token_id)
            row1 = session.execute(token_stmt).first()
            if row1 is None:
                return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})
            (
                tid,
                uid,
                tok_status,
                tok_expires_at,
                last_used_at,
                last_used_ip,
                matched_user_id,
                username,
                user_status,
                principal_version,
                must_change_password,
            ) = row1
            if tok_status != "active":
                return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})
            if expected_user_id is not None and uid != expected_user_id:
                return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})
            tok_exp_utc = _as_utc(tok_expires_at)
            if tok_exp_utc is not None and current >= tok_exp_utc:
                return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})
            if matched_user_id is None or username is None or user_status != "active":
                return AuthzLoadResult(token_user=None, groups=(), bindings=(), role_permissions={})

            token_user = AuthzTokenUserSnapshot(
                token_id=tid,
                user_id=uid,
                token_status=tok_status,
                token_expires_at=tok_exp_utc,
                last_used_at=_as_utc(last_used_at),
                last_used_ip=last_used_ip,
                username=username,
                user_status=user_status,
                principal_version=principal_version,
                must_change_password=bool(must_change_password),
            )
            if len(model_name) > 100:
                return AuthzLoadResult(token_user=token_user, groups=(), bindings=(), role_permissions={})

            # Query 2: Active Groups + Active Positive-Weight Members JOIN
            gm_stmt = (
                select(
                    ModelServiceGroupRow.id,
                    ModelServiceGroupRow.name,
                    ModelServiceGroupRow.model_ref,
                    ModelServiceGroupRow.selection_policy,
                    ModelServiceGroupRow.cluster_id,
                    ModelServiceMemberRow.id.label("member_id"),
                    ModelServiceMemberRow.execution_id,
                    ModelServiceMemberRow.cluster_id.label("member_cluster_id"),
                    ModelServiceMemberRow.target_namespace,
                    ModelServiceMemberRow.target_service,
                    ModelServiceMemberRow.target_port,
                    ModelServiceMemberRow.endpoint_kind,
                    ModelServiceMemberRow.weight,
                )
                .select_from(ModelServiceGroupRow)
                .join(
                    ModelServiceMemberRow,
                    and_(
                        ModelServiceMemberRow.group_id == ModelServiceGroupRow.id,
                        ModelServiceMemberRow.cluster_id == ModelServiceGroupRow.cluster_id,
                        ModelServiceMemberRow.status == "active",
                        ModelServiceMemberRow.weight > 0,
                    ),
                )
                .where(
                    ModelServiceGroupRow.name == model_name,
                    ModelServiceGroupRow.status == "active",
                )
            )
            if cluster_id is not None:
                gm_stmt = gm_stmt.where(ModelServiceGroupRow.cluster_id == cluster_id)
            gm_stmt = gm_stmt.order_by(
                ModelServiceGroupRow.created_at,
                ModelServiceGroupRow.id,
                ModelServiceMemberRow.id,
            )
            gm_rows = session.execute(gm_stmt).all()
            if not gm_rows:
                return AuthzLoadResult(token_user=token_user, groups=(), bindings=(), role_permissions={})

            groups_map: dict[str, tuple[str, str, str, str | None, list[AuthzCandidateMember]]] = {}
            for row in gm_rows:
                (
                    gid,
                    gname,
                    model_ref,
                    policy,
                    g_cluster_id,
                    mid,
                    exec_id,
                    m_cluster_id,
                    ns,
                    svc,
                    port,
                    ep_kind,
                    weight,
                ) = row
                entry = groups_map.get(gid)
                if entry is None:
                    entry = (gname, model_ref, policy, g_cluster_id, [])
                    groups_map[gid] = entry
                entry[4].append(
                    AuthzCandidateMember(
                        id=mid,
                        group_id=gid,
                        execution_id=exec_id,
                        cluster_id=m_cluster_id,
                        target_namespace=ns,
                        target_service=svc,
                        target_port=port,
                        endpoint_kind=ep_kind,
                        weight=weight,
                    )
                )
            groups = tuple(
                AuthzCandidateGroup(
                    id=gid,
                    name=gname,
                    model_ref=model_ref,
                    selection_policy=policy,  # type: ignore[arg-type]
                    cluster_id=g_cluster_id,
                    members=tuple(members),
                )
                for gid, (gname, model_ref, policy, g_cluster_id, members) in groups_map.items()
            )
            if not include_rbac:
                return AuthzLoadResult(token_user=token_user, groups=groups, bindings=(), role_permissions={})

            # Query 3: Effective User + Group Role Bindings + Role Names (UNION ALL)
            user_bindings_stmt = (
                select(
                    UserRoleBindingRow.role_id,
                    RoleRow.name.label("role_name"),
                    UserRoleBindingRow.scope_type,
                    UserRoleBindingRow.scope_cluster_id,
                    UserRoleBindingRow.scope_resource_type,
                    UserRoleBindingRow.scope_resource_id,
                )
                .select_from(UserRoleBindingRow)
                .outerjoin(RoleRow, RoleRow.id == UserRoleBindingRow.role_id)
                .where(UserRoleBindingRow.user_id == token_user.user_id)
            )
            group_bindings_stmt = (
                select(
                    GroupRoleBindingRow.role_id,
                    RoleRow.name.label("role_name"),
                    GroupRoleBindingRow.scope_type,
                    GroupRoleBindingRow.scope_cluster_id,
                    GroupRoleBindingRow.scope_resource_type,
                    GroupRoleBindingRow.scope_resource_id,
                )
                .select_from(UserGroupRow)
                .join(GroupRoleBindingRow, GroupRoleBindingRow.group_id == UserGroupRow.group_id)
                .outerjoin(RoleRow, RoleRow.id == GroupRoleBindingRow.role_id)
                .where(UserGroupRow.user_id == token_user.user_id)
            )
            binding_rows = session.execute(union_all(user_bindings_stmt, group_bindings_stmt)).all()
            if not binding_rows:
                return AuthzLoadResult(token_user=token_user, groups=groups, bindings=(), role_permissions={})

            bindings = tuple(
                AuthzPrincipalBindingRow(
                    role_id=role_id,
                    role_name=role_name,
                    scope_type=scope_type,
                    scope_cluster_id=scope_cluster_id,
                    scope_resource_type=scope_resource_type,
                    scope_resource_id=scope_resource_id,
                )
                for (
                    role_id,
                    role_name,
                    scope_type,
                    scope_cluster_id,
                    scope_resource_type,
                    scope_resource_id,
                ) in binding_rows
            )

            # Query 4: Role Permissions
            role_ids = list({b.role_id for b in bindings})
            role_perms_map: dict[str, set[str]] = {rid: set() for rid in role_ids}
            perm_stmt = select(RolePermissionRow.role_id, RolePermissionRow.permission).where(
                RolePermissionRow.role_id.in_(role_ids)
            )
            for rid, perm in session.execute(perm_stmt):
                role_perms_map.setdefault(rid, set()).add(perm)
            role_permissions = {rid: frozenset(perms) for rid, perms in role_perms_map.items()}
            return AuthzLoadResult(
                token_user=token_user,
                groups=groups,
                bindings=bindings,
                role_permissions=role_permissions,
            )
