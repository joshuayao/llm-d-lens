"""FastAPI request-context middleware and route-permission dependency.

Node is the primary enforcement point; this is the Python-side defense in
depth (design sections 8.2/8.3). Middleware only resolves a principal (never
raises); the dependency makes the allow/deny decision for the matched route.
"""

from __future__ import annotations

import asyncio
import contextvars
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_d_lens.auth.contracts import Principal, RoleBinding, ScopeType
from llm_d_lens.auth.permissions import ALL_PERMISSIONS
from llm_d_lens.auth.policy import authorize
from llm_d_lens.auth.routes import resolve_route_permission, route_requires_login_session
from llm_d_lens.auth.security import verify_internal
from llm_d_lens.auth.service import default_service
from llm_d_lens.auth.settings import get_settings
from llm_d_lens.core.exceptions import (
    DomainError,
    ForbiddenError,
    PasswordChangeRequiredError,
    UnauthenticatedError,
)

SESSION_COOKIE = "prism_session"
CSRF_COOKIE = "prism_csrf"
CSRF_HEADER = "x-prism-csrf"
_EXT_AUTHZ_PATH_PREFIX = "/api/v1/internal/model-gateway/authorize"
_MODEL_TOKEN_PREFIXES = ("lens-mk-", "lens-mkrd1.")  # noqa: S105 - public token prefixes, not secrets


def _is_model_token(token: str) -> bool:
    return token.startswith(_MODEL_TOKEN_PREFIXES)


def is_ext_authz_path(path: str, raw_path: bytes | None = None, *, root_path: str | bytes = "") -> bool:
    """Return True only for canonical Envoy ext_authz paths, failing closed on traversal/encoding tricks."""
    if bool(root_path):
        return False
    if not path or "\x00" in path or "\\" in path or ".." in path.split("/"):
        return False
    if raw_path is not None:
        lowered = raw_path.lower()
        if (
            b"\x00" in raw_path
            or b".." in raw_path
            or b"\\" in raw_path
            or b"%2e" in lowered
            or b"%5c" in lowered
            or b"%00" in lowered
        ):
            return False
    return path == _EXT_AUTHZ_PATH_PREFIX or path.startswith(_EXT_AUTHZ_PATH_PREFIX + "/")


_is_ext_authz_path = is_ext_authz_path


@dataclass
class AuditContext:
    request_id: str
    trace_id: str | None
    actor_user_id: str | None
    actor_username: str
    source: str
    method: str | None
    path: str | None
    ip: str | None
    user_agent: str | None
    permission: str | None = None
    parent_request_id: str | None = None
    event_type: str | None = None
    action: str | None = None
    cluster_id: str | None = None
    summary: str | None = None
    required_permissions: tuple[str, ...] | None = None


_audit_context: contextvars.ContextVar[AuditContext | None] = contextvars.ContextVar("lens_audit_context", default=None)


def current_audit_context() -> AuditContext | None:
    return _audit_context.get()


def set_audit_event(event_type: str, *, action: str | None = None) -> None:
    context = current_audit_context()
    if context is not None:
        context.event_type = event_type
        if action is not None:
            context.action = action


def set_audit_cluster(cluster_id: str | None) -> None:
    context = current_audit_context()
    if context is not None:
        context.cluster_id = cluster_id


def set_audit_summary(summary: str | None) -> None:
    context = current_audit_context()
    if context is not None:
        context.summary = summary


def _trace_id(request: Request) -> str | None:
    header = request.headers.get("traceparent") or ""
    parts = header.split("-")
    if len(parts) >= 3 and len(parts[1]) == 32:
        return parts[1]
    return request.headers.get("x-trace-id") or None


def _request_id(request: Request) -> str:
    return request.headers.get("x-request-id") or request.headers.get("x-prism-request-id") or uuid.uuid4().hex


def _source(request: Request) -> str:
    has_session = bool(request.cookies.get(SESSION_COOKIE))
    has_origin = bool(request.headers.get("origin") or request.headers.get("referer"))
    if has_session or has_origin:
        return "browser"
    declared = request.headers.get("x-prism-source")
    if declared in {"assistant", "background"} and request.headers.get("x-prism-principal-id"):
        return declared
    if request.headers.get("x-prism-principal-id"):
        return "assistant" if request.url.path in {"/api/mcp", "/api/assistant/mcp"} else "api"
    return "api"


def _client_ip(request: Request) -> str | None:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip() or None
    return request.client.host if request.client else None


class CsrfFailedError(DomainError):
    code = "csrf_failed"
    status_code = 403


def _verify_csrf(request: Request) -> None:
    """Double-submit cookie check (design section 12). Cookie-less clients
    (e.g. Bearer API callers) are exempt; browser sessions always carry it."""
    cookie = request.cookies.get(CSRF_COOKIE)
    if not cookie:
        return
    if request.headers.get(CSRF_HEADER) != cookie:
        raise CsrfFailedError("CSRF token is missing or does not match")


_PASSWORD_CHANGE_ALLOWED = {
    "/api/v1/auth/password",
    "/api/v1/auth/session",
    "/api/v1/auth/logout",
}


def token_from_request(request: Request) -> str | None:
    """Extract the opaque session token from the cookie or Bearer header."""
    cookie = request.cookies.get(SESSION_COOKIE)
    if cookie:
        return None if cookie.startswith("lens-pat-") else cookie
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return None


def _disabled_principal() -> Principal:
    return Principal(
        user_id="system",
        username="system",
        bindings=(RoleBinding(role="admin", scope_type=ScopeType.GLOBAL),),
        role_permissions={"admin": frozenset(ALL_PERMISSIONS)},
        role_self_scoped={"admin": frozenset()},
        authz_version=0,
    )


def _internal_principal(request: Request) -> Principal | None:
    principal_id = request.headers.get("x-prism-principal-id")
    timestamp = request.headers.get("x-prism-internal-ts")
    signature = request.headers.get("x-prism-internal-sig")
    if not (principal_id and timestamp and signature):
        return None
    secret = get_settings().internal_auth_secret
    if not secret:
        return None
    try:
        timestamp_value = int(timestamp)
    except ValueError:
        return None
    if not verify_internal(
        secret,
        signature=signature,
        timestamp=timestamp_value,
        method=request.method,
        path=request.url.path,
        principal_id=principal_id,
    ):
        return None
    user = default_service().user_dao.get(principal_id)
    if user is None or user.status != "active":
        return None
    return replace(default_service().principal_for(user), credential_type="internal")


def _permission_max_len() -> int:
    from llm_d_lens.db.base import audit_string_column_limits  # noqa: PLC0415

    return audit_string_column_limits()["permission"]


def _first_allowed_permission(principal: Principal, permissions: tuple[str, ...]) -> str | None:
    for candidate in permissions:
        if authorize(principal, candidate).allowed:
            return candidate
    return None


def _compact_permissions(permissions: tuple[str, ...]) -> tuple[str, bool]:
    """Return a ``<= max_len`` permission string and whether compaction/truncation occurred."""
    max_len = _permission_max_len()
    joined = " | ".join(permissions)
    if len(joined) <= max_len:
        return joined, False
    if len(permissions) == 1:
        return (f"{permissions[0][: max_len - 1]}…" if max_len > 0 else ""), True
    suffix = f" (+{len(permissions) - 1} more)"
    head = permissions[0]
    candidate = f"{head}{suffix}"
    if len(candidate) <= max_len:
        return candidate, True
    avail = max_len - len(suffix) - 1
    if avail > 0:
        return f"{head[:avail]}…{suffix}", True
    return (f"{joined[: max_len - 1]}…" if max_len > 0 else ""), True


def _resolve_audit_permission(
    *,
    found: bool,
    permission: str | tuple[str, ...] | None,
    principal: Principal | None,
) -> tuple[str | None, tuple[str, ...] | None]:
    """Resolve the audit ``permission`` column value and optional full tuple when compacted."""
    if not found or permission is None:
        return None, None
    if isinstance(permission, tuple):
        if not permission:
            return None, None
        if principal is not None:
            matched = _first_allowed_permission(principal, permission)
            if matched is not None:
                if len(matched) <= _permission_max_len():
                    return matched, None
                compact, _ = _compact_permissions((matched,))
                return compact, permission
        compact, compacted = _compact_permissions(permission)
        return compact, (permission if compacted else None)
    if len(permission) <= _permission_max_len():
        return permission, None
    compact, _ = _compact_permissions((permission,))
    return compact, (permission,)


def _extract_request_id_bytes(headers: Sequence[tuple[bytes, bytes]]) -> bytes:
    """Extract non-empty x-request-id or x-prism-request-id from raw ASGI headers, else generate a UUID."""
    prism_req_id: bytes | None = None
    for key, value in headers:
        lowered = key.lower()
        if lowered == b"x-request-id" and value:
            return value
        if lowered == b"x-prism-request-id" and value and prism_req_id is None:
            prism_req_id = value
    if prism_req_id is not None:
        return prism_req_id
    return uuid.uuid4().hex.encode("ascii")


def _wrap_send_with_request_id(send: Send, req_id_bytes: bytes) -> Send:
    """Wrap ASGI send to set x-request-id on http.response.start without modifying streaming body frames."""

    async def send_with_request_id(message: Message) -> None:
        if message["type"] == "http.response.start":
            filtered = [(k, v) for k, v in message.get("headers", ()) if k.lower() != b"x-request-id"]
            filtered.append((b"x-request-id", req_id_bytes))
            message = {**message, "headers": filtered}
        await send(message)

    return send_with_request_id


class AuthContextMiddleware:
    """Pure-ASGI middleware that attaches the resolved principal (or ``None``) to ``scope["state"]``."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        raw_path = scope.get("raw_path")
        if not scope.get("root_path") and is_ext_authz_path(path, raw_path, root_path=scope.get("root_path") or ""):
            state = scope.setdefault("state", {})
            state["principal"] = _disabled_principal() if get_settings().disabled else None
            state["principal_token"] = None
            state["auth_mode"] = "ext_authz"
            req_id_bytes = _extract_request_id_bytes(scope.get("headers", ()))
            await self.app(scope, receive, _wrap_send_with_request_id(send, req_id_bytes))
            return

        request = Request(scope)
        principal: Principal | None = None
        token = token_from_request(request)
        if get_settings().disabled:
            principal = _disabled_principal()
        elif token:
            # Forwarded credentials remain authoritative even when an internal
            # adapter also signs the request. Never upgrade a PAT or model token.
            if not _is_model_token(token):
                principal = await asyncio.to_thread(default_service().validate, token)
        elif (
            request.headers.get("x-prism-principal-id")
            and request.headers.get("x-prism-internal-ts")
            and request.headers.get("x-prism-internal-sig")
        ):
            principal = await asyncio.to_thread(_internal_principal, request)
        request.state.principal = principal
        request.state.principal_token = token
        found, permission = resolve_route_permission(request.method, request.url.path)
        audit_permission, required_permissions = _resolve_audit_permission(
            found=found,
            permission=permission,
            principal=principal,
        )
        context = AuditContext(
            request_id=_request_id(request),
            trace_id=_trace_id(request),
            actor_user_id=principal.user_id if principal and principal.user_id != "system" else None,
            actor_username=principal.username if principal else "",
            source=_source(request),
            method=request.method,
            path=request.url.path,
            ip=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
            permission=audit_permission,
            parent_request_id=request.headers.get("x-audit-parent-request-id"),
            required_permissions=required_permissions,
        )
        audit_token = _audit_context.set(context)
        try:
            await self.app(
                scope,
                receive,
                _wrap_send_with_request_id(send, context.request_id.encode("latin-1")),
            )
        finally:
            _audit_context.reset(audit_token)


async def require_route_permission(request: Request) -> None:
    """Global dependency: default-deny, with the registry deciding the code."""
    if get_settings().disabled:
        return
    found, permission = resolve_route_permission(request.method, request.url.path)
    if not found:
        raise ForbiddenError("route is not registered for authorization")
    if permission is None:
        return
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        _verify_csrf(request)
    principal: Principal | None = getattr(request.state, "principal", None)
    if principal is None:
        raise UnauthenticatedError("authentication required")
    # An assistant or agent call is never a credential-management request, even when it forwards a login session:
    # the header can only narrow what a caller may do.
    if (
        principal.credential_type != "session" or request.headers.get("x-prism-source") == "assistant"
    ) and route_requires_login_session(request.method, request.url.path):
        raise ForbiddenError("a login session is required to manage credentials")
    if principal.must_change_password and request.url.path not in _PASSWORD_CHANGE_ALLOWED:
        raise PasswordChangeRequiredError("password change required before continuing")
    if permission == "":
        return
    permissions = permission if isinstance(permission, tuple) else (permission,)
    matched = _first_allowed_permission(principal, permissions)
    context = current_audit_context()
    if matched is None:
        compact, compacted = _compact_permissions(permissions)
        if context is not None:
            context.permission = compact
            context.required_permissions = permissions if compacted else None
        await asyncio.to_thread(
            default_service().audit,
            "access_denied",
            result="deny",
            actor_username=principal.username,
            permission=compact,
            method=request.method,
            path=request.url.path,
            ip=_client_ip(request),
            detail={"requiredPermissions": list(permissions)},
        )
        raise ForbiddenError("permission denied")
    if context is not None and isinstance(permission, tuple):
        if len(matched) <= _permission_max_len():
            context.permission = matched
            context.required_permissions = None
        else:
            compact, _ = _compact_permissions((matched,))
            context.permission = compact
            context.required_permissions = permission
