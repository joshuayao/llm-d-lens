"""End-to-end API tests for authentication and route enforcement."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.auth.settings import AuthSettings, set_settings_for_testing

STRONG = "Correct-Horse-9!"  # nosemgrep - test fixture
NEW_STRONG = "Another-Strong-7!"  # nosemgrep - test fixture


@pytest.fixture(autouse=True)
def _enable_local_auth(tmp_path_factory, monkeypatch):
    """These tests exercise enforcement, so enable local auth for the module.

    The master-key store is redirected to a temporary file so startup never
    writes to the operator's real ``credentials/`` directory.
    """
    from llm_d_lens.auth import master_key

    key_dir = tmp_path_factory.mktemp("master-key")
    monkeypatch.setattr(master_key, "master_key_path", lambda: key_dir / "master_key.json")
    set_settings_for_testing(
        AuthSettings(
            auth_mode="local",
            session_ttl_seconds=3600,
            session_idle_seconds=3600,
            auto_seed_admin=False,
        )
    )
    yield


def _client() -> TestClient:
    # HTTPS base URL so `Secure` session/CSRF cookies are sent by the client.
    return TestClient(app, base_url="https://testserver")


def _bootstrap_and_login(client: TestClient, username: str = "root", password: str = STRONG) -> None:
    response = client.post("/api/v1/auth/bootstrap", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    login = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert login.status_code == 200, login.text


def _csrf_headers(client: TestClient) -> dict[str, str]:
    return {"x-prism-csrf": client.cookies.get("prism_csrf")}


def test_health_is_public():
    with _client() as client:
        assert client.get("/api/health").status_code == 200


def test_hidden_migrated_routes_participate_in_startup_validation(monkeypatch):
    from llm_d_lens.auth import routes

    prefixes = (
        "/api/config",
        "/api/mcp",
        "/api/assistant/mcp",
        "/api/playground",
        "/api/candidate-",
        "/api/remote-deploy",
        "/api/guide-planning",
    )
    expected = {(entry.method, entry.path) for entry in routes.ROUTE_PERMISSIONS if entry.path.startswith(prefixes)}
    assert len(expected) == 27
    assert expected <= routes.app_route_table(app)
    assert routes.validate_route_registry(app) == []
    monkeypatch.setattr(
        routes,
        "ROUTE_PERMISSIONS",
        tuple(
            entry for entry in routes.ROUTE_PERMISSIONS if (entry.method, entry.path) != ("POST", "/api/assistant/mcp")
        ),
    )
    assert routes.validate_route_registry(app) == ["route not registered: POST /api/assistant/mcp"]


def test_session_cookie_max_age_uses_absolute_ttl_not_idle_window():
    """The session cookie must outlive the idle window.

    Otherwise an active user gets logged out the instant the (shorter) idle
    timeout has elapsed since login, even though the server-side
    `idle_expires_at` would have kept sliding forward on every request --
    exactly the "logged out at 30 minutes regardless of activity" bug this
    guards against.
    """
    set_settings_for_testing(
        AuthSettings(
            auth_mode="local",
            session_ttl_seconds=7200,
            session_idle_seconds=1800,
            auto_seed_admin=False,
        )
    )
    with _client() as client:
        _bootstrap_and_login(client)
        login = client.post("/api/v1/auth/login", json={"username": "root", "password": STRONG})
        set_cookie_headers = login.headers.get_list("set-cookie")
        session_cookie = next(header for header in set_cookie_headers if header.startswith("prism_session="))
        assert "Max-Age=7200" in session_cookie
        assert "Max-Age=1800" not in session_cookie


def test_protected_route_requires_authentication():
    with _client() as client:
        response = client.get("/api/v1/users")
        assert response.status_code == 401
        assert response.json()["code"] == "unauthenticated"


def _migrated_routes():
    from llm_d_lens.auth.routes import ROUTE_PERMISSIONS

    prefixes = (
        "/api/configurations/",
        "/api/candidate-search",
        "/api/candidate-support",
        "/api/remote-deploy/",
        "/api/guide-planning/",
    )
    routes = [(entry.method, entry.path) for entry in ROUTE_PERMISSIONS if entry.path.startswith(prefixes)]
    assert len(routes) >= 16
    return [*routes, ("POST", "/api/playground/chat"), ("POST", "/api/assistant/mcp")]


def test_migrated_business_routes_require_authentication():
    with _client() as client:
        for method, path in _migrated_routes():
            response = client.request(method, path, json={})
            assert response.status_code == 401, (method, path, response.text)
            assert response.json()["code"] == "unauthenticated"


@pytest.mark.parametrize("permission", ["mcp:tool:invoke", "playground:chat:use"])
def test_mcp_entry_permission_does_not_grant_target_tool_permission(monkeypatch, permission):
    import json

    from httpx_sse import EventSource

    from llm_d_lens.auth.contracts import Principal, RoleBinding, ScopeType
    from llm_d_lens.auth.service import default_service

    principal = Principal(
        user_id="limited",
        username="limited",
        bindings=(RoleBinding(role="limited", scope_type=ScopeType.GLOBAL),),
        role_permissions={"limited": frozenset({permission})},
        role_self_scoped={"limited": frozenset()},
        authz_version=0,
    )
    monkeypatch.setattr(type(default_service()), "validate", lambda _self, _token: principal)

    def rpc(client, method, params):
        response = client.post(
            "/api/assistant/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            headers={"accept": "application/json, text/event-stream", "authorization": "Bearer fixture"},
        )
        assert response.status_code == 200, response.text
        return json.loads(next(EventSource(response).iter_sse()).data)

    with _client() as client:
        assert client.post("/api/assistant/mcp", json={}).status_code == 401
        assert rpc(client, "tools/list", {})["result"]["tools"]
        result = rpc(client, "tools/call", {"name": "list_deployments", "arguments": {}})
        body = json.loads(result["result"]["content"][0]["text"])
        assert "status 403" in body["error"]
        assert body["detail"]["code"] == "forbidden"


def test_migrated_business_mutations_require_csrf():
    with _client() as client:
        _bootstrap_and_login(client)
        for method, path in _migrated_routes():
            if method != "POST":
                continue
            response = client.post(path, json={})
            assert response.status_code == 403, (path, response.text)
            assert response.json()["code"] == "csrf_failed"


def test_authenticated_playground_forwards_session_and_csrf_to_provider_and_tools(monkeypatch):
    import json
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import httpx

    from llm_d_lens.ai_providers import router as provider_router
    from llm_d_lens.playground import chat

    monkeypatch.setattr(
        "llm_d_lens.ai_providers.service._resolve_provider_addresses", AsyncMock(return_value=["8.8.8.8"])
    )
    monkeypatch.setattr(chat, "discover_max_model_len", AsyncMock(return_value=100000))
    upstream = SimpleNamespace(
        post=AsyncMock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call-1",
                                            "type": "function",
                                            "function": {"name": "list_deployments", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                ),
                httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "answer"}}]}),
            ]
        )
    )

    @asynccontextmanager
    async def provider_client(_base_url, _timeout):
        yield upstream

    monkeypatch.setattr(provider_router, "public_provider_client", provider_client)
    with _client() as client:
        _bootstrap_and_login(client)
        provider = client.post(
            "/api/v1/ai-providers",
            json={"name": "Chat test", "baseUrl": "https://provider.example.com", "model": "test-model"},
            headers=_csrf_headers(client),
        )
        assert provider.status_code == 201, provider.text
        body = {
            "deployment": {"providerId": provider.json()["id"], "model": "test-model"},
            "messages": [{"role": "user", "content": "List deployment configurations without making changes"}],
            "readOnly": True,
        }
        for headers in ({}, {"x-prism-csrf": "mismatched-token"}):
            rejected = client.post("/api/playground/chat", json=body, headers=headers)
            assert rejected.status_code == 403
            assert rejected.json()["code"] == "csrf_failed"
        upstream.post.assert_not_awaited()

        response = client.post("/api/playground/chat", json=body, headers=_csrf_headers(client))
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "content-encoding" not in response.headers
        events = [
            (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: ")))
            for frame in response.text.strip().split("\n\n")
            if (lines := frame.splitlines())
        ]
        assert not {"error", "permission_denied", "blocked"} & {event for event, _ in events}, events
        result = next(data for event, data in events if event == "tool_result")
        assert result["isError"] is False
        assert json.loads(result["result"]["content"][0]["text"]) == client.get("/api/v1/deployments").json()
        assert events[-2:] == [("message", {"content": "answer"}), ("done", {})]
        assert upstream.post.await_count == 2
        assert any(
            message.get("tool_call_id") == "call-1" for message in upstream.post.call_args.kwargs["json"]["messages"]
        )


def test_authenticated_mcp_browser_session_initializes_and_calls_read_tool():
    import json

    from httpx_sse import EventSource

    with _client() as client:
        _bootstrap_and_login(client)

        def rpc(method, params):
            response = client.post(
                "/api/assistant/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                headers={**_csrf_headers(client), "accept": "application/json, text/event-stream"},
            )
            assert response.status_code == 200, response.text
            return json.loads(next(EventSource(response).iter_sse()).data)["result"]

        initialized = rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "browser-test", "version": "1"},
            },
        )
        assert initialized["serverInfo"]["name"] == "llm-d-prism"
        listed = rpc("tools/list", {})
        assert "list_deployments" in {tool["name"] for tool in listed["tools"]}
        called = rpc("tools/call", {"name": "list_deployments", "arguments": {}})
        assert not called.get("isError"), called
        assert json.loads(called["content"][0]["text"]) == client.get("/api/v1/deployments").json()


def test_migrated_business_routes_deny_unprivileged_users():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/users", json={"username": "migration-user", "password": STRONG}, headers=_csrf_headers(client)
        )
        assert created.status_code == 201
    with _client() as client:
        login = client.post("/api/v1/auth/login", json={"username": "migration-user", "password": STRONG})
        assert login.status_code == 200
        for method, path in _migrated_routes():
            response = client.request(method, path, json={}, headers=_csrf_headers(client))
            assert response.status_code == 403, (method, path, response.text)
            assert response.json()["code"] == "forbidden"


def test_bootstrap_login_session_and_admin_access():
    with _client() as client:
        _bootstrap_and_login(client)
        session = client.get("/api/v1/auth/session")
        assert session.status_code == 200
        assert session.json()["username"] == "root"

        users = client.get("/api/v1/users")
        assert users.status_code == 200

        create = client.post(
            "/api/v1/users",
            json={"username": "alice", "password": STRONG},
            headers=_csrf_headers(client),
        )
        assert create.status_code == 201, create.text
        assert "password_hash" not in create.json()


def test_permission_denied_for_end_user():
    with _client() as client:
        _bootstrap_and_login(client)
        client.post(
            "/api/v1/users",
            json={"username": "bob", "password": STRONG},
            headers=_csrf_headers(client),
        )
        # Give bob the built-in end-user role so he can authenticate scoped.
        roles = client.get("/api/v1/roles").json()
        end_user = next(role for role in roles if role["name"] == "end-user")
        bob = next(user for user in client.get("/api/v1/users").json() if user["username"] == "bob")
        client.post(
            f"/api/v1/users/{bob['id']}/role-bindings",
            json={"roleId": end_user["id"], "scopeType": "global"},
            headers=_csrf_headers(client),
        )

    with _client() as client:
        login = client.post("/api/v1/auth/login", json={"username": "bob", "password": STRONG})
        assert login.status_code == 200
        # end-user has no system:database:read.
        denied = client.get("/api/v1/system/database")
        assert denied.status_code == 403
        # end-user is model-service-only (D15): workload/deployment access is denied.
        assert client.get("/api/v1/deployments/runs").status_code == 403
        # But model service consumption is allowed.
        assert client.get("/api/v1/model-service/models").status_code == 200


def test_csrf_required_for_mutating_requests():
    with _client() as client:
        _bootstrap_and_login(client)
        # Without the CSRF header the mutation is rejected.
        missing = client.post("/api/v1/users", json={"username": "carol", "password": STRONG})
        assert missing.status_code == 403
        assert missing.json()["code"] == "csrf_failed"
        # With the header it succeeds.
        ok = client.post(
            "/api/v1/users",
            json={"username": "carol", "password": STRONG},
            headers=_csrf_headers(client),
        )
        assert ok.status_code == 201


def test_password_change_required_blocks_other_routes():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/users",
            json={"username": "dave", "password": STRONG},
            headers=_csrf_headers(client),
        ).json()
        reset = client.post(
            f"/api/v1/users/{created['id']}/password",
            json={"newPassword": NEW_STRONG},
            headers=_csrf_headers(client),
        )
        assert reset.status_code == 204

    with _client() as client:
        login = client.post("/api/v1/auth/login", json={"username": "dave", "password": NEW_STRONG})
        assert login.status_code == 200
        assert login.json()["principal"]["mustChangePassword"] is True
        blocked = client.get("/api/v1/deployments/runs")
        assert blocked.status_code == 403
        assert blocked.json()["code"] == "password_change_required"


def test_cluster_and_storage_visibility_is_scope_filtered(monkeypatch):
    from llm_d_lens.db.dao.cluster import ClusterDao

    async def _not_ready(_cluster):
        return False

    monkeypatch.setattr("llm_d_lens.cluster.service.cluster_is_ready", _not_ready)
    from llm_d_lens.db.dao.storage_volume import StorageVolumeDao
    from llm_d_lens.storage.contracts import (
        LocalDiskSpec,
        StorageVolume,
        StorageVolumeKind,
        StorageVolumeStatus,
    )

    cluster_a = ClusterDao().create("scope-a", "", "apiVersion: v1\nkind: Config")
    cluster_b = ClusterDao().create("scope-b", "", "apiVersion: v1\nkind: Config")
    for cluster_id, name in ((cluster_a.id, "vol-a"), (cluster_b.id, "vol-b")):
        StorageVolumeDao().create(
            StorageVolume(
                clusterId=cluster_id,
                name=name,
                kind=StorageVolumeKind.LOCAL_DISK,
                status=StorageVolumeStatus.READY,
                capacity="10Gi",
                readOnly=True,
                localDisk=LocalDiskSpec(hostPath="/data/models"),
                pvcName=f"pvc-{name}",
            )
        )

    with _client() as client:
        _bootstrap_and_login(client)
        roles = client.get("/api/v1/roles").json()
        maintainer = next(role for role in roles if role["name"] == "maintainer")
        bob = client.post(
            "/api/v1/users",
            json={"username": "scopebob", "password": STRONG},
            headers=_csrf_headers(client),
        ).json()
        client.post(
            f"/api/v1/users/{bob['id']}/role-bindings",
            json={"roleId": maintainer["id"], "scopeType": "cluster", "scopeClusterId": cluster_a.id},
            headers=_csrf_headers(client),
        )
        # Admin (global) sees both clusters.
        admin_response = client.get("/api/cluster/clusters")
        assert admin_response.status_code == 200, admin_response.text
        admin_ids = {cluster["id"] for cluster in admin_response.json()["items"]}
        assert {cluster_a.id, cluster_b.id} <= admin_ids

    with _client() as client:
        assert client.post("/api/v1/auth/login", json={"username": "scopebob", "password": STRONG}).status_code == 200
        clusters_response = client.get("/api/cluster/clusters")
        assert clusters_response.status_code == 200, clusters_response.text
        bob_ids = {cluster["id"] for cluster in clusters_response.json()["items"]}
        guide_response = client.get("/api/guide-planning/catalog", params={"clusterId": cluster_b.id})
        assert guide_response.status_code == 403, guide_response.text
        source_response = client.get("/api/guide-planning/source-catalog", params={"clusterId": cluster_b.id})
        assert source_response.status_code == 403, source_response.text
        for path, body in [
            ("source-preview", {"clusterId": cluster_b.id, "commit": "a" * 40, "unit": {"path": "guides/model"}}),
            ("compose", {"clusterId": cluster_b.id, "commit": "a" * 40, "namespace": "cache"}),
        ]:
            response = client.post(f"/api/guide-planning/{path}", json=body, headers=_csrf_headers(client))
            assert response.status_code == 403, response.text
        assert bob_ids == {cluster_a.id}

        volumes_response = client.get("/api/v1/storage/volumes")
        assert volumes_response.status_code == 200, volumes_response.text
        volume_names = {volume["name"] for volume in volumes_response.json()["items"]}
        assert volume_names == {"vol-a"}


def test_first_run_seeds_admin_and_password_change_clears_credentials(monkeypatch, tmp_path):
    from llm_d_lens.auth import bootstrap

    cred_file = tmp_path / "credentials" / "initial_admin.txt"
    monkeypatch.setattr(bootstrap, "initial_admin_path", lambda: cred_file)
    set_settings_for_testing(
        AuthSettings(auth_mode="local", auto_seed_admin=True, session_ttl_seconds=3600, session_idle_seconds=3600)
    )

    with _client() as client:
        assert cred_file.exists()
        values = {}
        for line in cred_file.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key] = value
        login = client.post(
            "/api/v1/auth/login",
            json={"username": values["username"], "password": values["password"]},
        )
        assert login.status_code == 200, login.text
        assert login.json()["principal"]["mustChangePassword"] is True

        change = client.post(
            "/api/v1/auth/password",
            json={"oldPassword": values["password"], "newPassword": NEW_STRONG},
            headers=_csrf_headers(client),
        )
        assert change.status_code == 204, change.text
        assert not cred_file.exists()
        # The caller's own session survives so they can continue working.
        session = client.get("/api/v1/auth/session")
        assert session.status_code == 200
        assert session.json()["mustChangePassword"] is False

        # Sign out and re-login with the new password works; the old one fails.
        logout = client.post("/api/v1/auth/logout", headers=_csrf_headers(client))
        assert logout.status_code == 204, logout.text
        relogin = client.post(
            "/api/v1/auth/login",
            json={"username": values["username"], "password": NEW_STRONG},
        )
        assert relogin.status_code == 200, relogin.text
        old = client.post(
            "/api/v1/auth/login",
            json={"username": values["username"], "password": values["password"]},
        )
        assert old.status_code == 401


def test_patch_user_csrf_and_unregistered_route_denied():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/users",
            json={"username": "erin", "password": STRONG},
            headers=_csrf_headers(client),
        ).json()
        patched = client.patch(
            f"/api/v1/users/{created['id']}",
            json={"displayName": "Erin"},
            headers=_csrf_headers(client),
        )
        assert patched.status_code == 200
        assert patched.json()["display_name"] == "Erin"


def test_my_sessions_endpoint_returns_list():
    with _client() as client:
        _bootstrap_and_login(client)
        response = client.get("/api/v1/auth/sessions")
        assert response.status_code == 200, response.text
        assert isinstance(response.json(), list)


def test_record_list_endpoints_serialize():
    with _client() as client:
        _bootstrap_and_login(client)
        for path in (
            "/api/v1/auth/sessions",
            "/api/v1/sessions",
            "/api/v1/groups",
            "/api/v1/roles",
            "/api/v1/identity-providers",
            "/api/v1/audit-logs",
        ):
            response = client.get(path)
            assert response.status_code == 200, (path, response.text)
        user_id = client.get("/api/v1/auth/session").json()["userId"]
        for path in (
            f"/api/v1/users/{user_id}/groups",
            f"/api/v1/users/{user_id}/role-bindings",
        ):
            response = client.get(path)
            assert response.status_code == 200, (path, response.text)


def test_role_permissions_omit_codes_no_longer_in_catalog():
    from llm_d_lens.auth.permissions import ALL_PERMISSIONS
    from llm_d_lens.auth.service import default_service

    assert "removed:feature:read" not in ALL_PERMISSIONS
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/roles",
            json={"name": "legacy-reader", "description": "", "permissions": ["deployment:run:read"]},
            headers=_csrf_headers(client),
        )
        assert created.status_code == 201, created.text
        role_id = created.json()["id"]
        default_service().role_permission_dao.set_for_role(role_id, {"deployment:run:read", "removed:feature:read"})

        fetched = client.get(f"/api/v1/roles/{role_id}")
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["permissions"] == ["deployment:run:read"]
        listed = next(role for role in client.get("/api/v1/roles").json() if role["id"] == role_id)
        assert listed["permissions"] == ["deployment:run:read"]

        user = client.post(
            "/api/v1/users",
            json={"username": "legacy-reader-user", "password": STRONG},
            headers=_csrf_headers(client),
        )
        assert user.status_code == 201, user.text
        binding = client.post(
            f"/api/v1/users/{user.json()['id']}/role-bindings",
            json={"roleId": role_id, "scopeType": "global"},
            headers=_csrf_headers(client),
        )
        assert binding.status_code == 201, binding.text
        filtered = fetched.json()["permissions"]

    with _client() as scoped:
        login = scoped.post("/api/v1/auth/login", json={"username": "legacy-reader-user", "password": STRONG})
        assert login.status_code == 200, login.text
        assert login.json()["principal"]["permissions"] == ["deployment:run:read"]
        session = scoped.get("/api/v1/auth/session")
        assert session.status_code == 200, session.text
        assert session.json()["permissions"] == ["deployment:run:read"]

    with _client() as client:
        login = client.post("/api/v1/auth/login", json={"username": "root", "password": STRONG})
        assert login.status_code == 200, login.text
        saved = client.put(
            f"/api/v1/roles/{role_id}/permissions",
            json={"permissions": filtered},
            headers=_csrf_headers(client),
        )
        assert saved.status_code == 204, saved.text
        assert {p.permission for p in default_service().role_permission_dao.list_for_role(role_id)} == {
            "deployment:run:read"
        }


def test_groups_list_includes_role_bindings():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/groups",
            json={"name": "ops", "description": ""},
            headers=_csrf_headers(client),
        )
        assert created.status_code == 201, created.text
        group_id = created.json()["id"]
        end_user = next(role for role in client.get("/api/v1/roles").json() if role["name"] == "end-user")
        binding = client.post(
            f"/api/v1/groups/{group_id}/role-bindings",
            json={"roleId": end_user["id"], "scopeType": "global"},
            headers=_csrf_headers(client),
        )
        assert binding.status_code == 201, binding.text

        target = next(item for item in client.get("/api/v1/groups").json() if item["id"] == group_id)
        assert target["roles"] == [
            {
                "name": "end-user",
                "scopeType": "global",
                "scopeClusterId": None,
                "scopeResourceType": None,
                "scopeResourceId": None,
            }
        ]


def test_users_list_includes_roles_inherited_from_groups():
    with _client() as client:
        _bootstrap_and_login(client)
        user = client.post(
            "/api/v1/users",
            json={"username": "carol", "password": STRONG},
            headers=_csrf_headers(client),
        )
        assert user.status_code == 201, user.text
        user_id = user.json()["id"]
        group = client.post(
            "/api/v1/groups",
            json={"name": "ops", "description": ""},
            headers=_csrf_headers(client),
        )
        assert group.status_code == 201, group.text
        group_id = group.json()["id"]
        end_user = next(role for role in client.get("/api/v1/roles").json() if role["name"] == "end-user")
        client.post(
            f"/api/v1/groups/{group_id}/role-bindings",
            json={"roleId": end_user["id"], "scopeType": "global"},
            headers=_csrf_headers(client),
        )
        membership = client.put(
            f"/api/v1/groups/{group_id}/members",
            json={"userIds": [user_id]},
            headers=_csrf_headers(client),
        )
        assert membership.status_code == 204, membership.text

        target = next(item for item in client.get("/api/v1/users").json() if item["id"] == user_id)
        assert target["roles"] == []
        assert target["inheritedRoles"] == [
            {
                "name": "end-user",
                "scopeType": "global",
                "scopeClusterId": None,
                "scopeResourceType": None,
                "scopeResourceId": None,
                "groupId": group_id,
                "groupName": "ops",
            }
        ]


def test_audit_logs_support_pagination_and_filters():
    with _client() as client:
        _bootstrap_and_login(client)

        page = client.get("/api/v1/audit-logs?limit=1&offset=0")
        assert page.status_code == 200, page.text
        body = page.json()
        assert set(body) == {"items", "total", "limit", "offset"}
        assert len(body["items"]) == 1
        assert body["total"] >= 1
        assert body["limit"] == 1 and body["offset"] == 0

        success = client.get("/api/v1/audit-logs?result=success&limit=200").json()
        assert success["total"] >= 1
        assert all(item["result"] == "success" for item in success["items"])

        user_id = client.get("/api/v1/auth/session").json()["userId"]
        by_actor = client.get(f"/api/v1/audit-logs?actor_user_id={user_id}&limit=200").json()
        assert all(item["actor_user_id"] == user_id for item in by_actor["items"])

        # A time range that cannot contain anything returns an empty page.
        assert client.get("/api/v1/audit-logs?since=2999-01-01T00:00:00Z").json()["total"] == 0


def test_protected_flag_marks_the_builtin_admin():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/users",
            json={"username": "admin", "password": STRONG},
            headers=_csrf_headers(client),
        )
        assert created.status_code == 201, created.text
        users = {user["username"]: user for user in client.get("/api/v1/users").json()}
        assert users["admin"]["protected"] is True
        assert users["root"]["protected"] is False


def test_session_list_is_admin_scoped_with_usernames():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/users", json={"username": "alice", "password": STRONG}, headers=_csrf_headers(client)
        )
        assert created.status_code == 201, created.text

        # A non-admin only sees their own sessions (no username enrichment).
        client.post("/api/v1/auth/login", json={"username": "alice", "password": STRONG})
        own = client.get("/api/v1/sessions").json()
        assert own
        assert all(session.get("username") is None for session in own)

        # An admin sees every session, enriched with usernames.
        client.post("/api/v1/auth/login", json={"username": "root", "password": STRONG})
        all_sessions = client.get("/api/v1/sessions").json()
        assert {"root", "alice"} <= {session.get("username") for session in all_sessions}


def test_configuration_artifacts_list_returns_200():
    with _client() as client:
        _bootstrap_and_login(client)
        response = client.get("/api/v1/configurations/artifacts")
        assert response.status_code == 200, response.text


def test_master_key_status_rotate_and_clear():
    with _client() as client:
        _bootstrap_and_login(client)

        status = client.get("/api/v1/system/secret-key")
        assert status.status_code == 200, status.text
        body = status.json()
        assert body["configured"] is True
        assert body["fingerprint"]
        assert body["envLocked"] is False

        rotated = client.post(
            "/api/v1/system/secret-key/rotate",
            json={"newKey": "api-rotated-master-key"},
            headers=_csrf_headers(client),
        )
        assert rotated.status_code == 200, rotated.text
        assert rotated.json()["oldKeyCount"] == 1
        assert rotated.json()["fingerprint"] != body["fingerprint"]

        cleared = client.delete("/api/v1/system/secret-key/old", headers=_csrf_headers(client))
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["oldKeyCount"] == 0


def test_audit_pipeline_records_request_correlation_and_redacts_secrets():
    with _client() as client:
        _bootstrap_and_login(client)
        request_id = "audit-pipeline-test"
        created = client.post(
            "/api/v1/users",
            json={"username": "audited-user", "password": STRONG},
            headers={**_csrf_headers(client), "x-request-id": request_id},
        )
        assert created.status_code == 201, created.text

        page = client.get(f"/api/v1/audit-logs?request_id={request_id}&limit=50").json()
        events = {item["event_type"]: item for item in page["items"]}
        assert "users.create" in events
        event = events["users.create"]
        assert event["action"] == "create"
        assert event["target_type"] == "users"
        assert event["target_name"] == "audited-user"
        assert event["source"] == "browser"
        assert event["request_id"] == request_id
        assert event["detail"]["after"]["password_hash"] == "[REDACTED]"  # noqa: S105

        filtered = client.get("/api/v1/audit-logs?action=create&target_type=users&limit=50").json()
        assert any(item["id"] == event["id"] for item in filtered["items"])


def test_audit_pipeline_tracks_create_update_and_delete_actions():
    with _client() as client:
        _bootstrap_and_login(client)
        created = client.post(
            "/api/v1/groups",
            json={"name": "audit-actions", "description": ""},
            headers=_csrf_headers(client),
        )
        assert created.status_code == 201, created.text
        group_id = created.json()["id"]
        updated = client.patch(
            f"/api/v1/groups/{group_id}",
            json={"description": "changed"},
            headers=_csrf_headers(client),
        )
        assert updated.status_code == 200, updated.text
        deleted = client.delete(f"/api/v1/groups/{group_id}", headers=_csrf_headers(client))
        assert deleted.status_code == 204, deleted.text

        page = client.get(f"/api/v1/audit-logs?target_type=groups&target_id={group_id}&limit=50").json()
        assert {"create", "update", "delete"} <= {item["action"] for item in page["items"]}


def test_login_bookkeeping_audit_uses_the_signed_in_user_as_actor():
    with _client() as client:
        _bootstrap_and_login(client)

        page = client.get("/api/v1/audit-logs?event_type=users.update&limit=50").json()

        assert page["items"]
        assert all(item["actor_username"] == "root" for item in page["items"])


def test_audit_update_events_are_suppressed_for_high_frequency_workloads():
    from llm_d_lens.db.base import audit_tracks_write

    for table in ("simulation_tasks", "evaluate_runs", "evaluate_workflows", "evaluate_workflow_cases"):
        assert audit_tracks_write(table, "create")
        assert not audit_tracks_write(table, "update")
        assert audit_tracks_write(table, "delete")

    assert audit_tracks_write("clusters", "update")


def _isolate_cluster_storage(monkeypatch, tmp_path):
    from llm_d_lens.cluster import sessions
    from llm_d_lens.cluster.settings import ClusterSettings

    settings = ClusterSettings(tmp_path / "sessions", "llm-d-bench-", tmp_path)
    monkeypatch.setattr("llm_d_lens.cluster.registry.cluster_settings", settings)
    monkeypatch.setattr(sessions, "_SESSION_DIRECTORY", settings.session_directory)


def _create_draft_cluster(client: TestClient, *, headers: dict[str, str] | None = None):
    return client.post(
        "/api/cluster/clusters",
        data={"name": "route-owner-draft", "draft": "true"},
        files={
            "file": (
                "kubeconfig.yaml",
                b"apiVersion: v1\nkind: Config\nclusters:\n- name: target\n  cluster:\n    server: https://10.0.0.1:6443\n",
                "application/yaml",
            )
        },
        headers=headers or {},
    )


def test_create_cluster_route_records_current_user_as_owner(monkeypatch, tmp_path):
    from llm_d_lens.db.dao.cluster import ClusterDao

    _isolate_cluster_storage(monkeypatch, tmp_path)
    with _client() as client:
        _bootstrap_and_login(client)
        user_id = client.get("/api/v1/auth/session").json()["userId"]
        response = _create_draft_cluster(client, headers=_csrf_headers(client))
        assert response.status_code == 201, response.text
        cluster_id = response.json()["cluster"]["id"]
        assert response.json()["cluster"]["draft"] is True
        assert ClusterDao().get_owner_user_id(cluster_id) == user_id


def test_create_cluster_route_leaves_owner_unset_when_auth_is_disabled(monkeypatch, tmp_path):
    from llm_d_lens.db.dao.cluster import ClusterDao

    _isolate_cluster_storage(monkeypatch, tmp_path)
    set_settings_for_testing(AuthSettings(auth_mode="disabled", allow_unauthenticated=True))
    with _client() as client:
        response = _create_draft_cluster(client)
        assert response.status_code == 201, response.text
        cluster_id = response.json()["cluster"]["id"]
        assert ClusterDao().get_owner_user_id(cluster_id) is None


def test_multi_permission_remediation_route_records_matched_or_compacted_audit_permission(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from llm_d_lens.auth.contracts import Principal, RoleBinding, ScopeType
    from llm_d_lens.auth.service import default_service
    from llm_d_lens.db.dao.audit_log import AuditLogDao
    from llm_d_lens.db.dao.cluster import ClusterDao
    from llm_d_lens.model_service import router as ms_router

    _isolate_cluster_storage(monkeypatch, tmp_path)
    cluster = ClusterDao().create("remediation-test", "", "apiVersion: v1\nkind: Config")
    expected_tuple = [
        "model-service:gateway:reconcile",
        "model-service:gateway:manage",
        "model-service:member:manage",
        "model-service:group:manage",
        "model-service:group:toggle",
        "model-service:group:remove",
    ]
    assert len(" | ".join(expected_tuple)) == 179

    async def fake_create_remediation(cluster_id, **_kwargs):
        from llm_d_lens.auth.context import current_audit_context
        from llm_d_lens.auth.records import GroupRecord
        from llm_d_lens.db.dao.group import GroupDao

        # Trigger both an automatic ORM audit write and verify AuditContext.permission.
        GroupDao().create(GroupRecord(name=f"remediation-audit-{cluster_id}"))
        assert current_audit_context().permission == "model-service:group:manage"

        class _Payload:
            def api_payload(self):
                return {"clusterId": cluster_id, "mode": "routes", "pendingOperations": []}

        return _Payload()

    monkeypatch.setattr(ms_router._gateway_ops, "create_remediation", AsyncMock(side_effect=fake_create_remediation))

    service = default_service()
    ops_user = service.create_user(username="ops-user", password=STRONG)
    viewer_user = service.create_user(username="viewer-user", password=STRONG)

    authorized_principal = Principal(
        user_id=ops_user.id,
        username=ops_user.username,
        bindings=(RoleBinding(role="group-mgr", scope_type=ScopeType.GLOBAL),),
        role_permissions={"group-mgr": frozenset({"model-service:group:manage"})},
        role_self_scoped={"group-mgr": frozenset()},
        authz_version=0,
    )
    denied_principal = Principal(
        user_id=viewer_user.id,
        username=viewer_user.username,
        bindings=(RoleBinding(role="viewer", scope_type=ScopeType.GLOBAL),),
        role_permissions={"viewer": frozenset({"cluster:cluster:read"})},
        role_self_scoped={"viewer": frozenset()},
        authz_version=0,
    )

    active = {"principal": authorized_principal}
    monkeypatch.setattr(type(service), "validate", lambda _self, _token: active["principal"])

    with _client() as client:
        ok = client.post(
            "/api/v1/model-service/admin/gateway/remediation",
            json={"clusterId": cluster.id, "mode": "routes"},
            headers={"authorization": "Bearer fixture", "x-request-id": "remed-ok"},
        )
        assert ok.status_code == 200, ok.text

        ok_events = AuditLogDao().list(request_id="remed-ok")
        assert len(ok_events) == 1
        assert ok_events[0].permission == "model-service:group:manage"
        assert len(ok_events[0].permission) <= 100

        active["principal"] = denied_principal
        denied = client.post(
            "/api/v1/model-service/admin/gateway/remediation",
            json={"clusterId": cluster.id, "mode": "routes"},
            headers={"authorization": "Bearer fixture", "x-request-id": "remed-deny"},
        )
        assert denied.status_code == 403, denied.text

        deny_events = AuditLogDao().list(request_id="remed-deny", event_type="access_denied")
        assert len(deny_events) == 1
        assert deny_events[0].permission == "model-service:gateway:reconcile (+5 more)"
        assert len(deny_events[0].permission) <= 100
        assert deny_events[0].detail["requiredPermissions"] == expected_tuple

        # Short tuples (<= 100 chars) preserve existing joined formatting on deny while adding requiredPermissions.
        short_deny = client.post(
            "/api/assistant/mcp",
            json={},
            headers={"authorization": "Bearer fixture", "x-request-id": "mcp-deny"},
        )
        assert short_deny.status_code == 403, short_deny.text
        mcp_deny_events = AuditLogDao().list(request_id="mcp-deny", event_type="access_denied")
        assert len(mcp_deny_events) == 1
        assert mcp_deny_events[0].permission == "mcp:tool:invoke | playground:chat:use"
        assert mcp_deny_events[0].detail["requiredPermissions"] == ["mcp:tool:invoke", "playground:chat:use"]


def test_matrix_artifact_names_with_a_slash_are_routed_through_authorization():
    with _client() as client:
        _bootstrap_and_login(client)
        run_id = "00000000-0000-4000-8000-000000000000"
        # 404 comes from the handler; an unregistered route would be refused here with 403.
        assert client.get(f"/api/v1/evaluate/runs/{run_id}/artifacts/matrix-0/config.yaml").status_code == 404


def test_auth_middleware_skips_validate_on_ext_authz_and_model_tokens_without_internal_fallback(monkeypatch):
    import time

    from llm_d_lens.auth.context import _is_ext_authz_path
    from llm_d_lens.auth.records import UserRecord
    from llm_d_lens.auth.security import sign_internal
    from llm_d_lens.auth.service import AuthService
    from llm_d_lens.db.dao.user import UserDao

    assert _is_ext_authz_path("/api/v1/internal/model-gateway/authorize") is True
    assert _is_ext_authz_path("/api/v1/internal/model-gateway/authorize/cluster/c1/v1/chat/completions") is True
    assert _is_ext_authz_path("/api/v1/internal/model-gateway/authorize-evil") is False
    assert _is_ext_authz_path("/api/v1/internal/model-gateway/authorize2/v1/models") is False

    validate_calls: list[str] = []

    def spy_validate(_self, raw_token: str):
        validate_calls.append(raw_token)

    monkeypatch.setattr(AuthService, "validate", spy_validate)

    internal_secret = "internal-secret-for-test"  # noqa: S105 - test fixture
    set_settings_for_testing(
        AuthSettings(
            auth_mode="local",
            internal_auth_secret=internal_secret,
            auto_seed_admin=False,
        )
    )
    admin = UserDao().create(UserRecord(username="internal-admin", status="active"))
    ts = int(time.time())
    protected_path = "/api/v1/users"
    sig = sign_internal(internal_secret, timestamp=ts, method="GET", path=protected_path, principal_id=admin.id)

    with _client() as client:
        # 1. ext_authz route skips AuthService.validate even with a session-shaped Bearer token.
        ext_resp = client.post(
            "/api/v1/internal/model-gateway/authorize/v1/chat/completions",
            headers={"authorization": "Bearer some-session-token", "x-request-id": "req-ext-1"},
        )
        assert ext_resp.status_code == 401
        assert ext_resp.headers.get("x-request-id") == "req-ext-1"
        assert validate_calls == []

        # 2. Model tokens (lens-mk-* and delegated-run lens-mkrd1.*) skip AuthService.validate
        #    on protected routes and never fall through to x-prism-internal-* headers.
        for idx, model_token in enumerate(("lens-mk-test-token", "lens-mkrd1.delegated-test-token"), start=1):
            protected_resp = client.get(
                protected_path,
                headers={
                    "authorization": f"Bearer {model_token}",
                    "x-prism-principal-id": admin.id,
                    "x-prism-internal-ts": str(ts),
                    "x-prism-internal-sig": sig,
                    "x-request-id": f"req-mk-{idx}",
                },
            )
            assert protected_resp.status_code == 401
            assert protected_resp.headers.get("x-request-id") == f"req-mk-{idx}"
            assert validate_calls == []

            plain_resp = client.get(
                protected_path,
                headers={
                    "authorization": f"Bearer {model_token}",
                    "x-request-id": f"req-mk-plain-{idx}",
                },
            )
            assert plain_resp.status_code == 401
            assert plain_resp.headers.get("x-request-id") == f"req-mk-plain-{idx}"
            assert validate_calls == []

        # 3. Non-model Bearer token still invokes AuthService.validate on sibling non-ext_authz paths.
        sibling_resp = client.get(
            "/api/v1/internal/model-gateway/authorize-evil",
            headers={"authorization": "Bearer real-session-token"},
        )
        assert sibling_resp.status_code == 404
        assert validate_calls == ["real-session-token"]


def test_is_ext_authz_path_rejects_traversal_backslash_null_and_encoded_spoofs():
    from llm_d_lens.auth.context import _is_ext_authz_path, is_ext_authz_path

    assert _is_ext_authz_path is is_ext_authz_path
    assert is_ext_authz_path("/api/v1/internal/model-gateway/authorize", b"/api/v1/internal/model-gateway/authorize")
    assert is_ext_authz_path(
        "/api/v1/internal/model-gateway/authorize/cluster/c1/v1/chat/completions",
        b"/api/v1/internal/model-gateway/authorize/cluster/c1/v1/chat/completions",
    )

    for bad_path, bad_raw in (
        ("/api/v1/internal/model-gateway/authorize/../../users", None),
        ("/api/v1/internal/model-gateway/authorize/cluster/../users", None),
        ("/api/v1/internal/model-gateway/authorize\\foo", None),
        ("/api/v1/internal/model-gateway/authorize\x00/v1/models", None),
        (
            "/api/v1/internal/model-gateway/authorize/v1/models",
            b"/api/v1/internal/model-gateway/authorize/%2e%2e/users",
        ),
        (
            "/api/v1/internal/model-gateway/authorize/v1/models",
            b"/api/v1/internal/model-gateway/authorize/%2E%2E/users",
        ),
        ("/api/v1/internal/model-gateway/authorize/v1/models", b"/api/v1/internal/model-gateway/authorize/%5cfoo"),
        ("/api/v1/internal/model-gateway/authorize/v1/models", b"/api/v1/internal/model-gateway/authorize/%00foo"),
        ("/api/v1/internal/model-gateway/authorize/v1/models", b"/api/v1/internal/model-gateway/authorize/\x00foo"),
        ("/api/v1/internal/model-gateway/authorize/v1/models", b"/api/v1/internal/model-gateway/authorize/../x"),
    ):
        assert is_ext_authz_path(bad_path, bad_raw) is False, (bad_path, bad_raw)


@pytest.mark.asyncio
async def test_pure_asgi_auth_middleware_parity_request_id_audit_reset_and_streaming():
    import httpx
    from fastapi.responses import StreamingResponse

    from llm_d_lens.auth.context import AuthContextMiddleware, current_audit_context

    mini = FastAPI()
    mini.add_middleware(AuthContextMiddleware)

    @mini.post("/api/v1/internal/model-gateway/authorize/v1/chat/completions")
    async def ext_echo(request: Request):
        assert current_audit_context() is None
        return {
            "principal": getattr(request.state, "principal", "unset"),
            "authMode": getattr(request.state, "auth_mode", None),
        }

    @mini.get("/api/v1/stream")
    async def stream_ok():
        async def gen():
            yield b"chunk-1\n"
            yield b"chunk-2\n"

        return StreamingResponse(gen(), media_type="text/plain")

    @mini.get("/api/v1/boom")
    async def boom():
        assert current_audit_context() is not None
        raise RuntimeError("boom")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mini, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        # Empty x-request-id falls back to x-prism-request-id or UUID hex (case-insensitive header).
        r1 = await client.post(
            "/api/v1/internal/model-gateway/authorize/v1/chat/completions",
            headers={"X-Request-Id": "", "X-Prism-Request-Id": "prism-fallback-1"},
        )
        assert r1.status_code == 200
        assert r1.headers.get("x-request-id") == "prism-fallback-1"
        assert r1.json() == {"principal": None, "authMode": "ext_authz"}

        r2 = await client.post(
            "/api/v1/internal/model-gateway/authorize/v1/chat/completions",
            headers={"x-request-id": ""},
        )
        assert r2.status_code == 200
        assert len(r2.headers.get("x-request-id", "")) == 32

        # Streaming responses pass through with x-request-id preserved.
        r_stream = await client.get("/api/v1/stream", headers={"x-request-id": "stream-req-1"})
        assert r_stream.status_code == 200
        assert r_stream.headers.get("x-request-id") == "stream-req-1"
        assert r_stream.text == "chunk-1\nchunk-2\n"

        # Unhandled exception still resets AuditContext via finally.
        r_boom = await client.get("/api/v1/boom", headers={"x-request-id": "boom-1"})
        assert r_boom.status_code == 500
        assert current_audit_context() is None


@pytest.mark.asyncio
async def test_web_entry_middleware_bypasses_rate_limit_only_for_ext_authz(tmp_path):
    import httpx

    from llm_d_lens.api.web import WebEntryMiddleware

    mini = FastAPI()
    mini.add_middleware(WebEntryMiddleware, frontend_dist=tmp_path, rate_limit=2)

    @mini.post("/api/v1/internal/model-gateway/authorize/v1/chat/completions")
    async def ext_ok():
        return {"ok": True}

    @mini.get("/api/v1/users")
    async def users_ok():
        return {"ok": True}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mini, client=("192.0.2.99", 12345)),
        base_url="http://testserver",
    ) as client:
        for _ in range(10):
            res = await client.post("/api/v1/internal/model-gateway/authorize/v1/chat/completions", json={"m": 1})
            assert res.status_code == 200
            assert "ratelimit-limit" not in res.headers

        # Encoded traversal falls closed into WebEntryMiddleware's rate limiter.
        assert (await client.get("/api/v1/internal/model-gateway/authorize/%2e%2e/users")).status_code == 404
        assert (await client.get("/api/v1/users")).status_code == 200
        limited = await client.get("/api/v1/users")
        assert limited.status_code == 429


@pytest.mark.asyncio
async def test_serving_port_middleware_records_port_and_tls(monkeypatch):
    from llm_d_lens.api.main import _ServingPortMiddleware
    from llm_d_lens.infrastructure.network import hostinfo

    monkeypatch.setattr(hostinfo, "_SERVING_PORT", None)
    monkeypatch.setattr(hostinfo, "_SERVING_TLS", False)
    called = False

    async def downstream(_scope, _receive, _send):
        nonlocal called
        called = True

    mw = _ServingPortMiddleware(downstream)
    await mw(
        {"type": "http", "scheme": "https", "server": ("127.0.0.1", 9443)},
        lambda: None,
        lambda _msg: None,
    )
    assert called is True
    assert hostinfo.current_serving_port() == 9443
    assert hostinfo.current_serving_tls() is True


def test_resolve_route_permission_ext_authz_fast_path_and_edge_cases():
    from llm_d_lens.auth.routes import PUBLIC, resolve_route_permission

    assert resolve_route_permission("POST", "/api/v1/internal/model-gateway/authorize") == (True, PUBLIC)
    assert resolve_route_permission("GET", "/api/v1/internal/model-gateway/authorize/cluster/c1/v1/models") == (
        True,
        PUBLIC,
    )
    # Trailing slash without rest does not match authorize/{rest:path} (.+)
    assert resolve_route_permission("POST", "/api/v1/internal/model-gateway/authorize/") == (False, None)
    assert resolve_route_permission("OPTIONS", "/api/v1/internal/model-gateway/authorize") == (False, None)
    assert resolve_route_permission("GET", "/api/v1/internal/model-gateway/authorize-evil") == (False, None)


@pytest.mark.asyncio
async def test_ext_authz_fast_paths_skip_when_root_path_non_empty(tmp_path):
    from llm_d_lens.api.web import WebEntryMiddleware
    from llm_d_lens.auth.context import AuthContextMiddleware, is_ext_authz_path

    assert (
        is_ext_authz_path(
            "/api/v1/internal/model-gateway/authorize",
            b"/api/v1/internal/model-gateway/authorize",
            root_path="/sub",
        )
        is False
    )

    seen_scopes: list[dict] = []

    async def downstream(scope, _receive, send):
        seen_scopes.append(dict(scope))
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})

    auth_mw = AuthContextMiddleware(downstream)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/internal/model-gateway/authorize/v1/chat/completions",
        "raw_path": b"/api/v1/internal/model-gateway/authorize/v1/chat/completions",
        "root_path": "/sub",
        "headers": [],
        "query_string": b"",
        "client": ("127.0.0.1", 12345),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict] = []

    async def send(msg):
        sent.append(msg)

    await auth_mw(dict(scope), receive, send)
    assert seen_scopes[0].get("state", {}).get("auth_mode") is None

    web_mw = WebEntryMiddleware(downstream, frontend_dist=tmp_path, rate_limit=1)
    sent.clear()
    await web_mw(dict(scope), receive, send)
    start_headers = {k.lower(): v for k, v in sent[0]["headers"]}
    assert b"ratelimit-limit" in start_headers
    sent.clear()
    await web_mw(dict(scope), receive, send)
    assert sent[0]["status"] == 429
