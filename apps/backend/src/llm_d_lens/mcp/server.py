"""Builds the MCP ``Server`` from the tool registry; shared by the HTTP route and the stdio entry point."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from mcp.server.lowlevel import Server
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

from .context import ToolContext, scopes_from_env
from .lens_api import LensApiError
from .registry import all_tools, call_tool, upstream_error

ContextFactory = Callable[[], Awaitable[ToolContext]]

SERVER_NAME = "llm-d-lens"
SERVER_VERSION = "2.0.0"


@functools.lru_cache(maxsize=1)
def build_commit() -> str | None:
    """Return short git commit from env or the enclosing .git directory, if available."""
    for env_key in ("LENS_BUILD_COMMIT", "GIT_COMMIT"):
        value = (os.environ.get(env_key) or "").strip()
        if value:
            return value[:12]
    for parent in Path(__file__).resolve().parents:
        git_dir = parent / ".git"
        if git_dir.is_file():
            text = git_dir.read_text(encoding="utf-8", errors="ignore").strip()
            if text.startswith("gitdir:"):
                git_dir = (parent / text.split(":", 1)[1].strip()).resolve()
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            continue
        head = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if head.startswith("ref:"):
            ref_name = head.split(":", 1)[1].strip()
            ref_file = git_dir / ref_name
            if ref_file.is_file():
                commit = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                return commit[:12] if commit else None
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("#") or " " not in line:
                        continue
                    sha, ref = line.split(" ", 1)
                    if ref.strip() == ref_name:
                        return sha[:12]
            return None
        return head[:12] if head else None
    return None


def server_version() -> str:
    commit = build_commit()
    return f"{SERVER_VERSION}+{commit}" if commit else SERVER_VERSION


def server_info(scopes: Iterable[str]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": SERVER_NAME,
        "version": server_version(),
        "profiles": sorted(scopes),
    }
    commit = build_commit()
    if commit:
        info["commit"] = commit
    return info


def build_server(context: ContextFactory) -> Server:
    server = Server(SERVER_NAME, version=server_version())

    @server.list_tools()
    async def list_tools():
        return [
            Tool(
                name=spec.name,
                description=spec.description,
                inputSchema=spec.input_schema(),
                annotations=ToolAnnotations(
                    readOnlyHint=spec.read_only,
                    destructiveHint=spec.destructive,
                    idempotentHint=spec.idempotent,
                    openWorldHint=spec.open_world,
                ),
            )
            for spec in all_tools(scopes_from_env())
        ]

    @server.call_tool(validate_input=False)
    async def handle(name, arguments):
        try:
            ctx = await context()
        except LensApiError as error:
            payload, is_error = upstream_error(error).payload(), True
        else:
            payload, is_error = await call_tool(ctx, name, arguments or {})
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(payload, separators=(",", ":")))], isError=is_error
        )

    return server
