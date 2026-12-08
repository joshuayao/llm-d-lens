"""Tests for the kubectl discovery-cache helpers in ``llm_d_lens.infrastructure.process``."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from llm_d_lens.infrastructure import process as process_module
from llm_d_lens.infrastructure.process import (
    ShellClient,
    _with_kubectl_cache_dir,
    invalidate_kubectl_discovery_cache,
    kubectl_cache_dir,
)


def test_kubectl_cache_dir_is_keyed_by_kubeconfig(tmp_path):
    dir_a = kubectl_cache_dir(str(tmp_path / "cluster-a.kubeconfig"))
    dir_b = kubectl_cache_dir(str(tmp_path / "cluster-b.kubeconfig"))
    assert dir_a != dir_b
    # Deterministic: same kubeconfig always resolves to the same cache dir.
    assert dir_a == kubectl_cache_dir(str(tmp_path / "cluster-a.kubeconfig"))


def test_kubectl_cache_dir_uses_the_configured_cache_root(tmp_path, monkeypatch):
    configured = tmp_path / "configured-cache"
    monkeypatch.setenv("LENS_CACHE_DIR", str(configured))

    cache_dir = kubectl_cache_dir(str(tmp_path / "cluster-a.kubeconfig"))

    assert cache_dir.is_relative_to(configured.resolve())
    assert cache_dir.parent.name == "kube-cache"


def test_with_kubectl_cache_dir_matches_kubectl_cache_dir_helper(tmp_path):
    kubeconfig = str(tmp_path / "cluster-a.kubeconfig")
    argv = _with_kubectl_cache_dir(["kubectl", "get", "pods"], {"KUBECONFIG": kubeconfig})
    expected = f"--cache-dir={kubectl_cache_dir(kubeconfig)}"
    assert argv[1] == expected


def test_spawn_with_executable_keeps_arguments_literal(tmp_path):
    script = tmp_path / "record-argument.sh"
    marker = tmp_path / "injected"
    output = tmp_path / "captured.txt"
    payload = f"; touch {marker}; #"
    script.write_text('#!/bin/sh\nprintf "%s" "$1" > "$2"\n', encoding="utf-8")
    script.chmod(0o755)

    async def run() -> int:
        process = await ShellClient().spawn_with_executable(script, [payload, str(output)])
        return await process.wait()

    assert asyncio.run(run()) == 0
    assert output.read_text(encoding="utf-8") == payload
    assert not marker.exists()


def test_invalidate_kubectl_discovery_cache_removes_discovery_and_http_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kubeconfig = str(tmp_path / "cluster-a.kubeconfig")
    cache_dir = kubectl_cache_dir(kubeconfig)
    discovery_dir = cache_dir / "discovery" / "some-server"
    http_dir = cache_dir / "http"
    other_dir = cache_dir / "not-a-cache-subdir"
    discovery_dir.mkdir(parents=True)
    http_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)
    (discovery_dir / "servergroups.json").write_text("{}")
    (http_dir / "entry").write_text("cached")
    (other_dir / "keep-me").write_text("unrelated")

    invalidate_kubectl_discovery_cache(kubeconfig)

    assert not (cache_dir / "discovery").exists()
    assert not (cache_dir / "http").exists()
    assert other_dir.exists()  # unrelated cache-dir contents are left alone


def test_invalidate_kubectl_discovery_cache_is_a_noop_when_nothing_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Should not raise even though the cache dir was never created.
    invalidate_kubectl_discovery_cache(str(tmp_path / "never-used.kubeconfig"))


def test_run_sync_writes_large_input_after_a_slow_child_read(monkeypatch):
    payload = "x" * 200_000

    result = process_module.run_sync(
        ["bash", "-c", "sleep 0.5; cat | wc -c"],
        input=payload,
        timeout=10,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == str(len(payload))


def test_run_sync_and_run_work_when_group_isolation_is_unsupported(monkeypatch):
    class _Host:
        def group_spawn_kwargs(self):
            raise NotImplementedError("no process groups")

    monkeypatch.setattr(process_module, "current_host", lambda: _Host())

    sync = process_module.run_sync(["bash", "-c", "printf ok"])
    async_result = asyncio.run(process_module.shell.run(["bash", "-c", "printf ok"]))

    assert sync.stdout == "ok"
    assert async_result.stdout == "ok"


def test_async_run_cancellation_kills_the_process_group(monkeypatch):
    terminated: list[int] = []
    real_terminate = process_module._terminate_process_group

    def _record(process):
        terminated.append(process.pid)
        real_terminate(process)

    monkeypatch.setattr(process_module, "_terminate_process_group", _record)

    async def _run() -> None:
        task = asyncio.create_task(process_module.shell.run(["bash", "-c", "sleep 30"], timeout=60))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())

    assert terminated


def test_run_sync_timeout_kills_the_whole_process_group(monkeypatch):
    terminated: list[int] = []
    real_terminate = process_module._terminate_process_group

    def _record(process):
        terminated.append(process.pid)
        real_terminate(process)

    monkeypatch.setattr(process_module, "_terminate_process_group", _record)
    started = time.monotonic()

    with pytest.raises(process_module.CommandTimeoutError):
        process_module.run_sync(["bash", "-c", "sleep 5"], timeout=0.3)

    assert time.monotonic() - started < 3
    assert terminated
