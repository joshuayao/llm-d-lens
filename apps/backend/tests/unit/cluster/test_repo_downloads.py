"""Tests for llm-d / llm-d-benchmark repo downloads (wizard Software Versions step)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.cluster import registry, repo_downloads, service
from llm_d_lens.cluster.settings import ClusterSettings
from llm_d_lens.infrastructure.process import CommandResult

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LENS_CACHE_DIR", str(tmp_path / "cache"))
    yield


@pytest.fixture(autouse=True)
def _reset_status():
    repo_downloads._status.clear()
    yield
    repo_downloads._status.clear()


def _fake_git_success(argv, timeout=None, cancel_event=None, env=None):
    # Simulate Git commands without network access. A clone of the shared
    # mirror creates the checkout's `.git` at the destination; rev-parse
    # resolves a commit; init creates a valid bare mirror.
    if "init" in argv:
        Path(argv[-1], "HEAD").parent.mkdir(parents=True, exist_ok=True)
        Path(argv[-1], "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        return CommandResult(tuple(argv), 0, "", "")
    if "clone" in argv:
        dest = argv[-1]
        Path(dest, ".git").mkdir(parents=True, exist_ok=True)
        return CommandResult(tuple(argv), 0, "", "")
    return CommandResult(tuple(argv), 0, "a" * 40 if "rev-parse" in argv else "", "")


def test_repo_dir_is_stable_and_sanitizes_ref():
    path_a = repo_downloads.repo_dir("llm-d", "feature/foo")
    path_b = repo_downloads.repo_dir("llm-d", "feature/foo")
    assert path_a == path_b
    assert "/" not in path_a.name


@pytest.mark.asyncio
async def test_ensure_downloaded_clones_when_not_cached(monkeypatch):
    monkeypatch.setattr(repo_downloads, "run_sync", _fake_git_success)
    path = await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "v0.2.0")
    assert path.name == "a" * 40
    assert (path / ".git").exists()
    status = repo_downloads.get_status("cluster-1", "llm-d")
    assert status.state == "ready"
    assert status.path == str(path)


@pytest.mark.asyncio
async def test_ensure_downloaded_reuses_existing_cache(monkeypatch):
    calls = []

    def _tracking(argv, timeout=None, cancel_event=None, env=None):
        calls.append(argv)
        return _fake_git_success(argv, timeout, cancel_event, env)

    monkeypatch.setattr(repo_downloads, "run_sync", _tracking)
    await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "v0.2.0")
    previous_calls = len(calls)
    await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "a" * 40)
    assert len(calls) == previous_calls  # immutable commits work without fetching


@pytest.mark.asyncio
async def test_ensure_downloaded_records_failure(monkeypatch):
    def _fail(argv, timeout=None, cancel_event=None, env=None):
        return CommandResult(tuple(argv), 1, "", "not found")

    monkeypatch.setattr(repo_downloads, "run_sync", _fail)
    with pytest.raises(RuntimeError):
        await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "bogus-ref")
    status = repo_downloads.get_status("cluster-1", "llm-d")
    assert status.state == "failed"
    assert status.error


@pytest.mark.asyncio
async def test_cached_tag_does_not_touch_the_network(monkeypatch):
    commit = "c" * 40
    mirror = repo_downloads.repo_dir("llm-d", "v1.0.0").parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    destination = repo_downloads.repo_dir("llm-d", commit)
    (destination / ".git").mkdir(parents=True, exist_ok=True)
    calls: list[list[str]] = []

    def fake(argv, timeout=None, cancel_event=None, env=None):
        calls.append(list(argv))
        if "rev-parse" in argv:
            if "refs/heads/" in " ".join(argv):
                return CommandResult(tuple(argv), 1, "", "")
            return CommandResult(tuple(argv), 0, commit, "")
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    path = await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "v1.0.0")

    assert path == destination
    assert not any("fetch" in call or "clone" in call for call in calls)
    status = repo_downloads.get_status("cluster-1", "llm-d")
    assert status.message == f"Using cached v1.0.0 ({commit[:12]})"


@pytest.mark.asyncio
async def test_missing_tag_fetches_only_that_refspec_with_low_speed_options(monkeypatch):
    commit = "d" * 40
    mirror = repo_downloads.repo_dir("llm-d", "v1.2.3").parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    state = {"fetched": False}
    calls: list[list[str]] = []

    def fake(argv, timeout=None, cancel_event=None, env=None):
        calls.append(list(argv))
        if "init" in argv:
            Path(argv[-1], "HEAD").parent.mkdir(parents=True, exist_ok=True)
            Path(argv[-1], "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            return CommandResult(tuple(argv), 0, "", "")
        if "rev-parse" in argv:
            return CommandResult(tuple(argv), 0 if state["fetched"] else 1, commit if state["fetched"] else "", "")
        if "fetch" in argv:
            state["fetched"] = True
            return CommandResult(tuple(argv), 0, "", "")
        if "clone" in argv:
            Path(argv[-1], ".git").mkdir(parents=True, exist_ok=True)
            return CommandResult(tuple(argv), 0, "", "")
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "v1.2.3")

    fetches = [call for call in calls if "fetch" in call]
    assert len(fetches) == 1
    fetch = fetches[0]
    assert "+refs/tags/v1.2.3:refs/tags/v1.2.3" in fetch
    assert "--no-tags" in fetch
    assert "http.lowSpeedLimit=1000" in fetch
    assert "http.lowSpeedTime=30" in fetch
    assert "refs/*" not in fetch


@pytest.mark.asyncio
async def test_branch_ref_refreshes_even_when_checkout_exists(monkeypatch):
    commit = "e" * 40
    mirror = repo_downloads.repo_dir("llm-d", "main").parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    destination = repo_downloads.repo_dir("llm-d", commit)
    (destination / ".git").mkdir(parents=True, exist_ok=True)
    calls: list[list[str]] = []

    def fake(argv, timeout=None, cancel_event=None, env=None):
        calls.append(list(argv))
        if "rev-parse" in argv:
            if "refs/tags/main" in " ".join(argv):
                return CommandResult(tuple(argv), 1, "", "")
            return CommandResult(tuple(argv), 0, commit, "")
        if "fetch" in argv:
            return CommandResult(tuple(argv), 0, "", "")
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "main")

    fetches = [call for call in calls if "fetch" in call]
    assert len(fetches) == 1
    assert "+refs/heads/main:refs/heads/main" in fetches[0]


@pytest.mark.asyncio
async def test_cancel_downloads_sets_the_event_and_cancels_the_task():
    started = asyncio.Event()

    async def _worker():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(_worker())
    repo_downloads.track_download_task("cluster-cancel", task)
    await started.wait()

    repo_downloads.cancel_downloads("cluster-cancel")

    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled()


@pytest.mark.asyncio
async def test_download_record_ignores_a_cluster_deleted_mid_download(monkeypatch):
    import importlib

    from llm_d_lens.cluster.errors import ClusterOverviewError

    cluster_router = importlib.import_module("llm_d_lens.cluster.router")

    async def fake_ensure(cluster_id, repo, ref):
        return Path("/cache/llm-d/v1.0.0")

    def gone(*_args, **_kwargs):
        raise ClusterOverviewError("Unknown cluster", status_code=404, code="cluster_not_found")

    monkeypatch.setattr(repo_downloads, "ensure_downloaded", fake_ensure)
    monkeypatch.setattr(service, "record_repo_download", gone)

    await cluster_router._download_and_record("deleted-cluster", "llm-d", "v1.0.0")


@pytest.mark.asyncio
async def test_explicit_tag_ref_does_not_fall_back_to_a_branch(monkeypatch):
    commit = "f" * 40
    mirror = repo_downloads.repo_dir("llm-d", "refs/tags/v9.9.9").parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake(argv, timeout=None, cancel_event=None, env=None):
        calls.append(list(argv))
        if "rev-parse" in argv:
            if "refs/heads/" in " ".join(argv):
                return CommandResult(tuple(argv), 1, "", "")
            return CommandResult(tuple(argv), 0, commit, "")
        if "fetch" in argv:
            return CommandResult(tuple(argv), 1, "", "fatal: couldn't find remote ref refs/tags/v9.9.9")
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    with pytest.raises(RuntimeError):
        await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "refs/tags/v9.9.9")

    fetches = [call for call in calls if "fetch" in call]
    assert len(fetches) == 1
    assert "+refs/tags/v9.9.9:refs/tags/v9.9.9" in fetches[0]


@pytest.mark.asyncio
async def test_unadvertised_commit_falls_back_to_branches_and_tags_only(monkeypatch):
    commit = "1" * 40
    mirror = repo_downloads.repo_dir("llm-d", commit).parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    calls: list[list[str]] = []
    envs: list[dict | None] = []

    def fake(argv, timeout=None, cancel_event=None, env=None):
        calls.append(list(argv))
        envs.append(env)
        if "rev-parse" in argv:
            return CommandResult(tuple(argv), 0, commit, "")
        if "fetch" in argv:
            if commit in argv:
                return CommandResult(tuple(argv), 1, "", "fatal: not our ref")
            return CommandResult(tuple(argv), 0, "", "")
        if "clone" in argv:
            Path(argv[-1], ".git").mkdir(parents=True, exist_ok=True)
            return CommandResult(tuple(argv), 0, "", "")
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    await repo_downloads.ensure_downloaded("cluster-1", "llm-d", commit)

    fetches = [call for call in calls if "fetch" in call]
    refspecs = {call[-1] for call in fetches}
    assert "+refs/heads/*:refs/heads/*" in refspecs
    assert "+refs/tags/*:refs/tags/*" in refspecs
    assert all("refs/pull" not in " ".join(call) for call in fetches)
    assert envs and envs[0]["LC_ALL"] == "C"


@pytest.mark.asyncio
async def test_interrupted_mirror_init_is_recreated_atomically(monkeypatch):
    mirror = repo_downloads.repo_dir("llm-d", "v3.0.0").parent / "mirror.git"
    mirror.mkdir(parents=True, exist_ok=True)  # no HEAD: interrupted init

    def fake(argv, timeout=None, cancel_event=None, env=None):
        if "init" in argv:
            Path(argv[-1], "HEAD").parent.mkdir(parents=True, exist_ok=True)
            Path(argv[-1], "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        if "rev-parse" in argv:
            return CommandResult(tuple(argv), 0, "2" * 40, "")
        if "clone" in argv:
            Path(argv[-1], ".git").mkdir(parents=True, exist_ok=True)
        return CommandResult(tuple(argv), 0, "", "")

    monkeypatch.setattr(repo_downloads, "run_sync", fake)

    path = await repo_downloads.ensure_downloaded("cluster-1", "llm-d", "v3.0.0")

    assert (mirror / "HEAD").is_file()
    assert path.name == "2" * 40


def test_registry_clears_stale_repo_path_when_ref_changes_without_new_path(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "cluster_settings", ClusterSettings(tmp_path / "sessions", "llm-d-bench-", tmp_path))
    cluster = registry.create_cluster("c1", "", "kubeconfig: {}", llm_d_ref="v0.2.0")
    repo_path = str(tmp_path / "repo" / "v0.2.0")
    with_path = registry.update_cluster(cluster.id, llm_d_ref="v0.2.0", llm_d_repo_path=repo_path)
    assert with_path.llm_d_repo_path == repo_path

    # Changing the ref alone (no accompanying path) must drop the stale path.
    changed_ref = registry.update_cluster(with_path.id, llm_d_ref="main")
    assert changed_ref.llm_d_ref == "main"
    assert changed_ref.llm_d_repo_path is None


def test_service_record_repo_download_persists_path(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "cluster_settings", ClusterSettings(tmp_path / "sessions", "llm-d-bench-", tmp_path))
    cluster = registry.create_cluster("c1", "", "kubeconfig: {}")
    updated = service.record_repo_download(cluster.id, llm_d_ref="v0.3.0", llm_d_repo_path="/cache/llm-d/v0.3.0")
    assert updated.llm_d_ref == "v0.3.0"
    assert updated.llm_d_repo_path == "/cache/llm-d/v0.3.0"


def test_software_downloads_endpoints_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "cluster_settings", ClusterSettings(tmp_path / "sessions", "llm-d-bench-", tmp_path))
    cluster = registry.create_cluster("c1", "", "kubeconfig: {}")

    async def _fake_ensure_downloaded(cluster_id, repo, ref):
        repo_downloads._set_status(cluster_id, repo, ref=ref, state="ready", path=f"/cache/{repo}/{ref}", error=None)
        from pathlib import Path

        return Path(f"/cache/{repo}/{ref}")

    monkeypatch.setattr(repo_downloads, "ensure_downloaded", _fake_ensure_downloaded)

    response = client.post(
        f"/api/cluster/clusters/{cluster.id}/software-downloads",
        json={"llmDRef": "v0.2.0", "llmDBenchmarkRef": "main"},
    )
    assert response.status_code == 202

    # Downloads run as fire-and-forget background tasks; give them a tick.
    asyncio.run(asyncio.sleep(0.05))

    status_response = client.get(f"/api/cluster/clusters/{cluster.id}/software-downloads")
    assert status_response.status_code == 200
    body = status_response.json()
    assert body["llmD"]["state"] == "ready"
    assert body["llmDBenchmark"]["state"] == "ready"

    # The request body is ignored: downloads always follow the Lens stack profile.
    from llm_d_lens import versions

    updated_cluster = registry.get_cluster(cluster.id)
    assert updated_cluster.llm_d_repo_path == f"/cache/llm-d/{versions.stack().llm_d}"
    assert updated_cluster.llm_d_lensmark_repo_path == f"/cache/llm-d-benchmark/{versions.stack().llm_d_lensmark}"
