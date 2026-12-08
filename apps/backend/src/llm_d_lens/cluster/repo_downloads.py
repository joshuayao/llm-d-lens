"""Download and cache llm-d / llm-d-benchmark source checkouts pinned to a
specific ref (branch, tag, or commit SHA) selected in the cluster-creation
wizard's "Software Versions" step.

Here we only need the requested ref's source tree fetched once and its path
remembered against the cluster record, so any other module (evaluate,
monitoring, ...) that later needs "the llm-d ref this cluster was configured
with" can resolve it from the cluster record instead of re-downloading.

Downloads are keyed by source URL and resolved commit. Branches are refreshed;
immutable commits can be reused offline. A per-repository file lock serializes
publication across concurrent requests and processes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Literal

from llm_d_lens.infrastructure.hostos import current_host
from llm_d_lens.infrastructure.process import CommandCancelledError, run_sync
from llm_d_lens.infrastructure.storage.paths import storage_path

logger = logging.getLogger(__name__)

RepoName = Literal["llm-d", "llm-d-benchmark"]
DownloadState = Literal["idle", "downloading", "ready", "failed"]

REPO_URLS: dict[RepoName, str] = {
    "llm-d": "https://github.com/llm-d/llm-d.git",
    "llm-d-benchmark": "https://github.com/llm-d/llm-d-benchmark.git",
}


_CLONE_TIMEOUT_SECONDS = 300.0
_COMMIT = re.compile(r"[0-9a-fA-F]{40}")
_NETWORK_CONFIG = ("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30")
_LOCK_POLL_SECONDS = 0.2


def cache_root() -> Path:
    """Root cache directory under LENS_CACHE_DIR."""
    return storage_path("cache", "repos")


def repo_dir(repo: RepoName, ref: str) -> Path:
    """URL-isolated location for a commit (or an unambiguous ref placeholder)."""
    source = hashlib.sha256(REPO_URLS[repo].encode()).hexdigest()
    name = ref.lower() if _COMMIT.fullmatch(ref) else "ref-" + hashlib.sha256(ref.encode()).hexdigest()
    return cache_root() / repo / source / name


class _DownloadCancelledError(RuntimeError):
    """The cluster was deleted while its download waited or fetched."""


def _git(*args: str, cancel_event: Event | None = None, network: bool = False) -> str:
    argv = ["git", *(_NETWORK_CONFIG if network else ()), *args]
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    result = run_sync(argv, timeout=_CLONE_TIMEOUT_SECONDS, cancel_event=cancel_event, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Git source download failed")
    return result.stdout.strip()


def _try_git(*args: str) -> str | None:
    try:
        return _git(*args)
    except RuntimeError:
        return None


def _rev_parse(mirror: Path, revision: str) -> str | None:
    commit = _try_git("--git-dir", str(mirror), "rev-parse", "--verify", "--end-of-options", revision)
    return commit if commit and _COMMIT.fullmatch(commit) else None


def _ref_kind(mirror: Path, ref: str) -> tuple[Literal["tag", "branch", "commit"], str]:
    if _COMMIT.fullmatch(ref):
        return "commit", ref
    if ref.startswith("refs/tags/"):
        return "tag", ref[len("refs/tags/") :]
    if ref.startswith("refs/heads/"):
        return "branch", ref[len("refs/heads/") :]
    if mirror.is_dir() and _rev_parse(mirror, f"refs/heads/{ref}^{{commit}}"):
        return "branch", ref
    if mirror.is_dir() and _rev_parse(mirror, f"refs/tags/{ref}^{{commit}}"):
        return "tag", ref
    # Unknown refs default to a tag; a non-explicit fetch retries as a branch
    # when the remote has no such tag, so ordinary branches still refresh.
    return "tag", ref


def _mirror_valid(mirror: Path) -> bool:
    return (mirror / "HEAD").is_file()


def _initialize_mirror(root: Path, repo: RepoName, *, cancel_event: Event | None) -> None:
    """Create a bare mirror atomically; an interrupted init never leaves mirror.git."""
    mirror = root / "mirror.git"
    with TemporaryDirectory(prefix="mirror-", dir=root) as temporary:
        staging = Path(temporary) / "mirror.git"
        _git("init", "--quiet", "--bare", str(staging), cancel_event=cancel_event)
        _git(
            "--git-dir",
            str(staging),
            "remote",
            "add",
            "origin",
            REPO_URLS[repo],
            cancel_event=cancel_event,
        )
        staging.rename(mirror)


def _refspec(kind: Literal["tag", "branch", "commit"], name: str) -> str:
    if kind == "tag":
        return f"+refs/tags/{name}:refs/tags/{name}"
    if kind == "branch":
        return f"+refs/heads/{name}:refs/heads/{name}"
    return name


def _cleanup_tmp_packs(mirror: Path) -> None:
    """Remove leftovers from an interrupted fetch (git reports tmp_pack_*)."""
    pack_dir = mirror / "objects" / "pack"
    if not pack_dir.is_dir():
        return
    for pattern in ("tmp_pack_*", "*.tmp"):
        for path in pack_dir.glob(pattern):
            with contextlib.suppress(OSError):
                path.unlink()


def _acquire_lock(handle: object, cancel_event: Event | None) -> None:
    while not current_host().try_lock(handle, blocking=False):
        if cancel_event is not None and cancel_event.is_set():
            raise _DownloadCancelledError("Download cancelled")
        time.sleep(_LOCK_POLL_SECONDS)


def _download_snapshot(
    repo: RepoName,
    ref: str,
    *,
    cancel_event: Event | None = None,
    on_cache_hit: Callable[[str], None] | None = None,
) -> Path:
    destination = repo_dir(repo, ref)
    root = destination.parent
    root.mkdir(parents=True, exist_ok=True)
    with (root / "download.lock").open("a") as lock:
        _acquire_lock(lock, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise _DownloadCancelledError("Download cancelled")
        if _COMMIT.fullmatch(ref) and (destination / ".git").is_dir():
            if on_cache_hit is not None:
                on_cache_hit(ref)
            return destination
        mirror = root / "mirror.git"
        kind, name = _ref_kind(mirror, ref)
        if kind in {"tag", "commit"}:
            local_commit = _rev_parse(mirror, f"{ref}^{{commit}}") if mirror.is_dir() else None
            if local_commit:
                cached = repo_dir(repo, local_commit)
                if (cached / ".git").is_dir():
                    if on_cache_hit is not None:
                        on_cache_hit(local_commit)
                    return cached
        try:
            if mirror.is_dir() and not _mirror_valid(mirror):
                shutil.rmtree(mirror, ignore_errors=True)
            if not mirror.is_dir():
                _initialize_mirror(root, repo, cancel_event=cancel_event)
            else:
                remote = _try_git("--git-dir", str(mirror), "remote", "get-url", "origin")
                if not remote:
                    _git(
                        "--git-dir",
                        str(mirror),
                        "remote",
                        "add",
                        "origin",
                        REPO_URLS[repo],
                        cancel_event=cancel_event,
                    )
            try:
                _git(
                    "--git-dir",
                    str(mirror),
                    "fetch",
                    "--quiet",
                    "--force",
                    "--no-tags",
                    "origin",
                    _refspec(kind, name),
                    cancel_event=cancel_event,
                    network=True,
                )
            except RuntimeError as error:
                message = str(error).lower()
                explicit_tag = ref.startswith("refs/tags/")
                if kind == "commit":
                    # Some remotes reject unadvertised wants; fetch every
                    # branch/tag ref instead (never refs/pull).
                    for refspec in (
                        "+refs/heads/*:refs/heads/*",
                        "+refs/tags/*:refs/tags/*",
                    ):
                        _git(
                            "--git-dir",
                            str(mirror),
                            "fetch",
                            "--quiet",
                            "--force",
                            "--no-tags",
                            "origin",
                            refspec,
                            cancel_event=cancel_event,
                            network=True,
                        )
                elif kind == "tag" and not explicit_tag and "couldn't find remote ref" in message:
                    kind = "branch"
                    _git(
                        "--git-dir",
                        str(mirror),
                        "fetch",
                        "--quiet",
                        "--force",
                        "--no-tags",
                        "origin",
                        _refspec(kind, name),
                        cancel_event=cancel_event,
                        network=True,
                    )
                else:
                    raise
            commit = _git(
                "--git-dir",
                str(mirror),
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{ref}^{{commit}}",
                cancel_event=cancel_event,
            )
            if not _COMMIT.fullmatch(commit):
                raise RuntimeError("Git did not resolve a commit")
            destination = repo_dir(repo, commit)
            if not (destination / ".git").is_dir():
                with TemporaryDirectory(prefix="checkout-", dir=root) as temporary:
                    staging = Path(temporary) / "checkout"
                    _git(
                        "clone",
                        "--quiet",
                        "--shared",
                        "--no-checkout",
                        "--",
                        str(mirror),
                        str(staging),
                        cancel_event=cancel_event,
                    )
                    _git(
                        "-C",
                        str(staging),
                        "checkout",
                        "--quiet",
                        "--detach",
                        commit,
                        cancel_event=cancel_event,
                    )
                    staging.rename(destination)
            return destination
        except (CommandCancelledError, _DownloadCancelledError):
            _cleanup_tmp_packs(mirror)
            raise
        except Exception:
            _cleanup_tmp_packs(mirror)
            raise


def download_snapshot(
    repo: RepoName,
    ref: str,
    *,
    cancel_event: Event | None = None,
    on_cache_hit: Callable[[str], None] | None = None,
) -> Path:
    """Fetch a source snapshot synchronously using the shared managed cache."""
    ref = ref.strip()
    if not ref or ref.startswith("-"):
        raise ValueError("A nonempty Git ref is required")
    return _download_snapshot(repo, ref, cancel_event=cancel_event, on_cache_hit=on_cache_hit)


@dataclass
class DownloadStatus:
    repo: RepoName
    ref: str = ""
    state: DownloadState = "idle"
    path: str | None = None
    error: str | None = None
    message: str | None = None

    def as_dict(self) -> dict:
        return {
            "repo": self.repo,
            "ref": self.ref,
            "state": self.state,
            "path": self.path,
            "error": self.error,
            "message": self.message,
        }


_status_lock = Lock()
_status: dict[tuple[str, RepoName], DownloadStatus] = {}
_cancel_lock = Lock()
_cancel_events: dict[str, set[Event]] = {}
_tasks: dict[str, set[asyncio.Task]] = {}


def cancel_downloads(cluster_id: str) -> None:
    """Cancel in-flight downloads for a deleted/discarded cluster.

    Sets each thread's cancellation event (the worker checks it between steps
    and while waiting for the shared lock) and cancels the asyncio tasks so a
    deleted draft cannot keep the per-repository lock.
    """
    with _cancel_lock:
        events = list(_cancel_events.get(cluster_id, ()))
        tasks = list(_tasks.get(cluster_id, ()))
    for event in events:
        event.set()
    for task in tasks:
        task.cancel()


def track_download_task(cluster_id: str, task: asyncio.Task) -> None:
    """Remember a background download task so deletion can cancel it."""
    with _cancel_lock:
        _tasks.setdefault(cluster_id, set()).add(task)

    def _done(_task: asyncio.Task) -> None:
        with _cancel_lock:
            bucket = _tasks.get(cluster_id)
            if bucket is not None:
                bucket.discard(task)
                if not bucket:
                    _tasks.pop(cluster_id, None)

    task.add_done_callback(_done)


def get_status(cluster_id: str, repo: RepoName) -> DownloadStatus:
    with _status_lock:
        existing = _status.get((cluster_id, repo))
        return existing if existing is not None else DownloadStatus(repo=repo)


def _set_status(cluster_id: str, repo: RepoName, **updates: object) -> None:
    with _status_lock:
        current = _status.get((cluster_id, repo)) or DownloadStatus(repo=repo)
        for key, value in updates.items():
            setattr(current, key, value)
        _status[(cluster_id, repo)] = current


async def ensure_downloaded(cluster_id: str, repo: RepoName, ref: str) -> Path:
    """Resolve a ref and publish an immutable checkout under a shared cache lock."""
    ref = ref.strip()
    _set_status(cluster_id, repo, ref=ref, state="downloading", path=None, error=None, message=None)
    cancel_event = Event()
    with _cancel_lock:
        _cancel_events.setdefault(cluster_id, set()).add(cancel_event)

    def _cached(commit: str) -> None:
        _set_status(
            cluster_id,
            repo,
            message=f"Using cached {ref} ({commit[:12]})",
        )

    try:
        dest = await asyncio.to_thread(
            download_snapshot,
            repo,
            ref,
            cancel_event=cancel_event,
            on_cache_hit=_cached,
        )
    except (asyncio.CancelledError, _DownloadCancelledError, CommandCancelledError):
        _set_status(cluster_id, repo, ref=ref, state="idle", path=None, error=None, message="Download cancelled")
        raise
    except Exception as error:
        logger.exception("event=repo_download_failed repo=%s ref=%s cluster_id=%s", repo, ref, cluster_id)
        _set_status(cluster_id, repo, ref=ref, state="failed", path=None, error=str(error), message=None)
        raise
    finally:
        with _cancel_lock:
            bucket = _cancel_events.get(cluster_id)
            if bucket is not None:
                bucket.discard(cancel_event)
                if not bucket:
                    _cancel_events.pop(cluster_id, None)
    _set_status(cluster_id, repo, ref=ref, state="ready", path=str(dest), error=None)
    return dest
