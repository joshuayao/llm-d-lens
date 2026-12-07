"""Safe subprocess execution for simulation backends."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from llm_d_lens.infrastructure.process import CommandNotFoundError, run_sync, spawn

from .errors import SimulationCancelledError, SimulationExecutionError
from .models import BackendAvailability
from .progress import report_request_progress
from .telemetry_live import redact_secret_text


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class CommandResult:
    return_code: int
    started_at: datetime
    completed_at: datetime
    stdout_path: Path
    stderr_path: Path
    timed_out: bool = False


#: Lines matching these are generic transport noise for an in-pod run, not
#: backend output ("command terminated with exit code 1" from ``kubectl``).
_KUBECTL_EXIT_LINE_RE = re.compile(r"^command terminated with exit code \d+$", re.IGNORECASE)
_TOOL_ERROR_LINE_RE = re.compile(r"\b(?:ERROR|CRITICAL|FATAL)\b")
_CONSOLE_LOG_PREFIX_RE = re.compile(r"^\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+")
_FILE_LOG_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)? - [^-]+ - ")
_LOG_LEVEL_PREFIX_RE = re.compile(
    r"^(?:ERROR|WARNING|NOTICE|INFO|CRITICAL|FATAL)(?:\s+-\s+|\s+)",
    re.IGNORECASE,
)
_SOURCE_SUFFIX_RE = re.compile(r"\s+\([A-Za-z0-9_./-]+\.py:\d+\)\s*$")
_MAX_FAILURE_DETAIL_CHARS = 600
#: Bound failure-time artifact scans so a huge per-request file cannot stall
#: the error path (or keep a finished pod alive while it is read).
_MAX_FAILURE_SCAN_LINES = 20_000
_MAX_FAILURE_SCAN_BYTES = 4 * 1024 * 1024
#: Per-request artifacts written by the tools whose failures this module can
#: describe directly. The first file present wins.
_PER_REQUEST_ARTIFACTS = ("profile_export.jsonl", "requests.jsonl")


def _read_tail_lines(path: Path, *, max_lines: int = 200, max_bytes: int = 64 * 1024) -> list[str]:
    """Return the last ``max_lines`` lines of ``path`` without reading the whole file."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
    except OSError:
        return []
    return data.decode("utf-8", errors="replace").splitlines()[-max_lines:]


def _clean_tool_log_line(line: str) -> str:
    cleaned = _FILE_LOG_PREFIX_RE.sub("", _CONSOLE_LOG_PREFIX_RE.sub("", line.strip()))
    cleaned = _LOG_LEVEL_PREFIX_RE.sub("", cleaned)
    cleaned = _SOURCE_SUFFIX_RE.sub("", cleaned)
    return cleaned.strip()


def _last_tool_error_line(artifact_dir: Path, stdout_path: Path) -> str | None:
    """Return the final tool-level ERROR line from stdout or the tool's own log."""
    for path in (stdout_path, artifact_dir / "logs" / "aiperf.log", artifact_dir / "aiperf.log"):
        if not path.is_file():
            continue
        for line in reversed(_read_tail_lines(path)):
            if _TOOL_ERROR_LINE_RE.search(line):
                cleaned = _clean_tool_log_line(line)
                if cleaned:
                    return cleaned
    return None


def _format_request_error(record: Mapping) -> str | None:
    """Format one per-request error record (HTTP status/title/detail) concisely."""
    error = record.get("error")
    code: object = None
    title: object = None
    detail: object = None
    message: object = None
    if isinstance(error, Mapping):
        code = error.get("code", error.get("status_code", error.get("status")))
        title = error.get("type")
        message = error.get("message", error.get("detail"))
    elif isinstance(error, str):
        message = error
    if isinstance(message, str):
        try:
            parsed = json.loads(message)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            code = parsed.get("status", code) or code
            title = parsed.get("title") or parsed.get("type") or title
            detail = parsed.get("detail") or parsed.get("message") or detail
        elif message.strip():
            detail = message
    if detail is None:
        detail = record.get("error_message") or record.get("message") or record.get("response_body")
    prefix = ""
    if code is not None:
        prefix = f"HTTP {code}"
    if title:
        prefix = f"{prefix} {title}".strip()
    if detail:
        formatted = f"{prefix} — {detail}" if prefix else str(detail)
    elif prefix:
        formatted = prefix
    elif record.get("timeout"):
        formatted = "request timed out"
    else:
        return None
    return " ".join(str(formatted).split())


def _first_request_error(artifact_dir: Path) -> tuple[str | None, int, int, bool]:
    """Return ``(first error summary, total, failed, truncated)`` from per-request artifacts."""
    for name in _PER_REQUEST_ARTIFACTS:
        path = artifact_dir / name
        if not path.is_file():
            continue
        total = errors = scanned_bytes = 0
        first: str | None = None
        truncated = False
        try:
            with path.open("rb") as handle:
                for raw_line in handle:
                    scanned_bytes += len(raw_line)
                    if total >= _MAX_FAILURE_SCAN_LINES or scanned_bytes > _MAX_FAILURE_SCAN_BYTES:
                        truncated = True
                        break
                    stripped = raw_line.decode("utf-8", errors="replace").strip()
                    if not stripped:
                        continue
                    try:
                        record = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    total += 1
                    if not record.get("error") and not record.get("timeout"):
                        continue
                    errors += 1
                    if first is None:
                        first = _format_request_error(record)
        except OSError:
            return None, 0, 0, False
        if total:
            return first, total, errors, truncated
    return None, 0, 0, False


def _redact_and_truncate(text: str, *, keep_tail: bool = False) -> str:
    """Redact the full text before bounding it, so truncation cannot split a secret."""
    redacted = redact_secret_text(text, max_len=0) or ""
    if keep_tail:
        return redacted[-_MAX_FAILURE_DETAIL_CHARS:]
    return redacted[:_MAX_FAILURE_DETAIL_CHARS]


def failure_detail(
    artifact_dir: Path,
    *,
    stderr_path: Path,
    ignore_markers: Sequence[str] = (),
) -> str:
    """Describe a failed backend command from the most useful artifact source.

    Per-request results win because they explain *why* every request failed;
    otherwise the tool's final ``ERROR`` line is used, and only then the raw
    stderr tail. Internal readiness markers and ``kubectl``'s generic exit
    line are never surfaced. Redaction happens before truncation.
    """
    request_error, total, errors, truncated = _first_request_error(artifact_dir)
    if request_error:
        if total and not truncated and errors >= total:
            summary = f"All {total} requests failed: {request_error}"
        elif errors:
            summary = f"{errors} request(s) failed; first error: {request_error}"
        else:
            summary = f"Request error: {request_error}"
        return _redact_and_truncate(summary)
    tool_error = _last_tool_error_line(artifact_dir, artifact_dir / "stdout.log")
    if tool_error:
        return _redact_and_truncate(tool_error)
    lines = []
    for line in _read_tail_lines(stderr_path, max_lines=200, max_bytes=8192):
        stripped = line.strip()
        if not stripped:
            continue
        if any(marker and marker in line for marker in ignore_markers):
            continue
        if _KUBECTL_EXIT_LINE_RE.match(stripped):
            continue
        lines.append(stripped)
    return _redact_and_truncate("\n".join(lines), keep_tail=True)


@dataclass
class RunContext:
    cancel_event: asyncio.Event
    log: Callable[[str], None]
    progress: Callable[[float, str], None]
    process: asyncio.subprocess.Process | None = None
    # Called (at most once) the moment the backend tool is confirmed staged/
    # installed and the real benchmark command starts running, so callers can
    # anchor an elapsed-time clock to "tool ready" rather than "task picked
    # up" (which also covers pod launch/data staging/on-demand tool install).
    on_ready: Callable[[], None] | None = None
    artifacts_incomplete: bool = False


def executable_availability(executable: str) -> BackendAvailability:
    try:
        probe = run_sync([executable, "--version"], timeout=10)
    except CommandNotFoundError:
        return BackendAvailability(
            available=False,
            version=None,
            unavailable_reason=f"Executable '{executable}' was not found in PATH",
        )
    except (OSError, TimeoutError):
        return BackendAvailability(available=True, version=None, unavailable_reason=None)
    output = (probe.stdout or probe.stderr or "").strip().splitlines()
    version = output[0][:200] if probe.returncode == 0 and output else None
    return BackendAvailability(available=True, version=version, unavailable_reason=None)


async def terminate_process(process: asyncio.subprocess.Process, grace_seconds: float = 5) -> None:
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), grace_seconds)
    except TimeoutError:
        process.kill()
        await process.wait()


async def _copy_stream(
    stream: asyncio.StreamReader,
    destination,
    log: Callable[[str], None],
) -> None:
    while chunk := await stream.read(64 * 1024):
        destination.write(chunk)
        destination.flush()
        message = chunk.decode("utf-8", errors="replace").rstrip()
        if message:
            log(message)


async def execute_command(
    executable: str,
    args: Sequence[str],
    artifact_dir: Path,
    timeout_seconds: int,
    context: RunContext,
    progress_request_counts: Callable[[], tuple[int, int | None] | None] | None = None,
    tolerate_timeout: bool = False,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = artifact_dir / "stdout.log"
    stderr_path = artifact_dir / "stderr.log"
    started_at = utc_now()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            process = await spawn(
                [executable, *args],
                env={**os.environ, **env} if env else None,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise SimulationExecutionError(str(error)) from error
        context.process = process
        # Host-mode execution has no in-process install/staging step (the
        # backend's ``prepare_executable`` already finished before this is
        # called), so the tool is ready the instant the process is spawned.
        if context.on_ready is not None:
            context.on_ready()
        assert process.stdout is not None and process.stderr is not None
        stdout_task = asyncio.create_task(_copy_stream(process.stdout, stdout, context.log))
        stderr_task = asyncio.create_task(_copy_stream(process.stderr, stderr, context.log))
        exit_task = asyncio.create_task(process.wait())
        cancel_task = asyncio.create_task(context.cancel_event.wait())
        timeout_task = asyncio.create_task(asyncio.sleep(timeout_seconds))
        progress_task: asyncio.Task | None = None
        if progress_request_counts is not None:
            started_monotonic = asyncio.get_running_loop().time()

            progress_task = asyncio.create_task(
                report_request_progress(
                    context,
                    progress_request_counts,
                    started_monotonic=started_monotonic,
                )
            )

        try:
            done, _ = await asyncio.wait(
                {exit_task, cancel_task, timeout_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and cancel_task.result():
                await terminate_process(process)
                await asyncio.gather(stdout_task, stderr_task)
                raise SimulationCancelledError("Simulation was cancelled")
            if timeout_task in done:
                context.artifacts_incomplete = True
                await terminate_process(process)
                await asyncio.gather(stdout_task, stderr_task)
                if tolerate_timeout:
                    return CommandResult(
                        return_code=process.returncode if process.returncode is not None else -1,
                        started_at=started_at,
                        completed_at=utc_now(),
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                        timed_out=True,
                    )
                raise SimulationExecutionError(f"Simulation timed out after {timeout_seconds} seconds")
            return_code = exit_task.result()
            await asyncio.gather(stdout_task, stderr_task)
            if return_code != 0:
                detail = (
                    redact_secret_text(
                        await asyncio.to_thread(failure_detail, artifact_dir, stderr_path=stderr_path),
                        max_len=_MAX_FAILURE_DETAIL_CHARS,
                    )
                    or ""
                )
                message = f"Simulation exited with code {return_code}"
                raise SimulationExecutionError(f"{message}: {detail}" if detail else message)
            return CommandResult(
                return_code=return_code,
                started_at=started_at,
                completed_at=utc_now(),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        except asyncio.CancelledError:
            await terminate_process(process)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        finally:
            for task in (exit_task, cancel_task, timeout_task):
                if not task.done():
                    task.cancel()
            if progress_task is not None:
                progress_task.cancel()
            await asyncio.gather(
                exit_task,
                cancel_task,
                timeout_task,
                *((progress_task,) if progress_task is not None else ()),
                return_exceptions=True,
            )
            context.process = None
