from __future__ import annotations

import asyncio

import pytest

from llm_d_lens.deploy import guide_sources
from llm_d_lens.infrastructure.process import CommandNotFoundError, CommandResult, CommandTimeoutError


def _patch_run(monkeypatch, *, result=None, error=None):
    calls = []

    async def run(self, argv, timeout=None):
        calls.append((argv, timeout))
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(guide_sources.ShellClient, "run", run)
    return calls


def test_command_result_returns_successful_command(monkeypatch):
    argv = ["git", "-C", "/repo", "status"]
    expected = CommandResult(argv=tuple(argv), returncode=0, stdout="output\n", stderr="warning\n")
    calls = _patch_run(monkeypatch, result=expected)

    result = asyncio.run(guide_sources.command_result(argv, timeout=7))

    assert result is expected
    assert result.ok is True
    assert result.stdout == "output\n"
    assert result.stderr == "warning\n"
    assert calls == [(argv, 7)]


def test_command_result_preserves_nonzero_exit_and_stderr(monkeypatch):
    argv = ["git", "-C", "/repo", "status"]
    expected = CommandResult(argv=tuple(argv), returncode=2, stdout="", stderr="fatal: not a repository")
    _patch_run(monkeypatch, result=expected)

    result = asyncio.run(guide_sources.command_result(argv))

    assert result.ok is False
    assert result.returncode == 2
    assert result.stderr == "fatal: not a repository"


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        CommandTimeoutError("Command timed out after 4s: git status"),
    ],
    ids=["timeout", "command-timeout"],
)
def test_command_result_maps_timeouts_to_failed_result(monkeypatch, error):
    argv = ["git", "status"]
    _patch_run(monkeypatch, error=error)

    result = asyncio.run(guide_sources.command_result(argv))

    assert result.ok is False
    assert result.returncode == 1
    assert result.argv == tuple(argv)
    assert result.stdout == ""
    assert str(error) in result.stderr


@pytest.mark.parametrize(
    "error",
    [
        OSError("permission denied"),
        CommandNotFoundError("git is not installed"),
    ],
    ids=["os-error", "command-not-found"],
)
def test_command_result_maps_spawn_errors_to_failed_result(monkeypatch, error):
    argv = ["git", "status"]
    _patch_run(monkeypatch, error=error)

    result = asyncio.run(guide_sources.command_result(argv))

    assert result.ok is False
    assert result.returncode == 1
    assert result.argv == tuple(argv)
    assert result.stdout == ""
    assert str(error) in result.stderr


def test_command_result_falls_back_to_error_type_name(monkeypatch):
    _patch_run(monkeypatch, error=OSError())

    result = asyncio.run(guide_sources.command_result(["missing"]))

    assert result.ok is False
    assert result.returncode == 1
    assert result.stderr == "OSError"
