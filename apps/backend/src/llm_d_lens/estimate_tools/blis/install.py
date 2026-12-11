"""Install and verify a pinned BLIS runtime before the backend starts."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_d_lens.auth.master_key import ensure_master_key, resolve_master_key
from llm_d_lens.auth.settings import get_settings
from llm_d_lens.infrastructure.storage.paths import storage_path

from ..models import Problem
from . import service

SOURCE_REPOSITORY = "https://github.com/inference-sim/inference-sim.git"
_BUILD_ENV_ALLOWLIST = (
    "PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "GIT_SSL_CAINFO",
)
_SIGNATURE_DOMAIN = b"blis-installation-record-v1\0"


class PrerequisiteError(ValueError):
    """Raised when host prerequisites for building BLIS from source are missing."""


_MANAGED_RUNTIME = "managed-blis-f88ac149-tpot-p95"
_MANAGED_REVISION = "v0.0.0-20261202084555-f88ac149d857+dirty+f88ac149d8571507276d580567e67b5e0378baca-dirty"
_BASELINE_VLLM_VERSION_LIMITATION = "Some kernel behavior models vLLM 0.31.0 despite the scenario 0.32.0 rules pack"


def _managed_profile(binary: Path, inputs: Path) -> service.RuntimeProfile:
    profile = service.baseline_profile(binary=binary, inputs=inputs, complete_catalog=True)
    profile.verified_request.configuration.engine_version = "0.34.0+0fda86a35419"
    return profile.model_copy(
        update={
            "id": _MANAGED_RUNTIME,
            "native_result_version": 4,
            "binary_digest": "ee892182b2e9713cf77e30380ce7a77c0f8ac7a1382c9338ffc20a6177853335",
            "inputs_digest": "580dee30fea0c3aa9366341fe6ca5b5c2b7e25cf11c3e70cfbf61a6c186e5793",
            "catalog_digest": "2252479bdb5bd482464a0088a8acfe12fa27c799252264bbb44ca95aa793fdb5",
            "registry_digest": "85680c2855c5d86f8621bae9f4f205f2e66c0ef540b9a7d89ec5af303e6c05f3",
            "result_digest": "18382e4b100b8d99062e6c325cec893d233cb0983fe86969ab9b5f576e77b4a8",
            "revisions": {
                "simulator": _MANAGED_REVISION,
                "substrate": _MANAGED_REVISION,
                "engine_module": _MANAGED_REVISION,
                "router": "v1.0.0-blis.6",
                "llm_d": "b9393d1a9f1d5a72ecd86f8d2b643ab54c2a9b92",
                "vllm": "0fda86a35419c9c70dbfada224c838c10fbb62ad",
            },
            "limitations": [item for item in profile.limitations if item != _BASELINE_VLLM_VERSION_LIMITATION],
        }
    )


def installation_root() -> Path:
    return storage_path("cache", "estimate-tools", _MANAGED_RUNTIME)


def installed_profile(root: Path | None = None) -> service.RuntimeProfile | None:
    root = root or installation_root()
    if not root.exists():
        return None
    if root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
        raise ValueError("Managed BLIS installation must not traverse symlinks")
    record = root / "installation.json"
    if record.is_symlink():
        raise ValueError("Managed BLIS installation record must be a regular file")
    try:
        manifest = json.loads(record.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Managed BLIS installation record must be an object")
        if manifest.get("schema_version") == "blis-installation.source.v1":
            raise ValueError(
                "Managed BLIS source installations are unsupported; use a new cache root and locked artifacts"
            )
        build = manifest.get("schema_version") == "blis-installation.source.v3"
        binary, inputs = root / "blis", root / "inputs"
        if build:
            digest = manifest.get("binary_digest")
            result_digest = manifest.get("result_digest")
            revision = manifest.get("source_revision")
            engine_version = manifest.get("engine_version")
            revisions = manifest.get("revisions")
            kernel_construction = manifest.get("kernel_construction")
            signature = manifest.get("signature")
            if not all(
                isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)
                for value in (digest, result_digest, signature)
            ):
                raise ValueError("Managed BLIS installation record differs from its lock")
            if (
                not isinstance(revision, str)
                or not re.fullmatch(r"[a-f0-9]{40}", revision)
                or not isinstance(engine_version, str)
                or not engine_version
                or not isinstance(revisions, dict)
                or set(revisions) != {"simulator", "substrate", "engine_module", "router", "llm_d", "vllm"}
                or not all(isinstance(value, str) and value for value in revisions.values())
                or kernel_construction not in ("unknown", "refused", "confirmed")
            ):
                raise ValueError("Managed BLIS installation record has invalid source metadata")
            unsigned = {key: value for key, value in manifest.items() if key != "signature"}
            _verify_record_signature(unsigned, signature)
            profile = service.managed_source_profile(
                binary=binary,
                inputs=inputs,
                binary_digest=digest,
                revision=revision,
                engine_version=engine_version,
                revisions=revisions,
            ).model_copy(update={"result_digest": result_digest, "kernel_construction": kernel_construction})
        else:
            unsigned = manifest
            profile = _managed_profile(binary=binary, inputs=inputs)
        if unsigned != _installation_record(profile, revision=revision if build else None):
            raise ValueError("Managed BLIS installation record differs from its lock")
    except (OSError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Managed BLIS installation record is unreadable or invalid") from error
    return profile


async def install_runtime(binary: Path, inputs: Path, *, root: Path | None = None) -> service.RuntimeProfile:
    source = _managed_profile(binary=binary.expanduser().absolute(), inputs=inputs.expanduser().absolute())
    return await _install_profile(source, root)


async def install_from_source(source_ref: str = "main") -> service.RuntimeProfile:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", source_ref):
        raise ValueError("Enter a branch name or a full 40-character commit SHA")
    root = installation_root()
    if root.exists() or root.is_symlink():
        raise ValueError("Managed BLIS is already installed; use check or select a new cache root")
    with TemporaryDirectory(prefix="lens-blis-build-") as temporary:
        profile, revision = await asyncio.to_thread(_build_source, Path(temporary), source_ref)
        return await _install_profile(profile, root, revision=revision)


def _build_env(work: Path) -> dict[str, str]:
    """Return an allowlisted environment for git/go source builds without backend secrets."""
    env = {key: os.environ[key] for key in _BUILD_ENV_ALLOWLIST if key in os.environ}
    env.setdefault("PATH", "/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin")
    for name, subdir in (
        ("HOME", "go-home"),
        ("GOPATH", "gopath"),
        ("GOCACHE", "gocache"),
        ("GOMODCACHE", "gomodcache"),
    ):
        path = work / subdir
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(
        {
            "GOTOOLCHAIN": "local",
            "GOENV": "off",
            "GOWORK": "off",
            "GOFLAGS": "",
            "GIT_TERMINAL_PROMPT": "0",
            "LANG": "C",
            "LC_ALL": "C",
        }
    )
    return env


def _binary_env() -> dict[str, str]:
    """Return the minimal allowlisted environment for inspecting a freshly built BLIS binary."""
    return {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "GOMAXPROCS": "1"}


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    grace = service._ExecutionLimits().termination_grace_s
    with suppress(ProcessLookupError, OSError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError, OSError):
            os.killpg(process.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired, OSError):
            process.wait(timeout=grace)


def _run_bounded(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int = 120,
    max_output_bytes: int | None = None,
) -> str:
    """Run a subprocess in its own session with bounded stdout and group cleanup."""
    limit = max_output_bytes or service._ExecutionLimits().output_bytes
    label = f"{Path(command[0]).name} {command[1]}" if len(command) > 1 else Path(command[0]).name
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    chunks: list[bytes] = []
    total = 0
    deadline = time.monotonic() + timeout
    selector = selectors.DefaultSelector()
    assert process.stdout is not None
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(timeout=remaining):
                _terminate_process_group(process)
                raise ValueError(f"BLIS source installation: {label} timed out")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                _terminate_process_group(process)
                raise ValueError(f"BLIS source installation: {label} output exceeded limit")
            chunks.append(chunk)
        remaining = max(0.0, deadline - time.monotonic())
        try:
            returncode = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as error:
            _terminate_process_group(process)
            raise ValueError(f"BLIS source installation: {label} timed out") from error
    finally:
        selector.close()
        with suppress(OSError):
            process.stdout.close()
        if process.poll() is None:
            _terminate_process_group(process)
    if returncode != 0:
        raise ValueError(f"BLIS source installation: {label} failed")
    return b"".join(chunks).decode("utf-8", errors="replace").strip()


def _build_source(work: Path, source_ref: str) -> tuple[service.RuntimeProfile, str]:
    git, go = shutil.which("git"), shutil.which("go")
    if os.name != "posix" or not git or not go:
        raise PrerequisiteError("BLIS source installation requires POSIX, Git, and Go 1.27.2 or newer")
    build_env = _build_env(work)
    binary_env = _binary_env()
    source = work / "source"
    source.mkdir()

    def run(command: list[str], timeout: int = 120, *, env: dict[str, str] = build_env) -> str:
        return _run_bounded(command, cwd=source, env=env, timeout=timeout)

    version = run([go, "env", "GOVERSION"])
    match = re.fullmatch(r"go(\d+)\.(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (1, 27, 2):
        raise PrerequisiteError(f"BLIS source installation requires Go 1.27.2 or newer (found {version})")
    run([git, "init", "--quiet"])
    target = service.MANAGED_SOURCE_REVISION if source_ref == "main" else source_ref
    if not re.fullmatch(r"[a-fA-F0-9]{40}", target):
        branch = f"refs/heads/{target}"
        run([git, "check-ref-format", branch])
        target = branch
    else:
        target = target.lower()
    checkout = "FETCH_HEAD"
    if not target.startswith("refs/heads/") and target != service.MANAGED_SOURCE_REVISION:
        run([git, "fetch", "--no-tags", SOURCE_REPOSITORY, "+refs/heads/*:refs/remotes/upstream/*"], timeout=300)
        if not run([git, "for-each-ref", "--format=%(refname)", f"--contains={target}", "refs/remotes/upstream/"]):
            raise ValueError("BLIS commit must be reachable from an official upstream branch")
        checkout = target
    else:
        run([git, "fetch", "--no-tags", "--depth=1", SOURCE_REPOSITORY, target])
    run([git, "checkout", "--quiet", "--detach", checkout])
    revision = run([git, "rev-parse", "HEAD"])
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or (not target.startswith("refs/heads/") and revision != target):
        raise ValueError("Downloaded BLIS revision does not match the pinned source")
    binary, inputs = work / "blis", work / "inputs"
    run([go, "build", "-mod=readonly", "-buildvcs=true", "-o", str(binary), "."], timeout=900)
    for directory, entries in (
        ("catalog", ("models", "hardware", "networks", "routers", "devices", "workloads")),
        ("registry", ("coefficients", "inputs", "acceptance", "routing")),
    ):
        for entry in entries:
            relative = Path(directory) / entry
            source_dir = source / "substrate" / relative
            if not source_dir.is_dir():
                raise ValueError(f"BLIS source does not include expected substrate directory: {relative}")
            shutil.copytree(source_dir, inputs / relative, symlinks=True)
    try:
        build_info = json.loads(run([go, "version", "-m", "-json", str(binary)]))
        settings = {setting["Key"]: setting.get("Value") for setting in build_info["Settings"]}
        if settings.get("vcs.revision") != revision or settings.get("vcs.modified") != "false":
            raise ValueError("BLIS binary does not match the checked-out source revision")
        version = json.loads(run([str(binary), "version", "--json"], env=binary_env))
        engine = next(engine for engine in version["engines"] if engine["kind"] == "vllm")
        revisions = {
            "simulator": version["inference_sim"],
            "substrate": version["substrate"],
            "engine_module": version["inference_sim"],
            "router": version["llm_d"]["router_fork"],
            "llm_d": version["llm_d"]["commit"],
            "vllm": engine["commit"],
        }
        profile = service.managed_source_profile(
            binary=binary,
            inputs=inputs,
            binary_digest=service.file_digest(binary),
            revision=revision,
            engine_version=engine["version"],
            revisions=revisions,
        )
    except (KeyError, TypeError, AttributeError, StopIteration, json.JSONDecodeError) as error:
        raise ValueError("BLIS source does not report supported version metadata") from error
    return profile, revision


def _sign_record(record: dict, key: str) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hmac.new(key.encode("utf-8"), _SIGNATURE_DOMAIN + payload, hashlib.sha256).hexdigest()


def _verify_record_signature(manifest: dict, signature: str) -> None:
    master = resolve_master_key(get_settings())
    keys = [key for key in (master.primary, *master.old) if key]
    if not keys:
        raise ValueError("Managed BLIS installation signature cannot be verified without a configured secret key")
    if not any(hmac.compare_digest(signature, _sign_record(manifest, key)) for key in keys):
        raise ValueError("Managed BLIS installation record signature is invalid")


def _installation_record(profile: service.RuntimeProfile, *, revision: str | None = None) -> dict:
    record = {
        "schema_version": "blis-installation.v1",
        "profile_id": profile.id,
        "binary_digest": profile.binary_digest,
        "inputs_digest": profile.inputs_digest,
        "execution_verified": True,
    }
    if revision:
        record.update(
            schema_version="blis-installation.source.v3",
            source_revision=revision,
            result_digest=profile.result_digest,
            engine_version=profile.verified_request.configuration.engine_version,
            revisions=profile.revisions,
            catalog_digest=profile.catalog_digest,
            registry_digest=profile.registry_digest,
            kernel_construction=profile.kernel_construction,
        )
    return record


async def _install_profile(
    source: service.RuntimeProfile, root: Path | None, *, revision: str | None = None
) -> service.RuntimeProfile:
    if os.name != "posix":
        raise ValueError("Managed BLIS execution requires POSIX process groups")
    root = (root or installation_root()).expanduser().absolute()
    if root.exists() or root.is_symlink():
        raise ValueError("Installation already exists; use check or select a new cache root")
    if any(parent.is_symlink() for parent in root.parents):
        raise ValueError("Installation must not traverse symlinks")
    available = service.availability(source)
    if not available.available:
        raise ValueError(available.reason.code if available.reason else "runtime_unavailable")
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".blis-install-", dir=root.parent) as temporary:
        staging = Path(temporary) / "runtime"
        staging.mkdir(mode=0o700)
        shutil.copyfile(source.binary, staging / "blis")
        (staging / "blis").chmod(0o700)
        shutil.copytree(source.inputs, staging / "inputs")
        profile = source.model_copy(update={"binary": staging / "blis", "inputs": staging / "inputs"})
        directory = Path(temporary) / "verification"
        execution = await service._execute_bundle(profile.verified_request, profile, directory, asyncio.Event())
        if isinstance(execution, Problem):
            raise ValueError(f"BLIS installation verification failed: {execution.code}")
        evaluation = service._parse_result(
            profile.verified_request,
            profile,
            directory,
            (directory / "stdout.log").read_bytes(),
            returncode=execution.returncode,
            execution_status=execution.status,
            output_truncated=execution.output_truncated,
        )
        if evaluation.status != "succeeded" or evaluation.constraint_assessment != "satisfied":
            code = evaluation.error.code if evaluation.error else evaluation.constraint_assessment
            raise ValueError(f"BLIS installation verification failed: {code}")
        if revision:
            profile.result_digest = service.file_digest(directory / "stdout.log")
            profile.kernel_construction = "confirmed"
        manifest = _installation_record(profile, revision=revision)
        if revision:
            master = ensure_master_key(get_settings())
            manifest["signature"] = _sign_record(manifest, master.primary)
        (staging / "installation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if root.exists() or root.is_symlink():
            raise ValueError("Installation destination was created during verification")
        staging.rename(root)
    profile = installed_profile(root)
    assert profile is not None
    return profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="Copy locked artifacts after a real baseline verification")
    install.add_argument("--binary", type=Path, required=True)
    install.add_argument("--inputs", type=Path, required=True)
    download = commands.add_parser("download", help="Fetch, build and install official BLIS source")
    download.add_argument("--ref", default="main", help="Branch or full commit SHA; main uses the validated snapshot")
    commands.add_parser("check", help="Check the installed runtime record and locked artifacts")
    arguments = parser.parse_args()
    try:
        if arguments.command == "install":
            profile = asyncio.run(install_runtime(arguments.binary, arguments.inputs))
        elif arguments.command == "download":
            profile = asyncio.run(install_from_source(arguments.ref))
        else:
            profile = installed_profile()
        support = service.availability(profile)
        print(support.model_dump_json(indent=2))
        return 0 if support.available else 1
    except (OSError, ValueError) as error:
        parser.exit(1, f"BLIS provisioning failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
