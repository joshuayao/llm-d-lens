"""Selection-aware dispatch, independent of legacy AIC HTTP routes."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from contextlib import redirect_stdout, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from llm_d_lens.infrastructure.process import spawn
from llm_d_lens.infrastructure.storage.paths import storage_path

from .blis import RuntimeProfile
from .models import (
    BatchResult,
    Candidate,
    EffectiveConfiguration,
    EstimateRequest,
    Evaluation,
    ExecutionStatus,
    OptimizeRequest,
    Problem,
    RecommendationRequest,
    RecommendationResult,
    RunControls,
    SearchOutcome,
    ToolId,
    ToolRecommendations,
    ToolSupport,
)


async def _isolated_aisimulate(request: EstimateRequest | OptimizeRequest, operation: str):
    if os.name != "posix":
        raise ValueError("Bounded exact evaluation requires POSIX process groups")
    encoded = request.model_dump_json(exclude_unset=operation == "recommend").encode()
    if len(encoded) > 1024 * 1024:
        raise ValueError("Estimate input exceeds the worker input limit")
    proxy = (
        {
            name: os.environ[name]
            for name in ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
            if name in os.environ
        }
        if operation == "recommend"
        else {}
    )
    launch = asyncio.create_task(
        spawn(
            [sys.executable, "-m", "llm_d_lens.estimate_tools.service", operation],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "HOME": str(Path.home()),
                "LANG": "C.UTF-8",
                **proxy,
            },
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    )
    readers: list[asyncio.Task] = []
    diagnostics = bytearray()
    stderr_reader = None
    result = None

    async def collect_stderr(process):
        while chunk := await process.stderr.read(64 * 1024):
            diagnostics.extend(chunk)
            del diagnostics[:-8192]

    async def collect(process):
        output = bytearray()
        exceeded = False
        while chunk := await process.stdout.read(64 * 1024):
            if exceeded:
                continue
            if len(output) + len(chunk) > 8 * 1024 * 1024:
                exceeded = True
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            else:
                output.extend(chunk)
        if exceeded:
            raise ValueError("Estimate worker output exceeds its limit")
        return bytes(output)

    async def cleanup():
        try:
            process = await launch
        except OSError:
            return
        if process.stdin is not None:
            process.stdin.close()
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)

        async def discard():
            while await process.stdout.read(64 * 1024):
                pass

        drained = asyncio.create_task(discard())
        finished = asyncio.create_task(process.wait())
        pending = asyncio.gather(drained, finished, stderr_reader or collect_stderr(process))
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(asyncio.shield(pending), 1)
        except TimeoutError:
            pass
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await pending

    try:
        process = await asyncio.shield(launch)
        stderr_reader = asyncio.create_task(collect_stderr(process))
        reader = asyncio.create_task(collect(process))
        readers.append(reader)
        process.stdin.write(encoded)
        await process.stdin.drain()
        process.stdin.close()
        output = await reader
        if await process.wait() != 0:
            raise ValueError("AISimulate worker failed")
        result_type = {"estimate": Evaluation, "support": ToolSupport, "recommend": ToolRecommendations}[operation]
        result = result_type.model_validate_json(output)
        return result
    finally:
        cleaning = asyncio.create_task(cleanup())
        interrupted = False
        while not cleaning.done():
            try:
                await asyncio.shield(cleaning)
            except asyncio.CancelledError:
                interrupted = True
        cleaning.result()
        if diagnostics and (result is None or result.status not in {"succeeded", "supported"}):
            logging.getLogger(__name__).warning(
                "AISimulate %s diagnostics (status=%s): %s",
                operation,
                result.status if result is not None else "incomplete",
                diagnostics.decode(errors="replace").rstrip(),
            )
        if interrupted:
            raise asyncio.CancelledError


def _profiles(profiles: tuple[RuntimeProfile, ...]) -> tuple[RuntimeProfile, ...]:
    if len({profile.id for profile in profiles}) != len(profiles):
        raise ValueError("Managed runtime profile IDs must be unique")
    return profiles


def _public_blis_support(result: ToolSupport) -> ToolSupport:
    if result.tool != "blis":
        return result
    return result.model_copy(update={"runtime_profile": None, "resolved_input_digest": None, "revisions": {}})


def _discover(profiles: tuple[RuntimeProfile, ...]) -> list[ToolSupport]:
    from .aic import adapter
    from .blis import service as blis

    return [adapter.availability(), *(blis.availability(profile) for profile in profiles or (None,))]


def discover(*, blis_profiles: tuple[RuntimeProfile, ...] = ()) -> list[ToolSupport]:
    return [_public_blis_support(item) for item in _discover(_profiles(blis_profiles))]


async def support(
    request: EstimateRequest | OptimizeRequest | dict,
    *,
    blis_profiles: tuple[RuntimeProfile, ...] = (),
) -> list[ToolSupport]:
    request = TypeAdapter(EstimateRequest | OptimizeRequest).validate_python(request)
    profiles = _profiles(blis_profiles)
    results = []
    for tool in request.tools:
        if tool == "aisimulate":
            from .aic import adapter

            results.append(await adapter.support(request))
        else:
            from .blis import service as blis

            results.append(
                _public_blis_support(
                    blis.support(_blis_request_with_default_engine_version(request, profiles), profiles)
                )
            )
    return results


async def estimate(
    request: EstimateRequest | dict,
    *,
    blis_profiles: tuple[RuntimeProfile, ...] = (),
) -> BatchResult:
    estimator = EstimateService(blis_profiles=blis_profiles) if blis_profiles else default_estimator()
    return await estimator.estimate(request)


def _blis_request_with_default_engine_version(
    request: EstimateRequest | OptimizeRequest,
    profiles: tuple[RuntimeProfile, ...],
):
    from .blis import service as blis

    if request.configuration.engine_version is not None:
        return request
    profile = blis.resolve(request, profiles)
    if not isinstance(profile, RuntimeProfile):
        return request
    expected = profile.verified_request.configuration
    if request.configuration.engine != expected.engine or not expected.engine_version:
        return request
    updated = request.model_copy(deep=True)
    updated.configuration.engine_version = expected.engine_version
    return updated


def _failure(request: EstimateRequest, tool: ToolId, status: ExecutionStatus, code: str, message: str) -> Evaluation:
    return Evaluation(
        tool=tool,
        strategy="exact" if tool == "blis" else "engine_replay",
        runtime_profile=None if tool == "blis" else request.runtime_profiles.get(tool),
        configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
        status=status,
        error=Problem(code=code, message=message),
    )


class EstimateService:
    """Process-local admission and deadlines for independent request-response work."""

    _aisimulate = staticmethod(_isolated_aisimulate)

    def __init__(
        self,
        *,
        blis_profiles: tuple[RuntimeProfile, ...] = (),
        max_active: int = 4,
        wall_timeout_s: float = 120,
    ):
        if max_active < 1 or not 0 < wall_timeout_s <= 120:
            raise ValueError("Estimate limits require positive admission and a deadline of at most 120 seconds")
        self.profiles = _profiles(blis_profiles)
        self.max_active = max_active
        self.wall_timeout_s = wall_timeout_s
        self._active = 0

    def discover(self) -> list[ToolSupport]:
        return [_public_blis_support(self._execution_support(item)) for item in _discover(self.profiles)]

    async def support(self, request: EstimateRequest | OptimizeRequest | dict) -> list[ToolSupport]:
        from .blis import service as blis

        request = TypeAdapter(EstimateRequest | OptimizeRequest).validate_python(request)
        if self._active >= self.max_active:
            return [
                ToolSupport(
                    tool=tool,
                    available=False,
                    status="unknown",
                    reason=Problem(code="estimate_busy", message="Estimate admission limit reached"),
                )
                for tool in request.tools
            ]
        self._active += 1
        try:
            results = []
            for tool in request.tools:
                if tool == "blis":
                    results.append(
                        _public_blis_support(
                            self._execution_support(
                                blis.support(
                                    _blis_request_with_default_engine_version(request, self.profiles), self.profiles
                                )
                            )
                        )
                    )
                    continue
                try:
                    async with asyncio.timeout(self.wall_timeout_s):
                        results.append(await self._aisimulate(request, "support"))
                except TimeoutError:
                    results.append(
                        ToolSupport(
                            tool="aisimulate",
                            available=False,
                            status="unknown",
                            reason=Problem(code="support_probe_timeout", message="AISimulate support probe timed out"),
                        )
                    )
                except Exception as error:
                    logging.getLogger(__name__).warning("AISimulate support worker failed: %s", type(error).__name__)
                    results.append(
                        ToolSupport(
                            tool="aisimulate",
                            available=False,
                            status="unknown",
                            reason=Problem(
                                code="support_probe_failed",
                                message="AISimulate support worker failed. Check the backend logs for details.",
                            ),
                        )
                    )
            return results
        finally:
            self._active -= 1

    def _execution_support(self, item: ToolSupport) -> ToolSupport:
        confirmed = any(
            profile.id == item.runtime_profile and profile.kernel_construction == "confirmed" and profile.result_digest
            for profile in self.profiles
        )
        if item.tool == "blis" and item.available and confirmed:
            item = item.model_copy(deep=True)
            for capability in item.capabilities:
                if capability.operation == "native_exact":
                    capability.enabled = True
                    capability.reason = "Locked runtime with request-specific catalog/compiler checks"
            item.warnings = [
                warning for warning in item.warnings if warning != "Runtime support does not enable Lens BLIS execution"
            ]
        return item

    async def _blis(self, request: EstimateRequest, profile: RuntimeProfile | Problem | None = None) -> Evaluation:
        from .blis import service as blis

        request = _blis_request_with_default_engine_version(request, self.profiles)
        if profile is None:
            profile = blis.resolve(request, self.profiles)
        if isinstance(profile, Problem):
            return Evaluation(
                tool="blis",
                strategy="exact",
                configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
                status="unavailable" if profile.code == "runtime_not_configured" else "unsupported",
                error=profile,
            )
        supported = blis.support(request, (profile,))
        if supported.status != "supported":
            return Evaluation(
                tool="blis",
                strategy="exact",
                configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
                status="unsupported" if supported.available or supported.status == "unsupported" else "unavailable",
                error=supported.reason or Problem(code="execution_not_verified", message="BLIS input is not verified"),
                evidence_maturity=supported.evidence_maturity,
                warnings=supported.warnings,
            )

        scratch = storage_path("scratch", "estimate-tools")
        scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="exact-", dir=scratch) as temporary:
            directory = Path(temporary) / "bundle"
            executed = await blis._execute_bundle(request, profile, directory, asyncio.Event())
            if isinstance(executed, Problem):
                return blis.public_estimate_result(
                    _failure(request, "blis", "failed", executed.code, executed.message), profile
                )
            stderr_text = ""
            if executed.returncode != 0:
                stderr = directory / "stderr.log"
                stderr_text = stderr.read_text(errors="replace")[-8192:] if stderr.is_file() else ""
            result = blis._parse_result(
                request,
                profile,
                directory,
                (directory / "stdout.log").read_bytes(),
                returncode=executed.returncode,
                execution_status=executed.status,
                output_truncated=executed.output_truncated,
            )
            if (
                result.error
                and result.error.code == "process_failed"
                and all(
                    marker in stderr_text
                    for marker in ("kernel reports", "per-rank fixed occupancy", "A per-rank figure cannot exceed")
                )
            ):
                result.error = Problem(
                    code="native_memory_layout_rejected",
                    message=(
                        "BLIS rejected the native per-rank memory layout for this model and topology; "
                        "check model size, TP and explicit expert parallelism. No memory budget was guessed"
                    ),
                )
            return blis.public_estimate_result(result, profile)

    async def _one(self, request: EstimateRequest, tool: ToolId, deadline: float) -> Evaluation:
        profile: RuntimeProfile | Problem | None = None
        if tool == "blis":
            from .blis import service as blis

            profile = blis.resolve(request, self.profiles)
        try:
            async with asyncio.timeout_at(deadline):
                if tool == "blis":
                    return await self._blis(request, profile)
                return await self._aisimulate(request, "estimate")
        except TimeoutError:
            result = _failure(request, tool, "timed_out", "execution_timed_out", "Estimate deadline exceeded")
        except Exception:
            result = _failure(request, tool, "failed", "tool_estimate_failed", f"{tool} estimation failed")
        if tool == "blis" and isinstance(profile, RuntimeProfile):
            return blis.public_estimate_result(result, profile)
        return result

    async def estimate(self, request: EstimateRequest | dict) -> BatchResult:
        request = EstimateRequest.model_validate(request)
        if self._active >= self.max_active:
            return BatchResult(
                outcome="failed",
                evaluations=[
                    _failure(request, tool, "failed", "estimate_busy", "Estimate admission limit reached")
                    for tool in request.tools
                ],
            )
        self._active += 1
        deadline = asyncio.get_running_loop().time() + min(
            request.run.wall_timeout_s or self.wall_timeout_s, self.wall_timeout_s
        )
        tasks = [asyncio.create_task(self._one(request, tool, deadline)) for tool in request.tools]
        try:
            evaluations = await asyncio.gather(*tasks)
            successes = sum(evaluation.status == "succeeded" for evaluation in evaluations)
            outcome = "succeeded" if successes == len(evaluations) else "partial" if successes else "failed"
            return BatchResult(outcome=outcome, evaluations=evaluations)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            cleaning = asyncio.gather(*tasks, return_exceptions=True)
            interrupted = False
            while not cleaning.done():
                try:
                    await asyncio.shield(cleaning)
                except asyncio.CancelledError:
                    interrupted = True
            self._active -= 1
            if interrupted:
                raise asyncio.CancelledError

    async def _recommend_blis(self, request: RecommendationRequest, deadline: float) -> ToolRecommendations:
        from .blis import service as blis

        if (
            request.space.mode != "find_configuration"
            or request.configuration.mode != "agg"
            or request.space.role_grids
            or any(role.pp != 1 or role.dp != 1 or role.expert_parallel for role in request.configuration.roles)
        ):
            return ToolRecommendations(
                tool="blis",
                status="unsupported",
                reason=Problem(
                    code="search_not_verified", message="BLIS recommendation requires an aggregated TP/replica grid"
                ),
            )
        request = _blis_request_with_default_engine_version(request, self.profiles)
        profile = blis.resolve(request, self.profiles)
        if isinstance(profile, Problem):
            status = "unavailable" if profile.code == "runtime_not_configured" else "unsupported"
            return ToolRecommendations(tool="blis", status=status, reason=profile)
        available = blis.availability(profile)
        if not available.available:
            return ToolRecommendations(tool="blis", status="unavailable", reason=available.reason)
        if not profile.catalog_execution or profile.kernel_construction != "confirmed" or not profile.result_digest:
            return ToolRecommendations(
                tool="blis",
                status="unsupported",
                reason=Problem(code="search_not_verified", message="BLIS search requires a verified catalog profile"),
            )
        scratch = storage_path("scratch", "estimate-tools")
        scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError
        sweep = OptimizeRequest.model_validate(
            request.model_dump(include=set(OptimizeRequest.model_fields), exclude={"space": {"role_grids"}})
        )
        sweep.run = RunControls.model_validate(
            {**profile.verified_request.run.model_dump(), **request.run.model_dump(exclude_none=True)}
        )
        sweep.budget.wall_duration_s = remaining
        sweep.budget.max_evaluations = request.evaluation_limit("blis")
        sweep.budget.parallelism = request.budget.parallelism - 1
        with TemporaryDirectory(prefix="recommend-", dir=scratch) as temporary:
            result = await blis._search_topologies(sweep, profile, Path(temporary), asyncio.Event())
        if isinstance(result, Problem):
            return ToolRecommendations(tool="blis", status="unsupported", reason=result)
        evaluations = [evaluation for candidate in result.candidates for evaluation in candidate.evaluations]
        if not any(evaluation.status == "succeeded" for evaluation in evaluations):
            status = (
                "unsupported" if evaluations and all(item.status == "unsupported" for item in evaluations) else "failed"
            )
            return ToolRecommendations(
                tool="blis",
                status=status,
                search_complete=result.search_complete,
                reason=result.termination_reason or next((item.error for item in evaluations if item.error), None),
            )
        indexed = {candidate.effective_configuration.fingerprint: candidate for candidate in result.candidates}
        warnings = ["Only BLIS candidates satisfying the requested constraints and objective definition are included."]
        if unsuccessful := sum(evaluation.status != "succeeded" for evaluation in evaluations):
            warnings.append(f"{unsuccessful} BLIS evaluations did not succeed.")
        return ToolRecommendations(
            tool="blis",
            status="succeeded",
            search_complete=result.search_complete,
            reason=result.termination_reason,
            candidates=[indexed[fingerprint] for fingerprint in result.ranked_fingerprints],
            warnings=warnings,
        )

    async def _recommend_one(
        self, request: RecommendationRequest, tool: ToolId, deadline: float
    ) -> ToolRecommendations:
        try:
            if tool == "blis":
                return await self._recommend_blis(request, deadline)
            async with asyncio.timeout_at(deadline):
                return await self._aisimulate(request, "recommend")
        except TimeoutError:
            return ToolRecommendations(
                tool=tool,
                status="timed_out",
                reason=Problem(code="search_timed_out", message="Search deadline exceeded"),
            )
        except Exception:
            logging.getLogger(__name__).exception("%s recommendation failed", tool)
            return ToolRecommendations(
                tool=tool, status="failed", reason=Problem(code="tool_search_failed", message=f"{tool} search failed")
            )

    async def recommend(self, request: RecommendationRequest | dict) -> RecommendationResult:
        request = RecommendationRequest.model_validate(request)
        if self._active >= self.max_active:
            return RecommendationResult(
                outcome="failed",
                candidates=[],
                search_complete=False,
                searches=[
                    SearchOutcome(
                        tool=tool,
                        status="failed",
                        reason=Problem(code="estimate_busy", message="Estimate admission limit reached"),
                    )
                    for tool in request.tools
                ],
            )
        deadline = asyncio.get_running_loop().time() + min(
            request.budget.wall_duration_s, request.run.wall_timeout_s or self.wall_timeout_s, self.wall_timeout_s
        )
        self._active += 1
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(self._recommend_one(request, tool, deadline)) for tool in request.tools]
            results = [task.result() for task in tasks]
        finally:
            self._active -= 1
        successes = sum(result.status == "succeeded" for result in results)
        return RecommendationResult(
            outcome="succeeded" if successes == len(results) else "partial" if successes else "failed",
            searches=[SearchOutcome.model_validate(result.model_dump(exclude={"candidates"})) for result in results],
            search_complete=all(result.status == "succeeded" and result.search_complete for result in results),
            candidates=Candidate.union(candidate for result in results for candidate in result.candidates),
        )


_default: EstimateService | None = None


def activate_managed_blis(profile: RuntimeProfile) -> None:
    global _default
    if _default is None:
        _default = EstimateService(blis_profiles=(profile,))
    else:
        _default.profiles = (profile,)


def default_estimator() -> EstimateService:
    global _default
    if _default is None:
        binary, inputs = os.environ.get("LENS_BLIS_BINARY"), os.environ.get("LENS_BLIS_INPUTS")
        if bool(binary) != bool(inputs):
            raise ValueError("LENS_BLIS_BINARY and LENS_BLIS_INPUTS must be configured together")
        profiles = ()
        if binary and inputs:
            from .blis.service import configured_profile

            profiles = (
                configured_profile(
                    binary=Path(binary).expanduser().absolute(),
                    inputs=Path(inputs).expanduser().absolute(),
                    inputs_digest=os.environ.get("LENS_BLIS_INPUTS_SHA256"),
                    engine_version=os.environ.get("LENS_BLIS_V4_ENGINE_VERSION"),
                    enable_pd_validation=os.environ.get("LENS_BLIS_V4_VALIDATE_PD", "1") == "1",
                ),
            )
        else:
            from .blis.install import installed_profile

            try:
                installed = installed_profile()
            except ValueError:
                logging.getLogger(__name__).warning(
                    "Ignoring invalid optional managed BLIS installation; run BLIS check"
                )
                installed = None
            if installed is not None:
                profiles = (installed,)
        _default = EstimateService(blis_profiles=profiles)
    return _default


if __name__ == "__main__":
    from .aic import adapter

    operation = sys.argv[1]
    if operation not in {"estimate", "support", "recommend"}:
        raise SystemExit(2)
    payload = sys.stdin.buffer.read(1024 * 1024 + 1)
    with redirect_stdout(sys.stderr):
        if operation == "recommend":
            result = asyncio.run(adapter.recommend(RecommendationRequest.model_validate_json(payload)))
        else:
            request = TypeAdapter(EstimateRequest | OptimizeRequest).validate_json(payload)
            result = asyncio.run(adapter.estimate(request) if operation == "estimate" else adapter.support(request))
    sys.stdout.write(result.model_dump_json())
