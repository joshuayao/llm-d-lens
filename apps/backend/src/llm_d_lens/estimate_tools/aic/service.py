# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""AISimulate capability checks and engine replay estimation and search."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

if TYPE_CHECKING:
    from aisim.config.engine import HostOffloadConfig

from .models import (
    AICEstimateRequest,
    AICPlanningSearchResponse,
    AICRequest,
    AICSearchResponse,
    AICSupportResponse,
)

logger = logging.getLogger(__name__)


class AICError(RuntimeError):
    """An AISimulate failure with an optional safe, actionable UI explanation."""

    def __init__(self, message: str, *, public: bool = False):
        super().__init__(message)
        self.public_message = message if public else None


class AICPerformanceDataMissingError(AICError):
    """The native runner has no measured data for the requested geometry."""


class AICPlanningPolicyError(AICError):
    """Invalid server-side configuration, not an unavailable prediction."""


class AICDynamoUnsupportedTopologyError(AICError):
    """The Dynamo CLI rejected the requested topology before starting replay."""


PLANNING_SEARCH_ENV = "LENS_AISIMULATE_PLANNING_OPTIONS"
_PLANNING_OPTION_KEYS = {
    "search_space": {
        f"{role}_{axis}"
        for role in ("agg", "prefill", "decode")
        for axis in ("block_size", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization")
    }
    | {
        "database_mode",
        "estimation_mode",
        "backend_version",
        "moe_backend",
        "attention_backend",
        "moe_kernel_source",
        "enable_eplb",
        "wideep_num_slots",
        "speculation",
        "kv_transfer_bytes_per_token",
        "kv_transfer_bandwidth",
        "kv_transfer_timing_mode",
    },
    "goal": {"target", "pareto_objectives", "strict_sla", "min_goodput_rps"},
    "sweep": {"algorithm", "candidates_per_round", "max_rounds", "seed"},
}


def planning_search_options() -> dict[str, dict[str, Any]]:
    raw = os.getenv(PLANNING_SEARCH_ENV, "").strip()
    if not raw:
        return {}
    try:
        options = json.loads(raw)
    except ValueError as error:
        raise AICPlanningPolicyError(f"{PLANNING_SEARCH_ENV} must contain a JSON object", public=True) from error
    if (
        not isinstance(options, dict)
        or options.keys() - _PLANNING_OPTION_KEYS.keys()
        or any(
            not isinstance(values, dict) or values.keys() - _PLANNING_OPTION_KEYS[section]
            for section, values in options.items()
        )
    ):
        raise AICPlanningPolicyError(f"{PLANNING_SEARCH_ENV} contains unsupported sections or fields", public=True)
    for key, value in options.get("search_space", {}).items():
        role, _, setting = key.partition("_")
        if role in {"agg", "prefill", "decode"} and (
            not isinstance(value, list)
            or not 1 <= len(value) <= 256
            or any(vllm_settings_problem({setting: item}) for item in value)
            or len(set(value)) != len(value)
        ):
            raise AICPlanningPolicyError(
                f"{PLANNING_SEARCH_ENV} requires a list of distinct valid values for {key}", public=True
            )
    for key in ("max_rounds", "candidates_per_round"):
        sweep = options.get("sweep", {})
        if key in sweep and (type(sweep[key]) is not int or not 1 <= sweep[key] <= 256):
            raise AICPlanningPolicyError(f"{PLANNING_SEARCH_ENV} requires {key} between 1 and 256", public=True)
    return {section: values for section, values in options.items() if values}


BATCH_SIZE_FIELDS = ("batch_size", "prefill_batch_size", "decode_batch_size")
BATCH_SIZE_UNSUPPORTED = "AISimulate engine replay does not support explicit batch sizes"
VLLM_INTEGER_SETTINGS = {
    "block_size",
    "max_num_seqs",
    "max_num_batched_tokens",
    "max_model_len",
    "num_gpu_blocks",
    "moe_tp_size",
    "moe_ep_size",
    "cp_size",
    "dcp_size",
    "kv_cache_bytes_per_token",
}
VLLM_BOOLEAN_SETTINGS = {"enable_prefix_caching", "enable_chunked_prefill"}
VLLM_DTYPE_SETTINGS = {
    "gemm_dtype": "GEMMQuantMode",
    "moe_dtype": "MoEQuantMode",
    "fmha_dtype": "FMHAQuantMode",
    "kv_cache_dtype": "KVCacheQuantMode",
    "comm_dtype": "CommQuantMode",
}
VLLM_AIC_SETTINGS = {"moe_tp_size", "moe_ep_size", "cp_size", "dcp_size"} | VLLM_DTYPE_SETTINGS.keys()
SGLANG_CONTEXT_SETTINGS = {"cp_size", "dcp_size"}
VLLM_ENGINE_SETTINGS = (
    VLLM_INTEGER_SETTINGS
    | VLLM_BOOLEAN_SETTINGS
    | VLLM_DTYPE_SETTINGS.keys()
    | {"gpu_memory_utilization", "host_offload"}
)


def parse_host_offload(value: object) -> HostOffloadConfig:
    from aisim.config.engine import HostOffloadConfig

    try:
        return HostOffloadConfig.model_validate(value)
    except ValidationError as error:
        raise ValueError("Invalid AISimulate host_offload configuration") from error


def vllm_settings_problem(settings: dict[str, Any]) -> str | None:
    for key, value in settings.items():
        if key == "host_offload":
            try:
                parse_host_offload(value)
            except ValueError as error:
                return str(error)
            continue
        if key in VLLM_INTEGER_SETTINGS and type(value) is int and value > 0:
            continue
        if key in VLLM_BOOLEAN_SETTINGS and isinstance(value, bool):
            continue
        if key == "gpu_memory_utilization" and type(value) in (int, float) and 0 < value <= 1:
            continue
        if key in VLLM_DTYPE_SETTINGS and isinstance(value, str):
            from aisim_core import quantization

            if value in getattr(quantization, VLLM_DTYPE_SETTINGS[key]).__members__:
                continue
        return f"Unsupported AISimulate replay value for {key}"
    return None


class _SearchBudgetExceededError(Exception):
    pass


def _support_sdk():
    try:
        from aisim.sdk.common import check_support as sdk_check_support
        from aisim.sdk.utils import get_model_config_from_model_path
    except ImportError as error:
        raise AICError(
            "AISimulate is unavailable; install the project dependencies with python -m pip install -e .",
            public=True,
        ) from error
    except Exception as error:
        logger.exception("AISimulate initialization failed")
        raise AICError(
            "AISimulate could not initialize. Check the backend dependency installation and server logs.",
            public=True,
        ) from error
    return sdk_check_support, get_model_config_from_model_path


def _support_flags(result: Any) -> tuple[bool, bool]:
    agg = getattr(result, "agg_supported", None)
    disagg = getattr(result, "disagg_supported", None)
    if agg is not None or disagg is not None:
        return bool(agg), bool(disagg)
    if isinstance(result, tuple) and len(result) >= 2:
        return bool(result[0]), bool(result[1])
    raise AICError("AISimulate returned an unsupported capability result")


def check_support_sync(request: AICRequest) -> AICSupportResponse:
    sdk_check_support, get_model_config_from_model_path = _support_sdk()
    try:
        try:
            architecture = get_model_config_from_model_path(request.model_name)["architecture"]
        except Exception:
            architecture = None
        result = sdk_check_support(
            request.model_name,
            request.aic_system_name,
            request.aic_backend_name.lower(),
            architecture=architecture,
        )
        agg_supported, disagg_supported = _support_flags(result)
    except Exception as error:
        raise AICError(str(error)) from error
    supported = agg_supported or disagg_supported
    return AICSupportResponse(
        supported=supported,
        agg_supported=agg_supported,
        disagg_supported=disagg_supported,
        reason=None
        if supported
        else (f"{request.model_name} is not supported on {request.aic_system_name} with {request.aic_backend_name}"),
        constraints={"gpu_count": request.gpu_count},
    )


async def check_support(request: AICRequest) -> AICSupportResponse:
    return await asyncio.to_thread(check_support_sync, request)


def search_rank_key(item: dict[str, Any], *, has_load: bool) -> tuple[float, ...]:
    return (
        -item.get("load", 0),
        item["num_total_gpus"] if has_load else -item["throughput_tokens_per_sec"],
        -item["throughput_tokens_per_sec"],
        item["ttft_ms"],
    )


def search_sync(
    request: AICRequest,
    *,
    topology_grid: tuple[list[int], list[int]] | None = None,
    search_space: dict[str, Any] | None = None,
    load_domain: tuple[str, list] | None = None,
    e2e_target_ms: float | None = None,
    workload_options: dict[str, Any] | None = None,
    goal_options: dict[str, Any] | None = None,
    sweep_options: dict[str, Any] | None = None,
    planning_options: dict[str, dict[str, Any]] | None = None,
) -> AICSearchResponse:
    """Recommend only configurations evaluated by the native engine replay sweeper."""
    deadline = monotonic() + 60.0
    if topology_grid is not None:
        grid = [
            {"tp": tp, "replicas": replicas, "moe_tp": tp}
            for tp in sorted(topology_grid[0])
            for replicas in sorted(topology_grid[1])
            if tp * replicas <= request.gpu_count
        ]
        if not grid:
            return AICSearchResponse(search_complete=True)
        search_space = {"deployment_mode": ["agg"], "parallel_configs": grid}
    try:
        from aisim.runner import EngineReplayRunnerFactory
        from aisim.sweeper import SmartSearchConfig, Sweeper
        from aisim.sweeper.model_hw import NoViableParallelConfig

        has_load = load_domain is None and (
            request.target_concurrency is not None or request.target_request_rate is not None
        )
        concurrency = request.target_concurrency
        if concurrency is not None and not concurrency.is_integer():
            raise AICError("Engine replay requires an integer concurrency target")
        min_request_count = 2 * int(concurrency or 1)
        if load_domain is not None:
            field, choices = load_domain
            min_request_count = 2 * max(choices) if field == "concurrency" else 0
        workload_options = {key: value for key, value in (workload_options or {}).items() if value is not None}
        request_count = max(workload_options.pop("request_count", request.num_requests), min_request_count)
        if request_count > 100000:
            raise AICError("Engine replay request count exceeds 100000")
        workload = {
            "isl": request.mean_input_tokens,
            "osl": request.mean_output_tokens,
            "request_count": request_count,
            "random_range_ratio": 1.0,
            **(
                {"request_rate": request.target_request_rate}
                if request.target_request_rate is not None
                else {"concurrency": int(concurrency or 1)}
            ),
            **workload_options,
        }
        if load_domain is not None:
            workload.pop("concurrency", None)
            workload.pop("request_rate", None)
            workload.update(
                {field: choices[0]},
                load_search_field=field,
                load_choices=choices,
                load_integer=field == "concurrency",
            )
        policy = planning_options or {}
        goal_overrides = {
            key: value for key, value in {**(goal_options or {}), **policy.get("goal", {})}.items() if value is not None
        }
        goal_target = goal_overrides.get("target", "min_gpus" if has_load else "throughput")
        goal_config = {
            "target": goal_target,
            "strict_sla": True,
            "sla": (
                {"e2e_ms": e2e_target_ms}
                if e2e_target_ms is not None
                else {"ttft_ms": request.ttft_target_ms or 2000.0, "itl_ms": request.tpot_target_ms or 30.0}
            ),
            **(
                {"min_goodput_rps": request.target_request_rate}
                if goal_target == "min_gpus" and has_load and request.target_request_rate is not None
                else {}
            ),
            **goal_overrides,
        }
        strict_sla = bool(goal_config.get("strict_sla", True))
        sweep_config = {
            "algorithm": "random",
            "parallel_evals": 1,
            "max_rounds": request.max_evaluations,
            "max_trials": request.max_evaluations,
            "candidates_per_round": 1,
            "max_eval_seconds": 20.0,
            "seed": 42,
            **{key: value for key, value in (sweep_options or {}).items() if value is not None},
            **policy.get("sweep", {}),
        }
        try:
            config = SmartSearchConfig.model_validate(
                {
                    "search_space": {
                        "model_name": request.model_name,
                        "hardware_sku": request.aic_system_name,
                        "backend": [request.aic_backend_name.lower()],
                        "deployment_mode": ["agg", "disagg"] if request.gpu_count > 1 else ["agg"],
                        "database_mode": request.aic_database_mode.upper(),
                        "gpu_budget": request.gpu_count,
                        **(search_space or {}),
                        **policy.get("search_space", {}),
                    },
                    "adapters": {},
                    "workload": workload,
                    "goal": goal_config,
                    "sweep": sweep_config,
                }
            )
        except ValidationError as error:
            if not policy:
                raise
            fields = ", ".join(sorted({".".join(map(str, item["loc"])) or "configuration" for item in error.errors()}))
            raise AICPlanningPolicyError(
                f"{PLANNING_SEARCH_ENV} is invalid for this search: {fields}", public=True
            ) from error
        records = []
        budget_exceeded = False

        def on_candidate(record):
            records.append(record)
            if monotonic() >= deadline:
                raise _SearchBudgetExceededError

        try:
            result = Sweeper(
                runner_factory=EngineReplayRunnerFactory(determinism="canonical_v1"),
                show_progress=False,
            ).run(config, top_n=None, on_candidate=on_candidate)
            records = result.candidates
        except _SearchBudgetExceededError:
            budget_exceeded = True
        except NoViableParallelConfig:
            if search_space is None or topology_grid is not None:
                raise
            return AICSearchResponse(
                search_complete=True,
                warnings=["No requested topology was viable for the selected AISimulate backend, model and hardware."],
            )
        configs = []
        for record in records:
            if record.status != "feasible":
                continue
            metrics = record.metrics
            required = ("mean_ttft_ms", "mean_tpot_ms", "output_throughput_tok_s", "duration_ms")
            if any(
                isinstance(metrics.get(name), bool)
                or not isinstance(metrics.get(name), (int, float))
                or not math.isfinite(metrics[name])
                or metrics[name] <= 0
                for name in required
            ):
                continue
            if (
                metrics.get("completed_requests") != request_count
                or metrics.get("num_requests") != request_count
                or metrics.get("num_ttft_samples", 0) <= 0
                or metrics.get("num_tpot_samples", 0) <= 0
                or (
                    strict_sla
                    and e2e_target_ms is None
                    and (
                        metrics["mean_ttft_ms"] > (request.ttft_target_ms or 2000)
                        or metrics["mean_tpot_ms"] > (request.tpot_target_ms or 30)
                    )
                )
                or not record.used_gpus
                or record.used_gpus > request.gpu_count
            ):
                continue
            topology = record.config
            mode = record.config["deployment_mode"]
            if topology_grid is not None and not any(
                mode == "agg" and all(topology.get(key, topology.get("tp")) == value for key, value in shape.items())
                for shape in grid
            ):
                continue
            if (
                strict_sla
                and e2e_target_ms is not None
                and not (
                    metrics.get("num_e2e_latency_samples", 0) > 0
                    and 0 < metrics.get("mean_e2e_latency_ms", math.inf) <= e2e_target_ms
                )
            ):
                continue
            prefixes = ("",) if mode == "agg" else ("prefill_", "decode_")
            if (search_space is None or topology_grid is not None) and any(
                topology.get(f"{prefix}{axis}", 1) != 1
                for prefix in prefixes
                for axis in ("pp", "attention_dp", "moe_ep")
            ):
                continue
            item = {
                "mode": mode,
                "execution_mode": "engine_replay",
                "num_total_gpus": record.used_gpus,
                "ttft_ms": metrics["mean_ttft_ms"],
                "tpot_ms": metrics["mean_tpot_ms"],
                **(
                    {"e2e_ms": metrics["mean_e2e_latency_ms"]}
                    if search_space is not None and metrics.get("mean_e2e_latency_ms")
                    else {}
                ),
                "throughput_tokens_per_sec": metrics["output_throughput_tok_s"],
                "replay_metrics": dict(metrics),
                "engine_configuration": {
                    key: value
                    for key, value in topology.items()
                    if key
                    in {
                        "backend_version",
                        "moe_backend",
                        "attention_backend",
                        "moe_kernel_source",
                        "enable_eplb",
                        "wideep_num_slots",
                        "speculation",
                        "kv_transfer_bytes_per_token",
                        "kv_transfer_bandwidth",
                        "kv_transfer_timing_mode",
                    }
                    or any(
                        key.startswith(f"{role}_")
                        and key.removeprefix(f"{role}_")
                        in {
                            "max_num_seqs",
                            "max_num_batched_tokens",
                            "block_size",
                            "gpu_memory_utilization",
                            "enable_prefix_caching",
                            "num_gpu_blocks",
                            "kv_bytes_per_token",
                            "native_host_offload",
                        }
                        for role in ("agg", "prefill", "decode")
                    )
                },
            }
            if search_space is not None and topology_grid is None:
                item.update(
                    {
                        f"{prefix}{axis}": topology.get(f"{prefix}{axis}", 1)
                        for prefix in prefixes
                        for axis in ("pp", "attention_dp", "moe_ep")
                    }
                )
            if load_domain is not None:
                if topology.get("traffic_load") not in choices:
                    continue
                item["load"] = topology["traffic_load"]
            if mode == "agg":
                item.update(tp=topology["tp"], replicas=topology["replicas"])
            else:
                item.update(
                    prefill_tp=topology["prefill_tp"],
                    prefill_replicas=topology["prefill_replicas"],
                    decode_tp=topology["decode_tp"],
                    decode_replicas=topology["decode_replicas"],
                )
            configs.append(item)
        configs.sort(key=lambda item: search_rank_key(item, has_load=has_load))
        if not configs and search_space is None and not policy:
            raise AICError(
                "AISimulate engine replay found no complete configuration meeting the TTFT/TPOT SLOs "
                f"within the {request.gpu_count}-GPU budget and {request.max_evaluations}-evaluation search limit. "
                + ("The 60-second wall-clock budget was exhausted. " if budget_exceeded else "")
                + "This bounded search does not prove that no feasible configuration exists."
            )
        response = AICSearchResponse(
            configs=configs if search_space is not None else configs[: request.max_candidates],
            chosen_mode=configs[0]["mode"] if configs else None,
            search_complete=search_space is not None and not budget_exceeded,
            evaluated_candidates=len(records),
            warnings=[
                "Bounded engine-replay search; optimality and real-world accuracy are not established. "
                "Latency limits apply to means, not percentiles. Reproduce the returned engine_configuration."
            ]
            + (
                ["The 60-second wall-clock budget was exhausted; returning completed feasible predictions only."]
                if budget_exceeded
                else []
            ),
        )
        if not policy:
            return response
        effective = config.model_dump(mode="json")
        return AICPlanningSearchResponse(
            **response.model_dump(),
            planning_search_options={
                section: {key: effective[section][key] for key in values} for section, values in policy.items()
            },
        )
    except AICError:
        raise
    except Exception as error:
        raise AICError(str(error)) from error


async def search(request: AICRequest, *, for_planning: bool = False) -> AICSearchResponse:
    options = planning_search_options() if for_planning else {}
    if not options:
        return await asyncio.to_thread(search_sync, request)
    return await asyncio.to_thread(search_sync, request, planning_options=options)


def _read_worker_log_tail(log_path: Path) -> str:
    with log_path.open("rb") as output:
        output.seek(max(0, output.seek(0, os.SEEK_END) - 4096))
        return output.read().decode(errors="replace")


async def dynamo_recommend(config: dict[str, Any]) -> dict[str, Any]:
    """Run the Dynamo adapter without importing its dependencies into Lens."""
    python = os.environ.get("LENS_DYNAMO_PYTHON") or str(Path(sys.prefix) / "dynamo/bin/python")
    with TemporaryDirectory(prefix="lens-dynamo-") as directory:
        root = Path(directory)
        input_path = root / "input.json"
        input_path.write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
        try:
            with (root / "worker.log").open("wb") as output:
                process = await asyncio.create_subprocess_exec(
                    python,
                    "-I",
                    "-m",
                    "aisim",
                    "recommend",
                    "--stack",
                    "dynamo",
                    "--config",
                    str(input_path),
                    "--output-dir",
                    str(root / "output"),
                    stdout=output,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    await asyncio.wait_for(process.wait(), timeout=120)
                except (TimeoutError, asyncio.CancelledError):
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGINT)
                    try:
                        await asyncio.wait_for(process.wait(), timeout=8)
                    except (TimeoutError, asyncio.CancelledError):
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
                    raise
            ledger = root / "output/recommendation.json"
            diagnostic = ""
            if process.returncode:
                diagnostic = _read_worker_log_tail(root / "worker.log")
                logger.warning("AISimulate Dynamo failed (%s): %s", process.returncode, diagnostic)
            if process.returncode == 0 or (process.returncode == 1 and ledger.is_file()):
                report = json.loads(ledger.read_text(encoding="utf-8"))
                if not isinstance(report, dict) or not isinstance(report.get("candidates"), list):
                    raise ValueError("Invalid recommendation ledger")
                if process.returncode == 0 or (
                    isinstance(report.get("counts"), dict) and report["counts"].get("feasible") == 0
                ):
                    return report
            topology_unsupported = any(
                message in diagnostic
                for message in (
                    "no configured backend can run the pinned parallel_configs",
                    "no deployment_mode has a viable parallel config",
                )
            )
            if process.returncode == 2 and topology_unsupported:
                raise AICDynamoUnsupportedTopologyError(
                    "No simulator backend or performance data supports this topology.", public=True
                )
            raise AICError("AISimulate Dynamo could not complete the joint search. Check simulator logs.", public=True)
        except FileNotFoundError as error:
            message = (
                "The isolated AISimulate Dynamo runtime is not installed."
                if error.filename == python
                else "AISimulate Dynamo did not write a recommendation ledger."
            )
            raise AICError(message, public=True) from error
        except TimeoutError as error:
            raise AICError("AISimulate Dynamo joint search timed out.", public=True) from error
        except (OSError, ValueError) as error:
            raise AICError("AISimulate Dynamo returned an unreadable recommendation.", public=True) from error


def _first_admission_host_reuse_ratio(native_report: object) -> float | None:
    if not isinstance(native_report, dict) or not isinstance(records := native_report.get("per_request"), list):
        return None
    total_input = total_reused = 0
    for record in records:
        if not isinstance(record, dict):
            raise AICError("Engine replay returned an invalid per-request record")
        if record.get("first_admit_ms") is None:
            continue
        reused = record.get("first_admission_host_reused_input_tokens")
        if reused is None:
            return None  # The runtime did not report tier attribution for every admitted request.
        input_tokens = record.get("input_length")
        if type(input_tokens) is not int or type(reused) is not int or not 0 <= reused <= input_tokens:
            raise AICError("Engine replay returned invalid CPU cache reuse counts")
        total_input += input_tokens
        total_reused += reused
    return total_reused / total_input if total_input else None


def estimate_sync(payload: AICEstimateRequest) -> dict[str, Any]:
    """Replay one fixed deployment without analytical prediction or topology search."""
    if any(getattr(payload, name) is not None for name in BATCH_SIZE_FIELDS):
        raise AICError(BATCH_SIZE_UNSUPPORTED, public=True)
    is_agg = payload.scenario == "inference_scheduling"
    backend = payload.aic_backend_name.lower()
    has_parallelism = any(
        size != 1
        for size in (
            payload.pp,
            payload.dp,
            payload.prefill_pp,
            payload.prefill_dp,
            payload.decode_pp,
            payload.decode_dp,
        )
    )
    setting_names = payload.engine_settings.keys() | {
        key for settings in payload.role_engine_settings.values() for key in settings
    }
    allowed = SGLANG_CONTEXT_SETTINGS if backend == "sglang" else set()
    if backend != "vllm" and (has_parallelism or setting_names - allowed or payload.engine_version):
        raise AICError("Explicit PP, DP and engine settings require vLLM replay", public=True)
    if problem := vllm_settings_problem(payload.engine_settings):
        raise AICError(problem, public=True)
    if is_agg and payload.role_engine_settings:
        raise AICError("Role engine settings require P/D replay", public=True)
    for role, settings in payload.role_engine_settings.items():
        if role == "decode" and "enable_chunked_prefill" in settings:
            raise AICError("enable_chunked_prefill cannot be set for decode", public=True)
        if problem := vllm_settings_problem(settings):
            raise AICError(problem, public=True)

    def context_size(role: str) -> int:
        return (payload.engine_settings | payload.role_engine_settings.get(role, {})).get("cp_size", 1)

    required_gpus = (
        payload.tp * payload.pp * payload.dp * payload.replicas * context_size("aggregated")
        if is_agg
        else payload.prefill_tp
        * payload.prefill_pp
        * payload.prefill_dp
        * payload.prefill_replicas
        * context_size("prefill")
        + payload.decode_tp * payload.decode_pp * payload.decode_dp * payload.decode_replicas * context_size("decode")
    )
    if payload.gpu_count != required_gpus:
        raise AICError(f"Requested topology requires {required_gpus} GPUs, not {payload.gpu_count}")
    try:
        from aisim.runner import EngineReplayRunner, EngineReplayRunnerFactory
        from aisim.sweeper.replay import BackendDeploymentSpec, ReplayOutputRequirements, ReplaySpec
        from aisim_core.sdk.errors import PerfDataNotAvailableError

        mode = "agg" if is_agg else "disagg"

        def engine_args(tp: int, pp: int, dp: int, role: str) -> dict[str, Any]:
            settings = payload.engine_settings | payload.role_engine_settings.get(role, {})
            if payload.offload_bytes is not None or "host_offload" in settings:
                from aisim.config.engine import HostOffloadConfig

                if payload.offload_bytes is not None:
                    kv_bytes_per_token = settings.get("kv_cache_bytes_per_token")
                    if kv_bytes_per_token is None:
                        try:
                            from aisim.capacity import estimate_kv_bytes_per_token

                            kv_bytes_per_token = estimate_kv_bytes_per_token(
                                payload.model_name,
                                tp_size=tp,
                                pp_size=pp,
                                moe_tp_size=settings.get("moe_tp_size", 1),
                                moe_ep_size=settings.get("moe_ep_size", 1),
                                kvcache_quant_mode=settings.get("kv_cache_dtype"),
                                worker_type=role,
                                system=payload.aic_system_name,
                                backend=backend,
                                backend_version=payload.engine_version,
                                attention_dp_size=dp,
                            )
                        except Exception as error:
                            raise AICError(
                                f"Could not derive KV cache bytes per token for offload: {error}",
                                public=True,
                            ) from error
                        settings["kv_cache_bytes_per_token"] = kv_bytes_per_token
                    if (
                        isinstance(kv_bytes_per_token, bool)
                        or not isinstance(kv_bytes_per_token, int | float)
                        or int(kv_bytes_per_token) <= 0
                    ):
                        raise AICError(
                            "KV cache bytes per token must be a positive integer for offload",
                            public=True,
                        )
                    block_size = settings.get("block_size")
                    if block_size is None:
                        block_size = {"vllm": 64, "sglang": 1, "trtllm": 32}.get(backend, 64)
                    if isinstance(block_size, bool) or not isinstance(block_size, int | float) or int(block_size) <= 0:
                        raise AICError("KV cache block_size must be a positive integer for offload", public=True)
                    num_host_blocks = payload.offload_bytes // (int(kv_bytes_per_token) * int(block_size))
                    if num_host_blocks < 1:
                        raise AICError("KV offload capacity is smaller than one KV cache block", public=True)
                    host_offload_cfg = dict(settings.pop("host_offload", {}))
                    host_offload_cfg.setdefault("num_host_blocks", num_host_blocks)
                    settings["native_host_offload"] = HostOffloadConfig.model_validate(host_offload_cfg).model_dump(
                        mode="json"
                    )
                else:
                    if "kv_cache_bytes_per_token" not in settings:
                        raise AICError("host_offload requires kv_cache_bytes_per_token for the same role", public=True)
                    settings["native_host_offload"] = HostOffloadConfig.model_validate(
                        settings.pop("host_offload")
                    ).model_dump(mode="json")
            moe_width = settings.get("moe_tp_size", 1) * settings.get("moe_ep_size", 1)
            if {"moe_tp_size", "moe_ep_size"} & settings.keys() and moe_width != tp * dp * context_size(role):
                raise AICError("MoE TP x EP must equal attention TP x DP x PCP", public=True)
            if tp % settings.get("dcp_size", 1):
                raise AICError("Decode context parallelism must divide tensor parallelism", public=True)
            if role == "aggregated" and settings.get("cp_size", 1) > 1 and settings.get("dcp_size", 1) > 1:
                raise AICError("Aggregated replay cannot combine prefill and decode context parallelism", public=True)
            if role == "decode" and settings.get("cp_size", 1) > 1:
                raise AICError("Prefill context parallelism cannot be set for decode", public=True)
            return {
                **{
                    (f"aic_{key}" if key in VLLM_AIC_SETTINGS else key): value
                    for key, value in settings.items()
                    if role != "decode" or key != "enable_chunked_prefill"
                },
                "aic_model_path": payload.model_name,
                "aic_system": payload.aic_system_name,
                "aic_backend": backend,
                "aic_database_mode": payload.aic_database_mode.upper(),
                "tensor_parallel_size": tp,
                "aic_tp_size": tp,
                **({"aic_pp_size": pp} if pp != 1 else {}),
                **({"dp_size": dp, "aic_attention_dp_size": dp} if dp != 1 else {}),
            }

        deployment = BackendDeploymentSpec(
            deployment_mode=mode,
            backend=backend,
            backend_version=payload.engine_version or "",
            agg_engine_args=engine_args(payload.tp, payload.pp, payload.dp, "aggregated") if is_agg else None,
            prefill_engine_args=None
            if is_agg
            else engine_args(payload.prefill_tp, payload.prefill_pp, payload.prefill_dp, "prefill"),
            decode_engine_args=None
            if is_agg
            else engine_args(payload.decode_tp, payload.decode_pp, payload.decode_dp, "decode"),
            num_workers=payload.replicas if is_agg else 0,
            num_prefill_workers=0 if is_agg else payload.prefill_replicas,
            num_decode_workers=0 if is_agg else payload.decode_replicas,
        )
        spec = ReplaySpec(
            backend_deployment=deployment,
            workload={
                "isl": payload.mean_input_tokens,
                "osl": payload.mean_output_tokens,
                "request_count": payload.num_requests,
                **({"max_sim_time_ms": payload.max_virtual_time_s * 1000} if payload.max_virtual_time_s else {}),
                **({"cached_prefix_tokens": payload.cached_prefix_tokens} if payload.cached_prefix_tokens else {}),
                **({"random_seed": payload.seed, "arrival_seed": payload.seed} if payload.seed is not None else {}),
                **(
                    {"request_rate": payload.target_request_rate}
                    if payload.target_request_rate is not None
                    else {"concurrency": payload.target_concurrency or 1}
                ),
                "random_range_ratio": payload.random_range_ratio,
            },
            goal={},
            concurrency=None if payload.target_request_rate is not None else payload.target_concurrency or 1,
        )
        runner = EngineReplayRunner(
            worker_id=0,
            capabilities=EngineReplayRunnerFactory().capabilities(),
            determinism="canonical_v1",
        )
        try:
            report = (
                runner.run(spec, output_requirements=ReplayOutputRequirements(capture_per_request=True))
                if payload.offload_bytes is not None
                else runner.run(spec)
            )
        except PerfDataNotAvailableError as error:
            raise AICPerformanceDataMissingError(str(error)) from error
        finally:
            runner.close()
        metrics = dict(report.metrics)
        if payload.offload_bytes is not None:
            ratio = _first_admission_host_reuse_ratio(report.metadata.get("native_report"))
            if ratio is not None:
                metrics["first_admission_host_reuse_ratio"] = ratio
        for name in ("num_requests", "completed_requests", "num_ttft_samples", "num_tpot_samples", "duration_ms"):
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise AICError(f"Engine replay returned invalid {name}")
            if name != "duration_ms" and value != int(value):
                raise AICError(f"Engine replay returned invalid {name}")
        if not metrics["completed_requests"] <= metrics["num_requests"] <= payload.num_requests:
            raise AICError("Engine replay returned inconsistent request counts")
        if payload.max_virtual_time_s is None:
            if metrics["completed_requests"] != payload.num_requests:
                raise AICError("Engine replay did not complete every requested request")
            if metrics["duration_ms"] == 0:
                raise AICError("Engine replay returned invalid duration_ms")
        sample_counts = {"mean_ttft_ms": "num_ttft_samples", "mean_tpot_ms": "num_tpot_samples"}
        for name in (*sample_counts, "output_throughput_tok_s"):
            if name in sample_counts and not metrics[sample_counts[name]]:
                if payload.max_virtual_time_s is None:
                    raise AICError(f"Engine replay returned invalid {sample_counts[name]}")
                continue
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise AICError(f"Engine replay returned invalid {name}")
        prediction = {
            "mode": mode,
            "execution_mode": "engine_replay",
            "num_total_gpus": required_gpus,
            "ttft_ms": metrics.get("mean_ttft_ms") if metrics["num_ttft_samples"] else None,
            "tpot_ms": metrics.get("mean_tpot_ms") if metrics["num_tpot_samples"] else None,
            "throughput_tokens_per_sec": metrics.get("output_throughput_tok_s") if metrics["duration_ms"] else None,
            "replay_metrics": metrics,
        }
        if is_agg:
            prediction.update(tp=payload.tp, pp=payload.pp, dp=payload.dp, replicas=payload.replicas)
        else:
            prediction.update(
                prefill_tp=payload.prefill_tp,
                prefill_pp=payload.prefill_pp,
                prefill_dp=payload.prefill_dp,
                prefill_replicas=payload.prefill_replicas,
                decode_tp=payload.decode_tp,
                decode_pp=payload.decode_pp,
                decode_dp=payload.decode_dp,
                decode_replicas=payload.decode_replicas,
            )
        return prediction
    except AICError:
        raise
    except Exception as error:
        raise AICError(str(error)) from error


async def estimate(payload: AICEstimateRequest) -> dict[str, Any]:
    return await asyncio.to_thread(estimate_sync, payload)
