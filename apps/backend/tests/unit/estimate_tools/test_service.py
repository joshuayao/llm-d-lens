"""Selection must be validated before any native tool is called."""

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from llm_d_lens.estimate_tools import service
from llm_d_lens.estimate_tools.aic import adapter
from llm_d_lens.estimate_tools.models import (
    Candidate,
    EffectiveConfiguration,
    EstimateRequest,
    Evaluation,
    Problem,
    RecommendationRequest,
    ToolRecommendations,
)


def payload(**changes):
    return {
        "model": {"name": "example/model"},
        "hardware": {"profile_id": "nvidia", "model": "H100", "nodes": 1, "devices_per_node": 8},
        **changes,
    }


def recommendation_payload():
    return payload(
        workload={"distribution": "constant", "request_rate": 2},
        budget={"max_evaluations": 5, "parallelism": 2, "wall_duration_s": 5},
        space={"mode": "find_configuration", "tensor_parallel": [1, 2, 4], "replicas": [1]},
        objective={
            "metric": {
                "name": "ttft_mean_ms",
                "unit": "ms",
                "statistic": "mean",
                "formula": "ttft",
                "population": "completed_requests",
                "window": "simulated",
            },
            "direction": "minimize",
            "tie_breaks": ["device_count"],
        },
    )


def tool_candidates(request, tool, tps):
    candidates = []
    for tp in tps:
        effective = EffectiveConfiguration.from_request(request).model_copy(deep=True)
        effective.configuration.roles[0].tp = tp
        evidence = Evaluation(
            tool=tool, status="succeeded", strategy=tool, configuration_fingerprint=effective.fingerprint
        )
        candidates.append(Candidate(effective_configuration=effective, generated_by=[tool], evaluations=[evidence]))
    return ToolRecommendations(tool=tool, status="succeeded", search_complete=True, candidates=candidates)


@pytest.mark.asyncio
async def test_recommend_runs_concurrently_and_returns_attributed_union(monkeypatch):
    estimator = service.EstimateService()
    aisimulate_started, blis_started = asyncio.Event(), asyncio.Event()

    async def aisimulate(request, operation):
        assert operation == "recommend"
        assert request.evaluation_limit("aisimulate") == 2
        aisimulate_started.set()
        await blis_started.wait()
        return tool_candidates(request, "aisimulate", [1, 2])

    async def blis(request, deadline):
        assert request.evaluation_limit("blis") == 3
        blis_started.set()
        await aisimulate_started.wait()
        return tool_candidates(request, "blis", [2, 4])

    monkeypatch.setattr(estimator, "_aisimulate", aisimulate)
    monkeypatch.setattr(estimator, "_recommend_blis", blis)
    result = await estimator.recommend(recommendation_payload())
    assert result.search_complete and result.outcome == "succeeded"
    assert [candidate.effective_configuration.configuration.roles[0].tp for candidate in result.candidates] == [1, 2, 4]
    assert [candidate.generated_by for candidate in result.candidates] == [
        ["aisimulate"],
        ["aisimulate", "blis"],
        ["blis"],
    ]
    assert [evaluation.tool for evaluation in result.candidates[1].evaluations] == ["aisimulate", "blis"]


@pytest.mark.asyncio
async def test_aisimulate_recommendation_keeps_native_identity_and_integer_counts(monkeypatch):
    request = RecommendationRequest.model_validate(recommendation_payload())
    monkeypatch.setattr(adapter, "system_name", lambda _request: "h100_sxm")
    native = adapter.service.AICSearchResponse(
        configs=[
            {
                "tp": 2,
                "replicas": 1,
                "num_total_gpus": 2,
                "engine_configuration": {"backend_version": "0.24.0", "agg_block_size": 64},
                "ttft_ms": 10.0,
                "tpot_ms": 2.0,
                "throughput_tokens_per_sec": 30.0,
                "replay_metrics": {"num_requests": 32.0, "completed_requests": 32.0, "duration_ms": 1000.0},
            }
        ]
    )
    monkeypatch.setattr(adapter.service, "search_sync", lambda *_args, **_kwargs: native)
    result = await adapter.recommend(request)
    (candidate,) = result.candidates
    assert candidate.generated_by == ["aisimulate"]
    configuration = candidate.effective_configuration.configuration
    assert configuration.engine_version == "0.24.0"
    assert configuration.engine_settings == {"block_size": 64}
    assert candidate.evaluations[0].request_accounting == {"submitted": 32, "completed": 32}


@pytest.mark.asyncio
async def test_aisimulate_recommendation_maps_pd_topology_and_fixed_settings(monkeypatch):
    data = recommendation_payload()
    data.update(
        model={"name": "example/model", "precision": "bf16", "quantization": "fp8"},
        configuration={
            "mode": "disagg",
            "engine_version": "0.24.0",
            "roles": [{"role": "prefill", "tp": 2}, {"role": "decode", "tp": 2}],
            "engine_settings": {"max_num_seqs": 16, "moe_dtype": "fp8", "decode": {"max_num_seqs": 32}},
        },
        space={
            "mode": "find_configuration",
            "role_grids": {"prefill": {"pp": [1, 2], "expert_parallel": [True]}, "decode": {"dp": [2]}},
        },
    )
    request = RecommendationRequest.model_validate(data)
    monkeypatch.setattr(adapter, "system_name", lambda _request: "h100_sxm")

    def search(native, *, search_space, load_domain, e2e_target_ms):
        assert native.tpot_target_ms == 30
        assert load_domain is e2e_target_ms is None
        assert search_space["backend_version"] == "0.24.0"
        assert search_space["gemm_quant_mode"] == search_space["moe_quant_mode"] == "fp8"
        assert search_space["prefill_max_num_seqs"] == [16]
        assert search_space["decode_max_num_seqs"] == [32]
        domains = search_space["parallel_custom_configs_by_mode"]["disagg"]
        assert [shape["pp"] for shape in domains["prefill"]] == [1, 2]
        assert domains["prefill"][1]["moe_ep"] == 2
        assert domains["decode"][0]["attention_dp"] == 2
        return adapter.service.AICSearchResponse(
            configs=[
                {
                    "prefill_tp": 2,
                    "prefill_replicas": 1,
                    "prefill_pp": 2,
                    "prefill_moe_ep": 2,
                    "decode_tp": 2,
                    "decode_replicas": 1,
                    "decode_attention_dp": 2,
                    "num_total_gpus": 8,
                    "engine_configuration": {
                        "backend_version": "0.24.0",
                        "prefill_max_num_seqs": 16,
                        "decode_max_num_seqs": 32,
                    },
                    "ttft_ms": 10.0,
                    "tpot_ms": 2.0,
                    "throughput_tokens_per_sec": 30.0,
                    "replay_metrics": {"num_requests": 32, "completed_requests": 32, "duration_ms": 1000.0},
                }
            ]
        )

    monkeypatch.setattr(adapter.service, "search_sync", search)
    (candidate,) = (await adapter.recommend(request)).candidates
    configuration = candidate.effective_configuration.configuration
    decode, prefill = configuration.roles
    assert (configuration.mode, decode.dp, prefill.pp, prefill.expert_parallel) == ("disagg", 2, 2, True)
    assert configuration.engine_settings == {
        "gemm_dtype": "fp8",
        "moe_dtype": "fp8",
        "prefill": {"max_num_seqs": 16},
        "decode": {"max_num_seqs": 32},
    }
    assert (await service.EstimateService()._recommend_blis(request, 0)).status == "unsupported"


def test_capacity_request_does_not_require_a_separate_workload_target():
    data = recommendation_payload()
    data.update(
        workload={"distribution": "constant"},
        space={"mode": "find_capacity", "concurrencies": [4, 8]},
        aisimulate_e2e_target_ms=500,
    )
    request = RecommendationRequest.model_validate(data)
    worker_payload = request.model_dump_json(exclude_unset=True)
    assert RecommendationRequest.model_validate_json(worker_payload).workload.concurrency == 4
    with pytest.raises(ValidationError, match="cannot be combined"):
        RecommendationRequest.model_validate({**data, "aisimulate_tpot_target_ms": 30})


@pytest.mark.asyncio
async def test_recommend_timeout_preserves_other_result_and_cleans_up(monkeypatch):
    estimator = service.EstimateService(wall_timeout_s=0.05)
    cleaned = asyncio.Event()

    async def aisimulate(request, operation):
        try:
            await asyncio.Future()
        finally:
            cleaned.set()

    async def blis(request, deadline):
        return tool_candidates(request, "blis", [2])

    monkeypatch.setattr(estimator, "_aisimulate", aisimulate)
    monkeypatch.setattr(estimator, "_recommend_blis", blis)
    result = await estimator.recommend(RecommendationRequest.model_validate(recommendation_payload()))
    assert result.outcome == "partial" and not result.search_complete
    assert [search.status for search in result.searches] == ["timed_out", "succeeded"]
    assert result.candidates[0].generated_by == ["blis"]
    assert cleaned.is_set() and estimator._active == 0


@pytest.fixture(autouse=True)
def direct_adapter(monkeypatch):
    async def dispatch(request, operation):
        return await getattr(adapter, operation)(request)

    monkeypatch.setattr(service.EstimateService, "_aisimulate", staticmethod(dispatch))
    monkeypatch.setattr(service, "_default", service.EstimateService())


@pytest.mark.asyncio
async def test_default_invokes_only_aisimulate_once(monkeypatch):
    request = EstimateRequest.model_validate(payload())
    result = Evaluation(
        tool="aisimulate",
        strategy="native_exact",
        status="succeeded",
        configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
    )
    native = AsyncMock(return_value=result)
    monkeypatch.setattr(adapter, "estimate", native)
    batch = await service.estimate(payload())
    native.assert_awaited_once_with(request)
    assert batch.outcome == "succeeded"
    assert [evaluation.tool for evaluation in batch.evaluations] == ["aisimulate"]


@pytest.mark.asyncio
async def test_blis_only_never_invokes_aisimulate(monkeypatch):
    native = AsyncMock()
    monkeypatch.setattr(adapter, "estimate", native)
    batch = await service.estimate(payload(tools=["blis"]))
    native.assert_not_awaited()
    assert batch.outcome == "failed"
    assert batch.evaluations[0].status == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("native_status,outcome", [("succeeded", "partial"), ("failed", "failed")])
async def test_both_tools_retain_independent_outcomes(monkeypatch, native_status, outcome):
    request = EstimateRequest.model_validate(payload(tools=["blis", "aisimulate"]))
    result = Evaluation(
        tool="aisimulate",
        strategy="native_exact",
        status=native_status,
        error=Problem(code="native_estimate_failed", message="Fixture failure") if native_status == "failed" else None,
        configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
    )
    native = AsyncMock(return_value=result)
    monkeypatch.setattr(adapter, "estimate", native)
    batch = await service.estimate(request)
    native.assert_awaited_once_with(request)
    assert batch.outcome == outcome
    assert [evaluation.tool for evaluation in batch.evaluations] == ["blis", "aisimulate"]
    assert batch.evaluations[0].status == "unavailable"
    assert batch.evaluations[0].error.code == "runtime_not_configured"
    assert batch.evaluations[1] == result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"tools": []},
        {"tools": ["blis", "blis"]},
        {"tools": ["unknown"]},
        {"workload": {"concurrency": 2, "request_rate": 2}},
    ],
)
async def test_invalid_requests_fail_before_dispatch(monkeypatch, changes):
    native = AsyncMock()
    monkeypatch.setattr(adapter, "estimate", native)
    with pytest.raises(ValidationError):
        await service.estimate(payload(**changes))
    native.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_exception_preserves_other_outcome(monkeypatch):
    native = AsyncMock(side_effect=RuntimeError("Private upstream details"))
    monkeypatch.setattr(adapter, "estimate", native)
    batch = await service.estimate(payload(tools=["aisimulate", "blis"]))
    assert batch.outcome == "failed"
    assert [evaluation.status for evaluation in batch.evaluations] == ["failed", "unavailable"]
    assert batch.evaluations[0].error.code == "tool_estimate_failed"
    assert "Private" not in batch.model_dump_json()


@pytest.mark.asyncio
async def test_deadline_preserves_completed_tool_result(monkeypatch):
    estimator = service.EstimateService(wall_timeout_s=0.02)
    request = EstimateRequest.model_validate(payload(tools=["blis", "aisimulate"]))
    successful = Evaluation(
        tool="aisimulate",
        strategy="native_exact",
        status="succeeded",
        configuration_fingerprint=EffectiveConfiguration.from_request(request).fingerprint,
    )

    async def blocked(_request, _profile=None):
        await asyncio.Event().wait()

    monkeypatch.setattr(estimator, "_blis", blocked)
    monkeypatch.setattr(adapter, "estimate", AsyncMock(return_value=successful))
    batch = await estimator.estimate(request)
    assert batch.outcome == "partial"
    assert batch.evaluations[0].status == "timed_out"
    assert batch.evaluations[1] == successful
    assert estimator._active == 0


@pytest.mark.asyncio
async def test_admission_and_cancellation_release_capacity(monkeypatch):
    estimator = service.EstimateService(max_active=1)
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def blocked(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    monkeypatch.setattr(adapter, "estimate", blocked)
    task = asyncio.create_task(estimator.estimate(payload()))
    await asyncio.wait_for(started.wait(), 1)
    rejected = await estimator.estimate(payload())
    assert rejected.evaluations[0].error.code == "estimate_busy"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    assert estimator._active == 0


@pytest.mark.asyncio
async def test_locked_runtime_through_shared_service(monkeypatch, tmp_path):
    from llm_d_lens.estimate_tools.blis.service import baseline_profile

    binary, inputs = os.environ.get("LENS_TEST_BLIS_BINARY"), os.environ.get("LENS_TEST_BLIS_INPUTS")
    if not binary or not inputs:
        pytest.skip("Set locked BLIS test inputs for integrated execution")
    profile = baseline_profile(binary=Path(binary), inputs=Path(inputs))
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path))
    native = AsyncMock(side_effect=AssertionError("BLIS-only must not call AISimulate"))
    monkeypatch.setattr(adapter, "estimate", native)
    estimator = service.EstimateService(blis_profiles=(profile,))
    batch = await estimator.estimate(profile.verified_request)
    native.assert_not_awaited()
    assert batch.outcome == "succeeded", batch
    assert batch.evaluations[0].constraint_assessment == "satisfied"
    assert batch.evaluations[0].request_accounting["completed"] == 8
    assert not list((tmp_path / "estimate-tools").iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,device,tp,replicas,load,prefix,complete_catalog",
    [
        ("Qwen/Qwen3-14B", "h100", 1, 1, {"request_rate": 2.0}, 0, False),
        ("Qwen/Qwen3-14B", "h100 sxm", 1, 1, {"request_rate": 2.0}, 0, True),
        ("meta-llama/Llama-3.1-8B-Instruct", "h200", 2, 2, {"concurrency": 2}, 0, False),
        ("Qwen/Qwen3-30B-A3B", "a100_sxm", 2, 1, {"request_rate": 1.0}, 32, False),
        ("deepseek-ai/DeepSeek-V3", "h200", 8, 1, {"request_rate": 1.0}, 0, False),
        ("qwen3-14b", "b200", 2, 1, {"request_rate": 1.0}, 0, False),
        ("qwen3-14b", "l40s", 2, 1, {"request_rate": 1.0}, 0, False),
        ("codellama-34b-instruct-hf", "h200", 2, 1, {"request_rate": 1.0}, 0, True),
        ("meta-llama/Llama-2-70b-hf", "h200", 2, 1, {"request_rate": 1.0}, 0, True),
        ("deepseek-ai/DeepSeek-R1-0528", "h200", 8, 1, {"request_rate": 1.0}, 0, True),
    ],
)
async def test_catalog_runtime_through_shared_service(
    monkeypatch, tmp_path, model, device, tp, replicas, load, prefix, complete_catalog
):
    from llm_d_lens.estimate_tools.blis.service import provisioned_profile

    inputs_variable = "LENS_TEST_BLIS_COMPLETE_INPUTS" if complete_catalog else "LENS_TEST_BLIS_INPUTS"
    binary, inputs = os.environ.get("LENS_TEST_BLIS_BINARY"), os.environ.get(inputs_variable)
    if not binary or not inputs:
        pytest.skip("Set locked BLIS test inputs for catalog execution")
    profile = provisioned_profile(binary=Path(binary), inputs=Path(inputs))
    request = profile.verified_request.model_dump(mode="json")
    request["model"] = {"name": model}
    request["hardware"].update(model=device, nodes=1, devices_per_node=tp * replicas, fabric=None)
    request["configuration"]["roles"] = [{"role": "colocated", "tp": tp, "replicas": replicas}]
    request["configuration"]["engine_settings"] = {
        "block_size": 16,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 1024,
        "max_model_len": 4096,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.9,
    }
    request["workload"] = {
        "distribution": "constant",
        "input_tokens": 128,
        "output_tokens": 16,
        "prefix_tokens": prefix,
        **load,
    }
    request["run"].update(seed=7, num_requests=4)
    monkeypatch.setenv("LENS_SCRATCH_DIR", str(tmp_path))
    native = AsyncMock(side_effect=AssertionError("BLIS-only must not call AISimulate"))
    monkeypatch.setattr(adapter, "estimate", native)
    estimator = service.EstimateService(blis_profiles=(profile,))
    (supported,) = await estimator.support(request)
    assert supported.status == "supported", supported.reason
    assert not supported.execution_confirmed
    batch = await estimator.estimate(request)
    native.assert_not_awaited()
    assert batch.outcome == "succeeded", batch
    (evaluation,) = batch.evaluations
    assert evaluation.constraint_assessment == "satisfied", evaluation.warnings
    assert evaluation.request_accounting["completed"] == 4
    assert (
        evaluation.configuration_fingerprint
        == EffectiveConfiguration.from_request(EstimateRequest.model_validate(request)).fingerprint
    )
    assert evaluation.coefficient_provenance["kernel"]
    expected_device = "h100" if device == "h100 sxm" else device.replace("_", "-")
    assert evaluation.coefficient_provenance["catalog_hardware"] == expected_device
    assert evaluation.coefficient_provenance["catalog_model"] in {
        "qwen3-14b",
        "llama-3.1-8b-instruct",
        "qwen3-30b-a3b",
        "deepseek-v3",
        "codellama-34b-instruct-hf",
        "llama-2-70b-hf",
        "deepseek-r1-0528",
    }
    assert not list((tmp_path / "estimate-tools").iterdir())


@pytest.mark.asyncio
async def test_real_aisimulate_worker_preserves_unsupported_semantics():
    request = EstimateRequest.model_validate(payload(model={"name": "example/model", "precision": "fp8"}))
    async with asyncio.timeout(20):
        result = await service._isolated_aisimulate(request, "estimate")
    assert result.status == "unsupported"
    assert result.error.code == "precision_mapping_missing"


@pytest.mark.asyncio
async def test_real_worker_logs_bounded_stderr(monkeypatch, caplog):
    import sys

    from llm_d_lens.infrastructure.process import spawn

    async def launch(*args, **kwargs):
        return await spawn(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdin.read(); sys.stderr.write('discard-me' + 'x' * 262144 + 'native detail'); sys.exit(1)",
            ],
            **kwargs,
        )

    monkeypatch.setattr(service, "spawn", launch)
    async with asyncio.timeout(5):
        with pytest.raises(ValueError, match="AISimulate worker failed"):
            await service._isolated_aisimulate(EstimateRequest.model_validate(payload()), "estimate")
    assert "native detail" in caplog.text
    assert "discard-me" not in caplog.text
    assert len(caplog.records[-1].message) < 8300


@pytest.mark.asyncio
async def test_real_worker_cancellation_reaps_process_group(monkeypatch):
    import signal
    import sys

    from llm_d_lens.infrastructure.process import spawn

    launched = asyncio.Event()
    child = None

    async def launch(*args, **kwargs):
        nonlocal child
        child = await spawn(
            [
                sys.executable,
                "-c",
                "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(120)",
            ],
            **kwargs,
        )
        assert await child.stdout.readline() == b"ready\n"
        launched.set()
        return child

    monkeypatch.setattr(service, "spawn", launch)
    task = asyncio.create_task(service._isolated_aisimulate(EstimateRequest.model_validate(payload()), "estimate"))
    await asyncio.wait_for(launched.wait(), 2)
    task.cancel()
    async with asyncio.timeout(4):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert child.returncode == -signal.SIGKILL


@pytest.mark.asyncio
async def test_support_uses_same_admission_as_estimate(monkeypatch):
    estimator = service.EstimateService(max_active=1)
    estimator._active = 1
    result = await estimator.support(payload(tools=["blis", "aisimulate"]))
    assert [item.reason.code for item in result] == ["estimate_busy", "estimate_busy"]


@pytest.mark.asyncio
async def test_blis_defaults_missing_engine_version_from_unique_profile(tmp_path, monkeypatch):
    from llm_d_lens.estimate_tools.blis import service as blis
    from llm_d_lens.estimate_tools.models import ToolSupport

    binary = tmp_path / "blis"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    profile = blis.baseline_profile(binary=binary, inputs=inputs)
    profile.catalog_execution = False
    monkeypatch.setattr(
        blis,
        "availability",
        lambda _p: ToolSupport(tool="blis", available=True, status="supported", runtime_profile=profile.id),
    )

    request = profile.verified_request.model_dump(mode="json")
    request["configuration"]["engine_version"] = None
    estimator = service.EstimateService(blis_profiles=(profile,))

    (supported,) = await estimator.support(request)
    assert supported.status == "supported", supported.reason

    mismatched = profile.verified_request.model_dump(mode="json")
    mismatched["configuration"]["engine_version"] = "0.99.0"
    (rejected,) = await estimator.support(mismatched)
    assert rejected.status == "unsupported"
    assert rejected.reason.code == "configuration_not_verified"
