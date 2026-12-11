"""The shared adapter reuses, rather than replaces, native AIC operations."""

from unittest.mock import AsyncMock

import pytest

from llm_d_lens.estimate_tools.aic import adapter, service
from llm_d_lens.estimate_tools.aic.models import AICExperimentRequest, AICRequest, AICSupportResponse
from llm_d_lens.estimate_tools.models import EstimateRequest


def request(**changes):
    return EstimateRequest.model_validate(
        {
            "model": {"name": "example/model"},
            "hardware": {"profile_id": "nvidia", "model": "H100", "nodes": 1, "devices_per_node": 8},
            **changes,
        }
    )


@pytest.mark.parametrize(
    "model,system",
    [
        ("NVIDIA-A100-80GB-PCIe", "a100_pcie"),
        ("A100 SXM", "a100_sxm"),
        ("H100 PCIe", "h100_pcie"),
        ("H100 SXM", "h100_sxm"),
        ("ampere", None),
        ("unknown", None),
    ],
)
def test_shared_adapter_preserves_hardware_form_factor(model, system):
    shared = request(hardware={"profile_id": "nvidia", "model": model, "nodes": 1, "devices_per_node": 8})
    assert adapter.system_name(shared) == system


@pytest.mark.asyncio
@pytest.mark.parametrize("e2e_samples", [0, 12])
async def test_exact_adapter_calls_replay_once_with_explicit_definitions(monkeypatch, e2e_samples):
    call = AsyncMock(
        return_value={
            "execution_mode": "engine_replay",
            "ttft_ms": 100,
            "tpot_ms": 10,
            "throughput_tokens_per_sec": 200,
            "replay_metrics": {
                "num_requests": 12,
                "completed_requests": 12,
                "duration_ms": 5000,
                "num_e2e_latency_samples": e2e_samples,
                "mean_e2e_latency_ms": 230 if e2e_samples else 0,
                "median_ttft_ms": 90,
                "p90_tpot_ms": 14,
                "p95_tpot_ms": 16,
                "mean_itl_ms": 8,
                "p95_itl_ms": 13,
                "p90_output_token_throughput_per_user": 125,
                "request_throughput_rps": 2.4,
            },
        }
    )
    monkeypatch.setattr(service, "estimate", call)
    result = await adapter.estimate(
        request(
            model={"name": "example/model", "precision": "bf16", "quantization": "fp8"},
            configuration={
                "engine": "vllm",
                "engine_version": "0.27.1",
                "engine_settings": {"max_num_seqs": 8, "enable_prefix_caching": False},
                "router_settings": {"policy": "round_robin"},
                "roles": [{"role": "colocated", "pp": 2, "dp": 2}],
            },
            workload={
                "request_rate": 2,
                "prefix_tokens": 32,
                "input_includes_prefix": False,
                "distribution": "native_random",
                "random_range_ratio": 0.5,
            },
            run={"num_requests": 12, "seed": 42},
        )
    )
    call.assert_awaited_once()
    payload = call.call_args.args[0]
    assert payload.aic_system_name == "h100_sxm"
    assert payload.mean_input_tokens == 4032
    assert payload.cached_prefix_tokens == 32
    assert payload.random_range_ratio == 0.5
    assert payload.seed == 42
    assert (payload.pp, payload.dp, payload.gpu_count) == (2, 2, 4)
    assert payload.engine_version == "0.27.1"
    assert payload.engine_settings == {"max_num_seqs": 8, "enable_prefix_caching": False, "gemm_dtype": "fp8"}
    assert payload.target_request_rate == 2
    assert payload.num_requests == 12
    assert result.status == "succeeded"
    assert result.strategy == "engine_replay"
    assert result.runtime_profile == "aisimulate-engine-replay-v1"
    assert result.constraint_assessment == "unknown"
    expected_metrics = [
        ("ttft_ms", "ms", "mean", 100),
        ("tpot_ms", "ms", "mean", 10),
        ("throughput_tokens_per_sec", "token/s", "rate", 200),
        ("ttft_p50_ms", "ms", "p50", 90),
        ("tpot_p90_ms", "ms", "p90", 14),
        ("tpot_p95_ms", "ms", "p95", 16),
    ]
    if e2e_samples:
        expected_metrics.append(("e2e_mean_ms", "ms", "mean", 230))
    expected_metrics.extend(
        [
            ("itl_mean_ms", "ms", "mean", 8),
            ("itl_p95_ms", "ms", "p95", 13),
            ("interactivity_p90", "token/s", "p90", 125),
            ("request_throughput", "requests_per_s", "rate", 2.4),
        ]
    )
    assert [(metric.name, metric.unit, metric.statistic, metric.value) for metric in result.metrics] == expected_metrics
    assert all(metric.window == "replay_duration_ms=5000" for metric in result.metrics)
    assert result.request_accounting == {"submitted": 12, "completed": 12}


@pytest.mark.asyncio
async def test_virtual_time_cutoff_preserves_partial_replay_accounting(monkeypatch):
    call = AsyncMock(
        return_value={
            "execution_mode": "engine_replay",
            "replay_metrics": {
                "num_requests": 1,
                "completed_requests": 0,
                "duration_ms": 0,
                "num_tpot_samples": 0,
                "p95_tpot_ms": 0,
                "mean_itl_ms": 0,
                "p95_itl_ms": 0,
            },
        }
    )
    monkeypatch.setattr(service, "estimate", call)
    result = await adapter.estimate(
        request(
            hardware={
                "profile_id": "nvidia",
                "model": "H100 PCIe",
                "nodes": 1,
                "devices_per_node": 8,
            },
            run={"num_requests": 4, "horizon_s": 0.001},
        )
    )
    payload = call.call_args.args[0]
    assert payload.aic_system_name == "h100_pcie"
    assert payload.max_virtual_time_s == 0.001
    assert result.status == "succeeded"
    assert result.request_accounting == {"planned": 4, "submitted": 1, "completed": 0, "incomplete": 4}
    assert not result.metrics


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,settings",
    [
        ("agg", {"batch_size": 8}),
        ("disagg", {"prefill_batch_size": 2}),
        ("disagg", {"decode_batch_size": 4}),
        ("disagg", {"prefill_batch_size": 2, "decode_batch_size": 4}),
    ],
)
async def test_exact_adapter_rejects_batch_settings_without_running_replay(monkeypatch, mode, settings):
    call = AsyncMock()
    monkeypatch.setattr(service, "estimate", call)
    roles = [{"role": "colocated"}] if mode == "agg" else [{"role": "prefill"}, {"role": "decode"}]
    shared = request(configuration={"mode": mode, "roles": roles, "engine_settings": settings})
    result = await adapter.estimate(shared)
    assert result.status == "unsupported"
    assert result.error.code == "batch_size_not_supported"
    call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "4"])
async def test_invalid_batch_sizes_do_not_invoke_native_estimate(monkeypatch, value):
    call = AsyncMock()
    monkeypatch.setattr(service, "estimate", call)
    result = await adapter.estimate(request(configuration={"engine_settings": {"batch_size": value}}))
    assert result.error.code == "batch_size_not_supported"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_search_and_experiments_delegate_unchanged(monkeypatch):
    search = AsyncMock(return_value=object())
    experiments = AsyncMock(return_value=object())
    monkeypatch.setattr(service, "search", search)
    monkeypatch.setattr(service, "experiments", experiments)
    legacy = AICRequest(model_name="model", aic_system_name="system")
    yaml_request = AICExperimentRequest(yaml_text="manual: {}")
    assert await adapter.search_native(legacy) is search.return_value
    assert await adapter.experiments_native(yaml_request) is experiments.return_value
    search.assert_awaited_once_with(legacy)
    experiments.assert_awaited_once_with(yaml_request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes,code",
    [
        (
            {"hardware": {"profile_id": "unknown", "model": "H100", "nodes": 1, "devices_per_node": 8}},
            "hardware_mapping_missing",
        ),
        (
            {"hardware": {"profile_id": "nvidia", "model": "unknown", "nodes": 1, "devices_per_node": 8}},
            "hardware_mapping_missing",
        ),
        ({"model": {"name": "model", "precision": "fp8"}}, "precision_mapping_missing"),
        ({"configuration": {"engine_settings": {"max_num_seqs": True}}}, "settings_not_representable"),
        ({"configuration": {"router_settings": {"policy": "least_loaded"}}}, "settings_not_representable"),
        ({"configuration": {"offload": {"tiers": [{"bytes": 1073741824}]}}}, "offload_not_representable"),
        ({"configuration": {"pod_placement": "same-node"}}, "placement_not_representable"),
        ({"run": {"num_requests": 0}}, "run_controls_not_representable"),
        ({"run": {"request_deadline_s": 60}}, "run_controls_not_representable"),
        ({"runtime_profiles": {"aisimulate": "unknown"}}, "unknown_runtime_profile"),
    ],
)
async def test_unrepresentable_requests_do_not_invoke_native_estimate(monkeypatch, changes, code):
    call = AsyncMock()
    monkeypatch.setattr(service, "estimate", call)
    result = await adapter.estimate(request(**changes))
    assert result.status == "unsupported"
    assert result.error.code == code
    if changes.get("run", {}).get("request_deadline_s") is not None:
        assert (
            result.error.message
            == "AISimulate engine replay estimate does not support these run controls: request_deadline_s"
        )
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_failure_is_structured_without_backend_details(monkeypatch):
    monkeypatch.setattr(service, "estimate", AsyncMock(side_effect=service.AICError("private path")))
    result = await adapter.estimate(request())
    assert result.status == "failed"
    assert "private" not in result.error.message


@pytest.mark.asyncio
async def test_missing_measured_data_is_explicit_without_backend_details(monkeypatch):
    monkeypatch.setattr(
        service, "estimate", AsyncMock(side_effect=service.AICPerformanceDataMissingError("private database details"))
    )
    result = await adapter.estimate(request())
    assert result.status == "unsupported"
    assert result.error.code == "native_perf_data_missing"
    assert "private" not in result.error.message
    assert result.metrics == []


@pytest.mark.asyncio
async def test_support_uses_selected_serving_mode_and_not_validation_claim(monkeypatch):
    probe = AsyncMock(return_value=AICSupportResponse(supported=True, agg_supported=True, disagg_supported=False))
    monkeypatch.setattr(service, "check_support", probe)
    result = await adapter.support(request())
    assert result.status == "supported"
    assert not result.execution_confirmed
    assert result.evidence_maturity == "unknown"
    probe.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("public", [False, True])
async def test_support_probe_failure_preserves_safe_details(monkeypatch, caplog, public):
    failure = service.AICError("Probe initialization detail", public=public)
    monkeypatch.setattr(service, "check_support", AsyncMock(side_effect=failure))
    estimate_request = request()

    result = await adapter.support(estimate_request)

    assert result.status == "unknown"
    assert result.reason.code == "support_probe_failed"
    assert (str(failure) in result.reason.message) is public
    assert repr(adapter.system_name(estimate_request)) in caplog.text
    assert str(failure) in caplog.text


@pytest.mark.asyncio
async def test_nonfinite_native_metrics_are_not_success(monkeypatch):
    report = {"execution_mode": "engine_replay", "replay_metrics": {}, "ttft_ms": float("inf")}
    monkeypatch.setattr(service, "estimate", AsyncMock(return_value=report))
    result = await adapter.estimate(request())
    assert result.status == "failed"
    assert result.error.code == "invalid_native_metric"


@pytest.mark.parametrize("name", service.BATCH_SIZE_FIELDS)
def test_direct_estimate_exposes_batch_rejection(name):
    payload = service.AICEstimateRequest(
        model_name="example/model",
        aic_system_name="h100_sxm",
        scenario="inference_scheduling",
        gpu_count=1,
        **{name: 4},
    )
    with pytest.raises(service.AICError) as error:
        service.estimate_sync(payload)
    assert error.value.public_message == service.BATCH_SIZE_UNSUPPORTED


@pytest.mark.asyncio
async def test_estimate_sanitizes_and_surfaces_aic_replay_error(monkeypatch):
    from llm_d_lens.estimate_tools.models import EstimateRequest

    request = EstimateRequest.model_validate(
        {
            "tools": ["aisimulate"],
            "model": {"name": "Qwen/Qwen3-32B"},
            "hardware": {"profile_id": "nvidia", "model": "NVIDIA H100", "nodes": 1, "devices_per_node": 1},
            "configuration": {"roles": [{"role": "colocated", "tp": 1, "replicas": 1}]},
        }
    )

    async def fake_estimate(_payload):
        raise service.AICError(
            "no KV budget: non-KV memory (62442176512 bytes) meets/exceeds the KV-cache memory limit (capacity=25769803776 bytes)"
        )

    monkeypatch.setattr(adapter.service, "estimate", fake_estimate)
    evaluation = await adapter.estimate(request)
    assert evaluation.status == "failed"
    assert evaluation.error is not None
    assert evaluation.error.code == "engine_replay_failed"
    assert evaluation.error.message == (
        "AISimulate engine replay failed: "
        "no KV budget: non-KV memory (62442176512 bytes) meets/exceeds the KV-cache memory limit (capacity=25769803776 bytes)"
    )

    async def fake_private_error(_payload):
        raise service.AICError("internal error at /home/user/secret/model.py")

    monkeypatch.setattr(adapter.service, "estimate", fake_private_error)
    private_eval = await adapter.estimate(request)
    assert private_eval.status == "failed"
    assert private_eval.error is not None
    assert private_eval.error.message == "AISimulate engine replay failed"

    async def fake_key_error(_payload):
        raise KeyError("internal_key")

    monkeypatch.setattr(adapter.service, "estimate", fake_key_error)
    key_eval = await adapter.estimate(request)
    assert key_eval.status == "failed"
    assert key_eval.error is not None
    assert key_eval.error.message == "AISimulate engine replay failed"
