"""Tests for benchmark-backed candidate seed discovery."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from llm_d_lens.agentic.benchmark_evidence import (
    BenchmarkMetrics,
    BenchmarkRecord,
    CandidateConfiguration,
    HardwareDescriptor,
    ModelDescriptor,
    RuntimeFingerprint,
)
from llm_d_lens.agentic.benchmark_evidence import (
    WorkloadProfile as BenchmarkWorkloadProfile,
)
from llm_d_lens.agentic.benchmark_store import JsonBenchmarkRecordStore
from llm_d_lens.agentic.historical_candidate_seeds import HistoricalCandidateSeedRetriever
from llm_d_lens.agentic.planner import PlanningFacts, WorkloadProfile
from llm_d_lens.agentic.planning_requirements import (
    HardwareIdentity,
    ModelIdentity,
    PlanningRequirements,
    RuntimeIdentity,
)
from llm_d_lens.configuration.plan_models import DeploymentRequirements


def _requirements():
    return PlanningRequirements(
        hardware=HardwareIdentity(device_model="Gaudi3", memory_gib=96, form_factor="OAM", device_count=2),
        model=ModelIdentity(model_id="Qwen/Qwen3-8B", architecture="dense", quantization="bf16"),
        runtime=RuntimeIdentity(backend="vllm", backend_version="0.8.5", accelerator_runtime="1.20"),
    )


def _record(benchmark_id: str, configuration: CandidateConfiguration) -> BenchmarkRecord:
    return BenchmarkRecord(
        benchmark_id=benchmark_id,
        timestamp=datetime.now(UTC),
        outcome="succeeded",
        model=ModelDescriptor(
            model_id="Qwen/Qwen3-8B",
            family="Qwen",
            architecture="dense",
            parameter_count_b=8,
            quantization="bf16",
            tokenizer_id="Qwen/Qwen3-8B",
        ),
        hardware=HardwareDescriptor(accelerator="Gaudi3", vram_per_gpu_gib=96, gpu_count=2, form_factor="OAM"),
        runtime=RuntimeFingerprint(backend="vllm", backend_version="0.8.5", accelerator_runtime="1.20"),
        workload=BenchmarkWorkloadProfile(
            mean_input_tokens=4096,
            p95_input_tokens=8192,
            mean_output_tokens=512,
            concurrency=16,
            request_rate=4,
            shared_prefix_ratio=0.7,
            prefill_fraction=0,
        ),
        configuration=configuration,
        metrics=BenchmarkMetrics(ttft_p95_ms=300, tpot_p95_ms=25, throughput_tokens_per_s=700),
    )


def test_retriever_returns_qualified_cross_topology_configuration_as_seed(tmp_path):
    store = JsonBenchmarkRecordStore(tmp_path)
    configuration = CandidateConfiguration(
        topology="pd-disaggregation",
        decode_tp=1,
        decode_replicas=1,
        prefill_tp=1,
        prefill_replicas=1,
    )
    for index in range(3):
        store.save(_record(f"pd-{index}", configuration))
    facts = PlanningFacts(
        model_weight_gib=16,
        vram_per_gpu_gib=96,
        free_gpu_count=2,
        requirements=_requirements(),
        workload_profile=WorkloadProfile(
            mean_input_tokens=4096,
            p95_input_tokens=8192,
            mean_output_tokens=512,
            concurrency=16,
            request_rate=4,
            shared_prefix_ratio=0.7,
        ),
    )

    seeds = HistoricalCandidateSeedRetriever(store).retrieve("Qwen/Qwen3-8B", facts)

    assert len(seeds) == 1
    assert seeds[0].proposal.provider_ref == "pd-disaggregation"
    assert seeds[0].proposal.prefill_tensor_parallel_size == 1
    assert seeds[0].evidence_refs == ("benchmark:pd-0", "benchmark:pd-1", "benchmark:pd-2")


@pytest.mark.parametrize("topology", ["optimized-baseline", "baseline-vllm"])
def test_retriever_handles_mixed_nullable_prefill_configurations(tmp_path, topology):
    store = JsonBenchmarkRecordStore(tmp_path)
    for index in range(3):
        store.save(
            _record(
                f"baseline-{index}",
                CandidateConfiguration(
                    topology=topology,
                    decode_tp=1,
                    decode_replicas=1,
                ),
            )
        )
        store.save(
            _record(
                f"configured-{index}",
                CandidateConfiguration(
                    topology=topology,
                    decode_tp=1,
                    decode_replicas=1,
                    prefill_tp=1,
                    prefill_replicas=1,
                ),
            )
        )
    facts = PlanningFacts(
        model_weight_gib=16,
        vram_per_gpu_gib=96,
        free_gpu_count=2,
        requirements=_requirements(),
        workload_profile=WorkloadProfile(
            mean_input_tokens=4096,
            p95_input_tokens=8192,
            mean_output_tokens=512,
            concurrency=16,
            request_rate=4,
            shared_prefix_ratio=0.7,
        ),
    )

    seeds = HistoricalCandidateSeedRetriever(store).retrieve("Qwen/Qwen3-8B", facts)

    if topology == "baseline-vllm":
        assert seeds == ()
    else:
        assert seeds[0].proposal.provider_ref == "optimized-baseline"


@pytest.mark.parametrize("authorized_record_count", [0, 3])
def test_supplied_authorized_records_never_fall_back_to_global_history(authorized_record_count):
    class Store:
        def find_seed_candidates(self, *_args, **_kwargs):
            pytest.fail("Caller-authorized records must not trigger a global history read")

    configuration = CandidateConfiguration(topology="optimized-baseline", decode_tp=1, decode_replicas=1)
    records = [_record(f"authorized-{index}", configuration) for index in range(authorized_record_count)]
    facts = PlanningFacts(
        16,
        96,
        2,
        requirements=_requirements(),
        workload_profile=WorkloadProfile(
            mean_input_tokens=4096,
            p95_input_tokens=8192,
            mean_output_tokens=512,
            concurrency=16,
            request_rate=4,
            shared_prefix_ratio=0.7,
        ),
    )
    seeds = HistoricalCandidateSeedRetriever(Store()).retrieve("Qwen/Qwen3-8B", facts, records=records)
    if authorized_record_count:
        assert seeds[0].evidence_refs == tuple(f"benchmark:authorized-{index}" for index in range(3))
    else:
        assert seeds == ()


def _recommendation_facts():
    return PlanningFacts(
        16,
        96,
        2,
        requirements=_requirements(),
        workload_profile=WorkloadProfile(
            mean_input_tokens=4096,
            p95_input_tokens=8192,
            mean_output_tokens=512,
            concurrency=16,
            request_rate=4,
            shared_prefix_ratio=0.7,
        ),
    )


def _public_observation(name, configuration, *, value="300", statistic=None):
    return {
        "evidence_id": f"public-rag:{name}",
        "experiment": {"item_id": name, "configuration": configuration},
        "metric": "ttft",
        "statistic": statistic,
        "value": value,
        "unit": "ms",
    }


def test_recommendations_rank_authorized_history_by_recency_and_validate_constraints(tmp_path):
    model = "Qwen/Qwen3-8B"
    facts = _recommendation_facts()
    store = JsonBenchmarkRecordStore(tmp_path)
    records = []
    for name, tp, age in (("older", 1, 25), ("recent", 2, 0), ("too-large", 4, 0), ("stale", 1, 365)):
        configuration = CandidateConfiguration(
            topology="tiered-prefix-cache" if name == "stale" else "optimized-baseline",
            decode_tp=tp,
            decode_replicas=1,
        )
        for index in range(3):
            record = _record(f"{name}-{index}", configuration)
            record.timestamp -= timedelta(days=age)
            records.append(record)
            store.save(record)
    retriever = HistoricalCandidateSeedRetriever(store)
    requirements = DeploymentRequirements(model=model)

    assert retriever.recommendations(model, facts, requirements, records=[]) == []
    recent, older = retriever.recommendations(model, facts, requirements, records=records)
    assert (recent.tensor_parallel_size, older.tensor_parallel_size) == (2, 1)
    assert recent.deployable and older.deployable
    assert recent.score > older.score > 0
    assert recent.score_source == "historical"
    assert set(recent.evidence_ids) == {f"benchmark:recent-{index}" for index in range(3)}
    assert {sample["benchmark_id"] for sample in recent.historical_benchmarks} == {f"recent-{i}" for i in range(3)}
    assert all(sample["time_decay"] < 1 for sample in older.historical_benchmarks)

    budget = DeploymentRequirements(model=model, hard_constraints={"maxAccelerators": 1})
    assert [candidate.id for candidate in retriever.recommendations(model, facts, budget, records=records)] == [
        older.id
    ]


def test_recommendations_reject_internal_negative_or_insufficient_evidence():
    facts = _recommendation_facts()
    configuration = CandidateConfiguration(topology="optimized-baseline", decode_tp=1, decode_replicas=1)
    records = [_record(f"run-{i}", configuration) for i in range(3)]
    failure = _record("failed", configuration).model_copy(update={"outcome": "failed"})
    model = "Qwen/Qwen3-8B"
    requirements = DeploymentRequirements(model=model)
    retriever = HistoricalCandidateSeedRetriever()
    assert retriever.recommendations(model, facts, requirements, records=[*records, failure]) == []
    assert retriever.recommendations(model, facts, requirements, records=[records[0]] * 3) == []


def test_recommendations_rank_public_default_evidence_without_guessing_topology():
    model = "Qwen/Qwen3-8B"
    combined = {"topology": "optimized-baseline", "decode_tp": 1, "decode_replicas": 1}
    split = {
        "topology": "pd-disaggregation",
        "tp": 1,
        "replicas": 1,
        "prefill_tp": 1,
        "prefill_replicas": 1,
    }
    facts = PlanningFacts(
        16,
        96,
        2,
        public_rag_evidence=(
            _public_observation("combined", combined, value="800"),
            _public_observation("split", split, value="200"),
            _public_observation("missing-prefill", {**split, "prefill_replicas": None}, value="100"),
            _public_observation("conflicting-tp", {**split, "decode_tp": 2}, value="100"),
            _public_observation("missing-replicas", {**combined, "decode_replicas": None}, value="100"),
            _public_observation("no-ranking", {**combined, "decode_tp": 2}, value=None),
            _public_observation("prose-only", {"published_report": str(split)}, value="100"),
        ),
    )
    retriever = HistoricalCandidateSeedRetriever()
    first, second = retriever.recommendations(model, facts, DeploymentRequirements(model=model), records=[])
    assert first.provider_ref == "pd-disaggregation"
    assert first.evidence_ids == ["public-rag:split"]
    assert second.evidence_ids == ["public-rag:combined"]
    assert first.score > second.score > 0
    assert first.slo_status == second.slo_status == "unknown"
    no_pd = DeploymentRequirements(model=model, forbidden_features=["pd_disaggregation"])
    assert [candidate.id for candidate in retriever.recommendations(model, facts, no_pd, records=[])] == [second.id]


def test_recommendations_read_public_case_ranking_when_raw_evidence_is_absent():
    model = "Qwen/Qwen3-8B"
    configuration = {"topology": "optimized-baseline", "tp": 1, "replicas": 1}
    facts = replace(
        _recommendation_facts(),
        configuration_cases=(
            {
                "configuration": configuration,
                "origins": ["llm-d:guides"],
                "applicability": "reference_only",
                "measurements": [{"evidence_id": "public-rag:published"}],
                "ranking": {
                    "policy": "workload-first-lower-latency-v1",
                    "queue": "ranked",
                    "workload_score": None,
                    "workload_coverage": None,
                    "latency_coverage": 1,
                    "dominated_by": 0,
                },
            },
        ),
    )
    (candidate,) = HistoricalCandidateSeedRetriever().recommendations(
        model, facts, DeploymentRequirements(model=model), records=[]
    )
    assert candidate.evidence_ids == ["public-rag:published"]
    assert candidate.score_source == "historical"


def test_recommendations_validate_explicit_offload_and_deduplicate_public_and_internal_evidence():
    model = "Qwen/Qwen3-8B"
    configuration = CandidateConfiguration(
        topology="optimized-baseline",
        decode_tp=1,
        decode_replicas=1,
        optimizations=("native-cpu-cache:4GiB", "prefix-routing:off"),
    )
    records = [_record(f"offload-{i}", configuration) for i in range(3)]
    facts = replace(
        _recommendation_facts(),
        cpu_buffer_gib=16,
        public_rag_evidence=(
            _public_observation("offload", configuration.model_dump(mode="json")),
            _public_observation("conflicting", {**configuration.model_dump(mode="json"), "prefix_routing": True}),
        ),
    )
    retriever = HistoricalCandidateSeedRetriever()
    requires_cache = DeploymentRequirements(model=model, required_features=["external_kv_cache"])
    (candidate,) = retriever.recommendations(model, facts, requires_cache, records=records)
    assert candidate.native_cpu_cache_gib == 4
    assert candidate.prefix_routing is False
    assert set(candidate.evidence_ids) == {"public-rag:offload", *(f"benchmark:offload-{i}" for i in range(3))}
    assert retriever.recommendations(model, replace(facts, cpu_buffer_gib=15), requires_cache, records=records) == []
