"""Typed contracts for multi-workload Evaluation orchestration."""

from __future__ import annotations

from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


def validate_inline_workload(content: str) -> dict:
    """Reject incomplete inline workloads before provisioning benchmark resources."""
    try:
        workload = yaml.safe_load(content)
    except yaml.YAMLError as error:
        raise ValueError(f"workload_yaml is not valid YAML: {error}") from error
    if not isinstance(workload, dict):
        raise ValueError("workload_yaml must contain a YAML mapping")
    for required in ("load", "api", "data"):
        if not isinstance(workload.get(required), dict):
            raise ValueError(f"workload_yaml requires a {required} mapping")
    load = workload["load"]
    if load.get("type", "constant") in ("constant", "poisson", "concurrent"):
        stages = load.get("stages")
        sweep = load.get("sweep")
        if stages is not None and (
            not isinstance(stages, list) or any(not isinstance(stage, dict) or not stage for stage in stages)
        ):
            raise ValueError("workload_yaml load.stages must be a list of non-empty stage mappings")
        if sweep is not None and not isinstance(sweep, dict):
            raise ValueError("workload_yaml load.sweep must be a mapping")
        if not stages and not sweep:
            raise ValueError("workload_yaml requires non-empty load.stages or load.sweep")
    return workload


class RuntimeSpec(BaseModel):
    http_proxy: str = Field(default="", max_length=1000)
    https_proxy: str = Field(default="", max_length=1000)
    no_proxy: str = Field(
        default="",
        max_length=2000,
        description=(
            "Comma-separated benchmark proxy bypass entries, merged with backend NO_PROXY "
            "and no_proxy plus localhost, 127.0.0.1, .svc, and .cluster.local. "
            "Applies to harness Pods and Helm; the benchmark CLI does not inherit external proxies."
        ),
    )


class ConcurrencyStage(BaseModel):
    """One closed-loop concurrency stage of a generated matrix workload (inference-perf ``type: concurrent``)."""

    concurrency: int = Field(ge=1, le=4096)
    num_requests: int = Field(ge=1, le=100_000)


class WorkloadMatrixPoint(BaseModel):
    """One (input length, output length) point of an ISL x OSL x concurrency sweep.

    Each point runs as its own benchmark invocation against a generated synthetic
    workload. When distribution bounds or standard deviations are omitted, input and
    output lengths are exact; when provided, lengths are sampled around ``isl``/``osl``.
    """

    isl: int = Field(ge=1, le=1_000_000, description="Target/mean input sequence length in tokens")
    osl: int = Field(ge=1, le=1_000_000, description="Target/mean output sequence length in tokens")
    isl_stdev: int | None = Field(
        default=None, ge=0, le=1_000_000, description="Optional input token standard deviation"
    )
    isl_min: int | None = Field(default=None, ge=1, le=1_000_000, description="Optional minimum input sequence length")
    isl_max: int | None = Field(default=None, ge=1, le=1_000_000, description="Optional maximum input sequence length")
    osl_stdev: int | None = Field(
        default=None, ge=0, le=1_000_000, description="Optional output token standard deviation"
    )
    osl_min: int | None = Field(default=None, ge=1, le=1_000_000, description="Optional minimum output sequence length")
    osl_max: int | None = Field(default=None, ge=1, le=1_000_000, description="Optional maximum output sequence length")

    @model_validator(mode="after")
    def validate_token_windows(self) -> WorkloadMatrixPoint:
        if self.isl_min is not None and self.isl_max is not None and self.isl_min > self.isl_max:
            raise ValueError("isl_min must not exceed isl_max")
        if self.osl_min is not None and self.osl_max is not None and self.osl_min > self.osl_max:
            raise ValueError("osl_min must not exceed osl_max")
        if self.isl_min is not None and self.isl < self.isl_min:
            raise ValueError("isl must be at least isl_min")
        if self.isl_max is not None and self.isl > self.isl_max:
            raise ValueError("isl must not exceed isl_max")
        if self.osl_min is not None and self.osl < self.osl_min:
            raise ValueError("osl must be at least osl_min")
        if self.osl_max is not None and self.osl > self.osl_max:
            raise ValueError("osl must not exceed osl_max")
        return self


class PrefixBucket(BaseModel):
    """Weighted shared-prefix length bucket for mixed system-prompt / RAG traffic."""

    prefix_tokens: int = Field(ge=1, le=1_000_000, description="Shared prefix length in tokens for this bucket")
    prefix_count: int = Field(ge=1, le=100_000, description="Distinct shared prefixes in this bucket")
    bucket_weight: float = Field(default=1.0, gt=0, le=1000, description="Relative sampling weight of this bucket")


class RateStage(BaseModel):
    """One open-loop, poisson-arrival rate stage of a generated shared-prefix workload."""

    rate: float = Field(gt=0, le=10_000, description="Target requests/second during this stage")
    duration: int = Field(ge=1, le=86_400, description="Stage duration in seconds")


class SharedPrefixWorkloadSpec(BaseModel):
    """An open-loop workload where many requests reuse a small set of shared system prompts.

    Unlike the closed-loop, exact-length ``matrix`` sweep above (fixed ISL/OSL, one concurrency
    stage at a time), this drives a poisson-arrival rate ramp against reused system-prompt
    groups so prefix-cache reuse/offloading dominates achievable throughput and latency. This
    is a generic workload shape usable by any Guide/BenchmarkPlan under evaluation -- it makes
    no assumption about which provider or guide is being benchmarked.
    """

    num_groups: int = Field(ge=1, le=100_000, description="Number of unique shared system-prompt groups")
    num_prompts_per_group: int = Field(ge=1, le=10_000, description="Requests sharing each group's system prompt")
    system_prompt_len: int = Field(ge=1, le=1_000_000, description="Shared system-prompt length in tokens")
    question_len: int = Field(ge=1, le=1_000_000, description="Per-request user question length in tokens")
    output_len: int = Field(ge=1, le=1_000_000, description="Generated output length in tokens")
    enable_multi_turn_chat: bool = False
    stages: list[RateStage] = Field(
        default_factory=list,
        max_length=50,
        description="Rate stages; may be empty or omitted only when rate auto-tuning is enabled.",
    )
    prefix_buckets: list[PrefixBucket] | None = Field(
        default=None,
        max_length=20,
        description="Optional weighted prefix-length buckets when mixing short and long shared contexts.",
    )


class DatasetSourceSpec(BaseModel):
    """Real conversation or production trace dataset configuration."""

    kind: Literal["sharegpt", "registered_trace"] = Field(
        description="Public ShareGPT dataset or a registered production trace dataset from the trace catalog."
    )
    dataset_name: str | None = Field(
        default=None,
        max_length=120,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="Registered trace dataset identifier (for example 'bailian-coder' or 'mooncake-conversation').",
    )
    min_input_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    max_input_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    max_output_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    duration_seconds: int = Field(default=60, ge=1, le=14400)
    concurrency: int | None = Field(default=None, ge=1, le=4096)
    num_requests: int | None = Field(default=None, ge=1, le=100_000)
    speedup_ratio: float = Field(default=1.0, gt=0, le=1000)
    start_seconds: float = Field(default=0.0, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    trajectory_start_min_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum trajectory offset ratio (0.0-1.0) for multi-turn agent trace sampling.",
    )
    trajectory_start_max_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional maximum trajectory offset ratio (0.0-1.0) for multi-turn agent trace sampling.",
    )

    @model_validator(mode="after")
    def validate_dataset_source(self) -> DatasetSourceSpec:
        if self.kind == "registered_trace" and not self.dataset_name:
            raise ValueError("registered_trace requires dataset_name")
        if (
            self.min_input_tokens is not None
            and self.max_input_tokens is not None
            and self.min_input_tokens > self.max_input_tokens
        ):
            raise ValueError("min_input_tokens must not exceed max_input_tokens")
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must exceed start_seconds")
        if (
            self.trajectory_start_min_ratio is not None
            and self.trajectory_start_max_ratio is not None
            and self.trajectory_start_min_ratio > self.trajectory_start_max_ratio
        ):
            raise ValueError("trajectory_start_min_ratio must not exceed trajectory_start_max_ratio")
        return self


class AutoTuneSpec(BaseModel):
    """Adaptive geometric-bracket + binary-search ramp to locate SLO capacity or peak throughput."""

    enabled: bool = True
    axis: Literal["concurrency", "rate"] = Field(
        default="concurrency",
        description="Load knob ramped by auto-tune: closed-loop concurrency or open-loop request rate.",
    )
    lower_bound: float = Field(default=4, gt=0, le=10_000, description="Starting load floor for Phase 1 doubling")
    upper_bound: float = Field(default=512, gt=0, le=10_000, description="Maximum load ceiling for search")
    max_points: int = Field(default=12, ge=3, le=50, description="Maximum measured load points per sweep")
    max_total_seconds: int = Field(default=3600, ge=60, le=14400, description="Total search wall-clock budget")
    stage_duration_seconds: int = Field(
        default=30, ge=5, le=600, description="Per-point traffic duration when ramping open-loop request rate"
    )
    requests_per_unit: int = Field(
        default=10, ge=1, le=500, description="Requests per concurrent stream when ramping closed-loop concurrency"
    )
    min_requests: int = Field(default=16, ge=4, le=10_000, description="Minimum requests per concurrency point")
    stop_on_saturation: bool = Field(
        default=True, description="Stop expanding once throughput plateaus or sustained decline is observed"
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> AutoTuneSpec:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("auto_tune lower_bound must be less than upper_bound")
        if self.axis == "concurrency" and (self.lower_bound % 1 != 0 or self.upper_bound % 1 != 0):
            raise ValueError("auto_tune concurrency bounds must be integers")
        return self


class BenchmarkSpec(BaseModel):
    harness: str = Field(default="inference-perf", pattern=r"^[a-z0-9][a-z0-9-]*$")
    workload: str = Field(default="sanity_random.yaml", pattern=r"^[A-Za-z0-9._-]+$")
    workload_yaml: str | None = Field(
        default=None,
        max_length=262_144,
        description="Optional inline workload YAML, scoped to this benchmark run.",
    )
    scenario_preset: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
        description="Optional scenario archetype identifier (for example 'chat', 'coding', 'rag', 'reasoning').",
    )
    api_type: Literal["completion", "chat"] = Field(
        default="completion",
        description="OpenAI endpoint family targeted by generated synthetic or public-dataset requests.",
    )
    ignore_eos: bool = Field(
        default=True,
        description="Instruct the model server to ignore EOS and emit up to the target output token count.",
    )
    dataset_seed: int | None = Field(
        default=None,
        ge=1,
        le=2**31 - 1,
        description="Optional RNG seed for reproducible synthetic prompts; incremented per stage when enabled.",
    )
    dataset_seed_increment: bool = Field(
        default=True,
        description="Offset synthetic prompt seed per load stage so later stages do not replay cached prompts.",
    )
    turns: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional multi-turn conversation depth per session when supported by the harness.",
    )
    parallelism: int = Field(default=1, ge=1, le=32)
    wait_timeout_seconds: int | None = Field(
        default=None,
        ge=1,
        le=14400,
        description="Per-invocation execution limit in seconds. Null selects a workload-based automatic budget.",
    )
    harness_memory_gib: int = Field(
        default=8,
        ge=1,
        le=512,
        strict=True,
        description="Host memory request and limit in GiB per benchmark worker; independent of model GPU memory.",
    )
    accelerator_profile: str | None = Field(default=None, max_length=253, pattern=r"^[a-z0-9]([-.a-z0-9]*[a-z0-9])?$")
    storage_class_name: str | None = Field(default=None, max_length=253, pattern=r"^[a-z0-9]([-.a-z0-9]*[a-z0-9])?$")
    matrix: list[WorkloadMatrixPoint] = Field(default_factory=list, max_length=50)
    concurrency_stages: list[ConcurrencyStage] = Field(default_factory=list, max_length=20)
    warmup_requests: int = Field(
        default=2,
        ge=0,
        le=50,
        description=(
            "Uncounted requests run once before the matrix sweep starts (at the first "
            "point's ISL/OSL, concurrency 1) to absorb JIT/torch-compile cold-start cost "
            "before the first measured point. 0 disables warm-up. Ignored when matrix is empty."
        ),
    )
    cooldown_requests: int = Field(
        default=0,
        ge=0,
        le=50,
        description="Optional trailing uncounted requests per stage when supported by the harness.",
    )
    max_errors: int | None = Field(
        default=None,
        ge=0,
        le=100_000,
        description="Optional maximum tolerated failed requests before stopping an adaptive sweep.",
    )
    max_error_rate_percent: float | None = Field(
        default=None,
        gt=0,
        lt=100,
        description="Optional error-rate percentage ceiling (0-100 exclusive) for early sweep termination.",
    )
    shared_prefix: SharedPrefixWorkloadSpec | None = Field(
        default=None,
        description=(
            "Optional open-loop, shared-system-prompt workload generator -- an alternative to "
            "`matrix` for stressing prefix-cache reuse/offloading. Mutually exclusive with `matrix`."
        ),
    )
    dataset_source: DatasetSourceSpec | None = Field(
        default=None,
        description="Optional real conversation or registered trace dataset source.",
    )
    auto_tune: AutoTuneSpec | None = Field(
        default=None,
        description="Optional adaptive ramp configuration to locate maximum SLO-compliant load or peak throughput.",
    )

    @model_validator(mode="after")
    def exclusive_workload_generators(self) -> BenchmarkSpec:
        generators = (
            int(bool(self.matrix))
            + int(self.shared_prefix is not None)
            + int(bool(self.workload_yaml))
            + int(self.dataset_source is not None)
        )
        if generators > 1:
            raise ValueError(
                "matrix, shared_prefix, dataset_source, and workload_yaml are mutually exclusive workload generators"
            )
        if (
            self.shared_prefix is not None
            and not self.shared_prefix.stages
            and not (self.auto_tune and self.auto_tune.enabled and self.auto_tune.axis == "rate")
        ):
            raise ValueError("shared_prefix requires non-empty stages unless rate auto_tune is enabled")
        if (
            self.dataset_source is not None
            and self.dataset_source.kind == "registered_trace"
            and self.harness != "aiperf"
        ):
            raise ValueError("registered_trace datasets require harness='aiperf'")
        if self.workload_yaml:
            validate_inline_workload(self.workload_yaml)
        return self


class BenchmarkSource(BaseModel):
    repository: str = Field(min_length=1, max_length=500, pattern=r"^https://[^\s@]+$")
    revision: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")


class ComparisonCoreParameters(BaseModel):
    replicas: int | None = Field(
        default=None,
        ge=1,
        le=32,
        description=(
            "Explicit independent-baseline replica count; overrides automatic GPU-budget matching. "
            "When omitted for a PD source, defaults to (prefill replicas * prefill TP + decode replicas * "
            "decode TP) / effective baseline TP, which must be an integer in 1-32 or creation returns 409. "
            "Non-PD sources inherit decode/serving replicas. Same-pod comparisons do not create replicas."
        ),
    )
    tensor_parallel_size: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description=(
            "Independent-baseline TP; defaults to source decode/serving TP. For PD sources, changing TP without "
            "explicit replicas recalculates replicas to preserve the total P+D GPU budget."
        ),
    )
    max_model_len: int | None = Field(default=None, ge=1, le=1_000_000)
    max_num_seqs: int | None = Field(default=None, ge=1, le=100_000)
    gpu_memory_utilization: float | None = Field(default=None, ge=0.1, le=1.0)
    block_size: int | None = Field(default=None, ge=1, le=1024)
    max_num_batched_tokens: int | None = Field(default=None, ge=1, le=1_000_000)


LatencyStatistic = Literal["mean", "p50", "p90", "p95", "p99"]


class BenchmarkSlaTargets(BaseModel):
    """Optional pass targets attached to one benchmark scenario.

    Supports both primary percentile-selected targets (``ttft_ms`` + ``ttft_percentile``)
    and simultaneous 3x3 aggregation bounds across Mean / P95 / P99 for TTFT, TPOT, and E2E.
    """

    ttft_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    ttft_percentile: LatencyStatistic = "p99"
    tpot_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    tpot_percentile: LatencyStatistic = "p99"
    e2e_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    e2e_percentile: LatencyStatistic = "p99"
    slo_avg_ttft_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p95_ttft_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p99_ttft_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_avg_tpot_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p95_tpot_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p99_tpot_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_avg_e2e_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p95_e2e_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    slo_p99_e2e_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    throughput_min_tps: float | None = Field(default=None, ge=0)
    success_rate_min_percent: float | None = Field(default=None, ge=0, le=100)


SCENARIO_PRESET_CATALOG: tuple[dict[str, object], ...] = (
    {
        "id": "chat",
        "name": "Conversational chat",
        "category": "chat",
        "description": (
            "Multi-turn conversational traffic with realistic prompt/response length variance "
            "and interactive latency SLOs."
        ),
        "benchmark": {
            "scenario_preset": "chat",
            "api_type": "chat",
            "ignore_eos": False,
            "matrix": [
                {
                    "isl": 512,
                    "isl_stdev": 256,
                    "isl_min": 64,
                    "isl_max": 2048,
                    "osl": 256,
                    "osl_stdev": 128,
                    "osl_min": 32,
                    "osl_max": 1024,
                }
            ],
            "concurrency_stages": [
                {"concurrency": 1, "num_requests": 20},
                {"concurrency": 8, "num_requests": 64},
                {"concurrency": 32, "num_requests": 128},
            ],
        },
        "sla_targets": {
            "ttft_ms": 500,
            "ttft_percentile": "p95",
            "tpot_ms": 30,
            "tpot_percentile": "p95",
            "success_rate_min_percent": 99,
        },
        "compatible_datasets": ["sharegpt", "mooncake-conversation", "burstgpt-conversation", "bailian-trace-a"],
    },
    {
        "id": "coding",
        "name": "Code completion & editing",
        "category": "coding",
        "description": "Repository-context code generation with medium-long prompts (4K mean) and concise code diffs.",
        "benchmark": {
            "scenario_preset": "coding",
            "api_type": "chat",
            "ignore_eos": False,
            "matrix": [
                {
                    "isl": 4096,
                    "isl_stdev": 1024,
                    "isl_min": 1024,
                    "isl_max": 8192,
                    "osl": 384,
                    "osl_stdev": 192,
                    "osl_min": 64,
                    "osl_max": 1024,
                }
            ],
            "concurrency_stages": [
                {"concurrency": 1, "num_requests": 16},
                {"concurrency": 8, "num_requests": 48},
                {"concurrency": 16, "num_requests": 64},
            ],
        },
        "sla_targets": {
            "ttft_ms": 1000,
            "ttft_percentile": "p95",
            "tpot_ms": 25,
            "tpot_percentile": "p95",
            "success_rate_min_percent": 99,
        },
        "compatible_datasets": ["bailian-coder", "weka-claude-code"],
    },
    {
        "id": "coding-agent",
        "name": "Agentic coding & tool use",
        "category": "coding",
        "description": (
            "Long shared workspace prefixes with multi-turn agent loops stressing prefix-cache locality and KV reuse."
        ),
        "benchmark": {
            "scenario_preset": "coding-agent",
            "api_type": "chat",
            "ignore_eos": False,
            "shared_prefix": {
                "num_groups": 16,
                "num_prompts_per_group": 6,
                "system_prompt_len": 8192,
                "question_len": 512,
                "output_len": 512,
                "enable_multi_turn_chat": False,
                "stages": [
                    {"rate": 1.0, "duration": 45},
                    {"rate": 4.0, "duration": 45},
                    {"rate": 8.0, "duration": 45},
                ],
            },
        },
        "sla_targets": {
            "ttft_ms": 1500,
            "ttft_percentile": "p95",
            "tpot_ms": 35,
            "tpot_percentile": "p95",
            "success_rate_min_percent": 99,
        },
        "compatible_datasets": [
            "weka-claude-code",
            "weka-claude-code-subagents-256k",
            "bailian-coder",
            "mooncake-toolagent",
        ],
    },
    {
        "id": "rag",
        "name": "RAG & long-document QA",
        "category": "rag",
        "description": (
            "Prefill-heavy retrieval-augmented prompts (8K-16K context) with grounded short-to-medium syntheses."
        ),
        "benchmark": {
            "scenario_preset": "rag",
            "api_type": "chat",
            "ignore_eos": False,
            "matrix": [
                {
                    "isl": 8192,
                    "isl_stdev": 2048,
                    "isl_min": 4096,
                    "isl_max": 16384,
                    "osl": 384,
                    "osl_stdev": 128,
                    "osl_min": 64,
                    "osl_max": 1024,
                }
            ],
            "concurrency_stages": [
                {"concurrency": 1, "num_requests": 12},
                {"concurrency": 4, "num_requests": 24},
                {"concurrency": 16, "num_requests": 48},
            ],
        },
        "sla_targets": {
            "ttft_ms": 2500,
            "ttft_percentile": "p95",
            "tpot_ms": 40,
            "tpot_percentile": "p95",
            "success_rate_min_percent": 99,
        },
        "compatible_datasets": ["mooncake-arxiv", "sharegpt"],
    },
    {
        "id": "reasoning",
        "name": "Deep reasoning (long CoT)",
        "category": "reasoning",
        "description": (
            "Decode-intensive chain-of-thought generation with compact prompts and multi-thousand-token outputs."
        ),
        "benchmark": {
            "scenario_preset": "reasoning",
            "api_type": "chat",
            "ignore_eos": False,
            "matrix": [
                {
                    "isl": 512,
                    "isl_stdev": 256,
                    "isl_min": 128,
                    "isl_max": 2048,
                    "osl": 2048,
                    "osl_stdev": 768,
                    "osl_min": 512,
                    "osl_max": 4096,
                }
            ],
            "concurrency_stages": [
                {"concurrency": 1, "num_requests": 8},
                {"concurrency": 8, "num_requests": 24},
                {"concurrency": 16, "num_requests": 32},
            ],
        },
        "sla_targets": {
            "ttft_ms": 1000,
            "ttft_percentile": "p95",
            "tpot_ms": 45,
            "tpot_percentile": "p95",
            "success_rate_min_percent": 99,
        },
        "compatible_datasets": ["bailian-thinking"],
    },
)


class BenchmarkScenario(BaseModel):
    """One reusable workload in a deployment's benchmark suite."""

    id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    benchmark: BenchmarkSpec = Field(default_factory=BenchmarkSpec)
    sla_targets: BenchmarkSlaTargets = Field(default_factory=BenchmarkSlaTargets)


class BenchmarkPlan(BaseModel):
    id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    configuration_artifact_id: str = Field(min_length=36, max_length=36)
    deployment_name: str | None = Field(default=None, min_length=1, max_length=120)
    deployment_description: str | None = Field(default=None, max_length=1000)
    benchmark: BenchmarkSpec = Field(default_factory=BenchmarkSpec)
    include_configuration: bool = True
    include_baseline: bool = True
    baseline_type: Literal[
        "direct-vllm",
        "router-neutral",
        "router-round-robin",
        "load-only",
        "affinity-only",
        "optimized-baseline",
        "kubernetes-service",
    ] = "direct-vllm"
    baseline_types: list[
        Literal[
            "direct-vllm",
            "router-neutral",
            "router-round-robin",
            "load-only",
            "affinity-only",
            "optimized-baseline",
            "kubernetes-service",
        ]
    ] = Field(default_factory=list, max_length=7)
    baseline_parameters: dict[str, ComparisonCoreParameters] = Field(default_factory=dict)
    preserve_deployment: bool = False
    scenarios: list[BenchmarkScenario] = Field(default_factory=list, min_length=0, max_length=20)

    @model_validator(mode="after")
    def normalize_baseline_types(self) -> BenchmarkPlan:
        if not self.include_baseline:
            self.baseline_types = []
            return self
        requested = self.baseline_types or [self.baseline_type]
        normalized = ["router-neutral" if item == "router-round-robin" else item for item in requested]
        self.baseline_types = list(dict.fromkeys(normalized))
        self.baseline_type = self.baseline_types[0]
        return self

    @model_validator(mode="after")
    def unique_scenario_ids(self) -> BenchmarkPlan:
        if not self.include_configuration and not self.baseline_types:
            raise ValueError("Select at least one configuration or comparison")
        if not self.include_configuration and "kubernetes-service" in self.baseline_types:
            raise ValueError("Same-pod comparison requires the full configuration")
        ids = [scenario.id for scenario in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark scenario ids must be unique within a plan")
        return self


class EvaluationPlanConfirmation(BaseModel):
    namespace_claim_ids: dict[str, str] = Field(
        default_factory=dict, description="Claim IDs keyed like explicit target namespaces."
    )
    plan_digests: dict[str, str] = Field(
        description="Exact plan ID to reviewed digest mapping returned by Evaluation creation."
    )
    acknowledge_unknown: bool = Field(
        default=False, description="Acknowledge every listed unverified preflight constraint."
    )
    target_namespaces: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional verified deployment target namespaces keyed by deployment_group_id "
            "for non-prepared or reviewed evaluation cases."
        ),
    )


class EvaluationRetryRequest(BaseModel):
    namespace_claim_ids: dict[str, str] = Field(
        default_factory=dict, description="Claim IDs keyed like explicit target namespaces."
    )
    target_namespaces: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional verified deployment target namespaces keyed by deployment_group_id "
            "to apply when retrying failed or cancelled cases."
        ),
    )


class EvaluationCreateRequest(BaseModel):
    namespace_claim_ids: dict[str, str] = Field(
        default_factory=dict, description="Claim IDs keyed like explicit target namespaces."
    )
    name: str = Field(default="Evaluation", min_length=1, max_length=200)
    cluster_session_id: str = Field(min_length=36, max_length=36)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    benchmark_source: BenchmarkSource | None = None
    benchmark_plans: list[BenchmarkPlan] = Field(min_length=1, max_length=256)
    compare_configurations: bool = Field(
        default=True,
        description=(
            "When multiple candidate configurations are in one Evaluation, generate pairwise "
            "absolute/matrix comparison rows in addition to each candidate's explicit baselines."
        ),
    )
    target_namespaces: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional verified deployment target namespaces keyed by deployment_group_id "
            "(for example, 'setup-1:guide' or 'setup-1:baseline:direct-vllm')."
        ),
    )

    @model_validator(mode="after")
    def unique_workload_ids(self) -> EvaluationCreateRequest:
        ids = [plan.id for plan in self.benchmark_plans]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark plan ids must be unique")
        return self


class EvaluateRunRequest(BenchmarkSpec):
    """Target binding around the same workload contract used by workflow plans."""

    sla_targets: BenchmarkSlaTargets = Field(default_factory=BenchmarkSlaTargets)
    deployment_execution_id: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "A specific deployment execution to benchmark directly. Mutually exclusive with model_service_group_id."
        ),
    )
    model_service_group_id: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "A published Model Service to benchmark instead of a raw deployment: the run resolves "
            "to one of the group's currently healthy, authorized members and calls it by its "
            "published name through the cluster's shared Gateway, the same path real clients use. "
            "Requires api_key. Mutually exclusive with deployment_execution_id."
        ),
    )
    cluster_session_id: str | None = Field(default=None, min_length=36, max_length=36)

    @model_validator(mode="after")
    def exactly_one_target(self) -> EvaluateRunRequest:
        if bool(self.deployment_execution_id) == bool(self.model_service_group_id):
            raise ValueError("set exactly one of deployment_execution_id or model_service_group_id")
        if self.model_service_group_id and not self.api_key:
            raise ValueError("model_service_group_id requires api_key (a model access token)")
        return self

    specification_file: str = Field(
        default="guides/optimized-baseline",
        min_length=1,
        max_length=500,
        description=(
            "Benchmark specification; when omitted, resolved from the deployment's guide, with optimized-baseline "
            "used for plain vLLM or unknown guides."
        ),
    )
    http_proxy: str = Field(default="", max_length=1000)
    https_proxy: str = Field(default="", max_length=1000)
    no_proxy: str = Field(
        default="",
        max_length=2000,
        description=(
            "Comma-separated benchmark proxy bypass entries, merged with backend NO_PROXY "
            "and no_proxy plus localhost, 127.0.0.1, .svc, and .cluster.local. "
            "Applies to harness Pods and Helm; the benchmark CLI does not inherit external proxies."
        ),
    )
    benchmark_source: BenchmarkSource | None = None
    use_baseline_endpoint: bool = Field(
        default=False,
        description=(
            "Target the deployment execution's `baseline_url` (a plain Kubernetes Service that "
            "bypasses the Guide's routing layer, e.g. round-robin across the same pods) instead "
            "of its normal routed `url`. Requires the Guide provider to expose a baseline "
            "endpoint; fails clearly otherwise."
        ),
    )
    api_key: str | None = Field(
        default=None,
        exclude=True,
        max_length=4096,
        description=(
            "Model access token (lens-mk-...) the harness sends as OPENAI_API_KEY when the "
            "deployment is reached through the cluster's shared Gateway. Run-only; never persisted."
        ),
    )

    @field_validator("api_key")
    @classmethod
    def model_access_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        token = value.strip()
        if not token.startswith("lens-mk-") or len(token) <= len("lens-mk-") or any(ch.isspace() for ch in token):
            raise ValueError("api_key must be a model access token that starts with lens-mk-")
        return token


class EvaluateWorkflowRequest(BaseModel):
    model: str = Field(min_length=1, max_length=300)
    cluster_session_id: str = Field(min_length=36, max_length=36)
    replicas: int = Field(default=1, ge=1, le=32)
    tensor_parallel_size: int = Field(default=1, ge=1, le=16)
    image: str = Field(default="", max_length=500)
    harness: str = Field(default="inference-perf", pattern=r"^[a-z0-9][a-z0-9-]*$")
    workload: str = Field(default="sanity_random.yaml", pattern=r"^[A-Za-z0-9._-]+$")
    parallelism: int = Field(default=1, ge=1, le=32)


class EvaluationAIMessage(BaseModel):
    """One conversation turn for follow-up AI bottleneck and configuration Q&A."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16_000)


class EvaluationAIDiagnosisRequest(BaseModel):
    """Hardware-grounded AI bottleneck diagnosis and multi-configuration advisor request."""

    provider_id: str = Field(
        min_length=1,
        max_length=128,
        description="Identifier of a saved External AI Provider connection.",
    )
    case_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional evaluation case ID to diagnose; omit for cross-configuration comparison advice.",
    )
    finding_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional deterministic forensics finding ID to focus root-cause remediation on.",
    )
    question: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional custom user question grounded in the telemetry and hardware evidence pack.",
    )
    messages: list[EvaluationAIMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Optional prior conversation turns for multi-turn follow-up diagnosis.",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass cached initial diagnosis and request a fresh completion from the AI provider.",
    )
