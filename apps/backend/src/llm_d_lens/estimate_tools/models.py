"""Tool-neutral estimate contracts; legacy AIC HTTP models remain separate."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

ToolId = Literal["aisimulate", "blis"]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
PositiveFloat = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
NonemptyString = Annotated[str, Field(strict=True, min_length=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ExecutionStatus = Literal["succeeded", "unsupported", "unavailable", "failed", "timed_out", "cancelled"]
ConstraintAssessment = Literal["satisfied", "not_satisfied", "unknown"]
TaskStatus = Literal["queued", "running", "cancelling", "completed", "failed", "cancelled"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    @model_validator(mode="after")
    def finite_json(self) -> Self:
        def check(value: object) -> None:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("All numeric values must be finite")
            if isinstance(value, dict):
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)

        check(self.model_dump(mode="python"))
        return self


class Model(Contract):
    name: NonemptyString
    precision: NonemptyString | None = None
    quantization: NonemptyString | None = None


class Hardware(Contract):
    profile_id: NonemptyString
    model: NonemptyString
    nodes: PositiveInt
    devices_per_node: PositiveInt
    fabric: NonemptyString | None = None

    @property
    def device_count(self) -> int:
        return self.nodes * self.devices_per_node


class Role(Contract):
    role: Literal["colocated", "prefill", "decode"]
    tp: PositiveInt = 1
    pp: PositiveInt = 1
    dp: PositiveInt = 1
    replicas: PositiveInt = 1
    expert_parallel: bool = False

    @property
    def device_count(self) -> int:
        return self.tp * self.pp * self.dp * self.replicas


class KVOffloadTier(Contract):
    tier: Literal["cpu_dram"] = "cpu_dram"
    bytes: Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]


class KVOffload(Contract):
    tiers: list[KVOffloadTier] = Field(min_length=1, max_length=1)
    connector: Literal["OffloadingConnector"] = "OffloadingConnector"
    spec: Literal["CPUOffloadingSpec", "TieringOffloadingSpec"] = "CPUOffloadingSpec"
    eviction_policy: Literal["lru"] = "lru"


class Configuration(Contract):
    mode: Literal["agg", "disagg"] = "agg"
    engine: NonemptyString = "vllm"
    engine_version: NonemptyString | None = None
    roles: list[Role] = Field(default_factory=lambda: [Role(role="colocated")], min_length=1)
    engine_settings: dict[str, JsonValue] = Field(default_factory=dict)
    router_settings: dict[str, JsonValue] = Field(default_factory=dict)
    pod_placement: Literal["none", "prefer-same-node", "same-node", "balanced", "spread"] | None = None
    offload: KVOffload | None = None

    @model_validator(mode="after")
    def check_roles(self) -> Self:
        names = [role.role for role in self.roles]
        expected = {"colocated"} if self.mode == "agg" else {"prefill", "decode"}
        if len(set(names)) != len(names) or set(names) != expected:
            raise ValueError("Serving mode requires unique colocated or prefill/decode roles")
        self.roles.sort(key=lambda role: role.role)
        return self


class BLISLengthDistribution(Contract):
    type: Literal["constant", "gaussian", "exponential", "lognormal", "pareto_lognormal", "empirical"]
    params: dict[str, Annotated[float, Field(strict=True, allow_inf_nan=False)]]

    @model_validator(mode="after")
    def check_params(self) -> Self:
        if self.type == "empirical":
            if (
                not self.params
                or any(
                    not key.isascii()
                    or not key.isdecimal()
                    or len(key) > 16
                    or str(int(key)) != key
                    or not 0 < int(key) <= 2**53 - 1
                    or value <= 0
                    for key, value in self.params.items()
                )
                or not math.isfinite(sum(self.params.values()))
            ):
                raise ValueError("Empirical lengths require positive integer token bins and positive finite weights")
            return self
        required, optional = {
            "constant": ({"value"}, set()),
            "gaussian": ({"mean", "std_dev", "min", "max"}, set()),
            "exponential": ({"mean"}, {"min", "max"}),
            "lognormal": ({"mu", "sigma"}, {"min", "max"}),
            "pareto_lognormal": ({"alpha", "xm", "mu", "sigma", "mix_weight"}, set()),
        }[self.type]
        if required - self.params.keys() or self.params.keys() - (required | optional):
            mandatory = ", ".join(sorted(required))
            accepted = ", ".join(sorted(optional)) or "none"
            raise ValueError(f"{self.type} requires {mandatory}; optional: {accepted}")
        for key, value in self.params.items():
            if key in {"value", "min", "max"} and not (value.is_integer() and 0 < value <= 2**53 - 1):
                raise ValueError(f"{key} must be a positive integer token count")
            if key in {"mean", "alpha", "xm"} and value <= 0:
                raise ValueError(f"{key} must be positive")
            if key in {"std_dev", "sigma"} and value < 0:
                raise ValueError(f"{key} cannot be negative")
            if key == "mix_weight" and not 0 <= value <= 1:
                raise ValueError("mix_weight must be in [0, 1]")
        if self.params.get("min", 0) > self.params.get("max", math.inf):
            raise ValueError("min cannot exceed max")
        return self


class Workload(Contract):
    distribution: Literal["native_mean", "constant", "native_random", "blis_native", "trace"] = "native_mean"
    input_tokens: PositiveInt = 4000
    output_tokens: PositiveInt = 1000
    request_rate: PositiveFloat | None = None
    concurrency: PositiveInt | None = None
    random_range_ratio: Annotated[float, Field(strict=True, gt=0, lt=1)] | None = None
    trace_artifact: NonemptyString | None = None
    prefix_tokens: Annotated[int, Field(strict=True, ge=0)] = 0
    input_includes_prefix: bool = True
    blis_input_distribution: BLISLengthDistribution | None = None
    blis_output_distribution: BLISLengthDistribution | None = None

    @model_validator(mode="after")
    def check_load(self) -> Self:
        lengths = (self.blis_input_distribution, self.blis_output_distribution)
        if self.distribution == "blis_native":
            if not all(lengths) or self.prefix_tokens:
                raise ValueError("BLIS native lengths require input and output distributions and no shared prefix")
        elif any(lengths):
            raise ValueError("BLIS length declarations require blis_native distribution")
        if (self.distribution == "native_random") != (self.random_range_ratio is not None):
            raise ValueError("native_random requires random_range_ratio in (0, 1)")
        if self.request_rate is not None and self.concurrency is not None:
            raise ValueError("Choose one load target: request_rate or concurrency")
        if self.distribution == "trace":
            if not self.trace_artifact or self.request_rate is not None or self.concurrency is not None:
                raise ValueError("Trace mode needs an artifact and cannot also specify a load target")
        elif self.trace_artifact is not None:
            raise ValueError("trace_artifact requires trace distribution")
        if self.distribution in {"constant", "blis_native"} and self.request_rate is None and self.concurrency is None:
            raise ValueError("Synthetic workloads require an explicit load target")
        if self.input_includes_prefix and self.prefix_tokens >= self.input_tokens and self.prefix_tokens:
            raise ValueError("Prefix-inclusive input must include non-prefix prompt tokens")
        return self


class RunControls(Contract):
    seed: Annotated[int, Field(strict=True, ge=0)] | None = None
    num_requests: Annotated[int, Field(strict=True, ge=0)] | None = None
    horizon_s: PositiveFloat | None = None
    request_deadline_s: PositiveFloat | None = None
    wall_timeout_s: PositiveFloat | None = None


class MetricDefinition(Contract):
    name: NonemptyString
    unit: NonemptyString
    statistic: NonemptyString
    formula: NonemptyString
    population: NonemptyString
    window: NonemptyString


class Metric(MetricDefinition):
    value: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class MetricConstraint(Contract):
    metric: MetricDefinition
    comparison: Literal["le", "ge"]
    threshold: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class Constraints(Contract):
    max_devices: PositiveInt | None = None
    metrics: list[MetricConstraint] = Field(default_factory=list)
    require_complete: bool = True
    max_failure_fraction: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None


class Objective(Contract):
    metric: MetricDefinition
    direction: Literal["minimize", "maximize"]
    tie_breaks: list[Literal["device_count", "configuration_fingerprint"]] = Field(min_length=1)

    @model_validator(mode="after")
    def check_tie_breaks(self) -> Self:
        if len(set(self.tie_breaks)) != len(self.tie_breaks):
            raise ValueError("Tie-break rules must be unique")
        return self


class SearchBudget(Contract):
    max_evaluations: PositiveInt
    parallelism: PositiveInt
    wall_duration_s: PositiveFloat
    cross_evaluations: Annotated[int, Field(strict=True, ge=0)] = 0


class RoleSearchGrid(Contract):
    tp: list[PositiveInt] = Field(default_factory=list)
    pp: list[PositiveInt] = Field(default_factory=list)
    dp: list[PositiveInt] = Field(default_factory=list)
    replicas: list[PositiveInt] = Field(default_factory=list)
    expert_parallel: list[Annotated[bool, Field(strict=True)]] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_axes(self) -> Self:
        axes = self.model_dump().values()
        if not any(axes) or any(len(set(axis)) != len(axis) for axis in axes):
            raise ValueError("Role grids require at least one axis and distinct values")
        return self


class SearchSpace(Contract):
    mode: Literal["find_configuration", "find_capacity"]
    tensor_parallel: list[PositiveInt] = Field(default_factory=list)
    replicas: list[PositiveInt] = Field(default_factory=list)
    request_rates: list[PositiveFloat] = Field(default_factory=list)
    concurrencies: list[PositiveInt] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        return self._check_grid(has_role_grids=False)

    def _check_grid(self, *, has_role_grids: bool) -> Self:
        for values in (self.tensor_parallel, self.replicas, self.request_rates, self.concurrencies):
            if len(set(values)) != len(values):
                raise ValueError("Search grids must not contain duplicates")
        if self.mode == "find_configuration":
            if (
                bool(self.tensor_parallel) != bool(self.replicas)
                or not (self.tensor_parallel or has_role_grids)
                or self.request_rates
                or self.concurrencies
            ):
                raise ValueError("Configuration search requires a TP/replica grid or role grids")
        elif (
            bool(self.request_rates) == bool(self.concurrencies)
            or self.tensor_parallel
            or self.replicas
            or has_role_grids
        ):
            raise ValueError("Capacity search requires exactly one rate or concurrency grid at fixed topology")
        return self


class RecommendationSpace(SearchSpace):
    role_grids: dict[Literal["colocated", "prefill", "decode"], RoleSearchGrid] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        return self._check_grid(has_role_grids=bool(self.role_grids))


class ToolSelection(Contract):
    tools: list[ToolId] = Field(default_factory=lambda: ["aisimulate"], min_length=1)
    runtime_profiles: dict[ToolId, NonemptyString] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_tools(self) -> Self:
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("Tool selections must be unique")
        if set(self.runtime_profiles) - set(self.tools):
            raise ValueError("Runtime profiles may only select requested tools")
        return self


class Request(ToolSelection):
    model: Model
    hardware: Hardware
    configuration: Configuration = Field(default_factory=Configuration)
    workload: Workload = Field(default_factory=Workload)
    constraints: Constraints = Field(default_factory=Constraints)
    run: RunControls = Field(default_factory=RunControls)

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        required = sum(role.device_count for role in self.configuration.roles)
        if required > self.hardware.device_count:
            raise ValueError("Topology exceeds physical device capacity")
        if self.constraints.max_devices is not None and required > self.constraints.max_devices:
            raise ValueError("Topology exceeds the explicit device budget")
        return self


class EstimateRequest(Request):
    operation: Literal["estimate"] = "estimate"


class OptimizeRequest(Request):
    operation: Literal["optimize"] = "optimize"
    objective: Objective
    budget: SearchBudget
    space: SearchSpace


class RecommendationRequest(OptimizeRequest):
    tools: list[ToolId] = Field(default_factory=lambda: ["aisimulate", "blis"], min_length=2, max_length=2)
    space: RecommendationSpace
    aisimulate_ttft_target_ms: PositiveFloat = 2000
    aisimulate_tpot_target_ms: PositiveFloat = 30
    aisimulate_e2e_target_ms: PositiveFloat | None = None

    @model_validator(mode="before")
    @classmethod
    def default_capacity_load(cls, value):
        if isinstance(value, dict) and isinstance(space := value.get("space"), dict):
            workload = value.get("workload", {"distribution": "constant"})
            if (
                space.get("mode") == "find_capacity"
                and isinstance(workload, dict)
                and not ({"concurrency", "request_rate"} & workload.keys())
            ):
                for axis, field in (("request_rates", "request_rate"), ("concurrencies", "concurrency")):
                    if isinstance(loads := space.get(axis), list) and loads:
                        return {**value, "workload": {"distribution": "constant", **workload, field: loads[0]}}
        return value

    def evaluation_limit(self, tool: ToolId) -> int:
        attempts = min(self.budget.max_evaluations, 256)
        return (attempts + (tool == "blis")) // 2

    @model_validator(mode="after")
    def check_recommendation_scope(self) -> Self:
        if self.aisimulate_e2e_target_ms is not None and self.model_fields_set & {
            "aisimulate_ttft_target_ms",
            "aisimulate_tpot_target_ms",
        }:
            raise ValueError("AISimulate E2E SLA cannot be combined with explicit TTFT or TPOT SLAs")
        if self.workload.distribution != "constant":
            raise ValueError("Dual-tool recommendation requires constant tokens and an explicit load")
        if self.budget.max_evaluations < 2 or self.budget.parallelism < 2:
            raise ValueError("Dual-tool recommendation needs at least two attempts and two parallel slots")
        if self.budget.cross_evaluations:
            raise ValueError("Candidate union does not automatically cross-evaluate candidates")
        axes_by_role = self.recommendation_axes()
        if math.prod(max(1, len(axis)) for axes in axes_by_role.values() for axis in axes.values()) > 4096:
            raise ValueError("Recommendation topology grid exceeds the server limit of 4096")
        if max(len(self.space.request_rates), len(self.space.concurrencies)) > 4096:
            raise ValueError("Recommendation load grid exceeds the server limit of 4096")
        return self

    def recommendation_axes(self) -> dict[str, dict[str, list]]:
        axes_by_role = {
            role.role: {
                "tp": self.space.tensor_parallel or [role.tp],
                "pp": [role.pp],
                "dp": [role.dp],
                "replicas": self.space.replicas or [role.replicas],
                "expert_parallel": [role.expert_parallel],
            }
            for role in self.configuration.roles
        }
        if self.space.role_grids.keys() - axes_by_role.keys():
            raise ValueError("Role grids must match the configured serving mode")
        for name, grid in self.space.role_grids.items():
            axes_by_role[name].update({key: axis for key, axis in grid.model_dump().items() if axis})
        return axes_by_role


class EffectiveConfiguration(Contract):
    model: Model
    hardware: Hardware
    configuration: Configuration

    @classmethod
    def from_request(cls, request: Request) -> EffectiveConfiguration:
        return cls(model=request.model, hardware=request.hardware, configuration=request.configuration)

    @property
    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        if self.configuration.offload is None:
            payload["configuration"].pop("offload", None)
        if self.configuration.pod_placement is None:
            payload["configuration"].pop("pod_placement", None)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()


class Problem(Contract):
    code: NonemptyString
    message: NonemptyString


class Capability(Contract):
    operation: Literal["native_recommendation", "native_exact", "replay", "managed_sweep"]
    enabled: bool
    reason: str | None = None


class ToolSupport(Contract):
    tool: ToolId
    runtime_profile: str | None = None
    available: bool
    matching: Literal["unknown", "matched", "unsupported"] = "unknown"
    status: Literal["supported", "unsupported", "unavailable", "unknown"]
    execution_confirmed: bool = False
    evidence_maturity: Literal["unknown", "experimental", "calibrated", "validated"] = "unknown"
    resolved_input_digest: Digest | None = None
    capabilities: list[Capability] = Field(default_factory=list)
    approved_inputs: list[EffectiveConfiguration] = Field(default_factory=list)
    model_variants: list[dict[str, JsonValue]] = Field(default_factory=list)
    revisions: dict[str, str] = Field(default_factory=dict)
    reason: Problem | None = None
    warnings: list[str] = Field(default_factory=list)


class Evaluation(Contract):
    tool: ToolId
    strategy: NonemptyString
    runtime_profile: str | None = None
    run_id: str | None = None
    configuration_fingerprint: Digest
    status: ExecutionStatus
    constraint_assessment: ConstraintAssessment = "unknown"
    metrics: list[Metric] = Field(default_factory=list)
    request_accounting: dict[str, Annotated[int, Field(strict=True, ge=0)]] = Field(default_factory=dict)
    revisions: dict[str, str] = Field(default_factory=dict)
    coefficient_provenance: dict[str, JsonValue] = Field(default_factory=dict)
    resolved_input_digest: Digest | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    evidence_maturity: Literal["unknown", "experimental", "calibrated", "validated"] = "unknown"
    warnings: list[str] = Field(default_factory=list)
    error: Problem | None = None

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if self.status == "succeeded" and self.error is not None:
            raise ValueError("Successful execution cannot carry a failure error")
        if self.status != "succeeded" and self.error is None:
            raise ValueError("Non-success evaluations require a structured error")
        if self.status != "succeeded" and self.constraint_assessment != "unknown":
            raise ValueError("Non-success evaluations cannot establish constraint satisfaction")
        return self


class Candidate(Contract):
    effective_configuration: EffectiveConfiguration
    generated_by: list[ToolId] = Field(min_length=1)
    evaluations: list[Evaluation] = Field(default_factory=list)

    @classmethod
    def union(cls, candidates: Iterable[Candidate]) -> list[Candidate]:
        merged: dict[str, Candidate] = {}
        for candidate in candidates:
            fingerprint = candidate.effective_configuration.fingerprint
            if fingerprint not in merged:
                merged[fingerprint] = candidate.model_copy(
                    update={"generated_by": list(dict.fromkeys(candidate.generated_by)), "evaluations": []}
                )
            entry = merged[fingerprint]
            entry.generated_by = list(dict.fromkeys([*entry.generated_by, *candidate.generated_by]))
            for evaluation in candidate.evaluations:
                if evaluation not in entry.evaluations:
                    entry.evaluations.append(evaluation)
        return list(merged.values())

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if any(
            evaluation.configuration_fingerprint != self.effective_configuration.fingerprint
            for evaluation in self.evaluations
        ):
            raise ValueError("Evaluation fingerprint must match its effective configuration")
        return self


class BatchResult(Contract):
    outcome: Literal["succeeded", "partial", "failed"]
    evaluations: list[Evaluation] = Field(min_length=1)
    candidates: list[Candidate] = Field(default_factory=list)
    search_complete: bool | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        successes = sum(evaluation.status == "succeeded" for evaluation in self.evaluations)
        expected = "succeeded" if successes == len(self.evaluations) else "partial" if successes else "failed"
        if self.outcome != expected:
            raise ValueError("Batch outcome must reflect every selected tool's execution")
        return self


class SearchOutcome(Contract):
    tool: ToolId
    status: ExecutionStatus
    search_complete: bool = False
    reason: Problem | None = None
    warnings: list[str] = Field(default_factory=list)


class ToolRecommendations(SearchOutcome):
    candidates: list[Candidate] = Field(default_factory=list)


class RecommendationResult(Contract):
    outcome: Literal["succeeded", "partial", "failed"]
    searches: list[SearchOutcome]
    candidates: list[Candidate]
    search_complete: bool


class Task(Contract):
    id: NonemptyString
    owner_id: NonemptyString
    status: TaskStatus
    request: EstimateRequest | OptimizeRequest
    result: BatchResult | None = None
    termination_reason: Problem | None = None
