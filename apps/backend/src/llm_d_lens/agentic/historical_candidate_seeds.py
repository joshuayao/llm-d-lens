"""Derive candidate-generation seeds and fallback recommendations from history."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite, log2
from statistics import mean
from typing import Any

from pydantic import ValidationError

from llm_d_lens.configuration.decision_engine import candidate_requirement_errors
from llm_d_lens.configuration.plan_models import DeploymentRequirements

from .benchmark_evidence import (
    BenchmarkEvidenceRetriever,
    BenchmarkQuery,
    BenchmarkRecord,
    CandidateConfiguration,
    historical_query_context,
    latency_markers,
)
from .benchmark_store import JsonBenchmarkRecordStore
from .generator import CandidateProposal, CandidateValidator
from .planner import (
    PlannedCandidate,
    PlanningFacts,
    WeightedBenchmarkSample,
    fits_cpu_cache_budget,
    format_candidate_id,
)
from .public_benchmark_record.contracts import EXPERIMENT_RANKING_POLICY, experiment_rank_key


@dataclass(frozen=True)
class HistoricalCandidateSeed:
    proposal: CandidateProposal
    evidence_refs: tuple[str, ...]


class HistoricalCandidateSeedRetriever:
    """Convert sufficiently supported historical configurations into proposals or recommendations."""

    def __init__(self, store: JsonBenchmarkRecordStore | None = None) -> None:
        self._store = store or JsonBenchmarkRecordStore()
        self._retriever = BenchmarkEvidenceRetriever()

    def retrieve(
        self,
        model_name: str,
        facts: PlanningFacts,
        *,
        records: list[BenchmarkRecord] | None = None,
    ) -> tuple[HistoricalCandidateSeed, ...]:
        """Use caller-authorized records when supplied, including an empty authorized result."""
        if facts.workload_profile is None:
            return ()
        query = self._query(
            model_name,
            facts,
            CandidateConfiguration(
                topology="optimized-baseline",
                decode_tp=1,
                decode_replicas=1,
            ),
        )
        if records is None:
            records = self._store.find_seed_candidates(query, observed_after=self._minimum_timestamp())
        configurations = {
            self._configuration_key(record.configuration): record.configuration
            for record in records
            if record.configuration.topology
            in {
                "optimized-baseline",
                "pd-disaggregation",
                "tiered-prefix-cache",
                "precise-prefix-cache-routing",
            }
        }
        seeds: list[HistoricalCandidateSeed] = []
        for key in sorted(configurations):
            configuration = configurations[key]
            matching_records = [record for record in records if record.configuration == configuration]
            evidence = self._retriever.retrieve(
                self._candidate_id(configuration),
                self._query(model_name, facts, configuration),
                matching_records,
            )
            if not self._is_qualified(
                evidence.status, evidence.confidence, evidence.effective_sample_size, evidence.negative_evidence
            ):
                continue
            seeds.append(
                HistoricalCandidateSeed(
                    proposal=CandidateProposal(
                        provider_ref=configuration.topology,
                        replicas=configuration.decode_replicas,
                        tensor_parallel_size=configuration.decode_tp,
                        prefill_replicas=configuration.prefill_replicas,
                        prefill_tensor_parallel_size=configuration.prefill_tp,
                        rationale="Qualified historical benchmark configuration.",
                    ),
                    evidence_refs=tuple(f"benchmark:{reference}" for reference in evidence.benchmark_refs),
                )
            )
        return tuple(seeds)

    def recommendations(
        self,
        model_name: str,
        facts: PlanningFacts,
        requirements: DeploymentRequirements,
        *,
        records: list[BenchmarkRecord],
    ) -> list[PlannedCandidate]:
        """Rank eligible historical configurations without reading unscoped benchmark history."""
        ranked: dict[str, PlannedCandidate] = {}
        validator = CandidateValidator()
        groups: dict[tuple[object, ...], list[BenchmarkRecord]] = {}
        now = datetime.now(UTC)
        if facts.workload_profile is not None:
            for record in records:
                groups.setdefault(self._configuration_key(record.configuration), []).append(record)
        for key in sorted(groups):
            unique = {record.benchmark_id: record for record in groups[key]}
            configuration = groups[key][0].configuration
            optimizations = self._composition(configuration.topology, configuration.optimizations, facts)
            if optimizations is None:
                continue
            candidate = self._validate_configuration(
                validator, facts, requirements, configuration.model_dump(), optimizations
            )
            if candidate is None:
                continue
            query = self._query(model_name, facts, configuration).model_copy(
                update={"ttft_slo_ms": facts.ttft_slo_ms, "tpot_slo_ms": facts.tpot_slo_ms}
            )
            evidence = self._retriever.retrieve(candidate.id, query, list(unique.values()), now=now)
            if not self._is_qualified(
                evidence.status, evidence.confidence, evidence.effective_sample_size, evidence.negative_evidence
            ):
                continue
            weighted = sorted(evidence.weighted_benchmarks, key=lambda match: (-match.weight, match.benchmark_id))
            samples = [
                asdict(
                    WeightedBenchmarkSample(
                        benchmark_id=match.benchmark_id,
                        similarity=match.similarity,
                        time_decay=match.time_decay,
                        runtime_similarity=match.runtime_similarity,
                        match_confidence=match.weight,
                        observed_at=record.timestamp.isoformat(),
                        outcome=record.outcome,
                        ttft_p95_ms=record.metrics.ttft_p95_ms,
                        tpot_p95_ms=record.metrics.tpot_p95_ms,
                        throughput_tokens_per_s=record.metrics.throughput_tokens_per_s,
                        error_rate=record.metrics.error_rate,
                        topology=configuration.topology,
                        decode_tp=configuration.decode_tp,
                        decode_replicas=configuration.decode_replicas,
                        prefill_tp=configuration.prefill_tp,
                        prefill_replicas=configuration.prefill_replicas,
                        optimizations=configuration.optimizations,
                    )
                )
                for match in weighted[:5]
                for record in (unique[match.benchmark_id],)
            ]
            # Keep qualified internal measurements ahead of public ordinal ranks, not on their scale.
            score = 0.5 + 0.5 * evidence.confidence * mean(match.weight for match in weighted)
            previous = ranked.get(candidate.id)
            if previous is None or (previous.score is not None and score > previous.score):
                ranked[candidate.id] = self._scored(
                    candidate,
                    score,
                    [f"benchmark:{match.benchmark_id}" for match in weighted],
                    historical_benchmarks=samples,
                )

        public: list[tuple[tuple[Any, ...], PlannedCandidate, list[str]]] = []
        for configuration, ranking, refs in self._public_configurations(facts):
            if ranking.get("policy") != EXPERIMENT_RANKING_POLICY or ranking.get("queue") != "ranked":
                continue
            if not {"workload_score", "workload_coverage", "latency_coverage", "dominated_by"} <= ranking.keys():
                continue
            markers = configuration.get("optimizations")
            if markers is not None and (
                not isinstance(markers, (tuple, list)) or not all(isinstance(marker, str) for marker in markers)
            ):
                continue
            topology = configuration.get("topology") or configuration.get("provider_ref")
            if not isinstance(topology, str):
                continue
            optimizations = self._composition(topology, tuple(markers or ()), facts)
            if optimizations is None:
                continue
            features = {
                key: configuration[key] for key in ("prefix_routing", "native_cpu_cache_gib") if key in configuration
            }
            if any(key in optimizations and optimizations[key] != value for key, value in features.items()):
                continue
            candidate = self._validate_configuration(
                validator, facts, requirements, configuration, optimizations | features
            )
            if candidate is not None:
                public.append((experiment_rank_key(ranking), candidate, refs))
        rank_indices = {key: index for index, key in enumerate(sorted({key for key, _, _ in public}))}
        for key, candidate, refs in sorted(public, key=lambda item: (item[0], item[1].id, item[2])):
            score = 0.5 / (1 + rank_indices[key])
            previous = ranked.get(candidate.id)
            if previous is None:
                ranked[candidate.id] = self._scored(candidate, score, refs)
            elif previous.score == score or previous.historical_benchmarks:
                ranked[candidate.id] = previous.model_copy(
                    update={"evidence_ids": list(dict.fromkeys([*previous.evidence_ids, *refs]))}
                )
        return sorted(ranked.values(), key=lambda item: (-(item.score or 0), item.required_gpus, item.id))

    @staticmethod
    def _scored(candidate: PlannedCandidate, score: float, refs: list[str], **updates: Any) -> PlannedCandidate:
        return candidate.model_copy(
            update={
                "score": score,
                "score_source": "historical",
                "evidence_ids": list(dict.fromkeys([*candidate.evidence_ids, *refs])),
                **updates,
            }
        )

    @staticmethod
    def _composition(topology: str, optimizations: tuple[str, ...], facts: PlanningFacts) -> dict[str, Any] | None:
        if topology == "predicted-latency-routing":
            budgets = facts.streaming_admission
            expected = latency_markers(
                topology, "slo-aware" if budgets else "routing-only", budgets.headers() if budgets else {}
            )
            if set(expected) != {item for item in optimizations if item.startswith("latency-")}:
                return None
        routing = {item for item in optimizations if item.startswith("prefix-routing:")}
        if routing and routing not in ({"prefix-routing:on"}, {"prefix-routing:off"}):
            return None
        if "precise-routing:on" in optimizations and "prefix-routing:on" not in routing:
            return None
        result: dict[str, Any] = {"prefix_routing": "prefix-routing:on" in routing} if routing else {}
        markers = {item for item in optimizations if item.startswith("native-cpu-cache:")}
        if markers:
            if len(markers) != 1:
                return None
            marker = markers.pop()
            if not marker.endswith("GiB"):
                return None
            try:
                result["native_cpu_cache_gib"] = float(marker.removeprefix("native-cpu-cache:").removesuffix("GiB"))
            except ValueError:
                return None
        return result

    @staticmethod
    def _validate_configuration(
        validator: CandidateValidator,
        facts: PlanningFacts,
        requirements: DeploymentRequirements,
        configuration: dict[str, Any],
        optimizations: dict[str, Any],
    ) -> PlannedCandidate | None:
        fields = {}
        for target, aliases in (
            ("provider_ref", ("topology", "provider_ref")),
            ("replicas", ("decode_replicas", "replicas")),
            ("tensor_parallel_size", ("decode_tp", "tp", "tensor_parallel_size")),
            ("prefill_replicas", ("prefill_replicas",)),
            ("prefill_tensor_parallel_size", ("prefill_tp", "prefill_tensor_parallel_size")),
        ):
            values = [configuration[key] for key in aliases if configuration.get(key) is not None]
            if values:
                if any(type(value) is not type(values[0]) or value != values[0] for value in values[1:]):
                    return None
                fields[target] = values[0]
        try:
            proposal = CandidateProposal.model_validate(
                {**fields, "rationale": "Structured historical benchmark topology."}, strict=True
            )
        except ValidationError:
            # Missing or unsupported historical topology is not deployable evidence.
            return None
        routing = optimizations.get("prefix_routing")
        cache = optimizations.get("native_cpu_cache_gib")
        if routing is not None and type(routing) is not bool:
            return None
        if cache is not None and (
            type(cache) not in (int, float)
            or not isfinite(cache)
            or not 0 < cache <= 1024
            or not fits_cpu_cache_budget(cache, proposal.replicas, proposal.prefill_replicas, facts.cpu_buffer_gib)
        ):
            return None
        accepted = validator.validate(facts, [proposal]).accepted
        if not accepted:
            return None
        candidate = accepted[0]
        candidate = candidate.model_copy(
            update={
                "id": format_candidate_id(candidate.id, native_cpu_cache_gib=cache, prefix_routing=routing),
                "prefix_routing": routing,
                "native_cpu_cache_gib": cache,
            }
        )
        return None if candidate_requirement_errors(requirements, candidate) else candidate

    @staticmethod
    def _public_configurations(
        facts: PlanningFacts,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any], list[str]]]:
        from .facts import rank_public_rag_evidence

        def public_ref(entry: dict[str, Any]) -> str | None:
            ref = entry.get("evidence_id")
            return ref if isinstance(ref, str) and ref.startswith("public-rag:") else None

        for case in facts.configuration_cases:
            if case.get("applicability") == "incompatible" or "agentic:evaluate" in case.get("origins", ()):
                continue
            refs = [ref for measurement in case.get("measurements", ()) if (ref := public_ref(measurement))]
            configuration = case.get("configuration")
            if refs and isinstance(configuration, dict):
                yield configuration, case.get("ranking") or {}, refs

        observations = [
            {**item, "item_id": ref.removeprefix("public-rag:")}
            for item in facts.public_rag_evidence
            if (ref := public_ref(item)) and isinstance(item.get("experiment"), dict)
        ]
        if not observations:
            return
        _, defaults = rank_public_rag_evidence(observations, facts)
        default_rankings = {match["evidence_id"]: match["ranking"] for match in defaults}
        for item in observations:
            ref = item["evidence_id"]
            configuration = item["experiment"].get("configuration")
            if isinstance(configuration, dict):
                ranking = (item.get("planning_match") or {}).get("ranking") or default_rankings[ref]
                yield configuration, ranking, [ref]

    def _query(
        self,
        model_name: str,
        facts: PlanningFacts,
        candidate: CandidateConfiguration,
    ) -> BenchmarkQuery:
        return BenchmarkQuery(
            **historical_query_context(model_name, facts),
            candidate=candidate,
        )

    def _minimum_timestamp(self) -> datetime:
        maximum_age_days = self._retriever.half_life_days * -log2(self._retriever.min_weight)
        return datetime.now(UTC) - timedelta(days=maximum_age_days)

    def _is_qualified(
        self,
        status: str,
        confidence: float,
        effective_sample_size: float,
        negative_evidence: list[str],
    ) -> bool:
        minimum_samples = self._retriever.min_effective_samples - 1e-9
        return (
            not negative_evidence
            and confidence >= 0.5
            and (status == "measured" or (status == "interpolated" and effective_sample_size >= minimum_samples))
        )

    @staticmethod
    def _configuration_key(configuration: CandidateConfiguration) -> tuple[object, ...]:
        return (
            configuration.topology,
            configuration.decode_tp,
            configuration.decode_replicas,
            configuration.prefill_tp or 0,
            configuration.prefill_replicas or 0,
            configuration.optimizations,
        )

    @staticmethod
    def _candidate_id(configuration: CandidateConfiguration) -> str:
        if configuration.topology == "pd-disaggregation":
            return (
                f"pd-disaggregation-p{configuration.prefill_replicas}-tp{configuration.prefill_tp}"
                f"-d{configuration.decode_replicas}-tp{configuration.decode_tp}"
            )
        return f"{configuration.topology}-tp{configuration.decode_tp}-r{configuration.decode_replicas}"
