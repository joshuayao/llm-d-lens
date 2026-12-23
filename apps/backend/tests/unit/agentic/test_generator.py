"""Tests for AI candidate generation and deterministic validation."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from llm_d_lens.agentic.generator import (
    AgenticMcpClient,
    AICandidateGenerator,
    CandidateGenerationError,
    CandidateProposal,
    CandidateValidator,
    _StructuredSearchEvidence,
)
from llm_d_lens.agentic.planner import (
    OpenAIPlannerSettings,
    PlanningFacts,
    validate_request_context_budget,
)
from llm_d_lens.agentic.public_benchmark_record.case_retrieval import configuration_case_context
from llm_d_lens.ai_providers.client import AIProviderClientError, AIToolCall, AIToolTurn
from llm_d_lens.auth.security import verify_internal


def test_generator_schema_excludes_direct_vllm_and_accepts_optimized_baseline():
    proposal = {
        "provider_ref": "optimized-baseline",
        "replicas": 1,
        "tensor_parallel_size": 1,
        "rationale": "Use llm-d routing.",
    }
    assert CandidateProposal.model_validate(proposal).provider_ref == "optimized-baseline"
    assert "baseline-vllm" not in CandidateProposal.model_json_schema()["properties"]["provider_ref"]["enum"]
    with pytest.raises(ValidationError, match="provider_ref"):
        CandidateProposal.model_validate({**proposal, "provider_ref": "baseline-vllm"})


def test_generator_context_budget_counts_tools_and_prevents_external_completion(monkeypatch):
    class Tools:
        async def available_tools(self):
            pytest.fail("Structured mode should not query external MCP tools")

        async def call(self, *_args, **_kwargs):
            pytest.fail("Over-budget request must not call MCP tools")

    class Provider:
        async def complete_tool_turn(self, **_kwargs):
            pytest.fail("Over-budget generator request must not reach the provider")

    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Provider())
    generator = AICandidateGenerator(
        OpenAIPlannerSettings(base_url="http://provider", model="planner", context_window=65536),
        tools=Tools(),
    )
    with pytest.raises(CandidateGenerationError, match="Model context budget exceeded"):
        asyncio.run(
            generator.generate(
                "cluster-a",
                "org/model",
                PlanningFacts(8, 32, 4),
                None,
                structured_search={
                    "mode": "joint",
                    "requirements": {"model": "org/model", "notes": "x" * 100000},
                    "candidates": [],
                    "historical_candidates": [],
                },
            )
        )


def test_generator_reselects_complete_evidence_for_growing_actual_tool_history(monkeypatch):
    for module in ("generator", "planner", "facts"):
        monkeypatch.setattr(f"llm_d_lens.agentic.{module}.load_model_config", lambda _model: None)
    facts = PlanningFacts(
        8,
        32,
        4,
        configuration_cases=tuple(
            {
                "case_id": f"case:{index}",
                "configuration": {"source_path": "precise_prefix_cache_aware/results.json"},
                "measurements": [
                    {
                        "evidence_id": f"public-rag:{index}",
                        "metric": "ttft",
                        "unit": "ms",
                        "statistic": "p95",
                        "series": {"load": "x" * 20000},
                    }
                ],
            }
            for index in range(3)
        ),
        public_rag_evidence=tuple(
            {"evidence_id": f"public-rag:{index}", "value": index, "unit": "ms"} for index in range(3)
        ),
    )
    captured = []
    settings = OpenAIPlannerSettings(base_url="http://provider", model="planner")

    class Tools:
        async def available_tools(self):
            return [_cluster_tool(), _aic_tool()]

        async def call(self, name, _arguments):
            if name == "get_cluster_overview":
                return {**_cluster_result(), "additional_history": "h" * 22000}
            return _aic_result()

    class Probe:
        async def complete_tool_turn(self, **kwargs):
            captured.append(json.loads(json.dumps(kwargs)))
            raise AIProviderClientError("probe")

    structured_search = {
        "mode": "joint",
        "requirements": {"model": "model"},
        "candidates": [{"id": "joint-1"}],
        "historical_candidates": [],
    }
    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Probe())
    with pytest.raises(CandidateGenerationError, match="probe"):
        asyncio.run(
            AICandidateGenerator(settings, tools=Tools()).generate(
                "cluster-a", "model", facts, None, structured_search=structured_search
            )
        )
    full_request = {
        "model": settings.model,
        **{key: value for key, value in captured.pop().items() if key != "max_tokens"},
    }
    bound = 2 * len(json.dumps(full_request, ensure_ascii=True).encode("utf-8")) + 8192 + 1024
    settings = settings.model_copy(update={"context_window": bound - 1})

    class Provider:
        async def complete_tool_turn(self, **kwargs):
            request = {
                "model": settings.model,
                **{key: value for key, value in kwargs.items() if key != "max_tokens"},
            }
            validate_request_context_budget(settings, request, completion_tokens=8192)
            captured.append(json.loads(json.dumps(kwargs)))
            if len(captured) == 1:
                return AIToolTurn(
                    tool_calls=[
                        AIToolCall(id="cluster", name="get_cluster_overview", arguments={"clusterId": "cluster-a"}),
                        AIToolCall(id="joint", name="search_joint_deployment", arguments={}),
                    ]
                )
            if len(captured) == 2:
                return AIToolTurn(content="Continue gathering the final submission.")
            return AIToolTurn(
                tool_calls=[
                    AIToolCall(
                        id="submit",
                        name="submit_candidate_proposals",
                        arguments={
                            "candidates": [
                                {
                                    "topology_mode": "agg",
                                    "replicas": 1,
                                    "tensor_parallel_size": 1,
                                    "rationale": "Historical reference; current SLO remains unknown.",
                                }
                            ]
                        },
                    ),
                ]
            )

    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Provider())
    generator = AICandidateGenerator(settings, tools=Tools())
    result = asyncio.run(generator.generate("cluster-a", "model", facts, None, structured_search=structured_search))
    assert result.resolved.facts.configuration_cases == facts.configuration_cases[:1]
    assert result.resolved.facts.public_rag_evidence == facts.public_rag_evidence[:1]
    assert result.resolved.facts.configuration_case_status["excluded"] == {
        "case:1": "request_context_budget",
        "case:2": "request_context_budget",
        "public-rag:1": "request_context_budget",
        "public-rag:2": "request_context_budget",
    }
    validated = CandidateValidator().validate(result.resolved.facts, result.proposals.candidates)
    assert validated.accepted[0].reference_material_ids == ["case:0", "public-rag:0"]
    assert "case:0" not in validated.accepted[0].evidence_ids
    for request in captured:
        serialized = json.dumps(request)
        assert "precise_prefix_cache_aware" not in serialized
        assert "configuration_case_evidence_ids" not in serialized
        assert "case:0" not in serialized and "public-rag:0" not in serialized
    contexts = [
        json.loads(request["messages"][0]["content"].split("Planning context (JSON):\n", 1)[1]) for request in captured
    ]
    assert (
        contexts[0]["configuration_cases"]
        == configuration_case_context(facts.configuration_cases[:2], {})["configuration_cases"]
    )
    assert (
        contexts[1]["configuration_cases"]
        == configuration_case_context(facts.configuration_cases[:1], {})["configuration_cases"]
    )
    assert (
        contexts[2]["configuration_cases"]
        == configuration_case_context(facts.configuration_cases[:1], {})["configuration_cases"]
    )
    assert captured[1]["messages"][1:] == captured[2]["messages"][1:3]
    assert len(captured[0]["messages"]) == 1
    assert facts.configuration_cases[2]["case_id"] == "case:2"


@pytest.mark.parametrize("operator_prompt", [None, "", "single GPU, no PD"])
def test_generator_keeps_prompt_and_nested_preference_consistent(monkeypatch, operator_prompt):
    captured = {}

    class Client:
        async def complete_tool_turn(self, **kwargs):
            captured.update(kwargs)
            raise AIProviderClientError("stop after capturing input")

    class Tools:
        async def available_tools(self):
            return [_cluster_tool(), _aic_tool()]

    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Client())
    facts = PlanningFacts(8, 32, 4, operator_preference="prefer existing cache")
    generator = AICandidateGenerator(
        OpenAIPlannerSettings(base_url="http://provider", model="generator"), tools=Tools()
    )
    with pytest.raises(CandidateGenerationError, match="stop after capturing input"):
        asyncio.run(
            generator.generate(
                "cluster-a",
                "model-a",
                facts,
                operator_prompt,
                structured_search={
                    "mode": "joint",
                    "requirements": {"model": "model-a"},
                    "candidates": [],
                    "historical_candidates": [],
                },
            )
        )
    preference = facts.operator_preference if operator_prompt is None else operator_prompt
    content = captured["messages"][0]["content"]
    assert content.startswith("Operator preference")
    prefix, context = content.split("\n\nPlanning context (JSON):\n", 1)
    assert prefix.endswith(preference or "(not provided)")
    payload = json.loads(context)
    assert payload["operator_preference"] == preference
    assert payload["deployment_intent"]["operator_preference"] == preference
    assert facts.operator_preference == "prefer existing cache"


def test_validator_keeps_valid_ai_candidates_when_other_proposals_are_invalid():
    facts = PlanningFacts(
        model_weight_gib=8,
        vram_per_gpu_gib=32,
        free_gpu_count=4,
        gpu_memory_utilization=0.6,
        evidence_ids=("aic:search",),
    )
    proposals = [
        CandidateProposal(
            provider_ref="optimized-baseline",
            replicas=1,
            tensor_parallel_size=1,
            rationale="Small deployable baseline.",
            evidence_ids=["aic:search"],
        ),
        CandidateProposal(
            provider_ref="pd-disaggregation",
            replicas=2,
            tensor_parallel_size=2,
            prefill_replicas=2,
            prefill_tensor_parallel_size=2,
            rationale="High-throughput topology.",
        ),
    ]

    result = CandidateValidator().validate(facts, proposals)

    assert [candidate.id for candidate in result.accepted] == ["optimized-baseline-tp1-r1"]
    assert result.accepted[0].gpu_memory_utilization == 0.6
    assert result.accepted[0].evidence_ids == ["aic:search"]
    assert [candidate.id for candidate in result.rejected] == ["pd-disaggregation-p2-tp2-d2-tp2"]
    assert result.rejected[0].rejection_reasons == ["insufficient free accelerator cards"]


def test_mcp_client_signs_authenticated_principal(monkeypatch):
    monkeypatch.setenv("LENS_INTERNAL_AUTH_SECRET", "test-secret")
    monkeypatch.setattr("llm_d_lens.agentic.generator.time.time", lambda: 1000)

    headers = AgenticMcpClient("https://127.0.0.1:3005/api/assistant/mcp", principal_id="user-1")._headers()

    assert headers["x-prism-principal-id"] == "user-1"
    assert verify_internal(
        "test-secret",
        signature=headers["x-prism-internal-sig"],
        timestamp=1000,
        method="POST",
        path="/api/assistant/mcp",
        principal_id="user-1",
        now=1000,
    )


def test_validator_drops_ai_evidence_ids_not_present_in_authoritative_facts():
    facts = PlanningFacts(
        model_weight_gib=8,
        vram_per_gpu_gib=32,
        free_gpu_count=4,
        evidence_ids=("cluster-overview:cluster-a",),
    )
    proposal = CandidateProposal(
        provider_ref="optimized-baseline",
        replicas=1,
        tensor_parallel_size=1,
        rationale="Fits.",
        evidence_ids=["cluster-overview:cluster-a", "invented:evidence"],
    )

    result = CandidateValidator().validate(facts, [proposal])

    assert result.accepted[0].evidence_ids == ["cluster-overview:cluster-a"]


def test_validator_records_supplied_reference_material_without_claiming_model_usage():
    facts = PlanningFacts(
        8,
        32,
        4,
        configuration_cases=(
            {
                "case_id": "case:authorized",
                "measurements": [{"evidence_id": "benchmark:authorized"}],
            },
        ),
    )
    proposal = CandidateProposal(
        provider_ref="optimized-baseline",
        replicas=1,
        tensor_parallel_size=1,
        rationale="Adapt the supplied case.",
        evidence_ids=["case:authorized", "benchmark:authorized", "case:invented"],
    )
    result = CandidateValidator().validate(facts, [proposal])
    assert result.accepted[0].reference_material_ids == ["case:authorized", "benchmark:authorized"]
    assert not result.accepted[0].evidence_ids


def test_generator_schema_rejects_unknown_fields():
    field = "unknown_field"
    assert field not in CandidateProposal.model_json_schema()["properties"]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CandidateProposal(
            provider_ref="optimized-baseline",
            replicas=1,
            tensor_parallel_size=1,
            rationale="Bounded proposal.",
            **{field: ["invented"]},
        )


def test_candidate_proposal_normalizes_pd_decode_aliases():
    proposal = CandidateProposal.model_validate(
        {
            "provider_ref": "pd-disaggregation",
            "decode_replicas": 2,
            "decode_tensor_parallel_size": 1,
            "prefill_replicas": 1,
            "prefill_tensor_parallel_size": 1,
            "rationale": "Distributed topology.",
        }
    )

    assert proposal.replicas == 2
    assert proposal.tensor_parallel_size == 1


def test_validator_rejects_incomplete_pd_topology():
    facts = PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=32, free_gpu_count=8)
    proposal = CandidateProposal(
        provider_ref="pd-disaggregation",
        replicas=1,
        tensor_parallel_size=1,
        rationale="Incomplete proposal.",
    )

    result = CandidateValidator().validate(facts, [proposal])

    assert result.accepted == []
    assert result.rejected[0].rejection_reasons == [
        "PD candidates require both prefill replicas and tensor parallelism",
    ]


def _cluster_tool():
    return {
        "name": "get_cluster_overview",
        "description": "[read] Get cluster.",
        "input_schema": {"type": "object", "properties": {"clusterId": {"type": "string"}}},
    }


def _cluster_result():
    return {
        "hardware": {
            "gpuCount": 4,
            "availableGpuCount": 4,
            "vramBytes": 4 * 32 * 1024**3,
            "memoryBytes": 128 * 1024**3,
            "memoryUsagePercent": 25,
        }
    }


def _aic_tool():
    return {
        "name": "search_candidates",
        "description": "[read] Search AIC candidates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "workload": {"type": "object"},
                "searchConfig": {"type": "object"},
                "sourceIds": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["workload", "searchConfig", "sourceIds"],
        },
    }


@pytest.mark.parametrize(
    ("mode", "tool_name", "rows", "status", "deferred"),
    [
        ("joint", "search_joint_deployment", [{"topology_mode": "disagg", "rank": 1}], "available", False),
        ("non_joint", "search_non_joint_deployment", [], "unavailable", False),
        ("joint", "search_joint_deployment", [{"topology_mode": "disagg", "rank": 1}], "available", True),
        ("non_joint", "search_non_joint_deployment", [], "unavailable", True),
    ],
)
def test_structured_generator_reads_bound_evidence_before_submitting(
    monkeypatch, mode, tool_name, rows, status, deferred
):
    history = [{"topology_mode": "agg", "replicas": 1, "tensor_parallel_size": 1}]
    bound_search = {
        "mode": mode,
        "requirements": {"objective": "min_gpu"},
        "candidates": rows,
        "historical_candidates": history,
        "status": status,
    }
    proposal = {**history[0], "rationale": "Use a supported configuration."}
    if mode == "joint":
        proposal.update(
            topology_mode="disagg",
            prefill_replicas=1,
            prefill_tensor_parallel_size=1,
            native_cpu_cache_gib=8,
            prefix_routing=True,
        )
    external_calls = []
    provider_turns = []
    search_calls = []

    async def run_bound_search():
        search_calls.append("run")
        return {
            "candidates": rows,
            "status": status,
            "requirements": {"ignored": True},
            "historical_candidates": [],
            "mode": "ignored",
        }

    if deferred:
        search_input = {key: value for key, value in bound_search.items() if key not in {"candidates", "status"}} | {
            "run": run_bound_search
        }
    else:
        search_input = bound_search

    class Tools:
        async def available_tools(self):
            pytest.fail("Structured search does not need the remote MCP catalog")

        async def call(self, name, arguments):
            external_calls.append((name, arguments))
            assert name == "get_cluster_overview"
            return _cluster_result()

    class Provider:
        async def complete_tool_turn(self, **request):
            provider_turns.append(request)
            tools = {item["function"]["name"]: item["function"]["parameters"] for item in request["tools"]}
            assert tool_name in request["system_prompt"]
            assert "provider_ref" not in request["system_prompt"]
            context = json.loads(request["messages"][0]["content"].split("Planning context (JSON):\n", 1)[1])
            assert context["operator_preference"] == "Prefer fewer GPUs."
            assert context["deployment_intent"]["requirements"] == bound_search["requirements"]
            assert context["historical_candidates"] == history
            assert "run_bound_search" not in json.dumps(request)
            if len(provider_turns) == 1:
                assert not search_calls
                assert set(tools) == {"get_cluster_overview", tool_name}
                if deferred:
                    assert f"Run the server-bound {mode} search once" in request["system_prompt"]
                assert not tools[tool_name]["properties"]
                assert tools[tool_name]["additionalProperties"] is False
                return AIToolTurn(
                    tool_calls=[
                        AIToolCall(id="search", name=tool_name, arguments={}),
                        AIToolCall(id="cluster", name="get_cluster_overview", arguments={"clusterId": "wrong"}),
                    ]
                )
            assert set(tools) == {"submit_candidate_proposals"}
            assert '"provider_ref"' not in json.dumps(tools["submit_candidate_proposals"])
            results = {item["tool_call_id"]: json.loads(item["content"]) for item in request["messages"][2]["results"]}
            assert results["search"]["result"] == bound_search
            assert search_calls == (["run"] if deferred else [])
            candidates = [] if deferred and len(provider_turns) == 2 else [proposal]
            return AIToolTurn(
                tool_calls=[
                    AIToolCall(id="submit", name="submit_candidate_proposals", arguments={"candidates": candidates})
                ]
            )

    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Provider())
    generator = AICandidateGenerator(OpenAIPlannerSettings(base_url="http://provider", model="planner"), tools=Tools())
    result = asyncio.run(
        generator.generate(
            "cluster-a", "org/model", PlanningFacts(8, 32, 4), "Prefer fewer GPUs.", structured_search=search_input
        )
    )
    assert external_calls == [("get_cluster_overview", {"clusterId": "cluster-a"})]
    assert result.proposals.tool_trace[0]["result"] == bound_search
    validated = CandidateValidator().validate(result.resolved.facts, result.proposals.candidates)
    [candidate] = validated.accepted
    if mode == "joint":
        assert candidate.provider_ref == "pd-disaggregation"
        assert candidate.required_gpus == 2
        assert candidate.native_cpu_cache_gib == 8
        assert candidate.prefix_routing is True
        assert result.model_dump()["proposals"]["candidates"][0]["native_cpu_cache_gib"] == 8
    else:
        assert candidate.provider_ref == "optimized-baseline"
        assert candidate.native_cpu_cache_gib is None


@pytest.mark.parametrize(
    ("call_name", "arguments", "error"),
    [
        ("submit_candidate_proposals", {}, "must read search_joint_deployment before submission"),
        ("search_non_joint_deployment", {}, "not allowed"),
        ("search_candidates", {}, "not allowed"),
        ("search_joint_deployment", {"clusterId": "wrong"}, "takes no arguments"),
    ],
)
def test_structured_generator_rejects_bypass_or_search_overrides(monkeypatch, call_name, arguments, error):
    async def run_bound_search():
        pytest.fail("A rejected tool call must not run the server-bound search")

    class Tools:
        async def call(self, *_args):
            pytest.fail("An invalid structured tool batch must not call remote MCP")

    class Provider:
        async def complete_tool_turn(self, **_kwargs):
            calls = [AIToolCall(id="attempt", name=call_name, arguments=arguments)]
            if call_name != "submit_candidate_proposals":
                calls.append(AIToolCall(id="cluster", name="get_cluster_overview", arguments={}))
            return AIToolTurn(tool_calls=calls)

    monkeypatch.setattr("llm_d_lens.agentic.generator.client_for", lambda **_kwargs: Provider())
    generator = AICandidateGenerator(OpenAIPlannerSettings(base_url="http://provider", model="planner"), tools=Tools())
    with pytest.raises(CandidateGenerationError, match=error):
        asyncio.run(
            generator.generate(
                "cluster-a",
                "org/model",
                PlanningFacts(8, 32, 4),
                None,
                structured_search={
                    "mode": "joint",
                    "requirements": {},
                    "historical_candidates": [],
                    "run": run_bound_search,
                },
            )
        )


def test_structured_mcp_reuses_callback_result_on_concurrent_calls():
    callback_count = 0

    async def run_bound_search():
        nonlocal callback_count
        callback_count += 1
        await asyncio.sleep(0)
        return {"status": "available"}

    async def call_twice():
        search = _StructuredSearchEvidence(
            mode="joint", requirements={}, historical_candidates=[], candidates=[{"rank": 1}], run=run_bound_search
        )
        mcp = search.mcp()
        return await asyncio.gather(mcp.call_tool(search.tool_name, {}), mcp.call_tool(search.tool_name, {}))

    first, second = asyncio.run(call_twice())
    assert callback_count == 1
    assert first is second
    assert first.structuredContent == {
        "mode": "joint",
        "requirements": {},
        "historical_candidates": [],
        "candidates": [{"rank": 1}],
        "status": "available",
    }


def _aic_arguments():
    return {
        "workload": {"model": "Qwen/Qwen3-8B", "isl": 4000, "osl": 1000},
        "searchConfig": {"totalGpus": 4},
        "sourceIds": ["aic"],
    }


def _aic_result(*, ttft_ms=300, tpot_ms=30):
    return {
        "candidates": [
            {
                "source": "aic",
                "topologyMode": "agg",
                "decodeTp": 1,
                "decodeReplicas": 1,
                "predicted": {"ttftMs": ttft_ms, "tpotMs": tpot_ms, "throughputTps": 1000},
            }
        ]
    }


def _mcp_cluster_result():
    return {
        "cluster": {"id": "cluster-a"},
        "kubernetes": {
            "hardware": {
                "gpuCount": 8,
                "availableGpuCount": 6,
                "vramBytes": 8 * 24 * 1024**3,
                "memoryBytes": 256 * 1024**3,
                "memoryUsagePercent": 25,
            },
            "nodes": [],
        },
    }


@pytest.mark.parametrize("nested", [False, True])
def test_resolve_mcp_facts_rejects_missing_live_vram_despite_retired_overrides(monkeypatch, nested):
    monkeypatch.setenv("AGENTIC_TEST_CLUSTER_VRAM_GIB_OVERRIDES", '{"cluster-a":80}')
    overview = _mcp_cluster_result()
    overview["kubernetes"]["hardware"]["vramBytes"] = 0
    with pytest.raises(CandidateGenerationError, match="no usable accelerator VRAM"):
        AICandidateGenerator._resolve_mcp_facts(
            "cluster-a",
            PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=1, free_gpu_count=0),
            {"get_cluster_overview": [overview if nested else overview["kubernetes"]]},
        )
    assert overview["kubernetes"]["hardware"]["vramBytes"] == 0


def test_resolve_mcp_facts_accepts_nested_cluster_overview_hardware():
    resolved = AICandidateGenerator._resolve_mcp_facts(
        "cluster-a",
        PlanningFacts(model_weight_gib=8, vram_per_gpu_gib=1, free_gpu_count=0),
        {"get_cluster_overview": [_mcp_cluster_result()]},
    )

    assert resolved.facts.vram_per_gpu_gib == 24
    assert resolved.facts.free_gpu_count == 6
    assert resolved.facts.cpu_buffer_gib == 192
    assert resolved.cluster_snapshot["cluster"]["id"] == "cluster-a"


def test_preference_constraints_accept_legacy_dict_workload():
    facts = AICandidateGenerator._apply_preference_constraints(
        PlanningFacts(0.7, 32, 4, workload_profile={"mean_input_tokens": 4096}),
        "TTFT <= 500ms",
    )

    assert facts.workload_profile.mean_input_tokens == 4096
    assert facts.ttft_slo_ms == 500


def test_resolve_mcp_facts_discards_aic_predictions_that_fail_or_cannot_prove_slo():
    requested = PlanningFacts(
        model_weight_gib=8,
        vram_per_gpu_gib=1,
        free_gpu_count=0,
        ttft_slo_ms=500,
        tpot_slo_ms=50,
    )
    aic_result = {
        "candidates": [
            *_aic_result(ttft_ms=600, tpot_ms=30)["candidates"],
            *_aic_result(ttft_ms=300, tpot_ms=None)["candidates"],
            *_aic_result(ttft_ms=300, tpot_ms=30)["candidates"],
        ]
    }

    resolved = AICandidateGenerator._resolve_mcp_facts(
        "cluster-a",
        requested,
        {"get_cluster_overview": [_cluster_result()], "search_candidates": [aic_result]},
    )

    assert len(resolved.facts.aic_predictions) == 1
    assert resolved.facts.aic_predictions[0].ttft_ms == 300
    assert resolved.facts.aic_predictions[0].tpot_ms == 30
    assert "aic:search" in resolved.facts.evidence_ids


def test_structured_candidate_validator_enforces_quarter_cpu_buffer_limit():
    from llm_d_lens.agentic.generator import _StructuredTopology

    facts = PlanningFacts(
        free_gpu_count=4,
        vram_per_gpu_gib=80,
        model_weight_gib=16,
        cpu_buffer_gib=40,
        model_name="Qwen/Qwen3-8B",
    )
    within_budget = _StructuredTopology(
        topology_mode="agg",
        replicas=2,
        tensor_parallel_size=1,
        native_cpu_cache_gib=5.0,
        rationale="2 * 5 = 10 GiB <= 25% of 40 GiB",
    ).to_proposal()
    over_budget = _StructuredTopology(
        topology_mode="agg",
        replicas=2,
        tensor_parallel_size=1,
        native_cpu_cache_gib=6.0,
        rationale="2 * 6 = 12 GiB > 25% of 40 GiB",
    ).to_proposal()

    result = CandidateValidator().validate(facts, [within_budget, over_budget])

    assert [item.native_cpu_cache_gib for item in result.accepted] == [5.0]
    assert len(result.rejected) == 1
    assert "insufficient CPU buffer for native KV offload" in result.rejected[0].rejection_reasons
