"""Tests for benchmark-window Prometheus observability."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_d_lens.monitoring.profiling import pressure, service
from llm_d_lens.monitoring.profiling.service import _prometheus_clock_offset
from llm_d_lens.monitoring.prometheus import PrometheusEndpoint


@pytest.fixture(autouse=True)
def no_intel_allocations(monkeypatch):
    async def resources(*_args, **_kwargs):
        return []

    async def clock(_client):
        return 0.0

    monkeypatch.setattr(service, "_prometheus_clock_offset", clock)
    monkeypatch.setattr(service, "list_resources", resources)


def test_range_points_sum_series_and_summary_percentiles():
    points = service._range_points(
        [
            {"values": [[10, "1.5"], [20, "2.5"], [30, "NaN"]]},
            {"values": [[10, "3.5"], [20, "4.5"]]},
        ]
    )

    assert points == {10.0: 5.0, 20.0: 7.0}
    assert service._summary(list(points.values())) == {
        "min": 5.0,
        "mean": 6.0,
        "p50": 5.0,
        "p95": 7.0,
        "p99": 7.0,
        "max": 7.0,
    }


def test_cache_config_snapshot_extracts_runtime_token_capacity():
    snapshot = service._cache_config_snapshot(
        [
            {
                "metric": {
                    "pod": "vllm-0",
                    "engine": "0",
                    "block_size": "16",
                    "num_gpu_blocks": "100",
                    "num_cpu_blocks": "25",
                    "kv_cache_size_tokens": "1600",
                },
                "values": [[1, "1"]],
            },
            {
                "metric": {
                    "pod": "vllm-1",
                    "engine": "0",
                    "block_size": "16",
                    "num_gpu_blocks": "100",
                    "num_cpu_blocks": "None",
                    "kv_cache_size_tokens": "1600",
                },
                "values": [[1, "1"]],
            },
        ]
    )

    assert snapshot["hbm_capacity_tokens"] == 3200
    assert snapshot["cpu_capacity_tokens"] == 400
    assert snapshot["effective_capacity_tokens"] == 3600


@pytest.mark.asyncio
async def test_collect_benchmark_observability_builds_aligned_series(monkeypatch):
    monkeypatch.setattr(
        service,
        "_deployment_target",
        lambda execution_id, cluster_id: (object(), "benchmark-ns", "cluster-1"),
    )

    async def fake_port(_cluster_id):
        return 19090

    async def fake_query_range(_client, promql, _start, _end, _step):
        if "external_prefix_cache_hits_total" in promql:
            value = "25"
        elif "prefix_cache_hits_total" in promql:
            value = "80"
        else:
            value = "75" if "kv_cache_usage" in promql else "4"
        metric = {"endpoint_name": "prefill-0"} if "by (endpoint_name" in promql else {"pod": "prefill-0"}
        return [{"metric": metric, "values": [[1000, value], [1005, value]]}]

    async def fake_components(_namespace, _cluster_id):
        return {"epp": ["epp-0"], "prefill": ["prefill-0"], "decode": [], "model-server": []}

    monkeypatch.setattr(service, "_prometheus_local_port", fake_port)
    monkeypatch.setattr(service, "_query_range", fake_query_range)
    monkeypatch.setattr(service, "_discover_components", fake_components)

    result = await service.collect_benchmark_observability(
        "execution-1",
        "2026-09-02T10:00:00Z",
        "2026-09-02T10:01:00Z",
    )

    assert result["status"] == "available"
    assert result["flow_status"] == "available"
    assert result["namespace"] == "benchmark-ns"
    assert len(result["series"]) == 2
    assert result["series"][0]["kv_cache_usage_percent"] == 75.0
    assert result["series"][0]["prefix_cache_hit_percent"] == 80.0
    assert result["series"][0]["external_prefix_cache_hit_percent"] == 25.0
    assert result["summary"]["external_prefix_cache_hit_percent"]["mean"] == 25.0
    assert result["summary"]["queue_depth"]["p99"] == 4.0
    assert result["per_pod"][0]["request_rate_rps"]["mean"] == 4.0
    assert result["per_endpoint"][0]["inflight_token_load"]["mean"] == 4.0
    assert result["derived"]["token_load_cv"] == 0.0
    assert result["derived"]["request_destination_distribution"][0]["percent"] == 100.0
    assert result["derived"]["avoided_prefill_ratio"] == 100.0
    assert result["derived"]["kv_transfer_success_rate"] == 50.0
    assert result["derived"]["matched_blocks_per_lookup"] == 1.0
    assert result["role_series"][0]["prefill_request_rate_rps"] == 4.0
    assert result["evidence"]["kv_transfer_success_rate"]["status"] == "measured"
    assert result["evidence"]["transfer_bandwidth"]["source"] == "vLLM NIXL bytes-transferred histogram"
    assert result["evidence"]["hbm_capacity"]["status"] == "unavailable"
    assert "no finite sample" in result["evidence"]["hbm_capacity"]["reason"]
    assert result["router"]["scheduler_latency_p95_ms"]["mean"] == 4.0
    assert datetime.fromisoformat(result["series"][0]["timestamp"].replace("Z", "+00:00")).tzinfo == UTC


@pytest.mark.asyncio
async def test_collect_benchmark_observability_reports_missing_prometheus(monkeypatch):
    monkeypatch.setattr(
        service,
        "_deployment_target",
        lambda execution_id, cluster_id: (object(), "benchmark-ns", "cluster-1"),
    )

    async def fake_port(_cluster_id):
        return None

    monkeypatch.setattr(service, "_prometheus_local_port", fake_port)

    result = await service.collect_benchmark_observability(
        "execution-1",
        "2026-09-02T10:00:00Z",
        "2026-09-02T10:01:00Z",
    )

    assert result["status"] == "unavailable"
    assert result["series"] == []


@pytest.mark.asyncio
async def test_engine_token_sources_are_collected_separately_from_router_estimates(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "benchmark-ns", "cluster-1"))

    async def port(*_):
        return 19090

    async def components(*_):
        return {"prefill": [], "decode": []}

    observed_queries = []

    async def query(_client, promql, *_):
        observed_queries.append(promql)
        rates = {
            'source="local_compute"': 20,
            'source="local_cache_hit"': 60,
            'source="external_kv_transfer"': 10,
            "vllm:prompt_tokens_recomputed_total": 2,
        }
        for needle, value in rates.items():
            if needle in promql:
                return [{"values": [[1788998400, str(value)], [1788998405, str(value)]]}]
        return []

    monkeypatch.setattr(service, "_prometheus_local_port", port)
    monkeypatch.setattr(service, "_discover_components", components)
    monkeypatch.setattr(service, "_query_range", query)
    result = await service.collect_benchmark_observability(
        "execution-1", "2026-09-10T00:00:00Z", "2026-09-10T00:01:00Z"
    )
    for field, value in {
        "engine_prompt_local_compute_tps": 20,
        "engine_prompt_local_cache_tps": 60,
        "engine_prompt_external_tps": 10,
        "engine_prompt_recomputed_tps": 2,
    }.items():
        assert result["summary"][field]["mean"] == value
        assert result["series"][0][field] == value
        assert result["availability"]["metrics"][field] == "available"
        assert "vLLM" in result["metric_sources"][field]
    assert any(
        'vllm:prompt_tokens_by_source_total{namespace="benchmark-ns", source="local_compute"}' in q
        for q in observed_queries
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [384.0, -384.0])
async def test_benchmark_window_uses_prometheus_clock_and_restores_local_timeline(monkeypatch, offset):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench", "cluster"))

    async def port(*_):
        return 19090

    async def clock(_client):
        return offset

    async def components(*_):
        return {"prefill": [], "decode": ["decode-0"]}

    async def query(_client, promql, start, end, step):
        assert service._iso_timestamp(start).timestamp() == 1000 + offset
        assert service._iso_timestamp(end).timestamp() == 1060 + offset
        if "request_success_total" in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000 + offset, "2"], [1005 + offset, "0"]]}]
        return []

    monkeypatch.setattr(service, "_prometheus_local_port", port)
    monkeypatch.setattr(service, "_prometheus_clock_offset", clock)
    monkeypatch.setattr(service, "_discover_components", components)
    monkeypatch.setattr(service, "_query_range", query)
    result = await service.collect_benchmark_observability("execution", "1970-01-01T00:16:40Z", "1970-01-01T00:17:40Z")
    assert result["clock_alignment"]["offset_seconds"] == offset
    assert result["flow_status"] == "available"
    assert result["summary"]["request_rate_rps"]["mean"] == 1
    assert result["series"][0]["timestamp"] == "1970-01-01T00:16:40Z"
    assert result["role_series"][0]["timestamp"] == "1970-01-01T00:16:40Z"


@pytest.mark.asyncio
async def test_prometheus_clock_offset_uses_round_trip_midpoint(monkeypatch):
    import httpx

    readings = iter([1000.0, 1002.0])
    from types import SimpleNamespace

    monkeypatch.setattr(service, "time", SimpleNamespace(time=lambda: next(readings)))

    def respond(request):
        assert request.url.params["query"] == "time()"
        return httpx.Response(
            200, json={"status": "success", "data": {"resultType": "scalar", "result": [1385, "1385"]}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://prometheus") as client:
        assert await _prometheus_clock_offset(client) == 384


@pytest.mark.asyncio
async def test_profiling_uses_direct_prometheus_endpoint_before_port_forward(monkeypatch):
    direct = PrometheusEndpoint(base_url="http://10.0.0.5:9090", source="explicit_url")
    resolve_mock = AsyncMock(return_value=direct)
    local_port_mock = AsyncMock(side_effect=AssertionError("port-forward must not run when direct URL exists"))
    monkeypatch.setattr(service, "resolve_prometheus_endpoint", resolve_mock)
    monkeypatch.setattr(service, "_prometheus_local_port", local_port_mock)

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("http://10.0.0.5:9090/")
        if request.url.path == "/api/v1/query":
            return httpx.Response(200, json={"status": "success", "data": {"result": [{"value": [1, "7"]}]}})
        if request.url.path == "/api/v1/query_range":
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        return httpx.Response(404)

    created_urls = []

    def fake_client(endpoint, *, timeout=5.0):
        url = endpoint.base_url if isinstance(endpoint, PrometheusEndpoint) else str(endpoint)
        created_urls.append(url)
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url=url,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        )

    monkeypatch.setattr(service, "create_prometheus_client", fake_client)
    monkeypatch.setattr(pressure, "create_prometheus_client", fake_client)
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-ns", "cluster-direct"))
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["decode-0"]}),
    )
    monkeypatch.setattr(pressure, "_deployment_target", lambda *_: (object(), "bench-ns", "cluster-direct"))
    monkeypatch.setattr(
        pressure,
        "_discover_components",
        AsyncMock(return_value={"prefill": [], "decode": ["decode-0"]}),
    )

    assert await service.query_prometheus("cluster-direct", "up") == [{"value": [1, "7"]}]
    flow = await service.build_flow_map("exec-direct", "cluster-direct")
    assert flow.prometheus_reachable is True

    pressure.clear_cache()
    p = await pressure.collect_execution_pressure("exec-direct", "cluster-direct", force=True)
    assert p.reason == "insufficient_coverage"

    assert created_urls == ["http://10.0.0.5:9090"] * 3
    assert all(call.kwargs == {"allow_port_forward": True} for call in resolve_mock.await_args_list)
    local_port_mock.assert_not_called()


@pytest.mark.asyncio
async def test_flow_map_route_and_service_forward_monitoring_namespace_override(monkeypatch):
    from fastapi.testclient import TestClient

    from llm_d_lens.api.main import app
    from llm_d_lens.cluster import registry as cluster_registry

    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-ns", "2790b2ae"))
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": []}),
    )
    monkeypatch.setattr(
        cluster_registry,
        "get_cluster_monitoring_settings",
        lambda cid: {"monitoring_namespace": "llm-d-monitoring-123454"} if cid == "2790b2ae" else None,
        raising=False,
    )

    seen_calls: list[dict] = []

    async def fake_resolve(cluster_id, *, namespace=None, allow_port_forward=True, use_cache=True):
        seen_calls.append(
            {
                "cluster_id": cluster_id,
                "namespace": namespace,
                "allow_port_forward": allow_port_forward,
                "use_cache": use_cache,
            }
        )
        return PrometheusEndpoint(
            base_url="http://10.0.0.5:9090",
            source="explicit_url",
            namespace=namespace or "llm-d-monitoring-123454",
        )

    monkeypatch.setattr(service, "resolve_prometheus_endpoint", fake_resolve)

    # 1. Omitted monitoring_namespace falls back to cluster's monitoring_namespace via _prometheus_endpoint
    res_default = await service.build_flow_map("exec-1", "2790b2ae")
    assert res_default.prometheus_reachable is True
    assert seen_calls == [{"cluster_id": "2790b2ae", "namespace": None, "allow_port_forward": True, "use_cache": True}]

    # 2. Port-forward fallback without override carries cluster.monitoring_namespace on PrometheusEndpoint
    monkeypatch.setattr(
        service,
        "_monitoring_namespace_for_cluster",
        lambda cid: "llm-d-monitoring-123454" if cid == "2790b2ae" else "llm-d-monitoring",
    )
    monkeypatch.setattr(service, "resolve_prometheus_endpoint", AsyncMock(return_value=None))
    monkeypatch.setattr(service, "_prometheus_local_port", AsyncMock(return_value=41234))
    ep_default = await service._prometheus_endpoint("2790b2ae")
    assert ep_default is not None and ep_default.namespace == "llm-d-monitoring-123454"

    # 3. Route forwards explicit monitoring_namespace override and rejects invalid DNS labels with 422
    seen_calls.clear()
    monkeypatch.setattr(service, "resolve_prometheus_endpoint", fake_resolve)
    with TestClient(app) as client:
        ok_resp = client.get(
            "/api/v1/monitoring/profiling/flow-map"
            "?execution_id=exec-1&cluster_id=2790b2ae&monitoring_namespace=override-mon"
        )
        assert ok_resp.status_code == 200
        assert seen_calls == [
            {"cluster_id": "2790b2ae", "namespace": "override-mon", "allow_port_forward": True, "use_cache": True}
        ]

        bad_resp = client.get(
            "/api/v1/monitoring/profiling/flow-map"
            "?execution_id=exec-1&cluster_id=2790b2ae&monitoring_namespace=Invalid_Name"
        )
        assert bad_resp.status_code == 422


@pytest.mark.asyncio
async def test_prometheus_endpoint_returns_none_cleanly_on_port_forward_or_403_error(monkeypatch):
    from llm_d_lens.infrastructure.kubernetes import PortForwardError

    async def raise_on_pf(_cluster_id, *, namespace=None, allow_port_forward=True, use_cache=True):
        del namespace, use_cache
        if not allow_port_forward:
            return
        raise PortForwardError("Error from server (Forbidden): pods/portforward is forbidden")

    monkeypatch.setattr(service, "resolve_prometheus_endpoint", raise_on_pf)
    assert await service._prometheus_endpoint("c-non-admin") is None
    assert await service._prometheus_endpoint("c-non-admin", namespace="custom-mon") is None

    async def raise_k8s_403(_cluster_id, *, namespace=None, allow_port_forward=True, use_cache=True):
        del namespace, use_cache
        if not allow_port_forward:
            return
        raise RuntimeError("Kubernetes get failed (Forbidden, HTTP 403)")

    monkeypatch.setattr(service, "resolve_prometheus_endpoint", raise_k8s_403)
    assert await service._prometheus_endpoint("c-non-admin") is None


@pytest.mark.asyncio
async def test_discover_components_uncached_falls_back_to_prometheus_http_when_k8s_restricted(monkeypatch):
    service._components_cache.clear()
    monkeypatch.setattr(
        service,
        "list_resources",
        AsyncMock(side_effect=RuntimeError("Kubernetes list failed (Forbidden, HTTP 403)")),
    )
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(return_value=None))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("query", "")
        if query == 'up{namespace="ns-restricted"}':
            rows = [
                {"metric": {"pod": "pd-prefill-0"}, "value": [1, "1"]},
                {"metric": {"pod": "pd-decode-0"}, "value": [1, "1"]},
                # EPP pod whose release name contains both "prefill" and "decode" must NOT be classified as serving!
                {
                    "metric": {"service": "ms-prefill-decode-epp", "pod": "ms-prefill-decode-epp-7f8b9"},
                    "value": [1, "1"],
                },
                {"metric": {"pod": "prefill-decode-epp-podonly"}, "value": [1, "1"]},
            ]
        elif query == 'vllm:num_requests_running{namespace="ns-restricted"}':
            rows = [
                {"metric": {"pod": "pd-prefill-0"}, "value": [1, "0"]},
                {"metric": {"pod": "pd-decode-0"}, "value": [1, "2"]},
                {"metric": {"pod": "vllm-single-0"}, "value": [1, "1"]},
            ]
        else:
            rows = []
        return httpx.Response(200, json={"status": "success", "data": {"result": rows}})

    monkeypatch.setattr(
        service,
        "create_prometheus_client",
        lambda endpoint, *, timeout=5.0: httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url=endpoint.base_url,
            timeout=timeout,
        ),
    )

    discovered = await service._discover_components("ns-restricted", "c-na")
    assert discovered == {
        "epp": ["ms-prefill-decode-epp"],
        "prefill": ["pd-prefill-0"],
        "decode": ["pd-decode-0", "vllm-single-0"],
    }


def test_re2_escape_promql_double_quoted_regex_safety():
    import re

    # Hyphens are NOT escaped (RE2 rejects `\-` outside character classes)
    assert service._re2_escape("vllm-decode-0") == "vllm-decode-0"
    # Dots are PromQL-escaped (`\\.`) so PromQL unescapes `"pod\\.1"` to RE2 `pod\.1`
    assert service._re2_escape("pod.1") == r"pod\.1".replace("\\", "\\\\")
    assert service._re2_escape("pod.1") == "pod\\\\.1"
    # Literal backslashes become 4 backslashes in PromQL (`\\\\` -> RE2 `\\` -> literal `\`)
    assert service._re2_escape(r"pod\slash") == r"pod\\\\slash"
    # Quotes and newlines cannot break out of `pod=~"..."`
    escaped_inj = service._re2_escape('pod"inject}\n\r')
    assert escaped_inj == 'pod\\"inject\\\\}\\n\\r'

    # Simulate PromQL double-quoted string unescaping -> RE2 compilation -> exact match
    def promql_unescape(raw: str) -> str:
        out: list[str] = []
        idx = 0
        escapes = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
        while idx < len(raw):
            if raw[idx] == "\\":
                nxt = raw[idx + 1]
                assert nxt in escapes, f"Invalid PromQL escape: \\{nxt}"
                out.append(escapes[nxt])
                idx += 2
            else:
                assert raw[idx] not in {'"', "\n", "\r"}
                out.append(raw[idx])
                idx += 1
        return "".join(out)

    for candidate in ("vllm-decode-0", "pod.1", r"pod\slash", 'pod"inject}\n\r', "a+b*c?(d)[e]{1}^$"):
        re2_expr = promql_unescape(service._re2_escape(candidate))
        assert re.fullmatch(re2_expr, candidate) is not None
    assert re.fullmatch(promql_unescape(service._re2_escape("pod.1")), "podX1") is None


@pytest.mark.asyncio
async def test_wait_for_deployment_metrics_not_blocked_by_unscraped_epp_on_non_admin(monkeypatch):
    from llm_d_lens.monitoring.service_links import MonitoringAccessResult

    monkeypatch.setattr(service, "_deployment_target", lambda *_: (None, "ns-na", "c-na"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"prefill": [], "decode": ["decode-0"], "epp": ["vllm-epp"]}),
    )

    async def query(_client, expression):
        if expression.startswith("up{"):
            # Serving pod is up; EPP is unscraped (e.g. non-admin lacked system:auth-delegator)
            return [{"metric": {"pod": "decode-0"}, "value": [0, "1"]}]
        return [{"metric": {"pod": "decode-0"}, "value": [0, "2"]}]

    monkeypatch.setattr(service, "_query", query)
    monkeypatch.setattr(
        service,
        "probe_monitoring_access",
        AsyncMock(return_value=MonitoringAccessResult(reachable=True, access_mode="non_admin", can_manage=False)),
    )
    assert await service.wait_for_deployment_metrics("exec-na", timeout_seconds=0) is True

    # On admin clusters without allow_optional_epp, unscraped EPP still blocks readiness
    monkeypatch.setattr(
        service,
        "probe_monitoring_access",
        AsyncMock(return_value=MonitoringAccessResult(reachable=True, access_mode="admin", can_manage=True)),
    )
    assert await service.wait_for_deployment_metrics("exec-na", timeout_seconds=0) is False
    assert await service.wait_for_deployment_metrics("exec-na", timeout_seconds=0, allow_optional_epp=True) is True


@pytest.mark.asyncio
async def test_collect_benchmark_observability_exporter_labelled_gpu_fallback_on_k8s_403(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-na", "c-na"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "list_resources",
        AsyncMock(side_effect=RuntimeError("Kubernetes list failed (Forbidden, HTTP 403)")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["decode-0"]}),
    )

    async def fake_instant_query(_client, promql):
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="bench-na"' in promql:
            return [{"metric": {"namespace": "bench-na", "pod": "decode-0"}, "value": [1000, "65"]}]
        return []

    async def fake_range_query(_client, promql, _start, _end, _step):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000, "65"], [1005, "75"]]}]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000, "5"], [1005, "5"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_instant_query)
    monkeypatch.setattr(service, "_query_range", fake_range_query)

    result = await service.collect_benchmark_observability(
        "exec-na",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )
    assert result["status"] == "available"
    assert result["summary"]["gpu_utilization_percent"]["mean"] == 70.0
    assert result["per_pod"][0]["gpu_utilization_percent"]["mean"] == 70.0
    assert result["evidence"]["gpu_xpu_utilization"]["status"] == "measured"


@pytest.mark.asyncio
async def test_kv_offload_cpu_tier_epp_router_and_host_promql_and_trapezoidal_bytes(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-kv", "c-kv"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["ms-epp-0"], "prefill": [], "decode": ["vllm-decode-0"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {"metadata": {"name": "llm-d-lens-sim-job-1"}, "spec": {"nodeName": "client-only-node"}},
                {"metadata": {"name": "trace-replayer-abc"}, "spec": {"nodeName": "client-only-node"}},
                {"metadata": {"name": "ms-epp-0"}, "spec": {"nodeName": "epp-node-2"}},
                {"metadata": {"name": "vllm-decode-0"}, "spec": {"nodeName": "gpu-node-1"}},
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "kv_offload_cpu_cache_usage_perc" in promql:
            return [{"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "42.5"], [1005, "47.5"]]}]
        if "vllm:kv_offload_total_bytes_total" in promql and "GPU_to_" in promql:
            # 2 points 5s apart: 100 and 300 B/s -> trapezoidal integral = 0.5*(100+300)*5 = 1000 B
            # plus 5s..10s: 300 and 100 B/s -> 1000 B => 2000 B total (vs mean*60s = 10000 B!)
            return [{"values": [[1000, "100"], [1005, "300"], [1010, "100"]]}]
        if "vllm:kv_offload_total_bytes_total" in promql and "_to_GPU" in promql:
            return [{"values": [[1000, "50"], [1005, "50"]]}]
        if "vllm:kv_offload_lookup_sync_delay_seconds_bucket" in promql:
            return [{"values": [[1000, "12.5"], [1005, "15.5"]]}]
        if "llm_d_epp_prefix_prompt_tokens_sum" in promql:
            return [{"values": [[1000, "100"], [1005, "100"]]}]
        if "llm_d_epp_prefix_predicted_cached_tokens_sum" in promql:
            return [{"values": [[1000, "60"], [1005, "60"]]}]
        if "llm_d_epp_prefix_indexer_size" in promql:
            return [{"values": [[1000, "256"], [1005, "256"]]}]
        if "node_cpu_seconds_total" in promql:
            return [{"values": [[1000, "55.0"], [1005, "88.0"]]}]
        if "node_hwmon_power_average_watt" in promql:
            return [{"values": [[1000, "200.0"], [1005, "300.0"]]}]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "5"], [1005, "5"]]}]
        return []

    async def fake_instant_query(_client, _promql):
        return []

    monkeypatch.setattr(service, "_query", fake_instant_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-kv",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert result["nodes"] == ["gpu-node-1"]
    assert result["summary"]["cpu_cache_usage_percent"]["mean"] == 45.0
    assert result["per_pod"][0]["cpu_cache_usage_percent"]["mean"] == 45.0
    assert result["summary"]["kv_offload_lookup_latency_p95_ms"]["mean"] == 14.0
    assert result["derived"]["offloaded_bytes"] == 2000
    assert result["derived"]["restored_bytes"] == 250
    assert result["router"]["index_entry_count"]["mean"] == 256.0
    assert result["derived"]["avoided_prefill_ratio"] == 60.0
    assert result["summary"]["host_cpu_usage_percent"]["max"] == 88.0

    # Verify PromQL details
    assert any("vllm:kv_offload_cpu_cache_usage_perc" in q for q in seen_queries)
    assert any(
        "vllm:kv_offload_total_bytes_total" in q and "vllm:kv_offload_store_bytes_total" in q for q in seen_queries
    )
    assert any("vllm:kv_offload_total_time_total" in q and "vllm:kv_offload_load_time_total" in q for q in seen_queries)
    assert any("llm_d_epp_prefix_indexer_size" in q for q in seen_queries)
    host_qs = [q for q in seen_queries if "node_" in q or "kepler_" in q]
    assert host_qs
    assert all("[30s]" not in q for q in host_qs)
    assert all("client-only-node" not in q for q in host_qs)
    assert all("epp-node-2" not in q for q in host_qs)
    assert any(
        'on(instance) group_left(nodename) max by (instance, nodename) (node_uname_info{nodename=~"(gpu-node-1)(\\\\..+)?"})'
        in q
        for q in host_qs
    )
    assert any('chip!~"(?:pci)?[0-9a-f]{4}:.*"' in q for q in host_qs)

    # Fallback: non-client & non-EPP pods if serving worker pods are not discovered, then all pods
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["ms-epp-0"], "prefill": [], "decode": []}),
    )

    async def non_worker_pods(kind, **_kwargs):
        if kind == "pods":
            return [
                {"metadata": {"name": "ms-epp-0"}, "spec": {"nodeName": "epp-node-2"}},
                {"metadata": {"name": "custom-worker-0"}, "spec": {"nodeName": "worker-node-3"}},
            ]
        return []

    monkeypatch.setattr(service, "list_resources", non_worker_pods)
    res_non_epp = await service.collect_benchmark_observability(
        "exec-kv",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert res_non_epp["nodes"] == ["worker-node-3"]

    # Fallback to all pods if only client pods have nodeName
    async def client_only_pods(kind, **_kwargs):
        if kind == "pods":
            return [{"metadata": {"name": "aiperf-runner-1"}, "spec": {"nodeName": "fallback-node"}}]
        return []

    monkeypatch.setattr(service, "list_resources", client_only_pods)
    seen_queries.clear()
    res_fb = await service.collect_benchmark_observability(
        "exec-kv",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert res_fb["nodes"] == ["fallback-node"]


@pytest.mark.asyncio
async def test_collect_benchmark_observability_preserves_router_series_with_submicrosecond_timestamps(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-router", "c-router"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": [], "decode": ["decode-0"]}),
    )

    async def fake_clock(_client):
        return 0.123456789

    monkeypatch.setattr(service, "_prometheus_clock_offset", fake_clock)

    ts1 = 1795601914.370178872  # ts1 - offset = 1795601914.246722083 (sub-microsecond float)
    ts2 = 1795601919.370178872  # router-only timestamp

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[ts1, "5"]]}]
        if "llm_d_epp_scheduler_e2e_duration_seconds_bucket" in promql and "0.50" in promql:
            return [{"values": [[ts1, "1.2"], [ts2, "1.8"]]}]
        if "llm_d_epp_plugin_duration_seconds_bucket" in promql and "0.50" in promql:
            return [{"values": [[ts1, "0.4"], [ts2, "0.6"]]}]
        if "llm_d_epp_request_total" in promql:
            return [{"values": [[ts1, "10"], [ts2, "12"]]}]
        if "llm_d_epp_request_cached_tokens_sum" in promql:
            return [{"values": [[ts1, "80"], [ts2, "90"]]}]
        if "llm_d_epp_request_input_tokens_sum" in promql:
            return [{"values": [[ts1, "100"], [ts2, "100"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-router",
        "2026-11-25T10:18:30Z",
        "2026-11-25T10:19:00Z",
    )

    assert result["status"] == "available"
    assert len(result["series"]) == 2
    assert result["series"][0]["request_rate_rps"] == 5.0
    assert result["series"][0]["router_scheduler_latency_p50_ms"] == 1.2
    assert result["series"][0]["router_plugin_latency_p50_ms"] == 0.4
    assert result["series"][0]["router_request_rate_rps"] == 10.0
    assert result["series"][0]["router_cached_token_rate_tps"] == 80.0
    assert result["series"][0]["router_input_token_rate_tps"] == 100.0

    # Router-only timestamp still appears in series without polluting summary
    assert "request_rate_rps" not in result["series"][1]
    assert result["series"][1]["router_scheduler_latency_p50_ms"] == 1.8
    assert result["series"][1]["router_plugin_latency_p50_ms"] == 0.6
    assert result["series"][1]["router_request_rate_rps"] == 12.0
    assert result["series"][1]["router_cached_token_rate_tps"] == 90.0
    assert not any(key.startswith("router_") for key in result["summary"])
    assert result["router"]["scheduler_latency_p50_ms"]["mean"] == pytest.approx(1.5)
    assert result["derived"]["avoided_prefill_ratio"] == 85.0
    assert result["role_series"][0]["timestamp"] == result["series"][0]["timestamp"]


@pytest.mark.asyncio
async def test_collect_benchmark_observability_router_only_metrics_produce_series(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-router-only", "c-router"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": [], "decode": []}),
    )

    async def fake_range(_client, promql, _start, _end, _step):
        if "llm_d_epp_request_total" in promql:
            return [{"values": [[1795601914.246722083, "7.5"], [1795601919.246722083, "8.5"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-router-only",
        "2026-11-25T10:18:30Z",
        "2026-11-25T10:19:00Z",
    )

    assert result["status"] == "available"
    assert result["summary"] == {}
    assert [pt["router_request_rate_rps"] for pt in result["series"]] == [7.5, 8.5]


@pytest.mark.asyncio
async def test_collect_benchmark_observability_clamps_percentage_and_ratio_jitter(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-clamp", "c-clamp"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": ["prefill-0"], "decode": ["decode-0"]}),
    )

    async def fake_instant(_client, promql):
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="bench-clamp"' in promql:
            return [{"metric": {"namespace": "bench-clamp", "pod": "decode-0"}, "value": [1000, "100.00025"]}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000, "100.00025421224746"], [1005, "-0.05"]]}]
        if "vllm:kv_cache_usage_perc" in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000, "100.00025"], [1005, "50.0"]]}]
        if "DCGM_FI_DEV_MEM_COPY_UTIL" in promql:
            return [{"metric": {"pod": "decode-0"}, "values": [[1000, "1.00025"], [1005, "0.5"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_instant)
    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-clamp",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    assert result["series"][0]["gpu_utilization_percent"] == 100.0
    assert result["series"][1]["gpu_utilization_percent"] == 0.0
    assert result["series"][0]["kv_cache_usage_percent"] == 100.0
    assert result["summary"]["gpu_utilization_percent"]["max"] == 100.0
    assert result["summary"]["gpu_utilization_percent"]["mean"] == 50.0
    assert result["summary"]["kv_cache_usage_percent"]["max"] == 100.0
    assert result["per_pod"][0]["gpu_utilization_percent"]["max"] == 100.0
    assert result["role_series"][0]["decode_gpu_utilization_percent"] == 100.0
    assert result["derived"]["role_summary"]["decode"]["kv_cache_usage_percent"] == 75.0
    if "gpu_memory_utilization_ratio" in result["summary"]:
        assert result["summary"]["gpu_memory_utilization_ratio"]["max"] == 1.0


def test_extract_cache_config_from_pods_parses_argv_shell_clamping_and_skips_non_serving():
    assert service._extract_cache_config_from_pods([]) == {
        "kv_cache_metrics_enabled": False,
        "kv_cache_metrics_sample": 1.0,
    }

    # Client and EPP pods are ignored even if they carry the flag
    ignored_only = [
        {"metadata": {"name": "llm-d-lens-sim-123"}, "spec": {"containers": [{"args": ["--kv-cache-metrics"]}]}},
        {"metadata": {"name": "trace-replayer-abc"}, "spec": {"containers": [{"args": ["--kv-cache-metrics"]}]}},
        {
            "metadata": {"name": "gateway-epp-0", "labels": {"llm-d.ai/role": "epp"}},
            "spec": {"containers": [{"args": ["--kv-cache-metrics"]}]},
        },
    ]
    assert service._extract_cache_config_from_pods(ignored_only) == {
        "kv_cache_metrics_enabled": False,
        "kv_cache_metrics_sample": 1.0,
    }

    # Default 0.01 when enabled without explicit sample
    assert service._extract_cache_config_from_pods(
        [{"metadata": {"name": "vllm-decode-0"}, "spec": {"containers": [{"args": ["--kv-cache-metrics"]}]}}]
    ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 0.01}

    # Explicit =0.05 and space-separated 0.25
    assert service._extract_cache_config_from_pods(
        [
            {
                "metadata": {"name": "vllm-decode-0"},
                "spec": {"containers": [{"args": ["--kv-cache-metrics", "--kv-cache-metrics-sample=0.05"]}]},
            }
        ]
    ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 0.05}
    assert service._extract_cache_config_from_pods(
        [
            {
                "metadata": {"name": "vllm-decode-0"},
                "spec": {"containers": [{"args": ["--kv-cache-metrics=true", "--kv-cache-metrics-sample", "0.25"]}]},
            }
        ]
    ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 0.25}

    # Shell -c command string
    assert service._extract_cache_config_from_pods(
        [
            {
                "metadata": {"name": "vllm-decode-0"},
                "spec": {
                    "containers": [
                        {
                            "command": ["/bin/sh", "-c"],
                            "args": ["exec vllm serve model --kv-cache-metrics --kv-cache-metrics-sample 0.05"],
                        }
                    ]
                },
            }
        ]
    ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 0.05}

    # Clamping & invalid values
    for bad_sample in ("0", "-0.5", "nan", "inf", "bad"):
        assert service._extract_cache_config_from_pods(
            [
                {
                    "metadata": {"name": "vllm-decode-0"},
                    "spec": {"containers": [{"args": ["--kv-cache-metrics", "--kv-cache-metrics-sample", bad_sample]}]},
                }
            ]
        ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 0.01}

    assert service._extract_cache_config_from_pods(
        [
            {
                "metadata": {"name": "vllm-decode-0"},
                "spec": {"containers": [{"args": ["--kv-cache-metrics", "--kv-cache-metrics-sample=2.5"]}]},
            }
        ]
    ) == {"kv_cache_metrics_enabled": True, "kv_cache_metrics_sample": 1.0}

    # Disabled via --no-kv-cache-metrics or --kv-cache-metrics=false
    for disable_args in (["--kv-cache-metrics", "--no-kv-cache-metrics"], ["--kv-cache-metrics=false"]):
        assert service._extract_cache_config_from_pods(
            [{"metadata": {"name": "vllm-decode-0"}, "spec": {"containers": [{"args": disable_args}]}}]
        ) == {"kv_cache_metrics_enabled": False, "kv_cache_metrics_sample": 1.0}


@pytest.mark.asyncio
async def test_collect_benchmark_observability_scrapes_kv_block_eviction_and_residency_metrics(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-evict", "c-evict"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["vllm-decode-0"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "vllm-decode-0"},
                    "spec": {
                        "containers": [{"args": ["--kv-cache-metrics", "--kv-cache-metrics-sample=0.05"]}],
                    },
                }
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "rate(vllm:kv_block_idle_before_evict_seconds_count" in promql:
            # sample_rate=0.05 -> scaled by 20x: [60.0, 120.0, 90.0]
            return [{"values": [[1000, "3.0"], [1005, "6.0"], [1010, "4.5"]]}]
        if "increase(vllm:kv_block_idle_before_evict_seconds_count" in promql:
            # final finite value 5.0 / 0.05 = 100
            return [{"values": [[1000, "2.0"], [1005, "4.0"], [1010, "5.0"]]}]
        if "vllm:kv_block_lifetime_seconds_bucket" in promql:
            if "0.50" in promql:
                return [{"values": [[1000, "10.0"], [1005, "14.0"]]}]
            if "0.90" in promql:
                return [{"values": [[1000, "30.0"], [1005, "34.0"]]}]
            if "0.99" in promql:
                return [{"values": [[1000, "60.0"], [1005, "64.0"]]}]
        if "vllm:kv_block_idle_before_evict_seconds_bucket" in promql:
            if "0.50" in promql:
                return [{"values": [[1000, "2.0"], [1005, "4.0"]]}]
            if "0.90" in promql:
                return [{"values": [[1000, "6.0"], [1005, "8.0"]]}]
            if "0.99" in promql:
                return [{"values": [[1000, "12.0"], [1005, "14.0"]]}]
        if "vllm:kv_block_reuse_gap_seconds_bucket" in promql:
            if "0.50" in promql:
                return [{"values": [[1000, "1.0"], [1005, "3.0"]]}]
            if "0.90" in promql:
                return [{"values": [[1000, "4.0"], [1005, "6.0"]]}]
            if "0.99" in promql:
                return [{"values": [[1000, "9.0"], [1005, "11.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-evict",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert result["cache_config"]["kv_cache_metrics_enabled"] is True
    assert result["cache_config"]["kv_cache_metrics_sample"] == 0.05
    assert [pt["kv_blocks_evicted_per_minute"] for pt in result["series"]] == [60.0, 120.0, 90.0]
    assert result["summary"]["kv_blocks_evicted_per_minute"]["mean"] == 90.0
    assert result["summary"]["kv_blocks_evicted_per_minute"]["min"] == 60.0
    assert result["summary"]["kv_blocks_evicted_per_minute"]["max"] == 120.0
    assert result["summary"]["kv_blocks_evicted_per_minute"]["latest"] == 90.0
    assert result["derived"]["kv_blocks_evicted_total"] == 100

    assert result["summary"]["kv_block_lifetime_seconds"] == {"p50": 12.0, "p90": 32.0, "p99": 62.0}
    assert result["summary"]["kv_block_idle_before_evict_seconds"] == {"p50": 3.0, "p90": 7.0, "p99": 13.0}
    assert result["summary"]["kv_block_reuse_gap_seconds"] == {"p50": 2.0, "p90": 5.0, "p99": 10.0}
    assert result["series"][0]["kv_block_lifetime_p50_seconds"] == 10.0
    assert result["series"][0]["kv_block_idle_before_evict_p90_seconds"] == 6.0
    assert result["series"][0]["kv_block_reuse_gap_p99_seconds"] == 9.0

    avail = result["availability"]["metrics"]
    assert avail["kv_blocks_evicted_per_minute"] == "available"
    assert avail["kv_block_lifetime_seconds"] == "available"
    assert avail["kv_block_idle_before_evict_seconds"] == "available"
    assert avail["kv_block_reuse_gap_seconds"] == "available"
    assert any('le="+Inf"' in q and "vllm:kv_block_lifetime_seconds_bucket" in q for q in seen_queries)


@pytest.mark.asyncio
async def test_collect_benchmark_observability_kv_block_fallback_and_nan_guards(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-evict-fb", "c-evict"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["vllm-decode-0"]}),
    )

    async def fake_range(_client, promql, _start, _end, _step):
        # Pods absent -> sample_rate = 1.0; increase() empty -> trapezoidal integration fallback
        if "rate(vllm:kv_block_idle_before_evict_seconds_count" in promql:
            # 60/min = 1/s and 180/min = 3/s over 5s -> 0.5*(1+3)*5 = 10 blocks
            return [{"values": [[1000, "60.0"], [1005, "180.0"]]}]
        if "vllm:kv_block_lifetime_seconds_bucket" in promql:
            return [{"values": [[1000, "NaN"], [1005, "Inf"]]}]
        if "vllm:kv_block_idle_before_evict_seconds_bucket" in promql:
            return [{"values": [[1000, "-0.5"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_benchmark_observability(
        "exec-evict-fb",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert result["cache_config"]["kv_cache_metrics_enabled"] is False
    assert result["cache_config"]["kv_cache_metrics_sample"] == 1.0
    assert result["derived"]["kv_blocks_evicted_total"] == 10
    assert "kv_block_lifetime_seconds" not in result["summary"]
    assert "kv_block_idle_before_evict_seconds" not in result["summary"]
    assert "kv_block_reuse_gap_seconds" not in result["summary"]
    assert "kv_block_lifetime_p50_seconds" not in result["series"][0]
    assert "kv_block_idle_before_evict_p50_seconds" not in result["series"][0]

    avail = result["availability"]["metrics"]
    assert avail["kv_blocks_evicted_per_minute"] == "available"
    assert avail["kv_block_lifetime_seconds"] == "unavailable"
    assert avail["kv_block_idle_before_evict_seconds"] == "unavailable"
    assert avail["kv_block_reuse_gap_seconds"] == "unavailable"

    # When eviction rate is also absent, availability reports unavailable
    monkeypatch.setattr(service, "_query_range", AsyncMock(return_value=[]))
    empty_res = await service.collect_benchmark_observability(
        "exec-evict-empty",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert empty_res["availability"]["metrics"]["kv_blocks_evicted_per_minute"] == "unavailable"


@pytest.mark.asyncio
async def test_collect_benchmark_observability_scrapes_prompt_token_histograms_and_role_sources(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-tok", "c-tok"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )

    # 1. Disaggregated mode with client/EPP pods excluded from prompt_tokens_by_role_source
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(
            return_value={
                "epp": ["gateway-epp-0"],
                "prefill": ["vllm-prefill-0"],
                "decode": ["vllm-decode-0"],
                "model-server": [],
            }
        ),
    )

    seen_queries: list[str] = []

    async def disagg_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "vllm:request_prompt_tokens_sum" in promql:
            return [{"values": [[1000, "12000"], [1005, "24000"]]}]
        if "vllm:request_prompt_tokens_count" in promql:
            return [{"values": [[1000, "10"], [1005, "20"]]}]
        if "vllm:request_prefill_kv_computed_tokens_sum" in promql:
            return [{"values": [[1000, "7200"], [1005, "14400"]]}]
        if "vllm:request_prefill_kv_computed_tokens_count" in promql:
            return [{"values": [[1000, "10"], [1005, "20"]]}]
        if "vllm:request_prompt_tokens_bucket" in promql:
            val = "1100" if "0.50" in promql else "2400"
            return [{"values": [[1000, val], [1005, val]]}]
        if "vllm:request_prefill_kv_computed_tokens_bucket" in promql:
            val = "650" if "0.50" in promql else "1500"
            return [{"values": [[1000, val], [1005, val]]}]
        if "sum by (pod, source) (increase(vllm:prompt_tokens_by_source_total" in promql:
            return [
                {"metric": {"pod": "vllm-prefill-0", "source": "local_cache_hit"}, "values": [[1005, "8000"]]},
                {"metric": {"pod": "vllm-prefill-0", "source": "external_kv_transfer"}, "values": [[1005, "1000"]]},
                {"metric": {"pod": "vllm-prefill-0", "source": "local_compute"}, "values": [[1005, "11000"]]},
                {"metric": {"pod": "vllm-decode-0", "source": "local_cache_hit"}, "values": [[1005, "4000"]]},
                {"metric": {"pod": "vllm-decode-0", "source": "local_compute"}, "values": [[1005, "3000"]]},
                # Client job pod & EPP pod must be strictly excluded
                {"metric": {"pod": "llm-d-lens-sim-job-1", "source": "local_compute"}, "values": [[1005, "99999"]]},
                {"metric": {"pod": "gateway-epp-0", "source": "local_cache_hit"}, "values": [[1005, "88888"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", disagg_range)
    res_disagg = await service.collect_benchmark_observability(
        "exec-tok-disagg",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert res_disagg["topology_mode"] == "disaggregated"
    ppr = res_disagg["derived"]["prompt_tokens_per_request"]
    assert ppr == {
        "mean_prompt_tokens": 1200.0,
        "mean_cached_tokens": 480.0,
        "mean_computed_tokens": 720.0,
        "cached_pct": 40.0,
        "prompt_p50": 1100.0,
        "prompt_p90": 2400.0,
        "computed_p50": 650.0,
        "computed_p90": 1500.0,
        "source": "vllm_histogram",
        "role_scope": "prefill",
    }
    prompt_token_queries_seen = [
        q for q in seen_queries if ("vllm:request_prompt_tokens" in q or "vllm:request_prefill_kv_computed_tokens" in q)
    ]
    assert len(prompt_token_queries_seen) == 8
    assert all('pod=~"vllm-prefill-0"' in q for q in prompt_token_queries_seen)
    assert res_disagg["derived"]["prompt_tokens_by_role_source"] == [
        {
            "role": "Prefill",
            "local_cache_tokens": 8000,
            "external_kv_tokens": 1000,
            "local_compute_tokens": 11000,
            "total_tokens": 20000,
        },
        {
            "role": "Decode",
            "local_cache_tokens": 4000,
            "external_kv_tokens": 0,
            "local_compute_tokens": 3000,
            "total_tokens": 7000,
        },
    ]
    assert res_disagg["availability"]["metrics"]["prompt_tokens_per_request"] == "available"
    assert res_disagg["availability"]["metrics"]["prompt_tokens_by_role_source"] == "available"
    assert "prompt_tokens_per_request" in res_disagg["metric_sources"]
    assert "prompt_tokens_by_role_source" in res_disagg["metric_sources"]
    assert any(
        'sum by (pod, source) (increase(vllm:prompt_tokens_by_source_total{namespace="bench-tok"}' in q
        for q in seen_queries
    )

    # 2. Aggregated mode aggregates workers under role="Worker" and still excludes client/EPP
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(
            return_value={"epp": ["gateway-epp-0"], "prefill": [], "decode": ["vllm-worker-0"], "model-server": []}
        ),
    )

    async def agg_range(_client, promql, _start, _end, _step):
        if "sum by (pod, source) (increase(vllm:prompt_tokens_by_source_total" in promql:
            return [
                {"metric": {"pod": "vllm-worker-0", "source": "local_cache_hit"}, "values": [[1005, "5000"]]},
                {"metric": {"pod": "vllm-worker-0", "source": "local_compute"}, "values": [[1005, "15000"]]},
                {"metric": {"pod": "trace-replayer-xyz", "source": "local_compute"}, "values": [[1005, "50000"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", agg_range)
    res_agg = await service.collect_benchmark_observability(
        "exec-tok-agg",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert res_agg["topology_mode"] == "aggregated"
    assert "prompt_tokens_per_request" not in res_agg["derived"]
    assert res_agg["derived"]["prompt_tokens_by_role_source"] == [
        {
            "role": "Worker",
            "local_cache_tokens": 5000,
            "external_kv_tokens": 0,
            "local_compute_tokens": 15000,
            "total_tokens": 20000,
        }
    ]
    assert res_agg["availability"]["metrics"]["prompt_tokens_per_request"] == "unavailable"
    assert res_agg["availability"]["metrics"]["prompt_tokens_by_role_source"] == "available"


@pytest.mark.asyncio
async def test_collect_namespace_observability_per_node_multi_node_join_and_fallbacks(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(
            return_value={
                "epp": ["ms-epp-0"],
                "prefill": ["vllm-prefill-0"],
                "decode": ["vllm-decode-0", "vllm-decode-1"],
                "model-server": [],
            }
        ),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "vllm-prefill-0", "labels": {"llm-d.ai/role": "prefill"}},
                    "spec": {
                        "nodeName": "node-a",
                        "containers": [{"name": "vllm", "resources": {"limits": {"nvidia.com/gpu": "2"}}}],
                    },
                },
                {
                    "metadata": {"name": "vllm-decode-0", "labels": {"llm-d.ai/role": "decode"}},
                    "spec": {
                        "nodeName": "node-b",
                        "containers": [{"name": "vllm", "resources": {"limits": {"nvidia.com/gpu": "1"}}}],
                    },
                },
                {
                    "metadata": {"name": "vllm-decode-1", "labels": {"llm-d.ai/role": "decode"}},
                    "spec": {
                        "nodeName": "node-b",
                        "containers": [{"name": "vllm", "resources": {"limits": {"nvidia.com/gpu": "1"}}}],
                    },
                },
                {
                    "metadata": {"name": "ms-epp-0", "labels": {"llm-d.ai/role": "epp"}},
                    "spec": {"nodeName": "epp-node", "containers": []},
                },
                {
                    "metadata": {"name": "llm-d-lens-sim-job-1"},
                    "spec": {"nodeName": "client-node", "containers": []},
                },
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        is_per_node = "by (nodename)" in promql

        # Global host queries
        if not is_per_node:
            if "node_cpu_seconds_total" in promql:
                return [{"values": [[1000, "40.0"], [1005, "60.0"]]}]
            if "node_memory_MemTotal_bytes" in promql:
                return [{"values": [[1000, "2000.0"], [1005, "2000.0"]]}]
            if "node_memory_MemAvailable_bytes" in promql:
                return [{"values": [[1000, "1200.0"], [1005, "800.0"]]}]
            if "node_filesystem_avail_bytes" in promql:
                return [{"values": [[1000, "5000.0"], [1005, "5000.0"]]}]
            if "node_filesystem_size_bytes" in promql:
                return [{"values": [[1000, "10000.0"], [1005, "10000.0"]]}]
            if "node_network_receive_bytes_total" in promql:
                return [{"values": [[1000, "1500.0"], [1005, "2500.0"]]}]
            if "node_network_transmit_bytes_total" in promql:
                return [{"values": [[1000, "800.0"], [1005, "1200.0"]]}]
            if "node_hwmon_power_average_watt" in promql:
                return [{"values": [[1000, "600.0"], [1005, "700.0"]]}]

        # Per-node queries (test nodename from node_uname_info and instance:port normalization)
        if is_per_node:
            if "node_cpu_seconds_total" in promql:
                return [
                    {"metric": {"nodename": "node-a"}, "values": [[1000, "105.0"], [1005, "50.0"]]},
                    {"metric": {"instance": "node-b:9100"}, "values": [[1000, "30.0"], [1005, "40.0"]]},
                ]
            if "node_memory_MemTotal_bytes" in promql:
                return [
                    {"metric": {"nodename": "node-a"}, "values": [[1000, "1000.0"], [1005, "1000.0"]]},
                    {"metric": {"node": "node-b"}, "values": [[1000, "1000.0"], [1005, "1000.0"]]},
                ]
            if "node_memory_MemAvailable_bytes" in promql:
                return [
                    {"metric": {"nodename": "node-a"}, "values": [[1000, "600.0"], [1005, "400.0"]]},
                    {"metric": {"node": "node-b"}, "values": [[1000, "600.0"], [1005, "400.0"]]},
                ]
            if "node_disk_read_bytes_total" in promql:
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "100.0"], [1005, "200.0"]]}]
            if "node_disk_written_bytes_total" in promql:
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "50.0"], [1005, "150.0"]]}]
            if "node_filesystem_avail_bytes" in promql:
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "2500.0"]]}]
            if "node_filesystem_size_bytes" in promql:
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "5000.0"]]}]
            if "node_network_receive_bytes_total" in promql:
                # Only node-a has host network; node-b falls back to pod container network
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "1000.0"], [1005, "2000.0"]]}]
            if "node_network_transmit_bytes_total" in promql:
                return [{"metric": {"nodename": "node-a"}, "values": [[1000, "500.0"], [1005, "700.0"]]}]
            if "node_hwmon_power_average_watt" in promql:
                return [
                    {"metric": {"nodename": "node-a"}, "values": [[1000, "320.0"], [1005, "360.0"]]},
                    {"metric": {"node": "node-b"}, "values": [[1000, "280.0"], [1005, "340.0"]]},
                ]

        # Pod container network fallback for node-b
        if "container_network_receive_bytes_total" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "300.0"], [1005, "400.0"]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, "200.0"], [1005, "300.0"]]},
                {"metric": {"pod": "ms-epp-0"}, "values": [[1000, "9999.0"]]},
            ]
        if "container_network_transmit_bytes_total" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "100.0"], [1005, "150.0"]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, "150.0"], [1005, "250.0"]]},
            ]

        # Direct NVIDIA DCGM pod metrics
        if "DCGM_FI_DEV_GPU_UTIL" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "vllm-prefill-0"}, "values": [[1000, "80.0"], [1005, "102.0"]]},
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "40.0"], [1005, "60.0"]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, "60.0"], [1005, "80.0"]]},
            ]
        if "DCGM_FI_DEV_POWER_USAGE" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "vllm-prefill-0"}, "values": [[1000, "300.0"], [1005, "350.0"]]},
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "150.0"], [1005, "200.0"]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, "170.0"], [1005, "220.0"]]},
            ]
        if "DCGM_FI_DEV_GPU_TEMP" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "vllm-prefill-0"}, "values": [[1000, "65.0"], [1005, "71.0"]]},
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "55.0"], [1005, "59.0"]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, "65.0"], [1005, "69.0"]]},
            ]
        if "DCGM_FI_DEV_FB_USED" in promql and "by (pod)" in promql:
            mib = 1024 * 1024
            return [
                {"metric": {"pod": "vllm-prefill-0"}, "values": [[1000, str(20 * mib)], [1005, str(20 * mib)]]},
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, str(10 * mib)], [1005, str(12 * mib)]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, str(14 * mib)], [1005, str(16 * mib)]]},
            ]
        if "DCGM_FI_DEV_FB_FREE" in promql and "by (pod)" in promql:
            mib = 1024 * 1024
            return [
                {"metric": {"pod": "vllm-prefill-0"}, "values": [[1000, str(60 * mib)], [1005, str(60 * mib)]]},
                {"metric": {"pod": "vllm-decode-0"}, "values": [[1000, str(30 * mib)], [1005, str(28 * mib)]]},
                {"metric": {"pod": "vllm-decode-1"}, "values": [[1000, str(26 * mib)], [1005, str(24 * mib)]]},
            ]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "5"], [1005, "5"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_namespace_observability(
        "c-multi",
        "ns-multi",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    assert result["nodes"] == ["node-a", "node-b"]
    # Global host derivations
    assert result["summary"]["host_filesystem_size_bytes"]["mean"] == 10000.0
    assert result["summary"]["host_network_receive_bytes_per_second"]["mean"] == 2000.0
    assert result["summary"]["host_network_transmit_bytes_per_second"]["mean"] == 1000.0
    assert result["summary"]["host_memory_used_bytes"]["mean"] == 1000.0
    assert result["summary"]["host_memory_usage_percent"]["mean"] == 50.0
    assert result["summary"]["host_memory_usage_percent"]["max"] == 60.0
    assert result["series"][0]["host_memory_used_bytes"] == 800.0
    assert result["series"][1]["host_memory_usage_percent"] == 60.0

    # Per-pod includes node for serving pods
    pod_map = {p["pod"]: p for p in result["per_pod"]}
    assert pod_map["vllm-prefill-0"]["node"] == "node-a"
    assert pod_map["vllm-decode-0"]["node"] == "node-b"
    assert pod_map["vllm-decode-1"]["node"] == "node-b"

    # Per-node checks
    assert [n["node"] for n in result["per_node"]] == ["node-a", "node-b"]
    node_a, node_b = result["per_node"]

    assert node_a["roles"] == ["prefill"]
    assert node_a["pods"] == ["vllm-prefill-0"]
    assert node_a["pod_count"] == 1
    assert node_a["allocated_accelerators"] == 2
    assert node_a["cpu_usage_percent"] == {"mean": 75.0, "max": 100.0}
    assert node_a["memory_used_bytes"] == {"mean": 500.0, "max": 600.0}
    assert node_a["memory_available_bytes"] == {"mean": 500.0, "min": 400.0}
    assert node_a["memory_total_bytes"] == 1000.0
    assert node_a["memory_usage_percent"] == {"mean": 50.0, "max": 60.0}
    assert node_a["filesystem_avail_bytes"] == 2500.0
    assert node_a["filesystem_size_bytes"] == 5000.0
    assert node_a["network_receive_bytes_per_second"] == {"mean": 1500.0, "max": 2000.0}
    assert node_a["network_transmit_bytes_per_second"] == {"mean": 600.0, "max": 700.0}
    assert node_a["host_power_watts"] == {"mean": 340.0, "max": 360.0}
    assert node_a["gpu_utilization_percent"] == {"mean": 90.0, "max": 100.0}
    assert node_a["gpu_power_watts"] == {"mean": 325.0, "max": 350.0}
    assert node_a["gpu_temperature_celsius"] == {"mean": 68.0, "max": 71.0}
    mib = 1024.0 * 1024.0
    assert node_a["gpu_memory_used_bytes"] == {"mean": 20.0 * mib, "max": 20.0 * mib}
    assert node_a["gpu_memory_total_bytes"] == pytest.approx(80.0 * mib)

    assert node_b["roles"] == ["decode"]
    assert node_b["pods"] == ["vllm-decode-0", "vllm-decode-1"]
    assert node_b["pod_count"] == 2
    assert node_b["allocated_accelerators"] == 2
    assert node_b["cpu_usage_percent"] == {"mean": 35.0, "max": 40.0}
    # Pod container network fallback summed across decode-0 + decode-1
    assert node_b["network_receive_bytes_per_second"] == {"mean": 600.0, "max": 700.0}
    assert node_b["network_transmit_bytes_per_second"] == {"mean": 325.0, "max": 400.0}
    # GPU power summed across pods: (150+170)=320, (200+220)=420
    assert node_b["gpu_power_watts"] == {"mean": 370.0, "max": 420.0}
    # GPU util averaged across pods per ts: (40+60)/2=50, (60+80)/2=70
    assert node_b["gpu_utilization_percent"] == {"mean": 60.0, "max": 70.0}
    assert node_b["gpu_temperature_celsius"] == {"mean": 62.0, "max": 69.0}
    assert node_b["gpu_memory_used_bytes"] == {"mean": 26.0 * mib, "max": 28.0 * mib}
    assert node_b["gpu_memory_total_bytes"] == pytest.approx(80.0 * mib)

    # Per-node series populated
    assert len(result["per_node_series"]["node-a"]) == 2
    assert result["per_node_series"]["node-a"][0]["cpu_usage_percent"] == 100.0
    assert result["per_node_series"]["node-b"][1]["network_receive_bytes_per_second"] == 700.0

    # PromQL verification
    per_node_qs = [q for q in seen_queries if "by (nodename)" in q]
    assert per_node_qs
    assert any(
        'max by (instance, nodename) (node_uname_info{nodename=~"(node-a|node-b)(\\\\..+)?"})' in q for q in per_node_qs
    )
    assert any('chip!~"(?:pci)?[0-9a-f]{4}:.*"' in q for q in per_node_qs)
    assert any(
        'device!~"lo|veth.*|cali.*|flannel.*|cilium.*|cni.*|docker.*|virbr.*|br-.*|kube-ipvs.*|tunl.*|vxlan.*|genev.*|wg.*"'
        in q
        for q in per_node_qs
    )


@pytest.mark.asyncio
async def test_collect_namespace_observability_global_network_fallback_and_series_downsampling(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["worker-0"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [{"metadata": {"name": "worker-0"}, "spec": {"nodeName": "single-node", "containers": []}}]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    long_vals_rx = [[1000 + i * 5, str(100 + i)] for i in range(300)]
    long_vals_tx = [[1000 + i * 5, str(50 + i)] for i in range(300)]

    async def fake_range(_client, promql, _start, _end, _step):
        # No node_network_* available -> both global & per-node fall back to pod container network
        if "container_network_receive_bytes_total" in promql:
            if "by (pod)" in promql:
                return [{"metric": {"pod": "worker-0"}, "values": long_vals_rx}]
            return [{"values": long_vals_rx}]
        if "container_network_transmit_bytes_total" in promql:
            if "by (pod)" in promql:
                return [{"metric": {"pod": "worker-0"}, "values": long_vals_tx}]
            return [{"values": long_vals_tx}]
        if "node_cpu_seconds_total" in promql and "by (nodename)" in promql:
            return [{"metric": {"nodename": "single-node"}, "values": [[1000 + i * 5, "25.0"] for i in range(300)]}]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "3.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_namespace_observability(
        "c-single",
        "ns-single",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:41:40Z",
    )

    assert result["topology_mode"] == "aggregated"
    assert result["summary"]["host_network_receive_bytes_per_second"]["mean"] == pytest.approx(249.5)
    assert result["summary"]["host_network_transmit_bytes_per_second"]["mean"] == pytest.approx(199.5)
    assert result["availability"]["metrics"]["host_network_receive_bytes_per_second"] == "available"
    assert result["per_node"][0]["roles"] == ["worker"]
    node_series = result["per_node_series"]["single-node"]
    assert len(node_series) == 240
    assert node_series[0]["timestamp"] == "1970-01-01T00:16:40Z"
    assert node_series[-1]["timestamp"] == datetime.fromtimestamp(1000 + 299 * 5, UTC).isoformat().replace(
        "+00:00", "Z"
    )


@pytest.mark.asyncio
async def test_collect_benchmark_observability_stage_histograms_use_1m_lookback(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["worker-0"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [{"metadata": {"name": "worker-0"}, "spec": {"nodeName": "gpu-node-1", "containers": []}}]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    await service.collect_namespace_observability(
        "c-stage",
        "ns-stage",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    stage_metrics = (
        "vllm:request_queue_time_seconds_bucket",
        "vllm:request_prefill_time_seconds_bucket",
        "vllm:request_decode_time_seconds_bucket",
    )
    for metric in stage_metrics:
        qs = [q for q in seen_queries if metric in q]
        assert sorted(query.partition(",")[0] for query in qs) == [
            f"histogram_quantile({quantile}" for quantile in ("0.50", "0.90", "0.95", "0.99")
        ]
        assert all("[1m]" in q for q in qs), f"Expected [1m] lookback on {metric}: {qs}"
        assert all("[30s]" not in q for q in qs), f"Unexpected [30s] lookback on {metric}: {qs}"


def test_cache_config_snapshot_extracts_multitier_byte_capacities_and_flags():
    gib = 1024**3
    snapshot = service._cache_config_snapshot(
        [
            {
                "metric": {
                    "pod": "vllm-0",
                    "engine": "0",
                    "kv_cache_memory_bytes": str(16 * gib),
                    "cpu_kvcache_space_bytes": str(4 * gib),
                    "cpu_offload_gb": "99",  # ignored when cpu_kvcache_space_bytes > 0
                    "disk_kvcache_space_bytes": str(10 * gib),
                },
                "values": [[1, "1"]],
            },
            {
                "metric": {
                    "pod": "vllm-1",
                    "engine": "0",
                    "kv_cache_memory_bytes": str(16 * gib),
                    "cpu_offload_gb": "2",
                    "nvme_kvcache_space_bytes": str(8 * gib),
                },
                "values": [[1, "1"]],
            },
            {
                "metric": {
                    "pod": "vllm-2",
                    "engine": "0",
                    "swap_space_bytes": str(1 * gib),
                    "local_disk_bytes": str(2 * gib),
                },
                "values": [[1, "1"]],
            },
        ]
    )

    assert snapshot["hbm_capacity_bytes"] == 32 * gib
    assert snapshot["cpu_capacity_bytes"] == 7 * gib
    assert snapshot["nvme_capacity_bytes"] == 20 * gib
    assert snapshot["disk_capacity_bytes"] == 20 * gib
    assert snapshot["host_kv_configured"] is True
    assert snapshot["nvme_kv_configured"] is True

    # Token-only CPU cache still sets host_kv_configured without nvme_kv_configured
    token_only = service._cache_config_snapshot(
        [{"metric": {"pod": "vllm-0", "engine": "0", "block_size": "16", "num_cpu_blocks": "10"}}]
    )
    assert token_only["host_kv_configured"] is True
    assert "nvme_kv_configured" not in token_only


def test_extract_cache_config_from_pods_parses_kv_transfer_config_and_lmcache_env():
    gib = 1024**3
    pods = [
        {
            "metadata": {"name": "vllm-decode-0"},
            "spec": {
                "containers": [
                    {
                        "command": ["/bin/sh", "-c"],
                        "args": [
                            "exec vllm serve model --kv-cache-metrics --kv-cache-metrics-sample 0.05 "
                            '--kv-transfer-config \'{"kv_connector": "MultiConnector", "kv_connector_extra_config": '
                            '{"connectors": [{"kv_connector": "NixlConnector"}, '
                            '{"kv_connector": "OffloadingConnector", "kv_connector_extra_config": '
                            '{"cpu_bytes_to_use": 4294967296, "nvme_bytes_to_use": 8589934592}}]}}\''
                        ],
                    }
                ]
            },
        },
        {
            "metadata": {"name": "vllm-decode-1"},
            "spec": {
                "containers": [
                    {
                        "args": [
                            '--kv-transfer-config={"kv_connector": "OffloadingConnector", '
                            '"kv_connector_extra_config": {"disk_bytes_to_use": 2147483648}}',
                            "--kv-transfer-config={not-valid-json",
                        ],
                        "env": [
                            {"name": "LMCACHE_MAX_LOCAL_CPU_SIZE", "value": "2.5"},
                            {"name": "LMCACHE_LOCAL_DISK", "value": "/nvme/lmcache"},
                            {"name": "LMCACHE_MAX_LOCAL_DISK_SIZE", "value": "4"},
                        ],
                    }
                ]
            },
        },
        {
            "metadata": {"name": "llm-d-lens-sim-runner"},
            "spec": {
                "containers": [
                    {
                        "env": [
                            {"name": "LMCACHE_MAX_LOCAL_CPU_SIZE", "value": "100"},
                            {"name": "LMCACHE_MAX_LOCAL_DISK_SIZE", "value": "100"},
                        ]
                    }
                ]
            },
        },
    ]

    extracted = service._extract_cache_config_from_pods(pods)
    assert extracted["kv_cache_metrics_enabled"] is True
    assert extracted["kv_cache_metrics_sample"] == 0.05
    assert extracted["cpu_capacity_bytes"] == 4294967296 + int(2.5 * gib)
    assert extracted["nvme_capacity_bytes"] == 8589934592 + 2147483648 + int(4 * gib)
    assert extracted["disk_capacity_bytes"] == extracted["nvme_capacity_bytes"]
    assert extracted["host_kv_configured"] is True
    assert extracted["nvme_kv_configured"] is True

    # LMCACHE_LOCAL_DISK alone marks nvme_kv_configured without nvme_capacity_bytes
    disk_flag_only = service._extract_cache_config_from_pods(
        [
            {
                "metadata": {"name": "vllm-worker-0"},
                "spec": {"containers": [{"env": [{"name": "LMCACHE_LOCAL_DISK", "value": "file:///nvme"}]}]},
            }
        ]
    )
    assert disk_flag_only["nvme_kv_configured"] is True
    assert "nvme_capacity_bytes" not in disk_flag_only
    assert disk_flag_only["kv_cache_metrics_enabled"] is False
    assert disk_flag_only["kv_cache_metrics_sample"] == 1.0


@pytest.mark.asyncio
async def test_collect_observability_multitier_queries_clamping_and_cache_config_merge(monkeypatch):
    assert service.clamp_bounded_metric("disk_cache_usage_percent", 108.5) == 100.0
    assert service.clamp_bounded_metric("disk_cache_usage_percent", -2.5) == 0.0

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["worker-0"]}),
    )

    gib = 1024**3

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "worker-0"},
                    "spec": {
                        "nodeName": "gpu-node-1",
                        "containers": [
                            {
                                "args": [
                                    "--kv-transfer-config",
                                    '{"kv_connector": "LMCacheConnectorV1", "kv_connector_extra_config": {"cpu_offload": true}}',
                                ],
                                "env": [
                                    {"name": "LMCACHE_LOCAL_DISK", "value": "/nvme/cache"},
                                    {"name": "LMCACHE_MAX_LOCAL_DISK_SIZE", "value": "10"},
                                ],
                            }
                        ],
                    },
                }
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)

    async def fake_instant(_client, _promql):
        return []

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "vllm:cache_config_info" in promql:
            return [
                {
                    "metric": {
                        "pod": "worker-0",
                        "engine": "0",
                        "kv_cache_memory_bytes": str(24 * gib),
                        "cpu_kvcache_space_bytes": str(8 * gib),
                    },
                    "values": [[1000, "1"]],
                }
            ]
        if "lmcache:local_cpu_usage_perc" in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "32.0"], [1005, "48.0"]]}]
        if "lmcache:local_disk_usage_perc" in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "105.0"], [1005, "-5.0"]]}]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "5"], [1005, "5"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_instant)
    monkeypatch.setattr(service, "_query_range", fake_range)

    result = await service.collect_namespace_observability(
        "c-tier",
        "ns-tier",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert any(
        "lmcache:local_cpu_usage_perc" in q and "lmcache:local_cpu_cache_bytes" in q and "by (pod)" not in q
        for q in seen_queries
    )
    assert any(
        "lmcache:local_cpu_usage_perc" in q and "lmcache:local_cpu_max_bytes" in q and "by (pod)" in q
        for q in seen_queries
    )
    assert any(
        "vllm:disk_cache_usage_perc" in q
        and "vllm:kv_offload_disk_cache_usage_perc" in q
        and "lmcache:local_disk_usage_perc" in q
        and "lmcache:local_disk_cache_bytes" in q
        and "by (pod)" not in q
        for q in seen_queries
    )
    assert any(
        "vllm:disk_cache_usage_perc" in q and "lmcache:local_disk_max_bytes" in q and "by (pod)" in q
        for q in seen_queries
    )

    assert result["summary"]["cpu_cache_usage_percent"]["mean"] == 40.0
    assert result["summary"]["disk_cache_usage_percent"]["max"] == 100.0
    assert result["summary"]["disk_cache_usage_percent"]["mean"] == 50.0
    assert result["per_pod"][0]["disk_cache_usage_percent"]["max"] == 100.0

    cfg = result["cache_config"]
    assert cfg["hbm_capacity_bytes"] == 24 * gib
    assert cfg["cpu_capacity_bytes"] == 8 * gib
    assert cfg["nvme_capacity_bytes"] == 10 * gib
    assert cfg["disk_capacity_bytes"] == 10 * gib
    assert cfg["host_kv_configured"] is True
    assert cfg["nvme_kv_configured"] is True


@pytest.mark.asyncio
async def test_profile_driven_accelerator_model_extraction_dra_and_direct_and_node_fallbacks(monkeypatch):
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "bench-hw", "c-hw"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["worker-0"]}),
    )

    # 1. DRA profile (intel-xpu style): hw_gpu_info exposes hw_model with trademark markers, filtered to allocation
    async def fake_dra_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "worker-0", "uid": "pod-uid-0", "namespace": "bench-hw"},
                    "spec": {"nodeName": "xpu-node-1", "containers": []},
                }
            ]
        if kind == "resourceclaims.resource.k8s.io":
            return [
                {
                    "metadata": {"name": "claim-0", "namespace": "bench-hw"},
                    "status": {
                        "reservedFor": [{"resource": "pods", "name": "worker-0", "uid": "pod-uid-0"}],
                        "allocation": {
                            "allocationTimestamp": "1970-01-01T00:00:00Z",
                            "devices": {
                                "results": [
                                    {
                                        "driver": "gpu.intel.com",
                                        "pool": "xpu-node-1",
                                        "device": "0000-03-00-0-0x0000",
                                    }
                                ]
                            },
                        },
                    },
                }
            ]
        if kind == "resourceslices.resource.k8s.io":
            return [
                {
                    "spec": {
                        "driver": "gpu.intel.com",
                        "nodeName": "xpu-node-1",
                        "pool": {"name": "xpu-node-1"},
                        "devices": [
                            {
                                "name": "0000-03-00-0-0x0000",
                                "attributes": {"pciAddress": {"string": "0000:03:00.0"}},
                            }
                        ],
                    }
                }
            ]
        return []

    async def fake_dra_instant(_client, promql):
        if "hw_gpu_info" in promql:
            return [
                {
                    "metric": {
                        "node": "xpu-node-1",
                        "pci_bdf": "0000:03:00.0",
                        "hw_model": "Intel(R) Arc(TM) Pro B60 Graphics",
                    },
                    "value": [1000, "1"],
                },
                {
                    "metric": {
                        "node": "other-node",
                        "pci_bdf": "0000:99:00.0",
                        "hw_model": "Unrelated Other GPU",
                    },
                    "value": [1000, "1"],
                },
            ]
        return []

    async def fake_dra_range(_client, promql, _start, _end, _step):
        if "hw_gpu_utilization_ratio" in promql:
            return [
                {
                    "metric": {"node": "xpu-node-1", "pci_bdf": "0000:03:00.0"},
                    "values": [[1000, "0.5"]],
                }
            ]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "2"]]}]
        return []

    monkeypatch.setattr(service, "list_resources", fake_dra_resources)
    monkeypatch.setattr(service, "_query", fake_dra_instant)
    monkeypatch.setattr(service, "_query_range", fake_dra_range)

    dra_res = await service.collect_benchmark_observability(
        "exec-dra",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert dra_res["accelerator_summary"] == "Intel Arc Pro B60 Graphics"
    assert dra_res["hardware_profiles"][0]["models"] == ["Intel Arc Pro B60 Graphics"]
    assert dra_res["hardware_profiles"][0]["allocated_accelerators"] == 1

    # 2. Direct profile (nvidia style): raw device metric series exposes modelName, pod requests give count
    async def fake_direct_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "worker-0", "namespace": "bench-hw"},
                    "spec": {
                        "nodeName": "gpu-node-1",
                        "containers": [{"name": "modelserver", "resources": {"requests": {"nvidia.com/gpu": "2"}}}],
                    },
                }
            ]
        return []

    async def fake_direct_instant(_client, promql):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [
                {
                    "metric": {
                        "namespace": "bench-hw",
                        "pod": "worker-0",
                        "Hostname": "gpu-node-1",
                        "modelName": "NVIDIA H100 80GB HBM3",
                    },
                    "value": [1000, "70"],
                }
            ]
        return []

    async def fake_direct_range(_client, promql, _start, _end, _step):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "70"]]}]
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {"pod": "worker-0"}, "values": [[1000, "2"]]}]
        return []

    monkeypatch.setattr(service, "list_resources", fake_direct_resources)
    monkeypatch.setattr(service, "_query", fake_direct_instant)
    monkeypatch.setattr(service, "_query_range", fake_direct_range)

    direct_res = await service.collect_benchmark_observability(
        "exec-nvidia",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert direct_res["accelerator_summary"] == "NVIDIA H100 80GB HBM3"
    assert direct_res["hardware_profiles"][0]["models"] == ["NVIDIA H100 80GB HBM3"]
    assert direct_res["hardware_profiles"][0]["allocated_accelerators"] == 2

    # 3. Node label fallback (K8s node labels via planning.model_label_keys and KSM model_label_patterns)
    async def fake_node_label_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "worker-0", "namespace": "bench-hw"},
                    "spec": {
                        "nodeName": "gpu-node-1",
                        "containers": [{"name": "modelserver", "resources": {"requests": {"nvidia.com/gpu": "4"}}}],
                    },
                }
            ]
        if kind == "nodes":
            return [
                {
                    "metadata": {
                        "name": "gpu-node-1",
                        "labels": {
                            "nvidia.com/gpu.product": "NVIDIA A100-SXM4-80GB",
                            "nvidia.com/gpu.family": "ampere",
                        },
                    }
                }
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_node_label_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    node_label_res = await service.collect_benchmark_observability(
        "exec-node-labels",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert node_label_res["accelerator_summary"] == "NVIDIA A100-SXM4-80GB"
    assert node_label_res["hardware_profiles"][0]["models"] == ["NVIDIA A100-SXM4-80GB"]
    assert node_label_res["hardware_profiles"][0]["allocated_accelerators"] == 4

    # 4. Fallback to profile display_name when no model label or node label is exposed
    monkeypatch.setattr(service, "list_resources", fake_direct_resources)
    display_fallback_res = await service.collect_benchmark_observability(
        "exec-fallback",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert display_fallback_res["accelerator_summary"] == "NVIDIA GPU"
    assert display_fallback_res["hardware_profiles"][0]["models"] == []

    # 5. Synthetic custom profile (proving zero vendor hardcoding)
    from llm_d_lens.hardware.models import HardwareProfile

    custom_profile = HardwareProfile.from_dict(
        {
            "id": "acme-npu",
            "display_name": "Acme NPU",
            "vendor": "acme",
            "accelerator_keys": ["acme"],
            "request_model": "extended-resource",
            "resource_prefixes": ["acme.example/npu"],
            "telemetry": {
                "provider_id": "acme_npu",
                "allocation_join": "extended-resource",
                "device_metrics": {"device_info": "acme_npu_info"},
                "device_metric_sources": {
                    "utilization": {"metric": "acme_npu_util", "unit": "percent", "output_unit": "percent"}
                },
                "label_schema": {"namespace": "ns", "pod": "pod", "model": "npu_card"},
            },
            "deployment": {
                "overlay_root": "guides/{guide}",
                "arch": "npu",
                "resource_name": "acme.example/npu",
                "modes": {"plugin": {"request_model": "extended-resource", "resource_names": ["acme.example/npu"]}},
            },
        }
    )
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [custom_profile])

    async def fake_custom_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "worker-0", "namespace": "bench-hw"},
                    "spec": {
                        "nodeName": "npu-node-1",
                        "containers": [{"name": "modelserver", "resources": {"requests": {"acme.example/npu": "2"}}}],
                    },
                }
            ]
        return []

    async def fake_custom_instant(_client, promql):
        if "acme_npu_info" in promql:
            return [{"metric": {"ns": "bench-hw", "pod": "worker-0", "npu_card": "Acme(TM) X900"}, "value": [1, "1"]}]
        return []

    monkeypatch.setattr(service, "list_resources", fake_custom_resources)
    monkeypatch.setattr(service, "_query", fake_custom_instant)

    custom_res = await service.collect_benchmark_observability(
        "exec-custom",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert custom_res["accelerator_summary"] == "Acme X900"
    assert custom_res["hardware_profiles"][0]["models"] == ["Acme X900"]
    assert custom_res["hardware_profiles"][0]["allocated_accelerators"] == 2


@pytest.mark.asyncio
async def test_classify_window_pods_and_historical_pod_recovery(monkeypatch):
    # 1. Direct _classify_window_pods: preserves K8s llm-d.ai/role, excludes EPP/client, disjoint sets
    rows = [
        {"metric": {"pod": "model-a-0"}},  # unlabeled in Prom, K8s says prefill
        {"metric": {"pod": "model-b-0", "llm_d_ai_role": "decode"}},
        {"metric": {"pod": "model-a-0", "role": "decode"}},  # prefill wins -> disjoint
        {"metric": {"pod": "gaie-epp-0", "component": "epp"}},
        {"metric": {"pod": "llm-d-lens-sim-abc"}},
        {"metric": {"pod": "worker-custom", "role": "epp"}},
    ]
    p_pods, d_pods = service._classify_window_pods(rows, k8s_roles={"model-a-0": "prefill"})
    assert p_pods == ["model-a-0"]
    assert d_pods == ["model-b-0"]
    assert set(p_pods).isdisjoint(set(d_pods))

    # 2. Historical pod recovery when K8s list_resources returns empty and _discover_components is empty
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": []}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "count by (pod, llm_d_ai_role, role, component) (vllm:num_requests_running" in promql:
            return []  # force fallback to request_success_total
        if "count by (pod, llm_d_ai_role, role, component) (vllm:request_success_total" in promql:
            return [
                {"metric": {"pod": "hist-p-0", "llm_d_ai_role": "prefill"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "hist-d-0", "llm_d_ai_role": "decode"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "hist-epp-0", "component": "epp"}, "values": [[1000, "1"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-hist",
        "ns-hist",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert res["topology_mode"] == "disaggregated"
    assert any('pod=~"hist-p-0"' in q and "vllm:request_prefill_time_seconds" in q for q in seen_queries)
    assert any('pod=~"hist-d-0"' in q and "vllm:request_decode_time_seconds" in q for q in seen_queries)


@pytest.mark.asyncio
async def test_hist_mean_ms_and_exact_mean_queries(monkeypatch):
    q_expr = service._hist_mean_ms("vllm:request_queue_time_seconds", '{namespace="ns-m"}', "1m")
    assert "vllm:request_queue_time_seconds_sum" in q_expr
    assert "vllm:request_queue_time_seconds_count" in q_expr
    assert "* 1000" in q_expr
    assert "> 0)" in q_expr

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": [], "decode": ["worker-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "vllm:time_to_first_token_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "120.0"]]}]
        if "vllm:e2e_request_latency_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "950.0"]]}]
        if "vllm:time_per_output_token_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "22.5"]]}]
        if "vllm:request_queue_time_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "14.0"]]}]
        if "vllm:request_prefill_time_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "90.0"]]}]
        if "vllm:request_decode_time_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "830.0"]]}]
        if "vllm:nixl_xfer_time_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "110.0"]]}]
        if "histogram_quantile(0.90" in promql and "vllm:nixl_xfer_time_seconds_bucket" in promql:
            return [{"metric": {}, "values": [[1000, "180.0"]]}]
        if "llm_d_epp_scheduler_e2e_duration_seconds_sum" in promql:
            return [{"metric": {}, "values": [[1000, "1.8"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-mean",
        "ns-mean",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    summary = res["summary"]
    assert summary["vllm_ttft_mean_ms"]["mean"] == pytest.approx(120.0)
    assert summary["vllm_e2e_mean_ms"]["mean"] == pytest.approx(950.0)
    assert summary["vllm_tpot_mean_ms"]["mean"] == pytest.approx(22.5)
    assert summary["vllm_queue_time_mean_ms"]["mean"] == pytest.approx(14.0)
    assert summary["vllm_prefill_time_mean_ms"]["mean"] == pytest.approx(90.0)
    assert summary["vllm_decode_time_mean_ms"]["mean"] == pytest.approx(830.0)
    assert summary["nixl_transfer_latency_mean_ms"]["mean"] == pytest.approx(110.0)
    assert summary["nixl_transfer_latency_p90_ms"]["mean"] == pytest.approx(180.0)
    assert res["router"]["scheduler_latency_mean_ms"]["mean"] == pytest.approx(1.8)
    assert res["metric_sources"]["vllm_stage_latencies"] == "aggregated_namespace"
    assert any("vllm:nixl_xfer_time_seconds_count" in q and "> 0)" in q for q in seen_queries)
    assert any("llm_d_epp_scheduler_e2e_duration_seconds_count" in q and "> 0)" in q for q in seen_queries)


@pytest.mark.asyncio
async def test_role_separated_pd_observability_series_summary_and_undiluted_canonical(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": ["p-0"], "decode": ["d-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    async def fake_range(_client, promql, _start, _end, _step):
        is_p = 'pod=~"p-0"' in promql
        is_d = 'pod=~"d-0"' in promql

        if "llm_d_epp_pd_decision_total" in promql:
            # t=1000: pd=8, r=10 -> alpha=0.8; t=1005: no router_rps -> alpha=1.0
            return [{"metric": {}, "values": [[1000, "8.0"], [1005, "5.0"]]}]
        if "llm_d_epp_request_total" in promql:
            return [{"metric": {}, "values": [[1000, "10.0"]]}]
        if "vllm:num_requests_waiting" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "p-0"}, "values": [[1000, "0"], [1005, "0"]]},
                {"metric": {"pod": "d-0"}, "values": [[1000, "4"], [1005, "2"]]},
            ]
        if "vllm:num_requests_running" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "p-0"}, "values": [[1000, "2"], [1005, "1"]]},
                {"metric": {"pod": "d-0"}, "values": [[1000, "10"], [1005, "8"]]},
            ]

        if is_p:
            if "vllm:request_queue_time_seconds_bucket" in promql:
                val = "150.0" if "0.50" in promql else "270.0"
                return [{"metric": {}, "values": [[1000, val], [1005, val]]}]
            if "vllm:request_queue_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "2.0"], [1005, "2.0"]]}]
            if "vllm:request_prefill_time_seconds_bucket" in promql:
                val = "300.0" if "0.50" in promql else "500.0"
                return [{"metric": {}, "values": [[1000, val], [1005, val]]}]
            if "vllm:request_prefill_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "320.0"], [1005, "320.0"]]}]
            if "vllm:request_decode_time_seconds_bucket" in promql:
                return [{"metric": {}, "values": [[1000, "1.0"], [1005, "1.0"]]}]
            if "vllm:time_to_first_token_seconds_bucket" in promql and "0.50" in promql:
                return [{"metric": {}, "values": [[1000, "400.0"], [1005, "400.0"]]}]
            if "vllm:e2e_request_latency_seconds_bucket" in promql and "0.50" in promql:
                return [{"metric": {}, "values": [[1000, "410.0"], [1005, "410.0"]]}]
        elif is_d:
            if "vllm:request_queue_time_seconds_bucket" in promql:
                val = "300.0" if "0.50" in promql else "600.0"
                return [{"metric": {}, "values": [[1000, val], [1005, val]]}]
            if "vllm:request_queue_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "40.0"], [1005, "40.0"]]}]
            if "vllm:request_prefill_time_seconds_bucket" in promql:
                return [{"metric": {}, "values": [[1000, "2.0"], [1005, "2.0"]]}]
            if "vllm:request_decode_time_seconds_bucket" in promql:
                val = "9000.0" if "0.50" in promql else "14000.0"
                return [{"metric": {}, "values": [[1000, val], [1005, val]]}]
            if "vllm:request_decode_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "9500.0"], [1005, "9500.0"]]}]
            if "vllm:time_per_output_token_seconds_bucket" in promql and "0.50" in promql:
                return [{"metric": {}, "values": [[1000, "25.0"], [1005, "25.0"]]}]
            if "vllm:time_to_first_token_seconds_bucket" in promql and "0.50" in promql:
                return [{"metric": {}, "values": [[1000, "500.0"], [1005, "500.0"]]}]
            if "vllm:e2e_request_latency_seconds_bucket" in promql and "0.50" in promql:
                return [{"metric": {}, "values": [[1000, "9500.0"], [1005, "9500.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-pd",
        "ns-pd",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert res["metric_sources"]["vllm_stage_latencies"] == "role_separated"

    # Raw quantiles preserved in role_series and summary_by_role (no floor clamping there)
    assert res["role_series"][0]["prefill_vllm_queue_time_p50_ms"] == pytest.approx(150.0)
    assert res["role_series"][0]["prefill_vllm_queue_time_p90_ms"] == pytest.approx(270.0)
    assert res["role_series"][0]["decode_vllm_decode_time_p50_ms"] == pytest.approx(9000.0)

    sbr = res["summary_by_role"]
    assert sbr["prefill"]["vllm_queue_time_p50_ms"]["mean"] == pytest.approx(150.0)
    assert sbr["prefill"]["vllm_queue_time_p90_ms"]["mean"] == pytest.approx(270.0)
    assert sbr["prefill"]["waiting_requests"]["mean"] == pytest.approx(0.0)
    assert sbr["prefill"]["running_requests"]["mean"] == pytest.approx(1.5)
    assert sbr["decode"]["waiting_requests"]["mean"] == pytest.approx(3.0)
    assert sbr["decode"]["waiting_requests"]["max"] == pytest.approx(4.0)
    assert sbr["decode"]["running_requests"]["mean"] == pytest.approx(9.0)
    assert sbr["decode"]["vllm_tpot_p50_ms"]["mean"] == pytest.approx(25.0)
    assert "vllm_tpot_p50_ms" not in sbr["prefill"]

    # derived.role_summary includes role latency means
    assert res["derived"]["role_summary"]["prefill"]["vllm_prefill_time_p50_ms"] == pytest.approx(300.0)
    assert res["derived"]["role_summary"]["decode"]["vllm_decode_time_p50_ms"] == pytest.approx(9000.0)

    # Canonical series: un-diluted prefill/decode/tpot + alpha(t)-weighted TTFT/E2E/queue with _effective_role_queue
    pt0, pt1 = res["series"][0], res["series"][1]
    assert pt0["vllm_prefill_time_p50_ms"] == pytest.approx(300.0)
    assert pt0["vllm_decode_time_p50_ms"] == pytest.approx(9000.0)
    assert pt0["vllm_tpot_p50_ms"] == pytest.approx(25.0)
    # t=1000: alpha = 8/10 = 0.8
    assert pt0["vllm_ttft_p50_ms"] == pytest.approx(0.8 * 400.0 + 500.0)
    assert pt0["vllm_e2e_p50_ms"] == pytest.approx(0.8 * 410.0 + 9500.0)
    # prefill queue mean=2.0 < 25 and p50=150 <= 160, p90/p99=270 <= 305 -> _effective_role_queue = 2.0
    assert pt0["vllm_queue_time_p50_ms"] == pytest.approx(0.8 * 2.0 + 300.0)
    assert pt0["vllm_queue_time_p90_ms"] == pytest.approx(0.8 * 2.0 + 600.0)
    assert pt0["vllm_queue_time_p99_ms"] == pytest.approx(0.8 * 2.0 + 600.0)
    # t=1005: no router_rps -> alpha = 1.0
    assert pt1["vllm_ttft_p50_ms"] == pytest.approx(400.0 + 500.0)
    assert pt1["vllm_queue_time_p50_ms"] == pytest.approx(2.0 + 300.0)


@pytest.mark.asyncio
async def test_pd_canonical_role_separated_metrics_kv_max_hbm_capacity_and_endpoint_cv(monkeypatch):
    """Verify A2, A3, B1, B2, B3, and B4 for 3P+1D disaggregated serving."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-pd-canon", "c-pd-canon"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(
            return_value={
                "epp": ["epp-0"],
                "prefill": ["p-0", "p-1", "p-2"],
                "decode": ["d-0"],
            }
        ),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    async def fake_range(_client, promql, _start, _end, _step):
        is_p = 'pod=~"p-0|p-1|p-2"' in promql
        is_d = 'pod=~"d-0"' in promql

        if "vllm:cache_config_info" in promql:
            return [
                {
                    "metric": {"pod": "p-0", "kv_cache_size_tokens": "173376", "block_size": "16"},
                    "values": [[1000, "1"]],
                },
                {
                    "metric": {"pod": "p-1", "kv_cache_size_tokens": "173376", "block_size": "16"},
                    "values": [[1000, "1"]],
                },
                {
                    "metric": {"pod": "p-2", "kv_cache_size_tokens": "173376", "block_size": "16"},
                    "values": [[1000, "1"]],
                },
                {
                    "metric": {"pod": "d-0", "kv_cache_size_tokens": "173376", "block_size": "16"},
                    "values": [[1000, "1"]],
                },
            ]
        if "by (pod)" in promql:
            if "vllm:request_success_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "0.3"], [1005, "0.3"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "0.25"], [1005, "0.25"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "0.25"], [1005, "0.25"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "0.75"], [1005, "0.75"]]},
                ]
            if "vllm:prompt_tokens_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "2000"], [1005, "2000"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "1800"], [1005, "1800"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "1712.5"], [1005, "1712.5"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "5426"], [1005, "5426"]]},
                ]
            if "vllm:generation_tokens_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "0.3"], [1005, "0.3"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "0.25"], [1005, "0.25"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "0.25"], [1005, "0.25"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "374.3"], [1005, "374.3"]]},
                ]
            if "vllm:kv_cache_usage_perc" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "2.0"], [1005, "3.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "1.5"], [1005, "2.0"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "1.5"], [1005, "2.5"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "46.0"], [1005, "97.5"]]},
                ]
            if 'source="local_cache_hit"' in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "1000"], [1005, "1000"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "800"], [1005, "800"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "750.8"], [1005, "750.8"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "2750"], [1005, "2750"]]},
                ]
            if 'source="local_compute"' in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "1000"], [1005, "1000"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "1000"], [1005, "1000"]]},
                    {"metric": {"pod": "p-2"}, "values": [[1000, "964.4"], [1005, "964.4"]]},
                ]
            if 'source="external_kv_transfer"' in promql:
                return [
                    {"metric": {"pod": "d-0"}, "values": [[1000, "2676"], [1005, "2676"]]},
                ]
            if "vllm:prompt_tokens_recomputed_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "40"], [1005, "40"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "999"], [1005, "999"]]},
                ]
        if is_p:
            if "vllm:prefix_cache_hits_total" in promql:
                return [{"metric": {}, "values": [[1000, "46.18"], [1005, "46.18"]]}]
            if "vllm:external_prefix_cache_hits_total" in promql:
                return [{"metric": {}, "values": [[1000, "0.0"], [1005, "0.0"]]}]
        if is_d:
            if "vllm:prefix_cache_hits_total" in promql:
                return [{"metric": {}, "values": [[1000, "50.5"], [1005, "50.5"]]}]
            if "vllm:external_prefix_cache_hits_total" in promql:
                return [{"metric": {}, "values": [[1000, "49.5"], [1005, "49.5"]]}]
        if "llm_d_epp_inflight_tokens" in promql:
            return [
                {"metric": {"endpoint_name": "p-0-rank-0"}, "values": [[1000, "4211.2"]]},
                {"metric": {"endpoint_name": "p-1-rank-0"}, "values": [[1000, "3127.17"]]},
                {"metric": {"endpoint_name": "p-2-rank-0"}, "values": [[1000, "8284.69"]]},
                {"metric": {"endpoint_name": "d-0-rank-0"}, "values": [[1000, "10000.0"]]},
                {"metric": {"endpoint_name": "d-0-rank-1"}, "values": [[1000, "8886.4"]]},
            ]
        # Corrupted pooled namespace-wide fallbacks that MUST be overridden
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [{"metric": {}, "values": [[1000, "1.55"], [1005, "1.55"]]}]
        if "vllm:kv_cache_usage_perc" in promql:
            return [{"metric": {}, "values": [[1000, "12.75"], [1005, "28.2"]]}]
        if "vllm:prompt_tokens_total" in promql:
            return [{"metric": {}, "values": [[1000, "10938.5"], [1005, "10938.5"]]}]
        if "vllm:generation_tokens_total" in promql:
            return [{"metric": {}, "values": [[1000, "375.1"], [1005, "375.1"]]}]
        if 'source="local_cache_hit"' in promql:
            return [{"metric": {}, "values": [[1000, "5300.8"], [1005, "5300.8"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_benchmark_observability(
        "exec-pd-canon",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    # B1: Canonical top-level request & token rates
    assert res["metric_sources"]["pd_canonical_metrics"] == "role_separated"
    assert res["summary"]["request_rate_rps"]["mean"] == pytest.approx(0.75)
    assert res["summary"]["input_token_rate_tps"]["mean"] == pytest.approx(5512.5)
    assert res["summary"]["output_token_rate_tps"]["mean"] == pytest.approx(374.3)

    # B2: Max KV across serving pods (97.5% Decode not masked as 28.2%) + per-role HBM capacity
    assert res["summary"]["kv_cache_usage_percent"]["max"] == pytest.approx(97.5)
    assert res["summary"]["kv_cache_usage_percent"]["mean"] == pytest.approx((46.0 + 97.5) / 2.0)
    assert res["cache_config"]["prefill_hbm_capacity_tokens"] == 520128
    assert res["cache_config"]["decode_hbm_capacity_tokens"] == 173376
    assert res["derived"]["prefill_hbm_capacity_tokens"] == 520128
    assert res["derived"]["decode_hbm_capacity_tokens"] == 173376

    # A3: Prefill-scoped prompt sources & hit rate; Decode-scoped external KV
    assert res["summary"]["engine_prompt_local_cache_tps"]["mean"] == pytest.approx(2550.8)
    assert res["summary"]["engine_prompt_local_compute_tps"]["mean"] == pytest.approx(2964.4)
    assert res["summary"]["engine_prompt_recomputed_tps"]["mean"] == pytest.approx(40.0)
    assert res["summary"]["engine_prompt_external_tps"]["mean"] == pytest.approx(2676.0)
    assert res["summary"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(46.18)
    assert res["summary"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(49.5)

    # role_series & summary_by_role contain B1, B2, A3 per-role stats
    assert res["role_series"][0]["prefill_kv_cache_usage_max_percent"] == pytest.approx(2.0)
    assert res["role_series"][1]["decode_kv_cache_usage_max_percent"] == pytest.approx(97.5)
    sbr = res["summary_by_role"]
    assert sbr["prefill"]["input_token_rate_tps"]["mean"] == pytest.approx(5512.5)
    assert sbr["prefill"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(46.18)
    assert sbr["prefill"]["engine_prompt_local_cache_tps"]["mean"] == pytest.approx(2550.8)
    assert sbr["decode"]["output_token_rate_tps"]["mean"] == pytest.approx(374.3)
    assert sbr["decode"]["kv_cache_usage_max_percent"]["max"] == pytest.approx(97.5)
    assert sbr["decode"]["engine_prompt_external_tps"]["mean"] == pytest.approx(2676.0)

    # B3: Per-role 100% normalized endpoint distributions with -rank-N inflight_token_load joined
    p_dist = res["derived"]["prefill_endpoint_distribution"]
    d_dist = res["derived"]["decode_endpoint_distribution"]
    assert sum(row["percent"] for row in p_dist) == pytest.approx(100.0)
    assert sum(row["percent"] for row in d_dist) == pytest.approx(100.0)
    assert d_dist == [
        {
            "pod": "d-0",
            "role": "decode",
            "request_rate_rps": 0.75,
            "percent": 100.0,
            "inflight_token_load": 18886.4,
        }
    ]
    p_by_pod = {row["pod"]: row for row in p_dist}
    assert p_by_pod["p-0"]["inflight_token_load"] == pytest.approx(4211.2)
    assert p_by_pod["p-0"]["percent"] == pytest.approx(37.5)

    # B4: Intra-role token_load_cv (3 Prefill pods -> 0.42629, 1 Decode pod -> ignored)
    assert res["derived"]["token_load_cv"] == pytest.approx(0.42629, abs=1e-4)


@pytest.mark.asyncio
async def test_pd_single_replica_per_role_token_load_cv_is_zero(monkeypatch):
    """Verify B4: 1P+1D disaggregated run yields token_load_cv == 0.0 (not cross-role skew)."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-1p1d", "c-1p1d"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": ["p-0"], "decode": ["d-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    async def fake_range(_client, promql, _start, _end, _step):
        if "llm_d_epp_inflight_tokens" in promql:
            return [
                {"metric": {"endpoint_name": "p-0-rank-0"}, "values": [[1000, "100.0"]]},
                {"metric": {"endpoint_name": "d-0-rank-0"}, "values": [[1000, "18000.0"]]},
            ]
        if "vllm:request_success_total" in promql and "by (pod)" in promql:
            return [
                {"metric": {"pod": "p-0"}, "values": [[1000, "1.0"]]},
                {"metric": {"pod": "d-0"}, "values": [[1000, "1.0"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)
    res = await service.collect_benchmark_observability(
        "exec-1p1d",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )
    assert res["derived"]["token_load_cv"] == 0.0


@pytest.mark.asyncio
async def test_p99_stage_queries_router_p99_and_effective_role_queue_cap(monkeypatch):
    """Verify native P99 stage/router queries, _effective_role_queue 305ms P99/max cap, and no 0.01/1.0 quantiles."""
    assert service._effective_role_queue(297.0, 1.5, "p99") == pytest.approx(1.5)
    assert service._effective_role_queue(297.0, 1.5, "max") == pytest.approx(1.5)
    assert service._effective_role_queue(310.0, 1.5, "p99") == pytest.approx(310.0)
    assert service._effective_role_queue(297.0, 30.0, "p99") == pytest.approx(297.0)

    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-p99", "c-p99"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": ["p-0"], "decode": ["d-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "llm_d_epp_scheduler_e2e_duration_seconds_bucket" in promql and "0.99" in promql:
            return [{"metric": {}, "values": [[1000, "2.5"], [1005, "5.0"]]}]
        if 'pod=~"p-0"' in promql:
            if "vllm:request_queue_time_seconds_bucket" in promql and "0.99" in promql:
                return [{"metric": {}, "values": [[1000, "297.0"], [1005, "297.0"]]}]
            if "vllm:request_queue_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "1.5"], [1005, "1.5"]]}]
            if "vllm:request_prefill_time_seconds_bucket" in promql and "0.99" in promql:
                return [{"metric": {}, "values": [[1000, "800.0"], [1005, "900.0"]]}]
        if 'pod=~"d-0"' in promql:
            if "vllm:request_queue_time_seconds_bucket" in promql and "0.99" in promql:
                return [{"metric": {}, "values": [[1000, "450.0"], [1005, "550.0"]]}]
            if "vllm:request_queue_time_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1000, "60.0"], [1005, "80.0"]]}]
            if "vllm:request_decode_time_seconds_bucket" in promql and "0.99" in promql:
                return [{"metric": {}, "values": [[1000, "12000.0"], [1005, "13000.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)
    res = await service.collect_benchmark_observability(
        "exec-p99",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
    )

    assert not any("histogram_quantile(0.01" in q or "histogram_quantile(1.0" in q for q in seen_queries)
    assert res["router"]["scheduler_latency_p99_ms"]["min"] == pytest.approx(2.5)
    assert res["router"]["scheduler_latency_p99_ms"]["max"] == pytest.approx(5.0)
    assert res["summary"]["vllm_prefill_time_p99_ms"]["min"] == pytest.approx(800.0)
    assert res["summary"]["vllm_prefill_time_p99_ms"]["max"] == pytest.approx(900.0)
    assert res["summary"]["vllm_decode_time_p99_ms"]["p99"] == pytest.approx(13000.0)
    assert res["summary_by_role"]["prefill"]["vllm_queue_time_p99_ms"]["mean"] == pytest.approx(297.0)
    assert res["series"][0]["vllm_queue_time_p99_ms"] == pytest.approx(451.5)
    assert res["series"][1]["vllm_queue_time_p99_ms"] == pytest.approx(551.5)


@pytest.mark.asyncio
async def test_node_alias_resolution_fqdn_ip_ipv6_ambiguous_and_dedup(monkeypatch):
    # 1. Alias resolution: FQDN<->shortname both directions, ambiguous shortname guard, IPv4/IPv6, priority dedup
    node_names = ["smc-18", "fqdn-node.lab.local", "worker-1.zone-a", "worker-1.zone-b"]
    pods = [
        {"metadata": {"name": "p0"}, "spec": {"nodeName": "smc-18"}, "status": {"hostIP": "10.0.1.18"}},
        {
            "metadata": {"name": "p1"},
            "spec": {"nodeName": "fqdn-node.lab.local"},
            "status": {"hostIPs": [{"ip": "fd00::19"}]},
        },
    ]
    nodes = [
        {
            "metadata": {"name": "worker-1.zone-a"},
            "status": {
                "addresses": [
                    {"type": "InternalIP", "address": "10.0.1.21"},
                    {"type": "Hostname", "address": "w1a-alias.lab.local"},
                ]
            },
        },
        {
            "metadata": {"name": "worker-1.zone-b"},
            "status": {"addresses": [{"type": "InternalIP", "address": "10.0.1.22"}]},
        },
    ]
    aliases = service._build_node_aliases(node_names, pods, nodes)
    assert service._resolve_canonical_node("smc-18.lab.local", aliases) == ("smc-18", 3)
    assert service._resolve_canonical_node("fqdn-node:9100", aliases) == ("fqdn-node.lab.local", 3)
    assert service._resolve_canonical_node("[fd00::19]:9100", aliases) == ("fqdn-node.lab.local", 4)
    assert service._resolve_canonical_node("fd00::19", aliases) == ("fqdn-node.lab.local", 4)
    assert service._resolve_canonical_node("10.0.1.18:9100", aliases) == ("smc-18", 4)
    assert service._resolve_canonical_node("w1a-alias:9100", aliases) == ("worker-1.zone-a", 3)
    # Ambiguous shortname "worker-1" must NOT resolve to either zone-a or zone-b
    assert service._resolve_canonical_node("worker-1", aliases) == (None, 99)
    assert service._resolve_canonical_node("10.0.1.22:9100", aliases) == ("worker-1.zone-b", 4)

    # Priority-based deduplication avoids double-counting node="smc-18" and instance="10.0.1.18:9100"
    deduped = service._normalize_node_series(
        {
            "smc-18": {1000.0: 55.0},
            "10.0.1.18:9100": {1000.0: 55.0, 1005.0: 65.0},
        },
        node_names,
        aliases=aliases,
    )
    assert deduped["smc-18"] == {1000.0: 55.0, 1005.0: 65.0}

    # PromQL IPv6-safe label_replace wrapper
    promql_ip = service._extract_instance_host_promql("sum by (instance) (up)", "internal_ip")
    assert '"^(.*)$"' in promql_ip
    assert '"^([^:\\\\[]+)(?::[0-9]+)?$"' in promql_ip
    assert '"^\\\\[([^\\\\]]+)\\\\](?::[0-9]+)?$"' in promql_ip

    # 2. End-to-end: partial IP (1 of 2 nodes) skips partial IP in host_queries and falls back to per_node_vectors
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["w-0", "w-1"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "w-0"},
                    "spec": {"nodeName": "smc-18", "containers": []},
                    "status": {"hostIP": "10.0.1.18"},
                },
                {
                    "metadata": {"name": "w-1"},
                    "spec": {"nodeName": "smc-19", "containers": []},
                    "status": {},
                },
            ]
        if kind == "nodes":
            return [
                {
                    "metadata": {"name": "smc-19"},
                    "status": {"addresses": [{"type": "Hostname", "address": "smc-19.lab.local"}]},
                }
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_host_queries: list[str] = []
    seen_per_node_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        is_per_node = "by (nodename)" in promql or "by (nodename, device)" in promql
        if not is_per_node:
            if "node_" in promql or "ipmi_" in promql or "kepler_" in promql:
                seen_host_queries.append(promql)
            # Simulate host_queries returning empty (e.g., partial-IP host_inst_sel guard prevented partial sum)
            return []
        seen_per_node_queries.append(promql)
        if "node_cpu_seconds_total" in promql:
            return [
                {"metric": {"nodename": "smc-18"}, "values": [[1000, "40.0"]]},
                {"metric": {"instance": "10.0.1.18:9100"}, "values": [[1000, "40.0"]]},
                {"metric": {"nodename": "smc-19.lab.local"}, "values": [[1000, "80.0"]]},
            ]
        if "node_memory_MemTotal_bytes" in promql:
            return [
                {"metric": {"instance": "10.0.1.18:9100"}, "values": [[1000, "1000.0"]]},
                {"metric": {"nodename": "smc-19.lab.local"}, "values": [[1000, "2000.0"]]},
            ]
        if "node_memory_MemAvailable_bytes" in promql:
            return [
                {"metric": {"instance": "10.0.1.18:9100"}, "values": [[1000, "400.0"]]},
                {"metric": {"nodename": "smc-19.lab.local"}, "values": [[1000, "1100.0"]]},
            ]
        if "node_disk_read_bytes_total" in promql:
            return [
                {"metric": {"nodename": "smc-18"}, "values": [[1000, "100.0"]]},
                {"metric": {"nodename": "smc-19"}, "values": [[1000, "200.0"]]},
            ]
        if "node_network_receive_bytes_total" in promql and "by (nodename)" in promql:
            return [
                {"metric": {"instance": "10.0.1.18:9100"}, "values": [[1000, "500.0"]]},
                {"metric": {"nodename": "smc-19"}, "values": [[1000, "700.0"]]},
            ]
        if "node_hwmon_power_average_watt" in promql:
            return [
                {"metric": {"nodename": "smc-18"}, "values": [[1000, "300.0"]]},
                {"metric": {"nodename": "smc-19"}, "values": [[1000, "450.0"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)
    res = await service.collect_namespace_observability(
        "c-alias",
        "ns-alias",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    assert seen_host_queries
    assert all(r"10\\.0\\.1\\.18" not in q for q in seen_host_queries)
    assert any(r"10\\.0\\.1\\.18" in q for q in seen_per_node_queries)
    assert any("kube_node_info" in q for q in seen_per_node_queries)
    # host_points fallback populated all 4 chart families cleanly without double-counting smc-18
    assert res["summary"]["host_cpu_usage_percent"]["mean"] == pytest.approx(60.0)
    assert res["summary"]["host_memory_total_bytes"]["mean"] == pytest.approx(3000.0)
    assert res["summary"]["host_memory_used_bytes"]["mean"] == pytest.approx(1500.0)
    assert res["summary"]["host_memory_usage_percent"]["mean"] == pytest.approx(50.0)
    assert res["summary"]["host_disk_read_bytes_per_second"]["mean"] == pytest.approx(300.0)
    assert res["summary"]["host_network_receive_bytes_per_second"]["mean"] == pytest.approx(1200.0)
    assert res["summary"]["host_power_watts"]["mean"] == pytest.approx(750.0)


@pytest.mark.asyncio
async def test_per_node_nic_collection_ranking_cap_and_exclusion(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["w-a", "w-b"]}),
    )

    async def fake_list_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {"metadata": {"name": "w-a"}, "spec": {"nodeName": "node-a", "containers": []}},
                {"metadata": {"name": "w-b"}, "spec": {"nodeName": "node-b", "containers": []}},
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_list_resources)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    # Build 18 physical/fabric/VLAN interfaces + virtual interfaces on node-a
    extra_devs = [f"eth{i}" for i in range(15)]
    virtual_devs = [
        "lo",
        "veth12",
        "cali123",
        "flannel.1",
        "cilium_host",
        "cni0",
        "docker0",
        "virbr0",
        "br-abc",
        "kube-ipvs0",
        "tunl0",
        "vxlan.calico",
        "genev_sys_6081",
        "wg0",
    ]

    async def fake_range(_client, promql, _start, _end, _step):
        if "by (nodename, device)" in promql:
            is_rx = "node_network_receive_bytes_total" in promql
            rows = []
            # node-a has ib0 (highest), eno1.100 (VLAN), mlx5_0, plus 15 ethX + virtual devices
            rows.append(
                {
                    "metric": {"nodename": "node-a", "device": "ib0"},
                    "values": [[1000, "2000.0" if is_rx else "1000.0"], [1005, "4000.0" if is_rx else "2000.0"]],
                }
            )
            # Duplicate IP alias for ib0 on node-a must not double-count
            rows.append(
                {
                    "metric": {"node": "node-a", "device": "eno1.100"},
                    "values": [[1000, "500.0" if is_rx else "250.0"], [1005, "700.0" if is_rx else "350.0"]],
                }
            )
            rows.append(
                {
                    "metric": {"nodename": "node-a", "device": "mlx5_0"},
                    "values": [[1000, "300.0" if is_rx else "150.0"], [1005, "300.0" if is_rx else "150.0"]],
                }
            )
            for idx, dev in enumerate(extra_devs):
                val = str(100.0 + idx)
                rows.append({"metric": {"nodename": "node-a", "device": dev}, "values": [[1000, val], [1005, val]]})
            for vdev in virtual_devs:
                rows.append({"metric": {"nodename": "node-a", "device": vdev}, "values": [[1000, "999999.0"]]})
            # node-b has ib0 + ens1f0
            rows.append(
                {
                    "metric": {"nodename": "node-b", "device": "ib0"},
                    "values": [[1000, "1000.0" if is_rx else "500.0"], [1005, "1500.0" if is_rx else "750.0"]],
                }
            )
            rows.append(
                {
                    "metric": {"nodename": "node-b", "device": "ens1f0"},
                    "values": [[1000, "200.0" if is_rx else "100.0"], [1005, "200.0" if is_rx else "100.0"]],
                }
            )
            return rows
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)
    res = await service.collect_namespace_observability(
        "c-nic",
        "ns-nic",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    assert res["availability"]["metrics"]["per_node.network_interfaces"] == "available"
    node_a, node_b = res["per_node"]
    # node-a capped at 16 NICs, top ranked first, zero virtual devices
    assert len(node_a["network_interfaces"]) == 16
    assert [n["device"] for n in node_a["network_interfaces"][:3]] == ["ib0", "eno1.100", "mlx5_0"]
    assert all(n["device"] not in set(virtual_devs) for n in node_a["network_interfaces"])
    assert node_a["network_interfaces"][0]["rx_bytes_per_second"] == {"mean": 3000.0, "max": 4000.0}
    assert node_a["network_interfaces"][0]["tx_bytes_per_second"] == {"mean": 1500.0, "max": 2000.0}
    assert [n["device"] for n in node_b["network_interfaces"]] == ["ib0", "ens1f0"]

    # per_node_series attaches network_interfaces map
    assert res["per_node_series"]["node-a"][0]["network_interfaces"]["ib0"] == {"rx": 2000.0, "tx": 1000.0}
    assert res["per_node_series"]["node-a"][0]["network_interfaces"]["eno1.100"] == {"rx": 500.0, "tx": 250.0}

    # Cluster-aggregate series sums across nodes per (device, timestamp) and caps at 16
    assert len(res["series"]) == 2
    assert res["series"][0]["network_interfaces"]["ib0"] == {"rx": 3000.0, "tx": 1500.0}
    assert res["series"][1]["network_interfaces"]["ib0"] == {"rx": 5500.0, "tx": 2750.0}
    assert res["series"][0]["network_interfaces"]["eno1.100"] == {"rx": 500.0, "tx": 250.0}
    assert res["series"][0]["network_interfaces"]["ens1f0"] == {"rx": 200.0, "tx": 100.0}
    assert len(res["series"][0]["network_interfaces"]) <= 16


def test_k8s_quantity_parsing_and_profile_resource_matching():
    from llm_d_lens.hardware.models import HardwareProfile

    # CPU cores
    assert service._parse_k8s_cpu_cores("500m") == 0.5
    assert service._parse_k8s_cpu_cores("4") == 4
    assert service._parse_k8s_cpu_cores("1500m") == 1.5
    assert service._parse_k8s_cpu_cores("1e3m") == 1
    assert service._parse_k8s_cpu_cores("250000000n") == 0.25
    assert service._parse_k8s_cpu_cores("500000u") == 0.5
    assert service._parse_k8s_cpu_cores(4) == 4
    assert service._parse_k8s_cpu_cores("1.25") == 1.25

    # Memory bytes
    assert service._parse_k8s_memory_bytes("16Gi") == 16 * 1024**3
    assert service._parse_k8s_memory_bytes("64G") == 64 * 10**9
    assert service._parse_k8s_memory_bytes("512Mi") == 512 * 1024**2
    assert service._parse_k8s_memory_bytes("1024Ki") == 1024**2
    assert service._parse_k8s_memory_bytes("68719476736") == 68719476736
    assert service._parse_k8s_memory_bytes("1e6") == 1_000_000

    # Device counts
    assert service._parse_k8s_device_count("2") == 2
    assert service._parse_k8s_device_count(4) == 4
    assert service._parse_k8s_device_count("0") == 0

    # Invalid / negative / non-finite / bool / oversized inputs
    for bad in (
        None,
        True,
        False,
        "",
        "   ",
        "-5",
        "-500m",
        "NaN",
        "Inf",
        "-Inf",
        "not-a-qty",
        {"raw": "1"},
        "1" * 65,
    ):
        assert service._parse_k8s_quantity(bad) is None
        assert service._parse_k8s_cpu_cores(bad) is None
        assert service._parse_k8s_memory_bytes(bad) is None
        assert service._parse_k8s_device_count(bad) is None

    # Control-char / ANSI CSI hygiene on node spec strings
    assert service._sanitize_k8s_spec_str("\x1b[31mUbuntu\x1b[0m\t24.04\r\nLTS\x00\x7f\x85") == "Ubuntu 24.04 LTS"
    assert service._sanitize_k8s_spec_str("\x1b[31m\x00\n\t\x1b[0m") is None

    # Profile-driven extended resource matching (non-NVIDIA, prefix + monitor suffix exclusion)
    custom_profile = HardwareProfile.from_dict(
        {
            "id": "acme-npu",
            "display_name": "Acme NPU",
            "vendor": "acme",
            "request_model": "extended-resource",
            "resource_prefixes": ["acme.example/npu"],
            "monitor_resource_suffixes": ["monitoring"],
            "deployment": {
                "overlay_root": "guides/{guide}",
                "arch": "npu",
                "resource_name": "acme.example/npu",
                "modes": {"plugin": {"request_model": "extended-resource", "resource_names": ["acme.example/npu"]}},
            },
        }
    )
    assert service._profile_matches_resource_key(custom_profile, "acme.example/npu") is True
    assert service._profile_matches_resource_key(custom_profile, "acme.example/npu-mig-1g") is True
    assert service._profile_matches_resource_key(custom_profile, "acme.example/npu/shard") is True
    assert service._profile_matches_resource_key(custom_profile, "acme.example/npu_monitoring") is False
    assert service._profile_matches_resource_key(custom_profile, "acme.example/npu/monitoring") is False
    assert service._profile_matches_resource_key(custom_profile, "other.io/gpu") is False
    assert service._any_profile_matches_resource_key([custom_profile], "acme.example/npu-mig-1g") is True
    assert service._any_profile_matches_resource_key([custom_profile], "cpu") is False
    assert (
        service._profile_allocated_accelerators(
            custom_profile,
            [
                {
                    "metadata": {"name": "w-0"},
                    "spec": {
                        "containers": [
                            {
                                "resources": {
                                    "requests": {
                                        "acme.example/npu-mig-1g": "2",
                                        "acme.example/npu_monitoring": "5",
                                    }
                                }
                            }
                        ]
                    },
                }
            ],
            None,
            {},
        )
        == 2
    )


@pytest.mark.asyncio
async def test_collect_observability_node_pod_hardware_specs_isolation_and_redaction(monkeypatch):
    import json

    from llm_d_lens.hardware.models import HardwareProfile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["ms-epp-0"], "prefill": ["prefill-0"], "decode": ["decode-0"]}),
    )

    custom_npu = HardwareProfile.from_dict(
        {
            "id": "acme-npu",
            "display_name": "Acme NPU",
            "vendor": "acme",
            "request_model": "extended-resource",
            "resource_prefixes": ["acme.example/npu"],
            "monitor_resource_suffixes": ["monitoring"],
            "telemetry": {
                "provider_id": "acme_npu",
                "allocation_join": "extended-resource",
                "device_metrics": {"device_info": "acme_npu_info"},
                "device_metric_sources": {
                    "utilization": {"metric": "acme_npu_util", "unit": "percent", "output_unit": "percent"}
                },
                "label_schema": {"namespace": "ns", "pod": "pod", "node": "Hostname", "model": "npu_card"},
            },
            "deployment": {
                "overlay_root": "guides/{guide}",
                "arch": "npu",
                "resource_name": "acme.example/npu",
                "modes": {"plugin": {"request_model": "extended-resource", "resource_names": ["acme.example/npu"]}},
            },
        }
    )
    dra_xpu = HardwareProfile.from_dict(
        {
            "id": "intel-xpu",
            "display_name": "Intel GPU",
            "vendor": "intel",
            "request_model": "dra",
            "device_classes": ["gpu.intel.com"],
            "resource_prefixes": ["gpu.intel.com/"],
            "telemetry": {
                "provider_id": "intel_gpu",
                "allocation_join": "dra",
                "device_metrics": {"device_info": "hw_gpu_info"},
                "device_metric_sources": {
                    "utilization": {
                        "metric": "hw_gpu_utilization_ratio",
                        "unit": "ratio",
                        "scale": 100,
                        "output_unit": "percent",
                    }
                },
                "label_schema": {"node": "node", "pci": "pci_bdf", "name": "hw_model"},
                "allocation": {"drivers": ["gpu.intel.com"], "pci_attributes": ["pciAddress"], "node_labels": ["node"]},
            },
            "deployment": {
                "overlay_root": "guides/{guide}",
                "arch": "xpu",
                "device_class": "gpu.intel.com",
                "modes": {"dra": {"request_model": "dra", "device_class": "gpu.intel.com"}},
            },
        }
    )
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [custom_npu, dra_xpu])

    long_os_image = "Ubuntu 24.04 LTS " + ("x" * 200)

    async def fake_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {
                        "name": "prefill-0",
                        "namespace": "bench-hw",
                        "labels": {"llm-d.ai/role": "prefill"},
                        "annotations": {"secret-token": "TOP_SECRET_POD_ANN"},
                    },
                    "spec": {
                        "nodeName": "node-a",
                        "containers": [
                            {
                                "name": "modelserver",
                                "env": [{"name": "API_KEY", "value": "SECRET_ENV_VAL"}],
                                "args": ["--secret-arg=123"],
                                "command": ["/bin/sh"],
                                "resources": {
                                    "requests": {
                                        "cpu": "4",
                                        "memory": "16Gi",
                                        "acme.example/npu": "2",
                                        "acme.example/npu_monitoring": "99",
                                    },
                                    "limits": {
                                        "cpu": "8",
                                        "memory": "32Gi",
                                        "acme.example/npu": "2",
                                    },
                                },
                            },
                            {
                                "name": "sidecar",
                                "resources": {
                                    "requests": {"cpu": "500m", "memory": "512Mi"},
                                },
                            },
                        ],
                    },
                },
                {
                    "metadata": {"name": "decode-0", "uid": "uid-dec-0", "namespace": "bench-hw"},
                    "spec": {
                        "nodeName": "node-b",
                        "containers": [
                            {
                                "name": "modelserver",
                                "resources": {"requests": {"cpu": "2", "memory": "8Gi"}},
                            }
                        ],
                    },
                },
                {
                    "metadata": {
                        "name": "ms-epp-0",
                        "namespace": "bench-hw",
                        "labels": {"llm-d.ai/role": "epp"},
                    },
                    "spec": {
                        "nodeName": "node-a",
                        "containers": [
                            {
                                "name": "epp",
                                "resources": {"requests": {"cpu": "1", "memory": "1Gi"}},
                            }
                        ],
                    },
                },
            ]
        if kind == "nodes":
            return [
                {
                    "metadata": {
                        "name": "node-a",
                        "annotations": {"node-secret": "TOP_SECRET_NODE_ANN"},
                    },
                    "status": {
                        "addresses": [{"type": "InternalIP", "address": "10.99.88.77"}],
                        "capacity": {"cpu": "64", "memory": "512Gi", "acme.example/npu-mig": "8"},
                        "allocatable": {"cpu": "62500m", "memory": "500Gi", "acme.example/npu-mig": "6"},
                        "nodeInfo": {
                            "architecture": "amd64",
                            "osImage": long_os_image,
                            "kernelVersion": "6.5.0-44-generic",
                            "kubeletVersion": "v1.31.2",
                            "containerRuntimeVersion": "containerd://1.7.13",
                        },
                    },
                },
                {
                    "metadata": {
                        "name": "node-b",
                        "labels": {"kubernetes.io/arch": "arm64"},
                    },
                    "status": {
                        "addresses": [{"type": "InternalIP", "address": "10.99.88.78"}],
                        "capacity": {"cpu": "32", "memory": "256G"},
                        "allocatable": {"cpu": "31", "memory": "250G"},
                        "nodeInfo": {
                            "osImage": "Debian GNU/Linux 12",
                            "kernelVersion": "6.1.0",
                            "kubeletVersion": "v1.31.2",
                            "containerRuntimeVersion": "cri-o://1.30.0",
                        },
                    },
                },
            ]
        if kind == "resourceclaims.resource.k8s.io":
            return [
                {
                    "metadata": {"name": "claim-dec-0", "namespace": "bench-hw"},
                    "status": {
                        "reservedFor": [{"resource": "pods", "name": "decode-0", "uid": "uid-dec-0"}],
                        "allocation": {
                            "devices": {
                                "results": [
                                    {"driver": "gpu.intel.com", "pool": "node-b", "device": "dev-0"},
                                    {"driver": "gpu.intel.com", "pool": "node-b", "device": "dev-1"},
                                ]
                            }
                        },
                    },
                }
            ]
        if kind == "resourceslices.resource.k8s.io":
            return [
                {
                    "spec": {
                        "driver": "gpu.intel.com",
                        "nodeName": "node-b",
                        "pool": {"name": "node-b"},
                        "devices": [
                            {"name": "dev-0", "attributes": {"pciAddress": {"string": "0000:01:00.0"}}},
                            {"name": "dev-1", "attributes": {"pciAddress": {"string": "0000:02:00.0"}}},
                            {"name": "dev-2", "attributes": {"pciAddress": {"string": "0000:03:00.0"}}},
                            {"name": "dev-3", "attributes": {"pciAddress": {"string": "0000:04:00.0"}}},
                        ],
                    }
                }
            ]
        return []

    async def fake_instant(_client, promql):
        if "acme_npu_info" in promql:
            return [
                {"metric": {"ns": "bench-hw", "pod": "prefill-0", "Hostname": "node-a", "npu_card": "Acme(TM) X900"}}
            ]
        if "hw_gpu_info" in promql:
            return [
                {
                    "metric": {
                        "node": "node-b",
                        "pci_bdf": "0000:01:00.0",
                        "hw_model": "Intel(R) Arc(TM) Pro B60",
                    },
                    "value": [1000, "1"],
                },
                {
                    "metric": {
                        "node": "other-node",
                        "pci_bdf": "0000:99:00.0",
                        "hw_model": "Unrelated Leak Card",
                    },
                    "value": [1000, "1"],
                },
            ]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:request_success_total" in promql and "finished_reason" not in promql:
            return [
                {"metric": {"pod": "prefill-0"}, "values": [[1000, "2"]]},
                {"metric": {"pod": "decode-0"}, "values": [[1000, "2"]]},
                {"metric": {"pod": "ms-epp-0"}, "values": [[1000, "4"]]},
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_resources)
    monkeypatch.setattr(service, "_query", fake_instant)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-hw",
        "bench-hw",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    node_map = {n["node"]: n for n in res["per_node"]}
    node_a = node_map["node-a"]
    node_b = node_map["node-b"]

    assert node_a["cpu_capacity_cores"] == 64
    assert node_a["cpu_allocatable_cores"] == 62.5
    assert node_a["memory_capacity_bytes"] == 512 * 1024**3
    assert node_a["accelerator_capacity"] == 8
    assert node_a["accelerator_allocatable"] == 6
    assert node_a["allocated_accelerators"] == 2
    assert node_a["accelerator_model"] == "Acme X900"
    assert node_a["architecture"] == "amd64"
    assert len(node_a["os_image"]) == 160
    assert node_a["kernel_version"] == "6.5.0-44-generic"
    assert node_a["kubelet_version"] == "v1.31.2"
    assert node_a["container_runtime"] == "containerd://1.7.13"

    assert node_b["cpu_capacity_cores"] == 32
    assert node_b["cpu_allocatable_cores"] == 31
    assert node_b["memory_capacity_bytes"] == 256 * 10**9
    assert node_b["accelerator_capacity"] == 4
    assert "accelerator_allocatable" not in node_b
    assert node_b["allocated_accelerators"] == 2
    assert node_b["accelerator_model"] == "Intel Arc Pro B60"
    assert node_b["architecture"] == "arm64"
    assert "Acme X900" not in node_b["accelerator_model"]
    assert "Unrelated Leak Card" not in node_b["accelerator_model"]

    pod_map = {p["pod"]: p for p in res["per_pod"]}
    prefill = pod_map["prefill-0"]
    decode = pod_map["decode-0"]
    epp = pod_map["ms-epp-0"]

    assert prefill["allocated_accelerators"] == 2
    assert prefill["cpu_request_cores"] == 4.5
    assert prefill["cpu_limit_cores"] == 8
    assert prefill["memory_request_bytes"] == 16 * 1024**3 + 512 * 1024**2
    assert prefill["memory_limit_bytes"] == 32 * 1024**3
    assert decode["allocated_accelerators"] == 2
    assert decode["cpu_request_cores"] == 2
    assert decode["memory_request_bytes"] == 8 * 1024**3
    assert "allocated_accelerators" not in epp

    serialized = json.dumps(res)
    for forbidden in (
        "10.99.88.77",
        "10.99.88.78",
        "TOP_SECRET_POD_ANN",
        "TOP_SECRET_NODE_ANN",
        "SECRET_ENV_VAL",
        "--secret-arg",
    ):
        assert forbidden not in serialized


@pytest.mark.asyncio
async def test_per_node_accelerator_model_never_leaks_to_unlabeled_sibling_node(monkeypatch):
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": ["w-a"], "decode": ["w-b"]}),
    )

    async def fake_resources(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "w-a", "namespace": "bench-iso"},
                    "spec": {
                        "nodeName": "node-a",
                        "containers": [{"name": "c", "resources": {"requests": {"nvidia.com/gpu": "1"}}}],
                    },
                },
                {
                    "metadata": {"name": "w-b", "namespace": "bench-iso"},
                    "spec": {
                        "nodeName": "node-b",
                        "containers": [{"name": "c", "resources": {"requests": {"nvidia.com/gpu": "1"}}}],
                    },
                },
            ]
        return []

    async def fake_instant(_client, promql):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            # Unscoped sample (no Hostname/pod) + node-a-only sample: neither may leak to node-b
            return [
                {
                    "metric": {"namespace": "bench-iso", "pod": "w-a", "Hostname": "node-a", "modelName": "Card A"},
                    "value": [1000, "50"],
                },
                {
                    "metric": {"namespace": "bench-iso", "modelName": "Global Unscoped Card"},
                    "value": [1000, "50"],
                },
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_resources)
    monkeypatch.setattr(service, "_query", fake_instant)
    monkeypatch.setattr(service, "_query_range", AsyncMock(return_value=[]))

    res = await service.collect_namespace_observability(
        "c-iso",
        "bench-iso",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )
    node_map = {n["node"]: n for n in res["per_node"]}
    assert node_map["node-a"]["accelerator_model"] == "Card A"
    assert "accelerator_model" not in node_map["node-b"]


@pytest.mark.asyncio
async def test_per_pod_nixl_queries_and_summary_assembly(monkeypatch):
    """All 5 NIXL per-pod PromQL queries populate server_telemetry['per_pod'] and metric_sources."""
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": ["prefill-0"], "decode": ["decode-0", "decode-1"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "by (pod)" not in promql:
            return []
        if "vllm:nixl_bytes_transferred_sum" in promql:
            return [
                {"metric": {"pod": "decode-0"}, "values": [[1000, "10000000000.0"], [1005, "12000000000.0"]]},
                {"metric": {"pod": "decode-1"}, "values": [[1000, "5000000000.0"], [1005, "6000000000.0"]]},
            ]
        if "vllm:nixl_xfer_time_seconds_count" in promql and "vllm:nixl_xfer_time_seconds_sum" not in promql:
            return [
                {"metric": {"pod": "decode-0"}, "values": [[1000, "200.0"], [1005, "240.0"]]},
                {"metric": {"pod": "decode-1"}, "values": [[1000, "100.0"], [1005, "120.0"]]},
            ]
        if "vllm:nixl_xfer_time_seconds_sum" in promql:
            return [
                {"metric": {"pod": "decode-0"}, "values": [[1000, "2.5"], [1005, "3.1"]]},
                {"metric": {"pod": "decode-1"}, "values": [[1000, "1.8"], [1005, "2.2"]]},
            ]
        if "vllm:nixl_num_failed_transfers" in promql:
            return [
                {"metric": {"pod": "decode-0"}, "values": [[1000, "0.0"], [1005, "0.0"]]},
                {"metric": {"pod": "decode-1"}, "values": [[1000, "0.5"], [1005, "0.5"]]},
            ]
        if "vllm:nixl_num_kv_expired_reqs" in promql:
            return [
                {"metric": {"pod": "decode-0"}, "values": [[1000, "0.0"], [1005, "0.0"]]},
                {"metric": {"pod": "decode-1"}, "values": [[1000, "0.2"], [1005, "0.4"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-nixl",
        "ns-nixl",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    # Verify all 5 per-pod PromQL queries were issued with by (pod) and zero-count guard on mean latency
    assert any("vllm:nixl_bytes_transferred_sum" in q and "by (pod)" in q for q in seen_queries)
    assert any("vllm:nixl_xfer_time_seconds_count" in q and "by (pod)" in q and "_sum" not in q for q in seen_queries)
    assert any(
        "vllm:nixl_xfer_time_seconds_sum" in q and "by (pod)" in q and "by (pod) > 0)" in q for q in seen_queries
    )
    assert any("vllm:nixl_num_failed_transfers" in q and "by (pod)" in q for q in seen_queries)
    assert any("vllm:nixl_num_kv_expired_reqs" in q and "by (pod)" in q for q in seen_queries)

    pod_map = {p["pod"]: p for p in res["per_pod"]}
    d0 = pod_map["decode-0"]
    d1 = pod_map["decode-1"]

    # Unclamped unbounded metrics preserved
    assert d0["nixl_transfer_bytes_per_second"]["mean"] == pytest.approx(11e9)
    assert d0["nixl_transfer_bytes_per_second"]["max"] == pytest.approx(12e9)
    assert d0["nixl_transfer_rate_rps"]["mean"] == pytest.approx(220.0)
    assert d0["nixl_transfer_latency_mean_ms"]["mean"] == pytest.approx(2.8)
    assert d0["nixl_failed_transfer_rate_rps"]["mean"] == pytest.approx(0.0)
    assert d0["nixl_expired_request_rate_rps"]["mean"] == pytest.approx(0.0)

    assert d1["nixl_transfer_bytes_per_second"]["mean"] == pytest.approx(5.5e9)
    assert d1["nixl_failed_transfer_rate_rps"]["mean"] == pytest.approx(0.5)
    assert d1["nixl_expired_request_rate_rps"]["mean"] == pytest.approx(0.3)
    for k in (
        "per_pod.nixl_transfer_bytes_per_second",
        "per_pod.nixl_transfer_rate_rps",
        "per_pod.nixl_transfer_latency_mean_ms",
        "per_pod.nixl_failed_transfer_rate_rps",
        "per_pod.nixl_expired_request_rate_rps",
    ):
        assert res["availability"]["metrics"].get(k) == "available"


@pytest.mark.asyncio
async def test_prometheus_only_observability_and_allow_k8s_api_zero_k8s_calls_and_cache_isolation(monkeypatch):
    service._components_cache.clear()
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-prom-only", "c-prom-only"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )

    k8s_calls: list[str] = []

    async def fail_list_resources(kind, **_kwargs):
        k8s_calls.append(kind)
        raise AssertionError(f"list_resources({kind}) must not be called in Prometheus-only mode")

    async def fail_discover_epp(*_args, **_kwargs):
        k8s_calls.append("epp_svc")
        raise AssertionError("_discover_epp_service must not be called in Prometheus-only mode")

    def prom_handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("query", "")
        if q == 'kube_pod_labels{namespace="ns-prom-only"}':
            rows = [
                {"metric": {"pod": "alpha-0", "label_llm_d_ai_role": "prefill"}, "value": [1, "1"]},
                {"metric": {"pod": "beta-0", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]},
                {"metric": {"pod": "gamma-gw-0", "label_llm_d_ai_role": "epp"}, "value": [1, "1"]},
                {"metric": {"pod": "llm-d-lens-sim-job", "label_llm_d_ai_role": "prefill"}, "value": [1, "1"]},
            ]
        elif q == 'vllm:num_requests_running{namespace="ns-prom-only"}':
            rows = [
                {"metric": {"pod": "alpha-0"}, "value": [1, "1"]},
                {"metric": {"pod": "beta-0"}, "value": [1, "2"]},
            ]
        else:
            rows = []
        return httpx.Response(200, json={"status": "success", "data": {"result": rows}})

    monkeypatch.setattr(service, "list_resources", fail_list_resources)
    monkeypatch.setattr(service, "_discover_epp_service", fail_discover_epp)
    monkeypatch.setattr(
        service,
        "create_prometheus_client",
        lambda endpoint, *, timeout=5.0: httpx.AsyncClient(
            transport=httpx.MockTransport(prom_handler),
            base_url=endpoint.base_url,
            timeout=timeout,
        ),
    )

    # 1. Explicit allow_k8s_api=False skips list_resources and _discover_epp_service, uses kube_pod_labels
    comps_explicit = await service._discover_components("ns-prom-only", "c-prom-only", allow_k8s_api=False)
    assert comps_explicit == {"epp": ["gamma-gw-0"], "prefill": ["alpha-0"], "decode": ["beta-0"]}
    assert k8s_calls == []

    # 2. ContextVar prometheus_only_observability() isolates cache from K8s mode
    service._components_cache.clear()

    async def k8s_resources(kind, **_kwargs):
        if kind == "pods":
            return [{"metadata": {"name": "k8s-decode-0", "labels": {"llm-d.ai/role": "decode"}}}]
        return []

    monkeypatch.setattr(service, "list_resources", k8s_resources)
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(return_value={"name": "k8s-epp"}))
    comps_k8s = await service._discover_components("ns-prom-only", "c-prom-only")
    assert comps_k8s == {"epp": ["k8s-epp"], "prefill": [], "decode": ["k8s-decode-0"]}

    monkeypatch.setattr(service, "list_resources", fail_list_resources)
    monkeypatch.setattr(service, "_discover_epp_service", fail_discover_epp)
    with service.prometheus_only_observability():
        comps_prom = await service._discover_components("ns-prom-only", "c-prom-only")
        assert comps_prom == {"epp": ["gamma-gw-0"], "prefill": ["alpha-0"], "decode": ["beta-0"]}

        monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))
        monkeypatch.setattr(service, "_query_range", AsyncMock(return_value=[]))
        res_ns = await service.collect_namespace_observability(
            "c-prom-only",
            "ns-prom-only",
            "1970-01-01T00:16:40Z",
            "1970-01-01T00:17:00Z",
        )
        assert res_ns["status"] == "empty"

    res_bench = await service.collect_benchmark_observability(
        "exec-prom-only",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res_bench["status"] == "empty"
    assert k8s_calls == []


def test_profile_matches_resource_key_ksm_normalized_and_suffix_exclusion():
    from llm_d_lens.hardware.models import HardwareProfile
    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    xpu_prof = get_profile("intel-xpu")
    custom_prof = HardwareProfile.from_dict(
        {
            "id": "acme-npu",
            "display_name": "Acme NPU",
            "vendor": "acme",
            "request_model": "extended-resource",
            "resource_prefixes": ["acme.example/npu"],
            "monitor_resource_suffixes": ["monitoring"],
            "deployment": {
                "overlay_root": "guides/{guide}",
                "arch": "npu",
                "resource_name": "acme.example/npu",
                "modes": {"plugin": {"request_model": "extended-resource", "resource_names": ["acme.example/npu"]}},
            },
        }
    )

    assert service._profile_matches_resource_key(nvidia_prof, "nvidia_com_gpu") is True
    assert service._profile_matches_resource_key(nvidia_prof, "nvidia.com/gpu") is True
    assert service._profile_matches_resource_key(nvidia_prof, "cpu") is False

    assert service._profile_matches_resource_key(xpu_prof, "gpu_intel_com_i915") is True
    assert service._profile_matches_resource_key(xpu_prof, "gpu_intel_com_xe") is True
    assert service._profile_matches_resource_key(xpu_prof, "gpu_intel_com_monitoring") is False
    assert service._profile_matches_resource_key(xpu_prof, "gpu.intel.com/monitoring") is False

    assert service._profile_matches_resource_key(custom_prof, "acme_example_npu_mig") is True
    assert service._profile_matches_resource_key(custom_prof, "acme_example_npu_monitoring") is False


@pytest.mark.asyncio
async def test_source_b_physical_device_dedup_xpu_tiles_nvidia_uuid_and_clamping(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))

    xpu_prof = get_profile("intel-xpu")
    nvidia_prof = get_profile("nvidia")

    # 1. Intel XPU multi-tile dedup + label-only retention + <=0/NaN exclusion + other-node exclusion
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    async def fake_xpu_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "w-xpu", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "w-xpu", "node": "xpu-node-1"}, "value": [1, "1"]}]
        if promql == "hw_gpu_info":
            return [
                {"metric": {"node": "xpu-node-1", "pci_bdf": "0000:01:00.0", "com_intel_subdevice_id": "0"}},
                {"metric": {"node": "xpu-node-1", "pci_bdf": "0000:01:00.0", "com_intel_subdevice_id": "1"}},
                {
                    "metric": {"node": "xpu-node-1", "pci_bdf": "0000:01:00.0", "com_intel_subdevice_id": "0"},
                    "value": [1000, "1"],
                },
                {"metric": {"node": "xpu-node-1", "pci_bdf": "0000:02:00.0"}, "value": [1000, "0"]},
                {"metric": {"node": "xpu-node-1", "pci_bdf": "0000:03:00.0"}, "value": [1000, "NaN"]},
                {"metric": {"node": "unrelated-node", "pci_bdf": "0000:99:00.0"}, "value": [1000, "1"]},
            ]
        return []

    async def fake_xpu_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "w-xpu"}, "values": [[1000, "1"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_xpu_query)
    monkeypatch.setattr(service, "_query_range", fake_xpu_range)

    with service.prometheus_only_observability():
        res_xpu = await service.collect_namespace_observability(
            "c-xpu",
            "ns-xpu",
            "1970-01-01T00:16:40Z",
            "1970-01-01T00:17:00Z",
        )
    assert len(res_xpu["per_node"]) == 1
    assert res_xpu["per_node"][0]["accelerator_capacity"] == 1
    assert res_xpu["per_node"][0]["accelerator_allocatable"] == 1

    # 2. NVIDIA UUID dedup + clamping when allocated_accelerators > Source B count
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [nvidia_prof])

    async def fake_nv_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "w-nv", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "w-nv", "node": "nv-node-1"}, "value": [1, "1"]}]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {
                    "metric": {"pod": "w-nv", "container": "vllm", "resource": "nvidia_com_gpu"},
                    "value": [1000, "3"],
                }
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [
                {"metric": {"Hostname": "nv-node-1", "gpu": "0", "UUID": "GPU-111"}, "value": [1000, "0"]},
                {"metric": {"Hostname": "nv-node-1", "gpu": "1", "UUID": "GPU-222"}, "value": [1000, "45"]},
                {
                    "metric": {"Hostname": "nv-node-1", "gpu": "0", "UUID": "GPU-111", "job": "dup"},
                    "value": [1000, "0"],
                },
            ]
        return []

    async def fake_nv_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "w-nv"}, "values": [[1000, "1"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_nv_query)
    monkeypatch.setattr(service, "_query_range", fake_nv_range)

    res_nv = await service.collect_namespace_observability(
        "c-nv",
        "ns-nv",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    node_nv = res_nv["per_node"][0]
    assert node_nv["allocated_accelerators"] == 3
    assert node_nv["accelerator_capacity"] == 3
    assert node_nv["accelerator_allocatable"] == 3


@pytest.mark.asyncio
async def test_prometheus_only_missing_ksm_node_pod_host_fallbacks_and_ha_dedup(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [get_profile("nvidia")])

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "w-0", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]}]
        if "group by (pod, node) (container_cpu_usage_seconds_total" in promql:
            return [{"metric": {"pod": "w-0", "node": "worker-1"}, "value": [1000, "1"]}]
        if "container_spec_cpu_quota" in promql:
            return [{"metric": {"pod": "w-0", "container": "vllm"}, "value": [1000, "4.0"]}]
        if "container_spec_memory_limit_bytes" in promql:
            return [{"metric": {"pod": "w-0", "container": "vllm"}, "value": [1000, str(16 * 1024**3)]}]
        if "kube_pod_status_phase" in promql:
            return [
                {"metric": {"pod": "w-0", "phase": "Pending"}, "value": [900, "0"]},
                {"metric": {"pod": "w-0", "phase": "Running"}, "value": [1000, "1"]},
            ]
        if "kube_pod_container_status_restarts_total" in promql:
            return [
                {"metric": {"pod": "w-0", "container": "vllm", "replica": "a"}, "value": [1000, "2"]},
                {"metric": {"pod": "w-0", "container": "vllm", "replica": "b"}, "value": [1000, "2"]},
                {"metric": {"pod": "w-0", "container": "sidecar"}, "value": [1000, "1"]},
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="ns-fb"' in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-fb",
                        "pod": "w-0",
                        "Hostname": "worker-1.prod.internal",
                        "UUID": "GPU-A",
                        "modelName": "NVIDIA L40S",
                    },
                    "value": [1000, "55"],
                },
                {
                    "metric": {
                        "namespace": "ns-fb",
                        "pod": "w-0",
                        "Hostname": "worker-1.prod.internal",
                        "UUID": "GPU-B",
                        "modelName": "NVIDIA L40S",
                    },
                    "value": [1000, "65"],
                },
            ]
        if promql == "node_uname_info":
            return [
                {
                    "metric": {
                        "nodename": "worker-1.prod.internal",
                        "instance": "10.1.2.3:9100",
                        "release": "6.8.0-generic",
                        "machine": "x86_64",
                    },
                    "value": [1000, "1"],
                }
            ]
        if "kube_node_info" in promql and "node_cpu_seconds_total" not in promql:
            return [
                {
                    "metric": {
                        "node": "worker-1",
                        "internal_ip": "10.1.2.3",
                        "os_image": "Ubuntu 24.04 LTS",
                        "kubelet_version": "v1.31.1",
                        "container_runtime_version": "containerd://1.7.20",
                    },
                    "value": [1000, "1"],
                }
            ]
        if "count by (node) (node_cpu_seconds_total" in promql:
            return [
                {"metric": {"nodename": "worker-1.prod.internal", "replica": "a"}, "value": [1000, "64"]},
                {"metric": {"nodename": "worker-1.prod.internal", "replica": "b"}, "value": [1000, "64"]},
            ]
        if promql == "machine_memory_bytes":
            return [{"metric": {"instance": "10.1.2.3:10250"}, "value": [1000, str(256 * 1024**3)]}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "w-0"}, "values": [[1000, "1"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-fb",
        "ns-fb",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )

    assert res["nodes"] == ["worker-1"]
    pod_w0 = res["per_pod"][0]
    assert pod_w0["namespace"] == "ns-fb"
    assert pod_w0["phase"] == "Running"
    assert pod_w0["restarts"] == 3
    assert pod_w0["cpu_limit_cores"] == 4
    assert pod_w0["memory_limit_bytes"] == 16 * 1024**3
    assert pod_w0["allocated_accelerators"] == 2

    node_w1 = res["per_node"][0]
    assert node_w1["cpu_capacity_cores"] == 64
    assert node_w1["cpu_allocatable_cores"] == 64
    assert node_w1["memory_capacity_bytes"] == 256 * 1024**3
    assert node_w1["architecture"] == "amd64"
    assert node_w1["os_image"] == "Ubuntu 24.04 LTS"
    assert node_w1["kernel_version"] == "6.8.0-generic"
    assert node_w1["kubelet_version"] == "v1.31.1"
    assert node_w1["container_runtime"] == "containerd://1.7.20"
    assert node_w1["accelerator_model"] == "NVIDIA L40S"


@pytest.mark.asyncio
async def test_prometheus_only_historical_window_recovery_dra_labels_and_cache_config_underscore(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [get_profile("intel-xpu")])
    # Instant queries return empty (pods deleted after benchmark ended)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    async def hist_range(_client, promql, _start, _end, _step):
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "svc-a-0", "node": "xpu-h1"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "svc-b-0", "node": "xpu-h1"}, "values": [[1000, "1"]]},
            ]
        if "kube_pod_labels" in promql:
            return [
                {"metric": {"pod": "svc-a-0", "label_llm_d_ai_role": "prefill"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "svc-b-0", "label_llm_d_ai_role": "decode"}, "values": [[1000, "1"]]},
            ]
        if "kube_node_labels" in promql:
            return [
                {
                    "metric": {
                        "node": "xpu-h1",
                        "label_intel_feature_node_kubernetes_io_gpu": "true",
                        "label_intel_feature_node_kubernetes_io_gpu_product": "Intel(R) Arc(TM) Pro B60",
                    },
                    "values": [[1000, "1"]],
                }
            ]
        if "kube_node_status_capacity" in promql:
            return [
                {
                    "metric": {"node": "xpu-h1", "resource": "gpu_intel_com_i915", "replica": "1"},
                    "values": [[1000, "4"]],
                },
                {
                    "metric": {"node": "xpu-h1", "resource": "gpu_intel_com_i915", "replica": "2"},
                    "values": [[1000, "4"]],
                },
            ]
        if "vllm:num_requests_running" in promql:
            return [
                {"metric": {"pod": "svc-a-0"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "svc-b-0"}, "values": [[1000, "2"]]},
            ]
        if "vllm_cache_config_info" in promql:
            return [
                {
                    "metric": {
                        "pod": "svc-b-0",
                        "engine": "0",
                        "num_gpu_blocks": "200",
                        "block_size": "16",
                        "gpu_memory_utilization": "0.9",
                        "kv_cache_metrics_enabled": "true",
                        "kv_cache_metrics_sample": "0.1",
                    },
                    "values": [[1000, "1"]],
                }
            ]
        if "rate(vllm:kv_block_idle_before_evict_seconds_count" in promql:
            return [{"values": [[1000, "6.0"]]}]
        if "increase(vllm:kv_block_idle_before_evict_seconds_count" in promql:
            return [{"values": [[1000, "5.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", hist_range)

    res = await service.collect_namespace_observability(
        "c-hist",
        "ns-hist-prom",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )

    assert res["topology_mode"] == "disaggregated"
    assert res["nodes"] == ["xpu-h1"]
    assert res["hardware_profiles"][0]["id"] == "intel-xpu"
    assert res["hardware_profiles"][0]["models"] == ["Intel Arc Pro B60"]
    assert res["per_node"][0]["accelerator_capacity"] == 4
    assert res["per_node"][0]["accelerator_model"] == "Intel Arc Pro B60"

    cfg = res["cache_config"]
    assert cfg["hbm_capacity_tokens"] == 3200
    assert cfg["num_gpu_blocks"] == 200
    assert cfg["block_size"] == 16
    assert cfg["gpu_memory_utilization"] == 0.9
    assert cfg["kv_cache_metrics_enabled"] is True
    assert cfg["kv_cache_metrics_sample"] == 0.1
    assert res["summary"]["kv_blocks_evicted_per_minute"]["mean"] == pytest.approx(60.0)
    assert res["derived"]["kv_blocks_evicted_total"] == 50


@pytest.mark.asyncio
async def test_discover_prometheus_live_profiles_and_consumer_pci_allocations():
    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    xpu_prof = get_profile("intel-xpu")

    seen_queries: list[str] = []

    async def fake_query(_client, promql):
        seen_queries.append(promql)
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            assert "namespace=~" in promql or 'namespace="ns-1"' in promql
            return [{"metric": {"namespace": "ns-1", "pod": "nv-w-0", "Hostname": "n-1"}, "value": [1, "50"]}]
        if "hw_gpu_utilization_ratio" in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-1",
                        "pod": "xpu-w-0",
                        "node": "n-2",
                        "pci_bdf": "0000:01:00.0",
                        "com_intel_subdevice_id": "0",
                    },
                    "value": [1, "0.4"],
                },
                {
                    "metric": {
                        "namespace": "ns-1",
                        "pod": "xpu-w-0",
                        "node": "n-2",
                        "pci_bdf": "0000:01:00.0",
                        "com_intel_subdevice_id": "1",
                    },
                    "value": [1, "0.6"],
                },
                {
                    "metric": {
                        "namespace": "ns-1",
                        "pod": "xpu-w-0",
                        "node": "n-2",
                        "pci_bdf": "0000:02:00.0",
                    },
                    "value": [1, "0.5"],
                },
                # Shared PCI between two serving pods must be excluded
                {
                    "metric": {
                        "namespace": "ns-1",
                        "pod": "xpu-w-1",
                        "node": "n-2",
                        "pci_bdf": "0000:02:00.0",
                    },
                    "value": [1, "0.5"],
                },
                # Exporter-namespace row must be excluded
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpu-w-0",
                        "node": "n-2",
                        "pci_bdf": "0000:03:00.0",
                    },
                    "value": [1, "0.5"],
                },
            ]
        return []

    async with httpx.AsyncClient() as client:
        selected, allocs = await service._discover_prometheus_live_profiles(
            client,
            ["ns-1", "ns-2"],
            {"nv-w-0", "xpu-w-0", "xpu-w-1"},
            [nvidia_prof, xpu_prof],
            query_fn=fake_query,
        )

    assert all("{" in q for q in seen_queries)
    assert {p.id for p in selected} == {"nvidia", "intel-xpu"}
    assert "intel-xpu" in allocs
    _prof, xpu_allocs = allocs["intel-xpu"]
    assert xpu_allocs == {("n-2", "0000:01:00.0"): {"pod": "xpu-w-0", "since": 0.0}}


@pytest.mark.asyncio
async def test_prometheus_only_consumer_attributed_pci_end_to_end_and_device_info_precedence(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [get_profile("intel-xpu")])

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "xpu-dec-0", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "xpu-dec-0", "node": "xpu-n1"}, "value": [1, "1"]}]
        if promql == "hw_gpu_info":
            # device_info reports 2 cards; utilization only has 1 allocated card -> device_info wins for capacity
            return [
                {"metric": {"node": "xpu-n1", "pci_bdf": "0000:01:00.0", "hw_model": "Intel(R) Arc(TM) Pro B60"}},
                {"metric": {"node": "xpu-n1", "pci_bdf": "0000:02:00.0", "hw_model": "Intel(R) Arc(TM) Pro B60"}},
            ]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-pci"' in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-pci",
                        "pod": "xpu-dec-0",
                        "node": "xpu-n1.prod.internal",
                        "pci_bdf": "0000:01:00.0",
                    },
                    "value": [1000, "0.4"],
                }
            ]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "xpu-dec-0"}, "values": [[1000, "1"]]}]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-pci"' not in promql:
            return [
                {
                    "metric": {"node": "xpu-n1.prod.internal", "pci_bdf": "0000:01:00.0", "hw_gpu_task": "compute-all"},
                    "values": [[1000, "0.4"]],
                }
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-pci",
        "ns-pci",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )

    assert res["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(40.0)
    assert res["per_pod"][0]["allocated_accelerators"] == 1
    assert res["per_pod"][0]["gpu_utilization_percent"]["mean"] == pytest.approx(40.0)
    node_n1 = res["per_node"][0]
    assert node_n1["allocated_accelerators"] == 1
    assert node_n1["accelerator_capacity"] == 2
    assert node_n1["accelerator_model"] == "Intel Arc Pro B60"
    assert res["device_telemetry"]["scope"] == "allocated-device"


@pytest.mark.asyncio
async def test_discover_prometheus_live_profiles_ksm_and_node_labels_unattributed_pci():
    import httpx

    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    nv_prof = get_profile("nvidia")
    seen_queries: list[str] = []

    async def fake_query_ksm(_client, promql):
        seen_queries.append(promql)
        if promql.startswith("kube_pod_container_resource_limits"):
            return [
                {
                    "metric": {"namespace": "ns-xpu", "pod": "xpu-w-0", "resource": "gpu_intel_com_i915"},
                    "value": [1000, "1"],
                },
                {
                    "metric": {"namespace": "ns-xpu", "pod": "aiperf-job-1", "resource": "nvidia_com_gpu"},
                    "value": [1000, "1"],
                },
            ]
        # Exporter only has unattributed namespace="intel-xpumd" -> scoped probe returns []
        return []

    async with httpx.AsyncClient() as client:
        selected, allocs = await service._discover_prometheus_live_profiles(
            client,
            ["ns-xpu"],
            {"xpu-w-0"},
            [nv_prof, xpu_prof],
            query_fn=fake_query_ksm,
        )

    assert [p.id for p in selected] == ["intel-xpu"]
    assert selected[0].telemetry.allocation_join == "dra"
    assert allocs == {}

    seen_queries.clear()

    async def fake_query_node_labels(_client, promql):
        seen_queries.append(promql)
        if promql.startswith("kube_pod_info"):
            return [{"metric": {"pod": "xpu-w-0", "node": "node-xpu-1"}, "value": [1, "1"]}]
        if promql.startswith("kube_node_labels"):
            return [
                {
                    "metric": {"node": "node-xpu-1", "label_intel_feature_node_kubernetes_io_gpu": "true"},
                    "value": [1, "1"],
                }
            ]
        return []

    async with httpx.AsyncClient() as client:
        selected_lbl, allocs_lbl = await service._discover_prometheus_live_profiles(
            client,
            ["ns-xpu"],
            {"xpu-w-0"},
            [nv_prof, xpu_prof],
            query_fn=fake_query_node_labels,
        )

    assert any(q == 'kube_node_labels{node=~"node-xpu-1"}' for q in seen_queries)
    assert [p.id for p in selected_lbl] == ["intel-xpu"]
    assert selected_lbl[0].telemetry.allocation_join == "dra"
    assert allocs_lbl == {}


@pytest.mark.asyncio
async def test_prometheus_only_review_edge_cases_cadvisor_phase_roles_and_source_b(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    # Generic fallback ONLY triggers when no profile label_schema keys exist on the series
    assert service._physical_device_id({"UUID": "GPU-abc"}, xpu_prof.telemetry.label_schema) == "gpu-abc"
    assert service._physical_device_id({"pci_bdf": "", "UUID": "GPU-abc"}, xpu_prof.telemetry.label_schema) is None

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [
                {"metric": {"pod": "pod-a", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]},
                {"metric": {"pod": "pod-b", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]},
                {"metric": {"pod": "pod-c", "label_llm_d_ai_role": "prefill"}, "value": [1, "1"]},
            ]
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "pod-a", "node": "node-a"}, "value": [1, "1"]},
                {"metric": {"pod": "pod-b", "node": "node-b"}, "value": [1, "1"]},
                {"metric": {"pod": "pod-c", "node": "node-c"}, "value": [1, "1"]},
            ]
        if "kube_pod_status_phase" in promql:
            # 0.4 must be ignored; tie at ts=1000 picks Running > Pending
            return [
                {"metric": {"pod": "pod-a", "phase": "Failed"}, "value": [1005, "0.4"]},
                {"metric": {"pod": "pod-a", "phase": "Pending"}, "value": [1000, "1.0"]},
                {"metric": {"pod": "pod-a", "phase": "Running"}, "value": [1000, "1.0"]},
                {"metric": {"pod": "pod-b", "phase": "Pending"}, "value": [1000, "1.0"]},
            ]
        if "kube_pod_container_resource_limits" in promql:
            # Only pod-a has KSM limits; pod-b should receive per-pod cAdvisor fallback
            return [
                {
                    "metric": {"pod": "pod-a", "container": "vllm", "resource": "cpu"},
                    "value": [1000, "4"],
                },
                {
                    "metric": {"pod": "pod-a", "container": "vllm", "resource": "memory"},
                    "value": [1000, str(8 * 1024**3)],
                },
            ]
        if "container_spec_cpu_quota" in promql:
            return [
                {"metric": {"pod": "pod-a", "container": "vllm"}, "value": [1000, "99"]},
                {"metric": {"pod": "pod-b", "container": "vllm"}, "value": [1000, "6"]},
            ]
        if "container_spec_memory_limit_bytes" in promql:
            return [
                {"metric": {"pod": "pod-a", "container": "vllm"}, "value": [1000, str(99 * 1024**3)]},
                {"metric": {"pod": "pod-b", "container": "vllm"}, "value": [1000, str(12 * 1024**3)]},
            ]
        if "kube_node_status_capacity" in promql:
            # Mixed cluster: node-a has KSM capacity, node-c is DRA (lacks KSM capacity)
            return [
                {"metric": {"node": "node-a", "resource": "cpu"}, "value": [1000, "32"]},
                {"metric": {"node": "node-a", "resource": "gpu_intel_com_i915"}, "value": [1000, "2"]},
            ]
        if "kube_node_labels" in promql:
            return [
                {
                    "metric": {
                        "node": "node-c",
                        "label_node_role_kubernetes_io_worker": "true",
                        "label_node_role_kubernetes_io_control_plane": "false",
                        "label_node_role_kubernetes_io_gpu": "0",
                    },
                    "value": [1, "1"],
                }
            ]
        if promql == "node_uname_info":
            return [{"metric": {"nodename": "node-c", "machine": "aarch64", "sysname": "Linux"}, "value": [1, "1"]}]
        if promql == "hw_gpu_info":
            # Only an unrelated non-serving node returned -> must trigger device_metric_sources fallback for node-c
            return [{"metric": {"node": "unrelated-node", "pci_bdf": "0000:09:00.0"}, "value": [1, "1"]}]
        if "hw_gpu_utilization_ratio" in promql:
            # Uses fallback node key Hostname and generic UUID fallback (when pci_bdf omitted)
            return [{"metric": {"Hostname": "node-c", "UUID": "GPU-XPU-C1"}, "value": [1000, "0.2"]}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        # Historical traffic on pod-a and pod-b; node-c has pod-c idle (no window traffic) -> roles from kube_node_labels
        if "vllm:num_requests_running" in promql:
            return [
                {"metric": {"pod": "pod-a", "llm_d_ai_role": "decode"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "pod-b", "llm_d_ai_role": "decode"}, "values": [[1000, "1"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-edge",
        "ns-edge",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )

    pods_map = {p["pod"]: p for p in res["per_pod"]}
    assert pods_map["pod-a"]["phase"] == "Running"
    assert pods_map["pod-a"]["cpu_limit_cores"] == 4
    assert pods_map["pod-a"]["memory_limit_bytes"] == 8 * 1024**3
    assert pods_map["pod-b"]["phase"] == "Pending"
    assert pods_map["pod-b"]["cpu_limit_cores"] == 6
    assert pods_map["pod-b"]["memory_limit_bytes"] == 12 * 1024**3

    nodes_map = {n["node"]: n for n in res["per_node"]}
    assert nodes_map["node-a"]["cpu_capacity_cores"] == 32
    assert nodes_map["node-a"]["cpu_allocatable_cores"] == 32
    assert nodes_map["node-a"]["accelerator_capacity"] == 2
    assert nodes_map["node-c"]["architecture"] == "arm64"
    assert nodes_map["node-c"]["os_image"] == "Linux"
    assert nodes_map["node-c"]["accelerator_capacity"] == 1

    # When a node has no serving worker pods (e.g. EPP-only node in all_node_names), roles fall back to kube_node_labels
    async def fake_query_epp_only(_client, promql):
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "ns-epp-0", "node": "node-epp"}, "value": [1, "1"]}]
        if "kube_node_labels" in promql:
            return [
                {
                    "metric": {
                        "node": "node-epp",
                        "label_node_role_kubernetes_io_worker": "true",
                        "label_node_role_kubernetes_io_control_plane": "false",
                        "label_node_role_kubernetes_io_gpu": "0",
                    },
                    "value": [1, "1"],
                }
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query_epp_only)
    monkeypatch.setattr(service, "_query_range", AsyncMock(return_value=[]))
    res_roles = await service.collect_namespace_observability(
        "c-roles",
        "ns-roles",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res_roles["per_node"][0]["roles"] == ["worker"]


@pytest.mark.asyncio
async def test_prometheus_only_topology_enrichment_cpu_numa_devices_and_nic_rdma_metadata(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [get_profile("intel-xpu")])

    include_topology_metrics = True
    seen_queries: list[str] = []

    async def fake_query(_client, promql):
        seen_queries.append(promql)
        if "kube_pod_labels" in promql:
            return [
                {"metric": {"pod": "pf-0", "label_llm_d_ai_role": "prefill"}, "value": [1, "1"]},
                {"metric": {"pod": "dc-0", "label_llm_d_ai_role": "decode"}, "value": [1, "1"]},
            ]
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "pf-0", "node": "topo-n1"}, "value": [1, "1"]},
                {"metric": {"pod": "dc-0", "node": "topo-n2"}, "value": [1, "1"]},
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {"metric": {"pod": "dc-0", "container": "vllm", "resource": "gpu_intel_com_i915"}, "value": [1, "2"]},
            ]
        if promql == "node_uname_info":
            return [
                {"metric": {"nodename": "topo-n1", "instance": "10.10.0.1:9100"}, "value": [1, "1"]},
                {"metric": {"nodename": "topo-n2", "instance": "10.10.0.2:9100"}, "value": [1, "1"]},
            ]
        if not include_topology_metrics:
            return []
        if promql == "hw_gpu_info":
            return [
                # topo-n1: 3 physical PCI devices across 2 domains (0000:1a and 0000:3b)
                {
                    "metric": {
                        "node": "topo-n1",
                        "pci_bdf": "0000:1a:00.0",
                        "com_intel_subdevice_id": "0",
                        "hw_model": "Accel Card Pro",
                    },
                    "value": [1000, "1"],
                },
                {
                    "metric": {
                        "node": "topo-n1",
                        "pci_bdf": "0000:1a:00.0",
                        "com_intel_subdevice_id": "1",
                        "hw_model": "Accel Card Pro",
                    },
                    "value": [1000, "1"],
                },
                {
                    "metric": {"node": "topo-n1", "pci_bdf": "0000:1a:00.1", "hw_model": "Accel Card Pro"},
                    "value": [1000, "1"],
                },
                {
                    "metric": {"node": "topo-n1", "pci_bdf": "0000:3b:00.0", "hw_model": "Accel Card Pro"},
                    "value": [1000, "1"],
                },
                # topo-n2: 4 unattributed exporter devices; KSM requests = 2 -> first 2 reconciled to allocated=True
                {"metric": {"node": "topo-n2", "pci_bdf": "0000:1a:00.0", "hw_model": "Accel Card Pro"}},
                {"metric": {"node": "topo-n2", "pci_bdf": "0000:1a:00.1", "hw_model": "Accel Card Pro"}},
                {"metric": {"node": "topo-n2", "pci_bdf": "0000:3b:00.0", "hw_model": "Accel Card Pro"}},
                {"metric": {"node": "topo-n2", "pci_bdf": "0000:3b:00.1", "hw_model": "Accel Card Pro"}},
            ]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-topo"' in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-topo",
                        "pod": "pf-0",
                        "node": "topo-n1",
                        "pci_bdf": "0000:1a:00.0",
                    },
                    "value": [1000, "0.6"],
                }
            ]
        if promql == "node_cpu_info":
            rows = []
            for pkg in ("0", "1"):
                for core in ("0", "1", "2", "3"):
                    rows.append(
                        {
                            "metric": {
                                "instance": "10.10.0.1:9100",
                                "package": pkg,
                                "core": core,
                                "model_name": "Generic Server Processor 64C",
                            },
                            "value": [1000, "1"],
                        }
                    )
            return rows
        if promql == "node_memory_numa_MemTotal_bytes or node_numa_MemTotal":
            return [
                # node="0"/"1" must be treated as NUMA index, resolved to topo-n1 via instance
                {
                    "metric": {"node": "0", "instance": "10.10.0.1:9100"},
                    "value": [1000, str(256 * 1024**3)],
                },
                {
                    "metric": {"node": "1", "instance": "10.10.0.1:9100"},
                    "value": [1000, str(256 * 1024**3)],
                },
                # Unmatched instance with node="0" must be ignored cleanly
                {
                    "metric": {"node": "0", "instance": "unrelated:9100"},
                    "value": [1000, str(128 * 1024**3)],
                },
                # Direct nodename + node_id format on topo-n2
                {
                    "metric": {"nodename": "topo-n2", "node_id": "0"},
                    "value": [1000, str(512 * 1024**3)],
                },
            ]
        if promql.startswith("node_network_speed_bytes{"):
            assert "genev.*|wg.*" in promql
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "value": [1000, "50000000000"]},
                {"metric": {"nodename": "topo-n1", "device": "roce0"}, "value": [1000, "50000000000"]},
                {"metric": {"nodename": "topo-n1", "device": "eno1"}, "value": [1000, "125000000"]},
                {"metric": {"nodename": "topo-n1", "device": "eno2"}, "value": [1000, "12500000000"]},
                {"metric": {"nodename": "topo-n1", "device": "genev_sys_6081"}, "value": [1000, "12500000000"]},
                {"metric": {"nodename": "topo-n1", "device": "eth_unknown"}, "value": [1000, "-1"]},
            ]
        if promql.startswith("node_network_mtu_bytes{"):
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "value": [1000, "9000"]},
                {"metric": {"nodename": "topo-n1", "device": "roce0"}, "value": [1000, "9000"]},
                {"metric": {"nodename": "topo-n1", "device": "eno1"}, "value": [1000, "1500"]},
            ]
        if promql.startswith("node_network_up{"):
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "value": [1000, "1"]},
                {"metric": {"nodename": "topo-n1", "device": "roce0"}, "value": [1000, "1"]},
                {"metric": {"nodename": "topo-n1", "device": "eno1"}, "value": [1000, "1"]},
                {"metric": {"nodename": "topo-n1", "device": "eno2"}, "value": [1000, "0"]},
            ]
        if promql.startswith("node_network_info{"):
            return [
                {
                    "metric": {
                        "nodename": "topo-n1",
                        "device": "mlx5_0",
                        "operstate": "up",
                        "address": "aa:bb:cc:dd:ee:ff",
                        "broadcast": "ff:ff:ff:ff:ff:ff",
                    },
                    "value": [1000, "1"],
                },
                {"metric": {"nodename": "topo-n1", "device": "roce0", "operstate": "UP"}, "value": [1000, "1"]},
                {"metric": {"nodename": "topo-n1", "device": "eno2", "operstate": "down"}, "value": [1000, "1"]},
            ]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [
                {"metric": {"pod": "pf-0"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "dc-0"}, "values": [[1000, "2"]]},
            ]
        if not include_topology_metrics:
            return []
        if "node_network_receive_bytes_total" in promql and "by (nodename, device)" in promql:
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "values": [[1000, "1000.0"]]},
                {"metric": {"nodename": "topo-n1", "device": "genev0"}, "values": [[1000, "999999.0"]]},
                {"metric": {"nodename": "topo-n1", "device": "wg0"}, "values": [[1000, "999999.0"]]},
            ]
        if "node_network_transmit_bytes_total" in promql and "by (nodename, device)" in promql:
            return [{"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "values": [[1000, "500.0"]]}]
        if "node_infiniband_port_data_received_bytes_total" in promql:
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "values": [[1000, "2000000000.0"]]},
                # Idle IB port (0 B/s) must NEVER be attached or appended
                {"metric": {"nodename": "topo-n1", "device": "mlx5_idle"}, "values": [[1000, "0.0"]]},
            ]
        if "node_infiniband_port_data_transmitted_bytes_total" in promql:
            return [
                {"metric": {"nodename": "topo-n1", "device": "mlx5_0"}, "values": [[1000, "1000000000.0"]]},
                {"metric": {"nodename": "topo-n1", "device": "mlx5_idle"}, "values": [[1000, "0.0"]]},
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    with service.prometheus_only_observability():
        res = await service.collect_namespace_observability(
            "c-topo",
            "ns-topo",
            "1970-01-01T00:16:40Z",
            "1970-01-01T00:17:00Z",
        )

    assert "0" not in res["nodes"] and "1" not in res["nodes"]
    node_map = {n["node"]: n for n in res["per_node"]}
    n1 = node_map["topo-n1"]
    n2 = node_map["topo-n2"]

    # CPU & NUMA metadata on topo-n1
    assert n1["cpu_sockets"] == 2
    assert n1["cpu_model"] == "Generic Server Processor 64C"
    assert n1["cpu_cores_per_socket"] == 4
    assert n1["numa_nodes"] == 2
    assert n1["numa_memory_bytes"] == [256 * 1024**3, 256 * 1024**3]

    # topo-n2 has NUMA node_id="0" and omits absent CPU info cleanly
    assert n2["numa_nodes"] == 1
    assert n2["numa_memory_bytes"] == [512 * 1024**3]
    assert "cpu_sockets" not in n2
    assert "cpu_model" not in n2

    # Physical devices + PCI domains + allocation reconciliation
    assert n1["devices"] == [
        {
            "device_id": "0000:1a:00.0",
            "allocated": True,
            "pci_bdf": "0000:1a:00.0",
            "pci_domain": "0000:1a",
            "pod": "pf-0",
            "role": "prefill",
            "model": "Accel Card Pro",
        },
        {
            "device_id": "0000:1a:00.1",
            "allocated": False,
            "pci_bdf": "0000:1a:00.1",
            "pci_domain": "0000:1a",
            "model": "Accel Card Pro",
        },
        {
            "device_id": "0000:3b:00.0",
            "allocated": False,
            "pci_bdf": "0000:3b:00.0",
            "pci_domain": "0000:3b",
            "model": "Accel Card Pro",
        },
    ]
    assert [d["allocated"] for d in n2["devices"]] == [True, True, False, False]
    assert [d["pci_domain"] for d in n2["devices"]] == ["0000:1a", "0000:1a", "0000:3b", "0000:3b"]

    # NICs: active IB mlx5_0 + up high-speed bypass roce0; excludes genev*, wg*, idle mlx5_idle, 1G eno1, down eno2
    n1_nics = {n["device"]: n for n in n1["network_interfaces"]}
    assert list(n1_nics) == ["mlx5_0", "roce0"]
    assert n1_nics["mlx5_0"]["rdma"] is True
    assert n1_nics["mlx5_0"]["rdma_rx_bytes_per_second"] == {"mean": 2e9, "max": 2e9}
    assert n1_nics["mlx5_0"]["rdma_tx_bytes_per_second"] == {"mean": 1e9, "max": 1e9}
    assert n1_nics["mlx5_0"]["speed_gbps"] == 400.0
    assert n1_nics["mlx5_0"]["mtu_bytes"] == 9000
    assert n1_nics["mlx5_0"]["up"] is True
    assert n1_nics["mlx5_0"]["operstate"] == "up"
    assert "address" not in n1_nics["mlx5_0"] and "broadcast" not in n1_nics["mlx5_0"]
    assert n1_nics["roce0"]["speed_gbps"] == 400.0
    assert n1_nics["roce0"]["mtu_bytes"] == 9000
    assert n1_nics["roce0"]["up"] is True
    assert n1_nics["roce0"]["operstate"] == "up"

    # Graceful omission when topology metrics are absent
    include_topology_metrics = False
    service._components_cache.clear()
    with service.prometheus_only_observability():
        res_empty = await service.collect_namespace_observability(
            "c-topo",
            "ns-topo",
            "1970-01-01T00:16:40Z",
            "1970-01-01T00:17:00Z",
        )
    for node_item in res_empty["per_node"]:
        for absent_key in (
            "cpu_sockets",
            "cpu_model",
            "cpu_cores_per_socket",
            "numa_nodes",
            "numa_memory_bytes",
            "devices",
            "network_interfaces",
        ):
            assert absent_key not in node_item


@pytest.mark.asyncio
async def test_per_pod_true_window_hit_rates_and_per_pod_series_distinct_pods(monkeypatch):
    """Verify distinct per-pod increase-based hit rates, dual vllm:/vllm_ queries, > 0 guard, and per_pod_series."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-per-pod", "c-per-pod"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(
            return_value={
                "epp": ["gw-epp-0"],
                "prefill": ["p-0", "p-1"],
                "decode": ["d-0", "d-1"],
            }
        ),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[str] = []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        # Window-wide increase queries by (pod) for true summary hit rates
        if "increase(" in promql and "by (pod)" in promql:
            if "external_prefix_cache_hits_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "10"], [1005, "25"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "2"], [1005, "5"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "30"], [1005, "72"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "5"], [1005, "15"]]},
                ]
            if "external_prefix_cache_queries_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "50"], [1005, "100"]]},  # 25%
                    {"metric": {"pod": "p-1"}, "values": [[1000, "50"], [1005, "100"]]},  # 5%
                    {"metric": {"pod": "d-0"}, "values": [[1000, "50"], [1005, "100"]]},  # 72%
                    {"metric": {"pod": "d-1"}, "values": [[1000, "50"], [1005, "100"]]},  # 15%
                ]
            if "prefix_cache_hits_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "40"], [1005, "82"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "15"], [1005, "31"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "32"], [1005, "64"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "10"], [1005, "19"]]},
                ]
            if "prefix_cache_queries_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "50"], [1005, "100"]]},  # 82%
                    {"metric": {"pod": "p-1"}, "values": [[1000, "50"], [1005, "100"]]},  # 31%
                    {"metric": {"pod": "d-0"}, "values": [[1000, "50"], [1005, "100"]]},  # 64%
                    {"metric": {"pod": "d-1"}, "values": [[1000, "50"], [1005, "100"]]},  # 19%
                ]
            return []

        if "by (pod)" in promql:
            if "finished_reason" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "0.0"], [1005, "0.1"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "0.0"], [1005, "0.2"]]},
                ]
            if "vllm:request_success_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "4.0"], [1005, "6.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "1.0"], [1005, "2.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "3.0"], [1005, "5.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "2.0"], [1005, "3.0"]]},
                    {"metric": {"pod": "gw-epp-0"}, "values": [[1000, "99.0"], [1005, "99.0"]]},
                    {"metric": {"pod": "llm-d-lens-sim-job-1"}, "values": [[1000, "99.0"], [1005, "99.0"]]},
                ]
            if "vllm:prompt_tokens_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "2000.0"], [1005, "2500.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "700.0"], [1005, "900.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "1500.0"], [1005, "1800.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "1000.0"], [1005, "1200.0"]]},
                ]
            if "vllm:generation_tokens_total" in promql:
                return [
                    {"metric": {"pod": "d-0"}, "values": [[1000, "240.0"], [1005, "300.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "110.0"], [1005, "140.0"]]},
                ]
            if "vllm:num_requests_running" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "3"], [1005, "5"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "8"], [1005, "10"]]},
                ]
            if "vllm:num_requests_waiting" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "1"], [1005, "2"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "4"], [1005, "6"]]},
                ]
            if "vllm:kv_cache_usage_perc" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "35.0"], [1005, "45.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "65.0"], [1005, "75.0"]]},
                ]
            if "external_prefix_cache_hits_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "20.0"], [1005, "30.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "4.0"], [1005, "8.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "60.0"], [1005, "80.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "10.0"], [1005, "20.0"]]},
                ]
            if "prefix_cache_hits_total" in promql:
                # Rate samples differ slightly from true window increase (testing increase override)
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "70.0"], [1005, "90.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "20.0"], [1005, "40.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "55.0"], [1005, "75.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "10.0"], [1005, "30.0"]]},
                ]
            if "container_cpu_usage_seconds_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "2.5"], [1005, "2.5"]]},
                ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_benchmark_observability(
        "exec-per-pod",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )

    # Verify per_pod_queries include > 0 denominator guard, dual vllm:/vllm_ variants, and failed_request_rate_rps
    assert any(
        "vllm:prefix_cache_queries_total" in q
        and "vllm_prefix_cache_queries_total" in q
        and "> 0)" in q
        and "by (pod)" in q
        for q in seen_queries
    )
    assert any(
        "vllm:external_prefix_cache_queries_total" in q
        and "vllm_external_prefix_cache_queries_total" in q
        and "> 0)" in q
        and "by (pod)" in q
        for q in seen_queries
    )
    assert any("finished_reason" in q and "by (pod)" in q for q in seen_queries)

    by_pod = {item["pod"]: item for item in res["per_pod"]}
    assert by_pod["p-0"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(82.0)
    assert by_pod["p-0"]["prefix_cache_hit_percent"]["min"] == pytest.approx(70.0)
    assert by_pod["p-0"]["prefix_cache_hit_percent"]["max"] == pytest.approx(90.0)
    assert by_pod["p-1"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(31.0)
    assert by_pod["d-0"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(64.0)
    assert by_pod["d-1"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(19.0)

    assert by_pod["p-0"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(25.0)
    assert by_pod["p-1"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(5.0)
    assert by_pod["d-0"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(72.0)
    assert by_pod["d-1"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(15.0)

    # Verify per_pod_series shape, flow-only keys, distinct pod values, and runner/EPP exclusion
    pps = res["per_pod_series"]
    assert len(pps) == 2
    assert [frame["timestamp"] for frame in pps] == ["1970-01-01T00:16:40Z", "1970-01-01T00:16:45Z"]
    for frame in pps:
        assert sorted(frame["pods"]) == ["d-0", "d-1", "p-0", "p-1"]
        assert "gw-epp-0" not in frame["pods"]
        assert "llm-d-lens-sim-job-1" not in frame["pods"]
        for metrics in frame["pods"].values():
            assert set(metrics).issubset(set(service.PER_POD_SERIES_FLOW_KEYS))
            assert "cpu_usage_cores" not in metrics
    assert pps[0]["pods"]["p-0"]["prefix_cache_hit_percent"] == pytest.approx(70.0)
    assert pps[0]["pods"]["p-1"]["prefix_cache_hit_percent"] == pytest.approx(20.0)
    assert pps[0]["pods"]["d-0"]["external_prefix_cache_hit_percent"] == pytest.approx(60.0)
    assert pps[0]["pods"]["d-1"]["external_prefix_cache_hit_percent"] == pytest.approx(10.0)
    assert pps[1]["pods"]["p-0"]["failed_request_rate_rps"] == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_per_pod_hit_rate_falls_back_to_vector_summary_and_flow_map_stays_per_pod(monkeypatch):
    """When increase() is empty, per_pod falls back to vector summary; FlowMapInstance stays per-pod."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-fb", "c-fb"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.9:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": ["p-0", "p-1"], "decode": ["d-0", "d-1"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    async def fake_range(_client, promql, _start, _end, _step):
        # Simulate increase() returning only p-extra (with no vector samples) and empty for others
        if "increase(" in promql:
            if "prefix_cache_hits_total" in promql and "external" not in promql:
                return [{"metric": {"pod": "p-extra"}, "values": [[1000, "45"]]}]
            if "prefix_cache_queries_total" in promql and "external" not in promql:
                return [
                    {"metric": {"pod": "p-extra"}, "values": [[1000, "100"]]},
                    {"metric": {"pod": "p-0"}, "values": [[1000, "0"]]},  # zero increase -> fallback
                ]
            return []
        if "by (pod)" in promql:
            if "vllm:request_success_total" in promql and "finished_reason" not in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "2.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "1.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "1.5"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "1.5"]]},
                ]
            if "external_prefix_cache_hits_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "12.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "6.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "70.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "22.0"]]},
                ]
            if "prefix_cache_hits_total" in promql:
                return [
                    {"metric": {"pod": "p-0"}, "values": [[1000, "82.0"]]},
                    {"metric": {"pod": "p-1"}, "values": [[1000, "31.0"]]},
                    {"metric": {"pod": "d-0"}, "values": [[1000, "64.0"]]},
                    {"metric": {"pod": "d-1"}, "values": [[1000, "19.0"]]},
                ]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)
    res = await service.collect_benchmark_observability(
        "exec-fb",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
    )
    by_pod = {item["pod"]: item for item in res["per_pod"]}
    assert by_pod["p-0"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(82.0)
    assert by_pod["p-1"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(31.0)
    assert by_pod["d-0"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(64.0)
    assert by_pod["d-1"]["prefix_cache_hit_percent"]["mean"] == pytest.approx(19.0)
    assert by_pod["d-0"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(70.0)
    assert by_pod["d-1"]["external_prefix_cache_hit_percent"]["mean"] == pytest.approx(22.0)
    # Pod with only increase() and no vector samples gets {mean, min, max} == true_hit
    assert by_pod["p-extra"]["prefix_cache_hit_percent"] == {"mean": 45.0, "min": 45.0, "max": 45.0}

    # Verify live build_flow_map keeps distinct per-pod hit rates on FlowMapInstance
    async def fake_live_query(_client, promql):
        if "external_prefix_cache_hits_total" in promql:
            if 'pod=~"p-0|p-1"' in promql:
                return [
                    {"metric": {"pod": "p-0"}, "value": [1000, "10"]},
                    {"metric": {"pod": "p-1"}, "value": [1000, "5"]},
                ]
            return [
                {"metric": {"pod": "d-0"}, "value": [1000, "68"]},
                {"metric": {"pod": "d-1"}, "value": [1000, "21"]},
            ]
        if "prefix_cache_hits_total" in promql:
            if 'pod=~"p-0|p-1"' in promql:
                return [
                    {"metric": {"pod": "p-0"}, "value": [1000, "82"]},
                    {"metric": {"pod": "p-1"}, "value": [1000, "31"]},
                ]
            return [
                {"metric": {"pod": "d-0"}, "value": [1000, "64"]},
                {"metric": {"pod": "d-1"}, "value": [1000, "19"]},
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_live_query)
    flow_resp = await service.build_flow_map("exec-fb")
    comps = {c.role: c for c in flow_resp.components}
    prefill_inst = {inst.name: inst for inst in comps["prefill"].instances}
    decode_inst = {inst.name: inst for inst in comps["decode"].instances}
    assert prefill_inst["p-0"].prefix_cache_hit_rate == pytest.approx(82.0)
    assert prefill_inst["p-1"].prefix_cache_hit_rate == pytest.approx(31.0)
    assert decode_inst["d-0"].prefix_cache_hit_rate == pytest.approx(64.0)
    assert decode_inst["d-1"].prefix_cache_hit_rate == pytest.approx(19.0)
    assert decode_inst["d-0"].external_prefix_cache_hit_rate == pytest.approx(68.0)
    assert decode_inst["d-1"].external_prefix_cache_hit_rate == pytest.approx(21.0)


@pytest.mark.asyncio
async def test_tier2_unattributed_xpum_sensor_selection_ha_and_tile_dedup(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("Zero K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("Zero K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    seen_queries: list[str] = []

    async def fake_query(_client, promql):
        seen_queries.append(promql)
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "xpu-w-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            if 'namespace="ns-tier2-xpu"' in promql:
                return [
                    {
                        "metric": {
                            "pod": "xpu-w-0",
                            "namespace": "ns-tier2-xpu",
                            "node": "smc-18",
                            "host_ip": "10.0.0.18",
                        },
                        "value": [1000, "1"],
                    }
                ]
            return [
                {
                    "metric": {"pod": "xpu-w-0", "namespace": "ns-tier2-xpu", "node": "smc-18", "host_ip": "10.0.0.18"},
                    "value": [1000, "1"],
                },
                {
                    "metric": {
                        "pod": "xpumd-smc18",
                        "namespace": "intel-xpumd",
                        "node": "smc-18",
                        "pod_ip": "10.244.1.9",
                    },
                    "value": [1000, "1"],
                },
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {"metric": {"pod": "xpu-w-0", "container": "vllm", "resource": "gpu_intel_com_i915"}, "value": [1, "1"]}
            ]
        if promql == "hw_gpu_info":
            return [{"metric": {"node": "smc-18", "pci_bdf": "0000:03:00.0", "hw_model": "Intel Arc Pro B60"}}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        seen_queries.append(promql)
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "xpu-w-0"}, "values": [[1000, "1"], [1005, "1"]]}]
        if "hw_power_watts" in promql:
            # 4 sensor locations + HA replica + whole-card vs tile sample (whole-card "" overrides tile "0")
            return [
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "card",
                        "prometheus_replica": "a",
                    },
                    "values": [[1000, "45.0"], [1005, "55.0"]],
                },
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "card",
                        "prometheus_replica": "b",
                    },
                    "values": [[1000, "47.0"], [1005, "55.0"]],
                },
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "com_intel_subdevice_id": "0",
                        "hw_sensor_location": "card",
                    },
                    "values": [[1000, "20.0"], [1005, "20.0"]],
                },
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "package",
                    },
                    "values": [[1000, "25.0"], [1005, "25.0"]],
                },
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "gpu",
                    },
                    "values": [[1000, "0.0"], [1005, "0.0"]],
                },
                {
                    "metric": {
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "memory",
                    },
                    "values": [[1000, "0.0"], [1005, "0.0"]],
                },
            ]
        if "hw_temperature_celsius" in promql:
            return [
                {
                    "metric": {"node": "smc-18", "pci_bdf": "0000:03:00.0", "hw_sensor_location": "gpu"},
                    "values": [[1000, "52.0"], [1005, "56.0"]],
                },
                {
                    "metric": {"node": "smc-18", "pci_bdf": "0000:03:00.0", "hw_sensor_location": "global"},
                    "values": [[1000, "49.0"], [1005, "49.0"]],
                },
                {
                    "metric": {"node": "smc-18", "pci_bdf": "0000:03:00.0", "hw_sensor_location": "memory"},
                    "values": [[1000, "41.0"], [1005, "41.0"]],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:03:00.0",
                        "hw_sensor_location": "voltage_regulator",
                    },
                    "values": [[1000, "45.0"], [1005, "45.0"]],
                },
            ]
        if "hw_gpu_utilization_ratio" in promql:
            return [
                {
                    "metric": {
                        "instance": "10.244.1.9:8080",
                        "pci_bdf": "0000:03:00.0",
                        "hw_gpu_task": "compute-all",
                    },
                    "values": [[1000, "0.60"], [1005, "0.80"]],
                }
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-tier2-xpu",
        "ns-tier2-xpu",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )

    # Only card power (HA max 47.0, 55.0 -> mean 51.0) and gpu temp (52.0, 56.0 -> mean 54.0) counted.
    assert res["summary"]["gpu_power_watts"]["mean"] == pytest.approx(51.0)
    assert res["summary"]["gpu_power_watts"]["max"] == pytest.approx(55.0)
    assert res["summary"]["gpu_temperature_celsius"]["mean"] == pytest.approx(54.0)
    assert res["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(70.0)
    assert [pt["gpu_power_watts"] for pt in res["series"]] == pytest.approx([47.0, 55.0])

    # Exporter pod must not pollute per_pod; serving pod receives the attributed metrics.
    assert [p["pod"] for p in res["per_pod"]] == ["xpu-w-0"]
    assert res["per_pod"][0]["gpu_power_watts"]["mean"] == pytest.approx(51.0)
    assert res["per_pod"][0]["gpu_temperature_celsius"]["mean"] == pytest.approx(54.0)
    assert res["per_node"][0]["gpu_power_watts"]["mean"] == pytest.approx(51.0)
    assert [pt["gpu_power_watts"] for pt in res["per_node_series"]["smc-18"]] == pytest.approx([47.0, 55.0])
    assert res["device_telemetry"]["scope"] == "node-exporter"
    assert res["device_telemetry"]["profiles"][0]["status"] == "available"
    assert res["device_telemetry"]["profiles"][0]["reason"] is None
    assert any('hw_sensor_location=~"card|"' in q for q in seen_queries)
    assert any('hw_sensor_location=~"gpu|"' in q for q in seen_queries)


@pytest.mark.asyncio
async def test_tier2_partial_node_allocation_guard_and_multipod_proportional_split(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("Zero K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("Zero K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    # Part 1: 8 cards on node, pod allocated 2 cards -> selects top 2 active cards, ignores 6 idle/foreign cards.
    async def fake_query_partial(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "srv-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "srv-0", "node": "smc-20"}, "value": [1000, "1"]}]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {"metric": {"pod": "srv-0", "container": "vllm", "resource": "gpu_intel_com_xe"}, "value": [1, "2"]}
            ]
        if promql == "hw_gpu_info":
            return [{"metric": {"node": "smc-20", "pci_bdf": f"0000:0{i}:00.0"}} for i in range(1, 9)]
        return []

    async def fake_range_partial(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "srv-0"}, "values": [[1000, "1"]]}]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-partial"' not in promql:
            # Cards 3 and 7 are active (0.90, 0.70); other 6 cards are idle (0.0)
            return [
                {
                    "metric": {"node": "smc-20", "pci_bdf": f"0000:0{i}:00.0", "hw_gpu_task": "compute-all"},
                    "values": [[1000, "0.90" if i == 3 else "0.70" if i == 7 else "0.0"]],
                }
                for i in range(1, 9)
            ]
        if "hw_power_watts" in promql:
            # Active cards draw 120W & 110W; 6 idle cards draw 35W each -> must sum 230W, NOT 440W!
            return [
                {
                    "metric": {"node": "smc-20", "pci_bdf": f"0000:0{i}:00.0", "hw_sensor_location": "card"},
                    "values": [[1000, "120.0" if i == 3 else "110.0" if i == 7 else "35.0"]],
                }
                for i in range(1, 9)
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query_partial)
    monkeypatch.setattr(service, "_query_range", fake_range_partial)

    res_partial = await service.collect_namespace_observability(
        "c-partial",
        "ns-partial",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res_partial["summary"]["gpu_power_watts"]["mean"] == pytest.approx(230.0)
    assert res_partial["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(80.0)
    assert res_partial["per_pod"][0]["gpu_power_watts"]["mean"] == pytest.approx(230.0)
    assert res_partial["per_node"][0]["gpu_power_watts"]["mean"] == pytest.approx(230.0)

    # Part 2: Multi-pod node proportional power splitting (pod-p=1 GPU, pod-d=3 GPUs on 4-card node).
    async def fake_query_multi(_client, promql):
        if "kube_pod_labels" in promql:
            return [
                {"metric": {"pod": "pod-p", "label_llm_d_ai_role": "prefill"}, "value": [1000, "1"]},
                {"metric": {"pod": "pod-d", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]},
                {"metric": {"pod": "gateway-epp", "label_llm_d_ai_role": "epp"}, "value": [1000, "1"]},
            ]
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "pod-p", "node": "smc-22"}, "value": [1000, "1"]},
                {"metric": {"pod": "pod-d", "node": "smc-22"}, "value": [1000, "1"]},
                {"metric": {"pod": "gateway-epp", "node": "smc-22"}, "value": [1000, "1"]},
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {"metric": {"pod": "pod-p", "container": "vllm", "resource": "gpu_intel_com_xe"}, "value": [1, "1"]},
                {"metric": {"pod": "pod-d", "container": "vllm", "resource": "gpu_intel_com_xe"}, "value": [1, "3"]},
            ]
        if promql == "hw_gpu_info":
            return [{"metric": {"node": "smc-22", "pci_bdf": f"0000:0{i}:00.0"}} for i in range(1, 5)]
        return []

    async def fake_range_multi(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [
                {"metric": {"pod": "pod-p", "llm_d_ai_role": "prefill"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "pod-d", "llm_d_ai_role": "decode"}, "values": [[1000, "1"]]},
            ]
        if "hw_power_watts" in promql:
            # 4 cards * 100W = 400W total on smc-22 -> pod-p gets 100W (1/4), pod-d gets 300W (3/4).
            return [
                {
                    "metric": {"node": "smc-22", "pci_bdf": f"0000:0{i}:00.0", "hw_sensor_location": "card"},
                    "values": [[1000, "100.0"]],
                }
                for i in range(1, 5)
            ]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-multi"' not in promql:
            return [
                {
                    "metric": {"node": "smc-22", "pci_bdf": f"0000:0{i}:00.0", "hw_gpu_task": "compute-all"},
                    "values": [[1000, "0.60"]],
                }
                for i in range(1, 5)
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query_multi)
    monkeypatch.setattr(service, "_query_range", fake_range_multi)

    res_multi = await service.collect_namespace_observability(
        "c-multi",
        "ns-multi",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    by_pod = {p["pod"]: p for p in res_multi["per_pod"]}
    assert "gateway-epp" not in by_pod
    assert by_pod["pod-p"]["gpu_power_watts"]["mean"] == pytest.approx(100.0)
    assert by_pod["pod-d"]["gpu_power_watts"]["mean"] == pytest.approx(300.0)
    assert by_pod["pod-p"]["gpu_utilization_percent"]["mean"] == pytest.approx(60.0)
    assert by_pod["pod-d"]["gpu_utilization_percent"]["mean"] == pytest.approx(60.0)
    assert res_multi["per_node"][0]["gpu_power_watts"]["mean"] == pytest.approx(400.0)
    assert res_multi["summary"]["gpu_power_watts"]["mean"] == pytest.approx(400.0)


@pytest.mark.asyncio
async def test_tier2_direct_profile_unattributed_fallback_and_instance_ip_resolution(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("Zero K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("Zero K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [nvidia_prof])

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "nv-w-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            if 'namespace="ns-nv-t2"' in promql:
                return [
                    {"metric": {"pod": "nv-w-0", "namespace": "ns-nv-t2", "node": "nv-node-1"}, "value": [1000, "1"]}
                ]
            return [
                {"metric": {"pod": "nv-w-0", "namespace": "ns-nv-t2", "node": "nv-node-1"}, "value": [1000, "1"]},
                {
                    "metric": {
                        "pod": "dcgm-exporter-abc",
                        "namespace": "gpu-operator",
                        "node": "nv-node-1",
                        "pod_ip": "10.244.8.42",
                    },
                    "value": [1000, "1"],
                },
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [{"metric": {"pod": "nv-w-0", "container": "vllm", "resource": "nvidia_com_gpu"}, "value": [1, "1"]}]
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="ns-nv-t2"' not in promql:
            return [{"metric": {"instance": "10.244.8.42:9400", "UUID": "GPU-AAA"}, "value": [1000, "50"]}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "nv-w-0"}, "values": [[1000, "1"]]}]
        # Tier 1 namespace-scoped DCGM queries return [] because exporter omits namespace/pod labels.
        if 'namespace="ns-nv-t2"' in promql:
            return []
        if "DCGM_FI_DEV_POWER_USAGE" in promql:
            return [
                {"metric": {"instance": "10.244.8.42:9400", "UUID": "GPU-AAA", "gpu": "0"}, "values": [[1000, "265.0"]]}
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [
                {"metric": {"instance": "10.244.8.42:9400", "UUID": "GPU-AAA", "gpu": "0"}, "values": [[1000, "75.0"]]}
            ]
        if "DCGM_FI_DEV_FB_USED" in promql:
            return [
                {"metric": {"instance": "10.244.8.42:9400", "UUID": "GPU-AAA", "gpu": "0"}, "values": [[1000, "1000"]]}
            ]
        if "DCGM_FI_DEV_FB_FREE" in promql:
            return [
                {"metric": {"instance": "10.244.8.42:9400", "UUID": "GPU-AAA", "gpu": "0"}, "values": [[1000, "500"]]}
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-nv-t2",
        "ns-nv-t2",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res["summary"]["gpu_power_watts"]["mean"] == pytest.approx(265.0)
    assert res["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(75.0)
    assert res["summary"]["gpu_memory_total_bytes"]["mean"] == pytest.approx(1500 * 1024 * 1024)
    assert [p["pod"] for p in res["per_pod"]] == ["nv-w-0"]
    assert res["per_pod"][0]["gpu_power_watts"]["mean"] == pytest.approx(265.0)
    assert res["per_node"][0]["gpu_power_watts"]["mean"] == pytest.approx(265.0)
    assert res["device_telemetry"]["scope"] == "node-exporter"
    assert res["device_telemetry"]["profiles"][0]["status"] == "available"
    assert res["metric_sources"]["gpu_power_watts"] == nvidia_prof.telemetry.source_label
    assert res["metric_sources"]["gpu_memory_total_bytes"] == nvidia_prof.telemetry.source_label


@pytest.mark.asyncio
async def test_tier2_mixed_gpu_and_cpu_only_pods_on_node_excludes_zero_gpu_pod(monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("Zero K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("Zero K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [
                {"metric": {"pod": "gpu-worker-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]},
                {"metric": {"pod": "cpu-aux-0", "label_llm_d_ai_role": "model-server"}, "value": [1000, "1"]},
            ]
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "gpu-worker-0", "node": "mixed-n1"}, "value": [1000, "1"]},
                {"metric": {"pod": "cpu-aux-0", "node": "mixed-n1"}, "value": [1000, "1"]},
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {
                    "metric": {"pod": "gpu-worker-0", "container": "vllm", "resource": "gpu_intel_com_xe"},
                    "value": [1, "2"],
                },
            ]
        if promql == "hw_gpu_info":
            return [{"metric": {"node": "mixed-n1", "pci_bdf": f"0000:0{i}:00.0"}} for i in (1, 2)]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [
                {"metric": {"pod": "gpu-worker-0"}, "values": [[1000, "1"]]},
                {"metric": {"pod": "cpu-aux-0"}, "values": [[1000, "1"]]},
            ]
        if "hw_power_watts" in promql:
            return [
                {
                    "metric": {"node": "mixed-n1", "pci_bdf": f"0000:0{i}:00.0", "hw_sensor_location": "card"},
                    "values": [[1000, "120.0"]],
                }
                for i in (1, 2)
            ]
        if "hw_gpu_utilization_ratio" in promql and 'namespace="ns-mixed"' not in promql:
            return [
                {
                    "metric": {"node": "mixed-n1", "pci_bdf": f"0000:0{i}:00.0", "hw_gpu_task": "compute-all"},
                    "values": [[1000, "0.80"]],
                }
                for i in (1, 2)
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-mixed",
        "ns-mixed",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    by_pod = {p["pod"]: p for p in res["per_pod"]}
    assert by_pod["gpu-worker-0"]["gpu_power_watts"]["mean"] == pytest.approx(240.0)
    assert by_pod["gpu-worker-0"]["gpu_utilization_percent"]["mean"] == pytest.approx(80.0)
    assert "gpu_power_watts" not in by_pod["cpu-aux-0"]
    assert "gpu_utilization_percent" not in by_pod["cpu-aux-0"]


def test_predictable_systemd_netdev_pci_bdf_parsing():
    assert service._extract_pci_bdf_from_netdev("enp3s0f0np0") == "0000:03:00.0"
    assert service._extract_pci_bdf_from_netdev("enp26s0f0np0") == "0000:1a:00.0"
    assert service._extract_pci_bdf_from_netdev("enP2p3s0f1") == "0002:03:00.1"
    assert service._extract_pci_bdf_from_netdev("ibp172s0") == "0000:ac:00.0"
    assert service._extract_pci_bdf_from_netdev("ens1006np0") is None
    assert service._extract_pci_bdf_from_netdev("enp999s0f0") is None


def test_3pass_eth_ib_pairing_and_standalone_hca_synthesis():
    # 1. smc-19 style: 4x 400G ens* + 4x 400G mlx5_* + 1G/10G management NICs -> 4 paired RDMA NICs (not 8)
    rx_smc19 = {"enp3s0f0np0": {1000.0: 500.0}, "enp3s0f1np1": {1000.0: 2000.0}}
    tx_smc19 = {"enp3s0f0np0": {1000.0: 300.0}, "enp3s0f1np1": {1000.0: 1000.0}}
    meta_smc19 = {
        "enp3s0f0np0": {"speed_gbps": 1.0, "mtu_bytes": 1500, "up": True, "pci_bdf": "0000:03:00.0"},
        "enp3s0f1np1": {"speed_gbps": 10.0, "mtu_bytes": 1500, "up": True, "pci_bdf": "0000:03:00.1"},
        "ens1006np0": {"speed_gbps": 400.0, "mtu_bytes": 1500, "up": True, "operstate": "up"},
        "ens2005np0": {"speed_gbps": 400.0, "mtu_bytes": 1500, "up": True, "operstate": "up"},
        "ens4007np0": {"speed_gbps": 400.0, "mtu_bytes": 1500, "up": True, "operstate": "up"},
        "ens5008np0": {"speed_gbps": 400.0, "mtu_bytes": 1500, "up": True, "operstate": "up"},
    }
    ib_meta_4x = {
        f"mlx5_{i}": {
            "ib_device": f"mlx5_{i}",
            "hca_type": "MT4129",
            "speed_bytes": 50_000_000_000.0,
            "speed_gbps": 400.0,
            "rdma": True,
            "up": True,
            "operstate": "up",
        }
        for i in range(4)
    }
    paired_smc19 = service._pair_node_network_interfaces(rx_smc19, tx_smc19, {}, {}, meta_smc19, ib_meta_4x)
    assert len(paired_smc19) == 6
    rdma_smc19 = [v for v in paired_smc19.values() if v.get("rdma") is True]
    assert len(rdma_smc19) == 4
    assert [(n["device"], n["ib_device"], n["hca_type"]) for n in rdma_smc19] == [
        ("ens1006np0", "mlx5_0", "MT4129"),
        ("ens2005np0", "mlx5_1", "MT4129"),
        ("ens4007np0", "mlx5_2", "MT4129"),
        ("ens5008np0", "mlx5_3", "MT4129"),
    ]

    # 2. smc-18 style: no high-speed ens* in root netns -> synthesizes 4 standalone mlx5_0..3 RDMA HCAs
    meta_smc18 = {
        "enp3s0f0np0": {"speed_gbps": 1.0, "mtu_bytes": 1500, "up": True, "pci_bdf": "0000:03:00.0"},
        "enp3s0f1np1": {"speed_gbps": 10.0, "mtu_bytes": 1500, "up": True, "pci_bdf": "0000:03:00.1"},
    }
    synth_smc18 = service._pair_node_network_interfaces(rx_smc19, tx_smc19, {}, {}, meta_smc18, ib_meta_4x)
    assert len(synth_smc18) == 6
    rdma_smc18 = [v for v in synth_smc18.values() if v.get("rdma") is True]
    assert [(n["device"], n["ib_device"], n["hca_type"], n["speed_gbps"]) for n in rdma_smc18] == [
        (f"mlx5_{i}", f"mlx5_{i}", "MT4129", 400.0) for i in range(4)
    ]

    # 3. Pass 2 (exact pci_bdf) + Pass 3 non-guessing when len(rem_eth) > len(rem_ib)
    meta_bdf = {
        "eth_a": {"speed_gbps": 400.0, "up": True, "pci_bdf": "0000:2b:00.1"},
        "eth_b": {"speed_gbps": 400.0, "up": True},
        "eth_c": {"speed_gbps": 400.0, "up": True},
    }
    ib_bdf = {
        "mlx5_0": {"ib_device": "mlx5_0", "speed_gbps": 400.0, "pci_bdf": "0000:2b:00.1", "rdma": True, "up": True},
        "mlx5_1": {"ib_device": "mlx5_1", "speed_gbps": 400.0, "rdma": True, "up": True},
    }
    res_p2 = service._pair_node_network_interfaces({}, {}, {}, {}, meta_bdf, ib_bdf)
    assert res_p2["eth_a"]["ib_device"] == "mlx5_0"
    assert "mlx5_0" not in res_p2
    # Remaining 2 eth vs 1 ib: do NOT guess subset pairing -> mlx5_1 stays distinct
    assert "mlx5_1" in res_p2
    assert res_p2["eth_b"].get("rdma") is None
    assert res_p2["eth_c"].get("rdma") is None


@pytest.mark.asyncio
async def test_prometheus_v16_pcie_numa_cpu_threads_and_infiniband_multiport(monkeypatch):
    """Collects device pci_link_gen/pci_lanes/numa_node, cpu_logical_threads fallback, and multi-port IB state."""
    from llm_d_lens.hardware.registry import get_profile

    xpu_prof = get_profile("intel-xpu")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("Zero K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("Zero K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [xpu_prof])

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "w-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "w-0", "node": "smc-18"}, "value": [1000, "1"]}]
        if "kube_pod_container_resource_requests" in promql:
            return [{"metric": {"pod": "w-0", "container": "vllm", "resource": "gpu_intel_com_xe"}, "value": [1, "1"]}]
        if promql == "hw_gpu_info":
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:2b:00.0",
                        "hw_model": "Accel Card Pro",
                        "pci_link_gen": "gen5",
                        "pci_lanes": "x8",
                        "numa_node": "0",
                    },
                    "value": [1000, "1"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:ac:00.0",
                        "hw_model": "Accel Card Pro",
                        "pcie_link_gen": "5",
                        "pcie_width": "16",
                        "pci_numa_node": "1",
                    },
                    "value": [1000, "1"],
                },
            ]
        # node_cpu_info returns 0 series (live smc-18..22 pattern); cpu_logical_threads falls back to cpu_cores_count_promql
        if "node_cpu_seconds_total" in promql and "count by" in promql:
            return [{"metric": {"nodename": "smc-18"}, "value": [1000, "224"]}]
        if promql.startswith("node_network_info{"):
            return [
                {"metric": {"nodename": "smc-18", "device": "enp3s0f0np0", "operstate": "up", "numa_node": "0"}},
            ]
        if promql.startswith("node_network_up{"):
            return [{"metric": {"nodename": "smc-18", "device": "enp3s0f0np0"}, "value": [1000, "1"]}]
        if promql.startswith("node_network_speed_bytes{"):
            return [{"metric": {"nodename": "smc-18", "device": "enp3s0f0np0"}, "value": [1000, "125000000"]}]
        if promql == "node_infiniband_info":
            return [
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "hca_type": "MT4129", "numa_node": "0"}},
                {"metric": {"nodename": "smc-18", "device": "mlx5_down", "hca_type": "MT4129"}},
            ]
        if promql == "node_infiniband_rate_bytes_per_second":
            return [
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "1"}, "value": [1000, "50000000000"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "2"}, "value": [1000, "12500000000"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_down", "port": "1"}, "value": [1000, "50000000000"]},
            ]
        if promql == "node_infiniband_state_id":
            return [
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "1"}, "value": [1000, "4"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "2"}, "value": [1000, "1"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_down", "port": "1"}, "value": [1000, "1"]},
            ]
        if "node_infiniband_physical_state_id" in promql:
            return [
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "1"}, "value": [1000, "5"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_0", "port": "2"}, "value": [1000, "3"]},
                {"metric": {"nodename": "smc-18", "device": "mlx5_down", "port": "1"}, "value": [1000, "3"]},
            ]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "w-0"}, "values": [[1000, "1"]]}]
        if "node_network_receive_bytes_total" in promql and "by (nodename, device)" in promql:
            return [{"metric": {"nodename": "smc-18", "device": "enp3s0f0np0"}, "values": [[1000, "500.0"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-v16",
        "ns-v16",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    node = res["per_node"][0]
    assert node["cpu_logical_threads"] == 224
    assert "cpu_cores_per_socket" not in node

    assert node["devices"][0]["pci_link_gen"] == 5
    assert node["devices"][0]["pci_lanes"] == 8
    assert node["devices"][0]["numa_node"] == 0
    assert node["devices"][1]["pci_link_gen"] == 5
    assert node["devices"][1]["pci_lanes"] == 16
    assert node["devices"][1]["numa_node"] == 1

    nics_by_dev = {n["device"]: n for n in node["network_interfaces"]}
    assert "mlx5_down" not in nics_by_dev
    assert nics_by_dev["enp3s0f0np0"]["pci_bdf"] == "0000:03:00.0"
    assert nics_by_dev["enp3s0f0np0"]["numa_node"] == 0
    assert nics_by_dev["mlx5_0"]["ib_device"] == "mlx5_0"
    assert nics_by_dev["mlx5_0"]["hca_type"] == "MT4129"
    assert nics_by_dev["mlx5_0"]["speed_gbps"] == 400.0
    assert nics_by_dev["mlx5_0"]["numa_node"] == 0
    assert nics_by_dev["mlx5_0"]["rdma"] is True
    assert nics_by_dev["mlx5_0"]["up"] is True
    assert nics_by_dev["mlx5_0"]["operstate"] == "up"

    # Also verify _extract_cpu_topology_by_node emits cpu_logical_threads when node_cpu_info carries cpu label
    cpu_topo = service._extract_cpu_topology_by_node(
        [{"metric": {"nodename": "smc-18", "cpu": str(i)}, "value": [1000, "1"]} for i in range(4)],
        {"smc-18"},
        None,
    )
    assert cpu_topo["smc-18"] == {"cpu_logical_threads": 4}


@pytest.mark.asyncio
async def test_v17_profiling_window_ttft_summary_clock_offset_and_bounds(monkeypatch):
    """Verify v17 PromQL queries, 1-point clock-offset ttft_window_summary, and 600s epp_ttft guard."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-v17", "c-v17"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://10.0.0.10:30090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": ["epp-0"], "prefill": ["p-0"], "decode": ["d-0"]}),
    )

    async def fake_clock(_client):
        return 120.0

    monkeypatch.setattr(service, "_prometheus_clock_offset", fake_clock)
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))

    seen_queries: list[tuple[str, str, str, int]] = []

    async def fake_range(_client, promql, start, end, step):
        seen_queries.append((promql, start, end, step))
        is_one_point = start == end
        if is_one_point:
            # Must be shifted by +120s clock offset: prof_end 00:17:40Z -> 00:19:40+00:00
            assert start.startswith("1970-01-01T00:19:40")
            assert "[50s]" in promql
            if "llm_d_epp_request_ttft_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1180, "14.2"]]}]  # 14.2 / 100 * 1000 = 142.0 ms
            if "llm_d_epp_request_ttft_seconds_bucket" in promql:
                # 0.99 quantile triggers Layer-2 >600_000 ms guard (750_000 ms)
                if "0.99" in promql:
                    return [{"metric": {}, "values": [[1180, "750000"]]}]
                return [{"metric": {}, "values": [[1180, "140"]]}]
            if "llm_d_epp_request_ttft_seconds_count" in promql:
                return [{"metric": {}, "values": [[1180, "100"]]}]
            if "llm_d_epp_request_processing_duration_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1180, "1.44"]]}]  # 14.4 ms
            if "llm_d_epp_request_processing_duration_seconds_count" in promql:
                return [{"metric": {}, "values": [[1180, "100"]]}]
            if "llm_d_epp_token_producer_render_duration_seconds_sum" in promql:
                return [{"metric": {}, "values": [[1180, "1.242"]]}]  # 12.42 ms
            if "llm_d_epp_token_producer_render_duration_seconds_count" in promql:
                return [{"metric": {}, "values": [[1180, "100"]]}]
            if "llm_d_epp_request_total" in promql:
                return [{"metric": {}, "values": [[1180, "100"]]}]
            if "pd_decision_total" in promql or "disagg_decision_total" in promql:
                return [{"metric": {}, "values": [[1180, "80"]]}]
            return []

        if "llm_d_epp_request_ttft_seconds" in promql and "histogram_quantile(0.99" in promql:
            # First bucket corrupt (> 600_000 ms) must be rejected; second bucket valid (145 ms)
            return [{"metric": {}, "values": [[1125, "650000.0"], [1130, "145.0"]]}]
        if "llm_d_epp_request_ttft_seconds" in promql and "_sum" in promql:
            return [{"metric": {}, "values": [[1125, "142.0"], [1130, "144.0"]]}]
        if "llm_d_epp_token_producer_render_duration_seconds" in promql:
            return [{"metric": {}, "values": [[1125, "12.42"], [1130, "12.50"]]}]
        if (
            "llm_d_epp_request_processing_duration_seconds_count" in promql
            and "bucket" not in promql
            and "_sum" not in promql
        ):
            return [{"metric": {}, "values": [[1125, "2.0"], [1130, "2.0"]]}]
        if "http_request_duration_seconds_count" in promql and "_sum" not in promql:
            return [{"metric": {}, "values": [[1125, "1.6"], [1130, "1.6"]]}]
        if "http_request_duration_seconds" in promql and "_sum" in promql:
            return [{"metric": {}, "values": [[1125, "14.2"], [1130, "14.2"]]}]
        if "nixl" in promql.lower() and "post" in promql.lower():
            return [{"metric": {}, "values": [[1125, "0.32"], [1130, "0.32"]]}]
        if "vllm:time_to_first_token_seconds_count" in promql and 'pod=~"p-0"' in promql:
            return [{"metric": {}, "values": [[1125, "1.6"], [1130, "1.6"]]}]
        if "vllm:time_to_first_token_seconds_count" in promql and 'pod=~"d-0"' in promql:
            return [{"metric": {}, "values": [[1125, "2.0"], [1130, "2.0"]]}]
        if "vllm:time_to_first_token_seconds_count" in promql:
            return [{"metric": {}, "values": [[1125, "2.0"], [1130, "2.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-v17",
        "ns-v17",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:40Z",
        profiling_start="1970-01-01T00:16:50Z",
        profiling_end="1970-01-01T00:17:40Z",
        allow_k8s_api=False,
    )

    # New PromQL guards & role scoping
    promqls = [q[0] for q in seen_queries]
    assert any("llm_d_epp_request_ttft_seconds" in q and 'streaming="true"' in q and "<= 600000" in q for q in promqls)
    assert any("http_request_duration_seconds" in q and 'pod=~"p-0"' in q for q in promqls)
    assert not any("http_request_duration_seconds" in q and 'pod=~"d-0"' in q for q in promqls)
    assert any("vllm:time_to_first_token_seconds_count" in q for q in promqls)

    # Layer-2 600_000 ms bound filtered corrupt 650_000 ms from series & 750_000 ms from window quantiles
    assert res["router"]["epp_ttft_p99_ms"]["mean"] == pytest.approx(145.0)
    assert res["router"]["epp_render_latency_mean_ms"]["mean"] == pytest.approx(12.46)
    assert res["summary"]["engine_ttft_rate_rps"]["mean"] == pytest.approx(2.0)
    assert res["summary"]["nixl_post_latency_mean_ms"]["mean"] == pytest.approx(0.32)
    assert res["summary_by_role"]["prefill"]["http_request_latency_mean_ms"]["mean"] == pytest.approx(14.2)
    assert res["summary_by_role"]["prefill"]["http_request_rate_rps"]["mean"] == pytest.approx(1.6)
    assert "http_request_latency_mean_ms" not in res["summary_by_role"]["decode"]

    tws = res["ttft_window_summary"]
    assert tws["source"] == "prometheus_counter_delta"
    assert tws["window"]["warmup_seconds"] == pytest.approx(10.0)
    assert tws["window"]["duration_seconds"] == pytest.approx(50.0)
    assert tws["alpha"] == pytest.approx(0.8)
    assert tws["means_ms"]["epp_ttft"] == pytest.approx(142.0)
    assert tws["means_ms"]["epp_processing"] == pytest.approx(14.4)
    assert tws["means_ms"]["epp_render"] == pytest.approx(12.42)
    assert tws["quantiles_ms"]["epp_ttft"]["p50"] == pytest.approx(140.0)
    assert "p99" not in tws["quantiles_ms"]["epp_ttft"]


@pytest.mark.asyncio
async def test_clock_offset_double_subtraction_guard_probe_and_host_window(monkeypatch):
    """Guard against double-subtracting clock_offset when window already came from Prometheus clock."""
    import httpx

    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-f114", "c-f114"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://prom:9090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["vllm-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))

    raw_offset = -279.44
    # f114749c-like timestamps: artifact window is ALREADY on Prometheus time, host_window is +279.44s ahead.
    win_start = "2026-12-01T01:11:44Z"
    win_end = "2026-12-01T01:13:46Z"
    win_start_ep = service._iso_timestamp(win_start).timestamp()
    win_end_ep = service._iso_timestamp(win_end).timestamp()
    host_window = ("2026-12-01T01:15:20Z", "2026-12-01T01:18:27Z")

    # 1. Prometheus traffic probe sees activity at unshifted win_end and none at shifted win_end + raw_offset
    probe_times_seen: list[str] = []
    range_windows_seen: list[tuple[str, str]] = []

    def handler_probe(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/query":
            q = request.url.params.get("query", "")
            if q == "time()":
                # Not called when _prometheus_clock_offset is patched, kept for completeness.
                return httpx.Response(
                    200, json={"status": "success", "data": {"resultType": "scalar", "result": [0, "0"]}}
                )
            t_param = request.url.params.get("time")
            if t_param is not None and "vllm:e2e_request_latency_seconds_count" in q:
                probe_times_seen.append(t_param)
                t_ep = service._iso_timestamp(t_param).timestamp()
                if abs(t_ep - win_end_ep) < 1.0:
                    return httpx.Response(
                        200, json={"status": "success", "data": {"result": [{"metric": {}, "value": [t_ep, "42"]}]}}
                    )
                return httpx.Response(200, json={"status": "success", "data": {"result": []}})
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        if request.url.path == "/api/v1/query_range":
            q = request.url.params.get("query", "")
            s_param = request.url.params.get("start", "")
            e_param = request.url.params.get("end", "")
            range_windows_seen.append((s_param, e_param))
            if "vllm:request_success_total" in q and "finished_reason" not in q and "by (pod)" not in q:
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"result": [{"metric": {}, "values": [[win_start_ep, "4.0"], [win_end_ep, "4.0"]]}]},
                    },
                )
            if "vllm:num_requests_running" in q:
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"result": [{"metric": {"pod": "vllm-0"}, "values": [[win_start_ep, "2"]]}]},
                    },
                )
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        return httpx.Response(404)

    monkeypatch.setattr(service, "_prometheus_clock_offset", AsyncMock(return_value=raw_offset))
    monkeypatch.setattr(
        service,
        "create_prometheus_client",
        lambda *_a, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler_probe), base_url="http://prom:9090"),
    )

    res_probe = await service.collect_benchmark_observability(
        "exec-f114",
        win_start,
        win_end,
        allow_k8s_api=False,
    )
    assert len(probe_times_seen) == 2
    assert res_probe["status"] == "available"
    assert res_probe["clock_alignment"]["offset_seconds"] == pytest.approx(raw_offset)
    assert res_probe["clock_alignment"]["applied_offset_seconds"] == pytest.approx(0.0)
    assert service._iso_timestamp(res_probe["clock_alignment"]["query_window"]["start"]).timestamp() == pytest.approx(
        win_start_ep
    )
    assert service._iso_timestamp(res_probe["clock_alignment"]["query_window"]["end"]).timestamp() == pytest.approx(
        win_end_ep
    )
    assert res_probe["series"][0]["timestamp"] == win_start
    assert res_probe["summary"]["request_rate_rps"]["mean"] == pytest.approx(4.0)

    # 2. When traffic probe is inconclusive (both empty), host_window proximity check still catches Prometheus-clock window
    def handler_host_fallback(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/query":
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        return handler_probe(request)

    monkeypatch.setattr(
        service,
        "create_prometheus_client",
        lambda *_a, **_kw: httpx.AsyncClient(
            transport=httpx.MockTransport(handler_host_fallback), base_url="http://prom:9090"
        ),
    )
    res_host = await service.collect_benchmark_observability(
        "exec-f114",
        win_start,
        win_end,
        allow_k8s_api=False,
        host_window=host_window,
    )
    assert res_host["clock_alignment"]["offset_seconds"] == pytest.approx(raw_offset)
    assert res_host["clock_alignment"]["applied_offset_seconds"] == pytest.approx(0.0)
    assert res_host["series"][0]["timestamp"] == win_start
    assert res_host["summary"]["request_rate_rps"]["mean"] == pytest.approx(4.0)

    # 3. Local-host aiperf run: window IS on backend host clock (~01:16:23Z..01:18:25Z), so raw_offset MUST be applied
    local_start = "2026-12-01T01:16:23Z"
    local_end = "2026-12-01T01:18:25Z"
    local_start_ep = service._iso_timestamp(local_start).timestamp()
    local_end_ep = service._iso_timestamp(local_end).timestamp()

    def handler_local_host(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/query":
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        if request.url.path == "/api/v1/query_range":
            q = request.url.params.get("query", "")
            s_ep = service._iso_timestamp(request.url.params.get("start", "")).timestamp()
            e_ep = service._iso_timestamp(request.url.params.get("end", "")).timestamp()
            if abs(s_ep - (local_start_ep + raw_offset)) < 1.0 and abs(e_ep - (local_end_ep + raw_offset)) < 1.0:
                if "vllm:request_success_total" in q and "finished_reason" not in q and "by (pod)" not in q:
                    return httpx.Response(
                        200,
                        json={
                            "status": "success",
                            "data": {"result": [{"metric": {}, "values": [[local_start_ep + raw_offset, "6.0"]]}]},
                        },
                    )
                if "vllm:num_requests_running" in q:
                    return httpx.Response(
                        200,
                        json={
                            "status": "success",
                            "data": {
                                "result": [
                                    {"metric": {"pod": "vllm-0"}, "values": [[local_start_ep + raw_offset, "2"]]}
                                ]
                            },
                        },
                    )
            return httpx.Response(200, json={"status": "success", "data": {"result": []}})
        return httpx.Response(404)

    monkeypatch.setattr(
        service,
        "create_prometheus_client",
        lambda *_a, **_kw: httpx.AsyncClient(
            transport=httpx.MockTransport(handler_local_host), base_url="http://prom:9090"
        ),
    )
    res_local = await service.collect_benchmark_observability(
        "exec-f114",
        local_start,
        local_end,
        allow_k8s_api=False,
        host_window=host_window,
    )
    assert res_local["clock_alignment"]["offset_seconds"] == pytest.approx(raw_offset)
    assert res_local["clock_alignment"]["applied_offset_seconds"] == pytest.approx(raw_offset)
    assert service._iso_timestamp(res_local["clock_alignment"]["query_window"]["start"]).timestamp() == pytest.approx(
        local_start_ep + raw_offset
    )
    assert res_local["series"][0]["timestamp"] == local_start
    assert res_local["summary"]["request_rate_rps"]["mean"] == pytest.approx(6.0)


@pytest.mark.asyncio
async def test_nvidia_lowercase_hostname_8hex_pci_and_model_name(monkeypatch):
    """Lowercase hostname, 8-hex zero-padded pci_bus_id, and modelName resolve consistently across views."""
    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    assert (
        service._canonical_metric_node({"hostname": "skyocean"}, ["Hostname"], None, allow_instance=False) == "skyocean"
    )
    assert service._normalize_pci_bdf("00000000:35:00.0") == "0000:35:00.0"
    assert service._extract_pci_domain("00000000:35:00.0") == "0000:35"

    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [nvidia_prof])

    dcgm_labels = {
        "hostname": "skyocean",
        "pci_bus_id": "00000000:35:00.0",
        "gpu": "0",
        "UUID": "GPU-111",
        "modelName": "NVIDIA A100-SXM4-80GB",
        "namespace": "gpu-operator",
        "pod": "dcgm-exporter-xyz",
    }

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "vllm-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            return [{"metric": {"pod": "vllm-0", "namespace": "ns-nv-pci", "node": "skyocean"}, "value": [1000, "1"]}]
        if "kube_pod_container_resource_requests" in promql:
            return [{"metric": {"pod": "vllm-0", "container": "vllm", "resource": "nvidia_com_gpu"}, "value": [1, "1"]}]
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="ns-nv-pci"' not in promql:
            return [{"metric": dcgm_labels, "value": [1000, "65.0"]}]
        return []

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "vllm-0"}, "values": [[1000, "1"]]}]
        if 'namespace="ns-nv-pci"' in promql:
            return []
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [{"metric": dcgm_labels, "values": [[1000, "65.0"]]}]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    res = await service.collect_namespace_observability(
        "c-nv-pci",
        "ns-nv-pci",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res["per_node"][0]["accelerator_model"] == "NVIDIA A100-SXM4-80GB"
    dev = res["per_node"][0]["devices"][0]
    assert dev["device_id"] == "0000:35:00.0"
    assert dev["pci_bdf"] == "0000:35:00.0"
    assert dev["pci_domain"] == "0000:35"
    assert dev["model"] == "NVIDIA A100-SXM4-80GB"
    assert dev["allocated"] is True
    assert res["device_telemetry"]["devices"] == [{"node": "skyocean", **dev}]


@pytest.mark.asyncio
async def test_tier2_7gpu_partially_allocated_consistent_active_device_and_power_swing_tiebreak(monkeypatch):
    """7-GPU node with allocated=1 picks active gpu=1 (not idle gpu=0 with higher VRAM) across all views."""
    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(side_effect=AssertionError("No K8s list_resources")))
    monkeypatch.setattr(service, "_discover_epp_service", AsyncMock(side_effect=AssertionError("No K8s EPP")))
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [nvidia_prof])

    def _dcgm_lbl(idx: int) -> dict[str, str]:
        pci = f"00000000:{0x35 + idx:02x}:00.0"
        return {
            "hostname": "skyocean",
            "pci_bus_id": pci,
            "gpu": str(idx),
            "UUID": f"GPU-{idx}",
            "modelName": "NVIDIA A100-SXM4-80GB",
            "namespace": "gpu-operator",
            "pod": "dcgm-exporter-ds",
        }

    async def fake_query(_client, promql):
        if "kube_pod_labels" in promql:
            return [{"metric": {"pod": "vllm-decode-0", "label_llm_d_ai_role": "decode"}, "value": [1000, "1"]}]
        if "kube_pod_info" in promql:
            return [
                {"metric": {"pod": "vllm-decode-0", "namespace": "ns-7gpu", "node": "skyocean"}, "value": [1000, "1"]}
            ]
        if "kube_pod_container_resource_requests" in promql:
            return [
                {
                    "metric": {"pod": "vllm-decode-0", "container": "vllm", "resource": "nvidia_com_gpu"},
                    "value": [1, "1"],
                }
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="ns-7gpu"' not in promql:
            return [{"metric": _dcgm_lbl(i), "value": [1000, "0"]} for i in range(7)]
        return []

    include_util = {"enabled": True}

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "vllm-decode-0"}, "values": [[1000, "1"], [1005, "1"]]}]
        if 'namespace="ns-7gpu"' in promql:
            return []
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            if not include_util["enabled"]:
                return []
            return [
                {
                    "metric": _dcgm_lbl(i),
                    "values": [[1000, "48.8"], [1005, "100.0"]] if i == 1 else [[1000, "0.0"], [1005, "0.0"]],
                }
                for i in range(7)
            ]
        if "DCGM_FI_DEV_POWER_USAGE" in promql:
            return [
                {
                    "metric": _dcgm_lbl(i),
                    "values": (
                        [[1000, "142.6"], [1005, "275.0"]]
                        if i == 1
                        else [[1000, "112.3"], [1005, "112.3"]]
                        if i == 0
                        else [[1000, "35.0"], [1005, "35.0"]]
                    ),
                }
                for i in range(7)
            ]
        if "DCGM_FI_DEV_FB_USED" in promql:
            return [
                {
                    "metric": _dcgm_lbl(i),
                    "values": (
                        [[1000, "75430"], [1005, "75430"]]
                        if i == 0
                        else [[1000, "73730"], [1005, "73730"]]
                        if i == 1
                        else [[1000, "0"], [1005, "0"]]
                    ),
                }
                for i in range(7)
            ]
        return []

    monkeypatch.setattr(service, "_query", fake_query)
    monkeypatch.setattr(service, "_query_range", fake_range)

    # Part 1: Utilization + power + FB_USED -> gpu=1 (0000:36:00.0) wins across summary, series, per_pod, per_node, device_telemetry
    res = await service.collect_namespace_observability(
        "c-7gpu",
        "ns-7gpu",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(74.4)
    assert res["summary"]["gpu_utilization_percent"]["max"] == pytest.approx(100.0)
    assert res["summary"]["gpu_power_watts"]["mean"] == pytest.approx(208.8)
    assert res["summary"]["gpu_framebuffer_used_bytes"]["mean"] == pytest.approx(73730 * 1024 * 1024)
    assert res["per_pod"][0]["gpu_utilization_percent"]["mean"] == pytest.approx(74.4)
    assert res["per_node"][0]["gpu_power_watts"]["mean"] == pytest.approx(208.8)
    devs_by_pci = {d["pci_bdf"]: d for d in res["per_node"][0]["devices"]}
    assert devs_by_pci["0000:36:00.0"]["allocated"] is True
    assert devs_by_pci["0000:35:00.0"]["allocated"] is False
    assert sum(1 for d in res["per_node"][0]["devices"] if d["allocated"]) == 1
    dt_devs_by_pci = {d["pci_bdf"]: d for d in res["device_telemetry"]["devices"]}
    assert dt_devs_by_pci["0000:36:00.0"]["allocated"] is True
    assert dt_devs_by_pci["0000:35:00.0"]["allocated"] is False

    # Part 2: Utilization absent -> dynamic power swing on gpu=1 beats flat idle gpu=0 with slightly higher static VRAM
    include_util["enabled"] = False
    res_no_util = await service.collect_namespace_observability(
        "c-7gpu",
        "ns-7gpu",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=False,
    )
    assert res_no_util["summary"]["gpu_power_watts"]["mean"] == pytest.approx(208.8)
    assert res_no_util["summary"]["gpu_framebuffer_used_bytes"]["mean"] == pytest.approx(73730 * 1024 * 1024)
    no_util_devs = {d["pci_bdf"]: d for d in res_no_util["per_node"][0]["devices"]}
    assert no_util_devs["0000:36:00.0"]["allocated"] is True
    assert no_util_devs["0000:35:00.0"]["allocated"] is False


@pytest.mark.asyncio
async def test_vllm_v1_kv_cache_and_v0_gpu_cache_fallback(monkeypatch):
    """Both vLLM V1 (kv_cache_usage_perc) and V0 (gpu_cache_usage_perc) populate cache usage metrics."""
    monkeypatch.setattr(service, "_deployment_target", lambda *_: (object(), "ns-kv", "c-kv"))
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["w-0"]}),
    )
    monkeypatch.setattr(service, "list_resources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_prometheus_clock_offset", AsyncMock(return_value=0.0))

    mode = {"v1": True}

    async def fake_range(_client, promql, _start, _end, _step):
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "w-0"}, "values": [[1000, "1"]]}]
        if mode["v1"] and "vllm:kv_cache_usage_perc" in promql:
            return [{"metric": {"pod": "w-0"}, "values": [[1000, "62.5"]]}]
        if (not mode["v1"]) and "vllm:gpu_cache_usage_perc" in promql:
            return [{"metric": {"pod": "w-0"}, "values": [[1000, "48.0"]]}]
        return []

    monkeypatch.setattr(service, "_query_range", fake_range)

    res_v1 = await service.collect_benchmark_observability("exec-kv", "1970-01-01T00:16:40Z", "1970-01-01T00:17:00Z")
    assert res_v1["summary"]["kv_cache_usage_percent"]["mean"] == pytest.approx(62.5)
    assert res_v1["summary"]["gpu_cache_usage_percent"]["mean"] == pytest.approx(62.5)
    assert res_v1["per_pod"][0]["kv_cache_usage_percent"]["mean"] == pytest.approx(62.5)
    assert res_v1["per_pod"][0]["gpu_cache_usage_percent"]["mean"] == pytest.approx(62.5)

    mode["v1"] = False
    res_v0 = await service.collect_benchmark_observability("exec-kv", "1970-01-01T00:16:40Z", "1970-01-01T00:17:00Z")
    assert res_v0["summary"]["kv_cache_usage_percent"]["mean"] == pytest.approx(48.0)
    assert res_v0["summary"]["gpu_cache_usage_percent"]["mean"] == pytest.approx(48.0)
    assert res_v0["per_pod"][0]["kv_cache_usage_percent"]["mean"] == pytest.approx(48.0)
    assert res_v0["per_pod"][0]["gpu_cache_usage_percent"]["mean"] == pytest.approx(48.0)


@pytest.mark.asyncio
async def test_nvidia_dra_and_live_discovery_with_pci_bus_id_keep_direct_paths(monkeypatch):
    """Adding pci: pci_bus_id to nvidia.json must not route NVIDIA DRA or live DCGM into XPUM PCI join."""
    import httpx

    from llm_d_lens.hardware.registry import get_profile

    nvidia_prof = get_profile("nvidia")
    xpu_prof = get_profile("intel-xpu")
    assert nvidia_prof is not None and xpu_prof is not None

    # 1. _discover_prometheus_live_profiles with consumer-labeled NVIDIA 8-hex pci_bus_id
    async def fake_live_query(_client, promql):
        if "DCGM_FI_DEV_GPU_UTIL" in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-nv-live",
                        "pod": "nv-w-0",
                        "hostname": "skyocean",
                        "pci_bus_id": "00000000:35:00.0",
                        "modelName": "NVIDIA A100-SXM4-80GB",
                    },
                    "value": [1, "82.0"],
                }
            ]
        return []

    async with httpx.AsyncClient() as client:
        selected, allocs = await service._discover_prometheus_live_profiles(
            client,
            ["ns-nv-live"],
            {"nv-w-0"},
            [nvidia_prof, xpu_prof],
            query_fn=fake_live_query,
        )
    assert [p.id for p in selected] == ["nvidia"]
    assert selected[0].telemetry.allocation_join == "extended-resource"
    assert allocs == {}

    # 2. NVIDIA DRA (use_k8s=True with ResourceClaim + ResourceSlice) keeps direct pod-labelled DCGM queries
    monkeypatch.setattr(
        service,
        "_prometheus_endpoint",
        AsyncMock(return_value=PrometheusEndpoint(base_url="http://127.0.0.1:19090", source="explicit_url")),
    )
    monkeypatch.setattr(
        service,
        "_discover_components",
        AsyncMock(return_value={"epp": [], "prefill": [], "decode": ["nv-dra-0"]}),
    )
    monkeypatch.setattr(service, "_hardware_profiles", lambda: [nvidia_prof])

    async def fake_k8s(kind, **_kwargs):
        if kind == "pods":
            return [
                {
                    "metadata": {"name": "nv-dra-0", "uid": "uid-nv-0", "namespace": "ns-nv-dra"},
                    "spec": {"nodeName": "skyocean", "containers": [{"name": "vllm"}]},
                }
            ]
        if kind == "resourceclaims.resource.k8s.io":
            return [
                {
                    "metadata": {"name": "claim-nv-0", "namespace": "ns-nv-dra"},
                    "status": {
                        "reservedFor": [{"resource": "pods", "name": "nv-dra-0", "uid": "uid-nv-0"}],
                        "allocation": {
                            "devices": {
                                "results": [{"driver": "gpu.nvidia.com", "pool": "skyocean", "device": "gpu-0"}]
                            }
                        },
                    },
                }
            ]
        if kind == "resourceslices.resource.k8s.io":
            return [
                {
                    "spec": {
                        "driver": "gpu.nvidia.com",
                        "nodeName": "skyocean",
                        "pool": {"name": "skyocean"},
                        "devices": [{"name": "gpu-0", "attributes": {"pciAddress": {"string": "00000000:35:00.0"}}}],
                    }
                }
            ]
        return []

    seen_range_queries: list[str] = []

    async def fake_dra_range(_client, promql, _start, _end, _step):
        seen_range_queries.append(promql)
        if "vllm:num_requests_running" in promql:
            return [{"metric": {"pod": "nv-dra-0"}, "values": [[1000, "1"]]}]
        if "DCGM_FI_DEV_GPU_UTIL" in promql and 'namespace="ns-nv-dra"' in promql:
            return [
                {
                    "metric": {
                        "namespace": "ns-nv-dra",
                        "pod": "nv-dra-0",
                        "hostname": "skyocean",
                        "pci_bus_id": "00000000:35:00.0",
                        "modelName": "NVIDIA A100-SXM4-80GB",
                    },
                    "values": [[1000, "78.5"]],
                }
            ]
        return []

    monkeypatch.setattr(service, "list_resources", fake_k8s)
    monkeypatch.setattr(service, "_query", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_query_range", fake_dra_range)

    res_dra = await service.collect_namespace_observability(
        "c-nv-dra",
        "ns-nv-dra",
        "1970-01-01T00:16:40Z",
        "1970-01-01T00:17:00Z",
        allow_k8s_api=True,
    )
    assert any('DCGM_FI_DEV_GPU_UTIL{namespace="ns-nv-dra"}' in q for q in seen_range_queries)
    assert res_dra["summary"]["gpu_utilization_percent"]["mean"] == pytest.approx(78.5)
    assert res_dra["per_pod"][0]["gpu_utilization_percent"]["mean"] == pytest.approx(78.5)
    assert res_dra["device_telemetry"]["scope"] == "exporter-pod-labels"
