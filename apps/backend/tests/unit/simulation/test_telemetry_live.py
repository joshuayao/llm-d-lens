"""Unit tests for live incremental simulation telemetry collection and polling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_d_lens.simulation import incluster, service, telemetry_live
from llm_d_lens.simulation.backends.aiperf import AIPerfBackend
from llm_d_lens.simulation.models import (
    SimulationConfig,
    SimulationDataset,
    SimulationPrompt,
    SimulationTask,
    SimulationTrace,
)
from llm_d_lens.simulation.telemetry_live import (
    _BUCKET_SAMPLE_CAP,
    _ERROR_RING_CAP,
    _MAX_BUCKETS,
    _RESERVOIR_CAP,
    _SNAPSHOT_SERIES_CAP,
    LiveTelemetryCollector,
    live_telemetry_registry,
)


def _make_task(
    task_id: str = "a1b2c3d4",
    *,
    status: str = "running",
    backend: str = "aiperf",
    endpoint_mode: str = "external",
    endpoint_cluster_id: str | None = None,
    endpoint_namespace: str | None = None,
    endpoint_url: str = "http://127.0.0.1:8000",
    duration_seconds: int = 60,
    backend_options: dict | None = None,
) -> SimulationTask:
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return SimulationTask(
        id=task_id,
        name=f"Task {task_id}",
        description="",
        scenario="chat",
        status=status,
        task_dir=f"/tmp/{task_id}",
        progress_percent=0,
        progress_message="",
        logs=[],
        endpoint_url=endpoint_url,
        endpoint_mode=endpoint_mode,
        endpoint_cluster_id=endpoint_cluster_id,
        endpoint_namespace=endpoint_namespace,
        model_name="test-model",
        simulation=SimulationConfig(
            backend=backend,
            backend_options=backend_options or {},
            duration_seconds=duration_seconds,
            num_requests=None,
            stream=True,
            warmup_enabled=False,
            grace_period_seconds=30,
        ),
        prompt=SimulationPrompt(
            type="trace",
            dataset=SimulationDataset(name="bailian", scenario="chat", tokenizer=None),
            trace=SimulationTrace(
                path="trace.jsonl",
                format="bailian_trace",
                start_seconds=0.0,
                end_seconds=60.0,
                synthesis_speedup_ratio=1.0,
                fixed_schedule=False,
                timeout_seconds=60.0,
            ),
        ),
        created_at=now,
        updated_at=now,
    )


def _make_collector(tmp_path: Path, task: SimulationTask | None = None, **kwargs) -> LiveTelemetryCollector:
    t = task or _make_task()
    return LiveTelemetryCollector(
        t,
        requests_path=tmp_path / "requests.jsonl",
        stdout_path=tmp_path / "stdout.log",
        **kwargs,
    )


def test_incremental_jsonl_tailing_partial_lines_and_truncation(tmp_path: Path):
    collector = _make_collector(tmp_path)
    req_path = tmp_path / "requests.jsonl"

    rec1 = {
        "request_id": "req-1",
        "s_time": 1000.0,
        "e_time": 1500.0,
        "input_length": 100,
        "output_length": 20,
        "status": 200,
        "first_token_time": 120.0,
        "avg_time_between_tokens": 15.0,
        "total_time": 500.0,
        "s_time_drift": 10.0,
    }
    rec2 = {
        "request_id": "req-2",
        "s_time": 2000.0,
        "e_time": 2400.0,
        "input_length": 50,
        "output_length": 10,
        "status": 503,
        "error": "upstream unavailable",
    }
    line1 = json.dumps(rec1) + "\n"
    line2 = json.dumps(rec2) + "\n"

    # Write first complete line plus half of second line (no trailing newline).
    split_at = len(line2) // 2
    req_path.write_text(line1 + line2[:split_at], encoding="utf-8")
    collector._poll_client_files()

    assert collector.completed_count() == 1
    assert collector._requests_offset == len((line1 + line2[:split_at]).encode("utf-8"))
    assert collector._requests_pending == line2[:split_at]

    # Append remainder of second line.
    with req_path.open("a", encoding="utf-8") as handle:
        handle.write(line2[split_at:])
    collector._poll_client_files()

    assert collector.completed_count() == 2
    assert collector._requests_pending == ""
    assert collector._successful_requests == 1
    assert collector._failed_requests == 1

    # File truncation / replacement resets cursor and ingests new content cleanly.
    rec3 = {
        "request_id": "req-3",
        "s_time": 100.0,
        "e_time": 200.0,
        "input_length": 10,
        "output_length": 5,
        "status": 200,
    }
    req_path.write_text(json.dumps(rec3) + "\n", encoding="utf-8")
    collector._poll_client_files()
    assert collector.completed_count() == 3


def test_stdout_transport_and_stream_error_ingestion(tmp_path: Path):
    collector = _make_collector(tmp_path)
    stdout_path = tmp_path / "stdout.log"
    stdout_path.write_text(
        "\n".join(
            [
                "2026-01-01T00:00:01Z INFO starting replay",
                "Request#7::(128|16) error: connection reset by peer Authorization: Bearer sk-secret12345678",
                "Request#8::(64|8) stream error: unexpected EOF HF_TOKEN=hf_abcdefghij1234",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    collector._poll_client_files()

    assert collector._basetime_epoch is not None
    assert collector.completed_count() == 2
    assert collector._failed_requests == 2
    assert collector._counts_by_code["transport"] == 2

    issues = collector.get_live_issues(status_code="transport", sort="request_number")
    assert issues.total == 2
    assert [item.request_id for item in issues.items] == [7, 8]
    assert "sk-secret12345678" not in (issues.items[0].error or "")
    assert "hf_abcdefghij1234" not in (issues.items[1].error or "")
    assert "[REDACTED]" in (issues.items[0].error or "")
    assert "[REDACTED]" in (issues.items[1].error or "")


def test_backend_live_tail_relative_path_contract():
    assert AIPerfBackend.live_tail_relative_path == "profile_export.jsonl"


def test_aiperf_live_tail_parses_profile_export_success_and_error_records(tmp_path: Path):
    profile_path = tmp_path / "profile_export.jsonl"
    collector = LiveTelemetryCollector(
        _make_task("ab12cd34"),
        requests_path=profile_path,
        stdout_path=tmp_path / "stdout.log",
    )
    origin_ns = 1_795_597_273_000_000_000
    records = [
        {
            "metadata": {
                "request_id": "ai-ok",
                "benchmark_phase": "profiling",
                "request_start_ns": origin_ns,
                "request_end_ns": origin_ns + 1_000_000_000,
            },
            "metrics": {
                "input_sequence_length": {"value": 256},
                "output_sequence_length": {"value": 32},
                "time_to_first_token": {"value": 120.0},
                "inter_token_latency": {"value": 20.0},
                "request_latency": {"value": 1000.0},
            },
        },
        {
            "metadata": {
                "request_id": "ai-bad",
                "benchmark_phase": "profiling",
                "request_start_ns": origin_ns + 2_000_000_000,
                "request_end_ns": origin_ns + 2_100_000_000,
            },
            "metrics": {},
            "error": {
                "code": 404,
                "type": "Not Found",
                "message": json.dumps(
                    {
                        "status": 404,
                        "title": "Model not found",
                        "detail": "no model service for 'Qwen/Qwen3-0.6B'",
                    }
                ),
            },
        },
    ]
    profile_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    collector._poll_client_files()
    snapshot = collector.snapshot()

    assert snapshot["telemetry_status"]["client_telemetry_source"] == "client"
    assert snapshot["progress"]["completed"] == 2
    assert snapshot["progress"]["successful"] == 1
    assert snapshot["progress"]["failed"] == 1
    issues = collector.get_live_issues(status_code="404")
    assert issues.total == 1
    assert issues.items[0].status_code == 404
    assert "no model service for" in (issues.items[0].error or "")
    assert "Qwen/Qwen3-0.6B" in (issues.items[0].error or "")


@pytest.mark.asyncio
async def test_incluster_tail_pod_file_once_offsets_and_symlink_rejection(tmp_path: Path, monkeypatch):
    recorded_cmds: list[list[str]] = []

    class FakeRunner:
        def __init__(self, stdout: str, returncode: int = 0) -> None:
            self._stdout = stdout
            self._returncode = returncode

        async def run(self, cmd: list[str], timeout: int = 15):
            recorded_cmds.append(cmd)
            return SimpleNamespace(returncode=self._returncode, stdout=self._stdout)

    pod = incluster._PodHandle(name="sim-pod", namespace="sim-ns", cluster_id="c1")
    remote = Path("/tmp/remote/requests.jsonl")
    local = tmp_path / "requests.jsonl"

    monkeypatch.setattr(incluster, "scoped_runner", lambda _cid: FakeRunner('{"ok":1}\n'))
    new_offset = await incluster._tail_pod_file_once(pod, remote, local, 0)
    assert new_offset == 9
    assert recorded_cmds[-1][-2:] == ["+1", str(remote)]
    assert local.read_text(encoding="utf-8") == '{"ok":1}\n'

    monkeypatch.setattr(incluster, "scoped_runner", lambda _cid: FakeRunner("next\n"))
    new_offset_2 = await incluster._tail_pod_file_once(pod, remote, local, 42)
    assert new_offset_2 == 47
    assert recorded_cmds[-1][-2:] == ["+43", str(remote)]

    # Symlink target must be rejected without writing.
    real_target = tmp_path / "real.txt"
    real_target.write_text("keep", encoding="utf-8")
    symlink_local = tmp_path / "link.jsonl"
    symlink_local.symlink_to(real_target)
    monkeypatch.setattr(incluster, "scoped_runner", lambda _cid: FakeRunner("hijack\n"))
    rejected_offset = await incluster._tail_pod_file_once(pod, remote, symlink_local, 10)
    assert rejected_offset == 10
    assert real_target.read_text(encoding="utf-8") == "keep"


def test_collector_snapshot_live_summary_and_bounded_memory(tmp_path: Path):
    collector = _make_collector(
        tmp_path,
        arrival_schedule=[0.5, 1.0, 1.5, 2.0, 2.5],
        target_deployments=[{"execution_id": "exec-1", "namespace": "ns-1"}],
    )
    collector.mark_execution_started()

    # Feed > _MAX_BUCKETS worth of timestamps to trigger _compact_buckets().
    # Bucket width starts at 5.0s; index 720 is t=3600s.
    for i in range(12):
        t_ms = (i * 400.0 + 1.0) * 1000.0
        collector._ingest_request_record(
            {
                "request_id": f"r-{i}",
                "s_time": t_ms,
                "e_time": t_ms + 50.0,
                "input_length": 32,
                "output_length": 16,
                "status": 200 if i % 4 != 0 else 500,
                "error": "boom" if i % 4 == 0 else None,
                "first_token_time": 25.0,
                "avg_time_between_tokens": 5.0,
                "s_time_drift": 12.0,
            }
        )

    assert len(collector._buckets) <= _MAX_BUCKETS
    assert collector._bucket_width > 5.0

    # Verify _SNAPSHOT_SERIES_CAP and _ERROR_RING_CAP bounds.
    for i in range(_ERROR_RING_CAP + 25):
        collector._error_ring.append(
            {
                "request_number": i,
                "request_id": i,
                "status_code": 500,
                "category": "5xx",
                "error": "err",
                "started_at_seconds": float(i),
                "latency_ms": 10.0,
                "input_tokens": 1.0,
                "output_tokens": 1.0,
            }
        )
    assert len(collector._error_ring) == _ERROR_RING_CAP

    # Verify _RESERVOIR_CAP thinning keeps rolling_samples bounded.
    for i in range(_RESERVOIR_CAP + 50):
        collector._record_rolling_and_bucket(
            rel_s=5000.0 + (i * 0.0001),
            successful=True,
            output_tokens=1.0,
            ttft_ms=10.0,
            tpot_ms=2.0,
            drift_ms=1.0,
        )
    assert len(collector._rolling_samples) <= _RESERVOIR_CAP

    snap = collector.snapshot()
    summary = collector.live_summary()
    assert snap["task_id"] == "a1b2c3d4"
    assert snap["progress"]["completed"] == collector.completed_count()
    assert len(snap["series"]["client_throughput"]) <= _SNAPSHOT_SERIES_CAP
    assert len(snap["series"]["rolling_latency"]) <= _SNAPSHOT_SERIES_CAP
    assert summary["total_requests"] == collector.completed_count()
    assert "completion_timeline" in summary
    assert "goodput_timeline" in summary
    assert len(collector._buckets[next(iter(collector._buckets))].ttfts) <= _BUCKET_SAMPLE_CAP


@pytest.mark.asyncio
async def test_collector_start_stop_race_safety(tmp_path: Path):
    collector = _make_collector(tmp_path)
    req_path = tmp_path / "requests.jsonl"

    # Calling stop() before start() must permanently prevent start() from spawning tasks.
    await collector.stop()
    assert collector._stopped is True
    await collector.start()
    assert collector._running is False
    assert collector._client_task is None
    assert collector._server_task is None

    # Normal start -> stop drains trailing bytes.
    collector2 = _make_collector(tmp_path)
    await collector2.start()
    assert collector2._running is True
    assert collector2._client_task is not None
    req_path.write_text(
        json.dumps({"request_id": "drain-1", "s_time": 10.0, "e_time": 20.0, "status": 200}) + "\n",
        encoding="utf-8",
    )
    await collector2.stop()
    assert collector2._stopped is True
    assert collector2._running is False
    assert collector2._client_task is None
    assert collector2.completed_count() == 1


def test_collector_alert_hysteresis_on_client_and_server_ticks(tmp_path: Path):
    collector = _make_collector(tmp_path)
    collector._topology_mode = "disaggregated"

    # 20 samples in 15s window with 2 failures (10% >= 5% crit) and high drift (> 1000ms).
    for i in range(20):
        collector._ingest_request_record(
            {
                "request_id": f"h-{i}",
                "s_time": 1000.0 + i * 100.0,
                "e_time": 1050.0 + i * 100.0,
                "input_length": 10,
                "output_length": 5,
                "status": 500 if i < 2 else 200,
                "error": "err" if i < 2 else None,
                "s_time_drift": 1200.0,
            }
        )

    # Server tick alone must NOT advance client streaks (drift_streak stays 0, ERROR_BURST not evaluated).
    collector._server_ring.append(
        {
            "t": 5.0,
            "vllm_running": 4.0,
            "vllm_waiting": 10.0,
            "kv_cache_peak_pct": 92.0,
            "preemptions_rate": 0.0,
            "prefill_waiting": 10.0,
            "decode_waiting": 0.0,
            "prefill_running": 4.0,
            "decode_running": 4.0,
        }
    )
    collector._evaluate_alerts(client_tick=False, server_tick=True)
    assert collector._drift_streak == 0
    assert collector._queue_streak == 1
    assert collector._kv_streak == 1
    assert collector._pd_streak == 1
    codes = {a["code"]: a for a in collector._active_alerts}
    assert "ERROR_BURST" not in codes
    assert "SCHEDULE_DRIFT" not in codes
    assert "QUEUE_SATURATION" not in codes  # needs >= 3 scrapes
    assert "KV_EVICTION_RISK" not in codes  # needs >= 2 scrapes
    assert codes["PD_IMBALANCE"]["severity"] == "warn"  # ratio 11.0 >= 2.5, streak 1 < 3 -> warn

    # Client tick 1: ERROR_BURST triggers immediately (>=20 samples), drift_streak -> 1 (not yet active).
    collector._evaluate_alerts(client_tick=True, server_tick=False)
    assert collector._drift_streak == 1
    codes = {a["code"]: a for a in collector._active_alerts}
    assert codes["ERROR_BURST"]["severity"] == "crit"
    assert "SCHEDULE_DRIFT" not in codes

    # Client tick 2: drift_streak -> 2 -> SCHEDULE_DRIFT crit active.
    collector._evaluate_alerts(client_tick=True, server_tick=False)
    assert collector._drift_streak == 2
    codes = {a["code"]: a for a in collector._active_alerts}
    assert codes["SCHEDULE_DRIFT"]["severity"] == "crit"

    # Server tick 2: kv_streak -> 2 (KV_EVICTION_RISK warn), queue_streak -> 2 (still not active).
    collector._evaluate_alerts(client_tick=False, server_tick=True)
    codes = {a["code"]: a for a in collector._active_alerts}
    assert codes["KV_EVICTION_RISK"]["severity"] == "warn"
    assert "QUEUE_SATURATION" not in codes

    # Server tick 3: queue_streak -> 3 (QUEUE_SATURATION crit since waiting >= 2*running), pd_streak -> 3 (crit).
    collector._evaluate_alerts(client_tick=False, server_tick=True)
    codes = {a["code"]: a for a in collector._active_alerts}
    assert codes["QUEUE_SATURATION"]["severity"] == "crit"
    assert codes["PD_IMBALANCE"]["severity"] == "crit"


def test_collector_get_live_issues_filtering_sorting_and_legacy_mode(tmp_path: Path):
    collector = _make_collector(tmp_path)
    records = [
        {"request_id": "a", "s_time": 100.0, "e_time": 120.0, "status": 404, "error": "not found"},
        {"request_id": "b", "s_time": 200.0, "e_time": 220.0, "status": 502, "error": "bad gateway Bearer tok123"},
        {"request_id": "c", "s_time": 300.0, "e_time": 320.0, "status": "timeout", "timeout": "Request timed out"},
        {"request_id": "d", "s_time": 400.0, "e_time": 420.0, "status": None, "error": "weird failure"},
    ]
    for rec in records:
        collector._ingest_request_record(rec)
    collector._ingest_stdout_line("Request#9::(10|0) error: connection refused")

    all_newest = collector.get_live_issues(status_code="all", sort="newest")
    assert all_newest.total == 5
    assert [item.request_number for item in all_newest.items] == [5, 4, 3, 2, 1]
    assert all_newest.counts_by_code["4xx"] == 1
    assert all_newest.counts_by_code["5xx"] == 1
    assert all_newest.counts_by_code["timeout"] == 1
    assert all_newest.counts_by_code["transport"] == 1
    assert all_newest.counts_by_code["unknown"] == 1
    assert all_newest.counts_by_code["502"] == 1

    assert collector.get_live_issues(status_code="4xx").total == 1
    assert collector.get_live_issues(status_code="5xx").total == 1
    assert collector.get_live_issues(status_code="timeout").total == 1
    assert collector.get_live_issues(status_code="transport").total == 1
    assert collector.get_live_issues(status_code="unknown").total == 1

    numeric_502 = collector.get_live_issues(status_code="502", sort="request_number", include_category=False)
    assert numeric_502.total == 1
    assert numeric_502.items[0].status_code == 502
    assert numeric_502.items[0].category is None
    assert "tok123" not in (numeric_502.items[0].error or "")
    assert "Bearer [REDACTED]" in (numeric_502.items[0].error or "")


@pytest.mark.asyncio
async def test_service_o1_active_collector_polling_paths(tmp_path: Path, monkeypatch):
    task = _make_task("0123abcd", status="running", backend="aiperf")
    collector = _make_collector(tmp_path, task=task)
    collector._ingest_request_record(
        {
            "request_id": "req-o1",
            "s_time": 100.0,
            "e_time": 200.0,
            "input_length": 16,
            "output_length": 8,
            "status": 500,
            "error": "server error",
        }
    )

    live_telemetry_registry.register(task.id, collector)
    try:

        async def _fake_load_task(tid: str):
            return task if tid == task.id else None

        def _forbidden_disk_parse(*_args, **_kwargs):
            raise AssertionError("Disk artifact parser must not be called when active collector is registered")

        monkeypatch.setattr(service, "load_task", _fake_load_task)
        monkeypatch.setattr(service, "_repository_list_ids", lambda: [task.id])
        monkeypatch.setattr(service, "_legacy_task_ids", lambda: [])
        monkeypatch.setattr(service, "live_summary_from_artifacts", _forbidden_disk_parse)
        monkeypatch.setattr(
            AIPerfBackend,
            "response_code_issues_from_artifacts",
            _forbidden_disk_parse,
        )

        got = await service.get_task(task.id)
        assert got is not None
        assert got.live_summary is not None
        assert got.live_summary["total_requests"] == 1

        page = await service.list_tasks()
        assert page.total == 1
        assert page.tasks[0].live_summary is not None
        assert page.tasks[0].live_summary["total_requests"] == 1

        issues_page = await service.get_response_code_issues(task.id, "5xx")
        assert issues_page.total == 1
        assert issues_page.items[0].category == "5xx"
        assert issues_page.counts_by_code["5xx"] == 1
    finally:
        live_telemetry_registry.unregister(task.id)


def test_collector_burst_arrivals_delayed_completions_and_aiperf_format(tmp_path: Path):
    # 1. Trace-Replayer requests.jsonl: burst arrivals in 0..5s, delayed completions in buckets 1, 3, 5 (sparse gaps at 2, 4)
    collector = _make_collector(tmp_path)
    records = [
        {
            "request_id": "r1",
            "s_time": 1000.0,
            "e_time": 7500.0,
            "input_length": 100,
            "output_length": 20,
            "status": 200,
            "first_token_time": 150.0,
            "avg_time_between_tokens": 12.0,
            "total_time": 6500.0,
            "s_time_drift": 15.0,
        },
        {
            "request_id": "r2",
            "s_time": 2000.0,
            "e_time": 17500.0,
            "input_length": 120,
            "output_length": 30,
            "status": 200,
            "first_token_time": 250.0,
            "avg_time_between_tokens": 18.0,
            "total_time": 15500.0,
            "s_time_drift": 25.0,
        },
        {
            "request_id": "r3",
            "s_time": 3000.0,
            "e_time": 27500.0,
            "input_length": 140,
            "output_length": 40,
            "status": 200,
            "first_token_time": 350.0,
            "avg_time_between_tokens": 22.0,
            "total_time": 24500.0,
            "s_time_drift": 35.0,
        },
    ]
    for rec in records:
        collector._ingest_request_record(rec)

    snap = collector.snapshot()
    lat = snap["series"]["rolling_latency"]
    thr = snap["series"]["client_throughput"]
    # Contiguous 5s buckets 0..5 with zero sparse-bucket gaps
    assert [pt["t"] for pt in lat] == [2.5, 7.5, 12.5, 17.5, 22.5, 27.5]
    assert [pt["rps"] for pt in thr] == [0.0, 0.2, 0.0, 0.2, 0.0, 0.2]

    # Bucket 0 (arrivals only): no completed latency, drift populated
    assert lat[0]["ttft_p50_ms"] is None
    assert lat[0]["tpot_p50_ms"] is None
    assert lat[0]["e2e_p50_ms"] is None
    assert lat[0]["drift_p90_ms"] == 35.0

    # Completion buckets 1, 3, 5: TTFT/TPOT/E2E populated, drift None
    for idx, exp_ttft, exp_tpot, exp_e2e in (
        (1, 150.0, 12.0, 6500.0),
        (3, 250.0, 18.0, 15500.0),
        (5, 350.0, 22.0, 24500.0),
    ):
        assert lat[idx]["ttft_p50_ms"] == exp_ttft
        assert lat[idx]["tpot_p50_ms"] == exp_tpot
        assert lat[idx]["e2e_p50_ms"] == exp_e2e
        assert lat[idx]["drift_p90_ms"] is None

    summary = collector.live_summary()
    assert [b["arrived_requests"] for b in summary["completion_timeline"]] == [3, 0, 0, 0, 0, 0]
    assert [b["completed_requests"] for b in summary["completion_timeline"]] == [0, 1, 0, 1, 0, 1]

    # 2. AIPerf profile_export.jsonl format (metadata.request_start_ns / request_end_ns + metrics.*)
    aiperf_collector = _make_collector(tmp_path, task=_make_task("b2c3d4e5", backend="aiperf"))
    origin_ns = 1_795_597_273_000_000_000
    aiperf_collector._ingest_request_record(
        {
            "metadata": {
                "benchmark_phase": "warmup",
                "request_start_ns": origin_ns,
                "request_end_ns": origin_ns + 1_000_000_000,
            },
            "metrics": {"time_to_first_token": {"value": 999.0}},
        }
    )
    assert aiperf_collector.completed_count() == 0

    aiperf_collector._ingest_request_record(
        {
            "metadata": {
                "request_id": "ai-1",
                "benchmark_phase": "profiling",
                "request_start_ns": origin_ns,
                "request_end_ns": origin_ns + 16_000_000_000,
            },
            "metrics": {
                "input_sequence_length": {"value": 256},
                "output_sequence_length": {"value": 64},
                "time_to_first_token": {"value": 310.0},
                "inter_token_latency": {"value": 24.5},
                "request_latency": {"value": 16000.0},
            },
        }
    )
    assert aiperf_collector.completed_count() == 1
    assert aiperf_collector._successful_requests == 1
    aiperf_lat = aiperf_collector.snapshot()["series"]["rolling_latency"]
    assert aiperf_lat[0]["ttft_p50_ms"] is None
    assert aiperf_lat[3]["t"] == 17.5
    assert aiperf_lat[3]["ttft_p50_ms"] == 310.0
    assert aiperf_lat[3]["tpot_p50_ms"] == 24.5
    assert aiperf_lat[3]["e2e_p50_ms"] == 16000.0


def test_collector_schedule_drift_alert_uses_aiperf_guidance(tmp_path: Path):
    for idx, backend in enumerate(("aiperf", "trace-replayer")):
        collector = _make_collector(tmp_path, task=_make_task(f"bb00000{idx}", backend=backend))
        collector._record_rolling_and_bucket(
            rel_s=1.0,
            arrived_s=1.0,
            successful=True,
            output_tokens=10.0,
            ttft_ms=50.0,
            tpot_ms=10.0,
            drift_ms=600.0,
        )
        collector._evaluate_alerts(client_tick=True, server_tick=False)
        collector._evaluate_alerts(client_tick=True, server_tick=False)
        drift_alert = next(a for a in collector._active_alerts if a["code"] == "SCHEDULE_DRIFT")
        assert "AIPerf concurrency" in drift_alert["message"]
        assert "producers/threads" not in drift_alert["message"]


def test_redact_secret_text_and_command_for_log_handle_dotted_delegated_tokens():
    from llm_d_lens.simulation.backends.base import command_for_log
    from llm_d_lens.simulation.telemetry_live import redact_secret_text

    delegated = "lens-mk-sel.eyJ2IjoxLCJ0eXAiOiJkZWxlZ2F0ZWRfcnVuIn0.abc_123-XYZ"
    redacted_sentence = redact_secret_text(f"Token {delegated} failed.")
    assert delegated not in redacted_sentence
    assert "eyJ2" not in redacted_sentence
    assert redacted_sentence == "Token [REDACTED] failed."

    redacted_flag = redact_secret_text(f"aiperf --api-key={delegated} --model qwen")
    assert delegated not in redacted_flag
    assert "--api-key [REDACTED]" in redacted_flag

    logged_space = command_for_log(
        "aiperf", ["profile", "--api-key", delegated, "--url", "http://u:p@host:8000/v1?x=1"]
    )
    assert delegated not in logged_space
    assert "<redacted>" in logged_space
    assert "u:p@" not in logged_space

    logged_eq = command_for_log("aiperf", ["profile", f"--api-key={delegated}"])
    assert delegated not in logged_eq
    assert "--api-key=<redacted>" in logged_eq


@pytest.mark.asyncio
async def test_incluster_wraps_stdin_omits_pod_env_and_redacts_stderr(tmp_path: Path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from llm_d_lens.simulation import process as sim_process
    from llm_d_lens.simulation.errors import SimulationConfigurationError, SimulationExecutionError

    delegated = "lens-mk-sel.eyJ2IjoxLCJ0aWQiOiJtYXQtMSJ9.secretSig123"
    cmd = incluster._pod_exec_command(
        "aiperf",
        ["--model", "m"],
        executable_copied=True,
        env={"OPENAI_API_KEY": delegated},
    )
    assert f"export OPENAI_API_KEY={delegated}" in cmd
    with pytest.raises(SimulationConfigurationError, match="Invalid environment variable name"):
        incluster._pod_exec_command("aiperf", [], executable_copied=True, env={"BAD;KEY": "v"})

    pod = incluster._PodHandle("pod-1", "ns", "cluster-1")
    create_calls: list[dict] = []

    async def fake_create_pod(namespace, cluster_id, image, timeout_seconds, extra_env=None):
        create_calls.append({"namespace": namespace, "extra_env": extra_env})
        return pod

    spawn_calls: list[dict] = []
    written_stdin: list[bytes] = []

    class _FakeStdin:
        def __init__(self, *, fail_broken_pipe: bool = False) -> None:
            self.fail_broken_pipe = fail_broken_pipe
            self.closed = False

        def write(self, data: bytes) -> None:
            written_stdin.append(data)
            if self.fail_broken_pipe:
                raise BrokenPipeError("broken pipe")

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    class _FakeStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, _n: int) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeProcess:
        def __init__(self, stderr_bytes: bytes, *, fail_broken_pipe: bool = False) -> None:
            self.stdin = _FakeStdin(fail_broken_pipe=fail_broken_pipe)
            self.stdout = _FakeStream([])
            self.stderr = _FakeStream([stderr_bytes])
            self.returncode = 1

        async def wait(self) -> int:
            return self.returncode

    async def fake_spawn(argv, **kwargs):
        spawn_calls.append({"argv": list(argv), "stdin": kwargs.get("stdin"), "env": kwargs.get("env")})
        return _FakeProcess(f"Authorization failed for {delegated}\n".encode())

    monkeypatch.setattr(incluster, "_create_pod", fake_create_pod)
    monkeypatch.setattr(incluster, "_wait_pod_running", AsyncMock())
    monkeypatch.setattr(incluster, "_pod_mkdirs", AsyncMock())
    monkeypatch.setattr(incluster, "_copy_into_pod", AsyncMock())
    copy_out = AsyncMock(return_value=True)
    monkeypatch.setattr(incluster, "_copy_out_of_pod", copy_out)
    monkeypatch.setattr(incluster, "_delete_pod", AsyncMock())
    monkeypatch.setattr(incluster, "kubeconfig_environment", lambda _cid: {"KUBECONFIG": "/tmp/kc"})
    monkeypatch.setattr(incluster, "spawn", fake_spawn)

    ctx = sim_process.RunContext(asyncio.Event(), lambda *_a: None, lambda *_a: None)
    with pytest.raises(SimulationExecutionError) as exc_info:
        await incluster.execute_command_in_pod(
            namespace="ns",
            cluster_id="cluster-1",
            task_dir=tmp_path,
            executable="aiperf",
            args=["--api-key", delegated],
            artifact_dir=tmp_path / "artifacts",
            timeout_seconds=30,
            context=ctx,
            env={"OPENAI_API_KEY": delegated},
        )

    assert create_calls == [{"namespace": "ns", "extra_env": None}]
    assert spawn_calls[0]["argv"] == ["kubectl", "exec", "-i", "-n", "ns", "pod-1", "--", "sh", "-s"]
    assert spawn_calls[0]["stdin"] == asyncio.subprocess.PIPE
    assert spawn_calls[0]["env"] == {"KUBECONFIG": "/tmp/kc"}
    script_text = written_stdin[0].decode("utf-8")
    assert script_text.startswith("{\n")
    assert script_text.endswith("\n} </dev/null\n")
    assert delegated in script_text
    assert delegated not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # Also verify BrokenPipeError on stdin is suppressed, stdin.close() still runs, and process.execute_command redacts stderr
    broken_procs: list[_FakeProcess] = []

    async def fake_broken_pipe_spawn(argv, **kwargs):
        proc = _FakeProcess(f"broken {delegated}\n".encode(), fail_broken_pipe=True)
        broken_procs.append(proc)
        return proc

    monkeypatch.setattr(incluster, "spawn", fake_broken_pipe_spawn)
    with pytest.raises(SimulationExecutionError) as broken_exc:
        await incluster.execute_command_in_pod(
            namespace="ns",
            cluster_id="cluster-1",
            task_dir=tmp_path,
            executable="aiperf",
            args=[],
            artifact_dir=tmp_path / "artifacts2",
            timeout_seconds=30,
            context=ctx,
            env={"OPENAI_API_KEY": delegated},
        )
    assert broken_procs[0].stdin.closed is True
    assert delegated not in str(broken_exc.value)

    monkeypatch.setattr(sim_process, "spawn", fake_broken_pipe_spawn)
    with pytest.raises(SimulationExecutionError) as proc_exc:
        await sim_process.execute_command(
            "aiperf",
            [],
            tmp_path / "host-artifacts",
            30,
            ctx,
        )
    assert delegated not in str(proc_exc.value)
    assert "[REDACTED]" in str(proc_exc.value)

    # A failed in-pod run surfaces the per-request failure reason (collected
    # from the pod's artifacts) rather than the readiness sentinel/kubectl noise.
    detail_dir = tmp_path / "artifacts-detail"
    detail_dir.mkdir()
    (detail_dir / "profile_export.jsonl").write_text(
        "\n".join(json.dumps(_per_request_404_record()) for _ in range(2)) + "\n",
        encoding="utf-8",
    )

    async def fake_sentinel_spawn(argv, **kwargs):
        return _FakeProcess(f"{incluster._TOOL_READY_SENTINEL}\ncommand terminated with exit code 1\n".encode())

    monkeypatch.setattr(incluster, "spawn", fake_sentinel_spawn)
    copy_out.reset_mock()
    with pytest.raises(SimulationExecutionError) as detail_exc:
        await incluster.execute_command_in_pod(
            namespace="ns",
            cluster_id="cluster-1",
            task_dir=tmp_path,
            executable="aiperf",
            args=[],
            artifact_dir=detail_dir,
            timeout_seconds=30,
            context=ctx,
        )
    detail_text = str(detail_exc.value)
    assert "All 2 requests failed: HTTP 404 Model not found — no model service for 'Qwen/Qwen3-0.6B'" in detail_text
    assert incluster._TOOL_READY_SENTINEL not in detail_text
    assert "command terminated" not in detail_text
    # The failure path copies once; the outer finally must not copy again.
    assert copy_out.await_count == 1


def _per_request_404_record() -> dict:
    return {
        "metadata": {"benchmark_phase": "profiling"},
        "metrics": {},
        "error": {
            "code": 404,
            "type": "Not Found",
            "message": json.dumps(
                {
                    "type": "about:blank",
                    "status": 404,
                    "title": "Model not found",
                    "detail": "no model service for 'Qwen/Qwen3-0.6B'",
                    "code": "model_not_found",
                }
            ),
        },
    }


def test_failure_detail_prefers_per_request_error_and_strips_sentinel(tmp_path: Path):
    from llm_d_lens.simulation.process import failure_detail

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    stderr_path = artifact_dir / "stderr.log"
    stderr_path.write_text(
        f"{incluster._TOOL_READY_SENTINEL}\ncommand terminated with exit code 1\n",
        encoding="utf-8",
    )
    (artifact_dir / "stdout.log").write_text(
        "14:24:34.558 ERROR    All 174 inference request(s) failed; no successful responses were collected. "
        "(system_controller.py:2739)\n",
        encoding="utf-8",
    )
    (artifact_dir / "profile_export.jsonl").write_text(
        "\n".join(json.dumps(_per_request_404_record()) for _ in range(174)) + "\n",
        encoding="utf-8",
    )

    detail = failure_detail(
        artifact_dir,
        stderr_path=stderr_path,
        ignore_markers=(incluster._TOOL_READY_SENTINEL,),
    )

    assert detail == "All 174 requests failed: HTTP 404 Model not found — no model service for 'Qwen/Qwen3-0.6B'"
    assert incluster._TOOL_READY_SENTINEL not in detail
    assert "command terminated" not in detail


def test_failure_detail_redacts_before_truncating_the_stderr_tail(tmp_path: Path):
    from llm_d_lens.simulation.process import failure_detail

    delegated = "lens-mk-sel.eyJ2IjoxLCJ0aWQiOiJtYXQtMSJ9.secretSig123"
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    stderr_path = artifact_dir / "stderr.log"
    # The secret sits across the truncation boundary; a truncate-then-redact
    # path would keep an unrecognizable token suffix.
    stderr_path.write_text("A" * 590 + delegated + "B" * 100, encoding="utf-8")

    detail = failure_detail(artifact_dir, stderr_path=stderr_path)

    assert delegated not in detail
    assert "secretSig123" not in detail
    assert "[REDACTED]" in detail


def test_failure_detail_falls_back_to_final_tool_error_without_per_request_artifacts(tmp_path: Path):
    from llm_d_lens.simulation.process import failure_detail

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    stderr_path = artifact_dir / "stderr.log"
    stderr_path.write_text(f"{incluster._TOOL_READY_SENTINEL}\n", encoding="utf-8")
    (artifact_dir / "stdout.log").write_text(
        "14:24:34.558 ERROR    All 174 inference request(s) failed; no successful responses were collected. "
        "(system_controller.py:2739)\n",
        encoding="utf-8",
    )

    detail = failure_detail(artifact_dir, stderr_path=stderr_path, ignore_markers=(incluster._TOOL_READY_SENTINEL,))

    assert detail.startswith("All 174 inference request(s) failed")
    assert incluster._TOOL_READY_SENTINEL not in detail


def _forbid_k8s_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_d_lens.monitoring.profiling import service as profiling_service

    async def _boom(*_args, **_kwargs):
        raise AssertionError("Kubernetes API must not be called in live telemetry polling")

    monkeypatch.setattr(profiling_service, "list_resources", _boom)
    if hasattr(profiling_service, "_discover_epp_service"):
        monkeypatch.setattr(profiling_service, "_discover_epp_service", _boom)


def _fake_prom_cm():
    import contextlib

    @contextlib.asynccontextmanager
    async def _cm(_endpoint, timeout=5.0):
        yield object()

    return _cm


@pytest.mark.asyncio
async def test_poll_prometheus_uses_1m_window_pod_scoping_and_new_engine_queries(tmp_path: Path, monkeypatch):
    assert not hasattr(telemetry_live, "list_resources")
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())

    async def _fake_prom_ep(_cluster_id):
        return SimpleNamespace(source="prometheus")

    monkeypatch.setattr(telemetry_live, "_prometheus_endpoint", _fake_prom_ep)

    # 1. Target resolution: _resolve_server_target intact, multi-ns Model Service, and in-cluster .svc fallback
    multi_task = _make_task(
        "cc000001",
        backend="aiperf",
        endpoint_mode="deployment",
        endpoint_cluster_id="c1",
        endpoint_namespace="ns-a",
    )
    multi_collector = _make_collector(
        tmp_path,
        task=multi_task,
        target_deployments=[
            {"execution_id": "e1", "cluster_id": "c1", "namespace": "ns-a"},
            {"execution_id": "e2", "cluster_id": "c1", "namespace": "ns-b"},
            {"execution_id": "e3", "cluster_id": "c2", "namespace": "ns-other"},
        ],
    )
    assert multi_collector._resolve_server_target() == ("c1", "ns-a")
    assert multi_collector._resolve_server_targets() == ("c1", "ns-a", ["ns-a", "ns-b"])

    svc_task = _make_task(
        "cc000002",
        backend="aiperf",
        endpoint_mode="in-cluster",
        endpoint_cluster_id="c1",
        endpoint_namespace=None,
        endpoint_url="http://router-svc.prod-llm.svc.cluster.local:8000/v1",
    )
    assert _make_collector(tmp_path, task=svc_task)._resolve_server_targets() == ("c1", "prod-llm", ["prod-llm"])

    bad_svc_task = _make_task(
        "cc000003",
        backend="aiperf",
        endpoint_mode="in-cluster",
        endpoint_cluster_id="c1",
        endpoint_namespace=None,
        endpoint_url="http://router-svc.Invalid_NS.svc:8000/v1",
    )
    assert _make_collector(tmp_path, task=bad_svc_task)._resolve_server_targets() == ("c1", None, [])

    # 2. Multi-namespace disaggregated discovery, decode-only client_bridge_matcher, [1m] window,
    #    role_matcher with ns_filter, TPOT/EPP `or` fallbacks, and >= 0 clamping
    discovered_calls: list[str] = []

    async def _discover_multi(ns: str, _cid: str | None) -> dict[str, list[str]]:
        discovered_calls.append(ns)
        if ns == "ns-a":
            return {"epp": ["epp-a"], "prefill": ["prefill-0"], "decode": []}
        return {"epp": [], "prefill": [], "decode": ["decode-0"]}

    monkeypatch.setattr(telemetry_live, "_discover_components", _discover_multi)

    seen_queries: list[str] = []

    async def _fake_query(_client, expr: str):
        seen_queries.append(expr)
        if "vllm:num_requests_running" in expr and "prefill-0" in expr and "decode-0" not in expr:
            return [{"value": [0, "3"]}]
        if "vllm:num_requests_running" in expr and "decode-0" in expr:
            return [{"value": [0, "5"]}]
        if "vllm:num_requests_waiting" in expr:
            return [{"value": [0, "1"]}]
        if "vllm:kv_cache_usage_perc" in expr:
            return [{"value": [0, "0.42"]}]
        if "llm_d_epp_request_total" in expr and "or" in expr:
            return [{"value": [0, "-0.5"]}]  # clamped >= 0.0
        if "vllm:time_to_first_token_seconds" in expr:
            if "prefill-0" in expr and "decode-0" not in expr:
                return [{"value": [0, "30.5"]}]
            return [{"value": [0, "45.5"]}]
        if "vllm:inter_token_latency_seconds" in expr:
            return [{"value": [0, "12.25"]}]
        if "vllm:e2e_request_latency_seconds" in expr:
            if "prefill-0" in expr and "decode-0" not in expr:
                return [{"value": [0, "120.0"]}]
            return [{"value": [0, "300.0"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)
    await multi_collector._poll_prometheus()

    assert discovered_calls == ["ns-a", "ns-b"]
    assert multi_collector._topology_mode == "disaggregated"
    # [1m] rate window used on existing and new queries (no [30s])
    assert all("[30s]" not in q for q in seen_queries)
    prefix_q = next(q for q in seen_queries if "vllm:prefix_cache_hits_total" in q)
    preempt_q = next(q for q in seen_queries if "vllm:num_preemptions_total" in q)
    epp_p90_q = next(q for q in seen_queries if "llm_d_epp_scheduler_e2e_duration_seconds_bucket" in q)
    assert "[1m]" in prefix_q and "[1m]" in preempt_q and "[1m]" in epp_p90_q

    # Multi-ns ns_filter in disaggregated role_matcher and EPP query
    assert 'namespace=~"ns-a|ns-b"' in epp_p90_q
    prefill_run_q = next(
        q
        for q in seen_queries
        if q.startswith("sum(vllm:num_requests_running") and "prefill-0" in q and "decode-0" not in q
    )
    assert 'namespace=~"ns-a|ns-b"' in prefill_run_q

    # engine_matcher covers prefill+decode, while client_bridge_matcher scopes to decode-only
    assert "decode-0" in prefix_q and "prefill-0" in prefix_q
    srv_ttft_q = next(q for q in seen_queries if "vllm:time_to_first_token_seconds_bucket" in q)
    assert "decode-0" in srv_ttft_q and "prefill-0" not in srv_ttft_q
    assert "> 0)" in srv_ttft_q

    # TPOT `or` ITL fallback + `> 0` rate guard
    tpot_q = next(q for q in seen_queries if "vllm:time_per_output_token_seconds_bucket" in q)
    assert "vllm:inter_token_latency_seconds_bucket" in tpot_q
    assert " or " in tpot_q

    # EPP fallback for srv_rps & srv_output_tok_s uses ns_matcher without pod filter
    srv_rps_q = next(q for q in seen_queries if "vllm:request_success_total" in q and "finished_reason" not in q)
    assert 'llm_d_epp_request_total{namespace=~"ns-a|ns-b"}' in srv_rps_q
    srv_tok_q = next(q for q in seen_queries if "vllm:generation_tokens_total" in q)
    assert 'llm_d_epp_request_output_tokens_sum{namespace=~"ns-a|ns-b"}' in srv_tok_q

    latest = multi_collector._server_ring[-1]
    assert latest["srv_rps"] == 0.0  # clamped from -0.5
    assert latest["prefill_ttft_p50_ms"] == 30.5
    assert latest["decode_ttft_p50_ms"] == 45.5
    assert latest["srv_ttft_p50_ms"] == 76.0  # prefill_ttft + decode_ttft
    assert latest["prefill_e2e_p50_ms"] == 120.0
    assert latest["decode_e2e_p50_ms"] == 300.0
    assert latest["srv_e2e_p50_ms"] == 420.0  # prefill_e2e + decode_e2e
    assert latest["srv_tpot_p50_ms"] == 12.25
    assert multi_collector._prometheus_available is True

    # 2b. Disaggregated decode-only fallback when prefill TTFT/E2E queries return empty
    async def _decode_only_query(_client, expr: str):
        if "vllm:time_to_first_token_seconds" in expr and "decode-0" in expr:
            return [{"value": [0, "45.5"]}]
        if "vllm:e2e_request_latency_seconds" in expr and "decode-0" in expr:
            return [{"value": [0, "300.0"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _decode_only_query)
    await multi_collector._poll_prometheus()
    fallback_latest = multi_collector._server_ring[-1]
    assert fallback_latest["prefill_ttft_p50_ms"] is None
    assert fallback_latest["decode_ttft_p50_ms"] == 45.5
    assert fallback_latest["srv_ttft_p50_ms"] == 45.5
    assert fallback_latest["prefill_e2e_p50_ms"] is None
    assert fallback_latest["decode_e2e_p50_ms"] == 300.0
    assert fallback_latest["srv_e2e_p50_ms"] == 300.0
    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    # 3. Aggregated mode + empty discovery fallback
    agg_task = _make_task("cc000004", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="agg-ns")
    agg_collector = _make_collector(tmp_path, task=agg_task)
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": [], "prefill": [], "decode": []}),
    )
    seen_queries.clear()
    await agg_collector._poll_prometheus()
    agg_ttft_q = next(q for q in seen_queries if "vllm:time_to_first_token_seconds_bucket" in q)
    assert 'namespace="agg-ns"' in agg_ttft_q
    assert "pod=~" not in agg_ttft_q

    # 4. Transition-gated _had_engine_metrics rollover reset (no 5s storm when ServiceMonitor disabled)
    mono_clock = {"t": 100.0}
    monkeypatch.setattr(telemetry_live.time, "monotonic", lambda: mono_clock["t"])
    disc_count = {"n": 0}

    async def _count_discover(_ns: str, _cid: str | None) -> dict[str, list[str]]:
        disc_count["n"] += 1
        return {"epp": [], "prefill": [], "decode": ["pod-1"]}

    monkeypatch.setattr(telemetry_live, "_discover_components", _count_discover)

    # Disabled ServiceMonitor: engine metrics always None -> discovery runs once in 30s, never storms
    disabled_collector = _make_collector(
        tmp_path,
        task=_make_task("cc000005", endpoint_mode="deployment", endpoint_namespace="ns-dis"),
    )
    monkeypatch.setattr(telemetry_live, "_prom_query", lambda _c, _q: _async_val([]))
    await disabled_collector._poll_prometheus()
    mono_clock["t"] = 105.0
    await disabled_collector._poll_prometheus()
    mono_clock["t"] = 110.0
    await disabled_collector._poll_prometheus()
    assert disc_count["n"] == 1
    assert disabled_collector._had_engine_metrics is False

    # Active -> empty rollover: triggers single-shot reset so next tick re-discovers immediately
    disc_count["n"] = 0
    rollover_collector = _make_collector(
        tmp_path,
        task=_make_task("cc000006", endpoint_mode="deployment", endpoint_namespace="ns-roll"),
    )

    async def _active_query(_client, expr: str):
        if "vllm:num_requests_running" in expr:
            return [{"value": [0, "2"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _active_query)
    mono_clock["t"] = 200.0
    await rollover_collector._poll_prometheus()
    assert disc_count["n"] == 1
    assert rollover_collector._had_engine_metrics is True

    # Pods roll over -> old pod filter yields all-None -> single-shot reset of _last_discovery_mono
    monkeypatch.setattr(telemetry_live, "_prom_query", lambda _c, _q: _async_val([]))
    mono_clock["t"] = 205.0
    await rollover_collector._poll_prometheus()
    assert disc_count["n"] == 1  # still within 30s TTL on that tick
    assert rollover_collector._last_discovery_mono == 0.0
    assert rollover_collector._had_engine_metrics is False

    # Next 5s tick re-discovers immediately, and only once while still empty
    mono_clock["t"] = 210.0
    await rollover_collector._poll_prometheus()
    mono_clock["t"] = 215.0
    await rollover_collector._poll_prometheus()
    assert disc_count["n"] == 2


async def _async_val(val):
    return val


def test_server_fallback_bridges_all_four_surfaces_when_client_records_buffered(tmp_path: Path, monkeypatch):
    task = _make_task(
        "cc000007",
        backend="aiperf",
        endpoint_mode="deployment",
        duration_seconds=100,
        backend_options={"warmup_seconds": 0.0},
    )
    collector = _make_collector(tmp_path, task=task, arrival_schedule=[float(i) for i in range(100)])
    collector.mark_execution_started()
    monkeypatch.setattr(collector, "_elapsed_seconds", lambda: 25.0)

    # Sample 1: EPP-only fallback (no vLLM metrics) -> failed_rps must stay None
    collector._server_ring.append(
        {
            "t": 5.0,
            "epp_running": 4.0,
            "srv_rps": 2.5,
            "srv_output_tok_s": 80.0,
            "srv_failed_rps": None,
            "vllm_running": None,
            "vllm_waiting": None,
        }
    )
    snap_epp = collector.snapshot()
    assert snap_epp["telemetry_status"]["client_telemetry_source"] == "server_fallback"
    assert snap_epp["progress"]["in_flight"] == 4
    assert snap_epp["series"]["client_throughput"][0]["failed_rps"] is None
    assert snap_epp["progress"]["percent"] == 25.0  # elapsed/duration, not 0.0%

    # Sample 2: full vLLM + latency metrics -> failed_rps defaults to 0.0 when None
    collector._server_ring.append(
        {
            "t": 10.0,
            "vllm_running": 6.0,
            "vllm_waiting": 2.0,
            "kv_cache_peak_pct": 55.0,
            "srv_rps": 12.5,
            "srv_failed_rps": None,
            "srv_output_tok_s": 420.5,
            "srv_ttft_p50_ms": 80.0,
            "srv_ttft_p90_ms": 140.0,
            "srv_tpot_p50_ms": 18.0,
            "srv_tpot_p90_ms": 26.0,
            "srv_e2e_p50_ms": 950.0,
            "srv_e2e_p90_ms": 1500.0,
        }
    )
    snap = collector.snapshot()
    assert snap["telemetry_status"]["client_telemetry_source"] == "server_fallback"
    assert snap["progress"]["in_flight"] == 8
    assert snap["progress"]["percent"] == 25.0
    assert snap["progress"]["completed"] == 0
    assert snap["progress"]["successful"] == 0
    assert snap["progress"]["failed"] == 0
    assert snap["kpis"]["total_requests"] == 0
    assert snap["kpis"]["total_output_tokens"] == 0
    assert snap["kpis"]["error_counts"] == {"all": 0, "4xx": 0, "5xx": 0, "timeout": 0, "transport": 0, "unknown": 0}
    assert snap["kpis"]["throughput_rps"] == 12.5
    assert snap["kpis"]["output_tok_per_s"] == 420.5
    assert snap["kpis"]["ttft_p50_ms"] == 80.0
    assert snap["kpis"]["ttft_p90_ms"] == 140.0
    assert snap["kpis"]["tpot_p50_ms"] == 18.0
    assert snap["kpis"]["tpot_p90_ms"] == 26.0

    thr = snap["series"]["client_throughput"]
    lat = snap["series"]["rolling_latency"]
    assert len(thr) == 2
    assert thr[1]["rps"] == 12.5
    assert thr[1]["failed_rps"] == 0.0
    assert thr[1]["output_tok_s"] == 420.5
    assert thr[1]["in_flight"] == 8
    assert len(lat) == 1
    assert lat[0]["ttft_p50_ms"] == 80.0
    assert lat[0]["tpot_p90_ms"] == 26.0
    assert lat[0]["drift_p90_ms"] is None


def test_client_records_authoritative_and_clean_transition_no_double_counting(tmp_path: Path):
    task = _make_task("cc000008", backend="aiperf", endpoint_mode="deployment", duration_seconds=60)
    collector = _make_collector(tmp_path, task=task, arrival_schedule=[0.5, 1.0, 1.5, 2.0])
    collector.mark_execution_started()

    # Phase 1: server_fallback active
    collector._server_ring.append(
        {
            "t": 5.0,
            "vllm_running": 9.0,
            "vllm_waiting": 1.0,
            "srv_rps": 99.0,
            "srv_output_tok_s": 999.0,
            "srv_ttft_p50_ms": 500.0,
            "srv_tpot_p50_ms": 50.0,
        }
    )
    snap_before = collector.snapshot()
    assert snap_before["telemetry_status"]["client_telemetry_source"] == "server_fallback"
    assert snap_before["kpis"]["throughput_rps"] == 99.0
    summary_before = collector.live_summary()
    assert summary_before["telemetry_source"] == "server_fallback"
    assert summary_before["total_requests"] == 0
    assert len(summary_before["completion_timeline"]) == 1
    assert summary_before["throughput_rps"] == 99.0

    # Phase 2: client record arrives -> atomic switch to "client" with zero mixing
    collector._ingest_request_record(
        {
            "request_id": "c-1",
            "s_time": 1000.0,
            "e_time": 2000.0,
            "input_length": 20,
            "output_length": 10,
            "status": 200,
            "first_token_time": 40.0,
            "avg_time_between_tokens": 8.0,
            "total_time": 1000.0,
        }
    )
    snap_after = collector.snapshot()
    assert snap_after["telemetry_status"]["client_telemetry_source"] == "client"
    assert snap_after["progress"]["completed"] == 1
    assert snap_after["progress"]["percent"] == 25.0  # 1 / 4 expected
    assert snap_after["kpis"]["ttft_p50_ms"] == 40.0
    assert snap_after["kpis"]["tpot_p50_ms"] == 8.0
    assert snap_after["kpis"]["throughput_rps"] != 99.0
    assert all(pt["rps"] != 99.0 for pt in snap_after["series"]["client_throughput"])
    assert all(pt["ttft_p50_ms"] != 500.0 for pt in snap_after["series"]["rolling_latency"])
    summary_after = collector.live_summary()
    assert summary_after["telemetry_source"] == "client"
    assert summary_after["total_requests"] == 1
    assert summary_after["ttft"]["p50_ms"] == 40.0
    assert summary_after["throughput_rps"] != 99.0


@pytest.mark.asyncio
async def test_edge_cases_external_mode_prom_unavailable_nan_warmup_and_stopped(tmp_path: Path, monkeypatch):
    # 1. External mode: _server_loop never starts, source stays "none"
    ext_task = _make_task("cc000009", backend="aiperf", endpoint_mode="external", duration_seconds=60)
    ext_collector = _make_collector(tmp_path, task=ext_task)
    await ext_collector.start()
    try:
        assert ext_collector._server_task is None
        assert ext_collector.snapshot()["telemetry_status"]["client_telemetry_source"] == "none"
    finally:
        await ext_collector.stop()

    # 2. Prometheus unavailable / NaN / empty vector -> "none"
    dep_task = _make_task(
        "cc00000a",
        backend="aiperf",
        endpoint_mode="deployment",
        endpoint_namespace="ns-nan",
        duration_seconds=60,
        backend_options={"warmup_seconds": 15.0},
    )
    nan_collector = _make_collector(tmp_path, task=dep_task)
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [])
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": [], "prefill": [], "decode": []}),
    )
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(telemetry_live, "_prometheus_endpoint", lambda _cid: _async_val(SimpleNamespace(source="prom")))
    monkeypatch.setattr(telemetry_live, "_prom_query", lambda _c, _q: _async_val([{"value": [0, "NaN"]}]))
    await nan_collector._poll_prometheus()
    assert nan_collector._prometheus_available is False
    assert nan_collector.snapshot()["telemetry_status"]["client_telemetry_source"] == "none"

    # 3. Warmup phase still plots server_fallback points with numeric t
    nan_collector.mark_execution_started()
    monkeypatch.setattr(nan_collector, "_elapsed_seconds", lambda: 5.0)
    nan_collector._server_ring.append({"t": 5.0, "vllm_running": 2.0, "srv_rps": 3.0, "srv_ttft_p50_ms": 50.0})
    warmup_snap = nan_collector.snapshot()
    assert warmup_snap["live_phase"] == "Warmup"
    assert warmup_snap["telemetry_status"]["client_telemetry_source"] == "server_fallback"
    assert warmup_snap["series"]["client_throughput"][0]["t"] == 5.0

    # 4. Post-stop() snapshot stays valid and drains trailing client file
    await nan_collector.stop()
    assert nan_collector.snapshot()["telemetry_status"]["client_telemetry_source"] == "server_fallback"

    # 5. Pre-collector service.get_live_telemetry() returns client_telemetry_source="none"
    monkeypatch.setattr(service, "load_task", lambda tid: _async_val(dep_task if tid == dep_task.id else None))
    monkeypatch.setattr(service, "resolve_target_deployments", lambda _t: _async_val([]))
    pre_snap = await service.get_live_telemetry(dep_task.id)
    assert pre_snap["telemetry_status"]["client_telemetry_source"] == "none"


def test_live_summary_client_mode_enriches_timelines_percentiles_and_kpis(tmp_path: Path, monkeypatch):
    task = _make_task("dd000001", backend="aiperf", duration_seconds=40)
    collector = _make_collector(tmp_path, task=task, arrival_schedule=[0.5, 1.0, 2.0, 3.0, 6.0, 8.0, 10.0, 12.0])
    collector.mark_execution_started()
    monkeypatch.setattr(collector, "_elapsed_seconds", lambda: 10.0)
    assert collector.has_live_telemetry() is False
    empty_summary = collector.live_summary()
    assert empty_summary["telemetry_source"] == "none"
    assert empty_summary["error_rate_pct"] is None
    assert empty_summary["ttft"] == {"mean_ms": None, "p50_ms": None, "p90_ms": None}

    records = [
        {
            "request_id": "c-1",
            "s_time": 500.0,
            "e_time": 1000.0,
            "input_length": 20,
            "output_length": 25,
            "status": 200,
            "first_token_time": 100.0,
            "avg_time_between_tokens": 10.0,
            "total_time": 500.0,
        },
        {
            "request_id": "c-2",
            "s_time": 1000.0,
            "e_time": 2000.0,
            "input_length": 20,
            "output_length": 50,
            "status": 200,
            "first_token_time": 200.0,
            "avg_time_between_tokens": 20.0,
            "total_time": 1000.0,
        },
        {
            "request_id": "c-3",
            "s_time": 6000.0,
            "e_time": 7000.0,
            "input_length": 20,
            "output_length": 25,
            "status": 502,
            "error": "bad gateway",
            "first_token_time": 300.0,
            "avg_time_between_tokens": 30.0,
            "total_time": 1000.0,
        },
    ]
    for rec in records:
        collector._ingest_request_record(rec)

    assert collector.has_live_telemetry() is True
    summary = collector.live_summary()
    assert summary["telemetry_source"] == "client"
    assert summary["total_requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["error_rate_pct"] == pytest.approx(33.333, abs=1e-3)
    assert summary["throughput_rps"] == pytest.approx(0.3, abs=1e-6)
    assert summary["throughput_tps"] == pytest.approx(10.0, abs=1e-6)
    assert summary["ttft"] == {"mean_ms": 200.0, "p50_ms": 200.0, "p90_ms": 300.0}
    assert summary["tpot"] == {"mean_ms": 20.0, "p50_ms": 20.0, "p90_ms": 30.0}
    assert summary["progress_percent"] == pytest.approx(37.5, abs=1e-2)  # 3 / 8 expected
    assert summary["in_flight"] == 4  # 7 dispatched <= 10.0s minus 3 completed

    comp = summary["completion_timeline"]
    thr = summary["throughput_timeline"]
    assert len(comp) == 2
    assert comp[0]["request_arrival_rps"] == pytest.approx(0.4, abs=1e-3)
    assert comp[0]["request_completion_rps"] == pytest.approx(0.4, abs=1e-3)
    assert comp[0]["failed_rps"] == 0.0
    assert comp[0]["token_throughput_tps"] == pytest.approx(15.0, abs=1e-2)
    assert comp[1]["request_arrival_rps"] == pytest.approx(0.2, abs=1e-3)
    assert comp[1]["request_completion_rps"] == pytest.approx(0.2, abs=1e-3)
    assert comp[1]["failed_rps"] == pytest.approx(0.2, abs=1e-3)
    assert comp[1]["token_throughput_tps"] == pytest.approx(5.0, abs=1e-2)
    assert thr[0]["request_arrival_rps"] == pytest.approx(0.4, abs=1e-3)
    assert thr[0]["failed_rps"] == 0.0
    assert thr[0]["output_tokens"] == 75.0
    assert thr[1]["request_arrival_rps"] == pytest.approx(0.2, abs=1e-3)
    assert thr[1]["failed_rps"] == pytest.approx(0.2, abs=1e-3)
    assert thr[1]["output_tokens"] == 25.0


def test_live_summary_aiperf_server_fallback_populates_timelines_and_kpis(tmp_path: Path, monkeypatch):
    task = _make_task(
        "dd000002",
        backend="aiperf",
        endpoint_mode="deployment",
        duration_seconds=80,
        backend_options={"warmup_seconds": 0.0},
    )
    collector = _make_collector(tmp_path, task=task, arrival_schedule=[float(i) for i in range(100)])
    collector.mark_execution_started()
    monkeypatch.setattr(collector, "_elapsed_seconds", lambda: 20.0)

    # First sample: EPP-only (no vLLM metrics -> failed_rps stays None, error_rate_pct stays None)
    collector._server_ring.append(
        {
            "t": 5.0,
            "epp_running": 3.0,
            "srv_rps": 4.0,
            "srv_output_tok_s": 120.0,
            "srv_failed_rps": None,
        }
    )
    epp_summary = collector.live_summary()
    assert collector.has_live_telemetry() is True
    assert epp_summary["telemetry_source"] == "server_fallback"
    assert epp_summary["error_rate_pct"] is None
    assert epp_summary["in_flight"] == 3
    assert epp_summary["progress_percent"] == 25.0

    # Second sample: vLLM metrics + explicit failed_rps
    collector._server_ring.append(
        {
            "t": 15.0,
            "vllm_running": 6.0,
            "vllm_waiting": 2.0,
            "kv_cache_peak_pct": 62.0,
            "srv_rps": 10.0,
            "srv_failed_rps": 0.5,
            "srv_output_tok_s": 350.0,
            "srv_ttft_p50_ms": 72.0,
            "srv_ttft_p90_ms": 135.0,
            "srv_tpot_p50_ms": 16.5,
            "srv_tpot_p90_ms": 24.0,
        }
    )
    summary = collector.live_summary()
    assert summary["telemetry_source"] == "server_fallback"
    assert summary["total_requests"] == 0
    assert summary["in_flight"] == 8
    assert summary["progress_percent"] == 25.0
    assert summary["throughput_rps"] == 10.0
    assert summary["throughput_tps"] == 350.0
    assert summary["ttft"] == {"mean_ms": 72.0, "p50_ms": 72.0, "p90_ms": 135.0}
    assert summary["tpot"] == {"mean_ms": 16.5, "p50_ms": 16.5, "p90_ms": 24.0}
    assert summary["error_rate_pct"] == 5.0

    comp = summary["completion_timeline"]
    thr = summary["throughput_timeline"]
    err = summary["error_timeline"]
    good = summary["goodput_timeline"]
    assert len(comp) == 2
    # Interval 0: [0.0, 5.0] (dt=5.0), rps=4.0 -> 20.0 completed, +3 in_flight = 23.0 arrived
    assert comp[0]["start_seconds"] == 0.0
    assert comp[0]["end_seconds"] == 5.0
    assert comp[0]["completed_requests"] == 20.0
    assert comp[0]["arrived_requests"] == 23.0
    assert comp[0]["in_flight"] == 3
    assert comp[0]["request_completion_rps"] == 4.0
    assert comp[0]["token_throughput_tps"] == 120.0
    # Interval 1: [5.0, 15.0] (dt=10.0), rps=10.0, failed_rps=0.5 -> 100.0 completed, 95.0 succ, 5.0 failed
    assert comp[1]["start_seconds"] == 5.0
    assert comp[1]["end_seconds"] == 15.0
    assert comp[1]["completed_requests"] == 100.0
    assert comp[1]["successful_requests"] == 95.0
    assert comp[1]["failed_requests"] == 5.0
    assert comp[1]["cumulative_completed"] == 120.0
    assert comp[1]["in_flight"] == 8
    assert thr[1]["output_tokens"] == 3500.0
    assert err[1]["failed_requests"] == 5.0
    assert err[1]["error_rate_percent"] == 5.0
    assert err[1]["cumulative_failures"] == 5.0
    assert good[1]["good_requests"] == 95.0
    assert good[1]["goodput_rps"] == 9.5


@pytest.mark.asyncio
async def test_service_surfaces_aiperf_server_fallback_live_summary_and_progress(tmp_path: Path, monkeypatch):
    task = _make_task(
        "dd000003",
        status="running",
        backend="aiperf",
        endpoint_mode="deployment",
        duration_seconds=100,
    )
    collector = _make_collector(tmp_path, task=task)
    collector.mark_execution_started()
    monkeypatch.setattr(collector, "_elapsed_seconds", lambda: 37.5)
    collector._server_ring.append(
        {
            "t": 10.0,
            "vllm_running": 4.0,
            "vllm_waiting": 1.0,
            "srv_rps": 8.0,
            "srv_output_tok_s": 240.0,
            "srv_ttft_p50_ms": 55.0,
            "srv_tpot_p50_ms": 14.0,
        }
    )

    live_telemetry_registry.register(task.id, collector)
    try:

        async def _fake_load_task(tid: str):
            return task if tid == task.id else None

        def _forbidden_disk_parse(*_args, **_kwargs):
            raise AssertionError("Disk artifact parser must not run when collector has server_fallback telemetry")

        monkeypatch.setattr(service, "load_task", _fake_load_task)
        monkeypatch.setattr(service, "_repository_list_ids", lambda: [task.id])
        monkeypatch.setattr(service, "_legacy_task_ids", lambda: [])
        monkeypatch.setattr(service, "live_summary_from_artifacts", _forbidden_disk_parse)

        direct = await service._live_summary_for_task(task)
        assert direct["telemetry_source"] == "server_fallback"
        assert direct["progress_percent"] == 37.5

        got = await service.get_task(task.id)
        assert got is not None
        assert got.progress_percent == 37.5
        assert got.live_summary is not None
        assert got.live_summary["telemetry_source"] == "server_fallback"
        assert len(got.live_summary["completion_timeline"]) == 1

        page = await service.list_tasks()
        assert page.total == 1
        assert page.tasks[0].progress_percent == 37.5
        assert page.tasks[0].live_summary is not None
        assert page.tasks[0].live_summary["throughput_rps"] == 8.0
        # Original persisted task object was not mutated
        assert task.progress_percent == 0
    finally:
        live_telemetry_registry.unregister(task.id)


def test_server_fallback_early_scrape_arrival_rps_and_failed_rps_are_bounded(tmp_path: Path, monkeypatch):
    for scrape_t in (0.0, 0.05):
        task = _make_task(
            "dd000004",
            backend="aiperf",
            endpoint_mode="deployment",
            duration_seconds=60,
        )
        collector = _make_collector(tmp_path, task=task)
        collector.mark_execution_started()
        monkeypatch.setattr(collector, "_elapsed_seconds", lambda t=scrape_t: max(t, 0.05))
        collector._server_ring.append(
            {
                "t": scrape_t,
                "vllm_running": 8.0,
                "vllm_waiting": 2.0,
                "srv_rps": 3.0,
                "srv_failed_rps": 0.5,
                "srv_output_tok_s": 100.0,
            }
        )
        summary = collector.live_summary()
        comp = summary["completion_timeline"]
        thr = summary["throughput_timeline"]
        assert len(comp) == 1
        assert len(thr) == 1
        # dt is floored by _bucket_width (5.0s) in request_arrival_rps so 10 in_flight -> 3.0 + 10/5.0 = 5.0
        assert comp[0]["request_arrival_rps"] == 5.0
        assert comp[0]["failed_rps"] == 0.5
        assert thr[0]["request_arrival_rps"] == 5.0
        assert thr[0]["failed_rps"] == 0.5


@pytest.mark.asyncio
async def test_poll_prometheus_pci_dra_single_card_on_8card_node_with_403_slices(tmp_path: Path, monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_profile = get_profile("intel-xpu")
    assert xpu_profile is not None
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": ["epp-0"], "prefill": [], "decode": ["decode-0"]}),
    )

    sample_ts = datetime(2026, 11, 26, 8, 5, 0, tzinfo=UTC).timestamp()
    all_8_pcis = [f"0000:0{i}:00.0" for i in range(3, 11)]
    seen_queries: list[str] = []

    async def _fake_query(_client, expr: str):
        seen_queries.append(expr)
        if "kube_pod_info" in expr:
            return [{"metric": {"pod": "decode-0", "namespace": "ns-xpu", "node": "smc-18"}, "value": [sample_ts, "1"]}]
        if "kube_node_labels" in expr:
            return [
                {
                    "metric": {"node": "smc-18", "label_intel_feature_node_kubernetes_io_gpu": "true"},
                    "value": [sample_ts, "1"],
                }
            ]
        if "hw_gpu_utilization_ratio" in expr:
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": pci,
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-xpu" if pci == "0000:03:00.0" else "intel-xpumd",
                        "pod": "decode-0" if pci == "0000:03:00.0" else "xpumd-smc18",
                    },
                    "value": [sample_ts, "0.9784" if pci == "0000:03:00.0" else "0.0"],
                }
                for pci in all_8_pcis
            ]
        if expr.startswith("hw_power_watts"):
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": pci,
                        "namespace": "ns-xpu" if pci == "0000:03:00.0" else "intel-xpumd",
                        "pod": "decode-0" if pci == "0000:03:00.0" else "xpumd-smc18",
                    },
                    "value": [sample_ts, "135.0" if pci == "0000:03:00.0" else "35.0"],
                }
                for pci in all_8_pcis
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    task = _make_task("ee000001", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-xpu")
    collector = _make_collector(tmp_path, task=task)
    await collector._poll_prometheus()

    latest = collector._server_ring[-1]
    assert latest["accelerator_util_pct"] == 97.84
    assert latest["accelerator_power_watts"] == 135.0
    assert collector._accelerator_available is True

    # Verify PCI-filtered unaggregated XPUM queries were issued, never unscoped cluster-wide avg/sum
    util_queries = [q for q in seen_queries if "hw_gpu_utilization_ratio" in q and "pci_bdf" in q]
    power_queries = [q for q in seen_queries if "hw_power_watts" in q and "pci_bdf" in q]
    assert len(util_queries) == 1
    assert len(power_queries) == 1
    assert 'pci_bdf=~"(?i)(?:0000:03:00\\\\.0)"' in util_queries[0]
    assert not util_queries[0].startswith("avg(")
    assert 'pci_bdf=~"(?i)(?:0000:03:00\\\\.0)"' in power_queries[0]
    assert not power_queries[0].startswith("sum(")


@pytest.mark.asyncio
async def test_poll_prometheus_pci_dra_multicard_pd_and_excludes_unrelated_pod(tmp_path: Path, monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_profile = get_profile("intel-xpu")
    assert xpu_profile is not None
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )

    state = {"empty": False}
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val(
            {"epp": [], "prefill": [], "decode": []}
            if state["empty"]
            else {"epp": ["epp-0"], "prefill": ["prefill-0"], "decode": ["decode-0"]}
        ),
    )

    sample_ts = datetime(2026, 11, 26, 8, 5, 0, tzinfo=UTC).timestamp()
    util_by_pci = {
        "0000:3A:00.0": ("prefill-0", "0.80"),  # prefill-0 (uppercase hex tested)
        "0000:4a:00.0": ("decode-0", "0.60"),  # decode-0
        "0000:5a:00.0": ("benchmark-runner-0", "0.99"),  # benchmark-runner-0 (must be excluded)
    }
    for idx in range(5):
        util_by_pci[f"0000:8{idx}:00.0"] = ("xpumd-smc18", "0.0")

    power_by_pci = {
        "0000:3A:00.0": ("prefill-0", "150.0"),
        "0000:4a:00.0": ("decode-0", "110.0"),
        "0000:5a:00.0": ("benchmark-runner-0", "200.0"),
    }
    for idx in range(5):
        power_by_pci[f"0000:8{idx}:00.0"] = ("xpumd-smc18", "35.0")

    seen_queries: list[str] = []

    async def _fake_query(_client, expr: str):
        seen_queries.append(expr)
        if state["empty"]:
            return []
        if "kube_pod_info" in expr:
            return [
                {"metric": {"pod": pod_name, "namespace": "ns-pd", "node": "smc-18"}, "value": [sample_ts, "1"]}
                for pod_name in ("prefill-0", "decode-0", "benchmark-runner-0")
            ]
        if "kube_node_labels" in expr:
            return [
                {
                    "metric": {"node": "smc-18", "label_intel_feature_node_kubernetes_io_gpu": "true"},
                    "value": [sample_ts, "1"],
                }
            ]
        if "hw_gpu_utilization_ratio" in expr:
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": pci,
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-pd" if pod_name != "xpumd-smc18" else "intel-xpumd",
                        "pod": pod_name,
                    },
                    "value": [sample_ts, val],
                }
                for pci, (pod_name, val) in util_by_pci.items()
            ]
        if expr.startswith("hw_power_watts"):
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": pci,
                        "namespace": "ns-pd" if pod_name != "xpumd-smc18" else "intel-xpumd",
                        "pod": pod_name,
                    },
                    "value": [sample_ts, val],
                }
                for pci, (pod_name, val) in power_by_pci.items()
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    mono_clock = {"t": 100.0}
    monkeypatch.setattr(telemetry_live.time, "monotonic", lambda: mono_clock["t"])

    task = _make_task("ee000002", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-pd")
    collector = _make_collector(tmp_path, task=task)
    await collector._poll_prometheus()

    latest = collector._server_ring[-1]
    assert latest["accelerator_util_pct"] == 70.0  # avg(80.0, 60.0), NOT 17.5 or benchmark-runner-0
    assert latest["accelerator_power_watts"] == 260.0  # sum(150.0, 110.0), NOT 470.0 or benchmark-runner-0

    util_q = next(q for q in seen_queries if "hw_gpu_utilization_ratio" in q and "pci_bdf" in q)
    assert "0000:3a:00" in util_q
    assert "0000:4a:00" in util_q
    assert "0000:5a:00" not in util_q  # unrelated benchmark pod excluded from PCI filter

    # Next discovery refresh with terminated pods clears stale _device_allocations -> returns None & no unscoped query
    state["empty"] = True
    seen_queries.clear()
    mono_clock["t"] = 135.0
    await collector._poll_prometheus()
    cleared = collector._server_ring[-1]
    assert collector._device_allocations == {}
    assert cleared.get("accelerator_util_pct") is None
    assert cleared.get("accelerator_power_watts") is None
    assert collector._accelerator_available is False
    assert not any(
        "pci_bdf=~" in q or "hw_power_watts" in q or q.startswith(("avg(hw_gpu_", "sum(hw_gpu_", "sum(hw_power_"))
        for q in seen_queries
    )

    # Steady-state poll <30s later emits zero XPUM queries at all
    seen_queries.clear()
    mono_clock["t"] = 140.0
    await collector._poll_prometheus()
    assert not any("hw_gpu_utilization_ratio" in q or "hw_power_watts" in q for q in seen_queries)


@pytest.mark.asyncio
async def test_poll_prometheus_direct_profile_pod_scoping_and_zero_allocation_no_unscoped_fallback(
    tmp_path: Path, monkeypatch
):
    from llm_d_lens.hardware.registry import get_profile

    nvidia_profile = get_profile("nvidia")
    xpu_profile = get_profile("intel-xpu")
    assert nvidia_profile is not None and xpu_profile is not None

    # 1. Direct-labelled profile (NVIDIA DCGM) with serving_pods -> filters by namespace AND pod=~"..."
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [nvidia_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": ["epp-0"], "prefill": [], "decode": ["decode-0"]}),
    )

    seen_queries: list[str] = []

    async def _nv_query(_client, expr: str):
        seen_queries.append(expr)
        if "kube_pod_container_resource_limits" in expr:
            return [
                {
                    "metric": {"pod": "decode-0", "namespace": "ns-nv", "resource": "nvidia_com_gpu"},
                    "value": [0, "1"],
                }
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in expr:
            return [{"value": [0, "84.25"]}]
        if "DCGM_FI_DEV_POWER_USAGE" in expr:
            return [{"value": [0, "310.5"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _nv_query)

    nv_task = _make_task("ee000003", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-nv")
    nv_collector = _make_collector(tmp_path, task=nv_task)
    await nv_collector._poll_prometheus()

    dcgm_util_q = next(q for q in seen_queries if q.startswith("avg(DCGM_FI_DEV_GPU_UTIL"))
    dcgm_power_q = next(q for q in seen_queries if q.startswith("sum(DCGM_FI_DEV_POWER_USAGE"))
    assert 'namespace="ns-nv"' in dcgm_util_q and 'pod=~"decode-0"' in dcgm_util_q
    assert 'namespace="ns-nv"' in dcgm_power_q and 'pod=~"decode-0"' in dcgm_power_q
    assert nv_collector._server_ring[-1]["accelerator_util_pct"] == 84.25
    assert nv_collector._server_ring[-1]["accelerator_power_watts"] == 310.5

    # 2. PCI-joined profile with zero consumer allocations -> returns None and NEVER emits unscoped cluster-wide PromQL
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": [], "prefill": [], "decode": []}),
    )
    seen_queries.clear()

    async def _unattributed_xpu_query(_client, expr: str):
        seen_queries.append(expr)
        if "hw_gpu_utilization_ratio" in expr:
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:03:00.0",
                        "namespace": "intel-xpumd",
                        "pod": "xpumd-smc18",
                    },
                    "value": [0, "0.95"],
                }
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _unattributed_xpu_query)
    empty_collector = _make_collector(
        tmp_path,
        task=_make_task(
            "ee000004", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-empty"
        ),
    )
    # Pre-seed _hw_profiles to ensure even when discovery returns empty, prior profiles are preserved & zero unscoped queries emit
    empty_collector._hw_profiles = [xpu_profile]
    await empty_collector._poll_prometheus()

    latest_empty = empty_collector._server_ring[-1]
    assert empty_collector._hw_profiles == [xpu_profile]
    assert empty_collector._device_allocations == {}
    assert latest_empty.get("accelerator_util_pct") is None
    assert latest_empty.get("accelerator_power_watts") is None
    assert empty_collector._accelerator_available is False
    assert not any(
        "pci_bdf=~" in q or "hw_power_watts" in q or q.startswith(("avg(hw_gpu_", "sum(hw_gpu_", "sum(hw_power_"))
        for q in seen_queries
    )

    # Steady-state poll <30s later emits zero XPUM queries at all
    seen_queries.clear()
    await empty_collector._poll_prometheus()
    assert not any("hw_gpu_utilization_ratio" in q or "hw_power_watts" in q for q in seen_queries)

    # 3. Direct-labelled profile with empty serving_pods -> still namespace-scoped, never cluster-wide
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [nvidia_profile])
    seen_queries.clear()

    async def _nv_agg_query(_client, expr: str):
        seen_queries.append(expr)
        if "kube_pod_container_resource_limits" in expr:
            return [
                {
                    "metric": {"pod": "vllm-0", "namespace": "ns-nv-agg", "resource": "nvidia_com_gpu"},
                    "value": [0, "1"],
                }
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in expr:
            return [{"value": [0, "84.25"]}]
        if "DCGM_FI_DEV_POWER_USAGE" in expr:
            return [{"value": [0, "310.5"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _nv_agg_query)
    nv_agg_collector = _make_collector(
        tmp_path,
        task=_make_task(
            "ee000005", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-nv-agg"
        ),
    )
    await nv_agg_collector._poll_prometheus()
    agg_dcgm_q = next(q for q in seen_queries if q.startswith("avg(DCGM_FI_DEV_GPU_UTIL"))
    assert 'namespace="ns-nv-agg"' in agg_dcgm_q
    assert "pod=~" not in agg_dcgm_q


@pytest.mark.asyncio
async def test_poll_prometheus_pci_pod_status_plugin_allocation(tmp_path: Path, monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_profile = get_profile("intel-xpu")
    assert xpu_profile is not None
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": [], "prefill": [], "decode": ["decode-plugin-0"]}),
    )

    sample_ts = datetime(2026, 11, 26, 8, 5, 0, tzinfo=UTC).timestamp()

    async def _fake_query(_client, expr: str):
        if "kube_pod_container_resource_limits" in expr:
            return [
                {
                    "metric": {"pod": "decode-plugin-0", "namespace": "ns-plugin", "resource": "gpu_intel_com_i915"},
                    "value": [sample_ts, "1"],
                }
            ]
        if "hw_gpu_utilization_ratio" in expr:
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:06:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-plugin",
                        "pod": "decode-plugin-0",
                    },
                    "value": [sample_ts, "0.625"],
                }
            ]
        if expr.startswith("hw_power_watts"):
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:06:00.0",
                        "namespace": "ns-plugin",
                        "pod": "decode-plugin-0",
                    },
                    "value": [sample_ts, "120.0"],
                }
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    task = _make_task("ee000006", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-plugin")
    collector = _make_collector(tmp_path, task=task)
    await collector._poll_prometheus()

    latest = collector._server_ring[-1]
    assert latest["accelerator_util_pct"] == 62.5
    assert latest["accelerator_power_watts"] == 120.0
    assert collector._accelerator_available is True


@pytest.mark.asyncio
async def test_poll_prometheus_multi_namespace_direct_profile_regex_no_or(tmp_path: Path, monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    nvidia_profile = get_profile("nvidia")
    assert nvidia_profile is not None
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [nvidia_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )

    seen_queries: list[str] = []

    async def _nv_query(_client, expr: str):
        seen_queries.append(expr)
        if "kube_pod_container_resource_limits" in expr:
            return [
                {
                    "metric": {"pod": "prefill-0", "namespace": "ns-a", "resource": "nvidia_com_gpu"},
                    "value": [0, "1"],
                },
                {
                    "metric": {"pod": "decode-0", "namespace": "ns-b", "resource": "nvidia_com_gpu"},
                    "value": [0, "1"],
                },
            ]
        if "DCGM_FI_DEV_GPU_UTIL" in expr:
            return [{"value": [0, "75.0"]}]
        if "DCGM_FI_DEV_POWER_USAGE" in expr:
            return [{"value": [0, "420.0"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _nv_query)

    # 1. With serving_pods discovered across ns-a and ns-b -> single namespace=~"ns-a|ns-b" & pod=~"..." (no per-ns or)
    async def _discover_two(ns: str, _cid: str | None):
        if ns == "ns-a":
            return {"epp": [], "prefill": ["prefill-0"], "decode": []}
        return {"epp": [], "prefill": [], "decode": ["decode-0"]}

    monkeypatch.setattr(telemetry_live, "_discover_components", _discover_two)
    task = _make_task("ee000007", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-a")
    collector = _make_collector(
        tmp_path,
        task=task,
        target_deployments=[
            {"execution_id": "e1", "cluster_id": "c1", "namespace": "ns-a"},
            {"execution_id": "e2", "cluster_id": "c1", "namespace": "ns-b"},
        ],
    )
    await collector._poll_prometheus()

    util_q = next(q for q in seen_queries if q.startswith("avg(DCGM_FI_DEV_GPU_UTIL"))
    power_q = next(q for q in seen_queries if q.startswith("sum(DCGM_FI_DEV_POWER_USAGE"))
    assert 'namespace=~"ns-a|ns-b"' in util_q and 'pod=~"decode-0|prefill-0"' in util_q
    assert " or " not in util_q
    assert 'namespace=~"ns-a|ns-b"' in power_q and 'pod=~"decode-0|prefill-0"' in power_q
    assert " or " not in power_q
    assert collector._server_ring[-1]["accelerator_util_pct"] == 75.0
    assert collector._server_ring[-1]["accelerator_power_watts"] == 420.0

    # 2. Without serving_pods across ns-a and ns-b -> single namespace=~"ns-a|ns-b" without pod=~ or per-ns or
    seen_queries.clear()
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": [], "prefill": [], "decode": []}),
    )
    collector_no_pods = _make_collector(
        tmp_path,
        task=_make_task("ee000008", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-a"),
        target_deployments=[
            {"execution_id": "e1", "cluster_id": "c1", "namespace": "ns-a"},
            {"execution_id": "e2", "cluster_id": "c1", "namespace": "ns-b"},
        ],
    )
    await collector_no_pods._poll_prometheus()

    util_q_no_pod = next(q for q in seen_queries if q.startswith("avg(DCGM_FI_DEV_GPU_UTIL"))
    power_q_no_pod = next(q for q in seen_queries if q.startswith("sum(DCGM_FI_DEV_POWER_USAGE"))
    assert 'namespace=~"ns-a|ns-b"' in util_q_no_pod and "pod=~" not in util_q_no_pod and " or " not in util_q_no_pod
    assert 'namespace=~"ns-a|ns-b"' in power_q_no_pod and "pod=~" not in power_q_no_pod and " or " not in power_q_no_pod


@pytest.mark.asyncio
async def test_poll_prometheus_multi_namespace_pci_per_ns_serving_pod_scoping(tmp_path: Path, monkeypatch):
    from llm_d_lens.hardware.registry import get_profile

    xpu_profile = get_profile("intel-xpu")
    assert xpu_profile is not None
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )

    sample_ts = datetime(2026, 11, 26, 8, 5, 0, tzinfo=UTC).timestamp()

    async def _fake_query(_client, expr: str):
        if "kube_pod_info" in expr:
            return [
                {"metric": {"pod": "decode-0", "namespace": "ns-a", "node": "smc-18"}, "value": [sample_ts, "1"]},
                {"metric": {"pod": "prefill-0", "namespace": "ns-b", "node": "smc-18"}, "value": [sample_ts, "1"]},
            ]
        if "kube_node_labels" in expr:
            return [
                {
                    "metric": {"node": "smc-18", "label_intel_feature_node_kubernetes_io_gpu": "true"},
                    "value": [sample_ts, "1"],
                }
            ]
        if "hw_gpu_utilization_ratio" in expr:
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:03:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-a",
                        "pod": "decode-0",
                    },
                    "value": [sample_ts, "0.80"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:04:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-b",
                        "pod": "prefill-0",
                    },
                    "value": [sample_ts, "0.60"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:05:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-b",
                        "pod": "unrelated-runner-0",
                    },
                    "value": [sample_ts, "0.10"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:06:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-other",
                        "pod": "decode-0",
                    },
                    "value": [sample_ts, "0.99"],
                },
            ]
        if expr.startswith("hw_power_watts"):
            return [
                {
                    "metric": {"node": "smc-18", "pci_bdf": "0000:03:00.0", "namespace": "ns-a", "pod": "decode-0"},
                    "value": [sample_ts, "150.0"],
                },
                {
                    "metric": {"node": "smc-18", "pci_bdf": "0000:04:00.0", "namespace": "ns-b", "pod": "prefill-0"},
                    "value": [sample_ts, "110.0"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:05:00.0",
                        "namespace": "ns-b",
                        "pod": "unrelated-runner-0",
                    },
                    "value": [sample_ts, "200.0"],
                },
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:06:00.0",
                        "namespace": "ns-other",
                        "pod": "decode-0",
                    },
                    "value": [sample_ts, "300.0"],
                },
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    async def _discover_both(ns: str, _cid: str | None):
        if ns == "ns-a":
            return {"epp": [], "prefill": [], "decode": ["decode-0"]}
        return {"epp": [], "prefill": ["prefill-0"], "decode": []}

    monkeypatch.setattr(telemetry_live, "_discover_components", _discover_both)
    collector = _make_collector(
        tmp_path,
        task=_make_task("ee000009", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-a"),
        target_deployments=[
            {"execution_id": "e1", "cluster_id": "c1", "namespace": "ns-a"},
            {"execution_id": "e2", "cluster_id": "c1", "namespace": "ns-b"},
        ],
    )
    await collector._poll_prometheus()

    _, allocs = collector._device_allocations["intel-xpu"]
    assert ("smc-18", "0000:03:00.0") in allocs
    assert ("smc-18", "0000:04:00.0") in allocs
    assert ("smc-18", "0000:05:00.0") not in allocs
    assert ("smc-18", "0000:06:00.0") not in allocs
    assert collector._server_ring[-1]["accelerator_util_pct"] == 70.0
    assert collector._server_ring[-1]["accelerator_power_watts"] == 260.0


@pytest.mark.asyncio
async def test_live_summary_for_historical_trace_replayer_task_never_crashes(tmp_path: Path):
    task = _make_task("ff000001", status="running", backend="trace-replayer")
    assert await service._live_summary_for_task(task) == {}

    collector = _make_collector(tmp_path, task=task)
    collector._ingest_request_record(
        {
            "request_id": "hist-1",
            "s_time": 100.0,
            "e_time": 200.0,
            "input_length": 10,
            "output_length": 5,
            "status": 200,
        }
    )
    live_telemetry_registry.register(task.id, collector)
    try:
        summary = await service._live_summary_for_task(task)
        assert summary["total_requests"] == 1
    finally:
        live_telemetry_registry.unregister(task.id)


def test_aiperf_live_collector_filters_phase_kind_warmup_and_uses_usage_token_fallbacks(tmp_path: Path):
    collector = _make_collector(tmp_path, task=_make_task("b2c3d4e6", backend="aiperf"))
    origin_ns = 1_795_597_273_000_000_000

    # Warmup signaled via phase_kind="warmup" even when benchmark_phase="profiling" must be ignored
    collector._ingest_request_record(
        {
            "metadata": {
                "request_id": "warmup-1",
                "benchmark_phase": "profiling",
                "phase_kind": "warmup",
                "request_start_ns": origin_ns,
                "request_end_ns": origin_ns + 500_000_000,
            },
            "metrics": {
                "usage_prompt_tokens": {"value": 999},
                "usage_completion_tokens": {"value": 999},
                "time_to_first_token": {"value": 999.0},
            },
        }
    )
    assert collector.completed_count() == 0

    # Profiling record with usage_prompt_tokens / usage_completion_tokens fallbacks
    collector._ingest_request_record(
        {
            "metadata": {
                "request_id": "prof-1",
                "benchmark_phase": "profiling",
                "phase_kind": "profiling",
                "request_start_ns": origin_ns,
                "request_end_ns": origin_ns + 2_000_000_000,
            },
            "metrics": {
                "usage_prompt_tokens": {"value": 150},
                "usage_completion_tokens": {"value": 35},
                "time_to_first_token": {"value": 120.0},
                "request_latency": {"value": 2000.0},
            },
        }
    )
    # Explicit 0.0 input_sequence_length must NOT fall back to usage_prompt_tokens; missing tokens default to 0.0
    collector._ingest_request_record(
        {
            "metadata": {
                "request_id": "prof-2",
                "benchmark_phase": "profiling",
                "request_start_ns": origin_ns + 2_000_000_000,
                "request_end_ns": origin_ns + 3_000_000_000,
            },
            "metrics": {
                "input_sequence_length": {"value": 0},
                "usage_prompt_tokens": {"value": 500},
                "request_latency": {"value": 1000.0},
            },
        }
    )
    assert collector.completed_count() == 2
    assert collector._total_input_tokens == pytest.approx(150.0)
    assert collector._total_output_tokens == pytest.approx(35.0)


@pytest.mark.asyncio
async def test_live_collector_polls_clamps_and_exposes_nixl_transfer_bytes_per_second(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Live Prometheus polling queries vllm:nixl_bytes_transferred_sum, clamps >= 0, and exposes in kpis and series."""
    _forbid_k8s_calls(monkeypatch)
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(
        telemetry_live,
        "_discover_components",
        lambda _ns, _cid: _async_val({"epp": ["epp-0"], "prefill": ["p-0"], "decode": ["d-0"]}),
    )

    seen_queries: list[str] = []
    nixl_value = "12500000000.0"

    async def _fake_query(_client, expr: str):
        seen_queries.append(expr)
        if "vllm:nixl_bytes_transferred_sum" in expr:
            return [{"value": [0, nixl_value]}] if nixl_value is not None else []
        if "vllm:kv_cache_usage_perc" in expr:
            return [{"value": [0, "42.0"]}]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _fake_query)

    task = _make_task("f1450001", endpoint_mode="deployment", endpoint_cluster_id="c1", endpoint_namespace="ns-nixl")
    collector = _make_collector(tmp_path, task=task)

    # 1. Positive NIXL bytes/s
    await collector._poll_prometheus()
    nixl_q = next(q for q in seen_queries if "vllm:nixl_bytes_transferred_sum" in q)
    assert 'namespace="ns-nixl"' in nixl_q
    snap1 = collector.snapshot()
    assert snap1["kpis"]["nixl_transfer_bytes_per_second"] == pytest.approx(12.5e9)
    assert snap1["series"]["kv_and_accelerator"][-1]["nixl_transfer_bytes_per_second"] == pytest.approx(12.5e9)

    # 2. Negative counter reset artifact clamped to 0.0
    nixl_value = "-500.0"
    await collector._poll_prometheus()
    snap2 = collector.snapshot()
    assert snap2["kpis"]["nixl_transfer_bytes_per_second"] == 0.0
    assert snap2["series"]["kv_and_accelerator"][-1]["nixl_transfer_bytes_per_second"] == 0.0

    # 3. Missing rows yields None
    nixl_value = None
    await collector._poll_prometheus()
    snap3 = collector.snapshot()
    assert snap3["kpis"]["nixl_transfer_bytes_per_second"] is None
    assert snap3["series"]["kv_and_accelerator"][-1]["nixl_transfer_bytes_per_second"] is None


@pytest.mark.asyncio
async def test_poll_prometheus_zero_k8s_api_calls_and_unattributed_pci_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Live polling removes all K8s imports, runs component discovery in prometheus_only_observability(), and guards PCI."""
    import contextlib

    from llm_d_lens.hardware.registry import get_profile
    from llm_d_lens.monitoring.profiling import service as profiling_service

    assert not hasattr(telemetry_live, "list_resources")
    assert not hasattr(telemetry_live, "workload_telemetry_profiles")
    assert not hasattr(telemetry_live, "device_allocations")
    _forbid_k8s_calls(monkeypatch)

    xpu_profile = get_profile("intel-xpu")
    assert xpu_profile is not None
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [xpu_profile])

    client_entries = 0

    @contextlib.asynccontextmanager
    async def _counting_prom_cm(_endpoint, timeout=5.0):
        nonlocal client_entries
        client_entries += 1
        yield object()

    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _counting_prom_cm)
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(profiling_service, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        profiling_service,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    profiling_service._components_cache.clear()

    async def _profiling_prom_query(_client, expr: str):
        if "kube_pod_labels" in expr:
            return [
                {
                    "metric": {"pod": "decode-0", "label_llm_d_ai_role": "decode"},
                    "value": [0, "1"],
                }
            ]
        return []

    monkeypatch.setattr(profiling_service, "_query", _profiling_prom_query)

    seen_queries: list[str] = []
    mode = {"state": "unattributed"}

    async def _live_prom_query(_client, expr: str):
        seen_queries.append(expr)
        if mode["state"] == "empty":
            return []
        if "kube_pod_info" in expr:
            return [{"metric": {"pod": "decode-0", "namespace": "ns-live-k8s", "node": "smc-18"}, "value": [0, "1"]}]
        if "kube_node_labels" in expr:
            return [
                {
                    "metric": {"node": "smc-18", "label_intel_feature_node_kubernetes_io_gpu": "true"},
                    "value": [0, "1"],
                }
            ]
        if "hw_gpu_utilization_ratio" in expr:
            if mode["state"] == "unattributed":
                return [
                    {
                        "metric": {
                            "node": "smc-18",
                            "pci_bdf": "0000:03:00.0",
                            "namespace": "intel-xpumd",
                            "pod": "xpumd-smc18",
                        },
                        "value": [0, "0.90"],
                    }
                ]
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:03:00.0",
                        "hw_gpu_task": "compute-all",
                        "namespace": "ns-live-k8s",
                        "pod": "decode-0",
                    },
                    "value": [0, "0.75"],
                }
            ]
        if expr.startswith("hw_power_watts") and mode["state"] == "attributed":
            return [
                {
                    "metric": {
                        "node": "smc-18",
                        "pci_bdf": "0000:03:00.0",
                        "namespace": "ns-live-k8s",
                        "pod": "decode-0",
                    },
                    "value": [0, "140.0"],
                }
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _live_prom_query)

    mono_clock = {"t": 100.0}
    monkeypatch.setattr(telemetry_live.time, "monotonic", lambda: mono_clock["t"])

    task = _make_task(
        "ee000099",
        endpoint_mode="deployment",
        endpoint_cluster_id="c1",
        endpoint_namespace="ns-live-k8s",
    )
    collector = _make_collector(tmp_path, task=task)

    # 1. Unattributed PCI: profile discovered via kube_node_labels (sets accelerator_label="XPU"),
    #    zero consumer-attributed allocations -> no scoped pci_bdf=~ or cluster-wide aggregated queries.
    #    Tier 2 may issue unaggregated profile queries on candidate_nodes, but samples missing
    #    source.match (hw_gpu_task="compute-all") are rejected so util/power stay None.
    await collector._poll_prometheus()
    assert client_entries == 1
    assert collector._components["decode"] == ["decode-0"]
    assert collector._hw_profiles == [xpu_profile]
    assert collector._accelerator_label == "XPU"
    assert collector._device_allocations == {}
    assert collector._serving_nodes == ["smc-18"]
    assert collector._server_ring[-1].get("accelerator_util_pct") is None
    assert collector._server_ring[-1].get("accelerator_power_watts") is None
    assert collector._accelerator_available is False
    assert any(q == 'hw_power_watts{hw_sensor_location=~"card|"}' for q in seen_queries)
    assert not any(
        "pci_bdf=~" in q or q.startswith(("avg(hw_gpu_", "sum(hw_gpu_", "sum(hw_power_")) for q in seen_queries
    )

    # 2. Attributed PCI on next 30s refresh -> populates _device_allocations and emits scoped XPUM queries
    mode["state"] = "attributed"
    seen_queries.clear()
    mono_clock["t"] = 135.0
    await collector._poll_prometheus()
    assert client_entries == 2
    assert "intel-xpu" in collector._device_allocations
    assert collector._server_ring[-1]["accelerator_util_pct"] == 75.0
    assert collector._server_ring[-1]["accelerator_power_watts"] == 140.0

    # 3. Empty discovery on next 30s refresh -> preserves _hw_profiles, clears _device_allocations
    mode["state"] = "empty"
    seen_queries.clear()
    mono_clock["t"] = 170.0
    await collector._poll_prometheus()
    assert client_entries == 3
    assert collector._hw_profiles == [xpu_profile]
    assert collector._device_allocations == {}
    assert collector._server_ring[-1].get("accelerator_util_pct") is None
    assert not any(
        "pci_bdf=~" in q or "hw_power_watts" in q or q.startswith(("avg(hw_gpu_", "sum(hw_gpu_", "sum(hw_power_"))
        for q in seen_queries
    )

    # 4. Steady-state poll <30s later emits zero XPUM queries at all
    seen_queries.clear()
    mono_clock["t"] = 175.0
    await collector._poll_prometheus()
    assert client_entries == 4
    assert not any("hw_gpu_utilization_ratio" in q or "hw_power_watts" in q for q in seen_queries)


def test_direct_device_queries_emits_preferred_match_re2():
    from dataclasses import replace

    from llm_d_lens.hardware.models import DeviceMetricSource
    from llm_d_lens.hardware.registry import get_profile

    nvidia_profile = get_profile("nvidia")
    assert nvidia_profile is not None and nvidia_profile.telemetry is not None

    custom_sources = dict(nvidia_profile.telemetry.device_metric_sources)
    custom_sources["power"] = DeviceMetricSource(
        metric="hw_power_watts",
        unit="watt",
        output_unit="watt",
        aggregation="sum",
        tile_aggregation="sum",
        match={"hw_sensor_location": "exact"},
        preferred_match={
            "hw_sensor_location": "card",  # overridden by exact_match
            "sensor_domain": "a.b+c",  # not overridden -> RE2 escaped with |
            "namespace": "ignored-ns",  # overridden by namespace
            "pod": "ignored-pod",  # overridden by serving_pod_re when set
        },
    )
    custom_profile = replace(
        nvidia_profile,
        telemetry=replace(
            nvidia_profile.telemetry,
            allocation_join="extended-resource",
            device_metric_sources=custom_sources,
        ),
    )

    # 1. Single-namespace without serving_pod_re delegates to _device_queries (which uses _selector)
    single_q = telemetry_live._direct_device_queries([custom_profile], ["ns-1"])
    assert 'hw_sensor_location="exact"' in single_q["gpu_power_watts"]
    assert 'hw_sensor_location=~"card|"' not in single_q["gpu_power_watts"]
    assert 'sensor_domain=~"a\\\\.b\\\\+c|"' in single_q["gpu_power_watts"]
    assert 'namespace="ns-1"' in single_q["gpu_power_watts"]
    assert 'namespace=~"ignored-ns|"' not in single_q["gpu_power_watts"]

    # 2. Multi-namespace with serving_pod_re overrides namespace & pod, keeps unoverridden preferred_match
    multi_q = telemetry_live._direct_device_queries(
        [custom_profile],
        ["ns-1", "ns-2"],
        serving_pod_re="decode-0|prefill-0",
    )
    power_q = multi_q["gpu_power_watts"]
    assert 'hw_sensor_location="exact"' in power_q
    assert 'hw_sensor_location=~"card|"' not in power_q
    assert 'namespace=~"ns-1|ns-2"' in power_q
    assert 'namespace=~"ignored-ns|"' not in power_q
    assert 'pod=~"decode-0|prefill-0"' in power_q
    assert 'pod=~"ignored-pod|"' not in power_q
    assert 'sensor_domain=~"a\\\\.b\\\\+c|"' in power_q


@pytest.mark.asyncio
async def test_poll_prometheus_tier2_intel_xpu_source_b_pod_ip_ha_dedup_and_partial_node_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Tier 2 live Intel XPU fallback: empty kube_node_labels, pod_ip alias, preferred_match, HA dedup, top-k guard."""
    from llm_d_lens.hardware.registry import get_profile
    from llm_d_lens.monitoring.profiling import service as profiling_service

    _forbid_k8s_calls(monkeypatch)
    xpu_profile = get_profile("intel-xpu")
    nv_profile = get_profile("nvidia")
    assert xpu_profile is not None and nv_profile is not None
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [nv_profile, xpu_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(profiling_service, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        profiling_service,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    profiling_service._components_cache.clear()

    async def _profiling_prom_query(_client, expr: str):
        if "kube_pod_labels" in expr:
            return [
                {"metric": {"pod": "decode-0", "label_llm_d_ai_role": "decode"}, "value": [0, "1"]},
                {"metric": {"pod": "epp-0", "label_llm_d_ai_role": "epp"}, "value": [0, "1"]},
            ]
        return []

    monkeypatch.setattr(profiling_service, "_query", _profiling_prom_query)

    seen_queries: list[str] = []
    pods_active = {"value": True}

    async def _live_prom_query(_client, expr: str):
        seen_queries.append(expr)
        if not pods_active["value"]:
            return []
        if expr == 'kube_pod_info{namespace="ns-xpu-t2"}':
            return [
                {
                    "metric": {
                        "pod": "decode-0",
                        "namespace": "ns-xpu-t2",
                        "node": "xpu-node-1",
                        "host_ip": "10.0.1.10",
                        "pod_ip": "10.244.1.20",
                    },
                    "value": [0, "1"],
                },
                {
                    "metric": {
                        "pod": "epp-0",
                        "namespace": "ns-xpu-t2",
                        "node": "epp-only-node",
                    },
                    "value": [0, "1"],
                },
                {
                    "metric": {
                        "pod": "aiperf-runner-1",
                        "namespace": "ns-xpu-t2",
                        "node": "runner-node",
                    },
                    "value": [0, "1"],
                },
            ]
        if expr == 'kube_pod_info{node=~"xpu-node-1"}':
            return [
                {
                    "metric": {
                        "pod": "xpumd-ds-1",
                        "namespace": "intel-xpumd",
                        "node": "xpu-node-1",
                        "host_ip": "10.0.1.10",
                        "pod_ip": "10.244.1.88",
                    },
                    "value": [0, "1"],
                }
            ]
        if expr == "node_uname_info":
            return [
                {"metric": {"nodename": "xpu-node-1", "instance": "10.0.1.10:9100"}, "value": [0, "1"]},
                {"metric": {"nodename": "epp-only-node", "instance": "10.0.1.99:9100"}, "value": [0, "1"]},
            ]
        if expr.startswith("kube_node_labels"):
            # Empty kube_node_labels: discovery must still succeed via Source B exporter presence
            return []
        if expr.startswith("kube_pod_container_resource_limits"):
            return [
                # 2 allocated accelerators for decode-0; monitoring suffix MUST be ignored
                {
                    "metric": {
                        "namespace": "ns-xpu-t2",
                        "pod": "decode-0",
                        "container": "vllm",
                        "resource": "gpu_intel_com_i915",
                    },
                    "value": [0, "2"],
                },
                {
                    "metric": {
                        "namespace": "ns-xpu-t2",
                        "pod": "decode-0",
                        "container": "vllm",
                        "resource": "gpu_intel_com_i915_monitoring",
                    },
                    "value": [0, "1"],
                },
                # Runner/EPP pod requests on other nodes must be excluded
                {
                    "metric": {
                        "namespace": "ns-xpu-t2",
                        "pod": "epp-0",
                        "container": "epp",
                        "resource": "gpu_intel_com_i915",
                    },
                    "value": [0, "4"],
                },
            ]
        if expr.startswith("kube_pod_container_resource_requests"):
            return [
                # Same resource in requests must take max(req, lim) = 2, NOT 2 + 2 = 4
                {
                    "metric": {
                        "namespace": "ns-xpu-t2",
                        "pod": "decode-0",
                        "container": "vllm",
                        "resource": "gpu_intel_com_i915",
                    },
                    "value": [0, "2"],
                }
            ]
        if expr == "hw_gpu_info":
            # Source B exporter presence via xpumd pod_ip instance (no node label on metric!)
            return [
                {
                    "metric": {"instance": "10.244.1.88:8080", "pci_bdf": "0000:01:00.0"},
                    "value": [0, "1"],
                }
            ]
        if expr == 'hw_gpu_utilization_ratio{hw_gpu_task="compute-all"}':
            # 8 physical devices on xpu-node-1 (resolved via xpumd pod_ip), 2 active + 6 idle, plus HA replica on dev 1
            rows = [
                # Card 1: 2 tiles (0.60, 0.80 -> avg 0.70 -> 70%) + HA replica on tile 0 (0.50 -> max 0.60)
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "com_intel_subdevice_id": "0",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.60"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "com_intel_subdevice_id": "0",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.50"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "com_intel_subdevice_id": "1",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.80"],
                },
                # Card 2: whole card 50% + HA replica 40% -> max 50%
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:02:00.0",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.50"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:02:00.0",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.40"],
                },
                # Unrelated non-serving node must be filtered out
                {
                    "metric": {
                        "node": "unrelated-node",
                        "pci_bdf": "0000:99:00.0",
                        "hw_gpu_task": "compute-all",
                    },
                    "value": [0, "0.99"],
                },
            ]
            # 6 idle cards on xpu-node-1
            for idx in range(3, 9):
                rows.append(
                    {
                        "metric": {
                            "instance": "10.244.1.88:8080",
                            "pci_bdf": f"0000:0{idx}:00.0",
                            "hw_gpu_task": "compute-all",
                        },
                        "value": [0, "0.0"],
                    }
                )
            return rows
        if expr == 'hw_power_watts{hw_sensor_location=~"card|"}':
            rows = [
                # Card 1: "card" wins over "gpu"/"vram"; HA replica max=180W; "gpu"/"vram" excluded by preferred_match
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "hw_sensor_location": "card",
                    },
                    "value": [0, "180.0"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "hw_sensor_location": "card",
                    },
                    "value": [0, "170.0"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "hw_sensor_location": "gpu",
                    },
                    "value": [0, "999.0"],
                },
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:01:00.0",
                        "hw_sensor_location": "vram",
                    },
                    "value": [0, "888.0"],
                },
                # Card 2: absent hw_sensor_location matches preferred_match; 140W
                {
                    "metric": {
                        "instance": "10.244.1.88:8080",
                        "pci_bdf": "0000:02:00.0",
                    },
                    "value": [0, "140.0"],
                },
            ]
            # 6 idle cards drawing 25W each (150W idle total that MUST be excluded by partial-node guard!)
            for idx in range(3, 9):
                rows.append(
                    {
                        "metric": {
                            "instance": "10.244.1.88:8080",
                            "pci_bdf": f"0000:0{idx}:00.0",
                            "hw_sensor_location": "card",
                        },
                        "value": [0, "25.0"],
                    }
                )
            return rows
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _live_prom_query)
    mono_clock = {"t": 200.0}
    monkeypatch.setattr(telemetry_live.time, "monotonic", lambda: mono_clock["t"])

    task = _make_task(
        "ee164001",
        endpoint_mode="deployment",
        endpoint_cluster_id="c1",
        endpoint_namespace="ns-xpu-t2",
    )
    collector = _make_collector(tmp_path, task=task)

    # 1. Discovery refresh resolves intel-xpu via Source B + node_aliases + alloc_by_node={"xpu-node-1": 2}
    await collector._poll_prometheus()
    assert [p.id for p in collector._hw_profiles] == ["intel-xpu"]
    assert collector._accelerator_label == "XPU"
    assert collector._device_allocations == {}
    assert collector._serving_nodes == ["xpu-node-1"]
    assert collector._alloc_by_node == {"xpu-node-1": 2}
    assert collector._accelerator_available is True
    # Only top-2 active cards selected: util avg(70.0, 50.0)=60.0; power sum(180.0, 140.0)=320.0
    assert collector._server_ring[-1]["accelerator_util_pct"] == pytest.approx(60.0)
    assert collector._server_ring[-1]["accelerator_power_watts"] == pytest.approx(320.0)

    # 2. Steady-state poll (<30s later) does NOT re-run discovery queries and still produces Tier 2 values
    seen_queries.clear()
    mono_clock["t"] = 210.0
    await collector._poll_prometheus()
    assert not any("kube_pod_info" in q or "kube_node_labels" in q or "node_uname_info" in q for q in seen_queries)
    assert collector._server_ring[-1]["accelerator_util_pct"] == pytest.approx(60.0)
    assert collector._server_ring[-1]["accelerator_power_watts"] == pytest.approx(320.0)

    # 3. Terminated pods on 30s refresh clear serving node context -> zero Tier 2 queries on refresh & <30s poll
    pods_active["value"] = False
    seen_queries.clear()
    mono_clock["t"] = 235.0
    await collector._poll_prometheus()
    assert collector._serving_nodes == []
    assert collector._node_aliases == {}
    assert collector._alloc_by_node == {}
    assert collector._server_ring[-1].get("accelerator_util_pct") is None
    assert collector._server_ring[-1].get("accelerator_power_watts") is None
    assert collector._accelerator_available is False
    assert not any(
        q in {'hw_gpu_utilization_ratio{hw_gpu_task="compute-all"}', 'hw_power_watts{hw_sensor_location=~"card|"}'}
        for q in seen_queries
    )
    assert not any("pci_bdf=~" in q or "hw_power_watts" in q for q in seen_queries)

    seen_queries.clear()
    mono_clock["t"] = 240.0
    await collector._poll_prometheus()
    assert not any("hw_gpu_utilization_ratio" in q or "hw_power_watts" in q for q in seen_queries)


@pytest.mark.asyncio
async def test_poll_prometheus_tier2_nvidia_dcgm_node_level_and_tier1_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Tier 2 supports node-level NVIDIA DCGM without pod/namespace labels, while Tier 1 pod-labelled takes precedence."""
    from llm_d_lens.hardware.registry import get_profile
    from llm_d_lens.monitoring.profiling import service as profiling_service

    _forbid_k8s_calls(monkeypatch)
    nv_profile = get_profile("nvidia")
    assert nv_profile is not None
    monkeypatch.setattr(telemetry_live, "_hardware_profiles", lambda: [nv_profile])
    monkeypatch.setattr(telemetry_live, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        telemetry_live,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    monkeypatch.setattr(profiling_service, "create_prometheus_client", _fake_prom_cm())
    monkeypatch.setattr(
        profiling_service,
        "_prometheus_endpoint",
        lambda _cid: _async_val(SimpleNamespace(source="prometheus")),
    )
    profiling_service._components_cache.clear()

    async def _profiling_prom_query(_client, expr: str):
        if "kube_pod_labels" in expr:
            return [{"metric": {"pod": "nv-w-0", "label_llm_d_ai_role": "decode"}, "value": [0, "1"]}]
        return []

    monkeypatch.setattr(profiling_service, "_query", _profiling_prom_query)

    seen_queries: list[str] = []
    mode = {"tier1": False}

    async def _live_prom_query(_client, expr: str):
        seen_queries.append(expr)
        if "kube_pod_info" in expr:
            return [{"metric": {"pod": "nv-w-0", "namespace": "ns-nv-t2", "node": "nv-node-1"}, "value": [0, "1"]}]
        if "kube_pod_container_resource_limits" in expr:
            return [
                {
                    "metric": {"pod": "nv-w-0", "namespace": "ns-nv-t2", "resource": "nvidia_com_gpu"},
                    "value": [0, "2"],
                }
            ]
        # Tier 1 pod-labelled queries: aggregated avg(DCGM_...{namespace="ns-nv-t2",...}) / sum(DCGM_...)
        if expr.startswith("avg(DCGM_FI_DEV_GPU_UTIL"):
            if mode["tier1"]:
                return [{"value": [0, "91.5"]}]
            return []
        if expr.startswith("sum(DCGM_FI_DEV_POWER_USAGE"):
            if mode["tier1"]:
                return [{"value": [0, "450.0"]}]
            return []
        # Scoped discovery probe has namespace="ns-nv-t2" -> empty in node-level mode, populated in tier1 mode
        if expr.startswith("DCGM_FI_DEV_GPU_UTIL{"):
            if mode["tier1"]:
                return [
                    {
                        "metric": {"namespace": "ns-nv-t2", "pod": "nv-w-0", "Hostname": "nv-node-1"},
                        "value": [0, "91.5"],
                    }
                ]
            return []
        # Unscoped Tier 2 / Source B node-level queries (no pod/namespace labels)
        if expr == "DCGM_FI_DEV_GPU_UTIL":
            return [
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-1111", "gpu": "0"}, "value": [0, "60.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-2222", "gpu": "1"}, "value": [0, "80.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-3333", "gpu": "2"}, "value": [0, "0.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-4444", "gpu": "3"}, "value": [0, "0.0"]},
            ]
        if expr == "DCGM_FI_DEV_POWER_USAGE":
            return [
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-1111", "gpu": "0"}, "value": [0, "210.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-2222", "gpu": "1"}, "value": [0, "240.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-3333", "gpu": "2"}, "value": [0, "45.0"]},
                {"metric": {"Hostname": "nv-node-1", "UUID": "GPU-4444", "gpu": "3"}, "value": [0, "45.0"]},
            ]
        return []

    monkeypatch.setattr(telemetry_live, "_prom_query", _live_prom_query)
    mono_clock = {"t": 300.0}
    monkeypatch.setattr(telemetry_live.time, "monotonic", lambda: mono_clock["t"])

    task = _make_task(
        "ee164002",
        endpoint_mode="deployment",
        endpoint_cluster_id="c1",
        endpoint_namespace="ns-nv-t2",
    )
    collector = _make_collector(tmp_path, task=task)

    # 1. Node-level DCGM (no pod/namespace labels, empty kube_node_labels) -> Tier 2 fills util & power
    await collector._poll_prometheus()
    assert [p.id for p in collector._hw_profiles] == ["nvidia"]
    assert collector._accelerator_label == "GPU"
    assert collector._serving_nodes == ["nv-node-1"]
    assert collector._alloc_by_node == {"nv-node-1": 2}
    # Top 2 active GPUs selected: util avg(60, 80)=70.0; power sum(210, 240)=450.0
    assert collector._server_ring[-1]["accelerator_util_pct"] == pytest.approx(70.0)
    assert collector._server_ring[-1]["accelerator_power_watts"] == pytest.approx(450.0)
    assert collector._accelerator_available is True

    # 2. When pod-labelled Tier 1 returns BOTH util & power on steady-state poll, Tier 1 takes precedence
    #    and ZERO unaggregated Tier 2 DCGM queries are emitted!
    mode["tier1"] = True
    seen_queries.clear()
    mono_clock["t"] = 310.0
    await collector._poll_prometheus()
    assert collector._server_ring[-1]["accelerator_util_pct"] == pytest.approx(91.5)
    assert collector._server_ring[-1]["accelerator_power_watts"] == pytest.approx(450.0)
    assert "DCGM_FI_DEV_GPU_UTIL" not in seen_queries
    assert "DCGM_FI_DEV_POWER_USAGE" not in seen_queries


def test_live_collector_snapshot_attaches_prometheus_metrics_by_profile(tmp_path: Path) -> None:
    from llm_d_lens.hardware.registry import get_profile
    from llm_d_lens.hardware.telemetry import NEUTRAL_DEVICE_METRIC_PLACEHOLDERS

    collector = _make_collector(tmp_path)

    # 1. Unattributed (no discovered profiles) -> neutral placeholders
    snap_neutral = collector.snapshot()
    pm_neutral = snap_neutral["prometheus_metrics"]
    assert pm_neutral["profiles"] == []
    assert pm_neutral["device"] == dict(NEUTRAL_DEVICE_METRIC_PLACEHOLDERS)
    assert pm_neutral["pod"] == {}
    assert len(json.dumps(snap_neutral)) < 40 * 1024

    # 2. Intel XPU -> Intel XPUM metric expressions
    intel = get_profile("intel-xpu")
    assert intel is not None
    collector._hw_profiles = [intel]
    snap_intel = collector.snapshot()
    pm_intel = snap_intel["prometheus_metrics"]
    assert pm_intel["profiles"] == ["intel-xpu"]
    assert pm_intel["device"]["utilization"] == 'hw_gpu_utilization_ratio{hw_gpu_task="compute-all"} * 100'
    assert pm_intel["device"]["power"] == 'hw_power_watts{hw_sensor_location=~"card|"}'
    assert pm_intel["device"]["device_info"] == "hw_gpu_info"
    assert pm_intel["pod"] == {}

    # 3. NVIDIA -> DCGM metric expressions + vLLM pod metrics
    nvidia = get_profile("nvidia")
    assert nvidia is not None
    collector._hw_profiles = [nvidia]
    snap_nvidia = collector.snapshot()
    pm_nvidia = snap_nvidia["prometheus_metrics"]
    assert pm_nvidia["profiles"] == ["nvidia"]
    assert pm_nvidia["device"]["vram"] == "(DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) * 1048576"
    assert pm_nvidia["device"]["device_info"] == "DCGM_FI_DEV_GPU_UTIL"
    assert pm_nvidia["pod"]["gpu_cache_usage"] == "vllm:kv_cache_usage_perc | vllm:gpu_cache_usage_perc"

    # 4. Multi-profile -> deduplicated " | " join
    collector._hw_profiles = [intel, nvidia]
    snap_mixed = collector.snapshot()
    pm_mixed = snap_mixed["prometheus_metrics"]
    assert pm_mixed["profiles"] == ["intel-xpu", "nvidia"]
    assert (
        pm_mixed["device"]["utilization"]
        == 'hw_gpu_utilization_ratio{hw_gpu_task="compute-all"} * 100 | DCGM_FI_DEV_GPU_UTIL'
    )
    assert pm_mixed["device"]["power"] == 'hw_power_watts{hw_sensor_location=~"card|"} | DCGM_FI_DEV_POWER_USAGE'
    assert len(json.dumps(snap_mixed)) < 40 * 1024
