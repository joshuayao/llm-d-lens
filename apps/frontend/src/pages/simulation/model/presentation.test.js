import test from 'node:test';
import assert from 'node:assert/strict';
import {
    NEUTRAL_DEVICE_AGGREGATIONS,
    NEUTRAL_DEVICE_METRICS,
    POST_RUN_TAB_LABELS,
    TTFT_BAR_OPACITY_BY_KEY,
    backendOptionValue,
    buildModelServicePoolSummary,
    buildHardwareTopologyModel,
    buildKvOffloadTransferView,
    buildNetworkDataPlaneView,
    buildNixlBandwidthView,
    buildRecordedFlowData,
    buildRecordedFlowFrames,
    buildSimulationSectionAlerts,
    buildStageLatencyView,
    buildTtftDecompositionView,
    clampPercent,
    filterActiveModelTokens,
    formatBytePair,
    formatByteRate,
    formatByteRatePair,
    formatBytes,
    formatCount,
    formatDecimal,
    formatDriftMs,
    formatDuration,
    formatDurationSeconds,
    formatEnergyWh,
    formatMilliseconds,
    formatModelTokenOptionLabel,
    formatNumber,
    formatPostRunTabLabel,
    formatStageName,
    formatWatts,
    hasServerLatencyTelemetry,
    isLegacyPooledPd,
    isBenchmarkRunnerPod,
    mergePrometheusMetrics,
    normalizeAllocationTelemetry,
    normalizeStageStackSeries,
    numberAt,
    resolveCachedInputTokenShare,
    resolveDeviceMetric,
    resolveKvTierCapacityDisplay,
    resolveNodeLocalDiskSummary,
    resolvePodMetric,
    resolvePostRunTabNavigation,
    resolveTelemetryPools,
    scopeTelemetryToPool,
    selectByteRateUnitScale,
    selectByteUnitScale,
    stageAreaLayers,
    taskMetrics,
} from './presentation.js';
import { requestJson } from './client.js';

test('zero measurements remain available and invalid aliases are skipped', () => {
    assert.equal(numberAt({ a: null, b: '', c: 'invalid', d: 0 }, ['a', 'b', 'c', 'd']), 0);
    assert.equal(numberAt({}, ['value']), null);
    assert.equal(backendOptionValue('ttft_slo', 0.5), '500 ms');
    assert.equal(backendOptionValue('tpot_slo', 0.05), '50 ms');
    assert.doesNotMatch(backendOptionValue('tpot_slo', 0.05), /ms\/tok|\d\s*s\b/);
});
test('running duration begins at execution rather than queued startup', () => {
    assert.equal(formatDuration({ status: 'running', started_at: '2026-01-01' }, {}, 0), 'Preparing…');
    assert.equal(formatDuration({ status: 'running', execution_started_at: '2026-01-01T00:00:00Z' }, {}, Date.parse('2026-01-01T00:00:30Z')), '30 s');
    assert.equal(formatDuration({ status: 'completed' }, { duration_seconds: 0 }), '0 s');
});
test('completion fallback preserves error percentage and SLO units', () => {
    const metrics = taskMetrics({ live_summary: { completion_timeline: [{ completed_requests: 10, failed_requests: 2 }] }, simulation: { backend_options: { ttft_slo: 0.5 } } });
    assert.equal(metrics.errorRate, 20);
    assert.equal(metrics.ttftSloMs, 500);
    assert.equal(metrics.tpot, null);
});
test('Simulation transport retains field errors and abort identity', async t => {
    t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: [{ msg: 'Invalid trace' }, { message: 'Missing backend' }] }, { status: 422 }));
    await assert.rejects(requestJson('/api/v1/simulation/tasks'), /Invalid trace; Missing backend/);
    const aborted = new DOMException('cancelled', 'AbortError');
    t.mock.method(globalThis, 'fetch', async () => { throw aborted; });
    await assert.rejects(requestJson('/api/v1/simulation/tasks'), e => e === aborted);
});

test('buildRecordedFlowData excludes benchmark runner pods, classifies EPP, and preserves decode pods when prefill is absent', () => {
    const serverTelemetry = {
        available: true,
        status: 'available',
        topology_mode: 'disaggregated',
        namespace: 'llm-d-sim',
        router: {
            request_rate_rps: { mean: 0.78 },
        },
        summary: {
            request_rate_rps: { mean: 0.59 },
            output_token_rate_tps: { mean: 556.8 },
        },
        per_pod: [
            { pod: 'llm-d-lens-sim-7df77121-d60bc0', role: 'model-server' },
            { pod: 'optimized-baseline-epp-5c569b9f79-rrkvd', role: 'model-server' },
            {
                pod: 'optimized-baseline-xpu-vllm-decode-545f64b875-ldpkq',
                role: 'decode',
                request_rate_rps: { mean: 0.59 },
                output_token_rate_tps: { mean: 556.8 },
                kv_cache_usage_percent: { mean: 20.6 },
            },
        ],
    };

    const flow = buildRecordedFlowData(serverTelemetry);
    assert.ok(flow);
    assert.equal(flow.hasTraffic, true);
    const allPodNames = flow.components.flatMap((c) => (c.instances || []).map((i) => i.name));
    assert.ok(!allPodNames.includes('llm-d-lens-sim-7df77121-d60bc0'));
    assert.ok(!allPodNames.includes('optimized-baseline-epp-5c569b9f79-rrkvd'));
    const decodeComp = flow.components.find((c) => c.role === 'decode');
    assert.ok(decodeComp, 'Expected decode component to be preserved when prefillPods is empty');
    assert.equal(decodeComp.instances[0].name, 'optimized-baseline-xpu-vllm-decode-545f64b875-ldpkq');
    assert.equal(decodeComp.instances[0].request_rate, 0.59);
    assert.ok(flow.components.some((c) => c.role === 'epp'));
    // Defensive historical compatibility: runner pod exclusion still recognizes legacy trace-replayer- prefixes
    assert.equal(isBenchmarkRunnerPod({ pod: 'trace-replayer-runner-0' }), true);
    assert.equal(isBenchmarkRunnerPod({ pod: 'aiperf-runner-0' }), true);
});

test('buildRecordedFlowFrames produces time-stepped traffic frames from server series and role_series', () => {
    const frames = buildRecordedFlowFrames({
        client_series: {
            origin_epoch: 1700000000,
            bucket_seconds: 5,
            buckets: [
                { mid_seconds: 2.5, arrived_rps: 6.6, throughput_rps: 0.0, output_tok_per_s: 0.0, in_flight_concurrency: 33 },
                { mid_seconds: 7.5, arrived_rps: 2.6, throughput_rps: 1.2, output_tok_per_s: 600.0, in_flight_concurrency: 38 },
            ],
        },
        server_telemetry: {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            step_seconds: 5,
            router: { request_rate_rps: { mean: 0.8 } },
            per_pod: [
                { pod: 'llm-d-lens-sim-runner-0', role: 'model-server' },
                { pod: 'decode-pod-0', role: 'decode', request_rate_rps: { mean: 1.0 }, output_token_rate_tps: { mean: 500 } },
            ],
            series: [
                { elapsed_seconds: 0, request_rate_rps: 0, output_token_rate_tps: 0, running_requests: 0, kv_cache_usage_percent: 0 },
                { elapsed_seconds: 5, request_rate_rps: 1.2, output_token_rate_tps: 610, running_requests: 38, kv_cache_usage_percent: 46.9 },
            ],
            role_series: [
                { decode_request_rate_rps: 0, decode_output_token_rate_tps: 0, decode_running_requests: 0, decode_kv_cache_usage_percent: 0 },
                { decode_request_rate_rps: 1.2, decode_output_token_rate_tps: 610, decode_running_requests: 38, decode_kv_cache_usage_percent: 46.9 },
            ],
        },
    });

    assert.equal(frames.length, 2);
    assert.equal(frames[0].t, 0);
    assert.equal(frames[0].runningRequests, 0);
    assert.equal(frames[1].t, 5);
    assert.equal(frames[1].rps, 1.2);
    assert.equal(frames[1].outputTps, 610);
    assert.equal(frames[1].runningRequests, 38);
    assert.equal(frames[1].kvCachePct, 46.9);
    const decodeFrame = frames[1].flowData.components.find((c) => c.role === 'decode');
    assert.equal(decodeFrame.instances[0].request_rate, 1.2);
    assert.equal(decodeFrame.instances[0].kv_cache_usage_perc, 46.9);
});

test('formatMilliseconds preserves integer clarity, formats floats to 2 decimals, and clampPercent bounds 0..100', () => {
    assert.equal(formatMilliseconds(null), '—');
    assert.equal(formatMilliseconds(0), '0 ms');
    assert.equal(formatMilliseconds(0.05), '0.05 ms');
    assert.equal(formatMilliseconds(0.09), '0.09 ms');
    assert.equal(formatMilliseconds(0.0045), '0.00 ms');
    assert.equal(formatMilliseconds(0.7), '0.70 ms');
    assert.equal(formatMilliseconds(3.4), '3.40 ms');
    assert.equal(formatMilliseconds(500), '500 ms');
    assert.equal(formatMilliseconds(2070.816), '2,070.82 ms');
    assert.equal(clampPercent(null), null);
    assert.equal(clampPercent(-0.5), 0);
    assert.equal(clampPercent(100.00025421224746), 100);
    assert.equal(clampPercent(42.5), 42.5);
});

test('formatStageName returns canonical v2 stage labels and safe fallbacks', () => {
    assert.equal(formatStageName('epp_scheduling'), 'EPP Scheduling');
    assert.equal(formatStageName('queue_time'), 'Queue Wait');
    assert.equal(formatStageName('queue_time', 'server_telemetry', { isRoleSeparatedPd: true }), 'Prefill Queue');
    assert.equal(formatStageName('prefill_time'), 'Prefill Execution');
    assert.equal(formatStageName('decode_ttft_step'), 'Decode First-Token');
    assert.equal(formatStageName('decode_time'), 'Decode Generation');
    assert.equal(formatStageName('gateway_overhead'), 'Gateway & Routing Overhead');
    assert.equal(formatStageName('engine_overhead'), 'Legacy Server Residual');
    assert.equal(formatStageName('kv_transfer'), 'KV Transfer (NIXL)');
    assert.equal(formatStageName('ttft_unattributed'), 'Client TTFT');
    assert.equal(formatStageName('ttft_unattributed', 'pd_pooled_fallback'), 'P/D Engine & Gateway TTFT');
    assert.equal(formatStageName(''), '—');
    assert.equal(formatStageName(null), '—');
    assert.equal(formatStageName('custom_stage'), 'Custom Stage');
});

test('normalizeStageStackSeries preserves all-null gaps, clamps negatives, and zeroes partial-null siblings', () => {
    const normalized = normalizeStageStackSeries(
        [
            { t: 0, epp_sched_ms: null, queue_ms: null, prefill_ms: null, decode_ms: null },
            { t: 10, epp_sched_ms: -2, queue_ms: Number.NaN, prefill_ms: 120, decode_ms: undefined },
            { t: 20, epp_sched_ms: ' ', queue_ms: false, prefill_ms: Number.POSITIVE_INFINITY, decode_ms: null },
        ],
        ['epp_sched_ms', 'queue_ms', 'prefill_ms', 'decode_ms'],
    );
    assert.deepEqual(normalized[0], { t: 0, epp_sched_ms: null, queue_ms: null, prefill_ms: null, decode_ms: null });
    assert.deepEqual(normalized[1], { t: 10, epp_sched_ms: 0, queue_ms: 0, prefill_ms: 120, decode_ms: 0 });
    assert.deepEqual(normalized[2], { t: 20, epp_sched_ms: null, queue_ms: null, prefill_ms: null, decode_ms: null });
});

test('buildStageLatencyView prefers canonical forensics.stage_latency_breakdown and normalizes p50/p90 series', () => {
    const view = buildStageLatencyView(
        {
            stage_latency_breakdown: {
                available: true,
                source: 'server_telemetry',
                has_p90_series: true,
                dominant_e2e_stage: 'decode_time',
                dominant_ttft_stage: 'prefill_time',
                dominant_e2e_stage_p90: 'queue_time',
                dominant_ttft_stage_p90: 'queue_time',
                p50: {
                    available: true,
                    epp_scheduling_ms: 2.4,
                    queue_time_ms: 18.0,
                    prefill_time_ms: 140.0,
                    decode_time_ms: 820.0,
                    gateway_overhead_ms: 14.6,
                    ttft_stage_ms: 175.0,
                    total_stage_ms: 995.0,
                    share_of_e2e_pct: { epp_scheduling: 0.2, queue_time: 1.8, prefill_time: 14.1, decode_time: 82.4, gateway_overhead: 1.5 },
                    share_of_ttft_pct: { epp_scheduling: 1.4, queue_time: 10.3, prefill_time: 80.0, gateway_overhead: 8.3 },
                },
                p90: {
                    available: true,
                    epp_scheduling_ms: 4.0,
                    queue_time_ms: 1400.0,
                    prefill_time_ms: 260.0,
                    decode_time_ms: 950.0,
                    gateway_overhead_ms: 26.0,
                    ttft_stage_ms: 1690.0,
                    total_stage_ms: 2640.0,
                    share_of_e2e_pct: { epp_scheduling: 0.2, queue_time: 53.0, prefill_time: 9.8, decode_time: 36.0, gateway_overhead: 1.0 },
                    share_of_ttft_pct: { epp_scheduling: 0.2, queue_time: 82.8, prefill_time: 15.4, gateway_overhead: 1.5 },
                },
                peak_window_shift: {
                    detected: true,
                    summary: 'Peak window at t=145s shifted dominant stage from Decode Time to Queue Time.',
                },
                series: [
                    { t: 0, epp_sched_ms: null, queue_ms: null, prefill_ms: null, decode_ms: null },
                    { t: 15, epp_sched_ms: 2.1, queue_ms: 14.5, prefill_ms: 112, decode_ms: 840, epp_sched_p90_ms: 4.2, queue_p90_ms: 1400, prefill_p90_ms: 210, decode_p90_ms: 980 },
                ],
            },
        },
        null,
        null,
    );

    assert.equal(view.available, true);
    assert.equal(view.source, 'server_telemetry');
    assert.equal(view.hasP90, true);
    assert.equal(view.dominantE2eStage, 'decode_time');
    assert.equal(view.dominantE2eStageP90, 'queue_time');
    assert.equal(view.peakWindowShift.detected, true);
    assert.equal(view.p50Series[0].decode_ms, null);
    assert.deepEqual(view.p50Series[1], { t: 15, epp_sched_ms: 2.1, queue_ms: 14.5, prefill_ms: 112, decode_ms: 840 });
    assert.deepEqual(view.p90Series[1], { t: 15, epp_sched_ms: 4.2, queue_ms: 1400, prefill_ms: 210, decode_ms: 980 });
});

test('buildStageLatencyView falls back to legacy serverTelemetry without double-counting EPP scheduling', () => {
    const view = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            router: {
                scheduler_latency_p50_ms: { mean: 3 },
                scheduler_latency_p90_ms: { mean: 6 },
            },
            summary: {
                vllm_queue_time_p50_ms: { mean: 12 },
                vllm_prefill_time_p50_ms: { mean: 85 },
                vllm_decode_time_p50_ms: { mean: 300 },
                vllm_queue_time_p90_ms: { mean: 45 },
                vllm_prefill_time_p90_ms: { mean: 150 },
                vllm_decode_time_p90_ms: { mean: 450 },
            },
            series: [
                { elapsed_seconds: 5, router_scheduler_latency_p50_ms: 3, vllm_queue_time_p50_ms: 12, vllm_prefill_time_p50_ms: 85, vllm_decode_time_p50_ms: 300 },
            ],
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { p50: 110, p90: 220 },
                    e2e_ms: { p50: 410, p90: 670 },
                },
            },
        },
    );

    assert.equal(view.available, true);
    assert.equal(view.source, 'server_telemetry');
    assert.equal(view.hasP90, true);
    // gateway_overhead = max(0, 110 - (3 + 12 + 85)) = 10
    assert.equal(view.slices.p50.gateway_overhead_ms, 10);
    assert.equal(view.slices.p50.ttft_stage_ms, 110);
    assert.equal(view.slices.p50.total_stage_ms, 410);
    assert.equal(view.dominantE2eStage, 'decode_time');
    assert.equal(view.dominantTtftStage, 'prefill_time');
    assert.equal(view.slices.p90.gateway_overhead_ms, 19);
});

test('buildStageLatencyView handles client_fallback math and zero/null guards', () => {
    const clientView = buildStageLatencyView(
        {},
        { available: false },
        {
            windows: {
                profiling: {
                    ttft_ms: { p50: 120, p90: 250, avg: 140 },
                    e2e_ms: { p50: 1000, p90: 1200, avg: 1040 },
                },
            },
            buckets: [
                { mid_seconds: 5, ttft: { p50: 120, p90: 250 }, e2e: { p50: 1000, p90: 1200 } },
                { mid_seconds: 10, ttft_ms: { p50: 300, p90: 400 }, e2e_ms: { p50: 200, p90: 350 } },
            ],
        },
    );

    assert.equal(clientView.available, true);
    assert.equal(clientView.source, 'client_fallback');
    assert.equal(clientView.hasP90, true);
    assert.equal(clientView.slices.p50.decode_time_ms, 880);
    assert.equal(clientView.slices.p50.queue_time_ms, null);
    assert.equal(clientView.slices.p50.share_of_e2e_pct.decode_time, 88);
    assert.equal(clientView.slices.p50.share_of_e2e_pct.ttft_unattributed, 12);
    assert.equal(clientView.dominantE2eStage, 'decode_time');
    assert.equal(clientView.dominantTtftStage, null);
    assert.deepEqual(clientView.p50Series[1], { t: 10, ttft_ms: 300, decode_ms: 0 });

    // Zero-denominator guard & unavailable guard
    const zeroView = buildStageLatencyView(
        {},
        { available: false },
        { windows: { profiling: { ttft_ms: { p50: 0 }, e2e_ms: { p50: 0 } } }, buckets: [] },
    );
    assert.equal(zeroView.available, true);
    assert.equal(zeroView.slices.p50.share_of_e2e_pct.decode_time, null);
    assert.equal(zeroView.slices.p50.share_of_e2e_pct.ttft_unattributed, null);
    assert.equal(zeroView.dominantE2eStage, null);

    const unavailable = buildStageLatencyView({ stage_latency_breakdown: { available: false, source: 'unavailable' } }, null, null);
    assert.equal(unavailable.available, false);
    assert.equal(unavailable.source, 'unavailable');
});

test('filterActiveModelTokens keeps only active, non-expired tokens with IDs', () => {
    const now = Date.parse('2026-11-26T00:00:00Z');
    const filtered = filterActiveModelTokens([
        null,
        { id: '', name: 'empty', status: 'active' },
        { id: 'tok-active', name: 'Primary', status: 'active', tokenHint: 'ab12' },
        { id: 'tok-case', name: 'Upper', status: 'ACTIVE', expiresAt: '2026-11-27T00:00:00Z' },
        { id: 'tok-snake', name: 'Snake', status: 'active', expires_at: '2026-11-26T00:00:01Z' },
        { id: 'tok-expired', name: 'Expired', status: 'active', expiresAt: '2026-11-25T23:59:59Z' },
        { id: 'tok-boundary', name: 'AtNow', status: 'active', expires_at: '2026-11-26T00:00:00Z' },
        { id: 'tok-revoked', name: 'Revoked', status: 'revoked' },
    ], now);
    assert.deepEqual(filtered.map((item) => item.id), ['tok-active', 'tok-case', 'tok-snake']);
    assert.deepEqual(filterActiveModelTokens(null, now), []);
});

test('formatModelTokenOptionLabel displays name and masked hint without secrets', () => {
    assert.equal(formatModelTokenOptionLabel({ id: '1', name: 'ci-key', tokenHint: '9f8e' }), 'ci-key (lens-mk-…9f8e)');
    assert.equal(formatModelTokenOptionLabel({ id: '2', name: 'snake-key', token_hint: '1234' }), 'snake-key (lens-mk-…1234)');
    assert.equal(formatModelTokenOptionLabel({ id: '3', name: 'legacy-key', tokenHint: 'lens-mk-' }), 'legacy-key (lens-mk-…)');
    assert.equal(formatModelTokenOptionLabel({ id: '4', name: 'plain-key' }), 'plain-key');
});

test('formatNumber and sibling numeric formatters reject non-numeric, empty, boolean, NaN, and Infinity inputs', () => {
    for (const invalid of ['TTFT P50', 'worker-0', '', '   ', true, false, NaN, Infinity, -Infinity, null, undefined, {}, []]) {
        assert.equal(formatNumber(invalid), '—', `Expected formatNumber(${String(invalid)}) === '—'`);
        assert.equal(formatNumber(invalid, ' s'), '—');
        assert.equal(formatCount(invalid), '—', `Expected formatCount(${String(invalid)}) === '—'`);
        assert.equal(formatMilliseconds(invalid), '—', `Expected formatMilliseconds(${String(invalid)}) === '—'`);
        assert.equal(formatDurationSeconds(invalid), '—', `Expected formatDurationSeconds(${String(invalid)}) === '—'`);
        assert.equal(formatWatts(invalid), '—', `Expected formatWatts(${String(invalid)}) === '—'`);
        assert.equal(formatEnergyWh(invalid), '—', `Expected formatEnergyWh(${String(invalid)}) === '—'`);
        assert.equal(formatDriftMs(invalid), '—', `Expected formatDriftMs(${String(invalid)}) === '—'`);
        assert.equal(clampPercent(invalid), null, `Expected clampPercent(${String(invalid)}) === null`);
        assert.equal(formatBytes(invalid), null, `Expected formatBytes(${String(invalid)}) === null`);
    }

    assert.equal(formatDecimal(0), '0');
    assert.equal(formatDecimal(-0), '0');
    assert.equal(formatDecimal(42), '42');
    assert.equal(formatDecimal(12.5), '12.50');
    assert.equal(formatDecimal(12.346), '12.35');
    assert.equal(formatDecimal(0.0045), '0.00');
    assert.equal(formatDecimal(-0.001), '0.00');
    assert.equal(formatDecimal(-0.005), '-0.01');
    assert.equal(formatDecimal(2070.816), '2,070.82');

    assert.equal(formatNumber(0), '0');
    assert.equal(formatNumber(12.5, ' s'), '12.50 s');
    assert.equal(formatNumber('12.5', ' req/s'), '12.50 req/s');
    assert.equal(formatNumber(12.346), '12.35');
    assert.equal(formatNumber(1000), '1K');
    assert.equal(formatNumber(2000), '2K');
    assert.equal(formatNumber(1500), '1.50K');
    assert.equal(formatNumber(1234.56), '1.23K');
    assert.equal(formatNumber(999999), '1.00M');
    assert.equal(formatNumber(1000000), '1M');
    assert.equal(formatNumber(-1500), '-1.50K');
    assert.equal(formatNumber(-999999), '-1.00M');
    assert.equal(formatCount(1234.6), '1,235');
    assert.equal(formatCount('42'), '42');
    assert.equal(formatDurationSeconds(0), '0 s');
    assert.equal(formatDurationSeconds(-1), '—');
    assert.equal(formatWatts(310), '310 W');
    assert.equal(formatWatts(310.456), '310.46 W');
    assert.equal(formatWatts(45.5), '45.50 W');
    assert.equal(formatEnergyWh(10.3), '10.30 Wh');
    assert.equal(formatEnergyWh(2000), '2 kWh');
    assert.equal(formatEnergyWh(1500), '1.50 kWh');
    assert.equal(formatDriftMs(0), '0 ms');
    assert.equal(formatDriftMs(-0), '0 ms');
    assert.equal(formatDriftMs(0.004), '0.00 ms');
    assert.equal(formatDriftMs(-0.001), '0.00 ms');
    assert.equal(formatDriftMs(-0.005), '-0.01 ms');
    assert.equal(formatDriftMs(2.5), '+2.50 ms');
    assert.equal(formatDriftMs(-2), '-2 ms');
    assert.equal(formatBytes(0), '0 B');
    assert.equal(formatBytes(512), '512 B');
    assert.equal(formatBytes(1024), '1 KiB');
    assert.equal(formatBytes(1536), '1.50 KiB');
    assert.equal(formatBytes(1024 ** 4), '1 TiB');
    assert.equal(formatBytes(1.5 * (1024 ** 4)), '1.50 TiB');
    assert.equal(formatBytes(2 * (1024 ** 5)), '2 PiB');
    assert.equal(formatBytes(-0.001), '0.00 B');
    assert.equal(formatBytes(-0), '0 B');
    assert.equal(backendOptionValue('ttft_slo', ''), '—');
    assert.equal(backendOptionValue('error_rate_slo', false), '—');
});

test('adaptive binary byte/rate formatters and scale selectors support B..PiB and B/s..PiB/s with t108 precision', () => {
    const KiB = 1024;
    const MiB = 1024 ** 2;
    const GiB = 1024 ** 3;
    const TiB = 1024 ** 4;
    const PiB = 1024 ** 5;

    for (const invalid of [null, undefined, '', '   ', true, false, NaN, Infinity, -Infinity, {}, []]) {
        assert.equal(formatByteRate(invalid), null);
        assert.equal(formatBytePair(invalid, invalid), null);
        assert.equal(formatByteRatePair(invalid, invalid), null);
    }

    assert.equal(formatByteRate(0), '0 B/s');
    assert.equal(formatByteRate(-0), '0 B/s');
    assert.equal(formatByteRate(-0.001), '0.00 B/s');
    assert.equal(formatByteRate(512), '512 B/s');
    assert.equal(formatByteRate(1536), '1.50 KiB/s');
    assert.equal(formatByteRate(50 * MiB), '50 MiB/s');
    assert.equal(formatByteRate(12.5 * GiB), '12.50 GiB/s');
    assert.equal(formatByteRate(2 * TiB), '2 TiB/s');
    assert.equal(formatByteRate(3.25 * PiB), '3.25 PiB/s');

    // formatBytePair: shared vs distinct units, zero handling, missing sides
    assert.equal(formatBytePair(0, 0), '0 / 0 B');
    assert.equal(formatBytePair(0, 2 * TiB), '0 / 2 TiB');
    assert.equal(formatBytePair(2 * TiB, 0), '2 / 0 TiB');
    assert.equal(formatBytePair(1.5 * TiB, 4 * TiB), '1.50 / 4 TiB');
    assert.equal(formatBytePair(512 * GiB, 2 * TiB), '512 GiB / 2 TiB');
    assert.equal(formatBytePair(1.25 * PiB, 4 * PiB), '1.25 / 4 PiB');
    assert.equal(formatBytePair(2 * TiB, null), '2 TiB / —');
    assert.equal(formatBytePair(null, 512 * GiB), '— / 512 GiB');

    // formatByteRatePair: defaults missing side to 0 when peer is finite, shares or splits units
    assert.equal(formatByteRatePair(null, 50 * MiB), '0 / 50 MiB/s');
    assert.equal(formatByteRatePair(50 * MiB, null), '50 / 0 MiB/s');
    assert.equal(formatByteRatePair(0, 0), '0 / 0 B/s');
    assert.equal(formatByteRatePair(12.5 * GiB, 25 * GiB), '12.50 / 25 GiB/s');
    assert.equal(formatByteRatePair(120 * KiB, 12.5 * GiB), '120 KiB/s / 12.50 GiB/s');
    assert.equal(formatByteRatePair(1.5 * TiB, 2 * TiB), '1.50 / 2 TiB/s');

    // selectByteUnitScale & selectByteRateUnitScale
    assert.deepEqual(selectByteUnitScale([]), { unit: 'B', unitIndex: 0, divisor: 1 });
    assert.deepEqual(selectByteUnitScale([null, NaN, '']), { unit: 'B', unitIndex: 0, divisor: 1 });
    assert.deepEqual(selectByteUnitScale([512 * GiB, 2 * TiB]), { unit: 'TiB', unitIndex: 4, divisor: TiB });
    assert.deepEqual(selectByteUnitScale([-5 * PiB, 100 * GiB]), { unit: 'PiB', unitIndex: 5, divisor: PiB });
    assert.deepEqual(selectByteRateUnitScale([120 * KiB, 500 * KiB]), { unit: 'KiB/s', unitIndex: 1, divisor: KiB });
    assert.deepEqual(selectByteRateUnitScale([500 * MiB, 12.5 * GiB]), { unit: 'GiB/s', unitIndex: 3, divisor: GiB });
    assert.deepEqual(selectByteRateUnitScale([2 * TiB]), { unit: 'TiB/s', unitIndex: 4, divisor: TiB });

    // Rounding-boundary promotion and PiB cap
    assert.equal(formatBytes(1023.999), '1.00 KiB');
    assert.equal(formatBytes(1023.999 * GiB), '1.00 TiB');
    assert.equal(formatBytes(-1023.999 * GiB), '-1.00 TiB');
    assert.equal(formatBytes(1024 * PiB), '1,024 PiB');
    assert.equal(formatByteRate(1023.999 * MiB), '1.00 GiB/s');
    assert.equal(formatBytePair(1023.999 * GiB, 2 * TiB), '1.00 / 2 TiB');
    assert.deepEqual(selectByteUnitScale([1023.999 * GiB]), { unit: 'TiB', unitIndex: 4, divisor: TiB });
    assert.deepEqual(selectByteRateUnitScale([1023.999 * MiB]), { unit: 'GiB/s', unitIndex: 3, divisor: GiB });
});

test('isLegacyPooledPd detects pooled P/D fallbacks while clearing role-separated telemetry', () => {
    assert.equal(
        isLegacyPooledPd({ stage_latency_breakdown: { source: 'pd_pooled_fallback' } }, {}),
        true,
    );
    assert.equal(
        isLegacyPooledPd(
            {
                stage_latency_breakdown: {
                    source: 'server_telemetry',
                    role_breakdown: { prefill: { prefill_p50_ms: 80 }, decode: { decode_p50_ms: 200 } },
                },
            },
            { topology_mode: 'disaggregated' },
        ),
        false,
    );
    assert.equal(
        isLegacyPooledPd({}, { available: true, metric_sources: { vllm_stage_latencies: 'pooled_namespace_legacy' } }),
        true,
    );
    assert.equal(
        isLegacyPooledPd({}, { available: true, metric_sources: { vllm_stage_latencies: 'role_separated' } }),
        false,
    );
    assert.equal(
        isLegacyPooledPd(
            {},
            {
                available: true,
                topology_mode: 'disaggregated',
                per_pod: [
                    { pod: 'p-0', role: 'prefill' },
                    { pod: 'd-0', role: 'decode' },
                ],
                summary: { vllm_prefill_time_p50_ms: { mean: 50 } },
            },
        ),
        true,
    );
});

test('stageAreaLayers supports up to 6 layers in role-separated P/D and reserves colorIndex 1 for Decode', () => {
    for (const [src, kv, opts, maxLayers] of [
        ['server_telemetry', false, {}, 5],
        ['server_telemetry', true, {}, 5],
        ['server_telemetry', true, { hasDecodeFirstToken: true, isRoleSeparatedPd: true }, 6],
        ['pd_pooled_fallback', false, {}, 5],
        ['pd_pooled_fallback', true, {}, 5],
        ['client_fallback', false, {}, 5],
    ]) {
        const layers = stageAreaLayers(src, kv, opts);
        assert.ok(layers.length <= maxLayers, `Expected <=${maxLayers} layers for ${src} (kv=${kv}), got ${layers.length}`);
        const decodeLayer = layers.find((l) => l.key === 'decode_ms');
        assert.ok(decodeLayer, `Expected decode_ms layer for ${src}`);
        assert.equal(decodeLayer.colorIndex, 1, `Expected colorIndex 1 for decode_ms in ${src}`);
        const nonDecodeWithIdx1 = layers.filter((l) => l.key !== 'decode_ms' && l.colorIndex === 1);
        assert.equal(nonDecodeWithIdx1.length, 0, `colorIndex 1 must be exclusive to decode_ms in ${src}`);
    }
    const pdLayers = stageAreaLayers('server_telemetry', true, { hasDecodeFirstToken: true, isRoleSeparatedPd: true });
    assert.deepEqual(
        pdLayers.map((l) => [l.key, l.label]),
        [
            ['epp_sched_ms', 'EPP Scheduling'],
            ['queue_ms', 'Prefill Queue'],
            ['prefill_ms', 'Prefill Execution'],
            ['kv_transfer_ms', 'KV Transfer (NIXL)'],
            ['decode_ttft_step_ms', 'Decode First-Token'],
            ['decode_ms', 'Decode Generation'],
        ],
    );
});

test('buildStageLatencyView synthesizes v2 non-overlapping stages, 10s TTFT ceiling guard, NIXL, alpha, sub-300ms queue guard, and role_breakdown', () => {
    // 1. Disaggregated P/D v2 synthesis with alpha=0.75, 10s TTFT ceiling guard on P90, exact Mean, and un-fabricated Min/Max
    const ceilingView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            metric_sources: { vllm_stage_latencies: 'role_separated' },
            derived: { pd_decision_ratio: 75 },
            router: {
                scheduler_latency_p50_ms: { mean: 4 },
                scheduler_latency_p90_ms: { mean: 8 },
                scheduler_latency_mean_ms: { mean: 5 },
            },
            summary: {
                vllm_decode_time_p50_ms: { mean: 500 },
                vllm_decode_time_p90_ms: { mean: 800 },
                vllm_ttft_p50_ms: { mean: 350 },
                vllm_ttft_p90_ms: { mean: 9800 },
                vllm_ttft_mean_ms: { mean: 550 },
                vllm_e2e_mean_ms: { mean: 1070 },
                nixl_transfer_latency_p50_ms: { mean: 40 },
                nixl_transfer_latency_p90_ms: { mean: 80 },
                nixl_transfer_latency_mean_ms: { mean: 60 },
            },
            summary_by_role: {
                prefill: {
                    vllm_queue_time_mean_ms: { mean: 12 },
                    vllm_queue_time_p50_ms: { mean: 150 },
                    vllm_queue_time_p90_ms: { mean: 270 },
                    vllm_prefill_time_p50_ms: { mean: 180 },
                    vllm_prefill_time_p90_ms: { mean: 400 },
                    vllm_ttft_mean_ms: { mean: 240 },
                    vllm_ttft_p50_ms: { mean: 200 },
                    vllm_ttft_p90_ms: { mean: 420 },
                },
                decode: {
                    vllm_ttft_mean_ms: { mean: 220 },
                    vllm_ttft_p50_ms: { mean: 180 },
                    vllm_ttft_p90_ms: { mean: 9800 },
                    vllm_decode_time_mean_ms: { mean: 520 },
                    vllm_decode_time_p50_ms: { mean: 500 },
                    vllm_decode_time_p90_ms: { mean: 800 },
                },
            },
            series: [
                {
                    elapsed_seconds: 5,
                    router_scheduler_latency_p50_ms: 4,
                    vllm_queue_time_p50_ms: 100,
                    nixl_transfer_latency_p50_ms: 40,
                    vllm_prefill_time_p50_ms: 200,
                    vllm_decode_time_p50_ms: 500,
                },
            ],
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { min: 45, p50: 380, p90: 14000, mean: 430, max: 16500 },
                    e2e_ms: { min: 210, p50: 880, p90: 14800, mean: 950, max: 18200 },
                },
            },
        },
    );

    assert.equal(ceilingView.available, true);
    assert.equal(ceilingView.source, 'server_telemetry');
    assert.equal(ceilingView.isLegacyPooledPd, false);
    assert.equal(ceilingView.isRoleSeparatedPd, true);
    assert.equal(ceilingView.pdOffloadRatio, 0.75);
    assert.equal(ceilingView.hasKvTransfer, true);
    assert.equal(ceilingView.hasDecodeFirstToken, true);
    assert.equal(ceilingView.primarySliceKey, 'mean');

    // Mean exact additive attribution with alpha=0.75:
    // epp=5, p_queue=0.75*12=9, p_exec=0.75*240-9=171, kv=min(0.75*60, 220)=45, dec_first=220-45=175 -> sum=405, gw=430-405=25
    assert.equal(ceilingView.slices.mean.additive, true);
    assert.equal(ceilingView.slices.mean.queue_time_ms, 9);
    assert.equal(ceilingView.slices.mean.prefill_time_ms, 171);
    assert.equal(ceilingView.slices.mean.kv_transfer_ms, 45);
    assert.equal(ceilingView.slices.mean.decode_ttft_step_ms, 175);
    assert.equal(ceilingView.slices.mean.gateway_overhead_ms, 25);

    // P50: p_queue_raw=150 <= 160 & mean=12 < 25 -> bypassed to 12; alpha*12=9; p_exec=0.75*200-9=141; kv=0.75*40=30; dec_first=180-30=150
    assert.equal(ceilingView.slices.p50.queue_time_ms, 9);
    assert.equal(ceilingView.slices.p50.prefill_time_ms, 141);
    assert.equal(ceilingView.slices.p50.kv_transfer_ms, 30);
    assert.equal(ceilingView.slices.p50.decode_ttft_step_ms, 150);
    assert.equal(ceilingView.slices.p50.gateway_overhead_ms, 46);

    // P90 clamped (dTtft=9800 >= 9500 and client 14000 > server + 500): gateway_overhead_ms=null, server_ttft_clamped=true
    assert.equal(ceilingView.slices.p90.server_ttft_clamped, true);
    assert.equal(ceilingView.slices.p90.gateway_overhead_ms, null);
    assert.match(ceilingView.slices.p90.caveat || '', /10 s Prometheus histogram ceiling/i);

    // Min & Max strictly client_fallback (no fabricated splits)
    assert.equal(ceilingView.slices.min.source, 'client_fallback');
    assert.equal(ceilingView.slices.min.prefill_time_ms, null);
    assert.equal(ceilingView.slices.max.source, 'client_fallback');
    assert.equal(ceilingView.slices.max.prefill_time_ms, null);

    // 2. Aggregated sub-300ms queue bucket guard (25 <= q_mean < 300): never collapses prefill_time_ms to 0
    const aggGuardView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'aggregated',
            summary: {
                vllm_queue_time_mean_ms: { mean: 35 },
                vllm_queue_time_p90_ms: { mean: 270 },
                vllm_ttft_mean_ms: { mean: 150 },
                vllm_ttft_p90_ms: { mean: 180 },
                vllm_decode_time_mean_ms: { mean: 400 },
                vllm_decode_time_p90_ms: { mean: 600 },
            },
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { mean: 160, p90: 210 },
                    e2e_ms: { mean: 560, p90: 810 },
                },
            },
        },
    );
    // p90 q_raw=270 <= 280 -> capped at min(270, 180 * (35/150)) = 42; prefill = 180 - 42 = 138
    assert.equal(aggGuardView.slices.p90.queue_time_ms, 42);
    assert.equal(aggGuardView.slices.p90.prefill_time_ms, 138);

    // 3. Legacy pd_pooled_fallback with and without NIXL
    const pooledWithNixl = buildStageLatencyView(
        {},
        {
            available: true,
            topology_mode: 'disaggregated',
            per_pod: [{ pod: 'p-0', role: 'prefill' }, { pod: 'd-0', role: 'decode' }],
            router: { scheduler_latency_p50_ms: { mean: 5 }, scheduler_latency_p90_ms: { mean: 10 } },
            summary: { nixl_transfer_latency_p50_ms: { mean: 15 }, nixl_transfer_latency_p90_ms: { mean: 30 } },
            series: [{ elapsed_seconds: 5, router_scheduler_latency_p50_ms: 5, nixl_transfer_latency_p50_ms: 15 }],
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { p50: 120, p90: 240, mean: 130 },
                    e2e_ms: { p50: 520, p90: 840, mean: 550 },
                },
            },
            buckets: [{ mid_seconds: 5, ttft: { p50: 120, p90: 240 }, e2e: { p50: 520, p90: 840 } }],
        },
    );
    assert.equal(pooledWithNixl.source, 'pd_pooled_fallback');
    assert.equal(pooledWithNixl.isLegacyPooledPd, true);
    assert.equal(pooledWithNixl.hasKvTransfer, true);
    assert.equal(pooledWithNixl.slices.p50.kv_transfer_ms, 15);
    assert.equal(pooledWithNixl.slices.p50.ttft_unattributed_ms, 100);
    assert.equal(pooledWithNixl.slices.p50.decode_time_ms, 400);

    // 3b. Pooled P/D Min/Max remain strictly client_fallback; alpha=0 with missing mean histograms must NOT fabricate 0-ms Mean stages
    const alphaZeroNoMean = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            metric_sources: { vllm_stage_latencies: 'role_separated' },
            derived: { pd_decision_ratio: 0 },
            summary: { vllm_ttft_p50_ms: { mean: 120 } },
            summary_by_role: {
                prefill: { vllm_ttft_p50_ms: { mean: 110 } },
                decode: { vllm_ttft_p50_ms: { mean: 45 } },
            },
            role_series: [
                { elapsed_seconds: 5 },
            ],
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { min: 30, p50: 55, mean: 62, max: 140 },
                    e2e_ms: { min: 150, p50: 350, mean: 400, max: 700 },
                },
            },
        },
    );
    assert.equal(alphaZeroNoMean.slices.mean, null);
    assert.equal(alphaZeroNoMean.slices.p50.decode_ttft_step_ms, 45);
    assert.equal(alphaZeroNoMean.slices.p50.kv_transfer_ms, 0);
    assert.equal(alphaZeroNoMean.p50Series[0]?.decode_ttft_step_ms ?? null, null);

    const pooledNoNixl = buildStageLatencyView(
        {},
        {
            available: true,
            topology_mode: 'disaggregated',
            per_pod: [{ pod: 'p-0', role: 'prefill' }, { pod: 'd-0', role: 'decode' }],
            router: { scheduler_latency_p50_ms: { mean: 5 } },
            summary: {},
            series: [{ elapsed_seconds: 5, router_scheduler_latency_p50_ms: 5 }],
        },
        {
            windows: { profiling: { ttft_ms: { min: 40, p50: 100, max: 250 }, e2e_ms: { min: 200, p50: 500, max: 900 } } },
            buckets: [{ mid_seconds: 5, ttft: { p50: 100 }, e2e: { p50: 500 } }],
        },
    );
    assert.equal(pooledNoNixl.source, 'pd_pooled_fallback');
    assert.equal(pooledNoNixl.hasKvTransfer, false);
    assert.equal(pooledNoNixl.slices.p50.kv_transfer_ms, null);
    assert.equal(pooledNoNixl.slices.p50.ttft_unattributed_ms, 95);
    assert.equal(pooledNoNixl.slices.min.source, 'client_fallback');
    assert.equal(pooledNoNixl.slices.max.source, 'client_fallback');

    // 4. Canonical v2 role_breakdown & primary_slice pass-through
    const canonicalView = buildStageLatencyView({
        stage_latency_breakdown: {
            available: true,
            decomposition_version: 2,
            is_role_separated_pd: true,
            primary_slice: 'mean',
            source: 'server_telemetry',
            role_breakdown: { prefill: { prefill_p50_ms: 75 }, decode: { decode_p50_ms: 310 } },
            p50: { available: true, additive: false, epp_scheduling_ms: 2, queue_time_ms: 10, prefill_time_ms: 75, kv_transfer_ms: 40, decode_ttft_step_ms: 30, decode_time_ms: 310, gateway_overhead_ms: 8 },
            mean: { available: true, additive: true, epp_scheduling_ms: 2.5, queue_time_ms: 12, prefill_time_ms: 80, kv_transfer_ms: 45, decode_ttft_step_ms: 35, decode_time_ms: 320, gateway_overhead_ms: 9 },
            series: [{ t: 5, epp_sched_ms: 2, queue_ms: 10, prefill_ms: 75, kv_transfer_ms: 40, decode_ttft_step_ms: 30, decode_ms: 310 }],
        },
    });
    assert.deepEqual(canonicalView.roleBreakdown, { prefill: { prefill_p50_ms: 75 }, decode: { decode_p50_ms: 310 } });
    assert.equal(canonicalView.slices.mean.prefill_time_ms, 80);
    assert.equal(canonicalView.slices.mean.decode_ttft_step_ms, 35);
    assert.equal(canonicalView.hasDecodeFirstToken, true);
});

test('buildTtftDecompositionView renders exact additive Mean bar, sequential order, marginal_quantiles, and skew preservation', () => {
    const view = buildTtftDecompositionView(
        {
            stage_latency_breakdown: {
                available: true,
                decomposition_version: 2,
                is_role_separated_pd: true,
                pd_offload_ratio: 0.8,
                primary_slice: 'mean',
                source: 'server_telemetry',
                mean: {
                    available: true,
                    additive: true,
                    epp_scheduling_ms: 4,
                    queue_time_ms: 16,
                    prefill_time_ms: 120,
                    kv_transfer_ms: 60,
                    decode_ttft_step_ms: 32,
                    gateway_overhead_ms: 18,
                    decode_time_ms: 400,
                    client_ttft_ms: 250,
                },
            },
            ttft_decomposition: {
                available: true,
                decomposition_version: 2,
                is_role_separated_pd: true,
                pd_offload_ratio: 0.8,
                source: 'server_telemetry',
                mean: {
                    available: true,
                    additive: true,
                    epp_scheduling_ms: 4,
                    queue_ms: 16,
                    prefill_ms: 120,
                    kv_transfer_ms: 60,
                    decode_ttft_step_ms: 32,
                    gateway_overhead_ms: 18,
                    client_ttft_ms: 250,
                },
                p50: {
                    available: true,
                    additive: false,
                    epp_scheduling_ms: 3,
                    queue_ms: 12,
                    prefill_ms: 90,
                    kv_transfer_ms: 45,
                    decode_ttft_step_ms: 25,
                    gateway_overhead_ms: 10,
                    client_ttft_ms: 185,
                },
                marginal_quantiles: [
                    { id: 'client_ttft', label: 'Client TTFT', conditional_offload: false, min_ms: 40, p50_ms: 185, mean_ms: 250, p90_ms: 420, p99_ms: 780, max_ms: 950 },
                    { id: 'prefill_pod_ttft', label: 'Prefill Pod TTFT', conditional_offload: true, min_ms: null, p50_ms: 128, mean_ms: 170, p90_ms: 310, p99_ms: 520, max_ms: null },
                ],
            },
        },
        { available: true, source: 'server_telemetry', decompositionVersion: 2, isRoleSeparatedPd: true, pdOffloadRatio: 0.8, hasKvTransfer: true, hasDecodeFirstToken: true },
    );

    assert.equal(view.rows.length, 1);
    assert.equal(view.rows[0].stat, 'Mean');
    assert.equal(view.isAdditiveMean, true);
    assert.equal(view.isLegacyReadOnly, false);
    assert.equal(view.isRoleSeparatedPd, true);
    assert.equal(view.pdOffloadRatio, 0.8);
    assert.deepEqual(
        view.barDefs.map((b) => [b.key, b.label]),
        [
            ['epp_scheduling_ms', 'EPP Scheduling'],
            ['queue_ms', 'Prefill Queue'],
            ['prefill_ms', 'Prefill Execution'],
            ['kv_transfer_ms', 'KV Transfer (NIXL)'],
            ['decode_ttft_step_ms', 'Decode First-Token'],
            ['gateway_overhead_ms', 'Gateway & Routing Overhead'],
        ],
    );
    assert.equal(view.marginalQuantiles.length, 2);
    assert.equal(view.marginalQuantiles[0].id, 'client_ttft');
    assert.equal(view.marginalQuantiles[1].conditional_offload, true);

    // Negative ttft_skew_ms (Client_TTFT < measured_ttft_sum) preserves measured metrics untouched
    const skewed = buildTtftDecompositionView({
        ttft_decomposition: {
            available: true,
            decomposition_version: 2,
            source: 'server_telemetry',
            mean: {
                available: true,
                additive: true,
                epp_scheduling_ms: 2,
                queue_ms: 10,
                prefill_ms: 120,
                kv_transfer_ms: 80,
                decode_ttft_step_ms: 40,
                gateway_overhead_ms: 0,
                client_ttft_ms: 230,
                ttft_skew_ms: -22,
                server_ttft_overrun_ms: 22,
            },
        },
    });
    assert.equal(skewed.meanRow.prefill_ms, 120);
    assert.equal(skewed.meanRow.kv_transfer_ms, 80);
    assert.equal(skewed.meanRow.gateway_overhead_ms, 0);
    assert.equal(skewed.meanRow.ttft_skew_ms, -22);
    assert.equal(skewed.meanRow.server_ttft_overrun_ms, 22);
});

test('normalizeV6StageSlice short-circuits v2 slices while preserving legacy v6 normalization and read-only legacy fallback', () => {
    // 1. v2 slice with server_ttft_ms and gateway_overhead_ms (without engine_overhead_ms) MUST NOT be corrupted by normalizeV6StageSlice
    const v2Stage = buildStageLatencyView({
        stage_latency_breakdown: {
            available: true,
            decomposition_version: 2,
            is_role_separated_pd: true,
            primary_slice: 'mean',
            source: 'server_telemetry',
            mean: {
                available: true,
                additive: true,
                epp_scheduling_ms: 1,
                queue_time_ms: 5,
                prefill_time_ms: 200,
                kv_transfer_ms: 100,
                decode_ttft_step_ms: 45,
                gateway_overhead_ms: 30,
                decode_time_ms: 500,
                server_ttft_ms: 350,
                client_ttft_ms: 381,
            },
        },
    });
    assert.equal(v2Stage.slices.mean.decode_ttft_step_ms, 45);
    assert.equal(v2Stage.slices.mean.gateway_overhead_ms, 30);
    assert.equal(v2Stage.slices.mean.engine_overhead_ms, undefined);

    // 2. v6 legacy normalization still runs for schema_version 6 without v2 markers
    const v6Forensics = {
        schema_version: 6,
        stage_latency_breakdown: {
            available: true,
            source: 'server_telemetry',
            p50: {
                available: true,
                source: 'server_telemetry',
                epp_scheduling_ms: 1.0,
                queue_time_ms: 100.0,
                prefill_time_ms: 400.0,
                decode_time_ms: 900.0,
                gateway_overhead_ms: 500.0,
                server_ttft_ms: 834.5,
                client_ttft_ms: 1001.0,
                ttft_stage_ms: 1001.0,
                total_stage_ms: 1901.0,
            },
        },
    };
    const v6StageView = buildStageLatencyView(v6Forensics);
    assert.equal(v6StageView.slices.p50.engine_overhead_ms, 334.5);
    assert.equal(v6StageView.slices.p50.gateway_overhead_ms, 165.5);

    // 3. Legacy run without Mean falls back read-only to P50 with Legacy Server Residual and zero rescaling
    const v6DecompView = buildTtftDecompositionView(v6Forensics, v6StageView);
    assert.equal(v6DecompView.rows.length, 1);
    assert.equal(v6DecompView.rows[0].stat, 'P50');
    assert.equal(v6DecompView.isLegacyReadOnly, true);
    assert.equal(v6DecompView.isAdditiveMean, false);
    assert.match(v6DecompView.legacyFallbackNotice || '', /Legacy run without server Mean histograms/);
    assert.equal(v6DecompView.rows[0].engine_overhead_ms, 334.5);
    assert.equal(v6DecompView.rows[0].gateway_overhead_ms, 165.5);
    assert.equal(v6DecompView.barDefs.find((b) => b.key === 'engine_overhead_ms')?.label, 'Legacy Server Residual');

    // 4. Explicit engine_overhead_ms: null is never overwritten
    const modernNullEng = buildStageLatencyView({
        stage_latency_breakdown: {
            available: true,
            source: 'server_telemetry',
            p50: {
                available: true,
                source: 'server_telemetry',
                queue_time_ms: 10,
                prefill_time_ms: 50,
                decode_time_ms: 200,
                engine_overhead_ms: null,
                gateway_overhead_ms: 20,
                server_ttft_ms: 100,
            },
        },
    });
    assert.equal(modernNullEng.slices.p50.engine_overhead_ms, null);
    assert.equal(modernNullEng.slices.p50.gateway_overhead_ms, 20);
});

test('formatDuration prefers actual benchmark execution duration for finished tasks and wall-clock for running tasks', () => {
    const completedTask = {
        status: 'completed',
        started_at: '2026-01-01T00:00:00Z',
        completed_at: '2026-01-01T00:05:09.7Z',
        result: {
            summary: { duration_seconds: 135.5 },
            client_series: { duration_seconds: 135.528, windows: { full: { duration_seconds: 135.528 } } },
        },
    };
    assert.equal(formatDuration(completedTask, completedTask.result.summary), '2 min 16 s');
    assert.equal(formatDuration(completedTask), '2 min 16 s');

    const clientSeriesOnlyTask = {
        status: 'completed',
        started_at: '2026-01-01T00:00:00Z',
        completed_at: '2026-01-01T00:04:00Z',
        result: {
            client_series: { windows: { full: { duration_seconds: 146.3 } } },
        },
    };
    assert.equal(formatDuration(clientSeriesOnlyTask), '2 min 26 s');

    const wallFallbackTask = {
        status: 'failed',
        started_at: '2026-01-01T00:00:00Z',
        completed_at: '2026-01-01T00:01:05Z',
    };
    assert.equal(formatDuration(wallFallbackTask), '1 min 5 s');

    const runningWithSummary = {
        status: 'running',
        execution_started_at: '2026-01-01T00:00:00Z',
        result: { summary: { duration_seconds: 999 } },
    };
    assert.equal(formatDuration(runningWithSummary, {}, Date.parse('2026-01-01T00:00:45Z')), '45 s');
});

test('taskMetrics prefers normalized benchmark-window throughput and P50 latency with Avg fallback', () => {
    const windowPreferred = taskMetrics({
        status: 'completed',
        result: {
            summary: {
                throughput_rps: 0.5042,
                total_requests: 123,
                failed_requests: 2,
                duration_seconds: 135.517,
                ttft: { mean_ms: 380.5, p50_ms: 206.2 },
                tpot: { mean_ms: 30.6, p50_ms: 28.1 },
                latency: { mean_ms: 13293.4, p50_ms: 9133.5 },
            },
            client_series: {
                windows: {
                    full: {
                        throughput_rps: 0.9076,
                        request_count: 123,
                        failed_requests: 2,
                        ttft_ms: { avg: 380.5, p50: 206.18 },
                        tpot_ms: { avg: 30.61, p50: 28.09 },
                        e2e_ms: { avg: 13293.4, p50: 9133.45 },
                    },
                },
            },
        },
    });
    assert.equal(windowPreferred.requestRate, 0.9076);
    assert.equal(windowPreferred.ttft, 206.18);
    assert.equal(windowPreferred.ttftStat, 'P50');
    assert.equal(windowPreferred.tpot, 28.09);
    assert.equal(windowPreferred.tpotStat, 'P50');
    assert.equal(windowPreferred.e2e, 9133.45);
    assert.equal(windowPreferred.e2eStat, 'P50');

    // Historical saved task without client_series rescues wall-clock-diluted summary.throughput_rps
    const historicalSaved = taskMetrics({
        status: 'completed',
        result: {
            summary: {
                throughput_rps: 0.5042,
                total_requests: 123,
                failed_requests: 2,
                duration_seconds: 135.517,
                ttft: { mean_ms: 380.5 },
                tpot: { mean_ms: 30.6 },
            },
        },
    });
    assert.ok(Math.abs(historicalSaved.requestRate - 123 / 135.517) < 1e-9);
    assert.equal(historicalSaved.ttft, 380.5);
    assert.equal(historicalSaved.ttftStat, 'Avg');
    assert.equal(historicalSaved.tpot, 30.6);
    assert.equal(historicalSaved.tpotStat, 'Avg');
    assert.ok(Math.abs(historicalSaved.errorRate - (2 / 123) * 100) < 1e-9);
});

test('formatDuration and taskMetrics handle queued/pending/partial statuses and zero/missing denominators safely', () => {
    assert.equal(formatDuration({ status: 'queued', started_at: '2026-01-01T00:00:00Z' }, { duration_seconds: 50 }), 'Preparing…');
    assert.equal(formatDuration({ status: 'pending', execution_started_at: '2026-01-01T00:00:00Z' }, {}, Date.parse('2026-01-01T00:00:12Z')), '12 s');
    assert.equal(formatDuration({
        status: 'partial',
        started_at: '2026-01-01T00:00:00Z',
        completed_at: '2026-01-01T00:05:00Z',
        result: { client_series: { duration_seconds: 88.2 } },
    }), '1 min 28 s');

    const zeroDuration = taskMetrics({
        status: 'completed',
        result: {
            summary: {
                throughput_rps: 3.5,
                total_requests: 10,
                failed_requests: 1,
                duration_seconds: 0,
            },
        },
    });
    assert.equal(zeroDuration.requestRate, 3.5);
    assert.equal(zeroDuration.errorRate, 10);

    const zeroTotal = taskMetrics({
        status: 'completed',
        result: {
            summary: {
                total_requests: 0,
                failed_requests: 0,
                duration_seconds: 10,
            },
        },
    });
    assert.equal(zeroTotal.requestRate, null);
    assert.equal(zeroTotal.errorRate, null);

    const missingDuration = taskMetrics({
        status: 'completed',
        result: {
            summary: {
                throughput_rps: 4.2,
                total_requests: 20,
                failed_requests: 5,
            },
        },
    });
    assert.equal(missingDuration.requestRate, 4.2);
    assert.equal(missingDuration.errorRate, 25);
});

test('buildTtftDecompositionView handles Mean-only additive bar, legacy fallback, pd_pooled_fallback, marginal_quantiles synthesis, and EmptyState guard', () => {
    const aggDecomp = buildTtftDecompositionView(
        {
            ttft_decomposition: {
                available: true,
                decomposition_version: 2,
                source: 'server_telemetry',
                min: { available: true, source: 'client_fallback', ttft_unattributed_ms: 82.5, client_ttft_ms: 82.5 },
                p50: { prefill_ms: 110, queue_ms: 15, epp_scheduling_ms: 3, gateway_overhead_ms: 5, client_ttft_ms: 133 },
                mean: { additive: true, prefill_ms: 130, queue_ms: 25, epp_scheduling_ms: 4, gateway_overhead_ms: 8, client_ttft_ms: 167 },
                p90: { prefill_ms: 210, queue_ms: 60, epp_scheduling_ms: 6, gateway_overhead_ms: 12, client_ttft_ms: 288 },
                p99: { prefill_ms: 320, queue_ms: 110, epp_scheduling_ms: 9, gateway_overhead_ms: 20, client_ttft_ms: 459 },
                max: { available: true, source: 'client_fallback', ttft_unattributed_ms: 620, client_ttft_ms: 620 },
            },
        },
        {
            available: true,
            source: 'server_telemetry',
            slices: {
                min: { available: true, source: 'client_fallback', client_ttft_ms: 82.5 },
                p50: { available: true, source: 'server_telemetry', epp_scheduling_ms: 3, server_ttft_ms: 128, client_ttft_ms: 133 },
                mean: { available: true, source: 'server_telemetry', epp_scheduling_ms: 4, server_ttft_ms: 159, client_ttft_ms: 167 },
                p90: { available: true, source: 'server_telemetry', epp_scheduling_ms: 6, server_ttft_ms: 276, client_ttft_ms: 288 },
                p99: { available: true, source: 'server_telemetry', epp_scheduling_ms: 9, server_ttft_ms: 439, client_ttft_ms: 459 },
                max: { available: true, source: 'client_fallback', client_ttft_ms: 620 },
            },
        },
    );

    assert.equal(aggDecomp.rows.length, 1);
    assert.equal(aggDecomp.rows[0].stat, 'Mean');
    assert.equal(aggDecomp.rows[0].prefill_ms, 130);
    assert.equal(aggDecomp.rows[0].queue_ms, 25);
    assert.equal(aggDecomp.rows[0].epp_scheduling_ms, 4);
    assert.equal(aggDecomp.rows[0].gateway_overhead_ms, 8);
    assert.deepEqual(
        aggDecomp.barDefs.map((b) => b.key),
        ['epp_scheduling_ms', 'queue_ms', 'prefill_ms', 'gateway_overhead_ms'],
    );
    // Synthesized marginal_quantiles when decomp.marginal_quantiles is omitted
    assert.deepEqual(aggDecomp.marginalQuantiles.map((m) => m.id), ['client_ttft', 'epp_scheduling', 'server_ttft']);
    assert.equal(aggDecomp.marginalQuantiles[0].min_ms, 82.5);
    assert.equal(aggDecomp.marginalQuantiles[0].max_ms, 620);
    assert.equal(aggDecomp.marginalQuantiles[2].mean_ms, 159);

    assert.equal(TTFT_BAR_OPACITY_BY_KEY.ttft_unattributed_ms, 1);
    assert.equal(TTFT_BAR_OPACITY_BY_KEY.gateway_overhead_ms, 0.45);

    // EmptyState guard: available:false (except pd_pooled_fallback) and client_fallback without decomp
    const unavailableClient = buildTtftDecompositionView(
        { ttft_decomposition: { available: false } },
        { available: true, source: 'client_fallback' },
    );
    assert.equal(unavailableClient.rows.length, 0);
    assert.equal(unavailableClient.barDefs.length, 0);

    const unavailableServer = buildTtftDecompositionView(
        { ttft_decomposition: { available: false } },
        { available: true, source: 'server_telemetry' },
    );
    assert.equal(unavailableServer.rows.length, 0);

    const noDecompClient = buildTtftDecompositionView(
        {},
        { available: true, source: 'client_fallback', slices: { p50: { available: true, ttft_stage_ms: 100 } } },
    );
    assert.equal(noDecompClient.rows.length, 0);

    // pd_pooled_fallback uses Mean when available, or falls back read-only to P50
    const pdPooledFallback = buildTtftDecompositionView(
        { ttft_decomposition: { available: false } },
        {
            available: true,
            source: 'pd_pooled_fallback',
            slices: {
                min: { available: true, source: 'pd_pooled_fallback', ttft_unattributed_ms: 50, client_ttft_ms: 50 },
                mean: { available: true, source: 'pd_pooled_fallback', ttft_unattributed_ms: 110, kv_transfer_ms: 18, epp_scheduling_ms: 4 },
                p50: { available: true, source: 'pd_pooled_fallback', ttft_unattributed_ms: 100, kv_transfer_ms: 15, epp_scheduling_ms: 5 },
            },
        },
    );
    assert.deepEqual(pdPooledFallback.rows.map((r) => r.stat), ['Mean']);
    assert.equal(pdPooledFallback.barDefs.find((b) => b.key === 'ttft_unattributed_ms')?.opacity, 1);
});

test('hasServerLatencyTelemetry and vllm_ttft_mean_ms availability guards synthesize v2 slices without fabricated Max splits', () => {
    assert.equal(hasServerLatencyTelemetry({ available: true, summary: { kv_cache_usage_percent: { mean: 50 } } }), false);
    assert.equal(hasServerLatencyTelemetry({ available: true, summary: { vllm_prefill_time_p50_ms: { mean: 100 } } }), true);
    assert.equal(hasServerLatencyTelemetry({ available: true, summary: { vllm_ttft_mean_ms: { mean: 120 } } }), true);
    assert.equal(hasServerLatencyTelemetry({ available: true, router: { scheduler_latency_p50_ms: { mean: 2 } } }), true);

    // 1. Stub serverTelemetry without latency metrics must NOT synthesize extra slices onto existing slb
    const stubView = buildStageLatencyView(
        {
            stage_latency_breakdown: {
                available: true,
                source: 'server_telemetry',
                p50: { available: true, prefill_time_ms: 100, queue_time_ms: 20, decode_time_ms: 400, engine_overhead_ms: 10, gateway_overhead_ms: 5 },
                p90: { available: true, prefill_time_ms: 180, queue_time_ms: 40, decode_time_ms: 600, engine_overhead_ms: 20, gateway_overhead_ms: 10 },
            },
        },
        { available: true, summary: { kv_cache_usage_percent: { mean: 50 } } },
        { windows: { profiling: { ttft_ms: { min: 40, avg: 150, p50: 135, p90: 250, p99: 400, max: 520 }, e2e_ms: { min: 200, p50: 535, p90: 850, p99: 1100, max: 1400 } } } },
    );
    assert.equal(stubView.slices.min, null);
    assert.equal(stubView.slices.p99, null);
    assert.equal(stubView.slices.max, null);

    // 2. Aggregated run with vllm_ttft_mean_ms (without vllm_prefill_time_mean_ms) synthesizes Mean slice via vllm_ttft_mean_ms guard
    const ttftOnlyMeanView = buildStageLatencyView(
        {
            stage_latency_breakdown: {
                available: true,
                source: 'server_telemetry',
                p50: { available: true, epp_scheduling_ms: 2, queue_time_ms: 10, prefill_time_ms: 80, decode_time_ms: 300, gateway_overhead_ms: 8 },
            },
        },
        {
            available: true,
            topology_mode: 'aggregated',
            summary: {
                vllm_ttft_mean_ms: { mean: 110 },
                vllm_queue_time_mean_ms: { mean: 15 },
                vllm_decode_time_mean_ms: { mean: 350 },
            },
            router: { scheduler_latency_mean_ms: { mean: 3 } },
        },
        {
            windows: {
                profiling: {
                    ttft_ms: { min: 35, avg: 120, p50: 100, max: 400 },
                    e2e_ms: { min: 200, avg: 470, p50: 400, max: 1200 },
                },
            },
        },
    );
    assert.equal(ttftOnlyMeanView.slices.mean.source, 'server_telemetry');
    assert.equal(ttftOnlyMeanView.slices.mean.queue_time_ms, 15);
    assert.equal(ttftOnlyMeanView.slices.mean.prefill_time_ms, 95);
    assert.equal(ttftOnlyMeanView.slices.mean.gateway_overhead_ms, 7);
    assert.equal(ttftOnlyMeanView.slices.max.source, 'client_fallback');
    assert.equal(ttftOnlyMeanView.slices.max.prefill_time_ms, null);
});

test('buildNixlBandwidthView consumes forensics.nixl_bandwidth with profiling vs full window selection, v11 zero double-multiply, and legacy v10 scaling', () => {
    const viewProf = buildNixlBandwidthView({
        analysisWindow: 'profiling',
        forensics: {
            schema_version: 11,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'healthy',
                severity: 'info',
                summary: { agg_bw_mean_gbps: 14.25, effective_bw_gbps: 18.6 },
                summary_full: { agg_bw_mean_gbps: 11.1, effective_bw_gbps: 15.2 },
                series: [{ t: 15, agg_bw_gbps: 14.25 }],
                coupling_buckets: [{ bucket_index: 0, label: '10.0–16.0 Gb/s', bw_min_gbps: 10.0, bw_max_gbps: 16.0, bw_mean_gbps: 14.25, latency_p50_ms: 1.8 }],
                transport_signal: { classification: 'kernel_bypass_confirmed', nixl_mean_gbps: 14.25, kernel_net_to_nixl_ratio: 0.03 },
                per_pod: { available: true, skew_ratio: 1.2, hotspot_pod: 'decode-0', pods: [{ pod: 'decode-0', mean_gbps: 7.5 }] },
                diagnosis: 'Healthy NIXL throughput (14.25 Gb/s).',
                recommendations: [],
            },
        },
    });
    assert.equal(viewProf.available, true);
    assert.equal(viewProf.source, 'forensics');
    assert.equal(viewProf.status, 'healthy');
    assert.equal(viewProf.statusLabel, 'Healthy');
    assert.equal(viewProf.statusTone, 'success');
    assert.equal(viewProf.summary.agg_bw_mean_gbps, 14.25);
    assert.equal(viewProf.summary.effective_bw_gbps, 18.6);
    assert.equal(viewProf.series[0].agg_bw_gbps, 14.25);
    assert.equal(viewProf.couplingBuckets[0].label, '10.0–16.0 Gb/s');
    assert.equal(viewProf.transportSignal.nixl_mean_gbps, 14.25);
    assert.equal(viewProf.perPod.hotspot_pod, 'decode-0');
    assert.equal(viewProf.perPod.pods[0].mean_gbps, 7.5);

    const viewFull = buildNixlBandwidthView({
        analysisWindow: 'full',
        forensics: {
            schema_version: 11,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'bandwidth_saturated',
                severity: 'warning',
                summary: { agg_bw_mean_gbps: 14.25 },
                summary_full: { agg_bw_mean_gbps: 11.1 },
                series: [],
                coupling_buckets: [],
                transport_signal: { classification: 'unavailable' },
                per_pod: { available: false, pods: [] },
            },
        },
    });
    assert.equal(viewFull.summary.agg_bw_mean_gbps, 11.1);
    assert.equal(viewFull.statusLabel, 'Bandwidth Saturated');
    assert.equal(viewFull.statusTone, 'warning');

    // Legacy v10 payload (schema_version < 11, byte-scaled GB/s) is scaled by * 8 into Gb/s
    const viewLegacyV10 = buildNixlBandwidthView({
        analysisWindow: 'profiling',
        forensics: {
            schema_version: 10,
            nixl_bandwidth: {
                available: true,
                status: 'healthy',
                severity: 'info',
                summary: { agg_bw_mean_gbps: 14.25, effective_bw_gbps: 18.6 },
                series: [{ t: 15, agg_bw_gbps: 14.25, effective_bw_gbps: 18.6, container_net_dir_gbps: 0.2 }],
                coupling_buckets: [
                    { bucket_index: 0, label: '10.0–16.0 GB/s', bw_min_gbps: 10.0, bw_max_gbps: 16.0, bw_mean_gbps: 14.25, effective_bw_gbps: 18.6, latency_p50_ms: 1.8 },
                ],
                transport_signal: { classification: 'kernel_bypass_confirmed', nixl_mean_gbps: 14.25, container_dir_mean_gbps: 0.2, kernel_net_to_nixl_ratio: 0.014 },
                per_pod: { available: true, skew_ratio: 1.2, hotspot_pod: 'decode-0', pods: [{ pod: 'decode-0', mean_gbps: 7.5, peak_gbps: 10.0 }] },
                diagnosis: 'NIXL KV transfer throughput averaged 14.25 GB/s (18.6 GB/s effective) with healthy latency.',
                recommendations: [],
            },
        },
    });
    assert.equal(viewLegacyV10.summary.agg_bw_mean_gbps, 114);
    assert.equal(viewLegacyV10.summary.effective_bw_gbps, 148.8);
    assert.equal(viewLegacyV10.series[0].agg_bw_gbps, 114);
    assert.equal(viewLegacyV10.series[0].container_net_dir_gbps, 1.6);
    assert.equal(viewLegacyV10.couplingBuckets[0].bw_mean_gbps, 114);
    assert.equal(viewLegacyV10.couplingBuckets[0].label, '80–128 Gb/s');
    assert.equal(viewLegacyV10.transportSignal.nixl_mean_gbps, 114);
    assert.equal(viewLegacyV10.transportSignal.container_dir_mean_gbps, 1.6);
    assert.equal(viewLegacyV10.perPod.pods[0].mean_gbps, 60);
    assert.equal(viewLegacyV10.perPod.pods[0].peak_gbps, 80);
    assert.match(viewLegacyV10.diagnosis, /114 Gb\/s/);
    assert.match(viewLegacyV10.diagnosis, /148\.8 Gb\/s/);

    // Explicit bw_unit: 'GB/s' also triggers * 8 scaling even without schema_version < 11
    const viewExplicitLegacyUnit = buildNixlBandwidthView({
        forensics: {
            schema_version: 11,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'GB/s',
                status: 'healthy',
                summary: { agg_bw_mean_gbps: 2.5 },
                series: [],
                coupling_buckets: [{ bucket_index: 0, label: '2.0–3.0 GB/s', bw_mean_gbps: 2.5 }],
                transport_signal: { classification: 'unavailable' },
                per_pod: { available: false, pods: [] },
            },
        },
    });
    assert.equal(viewExplicitLegacyUnit.summary.agg_bw_mean_gbps, 20);
    assert.equal(viewExplicitLegacyUnit.couplingBuckets[0].label, '16–24 Gb/s');
});

test('buildNixlBandwidthView derives Gb/s (Bytes/s * 8 / 1e9), volume-weighted effective BW, transport signal, coupling, and per-pod skew from server_telemetry fallback', () => {
    const telemetry = {
        client_series: {
            warmup_seconds: 10,
            duration_seconds: 30,
            windows: {
                profiling: { duration_seconds: 20, ttft_ms: { p50: 100 } },
                full: { duration_seconds: 30, ttft_ms: { p50: 110 } },
            },
        },
        server_telemetry: {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            step_seconds: 5,
            series: [
                // Warmup point with near-idle rps noise that must be filtered out of effective BW & profiling
                {
                    elapsed_seconds: 5,
                    nixl_transfer_bytes_per_second: 1e6,
                    nixl_transfer_rate_rps: 0.005,
                    nixl_transfer_latency_mean_ms: 0.02,
                    nixl_transfer_latency_p50_ms: 0.02,
                    nixl_transfer_latency_p99_ms: 0.05,
                    nixl_failed_transfer_rate_rps: 0,
                    nixl_expired_request_rate_rps: 0,
                },
                // Active steady-state points (10 GB/s & 20 GB/s)
                {
                    elapsed_seconds: 10,
                    nixl_transfer_bytes_per_second: 10e9,
                    nixl_transfer_rate_rps: 200,
                    nixl_transfer_latency_mean_ms: 2.5,
                    nixl_transfer_latency_p50_ms: 2.0,
                    nixl_transfer_latency_p99_ms: 5.0,
                    nixl_failed_transfer_rate_rps: 0,
                    nixl_failed_notification_rate_rps: 0,
                    nixl_expired_request_rate_rps: 0,
                    network_transmit_bytes_per_second: 1e8,
                    network_receive_bytes_per_second: 1.2e8,
                },
                {
                    elapsed_seconds: 15,
                    nixl_transfer_bytes_per_second: 20e9,
                    nixl_transfer_rate_rps: 400,
                    nixl_transfer_latency_mean_ms: 2.5,
                    nixl_transfer_latency_p50_ms: 2.1,
                    nixl_transfer_latency_p99_ms: 5.4,
                    nixl_failed_transfer_rate_rps: 0,
                    nixl_failed_notification_rate_rps: 0,
                    nixl_expired_request_rate_rps: 0,
                    network_transmit_bytes_per_second: 1e8,
                    network_receive_bytes_per_second: 1.5e8,
                },
                {
                    elapsed_seconds: 20,
                    nixl_transfer_bytes_per_second: 15e9,
                    nixl_transfer_rate_rps: 300,
                    nixl_transfer_latency_mean_ms: 2.5,
                    nixl_transfer_latency_p50_ms: 2.0,
                    nixl_transfer_latency_p99_ms: 5.2,
                    nixl_failed_transfer_rate_rps: 0,
                    nixl_failed_notification_rate_rps: 0,
                    nixl_expired_request_rate_rps: 0,
                },
                {
                    elapsed_seconds: 25,
                    nixl_transfer_bytes_per_second: 12e9,
                    nixl_transfer_rate_rps: 240,
                    nixl_transfer_latency_mean_ms: 2.5,
                    nixl_transfer_latency_p50_ms: 2.0,
                    nixl_transfer_latency_p99_ms: 5.1,
                    nixl_failed_transfer_rate_rps: 0,
                    nixl_failed_notification_rate_rps: 0,
                    nixl_expired_request_rate_rps: 0,
                },
            ],
            per_pod: [
                { pod: 'trace-replayer-runner-0', role: 'client', nixl_transfer_bytes_per_second: { mean: 99e9 } },
                { pod: 'llm-d-epp-0', role: 'epp', nixl_transfer_bytes_per_second: { mean: 99e9 } },
                {
                    pod: 'decode-pod-0',
                    role: 'decode',
                    nixl_transfer_bytes_per_second: { mean: 9e9, max: 12e9 },
                    network_transmit_bytes_per_second: { mean: 1e8 },
                    network_receive_bytes_per_second: { mean: 1.5e8 },
                },
                {
                    pod: 'decode-pod-1',
                    role: 'decode',
                    nixl_transfer_bytes_per_second: { mean: 4.5e9, max: 6e9 },
                    network_transmit_bytes_per_second: { mean: 0.5e8 },
                    network_receive_bytes_per_second: { mean: 0.5e8 },
                },
            ],
        },
    };

    const view = buildNixlBandwidthView({ forensics: {}, telemetry, analysisWindow: 'profiling' });
    assert.equal(view.available, true);
    assert.equal(view.source, 'server_telemetry');
    assert.equal(view.status, 'healthy');
    // 14.25e9 B/s * 8 / 1e9 = 114 Gb/s; 20e9 B/s * 8 / 1e9 = 160 Gb/s
    assert.equal(view.summary.agg_bw_mean_gbps, 114);
    assert.equal(view.summary.agg_bw_max_gbps, 160);
    // Ratio-of-sums effective BW: (57e9 / (1140 * 0.0025)) * 8 / 1e9 = 160 Gb/s
    assert.equal(view.summary.effective_bw_gbps, 160);
    assert.equal(view.summary.effective_bw_latency_source, 'mean');
    // Avg payload: 57e9 / 1140 / 1e6 = 50 MB
    assert.equal(view.summary.avg_payload_mb, 50);
    assert.equal(view.summary.failed_transfers_total, 0);
    assert.equal(view.summary.expired_requests_total, 0);
    assert.equal(view.summary.transfer_success_rate_pct, 100);
    assert.equal(view.transportSignal.classification, 'kernel_bypass_confirmed');
    assert.equal(view.transportSignal.scope, 'engine_pods');
    assert.equal(view.perPod.available, true);
    assert.equal(view.perPod.pods.length, 2);
    assert.equal(view.perPod.hotspot_pod, 'decode-pod-0');
    assert.equal(view.perPod.pods[0].mean_gbps, 72);
    assert.equal(view.perPod.pods[1].mean_gbps, 36);
    assert.equal(view.perPod.skew_ratio, 2);
    assert.ok(view.couplingBuckets.length >= 2);
    assert.match(view.couplingBuckets[0].label, /Gb\/s$/);
    assert.match(view.diagnosis, /114 Gb\/s \(160 Gb\/s effective\)/);
});

test('buildNixlBandwidthView enforces slow_path_suspected false-positive guards and backpressure precedence', () => {
    // High-peak per-pod bandwidth (>= 4.0 GB/s) suppresses Rule 3 slow_path_suspected even when effective_bw < 2.0
    const gatedOffView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 100 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    {
                        elapsed_seconds: 5,
                        nixl_transfer_bytes_per_second: 1e9,
                        nixl_transfer_rate_rps: 50,
                        nixl_transfer_latency_mean_ms: 20,
                        nixl_transfer_latency_p50_ms: 18,
                        nixl_transfer_latency_p99_ms: 35,
                        network_transmit_bytes_per_second: 0.95e9,
                        network_receive_bytes_per_second: 0.9e9,
                    },
                ],
                per_pod: [
                    { pod: 'decode-0', role: 'decode', nixl_transfer_bytes_per_second: { mean: 1e9, max: 4.5e9 } },
                ],
            },
        },
    });
    assert.notEqual(gatedOffView.status, 'slow_path_suspected');

    // TCP fallback suspected without high-speed fabric triggers slow_path_suspected
    const slowView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 80 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    {
                        elapsed_seconds: 5,
                        nixl_transfer_bytes_per_second: 0.8e9,
                        nixl_transfer_rate_rps: 40,
                        nixl_transfer_latency_mean_ms: 25,
                        nixl_transfer_latency_p50_ms: 22,
                        nixl_transfer_latency_p99_ms: 40,
                        network_transmit_bytes_per_second: 0.78e9,
                        network_receive_bytes_per_second: 0.72e9,
                    },
                ],
            },
        },
    });
    assert.equal(slowView.transportSignal.classification, 'tcp_fallback_suspected');
    assert.equal(slowView.status, 'slow_path_suspected');

    // Backpressure/errors overrides everything with critical severity when expired >= 5
    const backpressureView = buildNixlBandwidthView({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                step_seconds: 5,
                series: [
                    {
                        elapsed_seconds: 5,
                        nixl_transfer_bytes_per_second: 5e9,
                        nixl_transfer_rate_rps: 100,
                        nixl_transfer_latency_mean_ms: 3,
                        nixl_expired_request_rate_rps: 2.0,
                        nixl_failed_transfer_rate_rps: 0.0,
                    },
                ],
            },
        },
    });
    assert.equal(backpressureView.status, 'backpressure_or_errors');
    assert.equal(backpressureView.severity, 'critical');
    assert.equal(backpressureView.summary.expired_requests_total, 10);

    // Unavailable on aggregated vs disaggregated
    const aggUnavailable = buildNixlBandwidthView({
        telemetry: { server_telemetry: { available: true, topology_mode: 'aggregated', series: [] } },
    });
    assert.equal(aggUnavailable.available, false);
    assert.equal(aggUnavailable.showSection, false);

    const pdUnavailable = buildNixlBandwidthView({
        telemetry: { server_telemetry: { available: true, topology_mode: 'disaggregated', series: [] } },
    });
    assert.equal(pdUnavailable.available, false);
    assert.equal(pdUnavailable.showSection, true);

    // Honors stage_latency_breakdown.primary_slice and skips unavailable p50 slice for kv_transfer_share_ttft_pct
    const primarySliceView = buildNixlBandwidthView({
        forensics: {
            stage_latency_breakdown: {
                primary_slice: 'p90',
                p50: { available: false, share_of_ttft_pct: { kv_transfer: null } },
                mean: { available: true, share_of_ttft_pct: { kv_transfer: 11.2 } },
                p90: { available: true, share_of_ttft_pct: { kv_transfer: 27.6 } },
            },
        },
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 4e9, nixl_transfer_rate_rps: 100, nixl_transfer_latency_mean_ms: 5 },
                ],
            },
        },
    });
    assert.equal(primarySliceView.summary.kv_transfer_share_ttft_pct, 27.6);
});

test('t175: buildNixlBandwidthView avoids payload-variance, multi-node, and TP>1 false positives while preserving true saturation modes', () => {
    // 1. Variable KV payload trace (c8329df1-like): rising effective BW across buckets, tiny concurrency, low TTFT share, high P99/tail -> healthy
    const payloadVarSeries = [
        { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 0.1e9, nixl_transfer_rate_rps: 0.5, nixl_transfer_latency_mean_ms: 10, nixl_transfer_latency_p50_ms: 10, nixl_transfer_latency_p99_ms: 48 },
        { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 0.15e9, nixl_transfer_rate_rps: 0.5, nixl_transfer_latency_mean_ms: 12, nixl_transfer_latency_p50_ms: 12, nixl_transfer_latency_p99_ms: 60 },
        { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 0.35e9, nixl_transfer_rate_rps: 0.4, nixl_transfer_latency_mean_ms: 20, nixl_transfer_latency_p50_ms: 18, nixl_transfer_latency_p99_ms: 140 },
        { elapsed_seconds: 25, nixl_transfer_bytes_per_second: 0.6625e9, nixl_transfer_rate_rps: 0.4, nixl_transfer_latency_mean_ms: 32.7, nixl_transfer_latency_p50_ms: 25, nixl_transfer_latency_p99_ms: 194.5 },
    ];
    const payloadVarView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 4100 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: payloadVarSeries,
            },
        },
    });
    assert.equal(payloadVarView.status, 'healthy');
    assert.equal(payloadVarView.severity, 'info');
    assert.ok(payloadVarView.summary.tail_amplification >= 2.5);
    assert.ok(payloadVarView.summary.bw_latency_slope_ratio >= 1.8);
    assert.match(payloadVarView.diagnosis, /variable KV payload sizes/i);
    assert.ok(payloadVarView.recommendations.some((r) => /prefix cache/i.test(r) && /Decode/i.test(r)));

    // 2. Multi-node uncongested high-ISL cluster (4 nodes x 40 Gb/s each = 160 Gb/s agg on 160 Gb/s eff_bw) -> healthy
    const multiNodeSeries = [
        { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 19e9, nixl_transfer_rate_rps: 200, nixl_transfer_latency_mean_ms: 4.75, nixl_transfer_latency_p50_ms: 4.5, nixl_transfer_latency_p99_ms: 52 },
        { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 20e9, nixl_transfer_rate_rps: 210, nixl_transfer_latency_mean_ms: 4.76, nixl_transfer_latency_p50_ms: 4.6, nixl_transfer_latency_p99_ms: 54 },
        { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 20e9, nixl_transfer_rate_rps: 210, nixl_transfer_latency_mean_ms: 4.76, nixl_transfer_latency_p50_ms: 4.6, nixl_transfer_latency_p99_ms: 55 },
        { elapsed_seconds: 25, nixl_transfer_bytes_per_second: 20e9, nixl_transfer_rate_rps: 210, nixl_transfer_latency_mean_ms: 4.76, nixl_transfer_latency_p50_ms: 4.6, nixl_transfer_latency_p99_ms: 56 },
    ];
    const multiNodeView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 18 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: multiNodeSeries,
                per_pod: [
                    { pod: 'decode-0', role: 'decode', node: 'node-0', nixl_transfer_bytes_per_second: { mean: 4.8e9, max: 5e9 } },
                    { pod: 'decode-1', role: 'decode', node: 'node-1', nixl_transfer_bytes_per_second: { mean: 4.8e9, max: 5e9 } },
                    { pod: 'decode-2', role: 'decode', node: 'node-2', nixl_transfer_bytes_per_second: { mean: 4.8e9, max: 5e9 } },
                    { pod: 'decode-3', role: 'decode', node: 'node-3', nixl_transfer_bytes_per_second: { mean: 4.8e9, max: 5e9 } },
                ],
            },
        },
    });
    assert.equal(multiNodeView.status, 'healthy');

    // 3. Steady uncongested TP=8 single-node pod (eff_bw=160, p95/max>=0.90, kv_share=3.5% < 20%, lat_p99=60) -> healthy
    const tp8SteadySeries = [
        { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 30e9, nixl_transfer_rate_rps: 100, nixl_transfer_latency_mean_ms: 15, nixl_transfer_latency_p50_ms: 14, nixl_transfer_latency_p99_ms: 60 },
        { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 32.5e9, nixl_transfer_rate_rps: 108, nixl_transfer_latency_mean_ms: 15.05, nixl_transfer_latency_p50_ms: 14, nixl_transfer_latency_p99_ms: 60 },
        { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 35e9, nixl_transfer_rate_rps: 116, nixl_transfer_latency_mean_ms: 15.09, nixl_transfer_latency_p50_ms: 14, nixl_transfer_latency_p99_ms: 60 },
        { elapsed_seconds: 25, nixl_transfer_bytes_per_second: 32.5e9, nixl_transfer_rate_rps: 108, nixl_transfer_latency_mean_ms: 15.05, nixl_transfer_latency_p50_ms: 14, nixl_transfer_latency_p99_ms: 60 },
    ];
    const tp8View = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 400 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: tp8SteadySeries,
                per_pod: [{ pod: 'decode-tp8-0', role: 'decode', node: 'node-0', nixl_transfer_bytes_per_second: { mean: 32.5e9, max: 35e9 } }],
            },
        },
    });
    assert.equal(tp8View.status, 'healthy');

    // 4. Mode 1 true RDMA ramp/knee saturation (effective BW degrades from 160 -> 40 Gb/s under load) -> bandwidth_saturated
    const rampSatSeries = [
        { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 4e9, nixl_transfer_rate_rps: 20, nixl_transfer_latency_mean_ms: 10, nixl_transfer_latency_p50_ms: 9, nixl_transfer_latency_p99_ms: 18 },
        { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 8e9, nixl_transfer_rate_rps: 40, nixl_transfer_latency_mean_ms: 12, nixl_transfer_latency_p50_ms: 11, nixl_transfer_latency_p99_ms: 35 },
        { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 14e9, nixl_transfer_rate_rps: 70, nixl_transfer_latency_mean_ms: 20, nixl_transfer_latency_p50_ms: 18, nixl_transfer_latency_p99_ms: 95 },
        { elapsed_seconds: 25, nixl_transfer_bytes_per_second: 16e9, nixl_transfer_rate_rps: 80, nixl_transfer_latency_mean_ms: 40, nixl_transfer_latency_p50_ms: 32, nixl_transfer_latency_p99_ms: 170 },
    ];
    const rampSatView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 80 } } } },
            server_telemetry: { available: true, topology_mode: 'disaggregated', series: rampSatSeries },
        },
    });
    assert.equal(rampSatView.status, 'bandwidth_saturated');
    assert.equal(rampSatView.severity, 'warning');
    assert.match(rampSatView.diagnosis, /Effective transfer bandwidth dropped \d+% under load/);

    // 5. Mode 2a single-bucket constant-load plateau saturation (10G TCP or RDMA with >=20% TTFT share) -> bandwidth_saturated
    const plateauSatView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 120 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 1.15e9, nixl_transfer_rate_rps: 20, nixl_transfer_latency_mean_ms: 50, nixl_transfer_latency_p50_ms: 48, nixl_transfer_latency_p99_ms: 90 },
                    { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 1.2e9, nixl_transfer_rate_rps: 21, nixl_transfer_latency_mean_ms: 52, nixl_transfer_latency_p50_ms: 50, nixl_transfer_latency_p99_ms: 95 },
                    { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 1.22e9, nixl_transfer_rate_rps: 22, nixl_transfer_latency_mean_ms: 53, nixl_transfer_latency_p50_ms: 51, nixl_transfer_latency_p99_ms: 96 },
                ],
            },
        },
    });
    assert.equal(plateauSatView.status, 'bandwidth_saturated');

    // 6. Mode 2b bursty/wave collapsed-effective-BW RDMA saturation (eff_bw < 32 Gb/s across buckets, p95/max < 0.90, eff_conc >= 1.5) -> bandwidth_saturated
    const waveSatView = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 110 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 6e9, nixl_transfer_rate_rps: 30, nixl_transfer_latency_mean_ms: 88, nixl_transfer_latency_p50_ms: 70, nixl_transfer_latency_p99_ms: 150 },
                    { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 12.5e9, nixl_transfer_rate_rps: 62, nixl_transfer_latency_mean_ms: 90, nixl_transfer_latency_p50_ms: 72, nixl_transfer_latency_p99_ms: 155 },
                    { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 8e9, nixl_transfer_rate_rps: 40, nixl_transfer_latency_mean_ms: 89, nixl_transfer_latency_p50_ms: 71, nixl_transfer_latency_p99_ms: 152 },
                    { elapsed_seconds: 25, nixl_transfer_bytes_per_second: 10e9, nixl_transfer_rate_rps: 50, nixl_transfer_latency_mean_ms: 90, nixl_transfer_latency_p50_ms: 72, nixl_transfer_latency_p99_ms: 154 },
                ],
            },
        },
    });
    assert.equal(waveSatView.status, 'bandwidth_saturated');
    assert.equal(waveSatView.severity, 'critical');

    // 7. Quantiles-only (latency_mean_ms omitted, latency_p50_ms present) works for both payload-variance healthy and plateau saturation
    const p50OnlyHealthy = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 3500 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: payloadVarSeries.map((p) => ({
                    elapsed_seconds: p.elapsed_seconds,
                    nixl_transfer_bytes_per_second: p.nixl_transfer_bytes_per_second,
                    nixl_transfer_rate_rps: p.nixl_transfer_rate_rps,
                    nixl_transfer_latency_p50_ms: p.nixl_transfer_latency_p50_ms,
                    nixl_transfer_latency_p99_ms: p.nixl_transfer_latency_p99_ms,
                })),
            },
        },
    });
    assert.equal(p50OnlyHealthy.summary.effective_bw_latency_source, 'p50');
    assert.equal(p50OnlyHealthy.status, 'healthy');

    // 8. Missing effective_bw_gbps (Mode 3 fallback): low kv_share without plateau -> healthy; high kv_share + plateau + lat_p99>=50 -> bandwidth_saturated
    const noEffHealthy = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 2500 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 0.5e9, nixl_transfer_latency_p50_ms: 10, nixl_transfer_latency_p99_ms: 60 },
                    { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 1.5e9, nixl_transfer_latency_p50_ms: 25, nixl_transfer_latency_p99_ms: 110 },
                    { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 3e9, nixl_transfer_latency_p50_ms: 40, nixl_transfer_latency_p99_ms: 160 },
                ],
            },
        },
    });
    assert.equal(noEffHealthy.summary.effective_bw_gbps, null);
    assert.equal(noEffHealthy.status, 'healthy');

    const noEffSaturated = buildNixlBandwidthView({
        telemetry: {
            client_series: { windows: { profiling: { ttft_ms: { p50: 120 } } } },
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    { elapsed_seconds: 10, nixl_transfer_bytes_per_second: 11.5e9, nixl_transfer_latency_p50_ms: 45, nixl_transfer_latency_p99_ms: 95 },
                    { elapsed_seconds: 15, nixl_transfer_bytes_per_second: 12.0e9, nixl_transfer_latency_p50_ms: 48, nixl_transfer_latency_p99_ms: 100 },
                    { elapsed_seconds: 20, nixl_transfer_bytes_per_second: 12.1e9, nixl_transfer_latency_p50_ms: 49, nixl_transfer_latency_p99_ms: 105 },
                ],
            },
        },
    });
    assert.equal(noEffSaturated.summary.effective_bw_gbps, null);
    assert.equal(noEffSaturated.status, 'bandwidth_saturated');
});

test('t175: buildNixlBandwidthView < 16 post-scaling self-heal heals payload-variance false positives while preserving legacy v10 & true saturation', () => {
    // 1. Legacy v15 c8329df1-like false positive heals to healthy with payload-variance narrative & Decode prefix-cache recommendation
    const healedV15 = buildNixlBandwidthView({
        forensics: {
            schema_version: 15,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'bandwidth_saturated',
                severity: 'critical',
                summary: {
                    agg_bw_mean_gbps: 2.1,
                    agg_bw_p95_gbps: 4.9,
                    agg_bw_max_gbps: 5.3,
                    effective_bw_gbps: 138.0,
                    concurrent_transfers_mean: 0.01,
                    latency_p50_ms: 19.37,
                    latency_p99_ms: 194.5,
                    kv_transfer_share_ttft_pct: 4.7,
                    tail_amplification: 10.04,
                    bw_latency_slope_ratio: 4.03,
                    transfer_rate_mean_rps: 1.5,
                    active_sample_count: 12,
                },
                series: [{ t: 10, agg_bw_gbps: 0.8 }, { t: 15, agg_bw_gbps: 5.3 }],
                coupling_buckets: [
                    { bucket_index: 0, effective_bw_gbps: 87.0, sample_count: 4 },
                    { bucket_index: 1, effective_bw_gbps: 132.0, sample_count: 5 },
                    { bucket_index: 2, effective_bw_gbps: 162.0, sample_count: 3 },
                ],
                transport_signal: { classification: 'kernel_bypass_confirmed' },
                per_pod: { available: false, pods: [] },
                diagnosis: 'Legacy false-positive diagnosis.',
                recommendations: ['Legacy recommendation.'],
            },
        },
    });
    assert.equal(healedV15.status, 'healthy');
    assert.equal(healedV15.severity, 'info');
    assert.equal(healedV15.statusLabel, 'Healthy');
    assert.equal(healedV15.statusTone, 'success');
    assert.match(healedV15.diagnosis, /variable KV payload sizes/i);
    assert.ok(healedV15.recommendations.some((r) => /prefix cache/i.test(r) && /Decode/i.test(r)));

    // 2. Legacy v10 byte-scaled true saturation (f_legacy_v10 shape: series.length===1, bucket sample_count===10) stays bandwidth_saturated after *8 scaling
    const preservedLegacyV10 = buildNixlBandwidthView({
        forensics: {
            schema_version: 10,
            nixl_bandwidth: {
                available: true,
                status: 'bandwidth_saturated',
                severity: 'warning',
                summary: {
                    agg_bw_mean_gbps: 14.25,
                    agg_bw_p95_gbps: 21.4,
                    agg_bw_max_gbps: 23.1,
                    effective_bw_gbps: 18.6,
                    concurrent_transfers_mean: 0.77,
                    latency_p50_ms: 2.0,
                    latency_p99_ms: 8.0,
                    kv_transfer_share_ttft_pct: 22.5,
                    tail_amplification: 4.0,
                    bw_latency_slope_ratio: 2.1,
                    transfer_rate_mean_rps: 320.0,
                },
                series: [{ t: 10, agg_bw_gbps: 12.0, effective_bw_gbps: 18.0 }],
                coupling_buckets: [{ bucket_index: 0, label: '10.0–15.0 GB/s', sample_count: 10, effective_bw_gbps: 18.5 }],
                transport_signal: { classification: 'kernel_bypass_confirmed' },
                per_pod: { available: true, pods: [{ pod: 'decode-0', role: 'decode', mean_gbps: 8.4, peak_gbps: 13.0 }] },
                diagnosis: 'NIXL running at 14.25 GB/s with saturation.',
                recommendations: ['Scale decode pods.'],
            },
        },
    });
    assert.equal(preservedLegacyV10.status, 'bandwidth_saturated');
    assert.equal(preservedLegacyV10.summary.agg_bw_mean_gbps, 114);
    assert.match(preservedLegacyV10.diagnosis, /114 Gb\/s/);

    // 3. Legacy v10 byte-scaled false positive runs self-heal AFTER *8 scaling (preserving Gb/s in healed narrative)
    const healedLegacyV10 = buildNixlBandwidthView({
        forensics: {
            schema_version: 10,
            nixl_bandwidth: {
                available: true,
                status: 'bandwidth_saturated',
                severity: 'critical',
                summary: {
                    agg_bw_mean_gbps: 0.3,
                    agg_bw_p95_gbps: 0.6,
                    agg_bw_max_gbps: 0.7,
                    effective_bw_gbps: 17.5,
                    concurrent_transfers_mean: 0.02,
                    latency_p50_ms: 15.0,
                    latency_p99_ms: 180.0,
                    kv_transfer_share_ttft_pct: 4.0,
                    tail_amplification: 12.0,
                    bw_latency_slope_ratio: 3.5,
                    transfer_rate_mean_rps: 1.5,
                },
                series: [{ t: 10, agg_bw_gbps: 0.2 }, { t: 15, agg_bw_gbps: 0.7 }],
                coupling_buckets: [
                    { bucket_index: 0, label: '0.1–0.3 GB/s', sample_count: 4, effective_bw_gbps: 10.0 },
                    { bucket_index: 1, label: '0.3–0.7 GB/s', sample_count: 4, effective_bw_gbps: 20.0 },
                ],
                transport_signal: { classification: 'kernel_bypass_confirmed' },
                per_pod: { available: false, pods: [] },
                diagnosis: 'Saturated at 0.3 GB/s.',
                recommendations: [],
            },
        },
    });
    assert.equal(healedLegacyV10.status, 'healthy');
    assert.match(healedLegacyV10.diagnosis, /2\.4 Gb\/s \(140 Gb\/s effective\)/);
    assert.doesNotMatch(healedLegacyV10.diagnosis, /GB\/s/);

    // 4. Multi-node per_pod with omitted peak_gbps falls back to mean_gbps for node peak normalization (never zeroed out)
    const multiNodeOmittedPeakV15 = buildNixlBandwidthView({
        forensics: {
            schema_version: 15,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'bandwidth_saturated',
                severity: 'warning',
                summary: {
                    agg_bw_mean_gbps: 150.0,
                    agg_bw_p95_gbps: 155.0,
                    agg_bw_max_gbps: 160.0,
                    effective_bw_gbps: 160.0,
                    concurrent_transfers_mean: 1.0,
                    latency_p50_ms: 5.0,
                    latency_p99_ms: 55.0,
                    kv_transfer_share_ttft_pct: 25.0,
                    tail_amplification: 11.0,
                    transfer_rate_mean_rps: 100.0,
                    active_sample_count: 10,
                },
                series: [{ t: 10, agg_bw_gbps: 150 }, { t: 15, agg_bw_gbps: 160 }],
                coupling_buckets: [{ bucket_index: 0, effective_bw_gbps: 160.0, sample_count: 10 }],
                transport_signal: { classification: 'kernel_bypass_confirmed' },
                per_pod: {
                    available: true,
                    pods: [
                        { pod: 'decode-0', role: 'decode', node: 'node-0', mean_gbps: 40.0 },
                        { pod: 'decode-1', role: 'decode', node: 'node-1', mean_gbps: 40.0 },
                        { pod: 'decode-2', role: 'decode', node: 'node-2', mean_gbps: 40.0 },
                        { pod: 'decode-3', role: 'decode', node: 'node-3', mean_gbps: 40.0 },
                    ],
                },
                diagnosis: 'Legacy saturation.',
                recommendations: [],
            },
        },
    });
    assert.equal(multiNodeOmittedPeakV15.status, 'healthy');

    // 5. v16+ payloads are never overridden by legacy <16 self-heal
    const v16Untouched = buildNixlBandwidthView({
        forensics: {
            schema_version: 16,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'bandwidth_saturated',
                severity: 'warning',
                summary: { agg_bw_mean_gbps: 2.0, agg_bw_max_gbps: 5.0, effective_bw_gbps: 140.0 },
                series: [],
                coupling_buckets: [],
                transport_signal: { classification: 'unavailable' },
                per_pod: { available: false, pods: [] },
                diagnosis: 'Authoritative v16 diagnosis.',
                recommendations: [],
            },
        },
    });
    assert.equal(v16Untouched.status, 'bandwidth_saturated');
    assert.equal(v16Untouched.diagnosis, 'Authoritative v16 diagnosis.');
});

test('POST_RUN_TAB_LABELS, formatPostRunTabLabel, and resolvePostRunTabNavigation handle v10, t168 tab order, and legacy NIXL routes', () => {
    assert.deepEqual(
        Object.keys(POST_RUN_TAB_LABELS),
        ['overview', 'bottlenecks', 'serving', 'transfer', 'requests', 'system', 'workload', 'hardware', 'logs'],
    );
    assert.equal(POST_RUN_TAB_LABELS.transfer, 'Data Transfer');
    assert.equal(formatPostRunTabLabel('transfer'), 'Data Transfer');
    assert.equal(formatPostRunTabLabel('logs'), 'Logs & Configuration');
    assert.equal(formatPostRunTabLabel('custom_tab'), 'Custom Tab');
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-verdict'),
        { tab: 'bottlenecks', anchor: 'b-verdict' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-nixl-bandwidth'),
        { tab: 'transfer', anchor: 'dt-nixl' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-nixl-summary'),
        { tab: 'transfer', anchor: 'dt-nixl' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-timeline'),
        { tab: 'serving', anchor: 's-saturation' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-stage-breakdown'),
        { tab: 'serving', anchor: 's-latency' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-ttft-decomp'),
        { tab: 'serving', anchor: 's-ttft-decomp' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-cache-turns'),
        { tab: 'serving', anchor: 's-cache-turns' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-routing'),
        { tab: 'serving', anchor: 's-routing' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', 'b-pods'),
        { tab: 'serving', anchor: 's-pods' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'queue_wait'),
        { tab: 'serving', anchor: 's-saturation' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'high_ttft'),
        { tab: 'serving', anchor: 's-ttft-decomp' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'pod_skew'),
        { tab: 'serving', anchor: 's-pods' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'cache_miss_gap'),
        { tab: 'serving', anchor: 's-routing' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'stage_shift'),
        { tab: 'serving', anchor: 's-latency' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, 'stage_dominance'),
        { tab: 'serving', anchor: 's-latency' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('bottlenecks', null, null),
        { tab: 'bottlenecks', anchor: null },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('transfer', 'dt-offload'),
        { tab: 'transfer', anchor: 'dt-offload' },
    );
    assert.deepEqual(
        resolvePostRunTabNavigation('requests', null),
        { tab: 'requests', anchor: null },
    );
});

test('buildKvOffloadTransferView computes profiling vs full window MiB/s, GB/s, duty %, external TPS, optional lookup P95, and inactive state', () => {
    const inactive = buildKvOffloadTransferView({
        telemetry: { server_telemetry: { available: true, series: [], summary: {} } },
    });
    assert.equal(inactive.available, false);
    assert.equal(inactive.active, false);

    const offloadTelemetry = {
        client_series: { warmup_seconds: 10 },
        server_telemetry: {
            available: true,
            status: 'available',
            derived: { offloaded_bytes: 536870912, restored_bytes: 134217728 },
            series: [
                {
                    elapsed_seconds: 5,
                    kv_offload_bytes_per_second: 104857600,
                    kv_restore_bytes_per_second: 0,
                    kv_offload_time_seconds_per_second: 0.25,
                    kv_restore_time_seconds_per_second: 0.0,
                    kv_offload_lookup_latency_p95_ms: 4.5,
                    engine_prompt_external_tps: 100,
                },
                {
                    elapsed_seconds: 15,
                    kv_offload_bytes_per_second: 209715200,
                    kv_restore_bytes_per_second: 52428800,
                    kv_offload_time_seconds_per_second: 0.50,
                    kv_restore_time_seconds_per_second: 0.15,
                    kv_offload_lookup_latency_p95_ms: 2.5,
                    engine_prompt_external_tps: 400,
                },
                {
                    elapsed_seconds: 25,
                    kv_offload_bytes_per_second: 419430400,
                    kv_restore_bytes_per_second: 104857600,
                    kv_offload_time_seconds_per_second: 0.70,
                    kv_restore_time_seconds_per_second: 0.25,
                    kv_offload_lookup_latency_p95_ms: 3.5,
                    engine_prompt_external_tps: 600,
                },
            ],
        },
    };

    const profView = buildKvOffloadTransferView({ telemetry: offloadTelemetry, analysisWindow: 'profiling' });
    assert.equal(profView.available, true);
    assert.equal(profView.active, true);
    assert.equal(profView.hasThroughputSeries, true);
    assert.equal(profView.hasDutySeries, true);
    assert.equal(profView.hasLookupSeries, true);
    assert.equal(profView.hasExternalTpsSeries, true);
    assert.equal(profView.series.length, 3);
    assert.equal(profView.summary.offload_mean_mibs, 300);
    assert.equal(profView.summary.offload_peak_mibs, 400);
    assert.equal(profView.summary.offload_mean_gbps, 0.315);
    assert.equal(profView.summary.restore_mean_mibs, 75);
    assert.equal(profView.summary.offload_duty_mean_pct, 60);
    assert.equal(profView.summary.restore_duty_mean_pct, 20);
    assert.equal(profView.summary.lookup_latency_p95_ms, 3);
    assert.equal(profView.summary.lookup_latency_p95_max_ms, 3.5);
    assert.equal(profView.summary.external_kv_tps_mean, 500);
    assert.equal(profView.summary.offloaded_bytes, 536870912);
    assert.equal(profView.summary.restored_bytes, 134217728);

    const fullView = buildKvOffloadTransferView({ telemetry: offloadTelemetry, analysisWindow: 'full' });
    assert.equal(fullView.summary.offload_mean_mibs, 233.333);
    assert.equal(fullView.summary.lookup_latency_p95_ms, 3.5);
    assert.equal(fullView.summary.lookup_latency_p95_max_ms, 4.5);
});

test('buildNetworkDataPlaneView classifies RDMA bypass, TCP fallback, mixed, kernel-only, per-node NICs, and respects buildNixlBandwidthView parity', () => {
    // 1. Forensics transport_signal takes precedence (RDMA bypass)
    const rdmaView = buildNetworkDataPlaneView({
        forensics: {
            schema_version: 11,
            nixl_bandwidth: {
                available: true,
                bw_unit: 'Gb/s',
                status: 'healthy',
                severity: 'info',
                summary: { agg_bw_mean_gbps: 112.0, effective_bw_gbps: 144.0 },
                transport_signal: {
                    classification: 'kernel_bypass_confirmed',
                    scope: 'engine_pods',
                    nixl_mean_gbps: 112.0,
                    container_tx_mean_gbps: 1.6,
                    container_rx_mean_gbps: 2.4,
                    container_dir_mean_gbps: 2.4,
                    kernel_net_to_nixl_ratio: 0.021,
                },
            },
        },
        telemetry: {
            server_telemetry: {
                available: true,
                status: 'available',
                per_node: [
                    {
                        node: 'gpu-node-b',
                        network_receive_bytes_per_second: { mean: 1.5e9, max: 2.2e9 },
                        network_transmit_bytes_per_second: { mean: 1.1e9, max: 1.8e9 },
                        network_interfaces: [
                            { device: 'eth0', rx_bytes_per_second: { mean: 0.2e9 }, tx_bytes_per_second: { mean: 0.1e9 } },
                            { device: 'mlx5_0', rx_bytes_per_second: { mean: 1.3e9 }, tx_bytes_per_second: { mean: 1.0e9 } },
                            { device: 'lo', rx_bytes_per_second: { mean: 0.01e9 }, tx_bytes_per_second: { mean: 0.01e9 } },
                            { device: 'veth0', rx_bytes_per_second: { mean: 0.001e9 }, tx_bytes_per_second: { mean: 0.001e9 } },
                        ],
                    },
                ],
                series: [
                    {
                        elapsed_seconds: 10,
                        nixl_transfer_bytes_per_second: 14e9,
                        network_transmit_bytes_per_second: 0.2e9,
                        network_receive_bytes_per_second: 0.3e9,
                        host_network_transmit_bytes_per_second: 1.1e9,
                        host_network_receive_bytes_per_second: 1.5e9,
                        kv_offload_bytes_per_second: 1e9,
                        kv_restore_bytes_per_second: 0.5e9,
                    },
                ],
            },
        },
    });
    assert.equal(rdmaView.available, true);
    assert.equal(rdmaView.pathClassification, 'kernel_bypass_rdma');
    assert.equal(rdmaView.pathLabel, 'Kernel-Bypass RDMA');
    assert.equal(rdmaView.pathTone, 'success');
    assert.equal(rdmaView.hasHostOverlay, true);
    assert.equal(rdmaView.summary.nixl_mean_gbps, 112);
    assert.equal(rdmaView.summary.container_tx_mean_gbps, 1.6);
    assert.equal(rdmaView.summary.container_rx_mean_gbps, 2.4);
    assert.equal(rdmaView.summary.kv_tier_mean_gbps, 12);
    assert.equal(rdmaView.series[0].nixl_gbps, 112);
    assert.equal(rdmaView.series[0].kv_tier_gbps, 12);
    assert.equal(rdmaView.nodes.length, 1);
    assert.equal(rdmaView.nodes[0].node, 'gpu-node-b');
    assert.equal(rdmaView.nodes[0].rx_mean_gbps, 12);
    assert.equal(rdmaView.nodes[0].tx_mean_gbps, 8.8);
    assert.deepEqual(rdmaView.nodes[0].top_nics.map((n) => n.device), ['mlx5_0', 'eth0', 'lo']);
    assert.equal(rdmaView.nodes[0].top_nics[0].rx_mean_gbps, 10.4);
    assert.equal(rdmaView.nodes[0].top_nics[0].tx_mean_gbps, 8);

    // 2. Legacy fallback parity: when effBw >= 20.0 Gb/s (2.5 GB/s) and ratio >= 0.80, buildNixlBandwidthView says inconclusive -> mixed_or_unclassified (never TCP fallback!)
    const highSpeedParityView = buildNetworkDataPlaneView({
        forensics: {},
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    {
                        elapsed_seconds: 10,
                        nixl_transfer_bytes_per_second: 4e9,
                        nixl_transfer_rate_rps: 100,
                        nixl_transfer_latency_mean_ms: 8.0, // effBw = (4e9 / (100 * 0.008)) * 8 / 1e9 = 40.0 Gb/s >= 20.0
                        network_transmit_bytes_per_second: 3.6e9,
                        network_receive_bytes_per_second: 0.5e9,
                    },
                ],
            },
        },
    });
    assert.equal(highSpeedParityView.pathClassification, 'mixed_or_unclassified');
    assert.equal(highSpeedParityView.pathTone, 'info');

    // 3. True TCP fallback (slow effBw < 20.0 Gb/s + ratio >= 0.80) -> kernel_tcp_path
    const tcpFallbackView = buildNetworkDataPlaneView({
        forensics: {},
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                series: [
                    {
                        elapsed_seconds: 10,
                        nixl_transfer_bytes_per_second: 1e9,
                        nixl_transfer_rate_rps: 50,
                        nixl_transfer_latency_mean_ms: 25.0, // effBw = (1e9 / (50 * 0.025)) * 8 / 1e9 = 6.4 Gb/s < 20.0
                        network_transmit_bytes_per_second: 0.95e9,
                        network_receive_bytes_per_second: 0.2e9,
                    },
                ],
            },
        },
    });
    assert.equal(tcpFallbackView.pathClassification, 'kernel_tcp_path');
    assert.equal(tcpFallbackView.pathLabel, 'Kernel TCP/Socket Path');
    assert.equal(tcpFallbackView.pathTone, 'warning');

    // 4. Aggregated kernel-only (no NIXL)
    const kernelOnlyView = buildNetworkDataPlaneView({
        forensics: {},
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'aggregated',
                series: [
                    {
                        elapsed_seconds: 10,
                        network_transmit_bytes_per_second: 0.4e9,
                        network_receive_bytes_per_second: 0.6e9,
                    },
                ],
            },
        },
    });
    assert.equal(kernelOnlyView.available, true);
    assert.equal(kernelOnlyView.pathClassification, 'no_rdma_app_traffic');
    assert.equal(kernelOnlyView.pathLabel, 'Kernel Network Only');
    assert.equal(kernelOnlyView.pathTone, 'neutral');
});

test('resolveCachedInputTokenShare slices Profiling vs Full Run windows, deduplicates P/D prefill, and falls back across server and client tiers (t154)', () => {
    // 1. Tier 1 aggregated prompt rate series: Profiling slices [warmup, drain], Full Run includes warmup & drain
    const aggRateTelemetry = {
        client_series: {
            warmup_seconds: 10,
            windows: { warmup: { duration_seconds: 10 } },
        },
        server_telemetry: {
            available: true,
            step_seconds: 5,
            series: [
                { elapsed_seconds: 5, engine_prompt_local_cache_tps: 0, engine_prompt_external_tps: 0, engine_prompt_local_compute_tps: 1000 }, // warmup
                { elapsed_seconds: 10, engine_prompt_local_cache_tps: 300, engine_prompt_external_tps: 100, engine_prompt_local_compute_tps: 600 }, // steady
                { elapsed_seconds: 15, engine_prompt_local_cache_tps: 500, engine_prompt_external_tps: 100, engine_prompt_local_compute_tps: 400 }, // steady
                { elapsed_seconds: 45, engine_prompt_local_cache_tps: 200, engine_prompt_external_tps: 0, engine_prompt_local_compute_tps: 800 }, // dt=30 clamped to 3*5=15, beyond drain=20
            ],
        },
    };
    const profilingRates = resolveCachedInputTokenShare({
        telemetry: aggRateTelemetry,
        analysisWindow: 'profiling',
        drainStartSeconds: 20,
    });
    assert.equal(profilingRates.cachedTokens, 5000);
    assert.equal(profilingRates.totalInputTokens, 10000);
    assert.equal(profilingRates.sharePct, 50);
    assert.equal(profilingRates.uncachedSharePct, 50);
    assert.equal(profilingRates.source, 'server_prompt_rate_series');

    const fullRates = resolveCachedInputTokenShare({
        telemetry: aggRateTelemetry,
        analysisWindow: 'full',
        drainStartSeconds: 20,
    });
    // t=5 (dt=5): 0/5000, t=10 (dt=5): 2000/5000, t=15 (dt=5): 3000/5000, t=45 (dt clamped 15): 3000/15000 => 8000/30000 = 26.6667%
    assert.equal(fullRates.cachedTokens, 8000);
    assert.equal(fullRates.totalInputTokens, 30000);
    assert.ok(Math.abs(fullRates.sharePct - (8000 / 30000) * 100) < 1e-6);
    assert.ok(Math.abs(fullRates.uncachedSharePct - (22000 / 30000) * 100) < 1e-6);

    // Tier 1 without local_compute_tps uses input_token_rate_tps as denominator and handles 0% cached rate
    const noComputeTelemetry = {
        server_telemetry: {
            available: true,
            step_seconds: 5,
            series: [
                { elapsed_seconds: 5, engine_prompt_local_cache_tps: 0, input_token_rate_tps: 500 },
                { elapsed_seconds: 10, engine_prompt_local_cache_tps: 0, input_token_rate_tps: 500 },
            ],
        },
    };
    const zeroCache = resolveCachedInputTokenShare({ telemetry: noComputeTelemetry, analysisWindow: 'full' });
    assert.equal(zeroCache.sharePct, 0);
    assert.equal(zeroCache.cachedTokens, 0);
    assert.equal(zeroCache.totalInputTokens, 5000);
    assert.equal(zeroCache.uncachedSharePct, 100);

    // 2. Disaggregated P/D: NEVER double-counts decode; prefers series_by_role.prefill and role_series prefill_*
    const pdSeriesByRoleTelemetry = {
        server_telemetry: {
            available: true,
            topology_mode: 'disaggregated',
            step_seconds: 5,
            series_by_role: {
                prefill: [
                    { elapsed_seconds: 5, engine_prompt_local_cache_tps: 100, engine_prompt_local_compute_tps: 900 }, // warmup
                    { elapsed_seconds: 15, engine_prompt_local_cache_tps: 600, engine_prompt_external_tps: 100, engine_prompt_local_compute_tps: 300 }, // 70%
                ],
                decode: [
                    { elapsed_seconds: 15, engine_prompt_local_cache_tps: 5000, engine_prompt_external_tps: 5000, engine_prompt_local_compute_tps: 0 },
                ],
            },
            // Polluted combined series must be ignored on P/D
            series: [
                { elapsed_seconds: 15, engine_prompt_local_cache_tps: 9999, engine_prompt_local_compute_tps: 1 },
            ],
        },
    };
    const pdPrefillOnly = resolveCachedInputTokenShare({
        telemetry: pdSeriesByRoleTelemetry,
        analysisWindow: 'profiling',
        warmupEndSeconds: 10,
    });
    assert.equal(pdPrefillOnly.sharePct, 70);
    assert.equal(pdPrefillOnly.cachedTokens, 3500);
    assert.equal(pdPrefillOnly.totalInputTokens, 5000);
    assert.equal(pdPrefillOnly.uncachedSharePct, 30);
    assert.equal(pdPrefillOnly.source, 'server_prompt_rate_series_prefill');

    // Empty profiling slice falls back to full series (t=5 dt=5: 500/5000 + t=15 dt=10: 7000/10000 => 7500/15000 = 50%)
    const pdEmptySlice = resolveCachedInputTokenShare({
        telemetry: pdSeriesByRoleTelemetry,
        analysisWindow: 'profiling',
        warmupEndSeconds: 999,
    });
    assert.equal(pdEmptySlice.cachedTokens, 7500);
    assert.equal(pdEmptySlice.totalInputTokens, 15000);
    assert.equal(pdEmptySlice.sharePct, 50);

    // 3. Tier 2a: prefix_cache_hit_percent window slicing for profiling vs token-weighted prompt_tokens_by_role_source on full run
    const tier2Telemetry = {
        client_series: { windows: { warmup: { duration_seconds: 10 } } },
        server_telemetry: {
            available: true,
            topology_mode: 'disaggregated',
            role_series: [
                { elapsed_seconds: 5, prefill_prefix_cache_hit_percent: 10.0, decode_prefix_cache_hit_percent: 99.0 },
                { elapsed_seconds: 15, prefill_prefix_cache_hit_percent: 55.0, decode_prefix_cache_hit_percent: 99.0 },
                { elapsed_seconds: 25, prefill_prefix_cache_hit_percent: 65.0, decode_prefix_cache_hit_percent: 99.0 },
            ],
            derived: {
                prompt_tokens_by_role_source: [
                    { role: 'Prefill', local_cache_tokens: 4500, external_kv_tokens: 500, local_compute_tokens: 5000, total_tokens: 10000 },
                    { role: 'Decode', local_cache_tokens: 9900, external_kv_tokens: 9900, local_compute_tokens: 0, total_tokens: 19800 },
                ],
            },
            // Polluted P+D summary/series must be ignored
            series: [
                { elapsed_seconds: 15, engine_prompt_local_cache_tps: 9999, engine_prompt_local_compute_tps: 1 },
            ],
        },
    };
    const tier2Profiling = resolveCachedInputTokenShare({ telemetry: tier2Telemetry, analysisWindow: 'profiling' });
    assert.equal(tier2Profiling.sharePct, 60);
    assert.equal(tier2Profiling.cachedTokens, null);
    assert.equal(tier2Profiling.totalInputTokens, null);
    assert.equal(tier2Profiling.uncachedSharePct, 40);
    assert.equal(tier2Profiling.source, 'server_prefix_cache_series_prefill');

    const tier2Full = resolveCachedInputTokenShare({ telemetry: tier2Telemetry, analysisWindow: 'full' });
    assert.equal(tier2Full.sharePct, 50);
    assert.equal(tier2Full.cachedTokens, 5000);
    assert.equal(tier2Full.totalInputTokens, 10000);
    assert.equal(tier2Full.source, 'derived_prompt_tokens_by_role_source');

    // 4. Tier 2b fallbacks (aggregated prompt_tokens_by_role_source excluding runner, summary_by_role.prefill, summary)
    const aggRoleSource = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'aggregated',
                derived: {
                    prompt_tokens_by_role_source: [
                        { role: 'worker', local_cache_tokens: 300, external_kv_tokens: 100, local_compute_tokens: 600, total_tokens: 1000 },
                        { role: 'runner', local_cache_tokens: 9999, external_kv_tokens: 0, local_compute_tokens: 0, total_tokens: 9999 },
                    ],
                },
            },
        },
        analysisWindow: 'full',
    });
    assert.equal(aggRoleSource.sharePct, 40);
    assert.equal(aggRoleSource.cachedTokens, 400);
    assert.equal(aggRoleSource.totalInputTokens, 1000);

    const pdSummaryRates = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                summary_by_role: {
                    prefill: {
                        engine_prompt_local_cache_tps: { mean: 250 },
                        engine_prompt_external_tps: { mean: 50 },
                        engine_prompt_local_compute_tps: { mean: 700 },
                    },
                    decode: {
                        engine_prompt_external_tps: { mean: 9000 },
                    },
                },
                summary: { prefix_cache_hit_percent: { mean: 95 } },
            },
        },
    });
    assert.equal(pdSummaryRates.sharePct, 30);
    assert.equal(pdSummaryRates.uncachedSharePct, 70);
    assert.equal(pdSummaryRates.source, 'server_summary_prompt_rates_prefill');

    const pdSummaryHit = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                summary_by_role: {
                    prefill: { prefix_cache_hit_percent: { mean: 42.5 } },
                },
                summary: { prefix_cache_hit_percent: { mean: 99 } },
            },
        },
    });
    assert.equal(pdSummaryHit.sharePct, 42.5);
    assert.equal(pdSummaryHit.uncachedSharePct, 57.5);
    assert.equal(pdSummaryHit.source, 'server_summary_prefix_cache_prefill');

    // 5. Tier 3 client-only fallback
    const clientOnly = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: { available: false, status: 'unavailable' },
            client_series: {
                windows: {
                    profiling: { cached_input_tokens: 2500, total_input_tokens: 10000 },
                    full: { cached_input_tokens: 3000, total_input_tokens: 15000 },
                },
            },
        },
        analysisWindow: 'profiling',
    });
    assert.equal(clientOnly.sharePct, 25);
    assert.equal(clientOnly.cachedTokens, 2500);
    assert.equal(clientOnly.totalInputTokens, 10000);
    assert.equal(clientOnly.uncachedSharePct, 75);
    assert.equal(clientOnly.source, 'client_token_flow');

    const clientTokenFlowFull = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: { available: false },
            client_series: {
                token_flow: { client_cached_tokens: 1200, sent_tokens: 4000 },
            },
        },
        analysisWindow: 'full',
    });
    assert.equal(clientTokenFlowFull.sharePct, 30);
    assert.equal(clientTokenFlowFull.cachedTokens, 1200);
    assert.equal(clientTokenFlowFull.totalInputTokens, 4000);

    // 6. Unavailable state when neither server prompt metrics nor client cached tokens are reported
    const unavailable = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: { available: false },
            client_series: { windows: { profiling: { total_input_tokens: 5000 } } },
        },
    });
    assert.deepEqual(unavailable, {
        sharePct: null,
        cachedTokens: null,
        totalInputTokens: null,
        uncachedSharePct: null,
        source: null,
    });

    // 7. Missing cached fields in prompt_tokens_by_role_source must NOT emit fake 0%
    const missingRoleCacheAgg = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'aggregated',
                derived: {
                    prompt_tokens_by_role_source: [
                        { role: 'worker', local_compute_tokens: 10000, total_tokens: 10000 },
                    ],
                },
            },
        },
    });
    assert.equal(missingRoleCacheAgg.sharePct, null);
    assert.equal(missingRoleCacheAgg.source, null);

    const missingRoleCachePd = resolveCachedInputTokenShare({
        telemetry: {
            server_telemetry: {
                available: true,
                topology_mode: 'disaggregated',
                derived: {
                    prompt_tokens_by_role_source: [
                        { role: 'prefill', local_compute_tokens: 10000, total_tokens: 10000 },
                    ],
                },
            },
        },
    });
    assert.equal(missingRoleCachePd.sharePct, null);
    assert.equal(missingRoleCachePd.source, null);

    // 8. Explicit disaggregated topology without prefill evidence must NOT fall back to combined series/summary or Decode rows
    for (const mode of ['disaggregated', 'pd', 'pd_disaggregated']) {
        const pdWithoutPrefill = resolveCachedInputTokenShare({
            telemetry: {
                server_telemetry: {
                    available: true,
                    topology_mode: mode,
                    derived: {
                        prompt_tokens_by_role_source: [
                            { role: 'decode', local_cache_tokens: 5000, external_kv_tokens: 5000, total_tokens: 10000 },
                        ],
                    },
                    summary: {
                        prefix_cache_hit_percent: { mean: 92 },
                        engine_prompt_local_cache_tps: { mean: 4000 },
                        engine_prompt_local_compute_tps: { mean: 1000 },
                    },
                    series: [
                        { elapsed_seconds: 5, engine_prompt_local_cache_tps: 4000, engine_prompt_local_compute_tps: 1000 },
                    ],
                },
            },
        });
        assert.deepEqual(pdWithoutPrefill, {
            sharePct: null,
            cachedTokens: null,
            totalInputTokens: null,
            uncachedSharePct: null,
            source: null,
        });
    }
});

test('buildHardwareTopologyModel merges homogeneous nodes, filters active NICs, classifies RDMA/TCP/Mixed, reconciles devices, and uses profile-driven labels (t161)', () => {
    // 1. 4 identical nodes with minor NIC throughput variance and differing BIOS PCI bus hex prefixes merge into ONE 4x group card;
    //    virtual/down/idle NICs (lo, cali0, ens2f1 down, eno1 0 B/s) are excluded and only active IB/RoCE NICs render.
    const makeHomogNode = (name, bus1, bus2, ibTx) => ({
        node: name,
        roles: ['worker'],
        pods: [`${name}-pod-0`],
        cpu_sockets: 2,
        cpu_model: 'AMD EPYC 9654',
        cpu_cores_per_socket: 96,
        cpu_capacity_cores: 192,
        architecture: 'amd64',
        memory_capacity_bytes: 1024 * 1024 ** 3,
        numa_nodes: 2,
        numa_memory_bytes: [512 * 1024 ** 3, 512 * 1024 ** 3],
        accelerator_model: 'XPU Pro 60',
        allocated_accelerators: 4,
        accelerator_capacity: 8,
        devices: [
            { device_id: 'card0', pci_bdf: `0000:${bus1}:00.0`, pci_domain: `0000:${bus1}`, allocated: false },
            { device_id: 'card1', pci_bdf: `0000:${bus1}:00.1`, pci_domain: `0000:${bus1}`, allocated: false },
            { device_id: 'card2', pci_bdf: `0000:${bus2}:00.0`, pci_domain: `0000:${bus2}`, allocated: false },
            { device_id: 'card3', pci_bdf: `0000:${bus2}:00.1`, pci_domain: `0000:${bus2}`, allocated: false },
            { device_id: 'card4', pci_bdf: `0000:${bus2}:00.2`, pci_domain: `0000:${bus2}`, allocated: false },
            { device_id: 'card5', pci_bdf: `0000:${bus2}:00.3`, pci_domain: `0000:${bus2}`, allocated: false },
        ],
        network_interfaces: [
            { device: 'lo', rx_bytes_per_second: { mean: 5e6 }, tx_bytes_per_second: { mean: 5e6 }, up: true },
            { device: 'cali0', rx_bytes_per_second: { mean: 2e6 }, tx_bytes_per_second: { mean: 2e6 }, up: true },
            { device: 'eno1', rx_bytes_per_second: { mean: 0 }, tx_bytes_per_second: { mean: 0 }, speed_gbps: 10, up: true },
            { device: 'ens2f1', rx_bytes_per_second: { mean: 1e8 }, tx_bytes_per_second: { mean: 1e8 }, speed_gbps: 100, up: false, operstate: 'down' },
            {
                device: 'mlx5_0',
                rdma: true,
                up: true,
                speed_gbps: 400,
                mtu_bytes: 9000,
                rdma_rx_bytes_per_second: { mean: 3e9, max: 4e9 },
                rdma_tx_bytes_per_second: { mean: ibTx, max: ibTx * 1.2 },
            },
        ],
    });

    const homogRdmaModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            run_manifest: {
                hardware_profile: { id: 'custom-xpu', display_name: 'Custom XPU', metric_group: 'XPU' },
            },
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 120.0 },
                    transport_signal: {
                        classification: 'kernel_bypass_confirmed',
                        nixl_mean_gbps: 120.0,
                        kernel_net_to_nixl_ratio: 0.03,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [
                    makeHomogNode('smc-18', '1a', '3b', 4.0e9),
                    makeHomogNode('smc-19', '1a', '3b', 4.1e9),
                    makeHomogNode('smc-20', '1c', '3d', 3.9e9),
                    makeHomogNode('smc-22', '1c', '3d', 4.2e9),
                ],
            },
        },
    );

    assert.equal(homogRdmaModel.available, true);
    assert.equal(homogRdmaModel.accelLabel, 'XPU');
    assert.equal(homogRdmaModel.transport.mode, 'rdma');
    assert.equal(homogRdmaModel.transport.shortLabel, 'RDMA');
    assert.equal(homogRdmaModel.transport.linkStyle, 'dashed');
    assert.equal(homogRdmaModel.groups.length, 1, '4 identical nodes must merge into 1 homogeneous group card');
    assert.match(homogRdmaModel.groups[0].headerTitle, /^4× Worker Nodes — smc-18, smc-19, smc-20, smc-22$/);
    assert.deepEqual(homogRdmaModel.groups[0].activeNics.map((n) => n.device), ['mlx5_0']);
    assert.deepEqual(homogRdmaModel.nodeTableNicsByNode['smc-18'], ['mlx5_0']);
    // Allocation reconciliation (4 allocated out of 6 physical devices) + Idle slot reconciliation (8 cap -> +2 idle slots)
    assert.equal(homogRdmaModel.groups[0].devices.length, 8);
    assert.equal(homogRdmaModel.groups[0].devices.filter((d) => d.allocated).length, 4);
    assert.equal(homogRdmaModel.groups[0].devices.filter((d) => !d.allocated).length, 4);
    assert.equal(homogRdmaModel.legend.hasIdleSlots, true);
    assert.equal(homogRdmaModel.legend.hasPciDomains, true);
    assert.equal(homogRdmaModel.groups[0].pciDomains[0].label, 'PCIe Root Complex 1');
    assert.equal(homogRdmaModel.groups[0].numaDomains.length, 2);
    assert.equal(homogRdmaModel.groups[0].numaDomains[0].rootComplexes[0].devices.length, 2, '0x1a RC stays intact in NUMA 0');
    assert.equal(homogRdmaModel.groups[0].numaDomains[1].rootComplexes[0].devices.length, 4, '0x3b RC stays intact in NUMA 1 without splitting bus');

    // 2. >6 identical nodes truncate with (+N more) while preserving full tooltip list
    const eightIdentical = Array.from({ length: 8 }, (_, i) => makeHomogNode(`worker-${i + 1}`, '1a', '3b', 2e9));
    const truncatedModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        { server_telemetry: { available: true, per_node: eightIdentical } },
    );
    assert.equal(truncatedModel.accelLabel, 'Accelerator');
    assert.equal(truncatedModel.groups.length, 1);
    assert.match(truncatedModel.groups[0].headerTitle, /^8× Worker Nodes — worker-1, worker-2, worker-3, worker-4, worker-5, worker-6 \(\+2 more\)$/);
    assert.match(truncatedModel.groups[0].allNodeNamesTooltip, /worker-7, worker-8/);
    assert.equal(truncatedModel.groups[0].pciDomains[0].label, 'PCIe Root Complex 1 (Bus 0x1a)');

    // 3. Heterogeneous Prefill vs Decode nodes render 2 separate group cards + TCP fallback classification
    const heteroTcpModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 12.0 },
                    transport_signal: {
                        classification: 'tcp_fallback_suspected',
                        nixl_mean_gbps: 12.0,
                        kernel_net_to_nixl_ratio: 0.96,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [
                    {
                        node: 'prefill-0',
                        roles: ['prefill'],
                        allocated_accelerators: 4,
                        accelerator_capacity: 4,
                        accelerator_model: 'Accel-P',
                        network_interfaces: [
                            { device: 'eth0', rx_bytes_per_second: { mean: 1.5e9 }, tx_bytes_per_second: { mean: 1.2e9 }, speed_gbps: 25, up: true },
                            { device: 'eno2', rx_bytes_per_second: { mean: 100 }, tx_bytes_per_second: { mean: 100 }, speed_gbps: 1, up: true },
                        ],
                    },
                    {
                        node: 'decode-0',
                        roles: ['decode'],
                        allocated_accelerators: 2,
                        accelerator_capacity: 4,
                        accelerator_model: 'Accel-D',
                        network_interfaces: [
                            { device: 'eth0', rx_bytes_per_second: { mean: 1.4e9 }, tx_bytes_per_second: { mean: 1.1e9 }, speed_gbps: 25, up: true },
                        ],
                    },
                ],
            },
        },
    );
    assert.equal(heteroTcpModel.groups.length, 2);
    assert.equal(heteroTcpModel.groups[0].roleText, 'Prefill');
    assert.equal(heteroTcpModel.groups[1].roleText, 'Decode');
    assert.equal(heteroTcpModel.transport.mode, 'tcp');
    assert.equal(heteroTcpModel.transport.shortLabel, 'TCP');
    assert.equal(heteroTcpModel.transport.linkStyle, 'solid');
    assert.match(heteroTcpModel.fabricTitle, /TCP \/ Ethernet Data Plane/);
    assert.deepEqual(heteroTcpModel.groups[0].activeNics.map((n) => n.device), ['eth0']);

    // 4. Mixed transport classification (kernelRatio between 0.35 and 0.80)
    const mixedModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 40.0 },
                    transport_signal: {
                        classification: 'inconclusive',
                        nixl_mean_gbps: 40.0,
                        kernel_net_to_nixl_ratio: 0.55,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [{ node: 'node-m', roles: ['worker'], allocated_accelerators: 2 }],
            },
        },
    );
    assert.equal(mixedModel.transport.mode, 'mixed');
    assert.equal(mixedModel.transport.shortLabel, 'Mixed');
    assert.match(mixedModel.transport.label, /Mixed RDMA \+ TCP/);

    // 5. RDMA kernel-bypass high-speed NIC fallback (0 B/s kernel counters on 400GbE NIC, 10GbE mgmt excluded) + synthetic fallback
    const bypassFallbackModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 180.0 },
                    transport_signal: {
                        classification: 'kernel_bypass_confirmed',
                        nixl_mean_gbps: 180.0,
                        kernel_net_to_nixl_ratio: 0.01,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [
                    {
                        node: 'roce-node-1',
                        roles: ['worker'],
                        allocated_accelerators: 8,
                        network_interfaces: [
                            { device: 'eno1', rx_bytes_per_second: { mean: 2e6 }, tx_bytes_per_second: { mean: 2e6 }, speed_gbps: 10, up: true },
                            { device: 'ens3f0', rx_bytes_per_second: { mean: 0 }, tx_bytes_per_second: { mean: 0 }, speed_gbps: 400, mtu_bytes: 9000, up: true },
                        ],
                    },
                    {
                        node: 'no-nic-node-2',
                        roles: ['worker'],
                        allocated_accelerators: 4,
                        network_interfaces: [
                            { device: 'eno1', rx_bytes_per_second: { mean: 0 }, tx_bytes_per_second: { mean: 0 }, speed_gbps: 1, up: true },
                        ],
                    },
                ],
            },
        },
    );
    assert.equal(bypassFallbackModel.groups.length, 2);
    const roceGroup = bypassFallbackModel.groups.find((g) => g.nodeNames.includes('roce-node-1'));
    const noNicGroup = bypassFallbackModel.groups.find((g) => g.nodeNames.includes('no-nic-node-2'));
    assert.deepEqual(roceGroup.activeNics.map((n) => n.device), ['ens3f0']);
    assert.equal(roceGroup.activeNics[0].bypassInferred, true);
    assert.equal(roceGroup.activeNics[0].transportTag, 'RDMA');
    assert.equal(noNicGroup.activeNics.length, 1);
    assert.equal(noNicGroup.activeNics[0].synthetic, true);
    assert.equal(noNicGroup.activeNics[0].device, 'Active Data Plane Interface');
    assert.equal(noNicGroup.activeNics[0].observedGbps, 90);

    // 6. Multi-NIC homogeneous averaging matches by NIC identity (never positional index) when throughput rank swaps across nodes
    const multiNicModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 100.0 },
                    transport_signal: {
                        classification: 'kernel_bypass_confirmed',
                        nixl_mean_gbps: 100.0,
                        kernel_net_to_nixl_ratio: 0.02,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [
                    {
                        node: 'n-swap-1',
                        roles: ['worker'],
                        allocated_accelerators: 2,
                        network_interfaces: [
                            // mlx5_0 = 80 Gb/s (10e9 B/s), mlx5_1 = 8 Gb/s (1e9 B/s)
                            { device: 'mlx5_0', rdma: true, up: true, speed_gbps: 400, rdma_rx_bytes_per_second: { mean: 10e9 }, rdma_tx_bytes_per_second: { mean: 0 } },
                            { device: 'mlx5_1', rdma: true, up: true, speed_gbps: 400, rdma_rx_bytes_per_second: { mean: 1e9 }, rdma_tx_bytes_per_second: { mean: 0 } },
                        ],
                    },
                    {
                        node: 'n-swap-2',
                        roles: ['worker'],
                        allocated_accelerators: 2,
                        network_interfaces: [
                            // mlx5_0 = 16 Gb/s (2e9 B/s), mlx5_1 = 160 Gb/s (20e9 B/s) -> positional rank swaps!
                            { device: 'mlx5_0', rdma: true, up: true, speed_gbps: 400, rdma_rx_bytes_per_second: { mean: 2e9 }, rdma_tx_bytes_per_second: { mean: 0 } },
                            { device: 'mlx5_1', rdma: true, up: true, speed_gbps: 400, rdma_rx_bytes_per_second: { mean: 20e9 }, rdma_tx_bytes_per_second: { mean: 0 } },
                        ],
                    },
                ],
            },
        },
    );
    assert.equal(multiNicModel.groups.length, 1);
    const mlx50 = multiNicModel.groups[0].activeNics.find((n) => n.device === 'mlx5_0');
    const mlx51 = multiNicModel.groups[0].activeNics.find((n) => n.device === 'mlx5_1');
    assert.equal(mlx50.observedGbps, 48); // mean(80, 16) = 48 Gb/s
    assert.equal(mlx51.observedGbps, 84); // mean(8, 160) = 84 Gb/s
    assert.deepEqual(multiNicModel.groups[0].activeNics.map((n) => n.device), ['mlx5_1', 'mlx5_0']);

    // 7. Plain aggregated TCP deployment without forensics.nixl_bandwidth AND inconclusive with kernelRatio=null both resolve to mode='tcp'
    const plainTcpModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            server_telemetry: {
                available: true,
                topology_mode: 'aggregated',
                per_node: [
                    {
                        node: 'agg-node-1',
                        roles: ['worker'],
                        allocated_accelerators: 4,
                        network_interfaces: [
                            { device: 'eth0', rx_bytes_per_second: { mean: 5e8 }, tx_bytes_per_second: { mean: 4e8 }, up: true },
                        ],
                    },
                ],
            },
        },
    );
    assert.equal(plainTcpModel.transport.mode, 'tcp');
    assert.equal(plainTcpModel.transport.shortLabel, 'TCP');
    assert.equal(plainTcpModel.transport.label, 'TCP / Ethernet');

    const inconclusiveNullRatioModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 25.0 },
                    transport_signal: {
                        classification: 'inconclusive',
                        nixl_mean_gbps: 25.0,
                        kernel_net_to_nixl_ratio: null,
                    },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [{ node: 'node-null-ratio', roles: ['worker'], allocated_accelerators: 2 }],
            },
        },
    );
    assert.equal(inconclusiveNullRatioModel.transport.mode, 'tcp');
    assert.equal(inconclusiveNullRatioModel.transport.shortLabel, 'TCP');
});

test('buildHardwareTopologyModel v2 derives NUMA domains, clusters 4 PCIe RCs on smc-18..22, merges mlx5 vs ens*np0, and co-locates Rule A/B NICs (t166)', () => {
    const smcBuses = ['2b', '2f', '3c', '40', 'ac', 'b0', 'bd', 'c1'];
    const makeSmcDevices = () => smcBuses.map((bus, idx) => ({
        device_id: `card${idx}`,
        pci_bdf: `0000:${bus}:00.0`,
        pci_domain: `0000:${bus}`,
        pci_link_gen: 5,
        pci_lanes: 8,
        allocated: true,
        model: 'XPU B60',
    }));

    const smc18 = {
        node: 'smc-18',
        roles: ['worker'],
        cpu_logical_threads: 224,
        architecture: 'amd64',
        memory_capacity_bytes: 1024 * 1024 ** 3,
        accelerator_model: 'XPU B60',
        allocated_accelerators: 8,
        accelerator_capacity: 8,
        devices: makeSmcDevices(),
        network_interfaces: [
            { device: 'enp3s0f0np0', pci_bdf: '0000:03:00.0', speed_gbps: 1, mtu_bytes: 1500, up: true, rx_bytes_per_second: { mean: 1e5 }, tx_bytes_per_second: { mean: 1e5 } },
            { device: 'enp3s0f1np1', pci_bdf: '0000:03:00.1', speed_gbps: 10, mtu_bytes: 1500, up: true, rx_bytes_per_second: { mean: 5e6 }, tx_bytes_per_second: { mean: 5e6 } },
            { device: 'mlx5_0', ib_device: 'mlx5_0', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400 },
            { device: 'mlx5_1', ib_device: 'mlx5_1', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400 },
            { device: 'mlx5_2', ib_device: 'mlx5_2', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400 },
            { device: 'mlx5_3', ib_device: 'mlx5_3', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400 },
        ],
    };

    const makePairedSmc = (nodeName, mtu) => ({
        node: nodeName,
        roles: ['worker'],
        cpu_logical_threads: 224,
        architecture: 'amd64',
        memory_capacity_bytes: 1024 * 1024 ** 3,
        accelerator_model: 'XPU B60',
        allocated_accelerators: 8,
        accelerator_capacity: 8,
        devices: makeSmcDevices(),
        network_interfaces: [
            { device: 'enp3s0f0np0', pci_bdf: '0000:03:00.0', speed_gbps: 1, mtu_bytes: 1500, up: true, rx_bytes_per_second: { mean: 1e5 }, tx_bytes_per_second: { mean: 1e5 } },
            { device: 'enp3s0f1np1', pci_bdf: '0000:03:00.1', speed_gbps: 10, mtu_bytes: 1500, up: true, rx_bytes_per_second: { mean: 4e6 }, tx_bytes_per_second: { mean: 4e6 } },
            { device: 'ens1006np0', ib_device: 'mlx5_0', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400, mtu_bytes: mtu },
            { device: 'ens2005np0', ib_device: 'mlx5_1', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400, mtu_bytes: mtu },
            { device: 'ens3007np0', ib_device: 'mlx5_2', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400, mtu_bytes: mtu },
            { device: 'ens5008np0', ib_device: 'mlx5_3', hca_type: 'MT4129', rdma: true, up: true, speed_gbps: 400, mtu_bytes: mtu },
        ],
    });

    const smcModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            run_manifest: {
                target: { cluster_name: 'cluster-alpha', namespace: 'llm-d-sim', topology_mode: 'aggregated' },
                hardware_profile: { id: 'xpu', display_name: 'XPU', metric_group: 'XPU' },
            },
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 210.0 },
                    transport_signal: {
                        classification: 'kernel_bypass_confirmed',
                        nixl_mean_gbps: 210.0,
                        kernel_net_to_nixl_ratio: 0.01,
                    },
                },
            },
            server_telemetry: {
                available: true,
                topology_mode: 'aggregated',
                per_pod: [
                    { pod: 'epp-gateway-0', role: 'epp', node: 'router-node-0' },
                    { pod: 'worker-0', role: 'worker', node: 'smc-18', allocated_accelerators: 8 },
                ],
                per_node: [
                    smc18,
                    makePairedSmc('smc-19', 9000),
                    makePairedSmc('smc-20', 9000),
                    makePairedSmc('smc-22', 1500),
                ],
            },
        },
    );

    assert.equal(smcModel.available, true);
    assert.equal(smcModel.controlPlane.title, 'router-node-0 — Control / Routing Plane');
    assert.match(smcModel.controlPlane.subtitle, /EPP \/ Gateway \(1 pod\)/);
    assert.equal(smcModel.groups.length, 1, 'smc-18 (mlx5_*) and smc-19/20/22 (ens*np0 + MTU 1500/9000) must merge into 1 homogeneous group');
    const group = smcModel.groups[0];
    assert.match(group.headerTitle, /^4× Worker Nodes — smc-18, smc-19, smc-20, smc-22$/);
    assert.equal(group.numaNodes, 2);
    assert.equal(group.numaDomains.length, 2);
    assert.equal(group.numaDomains[0].dimmLabel, 'DIMM NUMA 0 (~512 GiB)');
    assert.equal(group.numaDomains[1].dimmLabel, 'DIMM NUMA 1 (~512 GiB)');
    assert.equal(group.numaDomains[0].cpuSubtitle, '112 vCPU · NUMA 0');
    assert.equal(group.numaDomains[1].cpuSubtitle, '112 vCPU · NUMA 1');

    const rcs = [...group.numaDomains[0].rootComplexes, ...group.numaDomains[1].rootComplexes];
    assert.equal(rcs.length, 4);
    assert.equal(rcs[0].label, 'PCIe Root Complex 1 (Bus 0x2b–0x2f)');
    assert.equal(rcs[1].label, 'PCIe Root Complex 2 (Bus 0x3c–0x40)');
    assert.equal(rcs[2].label, 'PCIe Root Complex 3 (Bus 0xac–0xb0)');
    assert.equal(rcs[3].label, 'PCIe Root Complex 4 (Bus 0xbd–0xc1)');
    assert.equal(rcs[0].switchLabel, 'PCIe Gen5 Switch (×16)');
    assert.equal(rcs[0].switchTooltip, 'PCIe Gen5 Switch (×16 upstream · ×8 per endpoint)');
    assert.equal(rcs[0].upstreamLanes, 16);
    assert.equal(rcs[0].pciLanes, 8);
    assert.equal(rcs[0].devices[0].pciLanes, 8);
    assert.equal(group.pciDomains[0].switchLabel, 'PCIe Gen5 Switch (×16)');
    assert.equal(group.pciDomains[0].switchTooltip, 'PCIe Gen5 Switch (×16 upstream · ×8 per endpoint)');
    assert.equal(group.pciDomains[0].upstreamLanes, 16);
    assert.deepEqual(rcs.map((rc) => rc.activeNics.map((n) => n.displayDevice)), [
        ['mlx5_0'],
        ['mlx5_1'],
        ['mlx5_2'],
        ['mlx5_3'],
    ]);
    assert.equal(rcs[0].activeNics[0].mtuLabel, 'MTU 1,500/9,000');
    assert.equal(rcs[0].activeNics[0].placementInferred, true);
    assert.deepEqual(smcModel.nodeTableNicsByNode['smc-18'], ['mlx5_0', 'mlx5_1', 'mlx5_2', 'mlx5_3']);
    assert.match(smcModel.fabricMeta, /400GbE · MTU 1,500\/9,000 · 16 active NICs across 4 nodes/);

    // Rule A (explicit BDF locality) vs Rule B (K=2 across R=4) + tight-stride dual switch + 0-device NIC-only node
    const localityModel = buildHardwareTopologyModel(
        { endpoint_mode: 'deployment' },
        {
            forensics: {
                nixl_bandwidth: {
                    available: true,
                    bw_unit: 'Gb/s',
                    summary: { agg_bw_mean_gbps: 80.0 },
                    transport_signal: { classification: 'kernel_bypass_confirmed', nixl_mean_gbps: 80.0, kernel_net_to_nixl_ratio: 0.01 },
                },
            },
            server_telemetry: {
                available: true,
                per_node: [
                    {
                        node: 'rule-a-node',
                        roles: ['prefill'],
                        numa_nodes: 2,
                        devices: [
                            { device_id: '0', pci_bdf: '0000:10:00.0', allocated: true },
                            { device_id: '1', pci_bdf: '0000:11:00.0', allocated: true },
                            { device_id: '2', pci_bdf: '0000:18:00.0', allocated: true },
                            { device_id: '3', pci_bdf: '0000:19:00.0', allocated: true },
                        ],
                        network_interfaces: [
                            { device: 'nic-hi', pci_bdf: '0000:19:00.1', rdma: true, up: true, speed_gbps: 400 },
                            { device: 'nic-lo', pci_bdf: '0000:10:00.1', rdma: true, up: true, speed_gbps: 400 },
                        ],
                    },
                    {
                        node: 'rule-b-k2-r4',
                        roles: ['decode'],
                        devices: smcBuses.map((bus, idx) => ({
                            device_id: `d${idx}`,
                            pci_bdf: `0000:${bus}:00.0`,
                            allocated: true,
                        })),
                        network_interfaces: [
                            { device: 'mlx5_0', rdma: true, up: true, speed_gbps: 400 },
                            { device: 'mlx5_1', rdma: true, up: true, speed_gbps: 400 },
                        ],
                    },
                    {
                        node: 'nic-only-node',
                        roles: ['worker'],
                        allocated_accelerators: 0,
                        accelerator_capacity: 0,
                        network_interfaces: [
                            { device: 'mlx5_io', rdma: true, up: true, speed_gbps: 200 },
                        ],
                    },
                ],
            },
        },
    );

    const ruleAGroup = localityModel.groups.find((g) => g.nodeNames.includes('rule-a-node'));
    assert.equal(ruleAGroup.numaDomains[0].rootComplexes[0].label, 'PCIe Root Complex 1 (Bus 0x10–0x11)');
    assert.equal(ruleAGroup.numaDomains[1].rootComplexes[0].label, 'PCIe Root Complex 2 (Bus 0x18–0x19)');
    assert.equal(ruleAGroup.numaDomains[0].rootComplexes[0].activeNics[0].device, 'nic-lo');
    assert.equal(ruleAGroup.numaDomains[0].rootComplexes[0].activeNics[0].placementInferred, false);
    assert.equal(ruleAGroup.numaDomains[1].rootComplexes[0].activeNics[0].device, 'nic-hi');
    assert.equal(ruleAGroup.numaDomains[1].rootComplexes[0].activeNics[0].placementInferred, false);

    const ruleBGroup = localityModel.groups.find((g) => g.nodeNames.includes('rule-b-k2-r4'));
    assert.equal(ruleBGroup.numaDomains[0].rootComplexes[0].activeNics[0].device, 'mlx5_0');
    assert.equal(ruleBGroup.numaDomains[1].rootComplexes[0].activeNics[0].device, 'mlx5_1');
    assert.equal(ruleBGroup.numaDomains[0].rootComplexes[0].activeNics[0].placementInferred, true);

    const ioGroup = localityModel.groups.find((g) => g.nodeNames.includes('nic-only-node'));
    assert.equal(ioGroup.numaDomains[0].rootComplexes.length, 1);
    assert.equal(ioGroup.numaDomains[0].rootComplexes[0].activeNics[0].device, 'mlx5_io');
});

test('buildHardwareTopologyModel derives switch upstream lanes across bifurcated, wide, single-endpoint, and high-speed NIC cases (t176)', () => {
    const buildSingleNodeRcs = (devices, networkInterfaces = []) => {
        const model = buildHardwareTopologyModel(
            { endpoint_mode: 'deployment' },
            {
                server_telemetry: {
                    available: true,
                    per_node: [
                        {
                            node: 'topo-node',
                            roles: ['worker'],
                            numa_nodes: 1,
                            devices,
                            network_interfaces: networkInterfaces,
                        },
                    ],
                },
            },
        );
        return model.groups[0].numaDomains[0].rootComplexes;
    };

    // 2x x4 devices -> rounds up to x8 upstream, preserves x4 per endpoint in tooltip
    const x4Pair = buildSingleNodeRcs([
        { device_id: '0', pci_bdf: '0000:10:00.0', pci_link_gen: 5, pci_lanes: 4, allocated: true },
        { device_id: '1', pci_bdf: '0000:11:00.0', pci_link_gen: 5, pci_lanes: 4, allocated: true },
    ]);
    assert.equal(x4Pair[0].upstreamLanes, 8);
    assert.equal(x4Pair[0].pciLanes, 4);
    assert.equal(x4Pair[0].switchLabel, 'PCIe Gen5 Switch (×8)');
    assert.equal(x4Pair[0].switchTooltip, 'PCIe Gen5 Switch (×8 upstream · ×4 per endpoint)');

    // 2x x16 devices -> caps at x16 upstream, tooltip matches switchLabel
    const x16Pair = buildSingleNodeRcs([
        { device_id: '0', pci_bdf: '0000:20:00.0', pci_link_gen: 5, pci_lanes: 16, allocated: true },
        { device_id: '1', pci_bdf: '0000:21:00.0', pci_link_gen: 5, pci_lanes: 16, allocated: true },
    ]);
    assert.equal(x16Pair[0].upstreamLanes, 16);
    assert.equal(x16Pair[0].switchLabel, 'PCIe Gen5 Switch (×16)');
    assert.equal(x16Pair[0].switchTooltip, 'PCIe Gen5 Switch (×16)');

    // Single x8 endpoint (with no co-located NIC on that RC) -> keeps Upstream Link label and x8 width
    const singleX8 = buildSingleNodeRcs(
        [
            { device_id: '0', pci_bdf: '0000:30:00.0', pci_link_gen: 5, pci_lanes: 8, allocated: true },
            { device_id: '1', pci_bdf: '0000:60:00.0', pci_link_gen: 5, pci_lanes: 16, allocated: true },
        ],
        [
            { device: 'mlx5_0', pci_bdf: '0000:60:00.1', rdma: true, up: true, speed_gbps: 400 },
        ],
    );
    assert.equal(singleX8[0].upstreamLanes, 8);
    assert.equal(singleX8[0].switchLabel, 'PCIe Gen5 ×8 Upstream Link');
    assert.equal(singleX8[0].switchTooltip, 'PCIe Gen5 ×8 Upstream Link');

    // High-speed NIC (>= 200GbE) lifts upstream width to x16 even if device pci_lanes omitted
    const highSpeedNic = buildSingleNodeRcs(
        [
            { device_id: '0', pci_bdf: '0000:40:00.0', pci_link_gen: 5, allocated: true },
        ],
        [
            { device: 'mlx5_0', pci_bdf: '0000:40:00.1', rdma: true, up: true, speed_gbps: 200 },
        ],
    );
    assert.equal(highSpeedNic[0].upstreamLanes, 16);
    assert.equal(highSpeedNic[0].switchLabel, 'PCIe Gen5 Switch (×16)');
    assert.equal(highSpeedNic[0].switchTooltip, 'PCIe Gen5 Switch (×16)');

    // > 16 single endpoint (e.g. x32) -> preserved in both single and multi-child switch bars
    const singleWide = buildSingleNodeRcs(
        [
            { device_id: '0', pci_bdf: '0000:50:00.0', pci_link_gen: 5, pci_lanes: 32, allocated: true },
            { device_id: '1', pci_bdf: '0000:70:00.0', pci_link_gen: 5, pci_lanes: 16, allocated: true },
        ],
        [
            { device: 'mlx5_0', pci_bdf: '0000:70:00.1', rdma: true, up: true, speed_gbps: 400 },
        ],
    );
    assert.equal(singleWide[0].upstreamLanes, 32);
    assert.equal(singleWide[0].switchLabel, 'PCIe Gen5 ×32 Upstream Link');

    const multiWithWide = buildSingleNodeRcs(
        [
            { device_id: '0', pci_bdf: '0000:50:00.0', pci_link_gen: 5, pci_lanes: 32, allocated: true },
        ],
        [
            { device: 'mlx5_0', pci_bdf: '0000:50:00.1', rdma: true, up: true, speed_gbps: 400 },
        ],
    );
    assert.equal(multiWithWide[0].upstreamLanes, 32);
    assert.equal(multiWithWide[0].switchLabel, 'PCIe Gen5 Switch (×32)');
});

test('buildRecordedFlowData preserves distinct per-pod cache hit, KV, throughput, and queue in Summary mode (t162)', () => {
    const serverTelemetry = {
        available: true,
        status: 'available',
        topology_mode: 'disaggregated',
        namespace: 'llm-d-sim',
        router: { request_rate_rps: { mean: 10.0 }, inflight_requests: { mean: 8 } },
        summary: { request_rate_rps: { mean: 10.0 }, output_token_rate_tps: { mean: 1330.0 } },
        per_pod: [
            {
                pod: 'prefill-0',
                role: 'prefill',
                request_rate_rps: { mean: 3.5 },
                failed_request_rate_rps: { mean: 0.1 },
                input_token_rate_tps: { mean: 1400 },
                output_token_rate_tps: { mean: 20 },
                waiting_requests: { mean: 2 },
                kv_cache_usage_percent: { mean: 60 },
                prefix_cache_hit_percent: { mean: 82 },
                external_prefix_cache_hit_percent: { mean: 24 },
            },
            {
                pod: 'prefill-1',
                role: 'prefill',
                request_rate_rps: { mean: 1.5 },
                failed_request_rate_rps: { mean: 0.0 },
                input_token_rate_tps: { mean: 600 },
                output_token_rate_tps: { mean: 10 },
                waiting_requests: { mean: 0 },
                kv_cache_usage_percent: { mean: 30 },
                prefix_cache_hit_percent: { mean: 31 },
                external_prefix_cache_hit_percent: { mean: 6 },
            },
            {
                pod: 'decode-0',
                role: 'decode',
                request_rate_rps: { mean: 3.0 },
                failed_request_rate_rps: { mean: 0.2 },
                input_token_rate_tps: { mean: 150 },
                output_token_rate_tps: { mean: 900 },
                waiting_requests: { mean: 4 },
                kv_cache_usage_percent: { mean: 70 },
                prefix_cache_hit_percent: { mean: 64 },
                external_prefix_cache_hit_percent: { mean: 45 },
            },
            {
                pod: 'decode-1',
                role: 'decode',
                request_rate_rps: { mean: 2.0 },
                failed_request_rate_rps: { mean: 0.0 },
                input_token_rate_tps: { mean: 100 },
                output_token_rate_tps: { mean: 400 },
                waiting_requests: { mean: 1 },
                kv_cache_usage_percent: { mean: 35 },
                prefix_cache_hit_percent: { mean: 19 },
                external_prefix_cache_hit_percent: { mean: 12 },
            },
        ],
    };

    const flow = buildRecordedFlowData(serverTelemetry);
    assert.ok(flow);
    const prefill = flow.components.find((c) => c.role === 'prefill');
    const decode = flow.components.find((c) => c.role === 'decode');
    assert.equal(prefill.instances.length, 2);
    assert.equal(decode.instances.length, 2);

    const [p0, p1] = prefill.instances;
    assert.equal(p0.name, 'prefill-0');
    assert.equal(p0.prefix_cache_hit_rate, 82);
    assert.equal(p0.external_prefix_cache_hit_rate, 24);
    assert.equal(p0.kv_cache_usage_perc, 60);
    assert.equal(p0.request_rate, 3.5);
    assert.equal(p0.failed_request_rate, 0.1);
    assert.equal(p0.input_token_rate, 1400);
    assert.equal(p0.output_token_rate, 20);
    assert.equal(p0.queue_length, 2);

    assert.equal(p1.name, 'prefill-1');
    assert.equal(p1.prefix_cache_hit_rate, 31);
    assert.equal(p1.external_prefix_cache_hit_rate, 6);
    assert.equal(p1.kv_cache_usage_perc, 30);
    assert.equal(p1.request_rate, 1.5);
    assert.equal(p1.failed_request_rate, 0);
    assert.equal(p1.input_token_rate, 600);
    assert.equal(p1.output_token_rate, 10);
    assert.equal(p1.queue_length, 0);

    const [d0, d1] = decode.instances;
    assert.equal(d0.prefix_cache_hit_rate, 64);
    assert.equal(d0.external_prefix_cache_hit_rate, 45);
    assert.equal(d0.kv_cache_usage_perc, 70);
    assert.equal(d1.prefix_cache_hit_rate, 19);
    assert.equal(d1.external_prefix_cache_hit_rate, 12);
    assert.equal(d1.kv_cache_usage_perc, 35);

    // flow_components path enriches missing per-pod fields from per_pod without flattening
    const flowFromComponents = buildRecordedFlowData({
        ...serverTelemetry,
        flow_components: [
            {
                role: 'prefill',
                label: 'Prefill',
                present: true,
                prefix_cache_hit_rate: 56.5,
                instances: [
                    { name: 'prefill-0', request_rate: 3.5 },
                    { name: 'prefill-1', request_rate: 1.5, prefix_cache_hit_percent: 31 },
                ],
            },
        ],
    });
    const fcPrefill = flowFromComponents.components.find((c) => c.role === 'prefill');
    assert.equal(fcPrefill.instances[0].prefix_cache_hit_rate, 82);
    assert.equal(fcPrefill.instances[0].external_prefix_cache_hit_rate, 24);
    assert.equal(fcPrefill.instances[1].prefix_cache_hit_rate, 31);
    assert.equal(fcPrefill.instances[1].external_prefix_cache_hit_rate, 6);
});

test('buildRecordedFlowFrames uses per_pod_series by timestamp and index fallback for distinct per-pod metrics (t162)', () => {
    const frames = buildRecordedFlowFrames({
        client_series: {
            origin_epoch: 1764342000,
            bucket_seconds: 5,
            buckets: [
                { mid_seconds: 0, arrived_rps: 5, throughput_rps: 5, output_tok_per_s: 1200, in_flight_concurrency: 6 },
                { mid_seconds: 5, arrived_rps: 8, throughput_rps: 7, output_tok_per_s: 1600, in_flight_concurrency: 10 },
            ],
        },
        server_telemetry: {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            step_seconds: 5,
            router: { request_rate_rps: { mean: 6 } },
            per_pod: [
                {
                    pod: 'prefill-0',
                    role: 'prefill',
                    request_rate_rps: { mean: 3.5 },
                    prefix_cache_hit_percent: { mean: 82 },
                    external_prefix_cache_hit_percent: { mean: 24 },
                    kv_cache_usage_percent: { mean: 60 },
                },
                {
                    pod: 'prefill-1',
                    role: 'prefill',
                    request_rate_rps: { mean: 1.5 },
                    prefix_cache_hit_percent: { mean: 31 },
                    external_prefix_cache_hit_percent: { mean: 6 },
                    kv_cache_usage_percent: { mean: 30 },
                },
                {
                    pod: 'decode-0',
                    role: 'decode',
                    request_rate_rps: { mean: 3.0 },
                    prefix_cache_hit_percent: { mean: 64 },
                    external_prefix_cache_hit_percent: { mean: 45 },
                    kv_cache_usage_percent: { mean: 70 },
                },
                {
                    pod: 'decode-1',
                    role: 'decode',
                    request_rate_rps: { mean: 2.0 },
                    prefix_cache_hit_percent: { mean: 19 },
                    external_prefix_cache_hit_percent: { mean: 12 },
                    kv_cache_usage_percent: { mean: 35 },
                },
            ],
            series: [
                { timestamp: '2026-11-28T15:00:00Z', request_rate_rps: 5, output_token_rate_tps: 1200, running_requests: 6 },
                { timestamp: '2026-11-28T15:00:05Z', request_rate_rps: 7, output_token_rate_tps: 1600, running_requests: 10 },
            ],
            role_series: [
                { timestamp: '2026-11-28T15:00:00Z', prefill_request_rate_rps: 5, decode_request_rate_rps: 5, decode_kv_cache_usage_percent: 50 },
                { timestamp: '2026-11-28T15:00:05Z', prefill_request_rate_rps: 7, decode_request_rate_rps: 7 },
            ],
            per_pod_series: [
                {
                    // Normalized ISO +00:00 matches Z
                    timestamp: '2026-11-28T15:00:00+00:00',
                    pods: {
                        'prefill-0': {
                            request_rate_rps: 4.1,
                            failed_request_rate_rps: 0.2,
                            input_token_rate_tps: 1500,
                            output_token_rate_tps: 25,
                            waiting_requests: 3,
                            kv_cache_usage_percent: 68,
                            prefix_cache_hit_percent: 88,
                            external_prefix_cache_hit_percent: 29,
                        },
                        'prefill-1': {
                            request_rate_rps: 0.9,
                            failed_request_rate_rps: 0.0,
                            input_token_rate_tps: 400,
                            output_token_rate_tps: 8,
                            waiting_requests: 0,
                            kv_cache_usage_percent: 22,
                            prefix_cache_hit_percent: 18,
                            external_prefix_cache_hit_percent: 4,
                        },
                        'decode-0': {
                            request_rate_rps: 3.8,
                            failed_request_rate_rps: 0.1,
                            input_token_rate_tps: 180,
                            output_token_rate_tps: 1000,
                            waiting_requests: 5,
                            kv_cache_usage_percent: 76,
                            prefix_cache_hit_percent: 71,
                            external_prefix_cache_hit_percent: 52,
                        },
                        'decode-1': {
                            request_rate_rps: 1.2,
                            failed_request_rate_rps: 0.0,
                            input_token_rate_tps: 60,
                            output_token_rate_tps: 200,
                            waiting_requests: 1,
                            kv_cache_usage_percent: 24,
                            prefix_cache_hit_percent: 14,
                            external_prefix_cache_hit_percent: 9,
                        },
                    },
                },
                {
                    timestamp: '2026-11-28T15:00:05Z',
                    pods: {
                        'prefill-0': { prefix_cache_hit_percent: 75, external_prefix_cache_hit_percent: 20, kv_cache_usage_percent: 55 },
                        'prefill-1': { prefix_cache_hit_percent: 35, external_prefix_cache_hit_percent: 10, kv_cache_usage_percent: 25 },
                        'decode-0': { prefix_cache_hit_percent: 60, external_prefix_cache_hit_percent: 40, kv_cache_usage_percent: 80 },
                        'decode-1': { prefix_cache_hit_percent: 20, external_prefix_cache_hit_percent: 10, kv_cache_usage_percent: 40 },
                    },
                },
            ],
        },
    });

    assert.equal(frames.length, 2);
    const f0Prefill = frames[0].flowData.components.find((c) => c.role === 'prefill');
    const f0Decode = frames[0].flowData.components.find((c) => c.role === 'decode');

    assert.equal(f0Prefill.instances[0].prefix_cache_hit_rate, 88);
    assert.equal(f0Prefill.instances[0].external_prefix_cache_hit_rate, 29);
    assert.equal(f0Prefill.instances[0].kv_cache_usage_perc, 68);
    assert.equal(f0Prefill.instances[0].request_rate, 4.1);
    assert.equal(f0Prefill.instances[0].failed_request_rate, 0.2);
    assert.equal(f0Prefill.instances[0].input_token_rate, 1500);
    assert.equal(f0Prefill.instances[0].output_token_rate, 25);
    assert.equal(f0Prefill.instances[0].queue_length, 3);

    assert.equal(f0Prefill.instances[1].prefix_cache_hit_rate, 18);
    assert.equal(f0Prefill.instances[1].external_prefix_cache_hit_rate, 4);
    assert.equal(f0Prefill.instances[1].kv_cache_usage_perc, 22);
    assert.equal(f0Prefill.instances[1].request_rate, 0.9);
    assert.equal(f0Prefill.instances[1].queue_length, 0);
    // Component-level mean from instances when rolePt omits prefix/ext/kv
    assert.equal(f0Prefill.prefix_cache_hit_rate, 53);
    assert.equal(f0Prefill.external_prefix_cache_hit_rate, 16.5);
    assert.equal(f0Prefill.kv_cache_usage_perc, 45);

    // rolePt overrides component-level when finite
    assert.equal(f0Decode.kv_cache_usage_perc, 50);
    assert.equal(f0Decode.instances[0].prefix_cache_hit_rate, 71);
    assert.equal(f0Decode.instances[0].external_prefix_cache_hit_rate, 52);
    assert.equal(f0Decode.instances[1].prefix_cache_hit_rate, 14);
    assert.equal(f0Decode.instances[1].external_prefix_cache_hit_rate, 9);

    // Frame 1: podPt supplies cache/kv, omits throughput -> falls back to share-weighted distribution
    const f1Prefill = frames[1].flowData.components.find((c) => c.role === 'prefill');
    assert.equal(f1Prefill.instances[0].prefix_cache_hit_rate, 75);
    assert.equal(f1Prefill.instances[1].prefix_cache_hit_rate, 35);
    assert.ok(Math.abs(f1Prefill.instances[0].request_rate - 7 * (3.5 / 5.0)) < 1e-9);
    assert.ok(Math.abs(f1Prefill.instances[1].request_rate - 7 * (1.5 / 5.0)) < 1e-9);

    // Index fallback when timestamps are absent and lengths match
    const indexFallbackFrames = buildRecordedFlowFrames({
        server_telemetry: {
            available: true,
            topology_mode: 'aggregated',
            step_seconds: 5,
            per_pod: [
                { pod: 'worker-0', role: 'worker', request_rate_rps: { mean: 2 }, prefix_cache_hit_percent: { mean: 80 } },
                { pod: 'worker-1', role: 'worker', request_rate_rps: { mean: 2 }, prefix_cache_hit_percent: { mean: 20 } },
            ],
            series: [
                { elapsed_seconds: 0, request_rate_rps: 4 },
                { elapsed_seconds: 5, request_rate_rps: 6 },
            ],
            per_pod_series: [
                { pods: { 'worker-0': { prefix_cache_hit_percent: 90 }, 'worker-1': { prefix_cache_hit_percent: 10 } } },
                { pods: { 'worker-0': { prefix_cache_hit_percent: 70 }, 'worker-1': { prefix_cache_hit_percent: 30 } } },
            ],
        },
    });
    assert.equal(indexFallbackFrames[0].flowData.components.find((c) => c.role === 'worker').instances[0].prefix_cache_hit_rate, 90);
    assert.equal(indexFallbackFrames[0].flowData.components.find((c) => c.role === 'worker').instances[1].prefix_cache_hit_rate, 10);
    assert.equal(indexFallbackFrames[1].flowData.components.find((c) => c.role === 'worker').instances[0].prefix_cache_hit_rate, 70);
    assert.equal(indexFallbackFrames[1].flowData.components.find((c) => c.role === 'worker').instances[1].prefix_cache_hit_rate, 30);
});

test('buildRecordedFlowFrames legacy fallback preserves per-pod differentiation via roleMean scaling when per_pod_series is absent (t162)', () => {
    const frames = buildRecordedFlowFrames({
        server_telemetry: {
            available: true,
            topology_mode: 'disaggregated',
            step_seconds: 5,
            per_pod: [
                {
                    pod: 'prefill-0',
                    role: 'prefill',
                    request_rate_rps: { mean: 2 },
                    prefix_cache_hit_percent: { mean: 82 },
                    external_prefix_cache_hit_percent: { mean: 24 },
                    kv_cache_usage_percent: { mean: 60 },
                },
                {
                    pod: 'prefill-1',
                    role: 'prefill',
                    request_rate_rps: { mean: 2 },
                    prefix_cache_hit_percent: { mean: 31 },
                    external_prefix_cache_hit_percent: { mean: 6 },
                    kv_cache_usage_percent: { mean: 30 },
                },
                {
                    pod: 'decode-0',
                    role: 'decode',
                    request_rate_rps: { mean: 2 },
                    prefix_cache_hit_percent: { mean: 64 },
                    external_prefix_cache_hit_percent: { mean: 45 },
                    kv_cache_usage_percent: { mean: 0 },
                },
                {
                    pod: 'decode-1',
                    role: 'decode',
                    request_rate_rps: { mean: 2 },
                    prefix_cache_hit_percent: { mean: 19 },
                    external_prefix_cache_hit_percent: { mean: 12 },
                    kv_cache_usage_percent: { mean: 0 },
                },
            ],
            series: [
                { elapsed_seconds: 0, request_rate_rps: 0 },
                { elapsed_seconds: 5, request_rate_rps: 4 },
                { elapsed_seconds: 10, request_rate_rps: 4 },
            ],
            role_series: [
                {
                    prefill_request_rate_rps: 0,
                    prefill_prefix_cache_hit_percent: 0,
                    prefill_external_prefix_cache_hit_percent: 0,
                    prefill_kv_cache_usage_percent: 0,
                    decode_kv_cache_usage_percent: 0,
                },
                {
                    prefill_request_rate_rps: 4,
                    // roleMean for prefill prefix = 56.5; rolePt = 28.25 -> 0.5x scaling (41 vs 15.5)
                    prefill_prefix_cache_hit_percent: 28.25,
                    // roleMean for prefill ext = 15; rolePt = 100 -> clamped to 100 for p0, 40 for p1
                    prefill_external_prefix_cache_hit_percent: 100,
                    prefill_kv_cache_usage_percent: 90,
                    // decode kv summary roleMean === 0 with finite rolePt = 25 -> 25
                    decode_kv_cache_usage_percent: 25,
                },
                {
                    // rolePt missing -> keeps summary instVal
                    prefill_request_rate_rps: 4,
                },
            ],
        },
    });

    assert.equal(frames.length, 3);
    // Frame 0: zero rolePt -> scaled to 0
    const pFrame0 = frames[0].flowData.components.find((c) => c.role === 'prefill');
    const dFrame0 = frames[0].flowData.components.find((c) => c.role === 'decode');
    assert.equal(pFrame0.instances[0].prefix_cache_hit_rate, 0);
    assert.equal(pFrame0.instances[1].prefix_cache_hit_rate, 0);
    assert.equal(dFrame0.instances[0].kv_cache_usage_perc, 0);

    // Frame 1: proportional scaling + clamping + roleMean===0 handling
    const pFrame1 = frames[1].flowData.components.find((c) => c.role === 'prefill');
    const dFrame1 = frames[1].flowData.components.find((c) => c.role === 'decode');
    assert.ok(Math.abs(pFrame1.instances[0].prefix_cache_hit_rate - 41) < 1e-9);
    assert.ok(Math.abs(pFrame1.instances[1].prefix_cache_hit_rate - 15.5) < 1e-9);
    assert.equal(pFrame1.instances[0].external_prefix_cache_hit_rate, 100);
    assert.equal(pFrame1.instances[1].external_prefix_cache_hit_rate, 40);
    assert.equal(pFrame1.instances[0].kv_cache_usage_perc, 100);
    assert.equal(pFrame1.instances[1].kv_cache_usage_perc, 60);
    assert.equal(dFrame1.instances[0].kv_cache_usage_perc, 25);
    assert.equal(dFrame1.instances[1].kv_cache_usage_perc, 25);
    // Decode prefix_hit_rate had no rolePt at frame 1 -> preserves summary 64 vs 19
    assert.equal(dFrame1.instances[0].prefix_cache_hit_rate, 64);
    assert.equal(dFrame1.instances[1].prefix_cache_hit_rate, 19);
    assert.equal(dFrame1.instances[0].external_prefix_cache_hit_rate, 45);
    assert.equal(dFrame1.instances[1].external_prefix_cache_hit_rate, 12);

    // Frame 2: missing rolePt -> keeps summary values
    const pFrame2 = frames[2].flowData.components.find((c) => c.role === 'prefill');
    assert.equal(pFrame2.instances[0].prefix_cache_hit_rate, 82);
    assert.equal(pFrame2.instances[1].prefix_cache_hit_rate, 31);
    assert.equal(pFrame2.instances[0].external_prefix_cache_hit_rate, 24);
    assert.equal(pFrame2.instances[1].external_prefix_cache_hit_rate, 6);
});

test('t171: formatStageName resolves v3 epp_processing, API/routing, and gateway attribution modes while preserving legacy v2', () => {
    assert.equal(formatStageName('epp_processing'), 'EPP Processing');
    assert.equal(formatStageName('epp_scheduling'), 'EPP Scheduling');
    assert.equal(formatStageName('prefill_api_overhead'), 'Engine API & Tokenization');
    assert.equal(formatStageName('prefill_api_overhead', 'server_telemetry', { isRoleSeparatedPd: true }), 'Prefill API & HTTP Overhead');
    assert.equal(formatStageName('in_cluster_routing'), 'In-Cluster Routing');
    assert.equal(formatStageName('in_cluster_routing', 'server_telemetry', { isRoleSeparatedPd: true }), 'In-Cluster P/D Routing & Sidecar');
    assert.equal(formatStageName('gateway_overhead'), 'Gateway & Routing Overhead');
    assert.equal(formatStageName('gateway_overhead', 'server_telemetry', { gatewayAttributionMode: 'epp_bounded' }), 'External Gateway, AuthZ & Network');
    assert.equal(formatStageName('gateway_overhead', 'server_telemetry', { gatewayAttributionMode: 'unbounded_residual' }), 'Ingress, AuthZ & Proxy Residual');
});

test('t171: buildStageLatencyView & buildTtftDecompositionView support v17 epp_bounded (8-stage), v16 rate-weighted unbounded_residual (7-stage), corrupt epp_ttft guard, and aggregated topology', () => {
    // 1. Fresh v17 telemetry via ttft_window_summary (1a88e5f0 exact ground truth = 309.439 ms)
    const v17StageView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            metric_sources: { vllm_stage_latencies: 'role_separated' },
            ttft_window_summary: {
                source: 'prometheus_counter_delta',
                window: { warmup_seconds: 180, duration_seconds: 1643.053 },
                alpha: 1.0,
                means_ms: {
                    epp_ttft: 190.79,
                    epp_processing: 14.4,
                    epp_render: 12.42,
                    epp_scheduler: 0.214,
                    prefill_queue: 0.015,
                    prefill_exec: 75.85,
                    prefill_ttft: 87.47,
                    prefill_http: 90.06,
                    decode_ttft: 79.38,
                    decode_queue: 37.76,
                    decode_prefill: 24.57,
                    nixl_xfer: 16.08,
                    nixl_post: 0.32,
                },
                quantiles_ms: {
                    epp_ttft: { p50: 175, p90: 290, p99: 410 },
                    epp_processing: { p50: 12, p90: 22, p99: 34 },
                    prefill_ttft: { p50: 82, p90: 130, p99: 190 },
                    prefill_http: { p50: 85, p90: 135, p99: 195 },
                    nixl_xfer: { p50: 14, p90: 25, p99: 38 },
                    decode_ttft: { p50: 74, p90: 120, p99: 180 },
                },
            },
            summary_by_role: {
                prefill: { vllm_ttft_p50_ms: { mean: 82 } },
                decode: { vllm_ttft_p50_ms: { mean: 74 }, vllm_decode_time_mean_ms: { mean: 420 } },
            },
        },
        {
            warmup_seconds: 180,
            duration_seconds: 1823.053,
            dispatch_duration_seconds: 1798.295,
            windows: {
                profiling: {
                    ttft_ms: { min: 45, p50: 270, mean: 309.439, p90: 480, p99: 690, max: 910 },
                    e2e_ms: { min: 220, p50: 690, mean: 729.439, p90: 1120, p99: 1510, max: 1880 },
                },
            },
        },
    );

    assert.equal(v17StageView.decompositionVersion, 3);
    assert.equal(v17StageView.windowAlignment, 'prometheus_counter_delta');
    assert.equal(v17StageView.gatewayAttributionMode, 'epp_bounded');
    assert.equal(v17StageView.eppStageSource, 'epp_processing');

    const v17Mean = v17StageView.slices.mean;
    assert.equal(v17Mean.epp_processing_ms, 14.4);
    assert.equal(v17Mean.epp_scheduling_ms, 0.214);
    assert.equal(v17Mean.queue_time_ms, 0.015);
    assert.equal(v17Mean.prefill_time_ms, 75.85);
    assert.equal(v17Mean.prefill_api_overhead_ms, 14.195);
    assert.equal(v17Mean.in_cluster_routing_ms, 6.95);
    assert.equal(v17Mean.kv_transfer_ms, 16.08);
    assert.equal(v17Mean.decode_ttft_step_ms, 63.3);
    assert.equal(v17Mean.gateway_overhead_ms, 118.649);
    assert.equal(v17Mean.ttft_stage_ms, 309.439);
    assert.equal(v17Mean.share_of_ttft_pct.epp_scheduling, null);
    assert.ok(v17Mean.share_of_ttft_pct.epp_processing > 0);
    assert.equal(v17Mean.share_of_e2e_pct.epp_scheduling, null);

    const v17Decomp = buildTtftDecompositionView({}, v17StageView);
    assert.equal(v17Decomp.rows[0].stage_sum_ms, 309.439);
    assert.equal(v17Decomp.gatewayAttributionMode, 'epp_bounded');
    assert.equal(v17Decomp.eppStageSource, 'epp_processing');
    assert.deepEqual(
        v17Decomp.barDefs.map((b) => [b.key, b.label]),
        [
            ['epp_processing_ms', 'EPP Processing'],
            ['queue_ms', 'Prefill Queue'],
            ['prefill_ms', 'Prefill Execution'],
            ['prefill_api_overhead_ms', 'Prefill API & HTTP Overhead'],
            ['in_cluster_routing_ms', 'In-Cluster P/D Routing & Sidecar'],
            ['kv_transfer_ms', 'KV Transfer (NIXL)'],
            ['decode_ttft_step_ms', 'Decode First-Token'],
            ['gateway_overhead_ms', 'External Gateway, AuthZ & Network'],
        ],
    );
    assert.deepEqual(
        v17Decomp.marginalQuantiles.map((m) => m.id),
        ['client_ttft', 'epp_ttft', 'epp_processing', 'prefill_pod_ttft', 'prefill_pod_http', 'kv_transfer', 'decode_pod_ttft'],
    );
    assert.equal(v17Decomp.marginalQuantiles.find((m) => m.id === 'epp_ttft')?.mean_ms, 190.79);
    assert.equal(v17Decomp.marginalQuantiles.find((m) => m.id === 'prefill_pod_http')?.p90_ms, 135);

    // 2. Existing v16 telemetry (no ttft_window_summary, rate-weighted series, drain tail trimmed, corrupt epp_ttft > 600s rejected)
    const v16StageView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'disaggregated',
            metric_sources: { vllm_stage_latencies: 'role_separated' },
            step_seconds: 10,
            router: { epp_ttft_mean_ms: { mean: 1.34e12 } },
            series: [
                { elapsed_seconds: 10, router_pd_decision_rate_rps: 5, router_request_rate_rps: 5, router_scheduler_latency_mean_ms: 99, nixl_transfer_latency_mean_ms: 99, nixl_transfer_rate_rps: 5, router_epp_ttft_mean_ms: 1.34e12 },
                { elapsed_seconds: 100, router_pd_decision_rate_rps: 4, router_request_rate_rps: 4, router_scheduler_latency_mean_ms: 0.2, router_scheduler_attempt_rate_rps: 4, nixl_transfer_latency_mean_ms: 16, nixl_transfer_rate_rps: 4, router_epp_ttft_mean_ms: 1.34e12 },
                { elapsed_seconds: 150, router_pd_decision_rate_rps: 1, router_request_rate_rps: 1, router_scheduler_latency_mean_ms: 0.3, router_scheduler_attempt_rate_rps: 1, nixl_transfer_latency_mean_ms: 21, nixl_transfer_rate_rps: 1 },
                // Drain tail (> dispatch_duration_seconds=200) must be excluded from TTFT means
                { elapsed_seconds: 240, router_pd_decision_rate_rps: 2, router_request_rate_rps: 2, router_scheduler_latency_mean_ms: 50, router_scheduler_attempt_rate_rps: 2, nixl_transfer_latency_mean_ms: 500, nixl_transfer_rate_rps: 2 },
            ],
            role_series: [
                { elapsed_seconds: 10, prefill_vllm_ttft_mean_ms: 500, prefill_engine_ttft_rate_rps: 5, decode_vllm_ttft_mean_ms: 500, decode_engine_ttft_rate_rps: 5 },
                { elapsed_seconds: 100, prefill_vllm_queue_time_mean_ms: 0.015, prefill_vllm_prefill_time_mean_ms: 75, prefill_vllm_ttft_mean_ms: 85, prefill_engine_ttft_rate_rps: 4, decode_vllm_ttft_mean_ms: 78, decode_engine_ttft_rate_rps: 4 },
                { elapsed_seconds: 150, prefill_vllm_queue_time_mean_ms: 0.015, prefill_vllm_prefill_time_mean_ms: 85, prefill_vllm_ttft_mean_ms: 100, prefill_engine_ttft_rate_rps: 1, decode_vllm_ttft_mean_ms: 88, decode_engine_ttft_rate_rps: 1 },
                // Drain tail (> 200) excluded
                { elapsed_seconds: 240, prefill_vllm_queue_time_mean_ms: 90, prefill_vllm_prefill_time_mean_ms: 300, prefill_vllm_ttft_mean_ms: 450, prefill_engine_ttft_rate_rps: 2, decode_vllm_ttft_mean_ms: 400, decode_engine_ttft_rate_rps: 2 },
            ],
        },
        {
            warmup_seconds: 60,
            duration_seconds: 260,
            dispatch_duration_seconds: 200,
            windows: {
                profiling: {
                    ttft_ms: { p50: 250, mean: 300, p90: 450 },
                    e2e_ms: { p50: 650, mean: 720, p90: 950 },
                },
            },
        },
    );

    assert.equal(v16StageView.windowAlignment, 'rate_weighted_series');
    assert.equal(v16StageView.gatewayAttributionMode, 'unbounded_residual');
    assert.equal(v16StageView.eppStageSource, 'epp_scheduling');
    assert.equal(v16StageView.slices.mean.in_cluster_routing_ms, null);
    assert.equal(v16StageView.slices.mean.epp_ttft_ms, null);
    // Rate-weighted over t=100 (w=4) & t=150 (w=1): epp=(0.2*4+0.3*1)/5=0.22, p_ttft=(85*4+100*1)/5=88, p_exec=(75*4+85*1)/5=77, api=88-0.015-77=10.985, kv=(16*4+21*1)/5=17, d_ttft=(78*4+88*1)/5=80, dec_first=80-17=63
    assert.equal(v16StageView.slices.mean.epp_scheduling_ms, 0.22);
    assert.equal(v16StageView.slices.mean.queue_time_ms, 0.015);
    assert.equal(v16StageView.slices.mean.prefill_time_ms, 77);
    assert.equal(v16StageView.slices.mean.prefill_api_overhead_ms, 10.985);
    assert.equal(v16StageView.slices.mean.kv_transfer_ms, 17);
    assert.equal(v16StageView.slices.mean.decode_ttft_step_ms, 63);
    assert.equal(v16StageView.slices.mean.gateway_overhead_ms, 131.78);
    assert.match(v16StageView.slices.mean.caveat || '', /Ingress, AuthZ & Proxy Residual/);

    const v16Decomp = buildTtftDecompositionView({}, v16StageView);
    assert.deepEqual(
        v16Decomp.barDefs.map((b) => [b.key, b.label]),
        [
            ['epp_scheduling_ms', 'EPP Scheduling'],
            ['queue_ms', 'Prefill Queue'],
            ['prefill_ms', 'Prefill Execution'],
            ['prefill_api_overhead_ms', 'Prefill API & HTTP Overhead'],
            ['kv_transfer_ms', 'KV Transfer (NIXL)'],
            ['decode_ttft_step_ms', 'Decode First-Token'],
            ['gateway_overhead_ms', 'Ingress, AuthZ & Proxy Residual'],
        ],
    );

    // 3. Aggregated topology v17 epp_bounded (6-stage)
    const aggV17StageView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'aggregated',
            ttft_window_summary: {
                source: 'prometheus_counter_delta',
                window: { warmup_seconds: 0 },
                alpha: 1.0,
                means_ms: {
                    epp_ttft: 115,
                    epp_processing: 10,
                    epp_scheduler: 0.3,
                    engine_queue: 5,
                    engine_exec: 80,
                    engine_ttft: 95,
                },
            },
            summary: { vllm_decode_time_mean_ms: { mean: 300 } },
        },
        {
            warmup_seconds: 0,
            windows: { full: { ttft_ms: { mean: 165 }, e2e_ms: { mean: 465 } } },
        },
    );
    assert.equal(aggV17StageView.slices.mean.prefill_api_overhead_ms, 10);
    assert.equal(aggV17StageView.slices.mean.in_cluster_routing_ms, 10);
    assert.equal(aggV17StageView.slices.mean.gateway_overhead_ms, 50);
    const aggV17Decomp = buildTtftDecompositionView({}, aggV17StageView);
    assert.deepEqual(
        aggV17Decomp.barDefs.map((b) => [b.key, b.label]),
        [
            ['epp_processing_ms', 'EPP Processing'],
            ['queue_ms', 'Queue Wait'],
            ['prefill_ms', 'Prefill Execution'],
            ['prefill_api_overhead_ms', 'Engine API & Tokenization'],
            ['in_cluster_routing_ms', 'In-Cluster Routing'],
            ['gateway_overhead_ms', 'External Gateway, AuthZ & Network'],
        ],
    );

    // 4. Negative corrupt epp_ttft (-500) is rejected (null -> unbounded_residual), NEVER clamped to 0 (epp_bounded)
    const negEppView = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'aggregated',
            ttft_window_summary: {
                source: 'prometheus_counter_delta',
                window: { warmup_seconds: 0 },
                means_ms: {
                    epp_ttft: -500,
                    epp_scheduler: 0.3,
                    engine_queue: 5,
                    engine_exec: 80,
                    engine_ttft: 95,
                },
            },
            router: { epp_ttft_mean_ms: { mean: -250 }, epp_ttft_p50_ms: { mean: -100 } },
            summary: { vllm_decode_time_mean_ms: { mean: 300 } },
        },
        {
            warmup_seconds: 0,
            windows: { full: { ttft_ms: { mean: 165 }, e2e_ms: { mean: 465 } } },
        },
    );
    assert.equal(negEppView.slices.mean.epp_ttft_ms, null);
    assert.equal(negEppView.slices.mean.gateway_attribution_mode, 'unbounded_residual');
    assert.equal(negEppView.slices.mean.in_cluster_routing_ms, null);
    assert.equal(negEppView.slices.mean.gateway_overhead_ms, 69.7);

    const negDecompView = buildTtftDecompositionView({
        ttft_decomposition: {
            available: true,
            decomposition_version: 3,
            source: 'server_telemetry',
            mean: {
                available: true,
                additive: true,
                epp_scheduling_ms: 0.3,
                queue_ms: 5,
                prefill_ms: 80,
                prefill_api_overhead_ms: 10,
                gateway_overhead_ms: 69.7,
                epp_ttft_ms: -500,
                client_ttft_ms: 165,
            },
        },
    });
    assert.equal(negDecompView.meanRow.epp_ttft_ms, null);

    // 5. Tier-3 series-only fallback when effWarmup === 0, empty summary, and no *_rate_rps weights
    const tier3SeriesOnly = buildStageLatencyView(
        {},
        {
            available: true,
            status: 'available',
            topology_mode: 'aggregated',
            series: [
                { elapsed_seconds: 5, vllm_queue_time_mean_ms: 10, vllm_prefill_time_mean_ms: 70, vllm_ttft_mean_ms: 90, vllm_decode_time_mean_ms: 250 },
                { elapsed_seconds: 10, vllm_queue_time_mean_ms: 20, vllm_prefill_time_mean_ms: 90, vllm_ttft_mean_ms: 110, vllm_decode_time_mean_ms: 350 },
            ],
        },
        {
            warmup_seconds: 0,
            windows: { full: { ttft_ms: { mean: 140 }, e2e_ms: { mean: 440 } } },
        },
    );
    assert.equal(tier3SeriesOnly.available, true);
    assert.equal(tier3SeriesOnly.windowAlignment, 'unweighted_series');
    assert.equal(tier3SeriesOnly.slices.mean.available, true);
    assert.equal(tier3SeriesOnly.slices.mean.queue_time_ms, 15);
    assert.equal(tier3SeriesOnly.slices.mean.prefill_time_ms, 80);
    assert.equal(tier3SeriesOnly.slices.mean.prefill_api_overhead_ms, 5);
    assert.equal(tier3SeriesOnly.slices.mean.gateway_overhead_ms, 40);
});

test('t177: resolveDeviceMetric, resolvePodMetric, and mergePrometheusMetrics support Intel XPU, NVIDIA, mixed, and neutral fallback', () => {
    for (const [key, placeholder] of Object.entries(NEUTRAL_DEVICE_METRICS)) {
        assert.match(placeholder, /^<device_[a-z0-9_]+_metric>$/);
        assert.doesNotMatch(placeholder, /DCGM_FI_|hw_gpu_|hw_memory_|hw_power_|hw_temperature_|xpum_/);
        assert.ok(NEUTRAL_DEVICE_AGGREGATIONS[key]);
    }

    assert.equal(resolveDeviceMetric(null, 'power'), '<device_power_metric>');
    assert.equal(resolveDeviceMetric({}, 'power', { aggregated: true }), 'sum(<device_power_metric>)');
    assert.equal(resolveDeviceMetric(undefined, 'utilization', { aggregated: true }), 'avg(<device_utilization_metric>)');
    assert.equal(resolveDeviceMetric({}, 'device_info'), '<device_info_metric>');

    const intelDescriptor = {
        profiles: ['intel-xpu'],
        device: {
            utilization: 'hw_gpu_utilization_ratio{hw_gpu_task="compute-all"} * 100',
            framebuffer_used: 'hw_memory_usage_bytes{hw_memory_location="device"}',
            framebuffer_free: '<device_fb_free_metric>',
            vram: 'hw_memory_size_bytes',
            memory_bandwidth_utilization: 'hw_memory_bandwidth_utilization_ratio * 100',
            power: 'hw_power_watts{hw_sensor_location=~"card|"}',
            temperature: 'hw_temperature_celsius{hw_sensor_location=~"gpu|"}',
            device_info: 'hw_gpu_info',
        },
        device_aggregated: {
            utilization: 'avg(hw_gpu_utilization_ratio{hw_gpu_task="compute-all"}) * 100',
            framebuffer_used: 'sum(hw_memory_usage_bytes{hw_memory_location="device"})',
            vram: 'sum(hw_memory_size_bytes)',
            memory_bandwidth_utilization: 'avg(hw_memory_bandwidth_utilization_ratio) * 100',
            power: 'sum(hw_power_watts{hw_sensor_location=~"card|"})',
            temperature: 'avg(hw_temperature_celsius{hw_sensor_location=~"gpu|"})',
            device_info: 'count(hw_gpu_info)',
        },
        pod: {},
    };
    const nvidiaDescriptor = {
        profiles: ['nvidia'],
        device: {
            utilization: 'DCGM_FI_DEV_GPU_UTIL',
            framebuffer_used: 'DCGM_FI_DEV_FB_USED * 1048576',
            framebuffer_free: 'DCGM_FI_DEV_FB_FREE * 1048576',
            vram: '(DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) * 1048576',
            memory_bandwidth_utilization: 'DCGM_FI_PROF_DRAM_ACTIVE * 100',
            power: 'DCGM_FI_DEV_POWER_USAGE',
            temperature: 'DCGM_FI_DEV_GPU_TEMP',
            device_info: 'DCGM_FI_DEV_GPU_UTIL',
        },
        device_aggregated: {
            utilization: 'avg(DCGM_FI_DEV_GPU_UTIL)',
            framebuffer_used: 'sum(DCGM_FI_DEV_FB_USED) * 1048576',
            vram: 'sum(DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) * 1048576',
            memory_bandwidth_utilization: 'avg(DCGM_FI_PROF_DRAM_ACTIVE) * 100',
            power: 'sum(DCGM_FI_DEV_POWER_USAGE)',
            temperature: 'avg(DCGM_FI_DEV_GPU_TEMP)',
            device_info: 'count(DCGM_FI_DEV_GPU_UTIL)',
        },
        pod: {
            gpu_cache_usage: 'vllm:gpu_cache_usage_perc',
            gpu_memory_usage: 'vllm:gpu_memory_usage_bytes',
        },
    };

    const intelTelemetry = { server_telemetry: { prometheus_metrics: intelDescriptor } };
    const nvidiaTelemetry = { server_telemetry: { prometheus_metrics: nvidiaDescriptor } };

    assert.equal(resolveDeviceMetric(intelTelemetry, 'power', { aggregated: true }), 'sum(hw_power_watts{hw_sensor_location=~"card|"})');
    assert.equal(resolveDeviceMetric(nvidiaTelemetry, 'power', { aggregated: true }), 'sum(DCGM_FI_DEV_POWER_USAGE)');
    assert.equal(resolveDeviceMetric({ prometheus_metrics: { device: { power: 'custom_power_w' } } }, 'power', { aggregated: true }), 'sum(custom_power_w)');
    assert.equal(resolvePodMetric(nvidiaTelemetry, 'gpu_cache_usage'), 'vllm:gpu_cache_usage_perc');
    assert.equal(resolvePodMetric(intelTelemetry, 'gpu_cache_usage', 'fallback_metric'), 'fallback_metric');

    // Merge Intel XPU + NVIDIA + unattributed run: drops placeholders, deduplicates, joins with " | "
    const merged = mergePrometheusMetrics([intelTelemetry, nvidiaTelemetry, { server_telemetry: {} }, intelTelemetry]);
    assert.deepEqual(merged.profiles, ['intel-xpu', 'nvidia']);
    assert.equal(
        merged.device.power,
        'hw_power_watts{hw_sensor_location=~"card|"} | DCGM_FI_DEV_POWER_USAGE',
    );
    assert.equal(
        merged.device_aggregated.power,
        'sum(hw_power_watts{hw_sensor_location=~"card|"}) | sum(DCGM_FI_DEV_POWER_USAGE)',
    );
    assert.equal(
        merged.device.framebuffer_free,
        'DCGM_FI_DEV_FB_FREE * 1048576',
    );
    assert.equal(merged.pod.gpu_cache_usage, 'vllm:gpu_cache_usage_perc');

    // Quoted " | " inside selector is never split across union terms
    const quotedMerged = mergePrometheusMetrics([
        { device: { power: 'metric_a{lbl="foo | bar"}' }, device_aggregated: { power: 'sum(metric_a{lbl="foo | bar"})' } },
        { device: { power: 'metric_a{lbl="foo | bar"}' }, device_aggregated: { power: 'sum(metric_a{lbl="foo | bar"})' } },
    ]);
    assert.equal(quotedMerged.device.power, 'metric_a{lbl="foo | bar"}');
    assert.equal(quotedMerged.device_aggregated.power, 'sum(metric_a{lbl="foo | bar"})');

    // All-unattributed merge keeps neutral placeholders
    const unattributedMerged = mergePrometheusMetrics([{}, { server_telemetry: {} }]);
    assert.deepEqual(unattributedMerged.profiles, []);
    assert.equal(unattributedMerged.device.power, '<device_power_metric>');
    assert.equal(unattributedMerged.device_aggregated.power, 'sum(<device_power_metric>)');
});

test('buildSimulationSectionAlerts maps forensics findings, Overview mirrors, legacy remaps, error_rate_slo guard, and dedup/cap/scrubbing', () => {
    const ENGINE_LEAK_RE = /vllm:|sglang:|trtllm:|--kv-cache-metrics-sample|\bvllm\b/i;

    const taskNoErrSlo = {
        simulation: {
            duration_seconds: 120,
            backend_options: { ttft_slo: 0.5, tpot_slo: 0.05 },
        },
    };
    const telemetry = {
        forensics: {
            verdict: { attainment_pct: 92.0, slo: { error_rate_pct: 5.0 } },
            routing_vs_cache: { epp_expected_hit_pct: 90.0, vllm_actual_hit_pct: 38.0, gap_pct: 52.0 },
            findings: [
                { severity: 'healthy', code: 'healthy', title: 'Healthy', anchor: 'o-verdict', value: '120 ms' },
                { severity: 'info', code: 'info_note', title: 'Informational', anchor: 'o-perf', value: 'N/A' },
                { severity: 'critical', code: 'ttft_gateway_overhead', value: '38.3% (119 ms)' },
                { severity: 'warning', code: 'ttft_epp_overhead', value: '16.5% (45 ms)' },
                { severity: 'warning', code: 'ttft_in_cluster_routing', value: '18.2% (50 ms)' },
                { severity: 'warning', code: 'ttft_prefill_api_overhead', value: '17.0% (46 ms)' },
                { severity: 'warning', code: 'ttft_queue_share', role: 'prefill', value: '26.0% (72 ms)' },
                { severity: 'warning', code: 'ttft_decode_handoff', value: '22.0% (61 ms)' },
                { severity: 'warning', code: 'ttft_kv_transfer_share', value: '28.0% (78 ms)' },
                { severity: 'warning', code: 'high_ttft', value: '620 ms' },
                { severity: 'warning', code: 'high_tpot', value: '125.0 ms' },
                { severity: 'warning', code: 'e2e_client_gateway_overhead', value: '24.0% (310 ms)' },
                { severity: 'warning', code: 'e2e_non_compute_overhead', value: '33.0% (420 ms)' },
                { severity: 'warning', code: 'stage_dominance', role: 'decode', metric: 'decode_share_of_e2e_pct', value: '96.3% (8063 ms)' },
                { severity: 'warning', code: 'stage_shift', value: '54.0% (980 ms)' },
                { severity: 'warning', code: 'queue_wait', role: 'decode', value: '180 ms' },
                { severity: 'warning', code: 'kv_pressure', anchor: 's-evict', value: '93.5%' },
                { severity: 'warning', code: 'pod_skew', role: 'prefill', value: '1.69x', evidence: ['Prefill split (N=2): 84%/16% (5.25x max/min)'] },
                { severity: 'warning', code: 'cache_miss_gap', value: '52.0%' },
                { severity: 'warning', code: 'recomputed_prefix_waste', anchor: 's-cache-turns', value: '21.4% (12000 tokens)' },
                { severity: 'critical', code: 'nixl_backpressure', value: '4' },
                { severity: 'warning', code: 'nixl_bandwidth_saturation', value: '42.0 ms' },
                { severity: 'warning', code: 'nixl_slow_transport', value: '3.20 Gb/s' },
                { severity: 'warning', code: 'kv_offload_overhead', value: '48.0 ms' },
                { severity: 'warning', code: 'error_rate', value: '0.63%' },
                { severity: 'warning', code: 'schedule_drift', value: '+310 ms' },
                { severity: 'warning', code: 'KV_PRESSURE_LEGACY', title: 'vLLM KV cache pressure with very long diagnostic title exceeding ninety characters easily', value: '' },
                { severity: 'warning', code: 'QUEUE_BACKLOG_LEGACY', title: 'vLLM: queue depth spike', value: 'N/A' },
            ],
        },
        server_telemetry: {
            available: true,
            status: 'available',
            summary: {
                vllm_preemptions_total: { max: 12 },
            },
        },
    };

    const alerts = buildSimulationSectionAlerts(taskNoErrSlo, telemetry, 'profiling');

    // Overview mirrors: o-perf capped at 5 critical-first bullets
    assert.ok(Array.isArray(alerts['o-perf']));
    assert.equal(alerts['o-perf'].length, 5);
    assert.equal(alerts['o-perf'][0].severity, 'critical');
    assert.equal(alerts['o-perf'][0].message, 'External Gateway: 38.3% of TTFT (119 ms)');
    assert.ok(alerts['o-perf'].every((a) => a.message.length <= 90 && !ENGINE_LEAK_RE.test(a.message)));

    // s-ttft-decomp capped at 5 critical-first
    assert.equal(alerts['s-ttft-decomp'].length, 5);
    assert.equal(alerts['s-ttft-decomp'][0].message, 'External Gateway: 38.3% of TTFT (119 ms)');

    // s-latency has stage_dominance formatted cleanly + high_tpot + e2e_* + stage_shift
    assert.ok(alerts['s-latency'].some((a) => a.message === 'Decode (D) Time: 96.3% of E2E (8063 ms)'));

    // s-pods split suffix
    assert.deepEqual(alerts['s-pods'].map((a) => a.message), ['Prefill pod skew: 1.69x (84% vs 16%)']);

    // s-routing deduped cache_gap with EPP vs actual
    assert.deepEqual(alerts['s-routing'].map((a) => a.message), ['Cache hit gap: 52.0% (EPP 90.0% vs actual 38.0%)']);

    // s-kvreuse receives recomputed_prefix_waste (legacy s-cache-turns remap check)
    assert.equal(alerts['s-kvreuse'][0].message, 'Recomputed prefix waste: 21.4% (12000 tokens)');

    // s-evict collides kv_pressure (A) with kv_preemptions (B, max=12 -> critical): preserves (A) message & upgrades severity to critical!
    assert.equal(alerts['s-evict'].length, 1);
    assert.equal(alerts['s-evict'][0].severity, 'critical');
    assert.equal(alerts['s-evict'][0].message, 'KV cache pressure: 93.5%');

    // Unanchored legacy codes inferred & engine-scrubbed & empty/N/A value omitted
    const kvLegacy = alerts['s-cache'].find((a) => a.key === 'finding:KV_PRESSURE_LEGACY');
    assert.ok(kvLegacy);
    assert.ok(kvLegacy.message.length <= 90 && kvLegacy.message.endsWith('...'));
    assert.doesNotMatch(kvLegacy.message, ENGINE_LEAK_RE);
    assert.doesNotMatch(kvLegacy.message, /\(\)/);

    const qLegacy = alerts['s-saturation'].find((a) => a.key === 'finding:QUEUE_BACKLOG_LEGACY');
    assert.ok(qLegacy);
    assert.equal(qLegacy.message, 'queue depth spike');

    // t112: unconfigured error_rate_slo does NOT say "exceeds 5.0% SLO"
    assert.equal(alerts['r-errors'][0].message, 'Error rate: 0.63% of requests');
    assert.equal(alerts['o-thr'][0].message, 'Error rate: 0.63% of requests');

    // Configured error_rate_slo: 1.0 breached by 1.71% -> includes "(exceeds 1.0% SLO)"
    const taskWithSlo = { simulation: { backend_options: { error_rate_slo: 1.0 } } };
    const sloTelemetry = {
        forensics: {
            findings: [{ severity: 'warning', code: 'error_rate', value: '1.71%' }],
        },
    };
    const sloAlerts = buildSimulationSectionAlerts(taskWithSlo, sloTelemetry);
    assert.equal(sloAlerts['r-errors'][0].message, 'Error rate: 1.71% (exceeds 1.0% SLO)');
    assert.equal(sloAlerts['o-thr'][0].message, 'Error rate: 1.71% (exceeds 1.0% SLO)');
});

test('buildSimulationSectionAlerts covers all 9 data sanity categories, t165 saturation healing, and healthy zero-alert runs', () => {
    // 1. Healthy run -> ZERO alerts across all sections
    const healthyTask = {
        endpoint_mode: 'deployment',
        endpoint_deployment_name: 'qwen-deploy',
        simulation: { duration_seconds: 120, backend_options: { warmup_seconds: 15 } },
    };
    const healthyTelemetry = {
        forensics: {
            verdict: { attainment_pct: 98.0 },
            findings: [{ severity: 'healthy', code: 'healthy', title: 'Healthy' }],
            ttft_decomposition: { mean: { ttft_skew_ms: 5, server_ttft_clamped: false, ttft_unattributed_ms: 10, share_of_ttft_pct: { ttft_unattributed: 8 } } },
            stage_latency_breakdown: { mean: { client_e2e_ms: 1000, total_stage_ms: 1027, server_ttft_ms: 120, server_e2e_ms: 980 } },
            // 24 slices with non-outage error cell healed (failed=1 < 2)
            timeline_buckets: Array.from({ length: 24 }, (_, idx) => ([
                { bucket_index: idx, role: 'epp', state: 'healthy' },
                { bucket_index: idx, role: 'prefill', state: idx === 3 ? 'error' : 'healthy', failed_requests: idx === 3 ? 1 : 0, running: 2, waiting: 0, preemptions: 0 },
                { bucket_index: idx, role: 'decode', state: 'healthy', running: 4, waiting: 0, preemptions: 0 },
            ])).flat(),
            routing_vs_cache: { epp_expected_hit_pct: 70, vllm_actual_hit_pct: 62, gap_pct: 8 },
            pod_skew: {
                skew_ratio: 1.06,
                pods: [
                    { pod: 'p-0', role: 'prefill', request_rate_rps: 5.0, kv_cache_peak_pct: 40 },
                    { pod: 'p-1', role: 'prefill', request_rate_rps: 4.7, kv_cache_peak_pct: 38 },
                ],
            },
            nixl_bandwidth: { summary: { failed_transfers_total: 0 }, transport_signal: { kernel_net_to_nixl_ratio: 0.1, nixl_mean_gbps: 12.0 } },
        },
        client_series: {
            warmup_seconds: 15,
            duration_seconds: 120,
            windows: {
                warmup: { ttft_ms: { p50: 140 } },
                profiling: { error_rate_pct: 0, slo_attainment_pct: 98.0, drift_ms: { p95: 12 }, ttft_ms: { p50: 110 }, fallback_to_full: false },
            },
        },
        server_telemetry: {
            available: true,
            status: 'available',
            summary: { kv_cache_usage_percent: { max: 52 }, gpu_power_watts: { max: 280 }, gpu_temperature_celsius: { max: 65 } },
            device_telemetry: { devices: [], profiles: [{ status: 'available' }] },
            host_metrics: { summary: { cpu_usage_percent: { max: 55 }, memory_usage_percent: { max: 48 } } },
        },
    };
    assert.deepEqual(buildSimulationSectionAlerts(healthyTask, healthyTelemetry, 'profiling'), {});

    // 2. Anomalous run triggering all 9 Data Sanity categories
    const anomalyTask = {
        endpoint_mode: 'deployment',
        model_service_group_id: 'svc-1',
        simulation: { duration_seconds: 60, backend_options: { warmup_seconds: 60 } },
    };
    const anomalyTelemetry = {
        forensics: {
            verdict: { attainment_pct: 62.4 },
            ttft_decomposition: {
                mean: {
                    ttft_skew_ms: -24,
                    server_ttft_clamped: true,
                    ttft_unattributed_ms: 82,
                    share_of_ttft_pct: { ttft_unattributed: 64 },
                },
            },
            stage_latency_breakdown: {
                mean: {
                    client_e2e_ms: 500,
                    total_stage_ms: 600,
                    server_ttft_ms: 420,
                    server_e2e_ms: 400,
                },
            },
            // Legacy nested roles schema: 2 slices total, 1 error outage, 1 evicting, burst_reconciled
            timeline_buckets: [
                {
                    bucket_index: 0,
                    roles: {
                        epp: { state: 'error', failed_requests: 5, error_rate_pct: 100 }, // ignored (non-engine)
                        prefill: { state: 'error', failed_requests: 4, error_rate_pct: 80, running_source: 'burst_reconciled' },
                        decode: { state: 'healthy' },
                    },
                },
                {
                    bucket_index: 1,
                    roles: {
                        prefill: { state: 'healthy' },
                        decode: { state: 'evicting', preemptions: 2 },
                    },
                },
            ],
            routing_vs_cache: { epp_expected_hit_pct: 104, vllm_actual_hit_pct: 34, gap_pct: 70 },
            pod_skew: {
                skew_ratio: 2.8,
                pods: [
                    { pod: 'w-0', role: 'worker', request_rate_rps: 8.2, peak_kv_pct: 96 },
                    { pod: 'w-1', role: 'worker', request_rate_rps: 0, running_mean: 0, peak_kv_pct: 0 },
                ],
            },
            nixl_bandwidth: {
                summary: { failed_transfers_total: 2, expired_requests_total: 1 },
                transport_signal: { kernel_net_to_nixl_ratio: 0.72, nixl_mean_gbps: 4.5 },
            },
        },
        client_series: {
            windows: {
                warmup: { ttft_ms: { p50: 450 } },
                profiling: {
                    request_count: 100,
                    failed_requests: 3,
                    slo_attainment_pct: 62.4,
                    drift_ms: { p95: 310 },
                    ttft_ms: { p50: 150 },
                    fallback_to_full: true,
                },
            },
        },
        server_telemetry: {
            available: true,
            status: 'available',
            skipped_metrics: ['vllm:bad_metric'],
            derived: { token_flow: { recomputed_pct: 22.5 } },
            summary: {
                vllm_preemptions_total: { max: 4 },
                kv_offload_lookup_latency_p95_ms: { p95: 38.4 },
                host_cpu_usage_percent: { max: 93.2 },
                host_memory_usage_percent: { max: 96.1 },
                gpu_temperature_celsius: { max: 88.5 },
            },
        },
    };

    const anomAlerts = buildSimulationSectionAlerts(anomalyTask, anomalyTelemetry, 'profiling');

    // Rule 1
    assert.equal(anomAlerts['s-ttft-decomp'].length, 4);
    assert.ok(anomAlerts['s-ttft-decomp'].some((a) => a.key === 'ttft_skew' && /24 ms/.test(a.message)));
    assert.ok(anomAlerts['s-ttft-decomp'].some((a) => a.key === 'ttft_clamped'));
    assert.ok(anomAlerts['s-ttft-decomp'].some((a) => a.key === 'ttft_unattributed'));
    assert.ok(anomAlerts['s-ttft-decomp'].some((a) => a.key === 'ttft_skipped_metric' && /1 corrupt/.test(a.message)));

    // Rule 2
    assert.ok(anomAlerts['s-latency'].some((a) => a.key === 'server_ttft_gt_e2e' && a.severity === 'critical'));
    assert.ok(anomAlerts['s-latency'].some((a) => a.key === 'e2e_stage_overrun' && /20\.0%/.test(a.message)));

    // Rule 3
    assert.ok(anomAlerts['s-saturation'].some((a) => a.key === 'sat_error' && a.message === 'Error state in 1/2 saturation buckets'));
    assert.ok(anomAlerts['s-saturation'].some((a) => a.key === 'sat_evicting' && a.message === 'KV eviction in 1/2 saturation buckets'));
    assert.ok(anomAlerts['s-saturation'].some((a) => a.key === 'sat_reconciled' && a.message === 'Scrape gauge missed short prefill bursts; peak reconciled'));

    // Rule 4
    assert.ok(anomAlerts['s-routing'].some((a) => a.key === 'cache_gap' && a.severity === 'critical'));
    assert.ok(anomAlerts['s-routing'].some((a) => a.key === 'cache_oob'));

    // Rule 5
    assert.ok(anomAlerts['s-pods'].some((a) => a.key === 'pod_idle' && a.severity === 'critical'));
    assert.ok(anomAlerts['s-pods'].some((a) => a.key === 'pod_skew' && a.severity === 'critical'));

    // Rule 6
    assert.ok(anomAlerts['s-cache'].some((a) => a.key === 'kv_pressure' && a.severity === 'critical' && /96\.0%/.test(a.message)));
    assert.ok(anomAlerts['s-evict'].some((a) => a.key === 'kv_preemptions' && /4 total/.test(a.message)));
    assert.ok(anomAlerts['s-kvreuse'].some((a) => a.key === 'recomputed_prefix' && /22\.5%/.test(a.message)));

    // Rule 7
    assert.ok(anomAlerts['dt-nixl'].some((a) => a.key === 'nixl_failed' && a.severity === 'critical' && /3$/.test(a.message)));
    assert.ok(anomAlerts['dt-network'].some((a) => a.key === 'dt_tcp_ratio' && /0\.72x/.test(a.message)));
    assert.ok(anomAlerts['dt-offload'].some((a) => a.key === 'kv_offload_lookup' && /38\.4 ms/.test(a.message)));

    // Rule 8
    assert.ok(anomAlerts['o-thr'].some((a) => a.key === 'slo_attainment' && /62\.4%/.test(a.message)));
    assert.ok(anomAlerts['o-thr'].some((a) => a.key === 'error_rate' && /3\.00%/.test(a.message)));
    assert.ok(anomAlerts['r-errors'].some((a) => a.key === 'error_rate' && /3\.00%/.test(a.message)));
    assert.ok(anomAlerts['r-fidelity'].some((a) => a.key === 'schedule_drift' && /310 ms/.test(a.message)));
    assert.ok(anomAlerts['w-conc'].some((a) => a.key === 'schedule_drift' && /310 ms/.test(a.message)));
    assert.ok(anomAlerts['o-cold'].some((a) => a.key === 'cold_warmup_full'));
    assert.ok(anomAlerts['o-cold'].some((a) => a.key === 'cold_ttft_spike' && a.severity === 'critical'));

    // Rule 9
    assert.ok(anomAlerts['y-cpu'].some((a) => a.key === 'host_cpu' && a.severity === 'warning'));
    assert.ok(anomAlerts['y-mem-disk'].some((a) => a.key === 'host_ram' && a.severity === 'critical'));
    assert.ok(anomAlerts['y-power'].some((a) => a.key === 'device_temp' && /88\.5 C/.test(a.message)));
    assert.ok(anomAlerts['s-power'].some((a) => a.key === 'device_temp'));
    assert.ok(anomAlerts['o-power'].some((a) => a.key === 'device_temp'));

    // Rule 9d: cluster deployment run missing all accelerator telemetry triggers h-topology alert
    const missingAccelAlerts = buildSimulationSectionAlerts(
        { endpoint_mode: 'deployment', model_service_group_id: 'svc-1' },
        { server_telemetry: { available: true, status: 'available', summary: { kv_cache_usage_percent: { max: 30 } } } },
    );
    assert.ok(missingAccelAlerts['h-topology']?.some((a) => a.key === 'accel_telemetry_missing'));

    // Rule 9d: omitted or empty server_telemetry must NOT falsely fire accel_telemetry_missing
    assert.equal(
        buildSimulationSectionAlerts(
            { endpoint_mode: 'deployment', model_service_group_id: 'svc-1' },
            { client_series: { windows: { profiling: { slo_attainment_pct: 95 } } } },
        )['h-topology'],
        undefined,
    );
    assert.equal(
        buildSimulationSectionAlerts(
            { endpoint_mode: 'deployment', model_service_group_id: 'svc-1' },
            { server_telemetry: {} },
        )['h-topology'],
        undefined,
    );

    // Rule 9d: K8s per_node allocated_accelerators without device metrics still fires accel_telemetry_missing
    const allocOnlyAlerts = buildSimulationSectionAlerts(
        { endpoint_mode: 'deployment', model_service_group_id: 'svc-1' },
        { server_telemetry: { available: true, status: 'available', per_node: [{ node: 'n0', allocated_accelerators: 4 }] } },
    );
    assert.ok(allocOnlyAlerts['h-topology']?.some((a) => a.key === 'accel_telemetry_missing'));
});

test('buildSimulationSectionAlerts matches real saved run profiles (1a88e5f0 & c8329df1)', () => {
    const buildRunPayload = ({ gatewayStr, errStr, errSlo, decodeStr, eppHit, actualHit, gapPct, skewRatio, includeSkewFinding }) => ({
        task: {
            endpoint_mode: 'deployment',
            simulation: {
                duration_seconds: 180,
                backend_options: {
                    warmup_seconds: 20,
                    ...(errSlo !== undefined ? { error_rate_slo: errSlo } : {}),
                },
            },
        },
        telemetry: {
            run_manifest: { target: { endpoint_mode: 'deployment', model_service_group_id: 'group-1' } },
            forensics: {
                verdict: { attainment_pct: 94.0, slo: { error_rate_pct: 5.0 } },
                routing_vs_cache: { epp_expected_hit_pct: eppHit, vllm_actual_hit_pct: actualHit, gap_pct: gapPct },
                pod_skew: {
                    skew_ratio: skewRatio,
                    pods: [
                        { pod: 'prefill-0', role: 'prefill', request_rate_rps: 2.1, kv_cache_peak_pct: 24 },
                        { pod: 'prefill-1', role: 'prefill', request_rate_rps: 0.4, kv_cache_peak_pct: 12 },
                    ],
                },
                stage_latency_breakdown: { mean: { client_e2e_ms: 8370, total_stage_ms: 8596, server_ttft_ms: 200, server_e2e_ms: 8250 } },
                timeline_buckets: Array.from({ length: 24 }, (_, idx) => ([
                    { bucket_index: idx, role: 'epp', state: 'healthy' },
                    { bucket_index: idx, role: 'prefill', state: 'healthy', running_source: 'burst_reconciled', failed_requests: 0 },
                    { bucket_index: idx, role: 'decode', state: 'healthy', failed_requests: 0 },
                ])).flat(),
                findings: [
                    { severity: 'critical', code: 'ttft_gateway_overhead', value: gatewayStr },
                    { severity: 'warning', code: 'stage_dominance', role: 'decode', metric: 'decode_share_of_e2e_pct', value: decodeStr },
                    { severity: 'warning', code: 'cache_miss_gap', value: `${gapPct.toFixed(1)}%` },
                    ...(includeSkewFinding ? [{
                        severity: 'warning',
                        code: 'pod_skew',
                        role: 'prefill',
                        value: `${skewRatio.toFixed(2)}x`,
                        evidence: ['Prefill split (N=2): 84%/16% (5.25x max/min)'],
                    }] : []),
                    { severity: 'warning', code: 'error_rate', value: errStr },
                ],
            },
            client_series: {
                warmup_seconds: 20,
                duration_seconds: 180,
                windows: {
                    warmup: { ttft_ms: { p50: 350 } },
                    profiling: { slo_attainment_pct: 94.0, ttft_ms: { p50: 310 }, drift_ms: { p95: 15 } },
                },
            },
            server_telemetry: {
                available: true,
                status: 'available',
                summary: { gpu_power_watts: { max: 310 }, gpu_temperature_celsius: { max: 66 }, kv_cache_usage_percent: { max: 48 } },
                device_telemetry: { devices: [], profiles: [{ status: 'available' }] },
            },
        },
    });

    const run1a88 = buildRunPayload({
        gatewayStr: '38.3% (119 ms)',
        errStr: '0.63%',
        decodeStr: '96.3% (8063 ms)',
        eppHit: 100.0,
        actualHit: 48.4,
        gapPct: 51.6,
        skewRatio: 1.69,
        includeSkewFinding: true,
    });
    const alerts1a88 = buildSimulationSectionAlerts(run1a88.task, run1a88.telemetry, 'profiling');
    assert.deepEqual(
        Object.keys(alerts1a88).sort(),
        ['o-perf', 'o-thr', 'r-errors', 's-latency', 's-pods', 's-routing', 's-saturation', 's-ttft-decomp'],
    );
    assert.equal(alerts1a88['o-perf'][0].severity, 'critical');
    assert.equal(alerts1a88['o-perf'][0].message, 'External Gateway: 38.3% of TTFT (119 ms)');
    assert.equal(alerts1a88['o-thr'][0].message, 'Error rate: 0.63% of requests');
    assert.equal(alerts1a88['s-ttft-decomp'][0].message, 'External Gateway: 38.3% of TTFT (119 ms)');
    assert.equal(alerts1a88['s-latency'][0].message, 'Decode (D) Time: 96.3% of E2E (8063 ms)');
    assert.equal(alerts1a88['s-saturation'][0].message, 'Scrape gauge missed short prefill bursts; peak reconciled');
    assert.equal(alerts1a88['s-routing'][0].message, 'Cache hit gap: 51.6% (EPP 100.0% vs actual 48.4%)');
    assert.equal(alerts1a88['s-pods'][0].message, 'Prefill pod skew: 1.69x (84% vs 16%)');
    assert.equal(alerts1a88['r-errors'][0].message, 'Error rate: 0.63% of requests');

    const runC832 = buildRunPayload({
        gatewayStr: '40.4% (162 ms)',
        errStr: '1.71%',
        errSlo: 1.0,
        decodeStr: '96.0% (9644 ms)',
        eppHit: 88.9,
        actualHit: 38.7,
        gapPct: 50.2,
        skewRatio: 1.06,
        includeSkewFinding: false,
    });
    const alertsC832 = buildSimulationSectionAlerts(runC832.task, runC832.telemetry, 'profiling');
    assert.deepEqual(
        Object.keys(alertsC832).sort(),
        ['o-perf', 'o-thr', 'r-errors', 's-latency', 's-routing', 's-saturation', 's-ttft-decomp'],
    );
    assert.equal(alertsC832['o-perf'][0].message, 'External Gateway: 40.4% of TTFT (162 ms)');
    assert.equal(alertsC832['o-thr'][0].message, 'Error rate: 1.71% (exceeds 1.0% SLO)');
    assert.equal(alertsC832['s-routing'][0].message, 'Cache hit gap: 50.2% (EPP 88.9% vs actual 38.7%)');
    assert.equal(alertsC832['s-pods'], undefined);
});

test('t187: resolveKvTierCapacityDisplay and resolveNodeLocalDiskSummary resolve numeric capacities, fallbacks, and disabled 0 B states', () => {
    const positiveDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: 34359738368,
            cpu_capacity_per_replica_bytes: 8589934592,
            cpu_capacity_replica_count: 4,
            cpu_capacity_tokens: null,
            host_kv_configured: true,
            nvme_capacity_bytes: 0,
            nvme_kv_configured: false,
        },
        summary: {
            cpu_cache_usage_percent: { mean: 4.2, max: 9.68 },
        },
        per_node: {
            'smc-18': {
                filesystem_avail_bytes: 1607575898084.9,
                filesystem_size_bytes: 3776651378688.0,
            },
        },
    });
    assert.equal(positiveDisplay.hostCpu.primaryValue, '32 GiB');
    assert.equal(positiveDisplay.hostCpu.statusLabel, 'Configured (8 GiB × 4 engines)');
    assert.equal(positiveDisplay.hostCpu.detailLabel, 'Peak CPU KV Usage');
    assert.equal(positiveDisplay.hostCpu.detailValue, '9.7%');
    assert.equal(positiveDisplay.localStorage.primaryValue, '0 B');
    assert.equal(positiveDisplay.localStorage.statusLabel, 'Disabled (0 B)');
    assert.equal(positiveDisplay.localStorage.explicitDisabled, true);
    assert.equal(positiveDisplay.nodeLocalDisk.label, '1.46 TiB free / 3.43 TiB');

    const externalPeakDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            host_kv_configured: true,
            nvme_capacity_bytes: null,
            nvme_kv_configured: true,
        },
        summary: {
            cpu_cache_usage_percent: { max: 9.68 },
        },
        per_node: [
            { node: 'smc-18', filesystem_avail_bytes: 1607575898084.9, filesystem_size_bytes: 3776651378688.0 },
        ],
    });
    assert.equal(externalPeakDisplay.hostCpu.primaryValue, 'Active');
    assert.equal(externalPeakDisplay.hostCpu.statusLabel, 'Configured (capacity unreported)');
    assert.equal(externalPeakDisplay.hostCpu.detailLabel, 'Peak CPU KV Usage');
    assert.equal(externalPeakDisplay.hostCpu.detailValue, '9.7%');
    assert.equal(externalPeakDisplay.localStorage.primaryValue, 'Active');
    assert.equal(externalPeakDisplay.localStorage.statusLabel, 'Configured');
    assert.equal(externalPeakDisplay.nodeLocalDisk.label, '1.46 TiB free / 3.43 TiB');

    const externalMeanDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            host_kv_configured: true,
        },
        summary: {
            cpu_cache_usage_percent: { mean: 5.42 },
        },
    });
    assert.equal(externalMeanDisplay.hostCpu.primaryValue, 'Active');
    assert.equal(externalMeanDisplay.hostCpu.statusLabel, 'Configured (capacity unreported)');
    assert.equal(externalMeanDisplay.hostCpu.detailLabel, 'Mean CPU KV Usage');
    assert.equal(externalMeanDisplay.hostCpu.detailValue, '5.4%');

    const externalUserReportDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            cpu_capacity_tokens: null,
            host_kv_configured: true,
        },
        summary: {
            cpu_cache_usage_percent: { max: 5.5 },
        },
    });
    assert.equal(externalUserReportDisplay.hostCpu.primaryValue, 'Active');
    assert.equal(externalUserReportDisplay.hostCpu.statusLabel, 'Configured (capacity unreported)');
    assert.equal(externalUserReportDisplay.hostCpu.detailLabel, 'Peak CPU KV Usage');
    assert.equal(externalUserReportDisplay.hostCpu.detailValue, '5.5%');

    const externalOffloadRateDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            host_kv_configured: true,
        },
        summary: {
            kv_offload_bytes_per_second: { max: 104857600 },
        },
    });
    assert.equal(externalOffloadRateDisplay.hostCpu.primaryValue, 'Active');
    assert.equal(externalOffloadRateDisplay.hostCpu.statusLabel, 'Configured (capacity unreported)');
    assert.equal(externalOffloadRateDisplay.hostCpu.detailLabel, 'Peak Offload Rate');
    assert.equal(externalOffloadRateDisplay.hostCpu.detailValue, '100 MiB/s');

    const externalNoMetricDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            host_kv_configured: true,
        },
    });
    assert.equal(externalNoMetricDisplay.hostCpu.primaryValue, 'Active');
    assert.equal(externalNoMetricDisplay.hostCpu.statusLabel, 'Configured (capacity unreported)');
    assert.equal(externalNoMetricDisplay.hostCpu.detailLabel, null);
    assert.equal(externalNoMetricDisplay.hostCpu.detailValue, null);

    const tokenDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_tokens: 16384,
            nvme_capacity_tokens: 65536,
        },
    });
    assert.equal(tokenDisplay.hostCpu.primaryValue, '16,384 tokens');
    assert.equal(tokenDisplay.hostCpu.detailLabel, null);
    assert.equal(tokenDisplay.hostCpu.detailValue, null);
    assert.equal(tokenDisplay.localStorage.primaryValue, '65,536 tokens');

    const tokenWithPeakDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_tokens: 16384,
        },
        summary: {
            cpu_cache_usage_percent: { max: 5.5 },
        },
    });
    assert.equal(tokenWithPeakDisplay.hostCpu.primaryValue, '16,384 tokens');
    assert.equal(tokenWithPeakDisplay.hostCpu.detailLabel, 'Peak CPU KV Usage');
    assert.equal(tokenWithPeakDisplay.hostCpu.detailValue, '5.5%');

    const tokenWithMeanDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_tokens: 16384,
        },
        summary: {
            cpu_cache_usage_percent: { mean: 3.2 },
        },
    });
    assert.equal(tokenWithMeanDisplay.hostCpu.primaryValue, '16,384 tokens');
    assert.equal(tokenWithMeanDisplay.hostCpu.detailLabel, 'Mean CPU KV Usage');
    assert.equal(tokenWithMeanDisplay.hostCpu.detailValue, '3.2%');

    const disabledZeroDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: 0,
            nvme_capacity_bytes: 0,
            host_kv_configured: false,
            nvme_kv_configured: false,
        },
    });
    assert.equal(disabledZeroDisplay.hostCpu.primaryValue, '0 B');
    assert.equal(disabledZeroDisplay.hostCpu.statusLabel, 'Disabled (0 B)');
    assert.equal(disabledZeroDisplay.hostCpu.detailLabel, 'Token Capacity');
    assert.equal(disabledZeroDisplay.hostCpu.detailValue, '0 tokens');
    assert.equal(disabledZeroDisplay.localStorage.primaryValue, '0 B');
    assert.equal(disabledZeroDisplay.localStorage.statusLabel, 'Disabled (0 B)');

    const unconfiguredNullDisplay = resolveKvTierCapacityDisplay({
        cache_config: {
            cpu_capacity_bytes: null,
            nvme_capacity_bytes: null,
            host_kv_configured: false,
            nvme_kv_configured: false,
        },
    });
    assert.equal(unconfiguredNullDisplay.hostCpu.primaryValue, '0 B');
    assert.equal(unconfiguredNullDisplay.hostCpu.statusLabel, 'Disabled (0 B)');
    assert.equal(unconfiguredNullDisplay.hostCpu.detailValue, '0 tokens');
    assert.equal(unconfiguredNullDisplay.localStorage.primaryValue, '0 B');
    assert.equal(unconfiguredNullDisplay.localStorage.statusLabel, 'Disabled (0 B)');
    assert.equal(resolveNodeLocalDiskSummary({ per_node: [] }), null);
});

const MULTI_POOL_FORENSICS = {
    verdict: { code: 'decode_bound', label: 'Decode Bound', severity: 'critical', pool: { id: 'ns-pd', name: 'pd' } },
    findings: [{ code: 'stage_dominance', severity: 'critical', pool: 'ns-pd', pool_name: 'pd' }],
    pools: [
        { pool: { id: 'ns-agg', name: 'baseline' }, verdict: { code: 'healthy', severity: 'healthy' }, findings: [] },
        { pool: { id: 'ns-pd', name: 'pd' }, verdict: { code: 'decode_bound', severity: 'critical' }, findings: [{ code: 'x' }], caveat: 'inferred' },
    ],
    service_summary: {
        bottleneck_pool_id: 'ns-pd',
        reason: 'Pool pd ranks first',
        attribution: 'namespace_inferred',
        pools: [{ id: 'ns-agg', request_share_pct: 60 }, { id: 'ns-pd', request_share_pct: 40 }],
    },
};

test('buildModelServicePoolSummary and scopeTelemetryToPool swap pool-level data only', () => {
    const summary = buildModelServicePoolSummary(MULTI_POOL_FORENSICS);
    assert.equal(summary.isMultiPool, true);
    assert.equal(summary.bottleneckPoolId, 'ns-pd');
    assert.equal(buildModelServicePoolSummary({ verdict: { code: 'healthy' } }).isMultiPool, false);
    assert.equal(buildModelServicePoolSummary(undefined).isMultiPool, false);

    const telemetry = makeTwoPoolNodeTelemetry();
    const pools = resolveTelemetryPools(telemetry);
    assert.deepEqual(pools.map((p) => [p.id, p.meta.request_share_pct]), [['ns-agg', 60], ['ns-pd', 40]]);

    const agg = scopeTelemetryToPool(telemetry, 'ns-agg');
    assert.equal(agg.pool_scope.name, 'baseline');
    assert.equal(agg.pool_scope.hardware_attribution, 'pool');
    assert.equal(agg.forensics.verdict.code, 'healthy');
    assert.deepEqual(agg.forensics.findings, []);
    assert.equal(agg.forensics.service_summary, MULTI_POOL_FORENSICS.service_summary);
    // Pool-level server telemetry replaces the merged one; absent pool keys are not leaked from the merge.
    assert.deepEqual(agg.server_telemetry.router, {});
    assert.equal(agg.server_telemetry.cache_config, undefined);
    assert.equal(agg.server_telemetry.summary.kv_cache_usage_percent.mean, 20);
    assert.equal(agg.client_series, telemetry.client_series);
    assert.equal(scopeTelemetryToPool(telemetry, 'ns-pd').forensics.pool_scope.caveat, 'inferred');

    // Service scope, unknown pools and single-pool payloads are returned untouched.
    assert.equal(scopeTelemetryToPool(telemetry, ''), telemetry);
    assert.equal(scopeTelemetryToPool(telemetry, 'nope'), telemetry);
    const single = { forensics: { verdict: { code: 'healthy' } }, server_telemetry: {} };
    assert.deepEqual(resolveTelemetryPools(single), []);
    assert.equal(scopeTelemetryToPool(single, 'ns-agg'), single);
});

function makeTwoPoolNodeTelemetry({ sharedNode = false } = {}) {
    const pdNode = sharedNode ? 'node-a' : 'node-b';
    const nodeRow = (node, pods, hostW, gpuW) => ({
        node,
        pods,
        allocated_accelerators: pods.length,
        accelerator_model: 'Accel-X',
        memory_total_bytes: 1000,
        filesystem_size_bytes: 500,
        cpu_usage_percent: { mean: 10, max: 20 },
        memory_used_bytes: { mean: 100 },
        memory_available_bytes: { mean: 900 },
        host_power_watts: { mean: hostW, max: hostW + 10 },
        gpu_power_watts: { mean: gpuW, max: gpuW + 5 },
        devices: [
            { node, pci_bdf: `${node}-0`, allocated: true },
            { node, pci_bdf: `${node}-1`, allocated: true, pod: pods.includes('pd-decode') ? 'pd-decode' : null },
        ],
    });
    const perNode = sharedNode
        ? [nodeRow('node-a', ['base-worker', 'pd-decode'], 1500, 900)]
        : [nodeRow('node-a', ['base-worker'], 1400, 480), nodeRow('node-b', ['pd-decode'], 1600, 240)];
    const nodeSeries = (node, host) => [{ timestamp: '2026-01-01T00:00:00.130Z', host_power_watts: host, cpu_usage_percent: 10, gpu_power_watts: 480 }];
    // Each collected pool view carries its own node rows, devices and hardware profile counts.
    const poolNodeView = (node, pods, alloc, deviceCount) => {
        const baseRow = perNode.find((r) => r.node === node);
        const devices = Array.from({ length: deviceCount }, (_, i) => ({ node, pci_bdf: `${node}-${i}`, allocated: true }));
        return {
            nodes: [node],
            per_node: [{ ...baseRow, pods, pod_count: pods.length, allocated_accelerators: alloc, accelerator_capacity: 8, devices }],
            per_node_series: { [node]: nodeSeries(node, baseRow.host_power_watts.mean) },
            device_telemetry: { scope: 'allocated-device', devices },
            hardware_profiles: [{ id: 'accel', models: ['Accel-X'], allocated_accelerators: alloc }],
            accelerator_summary: 'Accel-X',
        };
    };
    return {
        forensics: MULTI_POOL_FORENSICS,
        client_series: { windows: { full: { request_count: 92 } } },
        server_telemetry: {
            status: 'available',
            nodes: perNode.map((r) => r.node),
            energy: { accelerator_avg_power_watts: 720, accelerator_energy_wh: 72, host_avg_power_watts: 3000, host_energy_wh: 300 },
            router: { epp_ttft_mean_ms: { mean: 420 } },
            summary: { gpu_power_watts: { mean: 720 }, kv_cache_usage_percent: { mean: 30 } },
            series: [{ timestamp: 't0', gpu_power_watts: 720, kv_cache_usage_percent: 30 }],
            cache_config: { hbm_capacity_tokens: 1000 },
            hardware_profiles: [{ id: 'accel', models: ['Accel-X'], allocated_accelerators: 3 }],
            device_telemetry: { scope: 'allocated-device', devices: perNode.flatMap((r) => r.devices) },
            per_node: perNode,
            per_node_series: Object.fromEntries(perNode.map((r) => [r.node, nodeSeries(r.node, r.host_power_watts.mean)])),
            system: { available: true, cpu_avg_pct: 50, nodes: perNode.map((r) => r.node) },
            per_pod: [
                { pod: 'base-epp-abc12-xyz12', role: 'epp', namespace: 'ns-agg' },
                { pod: 'base-worker', role: 'worker', namespace: 'ns-agg', node: 'node-a', gpu_power_watts: { mean: 480, max: 500 }, output_token_rate_tps: { mean: 240 } },
                { pod: 'pd-decode', role: 'decode', namespace: 'ns-pd', node: pdNode, gpu_power_watts: { mean: 240, max: 250 }, output_token_rate_tps: { mean: 120 } },
            ],
            pools: [
                {
                    pool: { id: 'ns-agg', name: 'baseline', request_share_pct: 60, attribution: 'namespace_inferred' },
                    router: {},
                    summary: { kv_cache_usage_percent: { mean: 20 } },
                    series: [{ timestamp: 't0', kv_cache_usage_percent: 20 }],
                    per_pod: [
                        { pod: 'base-epp-abc12-xyz12', role: 'epp', namespace: 'ns-agg' },
                        { pod: 'base-worker', role: 'worker', namespace: 'ns-agg', node: 'node-a' },
                    ],
                    ...poolNodeView('node-a', ['base-worker'], 1, 1),
                },
                {
                    pool: { id: 'ns-pd', name: 'pd', request_share_pct: 40 },
                    router: {},
                    summary: {},
                    series: [],
                    per_pod: [{ pod: 'pd-decode', role: 'decode', namespace: 'ns-pd', node: pdNode }],
                    ...poolNodeView(pdNode, ['pd-decode'], 2, 2),
                },
            ],
        },
    };
}

test('scopeTelemetryToPool filters nodes, devices, power and energy to the pool', () => {
    const telemetry = makeTwoPoolNodeTelemetry();
    const pdScoped = scopeTelemetryToPool(telemetry, 'ns-pd');
    const pd = pdScoped.server_telemetry;
    assert.deepEqual(pd.per_node.map((r) => r.node), ['node-b']);
    assert.deepEqual(Object.keys(pd.per_node_series), ['node-b']);
    assert.deepEqual(pd.nodes, ['node-b']);
    assert.deepEqual(pd.device_telemetry.devices.map((d) => d.pci_bdf), ['node-b-0', 'node-b-1']);
    assert.equal(pd.system.scope, 'pool');
    assert.deepEqual(pd.system.nodes, ['node-b']);
    assert.deepEqual(pd.system.shared_nodes, []);
    assert.equal(pd.system.host_power_watts, 1600);
    assert.equal(pd.system.mem_total_bytes, 1000);
    // Accelerator power and energy are the pool's pods, consistent with the per-pod rows.
    assert.equal(pd.summary.gpu_power_watts.mean, 240);
    assert.equal(pd.energy.accelerator_avg_power_watts, 240);
    assert.equal(pd.energy.accelerator_energy_wh, 24);
    assert.equal(pd.energy.output_tokens_per_wh, (120 * 3600) / 240);
    // Collected pool hardware wins over the merged baseline: this pool owns 2 of the node's 8 cards.
    assert.equal(pd.hardware_profiles[0].allocated_accelerators, 2);
    assert.equal(pd.per_node[0].allocated_accelerators, 2);
    assert.equal(pd.per_node[0].accelerator_capacity, 8);
    assert.equal(pd.device_telemetry.devices.length, 2);
    assert.equal(pd.accelerator_summary, 'Accel-X');
    assert.equal(pd.series[0].host_power_watts, 1600);
    assert.equal(pdScoped.pool_scope.hardware_attribution, 'pool');
    const aggScoped = scopeTelemetryToPool(telemetry, 'ns-agg');
    const agg = aggScoped.server_telemetry;
    assert.deepEqual(agg.per_node.map((r) => r.node), ['node-a']);
    assert.equal(agg.summary.gpu_power_watts.mean, 480);
    assert.equal(agg.series[0].kv_cache_usage_percent, 20);
    // The same shared capacity is reported per pool, with each pool's own allocated cards/devices.
    assert.equal(agg.per_node[0].allocated_accelerators, 1);
    assert.equal(agg.per_node[0].accelerator_capacity, 8);
    assert.equal(agg.device_telemetry.devices.length, 1);
    assert.equal(agg.hardware_profiles[0].allocated_accelerators, 1);
    assert.equal(aggScoped.pool_scope.hardware_attribution, 'pool');
});

test('scopeTelemetryToPool keeps shared nodes whole and flags them instead of splitting node metrics', () => {
    const telemetry = makeTwoPoolNodeTelemetry({ sharedNode: true });
    const scoped = scopeTelemetryToPool(telemetry, 'ns-agg');
    const st = scoped.server_telemetry;
    assert.deepEqual(scoped.pool_scope.shared_nodes, ['node-a']);
    assert.deepEqual(st.system.shared_nodes, ['node-a']);
    assert.deepEqual(st.per_node[0].shared_with_pools, ['pd']);
    // Pod lists and pod-owned devices are filtered; node-level host power stays the whole node.
    assert.deepEqual(st.per_node[0].pods, ['base-worker']);
    assert.deepEqual(st.device_telemetry.devices.map((d) => d.pci_bdf), ['node-a-0']);
    assert.equal(st.system.host_power_watts, 1500);
    assert.equal(st.summary.gpu_power_watts.mean, 480);
    // Shared-node detection still uses the merged rows even though each pool has its own view.
    assert.equal(scoped.pool_scope.hardware_attribution, 'pool');
    assert.equal(st.per_node[0].allocated_accelerators, 1);
    const pdScoped = scopeTelemetryToPool(telemetry, 'ns-pd');
    assert.deepEqual(pdScoped.pool_scope.shared_nodes, ['node-a']);
    assert.deepEqual(pdScoped.server_telemetry.per_node[0].shared_with_pools, ['baseline']);
    assert.equal(pdScoped.server_telemetry.per_node[0].allocated_accelerators, 2);
    assert.equal(pdScoped.server_telemetry.device_telemetry.devices.length, 2);
});

test('scopeTelemetryToPool reports merged hardware attribution when pool views carry no hardware fields', () => {
    const telemetry = makeTwoPoolNodeTelemetry();
    for (const view of telemetry.server_telemetry.pools) {
        for (const key of ['nodes', 'per_node', 'per_node_series', 'device_telemetry', 'hardware_profiles', 'accelerator_summary']) {
            delete view[key];
        }
    }
    const scoped = scopeTelemetryToPool(telemetry, 'ns-pd');
    assert.equal(scoped.pool_scope.hardware_attribution, 'merged');
    // Hardware falls back to the merged Model Service rows/nodes filtered to this pool.
    assert.deepEqual(scoped.server_telemetry.per_node.map((r) => r.node), ['node-b']);
    assert.deepEqual(scoped.server_telemetry.nodes, ['node-b']);
    assert.deepEqual(Object.keys(scoped.server_telemetry.per_node_series), ['node-b']);
    assert.equal(scoped.server_telemetry.per_node[0].allocated_accelerators, 1);

    // Without any source on the filtered rows, the merged profile's stale source is dropped.
    telemetry.server_telemetry.hardware_profiles = [{
        id: 'accel',
        models: ['Accel-X'],
        allocated_accelerators: 3,
        allocated_accelerators_source: 'dra-resource-claims',
    }];
    const noSourceScoped = scopeTelemetryToPool(telemetry, 'ns-pd');
    assert.equal(noSourceScoped.server_telemetry.hardware_profiles[0].allocated_accelerators, 1);
    assert.equal('allocated_accelerators_source' in noSourceScoped.server_telemetry.hardware_profiles[0], false);

    // Probe-derived filtered node rows must not inherit the merged profile's exact DRA source.
    const probeTelemetry = makeTwoPoolNodeTelemetry();
    for (const row of probeTelemetry.server_telemetry.per_node) {
        row.allocated_accelerators_source = 'pod-accelerator-probes';
    }
    probeTelemetry.server_telemetry.hardware_profiles = [{
        id: 'accel',
        models: ['Accel-X'],
        allocated_accelerators: 3,
        allocated_accelerators_source: 'dra-resource-claims',
    }];
    for (const view of probeTelemetry.server_telemetry.pools) {
        for (const key of ['nodes', 'per_node', 'per_node_series', 'device_telemetry', 'hardware_profiles', 'accelerator_summary']) {
            delete view[key];
        }
    }
    const probeScoped = scopeTelemetryToPool(probeTelemetry, 'ns-pd');
    assert.equal(probeScoped.server_telemetry.hardware_profiles[0].allocated_accelerators, 1);
    assert.equal(probeScoped.server_telemetry.hardware_profiles[0].allocated_accelerators_source, 'pod-accelerator-probes');
});

test('scopeTelemetryToPool treats empty pool per_node_series and nodes as missing while keeping pool per_node', () => {
    const telemetry = makeTwoPoolNodeTelemetry();
    const pdView = telemetry.server_telemetry.pools.find((p) => p.pool.id === 'ns-pd');
    pdView.per_node_series = {};
    pdView.nodes = [];
    const scoped = scopeTelemetryToPool(telemetry, 'ns-pd');
    assert.equal(scoped.pool_scope.hardware_attribution, 'pool');
    assert.deepEqual(scoped.server_telemetry.nodes, ['node-b']);
    assert.deepEqual(Object.keys(scoped.server_telemetry.per_node_series), ['node-b']);
    assert.equal(scoped.server_telemetry.per_node_series['node-b'][0].host_power_watts, 1600);
    // Pool-owned node allocation still wins over the merged row (2 cards, not merged 1).
    assert.equal(scoped.server_telemetry.per_node[0].allocated_accelerators, 2);
    assert.equal(scoped.server_telemetry.per_node[0].accelerator_capacity, 8);
});

test('buildHardwareTopologyModel highlights exact DRA allocated card count instead of stale device flags', () => {
    const telemetry = {
        server_telemetry: {
            device_telemetry: {
                allocation: [{ source: 'dra-resource-claims', status: 'ok', namespace: null, reason: null }],
            },
            per_node: [{
                node: 'node-exact',
                roles: ['worker'],
                allocated_accelerators: 1,
                allocated_accelerators_source: 'dra-resource-claims',
                accelerator_capacity: 4,
                devices: [
                    { device_id: 'd0', allocated: true },
                    { device_id: 'd1', allocated: true },
                    { device_id: 'd2', allocated: true },
                    { device_id: 'd3', allocated: true },
                ],
            }],
        },
    };
    const topology = buildHardwareTopologyModel({}, telemetry);
    assert.equal(topology.available, true);
    const group = topology.groups[0];
    assert.equal(group.allocatedAccel, 1);
    assert.equal(group.devices.filter((device) => device.allocated).length, 1);
    const rcAlloc = group.numaDomains
        .flatMap((nd) => nd.rootComplexes)
        .reduce((sum, rc) => sum + rc.allocCount, 0);
    assert.equal(rcAlloc, 1);
});

test('normalizeAllocationTelemetry accepts backend lists, legacy objects, and missing values', () => {
    assert.deepEqual(normalizeAllocationTelemetry(null), {
        source: null,
        status: null,
        reason: null,
        namespace: null,
    });
    assert.deepEqual(normalizeAllocationTelemetry(undefined), {
        source: null,
        status: null,
        reason: null,
        namespace: null,
    });
    assert.deepEqual(normalizeAllocationTelemetry([]), {
        source: null,
        status: null,
        reason: null,
        namespace: null,
    });

    // Backend contract: list with one entry.
    assert.deepEqual(normalizeAllocationTelemetry([{
        source: 'pod-accelerator-probes',
        status: 'forbidden',
        namespace: 'ns-pd',
        reason: 'resourceclaims.resource.k8s.io get/list forbidden',
    }]), {
        source: 'pod-accelerator-probes',
        status: 'forbidden',
        namespace: 'ns-pd',
        reason: 'resourceclaims.resource.k8s.io get/list forbidden',
    });

    // Exact DRA source still reads from the list shape.
    assert.deepEqual(normalizeAllocationTelemetry([{
        source: 'dra-resource-claims',
        status: 'ok',
        namespace: 'ns-pd',
        reason: 'exclusive ResourceClaim results counted per Pod',
    }]), {
        source: 'dra-resource-claims',
        status: 'ok',
        namespace: 'ns-pd',
        reason: 'exclusive ResourceClaim results counted per Pod',
    });

    // Legacy single-object snapshots remain supported.
    assert.deepEqual(normalizeAllocationTelemetry({
        source: 'dra-resource-claims',
        status: 'ok',
    }), {
        source: 'dra-resource-claims',
        status: 'ok',
        namespace: null,
        reason: null,
    });

    // Multiple entries: most demanding status wins, mixed sources flagged, reasons/namespaces joined.
    const merged = normalizeAllocationTelemetry([
        { source: 'dra-resource-claims', status: 'ok', namespace: 'ns-a', reason: 'ok reason' },
        { source: 'pod-accelerator-probes', status: 'forbidden', namespace: 'ns-b', reason: 'forbidden reason' },
        { source: 'pod-accelerator-probes', status: 'empty', namespace: 'ns-a', reason: 'empty reason' },
    ]);
    assert.equal(merged.source, 'mixed');
    assert.equal(merged.status, 'forbidden');
    assert.equal(merged.namespace, 'ns-a, ns-b');
    assert.match(merged.reason, /ok reason/);
    assert.match(merged.reason, /forbidden reason/);
});
