// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import React, { useMemo, useState } from 'react';
import {
    Activity,
    ArrowUpRight,
    Clock3,
    Database,
    Gauge,
    Layers,
    Network,
    Server,
    ShieldAlert,
} from 'lucide-react';
import {
    Area,
    Bar,
    BarChart,
    CartesianGrid,
    ComposedChart,
    Line,
    LineChart,
    ReferenceArea,
    ReferenceLine,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from 'recharts';
import { cn } from '../../../../shared/lib/cn';
import {
    Button,
    ChartContainer,
    ChartLegend,
    ChartTooltip,
    ChartTooltipRow,
    EmptyState,
    HelpTooltip,
    Panel,
    SectionLabel,
    StatCard,
    TimeAxisZoomViewport,
    ToggleGroup,
    computeTimeExtent,
    getSimulationChartPalette,
    readSimulationTheme,
    useSimulationChartPalette,
    useTimeAxisZoom,
} from '../../../../shared/ui';
import {
    buildKvOffloadTransferView,
    buildNetworkDataPlaneView,
    buildNixlBandwidthView,
    buildSimulationSectionAlerts,
    displayName,
    formatBytes,
    formatCount,
    formatDecimal,
    formatMilliseconds,
    formatNumber,
    isFiniteMetricValue,
} from '../../model/presentation';

const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 10 };
const BAR_TOOLTIP_CURSOR = { fill: 'var(--chart-cursor-fill, rgba(148, 163, 184, 0.10))' };
const LINE_TOOLTIP_CURSOR = { stroke: 'var(--chart-cursor-stroke, rgba(148, 163, 184, 0.28))' };
const EMPTY_OBJ = {};

const TRANSFER_CATEGORIES = [
    { id: 'all', label: 'All' },
    { id: 'nixl', label: 'NIXL P→D Transfer' },
    { id: 'offload', label: 'KV Tier Offload & Restore' },
    { id: 'network', label: 'Network Data Plane' },
];

function firstFinite(...values) {
    for (const value of values) {
        if (isFiniteMetricValue(value)) return Number(value);
    }
    return null;
}

function sparseDotProp(data, dataKey, color) {
    const finiteCount = data.filter((pt) => isFiniteMetricValue(pt?.[dataKey])).length;
    return finiteCount === 1
        ? { r: 3.5, fill: color, stroke: color, strokeWidth: 1.5 }
        : false;
}

function NixlBandwidthTimelineTooltip({ active, payload, label, palette = getSimulationChartPalette(readSimulationTheme()) }) {
    if (!active || !payload?.length) return null;
    const point = payload[0]?.payload;
    if (!point) return null;
    const series = palette.series;
    const lineSeries = palette.lineSeries;
    return (
        <ChartTooltip title={`Elapsed ${formatNumber(label)} s`}>
            {isFiniteMetricValue(point.agg_bw_gbps) && (
                <ChartTooltipRow color={series[0]} label="Aggregate NIXL Bandwidth" value={`${formatDecimal(point.agg_bw_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(point.effective_bw_gbps) && (
                <ChartTooltipRow color={lineSeries[1]} label="Effective Transfer Bandwidth" value={`${formatDecimal(point.effective_bw_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(point.container_net_dir_gbps) && (
                <ChartTooltipRow color={lineSeries[2]} label="Container Net max(TX,RX)" value={`${formatDecimal(point.container_net_dir_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(point.avg_payload_mb) && (
                <ChartTooltipRow label="Avg KV Payload" value={`${formatDecimal(point.avg_payload_mb)} MB`} />
            )}
        </ChartTooltip>
    );
}

function NixlLatencyTimelineTooltip({ active, payload, label, palette = getSimulationChartPalette(readSimulationTheme()) }) {
    if (!active || !payload?.length) return null;
    const point = payload[0]?.payload;
    if (!point) return null;
    const lineSeries = palette.lineSeries;
    return (
        <ChartTooltip title={`Elapsed ${formatNumber(label)} s`}>
            {isFiniteMetricValue(point.latency_p50_ms) && (
                <ChartTooltipRow color={lineSeries[0]} label="NIXL Latency P50" value={formatMilliseconds(point.latency_p50_ms)} />
            )}
            {isFiniteMetricValue(point.latency_p99_ms) && (
                <ChartTooltipRow color={lineSeries[1]} label="NIXL Latency P99" value={formatMilliseconds(point.latency_p99_ms)} />
            )}
            {isFiniteMetricValue(point.transfer_rate_rps) && (
                <ChartTooltipRow label="Transfer Rate" value={`${formatDecimal(point.transfer_rate_rps)} xfer/s`} />
            )}
        </ChartTooltip>
    );
}

function NixlCouplingTooltip({ active, payload, palette = getSimulationChartPalette(readSimulationTheme()) }) {
    if (!active || !payload?.length) return null;
    const bucket = payload[0]?.payload;
    if (!bucket) return null;
    const series = palette.series;
    return (
        <ChartTooltip title={bucket.label || 'Bandwidth Bucket'}>
            {isFiniteMetricValue(bucket.bw_mean_gbps) && (
                <ChartTooltipRow label="Bucket Mean BW" value={`${formatDecimal(bucket.bw_mean_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(bucket.effective_bw_gbps) && (
                <ChartTooltipRow label="Effective Goodput" value={`${formatDecimal(bucket.effective_bw_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(bucket.latency_p50_ms) && (
                <ChartTooltipRow color={series[0]} label="Latency P50" value={formatMilliseconds(bucket.latency_p50_ms)} />
            )}
            {isFiniteMetricValue(bucket.latency_p99_ms) && (
                <ChartTooltipRow color={series[1]} label="Latency P99" value={formatMilliseconds(bucket.latency_p99_ms)} />
            )}
            {isFiniteMetricValue(bucket.transfer_rate_rps) && (
                <ChartTooltipRow label="Transfer Rate" value={`${formatDecimal(bucket.transfer_rate_rps)} xfer/s`} />
            )}
            {isFiniteMetricValue(bucket.sample_count) && (
                <ChartTooltipRow label="Samples" value={formatCount(bucket.sample_count)} />
            )}
        </ChartTooltip>
    );
}

function NixlPerPodTooltip({ active, payload, palette = getSimulationChartPalette(readSimulationTheme()) }) {
    if (!active || !payload?.length) return null;
    const pod = payload[0]?.payload;
    if (!pod) return null;
    return (
        <ChartTooltip title={pod.pod}>
            <ChartTooltipRow label="Role" value={displayName(pod.role || 'worker')} />
            <ChartTooltipRow color={palette.series[0]} label="Mean Bandwidth" value={`${formatDecimal(pod.mean_gbps)} Gb/s`} />
            {isFiniteMetricValue(pod.peak_gbps) && (
                <ChartTooltipRow label="Peak Bandwidth" value={`${formatDecimal(pod.peak_gbps)} Gb/s`} />
            )}
            {isFiniteMetricValue(pod.share_pct) && (
                <ChartTooltipRow label="Cluster Share" value={formatNumber(pod.share_pct, '%')} />
            )}
            {isFiniteMetricValue(pod.transfer_rate_rps) && (
                <ChartTooltipRow label="Transfer Rate" value={`${formatDecimal(pod.transfer_rate_rps)} xfer/s`} />
            )}
            {isFiniteMetricValue(pod.latency_mean_ms) && (
                <ChartTooltipRow label="Mean Latency" value={formatMilliseconds(pod.latency_mean_ms)} />
            )}
        </ChartTooltip>
    );
}

function OffloadRateTooltip({ active, payload, label, unit = ' MiB/s' }) {
    if (!active || !payload?.length) return null;
    const rows = payload.filter((item) => item?.dataKey && isFiniteMetricValue(item.value));
    if (!rows.length) return null;
    return (
        <ChartTooltip title={`Elapsed ${formatNumber(label)} s`}>
            {rows.map((item) => (
                <ChartTooltipRow
                    key={item.dataKey}
                    color={item.color}
                    label={item.name}
                    value={formatDecimal(item.value)}
                    unit={unit}
                />
            ))}
        </ChartTooltip>
    );
}

function NetworkOverlayTooltip({ active, payload, label }) {
    if (!active || !payload?.length) return null;
    const rows = payload.filter((item) => item?.dataKey && isFiniteMetricValue(item.value));
    if (!rows.length) return null;
    return (
        <ChartTooltip title={`Elapsed ${formatNumber(label)} s`}>
            {rows.map((item) => (
                <ChartTooltipRow
                    key={item.dataKey}
                    color={item.color}
                    label={item.name}
                    value={`${formatDecimal(item.value)} Gb/s`}
                />
            ))}
        </ChartTooltip>
    );
}

function computePhaseBounds(series, warmupSeconds, dispatchDurationSeconds, hasGraceDrain) {
    const xMin = series.length ? series[0].t : 0;
    const xMax = series.length ? series[series.length - 1].t : 0;
    const xSpan = xMax - xMin;
    const showWarmup = warmupSeconds > xMin && warmupSeconds < xMax;
    const showDrain = hasGraceDrain
        && dispatchDurationSeconds !== null
        && dispatchDurationSeconds > xMin
        && dispatchDurationSeconds < xMax;
    const drainDy = showWarmup
        && showDrain
        && xSpan > 0
        && warmupSeconds > dispatchDurationSeconds
        && ((warmupSeconds - dispatchDurationSeconds) / xSpan) < 0.24
        ? -4
        : -18;
    const margin = {
        top: showWarmup || showDrain ? 22 : 10,
        right: showDrain ? 44 : 16,
        left: 0,
        bottom: 8,
    };
    return { xMin, xMax, showWarmup, showDrain, drainDy, margin };
}

function renderPhaseOverlays(bounds, palette, warmupSeconds, dispatchDurationSeconds, zoom = null, yAxisId = undefined) {
    const axisProps = yAxisId ? { yAxisId } : {};
    const warmupArea = bounds.showWarmup
        ? (zoom ? zoom.clampArea(bounds.xMin, warmupSeconds) : { x1: bounds.xMin, x2: warmupSeconds })
        : null;
    const showWarmupLine = bounds.showWarmup && (!zoom || zoom.isLineVisible(warmupSeconds));
    const showDrainLine = bounds.showDrain && (!zoom || zoom.isLineVisible(dispatchDurationSeconds));
    return (
        <>
            {warmupArea && (
                <ReferenceArea
                    {...axisProps}
                    x1={warmupArea.x1}
                    x2={warmupArea.x2}
                    fill={palette.phase.warmupStroke}
                    fillOpacity={0.08}
                    ifOverflow="hidden"
                />
            )}
            {showWarmupLine && (
                <ReferenceLine
                    {...axisProps}
                    x={warmupSeconds}
                    stroke={palette.phase.warmupStroke}
                    strokeDasharray="4 4"
                    ifOverflow="hidden"
                    label={{
                        value: 'Warmup',
                        position: 'insideTopRight',
                        fill: 'var(--text-muted)',
                        fontSize: 10,
                        dy: -18,
                    }}
                />
            )}
            {showDrainLine && (
                <ReferenceLine
                    {...axisProps}
                    x={dispatchDurationSeconds}
                    stroke="var(--text-muted)"
                    strokeDasharray="4 3"
                    ifOverflow="hidden"
                    label={{
                        value: 'Drain',
                        position: 'insideTopLeft',
                        fill: 'var(--text-muted)',
                        fontSize: 10,
                        dy: bounds.drainDy,
                    }}
                />
            )}
        </>
    );
}

/**
 * Post-run Data Transfer workspace tab consolidating NIXL P->D transfer diagnostics,
 * hierarchical KV tier offload/restore telemetry, and kernel-vs-RDMA network data plane checks.
 */
export function DataTransferTab({
    task = null,
    telemetry,
    analysisWindow = 'profiling',
    warmupSeconds: warmupSecondsProp = null,
    computing = false,
    telemetryLoading = false,
    scrollAnchor = null,
    onSelectTab = null,
}) {
    const isComputing = Boolean(computing || telemetryLoading);
    const sectionAlerts = useMemo(
        () => (isComputing ? {} : buildSimulationSectionAlerts(task, telemetry, analysisWindow)),
        [isComputing, task, telemetry, analysisWindow],
    );
    const palette = useSimulationChartPalette();
    const chartSeries = palette.series;
    const lineSeries = palette.lineSeries;
    const [activeCategory, setActiveCategory] = useState('all');
    const [offloadSecondaryMode, setOffloadSecondaryMode] = useState('duty');
    const [prevScrollAnchor, setPrevScrollAnchor] = useState(scrollAnchor);

    if (scrollAnchor !== prevScrollAnchor) {
        setPrevScrollAnchor(scrollAnchor);
        if (scrollAnchor === 'dt-nixl' || scrollAnchor === 'dt-offload' || scrollAnchor === 'dt-network') {
            setActiveCategory('all');
        }
    }

    const forensics = telemetry?.forensics ?? EMPTY_OBJ;
    const clientSeries = telemetry?.client_series ?? EMPTY_OBJ;
    const backendOptions = task?.simulation?.backend_options ?? task?.backend_options ?? telemetry?.run_manifest?.backend_options ?? EMPTY_OBJ;

    const warmupSeconds = firstFinite(warmupSecondsProp, clientSeries.warmup_seconds, backendOptions.warmup_seconds, 0) || 0;
    const dispatchDurationSeconds = firstFinite(clientSeries.dispatch_duration_seconds);
    const totalDurationSeconds = firstFinite(
        clientSeries.duration_seconds,
        clientSeries.windows?.full?.duration_seconds,
    );
    const hasGraceDrain = dispatchDurationSeconds !== null
        && totalDurationSeconds !== null
        && (totalDurationSeconds - dispatchDurationSeconds) >= 3.0;

    const nixlView = useMemo(
        () => buildNixlBandwidthView({ forensics, telemetry, analysisWindow, warmupSeconds }),
        [forensics, telemetry, analysisWindow, warmupSeconds],
    );
    const offloadView = useMemo(
        () => buildKvOffloadTransferView({ telemetry, analysisWindow, warmupSeconds }),
        [telemetry, analysisWindow, warmupSeconds],
    );
    const netView = useMemo(
        () => buildNetworkDataPlaneView({ forensics, telemetry, analysisWindow, warmupSeconds }),
        [forensics, telemetry, analysisWindow, warmupSeconds],
    );

    const showSection = (id) => activeCategory === 'all' || activeCategory === id;

    // #dt-nixl derived values
    const ns = nixlView.summary || EMPTY_OBJ;
    const ts = nixlView.transportSignal || EMPTY_OBJ;
    const pp = nixlView.perPod || EMPTY_OBJ;
    const nixlSeries = useMemo(() => nixlView.series || [], [nixlView.series]);
    const hasContainerNet = nixlSeries.some((pt) => isFiniteMetricValue(pt.container_net_dir_gbps));
    const hasNixlBwSeries = hasContainerNet || nixlSeries.some((pt) => (
        isFiniteMetricValue(pt.agg_bw_gbps)
        || isFiniteMetricValue(pt.effective_bw_gbps)
    ));
    const hasNixlLatSeries = nixlSeries.some((pt) => (
        isFiniteMetricValue(pt.latency_p50_ms)
        || isFiniteMetricValue(pt.latency_p99_ms)
    ));
    const nixlBounds = useMemo(
        () => computePhaseBounds(nixlSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain),
        [nixlSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain],
    );
    const hasBackpressureErrors = (ns.failed_transfers_total ?? 0) > 0
        || (ns.failed_notifications_total ?? 0) > 0
        || (ns.expired_requests_total ?? 0) > 0
        || (ns.failed_transfer_rate_mean_rps ?? 0) > 0
        || (ns.expired_request_rate_mean_rps ?? 0) > 0;
    const hasAnyReliabilityCounter = ns.transfer_success_rate_pct != null
        || ns.expired_requests_total != null
        || ns.failed_transfers_total != null
        || ns.failed_notifications_total != null;
    const showPerPodChart = Boolean(pp.available && Array.isArray(pp.pods) && pp.pods.length > 0);
    const perPodBars = showPerPodChart ? pp.pods.slice(0, 12) : [];

    // #dt-offload derived values
    const os = offloadView.summary;
    const offloadSeries = offloadView.series;
    const offloadBounds = useMemo(
        () => computePhaseBounds(offloadSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain),
        [offloadSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain],
    );
    const activeSecondaryChart = offloadView.hasDutySeries && offloadView.hasLookupSeries
        ? offloadSecondaryMode
        : (offloadView.hasLookupSeries ? 'lookup' : 'duty');

    // #dt-network derived values
    const netSummary = netView.summary;
    const netSeries = netView.series;
    const netBounds = useMemo(
        () => computePhaseBounds(netSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain),
        [netSeries, warmupSeconds, dispatchDurationSeconds, hasGraceDrain],
    );
    const netHasNixl = netSeries.some((pt) => isFiniteMetricValue(pt.nixl_gbps));
    const netHasTx = netSeries.some((pt) => isFiniteMetricValue(pt.container_tx_gbps));
    const netHasRx = netSeries.some((pt) => isFiniteMetricValue(pt.container_rx_gbps));
    const netHasKvTier = netSeries.some((pt) => isFiniteMetricValue(pt.kv_tier_gbps));
    const appTransferMeanGbps = (netSummary.nixl_mean_gbps !== null || netSummary.kv_tier_mean_gbps !== null)
        ? (netSummary.nixl_mean_gbps ?? 0) + (netSummary.kv_tier_mean_gbps ?? 0)
        : null;

    // Shared & per-chart time-axis zoom controllers (unconditional).
    const { xMin: nixlXMin, xMax: nixlXMax } = nixlBounds;
    const nixlDefaultDomain = useMemo(
        () => [nixlXMin, nixlXMax],
        [nixlXMin, nixlXMax],
    );
    const nixlFullDomain = useMemo(
        () => computeTimeExtent(nixlSeries, 't', nixlDefaultDomain),
        [nixlSeries, nixlDefaultDomain],
    );
    const nixlZoom = useTimeAxisZoom({
        fullDomain: nixlFullDomain,
        defaultDomain: nixlDefaultDomain,
        resetKey: analysisWindow,
    });
    const visibleNixlSeries = nixlZoom.sliceData(nixlSeries, 't');

    const { xMin: offloadXMin, xMax: offloadXMax } = offloadBounds;
    const offloadDefaultDomain = useMemo(
        () => [offloadXMin, offloadXMax],
        [offloadXMin, offloadXMax],
    );
    const offloadFullDomain = useMemo(
        () => computeTimeExtent(offloadSeries, 't', offloadDefaultDomain),
        [offloadSeries, offloadDefaultDomain],
    );
    const offloadThrZoom = useTimeAxisZoom({
        fullDomain: offloadFullDomain,
        defaultDomain: offloadDefaultDomain,
        resetKey: analysisWindow,
    });
    const offloadSecZoom = useTimeAxisZoom({
        fullDomain: offloadFullDomain,
        defaultDomain: offloadDefaultDomain,
        resetKey: analysisWindow,
    });
    const visibleOffloadThrSeries = offloadThrZoom.sliceData(offloadSeries, 't');
    const visibleOffloadSecSeries = offloadSecZoom.sliceData(offloadSeries, 't');
    const hasActiveSecondaryChart = (activeSecondaryChart === 'lookup' && offloadView.hasLookupSeries)
        || offloadView.hasDutySeries;

    const { xMin: netXMin, xMax: netXMax } = netBounds;
    const netDefaultDomain = useMemo(
        () => [netXMin, netXMax],
        [netXMin, netXMax],
    );
    const netFullDomain = useMemo(
        () => computeTimeExtent(netSeries, 't', netDefaultDomain),
        [netSeries, netDefaultDomain],
    );
    const netZoom = useTimeAxisZoom({
        fullDomain: netFullDomain,
        defaultDomain: netDefaultDomain,
        resetKey: analysisWindow,
    });
    const visibleNetSeries = netZoom.sliceData(netSeries, 't');

    return (
        <div className="space-y-6">
            {/* Sticky Sub-Category Pill Bar */}
            <div
                className="sticky top-0 z-10 flex flex-wrap items-center gap-1.5 rounded-xl border border-theme-border bg-theme-card/95 px-3 py-2 shadow-sm backdrop-blur-sm"
                role="tablist"
                aria-label="Data transfer sub-categories"
            >
                {TRANSFER_CATEGORIES.map((cat) => {
                    const active = activeCategory === cat.id;
                    return (
                        <button
                            key={cat.id}
                            type="button"
                            role="tab"
                            aria-selected={active}
                            onClick={() => setActiveCategory(cat.id)}
                            className={cn(
                                'rounded-lg border px-2.5 py-1 text-xs font-semibold transition-colors',
                                active
                                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                                    : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text',
                            )}
                        >
                            {cat.label}
                        </button>
                    );
                })}
            </div>

            {/* #dt-nixl: NIXL P->D KV Transfer Diagnostics */}
            {showSection('nixl') && (
                <section id="dt-nixl" className="scroll-mt-16 space-y-4">
                    <div className="flex items-center gap-1.5">
                        <SectionLabel tone="sky" className="mb-0">
                            NIXL P→D KV Transfer &amp; Interconnect Diagnostics
                        </SectionLabel>
                        <HelpTooltip
                            label="NIXL P->D section help"
                            align="start"
                            iconSize={13}
                            formula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹;  Effective_BW = (Σ rate(vllm:nixl_bytes_transferred_sum) * 8) / Σ (rate(vllm:nixl_xfer_time_seconds_count) * Latency_s) / 10⁹"
                        >
                            Evaluates disaggregated Prefill-to-Decode KV cache transfer throughput (Gb/s), volume-weighted effective transfer bandwidth, latency coupling, transport path efficiency, and transfer reliability.
                        </HelpTooltip>
                    </div>

                    {nixlView.available ? (
                        <Panel
                            title="NIXL KV Transfer Bandwidth & Interconnect Diagnostics"
                            alerts={sectionAlerts['dt-nixl']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting NIXL transfer telemetry…"
                            help="Evaluates disaggregated Prefill-to-Decode KV cache transfer throughput (Gb/s), volume-weighted effective transfer bandwidth, latency coupling, transport path efficiency, and transfer reliability."
                            helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹;  Effective_BW = (Σ rate(vllm:nixl_bytes_transferred_sum) * 8) / Σ (rate(vllm:nixl_xfer_time_seconds_count) * Latency_s) / 10⁹"
                            helpAlign="start"
                        >
                            <div className="space-y-5">
                                {(nixlView.diagnosis || nixlView.recommendations.length > 0) && (
                                    <div className="simulation-recommendation-box rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3.5 py-2.5 text-xs text-theme-text space-y-1.5">
                                        {nixlView.diagnosis && (
                                            <p className="leading-relaxed">
                                                <span className="simulation-recommendation-label font-semibold text-emerald-700 dark:text-emerald-300">
                                                    Interconnect Diagnosis:{' '}
                                                </span>
                                                {nixlView.diagnosis}
                                            </p>
                                        )}
                                        {nixlView.recommendations.length > 0 && (
                                            <ul className="list-disc pl-4 space-y-0.5 text-theme-muted">
                                                {nixlView.recommendations.map((rec, recIdx) => (
                                                    <li key={recIdx}>{rec}</li>
                                                ))}
                                            </ul>
                                        )}
                                    </div>
                                )}

                                <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
                                    <StatCard
                                        compact
                                        icon={<Network className="h-4 w-4" />}
                                        title="Aggregate NIXL Bandwidth"
                                        help="Mean cluster-wide NIXL KV-cache transfer throughput across serving workers in gigabits per second (Bytes/s × 8 / 10⁹)."
                                        helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹"
                                        value={ns.agg_bw_mean_gbps != null ? `${formatDecimal(ns.agg_bw_mean_gbps)} Gb/s` : '—'}
                                        details={[
                                            {
                                                label: 'Peak',
                                                value: ns.agg_bw_max_gbps != null ? `${formatDecimal(ns.agg_bw_max_gbps)} Gb/s` : '—',
                                                help: 'Peak aggregate NIXL transfer bandwidth observed in any scrape interval.',
                                                formula: 'Peak_Agg_BW = max_t(sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹)',
                                            },
                                            {
                                                label: 'P95',
                                                value: ns.agg_bw_p95_gbps != null ? `${formatDecimal(ns.agg_bw_p95_gbps)} Gb/s` : '—',
                                                help: '95th percentile aggregate NIXL transfer bandwidth across active scrapes.',
                                                formula: 'P95_Agg_BW = Percentile_95(sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹)',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Gauge className="h-4 w-4" />}
                                        title="Effective Transfer Bandwidth"
                                        help="Volume-weighted goodput per active KV transfer in Gb/s, isolating single-stream interconnect speed from concurrency."
                                        helpFormula="Effective_BW (Gb/s) = (Σ rate(vllm:nixl_bytes_transferred_sum[30s]) * 8) / Σ (rate(vllm:nixl_xfer_time_seconds_count[30s]) * Latency_s) / 10⁹"
                                        value={ns.effective_bw_gbps != null ? `${formatDecimal(ns.effective_bw_gbps)} Gb/s` : '—'}
                                        details={[
                                            {
                                                label: 'Latency Source',
                                                value: ns.effective_bw_latency_source ? displayName(ns.effective_bw_latency_source) : '—',
                                                help: 'Transfer latency statistic (mean or P50) used to compute concurrent transfer time.',
                                                formula: 'Latency_Source ∈ {Mean (_sum/_count), P50 (histogram_quantile)} from vllm:nixl_xfer_time_seconds',
                                            },
                                            {
                                                label: 'Concurrent Xfers',
                                                value: ns.concurrent_transfers_mean != null ? formatDecimal(ns.concurrent_transfers_mean) : '—',
                                                help: 'Average number of concurrent NIXL KV transfers in flight via Little’s Law.',
                                                formula: 'Concurrent_Transfers = sum(rate(vllm:nixl_xfer_time_seconds_count[30s])) × (Latency_ms / 1000)',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Layers className="h-4 w-4" />}
                                        title="Avg KV Payload / Transfer"
                                        help="Volume-weighted mean KV cache payload moved per NIXL transfer operation in decimal megabytes (10⁶ B)."
                                        helpFormula="Avg_Payload (MB) = (Σ rate(vllm:nixl_bytes_transferred_sum[30s]) / Σ rate(vllm:nixl_xfer_time_seconds_count[30s])) / 10⁶"
                                        value={ns.avg_payload_mb != null ? `${formatDecimal(ns.avg_payload_mb)} MB` : '—'}
                                        details={[
                                            {
                                                label: 'Mean Rate',
                                                value: ns.transfer_rate_mean_rps != null ? `${formatDecimal(ns.transfer_rate_mean_rps)} xfer/s` : '—',
                                                help: 'Mean completed NIXL transfer operations per second across the window.',
                                                formula: 'Transfer_Rate = mean_t(sum(rate(vllm:nixl_xfer_time_seconds_count[30s])))',
                                            },
                                            {
                                                label: 'Peak Rate',
                                                value: ns.transfer_rate_peak_rps != null ? `${formatDecimal(ns.transfer_rate_peak_rps)} xfer/s` : '—',
                                                help: 'Peak NIXL transfer operation rate observed in any scrape interval.',
                                                formula: 'Peak_Transfer_Rate = max_t(sum(rate(vllm:nixl_xfer_time_seconds_count[30s])))',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Activity className="h-4 w-4" />}
                                        title="NIXL Latency & TTFT Share"
                                        help="Median and P99 NIXL KV transfer latency (ms), share of client TTFT, and P99-to-P50 tail amplification."
                                        helpFormula="TTFT_Share (%) = (KV_Transfer_ms / Client_TTFT_ms) × 100;  Tail = P99 / P50  [vllm:nixl_xfer_time_seconds_bucket]"
                                        value={ns.latency_p50_ms != null
                                            ? `${formatDecimal(ns.latency_p50_ms)} / ${formatDecimal(ns.latency_p99_ms)} ms`
                                            : (ns.latency_mean_ms != null ? formatMilliseconds(ns.latency_mean_ms) : '—')}
                                        details={[
                                            {
                                                label: 'Share of TTFT',
                                                value: ns.kv_transfer_share_ttft_pct != null ? formatNumber(ns.kv_transfer_share_ttft_pct, '%') : '—',
                                                help: 'Share of Time-to-First-Token spent waiting on disaggregated KV transfer.',
                                                formula: 'TTFT_Share (%) = (min(α · vllm:nixl_xfer_time_seconds * 1000, D_TTFT) / TTFT_Stage_ms) × 100',
                                            },
                                            {
                                                label: 'P99 / P50 Tail',
                                                value: ns.tail_amplification != null ? `${formatDecimal(ns.tail_amplification)}x` : '—',
                                                help: 'Ratio of P99 to P50 NIXL transfer latency; values >= 2.5x can reflect variable KV payload sizes across prompt lengths as well as queuing or interconnect contention when effective transfer bandwidth degrades.',
                                                formula: 'Tail_Amplification = histogram_quantile(0.99, vllm:nixl_xfer_time_seconds_bucket) / histogram_quantile(0.50, vllm:nixl_xfer_time_seconds_bucket)',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<ShieldAlert className="h-4 w-4" />}
                                        title="Reliability & Backpressure"
                                        help="Integrated NIXL transfer errors and expired KV buffer requests indicating transport drops or decode backpressure."
                                        helpFormula="Success_Rate (%) = Transfer_RPS / (Transfer_RPS + sum(rate(vllm:nixl_num_failed_transfers[30s]))) × 100;  Totals = Σ Rate × Δt"
                                        helpAlign="end"
                                        tone={hasBackpressureErrors ? (nixlView.severity === 'critical' ? 'danger' : 'warning') : 'neutral'}
                                        value={ns.transfer_success_rate_pct != null
                                            ? `${formatDecimal(ns.transfer_success_rate_pct)}%`
                                            : (hasAnyReliabilityCounter
                                                ? `${formatCount((ns.failed_transfers_total ?? 0) + (ns.expired_requests_total ?? 0))} issues`
                                                : '—')}
                                        details={[
                                            {
                                                label: 'Expired KV Reqs',
                                                value: ns.expired_requests_total != null ? formatCount(ns.expired_requests_total) : '—',
                                                help: 'Integrated count of KV cache requests that expired waiting for remote transfer.',
                                                formula: 'Expired_KV_Reqs = Σ sum(rate(vllm:nixl_num_kv_expired_reqs[30s])) × Δt',
                                            },
                                            {
                                                label: 'Failed Xfers / Notifs',
                                                value: `${ns.failed_transfers_total != null ? formatCount(ns.failed_transfers_total) : '—'} / ${ns.failed_notifications_total != null ? formatCount(ns.failed_notifications_total) : '—'}`,
                                                help: 'Integrated counts of failed NIXL KV transfers and failed completion notifications.',
                                                formula: 'Failed_Totals = Σ (sum(rate(vllm:nixl_num_failed_transfers[30s])) + sum(rate(vllm:nixl_num_failed_notifications[30s]))) × Δt',
                                            },
                                        ]}
                                    />
                                </div>

                                {/* Chart A Row: Time-Synchronized Single-Axis Bandwidth & Transfer Latency Timelines */}
                                <div className="grid min-w-0 gap-6 xl:grid-cols-2">
                                    <ChartContainer
                                        className="min-w-0"
                                        title="NIXL Bandwidth over Time"
                                        subtitle={hasContainerNet
                                            ? 'Aggregate & effective NIXL bandwidth with container kernel net max(TX,RX) (Gb/s)'
                                            : 'Aggregate & effective NIXL transfer bandwidth (Gb/s)'}
                                        help="Compares cluster aggregate NIXL KV transfer throughput, volume-weighted effective single-transfer bandwidth, and optional container kernel network traffic (Gb/s) over elapsed time."
                                        helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹;  Effective_BW = (Σ rate(vllm:nixl_bytes_transferred_sum) * 8) / Σ (rate(vllm:nixl_xfer_time_seconds_count) * Latency_s) / 10⁹"
                                        helpAlign="start"
                                        zoom={hasNixlBwSeries ? nixlZoom : undefined}
                                    >
                                        {hasNixlBwSeries ? (
                                            <>
                                                <TimeAxisZoomViewport zoom={nixlZoom} className="h-64 w-full">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <ComposedChart data={visibleNixlSeries} margin={nixlBounds.margin} syncId="nixl-timeline">
                                                            <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                            <XAxis
                                                                dataKey="t"
                                                                type="number"
                                                                domain={nixlZoom.xDomain}
                                                                allowDataOverflow={nixlZoom.isZoomed}
                                                                tickFormatter={(v) => `${formatNumber(v)}s`}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                            />
                                                            <YAxis
                                                                width={54}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                                label={{ value: 'Gb/s', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                            />
                                                            <Tooltip
                                                                cursor={LINE_TOOLTIP_CURSOR}
                                                                content={<NixlBandwidthTimelineTooltip palette={palette} />}
                                                            />
                                                            {renderPhaseOverlays(nixlBounds, palette, warmupSeconds, dispatchDurationSeconds, nixlZoom)}
                                                            <Area
                                                                type="monotone"
                                                                dataKey="agg_bw_gbps"
                                                                name="Aggregate NIXL Bandwidth (Gb/s)"
                                                                stroke={chartSeries[0]}
                                                                fill={chartSeries[0]}
                                                                fillOpacity={0.18}
                                                                strokeWidth={2}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                            <Line
                                                                type="monotone"
                                                                dataKey="effective_bw_gbps"
                                                                name="Effective Transfer Bandwidth (Gb/s)"
                                                                stroke={lineSeries[1]}
                                                                strokeWidth={2}
                                                                strokeDasharray="5 3"
                                                                dot={false}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                            {hasContainerNet && (
                                                                <Line
                                                                    type="monotone"
                                                                    dataKey="container_net_dir_gbps"
                                                                    name="Container Net max(TX,RX) (Gb/s)"
                                                                    stroke={lineSeries[2]}
                                                                    strokeWidth={1.75}
                                                                    strokeDasharray="2 2"
                                                                    dot={false}
                                                                    connectNulls
                                                                    isAnimationActive={false}
                                                                />
                                                            )}
                                                        </ComposedChart>
                                                    </ResponsiveContainer>
                                                </TimeAxisZoomViewport>
                                                <ChartLegend
                                                    className="mt-3"
                                                    entries={[
                                                        { label: 'Aggregate NIXL Bandwidth (Gb/s)', color: chartSeries[0] },
                                                        { label: 'Effective Transfer Bandwidth (Gb/s)', color: lineSeries[1] },
                                                        ...(hasContainerNet ? [{ label: 'Container Net max(TX,RX) (Gb/s)', color: lineSeries[2] }] : []),
                                                    ]}
                                                />
                                            </>
                                        ) : isComputing ? (
                                            <div className="min-h-[160px]" />
                                        ) : (
                                            <EmptyState
                                                title="NIXL bandwidth time series unavailable"
                                                message="Per-interval NIXL throughput series was not recorded; summary KPIs above reflect cluster aggregates."
                                            />
                                        )}
                                    </ChartContainer>

                                    <ChartContainer
                                        className="min-w-0"
                                        title="NIXL Transfer Latency over Time"
                                        subtitle="Per-interval P50 and P99 NIXL KV transfer latency (ms)"
                                        help="Tracks median (P50) and tail (P99) NIXL Prefill-to-Decode KV cache transfer latency (ms) over elapsed time. Widening P50-to-P99 gaps can reflect heterogeneous KV payload sizes across prompt lengths; pair with Effective Transfer Bandwidth to distinguish payload variance from interconnect contention."
                                        helpFormula="Pq = histogram_quantile(q, sum by (le) (rate(vllm:nixl_xfer_time_seconds_bucket[30s]))) * 1000  (q ∈ {0.50, 0.99})"
                                        helpAlign="start"
                                        zoom={hasNixlLatSeries ? nixlZoom : undefined}
                                    >
                                        {hasNixlLatSeries ? (
                                            <>
                                                <TimeAxisZoomViewport zoom={nixlZoom} className="h-64 w-full">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <LineChart data={visibleNixlSeries} margin={nixlBounds.margin} syncId="nixl-timeline">
                                                            <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                            <XAxis
                                                                dataKey="t"
                                                                type="number"
                                                                domain={nixlZoom.xDomain}
                                                                allowDataOverflow={nixlZoom.isZoomed}
                                                                tickFormatter={(v) => `${formatNumber(v)}s`}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                            />
                                                            <YAxis
                                                                width={52}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                                label={{ value: 'ms', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                            />
                                                            <Tooltip
                                                                cursor={LINE_TOOLTIP_CURSOR}
                                                                content={<NixlLatencyTimelineTooltip palette={palette} />}
                                                            />
                                                            {renderPhaseOverlays(nixlBounds, palette, warmupSeconds, dispatchDurationSeconds, nixlZoom)}
                                                            <Line
                                                                type="monotone"
                                                                dataKey="latency_p50_ms"
                                                                name="NIXL Latency P50 (ms)"
                                                                stroke={lineSeries[0]}
                                                                strokeWidth={2}
                                                                dot={false}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                            <Line
                                                                type="monotone"
                                                                dataKey="latency_p99_ms"
                                                                name="NIXL Latency P99 (ms)"
                                                                stroke={lineSeries[1]}
                                                                strokeWidth={2}
                                                                strokeDasharray="4 3"
                                                                dot={false}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        </LineChart>
                                                    </ResponsiveContainer>
                                                </TimeAxisZoomViewport>
                                                <ChartLegend
                                                    className="mt-3"
                                                    entries={[
                                                        { label: 'NIXL Latency P50 (ms)', color: lineSeries[0] },
                                                        { label: 'NIXL Latency P99 (ms)', color: lineSeries[1] },
                                                    ]}
                                                />
                                            </>
                                        ) : isComputing ? (
                                            <div className="min-h-[160px]" />
                                        ) : (
                                            <EmptyState
                                                title="NIXL latency time series unavailable"
                                                message="Per-interval NIXL transfer latency quantiles (P50/P99) were not recorded for this run."
                                            />
                                        )}
                                    </ChartContainer>
                                </div>

                                {/* Chart B Row: Bandwidth vs Latency Coupling + Per-Pod NIXL or Transport/Reliability Summary */}
                                <div className="grid min-w-0 gap-6 xl:grid-cols-2">
                                    <ChartContainer
                                        className="min-w-0"
                                        title="NIXL Bandwidth vs Transfer Latency Coupling"
                                        subtitle="Transfer latency (P50 & P99 ms) grouped across aggregate NIXL bandwidth buckets"
                                        help="Bins active scrapes by aggregate NIXL bandwidth (Gb/s) to compare transfer latency and effective single-transfer bandwidth across load levels. Rising latency without falling effective bandwidth reflects larger KV payloads rather than fabric saturation."
                                        helpFormula="Slope_Ratio = Highest_Bucket_Latency / Lowest_Bucket_Latency  [vllm:nixl_xfer_time_seconds_bucket vs vllm:nixl_bytes_transferred_sum]"
                                        helpAlign="start"
                                    >
                                        {nixlView.couplingBuckets.length > 0 ? (
                                            <>
                                                <div className="h-52 w-full">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <ComposedChart data={nixlView.couplingBuckets} barCategoryGap="25%" margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                                                            <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                            <XAxis dataKey="label" tick={AXIS_TICK} stroke="var(--border-color)" />
                                                            <YAxis
                                                                width={52}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                                label={{ value: 'ms', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                            />
                                                            <Tooltip
                                                                cursor={BAR_TOOLTIP_CURSOR}
                                                                content={<NixlCouplingTooltip palette={palette} />}
                                                            />
                                                            <Bar
                                                                dataKey="latency_p50_ms"
                                                                name="Latency P50 (ms)"
                                                                fill={chartSeries[0]}
                                                                radius={[6, 6, 0, 0]}
                                                                maxBarSize={42}
                                                                isAnimationActive={false}
                                                            />
                                                            <Bar
                                                                dataKey="latency_p99_ms"
                                                                name="Latency P99 (ms)"
                                                                fill={chartSeries[1]}
                                                                radius={[6, 6, 0, 0]}
                                                                maxBarSize={42}
                                                                isAnimationActive={false}
                                                            />
                                                        </ComposedChart>
                                                    </ResponsiveContainer>
                                                </div>
                                                <ChartLegend
                                                    className="mt-3"
                                                    entries={[
                                                        { label: 'Latency P50 (ms)', color: chartSeries[0] },
                                                        { label: 'Latency P99 (ms)', color: chartSeries[1] },
                                                    ]}
                                                />
                                            </>
                                        ) : isComputing ? (
                                            <div className="min-h-[160px]" />
                                        ) : (
                                            <EmptyState
                                                title="Coupling buckets unavailable"
                                                message="At least one active NIXL sample with bandwidth and latency telemetry is required."
                                            />
                                        )}
                                    </ChartContainer>

                                    {showPerPodChart ? (
                                        <ChartContainer
                                            className="min-w-0"
                                            title="Per-Pod NIXL Bandwidth"
                                            subtitle={pp.hotspot_pod
                                                ? `Mean per-pod NIXL transfer bandwidth (Gb/s); hotspot: ${pp.hotspot_pod}`
                                                : 'Mean per-pod NIXL transfer bandwidth (Gb/s)'}
                                            help="Compares mean NIXL KV transfer bandwidth across individual serving pods to surface NIC hotspots or cross-node skew."
                                            helpFormula="Pod_Skew = max_pod(Mean_Gb/s) / min_pod(Mean_Gb/s)  [sum by (pod) (rate(vllm:nixl_bytes_transferred_sum[30s]))]"
                                            helpAlign="end"
                                        >
                                            <div className="h-52 w-full">
                                                <ResponsiveContainer width="100%" height="100%">
                                                    <BarChart
                                                        data={perPodBars}
                                                        layout="vertical"
                                                        barCategoryGap="22%"
                                                        margin={{ top: 6, right: 20, left: 8, bottom: 4 }}
                                                    >
                                                        <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" horizontal={false} />
                                                        <XAxis
                                                            type="number"
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                            tickFormatter={(v) => `${formatNumber(v)}`}
                                                        />
                                                        <YAxis
                                                            type="category"
                                                            dataKey="pod"
                                                            width={132}
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                        />
                                                        <Tooltip
                                                            cursor={BAR_TOOLTIP_CURSOR}
                                                            content={<NixlPerPodTooltip palette={palette} />}
                                                        />
                                                        <Bar
                                                            dataKey="mean_gbps"
                                                            name="Mean NIXL Bandwidth (Gb/s)"
                                                            fill={chartSeries[0]}
                                                            radius={[0, 6, 6, 0]}
                                                            maxBarSize={28}
                                                            isAnimationActive={false}
                                                        />
                                                    </BarChart>
                                                </ResponsiveContainer>
                                            </div>
                                        </ChartContainer>
                                    ) : (
                                        <ChartContainer
                                            className="min-w-0"
                                            title="Transport & Reliability Diagnostics"
                                            subtitle="Kernel-network transport signal vs NIXL throughput and transfer error breakdown"
                                            help="Summarizes the container kernel-network vs NIXL transfer comparison alongside expired KV requests and failed transfer counters."
                                            helpFormula="Kernel_Net_Ratio = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) / sum(rate(vllm:nixl_bytes_transferred_sum[30s]))"
                                            helpAlign="end"
                                        >
                                            <div className="space-y-3 text-xs">
                                                <div className="grid grid-cols-2 gap-2.5">
                                                    <div className="rounded-lg border border-theme-border bg-theme-card p-2.5">
                                                        <div className="text-[11px] text-theme-muted">NIXL Mean Bandwidth</div>
                                                        <div className="mt-0.5 font-mono font-semibold text-theme-text">
                                                            {ts.nixl_mean_gbps != null ? `${formatDecimal(ts.nixl_mean_gbps)} Gb/s` : '—'}
                                                        </div>
                                                    </div>
                                                    <div className="rounded-lg border border-theme-border bg-theme-card p-2.5">
                                                        <div className="text-[11px] text-theme-muted">Container Net max(TX, RX)</div>
                                                        <div className="mt-0.5 font-mono font-semibold text-theme-text">
                                                            {ts.container_dir_mean_gbps != null ? `${formatDecimal(ts.container_dir_mean_gbps)} Gb/s` : '—'}
                                                        </div>
                                                    </div>
                                                    <div className="rounded-lg border border-theme-border bg-theme-card p-2.5">
                                                        <div className="text-[11px] text-theme-muted">Kernel Net / NIXL Ratio</div>
                                                        <div className="mt-0.5 font-mono font-semibold text-theme-text">
                                                            {ts.kernel_net_to_nixl_ratio != null ? formatDecimal(ts.kernel_net_to_nixl_ratio) : '—'}
                                                        </div>
                                                    </div>
                                                    <div className="rounded-lg border border-theme-border bg-theme-card p-2.5">
                                                        <div className="text-[11px] text-theme-muted">Transfer Success Rate</div>
                                                        <div className="mt-0.5 font-mono font-semibold text-theme-text">
                                                            {ns.transfer_success_rate_pct != null ? `${formatDecimal(ns.transfer_success_rate_pct)}%` : '—'}
                                                        </div>
                                                    </div>
                                                </div>
                                                <div className="rounded-lg border border-theme-border bg-theme-card px-3 py-2 text-[11px] text-theme-muted">
                                                    {pp.reason || 'Per-pod NIXL bandwidth metrics were not collected for this run.'}
                                                </div>
                                            </div>
                                        </ChartContainer>
                                    )}
                                </div>
                            </div>
                        </Panel>
                    ) : isComputing ? (
                        <Panel
                            title="NIXL KV Transfer Bandwidth & Interconnect Diagnostics"
                            alerts={sectionAlerts['dt-nixl']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting NIXL transfer telemetry…"
                            help="Analyzes disaggregated Prefill-to-Decode KV cache transfer throughput, effective single-transfer bandwidth, latency coupling, and interconnect transport efficiency."
                            helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹"
                            helpAlign="start"
                        >
                            <div className="min-h-[160px]" />
                        </Panel>
                    ) : nixlView.showSection ? (
                        <Panel
                            title="NIXL KV Transfer Bandwidth & Interconnect Diagnostics"
                            alerts={sectionAlerts['dt-nixl']}
                            tone="subtle"
                            help="Analyzes disaggregated Prefill-to-Decode KV cache transfer throughput, effective single-transfer bandwidth, latency coupling, and interconnect transport efficiency."
                            helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹"
                            helpAlign="start"
                        >
                            <p className="text-xs text-theme-muted">
                                NIXL KV transfer metrics were not collected for this disaggregated run.
                            </p>
                        </Panel>
                    ) : (
                        <Panel
                            title="NIXL KV Transfer Bandwidth & Interconnect Diagnostics"
                            alerts={sectionAlerts['dt-nixl']}
                            tone="subtle"
                            help="Analyzes disaggregated Prefill-to-Decode KV cache transfer throughput, effective single-transfer bandwidth, latency coupling, and interconnect transport efficiency."
                            helpFormula="Agg_BW (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹"
                            helpAlign="start"
                        >
                            <EmptyState
                                icon={<Network className="h-7 w-7" />}
                                title="NIXL P→D transfer inactive"
                                message="NIXL P→D KV transfer is not active on aggregated deployments (no disaggregated prefill/decode pools detected)."
                            />
                        </Panel>
                    )}
                </section>
            )}

            {/* #dt-offload: Hierarchical KV Cache Tier Offload & Restore */}
            {showSection('offload') && (
                <section id="dt-offload" className="scroll-mt-16 space-y-4">
                    <div className="flex items-center gap-1.5">
                        <SectionLabel tone="emerald" className="mb-0">
                            Hierarchical KV Cache Tier Offload &amp; Restore
                        </SectionLabel>
                        <HelpTooltip
                            label="Hierarchical KV offload help"
                            align="start"
                            iconSize={13}
                            formula='Offload_Rate = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"}[1m])) / 2²⁰ (MiB/s);  Duty_Cycle (%) = sum(rate(vllm:kv_offload_total_time_total[1m])) * 100'
                        >
                            Tracks KV-cache data movement throughput, active duty cycle, external KV token reuse rate, and optional lookup sync latency across hierarchical CPU/NVMe offload tiers.
                        </HelpTooltip>
                    </div>

                    {offloadView.available ? (
                        <Panel
                            title="KV Tier Offload & Restore Transfer"
                            alerts={sectionAlerts['dt-offload']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting KV offload telemetry…"
                            help="Measures hierarchical KV-cache offload and restore bandwidth alongside engine time spent transferring blocks and external KV prefix-hit throughput."
                            helpFormula='Offload = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"}[1m]));  Restore = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~".*_to_GPU"}[1m]))  [MiB/s = / 2²⁰; GB/s = / 10⁹];  Duty (%) = sum(rate(vllm:kv_offload_total_time_total[1m])) * 100'
                            helpAlign="start"
                        >
                            <div className="space-y-5">
                                <div className={cn('grid gap-4 sm:grid-cols-2', os.lookup_latency_p95_ms !== null ? 'xl:grid-cols-5' : 'xl:grid-cols-4')}>
                                    <StatCard
                                        compact
                                        icon={<Database className="h-4 w-4" />}
                                        title="KV Offload Throughput"
                                        help="Mean KV-cache offload bandwidth from accelerator memory to secondary CPU/NVMe tiers (MiB/s and decimal GB/s)."
                                        helpFormula='Offload_MiB/s = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"}[1m])) / 2²⁰  [fallback: vllm:kv_offload_store_bytes_total]'
                                        value={os.offload_mean_mibs != null
                                            ? `${formatDecimal(os.offload_mean_mibs)} MiB/s`
                                            : (os.offloaded_bytes != null ? (formatBytes(os.offloaded_bytes) || '0 B') : '—')}
                                        details={[
                                            {
                                                label: 'Peak',
                                                value: os.offload_peak_mibs != null ? `${formatDecimal(os.offload_peak_mibs)} MiB/s` : '—',
                                                help: 'Peak KV-cache offload bandwidth observed in any scrape interval.',
                                                formula: 'Peak_Offload = max_t(sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"}[1m])) / 2²⁰)',
                                            },
                                            {
                                                label: 'Mean / Peak GB/s',
                                                value: os.offload_mean_gbps != null || os.offload_peak_gbps != null
                                                    ? `${os.offload_mean_gbps != null ? formatDecimal(os.offload_mean_gbps) : '—'} / ${os.offload_peak_gbps != null ? formatDecimal(os.offload_peak_gbps) : '—'} GB/s`
                                                    : '—',
                                                help: 'Storage/PCIe tier offload throughput in decimal gigabytes per second (10⁹ B/s); network and NIXL panels report Gb/s.',
                                                formula: 'GB/s = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"}[1m])) / 10⁹',
                                            },
                                            {
                                                label: 'Total Offloaded',
                                                value: os.offloaded_bytes != null ? (formatBytes(os.offloaded_bytes) || '0 B') : '—',
                                                help: 'Cumulative KV-cache volume offloaded over the run.',
                                                formula: 'Total_Offloaded = Δ sum(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*"})',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Database className="h-4 w-4" />}
                                        title="KV Restore Throughput"
                                        help="Mean KV-cache restore bandwidth from secondary CPU/NVMe tiers back into accelerator memory on prefix hits."
                                        helpFormula='Restore_MiB/s = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~".*_to_GPU"}[1m])) / 2²⁰  [fallback: vllm:kv_offload_load_bytes_total]'
                                        value={os.restore_mean_mibs != null
                                            ? `${formatDecimal(os.restore_mean_mibs)} MiB/s`
                                            : (os.restored_bytes != null ? (formatBytes(os.restored_bytes) || '0 B') : '—')}
                                        details={[
                                            {
                                                label: 'Peak',
                                                value: os.restore_peak_mibs != null ? `${formatDecimal(os.restore_peak_mibs)} MiB/s` : '—',
                                                help: 'Peak KV-cache restore bandwidth observed in any scrape interval.',
                                                formula: 'Peak_Restore = max_t(sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~".*_to_GPU"}[1m])) / 2²⁰)',
                                            },
                                            {
                                                label: 'Mean / Peak GB/s',
                                                value: os.restore_mean_gbps != null || os.restore_peak_gbps != null
                                                    ? `${os.restore_mean_gbps != null ? formatDecimal(os.restore_mean_gbps) : '—'} / ${os.restore_peak_gbps != null ? formatDecimal(os.restore_peak_gbps) : '—'} GB/s`
                                                    : '—',
                                                help: 'Storage/PCIe tier restore throughput in decimal gigabytes per second (10⁹ B/s); network and NIXL panels report Gb/s.',
                                                formula: 'GB/s = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~".*_to_GPU"}[1m])) / 10⁹',
                                            },
                                            {
                                                label: 'Total Restored',
                                                value: os.restored_bytes != null ? (formatBytes(os.restored_bytes) || '0 B') : '—',
                                                help: 'Cumulative KV-cache volume restored over the run.',
                                                formula: 'Total_Restored = Δ sum(vllm:kv_offload_total_bytes_total{transfer_type=~".*_to_GPU"})',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Clock3 className="h-4 w-4" />}
                                        title="Offload / Restore Duty Cycle"
                                        help="Percentage of wall-clock engine time spent executing KV offload and restore transfers (time_seconds_per_second × 100)."
                                        helpFormula='Duty_Cycle (%) = sum(rate(vllm:kv_offload_total_time_total{transfer_type=~"GPU_to_.*|.*_to_GPU"}[1m])) * 100  [fallback: vllm:kv_offload_{store|load}_time_total]'
                                        value={os.offload_duty_mean_pct != null || os.restore_duty_mean_pct != null
                                            ? `${os.offload_duty_mean_pct != null ? formatDecimal(os.offload_duty_mean_pct) : '—'}% / ${os.restore_duty_mean_pct != null ? formatDecimal(os.restore_duty_mean_pct) : '—'}%`
                                            : '—'}
                                        details={[
                                            {
                                                label: 'Peak Offload %',
                                                value: os.offload_duty_peak_pct != null ? `${formatDecimal(os.offload_duty_peak_pct)}%` : '—',
                                                help: 'Maximum offload transfer duty cycle observed in any scrape interval.',
                                                formula: 'Peak_Offload_Duty = max_t(sum(rate(vllm:kv_offload_total_time_total{transfer_type=~"GPU_to_.*"}[1m])) * 100)',
                                            },
                                            {
                                                label: 'Peak Restore %',
                                                value: os.restore_duty_peak_pct != null ? `${formatDecimal(os.restore_duty_peak_pct)}%` : '—',
                                                help: 'Maximum restore transfer duty cycle observed in any scrape interval.',
                                                formula: 'Peak_Restore_Duty = max_t(sum(rate(vllm:kv_offload_total_time_total{transfer_type=~".*_to_GPU"}[1m])) * 100)',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Gauge className="h-4 w-4" />}
                                        title="External KV Token Rate"
                                        help="Prompt token throughput served from external or offloaded KV tiers rather than local accelerator memory or recompute."
                                        helpFormula='External_KV_Rate (tok/s) = sum(rate(vllm:prompt_tokens_by_source_total{source="external_kv_transfer"}[30s]))'
                                        helpAlign={os.lookup_latency_p95_ms === null ? 'end' : 'center'}
                                        value={os.external_kv_tps_mean != null ? `${formatNumber(os.external_kv_tps_mean)} tok/s` : '—'}
                                        details={[
                                            {
                                                label: 'Peak Rate',
                                                value: os.external_kv_tps_peak != null ? `${formatNumber(os.external_kv_tps_peak)} tok/s` : '—',
                                                help: 'Peak external KV prompt token rate observed in any scrape interval.',
                                                formula: 'Peak_External_KV = max_t(sum(rate(vllm:prompt_tokens_by_source_total{source="external_kv_transfer"}[30s])))',
                                            },
                                        ]}
                                    />
                                    {os.lookup_latency_p95_ms !== null && (
                                        <StatCard
                                            compact
                                            icon={<Activity className="h-4 w-4" />}
                                            title="External KV Lookup P95"
                                            help="95th percentile latency for querying and synchronizing offloaded KV-cache entries across offload tiers (ms)."
                                            helpFormula="Lookup_P95 = histogram_quantile(0.95, sum by (le) (rate(vllm:kv_offload_lookup_sync_delay_seconds_bucket[1m]))) * 1000"
                                            helpAlign="end"
                                            value={formatMilliseconds(os.lookup_latency_p95_ms)}
                                            details={[
                                                {
                                                    label: 'Peak P95',
                                                    value: os.lookup_latency_p95_max_ms != null ? formatMilliseconds(os.lookup_latency_p95_max_ms) : '—',
                                                    help: 'Peak 95th percentile offload lookup latency observed in any scrape interval.',
                                                    formula: 'Peak_Lookup_P95 = max_t(histogram_quantile(0.95, sum by (le) (rate(vllm:kv_offload_lookup_sync_delay_seconds_bucket[1m]))) * 1000)',
                                                },
                                            ]}
                                        />
                                    )}
                                </div>

                                <div className="grid min-w-0 gap-6 xl:grid-cols-2">
                                    <ChartContainer
                                        className="min-w-0"
                                        title="KV Offload vs Restore Throughput over Time"
                                        subtitle="Hierarchical KV-cache offload and restore transfer rates (MiB/s)"
                                        help="Tracks KV-cache offload and restore bandwidth in MiB/s over elapsed time, revealing write-vs-read balance and bursts."
                                        helpFormula='Throughput(t) = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*|.*_to_GPU"}[1m])) / 2²⁰  (MiB/s)'
                                        helpAlign="start"
                                        zoom={offloadView.hasThroughputSeries ? offloadThrZoom : undefined}
                                    >
                                        {offloadView.hasThroughputSeries ? (
                                            <>
                                                <TimeAxisZoomViewport zoom={offloadThrZoom} className="h-56 w-full">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <LineChart data={visibleOffloadThrSeries} margin={offloadBounds.margin}>
                                                            <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                            <XAxis
                                                                dataKey="t"
                                                                type="number"
                                                                domain={offloadThrZoom.xDomain}
                                                                allowDataOverflow={offloadThrZoom.isZoomed}
                                                                tickFormatter={(v) => `${formatNumber(v)}s`}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                            />
                                                            <YAxis
                                                                width={56}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                                label={{ value: 'MiB/s', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                            />
                                                            <Tooltip
                                                                cursor={LINE_TOOLTIP_CURSOR}
                                                                content={<OffloadRateTooltip unit=" MiB/s" />}
                                                            />
                                                            {renderPhaseOverlays(offloadBounds, palette, warmupSeconds, dispatchDurationSeconds, offloadThrZoom)}
                                                            <Line
                                                                type="monotone"
                                                                dataKey="offload_mibs"
                                                                name="KV Offload (MiB/s)"
                                                                stroke={lineSeries[0]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleOffloadThrSeries, 'offload_mibs', lineSeries[0])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                            <Line
                                                                type="monotone"
                                                                dataKey="restore_mibs"
                                                                name="KV Restore (MiB/s)"
                                                                stroke={lineSeries[1]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleOffloadThrSeries, 'restore_mibs', lineSeries[1])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        </LineChart>
                                                    </ResponsiveContainer>
                                                </TimeAxisZoomViewport>
                                                <ChartLegend
                                                    className="mt-3"
                                                    entries={[
                                                        { label: 'KV Offload (MiB/s)', color: lineSeries[0] },
                                                        { label: 'KV Restore (MiB/s)', color: lineSeries[1] },
                                                    ]}
                                                />
                                            </>
                                        ) : isComputing ? (
                                            <div className="min-h-[160px]" />
                                        ) : (
                                            <EmptyState
                                                title="No offload throughput time series"
                                                message="Per-interval KV offload and restore throughput metrics were not recorded."
                                            />
                                        )}
                                    </ChartContainer>

                                    <ChartContainer
                                        className="min-w-0"
                                        title={activeSecondaryChart === 'lookup'
                                            ? 'External KV Lookup Latency (P95) over Time'
                                            : 'Offload / Restore Duty Cycle over Time'}
                                        subtitle={activeSecondaryChart === 'lookup'
                                            ? '95th percentile external KV tier lookup synchronization delay (ms)'
                                            : 'Percentage of wall-clock engine time spent offloading or restoring KV blocks (%)'}
                                        help={activeSecondaryChart === 'lookup'
                                            ? 'Tracks 95th percentile lookup synchronization latency (ms) when querying external KV offload stores.'
                                            : 'Tracks offload and restore duty cycle (%) over elapsed time to show whether tier transfers stall serving loops.'}
                                        helpFormula={activeSecondaryChart === 'lookup'
                                            ? 'Lookup_P95(t) = histogram_quantile(0.95, sum by (le) (rate(vllm:kv_offload_lookup_sync_delay_seconds_bucket[1m]))) * 1000'
                                            : 'Duty_Cycle(t) (%) = sum(rate(vllm:kv_offload_total_time_total{transfer_type=~"GPU_to_.*|.*_to_GPU"}[1m])) * 100'}
                                        helpAlign="end"
                                        zoom={hasActiveSecondaryChart ? offloadSecZoom : undefined}
                                        actions={offloadView.hasDutySeries && offloadView.hasLookupSeries ? (
                                            <ToggleGroup
                                                value={activeSecondaryChart}
                                                onChange={setOffloadSecondaryMode}
                                                options={[
                                                    { value: 'duty', label: 'Duty Cycle (%)' },
                                                    { value: 'lookup', label: 'Lookup P95 (ms)' },
                                                ]}
                                            />
                                        ) : null}
                                    >
                                        {activeSecondaryChart === 'lookup' && offloadView.hasLookupSeries ? (
                                            <TimeAxisZoomViewport zoom={offloadSecZoom} className="h-56 w-full">
                                                <ResponsiveContainer width="100%" height="100%">
                                                    <LineChart data={visibleOffloadSecSeries} margin={offloadBounds.margin}>
                                                        <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                        <XAxis
                                                            dataKey="t"
                                                            type="number"
                                                            domain={offloadSecZoom.xDomain}
                                                            allowDataOverflow={offloadSecZoom.isZoomed}
                                                            tickFormatter={(v) => `${formatNumber(v)}s`}
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                        />
                                                        <YAxis
                                                            width={52}
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                            label={{ value: 'ms', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                        />
                                                        <Tooltip
                                                            cursor={LINE_TOOLTIP_CURSOR}
                                                            content={<OffloadRateTooltip unit=" ms" />}
                                                        />
                                                        {renderPhaseOverlays(offloadBounds, palette, warmupSeconds, dispatchDurationSeconds, offloadSecZoom)}
                                                        <Line
                                                            type="monotone"
                                                            dataKey="lookup_latency_p95_ms"
                                                            name="Lookup Latency P95 (ms)"
                                                            stroke={lineSeries[0]}
                                                            strokeWidth={2}
                                                            dot={sparseDotProp(visibleOffloadSecSeries, 'lookup_latency_p95_ms', lineSeries[0])}
                                                            connectNulls
                                                            isAnimationActive={false}
                                                        />
                                                    </LineChart>
                                                </ResponsiveContainer>
                                            </TimeAxisZoomViewport>
                                        ) : offloadView.hasDutySeries ? (
                                            <>
                                                <TimeAxisZoomViewport zoom={offloadSecZoom} className="h-56 w-full">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <LineChart data={visibleOffloadSecSeries} margin={offloadBounds.margin}>
                                                            <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                            <XAxis
                                                                dataKey="t"
                                                                type="number"
                                                                domain={offloadSecZoom.xDomain}
                                                                allowDataOverflow={offloadSecZoom.isZoomed}
                                                                tickFormatter={(v) => `${formatNumber(v)}s`}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                            />
                                                            <YAxis
                                                                width={50}
                                                                tick={AXIS_TICK}
                                                                stroke="var(--border-color)"
                                                                label={{ value: '%', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                            />
                                                            <Tooltip
                                                                cursor={LINE_TOOLTIP_CURSOR}
                                                                content={<OffloadRateTooltip unit="%" />}
                                                            />
                                                            {renderPhaseOverlays(offloadBounds, palette, warmupSeconds, dispatchDurationSeconds, offloadSecZoom)}
                                                            <Line
                                                                type="monotone"
                                                                dataKey="offload_duty_pct"
                                                                name="Offload Duty (%)"
                                                                stroke={lineSeries[0]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleOffloadSecSeries, 'offload_duty_pct', lineSeries[0])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                            <Line
                                                                type="monotone"
                                                                dataKey="restore_duty_pct"
                                                                name="Restore Duty (%)"
                                                                stroke={lineSeries[1]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleOffloadSecSeries, 'restore_duty_pct', lineSeries[1])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        </LineChart>
                                                    </ResponsiveContainer>
                                                </TimeAxisZoomViewport>
                                                <ChartLegend
                                                    className="mt-3"
                                                    entries={[
                                                        { label: 'Offload Duty (%)', color: lineSeries[0] },
                                                        { label: 'Restore Duty (%)', color: lineSeries[1] },
                                                    ]}
                                                />
                                            </>
                                        ) : isComputing ? (
                                            <div className="min-h-[160px]" />
                                        ) : (
                                            <EmptyState
                                                title="Duty cycle series unavailable"
                                                message="Per-interval offload/restore duty cycle and lookup latency metrics were not recorded."
                                            />
                                        )}
                                    </ChartContainer>
                                </div>
                            </div>
                        </Panel>
                    ) : (
                        <Panel
                            title="KV Tier Offload & Restore Transfer"
                            alerts={sectionAlerts['dt-offload']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting KV offload telemetry…"
                            help="Measures hierarchical KV-cache offload and restore bandwidth alongside engine time spent transferring blocks and external KV prefix-hit throughput."
                            helpFormula='Offload/Restore = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*|.*_to_GPU"}[1m]))  [MiB/s = / 2²⁰; GB/s = / 10⁹]'
                            helpAlign="start"
                        >
                            {isComputing ? (
                                <div className="min-h-[160px]" />
                            ) : (
                                <EmptyState
                                    icon={<Database className="h-7 w-7" />}
                                    title="KV offload & restore metrics unavailable"
                                    message="Hierarchical KV tier offload and restore telemetry was not collected for this run."
                                />
                            )}
                        </Panel>
                    )}
                </section>
            )}

            {/* #dt-network: Network Data Plane & RDMA Bypass Verification */}
            {showSection('network') && (
                <section id="dt-network" className="scroll-mt-16 space-y-4">
                    <div className="flex items-center gap-1.5">
                        <SectionLabel tone="violet" className="mb-0">
                            Engine &amp; Pod Network Data Plane vs Application Transfer
                        </SectionLabel>
                        <HelpTooltip
                            label="Network data plane section help"
                            align="start"
                            iconSize={13}
                            formula="Kernel_Net_Ratio = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) / sum(rate(vllm:nixl_bytes_transferred_sum[30s]))"
                        >
                            Overlays container kernel socket TX/RX and host NIC traffic against application-level NIXL and KV tier transfers (Gb/s) to verify kernel-bypass RDMA vs TCP fallback.
                        </HelpTooltip>
                    </div>

                    {netView.available ? (
                        <Panel
                            title="Network Data Plane & RDMA Bypass Verification"
                            alerts={sectionAlerts['dt-network']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting network data plane telemetry…"
                            help="Compares kernel-level pod and host network interface counters against NIXL and KV-tier application transfer throughput in Gb/s."
                            helpFormula="Kernel_Net_Ratio = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) / sum(rate(vllm:nixl_bytes_transferred_sum[30s]));  Bypass < 0.35"
                            helpAlign="start"
                            actions={onSelectTab ? (
                                <Button
                                    variant="ghost"
                                    size="xs"
                                    className="simulation-nav-link"
                                    onClick={() => onSelectTab('system')}
                                >
                                    View Host NICs in System
                                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                                </Button>
                            ) : null}
                        >
                            <div className="space-y-5">
                                <div className="simulation-recommendation-box rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3.5 py-2.5 text-xs text-theme-text">
                                    <p className="leading-relaxed">
                                        <span className="simulation-recommendation-label font-semibold text-emerald-700 dark:text-emerald-300">
                                            Data Plane Path Verdict:{' '}
                                        </span>
                                        {netView.pathExplanation}
                                    </p>
                                </div>

                                <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                                    <StatCard
                                        compact
                                        icon={<Network className="h-4 w-4" />}
                                        title="Engine / Container Net TX"
                                        help="Mean container kernel socket transmit throughput across serving engine pods (Gb/s)."
                                        helpFormula="Container_TX (Gb/s) = sum(rate(container_network_transmit_bytes_total[30s])) * 8 / 10⁹"
                                        value={netSummary.container_tx_mean_gbps != null ? `${formatDecimal(netSummary.container_tx_mean_gbps)} Gb/s` : '—'}
                                        details={[
                                            {
                                                label: 'Peak TX',
                                                value: netSummary.container_tx_peak_gbps != null ? `${formatDecimal(netSummary.container_tx_peak_gbps)} Gb/s` : '—',
                                                help: 'Peak container kernel TX throughput observed across active scrapes.',
                                                formula: 'Peak_TX = max_t(sum(rate(container_network_transmit_bytes_total[30s])) * 8 / 10⁹)',
                                            },
                                            {
                                                label: 'Host TX Mean',
                                                value: netSummary.host_tx_mean_gbps != null ? `${formatDecimal(netSummary.host_tx_mean_gbps)} Gb/s` : '—',
                                                help: 'Mean host-level NIC transmit throughput across participating nodes.',
                                                formula: 'Host_TX (Gb/s) = sum(rate(node_network_transmit_bytes_total[1m])) * 8 / 10⁹  [RDMA: node_infiniband_port_data_transmitted_bytes_total]',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Network className="h-4 w-4" />}
                                        title="Engine / Container Net RX"
                                        help="Mean container kernel socket receive throughput across serving engine pods (Gb/s)."
                                        helpFormula="Container_RX (Gb/s) = sum(rate(container_network_receive_bytes_total[30s])) * 8 / 10⁹"
                                        value={netSummary.container_rx_mean_gbps != null ? `${formatDecimal(netSummary.container_rx_mean_gbps)} Gb/s` : '—'}
                                        details={[
                                            {
                                                label: 'Peak RX',
                                                value: netSummary.container_rx_peak_gbps != null ? `${formatDecimal(netSummary.container_rx_peak_gbps)} Gb/s` : '—',
                                                help: 'Peak container kernel RX throughput observed across active scrapes.',
                                                formula: 'Peak_RX = max_t(sum(rate(container_network_receive_bytes_total[30s])) * 8 / 10⁹)',
                                            },
                                            {
                                                label: 'Host RX Mean',
                                                value: netSummary.host_rx_mean_gbps != null ? `${formatDecimal(netSummary.host_rx_mean_gbps)} Gb/s` : '—',
                                                help: 'Mean host-level NIC receive throughput across participating nodes.',
                                                formula: 'Host_RX (Gb/s) = sum(rate(node_network_receive_bytes_total[1m])) * 8 / 10⁹  [RDMA: node_infiniband_port_data_received_bytes_total]',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Layers className="h-4 w-4" />}
                                        title="App Transfer (NIXL + KV Tier)"
                                        help="Combined application-layer KV transfer throughput across NIXL P->D and hierarchical KV offload/restore in Gb/s."
                                        helpFormula="App_Transfer (Gb/s) = (sum(rate(vllm:nixl_bytes_transferred_sum[30s])) + sum(rate(vllm:kv_offload_total_bytes_total[1m]))) * 8 / 10⁹"
                                        value={appTransferMeanGbps != null ? `${formatDecimal(appTransferMeanGbps)} Gb/s` : '—'}
                                        details={[
                                            {
                                                label: 'NIXL Mean',
                                                value: netSummary.nixl_mean_gbps != null ? `${formatDecimal(netSummary.nixl_mean_gbps)} Gb/s` : '—',
                                                help: 'Mean disaggregated NIXL KV transfer throughput.',
                                                formula: 'NIXL_Mean (Gb/s) = sum(rate(vllm:nixl_bytes_transferred_sum[30s])) * 8 / 10⁹',
                                            },
                                            {
                                                label: 'KV Tier Offload+Restore',
                                                value: netSummary.kv_tier_mean_gbps != null ? `${formatDecimal(netSummary.kv_tier_mean_gbps)} Gb/s` : '—',
                                                help: 'Combined hierarchical KV tier offload and restore bandwidth.',
                                                formula: 'KV_Tier (Gb/s) = sum(rate(vllm:kv_offload_total_bytes_total{transfer_type=~"GPU_to_.*|.*_to_GPU"}[1m])) * 8 / 10⁹',
                                            },
                                        ]}
                                    />
                                    <StatCard
                                        compact
                                        icon={<Gauge className="h-4 w-4" />}
                                        title="Kernel Net / NIXL Ratio"
                                        help="Ratio of single-direction container kernel network traffic to NIXL application transfer throughput. Ratios < 0.35 confirm RDMA kernel bypass; >= 0.80 indicate TCP sockets."
                                        helpFormula="Kernel_Net_Ratio = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) / sum(rate(vllm:nixl_bytes_transferred_sum[30s]))"
                                        helpAlign="end"
                                        tone={netView.pathTone === 'warning' ? 'warning' : 'neutral'}
                                        value={netSummary.kernel_net_to_nixl_ratio != null ? formatDecimal(netSummary.kernel_net_to_nixl_ratio) : '—'}
                                        details={[
                                            {
                                                label: 'Container max(TX,RX)',
                                                value: netSummary.container_dir_mean_gbps != null ? `${formatDecimal(netSummary.container_dir_mean_gbps)} Gb/s` : '—',
                                                help: 'Single-direction container kernel network ceiling used as the ratio numerator.',
                                                formula: 'Container_Dir = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) * 8 / 10⁹',
                                            },
                                            {
                                                label: 'Path Classification',
                                                value: netView.pathLabel,
                                                help: 'Deterministic transport path verdict shared with #dt-nixl.',
                                                formula: 'Verdict ∈ {RDMA Bypass, Kernel TCP, Mixed, Kernel Only}',
                                            },
                                        ]}
                                    />
                                </div>

                                {/* Single-axis Gb/s overlay chart */}
                                <ChartContainer
                                    className="min-w-0"
                                    title="Application Transfer vs Kernel Network Data Plane over Time"
                                    subtitle="NIXL and KV tier application transfers compared against container kernel TX/RX and host NIC traffic (Gb/s)"
                                    help="Plots all application and kernel network data streams on a single Gb/s Y-axis so RDMA kernel bypass (NIXL >> Kernel TX/RX) vs TCP socket fallback (Kernel TX/RX ≈ NIXL) is immediately visible."
                                    helpFormula="Streams (Gb/s) = (sum(rate(container_network_{transmit|receive}_bytes_total[30s])) | sum(rate(node_network_{receive|transmit}_bytes_total[1m])) | sum(rate(vllm:nixl_bytes_transferred_sum[30s]))) * 8 / 10⁹"
                                    helpAlign="start"
                                    zoom={netView.hasOverlaySeries ? netZoom : undefined}
                                >
                                    {netView.hasOverlaySeries ? (
                                        <>
                                            <TimeAxisZoomViewport zoom={netZoom} className="h-64 w-full">
                                                <ResponsiveContainer width="100%" height="100%">
                                                    <LineChart data={visibleNetSeries} margin={netBounds.margin}>
                                                        <CartesianGrid stroke="var(--border-color)" strokeDasharray="3 3" vertical={false} />
                                                        <XAxis
                                                            dataKey="t"
                                                            type="number"
                                                            domain={netZoom.xDomain}
                                                            allowDataOverflow={netZoom.isZoomed}
                                                            tickFormatter={(v) => `${formatNumber(v)}s`}
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                        />
                                                        <YAxis
                                                            width={54}
                                                            tick={AXIS_TICK}
                                                            stroke="var(--border-color)"
                                                            label={{ value: 'Gb/s', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 10 }}
                                                        />
                                                        <Tooltip
                                                            cursor={LINE_TOOLTIP_CURSOR}
                                                            content={<NetworkOverlayTooltip />}
                                                        />
                                                        {renderPhaseOverlays(netBounds, palette, warmupSeconds, dispatchDurationSeconds, netZoom)}
                                                        {netHasNixl && (
                                                            <Line
                                                                type="monotone"
                                                                dataKey="nixl_gbps"
                                                                name="NIXL App Transfer (Gb/s)"
                                                                stroke={lineSeries[0]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleNetSeries, 'nixl_gbps', lineSeries[0])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        )}
                                                        {netHasTx && (
                                                            <Line
                                                                type="monotone"
                                                                dataKey="container_tx_gbps"
                                                                name="Container Kernel TX (Gb/s)"
                                                                stroke={lineSeries[1]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleNetSeries, 'container_tx_gbps', lineSeries[1])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        )}
                                                        {netHasRx && (
                                                            <Line
                                                                type="monotone"
                                                                dataKey="container_rx_gbps"
                                                                name="Container Kernel RX (Gb/s)"
                                                                stroke={lineSeries[2]}
                                                                strokeWidth={2}
                                                                strokeDasharray="5 3"
                                                                dot={sparseDotProp(visibleNetSeries, 'container_rx_gbps', lineSeries[2])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        )}
                                                        {netHasKvTier && (
                                                            <Line
                                                                type="monotone"
                                                                dataKey="kv_tier_gbps"
                                                                name="KV Tier Offload+Restore (Gb/s)"
                                                                stroke={lineSeries[3]}
                                                                strokeWidth={2}
                                                                dot={sparseDotProp(visibleNetSeries, 'kv_tier_gbps', lineSeries[3])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        )}
                                                        {netView.hasHostOverlay && (
                                                            <Line
                                                                type="monotone"
                                                                dataKey="host_dir_gbps"
                                                                name="Host NIC max(TX,RX) (Gb/s)"
                                                                stroke={lineSeries[4]}
                                                                strokeWidth={1.75}
                                                                strokeDasharray="2 2"
                                                                dot={sparseDotProp(visibleNetSeries, 'host_dir_gbps', lineSeries[4])}
                                                                connectNulls
                                                                isAnimationActive={false}
                                                            />
                                                        )}
                                                    </LineChart>
                                                </ResponsiveContainer>
                                            </TimeAxisZoomViewport>
                                            <ChartLegend
                                                className="mt-3"
                                                entries={[
                                                    ...(netHasNixl ? [{ label: 'NIXL App Transfer (Gb/s)', color: lineSeries[0] }] : []),
                                                    ...(netHasTx ? [{ label: 'Container Kernel TX (Gb/s)', color: lineSeries[1] }] : []),
                                                    ...(netHasRx ? [{ label: 'Container Kernel RX (Gb/s)', color: lineSeries[2] }] : []),
                                                    ...(netHasKvTier ? [{ label: 'KV Tier Offload+Restore (Gb/s)', color: lineSeries[3] }] : []),
                                                    ...(netView.hasHostOverlay ? [{ label: 'Host NIC max(TX,RX) (Gb/s)', color: lineSeries[4] }] : []),
                                                ]}
                                            />
                                        </>
                                    ) : isComputing ? (
                                        <div className="min-h-[160px]" />
                                    ) : (
                                        <EmptyState
                                            title="Network overlay time series unavailable"
                                            message="Per-interval container network and application transfer series were not recorded."
                                        />
                                    )}
                                </ChartContainer>

                                {netView.nodes.length > 0 && (
                                    <div className="space-y-2">
                                        <div className="flex items-center gap-1.5">
                                            <Server className="h-3.5 w-3.5 text-theme-muted" aria-hidden="true" />
                                            <h4 className="text-xs font-semibold text-theme-text">Per-Node &amp; NIC Transfer Summary</h4>
                                            <HelpTooltip
                                                label="Per-node NIC summary help"
                                                align="start"
                                                iconSize={11}
                                                formula="Node_Rate (Gb/s) = sum(rate(node_network_{receive|transmit}_bytes_total[1m])) * 8 / 10⁹  [RDMA: node_infiniband_port_data_{received|transmitted}_bytes_total]"
                                            >
                                                Summarizes host-level RX/TX bandwidth and top physical network interfaces per participating node. Drill into System for per-NIC time series.
                                            </HelpTooltip>
                                        </div>
                                        <div className="overflow-x-auto lg:overflow-visible rounded-lg border border-theme-border">
                                            <table className="w-full text-left text-xs">
                                                <thead className="border-b border-theme-border text-[10px] uppercase tracking-wider text-theme-muted">
                                                    <tr>
                                                        <th className="px-3 py-2">Node</th>
                                                        <th className="px-3 py-2 text-right">Host RX (Mean / Peak)</th>
                                                        <th className="px-3 py-2 text-right">Host TX (Mean / Peak)</th>
                                                        <th className="px-3 py-2">Top NICs</th>
                                                        <th className="px-3 py-2 text-right">System</th>
                                                    </tr>
                                                </thead>
                                                <tbody className="divide-y divide-theme-border">
                                                    {netView.nodes.map((row) => (
                                                        <tr key={row.node} className="hover:bg-theme-bg/60">
                                                            <td className="px-3 py-2 font-mono font-medium text-theme-text">{row.node}</td>
                                                            <td className="px-3 py-2 text-right font-mono text-theme-text">
                                                                {row.rx_mean_gbps != null || row.rx_peak_gbps != null
                                                                    ? `${row.rx_mean_gbps != null ? formatDecimal(row.rx_mean_gbps) : '—'} / ${row.rx_peak_gbps != null ? formatDecimal(row.rx_peak_gbps) : '—'} Gb/s`
                                                                    : '—'}
                                                            </td>
                                                            <td className="px-3 py-2 text-right font-mono text-theme-text">
                                                                {row.tx_mean_gbps != null || row.tx_peak_gbps != null
                                                                    ? `${row.tx_mean_gbps != null ? formatDecimal(row.tx_mean_gbps) : '—'} / ${row.tx_peak_gbps != null ? formatDecimal(row.tx_peak_gbps) : '—'} Gb/s`
                                                                    : '—'}
                                                            </td>
                                                            <td className="px-3 py-2 font-mono text-[11px] text-theme-muted">
                                                                {row.top_nics.length > 0
                                                                    ? row.top_nics.map((nic) => `${nic.device} (${nic.rx_mean_gbps != null ? formatDecimal(nic.rx_mean_gbps) : '—'}/${nic.tx_mean_gbps != null ? formatDecimal(nic.tx_mean_gbps) : '—'} Gb/s)`).join(', ')
                                                                    : '—'}
                                                            </td>
                                                            <td className="px-3 py-2 text-right">
                                                                {onSelectTab ? (
                                                                    <Button
                                                                        variant="ghost"
                                                                        size="xs"
                                                                        className="simulation-nav-link"
                                                                        onClick={() => onSelectTab('system', null, { node: row.node })}
                                                                    >
                                                                        View Host NICs in System
                                                                        <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                                                                    </Button>
                                                                ) : (
                                                                    <span className="text-theme-muted">—</span>
                                                                )}
                                                            </td>
                                                        </tr>
                                                    ))}
                                                </tbody>
                                            </table>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </Panel>
                    ) : (
                        <Panel
                            title="Network Data Plane & RDMA Bypass Verification"
                            alerts={sectionAlerts['dt-network']}
                            tone="subtle"
                            computing={isComputing}
                            computingLabel="Collecting network data plane telemetry…"
                            help="Compares kernel-level pod and host network interface counters against NIXL and KV-tier application transfer throughput in Gb/s."
                            helpFormula="Kernel_Net_Ratio = max(sum(rate(container_network_transmit_bytes_total[30s])), sum(rate(container_network_receive_bytes_total[30s]))) / sum(rate(vllm:nixl_bytes_transferred_sum[30s]))"
                            helpAlign="start"
                        >
                            {isComputing ? (
                                <div className="min-h-[160px]" />
                            ) : (
                                <EmptyState
                                    icon={<Network className="h-7 w-7" />}
                                    title="Network data plane metrics unavailable"
                                    message="Container and host network interface telemetry was not collected for this run."
                                />
                            )}
                        </Panel>
                    )}
                </section>
            )}
        </div>
    );
}
