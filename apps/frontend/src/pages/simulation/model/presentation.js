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

import { BINARY_UNITS, scaleBytes } from '../../../shared/lib/formatBytes';

export const FALLBACK_SCENARIOS = [
    { value: 'chat', label: 'Chat' },
    { value: 'api-calling', label: 'Tool & API Use' },
    { value: 'coding', label: 'Code Generation' },
];

export const RESPONSE_CODE_ISSUE_PAGE_SIZE = 8;

export const SCENARIO_LABELS = Object.fromEntries(
    FALLBACK_SCENARIOS.map((scenario) => [scenario.value, scenario.label]),
);

export const TERMINAL_STATUSES = new Set(['completed', 'failed', 'cancelled', 'canceled', 'stopped']);

export const RUNNING_STATUSES = new Set(['queued', 'pending', 'running', 'stopping', 'cancelling']);

export const STOPPABLE_STATUSES = new Set(['queued', 'pending', 'running']);

export const NEUTRAL_DEVICE_METRICS = Object.freeze({
    utilization: '<device_utilization_metric>',
    framebuffer_used: '<device_fb_used_metric>',
    framebuffer_free: '<device_fb_free_metric>',
    vram: '<device_vram_metric>',
    memory_bandwidth_utilization: '<device_memory_bandwidth_utilization_metric>',
    memory_utilization: '<device_memory_utilization_metric>',
    memory_io_throughput: '<device_memory_io_metric>',
    power: '<device_power_metric>',
    temperature: '<device_temperature_metric>',
    device_info: '<device_info_metric>',
});

export const NEUTRAL_DEVICE_AGGREGATIONS = Object.freeze({
    utilization: 'avg',
    framebuffer_used: 'sum',
    framebuffer_free: 'sum',
    vram: 'sum',
    memory_bandwidth_utilization: 'avg',
    memory_utilization: 'avg',
    memory_io_throughput: 'sum',
    power: 'sum',
    temperature: 'avg',
    device_info: 'count',
});

const NEUTRAL_DEVICE_PLACEHOLDER_RE = /^<device_[a-z0-9_]+_metric>$/i;
const NEUTRAL_DEVICE_AGG_PLACEHOLDER_RE = /^(?:avg|sum|max|min|count)\(\s*<device_[a-z0-9_]+_metric>\s*\)$/i;

function extractPrometheusMetrics(source) {
    if (!source || typeof source !== 'object') return null;
    if (source.prometheus_metrics && typeof source.prometheus_metrics === 'object') {
        return source.prometheus_metrics;
    }
    if (source.server_telemetry?.prometheus_metrics && typeof source.server_telemetry.prometheus_metrics === 'object') {
        return source.server_telemetry.prometheus_metrics;
    }
    if (source.device || source.device_aggregated || source.pod || Array.isArray(source.profiles)) {
        return source;
    }
    return null;
}

function splitMetricUnionTerms(expr) {
    if (typeof expr !== 'string') return [];
    const trimmed = expr.trim();
    if (!trimmed) return [];
    const terms = [];
    let current = '';
    let inQuotes = false;
    let escaped = false;
    for (let i = 0; i < trimmed.length; i += 1) {
        const ch = trimmed[i];
        if (escaped) {
            current += ch;
            escaped = false;
            continue;
        }
        if (ch === '\\' && inQuotes) {
            current += ch;
            escaped = true;
            continue;
        }
        if (ch === '"') {
            inQuotes = !inQuotes;
            current += ch;
            continue;
        }
        if (!inQuotes && trimmed.slice(i, i + 3) === ' | ') {
            const part = current.trim();
            if (part) terms.push(part);
            current = '';
            i += 2;
            continue;
        }
        current += ch;
    }
    const tail = current.trim();
    if (tail) terms.push(tail);
    return terms;
}

function isNeutralDevicePlaceholder(term) {
    const text = String(term || '').trim();
    return NEUTRAL_DEVICE_PLACEHOLDER_RE.test(text) || NEUTRAL_DEVICE_AGG_PLACEHOLDER_RE.test(text);
}

const UNSAFE_OBJECT_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function isSafeMetricKey(key) {
    return (
        typeof key === 'string' &&
        key.length > 0 &&
        !UNSAFE_OBJECT_KEYS.has(key) &&
        !Object.prototype.hasOwnProperty.call(Object.prototype, key)
    );
}

function ownStringValue(map, key) {
    if (!map || typeof map !== 'object' || !isSafeMetricKey(key)) return null;
    if (!Object.prototype.hasOwnProperty.call(map, key)) return null;
    const val = map[key];
    return typeof val === 'string' && val.trim() ? val.trim() : null;
}

/**
 * Resolve a profile-driven Prometheus device metric expression (or neutral placeholder)
 * from telemetry, server_telemetry, or a prometheus_metrics descriptor.
 */
export function resolveDeviceMetric(source, key, { aggregated = false } = {}) {
    const pm = extractPrometheusMetrics(source);
    const aggName = ownStringValue(NEUTRAL_DEVICE_AGGREGATIONS, key) || 'avg';
    const placeholder = ownStringValue(NEUTRAL_DEVICE_METRICS, key) || `<device_${key}_metric>`;

    if (aggregated) {
        const directAgg = ownStringValue(pm?.device_aggregated, key);
        if (directAgg) {
            return directAgg;
        }
        const rawBase = ownStringValue(pm?.device, key);
        if (rawBase) {
            return `${aggName}(${rawBase})`;
        }
        return `${aggName}(${placeholder})`;
    }

    const direct = ownStringValue(pm?.device, key);
    if (direct) {
        return direct;
    }
    return placeholder;
}

/**
 * Resolve a profile-driven pod-level metric name from prometheus_metrics.pod.
 */
export function resolvePodMetric(source, key, fallback = null) {
    const pm = extractPrometheusMetrics(source);
    const val = ownStringValue(pm?.pod, key);
    if (val) {
        return val;
    }
    return fallback;
}

/**
 * Merge prometheus_metrics descriptors across multiple runs (e.g. RunCompareDrawer),
 * preserving distinct per-profile expressions and dropping neutral placeholders when
 * at least one concrete profile metric exists.
 */
export function mergePrometheusMetrics(sources) {
    const items = Array.isArray(sources) ? sources : [];
    const descriptors = items.map(extractPrometheusMetrics).filter(Boolean);

    const profiles = [];
    const seenProfiles = new Set();
    for (const pm of descriptors) {
        if (!Array.isArray(pm.profiles)) continue;
        for (const p of pm.profiles) {
            const id = typeof p === 'string' ? p.trim() : '';
            if (id && !seenProfiles.has(id)) {
                seenProfiles.add(id);
                profiles.push(id);
            }
        }
    }

    const deviceKeys = new Set(Object.keys(NEUTRAL_DEVICE_METRICS));
    const podKeys = new Set();
    for (const pm of descriptors) {
        if (pm.device && typeof pm.device === 'object') {
            for (const k of Object.keys(pm.device)) {
                if (isSafeMetricKey(k)) deviceKeys.add(k);
            }
        }
        if (pm.device_aggregated && typeof pm.device_aggregated === 'object') {
            for (const k of Object.keys(pm.device_aggregated)) {
                if (isSafeMetricKey(k)) deviceKeys.add(k);
            }
        }
        if (pm.pod && typeof pm.pod === 'object') {
            for (const k of Object.keys(pm.pod)) {
                if (isSafeMetricKey(k)) podKeys.add(k);
            }
        }
    }

    const device = {};
    const device_aggregated = {};

    for (const key of deviceKeys) {
        if (!isSafeMetricKey(key)) continue;
        const placeholder = ownStringValue(NEUTRAL_DEVICE_METRICS, key) || `<device_${key}_metric>`;
        const aggName = ownStringValue(NEUTRAL_DEVICE_AGGREGATIONS, key) || 'avg';

        const realDeviceTerms = [];
        const seenDeviceTerms = new Set();
        let fallbackDevicePlaceholder = null;

        const realAggTerms = [];
        const seenAggTerms = new Set();
        let fallbackAggPlaceholder = null;

        for (const pm of descriptors) {
            const rawDevice = ownStringValue(pm.device, key);
            for (const term of splitMetricUnionTerms(rawDevice)) {
                if (isNeutralDevicePlaceholder(term)) {
                    if (!fallbackDevicePlaceholder) fallbackDevicePlaceholder = term;
                } else if (!seenDeviceTerms.has(term)) {
                    seenDeviceTerms.add(term);
                    realDeviceTerms.push(term);
                }
            }

            const rawAgg = ownStringValue(pm.device_aggregated, key);
            if (rawAgg) {
                for (const term of splitMetricUnionTerms(rawAgg)) {
                    if (isNeutralDevicePlaceholder(term)) {
                        if (!fallbackAggPlaceholder) fallbackAggPlaceholder = term;
                    } else if (!seenAggTerms.has(term)) {
                        seenAggTerms.add(term);
                        realAggTerms.push(term);
                    }
                }
            } else {
                for (const term of splitMetricUnionTerms(rawDevice)) {
                    if (!isNeutralDevicePlaceholder(term)) {
                        const wrapped = `${aggName}(${term})`;
                        if (!seenAggTerms.has(wrapped)) {
                            seenAggTerms.add(wrapped);
                            realAggTerms.push(wrapped);
                        }
                    }
                }
            }
        }

        device[key] = realDeviceTerms.length > 0
            ? realDeviceTerms.join(' | ')
            : (fallbackDevicePlaceholder || placeholder);
        device_aggregated[key] = realAggTerms.length > 0
            ? realAggTerms.join(' | ')
            : (fallbackAggPlaceholder || `${aggName}(${placeholder})`);
    }

    const pod = {};
    for (const key of podKeys) {
        if (!isSafeMetricKey(key)) continue;
        const terms = [];
        const seen = new Set();
        for (const pm of descriptors) {
            for (const term of splitMetricUnionTerms(ownStringValue(pm.pod, key))) {
                if (!seen.has(term)) {
                    seen.add(term);
                    terms.push(term);
                }
            }
        }
        if (terms.length > 0) {
            pod[key] = terms.join(' | ');
        }
    }

    return {
        profiles,
        device,
        device_aggregated,
        pod,
    };
}

export function arrayFrom(payload, keys) {
    if (Array.isArray(payload)) return payload;
    for (const key of keys) {
        if (Array.isArray(payload?.[key])) return payload[key];
    }
    return [];
}

export function scenarioOptions(payload) {
    const items = arrayFrom(payload, ['scenarios', 'items', 'data']);
    if (!items.length) return FALLBACK_SCENARIOS;
    return items.map((item) => {
        if (typeof item === 'string') return { value: item, label: scenarioDisplayName(item) };
        const value = item.value || item.id || item.name || item.slug || item.label;
        return {
            ...item,
            value,
            label: SCENARIO_LABELS[value] || item.label || item.display_name || item.name || value,
        };
    }).filter((item) => item.value);
}

export function unwrapTask(payload) {
    return payload?.task || payload?.data?.task || payload?.data || payload;
}

function toFiniteNumber(value) {
    if (value === null || value === undefined || typeof value === 'boolean') return null;
    if (typeof value === 'string') {
        if (value.trim() === '') return null;
    } else if (typeof value !== 'number') {
        return null;
    }
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : null;
}

export function numberAt(source, paths) {
    for (const path of paths) {
        const value = path.split('.').reduce((current, key) => current?.[key], source);
        const numeric = toFiniteNumber(value);
        if (numeric !== null) return numeric;
    }
    return null;
}

const COMPACT_NUMBER_TIERS = [
    { suffix: 'K', divisor: 1e3 },
    { suffix: 'M', divisor: 1e6 },
    { suffix: 'B', divisor: 1e9 },
    { suffix: 'T', divisor: 1e12 },
];

export function formatDecimal(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    if (Number.isInteger(numeric)) {
        return new Intl.NumberFormat(undefined, {
            maximumFractionDigits: 0,
        }).format(numeric === 0 ? 0 : numeric);
    }
    const safeValue = Math.abs(numeric) < 0.005 ? 0 : numeric;
    return new Intl.NumberFormat(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
    }).format(safeValue);
}

export function formatNumber(value, suffix = '') {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    const abs = Math.abs(numeric);
    if (abs < 1000) {
        return `${formatDecimal(numeric)}${suffix}`;
    }
    let tierIndex = 0;
    for (let i = COMPACT_NUMBER_TIERS.length - 1; i >= 0; i -= 1) {
        if (abs >= COMPACT_NUMBER_TIERS[i].divisor) {
            tierIndex = i;
            break;
        }
    }
    if (
        tierIndex < COMPACT_NUMBER_TIERS.length - 1
        && Math.round((abs / COMPACT_NUMBER_TIERS[tierIndex].divisor) * 100) >= 100000
    ) {
        tierIndex += 1;
    }
    const tier = COMPACT_NUMBER_TIERS[tierIndex];
    const scaled = numeric / tier.divisor;
    return `${formatDecimal(scaled)}${tier.suffix}${suffix}`;
}

export function formatMilliseconds(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    return `${formatDecimal(numeric)} ms`;
}

export function formatCount(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    return new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(numeric === 0 ? 0 : numeric);
}

export function clampPercent(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return null;
    return Math.min(100, Math.max(0, numeric));
}

function scaleBinaryForDisplay(numeric) {
    let { value, unit, unitIndex } = scaleBytes(numeric);
    if (unitIndex < BINARY_UNITS.length - 1 && Math.round(Math.abs(value) * 100) >= 102400) {
        unitIndex += 1;
        value /= 1024;
        unit = BINARY_UNITS[unitIndex];
    }
    return { value, unit, unitIndex };
}

export function formatBytes(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return null;
    const { value: amount, unit } = scaleBinaryForDisplay(numeric);
    return `${formatDecimal(amount)} ${unit}`;
}

export function formatByteRate(bytesPerSecond) {
    const numeric = toFiniteNumber(bytesPerSecond);
    if (numeric === null) return null;
    const { value: amount, unit } = scaleBinaryForDisplay(numeric);
    return `${formatDecimal(amount)} ${unit}/s`;
}

function formatScaledPair(primary, secondary, unitSuffix = '') {
    const primaryScale = scaleBinaryForDisplay(primary);
    const secondaryScale = scaleBinaryForDisplay(secondary);
    if (primary === 0 && secondary === 0) {
        return `0 / 0 ${primaryScale.unit}${unitSuffix}`;
    }
    if (primary === 0) {
        return `0 / ${formatDecimal(secondaryScale.value)} ${secondaryScale.unit}${unitSuffix}`;
    }
    if (secondary === 0) {
        return `${formatDecimal(primaryScale.value)} / 0 ${primaryScale.unit}${unitSuffix}`;
    }
    if (primaryScale.unitIndex === secondaryScale.unitIndex) {
        const left = formatDecimal(primaryScale.value);
        const right = formatDecimal(secondaryScale.value);
        return `${left} / ${right} ${primaryScale.unit}${unitSuffix}`;
    }
    const left = `${formatDecimal(primaryScale.value)} ${primaryScale.unit}${unitSuffix}`;
    const right = `${formatDecimal(secondaryScale.value)} ${secondaryScale.unit}${unitSuffix}`;
    return `${left} / ${right}`;
}

export function formatBytePair(primaryBytes, secondaryBytes) {
    const primary = toFiniteNumber(primaryBytes);
    const secondary = toFiniteNumber(secondaryBytes);
    if (primary === null && secondary === null) return null;
    if (primary === null) return `— / ${formatBytes(secondary)}`;
    if (secondary === null) return `${formatBytes(primary)} / —`;
    return formatScaledPair(primary, secondary);
}

export function formatByteRatePair(primaryBps, secondaryBps) {
    const primary = toFiniteNumber(primaryBps);
    const secondary = toFiniteNumber(secondaryBps);
    if (primary === null && secondary === null) return null;
    return formatScaledPair(primary ?? 0, secondary ?? 0, '/s');
}

export function selectByteUnitScale(byteValues) {
    let maxAbs = 0;
    if (Array.isArray(byteValues)) {
        for (const raw of byteValues) {
            const numeric = toFiniteNumber(raw);
            if (numeric !== null) {
                const abs = Math.abs(numeric);
                if (abs > maxAbs) maxAbs = abs;
            }
        }
    }
    const { unit, unitIndex } = scaleBinaryForDisplay(maxAbs);
    return {
        unit,
        unitIndex,
        divisor: 1024 ** unitIndex,
    };
}

export function selectByteRateUnitScale(bpsValues) {
    const scale = selectByteUnitScale(bpsValues);
    return {
        unit: `${scale.unit}/s`,
        unitIndex: scale.unitIndex,
        divisor: scale.divisor,
    };
}

export function displayName(value) {
    return String(value || '')
        .replace(/[_-]+/g, ' ')
        .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function taskBackend(task) {
    return task?.simulation?.backend || task?.backend || task?.result?.backend || '—';
}

export function taskDataset(task) {
    const explicit = task?.dataset || task?.prompt?.dataset?.name;
    if (explicit) return explicit;
    const tracePath = task?.prompt?.trace?.path || task?.trace_path;
    return tracePath ? tracePath.split('/').filter(Boolean).pop() : '—';
}

export function taskStatusChip(status) {
    const normalized = String(status || '').toLowerCase();
    if (normalized === 'completed') return 'verified';
    if (normalized === 'running') return 'running';
    if (['queued', 'pending', 'stopping', 'cancelling'].includes(normalized)) return 'pending';
    return normalized || 'inactive';
}

export function taskMetrics(task) {
    const summary = task?.result?.summary || task?.live_summary || task?.summary || {};
    const clientSeries = task?.result?.client_series || task?.client_series || {};
    const fullWindow = clientSeries?.windows?.full || summary?.windows?.full || null;
    const profilingWindow = clientSeries?.windows?.profiling || summary?.windows?.profiling || null;
    const backendOptions = task?.simulation?.backend_options || task?.backend_options || {};
    let totalRequests = numberAt(fullWindow, ['request_count', 'total_requests'])
        ?? numberAt(summary, ['total_requests', 'requests_total', 'request_count']);
    let failedRequests = numberAt(fullWindow, ['failed_requests', 'error_count'])
        ?? numberAt(summary, ['failed_requests', 'requests_failed', 'error_count']);
    if ((totalRequests === null || failedRequests === null) && Array.isArray(summary.completion_timeline)) {
        const totals = summary.completion_timeline.reduce((current, point) => ({
            total: current.total + Number(point.completed_requests || 0),
            failed: current.failed + Number(point.failed_requests || 0),
        }), { total: 0, failed: 0 });
        totalRequests = totals.total;
        failedRequests = totals.failed;
    }
    const windowRequestRate = numberAt(fullWindow, ['throughput_rps', 'request_throughput.avg', 'requests_per_second'])
        ?? numberAt(profilingWindow, ['throughput_rps', 'request_throughput.avg', 'requests_per_second']);
    const summaryRequestRate = numberAt(summary, ['throughput_rps', 'requests_per_second', 'request_throughput.avg']);
    const isRunning = RUNNING_STATUSES.has(String(task?.status || '').toLowerCase());
    const benchmarkDurationSeconds = numberAt(summary, ['duration_seconds', 'benchmark_duration.avg', 'duration'])
        ?? numberAt(clientSeries, ['duration_seconds', 'windows.full.duration_seconds', 'windows.profiling.duration_seconds']);
    const computedWindowRate = !isRunning && totalRequests > 0 && benchmarkDurationSeconds > 0
        ? totalRequests / benchmarkDurationSeconds
        : null;
    const requestRate = windowRequestRate
        ?? (computedWindowRate !== null && (summaryRequestRate === null || summaryRequestRate < computedWindowRate * 0.95)
            ? computedWindowRate
            : summaryRequestRate);

    const ttftP50 = numberAt(fullWindow, ['ttft_ms.p50', 'ttft.p50_ms', 'ttft_p50_ms'])
        ?? numberAt(profilingWindow, ['ttft_ms.p50', 'ttft.p50_ms', 'ttft_p50_ms'])
        ?? numberAt(summary, ['ttft.p50_ms', 'time_to_first_token.p50', 'ttft_p50_ms']);
    const ttftAvg = numberAt(fullWindow, ['ttft_ms.avg', 'ttft_ms.mean', 'ttft.mean_ms'])
        ?? numberAt(profilingWindow, ['ttft_ms.avg', 'ttft_ms.mean', 'ttft.mean_ms'])
        ?? numberAt(summary, ['ttft.mean_ms', 'time_to_first_token.avg', 'ttft_ms']);
    const ttft = ttftP50 ?? ttftAvg;
    const ttftStat = ttftP50 !== null ? 'P50' : (ttftAvg !== null ? 'Avg' : 'P50');

    const tpotP50 = numberAt(fullWindow, ['tpot_ms.p50', 'tpot.p50_ms', 'tpot_p50_ms'])
        ?? numberAt(profilingWindow, ['tpot_ms.p50', 'tpot.p50_ms', 'tpot_p50_ms'])
        ?? numberAt(summary, ['tpot.p50_ms', 'inter_token_latency.p50', 'tpot_p50_ms']);
    const tpotAvg = numberAt(fullWindow, ['tpot_ms.avg', 'tpot_ms.mean', 'tpot.mean_ms'])
        ?? numberAt(profilingWindow, ['tpot_ms.avg', 'tpot_ms.mean', 'tpot.mean_ms'])
        ?? numberAt(summary, ['tpot.mean_ms', 'inter_token_latency.avg', 'tpot_ms']);
    const tpot = tpotP50 ?? tpotAvg;
    const tpotStat = tpotP50 !== null ? 'P50' : (tpotAvg !== null ? 'Avg' : 'P50');

    const e2eP50 = numberAt(fullWindow, ['e2e_ms.p50', 'e2e.p50_ms', 'latency.p50_ms'])
        ?? numberAt(profilingWindow, ['e2e_ms.p50', 'e2e.p50_ms', 'latency.p50_ms'])
        ?? numberAt(summary, ['latency.p50_ms', 'request_latency.p50', 'e2e_p50_ms']);
    const e2eAvg = numberAt(fullWindow, ['e2e_ms.avg', 'e2e_ms.mean', 'e2e.mean_ms'])
        ?? numberAt(profilingWindow, ['e2e_ms.avg', 'e2e_ms.mean', 'e2e.mean_ms'])
        ?? numberAt(summary, ['latency.mean_ms', 'request_latency.avg', 'e2e_ms']);
    const e2e = e2eP50 ?? e2eAvg;
    const e2eStat = e2eP50 !== null ? 'P50' : (e2eAvg !== null ? 'Avg' : 'P50');

    const ttftSloSeconds = numberAt(backendOptions, ['ttft_slo']);
    const tpotSloSeconds = numberAt(backendOptions, ['tpot_slo']);
    const errorRateSlo = numberAt(backendOptions, ['error_rate_slo']);
    return {
        requestRate,
        errorRate: totalRequests > 0 && failedRequests !== null
            ? failedRequests / totalRequests * 100
            : null,
        ttft,
        ttftStat,
        tpot,
        tpotStat,
        e2e,
        e2eStat,
        ttftSloMs: ttftSloSeconds === null ? null : ttftSloSeconds * 1000,
        tpotSloMs: tpotSloSeconds === null ? null : tpotSloSeconds * 1000,
        errorRateSlo,
    };
}

export function findNamedSection(source, pattern) {
    if (!source || typeof source !== 'object') return null;
    for (const [key, value] of Object.entries(source)) {
        if (pattern.test(key) && value !== undefined && value !== null) return { [key]: value };
    }
    return null;
}

export function formatDurationSeconds(value) {
    const seconds = toFiniteNumber(value);
    if (seconds === null || seconds < 0) return '—';
    const totalSeconds = Math.round(seconds);
    if (totalSeconds < 60) return `${totalSeconds} s`;
    if (totalSeconds < 3600) {
        const minutes = Math.floor(totalSeconds / 60);
        const remainingSeconds = totalSeconds % 60;
        return remainingSeconds ? `${minutes} min ${remainingSeconds} s` : `${minutes} min`;
    }
    const hours = Math.floor(totalSeconds / 3600);
    const remainingMinutes = Math.floor((totalSeconds % 3600) / 60);
    return remainingMinutes ? `${hours} h ${remainingMinutes} min` : `${hours} h`;
}

export function formatDuration(task, summary, nowMs = Date.now()) {
    const running = RUNNING_STATUSES.has(String(task?.status || '').toLowerCase());
    if (running) {
        const elapsed = String(task?.progress_message || '').match(
            /Simulation running\s*·\s*([\d.]+)s elapsed/
        );
        if (elapsed) return formatDurationSeconds(Number(elapsed[1]));
        // The dashboard clock is anchored to when the backend tool
        // (aiperf) actually became ready and started running,
        // not to when the task was picked up — pod launch, data staging, and
        // on-demand tool installation shouldn't make the timer appear to be
        // running before there's really anything to measure.
        if (task?.execution_started_at) {
            const start = new Date(task.execution_started_at);
            const elapsedSeconds = (new Date(nowMs).getTime() - start.getTime()) / 1000;
            if (Number.isFinite(elapsedSeconds) && elapsedSeconds >= 0) {
                return formatDurationSeconds(elapsedSeconds);
            }
        }
        return 'Preparing…';
    }
    const reported = numberAt(summary, ['duration_seconds', 'benchmark_duration.avg', 'duration'])
        ?? numberAt(task, [
            'result.summary.duration_seconds',
            'result.summary.benchmark_duration.avg',
            'result.summary.duration',
            'result.client_series.duration_seconds',
            'result.client_series.windows.full.duration_seconds',
            'client_series.duration_seconds',
            'client_series.windows.full.duration_seconds',
            'summary.duration_seconds',
            'summary.benchmark_duration.avg',
            'summary.duration',
        ]);
    if (reported !== null && reported >= 0) {
        return formatDurationSeconds(reported);
    }
    const wallStart = task?.execution_started_at || task?.started_at;
    if (wallStart) {
        const start = new Date(wallStart);
        const end = task.completed_at ? new Date(task.completed_at) : new Date(nowMs);
        const elapsedSeconds = (end.getTime() - start.getTime()) / 1000;
        if (Number.isFinite(elapsedSeconds) && elapsedSeconds >= 0) {
            return formatDurationSeconds(elapsedSeconds);
        }
    }
    return '—';
}

export function metricDistribution(source) {
    if (!source || typeof source !== 'object') return [];
    return [
        ['Mean', numberAt(source, ['mean_ms', 'avg_ms', 'mean', 'avg'])],
        ['P50', numberAt(source, ['p50_ms', 'p50'])],
        ['P90', numberAt(source, ['p90_ms', 'p90'])],
        ['P95', numberAt(source, ['p95_ms', 'p95'])],
        ['P99', numberAt(source, ['p99_ms', 'p99'])],
        ['Max', numberAt(source, ['max_ms', 'max'])],
    ].filter(([, value]) => value !== null);
}

export function scenarioDisplayName(value) {
    return SCENARIO_LABELS[value] || displayName(value);
}

export function backendOptionLabel(key) {
    if (key === 'ttft_slo') return 'TTFT SLO';
    if (key === 'tpot_slo') return 'TPOT SLO';
    if (key === 'error_rate_slo') return 'Error Rate SLO';
    return displayName(key);
}

export function backendOptionValue(key, value) {
    if (key === 'ttft_slo' || key === 'tpot_slo') {
        const numeric = toFiniteNumber(value);
        return numeric === null ? '—' : `${formatNumber(numeric * 1000)} ms`;
    }
    if (key === 'error_rate_slo') {
        const numeric = toFiniteNumber(value);
        return numeric === null ? '—' : `${formatNumber(numeric)}%`;
    }
    return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

export function responseStatusGuidance(statusCode) {
    if (statusCode === null || statusCode === undefined) return 'The request failed before an HTTP response code was available.';
    if (statusCode === 401 || statusCode === 403) return 'Check authentication, authorization, or tenant policy.';
    if (statusCode === 429) return 'The endpoint rate-limited requests; reduce or control offered load.';
    if (statusCode === 500) return 'The serving application encountered an internal error.';
    if (statusCode === 502 || statusCode === 503) return 'Check the upstream provider, gateway, availability, or failover path.';
    if (statusCode >= 400 && statusCode < 500) return 'The endpoint rejected the request; inspect request and policy details.';
    if (statusCode >= 500) return 'The server or an upstream dependency failed to serve the request.';
    return 'Inspect the response and task log for this status code.';
}

const PHASE_META = {
    preparing: { label: 'Preparing', tone: 'neutral' },
    warmup: { label: 'Warmup', tone: 'warning' },
    profiling: { label: 'Profiling', tone: 'info' },
    cooldown: { label: 'Cooldown', tone: 'violet' },
    collecting_telemetry: { label: 'Collecting Telemetry', tone: 'brand' },
};

export function formatPhase(phase) {
    const key = String(phase || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (PHASE_META[key]) return PHASE_META[key];
    return { label: phase ? displayName(phase) : 'Preparing', tone: 'neutral' };
}

const VERDICT_LABELS = {
    error_saturation: 'Error / Saturation',
    client_schedule_drift: 'Client Schedule Drift',
    kv_cache_eviction: 'KV Cache & Eviction',
    queue_bound: 'Queue / Admission',
    prefill_bound: 'Prefill Compute',
    decode_bound: 'Decode Bound',
    routing_cache_miss: 'Routing / Cache Miss',
    healthy: 'Healthy / Within SLO',
};

export function verdictBadgeProps(verdict) {
    const isObj = verdict && typeof verdict === 'object';
    const code = String(isObj ? (verdict.code || '') : (verdict || '')).trim().toLowerCase();
    const severity = String(isObj ? (verdict.severity || '') : '').trim().toLowerCase();
    const label = (isObj && verdict.label) || VERDICT_LABELS[code] || (code ? displayName(code) : 'Unknown');
    let tone = 'neutral';
    if (['critical', 'crit', 'error', 'danger'].includes(severity)) tone = 'danger';
    else if (['warning', 'warn'].includes(severity)) tone = 'warning';
    else if (['healthy', 'ok', 'success'].includes(severity)) tone = 'success';
    else if (severity === 'info') tone = 'info';
    else if (code === 'healthy') tone = 'success';
    else if (['error_saturation', 'kv_cache_eviction'].includes(code)) tone = 'danger';
    else if (['client_schedule_drift', 'queue_bound', 'prefill_bound', 'decode_bound', 'routing_cache_miss'].includes(code)) tone = 'warning';
    return { label, tone };
}

// A Model Service may route to several InferencePools. forensics.pools holds one analysis per
// pool, forensics.service_summary the request split and bottleneck ranking, and
// server_telemetry.pools the pool-scoped telemetry views (same data the offline HTML report uses).
const POOL_SCOPED_TELEMETRY_KEYS = [
    'topology_mode', 'namespace', 'series', 'summary', 'summary_by_role', 'per_pod', 'per_endpoint',
    'per_pod_series', 'role_series', 'router', 'derived', 'metric_sources', 'cache_config', 'ttft_window_summary',
    'nodes', 'per_node', 'per_node_series', 'device_telemetry', 'hardware_profiles', 'accelerator_summary',
];
// Hardware fields that a collected per-pool view can carry directly; when none are present the
// hardware figures fall back to the merged Model Service telemetry.
const POOL_HARDWARE_TELEMETRY_KEYS = [
    'nodes', 'per_node', 'per_node_series', 'device_telemetry', 'hardware_profiles', 'accelerator_summary',
];
// Empty collections in a pool view carry no hardware attribution; treat them as missing so the
// view falls back to the merged Model Service telemetry.
function hasHardwareTelemetryValue(view, key) {
    if (!view || !Object.prototype.hasOwnProperty.call(view, key)) return false;
    const value = view[key];
    if (Array.isArray(value)) return value.length > 0;
    if (key === 'per_node_series' || key === 'device_telemetry') {
        return Boolean(value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length > 0);
    }
    if (typeof value === 'string') return value.trim().length > 0;
    return value !== null && value !== undefined;
}
const POOL_SCOPED_FORENSICS_KEYS = [
    'verdict', 'findings', 'stage_latency_breakdown', 'ttft_decomposition', 'routing_vs_cache',
    'pod_skew', 'timeline_buckets', 'nixl_bandwidth', 'rules_evaluated',
];
// Node-level series keys -> host aggregate keys ('sum' across nodes, or 'mean').
const POOL_NODE_SERIES_KEYS = [
    ['memory_used_bytes', 'host_memory_used_bytes', 'sum'],
    ['memory_available_bytes', 'host_memory_available_bytes', 'sum'],
    ['disk_read_bytes_per_second', 'host_disk_read_bytes_per_second', 'sum'],
    ['disk_written_bytes_per_second', 'host_disk_written_bytes_per_second', 'sum'],
    ['network_receive_bytes_per_second', 'host_network_receive_bytes_per_second', 'sum'],
    ['network_transmit_bytes_per_second', 'host_network_transmit_bytes_per_second', 'sum'],
    ['host_power_watts', 'host_power_watts', 'sum'],
    ['gpu_power_watts', 'gpu_power_watts', 'sum'],
    ['cpu_usage_percent', 'host_cpu_usage_percent', 'mean'],
    ['gpu_utilization_percent', 'gpu_utilization_percent', 'mean'],
];
// Pod-level accelerator stats summed (or averaged / maxed) over a pool's pods.
const POOL_POD_ACCEL_KEYS = [
    ['gpu_power_watts', 'sum'],
    ['gpu_framebuffer_used_bytes', 'sum'],
    ['gpu_memory_total_bytes', 'sum'],
    ['gpu_utilization_percent', 'mean'],
    ['gpu_temperature_celsius', 'mean'],
];

export function buildModelServicePoolSummary(forensics) {
    const summary = forensics && typeof forensics.service_summary === 'object' ? forensics.service_summary : null;
    const pools = Array.isArray(forensics?.pools) ? forensics.pools.filter((p) => p?.pool?.id) : [];
    const rows = pools.length >= 2 && Array.isArray(summary?.pools) ? summary.pools.filter((p) => p?.id) : [];
    return {
        isMultiPool: rows.length >= 2,
        rows,
        bottleneckPoolId: summary?.bottleneck_pool_id ?? null,
        reason: summary?.reason ?? null,
        attribution: summary?.attribution ?? null,
    };
}

export function resolveTelemetryPools(telemetry) {
    const forensics = telemetry?.forensics;
    const fPools = Array.isArray(forensics?.pools) ? forensics.pools.filter((p) => p?.pool?.id) : [];
    if (fPools.length < 2) return [];
    const views = Array.isArray(telemetry?.server_telemetry?.pools) ? telemetry.server_telemetry.pools : [];
    const rows = Array.isArray(forensics?.service_summary?.pools) ? forensics.service_summary.pools : [];
    return fPools.map((fp) => {
        const id = String(fp.pool.id);
        const view = views.find((v) => v?.pool && String(v.pool.id) === id) || null;
        const row = rows.find((r) => r && String(r.id) === id) || null;
        const meta = { ...(view?.pool || {}), ...fp.pool };
        if (meta.request_share_pct == null && row?.request_share_pct != null) meta.request_share_pct = row.request_share_pct;
        return { id, meta, forensics: fp, view };
    });
}

const poolFinite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const poolStat = (stat, field = 'mean') => (stat && typeof stat === 'object' ? poolFinite(stat[field]) : (field === 'mean' ? poolFinite(stat) : null));
const poolSum = (vals) => (vals.length ? vals.reduce((a, b) => a + b, 0) : null);
const poolMean = (vals) => (vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null);
const poolMax = (vals) => (vals.length ? Math.max(...vals) : null);
const poolTsKey = (ts) => {
    const ms = Date.parse(ts);
    return Number.isFinite(ms) ? Math.round(ms / 1000) : String(ts ?? '');
};
const isServingPod = (p) => {
    const role = String(p?.role || '').toLowerCase();
    const name = String(p?.pod || '').toLowerCase();
    return role !== 'epp' && role !== 'router' && !name.includes('-epp-');
};

function poolPodEntries(pool, basePerPod) {
    const viewPods = Array.isArray(pool.view?.per_pod) ? pool.view.per_pod : null;
    const pods = viewPods ?? basePerPod.filter((p) => pool.meta.namespace && p?.namespace === pool.meta.namespace);
    const baseByName = new Map(basePerPod.filter((p) => p?.pod).map((p) => [p.pod, p]));
    return pods.filter((p) => p?.pod).map((p) => ({ ...(baseByName.get(p.pod) || {}), ...p }));
}

function nodesOfPods(pods, perNode) {
    const nodes = new Set(pods.map((p) => p.node).filter(Boolean));
    const names = new Set(pods.map((p) => p.pod));
    for (const row of perNode) {
        if (row?.node && Array.isArray(row.pods) && row.pods.some((p) => names.has(p))) nodes.add(row.node);
    }
    return nodes;
}

function aggregateNodeSeries(perNodeSeries, nodes) {
    const buckets = new Map();
    for (const node of nodes) {
        for (const pt of Array.isArray(perNodeSeries?.[node]) ? perNodeSeries[node] : []) {
            if (!pt || typeof pt !== 'object') continue;
            const key = poolTsKey(pt.timestamp);
            const bucket = buckets.get(key) || { timestamp: pt.timestamp, vals: {}, nics: null };
            buckets.set(key, bucket);
            for (const [src, dst] of POOL_NODE_SERIES_KEYS) {
                const v = poolFinite(pt[src]);
                if (v !== null) (bucket.vals[dst] = bucket.vals[dst] || []).push(v);
            }
            const nics = pt.network_interfaces;
            if (nics && typeof nics === 'object' && !Array.isArray(nics)) {
                bucket.nics = bucket.nics || {};
                for (const [dev, dirs] of Object.entries(nics)) {
                    const acc = bucket.nics[dev] || {};
                    for (const dir of ['rx', 'tx']) {
                        const v = poolFinite(dirs?.[dir]);
                        if (v !== null) acc[dir] = (acc[dir] ?? 0) + v;
                    }
                    bucket.nics[dev] = acc;
                }
            }
        }
    }
    return [...buckets.entries()]
        .sort((a, b) => (typeof a[0] === 'number' && typeof b[0] === 'number' ? a[0] - b[0] : String(a[0]).localeCompare(String(b[0]))))
        .map(([, bucket]) => {
            const pt = { timestamp: bucket.timestamp };
            for (const [, dst, mode] of POOL_NODE_SERIES_KEYS) {
                const vals = bucket.vals[dst];
                if (vals?.length) pt[dst] = mode === 'mean' ? poolMean(vals) : poolSum(vals);
            }
            const used = pt.host_memory_used_bytes;
            const avail = pt.host_memory_available_bytes;
            if (used != null && avail != null && used + avail > 0) pt.host_memory_usage_percent = (used / (used + avail)) * 100;
            if (bucket.nics) pt.network_interfaces = bucket.nics;
            return pt;
        });
}

function poolAccelSummary(pods) {
    const out = {};
    for (const [key, mode] of POOL_POD_ACCEL_KEYS) {
        const means = pods.map((p) => poolStat(p[key], 'mean')).filter((v) => v !== null);
        const maxes = pods.map((p) => poolStat(p[key], 'max')).filter((v) => v !== null);
        if (!means.length) continue;
        out[key] = mode === 'sum'
            ? { mean: poolSum(means), ...(maxes.length ? { max: poolSum(maxes) } : {}) }
            : { mean: poolMean(means), ...(maxes.length ? { max: poolMax(maxes) } : {}) };
    }
    return out;
}

function poolSystemFromNodes(rows, series, accel, sharedNodes) {
    const seriesMax = (key) => poolMax(series.map((pt) => poolFinite(pt[key])).filter((v) => v !== null));
    const seriesMin = (key) => {
        const vals = series.map((pt) => poolFinite(pt[key])).filter((v) => v !== null);
        return vals.length ? Math.min(...vals) : null;
    };
    const rowVals = (key, field = 'mean') => rows.map((r) => poolStat(r[key], field)).filter((v) => v !== null);
    const memTotal = poolSum(rows.map((r) => poolFinite(r.memory_total_bytes)).filter((v) => v !== null));
    const memUsed = poolSum(rowVals('memory_used_bytes'));
    return {
        available: rows.length > 0,
        scope: 'pool',
        nodes: rows.map((r) => r.node),
        shared_nodes: sharedNodes,
        cpu_avg_pct: poolMean(rowVals('cpu_usage_percent')),
        cpu_peak_pct: poolMax(rowVals('cpu_usage_percent', 'max')),
        mem_total_bytes: memTotal,
        mem_used_bytes: memUsed,
        mem_avail_bytes: poolSum(rowVals('memory_available_bytes')),
        mem_avail_min_bytes: seriesMin('host_memory_available_bytes'),
        mem_usage_pct: memTotal && memUsed !== null ? (memUsed / memTotal) * 100 : null,
        mem_peak_pct: poolMax(rowVals('memory_usage_percent', 'max')),
        disk_total_bytes: poolSum(rows.map((r) => poolFinite(r.filesystem_size_bytes)).filter((v) => v !== null)),
        disk_avail_bytes: poolSum(rows.map((r) => poolFinite(r.filesystem_avail_bytes)).filter((v) => v !== null)),
        disk_read_bps: poolSum(rowVals('disk_read_bytes_per_second')),
        disk_read_peak_bps: seriesMax('host_disk_read_bytes_per_second'),
        disk_write_bps: poolSum(rowVals('disk_written_bytes_per_second')),
        disk_write_peak_bps: seriesMax('host_disk_written_bytes_per_second'),
        net_rx_bps: poolSum(rowVals('network_receive_bytes_per_second')),
        net_rx_peak_bps: seriesMax('host_network_receive_bytes_per_second'),
        net_tx_bps: poolSum(rowVals('network_transmit_bytes_per_second')),
        net_tx_peak_bps: seriesMax('host_network_transmit_bytes_per_second'),
        host_power_watts: poolSum(rowVals('host_power_watts')),
        host_peak_power_watts: seriesMax('host_power_watts'),
        gpu_power_avg_watts: poolStat(accel.gpu_power_watts, 'mean'),
        gpu_power_peak_watts: poolStat(accel.gpu_power_watts, 'max'),
        gpu_temp_peak_c: poolMax(rowVals('gpu_temperature_celsius', 'max')),
        network_interfaces: rows.flatMap((r) => (Array.isArray(r.network_interfaces) ? r.network_interfaces : [])),
        series,
    };
}

function poolEnergy(baseEnergy, accel, system, pods) {
    const svc = baseEnergy && typeof baseEnergy === 'object' ? baseEnergy : {};
    const accelAvg = poolStat(accel.gpu_power_watts, 'mean');
    const scale = (wh, svcAvg, poolAvg) => (
        poolFinite(wh) !== null && poolFinite(svcAvg) && poolAvg !== null ? (wh * poolAvg) / svcAvg : null
    );
    const outputTps = poolSum(pods
        .filter((p) => String(p.role || '').toLowerCase() !== 'prefill')
        .map((p) => poolStat(p.output_token_rate_tps, 'mean'))
        .filter((v) => v !== null));
    const accelWh = scale(svc.accelerator_energy_wh, svc.accelerator_avg_power_watts, accelAvg);
    return {
        scope: 'pool',
        accelerator_avg_power_watts: accelAvg,
        accelerator_peak_power_watts: poolStat(accel.gpu_power_watts, 'max'),
        accelerator_energy_wh: accelWh,
        accelerator_energy_kwh: accelWh !== null ? accelWh / 1000 : null,
        host_avg_power_watts: system.host_power_watts,
        host_peak_power_watts: system.host_peak_power_watts,
        host_energy_wh: scale(svc.host_energy_wh, svc.host_avg_power_watts, system.host_power_watts),
        output_tokens_per_wh: outputTps !== null && accelAvg ? (outputTps * 3600) / accelAvg : null,
    };
}

// Pod / node / accelerator data for one pool: pods and the nodes and devices they run on.
// Node-level metrics of a node shared with another pool cannot be split; such nodes are kept
// and listed in system.shared_nodes / per_node[].shared_with_pools.
function scopeNodeLevelTelemetry(baseSt, pool, allPools, poolSt) {
    const basePerPod = Array.isArray(baseSt.per_pod) ? baseSt.per_pod : [];
    const perNode = Array.isArray(baseSt.per_node) ? baseSt.per_node : [];
    const pods = poolPodEntries(pool, basePerPod);
    const podNames = new Set(pods.map((p) => p.pod));
    const nodes = nodesOfPods(pods, perNode);
    const sharedWith = new Map();
    for (const other of allPools) {
        if (other.id === pool.id) continue;
        for (const node of nodesOfPods(poolPodEntries(other, basePerPod), perNode)) {
            if (nodes.has(node)) sharedWith.set(node, [...(sharedWith.get(node) || []), other.meta.name || other.id]);
        }
    }
    const sharedNodes = [...sharedWith.keys()];
    const annotateShared = (row) => (sharedWith.has(row.node) ? { ...row, shared_with_pools: sharedWith.get(row.node) } : row);
    const keepDevice = (dev) => dev && (!dev.node || nodes.has(dev.node)) && !(dev.pod && !podNames.has(dev.pod));
    // A collected pool view carries its own node rows (allocated cards, devices, pods of this pool).
    // Detection above stays on the merged rows so a node shared with another pool is still flagged.
    const fromPoolView = (key) => Boolean(pool.view) && Object.prototype.hasOwnProperty.call(pool.view, key);
    const poolPerNode = fromPoolView('per_node') && Array.isArray(poolSt.per_node)
        ? poolSt.per_node.filter((r) => r?.node)
        : null;
    const rows = poolPerNode
        ? poolPerNode.map(annotateShared)
        : perNode.filter((r) => r?.node && nodes.has(r.node)).map((r) => {
            const row = { ...r };
            if (Array.isArray(r.pods)) {
                row.pods = r.pods.filter((p) => podNames.has(p));
                row.pod_count = row.pods.length;
            }
            if (Array.isArray(r.devices)) row.devices = r.devices.filter(keepDevice);
            return annotateShared(row);
        });
    const baseNodeSeries = baseSt.per_node_series && typeof baseSt.per_node_series === 'object' ? baseSt.per_node_series : {};
    // An empty per_node_series object carries no samples; fall back to the merged node series
    // filtered to this pool's nodes so shared-node host metrics do not disappear.
    const poolNodeSeries = fromPoolView('per_node_series')
        && poolSt.per_node_series
        && typeof poolSt.per_node_series === 'object'
        && !Array.isArray(poolSt.per_node_series)
        && Object.keys(poolSt.per_node_series).length > 0
        ? poolSt.per_node_series
        : null;
    const perNodeSeries = poolNodeSeries ?? Object.fromEntries(Object.entries(baseNodeSeries).filter(([node]) => nodes.has(node)));
    const nodeSeries = aggregateNodeSeries(perNodeSeries, Object.keys(perNodeSeries));
    const servingPods = pods.filter(isServingPod);
    const accel = poolAccelSummary(servingPods);
    const system = poolSystemFromNodes(rows, nodeSeries, accel, sharedNodes);

    const summary = { ...(poolSt.summary || {}) };
    for (const [key, stat] of Object.entries(accel)) if (summary[key] === undefined) summary[key] = stat;
    const hostSummaryKeys = ['host_cpu_usage_percent', 'host_memory_usage_percent', 'host_power_watts'];
    for (const key of hostSummaryKeys) {
        const vals = nodeSeries.map((pt) => poolFinite(pt[key])).filter((v) => v !== null);
        if (vals.length && summary[key] === undefined) summary[key] = { mean: poolMean(vals), max: poolMax(vals) };
    }
    const nodeByTs = new Map(nodeSeries.map((pt) => [poolTsKey(pt.timestamp), pt]));
    const poolSeries = Array.isArray(poolSt.series) ? poolSt.series.filter((pt) => pt && typeof pt === 'object') : [];
    const series = poolSeries.length
        ? poolSeries.map((pt) => {
            const nodePt = nodeByTs.get(poolTsKey(pt.timestamp));
            if (!nodePt) return pt;
            const merged = { ...pt };
            for (const [key, val] of Object.entries(nodePt)) if (merged[key] === undefined) merged[key] = val;
            return merged;
        })
        : nodeSeries;

    const models = new Set(rows.map((r) => r.accelerator_model).filter(Boolean));
    const nodeAlloc = () => poolSum(rows.map((r) => poolFinite(r.allocated_accelerators)).filter((v) => v !== null));
    // Derive the profile source from the same filtered node rows whose counts replace the
    // profile count; never carry over the merged profile's own source.
    const nodeAllocSource = () => {
        const sources = rows
            .filter((r) => poolFinite(r?.allocated_accelerators) !== null)
            .map((r) => (typeof r?.allocated_accelerators_source === 'string' ? r.allocated_accelerators_source.trim() : ''));
        if (!sources.some(Boolean)) return null;
        if (sources.every((source) => source === 'dra-resource-claims')) return 'dra-resource-claims';
        return 'pod-accelerator-probes';
    };
    const withDerivedProfileAllocation = (prof) => {
        const next = { ...prof, allocated_accelerators: nodeAlloc() };
        const source = nodeAllocSource();
        if (source) next.allocated_accelerators_source = source;
        else delete next.allocated_accelerators_source;
        return next;
    };
    const poolProfilesSrc = fromPoolView('hardware_profiles') && Array.isArray(poolSt.hardware_profiles) ? poolSt.hardware_profiles : null;
    const baseProfiles = Array.isArray(baseSt.hardware_profiles) ? baseSt.hardware_profiles : null;
    // A collected pool view keeps its own allocated-accelerator count per profile; only a missing
    // count is filled from the pool's node rows. The merged fallback derives it from filtered rows.
    const poolProfiles = poolProfilesSrc
        ? poolProfilesSrc.map((prof) => (
            prof && typeof prof === 'object' && poolFinite(prof.allocated_accelerators) === null
                ? withDerivedProfileAllocation(prof)
                : prof
        ))
        : baseProfiles
            ? baseProfiles
                .filter((prof) => !models.size || !Array.isArray(prof?.models) || prof.models.some((m) => models.has(m)))
                .map(withDerivedProfileAllocation)
            : baseProfiles;
    const baseDt = baseSt.device_telemetry && typeof baseSt.device_telemetry === 'object' ? baseSt.device_telemetry : null;
    const poolDt = fromPoolView('device_telemetry') && poolSt.device_telemetry && typeof poolSt.device_telemetry === 'object' && !Array.isArray(poolSt.device_telemetry)
        ? poolSt.device_telemetry
        : null;
    return {
        per_pod: poolSt.per_pod ?? pods,
        per_node: rows,
        per_node_series: perNodeSeries,
        nodes: fromPoolView('nodes') && Array.isArray(poolSt.nodes) && poolSt.nodes.length > 0
            ? poolSt.nodes
            : (Array.isArray(baseSt.nodes) && baseSt.nodes.length > 0 ? baseSt.nodes : [...nodes]).filter((n) => nodes.has(n)),
        per_pod_accelerator: Array.isArray(baseSt.per_pod_accelerator)
            ? baseSt.per_pod_accelerator.filter((p) => podNames.has(p?.pod))
            : baseSt.per_pod_accelerator,
        device_telemetry: poolDt ?? (baseDt ? { ...baseDt, devices: (Array.isArray(baseDt.devices) ? baseDt.devices : []).filter(keepDevice) } : baseDt),
        hardware_profiles: poolProfiles,
        accelerator_summary: fromPoolView('accelerator_summary')
            ? poolSt.accelerator_summary
            : (models.size ? [...models].join(', ') : baseSt.accelerator_summary),
        system,
        energy: poolEnergy(baseSt.energy, accel, system, servingPods),
        summary,
        series,
    };
}

// Returns telemetry scoped to one pool: pool-level server telemetry, the pool's pods, nodes and
// accelerators, and its forensics replace the merged ones; client series stay Model Service-wide.
export function scopeTelemetryToPool(telemetry, poolId) {
    if (!poolId || !telemetry || typeof telemetry !== 'object') return telemetry;
    const pools = resolveTelemetryPools(telemetry);
    const pool = pools.find((p) => p.id === String(poolId));
    if (!pool) return telemetry;
    const baseSt = telemetry.server_telemetry && typeof telemetry.server_telemetry === 'object' ? telemetry.server_telemetry : {};
    const st = { ...baseSt };
    if (pool.view) {
        for (const key of POOL_SCOPED_TELEMETRY_KEYS) {
            if (Object.prototype.hasOwnProperty.call(pool.view, key)) st[key] = pool.view[key];
            else delete st[key];
        }
    }
    Object.assign(st, scopeNodeLevelTelemetry(baseSt, pool, pools, st));
    if (!st.topology_mode && pool.meta.topology_mode) st.topology_mode = pool.meta.topology_mode;
    const hardwareAttribution = pool.view && POOL_HARDWARE_TELEMETRY_KEYS.some((key) => hasHardwareTelemetryValue(pool.view, key))
        ? 'pool'
        : 'merged';
    const scope = {
        ...pool.meta,
        caveat: pool.forensics.caveat ?? null,
        shared_nodes: st.system?.shared_nodes ?? [],
        hardware_attribution: hardwareAttribution,
    };
    const forensics = { ...(telemetry.forensics || {}), pool_scope: scope };
    for (const key of POOL_SCOPED_FORENSICS_KEYS) forensics[key] = pool.forensics[key];
    return { ...telemetry, server_telemetry: st, forensics, pool_scope: scope };
}

// Post-run tabs whose data cannot be attributed to a pool (client requests, workload, logs).
export const SERVICE_ONLY_POST_RUN_TABS = Object.freeze({
    requests: 'Requests are not attributed to pools; showing Model Service.',
    workload: 'The workload is not attributed to pools; showing Model Service.',
    logs: 'Logs and configuration cover the whole run; showing Model Service.',
});

export function alertSeverityProps(severity) {
    const normalized = String(severity || '').trim().toLowerCase();
    if (['crit', 'critical', 'error', 'danger'].includes(normalized)) return { label: 'Critical', tone: 'danger' };
    if (['warn', 'warning'].includes(normalized)) return { label: 'Warning', tone: 'warning' };
    if (['healthy', 'ok', 'success'].includes(normalized)) return { label: 'Healthy', tone: 'success' };
    if (normalized === 'info') return { label: 'Info', tone: 'info' };
    return { label: normalized ? displayName(normalized) : 'Info', tone: 'neutral' };
}

export function formatWatts(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    return `${formatDecimal(numeric)} W`;
}

export function formatEnergyWh(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    if (Math.abs(numeric) >= 1000) {
        return `${formatDecimal(numeric / 1000)} kWh`;
    }
    return `${formatDecimal(numeric)} Wh`;
}

export function formatDriftMs(value) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return '—';
    const isRoundedZero = Math.abs(numeric) < 0.005;
    const sign = !isRoundedZero && numeric > 0 ? '+' : '';
    return `${sign}${formatDecimal(numeric)} ms`;
}

export function isSafeHttpUrl(url) {
    if (typeof url !== 'string' || !url.trim()) return false;
    try {
        const parsed = new URL(url.trim());
        return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch {
        return false;
    }
}

export function formatErrorCategory(code) {
    if (code === null || code === undefined || code === '') return 'Client / Transport';
    const normalized = String(code).trim().toLowerCase();
    if (normalized === 'all') return 'All Errors';
    if (normalized === '4xx') return '4xx Client Errors';
    if (normalized === '5xx') return '5xx Server Errors';
    if (normalized === 'timeout') return 'Timeout';
    if (normalized === 'transport') return 'Transport / Stream';
    if (normalized === 'unknown') return 'Client / Transport';
    if (/^\d{3}$/.test(normalized)) return `HTTP ${normalized}`;
    return displayName(normalized);
}

export function deriveLegacyTelemetryFromTask(task) {
    const resultPayload = task?.result || task?.results || task?.output || null;
    const result = Array.isArray(resultPayload) ? resultPayload[0] || null : resultPayload;
    const summary = result?.summary || task?.live_summary || task?.summary || {};
    const backendOptions = task?.simulation?.backend_options || task?.backend_options || {};
    const totalRequests = numberAt(summary, ['total_requests', 'requests_total', 'request_count']) ?? 0;
    const successfulRequests = numberAt(summary, ['successful_requests', 'requests_success', 'success_count']) ?? 0;
    const failedRequests = numberAt(summary, ['failed_requests', 'requests_failed', 'error_count'])
        ?? Math.max(0, totalRequests - successfulRequests);
    const errorRatePct = totalRequests > 0 ? (failedRequests / totalRequests) * 100 : 0;
    const rps = numberAt(summary, ['request_throughput.avg', 'throughput_rps', 'requests_per_second']);
    const outputTps = numberAt(summary, ['output_token_throughput.avg', 'throughput_tps', 'tokens_per_second']);
    const inputTps = numberAt(summary, ['input_throughput_tps', 'input_token_throughput.avg']);
    const ttft = summary?.ttft || summary?.time_to_first_token || {};
    const tpot = summary?.tpot || summary?.inter_token_latency || {};
    const latency = summary?.latency || summary?.request_latency || {};
    const drift = summary?.drift || summary?.schedule_drift || {};
    const durationSeconds = numberAt(summary, ['duration_seconds', 'benchmark_duration.avg', 'duration'])
        ?? numberAt(task?.simulation || {}, ['duration_seconds'])
        ?? 0;
    const warmupSeconds = numberAt(backendOptions, ['warmup_seconds']) ?? 0;
    const ttftSloSeconds = numberAt(backendOptions, ['ttft_slo']);
    const tpotSloSeconds = numberAt(backendOptions, ['tpot_slo']);
    const e2eSloSeconds = numberAt(backendOptions, ['e2e_slo']);
    const errorRateSlo = numberAt(backendOptions, ['error_rate_slo']);
    const isErrorSat = totalRequests > 0 && (successfulRequests === 0 || (errorRateSlo !== null && errorRatePct > errorRateSlo));
    const verdictCode = isErrorSat ? 'error_saturation' : 'healthy';

    const ttftObj = {
        mean: numberAt(ttft, ['mean_ms', 'avg_ms', 'mean', 'avg']),
        min: numberAt(ttft, ['min_ms', 'min']),
        p50: numberAt(ttft, ['p50_ms', 'p50']),
        p90: numberAt(ttft, ['p90_ms', 'p90']),
        p95: numberAt(ttft, ['p95_ms', 'p95']),
        p99: numberAt(ttft, ['p99_ms', 'p99']),
        max: numberAt(ttft, ['max_ms', 'max']),
    };
    const tpotObj = {
        mean: numberAt(tpot, ['mean_ms', 'avg_ms', 'mean', 'avg']),
        min: numberAt(tpot, ['min_ms', 'min']),
        p50: numberAt(tpot, ['p50_ms', 'p50']),
        p90: numberAt(tpot, ['p90_ms', 'p90']),
        p95: numberAt(tpot, ['p95_ms', 'p95']),
        p99: numberAt(tpot, ['p99_ms', 'p99']),
        max: numberAt(tpot, ['max_ms', 'max']),
    };
    const e2eObj = {
        mean: numberAt(latency, ['mean_ms', 'avg_ms', 'mean', 'avg']),
        min: numberAt(latency, ['min_ms', 'min']),
        p50: numberAt(latency, ['p50_ms', 'p50']),
        p90: numberAt(latency, ['p90_ms', 'p90']),
        p95: numberAt(latency, ['p95_ms', 'p95']),
        p99: numberAt(latency, ['p99_ms', 'p99']),
        max: numberAt(latency, ['max_ms', 'max']),
    };
    const driftObj = {
        mean: numberAt(drift, ['mean_ms', 'avg_ms', 'mean', 'avg']),
        p50: numberAt(drift, ['p50_ms', 'p50']),
        p90: numberAt(drift, ['p90_ms', 'p90']),
        p95: numberAt(drift, ['p95_ms', 'p95']),
        p99: numberAt(drift, ['p99_ms', 'p99']),
        max: numberAt(drift, ['max_ms', 'max']),
    };

    const windowSummary = {
        request_count: totalRequests,
        total_requests: totalRequests,
        successful_requests: successfulRequests,
        failed_requests: failedRequests,
        good_requests: successfulRequests,
        error_rate_pct: errorRatePct,
        slo_attainment_pct: totalRequests > 0 ? Math.max(0, 100 - errorRatePct) : null,
        throughput_rps: rps,
        throughput_per_hr: rps === null ? null : rps * 3600,
        goodput_rps: rps,
        goodput_per_hr: rps === null ? null : rps * 3600,
        output_tok_per_s: outputTps,
        input_tok_per_s: inputTps,
        duration_seconds: durationSeconds,
        ttft_ms: ttftObj,
        tpot_ms: tpotObj,
        e2e_ms: e2eObj,
        drift_ms: driftObj,
        ttft: {
            mean_ms: ttftObj.mean,
            min_ms: ttftObj.min,
            p50_ms: ttftObj.p50,
            p90_ms: ttftObj.p90,
            p95_ms: ttftObj.p95,
            p99_ms: ttftObj.p99,
            max_ms: ttftObj.max,
        },
        tpot: {
            mean_ms: tpotObj.mean,
            min_ms: tpotObj.min,
            p50_ms: tpotObj.p50,
            p90_ms: tpotObj.p90,
            p95_ms: tpotObj.p95,
            p99_ms: tpotObj.p99,
            max_ms: tpotObj.max,
        },
        e2e: {
            mean_ms: e2eObj.mean,
            min_ms: e2eObj.min,
            p50_ms: e2eObj.p50,
            p90_ms: e2eObj.p90,
            p95_ms: e2eObj.p95,
            p99_ms: e2eObj.p99,
            max_ms: e2eObj.max,
        },
        drift: {
            mean_ms: driftObj.mean,
            p50_ms: driftObj.p50,
            p90_ms: driftObj.p90,
            p95_ms: driftObj.p95,
            p99_ms: driftObj.p99,
            max_ms: driftObj.max,
        },
    };

    const rawStatusBreakdown = Array.isArray(summary?.status_code_breakdown) ? summary.status_code_breakdown : [];

    return {
        task_id: task?.id || task?.task_id || '',
        telemetry_scope: 'client_only_legacy',
        legacy: true,
        partial: Boolean(task?.artifacts_incomplete),
        client_series: {
            warmup_seconds: warmupSeconds,
            duration_seconds: durationSeconds,
            windows: {
                full: windowSummary,
                profiling: { ...windowSummary, fallback_to_full: warmupSeconds <= 0 || durationSeconds <= warmupSeconds },
            },
            series: {
                throughput: Array.isArray(summary?.throughput_timeline) ? summary.throughput_timeline : [],
                completion: Array.isArray(summary?.completion_timeline) ? summary.completion_timeline : [],
                goodput: Array.isArray(summary?.goodput_timeline) ? summary.goodput_timeline : [],
                latency: Array.isArray(summary?.latency_timeline) ? summary.latency_timeline : [],
                ttft: Array.isArray(summary?.ttft_timeline) ? summary.ttft_timeline : [],
                tpot: Array.isArray(summary?.tpot_timeline) ? summary.tpot_timeline : [],
                errors: Array.isArray(summary?.error_timeline) ? summary.error_timeline : [],
            },
            heatmaps: {
                ttft: summary?.ttft_heatmap || null,
                tpot: summary?.tpot_heatmap || null,
            },
            status_code_breakdown: rawStatusBreakdown,
            prompt_buckets: [],
            cache_buckets: [],
            cdf: {},
        },
        forensics: {
            schema_version: 1,
            task_id: task?.id || task?.task_id || '',
            telemetry_scope: 'client_only_legacy',
            legacy: true,
            verdict: {
                code: verdictCode,
                label: VERDICT_LABELS[verdictCode],
                severity: isErrorSat ? 'critical' : 'healthy',
                attainment_pct: totalRequests > 0 ? Math.max(0, 100 - errorRatePct) : null,
                goodput_rps: rps,
                goodput_per_hr: rps === null ? null : rps * 3600,
                throughput_rps: rps,
                throughput_per_hr: rps === null ? null : rps * 3600,
                slo: {
                    ttft_s: ttftSloSeconds,
                    tpot_ms: tpotSloSeconds === null ? null : tpotSloSeconds * 1000,
                    e2e_s: e2eSloSeconds,
                    error_rate_pct: errorRateSlo,
                },
                primary_stage: 'client',
                reason: 'Derived from legacy client summary (no server telemetry snapshot recorded).',
                evidence: [],
            },
            findings: [],
            timeline_buckets: [],
            ttft_decomposition: null,
            routing_vs_cache: null,
            pod_skew: null,
        },
        server_telemetry: {
            available: false,
            reason: 'Server telemetry was not collected for this legacy run.',
        },
        sessions_summary: {
            available: false,
            reason: 'Session correlation data is unavailable for legacy runs.',
        },
        run_manifest: null,
        grafana_links: [],
        target_deployments: [],
        capabilities: {
            legacy: true,
            server_telemetry: false,
            sessions: false,
        },
    };
}

const FLOW_METRIC_FIELDS = {
    request_rate: 'request_rate_rps',
    failed_request_rate: 'failed_request_rate_rps',
    input_token_rate: 'input_token_rate_tps',
    output_token_rate: 'output_token_rate_tps',
    queue_length: 'waiting_requests',
    kv_cache_usage_perc: 'kv_cache_usage_percent',
    prefix_cache_hit_rate: 'prefix_cache_hit_percent',
    external_prefix_cache_hit_rate: 'external_prefix_cache_hit_percent',
};

const BENCHMARK_RUNNER_POD_PATTERN = /^(?:llm-d-lens-sim-|trace-replayer-|aiperf-|lens-eval-)/i;
const EPP_POD_PATTERN = /(?:^|[-_])(epp|router|gateway)(?:[-_]|$)/i;

function firstFiniteMetric(...values) {
    for (const value of values) {
        const numeric = toFiniteNumber(value);
        if (numeric !== null) return numeric;
    }
    return null;
}

export function isBenchmarkRunnerPod(pod) {
    if (!pod || typeof pod !== 'object') return false;
    const name = String(pod.pod || pod.name || '');
    const role = String(pod.display_role || pod.role || '').toLowerCase();
    if (['client', 'benchmark', 'runner'].includes(role)) return true;
    return BENCHMARK_RUNNER_POD_PATTERN.test(name);
}

export function effectivePodRole(pod) {
    if (isBenchmarkRunnerPod(pod)) return 'runner';
    const name = String(pod?.pod || pod?.name || '');
    const rawRole = String(pod?.display_role || pod?.role || '').toLowerCase();
    if (rawRole === 'epp' || EPP_POD_PATTERN.test(name)) return 'epp';
    return rawRole || 'worker';
}

function meanMetric(source, key) {
    const raw = source?.[key];
    const direct = toFiniteNumber(raw);
    if (direct !== null) return direct;
    if (raw && typeof raw === 'object') return toFiniteNumber(raw.mean);
    return null;
}

function flowInstanceMetrics(source = {}) {
    const mapped = Object.fromEntries(
        Object.entries(FLOW_METRIC_FIELDS).map(([target, key]) => [
            target,
            firstFiniteMetric(meanMetric(source, key), meanMetric(source, target)),
        ]),
    );
    if (mapped.kv_cache_usage_perc === null) {
        mapped.kv_cache_usage_perc = meanMetric(source, 'gpu_cache_usage_percent');
    }
    if (mapped.prefix_cache_hit_rate === null) {
        const ratio = meanMetric(source, 'prefix_cache_hit_ratio');
        if (ratio !== null) mapped.prefix_cache_hit_rate = ratio * 100;
    }
    const successRate = firstFiniteMetric(
        meanMetric(source, 'success_request_rate_rps'),
        meanMetric(source, 'success_request_rate'),
    );
    if (successRate !== null) mapped.success_request_rate = successRate;
    return mapped;
}

export function buildRecordedFlowData(serverTelemetry) {
    if (!serverTelemetry || serverTelemetry.available === false) return null;
    const window = serverTelemetry.window || {};
    const rawPerPod = Array.isArray(serverTelemetry.per_pod) ? serverTelemetry.per_pod : [];
    const perPod = rawPerPod.filter((pod) => !isBenchmarkRunnerPod(pod));
    const perPodByName = new Map(
        perPod
            .map((pod) => [pod.pod || pod.name, pod])
            .filter(([name]) => Boolean(name)),
    );
    const topologyMode = String(serverTelemetry.topology_mode || '').toLowerCase();
    const components = [];

    if (Array.isArray(serverTelemetry.flow_components) && serverTelemetry.flow_components.length > 0) {
        serverTelemetry.flow_components.forEach((component) => {
            if (component && component.present !== false) {
                const filteredInstances = Array.isArray(component.instances)
                    ? component.instances
                        .filter((inst) => !isBenchmarkRunnerPod(inst))
                        .map((inst) => {
                            const instObj = typeof inst === 'object' && inst ? inst : {};
                            const name = typeof inst === 'string' ? inst : (instObj.name || instObj.pod);
                            const podFallback = name ? perPodByName.get(name) : null;
                            const instMetrics = flowInstanceMetrics(instObj);
                            const podMetrics = podFallback ? flowInstanceMetrics(podFallback) : {};
                            const mergedMetrics = Object.fromEntries(
                                Object.keys(FLOW_METRIC_FIELDS).map((field) => [
                                    field,
                                    firstFiniteMetric(instMetrics[field], podMetrics[field]),
                                ]),
                            );
                            const successRate = firstFiniteMetric(
                                instMetrics.success_request_rate,
                                podMetrics.success_request_rate,
                            );
                            return {
                                ...instObj,
                                ...(name ? { name } : {}),
                                ...mergedMetrics,
                                ...(successRate !== null ? { success_request_rate: successRate } : {}),
                            };
                        })
                    : [];
                if (!Array.isArray(component.instances) || filteredInstances.length > 0) {
                    components.push({
                        ...component,
                        present: true,
                        ...(Array.isArray(component.instances) ? { instances: filteredInstances } : {}),
                    });
                }
            }
        });
    } else {
        const prefillPods = perPod.filter((pod) => effectivePodRole(pod) === 'prefill');
        const decodePods = perPod.filter((pod) => effectivePodRole(pod) === 'decode');
        const explicitWorkers = perPod.filter((pod) => ['worker', 'model-server'].includes(effectivePodRole(pod)));
        const eppPods = perPod.filter((pod) => effectivePodRole(pod) === 'epp');

        if (topologyMode === 'aggregated') {
            const workerPods = explicitWorkers.length > 0
                ? explicitWorkers
                : (decodePods.length > 0 || prefillPods.length > 0
                    ? [...prefillPods, ...decodePods]
                    : perPod.filter((pod) => effectivePodRole(pod) !== 'epp'));
            if (workerPods.length > 0) {
                components.push({
                    role: 'worker',
                    label: 'Workers',
                    present: true,
                    instances: workerPods.map((pod) => ({
                        name: pod.pod || pod.name,
                        ...flowInstanceMetrics(pod),
                    })),
                });
            }
        } else {
            if (prefillPods.length > 0) {
                components.push({
                    role: 'prefill',
                    label: 'Prefill',
                    present: true,
                    instances: prefillPods.map((pod) => ({
                        name: pod.pod || pod.name,
                        ...flowInstanceMetrics(pod),
                    })),
                });
            }
            if (decodePods.length > 0) {
                components.push({
                    role: 'decode',
                    label: 'Decode',
                    present: true,
                    instances: decodePods.map((pod) => ({
                        name: pod.pod || pod.name,
                        ...flowInstanceMetrics(pod),
                    })),
                });
            }
            if (explicitWorkers.length > 0) {
                components.push({
                    role: 'worker',
                    label: 'Workers',
                    present: true,
                    instances: explicitWorkers.map((pod) => ({
                        name: pod.pod || pod.name,
                        ...flowInstanceMetrics(pod),
                    })),
                });
            }
        }

        const router = serverTelemetry.router || {};
        const routerMetrics = flowInstanceMetrics(router);
        const eppInflight = meanMetric(serverTelemetry.summary, 'epp_inflight_requests')
            ?? meanMetric(router, 'inflight_requests');
        if (Object.values(routerMetrics).some(Number.isFinite) || eppInflight !== null || eppPods.length > 0) {
            components.unshift({
                role: 'epp',
                label: 'EPP (all instances)',
                present: true,
                instances: [{
                    name: 'EPP (all instances)',
                    ...routerMetrics,
                    queue_length: eppInflight ?? routerMetrics.queue_length,
                }],
            });
        }
    }

    if (!components.length) return null;

    const summary = serverTelemetry.summary || {};
    const hasTraffic = ['request_rate_rps', 'input_token_rate_tps', 'output_token_rate_tps'].some(
        (key) => meanMetric(summary, key) !== null,
    ) || components.some((component) => (component.instances || []).some((instance) => (
        ['request_rate', 'input_token_rate', 'output_token_rate'].some((key) => Number.isFinite(instance[key]))
    )));

    return {
        namespace: serverTelemetry.namespace || '',
        window: {
            start: window.start || '',
            end: window.end || '',
        },
        components,
        hasTraffic,
        reason: hasTraffic
            ? null
            : (serverTelemetry.flow_reason || serverTelemetry.reason || 'No inference request or token samples were recorded during this simulation window.'),
    };
}

function resolveTelemetryOriginMs(clientSeries, serverTelemetry, runManifest) {
    const originEpoch = Number(clientSeries?.origin_epoch);
    if (Number.isFinite(originEpoch) && originEpoch > 1_000_000_000) {
        return originEpoch * 1000;
    }
    const candidates = [
        serverTelemetry?.window?.start,
        runManifest?.execution_started_at,
        serverTelemetry?.series?.[0]?.timestamp,
    ];
    for (const ts of candidates) {
        if (typeof ts === 'string' && ts) {
            const parsed = Date.parse(ts);
            if (Number.isFinite(parsed)) return parsed;
        }
    }
    return null;
}

function pointRelativeSeconds(point, originMs, fallbackSeconds) {
    const explicit = firstFiniteMetric(point?.elapsed_seconds, point?.time_seconds, point?.t);
    if (explicit !== null) return explicit;
    if (typeof point?.timestamp === 'string' && point.timestamp && originMs !== null) {
        const parsed = Date.parse(point.timestamp);
        if (Number.isFinite(parsed)) return Math.max(0, (parsed - originMs) / 1000);
    }
    return fallbackSeconds;
}

function instanceShareWeights(instances = []) {
    if (!instances.length) return [];
    const raw = instances.map((inst) => (
        firstFiniteMetric(inst.request_rate, inst.output_token_rate, inst.input_token_rate) ?? 0
    ));
    const total = raw.reduce((acc, v) => acc + Math.max(0, v), 0);
    if (total > 0) return raw.map((v) => Math.max(0, v) / total);
    return instances.map(() => 1 / instances.length);
}

function normalizeTimestampEpochMs(ts) {
    if (typeof ts === 'number' && Number.isFinite(ts)) {
        return Math.abs(ts) < 1e11 ? Math.round(ts * 1000) : Math.round(ts);
    }
    if (typeof ts === 'string' && ts.trim()) {
        const parsed = Date.parse(ts);
        if (Number.isFinite(parsed)) return parsed;
        const numeric = toFiniteNumber(ts);
        if (numeric !== null) {
            return Math.abs(numeric) < 1e11 ? Math.round(numeric * 1000) : Math.round(numeric);
        }
    }
    return null;
}

function buildPerPodSeriesLookup(perPodSeries, serverSeriesLength) {
    const list = Array.isArray(perPodSeries) ? perPodSeries : [];
    const byExactTs = new Map();
    const byEpochMs = new Map();
    let hasAnyTs = false;
    for (const entry of list) {
        if (!entry || typeof entry !== 'object') continue;
        const pods = entry.pods && typeof entry.pods === 'object' ? entry.pods : null;
        if (!pods) continue;
        if (typeof entry.timestamp === 'string' && entry.timestamp) {
            hasAnyTs = true;
            byExactTs.set(entry.timestamp, pods);
        }
        const ms = normalizeTimestampEpochMs(entry.timestamp);
        if (ms !== null) {
            hasAnyTs = true;
            if (!byEpochMs.has(ms)) byEpochMs.set(ms, pods);
        }
    }
    return (pt, idx) => {
        if (!list.length) return null;
        if (typeof pt?.timestamp === 'string' && pt.timestamp && byExactTs.has(pt.timestamp)) {
            return byExactTs.get(pt.timestamp);
        }
        const ms = normalizeTimestampEpochMs(pt?.timestamp);
        if (ms !== null && byEpochMs.has(ms)) {
            return byEpochMs.get(ms);
        }
        const ptHasTs = pt?.timestamp != null && pt.timestamp !== '';
        if ((!ptHasTs || !hasAnyTs) && serverSeriesLength > 0 && list.length === serverSeriesLength) {
            const entry = list[idx];
            return entry?.pods && typeof entry.pods === 'object' ? entry.pods : null;
        }
        return null;
    };
}

function componentFieldMean(instances, field) {
    let sum = 0;
    let count = 0;
    for (const inst of instances) {
        const v = toFiniteNumber(inst?.[field]);
        if (v !== null) {
            sum += v;
            count += 1;
        }
    }
    return count > 0 ? sum / count : null;
}

function resolveLegacyScaledPercent(instVal, rolePtVal, roleMean) {
    const instNum = toFiniteNumber(instVal);
    const roleNum = toFiniteNumber(rolePtVal);
    if (instNum !== null) {
        if (roleNum !== null) {
            if (roleMean !== null && roleMean > 0) {
                return clampPercent(instNum * (roleNum / roleMean));
            }
            return roleNum === 0 ? 0 : clampPercent(roleNum);
        }
        return clampPercent(instNum);
    }
    return roleNum !== null ? clampPercent(roleNum) : null;
}

export function buildRecordedFlowFrames(telemetry) {
    const serverTelemetry = telemetry?.server_telemetry;
    const baseFlow = buildRecordedFlowData(serverTelemetry);
    if (!baseFlow || !baseFlow.components?.length) return [];

    const clientSeries = telemetry?.client_series || {};
    const serverSeries = Array.isArray(serverTelemetry?.series) ? serverTelemetry.series : [];
    const roleSeries = Array.isArray(serverTelemetry?.role_series) ? serverTelemetry.role_series : [];
    const perPodSeries = Array.isArray(serverTelemetry?.per_pod_series) ? serverTelemetry.per_pod_series : [];
    const clientBuckets = Array.isArray(clientSeries?.buckets) ? clientSeries.buckets : [];
    const stepSeconds = firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5;
    const bucketSeconds = firstFiniteMetric(clientSeries?.bucket_seconds, 5) || 5;
    const originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, telemetry?.run_manifest);
    const perPodLookup = buildPerPodSeriesLookup(perPodSeries, serverSeries.length);

    const roleByExactTs = new Map();
    const roleByEpochMs = new Map();
    for (const rp of roleSeries) {
        if (!rp || typeof rp !== 'object') continue;
        if (typeof rp.timestamp === 'string' && rp.timestamp) roleByExactTs.set(rp.timestamp, rp);
        const ms = normalizeTimestampEpochMs(rp.timestamp);
        if (ms !== null && !roleByEpochMs.has(ms)) roleByEpochMs.set(ms, rp);
    }
    const roleLookupAt = (pt, idx) => {
        if (typeof pt?.timestamp === 'string' && pt.timestamp && roleByExactTs.has(pt.timestamp)) {
            return roleByExactTs.get(pt.timestamp);
        }
        const ms = normalizeTimestampEpochMs(pt?.timestamp);
        if (ms !== null && roleByEpochMs.has(ms)) {
            return roleByEpochMs.get(ms);
        }
        return roleSeries[idx] || null;
    };

    const indexedBuckets = clientBuckets.map((b, idx) => {
        const dur = firstFiniteMetric(
            b.end_seconds != null && b.start_seconds != null ? Number(b.end_seconds) - Number(b.start_seconds) : null,
            bucketSeconds,
        );
        const t = firstFiniteMetric(b.mid_seconds, b.time_seconds, b.end_seconds, b.elapsed_seconds, b.t, idx * bucketSeconds);
        const arrivedRps = firstFiniteMetric(
            b.arrived_rps,
            b.request_arrival_rps,
            b.arrived_requests != null && dur > 0 ? Number(b.arrived_requests) / dur : null,
        );
        const completedRps = firstFiniteMetric(b.completed_rps, b.throughput_rps, b.request_completion_rps);
        const failedRps = firstFiniteMetric(
            b.failed_rps,
            b.failed_requests != null && dur > 0 ? Number(b.failed_requests) / dur : null,
        );
        const outputTps = firstFiniteMetric(b.output_tok_per_s, b.output_tps, b.token_throughput_tps);
        const inflight = firstFiniteMetric(b.in_flight_concurrency, b.client_inflight, b.in_flight);
        return { t, arrivedRps, completedRps, failedRps, outputTps, inflight, raw: b };
    });

    const findNearestBucket = (targetT) => {
        if (!indexedBuckets.length) return null;
        let best = null;
        let bestDist = Infinity;
        const limit = Math.max(5, stepSeconds, bucketSeconds);
        for (const item of indexedBuckets) {
            const dist = Math.abs(item.t - targetT);
            if (dist <= limit && dist < bestDist) {
                bestDist = dist;
                best = item;
            }
        }
        return best;
    };

    const engineStages = baseFlow.components.filter((c) => c.role !== 'epp');
    const soleEngineStage = engineStages.length === 1;
    const stageShares = new Map(
        baseFlow.components.map((comp) => [comp.role, instanceShareWeights(comp.instances || [])]),
    );

    const timelineSource = serverSeries.length > 0
        ? serverSeries.map((pt, idx) => ({
            t: pointRelativeSeconds(pt, originMs, idx * stepSeconds),
            idx,
            srvPt: pt,
            rolePt: roleLookupAt(pt, idx),
            bucket: null,
        }))
        : indexedBuckets.map((b, idx) => ({
            t: b.t,
            idx,
            srvPt: {},
            rolePt: null,
            bucket: b,
        }));

    if (!timelineSource.length) return [];

    return timelineSource.map((entry) => {
        const { t, idx: frameIdx, srvPt, rolePt } = entry;
        const bucket = entry.bucket || findNearestBucket(t);
        const podsAtT = perPodLookup(srvPt, frameIdx);
        const prefillRunning = firstFiniteMetric(rolePt?.prefill_running_requests);
        const decodeRunning = firstFiniteMetric(rolePt?.decode_running_requests);

        const components = baseFlow.components.map((comp) => {
            const role = comp.role;
            const instances = comp.instances || [];
            const shares = stageShares.get(role) || [];

            if (role === 'epp') {
                const reqRate = firstFiniteMetric(
                    srvPt.router_request_rate_rps,
                    srvPt.router_scheduler_attempt_rate_rps,
                    srvPt.request_rate_rps,
                    bucket?.completedRps,
                    bucket?.arrivedRps,
                );
                const failRate = firstFiniteMetric(srvPt.failed_request_rate_rps, bucket?.failedRps, 0);
                const successRate = reqRate !== null ? Math.max(0, reqRate - failRate) : null;
                const inflight = firstFiniteMetric(
                    srvPt.epp_inflight_requests,
                    srvPt.router_running_requests,
                    srvPt.running_requests,
                    bucket?.inflight,
                );
                return {
                    ...comp,
                    arrival_request_rate: bucket?.arrivedRps ?? reqRate,
                    request_rate: reqRate,
                    success_request_rate: successRate,
                    failed_request_rate: failRate,
                    instances: instances.map((inst) => ({
                        ...inst,
                        request_rate: reqRate,
                        success_request_rate: successRate,
                        failed_request_rate: failRate,
                        input_token_rate: firstFiniteMetric(srvPt.router_input_token_rate_tps, srvPt.input_token_rate_tps),
                        output_token_rate: firstFiniteMetric(srvPt.output_token_rate_tps, bucket?.outputTps),
                        queue_length: inflight,
                        ...(prefillRunning !== null ? { prefill_inflight: prefillRunning } : {}),
                        ...(decodeRunning !== null ? { decode_inflight: decodeRunning } : {}),
                    })),
                };
            }

            const rolePrefixes = role === 'worker' ? ['worker', 'model-server', 'decode'] : [role];
            const pickRoleMetric = (suffix) => {
                if (!rolePt) return null;
                for (const prefix of rolePrefixes) {
                    const val = firstFiniteMetric(rolePt[`${prefix}_${suffix}`]);
                    if (val !== null) return val;
                }
                return null;
            };

            const reqRate = firstFiniteMetric(
                pickRoleMetric('request_rate_rps'),
                soleEngineStage ? firstFiniteMetric(srvPt.request_rate_rps, bucket?.completedRps) : null,
            );
            const failRate = firstFiniteMetric(
                pickRoleMetric('failed_request_rate_rps'),
                soleEngineStage ? firstFiniteMetric(srvPt.failed_request_rate_rps, bucket?.failedRps) : null,
            );
            const inTok = firstFiniteMetric(
                pickRoleMetric('input_token_rate_tps'),
                soleEngineStage ? srvPt.input_token_rate_tps : null,
            );
            const outTok = firstFiniteMetric(
                pickRoleMetric('output_token_rate_tps'),
                soleEngineStage ? firstFiniteMetric(srvPt.output_token_rate_tps, bucket?.outputTps) : null,
            );
            const waiting = firstFiniteMetric(
                pickRoleMetric('waiting_requests'),
                soleEngineStage ? firstFiniteMetric(srvPt.waiting_requests, srvPt.queue_depth) : null,
            );
            const kvPct = firstFiniteMetric(
                pickRoleMetric('kv_cache_usage_percent'),
                soleEngineStage ? firstFiniteMetric(srvPt.kv_cache_usage_percent, srvPt.gpu_cache_usage_percent) : null,
            );
            const srvPrefixRatio = toFiniteNumber(srvPt?.prefix_cache_hit_ratio);
            const prefixHit = firstFiniteMetric(
                pickRoleMetric('prefix_cache_hit_percent'),
                soleEngineStage
                    ? firstFiniteMetric(srvPt.prefix_cache_hit_percent, srvPrefixRatio !== null ? srvPrefixRatio * 100 : null)
                    : null,
            );
            const extHit = firstFiniteMetric(
                pickRoleMetric('external_prefix_cache_hit_percent'),
                soleEngineStage ? srvPt.external_prefix_cache_hit_percent : null,
            );

            const kvMean = componentFieldMean(instances, 'kv_cache_usage_perc');
            const prefixMean = componentFieldMean(instances, 'prefix_cache_hit_rate');
            const extMean = componentFieldMean(instances, 'external_prefix_cache_hit_rate');

            const frameInstances = instances.map((inst, instIdx) => {
                const share = shares[instIdx] ?? (1 / Math.max(1, instances.length));
                const podPt = podsAtT && inst.name ? podsAtT[inst.name] : null;
                const instReq = firstFiniteMetric(
                    podPt?.request_rate_rps,
                    reqRate !== null ? reqRate * share : null,
                );
                const instFail = firstFiniteMetric(
                    podPt?.failed_request_rate_rps,
                    failRate !== null ? failRate * share : null,
                );
                const instSuccess = firstFiniteMetric(
                    podPt?.success_request_rate_rps,
                    instReq !== null ? Math.max(0, instReq - (instFail ?? 0)) : null,
                );
                const instInTok = firstFiniteMetric(
                    podPt?.input_token_rate_tps,
                    inTok !== null ? inTok * share : null,
                );
                const instOutTok = firstFiniteMetric(
                    podPt?.output_token_rate_tps,
                    outTok !== null ? outTok * share : null,
                );
                const instQueue = firstFiniteMetric(
                    podPt?.waiting_requests,
                    podPt?.queue_length,
                    waiting !== null ? waiting * share : null,
                );

                const podKv = firstFiniteMetric(podPt?.kv_cache_usage_percent, podPt?.gpu_cache_usage_percent);
                const podPrefixRatio = toFiniteNumber(podPt?.prefix_cache_hit_ratio);
                const podPrefix = firstFiniteMetric(
                    podPt?.prefix_cache_hit_percent,
                    podPrefixRatio !== null ? podPrefixRatio * 100 : null,
                );
                const podExt = firstFiniteMetric(podPt?.external_prefix_cache_hit_percent);

                return {
                    ...inst,
                    request_rate: instReq,
                    success_request_rate: instSuccess,
                    failed_request_rate: instFail,
                    input_token_rate: instInTok,
                    output_token_rate: instOutTok,
                    queue_length: instQueue,
                    kv_cache_usage_perc: podKv !== null
                        ? clampPercent(podKv)
                        : resolveLegacyScaledPercent(inst.kv_cache_usage_perc, kvPct, kvMean),
                    prefix_cache_hit_rate: podPrefix !== null
                        ? clampPercent(podPrefix)
                        : resolveLegacyScaledPercent(inst.prefix_cache_hit_rate, prefixHit, prefixMean),
                    external_prefix_cache_hit_rate: podExt !== null
                        ? clampPercent(podExt)
                        : resolveLegacyScaledPercent(inst.external_prefix_cache_hit_rate, extHit, extMean),
                };
            });

            return {
                ...comp,
                arrival_request_rate: comp === baseFlow.components[0] ? (bucket?.arrivedRps ?? reqRate) : undefined,
                kv_cache_usage_perc: kvPct !== null
                    ? clampPercent(kvPct)
                    : componentFieldMean(frameInstances, 'kv_cache_usage_perc'),
                prefix_cache_hit_rate: prefixHit !== null
                    ? clampPercent(prefixHit)
                    : componentFieldMean(frameInstances, 'prefix_cache_hit_rate'),
                external_prefix_cache_hit_rate: extHit !== null
                    ? clampPercent(extHit)
                    : componentFieldMean(frameInstances, 'external_prefix_cache_hit_rate'),
                instances: frameInstances,
            };
        });

        const frameRps = firstFiniteMetric(
            srvPt.request_rate_rps,
            rolePt?.decode_request_rate_rps,
            srvPt.router_request_rate_rps,
            bucket?.completedRps,
            bucket?.arrivedRps,
        );
        const frameOutputTps = firstFiniteMetric(
            srvPt.output_token_rate_tps,
            rolePt?.decode_output_token_rate_tps,
            bucket?.outputTps,
        );
        const frameRunning = firstFiniteMetric(
            srvPt.running_requests,
            (prefillRunning ?? 0) + (decodeRunning ?? 0) > 0 || prefillRunning !== null || decodeRunning !== null
                ? (prefillRunning ?? 0) + (decodeRunning ?? 0)
                : null,
            bucket?.inflight,
        );
        const frameWaiting = firstFiniteMetric(
            srvPt.queue_depth,
            srvPt.waiting_requests,
            rolePt?.decode_waiting_requests,
            rolePt?.prefill_waiting_requests,
        );
        const frameKvPct = firstFiniteMetric(
            srvPt.kv_cache_usage_percent,
            srvPt.gpu_cache_usage_percent,
            rolePt?.decode_kv_cache_usage_percent,
            rolePt?.prefill_kv_cache_usage_percent,
        );
        const hasFrameTraffic = [frameRps, frameOutputTps, frameRunning, bucket?.arrivedRps].some(
            (v) => v !== null && v > 0,
        ) || components.some((comp) => (comp.instances || []).some((inst) => (
            ['request_rate', 'input_token_rate', 'output_token_rate'].some((key) => Number.isFinite(inst[key]) && inst[key] > 0)
        )));

        return {
            t,
            rps: frameRps,
            outputTps: frameOutputTps,
            runningRequests: frameRunning,
            waitingRequests: frameWaiting,
            kvCachePct: frameKvPct,
            hasTraffic: hasFrameTraffic,
            flowData: {
                ...baseFlow,
                hasTraffic: hasFrameTraffic || baseFlow.hasTraffic,
                components,
            },
        };
    });
}

const STAGE_LABELS = {
    epp_processing: 'EPP Processing',
    epp_scheduling: 'EPP Scheduling',
    queue_time: 'Queue Wait',
    kv_transfer: 'KV Transfer (NIXL)',
    prefill_time: 'Prefill Execution',
    prefill_api_overhead: 'Engine API & Tokenization',
    in_cluster_routing: 'In-Cluster Routing',
    decode_ttft_step: 'Decode First-Token',
    engine_overhead: 'Legacy Server Residual',
    gateway_overhead: 'Gateway & Routing Overhead',
    decode_time: 'Decode Generation',
    ttft_unattributed: 'Client TTFT',
    client_ttft: 'Client TTFT',
};

const MAX_EPP_TTFT_MS = 600_000;
const UNBOUNDED_RESIDUAL_CAVEAT = 'EPP request TTFT and EPP processing duration were not collected in this snapshot; Ingress, AuthZ & Proxy Residual bundles external gateway, authentication, and network latency together with EPP processing, Prefill HTTP overhead, and in-cluster routing sidecar hops. Refresh telemetry or re-run to separate them.';

const SERVER_STAGE_STACK_KEYS = ['epp_sched_ms', 'queue_ms', 'prefill_ms', 'decode_ms'];
const SERVER_PD_STAGE_STACK_KEYS = ['epp_sched_ms', 'queue_ms', 'prefill_ms', 'kv_transfer_ms', 'decode_ttft_step_ms', 'decode_ms'];
const PD_POOLED_STAGE_STACK_KEYS = ['epp_sched_ms', 'kv_transfer_ms', 'ttft_unattributed_ms', 'decode_ms'];
const CLIENT_STAGE_STACK_KEYS = ['ttft_ms', 'decode_ms'];
const E2E_STAGE_KEYS = [
    'epp_processing',
    'epp_scheduling',
    'queue_time',
    'prefill_time',
    'prefill_api_overhead',
    'in_cluster_routing',
    'kv_transfer',
    'decode_ttft_step',
    'gateway_overhead',
    'decode_time',
];
const TTFT_STAGE_KEYS = [
    'epp_processing',
    'epp_scheduling',
    'queue_time',
    'prefill_time',
    'prefill_api_overhead',
    'in_cluster_routing',
    'kv_transfer',
    'decode_ttft_step',
    'gateway_overhead',
];
const E2E_STAGE_TIE_ORDER = [
    'queue_time',
    'prefill_time',
    'prefill_api_overhead',
    'in_cluster_routing',
    'kv_transfer',
    'decode_ttft_step',
    'decode_time',
    'gateway_overhead',
    'epp_processing',
    'epp_scheduling',
    'engine_overhead',
];
const TTFT_STAGE_TIE_ORDER = [
    'queue_time',
    'prefill_time',
    'prefill_api_overhead',
    'in_cluster_routing',
    'kv_transfer',
    'decode_ttft_step',
    'gateway_overhead',
    'epp_processing',
    'epp_scheduling',
    'engine_overhead',
];
const PD_POOLED_CAVEAT = 'Legacy P/D server telemetry pooled Prefill and Decode histograms together, distorting per-stage quantiles. Showing Client E2E/TTFT split with measured EPP Scheduling and NIXL KV Transfer; refresh telemetry against Prometheus or re-run for role-separated Queue/Prefill/Decode attribution.';
const ROLE_LATENCY_KEYS = [
    'vllm_queue_time_p50_ms',
    'vllm_queue_time_p90_ms',
    'vllm_queue_time_p99_ms',
    'vllm_queue_time_mean_ms',
    'vllm_prefill_time_p50_ms',
    'vllm_prefill_time_p90_ms',
    'vllm_prefill_time_p99_ms',
    'vllm_prefill_time_mean_ms',
    'vllm_decode_time_p50_ms',
    'vllm_decode_time_p90_ms',
    'vllm_decode_time_p99_ms',
    'vllm_decode_time_mean_ms',
    'vllm_ttft_p50_ms',
    'vllm_ttft_p90_ms',
    'vllm_ttft_p99_ms',
    'vllm_ttft_mean_ms',
    'vllm_e2e_p50_ms',
    'vllm_e2e_p90_ms',
    'vllm_e2e_p99_ms',
    'vllm_e2e_mean_ms',
];
const SERVER_LATENCY_PREFIXES = [
    'vllm_prefill_time_',
    'vllm_queue_time_',
    'vllm_decode_time_',
    'vllm_ttft_',
    'http_request_latency_',
    'nixl_transfer_latency_',
    'prefill_time_',
    'queue_time_',
    'decode_time_',
];
const ROUTER_LATENCY_PREFIXES = [
    'scheduler_latency_',
    'scheduler_e2e_',
    'epp_processing_latency_',
    'router_scheduler_latency_',
    'router_scheduler_e2e_',
    'router_epp_processing_latency_',
];

export function isFiniteMetricValue(val) {
    return toFiniteNumber(val) !== null;
}

function nonNegMetric(val) {
    if (!isFiniteMetricValue(val)) return null;
    return Math.round(Math.max(0, Number(val)) * 1000) / 1000;
}

function validEppTtftMetric(val) {
    const numeric = toFiniteNumber(val);
    return numeric !== null && numeric >= 0 && numeric <= MAX_EPP_TTFT_MS ? round3(numeric) : null;
}

function boundedMetric(val, maxValid = Infinity) {
    if (maxValid < Infinity) {
        const numeric = toFiniteNumber(val);
        return numeric !== null && numeric >= 0 && numeric <= maxValid ? round3(numeric) : null;
    }
    return nonNegMetric(val);
}

function round1(val) {
    return Math.round(val * 10) / 10;
}

function round3(val) {
    return Math.round(val * 1000) / 1000;
}

export function resolveGatewayAttributionLabel(gatewayAttributionMode = null) {
    if (gatewayAttributionMode === 'epp_bounded') return 'External Gateway, AuthZ & Network';
    if (gatewayAttributionMode === 'unbounded_residual') return 'Ingress, AuthZ & Proxy Residual';
    return 'Gateway & Routing Overhead';
}

export function formatStageName(stageKey, source = null, options = {}) {
    if (!stageKey) return '—';
    const key = String(stageKey).trim().toLowerCase();
    const isRoleSeparatedPd = Boolean(options?.isRoleSeparatedPd);
    const gatewayAttributionMode = options?.gatewayAttributionMode ?? null;
    if (key === 'queue_time' && isRoleSeparatedPd) {
        return 'Prefill Queue';
    }
    if (key === 'prefill_api_overhead') {
        return isRoleSeparatedPd ? 'Prefill API & HTTP Overhead' : 'Engine API & Tokenization';
    }
    if (key === 'in_cluster_routing') {
        return isRoleSeparatedPd ? 'In-Cluster P/D Routing & Sidecar' : 'In-Cluster Routing';
    }
    if (key === 'gateway_overhead') {
        return resolveGatewayAttributionLabel(gatewayAttributionMode);
    }
    if (key === 'ttft_unattributed' && source === 'pd_pooled_fallback') {
        return 'P/D Engine & Gateway TTFT';
    }
    return STAGE_LABELS[key] || displayName(key);
}

function hasRoleSeparatedLatency(serverTelemetry) {
    if (!serverTelemetry || typeof serverTelemetry !== 'object') return false;
    const summaryByRole = serverTelemetry.summary_by_role;
    const roleSeries = Array.isArray(serverTelemetry.role_series) ? serverTelemetry.role_series : [];
    const hasPrefillSummary = Boolean(
        summaryByRole?.prefill && ROLE_LATENCY_KEYS.some((k) => summaryByRole.prefill[k] != null),
    );
    const hasDecodeSummary = Boolean(
        summaryByRole?.decode && ROLE_LATENCY_KEYS.some((k) => summaryByRole.decode[k] != null),
    );
    const hasPrefillSeries = roleSeries.some((pt) => pt && typeof pt === 'object' && ROLE_LATENCY_KEYS.some(
        (k) => isFiniteMetricValue(pt[`prefill_${k}`]),
    ));
    const hasDecodeSeries = roleSeries.some((pt) => pt && typeof pt === 'object' && ROLE_LATENCY_KEYS.some(
        (k) => isFiniteMetricValue(pt[`decode_${k}`]),
    ));
    return (hasPrefillSummary || hasPrefillSeries) && (hasDecodeSummary || hasDecodeSeries);
}

export function isLegacyPooledPd(forensics, serverTelemetry) {
    const slb = forensics?.stage_latency_breakdown;
    const decomp = forensics?.ttft_decomposition;
    if (slb?.source === 'pd_pooled_fallback' || decomp?.source === 'pd_pooled_fallback') {
        return true;
    }
    if (slb?.source === 'server_telemetry' && slb?.role_breakdown && typeof slb.role_breakdown === 'object') {
        const rb = slb.role_breakdown;
        const hasRbLatency = [
            'prefill_p50_ms',
            'queue_p50_ms',
            'decode_p50_ms',
            'queue_raw_p50_ms',
            'prefill_p99_ms',
            'queue_p99_ms',
            'decode_p99_ms',
            'queue_raw_p99_ms',
            'prefill_mean_ms',
            'decode_mean_ms',
        ].some((k) => isFiniteMetricValue(rb.prefill?.[k]) || isFiniteMetricValue(rb.decode?.[k]));
        if (hasRbLatency) return false;
    }
    if (!serverTelemetry || serverTelemetry.available === false || serverTelemetry.status === 'unavailable') {
        return false;
    }
    const vllmStageSource = serverTelemetry?.metric_sources?.vllm_stage_latencies;
    if (vllmStageSource === 'pooled_namespace_legacy') return true;
    if (vllmStageSource === 'role_separated' || vllmStageSource === 'aggregated_namespace') return false;
    if (hasRoleSeparatedLatency(serverTelemetry)) return false;

    const topologyMode = String(serverTelemetry?.topology_mode || serverTelemetry?.topology?.mode || '').toLowerCase();
    const rawPerPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    const perPod = rawPerPod.filter((pod) => !isBenchmarkRunnerPod(pod));
    const podRoles = new Set(perPod.map((pod) => effectivePodRole(pod)));
    const roleSeries = Array.isArray(serverTelemetry?.role_series) ? serverTelemetry.role_series : [];
    const summaryByRole = serverTelemetry?.summary_by_role || {};
    const roleSummary = serverTelemetry?.derived?.role_summary || {};
    const components = serverTelemetry?.components || {};

    const hasPrefillRole = podRoles.has('prefill')
        || Boolean(summaryByRole.prefill)
        || Boolean(roleSummary.prefill)
        || (Array.isArray(components.prefill) ? components.prefill.length > 0 : Boolean(components.prefill))
        || roleSeries.some((pt) => pt && Object.keys(pt).some((k) => k.startsWith('prefill_')));
    const hasDecodeRole = podRoles.has('decode')
        || Boolean(summaryByRole.decode)
        || Boolean(roleSummary.decode)
        || (Array.isArray(components.decode) ? components.decode.length > 0 : Boolean(components.decode))
        || roleSeries.some((pt) => pt && Object.keys(pt).some((k) => k.startsWith('decode_')));
    const isDisagg = topologyMode === 'disaggregated' || (hasPrefillRole && hasDecodeRole);
    return Boolean(isDisagg && hasPrefillRole && hasDecodeRole);
}

export function stageAreaLayers(source, hasKvTransfer = false, options = {}) {
    const { hasDecodeFirstToken = false, isRoleSeparatedPd = false } = options || {};
    if (source === 'client_fallback') {
        return [
            { key: 'ttft_ms', label: 'Client TTFT (Unattributed)', colorIndex: 0 },
            { key: 'decode_ms', label: 'Decode Generation (Est.)', colorIndex: 1 },
        ];
    }
    if (source === 'pd_pooled_fallback') {
        const pdLayers = [
            { key: 'epp_sched_ms', label: 'EPP Scheduling', colorIndex: 3 },
        ];
        if (hasKvTransfer) {
            pdLayers.push({ key: 'kv_transfer_ms', label: 'KV Transfer (NIXL)', colorIndex: 4 });
        }
        pdLayers.push(
            { key: 'ttft_unattributed_ms', label: 'P/D Engine & Gateway TTFT', colorIndex: 0 },
            { key: 'decode_ms', label: 'Decode Generation (Est.)', colorIndex: 1 },
        );
        return pdLayers;
    }
    const layers = [
        { key: 'epp_sched_ms', label: 'EPP Scheduling', colorIndex: 3 },
        { key: 'queue_ms', label: isRoleSeparatedPd ? 'Prefill Queue' : 'Queue Wait', colorIndex: 2 },
        { key: 'prefill_ms', label: 'Prefill Execution', colorIndex: 0 },
    ];
    if (hasKvTransfer) {
        layers.push({ key: 'kv_transfer_ms', label: 'KV Transfer (NIXL)', colorIndex: 4 });
    }
    if (hasDecodeFirstToken) {
        layers.push({ key: 'decode_ttft_step_ms', label: 'Decode First-Token', colorIndex: 5 });
    }
    layers.push({ key: 'decode_ms', label: 'Decode Generation', colorIndex: 1 });
    return layers;
}

export function normalizeStageStackSeries(rows, keys) {
    if (!Array.isArray(rows) || !rows.length || !Array.isArray(keys) || !keys.length) {
        return Array.isArray(rows) ? rows : [];
    }
    return rows.map((row) => {
        const hasAnyFinite = keys.some((key) => isFiniteMetricValue(row?.[key]));
        const next = { ...row };
        for (const key of keys) {
            next[key] = hasAnyFinite
                ? (isFiniteMetricValue(row?.[key]) ? Math.max(0, Number(row[key])) : 0)
                : null;
        }
        return next;
    });
}

function hasAnyFiniteSeriesKey(rows, keys) {
    return Array.isArray(rows) && rows.some((row) => keys.some((key) => isFiniteMetricValue(row?.[key])));
}

function readSummaryStat(source, keys, statKeys = ['mean']) {
    if (!source || typeof source !== 'object') return null;
    for (const key of keys) {
        const raw = source[key];
        if (raw === null || raw === undefined) continue;
        if (typeof raw === 'object') {
            for (const statKey of statKeys) {
                const candidate = nonNegMetric(raw[statKey]);
                if (candidate !== null) return candidate;
            }
        } else {
            const candidate = nonNegMetric(raw);
            if (candidate !== null) return candidate;
        }
    }
    return null;
}

function readBoundedSummaryStat(source, keys, statKeys = ['mean'], maxValid = Infinity) {
    if (maxValid === Infinity) return readSummaryStat(source, keys, statKeys);
    if (!source || typeof source !== 'object') return null;
    for (const key of keys) {
        const raw = source[key];
        if (raw === null || raw === undefined) continue;
        if (typeof raw === 'object') {
            for (const statKey of statKeys) {
                const candidate = boundedMetric(raw[statKey], maxValid);
                if (candidate !== null) return candidate;
            }
        } else {
            const candidate = boundedMetric(raw, maxValid);
            if (candidate !== null) return candidate;
        }
    }
    return null;
}

function hasAnyFiniteLatencyInObj(obj, prefixes) {
    if (!obj || typeof obj !== 'object') return false;
    for (const [k, raw] of Object.entries(obj)) {
        if (k.endsWith('_rate_rps')) continue;
        if (!prefixes.some((prefix) => k.startsWith(prefix))) continue;
        if (raw && typeof raw === 'object') {
            if (Object.values(raw).some((v) => nonNegMetric(v) !== null)) return true;
        } else if (nonNegMetric(raw) !== null) {
            return true;
        }
    }
    return false;
}

function hasValidEppTtftInObj(obj, keyPrefix) {
    if (!obj || typeof obj !== 'object') return false;
    for (const suffix of ['mean_ms', 'p50_ms', 'p90_ms', 'p99_ms']) {
        const raw = obj[`${keyPrefix}${suffix}`];
        if (raw && typeof raw === 'object') {
            if (Object.values(raw).some((v) => validEppTtftMetric(v) !== null)) return true;
        } else if (validEppTtftMetric(raw) !== null) {
            return true;
        }
    }
    return false;
}

export function hasServerLatencyTelemetry(serverTelemetry) {
    if (!serverTelemetry || typeof serverTelemetry !== 'object') return false;
    if (serverTelemetry.available === false || serverTelemetry.status === 'unavailable') return false;
    if (
        serverTelemetry.ttft_window_summary?.source === 'prometheus_counter_delta'
        && serverTelemetry.ttft_window_summary?.means_ms
        && typeof serverTelemetry.ttft_window_summary.means_ms === 'object'
        && Object.entries(serverTelemetry.ttft_window_summary.means_ms).some(([k, v]) => (
            k === 'epp_ttft' ? validEppTtftMetric(v) !== null : nonNegMetric(v) !== null
        ))
    ) {
        return true;
    }
    if (hasAnyFiniteLatencyInObj(serverTelemetry.summary, SERVER_LATENCY_PREFIXES)) return true;
    const byRole = serverTelemetry.summary_by_role;
    if (
        hasAnyFiniteLatencyInObj(byRole?.prefill, SERVER_LATENCY_PREFIXES)
        || hasAnyFiniteLatencyInObj(byRole?.decode, SERVER_LATENCY_PREFIXES)
    ) {
        return true;
    }
    if (
        hasAnyFiniteLatencyInObj(serverTelemetry.router, ROUTER_LATENCY_PREFIXES)
        || hasValidEppTtftInObj(serverTelemetry.router, 'epp_ttft_')
    ) {
        return true;
    }
    const srvSeries = Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const seriesPrefixes = [...SERVER_LATENCY_PREFIXES, ...ROUTER_LATENCY_PREFIXES];
    if (srvSeries.some((pt) => hasAnyFiniteLatencyInObj(pt, seriesPrefixes) || hasValidEppTtftInObj(pt, 'router_epp_ttft_'))) {
        return true;
    }
    const roleSeries = Array.isArray(serverTelemetry.role_series) ? serverTelemetry.role_series : [];
    return roleSeries.some((pt) => {
        if (!pt || typeof pt !== 'object') return false;
        return Object.entries(pt).some(([k, v]) => {
            if (k.endsWith('_rate_rps')) return false;
            const stripped = k.startsWith('prefill_')
                ? k.slice('prefill_'.length)
                : (k.startsWith('decode_') ? k.slice('decode_'.length) : null);
            return Boolean(stripped && SERVER_LATENCY_PREFIXES.some((p) => stripped.startsWith(p)) && nonNegMetric(v) !== null);
        });
    });
}

function seriesPercentile(values, pct) {
    if (!Array.isArray(values) || !values.length) return null;
    const ordered = [...values].sort((a, b) => a - b);
    const idx = Math.min(ordered.length - 1, Math.max(0, Math.ceil((ordered.length * pct) / 100) - 1));
    return round3(ordered[idx]);
}

function aggregateSeriesValues(values, aggMode) {
    if (!Array.isArray(values) || !values.length) return null;
    if (aggMode === 'max') return round3(Math.max(...values));
    if (aggMode === 'p99') return seriesPercentile(values, 99);
    const sum = values.reduce((acc, v) => acc + v, 0);
    return round3(sum / values.length);
}

function steadyPointRelSeconds(pt, originMsValue) {
    if (typeof pt?.timestamp === 'string' && pt.timestamp && originMsValue !== null) {
        const tsMs = Date.parse(pt.timestamp);
        if (Number.isFinite(tsMs)) return (tsMs - originMsValue) / 1000;
    }
    return firstFiniteMetric(pt?.elapsed_seconds, pt?.time_seconds, pt?.t);
}

function filterSteadyPoints(points, originMsValue, warmupSec) {
    if (!Array.isArray(points) || !points.length) return [];
    const valid = points.filter((pt) => pt && typeof pt === 'object');
    if (!(warmupSec > 0)) return valid;
    const steady = [];
    for (const pt of valid) {
        const relSec = steadyPointRelSeconds(pt, originMsValue);
        if (relSec !== null && relSec < warmupSec) {
            continue;
        }
        steady.push(pt);
    }
    return steady.length > 0 ? steady : valid;
}

function filterTtftSteadyPoints(steadyPoints, originMsValue, effWarmup, clientSeries, stepSeconds = 5) {
    if (!Array.isArray(steadyPoints) || !steadyPoints.length) return [];
    const drainStart = toFiniteNumber(clientSeries?.dispatch_duration_seconds);
    const totalDuration = firstFiniteMetric(
        clientSeries?.duration_seconds,
        clientSeries?.windows?.full?.duration_seconds,
    );
    if (
        drainStart === null
        || !(drainStart > effWarmup + stepSeconds)
        || (totalDuration !== null && (totalDuration - drainStart) <= stepSeconds)
    ) {
        return steadyPoints;
    }
    const filtered = [];
    for (const pt of steadyPoints) {
        const relSec = steadyPointRelSeconds(pt, originMsValue);
        if (relSec !== null && relSec > drainStart) {
            continue;
        }
        filtered.push(pt);
    }
    return filtered.length > 0 ? filtered : steadyPoints;
}

function rateWeightedSeriesMean(points, valueKeys, weightKeys, maxValid = Infinity) {
    if (!Array.isArray(points) || !points.length) return null;
    let weightedSum = 0;
    let weightTotal = 0;
    for (const pt of points) {
        if (!pt || typeof pt !== 'object') continue;
        let val = null;
        for (const vk of valueKeys) {
            const candidate = boundedMetric(pt[vk], maxValid);
            if (candidate !== null) {
                val = candidate;
                break;
            }
        }
        if (val === null) continue;
        let weight = null;
        for (const wk of weightKeys) {
            const w = toFiniteNumber(pt[wk]);
            if (w !== null && w > 0) {
                weight = w;
                break;
            }
        }
        if (weight !== null) {
            weightedSum += val * weight;
            weightTotal += weight;
        }
    }
    return weightTotal > 0 ? round3(weightedSum / weightTotal) : null;
}

function resolveAlignedTtftWindowSummary(serverTelemetry, effWarmup) {
    const tws = serverTelemetry?.ttft_window_summary;
    if (!tws || typeof tws !== 'object' || tws.source !== 'prometheus_counter_delta') return null;
    const winWarmup = toFiniteNumber(tws?.window?.warmup_seconds);
    if (winWarmup !== null && Math.abs(winWarmup - effWarmup) > 1.0) return null;
    return tws;
}

function seriesArithmeticMean(rows, key, maxValid = Infinity) {
    if (!Array.isArray(rows) || !rows.length) return null;
    let sum = 0;
    let count = 0;
    for (const row of rows) {
        const val = boundedMetric(row?.[key], maxValid);
        if (val !== null) {
            sum += val;
            count += 1;
        }
    }
    return count > 0 ? round3(sum / count) : null;
}

function readWindowLatencyMetric(win, metricKey, quantile) {
    if (!win || typeof win !== 'object') return null;
    const msBlock = win[`${metricKey}_ms`];
    const baseBlock = win[metricKey];
    const statCandidates = quantile === 'mean' ? ['avg', 'mean', 'avg_ms', 'mean_ms'] : [quantile, `${quantile}_ms`];
    for (const block of [msBlock, baseBlock]) {
        if (block && typeof block === 'object') {
            for (const stat of statCandidates) {
                const candidate = nonNegMetric(block[stat]);
                if (candidate !== null) return candidate;
            }
        }
    }
    const flatCandidates = quantile === 'mean'
        ? [`${metricKey}_avg_ms`, `${metricKey}_mean_ms`]
        : [`${metricKey}_${quantile}_ms`];
    for (const flatKey of flatCandidates) {
        const candidate = nonNegMetric(win[flatKey]);
        if (candidate !== null) return candidate;
    }
    return null;
}

function readBucketLatencyMetric(bucket, metricKey, quantile) {
    if (!bucket || typeof bucket !== 'object') return null;
    const statCandidates = quantile === 'mean' ? ['mean', 'avg'] : [quantile];
    for (const blockKey of [metricKey, `${metricKey}_ms`]) {
        const block = bucket[blockKey];
        if (block && typeof block === 'object') {
            for (const stat of statCandidates) {
                const candidate = nonNegMetric(block[stat]);
                if (candidate !== null) return candidate;
            }
        }
    }
    const flatCandidates = quantile === 'mean'
        ? [`${metricKey}_mean_ms`, `${metricKey}_avg_ms`, `${metricKey}_ms`]
        : [`${metricKey}_${quantile}_ms`];
    for (const flatKey of flatCandidates) {
        const candidate = nonNegMetric(bucket[flatKey]);
        if (candidate !== null) return candidate;
    }
    return null;
}

function computeShareMap(valuesByKey, keys, denominator) {
    const out = {};
    const validDenom = denominator !== null && denominator !== undefined && Number.isFinite(denominator) && denominator > 0;
    for (const key of keys) {
        const val = valuesByKey[key];
        out[key] = validDenom && val !== null && val !== undefined ? round1((val / denominator) * 100) : null;
    }
    return out;
}

function dominantStageFromShares(shares, tieOrder) {
    if (!shares || typeof shares !== 'object') return null;
    let bestKey = null;
    let bestVal = 0;
    for (const key of tieOrder) {
        const val = shares[key];
        if (val !== null && val !== undefined && Number.isFinite(Number(val)) && Number(val) > 0) {
            const num = Number(val);
            if (bestKey === null || num > bestVal) {
                bestKey = key;
                bestVal = num;
            }
        }
    }
    return bestKey;
}

function buildStageReconciliation(clientE2eMs, totalStageMs, quantile) {
    if (clientE2eMs === null || totalStageMs === null || clientE2eMs <= 0) return null;
    const gapMs = round3(clientE2eMs - totalStageMs);
    const gapPct = round1((gapMs / clientE2eMs) * 100);
    return {
        client_e2e_ms: clientE2eMs,
        total_stage_ms: totalStageMs,
        e2e_gap_ms: gapMs,
        e2e_gap_pct: gapPct,
        quantile_non_additive: quantile !== 'mean',
    };
}

function clamp01(val) {
    if (!Number.isFinite(val)) return 1;
    return Math.min(1, Math.max(0, val));
}

function resolvePdOffloadRatio(serverTelemetry, steadySrvPoints, effWarmup) {
    if (effWarmup > 0 && Array.isArray(steadySrvPoints) && steadySrvPoints.length > 0) {
        let sumPd = 0;
        let sumReq = 0;
        let hasValid = false;
        for (const pt of steadySrvPoints) {
            const pdRps = toFiniteNumber(pt?.router_pd_decision_rate_rps);
            const reqRps = toFiniteNumber(pt?.router_request_rate_rps);
            if (pdRps !== null && pdRps >= 0 && reqRps !== null && reqRps > 0) {
                sumPd += pdRps;
                sumReq += reqRps;
                hasValid = true;
            }
        }
        if (hasValid && sumReq > 0) {
            return round3(clamp01(sumPd / sumReq) * 10) / 10 === clamp01(sumPd / sumReq)
                ? clamp01(sumPd / sumReq)
                : Math.round(clamp01(sumPd / sumReq) * 10000) / 10000;
        }
    }
    const routerPd = readSummaryStat(serverTelemetry?.router, ['pd_decision_rate_rps'], ['mean', 'avg']);
    const routerReq = readSummaryStat(serverTelemetry?.router, ['request_rate_rps'], ['mean', 'avg']);
    if (routerPd !== null && routerReq !== null && routerReq > 0) {
        return Math.round(clamp01(routerPd / routerReq) * 10000) / 10000;
    }
    const derivedRatio = toFiniteNumber(serverTelemetry?.derived?.pd_decision_ratio);
    if (derivedRatio !== null) {
        return Math.round(clamp01(derivedRatio / 100) * 10000) / 10000;
    }
    return 1;
}

function finalizeServerStageSlice({
    quantile,
    eppProcessingMs: rawEppProcessing = null,
    eppSchedulingMs: rawEppScheduling = null,
    queueTimeMs: rawQueue,
    kvTransferMs: rawKv,
    prefillTimeMs: rawPrefill,
    prefillApiOverheadMs: rawPrefillApiOverhead = null,
    decodeFirstTokenMs: rawDecodeFirstToken = null,
    decodeTimeMs,
    eppTtftMs: rawEppTtft = null,
    prefillHttpMs = null,
    eppRenderMs = null,
    prefillIpcParseMs = null,
    prefillHttpAsgiMs = null,
    decodeQueueMs = null,
    decodePrefillMs = null,
    nixlPostMs = null,
    clientTtftMs,
    clientE2eMs,
    serverTtftMs,
    serverE2eMs,
    pTtft = null,
    dTtft = null,
    useRolePd = false,
    sliceNote = null,
    windowAlignment = null,
}) {
    const eppProcessingMs = rawEppProcessing;
    const eppSchedulingMs = rawEppScheduling;
    const eppStageSource = eppProcessingMs !== null
        ? 'epp_processing'
        : (eppSchedulingMs !== null ? 'epp_scheduling' : null);
    const eppEffMs = eppStageSource === 'epp_processing' ? eppProcessingMs : eppSchedulingMs;
    const queueTimeMs = rawQueue;
    const kvTransferMs = rawKv;
    const prefillTimeMs = rawPrefill;
    const prefillApiOverheadMs = rawPrefillApiOverhead;
    const decodeFirstTokenMs = rawDecodeFirstToken;
    const validEppTtft = validEppTtftMetric(rawEppTtft);

    const isMean = quantile === 'mean';
    const hasEngineTtft = [queueTimeMs, kvTransferMs, prefillTimeMs, prefillApiOverheadMs, decodeFirstTokenMs].some((v) => v !== null);
    const innerTtftSum = (eppEffMs ?? 0)
        + (queueTimeMs ?? 0)
        + (prefillTimeMs ?? 0)
        + (prefillApiOverheadMs ?? 0)
        + (kvTransferMs ?? 0)
        + (decodeFirstTokenMs ?? 0);

    let inClusterRoutingMs = null;
    let gatewayAttributionMode = null;
    let measuredTtftSum = innerTtftSum;
    if (isMean && hasEngineTtft) {
        if (validEppTtft !== null) {
            gatewayAttributionMode = 'epp_bounded';
            inClusterRoutingMs = round3(Math.max(0, validEppTtft - innerTtftSum));
            measuredTtftSum = innerTtftSum + inClusterRoutingMs;
        } else {
            gatewayAttributionMode = 'unbounded_residual';
        }
    }

    const serverTtftClamped = !isMean
        && (
            (useRolePd && ((pTtft ?? 0) >= 9500 || (dTtft ?? 0) >= 9500))
            || (!useRolePd && serverTtftMs !== null && serverTtftMs >= 9500)
        )
        && clientTtftMs !== null
        && serverTtftMs !== null
        && clientTtftMs > serverTtftMs + 500;

    let gatewayOverheadMs = null;
    let ttftSkewMs = null;
    let serverTtftOverrunMs = null;
    let sliceCaveat = null;
    let finalSliceNote = sliceNote;

    if (hasEngineTtft && clientTtftMs !== null) {
        if (serverTtftClamped) {
            gatewayOverheadMs = null;
            sliceCaveat = 'Server TTFT quantile hit the 10 s Prometheus histogram ceiling; see Mean slice for unclamped exact additive attribution.';
        } else {
            gatewayOverheadMs = round3(Math.max(0, clientTtftMs - measuredTtftSum));
            if (measuredTtftSum > clientTtftMs) {
                ttftSkewMs = round3(clientTtftMs - measuredTtftSum);
                serverTtftOverrunMs = round3(Math.abs(ttftSkewMs));
                if (isMean && !finalSliceNote && measuredTtftSum > clientTtftMs + Math.max(1, 0.05 * clientTtftMs)) {
                    finalSliceNote = 'Measured server stage means exceed client Mean TTFT due to scrape-window boundary skew; directly measured stage values are preserved unscaled.';
                }
            }
        }
    }
    if (isMean && gatewayAttributionMode === 'unbounded_residual' && !sliceCaveat) {
        sliceCaveat = UNBOUNDED_RESIDUAL_CAVEAT;
    }

    const ttftParts = [
        eppEffMs,
        queueTimeMs,
        prefillTimeMs,
        prefillApiOverheadMs,
        inClusterRoutingMs,
        kvTransferMs,
        decodeFirstTokenMs,
        gatewayOverheadMs,
    ].filter((v) => v !== null);
    const ttftStageMs = ttftParts.length > 0 ? round3(ttftParts.reduce((sum, v) => sum + v, 0)) : null;

    const totalParts = [...ttftParts, decodeTimeMs].filter((v) => v !== null);
    const totalStageMs = totalParts.length > 0 ? round3(totalParts.reduce((sum, v) => sum + v, 0)) : null;

    const e2eValues = {
        epp_processing: eppStageSource === 'epp_processing' ? eppEffMs : null,
        epp_scheduling: eppStageSource === 'epp_scheduling' ? eppEffMs : null,
        queue_time: queueTimeMs,
        prefill_time: prefillTimeMs,
        prefill_api_overhead: prefillApiOverheadMs,
        in_cluster_routing: inClusterRoutingMs,
        kv_transfer: kvTransferMs,
        decode_ttft_step: decodeFirstTokenMs,
        gateway_overhead: gatewayOverheadMs,
        decode_time: decodeTimeMs,
    };
    const ttftValues = {
        epp_processing: eppStageSource === 'epp_processing' ? eppEffMs : null,
        epp_scheduling: eppStageSource === 'epp_scheduling' ? eppEffMs : null,
        queue_time: queueTimeMs,
        prefill_time: prefillTimeMs,
        prefill_api_overhead: prefillApiOverheadMs,
        in_cluster_routing: inClusterRoutingMs,
        kv_transfer: kvTransferMs,
        decode_ttft_step: decodeFirstTokenMs,
        gateway_overhead: gatewayOverheadMs,
    };

    return {
        available: true,
        source: 'server_telemetry',
        additive: isMean,
        epp_stage_source: eppStageSource,
        gateway_attribution_mode: gatewayAttributionMode,
        ...(isMean && windowAlignment ? { window_alignment: windowAlignment } : {}),
        epp_processing_ms: eppProcessingMs,
        epp_scheduling_ms: eppSchedulingMs,
        queue_time_ms: queueTimeMs,
        prefill_time_ms: prefillTimeMs,
        prefill_api_overhead_ms: prefillApiOverheadMs,
        in_cluster_routing_ms: inClusterRoutingMs,
        kv_transfer_ms: kvTransferMs,
        decode_ttft_step_ms: decodeFirstTokenMs,
        gateway_overhead_ms: gatewayOverheadMs,
        decode_time_ms: decodeTimeMs,
        epp_ttft_ms: validEppTtft,
        prefill_ttft_ms: pTtft,
        decode_ttft_ms: dTtft,
        prefill_http_ms: prefillHttpMs,
        epp_render_ms: eppRenderMs,
        prefill_ipc_parse_ms: prefillIpcParseMs,
        prefill_http_asgi_ms: prefillHttpAsgiMs,
        decode_queue_ms: decodeQueueMs,
        decode_prefill_ms: decodePrefillMs,
        nixl_post_ms: nixlPostMs,
        ttft_stage_ms: ttftStageMs,
        total_stage_ms: totalStageMs,
        client_ttft_ms: clientTtftMs,
        client_e2e_ms: clientE2eMs,
        server_ttft_ms: serverTtftMs,
        server_e2e_ms: serverE2eMs,
        ttft_skew_ms: ttftSkewMs,
        server_ttft_overrun_ms: serverTtftOverrunMs,
        server_ttft_clamped: serverTtftClamped,
        caveat: sliceCaveat,
        slice_note: finalSliceNote,
        reconciliation: buildStageReconciliation(clientE2eMs, totalStageMs, quantile),
        share_of_e2e_pct: computeShareMap(e2eValues, E2E_STAGE_KEYS, totalStageMs),
        share_of_ttft_pct: computeShareMap(ttftValues, TTFT_STAGE_KEYS, ttftStageMs),
    };
}

function aggSrvMetric({ summary, steadySrvPoints, effWarmup, aggMode, statOrder, seriesKeys, summaryKey, maxValid = Infinity }) {
    const steadyVals = [];
    for (const pt of steadySrvPoints) {
        for (const sk of seriesKeys) {
            const val = boundedMetric(pt?.[sk], maxValid);
            if (val !== null) {
                steadyVals.push(val);
                break;
            }
        }
    }
    if (effWarmup > 0 && steadyVals.length > 0) {
        return aggregateSeriesValues(steadyVals, aggMode);
    }
    const sumVal = readBoundedSummaryStat(summary, [summaryKey], statOrder, maxValid);
    if (sumVal !== null) return sumVal;
    return aggregateSeriesValues(steadyVals, aggMode);
}

function aggRoleMetric({ summaryByRole, steadyRolePoints, effWarmup, aggMode, statOrder, role, metricKey }) {
    const seriesKey = `${role}_${metricKey}`;
    const steadyVals = [];
    for (const pt of steadyRolePoints) {
        const val = nonNegMetric(pt?.[seriesKey]);
        if (val !== null) steadyVals.push(val);
    }
    if (effWarmup > 0 && steadyVals.length > 0) {
        return aggregateSeriesValues(steadyVals, aggMode);
    }
    const sumVal = readSummaryStat(summaryByRole?.[role], [metricKey], statOrder);
    if (sumVal !== null) return sumVal;
    return aggregateSeriesValues(steadyVals, aggMode);
}

function aggEppTailMetric({ router, steadySrvPoints, effWarmup, aggMode, statOrder }) {
    const levels = [
        {
            seriesKeys: ['router_scheduler_latency_p99_ms', 'router_scheduler_e2e_p99_ms'],
            routerKeys: ['scheduler_latency_p99_ms', 'scheduler_e2e_p99_ms'],
        },
        {
            seriesKeys: ['router_scheduler_latency_p95_ms'],
            routerKeys: ['scheduler_latency_p95_ms'],
        },
        {
            seriesKeys: ['router_scheduler_latency_p90_ms', 'router_scheduler_e2e_p90_ms'],
            routerKeys: ['scheduler_latency_p90_ms', 'scheduler_e2e_p90_ms'],
        },
    ];
    for (const level of levels) {
        const steadyVals = [];
        for (const pt of steadySrvPoints) {
            for (const sk of level.seriesKeys) {
                const val = nonNegMetric(pt?.[sk]);
                if (val !== null) {
                    steadyVals.push(val);
                    break;
                }
            }
        }
        if (effWarmup > 0 && steadyVals.length > 0) {
            return aggregateSeriesValues(steadyVals, aggMode);
        }
        const rVal = readSummaryStat(router, level.routerKeys, statOrder);
        if (rVal !== null) return rVal;
        const fallback = aggregateSeriesValues(steadyVals, aggMode);
        if (fallback !== null) return fallback;
    }
    return null;
}

function buildServerStageSlice(quantile, {
    summary,
    summaryByRole,
    router,
    steadyWindow,
    rawRows,
    ttftSteadySrvPoints = [],
    ttftSteadyRolePoints = [],
    ttftWindowSummary = null,
    effWarmup = 0,
    isDisaggregated,
    hasRoleSep = false,
    alpha = 1,
}) {
    const isP90 = quantile === 'p90';
    const isMean = quantile === 'mean';
    const routerStatOrder = isMean ? ['mean', 'avg'] : (isP90 ? ['mean', 'p90', 'p95'] : ['mean', 'p50']);
    const srvStatOrder = isMean ? ['mean', 'avg'] : (isP90 ? ['mean', 'p90'] : ['mean', 'p50']);
    const suffix = isMean ? 'mean' : (isP90 ? 'p90' : 'p50');
    const useRolePd = Boolean(isDisaggregated && hasRoleSep);
    const offloadAlpha = useRolePd ? clamp01(alpha) : 1;

    const twMeans = isMean && ttftWindowSummary?.means_ms ? ttftWindowSummary.means_ms : null;
    const twQuantiles = !isMean && ttftWindowSummary?.quantiles_ms ? ttftWindowSummary.quantiles_ms : null;

    let usedCounterDelta = false;
    let usedRateWeighted = false;
    let usedUnweightedSeries = false;
    let usedSummary = false;

    const resolveMeanRouter = (twKey, seriesKeys, routerKeys, weightKeys, maxValid = Infinity) => {
        if (twMeans && twKey && twMeans[twKey] != null) {
            const val = boundedMetric(twMeans[twKey], maxValid);
            if (val !== null) {
                usedCounterDelta = true;
                return val;
            }
        }
        const rw = rateWeightedSeriesMean(ttftSteadySrvPoints, seriesKeys, weightKeys, maxValid);
        if (rw !== null) {
            usedRateWeighted = true;
            return rw;
        }
        if (effWarmup > 0 && ttftSteadySrvPoints.length > 0) {
            for (const sk of seriesKeys) {
                const avg = seriesArithmeticMean(ttftSteadySrvPoints, sk, maxValid);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        const raw = readBoundedSummaryStat(router, routerKeys, ['mean', 'avg'], maxValid);
        if (raw !== null) {
            usedSummary = true;
            return raw;
        }
        if (ttftSteadySrvPoints.length > 0) {
            for (const sk of seriesKeys) {
                const avg = seriesArithmeticMean(ttftSteadySrvPoints, sk, maxValid);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        return null;
    };

    const resolveMeanSrv = (twKey, seriesKeys, summaryKeys, weightKeys) => {
        if (twMeans && twKey && twMeans[twKey] != null) {
            const val = nonNegMetric(twMeans[twKey]);
            if (val !== null) {
                usedCounterDelta = true;
                return val;
            }
        }
        const rw = rateWeightedSeriesMean(ttftSteadySrvPoints, seriesKeys, weightKeys);
        if (rw !== null) {
            usedRateWeighted = true;
            return rw;
        }
        if (effWarmup > 0 && ttftSteadySrvPoints.length > 0) {
            for (const sk of seriesKeys) {
                const avg = seriesArithmeticMean(ttftSteadySrvPoints, sk);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        const sumVal = readSummaryStat(summary, summaryKeys, ['mean', 'avg']);
        if (sumVal !== null) {
            usedSummary = true;
            return sumVal;
        }
        if (ttftSteadySrvPoints.length > 0) {
            for (const sk of seriesKeys) {
                const avg = seriesArithmeticMean(ttftSteadySrvPoints, sk);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        return null;
    };

    const resolveMeanRole = (twKey, role, metricKeys, weightKeys) => {
        if (twMeans && twKey && twMeans[twKey] != null) {
            const val = nonNegMetric(twMeans[twKey]);
            if (val !== null) {
                usedCounterDelta = true;
                return val;
            }
        }
        const prefixedMetrics = metricKeys.map((k) => `${role}_${k}`);
        const prefixedWeights = weightKeys.map((k) => `${role}_${k}`);
        const rw = rateWeightedSeriesMean(ttftSteadyRolePoints, prefixedMetrics, prefixedWeights);
        if (rw !== null) {
            usedRateWeighted = true;
            return rw;
        }
        if (effWarmup > 0 && ttftSteadyRolePoints.length > 0) {
            for (const pk of prefixedMetrics) {
                const avg = seriesArithmeticMean(ttftSteadyRolePoints, pk);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        const sumVal = readSummaryStat(summaryByRole?.[role], metricKeys, ['mean', 'avg']);
        if (sumVal !== null) {
            usedSummary = true;
            return sumVal;
        }
        if (ttftSteadyRolePoints.length > 0) {
            for (const pk of prefixedMetrics) {
                const avg = seriesArithmeticMean(ttftSteadyRolePoints, pk);
                if (avg !== null) {
                    usedUnweightedSeries = true;
                    return avg;
                }
            }
        }
        return null;
    };

    const eppSchedulingMs = isMean
        ? resolveMeanRouter(
            'epp_scheduler',
            ['router_scheduler_latency_mean_ms', 'router_scheduler_e2e_mean_ms'],
            ['scheduler_latency_mean_ms', 'scheduler_e2e_mean_ms'],
            ['router_scheduler_attempt_rate_rps', 'router_request_rate_rps'],
        )
        : (readSummaryStat(
            router,
            isP90
                ? ['scheduler_latency_p90_ms', 'scheduler_e2e_p90_ms', 'scheduler_latency_p95_ms']
                : ['scheduler_latency_p50_ms', 'scheduler_e2e_p50_ms'],
            routerStatOrder,
        ) ?? seriesArithmeticMean(rawRows, 'epp_sched_ms'));

    const eppProcessingMs = isMean
        ? resolveMeanRouter(
            'epp_processing',
            ['router_epp_processing_latency_mean_ms'],
            ['epp_processing_latency_mean_ms'],
            ['router_epp_processing_rate_rps', 'router_request_rate_rps'],
        )
        : (nonNegMetric(twQuantiles?.epp_processing?.[suffix])
            ?? readSummaryStat(router, [`epp_processing_latency_${suffix}_ms`], routerStatOrder));

    const eppTtftMs = isMean
        ? resolveMeanRouter(
            'epp_ttft',
            ['router_epp_ttft_mean_ms'],
            ['epp_ttft_mean_ms'],
            ['router_epp_ttft_rate_rps', 'router_request_rate_rps'],
            MAX_EPP_TTFT_MS,
        )
        : (validEppTtftMetric(twQuantiles?.epp_ttft?.[suffix])
            ?? readBoundedSummaryStat(router, [`epp_ttft_${suffix}_ms`], routerStatOrder, MAX_EPP_TTFT_MS));

    const eppRenderMs = isMean
        ? resolveMeanRouter(
            'epp_render',
            ['router_epp_render_latency_mean_ms'],
            ['epp_render_latency_mean_ms'],
            ['router_epp_processing_rate_rps', 'router_request_rate_rps'],
        )
        : null;

    let queueTimeMs = null;
    let prefillTimeMs = null;
    let prefillApiOverheadMs = null;
    let kvTransferMs = null;
    let decodeFirstTokenMs = null;
    let decodeTimeMs = null;
    let serverTtftMs = null;
    let pTtft = null;
    let dTtft = null;
    let prefillHttpMs = null;
    let prefillIpcParseMs = null;
    let prefillHttpAsgiMs = null;
    let decodeQueueMs = null;
    let decodePrefillMs = null;
    let nixlPostMs = null;
    let sliceNote = null;

    if (useRolePd) {
        const prefillWeights = ['engine_ttft_rate_rps', 'vllm_ttft_rate_rps', 'request_rate_rps'];
        const decodeWeights = ['engine_ttft_rate_rps', 'vllm_ttft_rate_rps', 'request_rate_rps'];

        pTtft = isMean
            ? resolveMeanRole('prefill_ttft', 'prefill', ['vllm_ttft_mean_ms'], prefillWeights)
            : (nonNegMetric(twQuantiles?.prefill_ttft?.[suffix]) ?? readSummaryStat(summaryByRole?.prefill, [`vllm_ttft_${suffix}_ms`], srvStatOrder));
        dTtft = isMean
            ? resolveMeanRole('decode_ttft', 'decode', ['vllm_ttft_mean_ms'], decodeWeights)
            : (nonNegMetric(twQuantiles?.decode_ttft?.[suffix]) ?? readSummaryStat(summaryByRole?.decode, [`vllm_ttft_${suffix}_ms`], srvStatOrder));
        const pTtftMean = isMean
            ? pTtft
            : (nonNegMetric(ttftWindowSummary?.means_ms?.prefill_ttft) ?? readSummaryStat(summaryByRole?.prefill, ['vllm_ttft_mean_ms'], ['mean', 'avg']));
        const pQueueMean = isMean
            ? resolveMeanRole('prefill_queue', 'prefill', ['vllm_queue_time_mean_ms'], prefillWeights)
            : (nonNegMetric(ttftWindowSummary?.means_ms?.prefill_queue) ?? readSummaryStat(summaryByRole?.prefill, ['vllm_queue_time_mean_ms'], ['mean', 'avg']));
        const pQueueRaw = isMean
            ? pQueueMean
            : readSummaryStat(summaryByRole?.prefill, [`vllm_queue_time_${suffix}_ms`], srvStatOrder);
        const pQueueEff = effectiveRoleQueue(pQueueRaw, pQueueMean, quantile, pTtft, pTtftMean);
        const pPrefillExec = isMean
            ? resolveMeanRole('prefill_exec', 'prefill', ['vllm_prefill_time_mean_ms'], prefillWeights)
            : readSummaryStat(summaryByRole?.prefill, [`vllm_prefill_time_${suffix}_ms`], srvStatOrder);
        const pHttp = isMean
            ? resolveMeanRole('prefill_http', 'prefill', ['http_request_latency_mean_ms'], ['http_request_rate_rps', 'request_rate_rps'])
            : (nonNegMetric(twQuantiles?.prefill_http?.[suffix]) ?? readSummaryStat(summaryByRole?.prefill, [`http_request_latency_${suffix}_ms`], srvStatOrder));
        prefillHttpMs = pHttp;

        const rawNixlMs = isMean
            ? resolveMeanSrv('nixl_xfer', ['nixl_transfer_latency_mean_ms'], ['nixl_transfer_latency_mean_ms'], ['nixl_transfer_rate_rps'])
            : (nonNegMetric(twQuantiles?.nixl_xfer?.[suffix])
                ?? readSummaryStat(summary, [`nixl_transfer_latency_${suffix}_ms`], srvStatOrder)
                ?? seriesArithmeticMean(rawRows, 'kv_transfer_ms'));

        if (isMean) {
            nixlPostMs = resolveMeanSrv('nixl_post', ['nixl_post_latency_mean_ms'], ['nixl_post_latency_mean_ms'], ['nixl_transfer_rate_rps']);
            decodeQueueMs = resolveMeanRole('decode_queue', 'decode', ['vllm_queue_time_mean_ms'], decodeWeights);
            decodePrefillMs = resolveMeanRole('decode_prefill', 'decode', ['vllm_prefill_time_mean_ms'], decodeWeights);
        }

        if (offloadAlpha === 0) {
            if (dTtft !== null || pTtft !== null || pQueueEff !== null || pPrefillExec !== null || rawNixlMs !== null) {
                queueTimeMs = 0;
                prefillTimeMs = 0;
                if (isMean && (pPrefillExec !== null || pHttp !== null)) {
                    prefillApiOverheadMs = 0;
                }
                kvTransferMs = 0;
                decodeFirstTokenMs = dTtft !== null ? round3(dTtft) : null;
            }
        } else {
            if (pQueueEff !== null) {
                const scaledPQ = offloadAlpha * pQueueEff;
                queueTimeMs = pTtft !== null ? round3(Math.min(scaledPQ, offloadAlpha * pTtft)) : round3(scaledPQ);
            }
            if (isMean) {
                if (pTtft !== null && pPrefillExec !== null) {
                    prefillTimeMs = round3(Math.min(offloadAlpha * pPrefillExec, Math.max(0, offloadAlpha * pTtft - (queueTimeMs ?? 0))));
                    const pTotal = pHttp !== null ? Math.max(pHttp, pTtft) : pTtft;
                    prefillApiOverheadMs = round3(Math.max(0, offloadAlpha * pTotal - (queueTimeMs ?? 0) - prefillTimeMs));
                    prefillIpcParseMs = round3(Math.max(0, offloadAlpha * pTtft - (queueTimeMs ?? 0) - prefillTimeMs));
                    if (pHttp !== null) {
                        prefillHttpAsgiMs = round3(Math.max(0, offloadAlpha * (pHttp - pTtft)));
                    }
                } else if (pTtft !== null) {
                    prefillTimeMs = round3(Math.max(0, offloadAlpha * pTtft - (queueTimeMs ?? 0)));
                    if (pHttp !== null) {
                        prefillApiOverheadMs = round3(Math.max(0, offloadAlpha * (pHttp - pTtft)));
                        prefillHttpAsgiMs = prefillApiOverheadMs;
                    }
                } else if (pPrefillExec !== null) {
                    prefillTimeMs = round3(offloadAlpha * pPrefillExec);
                }
            } else if (pTtft !== null) {
                prefillTimeMs = round3(Math.max(0, offloadAlpha * pTtft - (queueTimeMs ?? 0)));
            } else if (pPrefillExec !== null) {
                prefillTimeMs = round3(offloadAlpha * pPrefillExec);
            }

            if (rawNixlMs !== null) {
                const scaledNixl = offloadAlpha * rawNixlMs;
                kvTransferMs = dTtft !== null ? round3(Math.min(scaledNixl, dTtft)) : round3(scaledNixl);
            }
            if (dTtft !== null) {
                decodeFirstTokenMs = round3(Math.max(0, dTtft - (kvTransferMs ?? 0)));
            } else if (kvTransferMs !== null) {
                sliceNote = 'Decode pod TTFT histogram missing; Decode First-Token could not be separated.';
            }
        }

        decodeTimeMs = readSummaryStat(summaryByRole?.decode, [`vllm_decode_time_${suffix}_ms`], srvStatOrder)
            ?? readSummaryStat(summary, [`vllm_decode_time_${suffix}_ms`, `decode_time_${suffix}_ms`], srvStatOrder)
            ?? (isMean ? null : seriesArithmeticMean(rawRows, 'decode_ms'));
        serverTtftMs = (pTtft !== null || dTtft !== null)
            ? round3((offloadAlpha * (pTtft ?? 0)) + (dTtft ?? 0))
            : readSummaryStat(summary, [`vllm_ttft_${suffix}_ms`], srvStatOrder);
    } else {
        const aggWeights = ['engine_ttft_rate_rps', 'vllm_ttft_rate_rps', 'request_rate_rps'];
        serverTtftMs = isMean
            ? resolveMeanSrv('engine_ttft', ['vllm_ttft_mean_ms'], ['vllm_ttft_mean_ms'], aggWeights)
            : readSummaryStat(summary, [`vllm_ttft_${suffix}_ms`], srvStatOrder);
        const serverTtftMean = isMean
            ? serverTtftMs
            : (nonNegMetric(ttftWindowSummary?.means_ms?.engine_ttft) ?? readSummaryStat(summary, ['vllm_ttft_mean_ms'], ['mean', 'avg']));
        const rawQueueMean = isMean
            ? resolveMeanSrv('engine_queue', ['vllm_queue_time_mean_ms', 'queue_time_mean_ms'], ['vllm_queue_time_mean_ms', 'queue_time_mean_ms'], aggWeights)
            : (nonNegMetric(ttftWindowSummary?.means_ms?.engine_queue) ?? readSummaryStat(summary, ['vllm_queue_time_mean_ms', 'queue_time_mean_ms'], ['mean', 'avg']));
        const rawQueueTimeMs = isMean
            ? rawQueueMean
            : (readSummaryStat(summary, [`vllm_queue_time_${suffix}_ms`, `queue_time_${suffix}_ms`], srvStatOrder)
                ?? seriesArithmeticMean(rawRows, 'queue_ms'));
        const queueEff = effectiveRoleQueue(rawQueueTimeMs, rawQueueMean, quantile, serverTtftMs, serverTtftMean);

        if (queueEff !== null) {
            queueTimeMs = serverTtftMs !== null ? round3(Math.min(queueEff, serverTtftMs)) : round3(queueEff);
        }
        const rawPrefillExec = isMean
            ? resolveMeanSrv('engine_exec', ['vllm_prefill_time_mean_ms', 'prefill_time_mean_ms'], ['vllm_prefill_time_mean_ms', 'prefill_time_mean_ms'], aggWeights)
            : (readSummaryStat(summary, [`vllm_prefill_time_${suffix}_ms`, `prefill_time_${suffix}_ms`], srvStatOrder)
                ?? seriesArithmeticMean(rawRows, 'prefill_ms'));

        if (isMean && serverTtftMs !== null && rawPrefillExec !== null) {
            prefillTimeMs = round3(Math.min(rawPrefillExec, Math.max(0, serverTtftMs - (queueTimeMs ?? 0))));
            prefillApiOverheadMs = round3(Math.max(0, serverTtftMs - (queueTimeMs ?? 0) - prefillTimeMs));
        } else {
            prefillTimeMs = serverTtftMs !== null
                ? round3(Math.max(0, serverTtftMs - (queueTimeMs ?? 0)))
                : rawPrefillExec;
        }
        decodeTimeMs = readSummaryStat(
            summary,
            [`vllm_decode_time_${suffix}_ms`, `decode_time_${suffix}_ms`],
            srvStatOrder,
        ) ?? (isMean ? null : seriesArithmeticMean(rawRows, 'decode_ms'));
    }

    const hasStage = [queueTimeMs, kvTransferMs, prefillTimeMs, prefillApiOverheadMs, decodeFirstTokenMs, decodeTimeMs].some((v) => v !== null);
    if (!hasStage) {
        return {
            available: false,
            source: 'server_telemetry',
            additive: isMean,
            epp_stage_source: null,
            gateway_attribution_mode: null,
            epp_processing_ms: null,
            epp_scheduling_ms: null,
            queue_time_ms: null,
            prefill_time_ms: null,
            prefill_api_overhead_ms: null,
            in_cluster_routing_ms: null,
            kv_transfer_ms: null,
            decode_ttft_step_ms: null,
            gateway_overhead_ms: null,
            decode_time_ms: null,
            ttft_stage_ms: null,
            total_stage_ms: null,
            share_of_e2e_pct: computeShareMap({}, E2E_STAGE_KEYS, null),
            share_of_ttft_pct: computeShareMap({}, TTFT_STAGE_KEYS, null),
        };
    }

    const clientTtftMs = readWindowLatencyMetric(steadyWindow, 'ttft', quantile);
    const clientE2eMs = readWindowLatencyMetric(steadyWindow, 'e2e', quantile);
    const serverE2eMs = readSummaryStat(summary, [`vllm_e2e_${suffix}_ms`], srvStatOrder);

    const windowAlignment = isMean
        ? (usedCounterDelta
            ? 'prometheus_counter_delta'
            : (usedRateWeighted
                ? 'rate_weighted_series'
                : (usedUnweightedSeries
                    ? 'unweighted_series'
                    : (usedSummary ? 'summary_fallback' : null))))
        : null;

    return finalizeServerStageSlice({
        quantile,
        eppProcessingMs,
        eppSchedulingMs,
        queueTimeMs,
        kvTransferMs,
        prefillTimeMs,
        prefillApiOverheadMs,
        decodeFirstTokenMs,
        decodeTimeMs,
        eppTtftMs,
        prefillHttpMs,
        eppRenderMs,
        prefillIpcParseMs,
        prefillHttpAsgiMs,
        decodeQueueMs,
        decodePrefillMs,
        nixlPostMs,
        clientTtftMs,
        clientE2eMs,
        serverTtftMs,
        serverE2eMs,
        pTtft,
        dTtft,
        useRolePd,
        sliceNote,
        windowAlignment,
    });
}

function buildServerTailStageSlice(quantile, {
    summary,
    summaryByRole,
    router,
    steadyWindow,
    steadySrvPoints,
    steadyRolePoints,
    ttftWindowSummary = null,
    effWarmup,
    isDisaggregated,
    hasRoleSep,
    alpha = 1,
}) {
    const aggMode = quantile === 'max' ? 'max' : 'p99';
    const statOrder = aggMode === 'max' ? ['max', 'p99', 'mean'] : ['p99', 'max', 'mean'];
    const clientTtftMs = readWindowLatencyMetric(steadyWindow, 'ttft', quantile);
    const clientE2eMs = readWindowLatencyMetric(steadyWindow, 'e2e', quantile);
    const twQuantiles = ttftWindowSummary?.quantiles_ms ?? null;

    let usedP90StageFallback = false;
    const pickSrvMetric = (vllmBase, altBase, trackFallback = false) => {
        const p99Val = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: [`${vllmBase}_p99_ms`, `${altBase}_p99_ms`],
            summaryKey: `${vllmBase}_p99_ms`,
        }) ?? aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: [`${altBase}_p99_ms`],
            summaryKey: `${altBase}_p99_ms`,
        });
        if (p99Val !== null) return p99Val;
        const p90Val = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: [`${vllmBase}_p90_ms`, `${altBase}_p90_ms`],
            summaryKey: `${vllmBase}_p90_ms`,
        }) ?? aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: [`${altBase}_p90_ms`],
            summaryKey: `${altBase}_p90_ms`,
        });
        if (p90Val !== null && trackFallback) usedP90StageFallback = true;
        return p90Val;
    };

    const pickRoleMetric = (role, vllmBase, trackFallback = false) => {
        const p99Val = aggRoleMetric({
            summaryByRole,
            steadyRolePoints,
            effWarmup,
            aggMode,
            statOrder,
            role,
            metricKey: `${vllmBase}_p99_ms`,
        });
        if (p99Val !== null) return p99Val;
        const p90Val = aggRoleMetric({
            summaryByRole,
            steadyRolePoints,
            effWarmup,
            aggMode,
            statOrder,
            role,
            metricKey: `${vllmBase}_p90_ms`,
        });
        if (p90Val !== null && trackFallback) usedP90StageFallback = true;
        return p90Val;
    };

    const useRolePd = Boolean(isDisaggregated && hasRoleSep);
    const offloadAlpha = useRolePd ? clamp01(alpha) : 1;
    const eppSchedulingMs = aggEppTailMetric({ router, steadySrvPoints, effWarmup, aggMode, statOrder });
    const eppProcessingMs = nonNegMetric(twQuantiles?.epp_processing?.p99)
        ?? aggSrvMetric({
            summary: router,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: ['router_epp_processing_latency_p99_ms'],
            summaryKey: 'epp_processing_latency_p99_ms',
        });
    const eppTtftMs = validEppTtftMetric(twQuantiles?.epp_ttft?.p99)
        ?? validEppTtftMetric(aggSrvMetric({
            summary: router,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: ['router_epp_ttft_p99_ms'],
            summaryKey: 'epp_ttft_p99_ms',
            maxValid: MAX_EPP_TTFT_MS,
        }));
    let queueTimeMs = null;
    let kvTransferMs = null;
    let prefillTimeMs = null;
    let decodeFirstTokenMs = null;
    let decodeTimeMs = null;
    let serverTtftMs = null;
    let serverE2eMs = null;
    let pTtft = null;
    let dTtft = null;
    let prefillHttpMs = null;

    if (useRolePd) {
        const nixlMs = nonNegMetric(twQuantiles?.nixl_xfer?.p99)
            ?? aggSrvMetric({
                summary,
                steadySrvPoints,
                effWarmup,
                aggMode,
                statOrder,
                seriesKeys: ['nixl_transfer_latency_p99_ms'],
                summaryKey: 'nixl_transfer_latency_p99_ms',
            });
        pTtft = nonNegMetric(twQuantiles?.prefill_ttft?.p99)
            ?? aggRoleMetric({
                summaryByRole,
                steadyRolePoints,
                effWarmup,
                aggMode,
                statOrder,
                role: 'prefill',
                metricKey: 'vllm_ttft_p99_ms',
            });
        dTtft = nonNegMetric(twQuantiles?.decode_ttft?.p99)
            ?? aggRoleMetric({
                summaryByRole,
                steadyRolePoints,
                effWarmup,
                aggMode,
                statOrder,
                role: 'decode',
                metricKey: 'vllm_ttft_p99_ms',
            });
        prefillHttpMs = nonNegMetric(twQuantiles?.prefill_http?.p99)
            ?? aggRoleMetric({
                summaryByRole,
                steadyRolePoints,
                effWarmup,
                aggMode,
                statOrder,
                role: 'prefill',
                metricKey: 'http_request_latency_p99_ms',
            });
        const pTtftMean = aggRoleMetric({
            summaryByRole,
            steadyRolePoints,
            effWarmup,
            aggMode: 'mean',
            statOrder: ['mean', 'avg'],
            role: 'prefill',
            metricKey: 'vllm_ttft_mean_ms',
        });
        const pQRaw = pickRoleMetric('prefill', 'vllm_queue_time', true);
        const pQMean = aggRoleMetric({
            summaryByRole,
            steadyRolePoints,
            effWarmup,
            aggMode: 'mean',
            statOrder: ['mean', 'avg'],
            role: 'prefill',
            metricKey: 'vllm_queue_time_mean_ms',
        });
        const pQueueEff = effectiveRoleQueue(pQRaw, pQMean, quantile, pTtft, pTtftMean);
        const pPrefillMs = pickRoleMetric('prefill', 'vllm_prefill_time', true);

        if (offloadAlpha === 0) {
            if (dTtft !== null || pTtft !== null || pQueueEff !== null || pPrefillMs !== null || nixlMs !== null) {
                queueTimeMs = 0;
                prefillTimeMs = 0;
                kvTransferMs = 0;
                decodeFirstTokenMs = dTtft !== null ? round3(dTtft) : null;
            }
        } else {
            if (pQueueEff !== null) {
                const scaledPQ = offloadAlpha * pQueueEff;
                queueTimeMs = pTtft !== null ? round3(Math.min(scaledPQ, offloadAlpha * pTtft)) : round3(scaledPQ);
            }
            if (pTtft !== null) {
                prefillTimeMs = round3(Math.max(0, offloadAlpha * pTtft - (queueTimeMs ?? 0)));
            } else if (pPrefillMs !== null) {
                prefillTimeMs = round3(offloadAlpha * pPrefillMs);
            }
            if (nixlMs !== null) {
                const scaledNixl = offloadAlpha * nixlMs;
                kvTransferMs = dTtft !== null ? round3(Math.min(scaledNixl, dTtft)) : round3(scaledNixl);
            }
            if (dTtft !== null) {
                decodeFirstTokenMs = round3(Math.max(0, dTtft - (kvTransferMs ?? 0)));
            }
        }

        decodeTimeMs = pickRoleMetric('decode', 'vllm_decode_time', false)
            ?? pickSrvMetric('vllm_decode_time', 'decode_time', false);
        serverTtftMs = (pTtft !== null || dTtft !== null)
            ? round3((offloadAlpha * (pTtft ?? 0)) + (dTtft ?? 0))
            : aggSrvMetric({
                summary,
                steadySrvPoints,
                effWarmup,
                aggMode,
                statOrder,
                seriesKeys: ['vllm_ttft_p99_ms'],
                summaryKey: 'vllm_ttft_p99_ms',
            });
        serverE2eMs = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: ['vllm_e2e_p99_ms'],
            summaryKey: 'vllm_e2e_p99_ms',
        });
    } else {
        serverTtftMs = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: ['vllm_ttft_p99_ms'],
            summaryKey: 'vllm_ttft_p99_ms',
        });
        const serverTtftMean = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode: 'mean',
            statOrder: ['mean', 'avg'],
            seriesKeys: ['vllm_ttft_mean_ms'],
            summaryKey: 'vllm_ttft_mean_ms',
        });
        const rawQueueMs = pickSrvMetric('vllm_queue_time', 'queue_time', true);
        const rawQueueMean = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode: 'mean',
            statOrder: ['mean', 'avg'],
            seriesKeys: ['vllm_queue_time_mean_ms', 'queue_time_mean_ms'],
            summaryKey: 'vllm_queue_time_mean_ms',
        });
        const queueEff = effectiveRoleQueue(rawQueueMs, rawQueueMean, quantile, serverTtftMs, serverTtftMean);
        if (queueEff !== null) {
            queueTimeMs = serverTtftMs !== null ? round3(Math.min(queueEff, serverTtftMs)) : round3(queueEff);
        }
        const rawPrefillMs = pickSrvMetric('vllm_prefill_time', 'prefill_time', true);
        prefillTimeMs = serverTtftMs !== null
            ? round3(Math.max(0, serverTtftMs - (queueTimeMs ?? 0)))
            : rawPrefillMs;
        decodeTimeMs = pickSrvMetric('vllm_decode_time', 'decode_time', false);
        serverE2eMs = aggSrvMetric({
            summary,
            steadySrvPoints,
            effWarmup,
            aggMode,
            statOrder,
            seriesKeys: ['vllm_e2e_p99_ms'],
            summaryKey: 'vllm_e2e_p99_ms',
        });
    }

    const hasStage = [queueTimeMs, kvTransferMs, prefillTimeMs, decodeFirstTokenMs, decodeTimeMs].some((v) => v !== null);
    if (!hasStage || (clientTtftMs === null && clientE2eMs === null)) {
        return { available: false, source: 'server_telemetry' };
    }

    const sliceNote = usedP90StageFallback
        ? 'Prefill/Queue P99 estimated from peak-window P90 histograms (re-run to collect native P99 stage histograms).'
        : null;

    return finalizeServerStageSlice({
        quantile,
        eppProcessingMs,
        eppSchedulingMs,
        queueTimeMs,
        kvTransferMs,
        prefillTimeMs,
        decodeFirstTokenMs,
        decodeTimeMs,
        eppTtftMs,
        prefillHttpMs,
        clientTtftMs,
        clientE2eMs,
        serverTtftMs,
        serverE2eMs,
        pTtft,
        dTtft,
        useRolePd,
        sliceNote,
    });
}

function buildPdPooledStageSlice(quantile, { summary, router, steadyWindow, rawRows, alpha = 1 }) {
    const isP90 = quantile === 'p90';
    const isMean = quantile === 'mean';
    const suffix = isMean ? 'mean' : (isP90 ? 'p90' : 'p50');
    const routerStatOrder = isMean ? ['mean', 'avg'] : (isP90 ? ['mean', 'p90', 'p95'] : ['mean', 'p50']);
    const srvStatOrder = isMean ? ['mean', 'avg'] : (isP90 ? ['mean', 'p90'] : ['mean', 'p50']);
    const offloadAlpha = clamp01(alpha);

    const obsTtft = readWindowLatencyMetric(steadyWindow, 'ttft', quantile);
    const obsE2e = readWindowLatencyMetric(steadyWindow, 'e2e', quantile);
    if (obsTtft === null && obsE2e === null) {
        return { available: false, source: 'pd_pooled_fallback' };
    }

    const eppSchedulingMs = readSummaryStat(
        router,
        isMean
            ? ['scheduler_latency_mean_ms', 'scheduler_e2e_mean_ms']
            : (isP90
                ? ['scheduler_latency_p90_ms', 'scheduler_e2e_p90_ms', 'scheduler_latency_p95_ms']
                : ['scheduler_latency_p50_ms', 'scheduler_e2e_p50_ms']),
        routerStatOrder,
    ) ?? (isMean ? null : seriesArithmeticMean(rawRows, 'epp_sched_ms'));

    const rawNixlMs = readSummaryStat(summary, [`nixl_transfer_latency_${suffix}_ms`], srvStatOrder)
        ?? (isMean ? null : seriesArithmeticMean(rawRows, 'kv_transfer_ms'));

    const scaledNixlMs = rawNixlMs !== null ? offloadAlpha * rawNixlMs : null;
    const kvTransferMs = scaledNixlMs !== null
        ? (obsTtft !== null ? round3(Math.min(scaledNixlMs, Math.max(0, obsTtft - (eppSchedulingMs ?? 0)))) : round3(scaledNixlMs))
        : null;

    const ttftUnattributedMs = obsTtft !== null
        ? round3(Math.max(0, obsTtft - ((eppSchedulingMs ?? 0) + (kvTransferMs ?? 0))))
        : null;
    const decodeTimeMs = (obsE2e !== null && obsTtft !== null)
        ? round3(Math.max(0, obsE2e - obsTtft))
        : null;
    const ttftStageMs = obsTtft;
    const totalStageMs = (ttftStageMs !== null || decodeTimeMs !== null)
        ? round3((ttftStageMs ?? 0) + (decodeTimeMs ?? 0))
        : null;

    const e2eValues = {
        epp_scheduling: eppSchedulingMs,
        kv_transfer: kvTransferMs,
        ttft_unattributed: ttftUnattributedMs,
        decode_time: decodeTimeMs,
    };
    const ttftValues = {
        epp_scheduling: eppSchedulingMs,
        kv_transfer: kvTransferMs,
        ttft_unattributed: ttftUnattributedMs,
    };

    return {
        available: true,
        source: 'pd_pooled_fallback',
        additive: isMean,
        epp_scheduling_ms: eppSchedulingMs,
        queue_time_ms: null,
        kv_transfer_ms: kvTransferMs,
        prefill_time_ms: null,
        decode_ttft_step_ms: null,
        decode_time_ms: decodeTimeMs,
        gateway_overhead_ms: null,
        ttft_unattributed_ms: ttftUnattributedMs,
        ttft_stage_ms: ttftStageMs,
        total_stage_ms: totalStageMs,
        client_ttft_ms: obsTtft,
        client_e2e_ms: obsE2e,
        slice_note: null,
        reconciliation: buildStageReconciliation(obsE2e, totalStageMs, quantile),
        share_of_e2e_pct: computeShareMap(e2eValues, ['epp_scheduling', 'kv_transfer', 'ttft_unattributed', 'decode_time'], totalStageMs),
        share_of_ttft_pct: computeShareMap(ttftValues, ['epp_scheduling', 'kv_transfer', 'ttft_unattributed'], ttftStageMs),
    };
}

function buildPdPooledTailStageSlice(quantile, { summary, router, steadyWindow, steadySrvPoints, effWarmup, alpha = 1 }) {
    const aggMode = quantile === 'max' ? 'max' : 'p99';
    const statOrder = aggMode === 'max' ? ['max', 'p99', 'mean'] : ['p99', 'max', 'mean'];
    const offloadAlpha = clamp01(alpha);
    const obsTtft = readWindowLatencyMetric(steadyWindow, 'ttft', quantile);
    const obsE2e = readWindowLatencyMetric(steadyWindow, 'e2e', quantile);
    if (obsTtft === null && obsE2e === null) {
        return { available: false, source: 'pd_pooled_fallback' };
    }
    const eppSchedulingMs = aggEppTailMetric({ router, steadySrvPoints, effWarmup, aggMode, statOrder });
    const rawNixlMs = aggSrvMetric({
        summary,
        steadySrvPoints,
        effWarmup,
        aggMode,
        statOrder,
        seriesKeys: ['nixl_transfer_latency_p99_ms'],
        summaryKey: 'nixl_transfer_latency_p99_ms',
    });
    const scaledNixlMs = rawNixlMs !== null ? offloadAlpha * rawNixlMs : null;
    const kvTransferMs = scaledNixlMs !== null
        ? (obsTtft !== null ? round3(Math.min(scaledNixlMs, Math.max(0, obsTtft - (eppSchedulingMs ?? 0)))) : round3(scaledNixlMs))
        : null;
    const ttftUnattributedMs = obsTtft !== null
        ? round3(Math.max(0, obsTtft - ((eppSchedulingMs ?? 0) + (kvTransferMs ?? 0))))
        : null;
    const decodeTimeMs = (obsE2e !== null && obsTtft !== null)
        ? round3(Math.max(0, obsE2e - obsTtft))
        : null;
    const ttftStageMs = obsTtft;
    const totalStageMs = (ttftStageMs !== null || decodeTimeMs !== null)
        ? round3((ttftStageMs ?? 0) + (decodeTimeMs ?? 0))
        : null;
    const e2eValues = {
        epp_scheduling: eppSchedulingMs,
        kv_transfer: kvTransferMs,
        ttft_unattributed: ttftUnattributedMs,
        decode_time: decodeTimeMs,
    };
    const ttftValues = {
        epp_scheduling: eppSchedulingMs,
        kv_transfer: kvTransferMs,
        ttft_unattributed: ttftUnattributedMs,
    };
    return {
        available: true,
        source: 'pd_pooled_fallback',
        additive: false,
        epp_scheduling_ms: eppSchedulingMs,
        queue_time_ms: null,
        kv_transfer_ms: kvTransferMs,
        prefill_time_ms: null,
        decode_ttft_step_ms: null,
        decode_time_ms: decodeTimeMs,
        gateway_overhead_ms: null,
        ttft_unattributed_ms: ttftUnattributedMs,
        ttft_stage_ms: ttftStageMs,
        total_stage_ms: totalStageMs,
        client_ttft_ms: obsTtft,
        client_e2e_ms: obsE2e,
        slice_note: null,
        reconciliation: buildStageReconciliation(obsE2e, totalStageMs, quantile),
        share_of_e2e_pct: computeShareMap(e2eValues, ['epp_scheduling', 'kv_transfer', 'ttft_unattributed', 'decode_time'], totalStageMs),
        share_of_ttft_pct: computeShareMap(ttftValues, ['epp_scheduling', 'kv_transfer', 'ttft_unattributed'], ttftStageMs),
    };
}

function buildClientStageSlice(quantile, steadyWindow, sliceNote = null, sourceOverride = 'client_fallback') {
    const obsTtft = readWindowLatencyMetric(steadyWindow, 'ttft', quantile);
    const obsE2e = readWindowLatencyMetric(steadyWindow, 'e2e', quantile);
    const decodeTimeMs = (obsE2e !== null && obsTtft !== null)
        ? round3(Math.max(0, obsE2e - obsTtft))
        : null;
    const ttftStageMs = obsTtft;
    const totalStageMs = (ttftStageMs !== null || decodeTimeMs !== null)
        ? round3((ttftStageMs ?? 0) + (decodeTimeMs ?? 0))
        : null;
    const available = totalStageMs !== null;
    const validDenom = totalStageMs !== null && totalStageMs > 0;
    return {
        available,
        source: available ? sourceOverride : 'unavailable',
        additive: false,
        epp_scheduling_ms: null,
        queue_time_ms: null,
        kv_transfer_ms: null,
        prefill_time_ms: null,
        decode_ttft_step_ms: null,
        decode_time_ms: decodeTimeMs,
        gateway_overhead_ms: null,
        ttft_unattributed_ms: ttftStageMs,
        ttft_stage_ms: ttftStageMs,
        total_stage_ms: totalStageMs,
        client_ttft_ms: obsTtft,
        client_e2e_ms: obsE2e,
        server_ttft_clamped: false,
        caveat: null,
        slice_note: sliceNote,
        share_of_e2e_pct: {
            epp_scheduling: null,
            queue_time: null,
            kv_transfer: null,
            prefill_time: null,
            decode_ttft_step: null,
            decode_time: validDenom && decodeTimeMs !== null ? round1((decodeTimeMs / totalStageMs) * 100) : null,
            gateway_overhead: null,
            ttft_unattributed: validDenom && ttftStageMs !== null ? round1((ttftStageMs / totalStageMs) * 100) : null,
        },
        share_of_ttft_pct: computeShareMap({}, TTFT_STAGE_KEYS, null),
    };
}

function buildMinStageSlice(steadyWindow, source = 'client_fallback') {
    return buildClientStageSlice(
        'min',
        steadyWindow,
        'Server stage histograms do not expose single-request minimums; showing exact client Min TTFT.',
        source,
    );
}

function buildMaxStageSlice(steadyWindow, source = 'client_fallback') {
    return buildClientStageSlice(
        'max',
        steadyWindow,
        'Server histograms do not report per-request max; showing exact client Max TTFT.',
        source,
    );
}

function findNearestServerSample(samples, targetT, maxDist) {
    if (!Array.isArray(samples) || !samples.length || !isFiniteMetricValue(targetT)) return null;
    let best = null;
    let bestDist = Infinity;
    for (const sample of samples) {
        if (!isFiniteMetricValue(sample?.t)) continue;
        const dist = Math.abs(sample.t - targetT);
        if (dist <= maxDist && dist < bestDist) {
            bestDist = dist;
            best = sample;
        }
    }
    return best;
}

function emptyStageLatencyView() {
    return {
        available: false,
        source: 'unavailable',
        decompositionVersion: 2,
        gatewayAttributionMode: null,
        eppStageSource: null,
        windowAlignment: null,
        isLegacyPooledPd: false,
        isRoleSeparatedPd: false,
        pdOffloadRatio: null,
        primarySliceKey: null,
        hasP90: false,
        hasKvTransfer: false,
        hasDecodeFirstToken: false,
        caveat: null,
        roleBreakdown: null,
        p50Series: [],
        p90Series: [],
        slices: { min: null, p50: null, mean: null, p90: null, p99: null, max: null },
        dominantE2eStage: null,
        dominantTtftStage: null,
        dominantE2eStageP90: null,
        dominantTtftStageP90: null,
        dominantE2eBySlice: { min: null, p50: null, mean: null, p90: null, p99: null, max: null },
        peakWindowShift: null,
    };
}

export const TTFT_BAR_OPACITY_BY_KEY = {
    epp_processing_ms: 1,
    epp_scheduling_ms: 1,
    queue_ms: 1,
    prefill_ms: 1,
    prefill_api_overhead_ms: 1,
    in_cluster_routing_ms: 1,
    kv_transfer_ms: 1,
    decode_ttft_step_ms: 1,
    engine_overhead_ms: 0.7,
    gateway_overhead_ms: 0.45,
    ttft_unattributed_ms: 1,
    client_unattributed_ms: 0.38,
};

function effectiveRoleQueue(qVal, qMeanVal, q, ttftQ = null, ttftMean = null) {
    const qNum = nonNegMetric(qVal);
    if (qNum === null) return null;
    const meanNum = nonNegMetric(qMeanVal);
    if (q === 'mean') {
        return meanNum !== null ? meanNum : qNum;
    }
    if (q !== 'p50' && q !== 'p90' && q !== 'p99') {
        return qNum;
    }
    const ceiling = q === 'p50' ? 160 : (q === 'p90' ? 280 : 305);
    if (meanNum !== null && qNum <= ceiling) {
        if (meanNum < 25) return meanNum;
        const ttftQNum = nonNegMetric(ttftQ);
        const ttftMeanNum = nonNegMetric(ttftMean);
        if (ttftQNum !== null && ttftMeanNum !== null && ttftMeanNum > 0) {
            const ratio = Math.min(1, Math.max(0, meanNum / ttftMeanNum));
            return Math.min(qNum, round3(ttftQNum * ratio));
        }
    }
    return qNum;
}

function normalizeV6StageSlice(slbSlice, suffix, decompositionVersion = null) {
    if (
        !slbSlice
        || typeof slbSlice !== 'object'
        || slbSlice.available !== true
        || slbSlice.source !== 'server_telemetry'
        || Number(decompositionVersion) >= 2
        || Object.prototype.hasOwnProperty.call(slbSlice, 'decode_ttft_step_ms')
        || Object.prototype.hasOwnProperty.call(slbSlice, 'additive')
        || Object.prototype.hasOwnProperty.call(slbSlice, 'engine_overhead_ms')
        || !isFiniteMetricValue(slbSlice.server_ttft_ms)
        || !isFiniteMetricValue(slbSlice.gateway_overhead_ms)
    ) {
        return slbSlice ?? null;
    }
    const v6Residual = round3(Math.max(0, Number(slbSlice.gateway_overhead_ms)));
    const serverTtftMs = Number(slbSlice.server_ttft_ms);
    const clientTtftMs = isFiniteMetricValue(slbSlice.client_ttft_ms) ? Number(slbSlice.client_ttft_ms) : null;
    const isClamped = Boolean(slbSlice.server_ttft_clamped)
        || (suffix !== 'mean' && serverTtftMs >= 9500 && clientTtftMs !== null && clientTtftMs > serverTtftMs + 500);
    let engineOverheadMs;
    let gatewayOverheadMs;
    if (isClamped) {
        engineOverheadMs = v6Residual;
        gatewayOverheadMs = null;
    } else {
        const known = (nonNegMetric(slbSlice.queue_time_ms) ?? 0)
            + (nonNegMetric(slbSlice.kv_transfer_ms) ?? 0)
            + (nonNegMetric(slbSlice.prefill_time_ms) ?? 0);
        engineOverheadMs = round3(Math.min(v6Residual, Math.max(0, serverTtftMs - known)));
        gatewayOverheadMs = round3(Math.max(0, v6Residual - engineOverheadMs));
    }
    const e2eValues = {
        epp_scheduling: nonNegMetric(slbSlice.epp_scheduling_ms),
        queue_time: nonNegMetric(slbSlice.queue_time_ms),
        kv_transfer: nonNegMetric(slbSlice.kv_transfer_ms),
        prefill_time: nonNegMetric(slbSlice.prefill_time_ms),
        engine_overhead: engineOverheadMs,
        gateway_overhead: gatewayOverheadMs,
        decode_time: nonNegMetric(slbSlice.decode_time_ms),
    };
    const ttftValues = {
        epp_scheduling: e2eValues.epp_scheduling,
        queue_time: e2eValues.queue_time,
        kv_transfer: e2eValues.kv_transfer,
        prefill_time: e2eValues.prefill_time,
        engine_overhead: engineOverheadMs,
        gateway_overhead: gatewayOverheadMs,
    };
    const ttftParts = Object.values(ttftValues).filter((v) => v !== null);
    const ttftStageMs = isFiniteMetricValue(slbSlice.ttft_stage_ms)
        ? Number(slbSlice.ttft_stage_ms)
        : (ttftParts.length > 0 ? round3(ttftParts.reduce((sum, v) => sum + v, 0)) : null);
    const totalParts = Object.values(e2eValues).filter((v) => v !== null);
    const totalStageMs = isFiniteMetricValue(slbSlice.total_stage_ms)
        ? Number(slbSlice.total_stage_ms)
        : (totalParts.length > 0 ? round3(totalParts.reduce((sum, v) => sum + v, 0)) : null);
    const existingE2e = (slbSlice.share_of_e2e_pct && typeof slbSlice.share_of_e2e_pct === 'object')
        ? slbSlice.share_of_e2e_pct
        : {};
    const existingTtft = (slbSlice.share_of_ttft_pct && typeof slbSlice.share_of_ttft_pct === 'object')
        ? slbSlice.share_of_ttft_pct
        : {};
    const validE2eDenom = totalStageMs !== null && Number.isFinite(totalStageMs) && totalStageMs > 0;
    const validTtftDenom = ttftStageMs !== null && Number.isFinite(ttftStageMs) && ttftStageMs > 0;
    return {
        ...slbSlice,
        engine_overhead_ms: engineOverheadMs,
        gateway_overhead_ms: gatewayOverheadMs,
        ...(isClamped ? { server_ttft_clamped: true } : {}),
        share_of_e2e_pct: {
            ...existingE2e,
            engine_overhead: validE2eDenom && engineOverheadMs !== null ? round1((engineOverheadMs / totalStageMs) * 100) : null,
            gateway_overhead: validE2eDenom && gatewayOverheadMs !== null ? round1((gatewayOverheadMs / totalStageMs) * 100) : null,
        },
        share_of_ttft_pct: {
            ...existingTtft,
            engine_overhead: validTtftDenom && engineOverheadMs !== null ? round1((engineOverheadMs / ttftStageMs) * 100) : null,
            gateway_overhead: validTtftDenom && gatewayOverheadMs !== null ? round1((gatewayOverheadMs / ttftStageMs) * 100) : null,
        },
    };
}

function resolvePrimaryStageSliceKey(slices, fallbackSource = null) {
    const meanSrc = slices.mean?.source ?? fallbackSource;
    if (slices.mean?.available && (meanSrc === 'server_telemetry' || meanSrc === 'pd_pooled_fallback')) {
        return 'mean';
    }
    return ['p50', 'p90', 'p99', 'min', 'max'].find((k) => slices[k]?.available) ?? null;
}

function computeDominantE2eBySlice(slices, primarySliceKey, explicitDom, explicitDomP90) {
    const out = { min: null, p50: null, mean: null, p90: null, p99: null, max: null };
    for (const k of Object.keys(out)) {
        if (k === primarySliceKey && explicitDom !== undefined) {
            out[k] = explicitDom;
        } else if (k === 'p90' && explicitDomP90 !== undefined) {
            out[k] = explicitDomP90;
        } else if (slices[k]?.available) {
            out[k] = dominantStageFromShares(slices[k].share_of_e2e_pct, E2E_STAGE_TIE_ORDER);
        }
    }
    return out;
}

export function buildStageLatencyView(forensics, serverTelemetry, clientSeries) {
    const slb = forensics?.stage_latency_breakdown;
    const legacyPooled = isLegacyPooledPd(forensics, serverTelemetry);
    const effWarmup = nonNegMetric(clientSeries?.warmup_seconds) ?? 0;
    const windows = clientSeries?.windows || {};
    const steadyWindow = effWarmup <= 0
        ? (windows.full ?? windows.profiling ?? null)
        : (windows.profiling ?? windows.full ?? null);
    const isServerAvailable = Boolean(
        serverTelemetry
        && serverTelemetry.available !== false
        && serverTelemetry.status !== 'unavailable',
    );
    const rawSrvSeries = isServerAvailable && Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const rawRoleSeries = isServerAvailable && Array.isArray(serverTelemetry.role_series) ? serverTelemetry.role_series : [];
    const srvSummary = serverTelemetry?.summary || {};
    const srvSummaryByRole = serverTelemetry?.summary_by_role || null;
    const srvRouter = serverTelemetry?.router || {};
    const originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, null);
    const stepSeconds = firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5;
    const bucketSeconds = firstFiniteMetric(clientSeries?.bucket_seconds, 5) || 5;
    const isDisaggregated = String(serverTelemetry?.topology_mode || '').toLowerCase() === 'disaggregated';
    const hasRoleSep = hasRoleSeparatedLatency(serverTelemetry);
    const steadySrvPoints = filterSteadyPoints(rawSrvSeries, originMs, effWarmup);
    const steadyRolePoints = filterSteadyPoints(rawRoleSeries, originMs, effWarmup);
    const ttftSteadySrvPoints = filterTtftSteadyPoints(steadySrvPoints, originMs, effWarmup, clientSeries, stepSeconds);
    const ttftSteadyRolePoints = filterTtftSteadyPoints(steadyRolePoints, originMs, effWarmup, clientSeries, stepSeconds);
    const ttftWindowSummary = isServerAvailable ? resolveAlignedTtftWindowSummary(serverTelemetry, effWarmup) : null;
    const twAlpha = toFiniteNumber(ttftWindowSummary?.alpha);
    const alpha = isDisaggregated
        ? (twAlpha !== null ? clamp01(twAlpha) : resolvePdOffloadRatio(serverTelemetry, ttftSteadySrvPoints, effWarmup))
        : 1;

    if (slb && typeof slb === 'object') {
        if (slb.available === false) {
            return emptyStageLatencyView();
        }
        const source = slb.source || 'server_telemetry';
        const decompositionVersion = Number(slb.decomposition_version) || 1;
        const rawSeries = Array.isArray(slb.series) ? slb.series : [];
        const isClientFallback = source === 'client_fallback';
        const isPdPooled = source === 'pd_pooled_fallback';
        let minSlice = normalizeV6StageSlice(slb.min ?? null, 'min', decompositionVersion);
        const p50Slice = normalizeV6StageSlice(slb.p50 ?? null, 'p50', decompositionVersion);
        let meanSlice = normalizeV6StageSlice(slb.mean ?? null, 'mean', decompositionVersion);
        const p90Slice = normalizeV6StageSlice(slb.p90 ?? null, 'p90', decompositionVersion);
        let p99Slice = normalizeV6StageSlice(slb.p99 ?? null, 'p99', decompositionVersion);
        let maxSlice = normalizeV6StageSlice(slb.max ?? null, 'max', decompositionVersion);

        const canSynthesizeMissing = !isClientFallback && Boolean(steadyWindow) && hasServerLatencyTelemetry(serverTelemetry);
        if (canSynthesizeMissing) {
            if (!minSlice || minSlice.available === false) {
                const builtMin = buildMinStageSlice(steadyWindow, 'client_fallback');
                if (builtMin.available) minSlice = builtMin;
            }
            if (!maxSlice || maxSlice.available === false) {
                const builtMax = buildMaxStageSlice(steadyWindow, 'client_fallback');
                if (builtMax.available) maxSlice = builtMax;
            }
            if (isPdPooled) {
                if (!meanSlice || meanSlice.available === false) {
                    const builtMean = buildPdPooledStageSlice('mean', { summary: srvSummary, router: srvRouter, steadyWindow, rawRows: [], alpha });
                    if (builtMean.available) meanSlice = builtMean;
                }
                if (!p99Slice || p99Slice.available === false) {
                    const builtP99 = buildPdPooledTailStageSlice('p99', { summary: srvSummary, router: srvRouter, steadyWindow, steadySrvPoints, effWarmup, alpha });
                    if (builtP99.available) p99Slice = builtP99;
                }
            } else {
                if (!meanSlice || meanSlice.available === false) {
                    const meanServerKeys = [
                        'vllm_queue_time_mean_ms',
                        'vllm_prefill_time_mean_ms',
                        'vllm_decode_time_mean_ms',
                        'vllm_ttft_mean_ms',
                        'http_request_latency_mean_ms',
                    ];
                    const hasServerMean = Boolean(
                        ttftWindowSummary?.means_ms
                        && Object.values(ttftWindowSummary.means_ms).some((v) => nonNegMetric(v) !== null),
                    ) || meanServerKeys.some((k) => (
                        readSummaryStat(srvSummary, [k], ['mean', 'avg']) !== null
                        || ttftSteadySrvPoints.some((pt) => nonNegMetric(pt?.[k]) !== null)
                        || (isDisaggregated && hasRoleSep && (
                            readSummaryStat(srvSummaryByRole?.prefill, [k], ['mean', 'avg']) !== null
                            || readSummaryStat(srvSummaryByRole?.decode, [k], ['mean', 'avg']) !== null
                            || ttftSteadyRolePoints.some((pt) => nonNegMetric(pt?.[`prefill_${k}`]) !== null || nonNegMetric(pt?.[`decode_${k}`]) !== null)
                        ))
                    ));
                    if (hasServerMean) {
                        const builtMean = buildServerStageSlice('mean', {
                            summary: srvSummary,
                            summaryByRole: srvSummaryByRole,
                            router: srvRouter,
                            steadyWindow,
                            rawRows: [],
                            ttftSteadySrvPoints,
                            ttftSteadyRolePoints,
                            ttftWindowSummary,
                            effWarmup,
                            isDisaggregated,
                            hasRoleSep,
                            alpha,
                        });
                        if (builtMean.available) meanSlice = builtMean;
                    }
                    if (!meanSlice || meanSlice.available === false) {
                        const builtClientMean = buildClientStageSlice(
                            'mean',
                            steadyWindow,
                            'Server mean stage histograms were not recorded; showing exact client Mean TTFT.',
                            'client_fallback',
                        );
                        if (builtClientMean.available) meanSlice = builtClientMean;
                    }
                }
                if (decompositionVersion < 2 && (!p99Slice || p99Slice.available === false)) {
                    const builtP99 = buildServerTailStageSlice('p99', {
                        summary: srvSummary,
                        summaryByRole: srvSummaryByRole,
                        router: srvRouter,
                        steadyWindow,
                        steadySrvPoints,
                        steadyRolePoints,
                        ttftWindowSummary,
                        effWarmup,
                        isDisaggregated,
                        hasRoleSep,
                        alpha,
                    });
                    if (builtP99.available) {
                        p99Slice = builtP99;
                    } else if (readWindowLatencyMetric(steadyWindow, 'ttft', 'p99') !== null) {
                        const builtClientP99 = buildClientStageSlice('p99', steadyWindow, null, 'client_fallback');
                        if (builtClientP99.available) p99Slice = builtClientP99;
                    }
                }
            }
        }

        const sliceList = [minSlice, p50Slice, meanSlice, p90Slice, p99Slice, maxSlice];
        const hasKvTransfer = Boolean(
            slb.has_kv_transfer_series
            || sliceList.some((s) => isFiniteMetricValue(s?.kv_transfer_ms))
            || rawSeries.some((pt) => isFiniteMetricValue(pt?.kv_transfer_ms) || isFiniteMetricValue(pt?.kv_transfer_p90_ms)),
        );
        const hasDecodeFirstToken = Boolean(
            slb.has_decode_ttft_step_series
            || sliceList.some((s) => isFiniteMetricValue(s?.decode_ttft_step_ms))
            || rawSeries.some((pt) => isFiniteMetricValue(pt?.decode_ttft_step_ms) || isFiniteMetricValue(pt?.decode_ttft_step_p90_ms)),
        );
        const isRoleSeparatedPd = Boolean(
            slb.is_role_separated_pd
            ?? (hasDecodeFirstToken || (String(slb.topology_mode || '').toLowerCase() === 'disaggregated' && Boolean(slb.role_breakdown?.prefill || slb.role_breakdown?.decode))),
        );
        const stackKeys = isClientFallback
            ? CLIENT_STAGE_STACK_KEYS
            : (isPdPooled
                ? (hasKvTransfer ? PD_POOLED_STAGE_STACK_KEYS : ['epp_sched_ms', 'ttft_unattributed_ms', 'decode_ms'])
                : [
                    'epp_sched_ms',
                    'queue_ms',
                    'prefill_ms',
                    ...(hasKvTransfer ? ['kv_transfer_ms'] : []),
                    ...(hasDecodeFirstToken ? ['decode_ttft_step_ms'] : []),
                    'decode_ms',
                ]);

        const p50Rows = rawSeries.map((pt, idx) => {
            const t = firstFiniteMetric(pt?.t, pt?.elapsed_seconds, pt?.time_seconds, idx);
            if (isClientFallback) {
                return { t, ttft_ms: nonNegMetric(pt?.ttft_ms), decode_ms: nonNegMetric(pt?.decode_ms) };
            }
            if (isPdPooled) {
                return {
                    t,
                    epp_sched_ms: nonNegMetric(pt?.epp_sched_ms),
                    ...(hasKvTransfer ? { kv_transfer_ms: nonNegMetric(pt?.kv_transfer_ms) } : {}),
                    ttft_unattributed_ms: nonNegMetric(firstFiniteMetric(pt?.ttft_unattributed_ms, pt?.ttft_ms)),
                    decode_ms: nonNegMetric(pt?.decode_ms),
                };
            }
            return {
                t,
                epp_sched_ms: nonNegMetric(pt?.epp_sched_ms),
                queue_ms: nonNegMetric(pt?.queue_ms),
                prefill_ms: nonNegMetric(pt?.prefill_ms),
                ...(hasKvTransfer ? { kv_transfer_ms: nonNegMetric(pt?.kv_transfer_ms) } : {}),
                ...(hasDecodeFirstToken ? { decode_ttft_step_ms: nonNegMetric(pt?.decode_ttft_step_ms) } : {}),
                decode_ms: nonNegMetric(pt?.decode_ms),
            };
        });
        const p90Rows = rawSeries.map((pt, idx) => {
            const t = firstFiniteMetric(pt?.t, pt?.elapsed_seconds, pt?.time_seconds, idx);
            if (isClientFallback) {
                return { t, ttft_ms: nonNegMetric(pt?.ttft_p90_ms), decode_ms: nonNegMetric(pt?.decode_p90_ms) };
            }
            if (isPdPooled) {
                return {
                    t,
                    epp_sched_ms: nonNegMetric(pt?.epp_sched_p90_ms),
                    ...(hasKvTransfer ? { kv_transfer_ms: nonNegMetric(pt?.kv_transfer_p90_ms) } : {}),
                    ttft_unattributed_ms: nonNegMetric(firstFiniteMetric(pt?.ttft_unattributed_p90_ms, pt?.ttft_p90_ms)),
                    decode_ms: nonNegMetric(pt?.decode_p90_ms),
                };
            }
            return {
                t,
                epp_sched_ms: nonNegMetric(pt?.epp_sched_p90_ms),
                queue_ms: nonNegMetric(pt?.queue_p90_ms),
                prefill_ms: nonNegMetric(pt?.prefill_p90_ms),
                ...(hasKvTransfer ? { kv_transfer_ms: nonNegMetric(pt?.kv_transfer_p90_ms) } : {}),
                ...(hasDecodeFirstToken ? { decode_ttft_step_ms: nonNegMetric(pt?.decode_ttft_step_p90_ms) } : {}),
                decode_ms: nonNegMetric(pt?.decode_p90_ms),
            };
        });
        const p50Series = normalizeStageStackSeries(p50Rows, stackKeys);
        const p90Series = normalizeStageStackSeries(p90Rows, stackKeys);
        const hasP90 = Boolean(slb.has_p90_series) || Boolean(p90Slice?.available) || hasAnyFiniteSeriesKey(p90Series, stackKeys);
        const slices = {
            min: minSlice,
            p50: p50Slice,
            mean: meanSlice,
            p90: p90Slice,
            p99: p99Slice,
            max: maxSlice,
        };
        const primarySliceKey = slb.primary_slice ?? resolvePrimaryStageSliceKey(slices, source);
        const dominantE2eBySlice = computeDominantE2eBySlice(
            slices,
            primarySliceKey,
            slb.dominant_e2e_stage,
            slb.dominant_e2e_stage_p90,
        );
        const primarySl = primarySliceKey ? slices[primarySliceKey] : null;
        const gatewayAttributionMode = slb.gateway_attribution_mode
            ?? primarySl?.gateway_attribution_mode
            ?? meanSlice?.gateway_attribution_mode
            ?? (decompositionVersion >= 3
                ? (isFiniteMetricValue(meanSlice?.in_cluster_routing_ms) ? 'epp_bounded' : 'unbounded_residual')
                : null);
        const eppStageSource = slb.epp_stage_source
            ?? primarySl?.epp_stage_source
            ?? meanSlice?.epp_stage_source
            ?? (isFiniteMetricValue(meanSlice?.epp_processing_ms)
                ? 'epp_processing'
                : (isFiniteMetricValue(meanSlice?.epp_scheduling_ms) ? 'epp_scheduling' : null));
        const topCaveat = slb.caveat
            ?? p50Slice?.caveat
            ?? p90Slice?.caveat
            ?? p99Slice?.caveat
            ?? maxSlice?.caveat
            ?? meanSlice?.caveat
            ?? null;
        return {
            available: Boolean(slb.available) || Boolean(p50Slice?.available) || Boolean(p90Slice?.available) || Boolean(meanSlice?.available) || hasAnyFiniteSeriesKey(p50Series, stackKeys),
            source,
            decompositionVersion,
            gatewayAttributionMode,
            eppStageSource,
            windowAlignment: slb.window_alignment ?? null,
            isLegacyPooledPd: isPdPooled || legacyPooled,
            isRoleSeparatedPd,
            pdOffloadRatio: slb.pd_offload_ratio ?? (isRoleSeparatedPd ? alpha : null),
            primarySliceKey,
            hasP90,
            hasKvTransfer,
            hasDecodeFirstToken,
            caveat: topCaveat,
            roleBreakdown: slb.role_breakdown ?? null,
            p50Series,
            p90Series,
            slices,
            dominantE2eStage: slb.dominant_e2e_stage ?? dominantE2eBySlice[primarySliceKey] ?? null,
            dominantTtftStage: slb.dominant_ttft_stage ?? (primarySl ? dominantStageFromShares(primarySl.share_of_ttft_pct, TTFT_STAGE_TIE_ORDER) : null),
            dominantE2eStageP90: slb.dominant_e2e_stage_p90 ?? dominantE2eBySlice.p90 ?? null,
            dominantTtftStageP90: slb.dominant_ttft_stage_p90 ?? (p90Slice?.available ? dominantStageFromShares(p90Slice.share_of_ttft_pct, TTFT_STAGE_TIE_ORDER) : null),
            dominantE2eBySlice,
            peakWindowShift: slb.peak_window_shift ?? null,
        };
    }

    if (legacyPooled) {
        const srvSamples = rawSrvSeries.map((pt, idx) => ({
            t: pointRelativeSeconds(pt, originMs, idx * stepSeconds),
            epp_sched_ms: nonNegMetric(firstFiniteMetric(pt?.router_scheduler_latency_p50_ms, pt?.router_scheduler_e2e_p50_ms)),
            kv_transfer_ms: nonNegMetric(pt?.nixl_transfer_latency_p50_ms),
            epp_sched_p90_ms: nonNegMetric(firstFiniteMetric(pt?.router_scheduler_latency_p90_ms, pt?.router_scheduler_e2e_p90_ms)),
            kv_transfer_p90_ms: nonNegMetric(pt?.nixl_transfer_latency_p90_ms),
        }));
        const buckets = Array.isArray(clientSeries?.buckets) ? clientSeries.buckets : [];
        const maxDist = Math.max(5, stepSeconds, bucketSeconds);
        const pdP50Raw = buckets.map((b, idx) => {
            const t = firstFiniteMetric(b?.mid_seconds, b?.time_seconds, b?.end_seconds, b?.elapsed_seconds, b?.t, idx * bucketSeconds);
            const ttft = readBucketLatencyMetric(b, 'ttft', 'p50');
            const e2e = readBucketLatencyMetric(b, 'e2e', 'p50');
            const srv = findNearestServerSample(srvSamples, t, maxDist);
            const epp = srv?.epp_sched_ms ?? null;
            const rawNixl = srv?.kv_transfer_ms ?? null;
            const scaledNixl = rawNixl !== null ? alpha * rawNixl : null;
            const kvXfer = scaledNixl !== null && ttft !== null
                ? round3(Math.min(scaledNixl, Math.max(0, ttft - (epp ?? 0))))
                : (scaledNixl !== null ? round3(scaledNixl) : null);
            const ttftUnattr = ttft !== null
                ? round3(Math.max(0, ttft - ((epp ?? 0) + (kvXfer ?? 0))))
                : null;
            return {
                t,
                epp_sched_ms: epp,
                kv_transfer_ms: kvXfer,
                ttft_unattributed_ms: ttftUnattr,
                decode_ms: ttft !== null && e2e !== null ? round3(Math.max(0, e2e - ttft)) : null,
            };
        });
        const pdP90Raw = buckets.map((b, idx) => {
            const t = firstFiniteMetric(b?.mid_seconds, b?.time_seconds, b?.end_seconds, b?.elapsed_seconds, b?.t, idx * bucketSeconds);
            const ttft = readBucketLatencyMetric(b, 'ttft', 'p90');
            const e2e = readBucketLatencyMetric(b, 'e2e', 'p90');
            const srv = findNearestServerSample(srvSamples, t, maxDist);
            const epp = srv?.epp_sched_p90_ms ?? null;
            const rawNixl = srv?.kv_transfer_p90_ms ?? null;
            const scaledNixl = rawNixl !== null ? alpha * rawNixl : null;
            const kvXfer = scaledNixl !== null && ttft !== null
                ? round3(Math.min(scaledNixl, Math.max(0, ttft - (epp ?? 0))))
                : (scaledNixl !== null ? round3(scaledNixl) : null);
            const ttftUnattr = ttft !== null
                ? round3(Math.max(0, ttft - ((epp ?? 0) + (kvXfer ?? 0))))
                : null;
            return {
                t,
                epp_sched_ms: epp,
                kv_transfer_ms: kvXfer,
                ttft_unattributed_ms: ttftUnattr,
                decode_ms: ttft !== null && e2e !== null ? round3(Math.max(0, e2e - ttft)) : null,
            };
        });
        const minSlice = buildMinStageSlice(steadyWindow, 'client_fallback');
        const p50Slice = buildPdPooledStageSlice('p50', { summary: srvSummary, router: srvRouter, steadyWindow, rawRows: pdP50Raw, alpha });
        const p90Slice = buildPdPooledStageSlice('p90', { summary: srvSummary, router: srvRouter, steadyWindow, rawRows: pdP90Raw, alpha });
        const meanSlice = buildPdPooledStageSlice('mean', { summary: srvSummary, router: srvRouter, steadyWindow, rawRows: [], alpha });
        const p99Slice = buildPdPooledTailStageSlice('p99', { summary: srvSummary, router: srvRouter, steadyWindow, steadySrvPoints, effWarmup, alpha });
        const maxSlice = buildMaxStageSlice(steadyWindow, 'client_fallback');
        const hasPdKvTransfer = isFiniteMetricValue(p50Slice.kv_transfer_ms)
            || isFiniteMetricValue(p90Slice.kv_transfer_ms)
            || isFiniteMetricValue(p99Slice.kv_transfer_ms)
            || isFiniteMetricValue(meanSlice.kv_transfer_ms)
            || hasAnyFiniteSeriesKey(pdP50Raw, ['kv_transfer_ms'])
            || hasAnyFiniteSeriesKey(pdP90Raw, ['kv_transfer_ms']);
        const pdStackKeys = hasPdKvTransfer
            ? PD_POOLED_STAGE_STACK_KEYS
            : ['epp_sched_ms', 'ttft_unattributed_ms', 'decode_ms'];
        const hasP50Series = hasAnyFiniteSeriesKey(pdP50Raw, pdStackKeys);
        const hasP90Series = hasAnyFiniteSeriesKey(pdP90Raw, pdStackKeys);
        if (p50Slice.available || p90Slice.available || meanSlice.available || hasP50Series || hasP90Series) {
            const pdDomE2e = (sl) => {
                if (!sl?.available) return null;
                const dec = sl.decode_time_ms ?? -1;
                const ttftU = sl.ttft_unattributed_ms ?? -1;
                const kv = sl.kv_transfer_ms ?? -1;
                if (dec > ttftU && dec > kv) return 'decode_time';
                if (kv > dec && kv > ttftU) return 'kv_transfer';
                return null;
            };
            const pdDomTtft = (sl) => ((sl?.share_of_ttft_pct?.kv_transfer ?? 0) >= 50 ? 'kv_transfer' : null);
            const slices = {
                min: minSlice.available ? minSlice : null,
                p50: p50Slice.available ? p50Slice : null,
                mean: meanSlice.available ? meanSlice : null,
                p90: p90Slice.available ? p90Slice : null,
                p99: p99Slice.available ? p99Slice : null,
                max: maxSlice.available ? maxSlice : null,
            };
            const primarySliceKey = resolvePrimaryStageSliceKey(slices);
            const primarySlice = primarySliceKey ? slices[primarySliceKey] : null;
            return {
                available: true,
                source: 'pd_pooled_fallback',
                decompositionVersion: 2,
                gatewayAttributionMode: null,
                eppStageSource: 'epp_scheduling',
                windowAlignment: null,
                isLegacyPooledPd: true,
                isRoleSeparatedPd: false,
                pdOffloadRatio: alpha,
                primarySliceKey,
                hasP90: Boolean(p90Slice.available || hasP90Series),
                hasKvTransfer: hasPdKvTransfer,
                hasDecodeFirstToken: false,
                caveat: PD_POOLED_CAVEAT,
                roleBreakdown: null,
                p50Series: normalizeStageStackSeries(pdP50Raw, pdStackKeys),
                p90Series: normalizeStageStackSeries(pdP90Raw, pdStackKeys),
                slices,
                dominantE2eStage: pdDomE2e(primarySlice),
                dominantTtftStage: pdDomTtft(primarySlice),
                dominantE2eStageP90: p90Slice.available ? pdDomE2e(p90Slice) : null,
                dominantTtftStageP90: p90Slice.available ? pdDomTtft(p90Slice) : null,
                dominantE2eBySlice: {
                    min: pdDomE2e(slices.min),
                    p50: pdDomE2e(slices.p50),
                    mean: pdDomE2e(slices.mean),
                    p90: pdDomE2e(slices.p90),
                    p99: pdDomE2e(slices.p99),
                    max: pdDomE2e(slices.max),
                },
                peakWindowShift: null,
            };
        }
    }

    const useRolePdSynth = Boolean(isDisaggregated && hasRoleSep);
    const hasServerNixl = isDisaggregated && (
        srvSummary.nixl_transfer_latency_p50_ms != null
        || srvSummary.nixl_transfer_latency_p90_ms != null
        || srvSummary.nixl_transfer_latency_p99_ms != null
        || srvSummary.nixl_transfer_latency_mean_ms != null
        || rawSrvSeries.some((pt) => (
            isFiniteMetricValue(pt?.nixl_transfer_latency_p50_ms)
            || isFiniteMetricValue(pt?.nixl_transfer_latency_p90_ms)
            || isFiniteMetricValue(pt?.nixl_transfer_latency_p99_ms)
        ))
    );

    const srvSamplesForRole = rawSrvSeries.map((pt, idx) => ({
        t: pointRelativeSeconds(pt, originMs, idx * stepSeconds),
        epp_p50: nonNegMetric(firstFiniteMetric(pt?.router_scheduler_latency_p50_ms, pt?.router_scheduler_e2e_p50_ms)),
        epp_p90: nonNegMetric(firstFiniteMetric(pt?.router_scheduler_latency_p90_ms, pt?.router_scheduler_e2e_p90_ms)),
        nixl_p50: nonNegMetric(pt?.nixl_transfer_latency_p50_ms),
        nixl_p90: nonNegMetric(pt?.nixl_transfer_latency_p90_ms),
        decode_p50: nonNegMetric(firstFiniteMetric(pt?.vllm_decode_time_p50_ms, pt?.decode_time_p50_ms)),
        decode_p90: nonNegMetric(firstFiniteMetric(pt?.vllm_decode_time_p90_ms, pt?.decode_time_p90_ms)),
    }));

    const buildSynthPoint = (pt, idx, q) => {
        const isP90 = q === 'p90';
        const suffix = isP90 ? 'p90' : 'p50';
        const t = pointRelativeSeconds(pt, originMs, idx * stepSeconds);
        if (useRolePdSynth && rawRoleSeries.length > 0) {
            const srv = findNearestServerSample(srvSamplesForRole, t, Math.max(5, stepSeconds)) || srvSamplesForRole[idx] || {};
            const epp = isP90 ? (srv.epp_p90 ?? null) : (srv.epp_p50 ?? null);
            const pTtft = nonNegMetric(pt?.[`prefill_vllm_ttft_${suffix}_ms`]);
            const pTtftMean = nonNegMetric(pt?.prefill_vllm_ttft_mean_ms);
            const pQRaw = nonNegMetric(pt?.[`prefill_vllm_queue_time_${suffix}_ms`]);
            const pQMean = nonNegMetric(pt?.prefill_vllm_queue_time_mean_ms);
            const pQEff = effectiveRoleQueue(pQRaw, pQMean, q, pTtft, pTtftMean);
            const pPreRaw = nonNegMetric(pt?.[`prefill_vllm_prefill_time_${suffix}_ms`]);
            const dTtft = nonNegMetric(pt?.[`decode_vllm_ttft_${suffix}_ms`]);
            const rawNixl = isP90 ? (srv.nixl_p90 ?? null) : (srv.nixl_p50 ?? null);
            const decode = nonNegMetric(pt?.[`decode_vllm_decode_time_${suffix}_ms`])
                ?? (isP90 ? (srv.decode_p90 ?? null) : (srv.decode_p50 ?? null));
            let queue = null;
            let prefill = null;
            let kvXfer = null;
            let decFirstToken = null;
            if (alpha === 0) {
                if (dTtft !== null || pTtft !== null || pQEff !== null || pPreRaw !== null || rawNixl !== null) {
                    queue = 0;
                    prefill = 0;
                    kvXfer = 0;
                    decFirstToken = dTtft !== null ? round3(dTtft) : null;
                }
            } else {
                if (pQEff !== null) {
                    const scaledPQ = alpha * pQEff;
                    queue = pTtft !== null ? round3(Math.min(scaledPQ, alpha * pTtft)) : round3(scaledPQ);
                }
                if (pTtft !== null) {
                    prefill = round3(Math.max(0, alpha * pTtft - (queue ?? 0)));
                } else if (pPreRaw !== null) {
                    prefill = round3(alpha * pPreRaw);
                }
                if (rawNixl !== null) {
                    const scaledNixl = alpha * rawNixl;
                    kvXfer = dTtft !== null ? round3(Math.min(scaledNixl, dTtft)) : round3(scaledNixl);
                }
                if (dTtft !== null) {
                    decFirstToken = round3(Math.max(0, dTtft - (kvXfer ?? 0)));
                }
            }
            return {
                t,
                epp_sched_ms: epp,
                queue_ms: queue,
                prefill_ms: prefill,
                ...(hasServerNixl ? { kv_transfer_ms: kvXfer } : {}),
                decode_ttft_step_ms: decFirstToken,
                decode_ms: decode,
            };
        }
        const epp = nonNegMetric(firstFiniteMetric(pt?.[`router_scheduler_latency_${suffix}_ms`], pt?.[`router_scheduler_e2e_${suffix}_ms`]));
        const srvTtft = nonNegMetric(pt?.[`vllm_ttft_${suffix}_ms`]);
        const srvTtftMean = nonNegMetric(pt?.vllm_ttft_mean_ms);
        const rawQ = nonNegMetric(firstFiniteMetric(pt?.[`vllm_queue_time_${suffix}_ms`], pt?.[`queue_time_${suffix}_ms`]));
        const rawQMean = nonNegMetric(firstFiniteMetric(pt?.vllm_queue_time_mean_ms, pt?.queue_time_mean_ms));
        const qEff = effectiveRoleQueue(rawQ, rawQMean, q, srvTtft, srvTtftMean);
        const queue = qEff !== null ? (srvTtft !== null ? round3(Math.min(qEff, srvTtft)) : round3(qEff)) : null;
        const prefillRaw = nonNegMetric(firstFiniteMetric(pt?.[`vllm_prefill_time_${suffix}_ms`], pt?.[`prefill_time_${suffix}_ms`]));
        const prefill = srvTtft !== null ? round3(Math.max(0, srvTtft - (queue ?? 0))) : prefillRaw;
        const decode = nonNegMetric(firstFiniteMetric(pt?.[`vllm_decode_time_${suffix}_ms`], pt?.[`decode_time_${suffix}_ms`]));
        return {
            t,
            epp_sched_ms: epp,
            queue_ms: queue,
            prefill_ms: prefill,
            decode_ms: decode,
        };
    };

    const synthSourceSeries = (useRolePdSynth && rawRoleSeries.length > 0) ? rawRoleSeries : rawSrvSeries;
    const srvP50Raw = synthSourceSeries.map((pt, idx) => buildSynthPoint(pt, idx, 'p50'));
    const srvP90Raw = synthSourceSeries.map((pt, idx) => buildSynthPoint(pt, idx, 'p90'));

    const minSlice = isServerAvailable ? buildMinStageSlice(steadyWindow, 'client_fallback') : null;
    const p50Slice = isServerAvailable
        ? buildServerStageSlice('p50', { summary: srvSummary, summaryByRole: srvSummaryByRole, router: srvRouter, steadyWindow, rawRows: srvP50Raw, ttftSteadySrvPoints, ttftSteadyRolePoints, ttftWindowSummary, effWarmup, isDisaggregated, hasRoleSep, alpha })
        : null;
    const p90Slice = isServerAvailable
        ? buildServerStageSlice('p90', { summary: srvSummary, summaryByRole: srvSummaryByRole, router: srvRouter, steadyWindow, rawRows: srvP90Raw, ttftSteadySrvPoints, ttftSteadyRolePoints, ttftWindowSummary, effWarmup, isDisaggregated, hasRoleSep, alpha })
        : null;
    const meanSlice = isServerAvailable
        ? buildServerStageSlice('mean', { summary: srvSummary, summaryByRole: srvSummaryByRole, router: srvRouter, steadyWindow, rawRows: [], ttftSteadySrvPoints, ttftSteadyRolePoints, ttftWindowSummary, effWarmup, isDisaggregated, hasRoleSep, alpha })
        : null;
    const p99Slice = isServerAvailable
        ? buildServerTailStageSlice('p99', {
            summary: srvSummary,
            summaryByRole: srvSummaryByRole,
            router: srvRouter,
            steadyWindow,
            steadySrvPoints,
            steadyRolePoints,
            ttftWindowSummary,
            effWarmup,
            isDisaggregated,
            hasRoleSep,
            alpha,
        })
        : null;
    const maxSlice = isServerAvailable ? buildMaxStageSlice(steadyWindow, 'client_fallback') : null;
    const synthSliceList = [p50Slice, p90Slice, meanSlice, p99Slice];
    const synthHasKv = hasServerNixl || synthSliceList.some((s) => isFiniteMetricValue(s?.kv_transfer_ms));
    const synthHasDecFirst = synthSliceList.some((s) => isFiniteMetricValue(s?.decode_ttft_step_ms))
        || hasAnyFiniteSeriesKey(srvP50Raw, ['decode_ttft_step_ms'])
        || hasAnyFiniteSeriesKey(srvP90Raw, ['decode_ttft_step_ms']);
    const serverStackKeys = [
        'epp_sched_ms',
        'queue_ms',
        'prefill_ms',
        ...(synthHasKv ? ['kv_transfer_ms'] : []),
        ...(synthHasDecFirst ? ['decode_ttft_step_ms'] : []),
        'decode_ms',
    ];
    const hasSrvP50Series = hasAnyFiniteSeriesKey(srvP50Raw, ['queue_ms', 'kv_transfer_ms', 'prefill_ms', 'decode_ttft_step_ms', 'decode_ms']);
    const hasSrvP90Series = hasAnyFiniteSeriesKey(srvP90Raw, ['queue_ms', 'kv_transfer_ms', 'prefill_ms', 'decode_ttft_step_ms', 'decode_ms']);

    if (isServerAvailable && (p50Slice?.available || p90Slice?.available || meanSlice?.available || hasSrvP50Series || hasSrvP90Series)) {
        const p50Series = normalizeStageStackSeries(srvP50Raw, serverStackKeys);
        const p90Series = normalizeStageStackSeries(srvP90Raw, serverStackKeys);
        const slices = {
            min: minSlice?.available ? minSlice : null,
            p50: p50Slice?.available ? p50Slice : null,
            mean: meanSlice?.available ? meanSlice : null,
            p90: p90Slice?.available ? p90Slice : null,
            p99: p99Slice?.available ? p99Slice : null,
            max: maxSlice?.available ? maxSlice : null,
        };
        const primarySliceKey = resolvePrimaryStageSliceKey(slices);
        const primarySlice = primarySliceKey ? slices[primarySliceKey] : null;
        const dominantE2eBySlice = computeDominantE2eBySlice(slices, primarySliceKey, undefined, undefined);
        const synthGatewayMode = meanSlice?.gateway_attribution_mode ?? null;
        const synthEppSource = meanSlice?.epp_stage_source ?? primarySlice?.epp_stage_source ?? null;
        const synthWindowAlignment = meanSlice?.window_alignment
            ?? (ttftWindowSummary ? 'prometheus_counter_delta' : 'summary_fallback');
        const topCaveat = primarySlice?.caveat
            ?? p50Slice?.caveat
            ?? p90Slice?.caveat
            ?? p99Slice?.caveat
            ?? meanSlice?.caveat
            ?? null;
        return {
            available: true,
            source: 'server_telemetry',
            decompositionVersion: synthGatewayMode ? 3 : 2,
            gatewayAttributionMode: synthGatewayMode,
            eppStageSource: synthEppSource,
            windowAlignment: synthWindowAlignment,
            isLegacyPooledPd: false,
            isRoleSeparatedPd: useRolePdSynth,
            pdOffloadRatio: useRolePdSynth ? alpha : null,
            primarySliceKey,
            hasP90: Boolean(p90Slice?.available || hasSrvP90Series),
            hasKvTransfer: synthHasKv,
            hasDecodeFirstToken: synthHasDecFirst,
            caveat: topCaveat,
            roleBreakdown: null,
            p50Series,
            p90Series,
            slices,
            dominantE2eStage: dominantE2eBySlice[primarySliceKey] ?? null,
            dominantTtftStage: primarySlice ? dominantStageFromShares(primarySlice.share_of_ttft_pct, TTFT_STAGE_TIE_ORDER) : null,
            dominantE2eStageP90: dominantE2eBySlice.p90 ?? null,
            dominantTtftStageP90: p90Slice?.available ? dominantStageFromShares(p90Slice.share_of_ttft_pct, TTFT_STAGE_TIE_ORDER) : null,
            dominantE2eBySlice,
            peakWindowShift: null,
        };
    }

    const clientMinSlice = buildMinStageSlice(steadyWindow, 'client_fallback');
    const clientP50Slice = buildClientStageSlice('p50', steadyWindow);
    const clientP90Slice = buildClientStageSlice('p90', steadyWindow);
    const clientMeanSlice = buildClientStageSlice('mean', steadyWindow);
    const clientP99Slice = buildClientStageSlice('p99', steadyWindow);
    const clientMaxSlice = buildMaxStageSlice(steadyWindow, 'client_fallback');
    const buckets = Array.isArray(clientSeries?.buckets) ? clientSeries.buckets : [];
    const clientP50Raw = buckets.map((b, idx) => {
        const t = firstFiniteMetric(b?.mid_seconds, b?.time_seconds, b?.end_seconds, b?.elapsed_seconds, b?.t, idx * bucketSeconds);
        const ttft = readBucketLatencyMetric(b, 'ttft', 'p50');
        const e2e = readBucketLatencyMetric(b, 'e2e', 'p50');
        return {
            t,
            ttft_ms: ttft,
            decode_ms: ttft !== null && e2e !== null ? round3(Math.max(0, e2e - ttft)) : null,
        };
    });
    const clientP90Raw = buckets.map((b, idx) => {
        const t = firstFiniteMetric(b?.mid_seconds, b?.time_seconds, b?.end_seconds, b?.elapsed_seconds, b?.t, idx * bucketSeconds);
        const ttft = readBucketLatencyMetric(b, 'ttft', 'p90');
        const e2e = readBucketLatencyMetric(b, 'e2e', 'p90');
        return {
            t,
            ttft_ms: ttft,
            decode_ms: ttft !== null && e2e !== null ? round3(Math.max(0, e2e - ttft)) : null,
        };
    });
    const hasClientP50Series = hasAnyFiniteSeriesKey(clientP50Raw, CLIENT_STAGE_STACK_KEYS);
    const hasClientP90Series = hasAnyFiniteSeriesKey(clientP90Raw, CLIENT_STAGE_STACK_KEYS);

    if (clientP50Slice.available || clientP90Slice.available || clientMeanSlice.available || hasClientP50Series || hasClientP90Series) {
        const clientDominant = (slice) => {
            const dec = slice?.share_of_e2e_pct?.decode_time;
            const ttft = slice?.share_of_e2e_pct?.ttft_unattributed ?? 0;
            return dec !== null && dec !== undefined && dec > ttft ? 'decode_time' : null;
        };
        const slices = {
            min: clientMinSlice.available ? clientMinSlice : null,
            p50: clientP50Slice.available ? clientP50Slice : null,
            mean: clientMeanSlice.available ? clientMeanSlice : null,
            p90: clientP90Slice.available ? clientP90Slice : null,
            p99: clientP99Slice.available ? clientP99Slice : null,
            max: clientMaxSlice.available ? clientMaxSlice : null,
        };
        const primarySliceKey = resolvePrimaryStageSliceKey(slices);
        const primaryClientSlice = primarySliceKey ? slices[primarySliceKey] : null;
        return {
            available: true,
            source: 'client_fallback',
            decompositionVersion: 2,
            gatewayAttributionMode: null,
            eppStageSource: null,
            windowAlignment: null,
            isLegacyPooledPd: false,
            isRoleSeparatedPd: false,
            pdOffloadRatio: null,
            primarySliceKey,
            hasP90: Boolean(clientP90Slice.available || hasClientP90Series),
            hasKvTransfer: false,
            hasDecodeFirstToken: false,
            caveat: null,
            roleBreakdown: null,
            p50Series: normalizeStageStackSeries(clientP50Raw, CLIENT_STAGE_STACK_KEYS),
            p90Series: normalizeStageStackSeries(clientP90Raw, CLIENT_STAGE_STACK_KEYS),
            slices,
            dominantE2eStage: clientDominant(primaryClientSlice),
            dominantTtftStage: null,
            dominantE2eStageP90: clientP90Slice.available ? clientDominant(clientP90Slice) : null,
            dominantTtftStageP90: null,
            dominantE2eBySlice: {
                min: clientDominant(slices.min),
                p50: clientDominant(slices.p50),
                mean: clientDominant(slices.mean),
                p90: clientDominant(slices.p90),
                p99: clientDominant(slices.p99),
                max: clientDominant(slices.max),
            },
            peakWindowShift: null,
        };
    }

    return emptyStageLatencyView();
}

function buildMarginalQuantiles({ decomp, stageView, roleBreakdown, isRoleSeparatedPd, pdOffloadRatio, source, eppStageSource = null }) {
    const normalizeEntry = (entry) => {
        if (!entry || typeof entry !== 'object') return null;
        const entryId = String(entry.id || entry.key || '');
        const row = {
            id: entryId,
            label: String(entry.label || displayName(entryId)),
            conditional_offload: Boolean(entry.conditional_offload),
            min_ms: nonNegMetric(entry.min_ms),
            p50_ms: nonNegMetric(entry.p50_ms),
            mean_ms: nonNegMetric(entry.mean_ms),
            p90_ms: nonNegMetric(entry.p90_ms),
            p99_ms: nonNegMetric(entry.p99_ms),
            max_ms: nonNegMetric(entry.max_ms),
        };
        const hasVal = ['min_ms', 'p50_ms', 'mean_ms', 'p90_ms', 'p99_ms', 'max_ms'].some((k) => isFiniteMetricValue(row[k]));
        return hasVal ? row : null;
    };

    if (Array.isArray(decomp?.marginal_quantiles) && decomp.marginal_quantiles.length > 0) {
        return decomp.marginal_quantiles.map(normalizeEntry).filter(Boolean);
    }

    const slices = stageView?.slices || {};
    const stats = ['min', 'p50', 'mean', 'p90', 'p99', 'max'];
    const sliceVal = (stat, fn, allowClientFallback = false) => {
        const sl = slices[stat];
        if (sl && sl.available !== false && (allowClientFallback || sl.source !== 'client_fallback')) {
            const v = nonNegMetric(fn(sl));
            if (v !== null) return v;
        }
        const dSl = decomp?.[stat];
        if (dSl && typeof dSl === 'object' && dSl.available !== false && (allowClientFallback || dSl.source !== 'client_fallback')) {
            const v = nonNegMetric(fn(dSl));
            if (v !== null) return v;
        }
        return null;
    };

    const conditionalOffload = Boolean(isRoleSeparatedPd && pdOffloadRatio !== null && pdOffloadRatio > 0 && pdOffloadRatio < 0.999);
    const hasRolePd = Boolean(
        isRoleSeparatedPd
        || roleBreakdown?.prefill
        || roleBreakdown?.decode
        || stats.some((st) => isFiniteMetricValue(slices[st]?.decode_ttft_step_ms) || isFiniteMetricValue(decomp?.[st]?.decode_ttft_step_ms)),
    );
    const rows = [];

    const clientRow = {
        id: 'client_ttft',
        label: 'Client TTFT',
        conditional_offload: false,
    };
    for (const st of stats) {
        clientRow[`${st}_ms`] = sliceVal(st, (s) => s.client_ttft_ms, true)
            ?? nonNegMetric(decomp?.[`client_ttft_${st}_ms`]);
    }
    rows.push(clientRow);

    const eppTtftRow = {
        id: 'epp_ttft',
        label: 'EPP Request TTFT',
        conditional_offload: false,
        min_ms: null,
        max_ms: null,
    };
    let hasEppTtftRow = false;
    for (const st of ['p50', 'mean', 'p90', 'p99']) {
        const val = validEppTtftMetric(
            sliceVal(st, (s) => s.epp_ttft_ms) ?? decomp?.[`epp_ttft_${st}_ms`],
        );
        eppTtftRow[`${st}_ms`] = val;
        if (val !== null) hasEppTtftRow = true;
    }
    if (hasEppTtftRow) rows.push(eppTtftRow);

    const hasEppProcessing = eppStageSource === 'epp_processing'
        || ['p50', 'mean', 'p90', 'p99'].some((st) => sliceVal(st, (s) => s.epp_processing_ms) !== null);
    const eppRow = {
        id: hasEppProcessing ? 'epp_processing' : 'epp_scheduling',
        label: hasEppProcessing ? 'EPP Processing' : 'EPP Scheduling',
        conditional_offload: false,
        min_ms: null,
        max_ms: null,
    };
    for (const st of ['p50', 'mean', 'p90', 'p99']) {
        eppRow[`${st}_ms`] = hasEppProcessing
            ? (sliceVal(st, (s) => s.epp_processing_ms) ?? nonNegMetric(decomp?.[`epp_processing_${st}_ms`]))
            : (sliceVal(st, (s) => firstFiniteMetric(s.epp_scheduling_ms, s.epp_scheduler_ms))
                ?? nonNegMetric(decomp?.[`epp_scheduler_${st}_ms`]));
    }
    rows.push(eppRow);

    if (hasRolePd) {
        const pRow = {
            id: 'prefill_pod_ttft',
            label: 'Prefill Pod TTFT',
            conditional_offload: conditionalOffload,
            min_ms: null,
            max_ms: null,
        };
        const pHttpRow = {
            id: 'prefill_pod_http',
            label: 'Prefill Pod HTTP',
            conditional_offload: conditionalOffload,
            min_ms: null,
            max_ms: null,
        };
        const dRow = {
            id: 'decode_pod_ttft',
            label: 'Decode Pod TTFT',
            conditional_offload: false,
            min_ms: null,
            max_ms: null,
        };
        let hasPrefillHttpRow = false;
        for (const st of ['p50', 'mean', 'p90', 'p99']) {
            pRow[`${st}_ms`] = nonNegMetric(roleBreakdown?.prefill?.[`ttft_${st}_ms`])
                ?? sliceVal(st, (s) => s.prefill_ttft_ms);
            const httpVal = sliceVal(st, (s) => s.prefill_http_ms)
                ?? nonNegMetric(firstFiniteMetric(
                    roleBreakdown?.prefill?.[`http_${st}_ms`],
                    roleBreakdown?.prefill?.[`http_request_latency_${st}_ms`],
                ));
            pHttpRow[`${st}_ms`] = httpVal;
            if (httpVal !== null) hasPrefillHttpRow = true;
            dRow[`${st}_ms`] = nonNegMetric(roleBreakdown?.decode?.[`ttft_${st}_ms`])
                ?? sliceVal(st, (s) => s.decode_ttft_ms);
        }
        rows.push(pRow);
        if (hasPrefillHttpRow) rows.push(pHttpRow);

        const kvRow = {
            id: 'kv_transfer',
            label: 'KV Transfer (NIXL)',
            conditional_offload: conditionalOffload,
            min_ms: null,
            max_ms: null,
        };
        for (const st of ['p50', 'mean', 'p90', 'p99']) {
            kvRow[`${st}_ms`] = sliceVal(st, (s) => s.kv_transfer_ms) ?? nonNegMetric(decomp?.[`kv_transfer_${st}_ms`]);
        }
        rows.push(kvRow);
        rows.push(dRow);
    } else if (source !== 'pd_pooled_fallback') {
        const srvRow = {
            id: 'server_ttft',
            label: 'Server TTFT',
            conditional_offload: false,
            min_ms: null,
            max_ms: null,
        };
        for (const st of ['p50', 'mean', 'p90', 'p99']) {
            srvRow[`${st}_ms`] = sliceVal(st, (s) => s.server_ttft_ms);
        }
        rows.push(srvRow);
    } else {
        const kvRow = {
            id: 'kv_transfer',
            label: 'KV Transfer (NIXL)',
            conditional_offload: conditionalOffload,
            min_ms: null,
            max_ms: null,
        };
        for (const st of ['p50', 'mean', 'p90', 'p99']) {
            kvRow[`${st}_ms`] = sliceVal(st, (s) => s.kv_transfer_ms);
        }
        rows.push(kvRow);
    }

    return rows.map(normalizeEntry).filter(Boolean);
}

export function buildTtftDecompositionView(forensics, stageView) {
    const decomp = forensics?.ttft_decomposition;
    const slb = forensics?.stage_latency_breakdown;
    const stageSource = stageView?.source;
    const hasDecomp = Boolean(decomp && typeof decomp === 'object' && decomp.available !== false);
    const hasExplicitDecomp = Boolean(
        hasDecomp
        && (
            (decomp.min && decomp.min.available !== false)
            || (decomp.p50 && decomp.p50.available !== false)
            || (decomp.mean && decomp.mean.available !== false)
            || (decomp.p90 && decomp.p90.available !== false)
            || (decomp.p99 && decomp.p99.available !== false)
            || (decomp.max && decomp.max.available !== false)
            || decomp.vllm_prefill_p50_ms != null || decomp.vllm_queue_p50_ms != null || decomp.overhead_p50_ms != null
            || decomp.vllm_prefill_p90_ms != null || decomp.vllm_queue_p90_ms != null || decomp.overhead_p90_ms != null
            || decomp.vllm_prefill_p99_ms != null || decomp.vllm_queue_p99_ms != null || decomp.overhead_p99_ms != null
            || decomp.prefill_ms != null || decomp.queue_ms != null || decomp.overhead_ms != null
        ),
    );
    if (
        (decomp && typeof decomp === 'object' && decomp.available === false && stageSource !== 'pd_pooled_fallback')
        || (!hasExplicitDecomp && stageSource !== 'server_telemetry' && stageSource !== 'pd_pooled_fallback')
    ) {
        return {
            rows: [],
            meanRow: null,
            marginalQuantiles: [],
            source: stageSource || 'unavailable',
            decompositionVersion: Number(decomp?.decomposition_version ?? slb?.decomposition_version ?? stageView?.decompositionVersion ?? 2) || 2,
            gatewayAttributionMode: null,
            eppStageSource: null,
            windowAlignment: null,
            isRoleSeparatedPd: false,
            pdOffloadRatio: null,
            isAdditiveMean: false,
            isLegacyReadOnly: false,
            legacyFallbackNotice: null,
            hasLegacyResidual: false,
            caveat: null,
            hasKvTransfer: false,
            hasEppBar: false,
            hasDecodeFirstToken: false,
            barDefs: [],
        };
    }

    const useStageAsFallback = stageSource === 'pd_pooled_fallback'
        && decomp?.source !== 'pd_pooled_fallback'
        && (slb?.source === 'pd_pooled_fallback' || !hasExplicitDecomp);
    const source = useStageAsFallback
        ? 'pd_pooled_fallback'
        : (decomp?.source || (stageSource === 'pd_pooled_fallback' && !hasExplicitDecomp ? 'pd_pooled_fallback' : 'server_telemetry'));
    const roleBreakdown = stageView?.roleBreakdown ?? slb?.role_breakdown ?? null;
    const decompositionVersion = Number(decomp?.decomposition_version ?? slb?.decomposition_version ?? stageView?.decompositionVersion ?? 1) || 1;
    const pdOffloadRatio = toFiniteNumber(decomp?.pd_offload_ratio ?? slb?.pd_offload_ratio ?? stageView?.pdOffloadRatio);
    const topGatewayMode = decomp?.gateway_attribution_mode ?? slb?.gateway_attribution_mode ?? stageView?.gatewayAttributionMode ?? null;
    const topEppStageSource = decomp?.epp_stage_source ?? slb?.epp_stage_source ?? stageView?.eppStageSource ?? null;
    const windowAlignment = decomp?.window_alignment ?? slb?.window_alignment ?? stageView?.windowAlignment ?? null;

    const extractSlice = (suffix) => {
        const rawDecompSlice = (!useStageAsFallback && hasDecomp && decomp[suffix] && typeof decomp[suffix] === 'object')
            ? decomp[suffix]
            : null;
        const decompSlice = (rawDecompSlice && rawDecompSlice.available !== false) ? rawDecompSlice : null;
        const rawSlbSlice = (
            stageView?.slices?.[suffix]
            && stageView.slices[suffix].available !== false
            && (source === 'pd_pooled_fallback' || (stageView.slices[suffix].source ?? stageSource) !== 'pd_pooled_fallback')
        )
            ? stageView.slices[suffix]
            : null;
        const slbSlice = rawSlbSlice ? normalizeV6StageSlice(rawSlbSlice, suffix, decompositionVersion) : null;
        const legacyMeanClientFallback = !decompSlice && !slbSlice && source !== 'pd_pooled_fallback'
            && suffix === 'mean'
            && rawDecompSlice?.source === 'client_fallback'
            && isFiniteMetricValue(firstFiniteMetric(
                rawDecompSlice.ttft_unattributed_ms,
                rawDecompSlice.client_ttft_ms,
                rawDecompSlice.ttft_stage_ms,
            ));
        const hasFlat = !decompSlice && !slbSlice && !useStageAsFallback && hasDecomp && (
            decomp[`vllm_prefill_${suffix}_ms`] != null
            || decomp[`vllm_queue_${suffix}_ms`] != null
            || decomp[`overhead_${suffix}_ms`] != null
            || decomp[`kv_transfer_${suffix}_ms`] != null
            || decomp[`epp_scheduler_${suffix}_ms`] != null
            || decomp[`engine_overhead_${suffix}_ms`] != null
            || decomp[`ttft_unattributed_${suffix}_ms`] != null
        );
        if (!decompSlice && !slbSlice && !legacyMeanClientFallback && !hasFlat) {
            return null;
        }

        let prefill = null;
        let queue = null;
        let prefillApiOverhead = null;
        let inClusterRouting = null;
        let kvTransfer = null;
        let decodeFirstToken = null;
        let eppProcessing = null;
        let eppScheduling = null;
        let eppStageSource = null;
        let sliceGatewayMode = null;
        let engineOverhead = null;
        let gatewayOverhead = null;
        let ttftUnattributed = null;
        let clientTtftMs = null;
        let ttftSkewMs = null;
        let serverTtftOverrunMs = null;
        let serverTtftClamped = false;
        let eppTtftMs = null;
        let eppRenderMs = null;
        let prefillIpcParseMs = null;
        let prefillHttpAsgiMs = null;
        let decodeQueueMs = null;
        let decodePrefillMs = null;
        let nixlPostMs = null;
        let additive = suffix === 'mean';

        if (decompSlice || slbSlice) {
            prefill = nonNegMetric(firstFiniteMetric(
                decompSlice?.prefill_ms,
                decompSlice?.vllm_prefill_ms,
                decompSlice?.prefill_time_ms,
                slbSlice?.prefill_time_ms,
            ));
            queue = nonNegMetric(firstFiniteMetric(
                decompSlice?.queue_ms,
                decompSlice?.vllm_queue_ms,
                decompSlice?.queue_time_ms,
                slbSlice?.queue_time_ms,
            ));
            prefillApiOverhead = nonNegMetric(firstFiniteMetric(
                decompSlice?.prefill_api_overhead_ms,
                slbSlice?.prefill_api_overhead_ms,
            ));
            inClusterRouting = nonNegMetric(firstFiniteMetric(
                decompSlice?.in_cluster_routing_ms,
                slbSlice?.in_cluster_routing_ms,
            ));
            kvTransfer = nonNegMetric(firstFiniteMetric(
                decompSlice?.kv_transfer_ms,
                slbSlice?.kv_transfer_ms,
            ));
            decodeFirstToken = nonNegMetric(firstFiniteMetric(
                decompSlice?.decode_ttft_step_ms,
                slbSlice?.decode_ttft_step_ms,
            ));
            eppProcessing = nonNegMetric(firstFiniteMetric(
                decompSlice?.epp_processing_ms,
                slbSlice?.epp_processing_ms,
            ));
            eppScheduling = nonNegMetric(firstFiniteMetric(
                decompSlice?.epp_scheduling_ms,
                decompSlice?.epp_scheduler_ms,
                slbSlice?.epp_scheduling_ms,
            ));
            const rawEppSrc = decompSlice?.epp_stage_source
                ?? slbSlice?.epp_stage_source
                ?? topEppStageSource
                ?? null;
            eppStageSource = rawEppSrc === 'epp_processing' || rawEppSrc === 'epp_scheduling'
                ? rawEppSrc
                : (eppProcessing !== null ? 'epp_processing' : (eppScheduling !== null ? 'epp_scheduling' : null));
            sliceGatewayMode = decompSlice?.gateway_attribution_mode
                ?? slbSlice?.gateway_attribution_mode
                ?? topGatewayMode
                ?? (decompositionVersion >= 3
                    ? (inClusterRouting !== null ? 'epp_bounded' : 'unbounded_residual')
                    : null);
            const decompHasEng = Boolean(decompSlice && Object.prototype.hasOwnProperty.call(decompSlice, 'engine_overhead_ms'));
            engineOverhead = decodeFirstToken === null
                ? (decompHasEng ? nonNegMetric(decompSlice.engine_overhead_ms) : nonNegMetric(slbSlice?.engine_overhead_ms))
                : null;
            const decompHasGw = Boolean(
                decompSlice && (
                    Object.prototype.hasOwnProperty.call(decompSlice, 'gateway_overhead_ms')
                    || Object.prototype.hasOwnProperty.call(decompSlice, 'overhead_ms')
                    || Object.prototype.hasOwnProperty.call(decompSlice, 'client_gateway_epp_ms')
                ),
            );
            gatewayOverhead = decompHasGw
                ? nonNegMetric(firstFiniteMetric(decompSlice.gateway_overhead_ms, decompSlice.overhead_ms, decompSlice.client_gateway_epp_ms))
                : nonNegMetric(slbSlice?.gateway_overhead_ms);
            clientTtftMs = nonNegMetric(firstFiniteMetric(
                decompSlice?.client_ttft_ms,
                slbSlice?.client_ttft_ms,
                decomp?.[`client_ttft_${suffix}_ms`],
            ));
            ttftUnattributed = nonNegMetric(firstFiniteMetric(
                decompSlice?.ttft_unattributed_ms,
                slbSlice?.ttft_unattributed_ms,
                slbSlice?.source === 'client_fallback' ? firstFiniteMetric(slbSlice?.ttft_stage_ms, slbSlice?.client_ttft_ms) : null,
                source === 'pd_pooled_fallback' ? slbSlice?.ttft_stage_ms : null,
            ));
            eppTtftMs = validEppTtftMetric(firstFiniteMetric(decompSlice?.epp_ttft_ms, slbSlice?.epp_ttft_ms));
            eppRenderMs = nonNegMetric(firstFiniteMetric(decompSlice?.epp_render_ms, slbSlice?.epp_render_ms));
            prefillIpcParseMs = nonNegMetric(firstFiniteMetric(decompSlice?.prefill_ipc_parse_ms, slbSlice?.prefill_ipc_parse_ms));
            prefillHttpAsgiMs = nonNegMetric(firstFiniteMetric(decompSlice?.prefill_http_asgi_ms, slbSlice?.prefill_http_asgi_ms));
            decodeQueueMs = nonNegMetric(firstFiniteMetric(decompSlice?.decode_queue_ms, slbSlice?.decode_queue_ms));
            decodePrefillMs = nonNegMetric(firstFiniteMetric(decompSlice?.decode_prefill_ms, slbSlice?.decode_prefill_ms));
            nixlPostMs = nonNegMetric(firstFiniteMetric(decompSlice?.nixl_post_ms, slbSlice?.nixl_post_ms));
            const rawSkew = toFiniteNumber(decompSlice?.ttft_skew_ms ?? slbSlice?.ttft_skew_ms);
            if (rawSkew !== null && rawSkew < 0) {
                ttftSkewMs = round3(rawSkew);
                serverTtftOverrunMs = round3(Math.abs(ttftSkewMs));
            } else {
                const rawOverrun = nonNegMetric(decompSlice?.server_ttft_overrun_ms ?? slbSlice?.server_ttft_overrun_ms);
                if (rawOverrun !== null && rawOverrun > 0) {
                    serverTtftOverrunMs = rawOverrun;
                    ttftSkewMs = round3(-rawOverrun);
                }
            }
            serverTtftClamped = Boolean(decompSlice?.server_ttft_clamped ?? slbSlice?.server_ttft_clamped ?? false);
            if (typeof decompSlice?.additive === 'boolean') {
                additive = decompSlice.additive;
            } else if (typeof slbSlice?.additive === 'boolean') {
                additive = slbSlice.additive;
            }
        } else if (legacyMeanClientFallback) {
            clientTtftMs = nonNegMetric(firstFiniteMetric(rawDecompSlice.client_ttft_ms, rawDecompSlice.ttft_stage_ms));
            ttftUnattributed = nonNegMetric(firstFiniteMetric(
                rawDecompSlice.ttft_unattributed_ms,
                rawDecompSlice.client_ttft_ms,
                rawDecompSlice.ttft_stage_ms,
            ));
        } else {
            prefill = nonNegMetric(decomp[`vllm_prefill_${suffix}_ms`]);
            queue = nonNegMetric(decomp[`vllm_queue_${suffix}_ms`]);
            kvTransfer = nonNegMetric(decomp[`kv_transfer_${suffix}_ms`]);
            eppScheduling = nonNegMetric(decomp[`epp_scheduler_${suffix}_ms`]);
            eppStageSource = eppScheduling !== null ? 'epp_scheduling' : null;
            engineOverhead = nonNegMetric(decomp[`engine_overhead_${suffix}_ms`]);
            const flatOverhead = nonNegMetric(decomp[`overhead_${suffix}_ms`]);
            gatewayOverhead = (flatOverhead !== null && eppScheduling !== null)
                ? round3(Math.max(0, flatOverhead - eppScheduling))
                : flatOverhead;
            ttftUnattributed = nonNegMetric(decomp[`ttft_unattributed_${suffix}_ms`]);
            clientTtftMs = nonNegMetric(decomp[`client_ttft_${suffix}_ms`]);
        }

        const isClientOnlySlice = (decompSlice?.source === 'client_fallback' || slbSlice?.source === 'client_fallback' || legacyMeanClientFallback)
            && source !== 'pd_pooled_fallback';
        const clientUnattributed = (source !== 'pd_pooled_fallback'
            && prefill === null
            && queue === null
            && prefillApiOverhead === null
            && inClusterRouting === null
            && kvTransfer === null
            && decodeFirstToken === null
            && engineOverhead === null
            && gatewayOverhead === null)
            || isClientOnlySlice
            ? ttftUnattributed
            : null;
        const sliceNote = (typeof decompSlice?.slice_note === 'string' && decompSlice.slice_note.trim())
            ? decompSlice.slice_note.trim()
            : ((typeof slbSlice?.slice_note === 'string' && slbSlice.slice_note.trim())
                ? slbSlice.slice_note.trim()
                : null);

        const activeEppMs = eppStageSource === 'epp_processing' ? eppProcessing : eppScheduling;
        const stageParts = source === 'pd_pooled_fallback'
            ? [activeEppMs, kvTransfer, ttftUnattributed]
            : [activeEppMs, queue, prefill, prefillApiOverhead, inClusterRouting, kvTransfer, decodeFirstToken, engineOverhead, gatewayOverhead];
        const finiteParts = stageParts.filter((v) => v !== null);
        const stageSumMs = finiteParts.length > 0
            ? round3(finiteParts.reduce((sum, v) => sum + v, 0))
            : null;

        return {
            key: suffix,
            stat: suffix === 'mean' ? 'Mean' : suffix.toUpperCase(),
            epp_stage_source: eppStageSource,
            gateway_attribution_mode: sliceGatewayMode,
            epp_processing_ms: eppProcessing,
            epp_scheduling_ms: eppScheduling,
            queue_ms: queue,
            prefill_ms: prefill,
            prefill_api_overhead_ms: prefillApiOverhead,
            in_cluster_routing_ms: inClusterRouting,
            kv_transfer_ms: kvTransfer,
            decode_ttft_step_ms: decodeFirstToken,
            engine_overhead_ms: engineOverhead,
            gateway_overhead_ms: gatewayOverhead,
            ttft_unattributed_ms: ttftUnattributed,
            client_unattributed_ms: clientUnattributed,
            client_ttft_ms: clientTtftMs,
            epp_ttft_ms: eppTtftMs,
            epp_render_ms: eppRenderMs,
            prefill_ipc_parse_ms: prefillIpcParseMs,
            prefill_http_asgi_ms: prefillHttpAsgiMs,
            decode_queue_ms: decodeQueueMs,
            decode_prefill_ms: decodePrefillMs,
            nixl_post_ms: nixlPostMs,
            stage_sum_ms: stageSumMs,
            ttft_skew_ms: ttftSkewMs,
            server_ttft_overrun_ms: serverTtftOverrunMs,
            server_ttft_clamped: serverTtftClamped,
            additive,
            caveat: decompSlice?.caveat ?? slbSlice?.caveat ?? null,
            slice_note: sliceNote,
        };
    };

    const hasServerStages = (s) => {
        if (!s) return false;
        if (source === 'pd_pooled_fallback') {
            return (s.ttft_unattributed_ms ?? 0) > 0 || (s.kv_transfer_ms ?? 0) > 0 || (s.epp_processing_ms ?? 0) > 0 || (s.epp_scheduling_ms ?? 0) > 0;
        }
        if (isFiniteMetricValue(s.client_unattributed_ms) && !isFiniteMetricValue(s.prefill_ms) && !isFiniteMetricValue(s.queue_ms) && !isFiniteMetricValue(s.decode_ttft_step_ms)) {
            return false;
        }
        return [
            s.epp_processing_ms,
            s.epp_scheduling_ms,
            s.queue_ms,
            s.prefill_ms,
            s.prefill_api_overhead_ms,
            s.in_cluster_routing_ms,
            s.kv_transfer_ms,
            s.decode_ttft_step_ms,
            s.engine_overhead_ms,
            s.gateway_overhead_ms,
        ].some((v) => isFiniteMetricValue(v) && v >= 0) && (s.stage_sum_ms ?? 0) > 0;
    };

    const meanCandidate = extractSlice('mean');
    let selectedRow = null;
    let isAdditiveMean = false;
    let isLegacyReadOnly = false;
    let legacyFallbackNotice = null;

    if (meanCandidate && hasServerStages(meanCandidate)) {
        selectedRow = meanCandidate;
        isAdditiveMean = true;
    } else {
        for (const fallbackStat of ['p50', 'p90', 'p99']) {
            const candidate = extractSlice(fallbackStat);
            if (candidate && hasServerStages(candidate)) {
                selectedRow = candidate;
                isAdditiveMean = false;
                isLegacyReadOnly = true;
                legacyFallbackNotice = `Legacy run without server Mean histograms; showing persisted non-additive ${candidate.stat} stage estimates.`;
                break;
            }
        }
    }

    if (!selectedRow && !useStageAsFallback && hasDecomp && (decomp.prefill_ms != null || decomp.queue_ms != null || decomp.overhead_ms != null)) {
        const prefillMs = nonNegMetric(decomp.prefill_ms);
        const queueMs = nonNegMetric(decomp.queue_ms);
        const kvXferMs = nonNegMetric(decomp.kv_transfer_ms);
        const gwMs = nonNegMetric(decomp.overhead_ms);
        const parts = [queueMs, prefillMs, kvXferMs, gwMs].filter((v) => v !== null);
        if (parts.length > 0 && parts.reduce((a, b) => a + b, 0) > 0) {
            selectedRow = {
                key: 'ttft',
                stat: 'TTFT',
                epp_stage_source: null,
                gateway_attribution_mode: null,
                epp_processing_ms: null,
                epp_scheduling_ms: null,
                queue_ms: queueMs,
                prefill_ms: prefillMs,
                prefill_api_overhead_ms: null,
                in_cluster_routing_ms: null,
                kv_transfer_ms: kvXferMs,
                decode_ttft_step_ms: null,
                engine_overhead_ms: null,
                gateway_overhead_ms: gwMs,
                ttft_unattributed_ms: null,
                client_unattributed_ms: null,
                client_ttft_ms: null,
                stage_sum_ms: round3(parts.reduce((a, b) => a + b, 0)),
                ttft_skew_ms: null,
                server_ttft_overrun_ms: null,
                server_ttft_clamped: false,
                additive: false,
                caveat: null,
                slice_note: null,
            };
            isAdditiveMean = false;
            isLegacyReadOnly = true;
            legacyFallbackNotice = 'Legacy run without server Mean histograms; showing persisted non-additive TTFT stage estimates.';
        }
    }

    const finalRows = selectedRow ? [selectedRow] : [];
    const eppStageSource = selectedRow?.epp_stage_source
        ?? topEppStageSource
        ?? (isFiniteMetricValue(selectedRow?.epp_processing_ms) ? 'epp_processing' : (isFiniteMetricValue(selectedRow?.epp_scheduling_ms) ? 'epp_scheduling' : null));
    const gatewayAttributionMode = selectedRow?.gateway_attribution_mode
        ?? topGatewayMode
        ?? (decompositionVersion >= 3
            ? (isFiniteMetricValue(selectedRow?.in_cluster_routing_ms) ? 'epp_bounded' : 'unbounded_residual')
            : null);
    const hasKvTransfer = finalRows.some((r) => isFiniteMetricValue(r.kv_transfer_ms) && r.kv_transfer_ms > 0);
    const hasEppBar = finalRows.some((r) => (
        eppStageSource === 'epp_processing'
            ? (isFiniteMetricValue(r.epp_processing_ms) && r.epp_processing_ms > 0)
            : (isFiniteMetricValue(r.epp_scheduling_ms) && r.epp_scheduling_ms > 0)
    ));
    const hasDecodeFirstToken = finalRows.some((r) => isFiniteMetricValue(r.decode_ttft_step_ms));
    const hasLegacyResidual = finalRows.some((r) => !isFiniteMetricValue(r.decode_ttft_step_ms) && isFiniteMetricValue(r.engine_overhead_ms) && r.engine_overhead_ms > 0);
    const isRoleSeparatedPd = Boolean(
        decomp?.is_role_separated_pd
        ?? slb?.is_role_separated_pd
        ?? stageView?.isRoleSeparatedPd
        ?? (hasDecodeFirstToken || Boolean(roleBreakdown?.prefill || roleBreakdown?.decode)),
    );

    const activeEppBarDef = eppStageSource === 'epp_processing'
        ? { key: 'epp_processing_ms', label: 'EPP Processing', colorIndex: 3, opacity: TTFT_BAR_OPACITY_BY_KEY.epp_processing_ms }
        : { key: 'epp_scheduling_ms', label: 'EPP Scheduling', colorIndex: 3, opacity: TTFT_BAR_OPACITY_BY_KEY.epp_scheduling_ms };
    const gatewayLabel = resolveGatewayAttributionLabel(gatewayAttributionMode);

    const candidateBarDefs = source === 'pd_pooled_fallback'
        ? [
            activeEppBarDef,
            { key: 'kv_transfer_ms', label: 'KV Transfer (NIXL)', colorIndex: 4, opacity: TTFT_BAR_OPACITY_BY_KEY.kv_transfer_ms },
            { key: 'ttft_unattributed_ms', label: 'P/D Engine & Gateway TTFT', colorIndex: 0, opacity: TTFT_BAR_OPACITY_BY_KEY.ttft_unattributed_ms },
        ]
        : [
            activeEppBarDef,
            { key: 'queue_ms', label: isRoleSeparatedPd ? 'Prefill Queue' : 'Queue Wait', colorIndex: 2, opacity: TTFT_BAR_OPACITY_BY_KEY.queue_ms },
            { key: 'prefill_ms', label: 'Prefill Execution', colorIndex: 0, opacity: TTFT_BAR_OPACITY_BY_KEY.prefill_ms },
            {
                key: 'prefill_api_overhead_ms',
                label: isRoleSeparatedPd ? 'Prefill API & HTTP Overhead' : 'Engine API & Tokenization',
                colorIndex: 3,
                opacity: TTFT_BAR_OPACITY_BY_KEY.prefill_api_overhead_ms,
            },
            ...(gatewayAttributionMode === 'epp_bounded'
                ? [{
                    key: 'in_cluster_routing_ms',
                    label: isRoleSeparatedPd ? 'In-Cluster P/D Routing & Sidecar' : 'In-Cluster Routing',
                    colorIndex: 4,
                    opacity: TTFT_BAR_OPACITY_BY_KEY.in_cluster_routing_ms,
                }]
                : []),
            { key: 'kv_transfer_ms', label: 'KV Transfer (NIXL)', colorIndex: 5, opacity: TTFT_BAR_OPACITY_BY_KEY.kv_transfer_ms },
            { key: 'decode_ttft_step_ms', label: 'Decode First-Token', colorIndex: 6, opacity: TTFT_BAR_OPACITY_BY_KEY.decode_ttft_step_ms },
            ...(hasLegacyResidual ? [{ key: 'engine_overhead_ms', label: 'Legacy Server Residual', colorIndex: 5, opacity: TTFT_BAR_OPACITY_BY_KEY.engine_overhead_ms }] : []),
            { key: 'gateway_overhead_ms', label: gatewayLabel, colorIndex: 7, opacity: TTFT_BAR_OPACITY_BY_KEY.gateway_overhead_ms },
        ];
    const nonZeroBarDefs = candidateBarDefs.filter((def) =>
        finalRows.some((r) => isFiniteMetricValue(r[def.key]) && r[def.key] > 0),
    );
    const barDefs = nonZeroBarDefs.length
        ? nonZeroBarDefs
        : candidateBarDefs.filter((def) => finalRows.some((r) => isFiniteMetricValue(r[def.key])));

    const marginalQuantiles = buildMarginalQuantiles({
        decomp,
        stageView,
        roleBreakdown,
        isRoleSeparatedPd,
        pdOffloadRatio,
        source,
        eppStageSource,
    });

    const caveat = (useStageAsFallback ? stageView?.caveat : (decomp?.caveat ?? stageView?.caveat))
        ?? finalRows.find((r) => r.caveat)?.caveat
        ?? null;

    return {
        rows: finalRows,
        meanRow: finalRows[0] ?? null,
        marginalQuantiles,
        source,
        decompositionVersion,
        gatewayAttributionMode,
        eppStageSource,
        windowAlignment,
        isRoleSeparatedPd,
        pdOffloadRatio,
        isAdditiveMean,
        isLegacyReadOnly,
        legacyFallbackNotice,
        hasLegacyResidual,
        caveat,
        hasKvTransfer,
        hasEppBar,
        hasDecodeFirstToken,
        barDefs,
    };
}

const NIXL_STATUS_LABELS = {
    healthy: 'Healthy',
    underutilized: 'Underutilized',
    slow_path_suspected: 'Slow Transport Suspected',
    bandwidth_saturated: 'Bandwidth Saturated',
    backpressure_or_errors: 'Backpressure / Errors',
    unavailable: 'Unavailable',
};

const NIXL_SERIES_KEYS = [
    'nixl_transfer_bytes_per_second',
    'nixl_transfer_rate_rps',
    'nixl_transfer_latency_mean_ms',
    'nixl_transfer_latency_p50_ms',
    'nixl_transfer_latency_p90_ms',
    'nixl_transfer_latency_p95_ms',
    'nixl_transfer_latency_p99_ms',
    'nixl_failed_transfer_rate_rps',
    'nixl_failed_notification_rate_rps',
    'nixl_expired_request_rate_rps',
];

function round2(val) {
    return Math.round(val * 100) / 100;
}

function nixlStatusMeta(status, severity = 'info') {
    const key = String(status || 'unavailable').toLowerCase();
    const label = NIXL_STATUS_LABELS[key] || displayName(key);
    let tone = 'neutral';
    if (key === 'healthy') tone = 'success';
    else if (key === 'underutilized' || key === 'unavailable') tone = 'neutral';
    else if (severity === 'critical') tone = 'danger';
    else tone = 'warning';
    return { label, tone };
}

function nixlSummaryStat(summaryObj, key, stat = 'mean') {
    if (!summaryObj || typeof summaryObj !== 'object') return null;
    const raw = summaryObj[key];
    const scalar = toFiniteNumber(raw);
    if (scalar !== null) return scalar;
    if (raw && typeof raw === 'object') {
        const candidates = stat === 'mean'
            ? ['mean', 'avg']
            : (stat === 'p50' ? ['p50', 'median', 'mean'] : [stat]);
        for (const candidate of candidates) {
            const val = toFiniteNumber(raw[candidate]);
            if (val !== null) return val;
        }
    }
    return null;
}

function isDisaggregatedNixlTopology(serverTelemetry, runManifest, forensics) {
    const mode = String(
        serverTelemetry?.topology_mode
        || serverTelemetry?.topology?.mode
        || runManifest?.target?.topology_mode
        || '',
    ).trim().toLowerCase();
    if (mode === 'disaggregated') return true;
    const perPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    if (perPod.some((p) => !isBenchmarkRunnerPod(p) && effectivePodRole(p) === 'prefill')) return true;
    const skewPods = Array.isArray(forensics?.pod_skew?.pods) ? forensics.pod_skew.pods : [];
    return skewPods.some((p) => String(p?.role || '').trim().toLowerCase() === 'prefill');
}

function hasAnyNixlTelemetry(serverTelemetry, rawSeries, srvSummary) {
    if (rawSeries.some((pt) => pt && typeof pt === 'object' && NIXL_SERIES_KEYS.some((k) => toFiniteNumber(pt[k]) !== null))) {
        return true;
    }
    const extraSummaryKeys = [
        ...NIXL_SERIES_KEYS,
        'nixl_num_failed_transfers',
        'nixl_failed_transfers_total',
        'nixl_failed_notifications_total',
        'nixl_expired_requests_total',
    ];
    if (extraSummaryKeys.some((k) => nixlSummaryStat(srvSummary, k, 'mean') !== null || nixlSummaryStat(srvSummary, k, 'max') !== null)) {
        return true;
    }
    const perPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    return perPod.some(
        (pod) => !isBenchmarkRunnerPod(pod)
            && effectivePodRole(pod) !== 'epp'
            && meanMetric(pod, 'nixl_transfer_bytes_per_second') !== null,
    );
}

function integrateNixlRate(points, key, stepSeconds, fallbackRate, windowDurationSec, summaryTotal) {
    const finitePts = points.filter((p) => p[key] !== null && p[key] !== undefined);
    if (finitePts.length > 0) {
        let sumRate = 0;
        let total = 0;
        for (let i = 0; i < finitePts.length; i += 1) {
            const rate = Math.max(0, finitePts[i][key]);
            sumRate += rate;
            const dt = i === 0
                ? stepSeconds
                : Math.max(0, Math.min(2 * stepSeconds, finitePts[i].t - finitePts[i - 1].t));
            total += rate * dt;
        }
        return {
            meanRate: round3(sumRate / finitePts.length),
            total: round3(total),
        };
    }
    const cleanFallbackRate = fallbackRate !== null ? Math.max(0, fallbackRate) : null;
    if (cleanFallbackRate !== null && windowDurationSec !== null && windowDurationSec > 0) {
        return {
            meanRate: round3(cleanFallbackRate),
            total: round3(cleanFallbackRate * windowDurationSec),
        };
    }
    if (summaryTotal !== null) {
        return {
            meanRate: cleanFallbackRate !== null ? round3(cleanFallbackRate) : null,
            total: round3(Math.max(0, summaryTotal)),
        };
    }
    return {
        meanRate: cleanFallbackRate !== null ? round3(cleanFallbackRate) : null,
        total: null,
    };
}

function buildNixlPerPod(serverTelemetry) {
    const rawPerPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    const extracted = [];
    for (const pod of rawPerPod) {
        if (!pod || typeof pod !== 'object') continue;
        if (isBenchmarkRunnerPod(pod)) continue;
        const role = effectivePodRole(pod);
        if (role === 'epp') continue;
        const meanBps = meanMetric(pod, 'nixl_transfer_bytes_per_second');
        if (meanBps === null) continue;
        const maxBps = firstFiniteMetric(
            nixlSummaryStat(pod, 'nixl_transfer_bytes_per_second', 'max'),
            meanBps,
        );
        extracted.push({
            pod: pod.pod || pod.name || 'unknown',
            role: role || 'worker',
            node: pod.node || null,
            mean_gbps: round3((Math.max(0, meanBps) * 8) / 1e9),
            peak_gbps: round3((Math.max(0, maxBps ?? meanBps) * 8) / 1e9),
            transfer_rate_rps: nonNegMetric(meanMetric(pod, 'nixl_transfer_rate_rps')),
            latency_mean_ms: nonNegMetric(meanMetric(pod, 'nixl_transfer_latency_mean_ms')),
            failed_transfer_rate_rps: nonNegMetric(meanMetric(pod, 'nixl_failed_transfer_rate_rps')),
            expired_request_rate_rps: nonNegMetric(meanMetric(pod, 'nixl_expired_request_rate_rps')),
            share_pct: 0,
        });
    }
    if (!extracted.length) {
        return {
            available: false,
            skew_ratio: null,
            hotspot_pod: null,
            skew_scope: null,
            pods: [],
            reason: 'Per-pod NIXL metrics were not collected for this run.',
        };
    }
    extracted.sort((a, b) => b.mean_gbps - a.mean_gbps || String(a.pod).localeCompare(String(b.pod)));
    const totalMean = extracted.reduce((acc, p) => acc + p.mean_gbps, 0);
    for (const p of extracted) {
        p.share_pct = totalMean > 0 ? round1((p.mean_gbps / totalMean) * 100) : 0;
    }
    const activePods = extracted.filter((p) => p.mean_gbps > 0);
    const decodeActive = activePods.filter((p) => p.role === 'decode');
    const prefillActive = activePods.filter((p) => p.role === 'prefill');
    let skewScope = null;
    let skewCandidates = [];
    if (decodeActive.length >= 2 || prefillActive.length >= 2) {
        if (decodeActive.length >= prefillActive.length) {
            skewScope = 'decode';
            skewCandidates = decodeActive;
        } else {
            skewScope = 'prefill';
            skewCandidates = prefillActive;
        }
    } else if (activePods.length >= 2) {
        skewScope = 'all';
        skewCandidates = activePods;
    }
    let skewRatio = null;
    if (skewCandidates.length >= 2) {
        const vals = skewCandidates.map((p) => p.mean_gbps);
        const minVal = Math.min(...vals);
        const maxVal = Math.max(...vals);
        if (minVal > 0) skewRatio = round2(maxVal / minVal);
    }
    return {
        available: true,
        skew_ratio: skewRatio,
        hotspot_pod: extracted[0]?.pod ?? null,
        skew_scope: skewScope,
        pods: extracted,
        reason: null,
    };
}

function buildNixlCouplingBuckets(steadyPoints, fullPoints) {
    const pickLat = (pt) => pt.latency_p50_ms ?? pt.latency_mean_ms ?? pt.latency_p99_ms;
    const steadyActive = steadyPoints.filter((pt) => pt.agg_bw_gbps !== null && pt.agg_bw_gbps > 0 && pickLat(pt) !== null);
    const base = steadyActive.length >= 3
        ? steadyActive
        : fullPoints.filter((pt) => pt.agg_bw_gbps !== null && pt.agg_bw_gbps > 0 && pickLat(pt) !== null);
    if (!base.length) {
        return { couplingBuckets: [], bwLatencySlopeRatio: null };
    }
    const summarizeBucket = (pts, index, bwMin, bwMax) => {
        const bwVals = pts.map((p) => p.agg_bw_gbps);
        const p50Vals = pts.map((p) => p.latency_p50_ms).filter((v) => v !== null);
        const meanVals = pts.map((p) => p.latency_mean_ms).filter((v) => v !== null);
        const p99Vals = pts.map((p) => p.latency_p99_ms).filter((v) => v !== null);
        const rpsVals = pts.map((p) => p.transfer_rate_rps).filter((v) => v !== null);
        let effBw = null;
        let sumBps = 0;
        let sumConc = 0;
        for (const p of pts) {
            if (p._rawBps > 0 && p._rps !== null && p._rps >= 0.01 && p._effLatMs !== null && p._effLatMs >= 0.05) {
                sumBps += p._rawBps;
                sumConc += p._rps * (p._effLatMs / 1000);
            }
        }
        if (sumConc > 0) effBw = round3(((sumBps / sumConc) * 8) / 1e9);
        const meanArr = (arr) => (arr.length ? round3(arr.reduce((s, v) => s + v, 0) / arr.length) : null);
        return {
            bucket_index: index,
            label: `${round1(bwMin)}–${round1(bwMax)} Gb/s`,
            bw_min_gbps: round3(bwMin),
            bw_max_gbps: round3(bwMax),
            bw_mid_gbps: round3((bwMin + bwMax) / 2),
            bw_mean_gbps: meanArr(bwVals),
            sample_count: pts.length,
            latency_p50_ms: meanArr(p50Vals),
            latency_mean_ms: meanArr(meanVals),
            latency_p99_ms: meanArr(p99Vals),
            effective_bw_gbps: effBw,
            transfer_rate_rps: meanArr(rpsVals),
        };
    };

    const minBw = Math.min(...base.map((p) => p.agg_bw_gbps));
    const maxBw = Math.max(...base.map((p) => p.agg_bw_gbps));
    const buckets = [];
    if (base.length >= 4 && maxBw > minBw * 1.05) {
        const k = base.length >= 12 ? 6 : Math.min(4, base.length);
        const width = (maxBw - minBw) / k;
        const grouped = Array.from({ length: k }, () => []);
        for (const pt of base) {
            const idx = Math.min(k - 1, Math.max(0, Math.floor((pt.agg_bw_gbps - minBw) / width)));
            grouped[idx].push(pt);
        }
        let outIdx = 0;
        for (let i = 0; i < k; i += 1) {
            if (!grouped[i].length) continue;
            buckets.push(summarizeBucket(grouped[i], outIdx, minBw + i * width, minBw + (i + 1) * width));
            outIdx += 1;
        }
    } else {
        buckets.push(summarizeBucket(base, 0, minBw, maxBw));
    }

    let slopeRatio = null;
    if (buckets.length >= 3) {
        const key = ['latency_p99_ms', 'latency_p50_ms', 'latency_mean_ms'].find(
            (k) => buckets.filter((b) => b[k] !== null).length >= 3,
        );
        if (key) {
            const latVals = buckets.map((b) => b[key]).filter((v) => v !== null);
            const lowest = latVals[0];
            const highest = latVals[latVals.length - 1];
            if (lowest >= 0.1) slopeRatio = round2(highest / lowest);
        }
    }
    return { couplingBuckets: buckets, bwLatencySlopeRatio: slopeRatio };
}

function buildNixlTransportSignal(serverTelemetry, srvSummary, activePoints, summary) {
    const rawPerPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    const enginePods = rawPerPod.filter(
        (pod) => pod && typeof pod === 'object' && !isBenchmarkRunnerPod(pod) && effectivePodRole(pod) !== 'epp',
    );
    let engineTxSum = 0;
    let engineTxCount = 0;
    let engineRxSum = 0;
    let engineRxCount = 0;
    for (const pod of enginePods) {
        const tx = meanMetric(pod, 'network_transmit_bytes_per_second');
        const rx = meanMetric(pod, 'network_receive_bytes_per_second');
        if (tx !== null) {
            engineTxSum += Math.max(0, tx);
            engineTxCount += 1;
        }
        if (rx !== null) {
            engineRxSum += Math.max(0, rx);
            engineRxCount += 1;
        }
    }

    let scope = 'unavailable';
    let txMeanBps = null;
    let rxMeanBps = null;
    let dirMeanBps = null;
    if (engineTxCount > 0 || engineRxCount > 0) {
        scope = 'engine_pods';
        txMeanBps = engineTxCount > 0 ? engineTxSum : null;
        rxMeanBps = engineRxCount > 0 ? engineRxSum : null;
        dirMeanBps = (txMeanBps !== null && rxMeanBps !== null)
            ? Math.max(txMeanBps, rxMeanBps)
            : (txMeanBps ?? rxMeanBps);
    } else {
        const netPoints = activePoints.filter((p) => p._rawBps !== null && p._rawBps >= 1e6 && p._dirBps !== null);
        if (netPoints.length > 0) {
            scope = 'namespace_aggregate';
            const txPts = netPoints.map((p) => p._txBps).filter((v) => v !== null);
            const rxPts = netPoints.map((p) => p._rxBps).filter((v) => v !== null);
            txMeanBps = txPts.length ? txPts.reduce((s, v) => s + v, 0) / txPts.length : null;
            rxMeanBps = rxPts.length ? rxPts.reduce((s, v) => s + v, 0) / rxPts.length : null;
            dirMeanBps = netPoints.reduce((s, p) => s + p._dirBps, 0) / netPoints.length;
        } else {
            const sumTx = nonNegMetric(firstFiniteMetric(
                nixlSummaryStat(srvSummary, 'network_transmit_bytes_per_second', 'mean'),
                nixlSummaryStat(srvSummary, 'host_network_transmit_bytes_per_second', 'mean'),
            ));
            const sumRx = nonNegMetric(firstFiniteMetric(
                nixlSummaryStat(srvSummary, 'network_receive_bytes_per_second', 'mean'),
                nixlSummaryStat(srvSummary, 'host_network_receive_bytes_per_second', 'mean'),
            ));
            if (sumTx !== null || sumRx !== null) {
                scope = 'namespace_aggregate';
                txMeanBps = sumTx;
                rxMeanBps = sumRx;
                dirMeanBps = (sumTx !== null && sumRx !== null) ? Math.max(sumTx, sumRx) : (sumTx ?? sumRx);
            }
        }
    }

    const activeNixlPts = activePoints.filter((p) => p._rawBps !== null && p._rawBps >= 1e6);
    const nixlMeanBps = activeNixlPts.length > 0
        ? activeNixlPts.reduce((s, p) => s + p._rawBps, 0) / activeNixlPts.length
        : (summary.agg_bw_mean_gbps !== null ? (summary.agg_bw_mean_gbps * 1e9) / 8 : null);
    const ratio = (nixlMeanBps !== null && nixlMeanBps >= 1e6 && dirMeanBps !== null)
        ? round3(dirMeanBps / nixlMeanBps)
        : null;

    let classification = 'unavailable';
    if (nixlMeanBps !== null && nixlMeanBps >= 1e6 && dirMeanBps !== null && ratio !== null) {
        const effBw = summary.effective_bw_gbps;
        const avgPayload = summary.avg_payload_mb;
        const latMean = summary.latency_mean_ms;
        if (nixlMeanBps >= 50e6 && ratio < 0.35) {
            classification = 'kernel_bypass_confirmed';
        } else if (
            nixlMeanBps >= 50e6
            && ratio >= 0.80
            && effBw !== null
            && effBw < 20.0
            && (avgPayload === null || avgPayload >= 8.0 || (latMean !== null && latMean >= 10.0))
        ) {
            classification = 'tcp_fallback_suspected';
        } else {
            classification = 'inconclusive';
        }
    }

    return {
        classification,
        scope,
        nixl_mean_gbps: nixlMeanBps !== null ? round3((nixlMeanBps * 8) / 1e9) : null,
        container_tx_mean_gbps: txMeanBps !== null ? round3((txMeanBps * 8) / 1e9) : null,
        container_rx_mean_gbps: rxMeanBps !== null ? round3((rxMeanBps * 8) / 1e9) : null,
        container_dir_mean_gbps: dirMeanBps !== null ? round3((dirMeanBps * 8) / 1e9) : null,
        kernel_net_to_nixl_ratio: ratio,
        basis: 'Single-direction container kernel network max(TX, RX) vs NIXL transfer bytes/s',
    };
}

/**
 * Compute effective single-transfer bandwidth retention ratio from coupling buckets.
 * Compares high-load effective bandwidth against low-load reference to distinguish
 * interconnect saturation (effective BW degrades) from variable payload scaling.
 */
function computeNixlEffBwRetentionRatio(couplingBuckets) {
    const effBuckets = (Array.isArray(couplingBuckets) ? couplingBuckets : [])
        .map((b) => {
            if (!b || typeof b !== 'object') return null;
            const eff = toFiniteNumber(b.effective_bw_gbps);
            if (eff === null || eff <= 0) return null;
            const rawWeight = toFiniteNumber(b.sample_count);
            const weight = rawWeight !== null && rawWeight > 0 ? rawWeight : 1;
            return { eff, weight };
        })
        .filter(Boolean);
    if (effBuckets.length < 2) return null;

    const totalN = effBuckets.reduce((sum, b) => sum + b.weight, 0);
    const poolTopOutlier = effBuckets.length >= 3
        && effBuckets[effBuckets.length - 1].weight < 2
        && totalN >= 8;
    const highBuckets = poolTopOutlier ? effBuckets.slice(-2) : effBuckets.slice(-1);
    const lowBuckets = poolTopOutlier ? effBuckets.slice(0, -2) : effBuckets.slice(0, -1);

    const wmean = (arr) => {
        const wSum = arr.reduce((sum, b) => sum + b.weight, 0);
        return wSum > 0 ? arr.reduce((sum, b) => sum + (b.eff * b.weight), 0) / wSum : null;
    };
    const effHigh = wmean(highBuckets);
    const lowWmean = wmean(lowBuckets);
    const firstLow = (totalN >= 8 ? lowBuckets.find((b) => b.weight >= 2) : null) ?? lowBuckets[0];
    const effRef = (lowWmean !== null && firstLow) ? Math.max(lowWmean, firstLow.eff) : null;
    if (effHigh === null || effRef === null || effRef <= 0) return null;
    return round3(effHigh / effRef);
}

/**
 * Return the maximum per-pod peak (or mean fallback) NIXL bandwidth in Gb/s.
 */
function computeNixlPerPodMaxPeakGbps(perPod) {
    const pods = Array.isArray(perPod?.pods) ? perPod.pods : [];
    const peaks = pods
        .map((p) => toFiniteNumber(p?.peak_gbps ?? p?.mean_gbps))
        .filter((v) => v !== null);
    return peaks.length ? Math.max(...peaks) : null;
}

/**
 * Normalize aggregate NIXL load and concurrency by the hottest active node when
 * multi-node per-pod telemetry is present, preventing multi-node false positives.
 */
function computeNixlNodeLoadMetrics(summary, perPod) {
    const aggP95 = toFiniteNumber(summary?.agg_bw_p95_gbps);
    const aggMax = toFiniteNumber(summary?.agg_bw_max_gbps);
    const effBw = toFiniteNumber(summary?.effective_bw_gbps);
    const conc = toFiniteNumber(summary?.concurrent_transfers_mean);

    const nodePeaks = new Map();
    const nodeMeans = new Map();
    const pods = Array.isArray(perPod?.pods) ? perPod.pods : [];
    for (const p of pods) {
        if (!p || typeof p !== 'object') continue;
        const meanGbps = toFiniteNumber(p.mean_gbps);
        const peakGbps = toFiniteNumber(p.peak_gbps);
        const isActive = (meanGbps !== null && meanGbps > 0) || (peakGbps !== null && peakGbps > 0);
        if (!isActive) continue;
        const node = typeof p.node === 'string' ? p.node.trim() : '';
        if (!node) continue;
        const podPeak = peakGbps ?? meanGbps ?? 0;
        const podMean = meanGbps ?? 0;
        nodePeaks.set(node, (nodePeaks.get(node) ?? 0) + podPeak);
        nodeMeans.set(node, (nodeMeans.get(node) ?? 0) + podMean);
    }

    const peakValues = Array.from(nodePeaks.values());
    const maxNodePeak = peakValues.length ? Math.max(...peakValues) : 0;

    let peakLoad = aggMax;
    let p95Load = aggP95 ?? aggMax;
    let effConc = conc;
    if (nodePeaks.size >= 2 && maxNodePeak > 0) {
        peakLoad = maxNodePeak;
        p95Load = (aggMax !== null && aggMax > 0 && aggP95 !== null)
            ? peakLoad * (aggP95 / aggMax)
            : peakLoad;
        const meanValues = Array.from(nodeMeans.values());
        const totalPodMean = meanValues.reduce((sum, v) => sum + v, 0);
        const maxNodeMean = meanValues.length ? Math.max(...meanValues) : 0;
        if (conc !== null) {
            effConc = totalPodMean > 0
                ? conc * (maxNodeMean / totalPodMean)
                : conc / nodePeaks.size;
        }
    }

    let peakEffRatio = null;
    let p95EffRatio = null;
    if (effBw !== null && effBw > 0) {
        if (peakLoad !== null) peakEffRatio = peakLoad / effBw;
        if (p95Load !== null) p95EffRatio = p95Load / effBw;
    }

    return { peakEffRatio, p95EffRatio, effConc };
}

/**
 * Evaluate unified NIXL interconnect bandwidth saturation with 100% parity with backend forensics.
 */
function evaluateNixlSaturation({ summary, couplingBuckets, perPod, hasSeries, activeSampleCount }) {
    const kvShare = toFiniteNumber(summary?.kv_transfer_share_ttft_pct);
    const latP99 = toFiniteNumber(summary?.latency_p99_ms);
    const tailAmp = toFiniteNumber(summary?.tail_amplification);
    const slope = toFiniteNumber(summary?.bw_latency_slope_ratio);
    const aggP95 = toFiniteNumber(summary?.agg_bw_p95_gbps);
    const aggMax = toFiniteNumber(summary?.agg_bw_max_gbps);
    const effBw = toFiniteNumber(summary?.effective_bw_gbps);

    const effBwRetentionRatio = computeNixlEffBwRetentionRatio(couplingBuckets);
    const { peakEffRatio, p95EffRatio, effConc } = computeNixlNodeLoadMetrics(summary, perPod);

    const sampleCount = toFiniteNumber(activeSampleCount) ?? 0;
    const hasMultiSamples = (sampleCount >= 2)
        || (!hasSeries && aggP95 !== null && aggMax !== null && aggMax > 0);
    const hasPlateau = hasMultiSamples
        && aggMax !== null
        && aggMax > 0
        && aggP95 !== null
        && (aggP95 / aggMax) >= 0.90;

    const hasLatencyImpact = (kvShare !== null && kvShare >= 20.0) || (latP99 !== null && latP99 >= 50.0);

    // Mode 1: Effective BW degrades under higher load
    const effBwDegraded = effBwRetentionRatio !== null && (
        (
            effBwRetentionRatio <= 0.75
            && ((peakEffRatio !== null && peakEffRatio >= 0.35) || (effConc !== null && effConc >= 0.25))
        )
        || (
            effBwRetentionRatio <= 0.85
            && ((peakEffRatio !== null && peakEffRatio >= 0.85) || (effConc !== null && effConc >= 0.75))
            && ((slope !== null && slope >= 1.8) || (tailAmp !== null && tailAmp >= 2.5))
        )
    );

    // Mode 2a: Sustained wire-ceiling plateau with high overlap (no eff_bw climb contradiction)
    const sustainedPlateauContention = (
        effBw !== null && effBw > 0
        && hasPlateau
        && (
            (p95EffRatio !== null && p95EffRatio >= 0.75)
            || (peakEffRatio !== null && peakEffRatio >= 0.85)
            || (effConc !== null && effConc >= 0.75)
        )
        && (effBwRetentionRatio === null || effBwRetentionRatio <= 1.05)
        && (
            (
                kvShare !== null && kvShare >= 20.0
                && (
                    (latP99 !== null && latP99 >= 50.0)
                    || (tailAmp !== null && tailAmp >= 2.5)
                    || (slope !== null && slope >= 1.8)
                )
            )
            || (kvShare === null && latP99 !== null && latP99 >= 50.0)
            || (latP99 !== null && latP99 >= 50.0 && effBw < 32.0)
        )
    );

    // Mode 2b: Bursty/wave collapsed-effective-BW contention (eff_bw < 32 Gb/s across all buckets with >=1.5x overlap)
    const collapsedEffBwContention = (
        effBw !== null && effBw > 0 && effBw < 32.0
        && hasMultiSamples
        && ((effConc !== null && effConc >= 1.5) || (peakEffRatio !== null && peakEffRatio >= 1.5))
        && (effBwRetentionRatio === null || effBwRetentionRatio <= 1.05)
        && (latP99 !== null && latP99 >= 50.0)
        && (kvShare === null || kvShare >= 20.0)
    );

    // Mode 3: Telemetry-degraded fallback when effective_bw_gbps is null
    const noEffBwFallbackSaturated = effBw === null && (
        (
            kvShare !== null && kvShare >= 20.0
            && (
                (slope !== null && slope >= 1.8 && tailAmp !== null && tailAmp >= 2.5)
                || (hasPlateau && latP99 !== null && latP99 >= 50.0)
            )
        )
        || (
            kvShare === null
            && hasPlateau
            && latP99 !== null && latP99 >= 50.0
            && ((tailAmp !== null && tailAmp >= 2.5) || (slope !== null && slope >= 1.8))
        )
    );

    const isSaturated = hasLatencyImpact && (
        effBwDegraded || sustainedPlateauContention || collapsedEffBwContention || noEffBwFallbackSaturated
    );
    return { isSaturated, effBwRetentionRatio };
}

/**
 * Evaluate downstream NIXL statuses (slow_path_suspected, underutilized, healthy)
 * once backpressure and bandwidth_saturated have been ruled out.
 */
function classifyNixlDownstreamStatus({ summary, transportSignal, perPod, perPodMaxPeakGbps }) {
    const effBw = toFiniteNumber(summary?.effective_bw_gbps);
    const latMean = toFiniteNumber(summary?.latency_mean_ms);
    const latP99 = toFiniteNumber(summary?.latency_p99_ms);
    const kvShare = toFiniteNumber(summary?.kv_transfer_share_ttft_pct);
    const aggMax = toFiniteNumber(summary?.agg_bw_max_gbps);
    const rpsMean = toFiniteNumber(summary?.transfer_rate_mean_rps);
    const transportClass = transportSignal?.classification;

    const isSlowPath = (
        effBw !== null && effBw < 16.0
    ) && (
        (latMean !== null && latMean >= 10.0)
        || (latP99 !== null && latP99 >= 25.0)
        || (kvShare !== null && kvShare >= 10.0)
    ) && (
        transportClass !== 'kernel_bypass_confirmed'
        && !(perPod?.available && perPodMaxPeakGbps !== null && perPodMaxPeakGbps >= 32.0)
        && !(!perPod?.available && transportClass !== 'tcp_fallback_suspected' && aggMax !== null && aggMax >= 40.0)
    );

    const isUnderutilized = (aggMax === null || aggMax < 0.4)
        || (rpsMean !== null && rpsMean < 0.1);

    if (isSlowPath) {
        return {
            status: 'slow_path_suspected',
            severity: (kvShare !== null && kvShare >= 35.0) ? 'critical' : 'warning',
        };
    }
    if (isUnderutilized) {
        return { status: 'underutilized', severity: 'info' };
    }
    return { status: 'healthy', severity: 'info' };
}

function evaluateNixlDiagnosis(status, summary, transportSignal, perPod, effBwRetentionRatio = null) {
    const recommendations = [];
    if (status === 'backpressure_or_errors') {
        const expired = summary.expired_requests_total ?? 0;
        const failed = summary.failed_transfers_total ?? 0;
        const failedNotifs = summary.failed_notifications_total ?? 0;
        recommendations.push('Increase decode worker capacity or tune KV buffer TTL to eliminate expired KV transfer requests.');
        recommendations.push('Inspect UCX / RDMA interconnect error counters and verify P:D replica ratio balance.');
        return {
            diagnosis: `NIXL KV transfers recorded backpressure or transport errors (expired requests: ${round1(expired)}, failed transfers: ${round1(failed)}, failed notifications: ${round1(failedNotifs)}).`,
            recommendations,
        };
    }
    if (status === 'bandwidth_saturated') {
        recommendations.push('Scale decode and prefill replicas or distribute pods across nodes to relieve interconnect saturation.');
        recommendations.push('Increase prefix cache hit efficiency or adjust the P:D ratio to reduce cross-node KV transfer volume.');
        if (transportSignal.classification === 'tcp_fallback_suspected') {
            recommendations.push('Verify RDMA / RoCE / InfiniBand transport and UCX_NET_DEVICES configuration; kernel TCP traffic closely tracks NIXL volume.');
        }
        const dropNote = (effBwRetentionRatio !== null && effBwRetentionRatio <= 0.85)
            ? ` Effective transfer bandwidth dropped ${Math.round((1 - effBwRetentionRatio) * 100)}% under load.`
            : '';
        return {
            diagnosis: `NIXL KV transfer latency escalated under load (P99: ${summary.latency_p99_ms ?? '—'} ms, TTFT share: ${summary.kv_transfer_share_ttft_pct ?? '—'}%), indicating interconnect bandwidth saturation.${dropNote}${transportSignal.classification === 'tcp_fallback_suspected' ? ' Kernel network traffic tracks NIXL throughput, suggesting TCP fallback.' : ''}`,
            recommendations,
        };
    }
    if (status === 'slow_path_suspected') {
        recommendations.push('Verify kernel-bypass RDMA (RoCE or InfiniBand) is active via UCX_NET_DEVICES rather than falling back to TCP/IP sockets.');
        recommendations.push('Check NIC link speed, PCIe / NUMA locality, and pod placement for cross-node hops.');
        return {
            diagnosis: `Effective single-transfer NIXL bandwidth is low (${summary.effective_bw_gbps ?? '—'} Gb/s) while transfer latency impacts TTFT (${summary.kv_transfer_share_ttft_pct ?? '—'}% TTFT share), suggesting a slow interconnect path.`,
            recommendations,
        };
    }
    if (status === 'underutilized') {
        recommendations.push('Confirm disaggregated Prefill-to-Decode routing is dispatching traffic across pools if KV transfers were expected.');
        return {
            diagnosis: 'Minimal NIXL KV transfer volume was observed during the active analysis window.',
            recommendations,
        };
    }
    const latP99 = toFiniteNumber(summary?.latency_p99_ms);
    const tailAmp = toFiniteNumber(summary?.tail_amplification);
    const hasPayloadVarianceTail = (latP99 !== null && latP99 >= 50.0)
        || (latP99 !== null && latP99 >= 25.0 && tailAmp !== null && tailAmp >= 2.5);
    if (hasPayloadVarianceTail) {
        recommendations.push(
            'Interconnect headroom is healthy; to reduce KV transfer latency on long prompts, improve prefix cache hit rate on Decode pods to shrink transferred payload sizes.',
        );
    }
    const tailDetail = tailAmp !== null ? `, ${tailAmp}x P99/P50` : '';
    const latencySummary = hasPayloadVarianceTail
        ? ` with zero errors. Elevated tail transfer latency (P99: ${latP99} ms${tailDetail}) reflects variable KV payload sizes across prompt lengths rather than interconnect contention.`
        : ' with healthy latency and zero errors.';
    const skewNote = perPod?.available && perPod.skew_ratio !== null && perPod.skew_ratio >= 2.0
        ? ` Per-pod NIXL skew reached ${perPod.skew_ratio}x (hotspot: ${perPod.hotspot_pod}).`
        : '';
    return {
        diagnosis: `NIXL KV transfer throughput averaged ${summary.agg_bw_mean_gbps ?? '—'} Gb/s (${summary.effective_bw_gbps ?? '—'} Gb/s effective)${latencySummary}${skewNote}`,
        recommendations,
    };
}

function scaleLegacyGbpsFields(obj) {
    if (!obj || typeof obj !== 'object') return obj;
    const out = { ...obj };
    for (const [key, val] of Object.entries(out)) {
        if (key.endsWith('_gbps') && isFiniteMetricValue(val)) {
            out[key] = round3(Number(val) * 8);
        }
    }
    return out;
}

function scaleLegacyCouplingBucket(bucket) {
    if (!bucket || typeof bucket !== 'object') return bucket;
    const out = scaleLegacyGbpsFields(bucket);
    if (isFiniteMetricValue(out.bw_min_gbps) && isFiniteMetricValue(out.bw_max_gbps)) {
        const lo = out.bw_max_gbps < 1.0 ? round2(out.bw_min_gbps) : round1(out.bw_min_gbps);
        const hi = out.bw_max_gbps < 1.0 ? round2(out.bw_max_gbps) : round1(out.bw_max_gbps);
        out.label = `${lo}–${hi} Gb/s`;
    } else if (typeof out.label === 'string') {
        const match = out.label.match(/^(\d+(?:\.\d+)?)\s*([–-])\s*(\d+(?:\.\d+)?)\s*GB\/s$/i);
        if (match) {
            const lo = round1(Number(match[1]) * 8);
            const hi = round1(Number(match[3]) * 8);
            out.label = `${lo}${match[2]}${hi} Gb/s`;
        } else {
            out.label = out.label.replace(/GB\/s/g, 'Gb/s');
        }
    }
    return out;
}

/**
 * Build the NIXL KV transfer bandwidth & interconnect diagnostics view from backend
 * forensics or deterministic client-side derivation over server_telemetry.
 */
function omitInternalKeys(entry) {
    const out = {};
    for (const [key, value] of Object.entries(entry)) {
        if (!key.startsWith('_')) out[key] = value;
    }
    return out;
}

export function buildNixlBandwidthView({ forensics, telemetry, analysisWindow = 'profiling', warmupSeconds = null } = {}) {
    const serverTelemetry = telemetry?.server_telemetry;
    const clientSeries = telemetry?.client_series;
    const runManifest = telemetry?.run_manifest;
    const isDisaggregated = isDisaggregatedNixlTopology(serverTelemetry, runManifest, forensics);
    const nb = forensics?.nixl_bandwidth;

    if (nb && typeof nb === 'object' && nb.available === true) {
        const parsedSchemaVer = toFiniteNumber(forensics?.schema_version);
        const isLegacyByteScaled = nb.bw_unit === 'GB/s'
            || (nb.bw_unit !== 'Gb/s' && parsedSchemaVer !== null && parsedSchemaVer < 11);
        const rawProfSummary = nb.summary ?? {};
        const profSummary = isLegacyByteScaled ? scaleLegacyGbpsFields(rawProfSummary) : rawProfSummary;
        const summary = (analysisWindow === 'full' && nb.summary_full != null)
            ? (isLegacyByteScaled ? scaleLegacyGbpsFields(nb.summary_full) : nb.summary_full)
            : profSummary;
        const rawSeries = Array.isArray(nb.series) ? nb.series : [];
        const rawBuckets = Array.isArray(nb.coupling_buckets) ? nb.coupling_buckets : [];
        const rawTransportSignal = nb.transport_signal || { classification: 'unavailable' };
        const rawPerPod = nb.per_pod || { available: false, pods: [], skew_ratio: null, hotspot_pod: null, skew_scope: null, reason: null };

        const series = isLegacyByteScaled ? rawSeries.map((pt) => scaleLegacyGbpsFields(pt)) : rawSeries;
        const couplingBuckets = isLegacyByteScaled ? rawBuckets.map((b) => scaleLegacyCouplingBucket(b)) : rawBuckets;
        const transportSignal = isLegacyByteScaled ? scaleLegacyGbpsFields(rawTransportSignal) : rawTransportSignal;
        const perPod = isLegacyByteScaled
            ? {
                ...rawPerPod,
                pods: Array.isArray(rawPerPod.pods) ? rawPerPod.pods.map((p) => scaleLegacyGbpsFields(p)) : [],
            }
            : rawPerPod;

        let status = nb.status || 'healthy';
        let severity = nb.severity || 'info';
        let diagnosis = (isLegacyByteScaled && typeof nb.diagnosis === 'string')
            ? nb.diagnosis.replace(/(\d+(?:\.\d+)?)\s*GB\/s/g, (_, n) => `${round3(Number(n) * 8)} Gb/s`)
            : (nb.diagnosis ?? null);
        let recommendations = Array.isArray(nb.recommendations) ? nb.recommendations : [];

        // Post-scaling self-healing for legacy (< 16) false-positive bandwidth_saturated verdicts
        const profEffBw = toFiniteNumber(profSummary?.effective_bw_gbps);
        const profAggMax = toFiniteNumber(profSummary?.agg_bw_max_gbps);
        if (
            parsedSchemaVer !== null
            && parsedSchemaVer < 16
            && status === 'bandwidth_saturated'
            && profEffBw !== null
            && profEffBw > 0
            && profAggMax !== null
        ) {
            const rawActiveSampleCount = toFiniteNumber(profSummary?.active_sample_count);
            const activeSeriesCount = series.filter((pt) => {
                const bw = toFiniteNumber(pt?.agg_bw_gbps);
                return bw !== null && bw > 0;
            }).length;
            const sumBucketSamples = couplingBuckets.reduce((acc, b) => {
                const count = toFiniteNumber(b?.sample_count);
                return acc + (count !== null && count > 0 ? count : 0);
            }, 0);
            const sampleCount = rawActiveSampleCount !== null
                ? rawActiveSampleCount
                : Math.max(activeSeriesCount, sumBucketSamples);
            const { isSaturated } = evaluateNixlSaturation({
                summary: profSummary,
                couplingBuckets,
                perPod,
                hasSeries: series.length > 0,
                activeSampleCount: sampleCount,
            });
            if (!isSaturated) {
                const perPodMaxPeakGbps = computeNixlPerPodMaxPeakGbps(perPod);
                ({ status, severity } = classifyNixlDownstreamStatus({
                    summary: profSummary,
                    transportSignal,
                    perPod,
                    perPodMaxPeakGbps,
                }));
                ({ diagnosis, recommendations } = evaluateNixlDiagnosis(status, profSummary, transportSignal, perPod));
            }
        }

        const meta = nixlStatusMeta(status, severity);

        return {
            available: true,
            source: 'forensics',
            status,
            statusLabel: meta.label,
            statusTone: meta.tone,
            severity,
            summary,
            series,
            couplingBuckets,
            transportSignal,
            perPod,
            diagnosis,
            recommendations,
            showSection: true,
        };
    }

    const serverAvailable = Boolean(
        serverTelemetry
        && serverTelemetry.available !== false
        && serverTelemetry.status !== 'unavailable',
    );
    const rawSeries = serverAvailable && Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const srvSummary = (serverAvailable && serverTelemetry.summary && typeof serverTelemetry.summary === 'object')
        ? serverTelemetry.summary
        : {};

    if (!serverAvailable || !hasAnyNixlTelemetry(serverTelemetry, rawSeries, srvSummary)) {
        const meta = nixlStatusMeta('unavailable', 'info');
        return {
            available: false,
            source: 'unavailable',
            status: 'unavailable',
            statusLabel: meta.label,
            statusTone: meta.tone,
            severity: 'info',
            summary: {},
            series: [],
            couplingBuckets: [],
            transportSignal: { classification: 'unavailable' },
            perPod: {
                available: false,
                pods: [],
                skew_ratio: null,
                hotspot_pod: null,
                skew_scope: null,
                reason: 'Per-pod NIXL metrics were not collected for this run.',
            },
            diagnosis: null,
            recommendations: [],
            showSection: isDisaggregated,
        };
    }

    const effWarmup = Math.max(
        0,
        firstFiniteMetric(warmupSeconds, clientSeries?.warmup_seconds, runManifest?.backend_options?.warmup_seconds, 0) ?? 0,
    );
    const originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, runManifest);
    const stepSeconds = firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5;

    const internalSeries = rawSeries
        .filter((pt) => pt && typeof pt === 'object')
        .map((pt, idx) => {
            const t = round3(pointRelativeSeconds(pt, originMs, idx * stepSeconds));
            const rawBps = toFiniteNumber(pt.nixl_transfer_bytes_per_second);
            const aggBwGbps = rawBps !== null ? round3((Math.max(0, rawBps) * 8) / 1e9) : null;
            const rawRps = toFiniteNumber(pt.nixl_transfer_rate_rps);
            const transferRateRps = rawRps !== null ? round3(Math.max(0, rawRps)) : null;
            const latMeanMs = nonNegMetric(pt.nixl_transfer_latency_mean_ms);
            const latP50Ms = nonNegMetric(pt.nixl_transfer_latency_p50_ms);
            const latP90Ms = nonNegMetric(pt.nixl_transfer_latency_p90_ms);
            const latP95Ms = nonNegMetric(pt.nixl_transfer_latency_p95_ms);
            const latP99Ms = nonNegMetric(pt.nixl_transfer_latency_p99_ms);
            const effLatMs = latMeanMs !== null ? latMeanMs : latP50Ms;
            const effLatSource = latMeanMs !== null ? 'mean' : (latP50Ms !== null ? 'p50' : null);
            const effectiveBwGbps = (
                rawBps !== null && rawBps > 0 && rawRps !== null && rawRps >= 0.01 && effLatMs !== null && effLatMs >= 0.05
            ) ? round3(((rawBps / (rawRps * (effLatMs / 1000))) * 8) / 1e9) : null;
            const avgPayloadMb = (rawBps !== null && rawBps >= 0 && rawRps !== null && rawRps >= 0.01)
                ? round3((rawBps / rawRps) / 1e6)
                : null;
            const txBps = nonNegMetric(firstFiniteMetric(pt.network_transmit_bytes_per_second, pt.host_network_transmit_bytes_per_second));
            const rxBps = nonNegMetric(firstFiniteMetric(pt.network_receive_bytes_per_second, pt.host_network_receive_bytes_per_second));
            const dirBps = (txBps !== null && rxBps !== null) ? Math.max(txBps, rxBps) : (txBps ?? rxBps);
            return {
                t,
                agg_bw_gbps: aggBwGbps,
                effective_bw_gbps: effectiveBwGbps,
                avg_payload_mb: avgPayloadMb,
                transfer_rate_rps: transferRateRps,
                latency_mean_ms: latMeanMs,
                latency_p50_ms: latP50Ms,
                latency_p95_ms: latP95Ms,
                latency_p99_ms: latP99Ms,
                container_net_dir_gbps: dirBps !== null ? round3((dirBps * 8) / 1e9) : null,
                failed_transfer_rate_rps: nonNegMetric(pt.nixl_failed_transfer_rate_rps),
                failed_notification_rate_rps: nonNegMetric(pt.nixl_failed_notification_rate_rps),
                expired_request_rate_rps: nonNegMetric(pt.nixl_expired_request_rate_rps),
                _rawBps: rawBps !== null ? Math.max(0, rawBps) : null,
                _rps: rawRps !== null ? Math.max(0, rawRps) : null,
                _effLatMs: effLatMs,
                _effLatSource: effLatSource,
                _latP90Ms: latP90Ms,
                _txBps: txBps,
                _rxBps: rxBps,
                _dirBps: dirBps,
            };
        })
        .sort((a, b) => a.t - b.t);

    const steadyPoints = effWarmup > 0 ? internalSeries.filter((p) => p.t >= effWarmup) : internalSeries;
    const profilingPoints = steadyPoints.length > 0 ? steadyPoints : internalSeries;
    const activePoints = analysisWindow === 'full' ? internalSeries : profilingPoints;

    const fullDurationSec = firstFiniteMetric(
        clientSeries?.duration_seconds,
        clientSeries?.windows?.full?.duration_seconds,
        serverTelemetry?.window?.duration_seconds,
        internalSeries.length > 1 ? (internalSeries[internalSeries.length - 1].t - internalSeries[0].t + stepSeconds) : null,
    );
    const activeDurationSec = analysisWindow === 'full'
        ? fullDurationSec
        : firstFiniteMetric(
            clientSeries?.windows?.profiling?.duration_seconds,
            fullDurationSec !== null ? Math.max(0, fullDurationSec - effWarmup) : null,
            serverTelemetry?.window?.duration_seconds,
        );

    const meanNums = (arr) => (arr.length ? round3(arr.reduce((s, v) => s + v, 0) / arr.length) : null);
    const aggVals = activePoints.map((p) => p.agg_bw_gbps).filter((v) => v !== null);
    const srvBpsMean = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_bytes_per_second', 'mean'));
    const srvBpsP50 = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_bytes_per_second', 'p50'));
    const srvBpsP95 = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_bytes_per_second', 'p95'));
    const srvBpsMax = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_bytes_per_second', 'max'));

    const aggBwMeanGbps = aggVals.length ? meanNums(aggVals) : (srvBpsMean !== null ? round3((srvBpsMean * 8) / 1e9) : null);
    const aggBwP50Gbps = aggVals.length ? seriesPercentile(aggVals, 50) : (srvBpsP50 !== null ? round3((srvBpsP50 * 8) / 1e9) : null);
    const aggBwP95Gbps = aggVals.length ? seriesPercentile(aggVals, 95) : (srvBpsP95 !== null ? round3((srvBpsP95 * 8) / 1e9) : null);
    const aggBwMaxGbps = aggVals.length ? round3(Math.max(...aggVals)) : (srvBpsMax !== null ? round3((srvBpsMax * 8) / 1e9) : null);

    const effPts = activePoints.filter(
        (p) => p._rawBps !== null && p._rawBps > 0 && p._rps !== null && p._rps >= 0.01 && p._effLatMs !== null && p._effLatMs >= 0.05,
    );
    let effectiveBwGbps = null;
    let effectiveBwLatencySource = null;
    if (effPts.length > 0) {
        const sumBps = effPts.reduce((s, p) => s + p._rawBps, 0);
        const sumConc = effPts.reduce((s, p) => s + (p._rps * (p._effLatMs / 1000)), 0);
        if (sumConc > 0) effectiveBwGbps = round3(((sumBps / sumConc) * 8) / 1e9);
        effectiveBwLatencySource = effPts.some((p) => p._effLatSource === 'mean') ? 'mean' : 'p50';
    } else {
        const sumRps = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_rate_rps', 'mean'));
        const sumLatMean = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_mean_ms', 'mean'));
        const sumLatP50 = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p50_ms', 'mean'));
        const latVal = sumLatMean ?? sumLatP50;
        if (srvBpsMean !== null && srvBpsMean > 0 && sumRps !== null && sumRps >= 0.01 && latVal !== null && latVal >= 0.05) {
            effectiveBwGbps = round3(((srvBpsMean / (sumRps * (latVal / 1000))) * 8) / 1e9);
            effectiveBwLatencySource = sumLatMean !== null ? 'mean' : 'p50';
        }
    }

    const effP50Pts = activePoints.filter(
        (p) => p._rawBps !== null && p._rawBps > 0 && p._rps !== null && p._rps >= 0.01 && p.latency_p50_ms !== null && p.latency_p50_ms >= 0.05,
    );
    let effectiveBwP50Gbps = null;
    if (effP50Pts.length > 0) {
        const sumBps = effP50Pts.reduce((s, p) => s + p._rawBps, 0);
        const sumConc = effP50Pts.reduce((s, p) => s + (p._rps * (p.latency_p50_ms / 1000)), 0);
        if (sumConc > 0) effectiveBwP50Gbps = round3(((sumBps / sumConc) * 8) / 1e9);
    } else {
        const sumRps = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_rate_rps', 'mean'));
        const sumLatP50 = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p50_ms', 'mean'));
        if (srvBpsMean !== null && srvBpsMean > 0 && sumRps !== null && sumRps >= 0.01 && sumLatP50 !== null && sumLatP50 >= 0.05) {
            effectiveBwP50Gbps = round3(((srvBpsMean / (sumRps * (sumLatP50 / 1000))) * 8) / 1e9);
        }
    }

    const rpsVals = activePoints.map((p) => p.transfer_rate_rps).filter((v) => v !== null);
    const srvRpsMean = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_rate_rps', 'mean'));
    const srvRpsMax = nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_rate_rps', 'max'));
    const transferRateMeanRps = rpsVals.length ? meanNums(rpsVals) : srvRpsMean;
    const transferRatePeakRps = rpsVals.length ? round3(Math.max(...rpsVals)) : (srvRpsMax ?? srvRpsMean);

    const latMeanVals = activePoints.map((p) => p.latency_mean_ms).filter((v) => v !== null);
    const latP50Vals = activePoints.map((p) => p.latency_p50_ms).filter((v) => v !== null);
    const latP90Vals = activePoints.map((p) => p._latP90Ms).filter((v) => v !== null);
    const latP95Vals = activePoints.map((p) => p.latency_p95_ms).filter((v) => v !== null);
    const latP99Vals = activePoints.map((p) => p.latency_p99_ms).filter((v) => v !== null);

    const latencyMeanMs = latMeanVals.length ? meanNums(latMeanVals) : nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_mean_ms', 'mean'));
    const latencyP50Ms = latP50Vals.length ? meanNums(latP50Vals) : nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p50_ms', 'mean'));
    const latencyP90Ms = latP90Vals.length ? meanNums(latP90Vals) : nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p90_ms', 'mean'));
    const latencyP95Ms = latP95Vals.length ? meanNums(latP95Vals) : nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p95_ms', 'mean'));
    const latencyP99Ms = latP99Vals.length ? meanNums(latP99Vals) : nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_latency_p99_ms', 'mean'));

    const latForConc = effectiveBwLatencySource === 'p50'
        ? (latencyP50Ms ?? latencyMeanMs)
        : (latencyMeanMs ?? latencyP50Ms);
    const concurrentTransfersMean = (transferRateMeanRps !== null && latForConc !== null)
        ? round2(transferRateMeanRps * (latForConc / 1000))
        : null;

    const payloadPts = activePoints.filter((p) => p._rawBps !== null && p._rawBps >= 0 && p._rps !== null && p._rps >= 0.01);
    let avgPayloadMb = null;
    if (payloadPts.length > 0) {
        const sumBps = payloadPts.reduce((s, p) => s + p._rawBps, 0);
        const sumRps = payloadPts.reduce((s, p) => s + p._rps, 0);
        if (sumRps > 0) avgPayloadMb = round3((sumBps / sumRps) / 1e6);
    } else if (srvBpsMean !== null && srvRpsMean !== null && srvRpsMean >= 0.01) {
        avgPayloadMb = round3((srvBpsMean / srvRpsMean) / 1e6);
    }

    const slb = forensics?.stage_latency_breakdown;
    const slbPrimaryKey = ['p50', 'p90', 'mean'].includes(slb?.primary_slice)
        ? slb.primary_slice
        : null;
    const slbPrimary = (slbPrimaryKey && slb?.[slbPrimaryKey] && typeof slb[slbPrimaryKey] === 'object' && slb[slbPrimaryKey].available !== false
        ? slb[slbPrimaryKey]
        : null)
        ?? [slb?.p50, slb?.mean, slb?.p90].find((s) => s && typeof s === 'object' && s.available !== false)
        ?? null;
    let kvTransferShareTtftPct = toFiniteNumber(slbPrimary?.share_of_ttft_pct?.kv_transfer);
    if (kvTransferShareTtftPct === null) {
        const clientWin = analysisWindow === 'full'
            ? (clientSeries?.windows?.full ?? clientSeries?.windows?.profiling)
            : (clientSeries?.windows?.profiling ?? clientSeries?.windows?.full);
        const clientTtftP50 = readWindowLatencyMetric(clientWin, 'ttft', 'p50');
        const clientTtftP90 = readWindowLatencyMetric(clientWin, 'ttft', 'p90');
        const clientTtft = clientTtftP50 ?? clientTtftP90;
        const nixlRef = (clientTtftP50 !== null ? (latencyP50Ms ?? latencyMeanMs) : (latencyP90Ms ?? latencyP50Ms ?? latencyMeanMs));
        if (clientTtft !== null && clientTtft > 0 && nixlRef !== null) {
            kvTransferShareTtftPct = round1(Math.max(0, Math.min(100, (nixlRef / clientTtft) * 100)));
        }
    }

    const tailAmplification = (latencyP50Ms !== null && latencyP50Ms >= 0.1 && latencyP99Ms !== null)
        ? round2(latencyP99Ms / latencyP50Ms)
        : null;

    const failedXfer = integrateNixlRate(
        activePoints,
        'failed_transfer_rate_rps',
        stepSeconds,
        nixlSummaryStat(srvSummary, 'nixl_failed_transfer_rate_rps', 'mean'),
        activeDurationSec,
        firstFiniteMetric(
            nixlSummaryStat(srvSummary, 'nixl_failed_transfers_total', 'max'),
            nixlSummaryStat(srvSummary, 'nixl_num_failed_transfers', 'max'),
        ),
    );
    const failedNotif = integrateNixlRate(
        activePoints,
        'failed_notification_rate_rps',
        stepSeconds,
        nixlSummaryStat(srvSummary, 'nixl_failed_notification_rate_rps', 'mean'),
        activeDurationSec,
        nixlSummaryStat(srvSummary, 'nixl_failed_notifications_total', 'max'),
    );
    const expiredReq = integrateNixlRate(
        activePoints,
        'expired_request_rate_rps',
        stepSeconds,
        nixlSummaryStat(srvSummary, 'nixl_expired_request_rate_rps', 'mean'),
        activeDurationSec,
        nixlSummaryStat(srvSummary, 'nixl_expired_requests_total', 'max'),
    );

    let transferSuccessRatePct = null;
    if (
        transferRateMeanRps !== null
        && failedXfer.meanRate !== null
        && (transferRateMeanRps + failedXfer.meanRate) > 0
    ) {
        transferSuccessRatePct = round3((100 * transferRateMeanRps) / (transferRateMeanRps + failedXfer.meanRate));
    }

    const { couplingBuckets, bwLatencySlopeRatio } = buildNixlCouplingBuckets(profilingPoints, internalSeries);

    const summary = {
        agg_bw_mean_gbps: aggBwMeanGbps,
        agg_bw_p50_gbps: aggBwP50Gbps,
        agg_bw_p95_gbps: aggBwP95Gbps,
        agg_bw_max_gbps: aggBwMaxGbps,
        effective_bw_gbps: effectiveBwGbps,
        effective_bw_p50_gbps: effectiveBwP50Gbps,
        effective_bw_latency_source: effectiveBwLatencySource,
        concurrent_transfers_mean: concurrentTransfersMean,
        avg_payload_mb: avgPayloadMb,
        transfer_rate_mean_rps: transferRateMeanRps,
        transfer_rate_peak_rps: transferRatePeakRps,
        latency_mean_ms: latencyMeanMs,
        latency_p50_ms: latencyP50Ms,
        latency_p90_ms: latencyP90Ms,
        latency_p95_ms: latencyP95Ms,
        latency_p99_ms: latencyP99Ms,
        kv_transfer_share_ttft_pct: kvTransferShareTtftPct,
        tail_amplification: tailAmplification,
        bw_latency_slope_ratio: bwLatencySlopeRatio,
        failed_transfer_rate_mean_rps: failedXfer.meanRate,
        failed_transfers_total: failedXfer.total,
        failed_notification_rate_mean_rps: failedNotif.meanRate,
        failed_notifications_total: failedNotif.total,
        expired_request_rate_mean_rps: expiredReq.meanRate,
        expired_requests_total: expiredReq.total,
        transfer_success_rate_pct: transferSuccessRatePct,
        active_sample_count: activePoints.filter((p) => p.agg_bw_gbps !== null && p.agg_bw_gbps > 0).length,
    };

    const perPod = buildNixlPerPod(serverTelemetry);
    const transportSignal = buildNixlTransportSignal(serverTelemetry, srvSummary, activePoints, summary);
    const perPodMaxPeakGbps = computeNixlPerPodMaxPeakGbps(perPod);

    let status = 'healthy';
    let severity = 'info';

    const hasBackpressure = (failedXfer.total !== null && failedXfer.total > 1e-6)
        || (failedNotif.total !== null && failedNotif.total > 1e-6)
        || (expiredReq.total !== null && expiredReq.total > 1e-6)
        || (failedXfer.meanRate !== null && failedXfer.meanRate > 0)
        || (failedNotif.meanRate !== null && failedNotif.meanRate > 0)
        || (expiredReq.meanRate !== null && expiredReq.meanRate > 0);

    const { isSaturated, effBwRetentionRatio } = evaluateNixlSaturation({
        summary,
        couplingBuckets,
        perPod,
        hasSeries: internalSeries.length > 0,
        activeSampleCount: summary.active_sample_count,
    });

    if (hasBackpressure) {
        status = 'backpressure_or_errors';
        const isCritical = (failedXfer.total !== null && failedXfer.total >= 1)
            || (failedNotif.total !== null && failedNotif.total >= 1)
            || (expiredReq.total !== null && expiredReq.total >= 5)
            || (expiredReq.meanRate !== null && expiredReq.meanRate >= 0.1);
        severity = isCritical ? 'critical' : 'warning';
    } else if (isSaturated) {
        status = 'bandwidth_saturated';
        const isCritical = (kvTransferShareTtftPct !== null && kvTransferShareTtftPct >= 35.0)
            || (latencyP99Ms !== null && latencyP99Ms >= 150.0);
        severity = isCritical ? 'critical' : 'warning';
    } else {
        ({ status, severity } = classifyNixlDownstreamStatus({
            summary,
            transportSignal,
            perPod,
            perPodMaxPeakGbps,
        }));
    }

    const meta = nixlStatusMeta(status, severity);
    const { diagnosis, recommendations } = evaluateNixlDiagnosis(
        status,
        summary,
        transportSignal,
        perPod,
        effBwRetentionRatio,
    );
    const publicSeries = internalSeries.map(omitInternalKeys);

    return {
        available: true,
        source: 'server_telemetry',
        status,
        statusLabel: meta.label,
        statusTone: meta.tone,
        severity,
        summary,
        series: publicSeries,
        couplingBuckets,
        transportSignal,
        perPod,
        diagnosis,
        recommendations,
        showSection: true,
    };
}

export const POST_RUN_TAB_LABELS = {
    overview: 'Overview',
    bottlenecks: 'Bottlenecks',
    serving: 'Serving',
    transfer: 'Data Transfer',
    requests: 'Requests',
    system: 'System',
    workload: 'Workload',
    hardware: 'Hardware',
    logs: 'Logs & Configuration',
};

export function formatPostRunTabLabel(tab) {
    if (!tab) return '';
    return POST_RUN_TAB_LABELS[tab] || displayName(tab);
}

const LEGACY_POST_RUN_ANCHOR_REMAPS = {
    'b-timeline': { tab: 'serving', anchor: 's-saturation' },
    'b-stage-breakdown': { tab: 'serving', anchor: 's-latency' },
    'b-ttft-decomp': { tab: 'serving', anchor: 's-ttft-decomp' },
    'b-nixl-summary': { tab: 'transfer', anchor: 'dt-nixl' },
    'b-nixl-bandwidth': { tab: 'transfer', anchor: 'dt-nixl' },
    'b-cache-turns': { tab: 'serving', anchor: 's-cache-turns' },
    'b-routing': { tab: 'serving', anchor: 's-routing' },
    'b-pods': { tab: 'serving', anchor: 's-pods' },
};

const LEGACY_BOTTLENECK_CODE_REMAPS = {
    queue_wait: { tab: 'serving', anchor: 's-saturation' },
    high_ttft: { tab: 'serving', anchor: 's-ttft-decomp' },
    pod_skew: { tab: 'serving', anchor: 's-pods' },
    cache_miss_gap: { tab: 'serving', anchor: 's-routing' },
    stage_shift: { tab: 'serving', anchor: 's-latency' },
    stage_dominance: { tab: 'serving', anchor: 's-latency' },
};

export function resolvePostRunTabNavigation(tab, anchor = null, code = null) {
    const cleanTab = tab || null;
    const cleanAnchor = anchor || null;
    if (cleanAnchor && LEGACY_POST_RUN_ANCHOR_REMAPS[cleanAnchor]) {
        return { ...LEGACY_POST_RUN_ANCHOR_REMAPS[cleanAnchor] };
    }
    if (cleanTab === 'bottlenecks' && !cleanAnchor) {
        const cleanCode = typeof code === 'string' ? code.trim().toLowerCase() : '';
        if (cleanCode && LEGACY_BOTTLENECK_CODE_REMAPS[cleanCode]) {
            return { ...LEGACY_BOTTLENECK_CODE_REMAPS[cleanCode] };
        }
    }
    return { tab: cleanTab, anchor: cleanAnchor };
}

export const NIXL_TRANSPORT_BADGE_META = {
    kernel_bypass_confirmed: { label: 'Kernel-Bypass RDMA Confirmed', tone: 'success' },
    tcp_fallback_suspected: { label: 'TCP Fallback Suspected', tone: 'danger' },
    inconclusive: { label: 'Transport Inconclusive', tone: 'neutral' },
    unavailable: { label: 'Transport Signal Unavailable', tone: 'neutral' },
};

/**
 * Build the hierarchical KV cache tier offload & restore transfer view from
 * server_telemetry series, summary, and derived fields.
 */
export function buildKvOffloadTransferView({ telemetry, analysisWindow = 'profiling', warmupSeconds = null } = {}) {
    const serverTelemetry = telemetry?.server_telemetry;
    const clientSeries = telemetry?.client_series;
    const runManifest = telemetry?.run_manifest;
    const serverAvailable = Boolean(
        serverTelemetry
        && serverTelemetry.available !== false
        && serverTelemetry.status !== 'unavailable',
    );
    const window = analysisWindow === 'full' ? 'full' : 'profiling';
    const emptySummary = {
        offload_mean_mibs: null,
        offload_peak_mibs: null,
        offload_mean_gbps: null,
        offload_peak_gbps: null,
        restore_mean_mibs: null,
        restore_peak_mibs: null,
        restore_mean_gbps: null,
        restore_peak_gbps: null,
        offloaded_bytes: null,
        restored_bytes: null,
        offload_duty_mean_pct: null,
        offload_duty_peak_pct: null,
        restore_duty_mean_pct: null,
        restore_duty_peak_pct: null,
        lookup_latency_p95_ms: null,
        lookup_latency_p95_max_ms: null,
        external_kv_tps_mean: null,
        external_kv_tps_peak: null,
    };
    if (!serverAvailable) {
        return {
            available: false,
            active: false,
            window,
            summary: emptySummary,
            series: [],
            hasThroughputSeries: false,
            hasDutySeries: false,
            hasLookupSeries: false,
            hasExternalTpsSeries: false,
        };
    }

    const rawSeries = Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const srvSummary = (serverTelemetry.summary && typeof serverTelemetry.summary === 'object')
        ? serverTelemetry.summary
        : {};
    const derived = (serverTelemetry.derived && typeof serverTelemetry.derived === 'object')
        ? serverTelemetry.derived
        : {};

    const effWarmup = Math.max(
        0,
        firstFiniteMetric(warmupSeconds, clientSeries?.warmup_seconds, runManifest?.backend_options?.warmup_seconds, 0) ?? 0,
    );
    const originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, runManifest);
    const stepSeconds = firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5;

    const internalSeries = rawSeries
        .filter((pt) => pt && typeof pt === 'object')
        .map((pt, idx) => {
            const t = round3(pointRelativeSeconds(pt, originMs, idx * stepSeconds));
            const offloadBps = nonNegMetric(pt.kv_offload_bytes_per_second);
            const restoreBps = nonNegMetric(pt.kv_restore_bytes_per_second);
            const offloadTimeSecPerSec = nonNegMetric(pt.kv_offload_time_seconds_per_second);
            const restoreTimeSecPerSec = nonNegMetric(pt.kv_restore_time_seconds_per_second);
            const lookupLatencyP95Ms = nonNegMetric(pt.kv_offload_lookup_latency_p95_ms);
            const externalKvTps = nonNegMetric(pt.engine_prompt_external_tps);
            return {
                t,
                offload_mibs: offloadBps !== null ? round3(offloadBps / (1024 ** 2)) : null,
                restore_mibs: restoreBps !== null ? round3(restoreBps / (1024 ** 2)) : null,
                offload_gbps: offloadBps !== null ? round3(offloadBps / 1e9) : null,
                restore_gbps: restoreBps !== null ? round3(restoreBps / 1e9) : null,
                offload_duty_pct: offloadTimeSecPerSec !== null ? round3(offloadTimeSecPerSec * 100) : null,
                restore_duty_pct: restoreTimeSecPerSec !== null ? round3(restoreTimeSecPerSec * 100) : null,
                lookup_latency_p95_ms: lookupLatencyP95Ms !== null ? round3(lookupLatencyP95Ms) : null,
                external_kv_tps: externalKvTps !== null ? round3(externalKvTps) : null,
                _offloadBps: offloadBps,
                _restoreBps: restoreBps,
                _offloadDutySec: offloadTimeSecPerSec,
                _restoreDutySec: restoreTimeSecPerSec,
            };
        })
        .sort((a, b) => a.t - b.t);

    const steadyPoints = effWarmup > 0 ? internalSeries.filter((p) => p.t >= effWarmup) : internalSeries;
    const profilingPoints = steadyPoints.length > 0 ? steadyPoints : internalSeries;
    const activePoints = window === 'full' ? internalSeries : profilingPoints;

    const calcStats = (pts, key, summaryKey) => {
        const vals = pts.map((p) => p[key]).filter((v) => v !== null);
        if (vals.length > 0) {
            return {
                mean: vals.reduce((s, v) => s + v, 0) / vals.length,
                max: Math.max(...vals),
            };
        }
        const sumMean = nonNegMetric(firstFiniteMetric(
            nixlSummaryStat(srvSummary, summaryKey, 'mean'),
            nixlSummaryStat(srvSummary, summaryKey, 'p95'),
        ));
        const sumMax = nonNegMetric(nixlSummaryStat(srvSummary, summaryKey, 'max'));
        return {
            mean: sumMean,
            max: sumMax ?? sumMean,
        };
    };

    const offloadStats = calcStats(activePoints, '_offloadBps', 'kv_offload_bytes_per_second');
    const restoreStats = calcStats(activePoints, '_restoreBps', 'kv_restore_bytes_per_second');
    const offloadDutyStats = calcStats(activePoints, '_offloadDutySec', 'kv_offload_time_seconds_per_second');
    const restoreDutyStats = calcStats(activePoints, '_restoreDutySec', 'kv_restore_time_seconds_per_second');
    const lookupStats = calcStats(activePoints, 'lookup_latency_p95_ms', 'kv_offload_lookup_latency_p95_ms');
    const externalTpsStats = calcStats(activePoints, 'external_kv_tps', 'engine_prompt_external_tps');

    const offloadedBytes = nonNegMetric(firstFiniteMetric(
        derived.offloaded_bytes,
        nixlSummaryStat(srvSummary, 'kv_offload_bytes_total', 'max'),
        nixlSummaryStat(srvSummary, 'kv_offload_bytes_total', 'mean'),
    ));
    const restoredBytes = nonNegMetric(firstFiniteMetric(
        derived.restored_bytes,
        nixlSummaryStat(srvSummary, 'kv_restore_bytes_total', 'max'),
        nixlSummaryStat(srvSummary, 'kv_restore_bytes_total', 'mean'),
    ));

    const summary = {
        offload_mean_mibs: offloadStats.mean !== null ? round3(offloadStats.mean / (1024 ** 2)) : null,
        offload_peak_mibs: offloadStats.max !== null ? round3(offloadStats.max / (1024 ** 2)) : null,
        offload_mean_gbps: offloadStats.mean !== null ? round3(offloadStats.mean / 1e9) : null,
        offload_peak_gbps: offloadStats.max !== null ? round3(offloadStats.max / 1e9) : null,
        restore_mean_mibs: restoreStats.mean !== null ? round3(restoreStats.mean / (1024 ** 2)) : null,
        restore_peak_mibs: restoreStats.max !== null ? round3(restoreStats.max / (1024 ** 2)) : null,
        restore_mean_gbps: restoreStats.mean !== null ? round3(restoreStats.mean / 1e9) : null,
        restore_peak_gbps: restoreStats.max !== null ? round3(restoreStats.max / 1e9) : null,
        offloaded_bytes: offloadedBytes,
        restored_bytes: restoredBytes,
        offload_duty_mean_pct: offloadDutyStats.mean !== null ? round3(offloadDutyStats.mean * 100) : null,
        offload_duty_peak_pct: offloadDutyStats.max !== null ? round3(offloadDutyStats.max * 100) : null,
        restore_duty_mean_pct: restoreDutyStats.mean !== null ? round3(restoreDutyStats.mean * 100) : null,
        restore_duty_peak_pct: restoreDutyStats.max !== null ? round3(restoreDutyStats.max * 100) : null,
        lookup_latency_p95_ms: lookupStats.mean !== null ? round3(lookupStats.mean) : null,
        lookup_latency_p95_max_ms: lookupStats.max !== null ? round3(lookupStats.max) : null,
        external_kv_tps_mean: externalTpsStats.mean !== null ? round3(externalTpsStats.mean) : null,
        external_kv_tps_peak: externalTpsStats.max !== null ? round3(externalTpsStats.max) : null,
    };

    const series = internalSeries.map(omitInternalKeys);
    const hasThroughputSeries = series.some((pt) => pt.offload_mibs !== null || pt.restore_mibs !== null);
    const hasDutySeries = series.some((pt) => pt.offload_duty_pct !== null || pt.restore_duty_pct !== null);
    const hasLookupSeries = series.some((pt) => pt.lookup_latency_p95_ms !== null);
    const hasExternalTpsSeries = series.some((pt) => pt.external_kv_tps !== null);

    const available = Boolean(
        hasThroughputSeries
        || hasDutySeries
        || hasLookupSeries
        || hasExternalTpsSeries
        || summary.offload_mean_mibs !== null
        || summary.restore_mean_mibs !== null
        || summary.offloaded_bytes !== null
        || summary.restored_bytes !== null
        || summary.offload_duty_mean_pct !== null
        || summary.restore_duty_mean_pct !== null
        || summary.lookup_latency_p95_ms !== null
        || summary.external_kv_tps_mean !== null,
    );
    const active = Boolean(
        available && (
            (summary.offload_peak_mibs ?? 0) > 0
            || (summary.restore_peak_mibs ?? 0) > 0
            || (summary.offloaded_bytes ?? 0) > 0
            || (summary.restored_bytes ?? 0) > 0
            || (summary.offload_duty_peak_pct ?? 0) > 0
            || (summary.restore_duty_peak_pct ?? 0) > 0
            || (summary.external_kv_tps_peak ?? 0) > 0
            || (summary.lookup_latency_p95_ms ?? 0) > 0
        ),
    );

    return {
        available,
        active,
        window,
        summary,
        series,
        hasThroughputSeries,
        hasDutySeries,
        hasLookupSeries,
        hasExternalTpsSeries,
    };
}

/**
 * Build the Engine & Pod Network Data Plane view comparing kernel TX/RX traffic
 * against NIXL and KV offload/restore application transfer, delegating transport
 * classification to buildNixlBandwidthView so #dt-nixl and #dt-network agree.
 */
export function buildNetworkDataPlaneView({ forensics, telemetry, analysisWindow = 'profiling', warmupSeconds = null } = {}) {
    const serverTelemetry = telemetry?.server_telemetry;
    const clientSeries = telemetry?.client_series;
    const runManifest = telemetry?.run_manifest;
    const window = analysisWindow === 'full' ? 'full' : 'profiling';
    const nixlView = buildNixlBandwidthView({ forensics, telemetry, analysisWindow: window, warmupSeconds });
    const offloadView = buildKvOffloadTransferView({ telemetry, analysisWindow: window, warmupSeconds });

    const serverAvailable = Boolean(
        serverTelemetry
        && serverTelemetry.available !== false
        && serverTelemetry.status !== 'unavailable',
    );
    const rawSeries = serverAvailable && Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const srvSummary = (serverAvailable && serverTelemetry.summary && typeof serverTelemetry.summary === 'object')
        ? serverTelemetry.summary
        : {};
    const hostSystem = (serverAvailable && serverTelemetry.system && typeof serverTelemetry.system === 'object')
        ? serverTelemetry.system
        : {};
    const rawPerPod = serverAvailable && Array.isArray(serverTelemetry.per_pod) ? serverTelemetry.per_pod : [];
    const rawPerNode = serverAvailable && Array.isArray(serverTelemetry.per_node) ? serverTelemetry.per_node : [];

    const effWarmup = Math.max(
        0,
        firstFiniteMetric(warmupSeconds, clientSeries?.warmup_seconds, runManifest?.backend_options?.warmup_seconds, 0) ?? 0,
    );
    const originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, runManifest);
    const stepSeconds = firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5;

    const systemSeries = Array.isArray(hostSystem.series) ? hostSystem.series : [];
    const systemDirByTime = new Map();
    systemSeries.forEach((pt, idx) => {
        if (!pt || typeof pt !== 'object') return;
        const t = round3(pointRelativeSeconds(pt, originMs, idx * stepSeconds));
        const tx = nonNegMetric(firstFiniteMetric(pt.net_tx_bps, pt.host_network_transmit_bytes_per_second));
        const rx = nonNegMetric(firstFiniteMetric(pt.net_rx_bps, pt.host_network_receive_bytes_per_second));
        const dir = (tx !== null && rx !== null) ? Math.max(tx, rx) : (tx ?? rx);
        if (dir !== null) {
            systemDirByTime.set(Math.round(t * 100), round3((dir * 8) / 1e9));
        }
    });

    const sourcePoints = rawSeries.length > 0 ? rawSeries : (systemSeries.length > 0 ? systemSeries : []);
    const internalSeries = sourcePoints
        .filter((pt) => pt && typeof pt === 'object')
        .map((pt, idx) => {
            const t = round3(pointRelativeSeconds(pt, originMs, idx * stepSeconds));
            const containerTxBps = nonNegMetric(pt.network_transmit_bytes_per_second);
            const containerRxBps = nonNegMetric(pt.network_receive_bytes_per_second);
            const hostTxBps = nonNegMetric(firstFiniteMetric(pt.host_network_transmit_bytes_per_second, pt.net_tx_bps));
            const hostRxBps = nonNegMetric(firstFiniteMetric(pt.host_network_receive_bytes_per_second, pt.net_rx_bps));
            const hostDirBps = (hostTxBps !== null && hostRxBps !== null)
                ? Math.max(hostTxBps, hostRxBps)
                : (hostTxBps ?? hostRxBps);
            const nixlBps = nonNegMetric(pt.nixl_transfer_bytes_per_second);
            const offloadBps = nonNegMetric(pt.kv_offload_bytes_per_second);
            const restoreBps = nonNegMetric(pt.kv_restore_bytes_per_second);
            const kvTierBps = (offloadBps !== null || restoreBps !== null)
                ? ((offloadBps ?? 0) + (restoreBps ?? 0))
                : null;
            const hostDirGbps = hostDirBps !== null
                ? round3((hostDirBps * 8) / 1e9)
                : (systemDirByTime.get(Math.round(t * 100)) ?? null);
            return {
                t,
                container_tx_gbps: containerTxBps !== null ? round3((containerTxBps * 8) / 1e9) : null,
                container_rx_gbps: containerRxBps !== null ? round3((containerRxBps * 8) / 1e9) : null,
                host_dir_gbps: hostDirGbps,
                nixl_gbps: nixlBps !== null ? round3((nixlBps * 8) / 1e9) : null,
                kv_tier_gbps: kvTierBps !== null ? round3((kvTierBps * 8) / 1e9) : null,
                _containerTxBps: containerTxBps,
                _containerRxBps: containerRxBps,
                _hostTxBps: hostTxBps,
                _hostRxBps: hostRxBps,
                _nixlBps: nixlBps,
            };
        })
        .sort((a, b) => a.t - b.t);

    if (internalSeries.length === 0 && Array.isArray(nixlView.series) && nixlView.series.length > 0) {
        for (const pt of nixlView.series) {
            if (!pt || typeof pt !== 'object') continue;
            internalSeries.push({
                t: pt.t,
                container_tx_gbps: null,
                container_rx_gbps: null,
                host_dir_gbps: pt.container_net_dir_gbps ?? null,
                nixl_gbps: pt.agg_bw_gbps ?? null,
                kv_tier_gbps: null,
                _containerTxBps: null,
                _containerRxBps: null,
                _hostTxBps: null,
                _hostRxBps: null,
                _nixlBps: pt.agg_bw_gbps != null ? (pt.agg_bw_gbps * 1e9) / 8 : null,
            });
        }
    }

    const steadyPoints = effWarmup > 0 ? internalSeries.filter((p) => p.t >= effWarmup) : internalSeries;
    const profilingPoints = steadyPoints.length > 0 ? steadyPoints : internalSeries;
    const activePoints = window === 'full' ? internalSeries : profilingPoints;

    const enginePods = rawPerPod
        .filter((pod) => pod && typeof pod === 'object' && !isBenchmarkRunnerPod(pod) && effectivePodRole(pod) !== 'epp')
        .map((pod) => {
            const txMean = nonNegMetric(meanMetric(pod, 'network_transmit_bytes_per_second'));
            const rxMean = nonNegMetric(meanMetric(pod, 'network_receive_bytes_per_second'));
            const nixlMean = nonNegMetric(meanMetric(pod, 'nixl_transfer_bytes_per_second'));
            return {
                pod: pod.pod || pod.name || 'unknown',
                role: effectivePodRole(pod) || 'worker',
                node: pod.node || null,
                tx_mean_gbps: txMean !== null ? round3((txMean * 8) / 1e9) : null,
                rx_mean_gbps: rxMean !== null ? round3((rxMean * 8) / 1e9) : null,
                nixl_mean_gbps: nixlMean !== null ? round3((nixlMean * 8) / 1e9) : null,
            };
        })
        .filter((p) => p.tx_mean_gbps !== null || p.rx_mean_gbps !== null || p.nixl_mean_gbps !== null);

    let podTxSum = 0;
    let podTxCount = 0;
    let podRxSum = 0;
    let podRxCount = 0;
    for (const pod of enginePods) {
        if (pod.tx_mean_gbps !== null) {
            podTxSum += (pod.tx_mean_gbps * 1e9) / 8;
            podTxCount += 1;
        }
        if (pod.rx_mean_gbps !== null) {
            podRxSum += (pod.rx_mean_gbps * 1e9) / 8;
            podRxCount += 1;
        }
    }

    const activeTxVals = activePoints.map((p) => p._containerTxBps).filter((v) => v !== null);
    const activeRxVals = activePoints.map((p) => p._containerRxBps).filter((v) => v !== null);
    const activeHostTxVals = activePoints.map((p) => p._hostTxBps).filter((v) => v !== null);
    const activeHostRxVals = activePoints.map((p) => p._hostRxBps).filter((v) => v !== null);

    const seriesTxMeanBps = activeTxVals.length ? activeTxVals.reduce((s, v) => s + v, 0) / activeTxVals.length : null;
    const seriesRxMeanBps = activeRxVals.length ? activeRxVals.reduce((s, v) => s + v, 0) / activeRxVals.length : null;
    const srvTxMeanBps = nonNegMetric(nixlSummaryStat(srvSummary, 'network_transmit_bytes_per_second', 'mean'));
    const srvRxMeanBps = nonNegMetric(nixlSummaryStat(srvSummary, 'network_receive_bytes_per_second', 'mean'));
    const srvTxMaxBps = nonNegMetric(nixlSummaryStat(srvSummary, 'network_transmit_bytes_per_second', 'max'));
    const srvRxMaxBps = nonNegMetric(nixlSummaryStat(srvSummary, 'network_receive_bytes_per_second', 'max'));

    const ts = nixlView.transportSignal || {};
    let scope = ts.scope && ts.scope !== 'unavailable' ? ts.scope : 'unavailable';
    if (scope === 'unavailable') {
        if (podTxCount > 0 || podRxCount > 0) scope = 'engine_pods';
        else if (seriesTxMeanBps !== null || seriesRxMeanBps !== null || srvTxMeanBps !== null || srvRxMeanBps !== null) scope = 'namespace_aggregate';
        else if (rawPerNode.length > 0 || nonNegMetric(hostSystem.net_tx_bps) !== null || nonNegMetric(hostSystem.net_rx_bps) !== null) scope = 'host_only';
    }

    const containerTxMeanBps = firstFiniteMetric(
        ts.container_tx_mean_gbps != null ? (ts.container_tx_mean_gbps * 1e9) / 8 : null,
        podTxCount > 0 ? podTxSum : null,
        seriesTxMeanBps,
        srvTxMeanBps,
    );
    const containerRxMeanBps = firstFiniteMetric(
        ts.container_rx_mean_gbps != null ? (ts.container_rx_mean_gbps * 1e9) / 8 : null,
        podRxCount > 0 ? podRxSum : null,
        seriesRxMeanBps,
        srvRxMeanBps,
    );
    const containerTxPeakBps = activeTxVals.length ? Math.max(...activeTxVals) : (srvTxMaxBps ?? containerTxMeanBps);
    const containerRxPeakBps = activeRxVals.length ? Math.max(...activeRxVals) : (srvRxMaxBps ?? containerRxMeanBps);

    const containerDirMeanBps = firstFiniteMetric(
        ts.container_dir_mean_gbps != null ? (ts.container_dir_mean_gbps * 1e9) / 8 : null,
        (containerTxMeanBps !== null && containerRxMeanBps !== null)
            ? Math.max(containerTxMeanBps, containerRxMeanBps)
            : (containerTxMeanBps ?? containerRxMeanBps),
    );

    const hostTxMeanBps = firstFiniteMetric(
        activeHostTxVals.length ? activeHostTxVals.reduce((s, v) => s + v, 0) / activeHostTxVals.length : null,
        nonNegMetric(hostSystem.net_tx_bps),
        nonNegMetric(nixlSummaryStat(srvSummary, 'host_network_transmit_bytes_per_second', 'mean')),
    );
    const hostRxMeanBps = firstFiniteMetric(
        activeHostRxVals.length ? activeHostRxVals.reduce((s, v) => s + v, 0) / activeHostRxVals.length : null,
        nonNegMetric(hostSystem.net_rx_bps),
        nonNegMetric(nixlSummaryStat(srvSummary, 'host_network_receive_bytes_per_second', 'mean')),
    );

    const nixlActivePts = activePoints.map((p) => p._nixlBps).filter((v) => v !== null && v >= 1e6);
    const nixlMeanBps = firstFiniteMetric(
        ts.nixl_mean_gbps != null ? (ts.nixl_mean_gbps * 1e9) / 8 : null,
        nixlView.summary?.agg_bw_mean_gbps != null ? (nixlView.summary.agg_bw_mean_gbps * 1e9) / 8 : null,
        nixlActivePts.length ? nixlActivePts.reduce((s, v) => s + v, 0) / nixlActivePts.length : null,
        nonNegMetric(nixlSummaryStat(srvSummary, 'nixl_transfer_bytes_per_second', 'mean')),
    );

    const kvTierMeanGbps = (
        offloadView.summary.offload_mean_gbps !== null || offloadView.summary.restore_mean_gbps !== null
    )
        ? round3(((offloadView.summary.offload_mean_gbps ?? 0) + (offloadView.summary.restore_mean_gbps ?? 0)) * 8)
        : null;

    const ratio = firstFiniteMetric(
        ts.kernel_net_to_nixl_ratio,
        (nixlMeanBps !== null && nixlMeanBps >= 1e6 && containerDirMeanBps !== null)
            ? round3(containerDirMeanBps / nixlMeanBps)
            : null,
    );

    const nodes = rawPerNode
        .filter((row) => row && typeof row === 'object' && row.node)
        .map((row) => {
            const rawNics = Array.isArray(row.network_interfaces) ? row.network_interfaces : [];
            const topNics = rawNics
                .filter((nic) => nic && typeof nic === 'object' && nic.device)
                .map((nic) => {
                    const nicRxMean = nonNegMetric(firstFiniteMetric(nic.rx_bytes_per_second?.mean, nic.rx_bytes_per_second));
                    const nicTxMean = nonNegMetric(firstFiniteMetric(nic.tx_bytes_per_second?.mean, nic.tx_bytes_per_second));
                    return {
                        device: String(nic.device),
                        rx_mean_gbps: nicRxMean !== null ? round3((nicRxMean * 8) / 1e9) : null,
                        tx_mean_gbps: nicTxMean !== null ? round3((nicTxMean * 8) / 1e9) : null,
                        _sortSum: (nicRxMean ?? 0) + (nicTxMean ?? 0),
                    };
                })
                .sort((a, b) => b._sortSum - a._sortSum || a.device.localeCompare(b.device))
                .slice(0, 3)
                .map(omitInternalKeys);

            const rxMeanBps = nonNegMetric(firstFiniteMetric(row.network_receive_bytes_per_second?.mean, row.network_receive_bytes_per_second));
            const rxPeakBps = nonNegMetric(firstFiniteMetric(row.network_receive_bytes_per_second?.max, rxMeanBps));
            const txMeanBps = nonNegMetric(firstFiniteMetric(row.network_transmit_bytes_per_second?.mean, row.network_transmit_bytes_per_second));
            const txPeakBps = nonNegMetric(firstFiniteMetric(row.network_transmit_bytes_per_second?.max, txMeanBps));

            return {
                node: String(row.node),
                rx_mean_gbps: rxMeanBps !== null ? round3((rxMeanBps * 8) / 1e9) : null,
                rx_peak_gbps: rxPeakBps !== null ? round3((rxPeakBps * 8) / 1e9) : null,
                tx_mean_gbps: txMeanBps !== null ? round3((txMeanBps * 8) / 1e9) : null,
                tx_peak_gbps: txPeakBps !== null ? round3((txPeakBps * 8) / 1e9) : null,
                top_nics: topNics,
            };
        });

    const series = internalSeries.map(omitInternalKeys);
    const hasOverlaySeries = series.some((pt) => (
        pt.nixl_gbps !== null
        || pt.container_tx_gbps !== null
        || pt.container_rx_gbps !== null
        || pt.kv_tier_gbps !== null
        || pt.host_dir_gbps !== null
    ));
    const hasHostOverlay = series.some((pt) => {
        if (pt.host_dir_gbps === null) return false;
        if (pt.container_tx_gbps === null && pt.container_rx_gbps === null) return true;
        const maxContainer = Math.max(pt.container_tx_gbps ?? 0, pt.container_rx_gbps ?? 0);
        return Math.abs(pt.host_dir_gbps - maxContainer) > 0.04;
    });

    const hasNetworkOrAppData = Boolean(
        serverAvailable && (
            hasOverlaySeries
            || containerTxMeanBps !== null
            || containerRxMeanBps !== null
            || hostTxMeanBps !== null
            || hostRxMeanBps !== null
            || nixlMeanBps !== null
            || kvTierMeanGbps !== null
            || nodes.length > 0
            || enginePods.length > 0
        ),
    );

    const nixlClassification = nixlView.available ? ts.classification : 'unavailable';
    let pathClassification = 'unavailable';
    let pathLabel = 'Unavailable';
    let pathTone = 'neutral';
    let pathExplanation = 'Network interface and application transfer telemetry were not collected for this run.';

    if (nixlClassification === 'kernel_bypass_confirmed') {
        pathClassification = 'kernel_bypass_rdma';
        pathLabel = 'Kernel-Bypass RDMA';
        pathTone = 'success';
        pathExplanation = 'NIXL KV transfer throughput significantly exceeds kernel socket network counters (Kernel Net / NIXL ratio < 0.35), confirming KV blocks are traversing kernel-bypass RDMA (RoCE / InfiniBand).';
    } else if (nixlClassification === 'tcp_fallback_suspected') {
        pathClassification = 'kernel_tcp_path';
        pathLabel = 'Kernel TCP/Socket Path';
        pathTone = 'warning';
        pathExplanation = 'Container kernel network TX/RX closely tracks NIXL transfer volume (ratio >= 0.80) alongside low effective per-transfer bandwidth, indicating KV transfers are traversing kernel TCP/IP sockets instead of RDMA.';
    } else if (nixlClassification === 'inconclusive') {
        pathClassification = 'mixed_or_unclassified';
        pathLabel = 'Mixed / Unclassified';
        pathTone = 'info';
        pathExplanation = 'Both NIXL transfer and kernel network traffic are present, but transport path separation could not be conclusively attributed solely to RDMA bypass or TCP fallback.';
    } else if (nixlMeanBps !== null && nixlMeanBps > 0) {
        const effBw = nixlView.summary?.effective_bw_gbps ?? null;
        if (nixlMeanBps >= 50e6 && ratio !== null && ratio < 0.35) {
            pathClassification = 'kernel_bypass_rdma';
            pathLabel = 'Kernel-Bypass RDMA';
            pathTone = 'success';
            pathExplanation = 'NIXL KV transfer throughput significantly exceeds kernel socket network counters (Kernel Net / NIXL ratio < 0.35), confirming kernel-bypass RDMA.';
        } else if (effBw === null && nixlMeanBps >= 50e6 && ratio !== null && ratio >= 0.80) {
            pathClassification = 'kernel_tcp_path';
            pathLabel = 'Kernel TCP/Socket Path';
            pathTone = 'warning';
            pathExplanation = 'Container kernel network TX/RX closely tracks NIXL transfer volume (ratio >= 0.80) without RDMA bypass confirmation, indicating kernel TCP/socket transport.';
        } else {
            pathClassification = 'mixed_or_unclassified';
            pathLabel = 'Mixed / Unclassified';
            pathTone = 'info';
            pathExplanation = 'NIXL application transfer telemetry was observed, though paired container kernel TX/RX or effective bandwidth signals are partial or mixed.';
        }
    } else if (hasNetworkOrAppData) {
        pathClassification = 'no_rdma_app_traffic';
        pathLabel = 'Kernel Network Only';
        pathTone = 'neutral';
        pathExplanation = 'No disaggregated NIXL RDMA traffic was observed; network counters reflect standard HTTP/gRPC serving and optional hierarchical KV tier offload traffic.';
    }

    return {
        available: hasNetworkOrAppData,
        pathClassification,
        pathLabel,
        pathTone,
        pathExplanation,
        scope,
        summary: {
            container_tx_mean_gbps: containerTxMeanBps !== null ? round3((containerTxMeanBps * 8) / 1e9) : null,
            container_tx_peak_gbps: containerTxPeakBps !== null ? round3((containerTxPeakBps * 8) / 1e9) : null,
            container_rx_mean_gbps: containerRxMeanBps !== null ? round3((containerRxMeanBps * 8) / 1e9) : null,
            container_rx_peak_gbps: containerRxPeakBps !== null ? round3((containerRxPeakBps * 8) / 1e9) : null,
            container_dir_mean_gbps: containerDirMeanBps !== null ? round3((containerDirMeanBps * 8) / 1e9) : null,
            host_tx_mean_gbps: hostTxMeanBps !== null ? round3((hostTxMeanBps * 8) / 1e9) : null,
            host_rx_mean_gbps: hostRxMeanBps !== null ? round3((hostRxMeanBps * 8) / 1e9) : null,
            nixl_mean_gbps: nixlMeanBps !== null ? round3((nixlMeanBps * 8) / 1e9) : null,
            kv_tier_mean_gbps: kvTierMeanGbps,
            kernel_net_to_nixl_ratio: ratio,
        },
        series,
        nodes,
        enginePods,
        hasOverlaySeries,
        hasHostOverlay,
    };
}

const CACHED_INPUT_NON_SERVING_ROLES = new Set(['epp', 'router', 'gateway', 'client', 'runner', 'benchmark']);
const UNAVAILABLE_CACHED_INPUT_SHARE = {
    sharePct: null,
    cachedTokens: null,
    totalInputTokens: null,
    uncachedSharePct: null,
    source: null,
};

function integratePromptTokenRate(points, key, stepSeconds) {
    if (!Array.isArray(points) || !points.length) return null;
    const effStep = Math.max(1, Number(stepSeconds) || 5);
    const maxGap = Math.max(1, 3 * effStep);
    let total = 0;
    let hasSample = false;
    for (let i = 0; i < points.length; i += 1) {
        const dt = i === 0
            ? effStep
            : Math.max(0, Math.min(maxGap, points[i].t - points[i - 1].t));
        const val = points[i][key];
        if (val !== null && val !== undefined && val >= 0) {
            hasSample = true;
            total += Math.max(0, val) * dt;
        }
    }
    return hasSample ? total : null;
}

function buildCachedInputShareResult(sharePct, cachedTokens = null, totalInputTokens = null, source = null) {
    const clamped = clampPercent(sharePct);
    if (clamped === null) return { ...UNAVAILABLE_CACHED_INPUT_SHARE };
    const cleanCached = cachedTokens !== null && Number.isFinite(cachedTokens) ? Math.max(0, Math.round(cachedTokens)) : null;
    const cleanTotal = totalInputTokens !== null && Number.isFinite(totalInputTokens) && totalInputTokens > 0
        ? Math.max(cleanCached ?? 0, Math.round(totalInputTokens))
        : null;
    return {
        sharePct: clamped,
        cachedTokens: cleanTotal !== null ? cleanCached : null,
        totalInputTokens: cleanTotal,
        uncachedSharePct: clampPercent(100 - clamped),
        source,
    };
}

function resolvePromptTokensByRoleShare(rows, isDisaggregated) {
    if (!Array.isArray(rows) || !rows.length) return null;
    if (isDisaggregated) {
        const prefillRow = rows.find(
            (row) => String(row?.role || '').trim().toLowerCase() === 'prefill'
                && (toFiniteNumber(row?.total_tokens) ?? 0) > 0,
        );
        if (!prefillRow) return null;
        const rawLc = toFiniteNumber(prefillRow.local_cache_tokens);
        const rawEk = toFiniteNumber(prefillRow.external_kv_tokens);
        if (rawLc === null && rawEk === null) return null;
        const lc = Math.max(0, rawLc ?? 0);
        const ek = Math.max(0, rawEk ?? 0);
        const fc = Math.max(0, toFiniteNumber(prefillRow.local_compute_tokens) ?? 0);
        const rawTotal = toFiniteNumber(prefillRow.total_tokens) ?? 0;
        const total = Math.max(lc + ek + fc, rawTotal);
        if (total <= 0) return null;
        const cached = lc + ek;
        return buildCachedInputShareResult(
            (cached / total) * 100,
            cached,
            total,
            'derived_prompt_tokens_by_role_source',
        );
    }

    let sumLc = 0;
    let sumEk = 0;
    let sumFc = 0;
    let sumRawTotal = 0;
    let matched = false;
    let hasCachedField = false;
    for (const row of rows) {
        if (!row || typeof row !== 'object') continue;
        const role = String(row.role || '').trim().toLowerCase();
        if (CACHED_INPUT_NON_SERVING_ROLES.has(role)) continue;
        const rawTotal = toFiniteNumber(row.total_tokens);
        if (rawTotal === null || rawTotal <= 0) continue;
        const rawLc = toFiniteNumber(row.local_cache_tokens);
        const rawEk = toFiniteNumber(row.external_kv_tokens);
        if (rawLc !== null || rawEk !== null) hasCachedField = true;
        matched = true;
        sumLc += Math.max(0, rawLc ?? 0);
        sumEk += Math.max(0, rawEk ?? 0);
        sumFc += Math.max(0, toFiniteNumber(row.local_compute_tokens) ?? 0);
        sumRawTotal += rawTotal;
    }
    if (!matched || !hasCachedField) return null;
    const total = Math.max(sumLc + sumEk + sumFc, sumRawTotal);
    if (total <= 0) return null;
    const cached = sumLc + sumEk;
    return buildCachedInputShareResult(
        (cached / total) * 100,
        cached,
        total,
        'derived_prompt_tokens_by_role_source',
    );
}

/**
 * Resolves the active-window percentage of input (prompt) tokens served from prefix or
 * external KV cache rather than recomputed during prefill, deduplicating disaggregated P/D
 * telemetry to prefill-only counters and degrading gracefully across server and client tiers.
 */
export function resolveCachedInputTokenShare({
    telemetry,
    forensics,
    analysisWindow = 'profiling',
    warmupEndSeconds = null,
    drainStartSeconds = null,
} = {}) {
    const serverTelemetry = telemetry?.server_telemetry;
    const clientSeries = telemetry?.client_series;
    const runManifest = telemetry?.run_manifest;
    const resolvedForensics = forensics ?? telemetry?.forensics ?? {};
    const windowMode = analysisWindow === 'full' ? 'full' : 'profiling';

    const effWarmup = Math.max(
        0,
        firstFiniteMetric(
            warmupEndSeconds,
            clientSeries?.warmup_seconds,
            clientSeries?.windows?.warmup?.duration_seconds,
            resolvedForensics?.windows?.warmup?.duration_seconds,
            runManifest?.backend_options?.warmup_seconds,
            0,
        ) ?? 0,
    );
    const effDrain = firstFiniteMetric(drainStartSeconds);

    const serverUsable = Boolean(
        serverTelemetry
        && typeof serverTelemetry === 'object'
        && serverTelemetry.available !== false
        && serverTelemetry.status !== 'unavailable',
    );

    const rawSeries = serverUsable && Array.isArray(serverTelemetry.series) ? serverTelemetry.series : [];
    const rawRoleSeries = serverUsable && Array.isArray(serverTelemetry.role_series) ? serverTelemetry.role_series : [];
    const rawSeriesByRolePrefill = serverUsable && Array.isArray(serverTelemetry?.series_by_role?.prefill)
        ? serverTelemetry.series_by_role.prefill
        : [];
    const derived = (serverUsable && serverTelemetry?.derived && typeof serverTelemetry.derived === 'object')
        ? serverTelemetry.derived
        : {};
    const promptByRoleRows = Array.isArray(derived.prompt_tokens_by_role_source)
        ? derived.prompt_tokens_by_role_source
        : [];
    const rawPerPod = serverUsable && Array.isArray(serverTelemetry.per_pod) ? serverTelemetry.per_pod : [];
    const perPod = rawPerPod.filter((pod) => !isBenchmarkRunnerPod(pod));

    const rawTopologyMode = String(
        serverTelemetry?.topology_mode
        || serverTelemetry?.topology?.mode
        || runManifest?.target?.topology_mode
        || '',
    ).trim().toLowerCase();

    const hasPrefillEvidence = serverUsable && (
        rawSeriesByRolePrefill.length > 0
        || rawRoleSeries.some((pt) => pt && typeof pt === 'object'
            && Object.keys(pt).some((k) => k.startsWith('prefill_') && toFiniteNumber(pt[k]) !== null))
        || promptByRoleRows.some((r) => String(r?.role || '').trim().toLowerCase() === 'prefill')
        || Boolean(serverTelemetry?.summary_by_role?.prefill && Object.keys(serverTelemetry.summary_by_role.prefill).length)
        || Boolean(derived?.role_summary?.prefill && Object.keys(derived.role_summary.prefill).length)
        || perPod.some((p) => effectivePodRole(p) === 'prefill')
    );
    const isExplicitDisaggregated = rawTopologyMode === 'disaggregated'
        || rawTopologyMode === 'pd'
        || rawTopologyMode === 'pd_disaggregated';
    const isDisaggregated = isExplicitDisaggregated || (rawTopologyMode !== 'aggregated' && hasPrefillEvidence);

    const slicePointsByWindow = (points) => {
        if (!points.length) return [];
        if (windowMode === 'full') return points;
        const hasLower = effWarmup > 0;
        const hasUpper = effDrain !== null;
        if (!hasLower && !hasUpper) return points;
        const sliced = points.filter((pt) => {
            if (hasLower && pt.t < effWarmup) return false;
            if (hasUpper && pt.t > effDrain) return false;
            return true;
        });
        return sliced.length > 0 ? sliced : points;
    };

    if (serverUsable) {
        const effStep = Math.max(1, firstFiniteMetric(serverTelemetry?.step_seconds, 5) || 5);
        let originMs = resolveTelemetryOriginMs(clientSeries, serverTelemetry, runManifest);
        if (originMs === null) {
            for (const list of [rawSeriesByRolePrefill, rawRoleSeries]) {
                for (const pt of list) {
                    if (typeof pt?.timestamp === 'string' && pt.timestamp) {
                        const parsed = Date.parse(pt.timestamp);
                        if (Number.isFinite(parsed) && (originMs === null || parsed < originMs)) {
                            originMs = parsed;
                        }
                    }
                }
            }
        }

        const normalizeRateSeries = (rows, prefixed) => rows
            .filter((pt) => pt && typeof pt === 'object')
            .map((pt, idx) => ({
                t: pointRelativeSeconds(pt, originMs, idx * effStep),
                localCacheTps: nonNegMetric(prefixed
                    ? pt.prefill_engine_prompt_local_cache_tps
                    : firstFiniteMetric(pt.engine_prompt_local_cache_tps, pt.prefill_engine_prompt_local_cache_tps)),
                externalKvTps: nonNegMetric(prefixed
                    ? pt.prefill_engine_prompt_external_tps
                    : firstFiniteMetric(pt.engine_prompt_external_tps, pt.prefill_engine_prompt_external_tps)),
                localComputeTps: nonNegMetric(prefixed
                    ? pt.prefill_engine_prompt_local_compute_tps
                    : firstFiniteMetric(pt.engine_prompt_local_compute_tps, pt.prefill_engine_prompt_local_compute_tps)),
                inputTps: nonNegMetric(prefixed
                    ? firstFiniteMetric(pt.prefill_input_token_rate_tps, pt.prefill_prompt_tokens_tps)
                    : firstFiniteMetric(
                        pt.input_token_rate_tps,
                        pt.prompt_tokens_tps,
                        pt.prefill_input_token_rate_tps,
                        pt.prefill_prompt_tokens_tps,
                    )),
            }))
            .sort((a, b) => a.t - b.t);

        const evaluateTier1 = (rows, prefixed) => {
            const normalized = normalizeRateSeries(rows, prefixed);
            if (!normalized.length) return null;
            const activePts = slicePointsByWindow(normalized);
            const hasCachedRate = activePts.some((p) => p.localCacheTps !== null || p.externalKvTps !== null);
            if (!hasCachedRate) return null;
            const hasCompute = activePts.some((p) => p.localComputeTps !== null);
            const localCacheTokens = integratePromptTokenRate(activePts, 'localCacheTps', effStep) ?? 0;
            const externalKvTokens = integratePromptTokenRate(activePts, 'externalKvTps', effStep) ?? 0;
            const localComputeTokens = integratePromptTokenRate(activePts, 'localComputeTps', effStep) ?? 0;
            const totalPromptTokens = integratePromptTokenRate(activePts, 'inputTps', effStep) ?? 0;
            const cachedTokens = localCacheTokens + externalKvTokens;
            const totalInputTokens = hasCompute
                ? (cachedTokens + localComputeTokens)
                : Math.max(cachedTokens, totalPromptTokens);
            if (!(totalInputTokens > 0)) return null;
            return buildCachedInputShareResult(
                (cachedTokens / totalInputTokens) * 100,
                cachedTokens,
                totalInputTokens,
                isDisaggregated ? 'server_prompt_rate_series_prefill' : 'server_prompt_rate_series',
            );
        };

        // Tier 1: Window-sliced server prompt token rate series (prefill-only on P/D)
        if (isDisaggregated) {
            const fromSbrSeries = evaluateTier1(rawSeriesByRolePrefill, false);
            if (fromSbrSeries) return fromSbrSeries;
            const fromRoleSeries = evaluateTier1(rawRoleSeries, true);
            if (fromRoleSeries) return fromRoleSeries;
        } else {
            const fromSeries = evaluateTier1(rawSeries, false);
            if (fromSeries) return fromSeries;
        }

        // Tier 2a: Window-sliced prefix_cache_hit_percent series (prefer exact token-weighted ratios on full run)
        const roleSourceExact = resolvePromptTokensByRoleShare(promptByRoleRows, isDisaggregated);
        const evaluateTier2a = (rows, prefixed) => {
            const finitePts = rows
                .filter((pt) => pt && typeof pt === 'object')
                .map((pt, idx) => ({
                    t: pointRelativeSeconds(pt, originMs, idx * effStep),
                    pct: clampPercent(prefixed
                        ? pt.prefill_prefix_cache_hit_percent
                        : firstFiniteMetric(pt.prefix_cache_hit_percent, pt.prefill_prefix_cache_hit_percent)),
                }))
                .filter((pt) => pt.pct !== null)
                .sort((a, b) => a.t - b.t);
            if (!finitePts.length) return null;
            if (windowMode === 'full' && roleSourceExact) return roleSourceExact;
            const activePts = slicePointsByWindow(finitePts);
            if (!activePts.length) return null;
            const meanPct = activePts.reduce((sum, pt) => sum + pt.pct, 0) / activePts.length;
            return buildCachedInputShareResult(
                meanPct,
                null,
                null,
                isDisaggregated ? 'server_prefix_cache_series_prefill' : 'server_prefix_cache_series',
            );
        };

        if (isDisaggregated) {
            const fromSbrHit = evaluateTier2a(rawSeriesByRolePrefill, false);
            if (fromSbrHit) return fromSbrHit;
            const fromRoleHit = evaluateTier2a(rawRoleSeries, true);
            if (fromRoleHit) return fromRoleHit;
        } else {
            const fromSeriesHit = evaluateTier2a(rawSeries, false);
            if (fromSeriesHit) return fromSeriesHit;
        }

        // Tier 2b: Server derived/summary fallback when time-series unavailable
        if (roleSourceExact) return roleSourceExact;

        const summarySource = isDisaggregated
            ? (serverTelemetry?.summary_by_role?.prefill || derived?.role_summary?.prefill || null)
            : (serverTelemetry?.summary || null);
        if (summarySource && typeof summarySource === 'object') {
            const lcMean = nonNegMetric(numberAt(summarySource, ['engine_prompt_local_cache_tps.mean', 'engine_prompt_local_cache_tps']));
            const ekMean = nonNegMetric(numberAt(summarySource, ['engine_prompt_external_tps.mean', 'engine_prompt_external_tps']));
            const fcMean = nonNegMetric(numberAt(summarySource, ['engine_prompt_local_compute_tps.mean', 'engine_prompt_local_compute_tps']));
            const inMean = nonNegMetric(numberAt(summarySource, ['input_token_rate_tps.mean', 'input_token_rate_tps', 'prompt_tokens_tps.mean', 'prompt_tokens_tps']));
            if (lcMean !== null || ekMean !== null) {
                const cachedRate = (lcMean ?? 0) + (ekMean ?? 0);
                const totalRate = fcMean !== null ? (cachedRate + fcMean) : Math.max(cachedRate, inMean ?? 0);
                if (totalRate > 0) {
                    return buildCachedInputShareResult(
                        (cachedRate / totalRate) * 100,
                        null,
                        null,
                        isDisaggregated ? 'server_summary_prompt_rates_prefill' : 'server_summary_prompt_rates',
                    );
                }
            }
            const hitMean = clampPercent(numberAt(summarySource, ['prefix_cache_hit_percent.mean', 'prefix_cache_hit_percent']));
            if (hitMean !== null) {
                return buildCachedInputShareResult(
                    hitMean,
                    null,
                    null,
                    isDisaggregated ? 'server_summary_prefix_cache_prefill' : 'server_summary_prefix_cache',
                );
            }
        }
    }

    // Tier 3: Client-only fallback when server prompt token metrics are unavailable
    const windows = clientSeries?.windows ?? resolvedForensics?.windows ?? {};
    const activeClientWindow = windowMode === 'full'
        ? (windows.full ?? clientSeries?.summary ?? null)
        : (windows.profiling ?? windows.full ?? clientSeries?.summary ?? null);
    const clientCandidates = [
        activeClientWindow,
        clientSeries?.token_flow,
        derived?.token_flow,
        resolvedForensics?.token_flow,
    ];
    const fallbackTotal = firstFiniteMetric(
        activeClientWindow?.total_input_tokens,
        activeClientWindow?.input_tokens,
        activeClientWindow?.prompt_tokens,
        activeClientWindow?.sent_tokens,
    );
    for (const src of clientCandidates) {
        if (!src || typeof src !== 'object') continue;
        const cached = nonNegMetric(firstFiniteMetric(
            src.cached_tokens,
            src.client_cached_tokens,
            src.cached_input_tokens,
        ));
        if (cached === null) continue;
        const total = nonNegMetric(firstFiniteMetric(
            src.total_input_tokens,
            src.input_tokens,
            src.prompt_tokens,
            src.sent_tokens,
            fallbackTotal,
        ));
        if (total !== null && total > 0) {
            return buildCachedInputShareResult(
                (cached / total) * 100,
                Math.min(total, cached),
                total,
                'client_token_flow',
            );
        }
    }

    return { ...UNAVAILABLE_CACHED_INPUT_SHARE };
}

/**
 * Filter a list of model access tokens to active, non-expired items with valid IDs.
 */
export function filterActiveModelTokens(tokens, now = Date.now()) {
    if (!Array.isArray(tokens)) return [];
    return tokens.filter((token) => {
        if (!token || typeof token !== 'object') return false;
        const id = typeof token.id === 'string' ? token.id.trim() : token.id;
        if (!id) return false;
        if (String(token.status || '').trim().toLowerCase() !== 'active') return false;
        const expiresRaw = token.expiresAt ?? token.expires_at;
        if (expiresRaw !== undefined && expiresRaw !== null && expiresRaw !== '') {
            const expiresMs = Date.parse(expiresRaw);
            if (!Number.isFinite(expiresMs) || expiresMs <= now) return false;
        }
        return true;
    });
}

/**
 * Format a saved model access token as a non-secret select option label.
 */
export function formatModelTokenOptionLabel(token) {
    const name = String(token?.name || token?.id || 'API key');
    const rawHint = String(token?.tokenHint ?? token?.token_hint ?? '').trim();
    if (!rawHint) return name;
    const hint = rawHint.startsWith('lens-mk') ? rawHint.replace(/^lens-mk-?/, '') : rawHint;
    return `${name} (lens-mk-…${hint})`;
}

export const VIRTUAL_NIC_RE = /^(?:lo|veth.*|cali.*|cilium.*|flannel.*|cni.*|docker.*|virbr.*|kube-ipvs.*|tunl.*|vxlan.*|genev.*|wg.*|br-.*)$/i;
const TOPO_BYTES_PER_GIB = 1024 ** 3;
const TOPO_ACTIVE_NIC_FLOOR_BPS = 125_000;
const TOPO_MAX_SYNTHETIC_DEVICES = 32;
const TOPO_MAX_GROUP_HEADER_NODES = 6;

function topoNonEmptyText(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    return trimmed || null;
}

const ALLOCATION_STATUS_PRIORITY = Object.freeze({
    forbidden: 4,
    unavailable: 4,
    'namespace-missing': 4,
    'no-exclusive-claims': 3,
    empty: 2,
    ok: 1,
});

/**
 * Normalize device_telemetry.allocation across both accepted shapes: the backend
 * emits a list of per-source entries, while legacy snapshots stored a single object.
 * Always returns `{ source, status, reason, namespace }` with null for missing fields.
 */
export function normalizeAllocationTelemetry(allocation) {
    const entries = Array.isArray(allocation)
        ? allocation.filter((item) => item && typeof item === 'object' && !Array.isArray(item))
        : (allocation && typeof allocation === 'object' && !Array.isArray(allocation) ? [allocation] : []);
    if (entries.length === 0) {
        return { source: null, status: null, reason: null, namespace: null };
    }
    const field = (entry, key) => topoNonEmptyText(entry?.[key]);
    if (entries.length === 1) {
        const entry = entries[0];
        return {
            source: field(entry, 'source'),
            status: field(entry, 'status'),
            reason: field(entry, 'reason'),
            namespace: field(entry, 'namespace'),
        };
    }
    const sources = [];
    const namespaces = [];
    const reasons = [];
    let status = null;
    let bestRank = -1;
    for (const entry of entries) {
        const source = field(entry, 'source');
        if (source && !sources.includes(source)) sources.push(source);
        const namespace = field(entry, 'namespace');
        if (namespace && !namespaces.includes(namespace)) namespaces.push(namespace);
        const reason = field(entry, 'reason');
        if (reason && !reasons.includes(reason)) reasons.push(reason);
        const entryStatus = field(entry, 'status');
        if (entryStatus) {
            const rank = ALLOCATION_STATUS_PRIORITY[entryStatus] ?? 1;
            if (rank > bestRank) {
                bestRank = rank;
                status = entryStatus;
            }
        }
    }
    return {
        source: sources.length === 0 ? null : (sources.length === 1 ? sources[0] : 'mixed'),
        status,
        reason: reasons.length === 0 ? null : reasons.join('; '),
        namespace: namespaces.length === 0 ? null : namespaces.join(', '),
    };
}

function topoPositiveFinite(...values) {
    for (const value of values) {
        const numeric = toFiniteNumber(value);
        if (numeric !== null && numeric > 0) return numeric;
    }
    return null;
}

function topoIntInRange(value, min, max) {
    const numeric = toFiniteNumber(value);
    if (numeric === null) return null;
    const rounded = Math.round(numeric);
    if (rounded < min || rounded > max) return null;
    return rounded;
}

function topoNaturalCompare(a, b) {
    const left = String(a || '');
    const right = String(b || '');
    const leftParts = left.split(/(\d+)/);
    const rightParts = right.split(/(\d+)/);
    const len = Math.max(leftParts.length, rightParts.length);
    for (let i = 0; i < len; i += 1) {
        const lp = leftParts[i];
        const rp = rightParts[i];
        if (lp === undefined) return -1;
        if (rp === undefined) return 1;
        if (lp === rp) continue;
        const ln = /^\d+$/.test(lp) ? Number(lp) : null;
        const rn = /^\d+$/.test(rp) ? Number(rp) : null;
        if (ln !== null && rn !== null) {
            if (ln !== rn) return ln - rn;
        } else {
            const cmp = lp.localeCompare(rp);
            if (cmp !== 0) return cmp;
        }
    }
    return 0;
}

function topoExtractPciBus(pciBdf) {
    const cleaned = topoNonEmptyText(pciBdf);
    if (!cleaned) return null;
    const match = cleaned.match(/^(?:([0-9a-f]{4}):)?([0-9a-f]{2}):/i);
    if (!match) return null;
    const domain = (match[1] || '0000').toLowerCase();
    const busHex = match[2].toLowerCase();
    return {
        domain,
        bus: Number.parseInt(busHex, 16),
        busHex,
        domainBus: `${domain}:${busHex}`,
    };
}

function topoParseDomainOrBus(rawDomain, pciBdf) {
    const fromBdf = topoExtractPciBus(pciBdf);
    if (fromBdf) return fromBdf;
    const cleaned = topoNonEmptyText(rawDomain);
    if (!cleaned) return null;
    const match = cleaned.match(/^(?:([0-9a-f]{4}):)?([0-9a-f]{2})(?::|$)/i);
    if (!match) return null;
    const domain = (match[1] || '0000').toLowerCase();
    const busHex = match[2].toLowerCase();
    return {
        domain,
        bus: Number.parseInt(busHex, 16),
        busHex,
        domainBus: `${domain}:${busHex}`,
    };
}

function topoRoleDisplayLabel(role) {
    const normalized = String(role || '').trim().toLowerCase();
    if (normalized === 'prefill') return 'Prefill';
    if (normalized === 'decode') return 'Decode';
    if (normalized === 'epp') return 'Router';
    if (normalized === 'router') return 'Router';
    if (normalized === 'worker' || normalized === 'model-server') return 'Worker';
    return normalized ? displayName(normalized) : 'Worker';
}

function topoGroupSortRank(roles) {
    const key = roles.join('+');
    if (key === 'prefill') return 0;
    if (key === 'decode') return 1;
    if (roles.includes('prefill') && roles.includes('decode')) return 2;
    if (key === 'worker') return 3;
    return 4;
}

function topoNormalizeCandidateNics(rawInterfaces) {
    if (!Array.isArray(rawInterfaces)) return [];
    const byDevice = new Map();
    for (const entry of rawInterfaces) {
        if (!entry) continue;
        const isObj = typeof entry === 'object';
        const device = isObj
            ? topoNonEmptyText(entry.device || entry.name || entry.interface)
            : topoNonEmptyText(String(entry));
        if (!device || VIRTUAL_NIC_RE.test(device)) continue;
        if (isObj && (entry.up === false || String(entry.operstate || '').trim().toLowerCase() === 'down')) {
            continue;
        }
        const rxMean = isObj ? nonNegMetric(firstFiniteMetric(entry.rx_bytes_per_second?.mean, entry.rx_bytes_per_second)) : null;
        const rxPeak = isObj ? nonNegMetric(firstFiniteMetric(entry.rx_bytes_per_second?.max, rxMean)) : null;
        const txMean = isObj ? nonNegMetric(firstFiniteMetric(entry.tx_bytes_per_second?.mean, entry.tx_bytes_per_second)) : null;
        const txPeak = isObj ? nonNegMetric(firstFiniteMetric(entry.tx_bytes_per_second?.max, txMean)) : null;
        const rdmaRxMean = isObj ? nonNegMetric(firstFiniteMetric(entry.rdma_rx_bytes_per_second?.mean, entry.rdma_rx_bytes_per_second)) : null;
        const rdmaRxPeak = isObj ? nonNegMetric(firstFiniteMetric(entry.rdma_rx_bytes_per_second?.max, rdmaRxMean)) : null;
        const rdmaTxMean = isObj ? nonNegMetric(firstFiniteMetric(entry.rdma_tx_bytes_per_second?.mean, entry.rdma_tx_bytes_per_second)) : null;
        const rdmaTxPeak = isObj ? nonNegMetric(firstFiniteMetric(entry.rdma_tx_bytes_per_second?.max, rdmaTxMean)) : null;
        const speedBytes = isObj ? topoPositiveFinite(entry.speed_bytes) : null;
        const speedGbps = isObj
            ? (topoPositiveFinite(entry.speed_gbps) ?? (speedBytes !== null ? round3((speedBytes * 8) / 1e9) : null))
            : null;
        const mtuBytes = isObj ? topoPositiveFinite(entry.mtu_bytes) : null;
        const isRdma = Boolean(isObj && entry.rdma === true);
        const pciBdf = isObj ? (topoNonEmptyText(entry.pci_bdf)?.toLowerCase() || null) : null;
        const pciInfo = topoExtractPciBus(pciBdf);
        const numaNode = isObj ? topoIntInRange(entry.numa_node, 0, 15) : null;
        const ibDevice = isObj ? topoNonEmptyText(entry.ib_device) : null;
        const hcaType = isObj ? topoNonEmptyText(entry.hca_type) : null;
        const hasMetadata = Boolean(
            isObj && (
                rxMean !== null
                || rxPeak !== null
                || txMean !== null
                || txPeak !== null
                || rdmaRxMean !== null
                || rdmaRxPeak !== null
                || rdmaTxMean !== null
                || rdmaTxPeak !== null
                || speedBytes !== null
                || speedGbps !== null
                || mtuBytes !== null
                || entry.up !== undefined
                || topoNonEmptyText(entry.operstate) !== null
                || entry.rdma !== undefined
                || pciBdf !== null
                || numaNode !== null
                || ibDevice !== null
                || hcaType !== null
            ),
        );

        const netMeanBps = (rxMean ?? 0) + (txMean ?? 0);
        const netPeakBps = Math.max((rxPeak ?? 0) + (txPeak ?? 0), netMeanBps);
        const rdmaMeanBps = (rdmaRxMean ?? 0) + (rdmaTxMean ?? 0);
        const rdmaPeakBps = Math.max((rdmaRxPeak ?? 0) + (rdmaTxPeak ?? 0), rdmaMeanBps);
        const totalMeanBps = netMeanBps + rdmaMeanBps;
        const totalPeakBps = Math.max(netPeakBps + rdmaPeakBps, totalMeanBps);

        const existing = byDevice.get(device);
        if (!existing || totalMeanBps > existing.totalMeanBps || (isRdma && !existing.isRdma)) {
            byDevice.set(device, {
                device,
                ibDevice,
                hcaType,
                isRdma,
                up: isObj && entry.up !== undefined ? Boolean(entry.up) : null,
                pciBdf,
                pciSeg: pciInfo?.domain ?? null,
                pciBus: pciInfo?.bus ?? null,
                pciBusHex: pciInfo?.busHex ?? null,
                numaNode,
                speedGbps,
                mtuBytes,
                netMeanBps,
                netPeakBps,
                rdmaMeanBps,
                rdmaPeakBps,
                totalMeanBps,
                totalPeakBps,
                hasMetadata,
            });
        }
    }
    return Array.from(byDevice.values());
}

function resolveTopologyTransport(nixlView, forensics, perNodeRows) {
    const ts = (nixlView.available && nixlView.transportSignal)
        ? nixlView.transportSignal
        : (forensics?.nixl_bandwidth?.transport_signal || nixlView.transportSignal || {});
    const rawCls = String(ts?.classification || '').trim().toLowerCase();
    const nixlMeanGbps = firstFiniteMetric(
        ts?.nixl_mean_gbps,
        nixlView.summary?.agg_bw_mean_gbps,
        forensics?.nixl_bandwidth?.summary?.agg_bw_mean_gbps,
    );
    const kernelRatio = firstFiniteMetric(ts?.kernel_net_to_nixl_ratio);

    let hasActiveRdmaCounters = false;
    for (const row of perNodeRows) {
        const candidates = topoNormalizeCandidateNics(row?.network_interfaces);
        if (candidates.some((c) => c.isRdma && (c.rdmaMeanBps >= TOPO_ACTIVE_NIC_FLOOR_BPS || c.rdmaPeakBps >= TOPO_ACTIVE_NIC_FLOOR_BPS))) {
            hasActiveRdmaCounters = true;
            break;
        }
    }

    if (
        rawCls === 'kernel_bypass_confirmed'
        || rawCls === 'rdma_bypass'
        || (hasActiveRdmaCounters && !(kernelRatio !== null && kernelRatio >= 0.35))
        || (nixlMeanGbps !== null && nixlMeanGbps >= 0.04 && kernelRatio !== null && kernelRatio < 0.35)
    ) {
        return {
            mode: 'rdma',
            shortLabel: 'RDMA',
            label: 'RDMA (Kernel-Bypass)',
            linkStyle: 'dashed',
            fabricTitle: hasActiveRdmaCounters
                ? 'RDMA Data Plane Fabric — InfiniBand / RoCE'
                : 'RDMA Data Plane Fabric — Kernel-Bypass',
            nixlMeanGbps,
            kernelRatio,
            hasActiveRdmaCounters,
        };
    }

    if (
        rawCls === 'mixed_path'
        || (hasActiveRdmaCounters && kernelRatio !== null && kernelRatio >= 0.35)
        || (nixlMeanGbps !== null && nixlMeanGbps >= 0.04 && kernelRatio !== null && kernelRatio >= 0.35 && kernelRatio < 0.80)
    ) {
        return {
            mode: 'mixed',
            shortLabel: 'Mixed',
            label: 'Mixed RDMA + TCP',
            linkStyle: 'dashed',
            fabricTitle: 'Mixed Data Plane — NIXL + Kernel Ethernet',
            nixlMeanGbps,
            kernelRatio,
            hasActiveRdmaCounters,
        };
    }

    if (rawCls === 'tcp_fallback_suspected' || rawCls === 'tcp_fallback') {
        return {
            mode: 'tcp',
            shortLabel: 'TCP',
            label: 'TCP / Socket (NIXL Fallback)',
            linkStyle: 'solid',
            fabricTitle: 'TCP / Ethernet Data Plane — Kernel Socket Path',
            nixlMeanGbps,
            kernelRatio,
            hasActiveRdmaCounters,
        };
    }

    if (nixlMeanGbps !== null && nixlMeanGbps > 0 && kernelRatio !== null && kernelRatio >= 0.80) {
        return {
            mode: 'tcp',
            shortLabel: 'TCP',
            label: 'TCP / Socket',
            linkStyle: 'solid',
            fabricTitle: 'TCP / Ethernet Data Plane — Kernel Socket Path',
            nixlMeanGbps,
            kernelRatio,
            hasActiveRdmaCounters,
        };
    }

    return {
        mode: 'tcp',
        shortLabel: 'TCP',
        label: 'TCP / Ethernet',
        linkStyle: 'solid',
        fabricTitle: 'TCP / Ethernet Data Plane',
        nixlMeanGbps,
        kernelRatio,
        hasActiveRdmaCounters,
    };
}

function isLowSpeedManagementNic(nic) {
    return !nic.isRdma
        && nic.speedGbps !== null
        && nic.speedGbps <= 10
        && !(nic.mtuBytes !== null && nic.mtuBytes >= 4000);
}

function toSelectedNicEntry(c, transportTag, observedBps, bypassInferred) {
    return {
        device: c.device,
        ibDevice: c.ibDevice,
        hcaType: c.hcaType,
        isRdma: c.isRdma,
        pciBdf: c.pciBdf,
        pciSeg: c.pciSeg,
        pciBus: c.pciBus,
        pciBusHex: c.pciBusHex,
        numaNode: c.numaNode,
        synthetic: false,
        transportTag,
        speedGbps: c.speedGbps,
        mtuBytes: c.mtuBytes,
        observedBps,
        observedGbps: observedBps !== null ? round3((observedBps * 8) / 1e9) : null,
        bypassInferred,
        placementInferred: false,
    };
}

function selectNodeActiveNics(row, transport, totalNodes) {
    const candidates = topoNormalizeCandidateNics(row?.network_interfaces);
    const candidateByDevice = new Map(candidates.map((c) => [c.device, c]));
    const hasAnyMetadata = candidates.some((c) => c.hasMetadata);
    const nodePeakMeanBps = candidates.reduce((maxVal, c) => Math.max(maxVal, c.totalMeanBps), 0);
    const nodeTotalMeanBps = candidates.reduce((sum, c) => sum + c.totalMeanBps, 0);
    const activeThresholdBps = Math.max(TOPO_ACTIVE_NIC_FLOOR_BPS, nodePeakMeanBps * 0.05);

    let selected = [];

    // Tier 1a: Active RDMA / InfiniBand port counters
    if (transport.mode === 'rdma' || transport.mode === 'mixed') {
        const rdmaActive = candidates.filter(
            (c) => c.isRdma && (c.rdmaMeanBps >= TOPO_ACTIVE_NIC_FLOOR_BPS || c.rdmaPeakBps >= TOPO_ACTIVE_NIC_FLOOR_BPS),
        );
        if (rdmaActive.length > 0) {
            selected = rdmaActive.map((c) => {
                const bps = c.rdmaMeanBps > 0 ? c.rdmaMeanBps : c.rdmaPeakBps;
                return toSelectedNicEntry(c, 'RDMA', bps, false);
            });
            if (transport.mode === 'mixed') {
                const rdmaNames = new Set(rdmaActive.map((c) => c.device));
                const ethActive = candidates.filter(
                    (c) => !rdmaNames.has(c.device) && (
                        c.netMeanBps >= activeThresholdBps
                        || (nodePeakMeanBps < activeThresholdBps && c.netPeakBps >= TOPO_ACTIVE_NIC_FLOOR_BPS)
                    ),
                );
                for (const c of ethActive) {
                    const bps = c.netMeanBps > 0 ? c.netMeanBps : c.netPeakBps;
                    selected.push(toSelectedNicEntry(c, 'TCP', bps, false));
                }
            }
        }
    }

    // Tier 1b: Active RDMA HCAs when transport is RDMA and IB counters are absent/below floor
    if (selected.length === 0 && transport.mode === 'rdma') {
        const rdmaHcas = candidates.filter((c) => c.up !== false && c.isRdma === true);
        if (rdmaHcas.length > 0) {
            selected = rdmaHcas.map((c) => {
                const bps = c.totalMeanBps >= TOPO_ACTIVE_NIC_FLOOR_BPS ? c.totalMeanBps : null;
                return toSelectedNicEntry(c, 'RDMA', bps, c.totalMeanBps < TOPO_ACTIVE_NIC_FLOOR_BPS);
            });
        }
    }

    // Tier 2: RDMA kernel-bypass high-speed fabric selection (when IB counters/HCA flags absent)
    if (selected.length === 0 && transport.mode === 'rdma') {
        const highSpeedNics = candidates.filter(
            (c) => c.up !== false
                && ((c.speedGbps !== null && c.speedGbps >= 25) || (c.mtuBytes !== null && c.mtuBytes >= 4000))
                && !isLowSpeedManagementNic(c),
        );
        if (highSpeedNics.length > 0) {
            selected = highSpeedNics.map((c) => {
                const bps = c.totalMeanBps >= TOPO_ACTIVE_NIC_FLOOR_BPS ? c.totalMeanBps : null;
                return toSelectedNicEntry(c, 'RDMA', bps, c.totalMeanBps < TOPO_ACTIVE_NIC_FLOOR_BPS);
            });
        }
    }

    // Tier 3a: Active benchmark-window traffic
    if (selected.length === 0) {
        let trafficActive = candidates.filter((c) => c.totalMeanBps >= activeThresholdBps);
        if (trafficActive.length === 0) {
            trafficActive = candidates.filter((c) => c.totalPeakBps >= TOPO_ACTIVE_NIC_FLOOR_BPS);
        }
        if (trafficActive.length > 0) {
            selected = trafficActive.map((c) => {
                const bps = c.totalMeanBps > 0 ? c.totalMeanBps : c.totalPeakBps;
                return toSelectedNicEntry(c, c.isRdma ? 'RDMA' : transport.shortLabel, bps, false);
            });
        }
    }

    // Management NIC Exclusion: strip <=10G non-jumbo management NICs when high-speed/RDMA data-plane NICs exist
    const hasHighSpeedDataPlane = selected.some((n) => n.isRdma || (n.speedGbps !== null && n.speedGbps >= 25));
    if (hasHighSpeedDataPlane) {
        selected = selected.filter((n) => {
            if (!isLowSpeedManagementNic(n)) return true;
            const totalMeanBps = candidateByDevice.get(n.device)?.totalMeanBps ?? 0;
            if (transport.mode === 'mixed' && nodeTotalMeanBps > 0 && (totalMeanBps / nodeTotalMeanBps) >= 0.25) {
                return true;
            }
            return false;
        });
    }

    // Tier 3b: Up high-speed RDMA HCAs even without traffic counters or NIXL forensics
    if (selected.length === 0) {
        const upRdmaHighSpeed = candidates.filter(
            (c) => c.up !== false && c.isRdma === true && c.speedGbps !== null && c.speedGbps >= 25,
        );
        if (upRdmaHighSpeed.length > 0) {
            selected = upRdmaHighSpeed.map((c) => toSelectedNicEntry(c, 'RDMA', null, true));
        }
    }

    const cleanedSelected = selected;

    cleanedSelected.sort((a, b) => (
        (b.observedBps ?? -1) - (a.observedBps ?? -1)
        || (b.speedGbps ?? -1) - (a.speedGbps ?? -1)
        || topoNaturalCompare(a.device, b.device)
    ));

    const tableNicNames = hasAnyMetadata
        ? cleanedSelected.filter((n) => !n.synthetic).map((n) => n.device)
        : candidates.map((c) => c.device);

    // Tier 4: Clean single synthetic data plane interface fallback when Tiers 1-3 yield 0 NICs
    let finalSelected = cleanedSelected;
    if (finalSelected.length === 0) {
        const nodeRxMean = nonNegMetric(firstFiniteMetric(row?.network_receive_bytes_per_second?.mean, row?.network_receive_bytes_per_second));
        const nodeTxMean = nonNegMetric(firstFiniteMetric(row?.network_transmit_bytes_per_second?.mean, row?.network_transmit_bytes_per_second));
        const nodeAggGbps = (nodeRxMean !== null || nodeTxMean !== null) && ((nodeRxMean ?? 0) + (nodeTxMean ?? 0)) > 0
            ? round3((((nodeRxMean ?? 0) + (nodeTxMean ?? 0)) * 8) / 1e9)
            : null;
        const perNodeObservedGbps = (transport.nixlMeanGbps !== null && transport.nixlMeanGbps > 0 && (transport.mode === 'rdma' || transport.mode === 'mixed'))
            ? round3(transport.nixlMeanGbps / Math.max(1, totalNodes))
            : nodeAggGbps;
        finalSelected = [{
            device: 'Active Data Plane Interface',
            ibDevice: null,
            hcaType: null,
            isRdma: transport.mode === 'rdma',
            pciBdf: null,
            pciSeg: null,
            pciBus: null,
            pciBusHex: null,
            numaNode: null,
            synthetic: true,
            transportTag: transport.shortLabel,
            speedGbps: null,
            mtuBytes: null,
            observedBps: perNodeObservedGbps !== null ? (perNodeObservedGbps * 1e9) / 8 : null,
            observedGbps: perNodeObservedGbps,
            bypassInferred: transport.mode === 'rdma',
            placementInferred: true,
        }];
    }

    return { activeNics: finalSelected, tableNicNames };
}

function deriveNumaCount(row, devices, activeNics, numaMemoryBytes, cpuSockets) {
    const explicitNuma = topoPositiveFinite(row?.numa_nodes);
    if (explicitNuma !== null) {
        return { numaCount: Math.min(8, Math.max(1, Math.round(explicitNuma))), numaDerived: false };
    }
    if (numaMemoryBytes.length >= 1) {
        return { numaCount: Math.min(8, numaMemoryBytes.length), numaDerived: false };
    }
    let maxExplicitLabel = -1;
    for (const dev of devices) {
        if (dev.numaNode !== null && dev.numaNode > maxExplicitLabel) maxExplicitLabel = dev.numaNode;
    }
    for (const nic of activeNics) {
        if (nic.numaNode !== null && nic.numaNode > maxExplicitLabel) maxExplicitLabel = nic.numaNode;
    }
    if (maxExplicitLabel >= 1) {
        return { numaCount: Math.min(8, maxExplicitLabel + 1), numaDerived: false };
    }
    if (cpuSockets !== null) {
        return { numaCount: Math.min(8, Math.max(1, Math.round(cpuSockets))), numaDerived: false };
    }
    const segs = new Set();
    let hasLowBus = false;
    let hasHighBus = false;
    for (const item of [...devices, ...activeNics]) {
        if (item.pciBus === null || item.pciBus === undefined) continue;
        if (item.pciSeg) segs.add(item.pciSeg);
        if (item.pciBus < 0x80) hasLowBus = true;
        else hasHighBus = true;
    }
    if (segs.size > 1) {
        return { numaCount: Math.min(8, segs.size), numaDerived: true };
    }
    if (hasLowBus && hasHighBus) {
        return { numaCount: 2, numaDerived: true };
    }
    return { numaCount: 1, numaDerived: true };
}

function clusterSortedPciBuses(buses) {
    if (buses.length <= 1) return [buses];
    const gaps = [];
    for (let i = 0; i < buses.length - 1; i += 1) {
        gaps.push(buses[i + 1] - buses[i]);
    }
    const minGap = Math.min(...gaps);
    const clusters = [[buses[0]]];
    for (let i = 0; i < gaps.length; i += 1) {
        const g = gaps[i];
        const shouldSplit = g > 8 || (g >= 6 && g >= 3 * minGap);
        if (shouldSplit) {
            clusters.push([buses[i + 1]]);
        } else {
            clusters[clusters.length - 1].push(buses[i + 1]);
        }
    }
    return clusters;
}

const STANDARD_PCIE_WIDTHS = [1, 2, 4, 8, 16];

/**
 * Infer a PCIe switch's upstream link width when multiple downstream endpoints
 * (accelerators and co-located NICs) share one PCIe Root Complex.
 */
function deriveSwitchUpstreamLanes(devices, nics, fallbackEndpointLanes = null) {
    let sumDevLanes = 0;
    let maxDevLanes = 0;
    for (const dev of devices || []) {
        const lanes = dev?.pciLanes;
        if (lanes !== null && lanes !== undefined && Number.isFinite(lanes) && lanes > 0) {
            sumDevLanes += lanes;
            if (lanes > maxDevLanes) maxDevLanes = lanes;
        }
    }

    let sumNicLanes = 0;
    let maxNicLanes = 0;
    for (const nic of nics || []) {
        const speed = nic?.speedGbps;
        let nicLanes = 0;
        if (speed !== null && speed !== undefined && Number.isFinite(speed)) {
            if (speed >= 200) nicLanes = 16;
            else if (speed >= 100) nicLanes = 8;
        }
        sumNicLanes += nicLanes;
        if (nicLanes > maxNicLanes) maxNicLanes = nicLanes;
    }

    const totalChildLanes = sumDevLanes + sumNicLanes;
    if (totalChildLanes >= 16 || maxDevLanes >= 16 || maxNicLanes >= 16) {
        return Math.max(16, maxDevLanes);
    }
    if (totalChildLanes > 0) {
        return STANDARD_PCIE_WIDTHS.find((w) => w >= totalChildLanes) ?? 16;
    }
    return fallbackEndpointLanes ?? null;
}

function buildSwitchBarLabel(childCount, pciLinkGen, pciLanes) {
    const isMulti = childCount >= 2;
    if (pciLinkGen !== null && pciLanes !== null) {
        return isMulti
            ? `PCIe Gen${pciLinkGen} Switch (×${pciLanes})`
            : `PCIe Gen${pciLinkGen} ×${pciLanes} Upstream Link`;
    }
    if (pciLinkGen !== null) {
        return isMulti ? `PCIe Gen${pciLinkGen} Switch` : `PCIe Gen${pciLinkGen} Upstream Bus`;
    }
    return isMulti ? 'PCIe Switch / Upstream Bus' : 'PCIe Upstream Bus';
}

function buildSwitchBarTooltip(childCount, pciLinkGen, upstreamLanes, endpointLanes, switchLabel) {
    if (
        childCount >= 2
        && pciLinkGen !== null
        && upstreamLanes !== null
        && endpointLanes !== null
        && endpointLanes !== upstreamLanes
    ) {
        return `PCIe Gen${pciLinkGen} Switch (×${upstreamLanes} upstream · ×${endpointLanes} per endpoint)`;
    }
    return switchLabel;
}

function buildNodeTopologyLayout(row, accelLabel, fallbackAllocatedAccel, activeNics, fallbackAllocationSource = null) {
    const capacityAccel = topoPositiveFinite(row?.accelerator_capacity, row?.accelerator_allocatable);
    const allocatedAccel = nonNegMetric(firstFiniteMetric(row?.allocated_accelerators, fallbackAllocatedAccel));
    const allocationSource = topoNonEmptyText(row?.allocated_accelerators_source)
        || topoNonEmptyText(fallbackAllocationSource);
    const nodeAccelModel = topoNonEmptyText(row?.accelerator_model);

    const rawDevices = Array.isArray(row?.devices)
        ? row.devices.filter((d) => d && typeof d === 'object')
        : [];

    const devices = rawDevices.slice(0, TOPO_MAX_SYNTHETIC_DEVICES).map((d, idx) => {
        const pciBdf = topoNonEmptyText(d.pci_bdf)?.toLowerCase() || null;
        const parsedPci = topoParseDomainOrBus(d.pci_domain, pciBdf);
        const pciDomain = topoNonEmptyText(d.pci_domain)?.toLowerCase() || parsedPci?.domainBus || null;
        const deviceId = topoNonEmptyText(d.device_id) || pciBdf || `${accelLabel} ${idx}`;
        const model = topoNonEmptyText(d.model) || nodeAccelModel;
        const pod = topoNonEmptyText(d.pod);
        const role = topoNonEmptyText(d.role)?.toLowerCase() || null;
        return {
            device_id: deviceId,
            pci_bdf: pciBdf,
            pci_domain: pciDomain,
            pciSeg: parsedPci?.domain ?? null,
            pciBus: parsedPci?.bus ?? null,
            pciBusHex: parsedPci?.busHex ?? null,
            pciLinkGen: topoIntInRange(d.pci_link_gen, 1, 8),
            pciLanes: topoIntInRange(d.pci_lanes, 1, 64),
            numaNode: topoIntInRange(d.numa_node, 0, 15),
            model,
            allocated: Boolean(d.allocated),
            pod,
            role,
            idleSlot: false,
        };
    });

    devices.sort((a, b) => (
        (a.pciSeg || '').localeCompare(b.pciSeg || '')
        || (a.pci_bdf || '').localeCompare(b.pci_bdf || '')
        || (a.pci_domain || '').localeCompare(b.pci_domain || '')
        || topoNaturalCompare(a.device_id, b.device_id)
    ));

    // Reconcile explicit allocation count when host exporters lack pod labels.
    // Exact DRA claims give an authoritative card count, so device highlight follows that count
    // instead of stale per-device allocated flags that may contradict it.
    if (devices.length > 0 && allocatedAccel !== null) {
        const targetAlloc = Math.min(devices.length, Math.max(0, Math.round(allocatedAccel)));
        if (allocationSource === 'dra-resource-claims') {
            devices.forEach((dev, idx) => {
                dev.allocated = idx < targetAlloc;
            });
        } else if (targetAlloc > 0) {
            let explicitAlloc = devices.filter((d) => d.allocated).length;
            for (const dev of devices) {
                if (explicitAlloc >= targetAlloc) break;
                if (!dev.allocated) {
                    dev.allocated = true;
                    explicitAlloc += 1;
                }
            }
        }
    }

    // Reconcile idle slots when capacity exceeds reported physical devices (e.g. _backfill_per_node)
    if (devices.length > 0 && capacityAccel !== null && devices.length < capacityAccel) {
        const targetTotal = Math.min(TOPO_MAX_SYNTHETIC_DEVICES, Math.round(capacityAccel));
        for (let k = devices.length; k < targetTotal; k += 1) {
            devices.push({
                device_id: `idle-slot-${k}`,
                pci_bdf: null,
                pci_domain: null,
                pciSeg: null,
                pciBus: null,
                pciBusHex: null,
                pciLinkGen: null,
                pciLanes: null,
                numaNode: null,
                model: nodeAccelModel,
                allocated: false,
                pod: null,
                role: null,
                idleSlot: true,
            });
        }
    }

    // Legacy fallback without per_node.devices: synthesize allocated + idle slots
    if (devices.length === 0) {
        const effAlloc = allocatedAccel !== null ? Math.round(allocatedAccel) : 0;
        const effCap = capacityAccel !== null ? Math.max(Math.round(capacityAccel), effAlloc) : effAlloc;
        const totalSlots = Math.min(TOPO_MAX_SYNTHETIC_DEVICES, effCap);
        for (let i = 0; i < totalSlots; i += 1) {
            const isAllocated = i < effAlloc;
            devices.push({
                device_id: `${accelLabel} ${i}`,
                pci_bdf: null,
                pci_domain: null,
                pciSeg: null,
                pciBus: null,
                pciBusHex: null,
                pciLinkGen: null,
                pciLanes: null,
                numaNode: null,
                model: nodeAccelModel,
                allocated: isAllocated,
                pod: null,
                role: null,
                idleSlot: !isAllocated,
            });
        }
    }

    const numaMemoryBytes = Array.isArray(row?.numa_memory_bytes)
        ? row.numa_memory_bytes.map((v) => topoPositiveFinite(v)).filter((v) => v !== null)
        : [];
    const cpuSockets = topoPositiveFinite(row?.cpu_sockets);
    const { numaCount, numaDerived } = deriveNumaCount(row, devices, activeNics, numaMemoryBytes, cpuSockets);

    const pciDevices = devices.filter((d) => d.pciBus !== null);
    const nonPciDevices = devices.filter((d) => d.pciBus === null);
    const unassignedDevices = [];

    const distinctSegsSet = new Set();
    let hasLowBus = false;
    let hasHighBus = false;
    for (const item of [...pciDevices, ...activeNics]) {
        if (item.pciBus === null || item.pciBus === undefined) continue;
        if (item.pciSeg) distinctSegsSet.add(item.pciSeg);
        if (item.pciBus < 0x80) hasLowBus = true;
        else hasHighBus = true;
    }
    const distinctSegs = Array.from(distinctSegsSet).sort((a, b) => a.localeCompare(b));
    const hasBimodalBuses = hasLowBus && hasHighBus;

    const numaBuckets = Array.from({ length: numaCount }, (_, k) => ({
        numaIndex: k,
        rootComplexes: [],
    }));

    if (pciDevices.length > 0) {
        // Cluster (explicitNumaOrNull, pciSeg) sorted unique buses into whole Root Complexes FIRST
        const bucketMap = new Map();
        for (const dev of pciDevices) {
            const explicitNuma = (dev.numaNode !== null && dev.numaNode >= 0 && dev.numaNode < numaCount)
                ? dev.numaNode
                : null;
            const seg = dev.pciSeg || '0000';
            const bKey = `${explicitNuma === null ? 'x' : explicitNuma}:${seg}`;
            if (!bucketMap.has(bKey)) {
                bucketMap.set(bKey, { explicitNuma, pciSeg: seg, devices: [] });
            }
            bucketMap.get(bKey).devices.push(dev);
        }

        const rawRcs = [];
        for (const bucket of bucketMap.values()) {
            const uniqueBuses = Array.from(new Set(bucket.devices.map((d) => d.pciBus))).sort((a, b) => a - b);
            const clusters = clusterSortedPciBuses(uniqueBuses);
            for (const clusterBuses of clusters) {
                const busSet = new Set(clusterBuses);
                const rcDevices = bucket.devices.filter((d) => busSet.has(d.pciBus));
                rawRcs.push({
                    explicitNuma: bucket.explicitNuma,
                    pciSeg: bucket.pciSeg,
                    minBus: clusterBuses[0],
                    maxBus: clusterBuses[clusterBuses.length - 1],
                    minBusHex: clusterBuses[0].toString(16).padStart(2, '0'),
                    maxBusHex: clusterBuses[clusterBuses.length - 1].toString(16).padStart(2, '0'),
                    devices: rcDevices,
                    activeNics: [],
                    isSynthetic: false,
                    isIoOnly: false,
                });
            }
        }

        rawRcs.sort((a, b) => (
            (a.explicitNuma ?? 999) - (b.explicitNuma ?? 999)
            || a.pciSeg.localeCompare(b.pciSeg)
            || a.minBus - b.minBus
        ));

        const numRcs = rawRcs.length;
        rawRcs.forEach((rc, rcIdx) => {
            let targetNuma = 0;
            if (rc.explicitNuma !== null) {
                targetNuma = rc.explicitNuma;
            } else if (numaCount === 1) {
                targetNuma = 0;
            } else if (distinctSegs.length === numaCount) {
                const segIdx = distinctSegs.indexOf(rc.pciSeg);
                targetNuma = segIdx >= 0 ? segIdx : 0;
            } else if (numaCount === 2 && hasBimodalBuses) {
                targetNuma = rc.minBus < 0x80 ? 0 : 1;
            } else {
                targetNuma = numRcs >= numaCount
                    ? Math.min(numaCount - 1, Math.floor((rcIdx * numaCount) / numRcs))
                    : rcIdx;
            }
            numaBuckets[Math.min(numaCount - 1, Math.max(0, targetNuma))].rootComplexes.push(rc);
        });

        for (const dev of nonPciDevices) {
            unassignedDevices.push(dev);
        }
    } else if (nonPciDevices.length > 0) {
        // Synthetic / BDF-less devices: distribute across NUMAs (explicit numaNode or balanced blocks)
        const perNumaDevs = Array.from({ length: numaCount }, () => []);
        const remDevs = [];
        for (const dev of nonPciDevices) {
            if (dev.numaNode !== null && dev.numaNode >= 0 && dev.numaNode < numaCount) {
                perNumaDevs[dev.numaNode].push(dev);
            } else {
                remDevs.push(dev);
            }
        }
        for (let k = 0; k < numaCount; k += 1) {
            const start = Math.floor((k * remDevs.length) / numaCount);
            const end = Math.floor(((k + 1) * remDevs.length) / numaCount);
            perNumaDevs[k].push(...remDevs.slice(start, end));
        }
        for (let k = 0; k < numaCount; k += 1) {
            if (perNumaDevs[k].length > 0) {
                numaBuckets[k].rootComplexes.push({
                    explicitNuma: k,
                    pciSeg: null,
                    minBus: null,
                    maxBus: null,
                    minBusHex: null,
                    maxBusHex: null,
                    devices: perNumaDevs[k],
                    activeNics: [],
                    isSynthetic: true,
                    isIoOnly: false,
                });
            }
        }
    }

    // Ensure at least 1 logical I/O RC exists if node has 0 devices
    const totalRcsBeforeNics = numaBuckets.reduce((sum, b) => sum + b.rootComplexes.length, 0);
    if (totalRcsBeforeNics === 0) {
        for (let k = 0; k < numaCount; k += 1) {
            numaBuckets[k].rootComplexes.push({
                explicitNuma: k,
                pciSeg: null,
                minBus: null,
                maxBus: null,
                minBusHex: null,
                maxBusHex: null,
                devices: [],
                activeNics: [],
                isSynthetic: true,
                isIoOnly: true,
            });
        }
    }

    // Sort RCs within each NUMA bucket by minBus ascending
    for (const bucket of numaBuckets) {
        bucket.rootComplexes.sort((a, b) => (a.minBus ?? 999) - (b.minBus ?? 999));
    }

    const getAllRcs = () => numaBuckets.flatMap((b) => b.rootComplexes.map((rc) => ({ rc, numaIndex: b.numaIndex })));

    // Place active NICs inside affiliated NUMA & PCIe Root Complexes (Rule A + Rule B)
    const knownLocalityNics = activeNics.filter((n) => n.pciBus !== null || n.numaNode !== null);
    const unlabelledNics = activeNics
        .filter((n) => n.pciBus === null && n.numaNode === null)
        .sort((a, b) => topoNaturalCompare(a.ibDevice || a.device, b.ibDevice || b.device));

    for (const nic of knownLocalityNics) {
        const allWithBus = getAllRcs().filter((item) => item.rc.minBus !== null);
        let targetNuma = 0;
        if (nic.numaNode !== null && nic.numaNode >= 0 && nic.numaNode < numaCount) {
            targetNuma = nic.numaNode;
        } else if (numaCount === 2 && hasBimodalBuses && nic.pciBus !== null) {
            targetNuma = nic.pciBus < 0x80 ? 0 : 1;
        } else if (nic.pciSeg && distinctSegs.length === numaCount) {
            const segIdx = distinctSegs.indexOf(nic.pciSeg);
            targetNuma = segIdx >= 0 ? segIdx : 0;
        } else if (nic.pciBus !== null && allWithBus.length > 0) {
            let bestItem = allWithBus[0];
            let bestDist = Infinity;
            for (const item of allWithBus) {
                const dist = nic.pciBus < item.rc.minBus
                    ? item.rc.minBus - nic.pciBus
                    : nic.pciBus > item.rc.maxBus
                        ? nic.pciBus - item.rc.maxBus
                        : 0;
                if (dist < bestDist) {
                    bestDist = dist;
                    bestItem = item;
                }
            }
            targetNuma = bestItem.numaIndex;
        }

        const bucket = numaBuckets[Math.min(numaCount - 1, Math.max(0, targetNuma))];
        if (bucket.rootComplexes.length === 0) {
            bucket.rootComplexes.push({
                explicitNuma: bucket.numaIndex,
                pciSeg: nic.pciSeg,
                minBus: nic.pciBus,
                maxBus: nic.pciBus,
                minBusHex: nic.pciBusHex,
                maxBusHex: nic.pciBusHex,
                devices: [],
                activeNics: [],
                isSynthetic: nic.pciBus === null,
                isIoOnly: true,
            });
        }

        let chosenRc = bucket.rootComplexes[0];
        let bestScore = Infinity;
        for (const rc of bucket.rootComplexes) {
            const busDist = (nic.pciBus !== null && rc.minBus !== null)
                ? (nic.pciBus < rc.minBus ? rc.minBus - nic.pciBus : nic.pciBus > rc.maxBus ? nic.pciBus - rc.maxBus : 0)
                : 0;
            const score = busDist * 100 + rc.activeNics.length;
            if (score < bestScore) {
                bestScore = score;
                chosenRc = rc;
            }
        }
        chosenRc.activeNics.push({ ...nic, placementInferred: false });
    }

    const allRcsAfterKnown = getAllRcs();
    const numAllRcs = allRcsAfterKnown.length;
    const K = unlabelledNics.length;
    for (let k = 0; k < K; k += 1) {
        const rcPos = Math.min(numAllRcs - 1, Math.floor((k * numAllRcs) / K));
        allRcsAfterKnown[rcPos].rc.activeNics.push({
            ...unlabelledNics[k],
            placementInferred: true,
        });
    }

    // Finalize RC numbering, busRangeLabel, link gen/lanes, and NIC order within each RC
    let rcCounter = 0;
    const numaDomains = numaBuckets.map((bucket) => {
        const rootComplexes = bucket.rootComplexes.map((rc) => {
            rcCounter += 1;
            rc.activeNics.sort((a, b) => topoNaturalCompare(a.ibDevice || a.device, b.ibDevice || b.device));

            const gens = Array.from(new Set(rc.devices.map((d) => d.pciLinkGen).filter((v) => v !== null)));
            const lanes = Array.from(new Set(rc.devices.map((d) => d.pciLanes).filter((v) => v !== null)));
            const pciLinkGen = gens.length === 1 ? gens[0] : null;
            const pciLanes = lanes.length === 1 ? lanes[0] : null;

            let busRangeLabel = null;
            if (rc.minBus !== null) {
                const segPrefix = rc.pciSeg && rc.pciSeg !== '0000' ? `${rc.pciSeg}:` : '';
                busRangeLabel = rc.minBus === rc.maxBus
                    ? `${segPrefix}0x${rc.minBusHex}`
                    : `${segPrefix}0x${rc.minBusHex}–0x${rc.maxBusHex}`;
            }

            const allocCount = rc.devices.filter((d) => d.allocated).length;
            const totalCount = rc.devices.length;
            const domainKey = rc.isSynthetic
                ? `numa-${bucket.numaIndex}-rc-${rcCounter}`
                : `${rc.pciSeg || '0000'}:${rc.minBusHex}-${rc.maxBusHex}`;

            return {
                key: domainKey,
                rcNumber: rcCounter,
                numaIndex: bucket.numaIndex,
                busRangeLabel,
                minBus: rc.minBus,
                maxBus: rc.maxBus,
                pciLinkGen,
                pciLanes,
                allocCount,
                totalCount,
                devices: rc.devices,
                activeNics: rc.activeNics,
                isSynthetic: rc.isSynthetic,
                isIoOnly: rc.isIoOnly,
            };
        });
        return {
            numaIndex: bucket.numaIndex,
            rootComplexes,
        };
    });

    const rcShape = numaDomains.flatMap((nd) => (
        nd.rootComplexes.map((rc) => (
            `${nd.numaIndex}:${rc.allocCount}/${rc.totalCount}:${rc.pciLinkGen ?? ''}:${rc.pciLanes ?? ''}:${rc.activeNics.length}`
        ))
    ));

    const effAllocCount = allocatedAccel !== null
        ? Math.round(allocatedAccel)
        : devices.filter((d) => d.allocated).length;
    const effCapCount = capacityAccel !== null
        ? Math.max(Math.round(capacityAccel), effAllocCount)
        : Math.max(devices.length, effAllocCount);

    return {
        devices,
        numaCount,
        numaDerived,
        numaMemoryBytes,
        numaDomains,
        unassignedDevices,
        rcShape,
        allocatedAccel: effAllocCount,
        capacityAccel: effCapCount,
    };
}

function mergeGroupNicEntries(repNic, memberMatches, groupMembers) {
    const canonKey = repNic.synthetic ? '__synthetic__' : (repNic.ibDevice || repNic.device);
    const matchingEntries = [];
    for (let i = 0; i < groupMembers.length; i += 1) {
        const m = groupMembers[i];
        const match = memberMatches[i]?.find((x) => (
            repNic.synthetic ? x.synthetic : (!x.synthetic && (x.ibDevice || x.device) === canonKey)
        ));
        if (match) matchingEntries.push({ nodeName: m.nodeName, nic: match });
    }
    const vals = matchingEntries
        .map((x) => x.nic.observedGbps)
        .filter((v) => v !== null && v !== undefined && Number.isFinite(v));
    const meanGbps = vals.length > 0
        ? round3(vals.reduce((sum, v) => sum + v, 0) / vals.length)
        : repNic.observedGbps;

    const uniqueDevices = Array.from(new Set(matchingEntries.map((x) => x.nic.device).filter(Boolean)));
    const uniqueIbDevices = Array.from(new Set(matchingEntries.map((x) => x.nic.ibDevice).filter(Boolean)));
    const displayDevice = uniqueDevices.length === 1
        ? uniqueDevices[0]
        : (uniqueIbDevices.length === 1 ? uniqueIbDevices[0] : repNic.device);

    const uniqueMtus = Array.from(new Set(matchingEntries.map((x) => x.nic.mtuBytes).filter((v) => v !== null)))
        .sort((a, b) => a - b);
    const mtuLabel = uniqueMtus.length === 1
        ? `MTU ${formatCount(uniqueMtus[0])}`
        : (uniqueMtus.length > 1 ? `MTU ${uniqueMtus.map((m) => formatCount(m)).join('/')}` : null);

    const uniqueBdfs = Array.from(new Set(matchingEntries.map((x) => x.nic.pciBdf).filter(Boolean)));
    const perNodeNetdevs = uniqueDevices.length > 1
        ? matchingEntries.map((x) => `${x.nodeName}: ${x.nic.device}`).join(', ')
        : null;

    const tooltipParts = [
        displayDevice,
        repNic.hcaType ? `HCA ${repNic.hcaType}` : null,
        repNic.speedGbps !== null ? `${formatDecimal(repNic.speedGbps).replace(/\.00$/, '')}GbE` : null,
        mtuLabel,
        uniqueBdfs.length === 1 ? `PCI ${uniqueBdfs[0]}` : null,
        perNodeNetdevs ? `Interfaces: ${perNodeNetdevs}` : null,
        repNic.placementInferred ? 'Slot placement inferred across balanced RCs' : null,
        repNic.bypassInferred ? 'RDMA link active (kernel-bypass counters idle)' : null,
    ].filter(Boolean);

    return {
        ...repNic,
        displayDevice,
        mtuLabel,
        tooltip: tooltipParts.join(' · '),
        observedGbps: meanGbps,
        observedBps: meanGbps !== null ? (meanGbps * 1e9) / 8 : repNic.observedBps,
    };
}

/**
 * Build the hardware architecture & interconnect topology view model consumed by
 * HardwareTab from server telemetry and NIXL transport signals.
 */
export function buildHardwareTopologyModel(task, telemetry) {
    const serverTelemetry = telemetry?.server_telemetry ?? {};
    const runManifest = telemetry?.run_manifest ?? {};
    const forensics = telemetry?.forensics ?? {};
    const host = serverTelemetry?.host_metrics ?? serverTelemetry?.system ?? serverTelemetry?.node_metrics ?? {};

    const hwProfiles = Array.isArray(serverTelemetry?.hardware_profiles)
        ? serverTelemetry.hardware_profiles
        : [];
    const hwProfile = serverTelemetry?.hardware_profile ?? hwProfiles[0] ?? runManifest?.hardware_profile ?? null;
    const accelLabel = topoNonEmptyText(hwProfile?.ui?.labels?.metric_group)
        || topoNonEmptyText(hwProfile?.metric_group)
        || topoNonEmptyText(hwProfile?.display_name)
        || 'Accelerator';
    const topologyAllocationSource = normalizeAllocationTelemetry(serverTelemetry?.device_telemetry?.allocation).source;

    const rawPerPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : [];
    const perPodRows = rawPerPod.filter((pod) => pod && typeof pod === 'object' && !isBenchmarkRunnerPod(pod));

    const podsByNode = new Map();
    for (const pod of perPodRows) {
        const nodeName = topoNonEmptyText(pod.node);
        if (!nodeName) continue;
        if (!podsByNode.has(nodeName)) podsByNode.set(nodeName, []);
        podsByNode.get(nodeName).push({
            podName: topoNonEmptyText(pod.pod || pod.name),
            role: effectivePodRole(pod),
            allocated: nonNegMetric(firstFiniteMetric(pod.allocated_accelerators)),
        });
    }

    const rawPerNode = Array.isArray(serverTelemetry?.per_node)
        ? serverTelemetry.per_node.filter((row) => row && typeof row === 'object')
        : [];
    const fallbackNodeNames = [];
    const seenFallbackNodes = new Set();
    for (const source of [serverTelemetry?.nodes, host?.nodes]) {
        if (!Array.isArray(source)) continue;
        for (const name of source) {
            const cleaned = topoNonEmptyText(name);
            if (cleaned && !seenFallbackNodes.has(cleaned)) {
                seenFallbackNodes.add(cleaned);
                fallbackNodeNames.push(cleaned);
            }
        }
    }

    let perNodeRows = rawPerNode;
    if (perNodeRows.length === 0 && fallbackNodeNames.length > 0) {
        perNodeRows = fallbackNodeNames.map((node) => ({ node }));
    } else if (perNodeRows.length === 0 && podsByNode.size > 0) {
        perNodeRows = Array.from(podsByNode.entries()).map(([node, nodePods]) => {
            const servingRoles = Array.from(new Set(
                nodePods.map((p) => p.role).filter((r) => r && r !== 'epp' && r !== 'router'),
            ));
            const fallbackRoles = Array.from(new Set(nodePods.map((p) => p.role).filter(Boolean)));
            const allocSum = nodePods.reduce((sum, p) => sum + (p.allocated ?? 0), 0);
            return {
                node,
                roles: servingRoles.length > 0 ? servingRoles : fallbackRoles,
                pods: nodePods.map((p) => p.podName).filter(Boolean),
                allocated_accelerators: nodePods.some((p) => p.allocated !== null) ? allocSum : null,
            };
        });
    } else if (
        perNodeRows.length === 0
        && Array.isArray(serverTelemetry?.device_telemetry?.devices)
        && serverTelemetry.device_telemetry.devices.length > 0
    ) {
        const byNode = new Map();
        for (const dev of serverTelemetry.device_telemetry.devices) {
            if (!dev || typeof dev !== 'object') continue;
            const nodeName = topoNonEmptyText(dev.node);
            if (!nodeName) continue;
            if (!byNode.has(nodeName)) byNode.set(nodeName, []);
            byNode.get(nodeName).push(dev);
        }
        perNodeRows = Array.from(byNode.entries()).map(([node, devs]) => ({
            node,
            devices: devs,
            allocated_accelerators: devs.filter((d) => d.allocated).length,
            accelerator_capacity: devs.length,
        }));
    }

    const nixlView = buildNixlBandwidthView({ forensics, telemetry, analysisWindow: 'profiling' });
    const transport = resolveTopologyTransport(nixlView, forensics, perNodeRows);

    if (perNodeRows.length === 0) {
        return {
            available: false,
            accelLabel,
            headline: null,
            controlPlane: null,
            transport,
            groups: [],
            nodeTableNicsByNode: {},
            legend: {
                hasControlPlane: false,
                hasCpu: false,
                hasMemory: false,
                hasNumaDomains: false,
                hasPciDomains: false,
                hasSwitchBars: false,
                hasAllocatedDevices: false,
                hasIdleSlots: false,
                hasActiveNics: false,
            },
            fabricTitle: transport.fabricTitle,
            fabricMeta: '',
        };
    }

    const totalNodes = perNodeRows.length;
    const nodeTableNicsByNode = {};
    const nodeRecords = perNodeRows.map((row, idx) => {
        const nodeName = topoNonEmptyText(row?.node) || `node-${idx + 1}`;
        const nodePods = podsByNode.get(nodeName) || [];
        const rawRoles = Array.isArray(row?.roles)
            ? row.roles.map((r) => String(r || '').trim().toLowerCase()).filter(Boolean)
            : [];
        let roles = Array.from(new Set(rawRoles));
        if (roles.length === 0 && nodePods.length > 0) {
            const servingRoles = Array.from(new Set(
                nodePods.map((p) => p.role).filter((r) => r && r !== 'epp' && r !== 'router'),
            ));
            roles = servingRoles.length > 0
                ? servingRoles
                : Array.from(new Set(nodePods.map((p) => p.role).filter(Boolean)));
        }
        if (roles.length === 0) roles = ['worker'];
        roles.sort((a, b) => a.localeCompare(b));

        const podAllocSum = nodePods.some((p) => p.allocated !== null)
            ? nodePods.reduce((sum, p) => sum + (p.allocated ?? 0), 0)
            : null;

        const cpuSockets = topoPositiveFinite(row?.cpu_sockets);
        const cpuModel = topoNonEmptyText(row?.cpu_model);
        const cpuCoresPerSocket = topoPositiveFinite(row?.cpu_cores_per_socket);
        const cpuLogicalThreads = topoPositiveFinite(row?.cpu_logical_threads);
        const cpuCapCores = firstFiniteMetric(row?.cpu_capacity_cores);
        const arch = topoNonEmptyText(row?.architecture);
        const ramBytes = topoPositiveFinite(row?.memory_capacity_bytes, row?.memory_total_bytes);
        const ramGib = ramBytes !== null ? ramBytes / TOPO_BYTES_PER_GIB : null;
        const ramBucketGib = ramGib !== null
            ? (ramGib >= 64 ? Math.round(ramGib / 8) * 8 : Math.round(ramGib))
            : null;
        const accelModel = topoNonEmptyText(row?.accelerator_model)
            || (perNodeRows.length === 1 ? topoNonEmptyText(serverTelemetry?.accelerator_summary) : null);

        const { activeNics, tableNicNames } = selectNodeActiveNics(row, transport, totalNodes);
        nodeTableNicsByNode[nodeName] = tableNicNames;

        const {
            devices,
            numaCount,
            numaDerived,
            numaMemoryBytes,
            numaDomains,
            unassignedDevices,
            rcShape,
            allocatedAccel,
            capacityAccel,
        } = buildNodeTopologyLayout(row, accelLabel, podAllocSum, activeNics, topologyAllocationSource);

        const effectiveThreads = cpuLogicalThreads ?? cpuCapCores;
        const fingerprint = JSON.stringify({
            roles,
            cpuSockets: cpuSockets !== null ? Math.round(cpuSockets) : null,
            cpuModel: (cpuModel || '').toLowerCase(),
            cpuCoresPerSocket: cpuCoresPerSocket !== null ? Math.round(cpuCoresPerSocket) : null,
            cpuThreads: effectiveThreads !== null ? Math.round(effectiveThreads) : null,
            arch: (arch || '').toLowerCase(),
            ramBucketGib,
            numaCount,
            accelModel: (accelModel || '').toLowerCase(),
            allocatedAccel,
            capacityAccel,
            rcShape,
            activeNicSig: activeNics
                .map((n) => ({
                    transport: n.transportTag,
                    speed: n.speedGbps !== null ? Math.round(n.speedGbps * 10) / 10 : null,
                    hcaType: (n.hcaType || '').toLowerCase() || null,
                    rdma: Boolean(n.isRdma),
                    synthetic: Boolean(n.synthetic),
                }))
                .sort((a, b) => (
                    (a.transport || '').localeCompare(b.transport || '')
                    || (a.speed ?? -1) - (b.speed ?? -1)
                    || (a.hcaType || '').localeCompare(b.hcaType || '')
                    || (Number(a.rdma) - Number(b.rdma))
                    || (Number(a.synthetic) - Number(b.synthetic))
                )),
        });

        const nodeRxMean = nonNegMetric(firstFiniteMetric(row?.network_receive_bytes_per_second?.mean, row?.network_receive_bytes_per_second));
        const nodeTxMean = nonNegMetric(firstFiniteMetric(row?.network_transmit_bytes_per_second?.mean, row?.network_transmit_bytes_per_second));
        const nodeNetBps = (nodeRxMean !== null || nodeTxMean !== null) ? ((nodeRxMean ?? 0) + (nodeTxMean ?? 0)) : null;

        return {
            nodeName,
            roles,
            cpuSockets: cpuSockets !== null ? Math.round(cpuSockets) : null,
            cpuModel,
            cpuCoresPerSocket: cpuCoresPerSocket !== null ? Math.round(cpuCoresPerSocket) : null,
            cpuLogicalThreads: cpuLogicalThreads !== null ? Math.round(cpuLogicalThreads) : null,
            cpuCapCores,
            arch,
            ramBytes,
            numaNodes: numaCount,
            numaDerived,
            numaMemoryBytes,
            accelModel,
            allocatedAccel,
            capacityAccel,
            devices,
            numaDomains,
            unassignedDevices,
            activeNics,
            nodeNetBps,
            fingerprint,
        };
    });

    // Control / Routing Plane header model (telemetry-derived)
    const eppPods = perPodRows.filter((p) => {
        const role = effectivePodRole(p);
        return role === 'epp' || role === 'router';
    });
    const workerNodeSet = new Set(nodeRecords.map((r) => r.nodeName));
    const routerNodes = Array.from(new Set(
        eppPods
            .map((p) => topoNonEmptyText(p.node))
            .filter((n) => n && !workerNodeSet.has(n)),
    ));
    const clusterName = topoNonEmptyText(
        serverTelemetry?.cluster_name
        || runManifest?.target?.cluster_name
        || task?.cluster_name,
    );
    const namespace = topoNonEmptyText(
        serverTelemetry?.namespace
        || runManifest?.target?.namespace
        || task?.namespace,
    );
    const topoModeRaw = topoNonEmptyText(
        serverTelemetry?.topology_mode
        || runManifest?.target?.topology_mode,
    );
    const topologyModeLabel = topoModeRaw ? displayName(topoModeRaw) : null;
    const controlTitle = routerNodes.length > 0
        ? `${routerNodes[0]} — Control / Routing Plane`
        : (clusterName || namespace)
            ? `${clusterName || namespace} — Control / Routing Plane`
            : 'Control / Routing Plane';
    const controlSubtitle = [
        eppPods.length > 0 ? `EPP / Gateway (${formatCount(eppPods.length)} ${eppPods.length === 1 ? 'pod' : 'pods'})` : null,
        topologyModeLabel,
        namespace && (routerNodes.length > 0 || clusterName) ? namespace : null,
    ].filter(Boolean).join(' · ') || 'Cluster Scheduling & Routing';
    const controlPlane = {
        title: controlTitle,
        subtitle: controlSubtitle,
    };

    const groupedMap = new Map();
    for (const rec of nodeRecords) {
        if (!groupedMap.has(rec.fingerprint)) groupedMap.set(rec.fingerprint, []);
        groupedMap.get(rec.fingerprint).push(rec);
    }

    const groups = Array.from(groupedMap.values()).map((members) => {
        const rep = members[0];
        const count = members.length;
        const nodeNames = members.map((m) => m.nodeName);
        const roleLabels = rep.roles.map(topoRoleDisplayLabel);
        const roleText = roleLabels.join(' + ');

        const visibleNodes = nodeNames.slice(0, TOPO_MAX_GROUP_HEADER_NODES).join(', ');
        const overflowCount = count - TOPO_MAX_GROUP_HEADER_NODES;
        const headerTitle = count === 1
            ? `${nodeNames[0]} — ${roleText} Node`
            : `${formatCount(count)}× ${roleText} Nodes — ${visibleNodes}${overflowCount > 0 ? ` (+${formatCount(overflowCount)} more)` : ''}`;

        const memberNicsList = members.map((m) => m.activeNics);
        const hasCpuTier = Boolean(rep.cpuSockets || rep.cpuModel || rep.cpuLogicalThreads !== null || rep.cpuCapCores !== null);
        const splitBy = rep.cpuSockets || rep.numaNodes || 1;
        const totalThreads = rep.cpuLogicalThreads ?? rep.cpuCapCores;
        const threadsPerSock = totalThreads !== null ? Math.round(totalThreads / splitBy) : null;

        // Build merged NUMA domains + stacked Root Complexes + co-located NICs
        const mergedNumaDomains = rep.numaDomains.map((nd, numaIdx) => {
            const explicitMem = rep.numaMemoryBytes[numaIdx];
            const dimmLabel = explicitMem !== undefined && explicitMem !== null
                ? `DIMM NUMA ${nd.numaIndex} (${formatBytes(explicitMem)})`
                : (rep.ramBytes !== null
                    ? `DIMM NUMA ${nd.numaIndex} (~${formatBytes(rep.ramBytes / rep.numaNodes)})`
                    : null);

            const cpuTitle = `CPU ${nd.numaIndex}: ${rep.cpuModel || 'Host CPU'}`;
            let cpuSubtitle;
            if (rep.cpuCoresPerSocket && threadsPerSock && threadsPerSock >= rep.cpuCoresPerSocket) {
                cpuSubtitle = `${formatCount(rep.cpuCoresPerSocket)}C / ${formatCount(threadsPerSock)}T · NUMA ${nd.numaIndex}`;
            } else if (rep.cpuCoresPerSocket) {
                cpuSubtitle = `${formatCount(rep.cpuCoresPerSocket)}C · NUMA ${nd.numaIndex}`;
            } else if (threadsPerSock !== null) {
                cpuSubtitle = `${formatCount(threadsPerSock)} vCPU · NUMA ${nd.numaIndex}`;
            } else {
                cpuSubtitle = [`NUMA ${nd.numaIndex}`, rep.arch].filter(Boolean).join(' · ');
            }

            const rootComplexes = nd.rootComplexes.map((rc, rcIdxWithinNuma) => {
                const memberBusRanges = members
                    .map((m) => m.numaDomains[numaIdx]?.rootComplexes[rcIdxWithinNuma]?.busRangeLabel)
                    .filter(Boolean);
                const uniqueRanges = Array.from(new Set(memberBusRanges));
                const uniformBus = uniqueRanges.length === 1;

                let label;
                let tooltip;
                if (rc.isSynthetic) {
                    label = `PCIe Root Complex ${rc.rcNumber}`;
                    tooltip = `PCIe Root Complex ${rc.rcNumber} (NUMA ${nd.numaIndex} bus)`;
                } else if (uniformBus) {
                    label = `PCIe Root Complex ${rc.rcNumber} (Bus ${uniqueRanges[0]})`;
                    tooltip = label;
                } else {
                    label = `PCIe Root Complex ${rc.rcNumber}`;
                    tooltip = members
                        .map((m) => `${m.nodeName}: ${m.numaDomains[numaIdx]?.rootComplexes[rcIdxWithinNuma]?.busRangeLabel || '—'}`)
                        .join(', ');
                }

                const mergedRcNics = rc.activeNics.map((nic) => mergeGroupNicEntries(nic, memberNicsList, members));
                const childCount = rc.devices.length + mergedRcNics.length;
                const upstreamLanes = childCount >= 2
                    ? deriveSwitchUpstreamLanes(rc.devices, mergedRcNics, rc.pciLanes)
                    : rc.pciLanes;
                const switchLabel = buildSwitchBarLabel(
                    childCount,
                    rc.pciLinkGen,
                    upstreamLanes,
                );
                const switchTooltip = buildSwitchBarTooltip(
                    childCount,
                    rc.pciLinkGen,
                    upstreamLanes,
                    rc.pciLanes,
                    switchLabel,
                );

                return {
                    key: rc.key,
                    rcNumber: rc.rcNumber,
                    numaIndex: nd.numaIndex,
                    label,
                    tooltip,
                    switchLabel,
                    switchTooltip,
                    busRangeLabel: uniformBus ? uniqueRanges[0] : null,
                    pciLinkGen: rc.pciLinkGen,
                    pciLanes: rc.pciLanes,
                    upstreamLanes,
                    allocCount: rc.allocCount,
                    totalCount: rc.totalCount,
                    devices: rc.devices,
                    activeNics: mergedRcNics,
                    isSynthetic: rc.isSynthetic,
                    isIoOnly: rc.isIoOnly,
                };
            });

            return {
                numaIndex: nd.numaIndex,
                dimmLabel,
                cpuTitle: hasCpuTier ? cpuTitle : null,
                cpuSubtitle: hasCpuTier ? cpuSubtitle : null,
                rootComplexes,
            };
        });

        // Backward-compatible flattened pciDomains list (all RCs + optional __unassigned__)
        const mergedPciDomains = mergedNumaDomains
            .flatMap((nd) => nd.rootComplexes)
            .filter((rc) => !rc.isSynthetic)
            .map((rc) => ({
                key: rc.key,
                label: rc.label,
                tooltip: rc.tooltip,
                switchLabel: rc.switchLabel,
                switchTooltip: rc.switchTooltip,
                upstreamLanes: rc.upstreamLanes,
                numaIndex: rc.numaIndex,
                devices: rc.devices,
                activeNics: rc.activeNics,
            }));

        if (rep.unassignedDevices.length > 0) {
            mergedPciDomains.push({
                key: '__unassigned__',
                label: 'Unassigned Slots',
                tooltip: 'Unallocated accelerator slots without reported PCI bus domain',
                devices: rep.unassignedDevices,
                activeNics: [],
            });
        }

        // Aggregate per-NIC observed throughput across group nodes by canonical NIC identity
        const mergedActiveNics = rep.activeNics
            .map((nic) => mergeGroupNicEntries(nic, memberNicsList, members))
            .sort((a, b) => (
                (b.observedGbps ?? -1) - (a.observedGbps ?? -1)
                || (b.speedGbps ?? -1) - (a.speedGbps ?? -1)
                || topoNaturalCompare(a.displayDevice || a.device, b.displayDevice || b.device)
            ));

        // Build concise per-node spec subtitle
        let cpuSummary = null;
        if (rep.cpuSockets && rep.cpuModel) {
            const coresNote = rep.cpuCoresPerSocket
                ? ` (${formatCount(rep.cpuSockets * rep.cpuCoresPerSocket)}C${totalThreads && totalThreads >= rep.cpuSockets * rep.cpuCoresPerSocket ? ` / ${formatCount(totalThreads)}T` : ''})`
                : totalThreads !== null
                    ? ` (${formatCount(totalThreads)} vCPU)`
                    : '';
            cpuSummary = `${formatCount(rep.cpuSockets)}× ${rep.cpuModel}${coresNote}`;
        } else if (rep.cpuModel) {
            cpuSummary = totalThreads !== null
                ? `${rep.cpuModel} (${formatCount(totalThreads)} vCPU)`
                : rep.cpuModel;
        } else if (totalThreads !== null) {
            cpuSummary = `${formatCount(totalThreads)} vCPU${rep.arch ? ` · ${rep.arch}` : ''}`;
        }
        const ramSummary = rep.ramBytes !== null ? `${formatBytes(rep.ramBytes)} RAM` : null;
        let accelSummary = null;
        if (rep.allocatedAccel > 0 || rep.capacityAccel > 0) {
            const modelText = rep.accelModel || accelLabel;
            accelSummary = rep.capacityAccel > rep.allocatedAccel
                ? `${formatCount(rep.allocatedAccel)}/${formatCount(rep.capacityAccel)}× ${modelText}`
                : `${formatCount(rep.allocatedAccel)}× ${modelText}`;
        }
        const realNics = mergedActiveNics.filter((n) => !n.synthetic);
        const activeNicSummary = realNics.length > 0
            ? `${formatCount(realNics.length)}× ${realNics[0].transportTag} (${realNics.map((n) => n.displayDevice || n.device).slice(0, 3).join(', ')}${realNics.length > 3 ? ` +${realNics.length - 3}` : ''})`
            : `${transport.shortLabel} Data Plane`;

        const specSubtitle = [cpuSummary, ramSummary, accelSummary, activeNicSummary]
            .filter(Boolean)
            .join(' | ');

        return {
            fingerprint: rep.fingerprint,
            roles: rep.roles,
            roleText,
            count,
            nodeNames,
            allNodeNamesTooltip: nodeNames.join(', '),
            headerTitle,
            specSubtitle,
            cpuSockets: rep.cpuSockets,
            cpuModel: rep.cpuModel,
            cpuCoresPerSocket: rep.cpuCoresPerSocket,
            cpuLogicalThreads: rep.cpuLogicalThreads,
            cpuCapCores: rep.cpuCapCores,
            arch: rep.arch,
            ramBytes: rep.ramBytes,
            numaNodes: rep.numaNodes,
            numaDerived: rep.numaDerived,
            numaMemoryBytes: rep.numaMemoryBytes,
            numaDomains: mergedNumaDomains,
            unassignedDevices: rep.unassignedDevices,
            accelModel: rep.accelModel,
            allocatedAccel: rep.allocatedAccel,
            capacityAccel: rep.capacityAccel,
            devices: rep.devices,
            pciDomains: mergedPciDomains,
            activeNics: mergedActiveNics,
        };
    });

    groups.sort((a, b) => (
        topoGroupSortRank(a.roles) - topoGroupSortRank(b.roles)
        || b.count - a.count
        || a.nodeNames[0].localeCompare(b.nodeNames[0])
    ));

    const totalAlloc = nodeRecords.reduce((sum, r) => sum + r.allocatedAccel, 0);
    const totalCap = nodeRecords.reduce((sum, r) => sum + r.capacityAccel, 0);
    const uniqueModels = Array.from(new Set(nodeRecords.map((r) => r.accelModel).filter(Boolean)));
    const accelModelShort = uniqueModels.length === 1 ? uniqueModels[0] : accelLabel;

    const headlineParts = [];
    if (totalAlloc > 0 || totalCap > 0) {
        const capClause = totalCap > totalAlloc ? ` / ${formatCount(totalCap)} capacity` : '';
        headlineParts.push(`${formatCount(totalAlloc)}× ${accelModelShort} allocated${capClause}`);
    }
    headlineParts.push(transport.label);
    const headline = `${formatCount(totalNodes)}× Serving ${totalNodes === 1 ? 'Node' : 'Nodes'} (${headlineParts.join(' · ')})`;

    const legend = {
        hasControlPlane: true,
        hasCpu: groups.some((g) => Boolean(g.cpuSockets || g.cpuModel || g.cpuLogicalThreads !== null || g.cpuCapCores !== null)),
        hasMemory: groups.some((g) => Boolean(g.ramBytes !== null || g.numaMemoryBytes.length > 0)),
        hasNumaDomains: groups.some((g) => g.numaDomains.length > 0),
        hasPciDomains: groups.some((g) => g.pciDomains.some((d) => d.key !== '__unassigned__')),
        hasSwitchBars: groups.some((g) => g.numaDomains.some((nd) => nd.rootComplexes.length > 0)),
        hasAllocatedDevices: groups.some((g) => g.devices.some((d) => d.allocated)),
        hasIdleSlots: groups.some((g) => g.capacityAccel > g.allocatedAccel || g.devices.some((d) => !d.allocated)),
        hasActiveNics: groups.some((g) => g.activeNics.length > 0),
    };

    // Bottom Data Plane Fabric Banner metadata
    const allRealNics = nodeRecords.flatMap((r) => r.activeNics.filter((n) => !n.synthetic));
    const speeds = Array.from(new Set(allRealNics.map((n) => n.speedGbps).filter((v) => v !== null)));
    const mtus = Array.from(new Set(allRealNics.map((n) => n.mtuBytes).filter((v) => v !== null))).sort((a, b) => a - b);
    const speedMtuParts = [];
    if (speeds.length === 1) speedMtuParts.push(`${formatDecimal(speeds[0]).replace(/\.00$/, '')}GbE`);
    else if (speeds.length > 1) speedMtuParts.push(`${speeds.map((s) => `${formatDecimal(s).replace(/\.00$/, '')}G`).join('/')} Fabric`);
    if (mtus.length === 1) speedMtuParts.push(`MTU ${formatCount(mtus[0])}`);
    else if (mtus.length > 1) speedMtuParts.push(`MTU ${mtus.map((m) => formatCount(m)).join('/')}`);
    const uniformSpeedMtu = speedMtuParts.join(' · ') || null;

    const activePortSummary = allRealNics.length > 0
        ? `${formatCount(allRealNics.length)} active ${allRealNics.length === 1 ? 'NIC' : 'NICs'} across ${formatCount(totalNodes)} ${totalNodes === 1 ? 'node' : 'nodes'}`
        : null;

    const totalNodeNetBps = nodeRecords.reduce((sum, r) => sum + (r.nodeNetBps ?? 0), 0);
    const aggNodeNetGbps = nodeRecords.some((r) => r.nodeNetBps !== null) && totalNodeNetBps > 0
        ? round3((totalNodeNetBps * 8) / 1e9)
        : null;
    const totalRealNicGbps = allRealNics.reduce((sum, n) => sum + (n.observedGbps ?? 0), 0);

    let throughputSummary = null;
    if (transport.nixlMeanGbps !== null && transport.nixlMeanGbps > 0) {
        throughputSummary = `NIXL Mean ${formatDecimal(transport.nixlMeanGbps)} Gb/s`;
    } else if (totalRealNicGbps > 0) {
        throughputSummary = `Active NIC Mean ${formatDecimal(totalRealNicGbps)} Gb/s`;
    } else if (aggNodeNetGbps !== null) {
        throughputSummary = `Aggregate Mean ${formatDecimal(aggNodeNetGbps)} Gb/s`;
    }

    const ratioEvidence = (
        transport.kernelRatio !== null
        && transport.nixlMeanGbps !== null
        && transport.nixlMeanGbps > 0
    )
        ? `Kernel/NIXL Ratio ${formatDecimal(transport.kernelRatio)}`
        : null;

    const fabricMeta = [uniformSpeedMtu, activePortSummary, throughputSummary, ratioEvidence]
        .filter(Boolean)
        .join(' · ');

    return {
        available: true,
        accelLabel,
        headline,
        controlPlane,
        transport,
        groups,
        nodeTableNicsByNode,
        legend,
        fabricTitle: transport.fabricTitle,
        fabricMeta,
    };
}

const ALERT_TEXT_MAX_LEN = 90;
const ALERT_MAX_PER_SECTION = 5;

const ALERT_LEGACY_ANCHOR_REMAPS = Object.freeze({
    's-cache-turns': 's-kvreuse',
});

const ALERT_TAB_FALLBACK_ANCHORS = Object.freeze({
    overview: 'o-perf',
    serving: 's-latency',
    transfer: 'dt-nixl',
    workload: 'w-conc',
    requests: 'r-errors',
    system: 'y-cpu',
    hardware: 'h-topology',
});

function scrubAlertText(raw) {
    const cleaned = String(raw ?? '')
        .replace(/\b(?:vllm|sglang|trtllm):\s*/gi, '')
        .replace(/\b(?:vllm|sglang|trtllm)\b/gi, 'engine')
        .replace(/--kv-cache-metrics-sample\S*/gi, 'KV sample flag')
        .replace(/\s+/g, ' ')
        .trim();
    return cleaned;
}

function truncateAlertText(raw) {
    const cleaned = scrubAlertText(raw);
    if (!cleaned) return '';
    if (cleaned.length <= ALERT_TEXT_MAX_LEN) return cleaned;
    return `${cleaned.slice(0, ALERT_TEXT_MAX_LEN - 3).trimEnd()}...`;
}

function cleanFindingValue(raw) {
    const text = scrubAlertText(raw);
    if (!text || text === '—' || text.toUpperCase() === 'N/A') return '';
    return text;
}

function formatAlertShareValue(rawVal, scope) {
    const text = cleanFindingValue(rawVal);
    if (!text) return scope;
    const match = text.match(/^(.+?)\s*(\([^)]*\))$/);
    if (match) {
        return `${match[1].trim()} of ${scope} ${match[2].trim()}`;
    }
    return `${text} of ${scope}`;
}

function formatRolePrefix(role) {
    const r = String(role || '').trim().toLowerCase();
    if (r === 'prefill') return 'Prefill ';
    if (r === 'decode') return 'Decode ';
    if (r === 'both') return 'P/D ';
    return '';
}

function parsePercentNumber(raw) {
    const match = String(raw ?? '').match(/(-?\d+(?:\.\d+)?)\s*%/);
    if (!match) return null;
    const num = Number(match[1]);
    return Number.isFinite(num) ? num : null;
}

function extractPodSplitSuffix(finding) {
    const ev = Array.isArray(finding?.evidence) ? finding.evidence : [];
    const role = String(finding?.role || '').trim().toLowerCase();
    let candidate = null;
    if (role === 'prefill' || role === 'decode') {
        candidate = ev.find((line) => typeof line === 'string' && line.toLowerCase().includes(`${role} split`));
    }
    if (!candidate) {
        candidate = ev.find((line) => typeof line === 'string' && /\bsplit\b/i.test(line))
            || ev.find((line) => typeof line === 'string' && /\d+%\s*\/\s*\d+%/.test(line));
    }
    if (!candidate) return '';
    const match = candidate.match(/(\d+%)\s*\/\s*(\d+%)/);
    return match ? ` (${match[1]} vs ${match[2]})` : '';
}

function resolveAlertAnchor(finding, defaultAnchor = 'o-perf') {
    const rawAnchor = String(finding?.anchor || '').trim().replace(/^#/, '');
    if (rawAnchor) {
        return ALERT_LEGACY_ANCHOR_REMAPS[rawAnchor] || rawAnchor;
    }
    const code = String(finding?.code || '').trim();
    if (/kv_pressure|kv_cache/i.test(code)) return 's-cache';
    if (/queue/i.test(code)) return 's-saturation';
    if (/error_rate/i.test(code)) return 'r-errors';
    if (/pod_skew/i.test(code)) return 's-pods';
    if (/cache_miss|cache_gap/i.test(code)) return 's-routing';
    const tab = String(finding?.tab || '').trim().toLowerCase();
    return ALERT_TAB_FALLBACK_ANCHORS[tab] || defaultAnchor;
}

function resolveDominantStageLabel(finding) {
    const metricAndTitle = `${finding?.metric || ''} ${finding?.title || ''}`.toLowerCase();
    const role = String(finding?.role || '').trim().toLowerCase();
    if (metricAndTitle.includes('decode')) {
        return role === 'decode' ? 'Decode (D) Time' : 'Decode Time';
    }
    if (metricAndTitle.includes('prefill')) {
        return role === 'prefill' ? 'Prefill (P) Time' : 'Prefill Time';
    }
    if (metricAndTitle.includes('queue')) return 'Queue Wait';
    if (metricAndTitle.includes('kv_transfer')) return 'KV Transfer (NIXL)';
    return 'Dominant stage';
}

function resolveConfiguredErrorRateSlo(task, runManifest) {
    return firstFiniteMetric(
        task?.simulation?.backend_options?.error_rate_slo,
        task?.backend_options?.error_rate_slo,
        runManifest?.replay?.backend_options?.error_rate_slo,
        runManifest?.slo?.error_rate_pct,
    );
}

function formatErrorRateBullet(displayVal, numericErrPct, configuredErrSlo) {
    if (
        configuredErrSlo !== null
        && configuredErrSlo >= 0
        && numericErrPct !== null
        && numericErrPct > configuredErrSlo
    ) {
        const sloLabel = Number.isInteger(configuredErrSlo * 10)
            ? configuredErrSlo.toFixed(1)
            : String(configuredErrSlo);
        return `Error rate: ${displayVal} (exceeds ${sloLabel}% SLO)`;
    }
    return `Error rate: ${displayVal} of requests`;
}

function normalizeSaturationTimeSlices(rawBuckets, runErrorRatePct) {
    const buckets = Array.isArray(rawBuckets) ? rawBuckets : [];
    const slices = new Map();
    const reconciledRoles = new Set();

    const recordCell = (rawRole, bucketIdx, cell, fallbackIdx) => {
        if (!cell || typeof cell !== 'object') return;
        const roleKey = String(rawRole || 'worker').toLowerCase();
        if (['epp', 'client', 'runner'].includes(roleKey)) return;

        const sliceKey = String(toFiniteNumber(bucketIdx) ?? fallbackIdx);
        let slice = slices.get(sliceKey);
        if (!slice) {
            slice = { hasError: false, hasEvicting: false };
            slices.set(sliceKey, slice);
        }

        const kvPct = clampPercent(cell.kv_cache_pct ?? cell.kv_pct);
        const waiting = toFiniteNumber(cell.waiting);
        const preemptions = toFiniteNumber(cell.preemptions) ?? 0;
        const failed = toFiniteNumber(cell.failed_requests ?? cell.client_failed_requests) ?? 0;
        const bucketTotal = cell.total_requests != null ? toFiniteNumber(cell.total_requests) : null;
        const explicitBucketErrPct = cell.error_rate_pct != null ? toFiniteNumber(cell.error_rate_pct) : null;
        let status = String(cell.state ?? cell.status ?? 'healthy').toLowerCase();

        if (status === 'error') {
            let isOutage = false;
            if (explicitBucketErrPct !== null) {
                isOutage = failed >= 2 && explicitBucketErrPct >= 50;
            } else if (bucketTotal !== null && bucketTotal > 0) {
                isOutage = failed >= 2 && (failed / bucketTotal) >= 0.5;
            } else {
                isOutage = failed >= 2 && runErrorRatePct >= 50;
            }
            if (!isOutage) {
                status = preemptions > 0
                    ? 'evicting'
                    : (kvPct !== null && kvPct >= 90
                        ? 'kv_pressure'
                        : (waiting !== null && waiting > 0 ? 'queueing' : 'healthy'));
            }
        }

        if (status === 'error') slice.hasError = true;
        if (status === 'evicting') slice.hasEvicting = true;

        const runningSource = typeof cell.running_source === 'string' ? cell.running_source : '';
        if (runningSource === 'burst_reconciled' || runningSource === 'counter_reconciled') {
            reconciledRoles.add(roleKey);
        }
    };

    const isFlatList = buckets.some((item) => item && typeof item === 'object' && !item.roles && item.role);
    if (isFlatList) {
        buckets.forEach((cell, idx) => {
            if (!cell || typeof cell !== 'object') return;
            recordCell(cell.role || 'worker', cell.bucket_index, cell, idx);
        });
    } else {
        buckets.forEach((bucket, idx) => {
            if (!bucket || typeof bucket !== 'object') return;
            const rolesMap = bucket.roles && typeof bucket.roles === 'object' ? bucket.roles : {};
            Object.entries(rolesMap).forEach(([role, cell]) => {
                recordCell(role, bucket.bucket_index, cell, idx);
            });
        });
    }

    let errorSlices = 0;
    let evictingSlices = 0;
    for (const slice of slices.values()) {
        if (slice.hasError) errorSlices += 1;
        if (slice.hasEvicting) evictingSlices += 1;
    }

    return {
        totalSlices: slices.size,
        errorSlices,
        evictingSlices,
        reconciledRoles,
    };
}

/**
 * Resolve concise, deduplicated chart/panel alert badges across all Trace Replayer tabs
 * from bottleneck findings and data sanity anomaly checks.
 */
export function buildSimulationSectionAlerts(task, telemetry, analysisWindow = 'profiling') {
    if (!telemetry || typeof telemetry !== 'object') return {};

    const forensics = telemetry.forensics && typeof telemetry.forensics === 'object' ? telemetry.forensics : {};
    const cs = telemetry.client_series && typeof telemetry.client_series === 'object' ? telemetry.client_series : {};
    const rawSt = telemetry.server_telemetry && typeof telemetry.server_telemetry === 'object'
        ? telemetry.server_telemetry
        : null;
    const st = rawSt || {};
    const runManifest = telemetry.run_manifest && typeof telemetry.run_manifest === 'object' ? telemetry.run_manifest : {};
    const winKey = analysisWindow === 'full' ? 'full' : 'profiling';
    const winClient = cs.windows?.[winKey] || cs.windows?.profiling || cs.windows?.full || null;
    const srvSummary = st.summary && typeof st.summary === 'object' ? st.summary : {};
    const srvAvailable = Boolean(
        rawSt
        && Object.keys(rawSt).length > 0
        && rawSt.available !== false
        && rawSt.status !== 'unavailable',
    );
    const configuredErrSlo = resolveConfiguredErrorRateSlo(task, runManifest);

    const sectionMaps = new Map();
    const addAlert = (sectionId, { severity, message, key }) => {
        if (!sectionId) return;
        const sev = severity === 'critical' || severity === 'warning' ? severity : null;
        if (!sev) return;
        const msg = truncateAlertText(message);
        if (!msg) return;
        const dedupKey = (typeof key === 'string' && key.trim()) ? key.trim() : msg.toLowerCase();
        let map = sectionMaps.get(sectionId);
        if (!map) {
            map = new Map();
            sectionMaps.set(sectionId, map);
        }
        const existing = map.get(dedupKey);
        if (existing) {
            if (sev === 'critical' && existing.severity !== 'critical') {
                existing.severity = 'critical';
            }
            return;
        }
        map.set(dedupKey, { severity: sev, message: msg, key: dedupKey, _idx: map.size });
    };

    // (A) Bottleneck findings mapped to canonical chart sections + Overview mirrors
    const findings = Array.isArray(forensics.findings) ? forensics.findings : [];
    const rvc = forensics.routing_vs_cache && typeof forensics.routing_vs_cache === 'object'
        ? forensics.routing_vs_cache
        : null;

    for (const finding of findings) {
        if (!finding || typeof finding !== 'object') continue;
        const sev = finding.severity === 'critical' || finding.severity === 'warning' ? finding.severity : null;
        if (!sev) continue;

        const code = String(finding.code || '').trim();
        const val = cleanFindingValue(finding.value);
        const rolePrefix = formatRolePrefix(finding.role);

        let primary = null;
        let mirrors = [];
        let key = null;
        let message = '';

        switch (code) {
        case 'ttft_gateway_overhead':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf'];
            key = 'ttft_gateway';
            message = `External Gateway: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_epp_overhead':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf'];
            key = 'ttft_epp';
            message = `EPP overhead: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_in_cluster_routing':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf'];
            key = 'ttft_routing';
            message = `In-cluster P/D routing: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_prefill_api_overhead':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf'];
            key = 'ttft_prefill_api';
            message = `Prefill API overhead: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_queue_share':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf', 'o-conc'];
            key = 'ttft_queue';
            message = `${rolePrefix ? `${rolePrefix}queue wait` : 'Queue wait'}: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_decode_handoff':
            primary = 's-ttft-decomp';
            mirrors = ['o-perf'];
            key = 'ttft_handoff';
            message = `Decode handoff: ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'ttft_kv_transfer_share':
            primary = 'dt-nixl';
            mirrors = ['o-perf'];
            key = 'ttft_kv_xfer';
            message = `KV transfer (NIXL): ${formatAlertShareValue(val, 'TTFT')}`;
            break;
        case 'high_ttft':
            primary = resolveAlertAnchor(finding, 's-ttft-decomp');
            mirrors = ['o-perf'];
            key = 'high_ttft';
            message = val ? `High TTFT: ${val}` : 'High TTFT latency';
            break;
        case 'high_tpot':
            primary = 's-latency';
            mirrors = ['o-perf'];
            key = 'high_tpot';
            message = val ? `High TPOT: ${val}` : 'High TPOT latency';
            break;
        case 'e2e_client_gateway_overhead':
            primary = 's-latency';
            mirrors = ['o-perf'];
            key = 'e2e_gateway';
            message = `Client/gateway overhead: ${formatAlertShareValue(val, 'E2E')}`;
            break;
        case 'e2e_non_compute_overhead':
            primary = 's-latency';
            mirrors = ['o-perf'];
            key = 'e2e_non_compute';
            message = `Non-compute overhead: ${formatAlertShareValue(val, 'E2E')}`;
            break;
        case 'stage_dominance':
            primary = resolveAlertAnchor(finding, 's-latency');
            key = 'stage_dominance';
            message = `${resolveDominantStageLabel(finding)}: ${formatAlertShareValue(val, 'E2E')}`;
            break;
        case 'stage_shift':
            primary = 's-latency';
            key = 'stage_shift';
            message = val ? `Peak-window bottleneck shift: ${val}` : 'Peak-window bottleneck shift detected';
            break;
        case 'queue_wait':
            primary = resolveAlertAnchor(finding, 's-saturation');
            mirrors = ['o-conc'];
            key = 'queue_wait';
            message = val
                ? `${rolePrefix ? `${rolePrefix}queue wait` : 'Queue wait'}: ${val}`
                : `${rolePrefix ? `${rolePrefix}queue wait` : 'Queue wait'} bottleneck`;
            break;
        case 'kv_pressure':
            primary = resolveAlertAnchor(finding, 's-cache');
            mirrors = ['o-conc'];
            key = primary === 's-evict' ? 'kv_preemptions' : 'kv_pressure';
            message = val ? `KV cache pressure: ${val}` : 'KV cache pressure detected';
            break;
        case 'pod_skew': {
            primary = 's-pods';
            key = 'pod_skew';
            const splitSuffix = extractPodSplitSuffix(finding);
            const skewLabel = rolePrefix ? `${rolePrefix}pod skew` : 'Pod skew';
            message = val ? `${skewLabel}: ${val}${splitSuffix}` : `${skewLabel} detected`;
            break;
        }
        case 'cache_miss_gap': {
            primary = 's-routing';
            key = 'cache_gap';
            const eppHit = toFiniteNumber(rvc?.epp_expected_hit_pct);
            const actualHit = toFiniteNumber(rvc?.vllm_actual_hit_pct);
            const detail = (eppHit !== null && actualHit !== null)
                ? `EPP ${eppHit.toFixed(1)}% vs actual ${actualHit.toFixed(1)}%`
                : 'EPP vs actual';
            message = val ? `Cache hit gap: ${val} (${detail})` : `Cache hit gap (${detail})`;
            break;
        }
        case 'recomputed_prefix_waste':
            primary = 's-kvreuse';
            key = 'recomputed_prefix';
            message = val ? `Recomputed prefix waste: ${val}` : 'Recomputed prefix waste detected';
            break;
        case 'nixl_backpressure':
            primary = 'dt-nixl';
            key = 'nixl_failed';
            message = val ? `NIXL transfer errors/expired: ${val}` : 'NIXL transfer errors/expired';
            break;
        case 'nixl_bandwidth_saturation':
            primary = 'dt-nixl';
            key = 'nixl_bw_sat';
            message = val ? `NIXL bandwidth saturated (P99 ${val})` : 'NIXL bandwidth saturated';
            break;
        case 'nixl_slow_transport':
            primary = 'dt-nixl';
            key = 'nixl_slow';
            message = val ? `Low NIXL effective bandwidth: ${val}` : 'Low NIXL effective bandwidth';
            break;
        case 'kv_offload_overhead':
            primary = 'dt-offload';
            key = 'kv_offload';
            message = val ? `KV offload overhead: ${val}` : 'KV offload overhead detected';
            break;
        case 'error_rate': {
            primary = 'r-errors';
            mirrors = ['o-thr'];
            key = 'error_rate';
            const numericErrPct = parsePercentNumber(val) ?? toFiniteNumber(winClient?.error_rate_pct);
            const displayVal = val || (numericErrPct !== null ? `${numericErrPct.toFixed(2)}%` : 'detected');
            message = formatErrorRateBullet(displayVal, numericErrPct, configuredErrSlo);
            break;
        }
        case 'schedule_drift':
            primary = 'r-fidelity';
            key = 'schedule_drift';
            message = val ? `High dispatch drift: ${val}` : 'High client dispatch drift';
            break;
        default: {
            primary = resolveAlertAnchor(finding, 'o-perf');
            key = `finding:${code || scrubAlertText(finding.title || 'issue').toLowerCase()}`;
            const titleText = scrubAlertText(finding.title || code || 'Bottleneck detected');
            message = val ? `${titleText} (${val})` : titleText;
            break;
        }
        }

        addAlert(primary, { severity: sev, message, key });
        for (const mirror of mirrors) {
            addAlert(mirror, { severity: sev, message, key });
        }
    }

    // (B) Data Sanity Anomaly Rules (All 9 Categories)
    // 1. TTFT Stage Decomposition (s-ttft-decomp)
    const tdMean = forensics.ttft_decomposition?.mean || forensics.stage_latency_breakdown?.mean || null;
    const tdP90 = forensics.ttft_decomposition?.p90 || forensics.stage_latency_breakdown?.p90 || null;
    const ttftSkew = toFiniteNumber(tdMean?.ttft_skew_ms);
    const overrunMs = toFiniteNumber(tdMean?.server_ttft_overrun_ms)
        ?? (ttftSkew !== null && ttftSkew < -10 ? Math.abs(ttftSkew) : null);
    if ((ttftSkew !== null && ttftSkew < -10) || (overrunMs !== null && overrunMs > 10)) {
        const effOverrun = overrunMs ?? Math.abs(ttftSkew);
        addAlert('s-ttft-decomp', {
            severity: effOverrun > 100 ? 'critical' : 'warning',
            key: 'ttft_skew',
            message: `Server stages exceed Client TTFT by ${Math.round(effOverrun)} ms (window skew)`,
        });
    }
    if (tdMean?.server_ttft_clamped === true || tdP90?.server_ttft_clamped === true) {
        addAlert('s-ttft-decomp', {
            severity: 'warning',
            key: 'ttft_clamped',
            message: 'Server TTFT histogram hit 10 s ceiling; tail clamped',
        });
    }
    const unattrMs = toFiniteNumber(tdMean?.ttft_unattributed_ms);
    const unattrPct = toFiniteNumber(tdMean?.share_of_ttft_pct?.ttft_unattributed);
    if (unattrMs !== null && unattrMs > 50 && unattrPct !== null && unattrPct >= 50) {
        addAlert('s-ttft-decomp', {
            severity: 'warning',
            key: 'ttft_unattributed',
            message: `Unattributed TTFT: ${unattrPct.toFixed(0)}% (${Math.round(unattrMs)} ms; missing stage histograms)`,
        });
    }
    const skippedCount = Array.isArray(st.skipped_metrics) ? st.skipped_metrics.length : 0;
    const tdCaveat = typeof forensics.ttft_decomposition?.caveat === 'string' ? forensics.ttft_decomposition.caveat : '';
    if (skippedCount > 0) {
        addAlert('s-ttft-decomp', {
            severity: 'warning',
            key: 'ttft_skipped_metric',
            message: `Skipped ${skippedCount} corrupt telemetry metric(s)`,
        });
    } else if (/skipped|corrupt/i.test(tdCaveat)) {
        addAlert('s-ttft-decomp', {
            severity: 'warning',
            key: 'ttft_skipped_metric',
            message: 'Skipped corrupt telemetry metric(s)',
        });
    }

    // 2. Request Stage Latency Breakdown (s-latency)
    const sbMean = forensics.stage_latency_breakdown?.mean || null;
    const sbRec = sbMean?.reconciliation || null;
    const clientE2e = firstFiniteMetric(sbRec?.client_e2e_ms, sbMean?.client_e2e_ms);
    const totalStage = firstFiniteMetric(sbRec?.total_stage_ms, sbMean?.total_stage_ms);
    if (clientE2e !== null && clientE2e > 0 && totalStage !== null && totalStage > clientE2e) {
        const excessMs = totalStage - clientE2e;
        const excessPct = (excessMs / clientE2e) * 100;
        if (excessPct > 10 && excessMs > 25) {
            addAlert('s-latency', {
                severity: 'warning',
                key: 'e2e_stage_overrun',
                message: `Server stages exceed Client E2E by ${excessPct.toFixed(1)}% (${Math.round(excessMs)} ms)`,
            });
        }
    }
    const srvTtft = toFiniteNumber(sbMean?.server_ttft_ms);
    const srvE2e = toFiniteNumber(sbMean?.server_e2e_ms);
    if (srvTtft !== null && srvTtft > 0 && srvE2e !== null && srvE2e > 0 && srvTtft > srvE2e + 5) {
        addAlert('s-latency', {
            severity: 'critical',
            key: 'server_ttft_gt_e2e',
            message: `Server TTFT (${Math.round(srvTtft)} ms) exceeds Server E2E (${Math.round(srvE2e)} ms)`,
        });
    }

    // 3. Per-Role Saturation Timeline (s-saturation) — t165 outage healing & time-slice counting
    const winReqTotal = toFiniteNumber(winClient?.request_count);
    const winReqFailed = toFiniteNumber(winClient?.failed_requests);
    const runErrPctForSat = firstFiniteMetric(
        winClient?.error_rate_pct,
        (winReqTotal !== null && winReqTotal > 0 && winReqFailed !== null)
            ? (100 * winReqFailed / winReqTotal)
            : null,
        0,
    ) ?? 0;
    const satStats = normalizeSaturationTimeSlices(forensics.timeline_buckets, runErrPctForSat);
    if (satStats.totalSlices > 0) {
        if (satStats.errorSlices > 0) {
            addAlert('s-saturation', {
                severity: 'critical',
                key: 'sat_error',
                message: `Error state in ${satStats.errorSlices}/${satStats.totalSlices} saturation buckets`,
            });
        }
        if (satStats.evictingSlices > 0) {
            addAlert('s-saturation', {
                severity: 'critical',
                key: 'sat_evicting',
                message: `KV eviction in ${satStats.evictingSlices}/${satStats.totalSlices} saturation buckets`,
            });
        }
        if (satStats.reconciledRoles.size > 0) {
            const rolesArr = Array.from(satStats.reconciledRoles);
            const roleWord = (rolesArr.length === 1 && (rolesArr[0] === 'prefill' || rolesArr[0] === 'decode'))
                ? `${rolesArr[0]} `
                : '';
            addAlert('s-saturation', {
                severity: 'warning',
                key: 'sat_reconciled',
                message: `Scrape gauge missed short ${roleWord}bursts; peak reconciled`,
            });
        }
    }

    // 4. EPP Predicted vs Actual Prefix Cache Hit Rate (s-routing)
    const eppHit = toFiniteNumber(rvc?.epp_expected_hit_pct);
    const actualHit = toFiniteNumber(rvc?.vllm_actual_hit_pct);
    if (
        (eppHit !== null && (eppHit < 0 || eppHit > 100))
        || (actualHit !== null && (actualHit < 0 || actualHit > 100))
    ) {
        addAlert('s-routing', {
            severity: 'warning',
            key: 'cache_oob',
            message: 'Prefix cache hit rate out of 0-100% bounds',
        });
    }
    const cacheGap = toFiniteNumber(rvc?.gap_pct)
        ?? (eppHit !== null && actualHit !== null ? Math.abs(eppHit - actualHit) : null);
    if (cacheGap !== null && cacheGap >= 20) {
        const detail = (eppHit !== null && actualHit !== null)
            ? `EPP ${eppHit.toFixed(1)}% vs actual ${actualHit.toFixed(1)}%`
            : 'EPP vs actual';
        addAlert('s-routing', {
            severity: cacheGap >= 60 ? 'critical' : 'warning',
            key: 'cache_gap',
            message: `Cache hit gap: ${cacheGap.toFixed(1)}% (${detail})`,
        });
    }

    // 5. Per-Pod Load Skew (s-pods)
    const skewObj = forensics.pod_skew && typeof forensics.pod_skew === 'object' ? forensics.pod_skew : null;
    const rawPods = (Array.isArray(skewObj?.pods) && skewObj.pods.length > 0)
        ? skewObj.pods
        : (Array.isArray(st.per_pod) ? st.per_pod : []);
    const workerPods = rawPods.filter((p) => p && typeof p === 'object' && !isBenchmarkRunnerPod(p) && effectivePodRole(p) !== 'epp');
    const podsByRole = new Map();
    for (const p of workerPods) {
        const r = effectivePodRole(p);
        if (!podsByRole.has(r)) podsByRole.set(r, []);
        podsByRole.get(r).push(p);
    }
    for (const group of podsByRole.values()) {
        if (group.length < 2) continue;
        let hasActive = false;
        let hasIdle = false;
        for (const p of group) {
            const rps = firstFiniteMetric(p?.request_rate_rps?.mean, p?.request_rate_rps, 0) ?? 0;
            const running = firstFiniteMetric(p?.running_mean, p?.running_requests?.mean, p?.running_requests, 0) ?? 0;
            if (rps > 0.05 || running > 0.05) hasActive = true;
            if (rps === 0 && running === 0) hasIdle = true;
        }
        if (hasActive && hasIdle) {
            addAlert('s-pods', {
                severity: 'critical',
                key: 'pod_idle',
                message: 'Idle active worker pod: 0 requests routed',
            });
            break;
        }
    }
    const skewRatio = toFiniteNumber(skewObj?.skew_ratio);
    if (skewRatio !== null && skewRatio >= 1.5) {
        addAlert('s-pods', {
            severity: skewRatio >= 2.5 ? 'critical' : 'warning',
            key: 'pod_skew',
            message: `Pod load skew: ${skewRatio.toFixed(2)}x across replicas`,
        });
    }

    // 6. KV Cache & Evictions (s-cache, s-evict, s-kvreuse)
    const podKvPeaks = (Array.isArray(skewObj?.pods) ? skewObj.pods : [])
        .map((p) => firstFiniteMetric(p?.kv_cache_peak_pct, p?.peak_kv_pct))
        .filter((v) => v !== null);
    const kvPeak = firstFiniteMetric(
        srvSummary?.kv_cache_usage_percent?.max,
        podKvPeaks.length > 0 ? Math.max(...podKvPeaks) : null,
    );
    if (kvPeak !== null && kvPeak >= 90) {
        addAlert('s-cache', {
            severity: kvPeak >= 95 ? 'critical' : 'warning',
            key: 'kv_pressure',
            message: `Peak KV cache usage: ${kvPeak.toFixed(1)}%`,
        });
    }
    const preemptTotal = firstFiniteMetric(srvSummary?.vllm_preemptions_total?.max, srvSummary?.preemptions_total?.max);
    const preemptRate = firstFiniteMetric(srvSummary?.vllm_preemptions_per_second?.max, srvSummary?.preemptions_per_second?.max);
    if ((preemptTotal !== null && preemptTotal > 0) || (preemptRate !== null && preemptRate > 0)) {
        const detail = (preemptTotal !== null && preemptTotal > 0)
            ? `${Math.round(preemptTotal)} total`
            : `${preemptRate.toFixed(2)}/s peak`;
        addAlert('s-evict', {
            severity: (preemptTotal !== null && preemptTotal >= 10) ? 'critical' : 'warning',
            key: 'kv_preemptions',
            message: `Request preemptions detected (${detail})`,
        });
    }
    const tfRecomp = toFiniteNumber(st.derived?.token_flow?.recomputed_pct);
    const rvcRecompTok = toFiniteNumber(rvc?.engine_recomputed_tok_s);
    const rvcSentTok = toFiniteNumber(rvc?.engine_sent_tok_s);
    const rvcRecompPct = (rvcRecompTok !== null && rvcSentTok !== null && rvcSentTok > 0)
        ? (rvcRecompTok / rvcSentTok) * 100
        : null;
    const recompPct = tfRecomp ?? rvcRecompPct;
    if (recompPct !== null && recompPct >= 15) {
        addAlert('s-kvreuse', {
            severity: recompPct >= 30 ? 'critical' : 'warning',
            key: 'recomputed_prefix',
            message: `Recomputed prefix waste: ${recompPct.toFixed(1)}% of prompt tokens`,
        });
    }

    // 7. Data Transfer (dt-nixl, dt-offload, dt-network)
    const nb = forensics.nixl_bandwidth && typeof forensics.nixl_bandwidth === 'object' ? forensics.nixl_bandwidth : null;
    const nbSum = (winKey === 'full' ? nb?.summary_full : nb?.summary) || nb?.summary || null;
    const failedNixl = (toFiniteNumber(nbSum?.failed_transfers_total) ?? 0)
        + (toFiniteNumber(nbSum?.failed_notifications_total) ?? 0)
        + (toFiniteNumber(nbSum?.expired_requests_total) ?? 0);
    if (failedNixl > 0) {
        addAlert('dt-nixl', {
            severity: 'critical',
            key: 'nixl_failed',
            message: `Failed/expired NIXL transfers: ${Math.round(failedNixl)}`,
        });
    }
    const tsSignal = nb?.transport_signal || null;
    const tcpRatio = toFiniteNumber(tsSignal?.kernel_net_to_nixl_ratio);
    const nixlMeanGbps = toFiniteNumber(tsSignal?.nixl_mean_gbps);
    if (tcpRatio !== null && tcpRatio > 0.5 && nixlMeanGbps !== null && nixlMeanGbps > 0.01) {
        addAlert('dt-network', {
            severity: tcpRatio >= 0.9 ? 'critical' : 'warning',
            key: 'dt_tcp_ratio',
            message: `High kernel TCP traffic vs NIXL (ratio ${tcpRatio.toFixed(2)}x)`,
        });
    }
    const offloadView = buildKvOffloadTransferView({ telemetry, analysisWindow: winKey });
    const lookupP95 = firstFiniteMetric(
        srvSummary?.kv_offload_lookup_latency_p95_ms?.p95,
        srvSummary?.kv_offload_lookup_latency_p95_ms?.mean,
        offloadView?.summary?.lookup_latency_p95_ms,
    );
    if (lookupP95 !== null && lookupP95 >= 25) {
        addAlert('dt-offload', {
            severity: lookupP95 >= 100 ? 'critical' : 'warning',
            key: 'kv_offload_lookup',
            message: `KV offload lookup latency P95: ${lookupP95.toFixed(1)} ms`,
        });
    }

    // 8. Overview, Workload & Requests (o-thr, o-cold, w-conc, r-fidelity, r-errors)
    const attainmentPct = firstFiniteMetric(winClient?.slo_attainment_pct, forensics.verdict?.attainment_pct);
    if (attainmentPct !== null && attainmentPct < 80) {
        addAlert('o-thr', {
            severity: attainmentPct < 50 ? 'critical' : 'warning',
            key: 'slo_attainment',
            message: `SLO attainment ${attainmentPct.toFixed(1)}% (goodput gap)`,
        });
    }
    const driftP95 = toFiniteNumber(winClient?.drift_ms?.p95);
    if (driftP95 !== null && driftP95 >= 100) {
        const driftAlert = {
            severity: driftP95 >= 500 ? 'critical' : 'warning',
            key: 'schedule_drift',
            message: `High client dispatch drift (P95 ${Math.round(driftP95)} ms)`,
        };
        addAlert('r-fidelity', driftAlert);
        if (driftP95 >= 250) {
            addAlert('w-conc', driftAlert);
        }
    }
    const warmupS = firstFiniteMetric(
        cs.warmup_seconds,
        forensics.windows?.warmup_seconds,
        task?.warmup_seconds,
        task?.simulation?.backend_options?.warmup_seconds,
        runManifest?.replay?.warmup_seconds,
    );
    const durS = firstFiniteMetric(
        cs.duration_seconds,
        cs.dispatch_duration_seconds,
        task?.duration_seconds,
        task?.simulation?.duration_seconds,
        runManifest?.replay?.duration_seconds,
    );
    if (
        (warmupS !== null && warmupS > 0 && durS !== null && durS > 0 && warmupS >= durS)
        || (warmupS !== null && warmupS > 0 && cs.windows?.profiling?.fallback_to_full === true)
    ) {
        addAlert('o-cold', {
            severity: 'warning',
            key: 'cold_warmup_full',
            message: 'Warmup window covers entire run',
        });
    }
    const wTtft = firstFiniteMetric(
        cs.windows?.warmup?.ttft_ms?.p50,
        cs.cold_start_comparison?.warmup?.ttft_ms?.p50,
    );
    const sTtft = firstFiniteMetric(
        cs.windows?.profiling?.ttft_ms?.p50,
        cs.cold_start_comparison?.steady_state?.ttft_ms?.p50,
    );
    if (wTtft !== null && wTtft > 0 && sTtft !== null && sTtft > 0) {
        const ratio = wTtft / sTtft;
        if (ratio >= 2.0 && (wTtft - sTtft) >= 50) {
            addAlert('o-cold', {
                severity: ratio >= 3.0 ? 'critical' : 'warning',
                key: 'cold_ttft_spike',
                message: `Cold-start TTFT ${ratio.toFixed(1)}x steady-state (${Math.round(wTtft)} vs ${Math.round(sTtft)} ms)`,
            });
        } else if (ratio < 0.5 && (sTtft - wTtft) >= 100) {
            addAlert('o-cold', {
                severity: 'warning',
                key: 'cold_steady_regression',
                message: `Steady-state TTFT ${(sTtft / wTtft).toFixed(1)}x warmup (${Math.round(sTtft)} vs ${Math.round(wTtft)} ms)`,
            });
        }
    }
    const fallbackErrPct = firstFiniteMetric(
        winClient?.error_rate_pct,
        (winReqTotal !== null && winReqTotal > 0 && winReqFailed !== null && winReqFailed > 0)
            ? (100 * winReqFailed / winReqTotal)
            : null,
    );
    if (fallbackErrPct !== null && fallbackErrPct > 0) {
        const errAlert = {
            severity: fallbackErrPct >= 5 ? 'critical' : 'warning',
            key: 'error_rate',
            message: formatErrorRateBullet(`${fallbackErrPct.toFixed(2)}%`, fallbackErrPct, configuredErrSlo),
        };
        addAlert('r-errors', errAlert);
        addAlert('o-thr', errAlert);
    }

    // 9. System & Hardware (y-cpu, y-mem-disk, y-power, s-power, o-power, h-topology)
    const cpuPeak = firstFiniteMetric(
        st.system?.cpu_peak_pct,
        srvSummary?.host_cpu_usage_percent?.max,
        st.host_metrics?.summary?.cpu_usage_percent?.max,
        st.host_metrics?.cpu_usage_percent?.max,
    );
    if (cpuPeak !== null && cpuPeak >= 90) {
        addAlert('y-cpu', {
            severity: cpuPeak >= 95 ? 'critical' : 'warning',
            key: 'host_cpu',
            message: `Peak host CPU: ${cpuPeak.toFixed(1)}%`,
        });
    }
    const memPeak = firstFiniteMetric(
        st.system?.mem_peak_pct,
        srvSummary?.host_memory_usage_percent?.max,
        st.host_metrics?.summary?.memory_usage_percent?.max,
        st.host_metrics?.memory_usage_percent?.max,
    );
    if (memPeak !== null && memPeak >= 90) {
        addAlert('y-mem-disk', {
            severity: memPeak >= 95 ? 'critical' : 'warning',
            key: 'host_ram',
            message: `Peak host memory: ${memPeak.toFixed(1)}%`,
        });
    }
    const tempPeak = firstFiniteMetric(
        st.system?.gpu_temp_peak_c,
        srvSummary?.gpu_temperature_celsius?.max,
        st.host_metrics?.summary?.gpu_temperature_celsius?.max,
    );
    if (tempPeak !== null && tempPeak >= 85) {
        const tempAlert = {
            severity: tempPeak >= 92 ? 'critical' : 'warning',
            key: 'device_temp',
            message: `Peak device temperature: ${tempPeak.toFixed(1)} C`,
        };
        addAlert('y-power', tempAlert);
        addAlert('s-power', tempAlert);
        addAlert('o-power', tempAlert);
    }

    const endpointMode = String(task?.endpoint_mode || runManifest?.target?.endpoint_mode || '').trim().toLowerCase();
    const isClusterDeployment = endpointMode === 'deployment'
        || (
            endpointMode !== 'external'
            && Boolean(
                task?.endpoint_deployment_name
                || task?.deployment_name
                || task?.model_service_group_id
                || task?.endpoint_cluster_id
                || runManifest?.target?.deployment_name
                || runManifest?.target?.model_service_group_id
                || runManifest?.target?.cluster_id,
            )
        );
    const hasAccelTelemetry = firstFiniteMetric(
        srvSummary?.gpu_utilization_percent?.max,
        srvSummary?.gpu_power_watts?.max,
        srvSummary?.gpu_temperature_celsius?.max,
        srvSummary?.gpu_framebuffer_used_bytes?.max,
        st.system?.gpu_power_avg_watts,
        st.system?.gpu_temp_peak_c,
        st.energy?.accelerator_avg_power_watts,
        st.energy?.accelerator_peak_power_watts,
        st.host_metrics?.summary?.gpu_power_watts?.max,
        st.host_metrics?.summary?.gpu_temperature_celsius?.max,
    ) !== null
        || (Array.isArray(st.device_telemetry?.devices) && st.device_telemetry.devices.length > 0)
        || (Array.isArray(st.device_telemetry?.profiles) && st.device_telemetry.profiles.some((p) => p?.status === 'available'))
        || (Array.isArray(st.series) && st.series.some((pt) => firstFiniteMetric(
            pt?.gpu_utilization_percent,
            pt?.gpu_power_watts,
            pt?.gpu_temperature_celsius,
            pt?.gpu_memory_used_bytes,
        ) !== null))
        || (Array.isArray(st.per_node) && st.per_node.some((n) => (
            firstFiniteMetric(
                n?.gpu_utilization_percent?.mean,
                n?.gpu_utilization_percent?.max,
                n?.gpu_power_watts?.mean,
                n?.gpu_power_watts?.max,
                n?.gpu_temperature_celsius?.mean,
                n?.gpu_temperature_celsius?.max,
                n?.gpu_memory_used_bytes?.mean,
            ) !== null
        )));

    if (isClusterDeployment && srvAvailable && !hasAccelTelemetry) {
        addAlert('h-topology', {
            severity: 'warning',
            key: 'accel_telemetry_missing',
            message: 'Accelerator telemetry unavailable',
        });
    }

    const out = {};
    for (const [sectionId, map] of sectionMaps.entries()) {
        if (!map.size) continue;
        const sorted = Array.from(map.values()).sort((a, b) => {
            if (a.severity !== b.severity) return a.severity === 'critical' ? -1 : 1;
            return a._idx - b._idx;
        });
        out[sectionId] = sorted.slice(0, ALERT_MAX_PER_SECTION).map(({ severity, message, key }) => ({
            severity,
            message,
            key,
        }));
    }
    return out;
}

function positiveFiniteMetric(...values) {
    for (const value of values) {
        const numeric = toFiniteNumber(value);
        if (numeric !== null && numeric > 0) return numeric;
    }
    return null;
}

function nonNegativeFiniteMetric(...values) {
    for (const value of values) {
        const numeric = toFiniteNumber(value);
        if (numeric !== null && numeric >= 0) return numeric;
    }
    return null;
}

function formatUsagePercentOneDecimal(value) {
    const numeric = positiveFiniteMetric(value);
    return numeric !== null ? `${numeric.toFixed(1)}%` : null;
}

/**
 * Aggregate node local filesystem capacity and free space from `serverTelemetry.per_node`
 * (accepting either an array of node objects or a node-keyed map).
 */
export function resolveNodeLocalDiskSummary(serverTelemetry) {
    const rawPerNode = serverTelemetry?.per_node;
    const rows = Array.isArray(rawPerNode)
        ? rawPerNode
        : (rawPerNode && typeof rawPerNode === 'object' ? Object.values(rawPerNode) : []);

    let totalBytes = 0;
    let availBytes = 0;
    let hasTotal = false;
    let hasAvail = false;

    for (const row of rows) {
        if (!row || typeof row !== 'object') continue;
        const size = positiveFiniteMetric(row.filesystem_size_bytes);
        if (size === null) continue;
        totalBytes += size;
        hasTotal = true;
        const avail = nonNegativeFiniteMetric(row.filesystem_avail_bytes);
        if (avail !== null) {
            availBytes += avail;
            hasAvail = true;
        }
    }

    if (!hasTotal || totalBytes <= 0) return null;
    const formattedTotal = formatBytes(totalBytes);
    const formattedAvail = hasAvail ? formatBytes(availBytes) : null;
    return {
        availBytes: hasAvail ? availBytes : null,
        totalBytes,
        label: formattedAvail ? `${formattedAvail} free / ${formattedTotal}` : formattedTotal,
    };
}

/**
 * Resolve numeric display values and status/detail metadata for Host CPU KV offload
 * and Local Storage KV capacity tiers across HardwareTab and ServingTab.
 */
export function resolveKvTierCapacityDisplay(serverTelemetry, opts = {}) {
    const cacheConfig = serverTelemetry?.cache_config || serverTelemetry?.cache_config_info || null;
    const summary = serverTelemetry?.summary || null;
    const nodeLocalDisk = resolveNodeLocalDiskSummary(serverTelemetry);

    const cpuRawBytes = nonNegativeFiniteMetric(cacheConfig?.cpu_capacity_bytes);
    const cpuBytes = cpuRawBytes !== null && cpuRawBytes > 0 ? cpuRawBytes : null;
    const cpuPerReplicaBytes = positiveFiniteMetric(cacheConfig?.cpu_capacity_per_replica_bytes);
    const cpuReplicaCount = positiveFiniteMetric(cacheConfig?.cpu_capacity_replica_count);
    const cpuRawTokens = nonNegativeFiniteMetric(cacheConfig?.cpu_capacity_tokens);
    const cpuTokens = cpuRawTokens !== null && cpuRawTokens > 0 ? cpuRawTokens : null;

    const cpuUsageMax = positiveFiniteMetric(
        opts?.cpuUsageMax,
        numberAt(summary, ['cpu_cache_usage_percent.max']),
    );
    const cpuUsageMean = positiveFiniteMetric(
        opts?.cpuUsageMean,
        numberAt(summary, ['cpu_cache_usage_percent.mean']),
    );
    const offloadRateMax = positiveFiniteMetric(
        numberAt(summary, ['kv_offload_bytes_per_second.max']),
    );

    const hostKvConfigured = Boolean(
        cacheConfig?.host_kv_configured
        || cpuBytes !== null
        || cpuTokens !== null
        || cpuUsageMax !== null
        || cpuUsageMean !== null
        || offloadRateMax !== null,
    );

    const replicaSuffix = (cpuPerReplicaBytes !== null && cpuReplicaCount !== null)
        ? ` (${formatBytes(cpuPerReplicaBytes)} × ${formatCount(cpuReplicaCount)} ${cpuReplicaCount === 1 ? 'engine' : 'engines'})`
        : '';

    const peakPctText = formatUsagePercentOneDecimal(cpuUsageMax);
    const meanPctText = formatUsagePercentOneDecimal(cpuUsageMean);
    const usageDetail = peakPctText !== null
        ? { detailLabel: 'Peak CPU KV Usage', detailValue: peakPctText, detailKind: 'usage' }
        : (meanPctText !== null
            ? { detailLabel: 'Mean CPU KV Usage', detailValue: meanPctText, detailKind: 'usage' }
            : null);

    let hostCpu;
    if (cpuBytes !== null) {
        const tokenOrUsageDetail = cpuTokens !== null
            ? { detailLabel: 'Token Capacity', detailValue: `${formatCount(cpuTokens)} tokens`, detailKind: 'tokens' }
            : (usageDetail ?? { detailLabel: 'Token Capacity', detailValue: '—', detailKind: 'tokens' });
        hostCpu = {
            configured: true,
            explicitDisabled: false,
            bytes: cpuBytes,
            tokens: cpuTokens,
            primaryValue: formatBytes(cpuBytes),
            statusLabel: `Configured${replicaSuffix}`,
            ...tokenOrUsageDetail,
        };
    } else if (cpuTokens !== null) {
        hostCpu = {
            configured: true,
            explicitDisabled: false,
            bytes: null,
            tokens: cpuTokens,
            primaryValue: `${formatCount(cpuTokens)} tokens`,
            statusLabel: `Configured${replicaSuffix}`,
            ...(usageDetail ?? { detailLabel: null, detailValue: null, detailKind: null }),
        };
    } else if (hostKvConfigured) {
        const offloadRateText = offloadRateMax !== null ? formatByteRate(offloadRateMax) : null;
        const fallbackDetail = usageDetail ?? (offloadRateText !== null
            ? { detailLabel: 'Peak Offload Rate', detailValue: offloadRateText, detailKind: 'offload_rate' }
            : { detailLabel: null, detailValue: null, detailKind: null });
        hostCpu = {
            configured: true,
            explicitDisabled: false,
            bytes: null,
            tokens: null,
            primaryValue: 'Active',
            statusLabel: 'Configured (capacity unreported)',
            ...fallbackDetail,
        };
    } else {
        hostCpu = {
            configured: false,
            explicitDisabled: cpuRawBytes === 0 || cpuRawTokens === 0 || cacheConfig?.host_kv_configured === false,
            bytes: 0,
            tokens: 0,
            primaryValue: formatBytes(0),
            statusLabel: `Disabled (${formatBytes(0)})`,
            detailLabel: 'Token Capacity',
            detailValue: '0 tokens',
            detailKind: 'tokens',
        };
    }

    const nvmeRawBytes = nonNegativeFiniteMetric(
        cacheConfig?.nvme_capacity_bytes,
        cacheConfig?.disk_capacity_bytes,
    );
    const nvmeBytes = nvmeRawBytes !== null && nvmeRawBytes > 0 ? nvmeRawBytes : null;
    const nvmeRawTokens = nonNegativeFiniteMetric(
        cacheConfig?.nvme_capacity_tokens,
        cacheConfig?.disk_capacity_tokens,
    );
    const nvmeTokens = nvmeRawTokens !== null && nvmeRawTokens > 0 ? nvmeRawTokens : null;

    const diskUsageMax = positiveFiniteMetric(
        opts?.diskUsageMax,
        numberAt(summary, ['disk_cache_usage_percent.max']),
    );
    const diskUsageMean = positiveFiniteMetric(
        opts?.diskUsageMean,
        numberAt(summary, ['disk_cache_usage_percent.mean']),
    );

    const nvmeKvConfigured = Boolean(
        cacheConfig?.nvme_kv_configured
        || nvmeBytes !== null
        || nvmeTokens !== null
        || diskUsageMax !== null
        || diskUsageMean !== null,
    );

    let localStorage;
    if (nvmeBytes !== null) {
        localStorage = {
            configured: true,
            explicitDisabled: false,
            bytes: nvmeBytes,
            tokens: nvmeTokens,
            primaryValue: formatBytes(nvmeBytes),
            statusLabel: 'Configured',
        };
    } else if (nvmeTokens !== null) {
        localStorage = {
            configured: true,
            explicitDisabled: false,
            bytes: null,
            tokens: nvmeTokens,
            primaryValue: `${formatCount(nvmeTokens)} tokens`,
            statusLabel: 'Configured',
        };
    } else if (nvmeKvConfigured) {
        localStorage = {
            configured: true,
            explicitDisabled: false,
            bytes: null,
            tokens: null,
            primaryValue: 'Active',
            statusLabel: 'Configured',
        };
    } else {
        localStorage = {
            configured: false,
            explicitDisabled: nvmeRawBytes === 0 || nvmeRawTokens === 0 || cacheConfig?.nvme_kv_configured === false,
            bytes: 0,
            tokens: 0,
            primaryValue: formatBytes(0),
            statusLabel: `Disabled (${formatBytes(0)})`,
        };
    }

    return {
        hostCpu,
        localStorage,
        nodeLocalDisk,
    };
}
