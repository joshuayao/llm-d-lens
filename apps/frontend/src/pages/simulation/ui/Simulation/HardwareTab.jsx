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

import React, { useMemo } from 'react';
import {
    Cpu,
    Database,
    HardDrive,
    Layers,
    MemoryStick,
    Server,
} from 'lucide-react';
import {
    AlertTooltip,
    Badge,
    Button,
    EmptyState,
    HelpTooltip,
    Panel,
    SectionLabel,
    StatCard,
    useSimulationChartPalette,
} from '../../../../shared/ui';
import { cn } from '../../../../shared/lib/cn';
import {
    buildHardwareTopologyModel,
    buildSimulationSectionAlerts,
    displayName,
    effectivePodRole,
    formatBytePair,
    formatBytes,
    formatCount,
    formatDecimal,
    isBenchmarkRunnerPod,
    isFiniteMetricValue,
    normalizeAllocationTelemetry,
    numberAt,
    resolveDeviceMetric,
    resolveKvTierCapacityDisplay,
} from '../../model/presentation';

const EMPTY_OBJ = {};
const EMPTY_ARR = [];
const BYTES_PER_GIB = 1024 ** 3;
const MAX_VISIBLE_NICS = 4;

function nonEmptyText(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    return trimmed || null;
}

// eslint-disable-next-line react-refresh/only-export-components
export function sanitizeEndpointUrl(raw) {
    const trimmed = nonEmptyText(raw);
    if (!trimmed) return null;

    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed)) {
        try {
            const parsed = new URL(trimmed);
            parsed.username = '';
            parsed.password = '';
            parsed.search = '';
            parsed.hash = '';
            const semiIndex = parsed.pathname.indexOf(';');
            if (semiIndex !== -1) {
                parsed.pathname = parsed.pathname.slice(0, semiIndex);
            }
            if (parsed.hostname) {
                return parsed.toString();
            }
        } catch {
            // Fall through to string-based sanitization when URL parsing fails (e.g. malformed port).
        }
    }

    const stripped = trimmed.replace(/[?#;].*$/, '');
    const schemeMatch = stripped.match(/^([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)(.*)$/);
    const prefix = schemeMatch ? schemeMatch[1] : '';
    const rest = schemeMatch ? schemeMatch[2] : stripped;
    const slashIndex = rest.indexOf('/');
    const authority = slashIndex === -1 ? rest : rest.slice(0, slashIndex);
    const path = slashIndex === -1 ? '' : rest.slice(slashIndex);
    const atIndex = authority.lastIndexOf('@');
    const cleanAuthority = atIndex === -1 ? authority : authority.slice(atIndex + 1);
    if (prefix && !cleanAuthority) return null;
    const cleaned = `${prefix}${cleanAuthority}${path}`.trim();
    return cleaned || null;
}

function firstFinite(...values) {
    for (const value of values) {
        if (isFiniteMetricValue(value)) {
            return Number(value);
        }
    }
    return null;
}

function positiveFinite(...values) {
    for (const value of values) {
        if (isFiniteMetricValue(value)) {
            const numeric = Number(value);
            if (numeric > 0) return numeric;
        }
    }
    return null;
}

function sumFinite(items, getter) {
    let total = 0;
    let count = 0;
    for (const item of items) {
        const val = getter(item);
        if (isFiniteMetricValue(val)) {
            total += Number(val);
            count += 1;
        }
    }
    return count > 0 ? total : null;
}

const ALLOCATION_SOURCE_EXACT = 'dra-resource-claims';
const ALLOCATION_SOURCE_PROBE = 'pod-accelerator-probes';

function rowAllocationSource(row, fallbackSource = null) {
    return nonEmptyText(row?.allocated_accelerators_source)
        || nonEmptyText(fallbackSource)
        || null;
}

function summarizeAllocationRows(rows, getter, fallbackSource = null) {
    let sum = 0;
    let count = 0;
    let exactCount = 0;
    let probeCount = 0;
    for (const row of Array.isArray(rows) ? rows : []) {
        const raw = getter(row);
        if (!isFiniteMetricValue(raw)) continue;
        const numeric = Number(raw);
        if (numeric < 0) continue;
        sum += numeric;
        count += 1;
        const source = rowAllocationSource(row, fallbackSource);
        if (source === ALLOCATION_SOURCE_EXACT) exactCount += 1;
        else if (source === ALLOCATION_SOURCE_PROBE) probeCount += 1;
    }
    if (!count) return null;
    return {
        sum,
        count,
        allExact: probeCount === 0,
        source: exactCount === count
            ? ALLOCATION_SOURCE_EXACT
            : (probeCount > 0 ? ALLOCATION_SOURCE_PROBE : nonEmptyText(fallbackSource) || null),
    };
}

function formatAllocatedCount(value, source) {
    if (!isFiniteMetricValue(value)) return null;
    const text = formatCount(Number(value));
    return source === ALLOCATION_SOURCE_PROBE ? `≥${text}` : text;
}

function legacyGbToBytes(gb) {
    const numeric = firstFinite(gb);
    return numeric !== null ? numeric * BYTES_PER_GIB : null;
}

function roleBadgeTone(role) {
    const normalized = String(role || '').toLowerCase();
    if (normalized === 'prefill') return 'info';
    if (normalized === 'decode') return 'violet';
    if (normalized === 'epp' || normalized === 'router') return 'brand';
    return 'neutral';
}

function roleDisplayLabel(role) {
    const normalized = String(role || '').trim().toLowerCase();
    if (normalized === 'epp') return 'EPP';
    if (normalized === 'router') return 'Router';
    if (normalized === 'prefill') return 'Prefill';
    if (normalized === 'decode') return 'Decode';
    if (normalized === 'worker' || normalized === 'model-server') return 'Worker';
    return normalized ? displayName(normalized) : 'Worker';
}

function extractNicNames(networkInterfaces) {
    if (!Array.isArray(networkInterfaces)) return EMPTY_ARR;
    const seen = new Set();
    const names = [];
    for (const entry of networkInterfaces) {
        const name = typeof entry === 'string'
            ? nonEmptyText(entry)
            : nonEmptyText(entry?.device || entry?.name || entry?.interface);
        if (name && !seen.has(name)) {
            seen.add(name);
            names.push(name);
        }
    }
    return names;
}

function buildRoleBreakdown(perPodRows) {
    const counts = {
        prefill: 0,
        decode: 0,
        worker: 0,
        epp: 0,
    };
    const extra = new Map();
    for (const pod of perPodRows) {
        const role = String(effectivePodRole(pod) || 'worker').trim().toLowerCase();
        if (role === 'prefill') counts.prefill += 1;
        else if (role === 'decode') counts.decode += 1;
        else if (role === 'worker' || role === 'model-server') counts.worker += 1;
        else if (role === 'epp' || role === 'router') counts.epp += 1;
        else extra.set(role, (extra.get(role) || 0) + 1);
    }
    const parts = [];
    if (counts.prefill > 0) parts.push(`Prefill: ${formatCount(counts.prefill)}`);
    if (counts.decode > 0) parts.push(`Decode: ${formatCount(counts.decode)}`);
    if (counts.worker > 0) parts.push(`Worker: ${formatCount(counts.worker)}`);
    if (counts.epp > 0) parts.push(`Router: ${formatCount(counts.epp)}`);
    for (const [role, count] of extra.entries()) {
        parts.push(`${roleDisplayLabel(role)}: ${formatCount(count)}`);
    }
    return {
        label: parts.join(' · ') || null,
        servingPodCount: perPodRows.filter((pod) => {
            const role = String(effectivePodRole(pod) || 'worker').trim().toLowerCase();
            return role !== 'epp' && role !== 'router';
        }).length,
    };
}

// eslint-disable-next-line react-refresh/only-export-components
export function resolveCacheHierarchy(serverTelemetry) {
    const rawCacheConfig = serverTelemetry?.cache_config || serverTelemetry?.cache_config_info || null;
    const cacheConfig = rawCacheConfig && typeof rawCacheConfig === 'object' ? rawCacheConfig : EMPTY_OBJ;
    const kvDisplay = resolveKvTierCapacityDisplay(serverTelemetry);
    if (!rawCacheConfig && !kvDisplay.hostCpu.configured && !kvDisplay.localStorage.configured) {
        return null;
    }

    const engines = Array.isArray(cacheConfig.engines) ? cacheConfig.engines : EMPTY_ARR;
    const firstEngine = engines[0] || EMPTY_OBJ;

    const hbmBytes = positiveFinite(cacheConfig.hbm_capacity_bytes);
    const hbmTokens = positiveFinite(cacheConfig.hbm_capacity_tokens, firstEngine.kv_cache_size_tokens, firstEngine.hbm_capacity_tokens);
    const prefillHbmTokens = positiveFinite(
        cacheConfig.prefill_hbm_capacity_tokens,
        serverTelemetry?.derived?.prefill_hbm_capacity_tokens,
    );
    const decodeHbmTokens = positiveFinite(
        cacheConfig.decode_hbm_capacity_tokens,
        serverTelemetry?.derived?.decode_hbm_capacity_tokens,
    );
    const cpuBytes = kvDisplay.hostCpu.bytes !== null && kvDisplay.hostCpu.bytes > 0 ? kvDisplay.hostCpu.bytes : null;
    const cpuTokens = kvDisplay.hostCpu.tokens !== null && kvDisplay.hostCpu.tokens > 0 ? kvDisplay.hostCpu.tokens : null;
    const nvmeBytes = kvDisplay.localStorage.bytes !== null && kvDisplay.localStorage.bytes > 0 ? kvDisplay.localStorage.bytes : null;
    const nvmeTokens = kvDisplay.localStorage.tokens !== null && kvDisplay.localStorage.tokens > 0 ? kvDisplay.localStorage.tokens : null;
    const effectiveTokens = positiveFinite(cacheConfig.effective_capacity_tokens, hbmTokens);
    const blockSize = positiveFinite(cacheConfig.block_size, firstEngine.block_size);
    const numDeviceBlocks = positiveFinite(cacheConfig.num_gpu_blocks, firstEngine.num_gpu_blocks);
    const maxKvConcurrency = positiveFinite(cacheConfig.kv_cache_max_concurrency, firstEngine.kv_cache_max_concurrency);
    const hostKvConfigured = kvDisplay.hostCpu.configured;
    const nvmeKvConfigured = kvDisplay.localStorage.configured;

    const hasAnyCacheData = [
        hbmBytes,
        hbmTokens,
        prefillHbmTokens,
        decodeHbmTokens,
        cpuBytes,
        cpuTokens,
        nvmeBytes,
        nvmeTokens,
        effectiveTokens,
        blockSize,
        numDeviceBlocks,
    ].some((value) => value !== null)
        || hostKvConfigured
        || nvmeKvConfigured
        || kvDisplay.hostCpu.explicitDisabled
        || kvDisplay.localStorage.explicitDisabled;

    if (!hasAnyCacheData) return null;

    return {
        hbmBytes,
        hbmTokens,
        prefillHbmTokens,
        decodeHbmTokens,
        cpuBytes,
        cpuTokens,
        nvmeBytes,
        nvmeTokens,
        effectiveTokens,
        blockSize,
        numDeviceBlocks,
        maxKvConcurrency,
        hostKvConfigured,
        nvmeKvConfigured,
        hostCpuDisplay: kvDisplay.hostCpu,
        localStorageDisplay: kvDisplay.localStorage,
        nodeLocalDisk: kvDisplay.nodeLocalDisk,
        engineCount: engines.length,
    };
}

// eslint-disable-next-line react-refresh/only-export-components
export function resolveHardwareSummary(task, telemetry) {
    const serverTelemetry = telemetry?.server_telemetry ?? EMPTY_OBJ;
    const runManifest = telemetry?.run_manifest ?? EMPTY_OBJ;
    const target = runManifest?.target ?? EMPTY_OBJ;
    const host = serverTelemetry?.host_metrics ?? serverTelemetry?.system ?? serverTelemetry?.node_metrics ?? EMPTY_OBJ;
    const summary = serverTelemetry?.summary ?? EMPTY_OBJ;

    const hwProfiles = Array.isArray(serverTelemetry?.hardware_profiles)
        ? serverTelemetry.hardware_profiles
        : EMPTY_ARR;
    const hwProfile = serverTelemetry?.hardware_profile ?? hwProfiles[0] ?? runManifest?.hardware_profile ?? null;
    const accelLabel = nonEmptyText(hwProfile?.ui?.labels?.metric_group)
        || nonEmptyText(hwProfile?.metric_group)
        || nonEmptyText(hwProfile?.display_name)
        || 'Accelerator';

    const rawPerNode = Array.isArray(serverTelemetry?.per_node)
        ? serverTelemetry.per_node.filter((row) => row && typeof row === 'object')
        : EMPTY_ARR;
    const fallbackNodeNames = [];
    const seenFallbackNodes = new Set();
    for (const source of [serverTelemetry?.nodes, host?.nodes]) {
        if (!Array.isArray(source)) continue;
        for (const name of source) {
            const cleaned = nonEmptyText(name);
            if (cleaned && !seenFallbackNodes.has(cleaned)) {
                seenFallbackNodes.add(cleaned);
                fallbackNodeNames.push(cleaned);
            }
        }
    }
    const perNodeRows = rawPerNode.length > 0
        ? rawPerNode
        : fallbackNodeNames.map((node) => ({ node }));

    const rawPerPod = Array.isArray(serverTelemetry?.per_pod) ? serverTelemetry.per_pod : EMPTY_ARR;
    const perPodRows = rawPerPod.filter((pod) => pod && typeof pod === 'object' && !isBenchmarkRunnerPod(pod));

    const endpointModeRaw = nonEmptyText(target?.endpoint_mode)
        || nonEmptyText(task?.endpoint_mode)
        || (
            task?.endpoint_deployment_name
            || task?.endpoint_cluster_name
            || target?.deployment_name
            || target?.cluster_name
                ? 'deployment'
                : 'external'
        );
    const isDeployment = String(endpointModeRaw).toLowerCase() === 'deployment';
    const endpointModeLabel = isDeployment ? 'Deployment' : 'External Endpoint';

    const clusterName = nonEmptyText(target?.cluster_name) || nonEmptyText(task?.endpoint_cluster_name);
    const namespace = nonEmptyText(serverTelemetry?.namespace)
        || nonEmptyText(target?.namespace)
        || nonEmptyText(task?.endpoint_namespace);
    const deploymentName = nonEmptyText(target?.deployment_name) || nonEmptyText(task?.endpoint_deployment_name);
    const endpointUrl = sanitizeEndpointUrl(target?.sanitized_endpoint_url) || sanitizeEndpointUrl(task?.endpoint_url);
    const modelName = nonEmptyText(target?.model_name) || nonEmptyText(task?.model_name);
    const guideType = nonEmptyText(serverTelemetry?.guide_type) || nonEmptyText(task?.guide_type);

    const hasPrefillPod = perPodRows.some((pod) => effectivePodRole(pod) === 'prefill');
    const topologyRaw = nonEmptyText(serverTelemetry?.topology_mode)
        || nonEmptyText(serverTelemetry?.topology?.mode)
        || nonEmptyText(target?.topology_mode)
        || (hasPrefillPod ? 'disaggregated' : null);
    const topologyLabel = topologyRaw
        ? (String(topologyRaw).toLowerCase() === 'disaggregated' ? 'P/D Disaggregation' : displayName(topologyRaw))
        : null;

    const clusterNamespace = [clusterName, namespace].filter(Boolean).join(' / ') || null;
    const targetHeadline = isDeployment
        ? (clusterNamespace || deploymentName || 'Cluster Deployment')
        : 'External Endpoint';

    const profileModels = [];
    const seenModels = new Set();
    for (const profile of [hwProfile, ...hwProfiles]) {
        const models = Array.isArray(profile?.models) ? profile.models : EMPTY_ARR;
        for (const model of models) {
            const text = nonEmptyText(model);
            if (text && !seenModels.has(text)) {
                seenModels.add(text);
                profileModels.push(text);
            }
        }
    }
    const perNodeModels = [];
    for (const row of perNodeRows) {
        const text = nonEmptyText(row?.accelerator_model);
        if (text && !seenModels.has(text)) {
            seenModels.add(text);
            perNodeModels.push(text);
        }
    }
    const acceleratorModel = nonEmptyText(serverTelemetry?.accelerator_summary)
        || (profileModels.length > 0 ? profileModels.join(', ') : null)
        || (perNodeModels.length > 0 ? perNodeModels.join(', ') : null)
        || nonEmptyText(task?.hardware)
        || nonEmptyText(hwProfile?.display_name)
        || 'Not reported';

    const profileName = nonEmptyText(hwProfile?.display_name)
        || nonEmptyText(hwProfile?.id)
        || nonEmptyText(task?.hardware)
        || null;
    const profileVendor = nonEmptyText(hwProfile?.vendor) || null;

    const { label: roleBreakdownLabel, servingPodCount } = buildRoleBreakdown(perPodRows);
    const manifestPodCount = Array.isArray(target?.pods) ? target.pods.length : 0;
    const nodeCount = perNodeRows.length;
    const podCount = perPodRows.length > 0 ? perPodRows.length : manifestPodCount;

    const allocationMeta = normalizeAllocationTelemetry(serverTelemetry?.device_telemetry?.allocation);
    const allocationStatus = allocationMeta.status;
    const allocationReason = allocationMeta.reason;
    const allocationNamespace = allocationMeta.namespace;
    const globalAllocationSource = allocationMeta.source;

    // Aggregate allocated cards preferring exact DRA ResourceClaim counts; probe-derived counts
    // are lower bounds and never outrank an exact pod/profile total.
    const nodeAllocation = summarizeAllocationRows(perNodeRows, (row) => row?.allocated_accelerators, globalAllocationSource);
    const podAllocation = summarizeAllocationRows(perPodRows, (pod) => pod?.allocated_accelerators, globalAllocationSource);
    const profileAllocation = summarizeAllocationRows(hwProfiles, (profile) => profile?.allocated_accelerators, globalAllocationSource);
    const primaryProfileAlloc = firstFinite(hwProfile?.allocated_accelerators, hwProfile?.device_count);
    const primaryProfileSource = rowAllocationSource(hwProfile, globalAllocationSource);

    let totalAlloc = null;
    let totalAllocSource = null;
    let totalAllocLowerBound = false;
    if (nodeAllocation?.allExact) {
        totalAlloc = nodeAllocation.sum;
        totalAllocSource = nodeAllocation.source;
        totalAllocLowerBound = totalAllocSource === ALLOCATION_SOURCE_PROBE;
    } else if (podAllocation?.allExact) {
        totalAlloc = podAllocation.sum;
        totalAllocSource = podAllocation.source;
        totalAllocLowerBound = totalAllocSource === ALLOCATION_SOURCE_PROBE;
    } else if (profileAllocation || primaryProfileAlloc !== null) {
        totalAlloc = profileAllocation ? profileAllocation.sum : primaryProfileAlloc;
        totalAllocSource = profileAllocation ? profileAllocation.source : primaryProfileSource;
        totalAllocLowerBound = totalAllocSource === ALLOCATION_SOURCE_PROBE;
    } else if (nodeAllocation) {
        totalAlloc = nodeAllocation.sum;
        totalAllocSource = nodeAllocation.source;
        totalAllocLowerBound = true;
    } else if (podAllocation) {
        totalAlloc = podAllocation.sum;
        totalAllocSource = podAllocation.source;
        totalAllocLowerBound = true;
    }

    const allocationSourceHint = totalAllocSource === ALLOCATION_SOURCE_EXACT
        ? 'Allocated from DRA ResourceClaims'
        : totalAllocSource === ALLOCATION_SOURCE_PROBE
            ? 'Lower bound from accelerator probes'
            : '—';
    const needsPermissionHint = totalAllocSource !== ALLOCATION_SOURCE_EXACT
        && (
            totalAllocSource === null
            || ['forbidden', 'unavailable', 'namespace-missing'].includes(allocationStatus || '')
        );
    const allocationPermissionHint = needsPermissionHint
        ? [
            allocationReason
                ? `DRA ResourceClaims unavailable (${allocationReason}).`
                : 'Exact DRA ResourceClaims accelerator counts are unavailable.',
            'Grant get/list on resourceclaims.resource.k8s.io to restore exact counts.',
        ].join(' ')
        : null;

    const totalAccelCap = sumFinite(perNodeRows, (row) => row?.accelerator_capacity);
    const totalAccelAllocatable = sumFinite(perNodeRows, (row) => row?.accelerator_allocatable);

    const totalDeviceMemFromNodes = sumFinite(perNodeRows, (row) => row?.gpu_memory_total_bytes);
    const totalDeviceMemFromPods = sumFinite(
        perPodRows,
        (pod) => firstFinite(pod?.gpu_memory_total_bytes?.mean, pod?.gpu_memory_total_bytes?.max, pod?.gpu_memory_total_bytes),
    );
    const totalDeviceMemBytes = totalDeviceMemFromNodes
        ?? totalDeviceMemFromPods
        ?? positiveFinite(numberAt(summary, ['gpu_memory_total_bytes.mean', 'accelerator_memory_total_bytes.mean']));

    // Only derive "N × perDevice = total" when all device-bearing rows report device memory
    // and per-device capacities are uniform within 1% relative tolerance.
    let uniformDeviceMemCount = null;
    const hasNodeDeviceRows = perNodeRows.some(
        (row) => (firstFinite(row?.allocated_accelerators) ?? 0) > 0 || (firstFinite(row?.gpu_memory_total_bytes) ?? 0) > 0,
    );
    const uniformSourceRows = hasNodeDeviceRows
        ? perNodeRows.map((row) => ({
            count: firstFinite(row?.allocated_accelerators),
            mem: firstFinite(row?.gpu_memory_total_bytes),
        }))
        : perPodRows.map((pod) => ({
            count: firstFinite(pod?.allocated_accelerators),
            mem: firstFinite(pod?.gpu_memory_total_bytes?.mean, pod?.gpu_memory_total_bytes?.max, pod?.gpu_memory_total_bytes),
        }));
    const deviceRowsWithAnySignal = uniformSourceRows.filter(
        (entry) => (entry.count !== null && entry.count > 0) || (entry.mem !== null && entry.mem > 0),
    );
    if (
        deviceRowsWithAnySignal.length > 0
        && deviceRowsWithAnySignal.every((entry) => entry.count !== null && entry.count > 0 && entry.mem !== null && entry.mem > 0)
    ) {
        const perDeviceSizes = deviceRowsWithAnySignal.map((entry) => entry.mem / entry.count);
        const baseline = perDeviceSizes[0];
        if (perDeviceSizes.every((size) => Math.abs(size - baseline) <= baseline * 0.01)) {
            uniformDeviceMemCount = deviceRowsWithAnySignal.reduce((acc, entry) => acc + entry.count, 0);
        }
    }

    const totalCpuCapCores = sumFinite(perNodeRows, (row) => row?.cpu_capacity_cores);
    const totalCpuAllocCores = sumFinite(perNodeRows, (row) => row?.cpu_allocatable_cores);
    const totalHostMemBytes = sumFinite(
        perNodeRows,
        (row) => firstFinite(row?.memory_capacity_bytes, row?.memory_total_bytes),
    ) ?? firstFinite(
        host?.mem_total_bytes,
        host?.memory_total_bytes,
        numberAt(summary, ['host_memory_total_bytes.mean']),
        legacyGbToBytes(host?.memory_total_gb),
    );
    const totalStorageBytes = sumFinite(perNodeRows, (row) => row?.filesystem_size_bytes)
        ?? firstFinite(
            host?.disk_total_bytes,
            host?.filesystem_size_bytes,
            numberAt(summary, ['host_filesystem_size_bytes.mean', 'host_filesystem_size_bytes.max']),
            legacyGbToBytes(host?.disk_total_gb),
        );

    const cacheHierarchy = resolveCacheHierarchy(serverTelemetry);

    return {
        isDeployment,
        endpointModeLabel,
        targetHeadline,
        clusterNamespace,
        deploymentName,
        endpointUrl,
        modelName,
        guideType,
        topologyLabel,
        accelLabel,
        acceleratorModel,
        profileName,
        profileVendor,
        nodeCount,
        podCount,
        servingPodCount,
        roleBreakdownLabel,
        totalAlloc,
        totalAllocSource,
        totalAllocLowerBound,
        allocationSource: globalAllocationSource,
        allocationStatus,
        allocationReason,
        allocationNamespace,
        allocationSourceHint,
        allocationPermissionHint,
        totalAccelCap,
        totalAccelAllocatable,
        totalDeviceMemBytes,
        uniformDeviceMemCount,
        totalCpuCapCores,
        totalCpuAllocCores,
        totalHostMemBytes,
        totalStorageBytes,
        perNodeRows,
        perPodRows,
        cacheHierarchy,
        serverTelemetry,
    };
}

function formatCores(value) {
    if (!isFiniteMetricValue(value)) return '—';
    const numeric = Number(value);
    return `${formatDecimal(numeric)} ${numeric === 1 ? 'core' : 'cores'}`;
}

function formatDeviceMemorySummary(totalBytes, deviceCount) {
    if (!isFiniteMetricValue(totalBytes) || Number(totalBytes) <= 0) return '—';
    const totalText = formatBytes(totalBytes);
    if (!totalText) return '—';
    if (isFiniteMetricValue(deviceCount) && Number(deviceCount) > 0) {
        const perDeviceText = formatBytes(Number(totalBytes) / Number(deviceCount));
        if (perDeviceText) {
            return `${formatCount(deviceCount)} × ${perDeviceText} = ${totalText}`;
        }
    }
    return totalText;
}

function nicPaletteForTag(topo, tag) {
    const normalized = String(tag || '').toLowerCase();
    if (normalized === 'rdma') {
        return {
            bg: topo.nicRdmaBg,
            border: topo.nicRdmaBorder,
            text: topo.nicRdmaText,
            subText: topo.nicRdmaSubText,
        };
    }
    if (normalized === 'mixed') {
        return {
            bg: topo.nicMixedBg,
            border: topo.nicMixedBorder,
            text: topo.nicMixedText,
            subText: topo.nicMixedSubText,
        };
    }
    return {
        bg: topo.nicTcpBg,
        border: topo.nicTcpBorder,
        text: topo.nicTcpText,
        subText: topo.nicTcpSubText,
    };
}

function fabricPaletteForMode(topo, mode) {
    const normalized = String(mode || '').toLowerCase();
    if (normalized === 'rdma') {
        return {
            bg: topo.fabricRdmaBg,
            border: topo.fabricRdmaBorder,
            text: topo.fabricRdmaText,
            subText: topo.fabricRdmaSubText,
            linkStroke: topo.linkRdmaStroke,
        };
    }
    if (normalized === 'mixed') {
        return {
            bg: topo.fabricMixedBg,
            border: topo.fabricMixedBorder,
            text: topo.fabricMixedText,
            subText: topo.fabricMixedSubText,
            linkStroke: topo.linkMixedStroke,
        };
    }
    return {
        bg: topo.fabricTcpBg,
        border: topo.fabricTcpBorder,
        text: topo.fabricTcpText,
        subText: topo.fabricTcpSubText,
        linkStroke: topo.linkTcpStroke,
    };
}

function roleShortBadge(role) {
    const normalized = String(role || '').trim().toLowerCase();
    if (normalized === 'prefill') return 'P';
    if (normalized === 'decode') return 'D';
    if (normalized === 'worker' || normalized === 'model-server') return 'W';
    if (normalized === 'epp' || normalized === 'router') return 'R';
    return normalized ? normalized.slice(0, 1).toUpperCase() : null;
}

function formatDeviceTileTitle(dev, idx, accelLabel) {
    if (dev.idleSlot && String(dev.device_id || '').startsWith('idle-slot-')) {
        return `${accelLabel} ${idx}`;
    }
    const rawId = nonEmptyText(dev.device_id);
    if (!rawId) return `${accelLabel} ${idx}`;
    if (rawId.toLowerCase().startsWith(accelLabel.toLowerCase())) return rawId;
    if (/^\d+$/.test(rawId)) return `${accelLabel} ${rawId}`;
    return rawId;
}

function TopologyDeviceTile({ dev, index, accelLabel, topo }) {
    const bg = dev.allocated ? topo.accelAllocBg : topo.accelIdleBg;
    const border = dev.allocated ? topo.accelAllocBorder : topo.accelIdleBorder;
    const text = dev.allocated ? topo.accelAllocText : topo.accelIdleText;
    const subText = dev.allocated ? topo.accelAllocSubText : topo.accelIdleSubText;
    const title = formatDeviceTileTitle(dev, index, accelLabel);
    const shortRole = dev.allocated ? roleShortBadge(dev.role) : null;
    const hasLinkGen = dev.pciLinkGen !== null && dev.pciLinkGen !== undefined;
    const hasLanes = dev.pciLanes !== null && dev.pciLanes !== undefined;
    const compactLinkSpec = hasLinkGen && hasLanes
        ? `Gen${dev.pciLinkGen} ×${dev.pciLanes}`
        : hasLinkGen
            ? `Gen${dev.pciLinkGen}`
            : hasLanes
                ? `×${dev.pciLanes}`
                : null;
    const linkSpec = compactLinkSpec ? `PCIe ${compactLinkSpec}` : null;
    const tileSubMeta = [dev.pci_bdf, compactLinkSpec].filter(Boolean).join(' · ');
    const tileTooltip = [
        title,
        dev.model,
        dev.pci_bdf,
        linkSpec,
        dev.allocated ? 'Allocated' : 'Unallocated / Idle',
        dev.pod ? `Pod: ${dev.pod}` : null,
    ].filter(Boolean).join(' · ');

    return (
        <div
            data-testid={dev.allocated ? 'topology-device-allocated' : 'topology-device-idle'}
            title={tileTooltip}
            className="flex min-w-0 flex-col justify-between rounded-md border px-2 py-1.5 text-[11px] leading-tight"
            style={{ backgroundColor: bg, borderColor: border, color: text }}
        >
            <div className="flex items-center justify-between gap-1 font-semibold">
                <span className="truncate">{title}</span>
                {shortRole && (
                    <span
                        className="rounded border px-1 py-0.5 font-mono text-[9px] font-bold"
                        style={{ borderColor: border, color: text }}
                    >
                        {shortRole}
                    </span>
                )}
            </div>
            <div className="mt-1 truncate text-[10px]" style={{ color: subText }}>
                {dev.allocated ? (dev.model || 'Allocated') : 'Idle Slot'}
            </div>
            {tileSubMeta && (
                <div className="mt-0.5 truncate font-mono text-[9px]" style={{ color: subText }}>
                    {tileSubMeta}
                </div>
            )}
        </div>
    );
}

function TopologyNicTile({ nic, topo }) {
    const nicColors = nicPaletteForTag(topo, nic.transportTag);
    const speedLabel = nic.speedGbps !== null ? `${formatDecimal(nic.speedGbps).replace(/\.00$/, '')}GbE` : null;
    const linkMeta = [
        nic.hcaType,
        speedLabel,
        nic.mtuLabel || (nic.mtuBytes !== null ? `MTU ${formatCount(nic.mtuBytes)}` : null),
    ].filter(Boolean).join(' · ');
    const throughputText = nic.observedGbps !== null && nic.observedGbps > 0
        ? `${formatDecimal(nic.observedGbps)} Gb/s`
        : nic.bypassInferred
            ? 'Kernel-Bypass'
            : null;
    const displayLabel = nic.displayDevice || nic.device;

    return (
        <div
            data-testid="topology-active-nic"
            title={nic.tooltip || displayLabel}
            className="flex min-w-0 flex-col justify-between rounded-md border px-2 py-1.5 text-[11px] leading-tight"
            style={{
                backgroundColor: nicColors.bg,
                borderColor: nicColors.border,
                color: nicColors.text,
            }}
        >
            <div className="flex items-center justify-between gap-1 font-semibold">
                <span className="truncate font-mono">{displayLabel}</span>
                <span
                    className="shrink-0 rounded border px-1 py-0.5 text-[9px] font-bold uppercase"
                    style={{ borderColor: nicColors.border, color: nicColors.text }}
                >
                    {nic.transportTag}
                </span>
            </div>
            {linkMeta && (
                <div className="mt-1 truncate text-[10px]" style={{ color: nicColors.subText }}>
                    {linkMeta}
                </div>
            )}
            {throughputText && (
                <div className="mt-0.5 truncate font-mono text-[10px]" style={{ color: nicColors.subText }}>
                    {throughputText}
                </div>
            )}
        </div>
    );
}

function TopologyBranchTreeSvg({ childCount, stroke }) {
    if (childCount <= 0) return null;
    const centers = Array.from({ length: childCount }, (_, idx) => ((idx + 0.5) / childCount) * 100);
    const firstX = centers[0];
    const lastX = centers[centers.length - 1];

    return (
        <div className="w-full" aria-hidden="true">
            <svg
                className="block h-4 w-full"
                viewBox="0 0 100 18"
                preserveAspectRatio="none"
            >
                <line
                    x1="50"
                    y1="0"
                    x2="50"
                    y2="9"
                    stroke={stroke}
                    strokeWidth="1.5"
                    vectorEffect="non-scaling-stroke"
                />
                {childCount > 1 && (
                    <line
                        x1={firstX}
                        y1="9"
                        x2={lastX}
                        y2="9"
                        stroke={stroke}
                        strokeWidth="1.5"
                        vectorEffect="non-scaling-stroke"
                    />
                )}
                {centers.map((x, idx) => (
                    <line
                        key={idx}
                        x1={x}
                        y1="9"
                        x2={x}
                        y2="18"
                        stroke={stroke}
                        strokeWidth="1.5"
                        vectorEffect="non-scaling-stroke"
                    />
                ))}
            </svg>
        </div>
    );
}

function TopologyControlTrunkSvg({ groupCount, stroke }) {
    if (groupCount <= 0) return null;
    const visualCols = Math.min(groupCount, 3);
    const centers = Array.from({ length: visualCols }, (_, idx) => ((idx + 0.5) / visualCols) * 100);
    const firstX = centers[0];
    const lastX = centers[centers.length - 1];

    return (
        <div className="w-full" aria-hidden="true">
            <svg
                className="block h-5 w-full"
                viewBox="0 0 100 20"
                preserveAspectRatio="none"
            >
                <line
                    x1="50"
                    y1="0"
                    x2="50"
                    y2="10"
                    stroke={stroke}
                    strokeWidth="1.5"
                    vectorEffect="non-scaling-stroke"
                />
                {visualCols > 1 && (
                    <line
                        x1={firstX}
                        y1="10"
                        x2={lastX}
                        y2="10"
                        stroke={stroke}
                        strokeWidth="1.5"
                        vectorEffect="non-scaling-stroke"
                    />
                )}
                {centers.map((x, idx) => (
                    <line
                        key={idx}
                        x1={x}
                        y1="10"
                        x2={x}
                        y2="20"
                        stroke={stroke}
                        strokeWidth="1.5"
                        vectorEffect="non-scaling-stroke"
                    />
                ))}
            </svg>
        </div>
    );
}

function TopologyRootComplexBlock({ rc, group, accelLabel, topo, startTileIndex }) {
    const showCompactDevs = rc.devices.length > 16;
    const deviceSlots = showCompactDevs ? 1 : rc.devices.length;
    const totalChildren = deviceSlots + rc.activeNics.length;
    const branchCount = Math.min(totalChildren, 4);
    const childRowClass = cn(
        'gap-1.5',
        totalChildren <= 4 && 'grid',
        totalChildren === 1 && 'grid-cols-1',
        totalChildren === 2 && 'grid-cols-2',
        totalChildren === 3 && 'grid-cols-3',
        totalChildren === 4 && 'grid-cols-4',
        totalChildren > 4 && 'grid grid-cols-2 sm:grid-cols-4',
    );

    return (
        <div
            data-testid="topology-pcie-rc"
            className="rounded-md border p-2"
            style={{ backgroundColor: topo.pciBoxBg, borderColor: topo.pciBoxBorder }}
        >
            <div
                className="truncate rounded border px-2 py-0.5 text-center font-mono text-[10px] font-semibold"
                style={{
                    backgroundColor: topo.rcHeaderBg,
                    borderColor: topo.rcHeaderBorder,
                    color: topo.rcHeaderText,
                }}
                title={rc.tooltip}
            >
                {rc.label}
            </div>

            <div className="flex justify-center" aria-hidden="true">
                <svg width="2" height="8" viewBox="0 0 2 8">
                    <line x1="1" y1="0" x2="1" y2="8" stroke={topo.linkPciStroke} strokeWidth="1.5" />
                </svg>
            </div>

            <div
                className="truncate rounded px-2 py-0.5 text-center font-mono text-[10px] font-semibold"
                style={{ backgroundColor: topo.pciBarBg, color: topo.pciBarText }}
                title={rc.switchTooltip || rc.switchLabel}
            >
                {rc.switchLabel}
            </div>

            {totalChildren > 0 && (
                <>
                    <TopologyBranchTreeSvg
                        childCount={totalChildren > 4 ? branchCount : totalChildren}
                        stroke={topo.linkPciStroke}
                    />
                    <div className={childRowClass}>
                        {showCompactDevs ? (
                            <div
                                className="rounded-md border px-2.5 py-1.5 text-xs font-medium"
                                style={{
                                    backgroundColor: topo.accelAllocBg,
                                    borderColor: topo.accelAllocBorder,
                                    color: topo.accelAllocText,
                                }}
                            >
                                {formatCount(rc.allocCount)} allocated / {formatCount(rc.totalCount)} {accelLabel}
                                {group.accelModel ? ` (${group.accelModel})` : ''}
                            </div>
                        ) : (
                            rc.devices.map((dev, devIdx) => (
                                <TopologyDeviceTile
                                    key={`${rc.key}-${dev.device_id}-${devIdx}`}
                                    dev={dev}
                                    index={startTileIndex + devIdx}
                                    accelLabel={accelLabel}
                                    topo={topo}
                                />
                            ))
                        )}
                        {rc.activeNics.map((nic, nicIdx) => (
                            <TopologyNicTile
                                key={`${rc.key}-nic-${nic.displayDevice || nic.device}-${nicIdx}`}
                                nic={nic}
                                topo={topo}
                            />
                        ))}
                    </div>
                </>
            )}
        </div>
    );
}

function HardwareTopologyDiagram({ topologyModel, topo }) {
    const fabricStyle = fabricPaletteForMode(topo, topologyModel.transport.mode);
    const nicLegendPalette = nicPaletteForTag(topo, topologyModel.transport.shortLabel);
    const linkDash = topologyModel.transport.linkStyle === 'dashed' ? '4 2' : undefined;
    const connectorDash = topologyModel.transport.linkStyle === 'dashed' ? '5 3' : undefined;
    const groupCount = topologyModel.groups.length;
    const gridClass = cn(
        'grid gap-4',
        groupCount === 1 && 'grid-cols-1',
        groupCount === 2 && 'grid-cols-1 xl:grid-cols-2',
        groupCount >= 3 && 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3',
    );

    return (
        <div
            data-testid="hardware-topology-diagram"
            className="rounded-lg border p-4 space-y-2"
            style={{ backgroundColor: topo.canvasBg, borderColor: topo.cardBorder }}
        >
            {/* Top Control / Routing Plane Card + Headline & Legend Strip */}
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center">
                {topologyModel.controlPlane && (
                    <div
                        data-testid="topology-control-plane"
                        className="shrink-0 rounded-lg border px-3 py-2 text-left lg:max-w-xs"
                        style={{
                            backgroundColor: topo.controlBg,
                            borderColor: topo.controlBorder,
                            color: topo.controlText,
                        }}
                    >
                        <div className="truncate text-xs font-bold">
                            {topologyModel.controlPlane.title}
                        </div>
                        <div className="mt-0.5 truncate text-[10px]" style={{ color: topo.controlSubText }}>
                            {topologyModel.controlPlane.subtitle}
                        </div>
                    </div>
                )}

                <div className="min-w-0 flex-1 space-y-2 text-center">
                    <div
                        className="text-sm font-semibold tracking-tight"
                        style={{ color: topo.cardHeaderText }}
                    >
                        {topologyModel.headline}
                    </div>
                    <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px]">
                        {topologyModel.legend.hasCpu && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ backgroundColor: topo.cpuBg, borderColor: topo.cpuBorder }}
                                />
                                <span>CPU Socket</span>
                            </span>
                        )}
                        {topologyModel.legend.hasMemory && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ backgroundColor: topo.memoryBg, borderColor: topo.memoryBorder }}
                                />
                                <span>DIMM / NUMA Memory</span>
                            </span>
                        )}
                        {(topologyModel.legend.hasSwitchBars || topologyModel.legend.hasPciDomains) && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm"
                                    style={{ backgroundColor: topo.pciBarBg }}
                                />
                                <span>PCIe Switch / Bus</span>
                            </span>
                        )}
                        {topologyModel.legend.hasAllocatedDevices && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ backgroundColor: topo.accelAllocBg, borderColor: topo.accelAllocBorder }}
                                />
                                <span>Allocated {topologyModel.accelLabel}</span>
                            </span>
                        )}
                        {topologyModel.legend.hasIdleSlots && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ backgroundColor: topo.accelIdleBg, borderColor: topo.accelIdleBorder }}
                                />
                                <span>Unallocated / Idle {topologyModel.accelLabel}</span>
                            </span>
                        )}
                        {topologyModel.legend.hasActiveNics && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ backgroundColor: nicLegendPalette.bg, borderColor: nicLegendPalette.border }}
                                />
                                <span>Active {topologyModel.transport.shortLabel} NIC</span>
                            </span>
                        )}
                        {topologyModel.legend.hasNumaDomains && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <span
                                    className="inline-block h-2.5 w-3.5 rounded-sm border"
                                    style={{ borderColor: topo.numaDashedBorder, borderStyle: 'dashed' }}
                                />
                                <span>NUMA Domain Boundary</span>
                            </span>
                        )}
                        <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                            <svg width="18" height="8" viewBox="0 0 18 8" aria-hidden="true">
                                <line
                                    x1="0"
                                    y1="4"
                                    x2="18"
                                    y2="4"
                                    stroke={fabricStyle.linkStroke}
                                    strokeWidth="2"
                                    strokeDasharray={linkDash}
                                />
                            </svg>
                            <span>{topologyModel.transport.shortLabel} Fabric Link</span>
                        </span>
                        {(topologyModel.legend.hasPciDomains || topologyModel.legend.hasAllocatedDevices || topologyModel.legend.hasIdleSlots) && (
                            <span className="inline-flex items-center gap-1.5" style={{ color: topo.cardSubText }}>
                                <svg width="18" height="8" viewBox="0 0 18 8" aria-hidden="true">
                                    <line
                                        x1="0"
                                        y1="4"
                                        x2="18"
                                        y2="4"
                                        stroke={topo.linkPciStroke}
                                        strokeWidth="2"
                                    />
                                </svg>
                                <span>PCIe Direct Link</span>
                            </span>
                        )}
                    </div>
                </div>
            </div>

            {/* Orthogonal Control-Plane Distribution Trunk */}
            <TopologyControlTrunkSvg groupCount={groupCount} stroke={topo.controlLinkStroke} />

            {/* Merged Homogeneous Node Group Cards */}
            <div className={gridClass}>
                {topologyModel.groups.map((group, groupIdx) => {
                    const numaCount = group.numaDomains.length;
                    const numaDomainGridClass = cn(
                        'grid gap-3',
                        numaCount <= 1 && 'grid-cols-1',
                        numaCount === 2 && 'grid-cols-1 lg:grid-cols-2',
                        numaCount >= 3 && 'grid-cols-1 sm:grid-cols-2 xl:grid-cols-4',
                    );
                    const fabricDropGridClass = cn(
                        'grid gap-3 px-3',
                        numaCount <= 1 && 'grid-cols-1',
                        numaCount === 2 && 'grid-cols-2',
                        numaCount >= 3 && 'grid-cols-4',
                    );
                    let runningTileIndex = 0;

                    return (
                        <div key={`${group.fingerprint}-${groupIdx}`} className="flex flex-col">
                            <div
                                data-testid="topology-node-group-card"
                                className="flex-1 rounded-lg border p-3.5 space-y-3"
                                style={{ backgroundColor: topo.cardBg, borderColor: topo.cardBorder }}
                            >
                                {/* Card Header (plain span, never Button variant="link") */}
                                <div className="space-y-0.5">
                                    <div
                                        className="text-xs font-bold leading-snug"
                                        style={{ color: topo.cardHeaderText }}
                                        title={group.allNodeNamesTooltip}
                                    >
                                        <span>{group.headerTitle}</span>
                                    </div>
                                    {group.specSubtitle && (
                                        <div
                                            className="text-[11px] leading-snug"
                                            style={{ color: topo.cardSubText }}
                                        >
                                            {group.specSubtitle}
                                        </div>
                                    )}
                                </div>

                                {/* Side-by-Side Dashed NUMA Domain Columns */}
                                {numaCount > 0 && (
                                    <div className={numaDomainGridClass}>
                                        {group.numaDomains.map((nd) => (
                                            <div
                                                key={`numa-domain-${nd.numaIndex}`}
                                                data-testid="topology-numa-domain"
                                                className="flex flex-col rounded-lg border p-2.5 space-y-2"
                                                style={{
                                                    backgroundColor: topo.numaDomainBg,
                                                    borderColor: topo.numaDashedBorder,
                                                    borderStyle: 'dashed',
                                                }}
                                            >
                                                {nd.dimmLabel && (
                                                    <div
                                                        className="rounded border px-2 py-1 text-center text-[11px] font-medium"
                                                        style={{
                                                            backgroundColor: topo.memoryBg,
                                                            borderColor: topo.memoryBorder,
                                                            color: topo.memoryText,
                                                        }}
                                                    >
                                                        {nd.dimmLabel}
                                                    </div>
                                                )}

                                                {nd.cpuTitle && (
                                                    <div
                                                        className="rounded border px-2.5 py-1.5"
                                                        style={{
                                                            backgroundColor: topo.cpuBg,
                                                            borderColor: topo.cpuBorder,
                                                            color: topo.cpuText,
                                                        }}
                                                    >
                                                        <div className="truncate text-[11px] font-semibold">
                                                            {nd.cpuTitle}
                                                        </div>
                                                        {nd.cpuSubtitle && (
                                                            <div className="text-[10px]" style={{ color: topo.cpuSubText }}>
                                                                {nd.cpuSubtitle}
                                                            </div>
                                                        )}
                                                    </div>
                                                )}

                                                {nd.cpuTitle && nd.rootComplexes.length > 0 && (
                                                    <div className="flex justify-center" aria-hidden="true">
                                                        <svg width="2" height="10" viewBox="0 0 2 10">
                                                            <line x1="1" y1="0" x2="1" y2="10" stroke={topo.linkPciStroke} strokeWidth="1.5" />
                                                        </svg>
                                                    </div>
                                                )}

                                                {/* Stacked PCIe Root Complexes inside NUMA Domain */}
                                                <div className="flex flex-col space-y-2">
                                                    {nd.rootComplexes.map((rc, rcIdx) => {
                                                        const startTileIndex = runningTileIndex;
                                                        runningTileIndex += rc.devices.length;
                                                        return (
                                                            <React.Fragment key={rc.key}>
                                                                {rcIdx > 0 && (
                                                                    <div className="flex justify-center" aria-hidden="true">
                                                                        <svg width="2" height="8" viewBox="0 0 2 8">
                                                                            <line x1="1" y1="0" x2="1" y2="8" stroke={topo.linkPciStroke} strokeWidth="1.5" />
                                                                        </svg>
                                                                    </div>
                                                                )}
                                                                <TopologyRootComplexBlock
                                                                    rc={rc}
                                                                    group={group}
                                                                    accelLabel={topologyModel.accelLabel}
                                                                    topo={topo}
                                                                    startTileIndex={startTileIndex}
                                                                />
                                                            </React.Fragment>
                                                        );
                                                    })}
                                                </div>
                                            </div>
                                        ))}
                                    </div>
                                )}

                                {/* Unassigned Slots Bay (BDF-less idle slots on nodes with physical PCI devices) */}
                                {group.unassignedDevices && group.unassignedDevices.length > 0 && (
                                    <div
                                        data-testid="topology-unassigned-slots"
                                        className="rounded-md border p-2 space-y-1.5"
                                        style={{ backgroundColor: topo.pciBoxBg, borderColor: topo.pciBoxBorder }}
                                    >
                                        <div
                                            className="rounded px-2 py-0.5 font-mono text-[10px] font-semibold"
                                            style={{ backgroundColor: topo.pciBarBg, color: topo.pciBarText }}
                                        >
                                            Unassigned Slots
                                        </div>
                                        <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
                                            {group.unassignedDevices.map((dev, devIdx) => {
                                                const tileIdx = runningTileIndex;
                                                runningTileIndex += 1;
                                                return (
                                                    <TopologyDeviceTile
                                                        key={`unassigned-${dev.device_id}-${devIdx}`}
                                                        dev={dev}
                                                        index={tileIdx}
                                                        accelLabel={topologyModel.accelLabel}
                                                        topo={topo}
                                                    />
                                                );
                                            })}
                                        </div>
                                    </div>
                                )}
                            </div>

                            {/* Per-NUMA Fabric Vertical Drop Connectors */}
                            <div className={fabricDropGridClass} aria-hidden="true">
                                {(numaCount > 0 ? group.numaDomains : [{ numaIndex: 0 }]).map((nd) => (
                                    <div key={`fabric-drop-${nd.numaIndex}`} className="flex justify-center">
                                        <svg width="4" height="20" viewBox="0 0 4 20">
                                            <line
                                                x1="2"
                                                y1="0"
                                                x2="2"
                                                y2="20"
                                                stroke={fabricStyle.linkStroke}
                                                strokeWidth="2"
                                                strokeDasharray={connectorDash}
                                            />
                                        </svg>
                                    </div>
                                ))}
                            </div>
                        </div>
                    );
                })}
            </div>

            {/* Bottom Data Plane Fabric Banner */}
            <div
                data-testid="topology-fabric-banner"
                className="rounded-lg border px-4 py-2.5 text-center"
                style={{
                    backgroundColor: fabricStyle.bg,
                    borderColor: fabricStyle.border,
                    color: fabricStyle.text,
                }}
            >
                <div className="text-xs font-bold">{topologyModel.fabricTitle}</div>
                {topologyModel.fabricMeta && (
                    <div className="mt-0.5 text-[11px]" style={{ color: fabricStyle.subText }}>
                        {topologyModel.fabricMeta}
                    </div>
                )}
            </div>
        </div>
    );
}

export function HardwareTab({ task, telemetry, onSelectTab, computing = false, telemetryLoading = false }) {
    const isComputing = Boolean(computing || telemetryLoading);
    const sectionAlerts = useMemo(
        () => (isComputing ? {} : buildSimulationSectionAlerts(task, telemetry)),
        [isComputing, task, telemetry],
    );
    const palette = useSimulationChartPalette();
    const topo = palette.topology;
    const info = useMemo(() => resolveHardwareSummary(task, telemetry), [task, telemetry]);
    // Pool scope: nodes shared with other pools keep node-level (not per-pool) metrics, while
    // allocated cards and device ownership still belong to the selected pool.
    const sharedNodes = Array.isArray(telemetry?.pool_scope?.shared_nodes) ? telemetry.pool_scope.shared_nodes : EMPTY_ARR;
    const hardwareAttribution = telemetry?.pool_scope?.hardware_attribution;
    const topologyModel = useMemo(() => buildHardwareTopologyModel(task, telemetry), [task, telemetry]);
    const deviceInfoExpr = resolveDeviceMetric(info.serverTelemetry, 'device_info');
    const deviceVramExpr = resolveDeviceMetric(info.serverTelemetry, 'vram');
    const deviceVramAggExpr = resolveDeviceMetric(info.serverTelemetry, 'vram', { aggregated: true });
    const hasInventory = info.perNodeRows.length > 0
        || info.perPodRows.length > 0
        || Boolean(info.cacheHierarchy)
        || topologyModel.available;

    const allocatedCardValue = useMemo(() => {
        const effectiveSource = info.totalAllocLowerBound ? ALLOCATION_SOURCE_PROBE : info.totalAllocSource;
        const allocText = formatAllocatedCount(info.totalAlloc, effectiveSource);
        if (allocText !== null && info.totalAccelCap !== null && info.totalAccelCap > 0) {
            return `${allocText} / ${formatCount(info.totalAccelCap)}`;
        }
        if (allocText !== null) {
            return `${allocText} allocated`;
        }
        if (info.totalAccelCap !== null && info.totalAccelCap > 0) {
            return `${formatCount(info.totalAccelCap)} capacity`;
        }
        return '—';
    }, [info.totalAlloc, info.totalAllocLowerBound, info.totalAllocSource, info.totalAccelCap]);

    const nodeCapacityText = useMemo(() => {
        if (info.totalAccelCap !== null && info.totalAccelAllocatable !== null) {
            return `${formatCount(info.totalAccelCap)} total · ${formatCount(info.totalAccelAllocatable)} allocatable`;
        }
        if (info.totalAccelCap !== null) {
            return `${formatCount(info.totalAccelCap)} total`;
        }
        return '—';
    }, [info.totalAccelCap, info.totalAccelAllocatable]);

    const nodesPodsValue = (info.nodeCount > 0 || info.podCount > 0)
        ? `${formatCount(info.nodeCount)} ${info.nodeCount === 1 ? 'node' : 'nodes'} · ${formatCount(info.podCount)} ${info.podCount === 1 ? 'pod' : 'pods'}`
        : (isComputing ? '—' : 'Not reported');

    const hostComputeValue = info.totalCpuCapCores !== null
        ? formatCores(info.totalCpuCapCores)
        : info.totalHostMemBytes !== null
            ? (formatBytes(info.totalHostMemBytes) || (isComputing ? '—' : 'Not reported'))
            : (isComputing ? '—' : 'Not reported');

    const fallbackMessage = !info.isDeployment
        ? 'This benchmark targeted an external inference endpoint without cluster node or pod visibility. Known target metadata and any recorded hardware label remain summarized above.'
        : (info.serverTelemetry?.status === 'unavailable' || info.serverTelemetry?.available === false)
            ? 'Server-side cluster telemetry was disabled or unavailable during this run. Enable cluster telemetry collection to capture node specifications and serving pod hardware allocations.'
            : 'No per-node or per-pod hardware inventory was recorded in this legacy run snapshot. New cluster runs automatically capture node and pod hardware specifications.';
    const sharedNodeDetail = hardwareAttribution === 'merged'
        ? 'also runs pods of other pools; node capacity, allocated cards and accelerator data cover all pools.'
        : 'also runs pods of other pools; node capacity and whole-machine utilization/power cover every pool on it, while allocated cards and device ownership belong only to this pool.';

    return (
        <div className="space-y-6">
            {hardwareAttribution === 'merged' && (
                <p className="text-xs text-theme-muted" data-pool-hardware-merged-note="true">
                    {'This run has no per-pool hardware attribution; hardware figures are the merged Model Service view.'}
                </p>
            )}
            {sharedNodes.length > 0 && (
                <p className="text-xs text-theme-muted" data-shared-node-note="true">
                    {`Shared node${sharedNodes.length > 1 ? 's' : ''} ${sharedNodes.join(', ')}: ${sharedNodeDetail}`}
                </p>
            )}
            {info.allocationPermissionHint && (
                <p className="text-xs text-theme-muted" data-allocation-permission-note="true">
                    {info.allocationPermissionHint}
                </p>
            )}
            {/* Section 1: Hardware Overview (5 StatCards) */}
            <section className="space-y-3" aria-labelledby="hardware-overview-heading">
                <div className="flex items-center gap-1.5">
                    <SectionLabel className="mb-0" tone="cyan">
                        <span id="hardware-overview-heading">Hardware Overview</span>
                    </SectionLabel>
                    <HelpTooltip
                        label="Hardware Overview help"
                        align="start"
                        iconSize={12}
                        formula={`Inventory = Target_Metadata ∪ kube_node_status_capacity ∪ kube_pod_container_resource_requests ∪ ${deviceInfoExpr}`}
                    >
                        Summary of the target environment, accelerator hardware profile, participating cluster nodes and pods, and host compute capacity for this benchmark run.
                    </HelpTooltip>
                    {!isComputing && !(topologyModel.available && topologyModel.groups.length > 0) && (
                        <AlertTooltip alerts={sectionAlerts['h-topology']} label="Hardware Overview issues" />
                    )}
                </div>

                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
                    <StatCard
                        compact
                        icon={<Server className="h-4 w-4" />}
                        title="Target Environment"
                        help="Execution target mode, cluster/namespace or sanitized endpoint, model identifier, and serving topology captured for the run."
                        helpFormula="Target = Deployment(Cluster / Namespace, Topology) | External(URL)"
                        helpAlign="start"
                        value={info.targetHeadline}
                        details={[
                            {
                                label: 'Mode',
                                value: info.endpointModeLabel,
                                help: 'Whether benchmark traffic targeted a cluster-managed deployment or an external HTTP(S) endpoint.',
                                formula: 'Mode ∈ {Deployment, External Endpoint}',
                            },
                            {
                                label: 'Topology',
                                value: info.topologyLabel || '—',
                                help: 'Serving architecture (Aggregated workers vs. Prefill/Decode disaggregation).',
                                formula: 'Topology = Disaggregated iff Prefill_Pool ≠ ∅ else Aggregated',
                            },
                            {
                                label: 'Model',
                                value: info.modelName || '—',
                                help: 'Model identifier served by the target inference endpoint.',
                                formula: 'Model = Run_Manifest.target.model_name',
                            },
                            info.isDeployment
                                ? {
                                    label: 'Guide',
                                    value: info.guideType ? displayName(info.guideType) : (info.deploymentName || '—'),
                                    help: 'Deployment recipe or service name associated with the benchmarked model service.',
                                    formula: 'Guide = Server_Telemetry.guide_type ?? Deployment_Name',
                                }
                                : {
                                    label: 'Endpoint',
                                    value: info.endpointUrl || '—',
                                    help: 'Sanitized base URL targeted by the benchmark client.',
                                    formula: 'Endpoint = Sanitized_URL(target.endpoint_url)',
                                },
                        ]}
                    />

                    <StatCard
                        compact
                        icon={<Layers className="h-4 w-4" />}
                        title="Serving Nodes & Pods"
                        help="Count of distinct Kubernetes nodes hosting serving pods and total participating pods broken down by serving role."
                        helpFormula="Nodes = count(kube_node_info);  Pods = count(kube_pod_info)  (role ≠ runner)"
                        helpAlign="center"
                        value={nodesPodsValue}
                        details={[
                            {
                                label: 'Role Breakdown',
                                value: info.roleBreakdownLabel || '—',
                                help: 'Pod counts partitioned across Prefill, Decode, Worker, and Router roles.',
                                formula: 'Count(role) = |{p ∈ kube_pod_info : effective_role(p) = role}|',
                            },
                            {
                                label: 'Serving Pods',
                                value: info.perPodRows.length > 0
                                    ? formatCount(info.servingPodCount)
                                    : (info.podCount > 0 ? formatCount(info.podCount) : '—'),
                                help: 'Total model-serving pods excluding gateway routers and benchmark client jobs.',
                                formula: 'Serving_Pods = |{p ∈ kube_pod_info : p.role ∉ {epp, router, runner}}|',
                            },
                        ]}
                    />

                    <StatCard
                        compact
                        icon={<Cpu className="h-4 w-4" />}
                        title="Accelerator Profile"
                        help="Profile-driven accelerator hardware model, vendor, and metric group detected on participating serving nodes or recorded on the task."
                        helpFormula={`Profile = count(${deviceInfoExpr}) ∪ Hardware_Profile ?? Task_Hardware`}
                        helpAlign="center"
                        value={isComputing && info.acceleratorModel === 'Not reported' ? '—' : info.acceleratorModel}
                        details={[
                            {
                                label: 'Profile',
                                value: info.profileName || '—',
                                help: 'Matched hardware profile display name or identifier from the cluster hardware registry.',
                                formula: 'Profile_Name = Hardware_Profile.display_name ?? Hardware_Profile.id',
                            },
                            {
                                label: 'Vendor',
                                value: info.profileVendor || '—',
                                help: 'Hardware vendor reported by the matched cluster hardware profile.',
                                formula: 'Vendor = Hardware_Profile.vendor',
                            },
                            {
                                label: 'Metric Group',
                                value: info.accelLabel,
                                help: 'Profile-defined accelerator group label used across telemetry charts and tables.',
                                formula: 'Metric_Group = Hardware_Profile.ui.labels.metric_group ?? "Accelerator"',
                            },
                        ]}
                    />

                    <StatCard
                        compact
                        icon={<MemoryStick className="h-4 w-4" />}
                        title="Allocated Accelerators & Device Memory"
                        help="Total accelerator devices allocated to serving pods versus aggregate node device capacity and total reported device memory."
                        helpFormula={`Allocated = sum(kube_pod_container_resource_requests);  Total_Mem = ${deviceVramAggExpr}`}
                        helpAlign="center"
                        value={allocatedCardValue}
                        details={[
                            {
                                label: 'Device Memory',
                                value: formatDeviceMemorySummary(info.totalDeviceMemBytes, info.uniformDeviceMemCount),
                                help: 'Total accelerator memory across participating serving devices (adaptively scaled across B to PiB).',
                                formula: `Total_Device_Mem = ${deviceVramAggExpr}  (B..PiB)`,
                            },
                            {
                                label: 'Node Capacity',
                                value: nodeCapacityText,
                                help: 'Aggregate node-level accelerator capacity and allocatable device slots sourced from cluster telemetry.',
                                formula: 'Node_Cap = sum(kube_node_status_capacity);  Allocatable = sum(kube_node_status_allocatable)',
                            },
                            {
                                label: 'Allocation Source',
                                value: info.allocationSourceHint,
                                help: info.allocationPermissionHint
                                    || 'Exact per-pod counts come from DRA ResourceClaims when readable; otherwise counts are lower bounds from accelerator probes.',
                                formula: 'Allocation_Source = dra-resource-claims ?? pod-accelerator-probes',
                            },
                        ]}
                    />

                    <StatCard
                        compact
                        icon={<HardDrive className="h-4 w-4" />}
                        title="Host Compute & Memory"
                        help="Aggregate host CPU core capacity, allocatable CPU cores, host RAM capacity, and local filesystem size across participating nodes."
                        helpFormula='Host_CPU = sum(kube_node_status_capacity{resource="cpu"});  Host_RAM = sum(kube_node_status_capacity{resource="memory"})'
                        helpAlign="end"
                        value={hostComputeValue}
                        details={[
                            {
                                label: 'Allocatable CPU',
                                value: info.totalCpuAllocCores !== null ? formatCores(info.totalCpuAllocCores) : '—',
                                help: 'Sum of Kubernetes allocatable host CPU cores available to workloads across participating nodes.',
                                formula: 'Allocatable_CPU = sum(kube_node_status_allocatable{resource="cpu"})  [fallback: count(node_cpu_seconds_total{mode="idle"})]',
                            },
                            {
                                label: 'Host Memory',
                                value: info.totalHostMemBytes !== null ? (formatBytes(info.totalHostMemBytes) || '—') : '—',
                                help: 'Total host system RAM across participating nodes (adaptively scaled across B to PiB).',
                                formula: 'Host_Mem = sum(kube_node_status_capacity{resource="memory"})  [fallback: sum(node_memory_MemTotal_bytes) | sum(machine_memory_bytes)]',
                            },
                            {
                                label: 'Storage',
                                value: info.totalStorageBytes !== null ? (formatBytes(info.totalStorageBytes) || '—') : '—',
                                help: 'Total local filesystem capacity observed on participating nodes (adaptively scaled across B to PiB).',
                                formula: 'Storage = sum(node_filesystem_size_bytes{mountpoint="/", fstype!="tmpfs"})',
                            },
                        ]}
                    />
                </div>
            </section>

            {/* Section 1b: Hardware Architecture & Interconnect Topology */}
            {topologyModel.available && topologyModel.groups.length > 0 && (
                <Panel
                    title="Hardware Architecture & Interconnect Topology"
                    alerts={sectionAlerts['h-topology']}
                    help="Telemetry-derived node hardware topology merging homogeneous nodes into single cards, detailing Memory/NUMA, CPU sockets, PCI bus domains, allocated vs. idle accelerators, deployment-active NICs, and the observed RDMA vs. TCP data plane fabric."
                    helpFormula={`Topology = GroupBySpec(node_memory_numa_MemTotal_bytes, node_cpu_info, ${deviceInfoExpr}) ⊗ ActiveNICs(node_infiniband_port_data_{received|transmitted}_bytes_total, container_network_{transmit|receive}_bytes_total) ⊗ vllm:nixl_bytes_transferred_sum`}
                    computing={isComputing}
                    computingLabel="Collecting hardware inventory…"
                >
                    <HardwareTopologyDiagram topologyModel={topologyModel} topo={topo} />
                </Panel>
            )}

            {/* Section 2: Node Hardware Specifications */}
            {info.perNodeRows.length > 0 && (
                <Panel
                    title="Node Hardware Specifications"
                    help="Per-node hardware inventory, accelerator allocation, CPU and host memory capacity, platform metadata, and active network interfaces. Click a node name to inspect its time-series telemetry on the System tab."
                    helpFormula={`Node_Spec(n) = {${deviceInfoExpr}, ${deviceVramExpr}, kube_node_status_capacity, kube_node_info, node_uname_info, node_network_up}`}
                    computing={isComputing}
                    computingLabel="Collecting hardware inventory…"
                >
                    <div className="overflow-x-auto lg:overflow-visible">
                        <table className="w-full text-left text-xs">
                            <thead className="border-b border-theme-border text-[11px] uppercase text-theme-muted">
                                <tr>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Node</span>
                                            <HelpTooltip
                                                label="Node column help"
                                                align="start"
                                                iconSize={11}
                                                formula="Click node → SystemTab(initialNode = node)"
                                            >
                                                Kubernetes worker node hosting one or more serving pods. Click a node name to jump to the System tab filtered to that node.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Roles &amp; Pods</span>
                                            <HelpTooltip
                                                label="Roles and Pods column help"
                                                align="start"
                                                iconSize={11}
                                                formula="Roles = distinct(role(p) : p ∈ kube_pod_info(node))"
                                            >
                                                Serving roles (Prefill, Decode, Worker) and pod count scheduled on this node.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>{info.accelLabel}</span>
                                            <HelpTooltip
                                                label={`${info.accelLabel} column help`}
                                                align="center"
                                                iconSize={11}
                                                formula={`Allocation = sum by (node) (kube_pod_container_resource_requests) / sum by (node) (kube_node_status_capacity)  [count(${deviceInfoExpr})]`}
                                            >
                                                Node-isolated accelerator model name and allocated versus total node device capacity.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>Device Memory</span>
                                            <HelpTooltip
                                                label="Device Memory column help"
                                                align="center"
                                                iconSize={11}
                                                formula={`Node_Device_Mem = sum by (node) (${deviceVramExpr});  Per_Device = Node_Device_Mem / Allocated_Devices`}
                                            >
                                                Total reported device memory on this node and derived per-device capacity (adaptively scaled across B to PiB).
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Host CPU &amp; Platform</span>
                                            <HelpTooltip
                                                label="Host CPU and Platform column help"
                                                align="center"
                                                iconSize={11}
                                                formula='CPU = kube_node_status_{capacity|allocatable}{resource="cpu"} [node_cpu_info];  Platform = kube_node_info · node_uname_info'
                                            >
                                                Node CPU capacity and allocatable cores along with CPU architecture, OS image, kernel, kubelet, and container runtime versions.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>Host Memory &amp; Storage</span>
                                            <HelpTooltip
                                                label="Host Memory and Storage column help"
                                                align="end"
                                                iconSize={11}
                                                formula='RAM = kube_node_status_capacity{resource="memory"} [node_memory_MemTotal_bytes];  Storage = node_filesystem_size_bytes{mountpoint="/", fstype!="tmpfs"}'
                                            >
                                                Host system RAM and local filesystem capacity on this node (adaptively scaled across B to PiB).
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Active NICs</span>
                                            <HelpTooltip
                                                label="Active NICs column help"
                                                align="end"
                                                iconSize={11}
                                                formula="NICs = {device ∈ node_network_up == 1 | node_network_speed_bytes | node_infiniband_port_data_{received|transmitted}_bytes_total}"
                                            >
                                                Physical or high-speed network interfaces observed on this node during telemetry collection.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-theme-border">
                                {info.perNodeRows.map((row, idx) => {
                                    const nodeName = nonEmptyText(row?.node) || '—';
                                    const roles = Array.isArray(row?.roles) ? row.roles : EMPTY_ARR;
                                    const hasPodsArray = Array.isArray(row?.pods);
                                    const pods = hasPodsArray ? row.pods : EMPTY_ARR;
                                    const podCount = firstFinite(row?.pod_count, hasPodsArray ? pods.length : null);

                                    const nodeModel = nonEmptyText(row?.accelerator_model)
                                        || (info.perNodeRows.length === 1 && info.acceleratorModel !== 'Not reported'
                                            ? nonEmptyText(info.acceleratorModel)
                                            : null);
                                    const nodeAlloc = firstFinite(row?.allocated_accelerators);
                                    const nodeAllocSource = rowAllocationSource(row, info.allocationSource);
                                    const nodeCap = firstFinite(row?.accelerator_capacity);
                                    const nodeAllocatable = firstFinite(row?.accelerator_allocatable);

                                    const nodeDeviceMemBytes = firstFinite(row?.gpu_memory_total_bytes);
                                    const perDeviceBytes = (nodeDeviceMemBytes !== null && nodeDeviceMemBytes > 0 && nodeAlloc !== null && nodeAlloc > 0)
                                        ? nodeDeviceMemBytes / nodeAlloc
                                        : null;

                                    const cpuCap = firstFinite(row?.cpu_capacity_cores);
                                    const cpuAlloc = firstFinite(row?.cpu_allocatable_cores);
                                    const platformPrimary = [nonEmptyText(row?.architecture), nonEmptyText(row?.os_image)]
                                        .filter(Boolean)
                                        .join(' · ');
                                    const platformSecondary = [
                                        nonEmptyText(row?.kernel_version) ? `kernel ${row.kernel_version}` : null,
                                        nonEmptyText(row?.kubelet_version),
                                        nonEmptyText(row?.container_runtime),
                                    ]
                                        .filter(Boolean)
                                        .join(' · ');

                                    const hostMemBytes = firstFinite(row?.memory_capacity_bytes, row?.memory_total_bytes);
                                    const fsSizeBytes = firstFinite(row?.filesystem_size_bytes);
                                    const fsAvailBytes = firstFinite(row?.filesystem_avail_bytes);

                                    const nics = (
                                        nodeName !== '—'
                                        && Array.isArray(topologyModel.nodeTableNicsByNode?.[nodeName])
                                    )
                                        ? topologyModel.nodeTableNicsByNode[nodeName]
                                        : extractNicNames(row?.network_interfaces);
                                    const visibleNics = nics.slice(0, MAX_VISIBLE_NICS);
                                    const overflowNics = nics.length - visibleNics.length;

                                    const nodeAllocText = formatAllocatedCount(nodeAlloc, nodeAllocSource);
                                    let allocLabel = '—';
                                    if (nodeAllocText !== null && nodeCap !== null && nodeCap > 0) {
                                        allocLabel = `${nodeAllocText} / ${formatCount(nodeCap)}`;
                                    } else if (nodeAllocText !== null) {
                                        allocLabel = `${nodeAllocText} allocated`;
                                    } else if (nodeCap !== null && nodeCap > 0) {
                                        allocLabel = `${formatCount(nodeCap)} capacity`;
                                    }

                                    return (
                                        <tr
                                            key={nodeName !== '—' ? `${nodeName}-${idx}` : `node-${idx}`}
                                            className="text-theme-text transition-colors hover:bg-slate-50/80 dark:hover:bg-slate-800/40"
                                        >
                                            <td className="px-3 py-2.5 align-top whitespace-nowrap">
                                                {nodeName !== '—' ? (
                                                    <Button
                                                        variant="link"
                                                        size="xs"
                                                        onClick={() => onSelectTab?.('system', null, { node: nodeName })}
                                                        title={`Inspect ${nodeName} metrics on System tab`}
                                                        className="simulation-nav-link h-auto px-0 py-0 font-mono text-xs font-semibold text-emerald-600 hover:text-emerald-500 dark:text-emerald-300 dark:hover:text-emerald-200"
                                                    >
                                                        {nodeName}
                                                    </Button>
                                                ) : (
                                                    <span className="font-mono text-theme-muted">—</span>
                                                )}
                                            </td>
                                            <td className="px-3 py-2.5 align-top">
                                                {roles.length === 0 && podCount === null ? (
                                                    <span className="font-mono text-theme-muted">—</span>
                                                ) : (
                                                    <>
                                                        <div className="flex flex-wrap items-center gap-1">
                                                            {roles.map((role) => (
                                                                <Badge key={role} tone={roleBadgeTone(role)} size="xs">
                                                                    {roleDisplayLabel(role)}
                                                                </Badge>
                                                            ))}
                                                            {podCount !== null && (
                                                                <span className="text-[11px] text-theme-muted" title={pods.join(', ')}>
                                                                    {formatCount(podCount)} {podCount === 1 ? 'pod' : 'pods'}
                                                                </span>
                                                            )}
                                                        </div>
                                                        {pods.length > 0 && (
                                                            <div className="mt-0.5 max-w-[14rem] truncate font-mono text-[10px] text-theme-muted" title={pods.join(', ')}>
                                                                {pods.join(', ')}
                                                            </div>
                                                        )}
                                                    </>
                                                )}
                                            </td>
                                            <td className="px-3 py-2.5 align-top">
                                                <div className="font-medium text-theme-text">
                                                    {nodeModel || '—'}
                                                </div>
                                                <div className="mt-0.5 font-mono text-[11px] text-theme-muted">
                                                    {allocLabel}
                                                    {nodeAllocatable !== null ? ` · ${formatCount(nodeAllocatable)} allocatable` : ''}
                                                </div>
                                            </td>
                                            <td className="px-3 py-2.5 align-top text-right font-mono whitespace-nowrap">
                                                <div>{nodeDeviceMemBytes !== null ? (formatBytes(nodeDeviceMemBytes) || '—') : '—'}</div>
                                                {perDeviceBytes !== null && (
                                                    <div className="mt-0.5 text-[10px] text-theme-muted">
                                                        {formatCount(nodeAlloc)} × {formatBytes(perDeviceBytes)}
                                                    </div>
                                                )}
                                            </td>
                                            <td className="px-3 py-2.5 align-top">
                                                <div className="font-mono text-theme-text">
                                                    {cpuCap !== null
                                                        ? (cpuAlloc !== null
                                                            ? `${formatCores(cpuCap)} (${formatDecimal(cpuAlloc)} alloc)`
                                                            : formatCores(cpuCap))
                                                        : (cpuAlloc !== null
                                                            ? `${formatCores(cpuAlloc)} allocatable`
                                                            : '—')}
                                                </div>
                                                {platformPrimary && (
                                                    <div className="mt-0.5 text-[11px] text-theme-muted">{platformPrimary}</div>
                                                )}
                                                {platformSecondary && (
                                                    <div className="mt-0.5 font-mono text-[10px] text-theme-muted">{platformSecondary}</div>
                                                )}
                                            </td>
                                            <td className="px-3 py-2.5 align-top text-right font-mono whitespace-nowrap">
                                                <div>{hostMemBytes !== null ? (formatBytes(hostMemBytes) || '—') : '—'}</div>
                                                {fsSizeBytes !== null ? (
                                                    <div className="mt-0.5 text-[10px] text-theme-muted">
                                                        Disk: {formatBytes(fsSizeBytes)}
                                                    </div>
                                                ) : fsAvailBytes !== null ? (
                                                    <div className="mt-0.5 text-[10px] text-theme-muted">
                                                        Avail: {formatBytes(fsAvailBytes)}
                                                    </div>
                                                ) : null}
                                            </td>
                                            <td className="px-3 py-2.5 align-top">
                                                {visibleNics.length > 0 ? (
                                                    <div className="flex flex-wrap items-center gap-1" title={nics.join(', ')}>
                                                        {visibleNics.map((nic) => (
                                                            <Badge key={nic} tone="neutral" size="xs">
                                                                {nic}
                                                            </Badge>
                                                        ))}
                                                        {overflowNics > 0 && (
                                                            <Badge tone="neutral" size="xs">
                                                                +{formatCount(overflowNics)}
                                                            </Badge>
                                                        )}
                                                    </div>
                                                ) : (
                                                    <span className="font-mono text-theme-muted">—</span>
                                                )}
                                            </td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                </Panel>
            )}

            {/* Section 3: Serving Pod Hardware Allocation */}
            {info.perPodRows.length > 0 && (
                <Panel
                    title="Serving Pod Hardware Allocation"
                    help="Kubernetes resource requests, limits, and accelerator allocations per participating serving pod. Click a scheduled node name to jump to its System metrics."
                    helpFormula={`Pod_Alloc(p) = {kube_pod_info, kube_pod_container_resource_{requests|limits}, ${deviceVramExpr}}`}
                    computing={isComputing}
                    computingLabel="Collecting hardware inventory…"
                >
                    <div className="overflow-x-auto lg:overflow-visible">
                        <table className="w-full text-left text-xs">
                            <thead className="border-b border-theme-border text-[11px] uppercase text-theme-muted">
                                <tr>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Pod</span>
                                            <HelpTooltip
                                                label="Pod column help"
                                                align="start"
                                                iconSize={11}
                                                formula="Pod = kube_pod_info{pod}"
                                            >
                                                Kubernetes pod name participating in model serving or request routing during the run.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Node</span>
                                            <HelpTooltip
                                                label="Pod Node column help"
                                                align="start"
                                                iconSize={11}
                                                formula="Click node → SystemTab(initialNode = pod.node)"
                                            >
                                                Scheduled Kubernetes node for this pod. Click to open the System tab scoped to that node.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2">
                                        <span className="inline-flex items-center gap-1">
                                            <span>Role</span>
                                            <HelpTooltip
                                                label="Pod Role column help"
                                                align="center"
                                                iconSize={11}
                                                formula="Role ∈ {Prefill, Decode, Worker, Router}"
                                            >
                                                Serving role assigned to this pod within the deployment topology.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>Allocated {info.accelLabel}</span>
                                            <HelpTooltip
                                                label="Pod Allocated Accelerators column help"
                                                align="center"
                                                iconSize={11}
                                                formula="Allocated_Devices = sum by (pod) (max(kube_pod_container_resource_limits, kube_pod_container_resource_requests))"
                                            >
                                                Number of accelerator devices allocated to this pod from device allocations or container resource declarations.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>CPU (Req / Limit)</span>
                                            <HelpTooltip
                                                label="Pod CPU Requests and Limits column help"
                                                align="center"
                                                iconSize={11}
                                                formula='CPU_Req_or_Lim = sum by (pod) (kube_pod_container_resource_{requests|limits}{resource="cpu"})'
                                            >
                                                Aggregated container CPU requests and limits (cores) declared on the pod spec.
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>Memory (Req / Limit)</span>
                                            <HelpTooltip
                                                label="Pod Memory Requests and Limits column help"
                                                align="end"
                                                iconSize={11}
                                                formula='Mem_Req_or_Lim = sum by (pod) (kube_pod_container_resource_{requests|limits}{resource="memory"})'
                                            >
                                                Aggregated container host memory requests and limits declared on the pod spec (adaptively scaled across B to PiB).
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                    <th className="px-3 py-2 text-right">
                                        <span className="inline-flex items-center justify-end gap-1">
                                            <span>Device Memory</span>
                                            <HelpTooltip
                                                label="Pod Device Memory column help"
                                                align="end"
                                                iconSize={11}
                                                formula={`Device_Mem = mean_t(sum by (pod) (${deviceVramExpr}))`}
                                            >
                                                Observed total accelerator memory capacity on devices assigned to this pod (adaptively scaled across B to PiB).
                                            </HelpTooltip>
                                        </span>
                                    </th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-theme-border">
                                {info.perPodRows.map((pod, idx) => {
                                    const podName = nonEmptyText(pod?.pod || pod?.name) || `pod-${idx}`;
                                    const podNode = nonEmptyText(pod?.node);
                                    const role = effectivePodRole(pod);
                                    const podAlloc = firstFinite(pod?.allocated_accelerators);
                                    const podAllocSource = rowAllocationSource(pod, info.allocationSource);
                                    const podAllocText = formatAllocatedCount(podAlloc, podAllocSource);
                                    const cpuReq = firstFinite(pod?.cpu_request_cores);
                                    const cpuLim = firstFinite(pod?.cpu_limit_cores);
                                    const memReq = firstFinite(pod?.memory_request_bytes);
                                    const memLim = firstFinite(pod?.memory_limit_bytes);
                                    const podDevMem = firstFinite(
                                        pod?.gpu_memory_total_bytes?.mean,
                                        pod?.gpu_memory_total_bytes?.max,
                                        pod?.gpu_memory_total_bytes,
                                    );

                                    const cpuText = (cpuReq !== null || cpuLim !== null)
                                        ? `${cpuReq !== null ? formatDecimal(cpuReq) : '—'} / ${cpuLim !== null ? formatDecimal(cpuLim) : '—'} cores`
                                        : '—';

                                    return (
                                        <tr
                                            key={`${podName}-${idx}`}
                                            className="text-theme-text transition-colors hover:bg-slate-50/80 dark:hover:bg-slate-800/40"
                                        >
                                            <td className="px-3 py-2.5 font-mono font-semibold whitespace-nowrap">
                                                {podName}
                                            </td>
                                            <td className="px-3 py-2.5 whitespace-nowrap">
                                                {podNode ? (
                                                    <Button
                                                        variant="link"
                                                        size="xs"
                                                        onClick={() => onSelectTab?.('system', null, { node: podNode })}
                                                        title={`Inspect ${podNode} metrics on System tab`}
                                                        className="simulation-nav-link h-auto px-0 py-0 font-mono text-xs font-medium text-emerald-600 hover:text-emerald-500 dark:text-emerald-300 dark:hover:text-emerald-200"
                                                    >
                                                        {podNode}
                                                    </Button>
                                                ) : (
                                                    <span className="font-mono text-theme-muted">—</span>
                                                )}
                                            </td>
                                            <td className="px-3 py-2.5 whitespace-nowrap">
                                                <Badge tone={roleBadgeTone(role)} size="xs">
                                                    {roleDisplayLabel(role)}
                                                </Badge>
                                            </td>
                                            <td className="px-3 py-2.5 text-right font-mono whitespace-nowrap">
                                                {podAllocText ?? '—'}
                                            </td>
                                            <td className="px-3 py-2.5 text-right font-mono whitespace-nowrap">
                                                {cpuText}
                                            </td>
                                            <td className="px-3 py-2.5 text-right font-mono whitespace-nowrap">
                                                {formatBytePair(memReq, memLim) ?? '—'}
                                            </td>
                                            <td className="px-3 py-2.5 text-right font-mono whitespace-nowrap">
                                                {podDevMem !== null ? (formatBytes(podDevMem) || '—') : '—'}
                                            </td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                </Panel>
            )}

            {/* Section 4: KV Cache & Memory Hierarchy (only when cache_config is present) */}
            {info.cacheHierarchy && (
                <section className="space-y-3" aria-labelledby="hardware-cache-heading">
                    <div className="flex items-center gap-1.5">
                        <SectionLabel className="mb-0" tone="violet">
                            <span id="hardware-cache-heading">KV Cache &amp; Memory Hierarchy</span>
                        </SectionLabel>
                        <HelpTooltip
                            label="KV Cache and Memory Hierarchy help"
                            align="start"
                            iconSize={12}
                            formula="Effective_KV_Tokens = vllm:cache_config_info{(num_gpu_blocks + num_cpu_blocks) × block_size} + Local_Storage_Tier"
                        >
                            Multi-tier KV cache capacity across device HBM, host CPU memory offload, and local storage tiers reported by the serving engine configuration.
                        </HelpTooltip>
                    </div>

                    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                        <StatCard
                            compact
                            icon={<Database className="h-4 w-4" />}
                            title="Device HBM KV Capacity"
                            help="Device high-bandwidth memory allocated to the KV cache across participating serving engines."
                            helpFormula="HBM_Capacity = vllm:cache_config_info{num_gpu_blocks × block_size}  (bytes or tokens)"
                            helpAlign="start"
                            value={
                                info.cacheHierarchy.hbmBytes !== null
                                    ? (formatBytes(info.cacheHierarchy.hbmBytes) || 'Not reported')
                                    : info.cacheHierarchy.hbmTokens !== null
                                        ? `${formatCount(info.cacheHierarchy.hbmTokens)} tokens`
                                        : 'Not reported'
                            }
                            details={[
                                ...(info.cacheHierarchy.hbmBytes !== null || info.cacheHierarchy.hbmTokens === null ? [{
                                    label: 'Token Capacity',
                                    value: info.cacheHierarchy.hbmTokens !== null
                                        ? `${formatCount(info.cacheHierarchy.hbmTokens)} tokens`
                                        : '—',
                                    help: 'Total KV token capacity resident in accelerator device memory.',
                                    formula: 'HBM_Tokens = vllm:cache_config_info{num_gpu_blocks × block_size}',
                                }] : []),
                                ...(info.cacheHierarchy.prefillHbmTokens !== null ? [{
                                    label: 'Prefill HBM',
                                    value: `${formatCount(info.cacheHierarchy.prefillHbmTokens)} tokens`,
                                    help: 'Device HBM KV token capacity allocated to Prefill pool engines.',
                                    formula: 'Prefill_HBM_Tokens = Σ_{e ∈ prefill} vllm:cache_config_info{num_gpu_blocks × block_size}',
                                }] : []),
                                ...(info.cacheHierarchy.decodeHbmTokens !== null ? [{
                                    label: 'Decode HBM',
                                    value: `${formatCount(info.cacheHierarchy.decodeHbmTokens)} tokens`,
                                    help: 'Device HBM KV token capacity allocated to Decode pool engines.',
                                    formula: 'Decode_HBM_Tokens = Σ_{e ∈ decode} vllm:cache_config_info{num_gpu_blocks × block_size}',
                                }] : []),
                                ...(info.cacheHierarchy.numDeviceBlocks !== null ? [{
                                    label: 'KV Blocks',
                                    value: formatCount(info.cacheHierarchy.numDeviceBlocks),
                                    help: 'Total device KV cache blocks provisioned by the serving engine.',
                                    formula: 'KV_Blocks = vllm:cache_config_info{num_gpu_blocks}  (= floor(HBM_KV_Bytes / (Block_Size × Bytes_Per_Token)))',
                                }] : []),
                            ]}
                        />

                        <StatCard
                            compact
                            icon={<MemoryStick className="h-4 w-4" />}
                            title="Host CPU KV Offload Capacity"
                            help="Host system RAM provisioned as a secondary KV cache offload tier when configured on serving engines."
                            helpFormula="Host_CPU_KV = vllm:cache_config_info{num_cpu_blocks × block_size}  [or lmcache:local_cpu_max_bytes]"
                            helpAlign="center"
                            value={info.cacheHierarchy.hostCpuDisplay.primaryValue}
                            details={[
                                {
                                    label: 'Offload Status',
                                    value: info.cacheHierarchy.hostCpuDisplay.statusLabel,
                                    help: 'Indicates whether host CPU memory KV offloading is enabled in serving configuration.',
                                    formula: 'Host_Offload = (vllm:cache_config_info{num_cpu_blocks} > 0) ∨ (cpu_capacity > 0)',
                                },
                                ...(info.cacheHierarchy.hostCpuDisplay.detailLabel && info.cacheHierarchy.hostCpuDisplay.detailValue ? [{
                                    label: info.cacheHierarchy.hostCpuDisplay.detailLabel,
                                    value: info.cacheHierarchy.hostCpuDisplay.detailValue,
                                    help: info.cacheHierarchy.hostCpuDisplay.detailKind === 'usage'
                                        ? 'Observed host CPU KV offload cache utilization during the benchmark run.'
                                        : info.cacheHierarchy.hostCpuDisplay.detailKind === 'offload_rate'
                                            ? 'Peak host CPU KV offload transfer rate observed during the benchmark run.'
                                            : 'Estimated KV token slots available in host CPU offload memory.',
                                    formula: info.cacheHierarchy.hostCpuDisplay.detailKind === 'usage'
                                        ? (info.cacheHierarchy.hostCpuDisplay.detailLabel === 'Mean CPU KV Usage'
                                            ? 'Mean_CPU_KV_Usage = mean_t(avg(vllm:cpu_cache_usage_perc) * 100)'
                                            : 'Peak_CPU_KV_Usage = max_t(avg(vllm:cpu_cache_usage_perc) * 100)')
                                        : info.cacheHierarchy.hostCpuDisplay.detailKind === 'offload_rate'
                                            ? 'Peak_Offload_Rate = max_t(sum(rate(vllm:kv_offload_total_bytes_total[1m])))'
                                            : 'CPU_Tokens = vllm:cache_config_info{num_cpu_blocks × block_size}',
                                }] : []),
                            ]}
                        />

                        <StatCard
                            compact
                            icon={<HardDrive className="h-4 w-4" />}
                            title="Local Storage KV Capacity"
                            help="Local NVMe or disk capacity provisioned for tertiary KV cache persistence and prefix reuse."
                            helpFormula="Storage_KV = lmcache:local_disk_max_bytes ?? disk_capacity_bytes"
                            helpAlign="center"
                            value={info.cacheHierarchy.localStorageDisplay.primaryValue}
                            details={[
                                {
                                    label: 'Storage Tier',
                                    value: info.cacheHierarchy.localStorageDisplay.statusLabel,
                                    help: 'Indicates whether local NVMe or disk KV cache storage is configured.',
                                    formula: 'Storage_Tier = (lmcache:local_disk_max_bytes > 0) ∨ (nvme_or_disk_bytes > 0)',
                                },
                                ...(info.cacheHierarchy.nodeLocalDisk ? [{
                                    label: 'Node Local Disk',
                                    value: info.cacheHierarchy.nodeLocalDisk.label,
                                    help: 'Aggregate local node filesystem capacity and free space observed across cluster nodes.',
                                    formula: 'Node_Local_Disk = sum(node_filesystem_avail_bytes) / sum(node_filesystem_size_bytes)',
                                }] : []),
                            ]}
                        />

                        <StatCard
                            compact
                            icon={<Layers className="h-4 w-4" />}
                            title="Effective KV Cache Capacity"
                            help="Combined KV cache token capacity across active memory tiers, together with block size and reporting engine count."
                            helpFormula="Effective_Tokens = vllm:cache_config_info{(num_gpu_blocks + num_cpu_blocks) × block_size} ?? HBM_Tokens"
                            helpAlign="end"
                            value={
                                info.cacheHierarchy.effectiveTokens !== null
                                    ? `${formatCount(info.cacheHierarchy.effectiveTokens)} tokens`
                                    : 'Not reported'
                            }
                            details={[
                                {
                                    label: 'Block Size',
                                    value: info.cacheHierarchy.blockSize !== null
                                        ? `${formatCount(info.cacheHierarchy.blockSize)} tokens`
                                        : '—',
                                    help: 'Number of tokens stored per paged KV cache block.',
                                    formula: 'Block_Size = vllm:cache_config_info{block_size}',
                                },
                                {
                                    label: 'Engines',
                                    value: info.cacheHierarchy.engineCount > 0
                                        ? formatCount(info.cacheHierarchy.engineCount)
                                        : '—',
                                    help: 'Number of serving engine instances reporting KV cache configuration.',
                                    formula: 'Engines = count(vllm:cache_config_info)',
                                },
                                ...(info.cacheHierarchy.maxKvConcurrency !== null ? [{
                                    label: 'Max KV Concurrency',
                                    value: `${formatDecimal(info.cacheHierarchy.maxKvConcurrency)}×`,
                                    help: 'Theoretical maximum concurrent sequence capacity relative to max model length.',
                                    formula: 'Max_KV_Concurrency = Effective_Tokens / Max_Model_Length  [from vllm:cache_config_info]',
                                }] : []),
                            ]}
                        />
                    </div>
                </section>
            )}

            {/* Graceful Fallback for External Endpoints / Legacy Runs */}
            {!hasInventory && (
                isComputing ? (
                    <Panel
                        title="Hardware Inventory"
                        computing
                        computingLabel="Collecting hardware inventory…"
                    >
                        <div className="min-h-[160px]" />
                    </Panel>
                ) : (
                    <Panel>
                        <EmptyState
                            icon={<Server className="h-7 w-7" />}
                            title="Node & pod hardware inventory unavailable"
                            message={fallbackMessage}
                        />
                    </Panel>
                )
            )}
        </div>
    );
}

export default HardwareTab;
