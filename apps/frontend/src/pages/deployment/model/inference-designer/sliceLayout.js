const HOSTNAME = 'kubernetes.io/hostname';
const INTERMEDIATE = /(nvlink|clique|rack|block|superpod|subblock|switch|domain)/i;
const WIDE = ['topology.kubernetes.io/zone', 'topology.kubernetes.io/region'];

/** Node-label keys usable as a slice domain, narrowest first; mirrors the server recommendation order. */
export function sliceTopologyKeys(labels) {
    const keys = new Set(labels.map(item => item.key));
    const intermediate = [...keys].filter(key => INTERMEDIATE.test(key) && key !== HOSTNAME && !WIDE.includes(key)).sort();
    const preferred = [HOSTNAME, ...intermediate, ...WIDE].filter(key => keys.has(key));
    return [...preferred, ...[...keys].filter(key => !preferred.includes(key)).sort()];
}

export const isDisaggregatedDraft = draft => Boolean(draft?.runtimeConfiguration?.prefillReplicas);

const FIXED_TOPOLOGY_GUIDES = new Set(['wide-ep']);
const SIZING_FIELDS = ['tp', 'replicas', 'prefillTp', 'prefillReplicas', 'slices', 'placementPolicy'];

/** Drop planner sizing and slice fields when the selected Guide owns its replicas, TP and devices; the server ignores them. */
export function withSourceOwnedTopology(runtime, guides) {
    if (!runtime || !(guides || []).some(id => FIXED_TOPOLOGY_GUIDES.has(id)) || !SIZING_FIELDS.some(key => runtime[key] !== undefined)) return runtime;
    return Object.fromEntries(Object.entries(runtime).filter(([key]) => !SIZING_FIELDS.includes(key)));
}

export function automaticSliceSizing(runtime) {
    const slices = runtime.slices ?? 1;
    return { slices: undefined, prefillReplicas: runtime.prefillReplicas == null ? undefined : runtime.prefillReplicas * slices, replicas: runtime.replicas == null ? undefined : runtime.replicas * slices };
}

/** Joint search records role totals. The manifest stores replicas per slice. */
export function jointSliceLayouts(candidate, runtime, reviewedLayout) {
    const prefill = candidate.prefill_replicas, decode = candidate.replicas;
    // A larger slice may no longer fit the original node. Recompute only inferred placement.
    const policy = runtime.placementPolicy;
    const inferred = reviewedLayout?.explicit?.placementPolicy === false
        && policy?.type === reviewedLayout.placementPolicy?.type
        && policy?.topology === reviewedLayout.placementPolicy?.topology;
    const placementPolicy = inferred ? undefined : policy;
    const layouts = [{ slices: undefined, prefillReplicas: prefill, replicas: decode, placementPolicy }];
    for (let slices = 1; slices <= Math.min(64, prefill, decode); slices++) {
        if (prefill % slices === 0 && decode % slices === 0) {
            layouts.push({ slices, prefillReplicas: prefill / slices, replicas: decode / slices, placementPolicy });
        }
    }
    return layouts;
}

export function matchesSliceRecommendation(runtime, recommendation) {
    const policy = runtime.placementPolicy || { type: 'None' };
    return Boolean(recommendation && ['slices', 'prefillReplicas', 'replicas'].every(key => recommendation[key] === runtime[key])
        && recommendation.placementPolicy?.type === policy.type && (recommendation.placementPolicy?.topology || '') === (policy.topology || ''));
}

/** Mirrors the server rule: exclusive slices conflict with pinning all Pods to one node; node-scoped slices also conflict with separating Pods. */
export function podPlacementConflict(podPlacement, slices, policy) {
    if (!policy || policy.type === 'None') return '';
    if (podPlacement === 'same-node' && slices > 1) return `Pod placement 'same-node' puts every Pod on one node, but slice placement on ${policy.topology} puts each slice in a different domain. Use one slice, slice placement None, or another Pod placement.`;
    if (policy.topology !== HOSTNAME) return '';
    if (['balanced', 'spread'].includes(podPlacement)) return `Pod placement '${podPlacement}' separates model-server Pods across nodes, but slice placement on ${HOSTNAME} keeps each slice's Prefill and Decode on one node. Choose a wider topology key or None.`;
    return '';
}

function positiveNumber(value) {
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

/** Extract model and per-card VRAM facts needed to pre-validate TP changes before apply. */
export function deploymentCapacityContext(run) {
    if (!run) return null;
    const estimate = run.configuration_plan?.resource_estimate || {};
    const firstMemory = Array.isArray(estimate.memory) ? estimate.memory[0] : null;
    const facts = run.request?.planning_facts || {};
    let gpuMemoryGib = positiveNumber(estimate.vram_per_gpu_gib);
    if (!gpuMemoryGib && Array.isArray(firstMemory?.messages)) {
        for (const msg of firstMemory.messages) {
            const match = String(msg).match(/(\d+(?:\.\d+)?)\s+GiB per GPU/i);
            if (match) { gpuMemoryGib = positiveNumber(match[1]); break; }
        }
    }
    if (!gpuMemoryGib) {
        const factVram = positiveNumber(facts.vram_per_gpu_gib);
        if (factVram && factVram > 1) gpuMemoryGib = factVram;
    }
    const modelWeightGib = positiveNumber(estimate.model_weight_gib)
        ?? positiveNumber(firstMemory?.memory_breakdown?.model_weights_gib)
        ?? positiveNumber(facts.model_weight_gib);
    return {
        model: run.request?.model || '',
        gpuMemoryGib,
        modelWeightGib,
        maxModelLen: positiveNumber(run.request?.max_model_len) || 4096,
        gpuMemoryUtilization: positiveNumber(run.request?.gpu_memory_utilization) || 0.9,
        availableAccelerators: positiveNumber(estimate.available_accelerators) ?? positiveNumber(facts.free_gpu_count),
    };
}

/** Format a capacity estimate failure into a plain-language configuration error for TP inputs. */
export function formatTpCapacityIssue(result, { tp, maxModelLen, gpuMemoryGib }) {
    if (!result || result.is_deployable) return '';
    const validTps = Array.isArray(result.possible_tps) ? result.possible_tps : [];
    if (validTps.length > 0 && !validTps.includes(tp)) {
        return `TP=${tp} is not supported by this model's attention heads. Choose one of: ${validTps.join(', ')}.`;
    }
    const vramLabel = gpuMemoryGib ? ` (${Number(gpuMemoryGib.toFixed(1))} GiB per accelerator)` : '';
    const kv = result.allocatable_kv_cache_gib;
    const reqKv = result.per_request_kv_cache_gib;
    if (typeof kv === 'number' && kv < 0) {
        const weights = result.memory_breakdown?.model_weights_gib;
        const weightNote = typeof weights === 'number' ? ` (~${weights.toFixed(1)} GiB weights)` : '';
        return `Not enough accelerator memory for TP=${tp}${vramLabel}: model weights${weightNote} and activations exceed available memory by ${Math.abs(kv).toFixed(2)} GiB. Increase TP (for example, to ${tp * 2}) to split the model across more accelerators.`;
    }
    if (typeof kv === 'number' && typeof reqKv === 'number' && kv < reqKv) {
        return `Not enough KV cache memory for TP=${tp}${vramLabel}: only ${kv.toFixed(2)} GiB remains after loading the model, but a single request at max_model_len=${maxModelLen} requires ${reqKv.toFixed(2)} GiB. Increase TP (for example, to ${tp * 2}) or reduce max_model_len.`;
    }
    const cleaned = (result.rejection_reasons || [])
        .map(reason => String(reason).replace(/^DEPLOYMENT WILL FAIL:\s*/i, '').trim())
        .filter(Boolean);
    return cleaned.join(' ') || `TP=${tp} does not meet accelerator memory requirements.`;
}
