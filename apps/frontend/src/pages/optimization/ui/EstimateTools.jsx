import { useEffect, useId, useRef, useState } from 'react';
import { Check, Download, Play, Plus, Square, X } from 'lucide-react';
import { Badge } from '../../../shared/ui/Badge';
import { Button } from '../../../shared/ui/Button';
import { Checkbox, Input, Label, Select, Textarea } from '../../../shared/ui/FormControls';
import { usePolling } from '../../../shared/lib/usePolling';
import { profileForKey } from '@repo/shared/hardware/profiles';
import { checkEstimateSupport, estimateConfiguration, installManagedBlis, loadEstimateTools } from './OptimizationWorkspace/configurationBackend';

const TOOLS = [{ id: 'blis', label: 'BLIS' }, { id: 'aisimulate', label: 'AISimulate' }];
const WORKLOAD_CHECKBOX_LABEL_CLASS = 'text-xs font-semibold text-slate-600 dark:text-slate-400';
const BATCH_SIZE_FIELDS = ['batch_size', 'prefill_batch_size', 'decode_batch_size'];
const AISIMULATE_ONLY_SETTINGS = ['moe_tp_size', 'moe_ep_size', 'cp_size', 'dcp_size', 'host_offload', 'kv_cache_bytes_per_token', 'prefill', 'decode'];
const VLLM_REPLAY_SETTINGS = [
    'block_size', 'max_num_seqs', 'max_num_batched_tokens', 'max_model_len', 'num_gpu_blocks',
    'enable_prefix_caching', 'enable_chunked_prefill', 'gpu_memory_utilization',
    'gemm_dtype', 'moe_dtype', 'fmha_dtype', 'kv_cache_dtype', 'comm_dtype',
    ...AISIMULATE_ONLY_SETTINGS,
];
const splitEngineSettings = settings => Object.fromEntries(['native', 'blis'].map(mode => [mode,
    Object.fromEntries(Object.entries(settings).filter(([key]) => mode === 'native'
        ? BATCH_SIZE_FIELDS.includes(key) || VLLM_REPLAY_SETTINGS.includes(key)
        : !BATCH_SIZE_FIELDS.includes(key) && !AISIMULATE_ONLY_SETTINGS.includes(key))),
]));
const hasBatchSizes = text => {
    try { return BATCH_SIZE_FIELDS.some(key => JSON.parse(text)?.[key] != null); } catch { return false; }
};
const numberOrNull = value => value === '' ? null : Number(value);
const BLIS_LENGTH_OPTIONS = {
    constant: { label: 'Fixed', fields: [] },
    gaussian: { label: 'Gaussian', fields: ['mean', 'std_dev', 'min', 'max'] },
    exponential: { label: 'Exponential', fields: ['mean', 'min', 'max'], optionalBounds: true },
    lognormal: { label: 'Log-normal', fields: ['mu', 'sigma', 'min', 'max'], optionalBounds: true },
    pareto_lognormal: { label: 'Pareto / log-normal', fields: ['alpha', 'xm', 'mu', 'sigma', 'mix_weight'] },
    empirical: { label: 'Empirical', fields: [] },
};
const BLIS_PARAM_LABELS = {
    mean: 'Mean tokens', std_dev: 'Standard deviation', min: 'Minimum tokens', max: 'Maximum tokens',
    mu: 'Mu', sigma: 'Sigma', alpha: 'Alpha', xm: 'Pareto scale', mix_weight: 'Mix weight',
};
const isTokenBound = key => key === 'min' || key === 'max';
const blisLengthType = (draft, side) => draft[`${side}LengthType`] ?? 'constant';
const usesBlisNativeLengths = (selection, draft) => selection.tools.length === 1 && selection.tools[0] === 'blis'
    && ['input', 'output'].some(side => blisLengthType(draft, side) !== 'constant');

function blisLengthDistribution(draft, side) {
    const type = blisLengthType(draft, side);
    if (type === 'constant') return { type, params: { value: Number(draft[`${side}Tokens`]) } };
    if (type === 'empirical') {
        const entries = draft[`${side}LengthParams`].bins.map(({ tokens, weight }) => [Number(tokens), Number(weight)]);
        if (entries.some(([tokens, weight]) => !Number.isSafeInteger(tokens) || tokens < 1 || !Number.isFinite(weight) || weight <= 0)
            || new Set(entries.map(([tokens]) => tokens)).size !== entries.length
            || !Number.isFinite(entries.reduce((total, [, weight]) => total + weight, 0))) {
            throw new Error('Empirical lengths require distinct positive whole token counts and positive finite weights.');
        }
        return { type, params: Object.fromEntries(entries) };
    }
    const { fields, optionalBounds } = BLIS_LENGTH_OPTIONS[type];
    const values = draft[`${side}LengthParams`];
    const params = Object.fromEntries(fields.flatMap(key => {
        if (values[key] === '' && optionalBounds && isTokenBound(key)) return [];
        const value = Number(values[key]);
        const valid = isTokenBound(key) ? Number.isSafeInteger(value) && value >= 1
            : key === 'mu' ? true
                : key === 'mix_weight' ? value >= 0 && value <= 1
                    : ['std_dev', 'sigma'].includes(key) ? value >= 0 : value > 0;
        if (values[key] === '' || !Number.isFinite(value) || !valid) throw new Error(`Invalid ${side} distribution parameter: ${BLIS_PARAM_LABELS[key]}.`);
        return [[key, value]];
    }));
    if (params.min > params.max) throw new Error(`Minimum ${side} tokens cannot exceed maximum.`);
    return { type, params };
}

function BlisLengthFields({ side, draft, setDraft, disabled, fixedField }) {
    const label = side === 'input' ? 'Input' : 'Output';
    const typeKey = `${side}LengthType`;
    const paramsKey = `${side}LengthParams`;
    const type = blisLengthType(draft, side);
    const params = draft[paramsKey];
    const { fields, optionalBounds } = BLIS_LENGTH_OPTIONS[type];
    const setParam = (key, value) => setDraft(current => ({ ...current, [paramsKey]: { ...current[paramsKey], [key]: value } }));
    const numberField = (name, value, onChange, props) => <Label>{name}<Input aria-label={`${label} ${name.toLowerCase()}`} type="number" value={value} onChange={event => onChange(event.target.value)} disabled={disabled} {...props} /></Label>;
    return <fieldset className="min-w-0 space-y-2"><legend className="text-xs font-semibold text-theme-text">{label}</legend>
        <Label>Length distribution<Select aria-label={`${label} length distribution`} value={type} disabled={disabled} onChange={event => setDraft(current => ({ ...current, [typeKey]: event.target.value }))}>
            {Object.entries(BLIS_LENGTH_OPTIONS).map(([key, option]) => <option key={key} value={key}>{option.label}</option>)}
        </Select></Label>
        {type === 'constant' && fixedField}
        {fields.length > 0 && <div className="grid grid-cols-2 gap-2">{fields.map(key => <div key={key} className="min-w-0">
            {numberField(BLIS_PARAM_LABELS[key], params[key], value => setParam(key, value), {
                step: isTokenBound(key) ? 1 : 'any', min: isTokenBound(key) ? 1 : key === 'mu' ? undefined : 0,
                max: key === 'mix_weight' ? 1 : undefined, required: !optionalBounds || !isTokenBound(key),
            })}
        </div>)}</div>}
        {type === 'empirical' && <div className="space-y-2">
            {params.bins.map(({ tokens, weight }, index) => <div key={index} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-end gap-2">
                {numberField(`Tokens ${index + 1}`, tokens, value => setParam('bins', params.bins.map((bin, row) => row === index ? { ...bin, tokens: value } : bin)), { step: 1, min: 1, required: true })}
                {numberField(`Weight ${index + 1}`, weight, value => setParam('bins', params.bins.map((bin, row) => row === index ? { ...bin, weight: value } : bin)), { step: 'any', min: 0, required: true })}
                <Button type="button" aria-label={`Remove ${side} bin ${index + 1}`} title="Remove bin" disabled={disabled || params.bins.length === 1} onClick={() => setParam('bins', params.bins.filter((_, row) => row !== index))}><X size={14} /></Button>
            </div>)}
            <Button type="button" disabled={disabled} onClick={() => setParam('bins', [...params.bins, { tokens: '', weight: 1 }])}><Plus size={14} /> Add bin</Button>
        </div>}
    </fieldset>;
}

const initialBlisLengthParams = tokens => ({
    mean: tokens, std_dev: tokens / 8, min: Math.floor(tokens * 0.75), max: Math.ceil(tokens * 1.25),
    mu: Math.log(tokens), sigma: 0.25, alpha: 2, xm: tokens, mix_weight: 0.5,
    bins: [{ tokens, weight: 1 }],
});
const emptyHardware = { profile_id: '', model: '', nodes: '', devices_per_node: '', fabric: '' };
const defaultBlisRouterSettings = JSON.stringify({
        epp_flags: [
                '--endpoint-selector=llm-d.ai/inference-serving=true',
                '--endpoint-target-ports=8000',
                `--config-text=${JSON.stringify({
                        apiVersion: 'llm-d.ai/v1',
                        kind: 'EndpointPickerConfig',
                        plugins: [
                                { type: 'prefill-filter' },
                                { type: 'decode-filter' },
                                { type: 'max-score-picker' },
                                { type: 'always-disagg-pd-decider' },
                                { type: 'disagg-profile-handler', parameters: { deciders: { prefill: 'always-disagg-pd-decider' } } },
                        ],
                        schedulingProfiles: ['prefill', 'decode'].map(name => ({
                                name,
                                plugins: [{ pluginRef: `${name}-filter` }, { pluginRef: 'max-score-picker' }],
                        })),
                })}`,
        ],
}, null, 2);

function initialEstimateDraft(engineSettings = {}, routerSettings = {}) {
    const managedRouter = Object.keys(routerSettings).some(key => ['endpoint_picker_config', 'epp_flags', 'manifests'].includes(key));
    return {
        engineSettings: JSON.stringify(engineSettings, null, 2),
        blisRouterSettings: managedRouter ? JSON.stringify(routerSettings, null, 2) : defaultBlisRouterSettings,
        distribution: 'constant', inputTokens: 4000, outputTokens: 1000,
        inputLengthParams: initialBlisLengthParams(4000), outputLengthParams: initialBlisLengthParams(1000),
        prefixTokens: 0, includesPrefix: true, randomRangeRatio: 0.75,
        loadMode: 'rate', load: 1,
        numRequests: 100, horizon: 300,
        deadline: '', timeout: '',
    };
}

function canonicalEstimateModel(profile, model) {
    const trimmed = String(model || '').trim();
    if (!trimmed) return '';
    const normalized = trimmed.replaceAll('_', ' ');
    const matches = (profile?.planning?.aic_system_models || []).filter(mapping => {
        if (!mapping.pattern || !mapping.system) return false;
        try { return new RegExp(mapping.pattern, 'i').test(normalized); }
        catch { return false; }
    });
    return matches.length === 1 ? matches[0].system.replaceAll('_', ' ') : trimmed;
}

export function clusterEstimateHardware(hardware, profiles) {
    const accelerators = hardware?.accelerators || [];
    if (accelerators.length !== 1) return {};
    const accelerator = accelerators[0];
    const profile = profileForKey(profiles, accelerator?.id || accelerator);
    if (!profile) return {};
    const models = [...new Set([accelerator.model, ...(accelerator.models || [])].filter(Boolean))];
    const matchedModels = models.filter(model => (profile.planning?.aic_system_models || []).some(mapping => {
        try { return new RegExp(mapping.pattern, 'i').test(model); }
        catch { return false; }
    }));
    const rawModel = models.length === 1 ? models[0] : matchedModels.length === 1 ? matchedModels[0] : null;
    const model = rawModel ? canonicalEstimateModel(profile, rawModel) : null;
    const nodes = (hardware.nodeSummaries || []).filter(node => node.gpuByProfile?.[profile.id] > 0);
    const counts = [...new Set(nodes.map(node => node.gpuByProfile[profile.id]))];
    const capacity = counts.length === 1 ? { nodes: nodes.length, devices_per_node: counts[0] }
        : hardware.gpuNodes === 1 && accelerator.gpuCount > 0 ? { nodes: 1, devices_per_node: accelerator.gpuCount } : {};
    return { profile_id: profile.id, ...(model ? { model } : {}), ...capacity };
}

export function prefillEstimateHardware(current, discovered, edited = new Set()) {
    return { ...emptyHardware, ...discovered, ...Object.fromEntries(Object.entries(current).filter(([key]) => edited.has(key))) };
}

function blisEstimateEngineVersion(engine, discovery, runtimeProfile) {
    const profiles = discovery.filter(item => item.tool === 'blis' && item.available && (!runtimeProfile || item.runtime_profile === runtimeProfile));
    if (profiles.length !== 1) return null;
    const versions = [...new Set((profiles[0].approved_inputs || [])
        .map(input => input.configuration)
        .filter(input => input?.engine === engine && input.engine_version)
        .map(input => input.engine_version))];
    return versions.length === 1 ? versions[0] : null;
}

export function prefillEstimateSettings(settings, configuration, discovery, runtimeProfile, edited = false, workload) {
    if (edited || !settings || typeof settings !== 'object' || Array.isArray(settings)) return settings;
    const profiles = discovery.filter(item => item.tool === 'blis' && item.available && (!runtimeProfile || item.runtime_profile === runtimeProfile));
    if (profiles.length !== 1) return settings;
    const approved = (profiles[0].approved_inputs || []).map(input => input.configuration)
        .filter(input => input?.engine === configuration.engine && (!configuration.engine_version || input.engine_version === configuration.engine_version));
    if (!approved.length) return settings;
    const defaults = {};
    for (const key of ['block_size', 'max_num_seqs', 'max_num_batched_tokens', 'gpu_memory_utilization']) {
        const values = [...new Set(approved.map(input => input.engine_settings?.[key]))];
        const valid = key === 'gpu_memory_utilization'
            ? Number.isFinite(values[0]) && values[0] > 0 && values[0] <= 1
            : Number.isInteger(values[0]) && values[0] > 0;
        if (!Object.hasOwn(settings, key) && values.length === 1 && valid) defaults[key] = values[0];
    }
    if (workload && !Object.hasOwn(settings, 'max_model_len')) {
        const window = Number(workload.inputTokens) + Number(workload.outputTokens) + (workload.includesPrefix ? 0 : Number(workload.prefixTokens));
        if (Number.isSafeInteger(window) && window > 0) defaults.max_model_len = window;
    }
    return Object.keys(defaults).length ? { ...defaults, ...settings } : settings;
}

export function estimateHardwareOptions(profiles, clusterHardware, current) {
    return profiles.flatMap(profile => {
        const byKey = new Map();
        const addModel = raw => {
            const model = canonicalEstimateModel(profile, raw);
            if (!model) return;
            const key = model.toLowerCase();
            if (!byKey.has(key)) byKey.set(key, model);
        };
        for (const mapping of profile.planning?.aic_system_models || []) {
            const model = mapping.system?.replaceAll('_', ' ');
            try { if (model && new RegExp(mapping.pattern, 'i').test(model)) addModel(model); }
            catch { /* ignore invalid profile pattern */ }
        }
        for (const accelerator of clusterHardware?.accelerators || []) {
            if (profileForKey([profile], accelerator?.id || accelerator)) {
                for (const model of [accelerator.model, ...(accelerator.models || [])].filter(Boolean)) addModel(model);
            }
        }
        if (current?.profile_id === profile.id && current.model) addModel(current.model);
        return [...byKey.values()].map(model => ({ profile_id: profile.id, model, label: `${profile.display_name} / ${model}` }));
    });
}

export function estimateCardCapacities(hardware, selected, profiles = []) {
    const accelerators = hardware?.accelerators || [];
    const accelerator = accelerators.find(item => item.id === selected.profile_id);
    const models = [...new Set([accelerator?.model, ...(accelerator?.models || [])].filter(Boolean))];
    const normalize = model => model.trim().toLowerCase().replaceAll('_', ' ').replace(/\s+/g, ' ');
    const selectedModel = normalize(selected.model);
    const mappings = profileForKey(profiles, selected.profile_id)?.planning?.aic_system_models || [];
    const canonical = model => {
        const matched = mappings.filter(mapping => normalize(mapping.system) === model);
        return matched.length === 1 ? matched[0] : null;
    };
    const selectedMapping = canonical(selectedModel);
    const matches = model => {
        const observed = normalize(model);
        if (observed === selectedModel) return true;
        const mapping = selectedMapping || canonical(observed);
        if (!mapping) return false;
        try { return new RegExp(mapping.pattern, 'i').test(selectedMapping ? observed : selectedModel); }
        catch { return false; }
    };
    const nodes = (hardware?.nodeSummaries || []).filter(node => node.gpuByProfile?.[selected.profile_id] > 0);
    const matching = nodes.filter(node => {
        const observed = node.gpuModelsByProfile?.[selected.profile_id] || models;
        return observed.some(matches);
    });
    if (matching.length) {
        const available = matching.map(node => node.availableGpuByProfile?.[selected.profile_id]);
        return {
            all: matching.map(node => node.gpuByProfile[selected.profile_id]),
            available: available.every(value => Number.isInteger(value) && value >= 0) ? available : null,
        };
    }
    const discovered = clusterEstimateHardware(hardware, profiles);
    if (!nodes.length && accelerator && (models.length === 1 && matches(models[0]) || discovered.profile_id === selected.profile_id && discovered.model && matches(discovered.model)) && hardware.gpuNodes === 1) {
        return {
            all: [accelerator.gpuCount],
            available: accelerators.length === 1 && Number.isInteger(hardware.availableGpuCount) ? [hardware.availableGpuCount] : null,
        };
    }
    return { all: null, available: null };
}

export function estimateCardSelection(current, capacities) {
    if (current.mode === 'custom' || capacities[current.mode]) return current;
    return capacities.all
        ? { mode: 'all', count: capacities.all.reduce((total, count) => total + count, 0) }
        : { mode: 'custom', count: current.count };
}

export function estimateCardTopology(count, capacities, declared) {
    if (!Number.isInteger(count) || count < 1) throw new Error('Declare a positive whole number of cards.');
    if (!capacities?.length) throw new Error('Card capacity is unavailable for this accelerator.');
    if (declared?.nodes * declared?.devices_per_node === count && capacities.filter(capacity => capacity >= declared.devices_per_node).length >= declared.nodes) return { nodes: declared.nodes, devices_per_node: declared.devices_per_node };
    for (let nodes = 1; nodes <= capacities.length; nodes += 1) {
        const devices_per_node = count / nodes;
        if (Number.isInteger(devices_per_node) && capacities.filter(capacity => capacity >= devices_per_node).length >= nodes) return { nodes, devices_per_node };
    }
    throw new Error('This card count cannot fit the observed nodes in the simulator\'s uniform cards-per-node layout.');
}

export function estimateSemanticProblems(effective, selection, draft) {
    if (!selection.tools.includes('aisimulate')) return [];
    const problems = [];
    const vllm = effective.configuration.engine === 'vllm';
    const replaySettings = vllm ? VLLM_REPLAY_SETTINGS : effective.configuration.engine === 'sglang' ? ['cp_size', 'dcp_size', 'prefill', 'decode'] : [];
    if (!vllm && (effective.model.precision || effective.model.quantization)) problems.push('Explicit precision and quantization require vLLM replay.');
    let settings;
    try { settings = JSON.parse(draft.engineSettings); } catch { settings = null; }
    if (BATCH_SIZE_FIELDS.some(key => settings?.[key] != null)) problems.push('AISimulate engine replay does not support explicit batch sizes.');
    if (Object.keys(settings || {}).some(key => !BATCH_SIZE_FIELDS.includes(key) && !replaySettings.includes(key))) problems.push('AISimulate cannot verify these explicit engine settings.');
    if (!vllm && effective.configuration.roles.some(role => role.expert_parallel || (role.pp ?? 1) !== 1 || (role.dp ?? 1) !== 1)) problems.push('AISimulate cannot represent this parallel topology.');
    if (!['native_mean', 'constant', 'native_random'].includes(draft.distribution)) problems.push('AISimulate estimates require a synthetic workload.');
    if (['deadline', 'timeout'].some(key => draft[key] !== '' && draft[key] != null)) problems.push('AISimulate cannot honor explicit BLIS run controls.');
    return problems;
}

export function editorEstimateContext({ model, engine, roles, overrides = [], routerValues = '' }) {
    const configuration = { mode: roles.length === 1 ? 'agg' : 'disagg', engine: engine || 'unknown', roles: roles.map(role => ({ ...role })), engine_settings: {} };
    const effectiveModel = { name: model };
    const typed = value => value === '' || value === 'true' ? true : value === 'false' ? false : Number.isFinite(Number(value)) ? Number(value) : value;
    for (const row of overrides.filter(item => item.name?.trim())) {
        const key = row.name.trim().replace(/^--/, '').replaceAll('-', '_');
        if (row.kind !== 'argument' || (row.target && row.target !== 'both')) {
            configuration.engine_settings.explicit_overrides = [...(configuration.engine_settings.explicit_overrides || []), row];
        } else if (['quantization', 'dtype'].includes(key)) effectiveModel[key === 'dtype' ? 'precision' : key] = row.value;
        else if (['pipeline_parallel_size', 'data_parallel_size', 'enable_expert_parallel'].includes(key)) {
            for (const role of configuration.roles) role[{ pipeline_parallel_size: 'pp', data_parallel_size: 'dp', enable_expert_parallel: 'expert_parallel' }[key]] = typed(row.value);
        } else configuration.engine_settings[key] = typed(row.value);
    }
    if (routerValues.trim()) configuration.router_settings = { declared_values: routerValues };
    return { model: effectiveModel, configuration };
}

export function selectedEstimateTools(current, tool, checked) {
    const tools = checked ? [...new Set([...current.tools, tool])] : current.tools.filter(item => item !== tool);
    if (!tools.length) return current;
    return { tools, runtime_profiles: Object.fromEntries(Object.entries(current.runtime_profiles || {}).filter(([key]) => tools.includes(key))) };
}

const estimateEngine = engine => !engine || engine === 'unknown' ? 'vllm' : engine;

export function buildEstimateRequest(effective, selection, draft, mode = 'deployment_exact') {
    if (!selection.tools.length) throw new Error('Select at least one estimate tool.');
    if (!effective.hardware.profile_id.trim() || !effective.hardware.model.trim()) throw new Error('Select an accelerator with a device model.');
    if (['nodes', 'devices_per_node'].some(key => !Number.isInteger(effective.hardware[key]) || effective.hardware[key] < 1)) throw new Error('Declare a positive whole number of nodes and devices per node.');
    const declaredSettings = JSON.parse(draft.engineSettings);
    if (!declaredSettings || typeof declaredSettings !== 'object' || Array.isArray(declaredSettings)) throw new Error('Engine settings must be a JSON object.');
    const engineSettings = declaredSettings;
    for (const key of mode === 'native_defaults' ? [] : BATCH_SIZE_FIELDS) {
        const value = engineSettings[key];
        if (value != null && (!Number.isSafeInteger(value) || value < 1)) throw new Error(`${key} must be a positive whole number.`);
    }
    const configuration = { ...effective.configuration, engine: estimateEngine(effective.configuration.engine), engine_settings: engineSettings };
    if (mode === 'deployment_exact' && selection.tools.includes('blis') && configuration.mode === 'disagg' && draft.blisRouterSettings?.trim()) {
        const routerSettings = JSON.parse(draft.blisRouterSettings);
        if (!routerSettings || typeof routerSettings !== 'object' || Array.isArray(routerSettings) || !Object.keys(routerSettings).length) {
            throw new Error('BLIS managed router settings must be a non-empty JSON object.');
        }
        configuration.router_settings = routerSettings;
    }
    const horizon = Number(draft.horizon);
    if (!Number.isFinite(horizon) || horizon <= 0) throw new Error('Simulation duration must be greater than zero.');
    const hardware = { ...effective.hardware, fabric: effective.hardware.fabric || null };
    delete hardware.aisimulate_system;
    const request = {
        operation: 'estimate', ...selection, model: effective.model, hardware, configuration,
        workload: {
            distribution: draft.distribution,
            ...(draft.distribution === 'blis_native' ? {
                blis_input_distribution: blisLengthDistribution(draft, 'input'),
                blis_output_distribution: blisLengthDistribution(draft, 'output'),
            } : { input_tokens: Number(draft.inputTokens), output_tokens: Number(draft.outputTokens) }),
            prefix_tokens: Number(draft.prefixTokens), input_includes_prefix: draft.includesPrefix,
            ...(draft.distribution === 'native_random' ? { random_range_ratio: Number(draft.randomRangeRatio) } : {}),
            request_rate: draft.loadMode === 'rate' ? numberOrNull(draft.load) : null,
            concurrency: draft.loadMode === 'concurrency' ? numberOrNull(draft.load) : null,
        },
        run: Object.fromEntries(Object.entries({
            seed: 42, num_requests: draft.numRequests, horizon_s: horizon,
            request_deadline_s: draft.deadline, wall_timeout_s: draft.timeout,
        }).map(([key, value]) => [key, numberOrNull(value)])),
    };
    const finite = value => {
        if (typeof value === 'number' && !Number.isFinite(value)) throw new Error('Numeric values must be finite.');
        if (value && typeof value === 'object') Object.values(value).forEach(finite);
    };
    if (mode === 'native_defaults') {
        if (selection.tools.length !== 1 || selection.tools[0] !== 'aisimulate') throw new Error('Native defaults require AISimulate-only selection.');
        request.hardware.fabric = null;
        request.configuration = {
            ...configuration,
            router_settings: {},
        };
        delete request.configuration.pod_placement;
        delete request.configuration.offload;
        request.run = { ...request.run, request_deadline_s: null, wall_timeout_s: null };
    }
    finite(request);
    return request;
}

export function buildEstimateRequests(effective, selection, draft, nativeDraft, discovery = []) {
    if (!selection.tools.length) throw new Error('Select at least one estimate tool.');
    const blisNativeLengths = usesBlisNativeLengths(selection, draft);
    const randomLengths = draft.distribution === 'native_random' && selection.tools.length === 1 && selection.tools[0] === 'aisimulate';
    const distribution = blisNativeLengths ? 'blis_native' : draft.distribution === 'native_random' && !randomLengths ? 'constant' : draft.distribution;
    const workloadDraft = { ...draft, distribution, prefixTokens: blisNativeLengths ? 0 : draft.prefixTokens };
    const tokenCounts = [['Input tokens', 'input'], ['Output tokens', 'output']]
        .filter(([, side]) => !blisNativeLengths || blisLengthType(draft, side) === 'constant')
        .map(([label, side]) => [label, draft[`${side}Tokens`]]);
    for (const [label, value] of [...tokenCounts, ['Requests', draft.numRequests]]) {
        if (!Number.isSafeInteger(Number(value)) || Number(value) < 1) throw new Error(`${label} must be a positive whole number.`);
    }
    const load = Number(draft.load);
    if (draft.loadMode === 'rate' ? !Number.isFinite(load) || load <= 0 : draft.loadMode !== 'concurrency' || !Number.isSafeInteger(load) || load < 1) {
        throw new Error('Enter a positive request rate or a positive whole number for concurrency.');
    }
    if (selection.tools.includes('aisimulate') && Number(draft.numRequests) > 100000) throw new Error('AISimulate supports at most 100,000 requests.');
    if (randomLengths && !(Number(draft.randomRangeRatio) > 0 && Number(draft.randomRangeRatio) < 1)) throw new Error('Minimum length ratio must be between 0 and 1.');
    return Object.fromEntries(selection.tools.map(tool => [tool, buildEstimateRequest({ ...effective, configuration: {
        ...effective.configuration,
        engine_version: tool === 'blis' ? blisEstimateEngineVersion(estimateEngine(effective.configuration.engine), discovery, selection.runtime_profiles?.blis) : null,
    } }, {
        tools: [tool], runtime_profiles: selection.runtime_profiles?.[tool] ? { [tool]: selection.runtime_profiles[tool] } : {},
    }, tool === 'aisimulate' ? {
        ...workloadDraft,
        engineSettings: nativeDraft?.engineSettings ?? (selection.tools.includes('blis') ? '{}' : draft.engineSettings),
    } : workloadDraft,
    tool === 'aisimulate' ? 'native_defaults' : 'deployment_exact')]));
}

function BlisRuntimeSetup({ onInstalled }) {
    const methodName = useId();
    const [method, setMethod] = useState('');
    const [settings, setSettings] = useState({});
    const [sourceMode, setSourceMode] = useState('main');
    const [customRef, setCustomRef] = useState('');
    const [installation, setInstallation] = useState({ status: 'idle', message: '' });
    const mounted = useRef(false);
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const sourceRef = sourceMode === 'main' ? 'main' : customRef.trim();
    const sourceLocked = ['installing', 'installed'].includes(installation.status);
    const fields = [
        ['LENS_BLIS_BINARY', 'BLIS executable path', '/opt/blis/blis'],
        ['LENS_BLIS_INPUTS', 'BLIS input directory', '/opt/blis/inputs'],
        ['LENS_BLIS_INPUTS_SHA256', 'Input tree SHA-256', ''],
        ['LENS_BLIS_V4_ENGINE_VERSION', 'Simulated vLLM version', ''],
    ];
    const validPaths = settings.LENS_BLIS_BINARY?.startsWith('/') && settings.LENS_BLIS_INPUTS?.startsWith('/');
    const validMapping = validPaths && /^[a-f0-9]{64}$/.test(settings.LENS_BLIS_INPUTS_SHA256 || '') && settings.LENS_BLIS_V4_ENGINE_VERSION?.trim();
    const environment = validMapping ? fields.map(([name]) => `export ${name}='${settings[name].replaceAll("'", "'\"'\"'")}'`).join('\n') : '';
    const installRuntime = async () => {
        setInstallation({ status: 'installing', message: 'Downloading, building, and verifying BLIS source...' });
        try {
            const installed = await installManagedBlis(sourceRef);
            if (!mounted.current) return;
            setInstallation({ status: 'installed', message: `BLIS installed (${installed.runtime_profile}).` });
        } catch (error) {
            if (mounted.current) setInstallation({ status: 'failed', message: error.message });
            return;
        }
        onInstalled?.();
    };
    return <fieldset className="mt-3 min-w-0 space-y-3">
        <legend className="text-xs font-medium text-theme-text">BLIS setup method</legend>
        <div className="flex flex-wrap gap-x-4 gap-y-2">
            {[['managed', 'Install a Lens-managed BLIS runtime'], ['configured', 'Configure a self-built BLIS v4 runtime']].map(([value, label]) => <label key={value} className="flex items-center gap-2 text-sm text-theme-text">
                <input type="radio" name={methodName} value={value} checked={method === value} onChange={() => setMethod(value)} />
                {label}
            </label>)}
        </div>
        {method === 'managed' && <>
            <Label>BLIS source<Select value={sourceMode} disabled={sourceLocked} onChange={event => setSourceMode(event.target.value)}>
                <option value="main">main (validated snapshot)</option>
                <option value="custom">Branch or commit</option>
            </Select></Label>
            {sourceMode === 'custom' && <Label>Branch name or full commit SHA<Input value={customRef} maxLength={200}
                disabled={sourceLocked} onChange={event => setCustomRef(event.target.value)}
            /></Label>}
            <Button type="button" className="gap-2" isLoading={installation.status === 'installing'} disabled={installation.status === 'installed' || !sourceRef} onClick={installRuntime}>
                {installation.status !== 'installing' && <Download className="h-3.5 w-3.5" aria-hidden="true" />}Download and install BLIS
            </Button>
            {installation.message && <p role={installation.status === 'failed' ? 'alert' : 'status'} className="break-words text-xs text-theme-text">{installation.message}</p>}
        </>}
        {method === 'configured' && <>
            <div className="grid gap-3 sm:grid-cols-2">
                {fields.map(([name, label, placeholder]) => <Label key={name}>{label}<Input
                    value={settings[name] || ''} placeholder={placeholder}
                    onChange={event => setSettings(current => ({ ...current, [name]: event.target.value }))}
                /></Label>)}
            </div>
            <p className="text-xs text-theme-muted">Use absolute paths visible to the Lens backend and the Lens input tree digest. An administrator must apply the configuration and restart the backend before you check support again.</p>
            {environment && <Label>Backend shell environment (not applied)<Textarea readOnly rows={4} value={environment} /></Label>}
        </>}
    </fieldset>;
}

export function canRunEstimate(outcome) {
    return outcome.status === 'supported' || (
        outcome.tool === 'blis' && outcome.status === 'unknown' && outcome.available === true &&
        outcome.matching === 'matched' &&
        outcome.capabilities?.some(capability => capability.operation === 'native_exact' && capability.enabled === true)
    );
}

function comparisonMetricName(metric, tool) {
    if (tool === 'blis' && metric.name.startsWith('itl_') && metric.formula === 'tpot_excl_first' && metric.population === 'per_request') {
        return metric.name.replace(/^itl_/, 'tpot_');
    }
    if (metric.name === 'ttft_ms') return 'ttft_mean_ms';
    if (metric.name === 'tpot_ms') return 'tpot_mean_ms';
    if (metric.name === 'throughput_tokens_per_sec') return 'output_tok_s';
    return metric.name;
}

export function EstimateMetricComparison({ tools, results }) {
    const rows = new Map();
    for (const { tool, metrics } of results) {
        if (!tools.includes(tool)) continue;
        for (const metric of metrics ?? []) {
            const name = comparisonMetricName(metric, tool);
            const key = `${name}:${metric.statistic}`;
            if (!rows.has(key)) rows.set(key, { name, statistic: metric.statistic, byTool: {} });
            (rows.get(key).byTool[tool] ??= []).push(metric);
        }
    }
    if (!rows.size) return null;
    return <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs" aria-label="Estimate metric comparison">
        <thead><tr>
            <th scope="col" className="border-b border-theme-border p-2">Metric</th>
            {tools.map(tool => <th key={tool} scope="col" className="w-1/3 border-b border-theme-border p-2">{TOOLS.find(item => item.id === tool)?.label || tool}</th>)}
        </tr></thead>
        <tbody>{[...rows.entries()].sort(([left], [right]) => left.localeCompare(right)).map(([key, row]) => <tr key={key} className="border-b border-theme-border">
            <th scope="row" className="break-words p-2 align-top font-medium text-theme-text">{row.name}<span className="block font-normal text-theme-muted">{row.statistic}</span></th>
            {tools.map(tool => <td key={tool} className="p-2 align-top">
                {row.byTool[tool]?.map((metric, index) => <details key={`${metric.name}-${index}`} className="text-theme-muted">
                    <summary className="cursor-pointer whitespace-nowrap font-mono text-theme-text">{metric.value} {metric.unit}</summary>
                    <div className="break-all">{metric.name} · {metric.formula}<br />Population: {metric.population}<br />Window: {metric.window}</div>
                </details>) ?? <span className="text-theme-muted">Not reported</span>}
            </td>)}
        </tr>)}</tbody>
    </table></div>;
}

function EstimateStatus({ tool, state, result, support, request, explicitSupportCheck = false, onBlisInstalled }) {
    const status = result?.status || state || support?.status || 'not_run';
    const reason = result ? result.error : support?.reason || (support && support.status !== 'supported' ? {
        code: support.status,
        message: 'The support check did not return a reason for this status.',
    } : null);
    return <>
        <div className="flex flex-wrap items-center gap-2">
            <h4 className="text-sm font-semibold text-theme-text">{TOOLS.find(item => item.id === tool)?.label || tool}</h4>
            <Badge tone={['succeeded', 'supported'].includes(status) ? 'success' : ['failed', 'timed_out', 'unsupported'].includes(status) ? 'danger' : 'neutral'}>{status.replaceAll('_', ' ')}</Badge>
            {result?.constraint_assessment && !['unknown', 'satisfied'].includes(result.constraint_assessment) && <span className="text-xs text-theme-muted">Constraints: {result.constraint_assessment}</span>}
        </div>
        {reason && <p className="mt-2 break-words text-xs text-theme-muted">{reason.code}: {reason.message}</p>}
        {tool === 'aisimulate' && reason?.code === 'model_backend_unsupported' && request && <p className="mt-2 break-words text-xs text-theme-muted">Model: {request.model.name} · Accelerator: {request.hardware.model} · Engine: {request.configuration.engine} · Serving mode: {request.configuration.mode}</p>}
        {tool === 'blis' && reason?.code === 'runtime_not_configured' && <p role="status" className="mt-2 break-words text-xs text-theme-text">Ask your administrator to install the managed runtime or configure a self-built runtime. Selecting vLLM does not install BLIS.</p>}
        {tool === 'blis' && explicitSupportCheck && support?.reason?.code === 'runtime_not_configured' && <BlisRuntimeSetup onInstalled={onBlisInstalled} />}
    </>;
}

export function EstimateOutcome({ tool, state, result, support, request, explicitSupportCheck = false, onBlisInstalled, showMetrics = true, showStatus = true }) {
    return <article className="min-w-0 border-t border-theme-border py-3" aria-label={`${tool} estimate result`}>
        {showStatus && <EstimateStatus tool={tool} state={state} result={result} support={support} request={request} explicitSupportCheck={explicitSupportCheck} onBlisInstalled={onBlisInstalled} />}
        {result && <>
            {tool === 'blis' && result.coefficient_provenance?.catalog_model && <p className="mt-2 break-words text-xs text-theme-text">BLIS model ID: <code>{result.coefficient_provenance.catalog_model}</code></p>}
            {showMetrics && result.metrics?.length > 0 && <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs">
                <thead><tr>{['Metric', 'Value', 'Definition'].map(label => <th key={label} className="border-b border-theme-border p-2 font-medium text-theme-muted">{label}</th>)}</tr></thead>
                <tbody>{result.metrics.map((metric, index) => <tr key={`${metric.name}-${index}`}>
                    <td className="p-2 align-top text-theme-text">{metric.name}<span className="block text-theme-muted">{metric.statistic}</span></td>
                    <td className="whitespace-nowrap p-2 align-top font-mono text-theme-text">{metric.value} {metric.unit}</td>
                    <td className="min-w-48 break-words p-2 text-theme-muted">{metric.formula}<br />Population: {metric.population}<br />Window: {metric.window}</td>
                </tr>)}</tbody>
            </table></div>}
            {!result.metrics?.length && <p className="mt-2 text-xs text-theme-muted">No metrics returned.</p>}
            {tool === 'aisimulate' && result.request_accounting?.planned != null && <dl className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                {Object.entries({ Planned: 'planned', Submitted: 'submitted', Completed: 'completed', 'Not completed': 'incomplete' }).map(([label, key]) => <div key={key}>
                    <dt className="text-theme-muted">{label}</dt><dd className="font-medium tabular-nums">{result.request_accounting[key]}</dd>
                </div>)}
            </dl>}
        </>}
        {[...(support?.warnings || []), ...(result?.warnings || [])].map((warning, index) => <p key={index} className="mt-2 break-words text-xs text-theme-muted">{warning}</p>)}
        {result && <details className="mt-3 text-xs text-theme-muted"><summary className="cursor-pointer">Provenance and request accounting</summary>
                <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify({
                    configuration_fingerprint: result.configuration_fingerprint, resolved_input_digest: result.resolved_input_digest,
                    request_accounting: result.request_accounting, revisions: result.revisions,
                    coefficient_provenance: result.coefficient_provenance, artifact_ids: result.artifact_ids,
                }, null, 2)}</pre>
            </details>}
        {request?.workload && <details className="mt-3 text-xs text-theme-muted"><summary className="cursor-pointer">Submitted scenario</summary>
            <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify({
                model: request.model, hardware: request.hardware, configuration: request.configuration,
                workload: request.workload, run: request.run,
            }, null, 2)}</pre>
        </details>}
    </article>;
}

export default function EstimateTools({ context, initialSelection, initialConfiguration, clusterHardware, hardwareProfiles = [], onChange, disabled = false, embedded = false }) {
    const [selection, setSelection] = useState(initialSelection || { tools: ['blis'], runtime_profiles: {} });
    const hasBlis = selection.tools.includes('blis');
    const fieldId = useId();
    const editedEngineSettings = useRef(false);
    const editedHardware = useRef(new Set(Object.entries(initialConfiguration?.hardware || context.hardware || {})
        .filter(([, value]) => value !== '' && value != null).map(([key]) => key)));
    const [effective, setEffective] = useState(() => {
        const initial = initialConfiguration || context;
        return { ...initial, configuration: { ...initial.configuration, engine: estimateEngine(initial.configuration.engine) }, hardware: prefillEstimateHardware(initial.hardware || {}, clusterEstimateHardware(clusterHardware, hardwareProfiles), editedHardware.current) };
    });
    const [cardMode, setCardMode] = useState(initialConfiguration?.hardware?.nodes || context.hardware?.nodes ? 'custom' : 'all');
    const [customCards, setCustomCards] = useState(() => {
        const hardware = initialConfiguration?.hardware || context.hardware;
        return hardware?.nodes && hardware?.devices_per_node ? hardware.nodes * hardware.devices_per_node : '';
    });
    const capacities = estimateCardCapacities(clusterHardware, effective.hardware, hardwareProfiles);
    const totalCards = counts => counts ? counts.reduce((total, count) => total + count, 0) : null;
    const cardCount = cardMode === 'custom' ? customCards : totalCards(capacities[cardMode]);
    let cardError = '';
    let requestHardware = effective.hardware;
    try {
        const fallback = effective.hardware.nodes && effective.hardware.devices_per_node
            ? Array.from({ length: effective.hardware.nodes }, () => effective.hardware.devices_per_node) : null;
        const layout = estimateCardTopology(Number(cardCount), cardMode === 'custom' ? capacities.all || fallback : capacities[cardMode], cardMode === 'custom' ? effective.hardware : null);
        requestHardware = { ...effective.hardware, ...layout };
    } catch (failure) { cardError = failure.message; }
    const requestContext = { ...effective, hardware: requestHardware };
    const [drafts, setDrafts] = useState(() => {
        const settings = splitEngineSettings(initialConfiguration?.configuration?.engine_settings || context.configuration.engine_settings || {});
        const router = initialConfiguration?.configuration?.router_settings ?? context.configuration.router_settings ?? {};
        return { native: {
            engineSettings: JSON.stringify(settings.native, null, 2),
        }, blis: initialEstimateDraft(settings.blis, router) };
    });
    const draft = drafts.blis;
    const setDraft = update => setDrafts(current => ({ ...current, blis: update(current.blis) }));
    const [discovery, setDiscovery] = useState([]);
    const engine = effective.configuration.engine;
    const blisVersion = hasBlis ? blisEstimateEngineVersion(engine, discovery, selection.runtime_profiles?.blis) : null;
    const [discoveryError, setDiscoveryError] = useState('');
    const [states, setStates] = useState({});
    const [support, setSupport] = useState([]);
    const [explicitSupportCheck, setExplicitSupportCheck] = useState(false);
    const [pendingSupportRecheck, setPendingSupportRecheck] = useState(false);
    const [results, setResults] = useState([]);
    const [lastRequest, setLastRequest] = useState(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const active = useRef(null);
    const discoveryActive = useRef(null);
    const contextKey = JSON.stringify(context);
    const previousContext = useRef(contextKey);
    const hardwareKey = JSON.stringify(clusterEstimateHardware(clusterHardware, hardwareProfiles));
    useEffect(() => {
        const discovered = JSON.parse(hardwareKey);
        setEffective(current => ({ ...current, hardware: prefillEstimateHardware(current.hardware, discovered, editedHardware.current) }));
    }, [hardwareKey]);
    useEffect(() => {
        if (!hasBlis) return;
        setDrafts(current => {
            let settings;
            try { settings = JSON.parse(current.blis.engineSettings); } catch { return current; }
            const prefilled = prefillEstimateSettings(settings, { engine, engine_version: blisVersion }, discovery, selection.runtime_profiles?.blis, editedEngineSettings.current, current.blis);
            return prefilled === settings ? current : { ...current, blis: { ...current.blis, engineSettings: JSON.stringify(prefilled, null, 2) } };
        });
    }, [discovery, hasBlis, engine, blisVersion, selection.runtime_profiles?.blis, contextKey, drafts.blis.engineSettings]);
    useEffect(() => {
        if (previousContext.current === contextKey) return;
        previousContext.current = contextKey;
        setEffective(current => ({ ...current, model: { ...current.model, ...context.model }, configuration: {
            ...current.configuration, ...context.configuration, engine: estimateEngine(context.configuration.engine),
            roles: context.configuration.roles.map(role => ({ ...current.configuration.roles.find(item => item.role === role.role), ...role })),
        } }));
        const settings = splitEngineSettings(context.configuration.engine_settings || {});
        setDrafts(current => ({
            native: {
                engineSettings: JSON.stringify(settings.native, null, 2),
            },
            blis: { ...current.blis, engineSettings: JSON.stringify(settings.blis, null, 2) },
        }));
    }, [contextKey]);
    const requestKey = JSON.stringify({ requestContext, selection, draft, nativeDraft: drafts.native, cardMode, cardCount, cardError, blisVersion });
    useEffect(() => {
        active.current?.abort();
        active.current = null;
        setBusy(false);
        setStates({});
        setSupport([]);
        setExplicitSupportCheck(false);
        setResults([]);
        setLastRequest(null);
        setError('');
        let configuration = null;
        let configurationError = '';
        try {
            if (cardError) throw new Error(cardError);
            const request = buildEstimateRequest({ ...requestContext, configuration: {
                ...requestContext.configuration, engine_version: blisVersion,
            } }, selection, draft);
            configuration = { model: request.model, hardware: request.hardware, configuration: request.configuration };
        } catch (failure) { configurationError = failure.message; }
        onChange?.({ selection, configuration, error: configurationError });
        return () => { active.current?.abort(); active.current = null; };
    }, [requestKey, onChange]);
    const refresh = async ({ force = false } = {}) => {
        if (discoveryActive.current) {
            if (!force) return false;
            discoveryActive.current.abort();
        }
        const controller = new AbortController();
        discoveryActive.current = controller;
        try {
            const items = await loadEstimateTools({ signal: controller.signal });
            if (!controller.signal.aborted) {
                setDiscovery(items);
                setDiscoveryError('');
                return true;
            }
        } catch (failure) {
            if (!controller.signal.aborted) setDiscoveryError(failure.message);
        } finally {
            if (discoveryActive.current === controller) discoveryActive.current = null;
        }
        return false;
    };
    usePolling(refresh, { immediate: true, intervalMs: 15000 });
    useEffect(() => () => { discoveryActive.current?.abort(); }, []);
    useEffect(() => {
        if (!pendingSupportRecheck) return;
        if (hasBlis) {
            try {
                const settings = JSON.parse(drafts.blis.engineSettings);
                if (prefillEstimateSettings(settings, { engine, engine_version: blisVersion }, discovery, selection.runtime_profiles?.blis, editedEngineSettings.current, drafts.blis) !== settings) {
                    return;
                }
            } catch { /* ignore invalid JSON */ }
        }
        setPendingSupportRecheck(false);
        void run(true);
    }, [pendingSupportRecheck, requestKey]);
    const run = async (probeOnly = false) => {
        if (active.current) return;
        let requests;
        try {
            if (cardError) throw new Error(cardError);
            requests = buildEstimateRequests(requestContext, selection, draft, drafts.native, discovery);
        }
        catch (failure) { setError(failure.message); return; }
        setLastRequest(requests);
        setExplicitSupportCheck(probeOnly);
        const controller = new AbortController();
        active.current = controller;
        const current = () => active.current === controller && !controller.signal.aborted;
        setBusy(true); setError(''); setResults([]); setSupport([]);
        setStates(Object.fromEntries(selection.tools.map(tool => [tool, 'checking_support'])));
        try {
            await Promise.all(Object.entries(requests).map(async ([tool, request]) => {
                try {
                    if (tool === 'blis' && request.configuration.mode === 'disagg' && !Object.keys(request.configuration.router_settings || {}).length) {
                        throw new Error('Enter BLIS managed router settings (JSON) for P/D.');
                    }
                    const checked = await checkEstimateSupport(request, { signal: controller.signal });
                    if (!current()) return;
                    const outcome = checked.find(item => item.tool === tool);
                    if (!outcome) throw new Error('The support check did not return a result for this tool.');
                    setSupport(items => [...items.filter(item => item.tool !== tool), outcome]);
                    const { status } = outcome;
                    const shouldEstimate = !probeOnly && canRunEstimate(outcome);
                    setStates(items => ({ ...items, [tool]: shouldEstimate ? 'running' : status }));
                    if (shouldEstimate) {
                        const batch = await estimateConfiguration(request, { signal: controller.signal });
                        if (!current()) return;
                        setResults(items => [...items.filter(item => item.tool !== tool), ...batch.evaluations]);
                        setStates(items => ({ ...items, [tool]: batch.evaluations.find(item => item.tool === tool)?.status || 'failed' }));
                    }
                } catch (failure) {
                    if (!current()) return;
                    setError(message => [message, `${tool}: ${failure.message}`].filter(Boolean).join(' '));
                    setStates(items => ({ ...items, [tool]: 'failed' }));
                }
            }));
        } finally {
            if (active.current === controller) { active.current = null; setBusy(false); }
        }
    };
    const cancel = () => {
        active.current?.abort();
        active.current = null;
        setBusy(false);
        setStates(current => Object.fromEntries(Object.entries(current).map(([tool, state]) => [tool, ['running', 'checking_support'].includes(state) ? 'cancelled' : state])));
    };
    const field = (label, key, { help, required, ...props } = {}) => <div key={key} className="min-w-0"><Label htmlFor={`${fieldId}-${key}`} help={help}>{required ? `${label} (required)` : label}</Label><Input id={`${fieldId}-${key}`} aria-label={label} required={required} value={draft[key]} onChange={event => setDraft(current => ({ ...current, [key]: event.target.value }))} disabled={disabled || busy} {...props} /></div>;
    const changeAccelerator = (profile_id, model) => {
        const hardware = { ...requestHardware, profile_id, model };
        const next = estimateCardSelection({ mode: cardMode, count: cardCount }, estimateCardCapacities(clusterHardware, hardware, hardwareProfiles));
        editedHardware.current.add('profile_id'); editedHardware.current.add('model');
        setCardMode(next.mode);
        if (next.mode === 'custom') setCustomCards(next.count ?? '');
        setEffective(current => ({ ...current, hardware }));
    };
    const hardwareField = (label, key, { help, ...props } = {}) => <div key={key} className="min-w-0"><Label htmlFor={`${fieldId}-${key}`} help={help}>{label}</Label><Input id={`${fieldId}-${key}`} aria-label={label} value={effective.hardware[key] ?? ''} disabled={disabled || busy} onChange={event => {
        editedHardware.current.add(key);
        setEffective(current => ({ ...current, hardware: { ...current.hardware, [key]: props.type === 'number' ? Number(event.target.value) : event.target.value } }));
    }} {...props} /></div>;
    const dual = hasBlis && selection.tools.includes('aisimulate');
    const blisOnly = hasBlis && selection.tools.length === 1;
    const aisimulateOnly = selection.tools.length === 1 && selection.tools[0] === 'aisimulate';
    const blisNativeLengths = usesBlisNativeLengths(selection, draft);
    const hardwareOptions = estimateHardwareOptions(hardwareProfiles, clusterHardware, effective.hardware);
    const { profile_id: hardwareProfile, model: hardwareModel } = effective.hardware;
    if (hardwareProfile && hardwareModel && !hardwareOptions.some(item => item.profile_id === hardwareProfile && item.model === hardwareModel)) hardwareOptions.push({ ...effective.hardware, label: hardwareModel });
    const hardwareValue = JSON.stringify(hardwareProfile && hardwareModel ? [hardwareProfile, hardwareModel] : ['', '']);
    const onBlisInstalled = async () => { if (await refresh({ force: true })) setPendingSupportRecheck(true); };
    const outcomes = selection.tools.map(tool => ({
        tool, state: states[tool], support: support.find(item => item.tool === tool),
        result: results.find(item => item.tool === tool), request: lastRequest?.[tool],
        explicitSupportCheck, onBlisInstalled,
    }));
    return <section className={embedded ? 'min-w-0' : 'min-w-0 border-t border-theme-border py-4'} aria-label={embedded ? 'Estimate performance' : 'Exact estimates'}>
        <div className="flex flex-wrap items-center justify-between gap-3">{!embedded && <h3 className="text-sm font-semibold text-theme-text">Exact estimates</h3>}
            <div className="flex flex-wrap gap-4">{TOOLS.map(tool => <Checkbox key={tool.id} label={tool.label} checked={selection.tools.includes(tool.id)} disabled={disabled || busy} onChange={event => setSelection(current => selectedEstimateTools(current, tool.id, event.target.checked))} />)}</div>
        </div>
        {discoveryError && <p role="alert" className="mt-3 break-words text-xs text-theme-muted">Tool discovery: {discoveryError}</p>}
        <div className="my-3 flex flex-wrap gap-3 text-xs text-theme-muted">{discovery.filter(item => selection.tools.includes(item.tool)).map(item => <span key={`${item.tool}-${item.runtime_profile}`}>{TOOLS.find(tool => tool.id === item.tool)?.label}: {item.available ? 'runtime available' : 'runtime unavailable'}{item.reason ? ` · ${item.reason.code}` : ''}</span>)}</div>
        {dual && <h4 className="my-3 text-xs font-semibold text-theme-text">Common inputs</h4>}
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,9.5rem),1fr))] gap-3">
            <div className="min-w-0"><Label htmlFor={`${fieldId}-engine`}>Engine</Label><Select id={`${fieldId}-engine`} aria-label="Engine" value={engine} disabled={disabled || busy} onChange={event => {
                const nextEngine = event.target.value;
                editedEngineSettings.current = false;
                setEffective(current => ({ ...current, configuration: { ...current.configuration, engine: nextEngine } }));
                setDrafts(current => ({
                    blis: { ...current.blis, engineSettings: '{}' },
                    native: { ...current.native, engineSettings: '{}' },
                }));
            }}>
                <option value="vllm">vLLM</option><option value="sglang">SGLang</option>
                {!['vllm', 'sglang'].includes(engine) && <option value={engine}>{engine} (current)</option>}
            </Select></div>
            <div className="min-w-0"><Label htmlFor={`${fieldId}-accelerator`}>Accelerator</Label><Select id={`${fieldId}-accelerator`} aria-label="Accelerator" value={hardwareValue} disabled={disabled || busy} onChange={event => {
                const [profile_id, model] = JSON.parse(event.target.value);
                changeAccelerator(profile_id, model);
            }}><option value={JSON.stringify(['', ''])}>Select accelerator</option>{hardwareOptions.map(item => <option key={JSON.stringify([item.profile_id, item.model])} value={JSON.stringify([item.profile_id, item.model])}>{item.label}</option>)}</Select></div>
            <div className="min-w-0"><Label htmlFor={`${fieldId}-cardMode`}>Cards</Label>
                <Select id={`${fieldId}-cardMode`} aria-label="Cards" value={cardMode} disabled={disabled || busy} onChange={event => setCardMode(event.target.value)}>
                    <option value="all" disabled={!capacities.all}>All cluster cards{capacities.all ? ` (${totalCards(capacities.all)})` : ''}</option>
                    <option value="available" disabled={!capacities.available}>Available cards{capacities.available ? ` (${totalCards(capacities.available)})` : ''}</option>
                    <option value="custom">Custom card count</option>
                </Select>
            </div>
            <div className="min-w-0"><Label htmlFor={`${fieldId}-cardCount`}>Card count</Label><Input id={`${fieldId}-cardCount`} aria-label="Card count" type="number" min="1" step="1" value={cardCount ?? ''} readOnly={cardMode !== 'custom'} disabled={disabled || busy} onChange={event => setCustomCards(event.target.value === '' ? '' : Number(event.target.value))} /></div>
            <div className="min-w-0"><Label htmlFor={`${fieldId}-loadMode`}>Load target</Label><Select id={`${fieldId}-loadMode`} aria-label="Load target" value={draft.loadMode} disabled={disabled || busy} onChange={event => setDraft(current => ({ ...current, loadMode: event.target.value }))}><option value="rate">Requests / second</option><option value="concurrency">Concurrency</option></Select></div>
        </div>
        {clusterHardware && <p className="my-2 text-xs text-theme-muted">Cluster hardware is a starting declaration, not a reservation or verified simulator match.</p>}
        {cardError && <p role="status" className="my-2 text-xs text-theme-muted">{cardError}</p>}
        <fieldset className="my-4 min-w-0 border-t border-theme-border pt-3"><legend className="text-xs font-semibold text-theme-text">Workload</legend>
            {blisOnly && <div className="mb-3 grid items-start gap-3 sm:grid-cols-2">
                {['input', 'output'].map(side => <BlisLengthFields key={side} side={side} draft={draft} setDraft={setDraft} disabled={disabled || busy}
                    fixedField={field(side === 'input' ? 'Input tokens' : 'Output tokens', `${side}Tokens`, { type: 'number', min: 1, step: 1, required: true })} />)}
            </div>}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {!blisOnly && field('Input tokens', 'inputTokens', { type: 'number', min: 1, step: 1, required: true })}
                {!blisOnly && field('Output tokens', 'outputTokens', { type: 'number', min: 1, step: 1, required: true })}
                {field('Requests', 'numRequests', { type: 'number', min: 1, step: 1, required: true, help: 'Number of requests to generate. BLIS may stop earlier at its simulated time limit.' })}
                {field(draft.loadMode === 'rate' ? 'Requests / second' : 'Concurrency', 'load', { type: 'number', min: draft.loadMode === 'rate' ? 0.000001 : 1, step: draft.loadMode === 'rate' ? 'any' : 1, required: true })}
                {!blisNativeLengths && field('Prefix tokens', 'prefixTokens', { type: 'number', min: 0, step: 1 })}
                {field('Simulation duration (s)', 'horizon', { type: 'number', min: 0.000001, step: 'any', required: true, help: 'Simulated time limit, not real elapsed time.' })}
            </div>
            {!blisNativeLengths && <div className="mt-3 flex flex-wrap gap-3">
                <Checkbox label={<span className={WORKLOAD_CHECKBOX_LABEL_CLASS}>Input tokens include prefix</span>} checked={draft.includesPrefix} disabled={disabled || busy} onChange={event => setDraft(current => ({ ...current, includesPrefix: event.target.checked }))} />
            </div>}
            {aisimulateOnly && <div className="mt-3 grid items-start gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <Checkbox label={<span className={WORKLOAD_CHECKBOX_LABEL_CLASS}>Randomize token lengths</span>} checked={draft.distribution === 'native_random'} disabled={disabled || busy} onChange={event => setDraft(current => ({ ...current, distribution: event.target.checked ? 'native_random' : 'constant' }))} />
                {draft.distribution === 'native_random' && field('Minimum length ratio', 'randomRangeRatio', { type: 'number', min: 0, max: 1, step: 'any', required: true })}
            </div>}
        </fieldset>
        <details className="my-4 text-xs text-theme-text"><summary className="cursor-pointer font-semibold">Runtime declarations</summary>
            <div className="my-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {Object.entries({
                    precision: ['bf16'],
                    quantization: ['int8_wo', 'int4_wo', 'fp8', 'fp8_static', 'sq', 'fp8_block', 'fp8_ootb', 'nvfp4', 'nvfp4_wo', 'w4a16_nvfp4'],
                }).map(([key, choices]) => {
                    const options = selection.tools.includes('aisimulate') && engine !== 'vllm' ? [] : choices;
                    const value = effective.model[key] || '';
                    const id = `${fieldId}-${key}`;
                    return <div key={key} className="min-w-0">
                        <Label htmlFor={id}>{key}</Label>
                        <Select id={id} value={value} disabled={disabled || busy} onChange={event => setEffective(current => ({ ...current, model: { ...current.model, [key]: event.target.value || null } }))}>
                            <option value="">Default (no override)</option>
                            {value && !options.includes(value) && <option value={value}>{value} (current)</option>}
                            {options.map(option => <option key={option} value={option}>{option}</option>)}
                        </Select>
                    </div>;
                })}
            </div>
            <div className="my-3 grid gap-3 sm:grid-cols-2">{effective.configuration.roles.map((role, index) => <fieldset key={role.role} className="min-w-0 border-l border-theme-border pl-3">
                <legend className="text-xs text-theme-muted">{role.role} · TP {role.tp} · replicas {role.replicas}</legend>
                <div className="grid grid-cols-2 gap-3">{['pp', 'dp'].map(key => <Label key={key}>{key.toUpperCase()}<Input aria-label={`${role.role} ${key.toUpperCase()}`} type="number" min="1" step="1" value={role[key] ?? 1} disabled={disabled || busy} onChange={event => setEffective(current => ({ ...current, configuration: { ...current.configuration, roles: current.configuration.roles.map((item, roleIndex) => roleIndex === index ? { ...item, [key]: Number(event.target.value) } : item) } }))} /></Label>)}</div>
                <div className="mt-3"><Checkbox label={`${role.role} expert parallel`} checked={Boolean(role.expert_parallel)} disabled={disabled || busy} onChange={event => setEffective(current => ({ ...current, configuration: { ...current.configuration, roles: current.configuration.roles.map((item, roleIndex) => roleIndex === index ? { ...item, expert_parallel: event.target.checked } : item) } }))} /></div>
            </fieldset>)}</div>
        </details>
        {hasBlis && <details className="my-4 text-xs text-theme-text"><summary className="cursor-pointer font-semibold">BLIS advanced workload controls</summary>
            <div className="my-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {field('Wall timeout (s)', 'timeout', { type: 'number', min: 0.001, max: 120, step: 'any', placeholder: 'Server default: 120', help: 'Optional. Real elapsed-time limit for execution, capped at 120 seconds. Blank uses the server limit; it does not change simulated time.' })}
                {field('Request deadline (s)', 'deadline', { type: 'number', min: 0.000001, step: 'any', placeholder: 'No deadline', help: 'Optional. Per-request simulated timeout. Blank disables request deadlines. Microsecond precision.' })}
                {hardwareField('Fabric', 'fabric', { help: 'BLIS requires a managed fabric for multiple nodes. For a single node, this can be left blank.' })}
            </div>
            <div className="my-3 grid gap-3 sm:grid-cols-2">
                <Label>BLIS engine settings (JSON)<Textarea aria-label="BLIS engine settings (JSON)" rows={5} value={draft.engineSettings} disabled={disabled || busy} onChange={event => { editedEngineSettings.current = true; setDraft(current => ({ ...current, engineSettings: event.target.value })); }} /></Label>
                {effective.configuration.mode === 'disagg' && <Label help="Declare endpoint_picker_config as a path relative to the selected BLIS runtime inputs, or supply epp_flags.">BLIS managed router settings (JSON)<Textarea aria-label="BLIS managed router settings (JSON)" rows={5} value={draft.blisRouterSettings} disabled={disabled || busy} onChange={event => setDraft(current => ({ ...current, blisRouterSettings: event.target.value }))} /></Label>}
            </div>
        </details>}
        {selection.tools.includes('aisimulate') && <details className="my-4 text-xs text-theme-text"><summary className="cursor-pointer font-semibold">AISimulate advanced workload controls</summary>
            <div className="my-3 grid gap-3 sm:grid-cols-2">
                <Label>AISimulate engine settings (JSON)<Textarea aria-label="AISimulate engine settings (JSON)" rows={5} value={drafts.native.engineSettings} disabled={disabled || busy} onChange={event => setDrafts(current => ({ ...current, native: { ...current.native, engineSettings: event.target.value } }))} /></Label>
            </div>
        {hasBatchSizes(drafts.native.engineSettings) && <div className="my-3 flex flex-wrap items-center gap-2 text-xs text-theme-text">
            <span>AISimulate engine replay does not support explicit batch sizes.</span>
            <Button disabled={disabled || busy} onClick={() => setDrafts(current => ({ ...current, native: { ...current.native, engineSettings: JSON.stringify(Object.fromEntries(Object.entries(JSON.parse(current.native.engineSettings)).filter(([key]) => !BATCH_SIZE_FIELDS.includes(key))), null, 2) } }))}>Clear batch sizes</Button>
        </div>}
        </details>}
        <div className="flex flex-wrap gap-2">
            <Button type="button" variant="secondary" disabled={disabled || busy} onClick={() => run(true)}><Check size={14} aria-hidden="true" />Check support</Button>
            <Button type="button" disabled={disabled || busy} onClick={() => run()}><Play size={14} aria-hidden="true" />Estimate</Button>
            <Button type="button" variant="secondary" disabled={!busy} onClick={cancel}><Square size={14} aria-hidden="true" />Cancel</Button>
        </div>
        {error && <p role="alert" className="mt-3 break-words text-xs text-theme-text">{error}</p>}
        <div className="mt-3" aria-live="polite" aria-busy={busy}>
            {dual && <div className="grid gap-3 lg:grid-cols-2">{outcomes.map(outcome => <div key={outcome.tool} className="min-w-0 border-t border-theme-border py-3"><EstimateStatus {...outcome} /></div>)}</div>}
            {dual && <EstimateMetricComparison tools={selection.tools} results={results} />}
            <div className={`grid gap-3 ${dual ? 'lg:grid-cols-2' : ''}`}>{outcomes.map(outcome => <EstimateOutcome key={outcome.tool} {...outcome} showMetrics={!dual} showStatus={!dual} />)}</div>
        </div>
    </section>;
}
