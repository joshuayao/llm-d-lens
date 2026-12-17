import { guideVariantOptions, selectedGuideVariant } from '../../evaluation/model/capabilities.js';
import { useHardwareProfiles } from '../../../shared/lib/useHardwareProfiles.js';
import { getHardwareProfiles } from '../../clusters';
import { validateImportManifest } from '../../evaluation';
import { OptimizationComparisonTree, ResourceBasisControl } from '../../evaluation';
import { recommendationBudget, selectedOptimizationPlan, withRecommendationBudget } from '../../evaluation';
// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
//
// Configuration resource page (GPUStack-style). Produce a deployable
// configuration from an llm-d guide template (primary) or an AISimulate recommendation
// (optional recommendation), then publish an immutable artifact for Evaluate.

import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ArrowLeft, CheckCircle2, ChevronRight, FileCode, Loader2, Send, Trash2, Upload, WandSparkles, X } from 'lucide-react';
import { loadGuideCatalog, planGuideDeployment, prepareGuideSource } from './OptimizationWorkspace/guidePlanningBackend';
import { checkAicSupport, searchAicCandidates } from './OptimizationWorkspace/candidateBackend';
import { loadClusterOverviewWithHardware, loadClusters, selectCluster } from './OptimizationWorkspace/clusterBackend';
import { loadConfigurationCapabilities, renderConfiguration, saveConfiguration } from './OptimizationWorkspace/configurationBackend';
import EstimateTools, { editorEstimateContext } from './EstimateTools';
import { MultiSelectDropdown } from '../../../shared/ui/MultiSelectDropdown';
import { listStorageVolumes } from '../../storage';
import { listModelCacheEntries } from '../../model-cache';
import { sourceRepository } from '../../model-cache';
import { analyzeConfigurationSweep, topologySweepFromConfiguration, MAX_EVALUATION_CONFIGURATIONS, configurationCustomRows, expandConfigurationTopologies, expandSliceVariants, runtimeControlOverrides, configurationRuntimeValues, maxFeasibleSlices, sliceEvidenceProfiles, sliceHistoryMatches, sliceRecommendation, sloTargetsLabel } from '../../evaluation';
import { normalizeGuideSettings } from '@repo/shared/evaluation/guide-settings';
import { createPlanningSession } from '../../evaluation';
import { ConfigurationField, FieldHelp } from '../../evaluation';
import { ConfigurationValidationContext, focusConfigurationError } from '../../evaluation';
import { validateConfigurationInputs, configurationServerErrors } from '../../evaluation';
import { TopologyPreview, YamlPreview } from '../../evaluation';
import { StorageVolumeSelect } from '../../../shared/ui/StorageVolumeSelect';
import { listDeploymentNodeLabels } from './OptimizationWorkspace/remoteDeployBackend';
import { acceleratorVariantForHardware, aicSystemNameForHardware, DEFAULT_RUNTIME_IMAGES } from '../../evaluation';
import { RefreshButton, Button } from '../../../shared/ui/Button';
import { Badge } from '../../../shared/ui/Badge';
import { FormError } from '../../../shared/ui/FormError';
import { ToggleGroup } from '../../../shared/ui/ToggleGroup';
import { cn } from '../../../shared/lib/cn';

const PREFILL_KEY = 'prism_evaluate_prefill_workloads';
const ARTIFACT_KEY = 'prism_evaluate_configuration_artifact';
const INTENT_KEY = 'prism_evaluate_pending_intent';
const MODEL_MARKET_DRAFT_KEY = 'prism_model_market_draft';
const DEFAULT_RUNTIME_IMAGE = '';

const inputClass =
    'mt-1 h-9 w-full border border-slate-700 bg-slate-950 px-2 text-xs text-slate-100 outline-none focus:border-cyan-500';
const labelClass = 'text-[11px] font-medium uppercase tracking-wide text-slate-400';
const normalizeModelRepository = (value) => String(value || '').split('@')[0].trim().toLowerCase();

const PRECISE_DEFAULT_RATE_STAGES = [
    [1, 20], [2, 20], [4, 20],
];

const defaultBenchmark = (guide = '') => ({
    harness: 'inference-perf',
    workload: 'sanity_random.yaml',
    parallelism: 1,
    wait_timeout_seconds: 1800,
    ...(guide === 'pd-disaggregation' ? {
        matrix: [{ isl: 1024, osl: 128 }],
        concurrency_stages: [
            { concurrency: 1, num_requests: 8 },
            { concurrency: 4, num_requests: 16 },
        ],
        warmup_requests: 1,
    } : guide === 'precise-prefix-cache-routing' ? {
        // Keep the default suitable for validation on a development cluster. Larger
        // saturation sweeps remain available by editing these values in Evaluation.
        shared_prefix: {
            num_groups: 12,
            num_prompts_per_group: 2,
            system_prompt_len: 1024,
            question_len: 128,
            output_len: 128,
            enable_multi_turn_chat: false,
            interval: 10,
            stages: PRECISE_DEFAULT_RATE_STAGES.map(([rate, duration]) => ({ rate, duration })),
        },
    } : {}),
});

function slug(value) {
    return String(value || 'workload')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/(^-|-$)/g, '')
        .slice(0, 40) || 'workload';
}

function shortUuid() {
    return (globalThis.crypto?.randomUUID?.() ?? `${Math.random().toString(16).slice(2)}${Math.random().toString(16).slice(2)}`).slice(0, 8);
}

function defaultDeploymentName(model) {
    return `${slug(model)}-${shortUuid()}`;
}

function estimateModelResources(modelName, acceleratorCount, acceleratorMemoryGiB = 24) {
    const match = String(modelName || '').match(/(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/]|$)/i);
    if (!match) return null;
    const parametersBillions = Number(match[1]);
    const estimatedWeightMemoryGiB = Number((parametersBillions * 2 * 1.2 * 1e9 / 1024 ** 3).toFixed(1));
    const recommendedTp = Math.max(1, Math.ceil(estimatedWeightMemoryGiB / (acceleratorMemoryGiB * 0.9)));
    return {
        parametersBillions,
        estimatedWeightMemoryGiB,
        acceleratorMemoryGiB,
        recommendedTp,
        maxReplicas: acceleratorCount > 0 ? Math.floor(acceleratorCount / recommendedTp) : null,
    };
}

function sendWorkloadsToEvaluate(workloads, artifact, onNavigate) {
    sessionStorage.setItem(PREFILL_KEY, JSON.stringify(workloads));
    sessionStorage.setItem(ARTIFACT_KEY, JSON.stringify(artifact));
    onNavigate('optimization-evaluate');
}

function persistClusterSession(cluster) {
    if (!cluster) {
        sessionStorage.removeItem('prism_cluster_session_id');
        sessionStorage.removeItem('prism_cluster_server_id');
        sessionStorage.removeItem('prism_cluster_connection');
        return;
    }
    sessionStorage.setItem('prism_cluster_session_id', cluster.sessionId);
    sessionStorage.setItem('prism_cluster_server_id', cluster.serverId);
    sessionStorage.setItem('prism_cluster_connection', JSON.stringify(cluster));
}

async function resolveClusterSession(clusterId) {
    const payload = await selectCluster(clusterId);
    if (!payload?.sessionId || !payload?.cluster?.id) {
        throw new Error('Cluster API did not return an active session');
    }
    const cluster = {
        sessionId: payload.sessionId,
        serverId: payload.cluster.id,
        name: payload.cluster.name || payload.cluster.id,
        vllmImage: payload.cluster.vllmImage || null,
        transport: 'managed-kubeconfig',
    };
    return cluster;
}



const SLICE_ADVICE = {
    verified: entry => `Measured ${entry.maximumStableQps} req/s within SLO`,
    'needs-target': matched => `${matched.length} matching run(s); enter a target`,
    'exceeds-capacity': () => 'Needs more Slices than fit now',
    unmet: () => 'No measured count meets the target',
};
const formatAmount = (resource, value) => resource === 'memory' || resource.startsWith('hugepages-')
    ? `${(value / 2 ** 30).toFixed(1).replace(/\.0$/, '')} GiB`
    : String(Number.isInteger(value) ? value : Number(value.toFixed(2)));
const policyLabel = policy => policy?.type && policy.type !== 'None' ? `${policy.type} · ${policy.topology || 'no key'}` : 'None';

function SliceMetric({ label, value, hint, tone = 'neutral', children }) {
    return <div className="min-w-0 px-4 py-3" title={hint}>
        <p className="text-[10px] font-medium uppercase tracking-wider text-theme-muted">{label}</p>
        <p className={cn('mt-0.5 text-xl font-semibold leading-7', tone === 'warning' ? 'text-amber-600 dark:text-amber-300' : tone === 'success' ? 'text-emerald-600 dark:text-emerald-300' : 'text-theme-text')}>{value}</p>
        <p className="truncate text-[11px] text-theme-muted">{hint || '\u00a0'}</p>
        {children}
    </div>;
}

function SliceStepper({ value, max, limit = null, onChange }) {
    const stepClass = 'flex h-8 w-8 items-center justify-center text-base text-theme-muted transition hover:bg-slate-100 hover:text-theme-text disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-slate-800';
    return <div className="inline-flex items-center overflow-hidden rounded-lg border border-theme-border">
        <button type="button" aria-label="Fewer Slices" className={stepClass} disabled={value <= 1} onClick={() => onChange(value - 1)}>−</button>
        <input type="number" aria-label="spec.slices" min="1" max={max} step="1" value={value} onChange={event => onChange(Number(event.target.value))}
            className={cn('h-8 w-12 border-x border-theme-border bg-transparent text-center text-sm font-semibold outline-none [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none', limit != null && value > limit ? 'text-amber-600 dark:text-amber-300' : 'text-theme-text')} />
        <button type="button" aria-label="More Slices" className={stepClass} disabled={value >= max} onClick={() => onChange(value + 1)}>+</button>
    </div>;
}

// One track with two thumbs; the thumbs keep at least one step apart so a sweep always has two counts.
function SliceSpanRange({ from, to, max, onChange }) {
    const percent = value => ((value - 1) / (max - 1)) * 100;
    const ticks = Array.from({ length: max }, (_, index) => index + 1);
    return <div className="max-w-md">
        <div className="relative h-5">
            <div className="absolute inset-x-2 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-slate-200 dark:bg-slate-700/70">
                <div className="absolute inset-y-0 rounded-full bg-emerald-300 dark:bg-emerald-400/50" style={{ left: `${percent(from)}%`, right: `${100 - percent(to)}%` }} />
            </div>
            <input type="range" aria-label="Sweep from" min="1" max={max} step="1" value={from} onChange={event => onChange(Math.min(Number(event.target.value), to - 1), to)} className="slice-span-range absolute inset-0 w-full" />
            <input type="range" aria-label="Sweep to" min="1" max={max} step="1" value={to} onChange={event => onChange(from, Math.max(Number(event.target.value), from + 1))} className="slice-span-range absolute inset-0 w-full" />
        </div>
        <div className="relative mx-2 mt-1 h-3 text-[10px]">
            {ticks.map(tick => <span key={tick} className={cn('absolute -translate-x-1/2', tick >= from && tick <= to ? 'font-semibold text-theme-text' : 'text-theme-muted')} style={{ left: `${percent(tick)}%` }}>{tick}</span>)}
        </div>
    </div>;
}

function SliceRow({ label, children }) {
    return <div className="grid items-start gap-2 py-3 sm:grid-cols-[132px_minmax(0,1fr)]">
        <span className="pt-1 text-xs font-medium text-theme-muted">{label}</span>
        <div className="min-w-0">{children}</div>
    </div>;
}

export function DisaggregatedSetSettings({ available, preparation, canRetry, onRetry, disaggregatedSet, setDisaggregatedSet, recommendation, capacity, capacityBasis = 'guide', perSlice, accelerator, guideCommit, workloadSummary, onApplyHistory, sweep = null, onSweepChange }) {
    const [targetRps, setTargetRps] = useState('');
    const [customKey, setCustomKey] = useState(false);
    const [profileKey, setProfileKey] = useState('');
    const guideDefault = recommendation?.guideDefault || { slices: 1, placementPolicy: { type: 'None' } };
    const selectedSlices = disaggregatedSet.slices ?? guideDefault.slices ?? 1;
    const policy = disaggregatedSet.placementPolicy || guideDefault.placementPolicy || { type: 'None' };
    const exclusive = policy.type !== 'None';
    const maxSlices = maxFeasibleSlices(capacity, policy);
    const shape = perSlice ? { ...perSlice, accelerator } : null;
    const profiles = shape ? sliceEvidenceProfiles((recommendation?.history || []).filter(entry => sliceHistoryMatches(entry, shape))) : [];
    const evidenceKey = profiles.some(item => item.key === profileKey) ? profileKey : profiles[0]?.key;
    const advice = shape
        ? sliceRecommendation(recommendation?.history || [], shape, { targetRps, maxSlices, evidenceKey })
        : { status: 'no-evidence', matched: [] };
    const measuredCounts = [...new Set(advice.matched.filter(entry => entry.evidenceKey === evidenceKey && typeof entry.maximumStableQps === 'number').map(entry => entry.slices))].sort((a, b) => a - b);
    const sweepMax = Math.min(8, Math.max(1, maxSlices ?? 8));
    const sweepFrom = sweep?.counts?.length ? Math.min(...sweep.counts) : 1;
    const sweepTo = sweep?.counts?.length ? Math.max(...sweep.counts) : sweepFrom;
    const countRange = (from, to) => Array.from({ length: Math.max(0, to - from + 1) }, (_, index) => from + index);
    const setSweepRange = (from, to) => onSweepChange?.(current => ({ ...current, counts: countRange(from, to) }));
    const toggleSweep = enabled => onSweepChange?.({ enabled, counts: enabled ? countRange(1, Math.min(sweepMax, 4)) : [] });
    const keys = capacity?.topologyKeys || [];
    const keyInfo = keys.find(item => item.key === policy.topology);
    const suggestedPolicy = recommendation?.placementPolicy?.type === 'ExclusiveSlice' ? recommendation.placementPolicy : null;
    const acceleratorResources = capacity?.acceleratorResources || [];
    const draUnmodeled = (capacity?.unmodeled || []).includes('DRA');
    const domainFree = resources => acceleratorResources.length
        ? `${formatAmount('', acceleratorResources.reduce((sum, resource) => sum + (resources?.[resource] || 0), 0))} free`
        : `${formatAmount('cpu', resources?.cpu || 0)} CPU · ${formatAmount('memory', resources?.memory || 0)} free`;
    const perSliceAccelerators = perSlice ? perSlice.prefillReplicas * perSlice.prefillTp + perSlice.decodeReplicas * perSlice.decodeTp : null;
    const sliceAccelerators = acceleratorResources.length
        ? acceleratorResources.reduce((sum, resource) => sum + (capacity.sliceRequests?.[resource] || 0), 0)
        : perSliceAccelerators;
    const update = changes => setDisaggregatedSet(current => {
        const next = { ...current, ...changes };
        for (const [key, value] of Object.entries(changes)) if (value === undefined) delete next[key];
        return next;
    });
    const setSlices = value => update({ slices: Number.isSafeInteger(value) && value >= 1 ? value : undefined });
    const setPlacement = type => {
        setCustomKey(false);
        if (type === 'default') return update({ placementPolicy: undefined });
        if (type === 'None') return update({ placementPolicy: { type } });
        return update({ placementPolicy: { type, topology: (exclusive && policy.topology) || suggestedPolicy?.topology || keys[0]?.key || '' } });
    };
    const status = !available && (preparation.status === 'checking' ? 'Checking Guide Slice support...' : preparation.status === 'ready' ? 'This Guide renders no DisaggregatedSet.' : 'Slice support is not confirmed for this source.');
    const capacityHint = capacity
        ? `${policyLabel(policy)} · ${capacityBasis === 'plan' ? 'generated roles' : 'Guide default roles'}`
        : recommendation?.reasons?.[0] || 'Needs cluster inventory';
    const keyUnknown = exclusive && policy.topology && !keyInfo;
    const sliceShape = perSlice ? `${perSlice.prefillReplicas}P×TP${perSlice.prefillTp} + ${perSlice.decodeReplicas}D×TP${perSlice.decodeTp}` : null;
    const hasEvidence = advice.matched.some(entry => typeof entry.maximumStableQps === 'number');
    const sliderMax = Math.min(16, Math.max(maxSlices ?? 8, selectedSlices, guideDefault.slices || 1, 2));

    return <section data-slice-configuration className="mt-4 overflow-hidden rounded-xl border border-theme-border">
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-theme-border px-4 py-3">
            <h3 className="text-sm font-semibold text-theme-text">Slice Configuration</h3>
            <span className="flex flex-wrap items-center gap-2">
                {available && <Badge tone="brand" size="xs">DisaggregatedSet</Badge>}
                {guideCommit && <Badge tone="neutral" size="xs" title={guideCommit}>{`Guide ${guideCommit.slice(0, 7)}`}</Badge>}
                {canRetry && <RefreshButton label="Recheck Slice support" refreshing={preparation.status === 'checking'} disabled={preparation.status === 'checking'} onClick={onRetry} />}
            </span>
        </header>
        {(preparation.status === 'failed' || status) && <div className="px-4 pt-3">{preparation.status === 'failed' ? <FormError message={preparation.error} /> : <p role="status" className="text-xs text-theme-muted">{status}</p>}</div>}
        <fieldset disabled={!available} className="min-w-0 border-0 p-0 disabled:opacity-50">
            <div className="grid divide-y divide-theme-border border-b border-theme-border bg-slate-50 sm:grid-cols-3 sm:divide-x sm:divide-y-0 dark:bg-slate-900/40">
                <SliceMetric label="Max feasible" value={maxSlices == null ? '—' : `${maxSlices}${policy.type === 'None' && capacity?.maxSlicesCapped ? '+' : ''}`} hint={capacityHint} tone={maxSlices != null && selectedSlices > maxSlices ? 'warning' : 'neutral'} />
                <SliceMetric label="Recommended" value={advice.status === 'verified' ? advice.entry.slices : '—'} tone={advice.status === 'verified' ? 'success' : 'neutral'} hint={hasEvidence ? SLICE_ADVICE[advice.status]?.(advice.entry || advice.matched) : 'No Evaluation data yet'}>
                    {advice.status === 'verified' && advice.entry.slices !== selectedSlices && <Button size="xs" variant="link" onClick={() => setSlices(advice.entry.slices)}>{`Use ${advice.entry.slices}`}</Button>}
                </SliceMetric>
                <SliceMetric label="Selected" value={`${selectedSlices} Slice${selectedSlices === 1 ? '' : 's'}`} hint={[sliceAccelerators != null ? `${sliceAccelerators * selectedSlices} accelerators` : null, capacity ? `${capacity.podsPerSlice * selectedSlices} Pods` : null].filter(Boolean).join(' · ')} />
            </div>
            {draUnmodeled && <p role="note" className="border-b border-theme-border px-4 py-2 text-xs text-amber-600 dark:text-amber-300">Accelerators are requested through DRA claims, which this estimate does not count; ceilings and domain fit reflect CPU, memory and Pods only.</p>}

            <div className="divide-y divide-theme-border px-4">
                <SliceRow label="Slices">
                    <div data-configuration-field="disaggregatedSet.slices" className="flex flex-wrap items-center gap-3">
                        <SliceStepper value={selectedSlices} max={sliderMax} limit={maxSlices} onChange={setSlices} />
                        <span className="text-sm text-theme-muted">{`Slice${selectedSlices === 1 ? '' : 's'}`}</span>
                    </div>
                    {sliceShape && <p className="mt-1 text-xs text-theme-muted">{`1 Slice = ${sliceShape}${sliceAccelerators != null ? ` · ${sliceAccelerators} accelerators` : ''}`}</p>}
                    {maxSlices != null && selectedSlices > maxSlices && <p role="alert" className="mt-2 text-xs text-amber-600 dark:text-amber-300">{`${selectedSlices} Slices exceed the estimated maximum of ${maxSlices}; some Pods may stay Pending until resources free up.`}</p>}
                </SliceRow>

                <SliceRow label="Placement">
                    <div data-configuration-field="disaggregatedSet.placementPolicy" className="flex flex-wrap items-center gap-2">
                        <ToggleGroup size="xs" value={disaggregatedSet.placementPolicy ? policy.type : 'default'} onChange={setPlacement} options={[
                            { value: 'default', label: `Default (${guideDefault.placementPolicy?.type || 'None'})` },
                            ...['None', 'ExclusiveSlice', 'ExclusiveTopology'].map(type => {
                                const ceiling = type === 'None' ? capacity?.maxSlices?.None : maxFeasibleSlices(capacity, { type, topology: (exclusive && policy.topology) || suggestedPolicy?.topology || keys[0]?.key });
                                return { value: type, label: ceiling == null ? type : `${type} · ${ceiling}` };
                            }),
                        ]} />
                        {suggestedPolicy && JSON.stringify(suggestedPolicy) !== JSON.stringify(policy) && <Button size="xs" variant="link" onClick={() => { setCustomKey(false); update({ placementPolicy: suggestedPolicy }); }}>{`Suggested: ExclusiveSlice on ${suggestedPolicy.topology}`}</Button>}
                    </div>
                    {exclusive && <div className="mt-3 max-w-xl">
                        <ConfigurationField field="disaggregatedSet.placementPolicy.topology">
                            <select aria-label="Topology key" className={cn(inputClass, 'mt-0')} value={customKey || keyUnknown ? '__custom__' : policy.topology || ''} onChange={event => { const custom = event.target.value === '__custom__'; setCustomKey(custom); if (!custom) update({ placementPolicy: { type: policy.type, topology: event.target.value } }); }}>
                                {!keys.length && <option value="">No keys discovered</option>}
                                {keys.map(item => <option key={item.key} value={item.key}>{`${item.key} (${item.feasibleDomains}/${item.domainCount} domains fit${item.wellKnown ? '' : ', custom'})`}</option>)}
                                <option value="__custom__">Other key…</option>
                            </select>
                            {(customKey || keyUnknown) && <input aria-label="spec.placementPolicy.topology" className={inputClass} value={policy.topology || ''} placeholder="example.com/rack" onChange={event => update({ placementPolicy: { type: policy.type, topology: event.target.value } })} />}
                        </ConfigurationField>
                    </div>}
                    {keyInfo && <div data-topology-domains className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                        <Badge tone={keyInfo.wellKnown ? 'success' : 'warning'} size="xs" title={keyInfo.wellKnown ? undefined : 'Lens cannot verify that a custom label reflects physical topology'}>{keyInfo.wellKnown ? 'Well-known' : 'Custom label'}</Badge>
                        <span className="text-theme-muted">{`${keyInfo.labeledNodes}/${capacity.schedulableNodes} nodes labeled`}</span>
                        {keyInfo.domainDetails.map(domain => {
                            const blocked = policy.type === 'ExclusiveTopology' && domain.occupied;
                            return <span key={domain.value} className={cn('rounded-md border px-2 py-0.5', domain.fitsSlice && !blocked ? 'border-emerald-500/50 text-theme-text' : 'border-theme-border text-theme-muted')}>
                                {`${domain.value} · ${domain.nodeCount}n · ${domainFree(domain.freeResources)}${blocked ? ' · In use' : domain.fitsSlice ? ' · Fits a Slice' : ' · Too small'}`}
                            </span>;
                        })}
                    </div>}
                    {keyUnknown && <p role="alert" className="mt-2 text-xs text-amber-600 dark:text-amber-300">{capacity ? 'Key not discovered on schedulable nodes; ceiling unknown.' : 'Cluster inventory unavailable; key not validated.'}</p>}
                </SliceRow>

                <SliceRow label="EPP Topology Affinity">
                    <div data-configuration-field="disaggregatedSet.sliceRouting" title="Scorer favors same-Slice endpoints. Filter keeps same-Slice candidates when available; missing peer topology or no match leaves all candidates eligible.">
                        <ToggleGroup showSelectionIndicator value={disaggregatedSet.sliceRouting === 'filter' ? 'filter' : 'prefer'} onChange={value => update({ sliceRouting: value })} options={[
                            { value: 'prefer', label: 'Scorer' },
                            { value: 'filter', label: 'Filter' },
                        ]} />
                    </div>
                </SliceRow>

                {hasEvidence && <SliceRow label="Recommendation">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="text-theme-muted">Fewest Slices that sustained</span>
                        <input aria-label="Target load" type="number" min="0" step="any" className={cn(inputClass, 'mt-0 w-20')} value={targetRps} placeholder="req/s" onChange={event => setTargetRps(event.target.value)} />
                        <span className="text-theme-muted">req/s within SLO</span>
                        {profiles.length > 0 && <select aria-label="Evidence workload and SLO" className={cn(inputClass, 'mt-0 w-auto max-w-sm')} value={evidenceKey} onChange={event => setProfileKey(event.target.value)}>
                            {profiles.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
                        </select>}
                    </div>
                </SliceRow>}

                {sweep && <SliceRow label="Slice sweep">
                    <label className="flex items-center gap-2 text-xs text-theme-text"><input type="checkbox" aria-label="Enable Slice Sweep" checked={sweep.enabled} onChange={event => toggleSweep(event.target.checked)} />Benchmark several Slice counts in this Evaluation</label>
                    {sweep.enabled && <div data-slice-sweep className="mt-3 space-y-3">
                        {sweepMax < 2 ? <p role="alert" className="text-xs text-amber-600 dark:text-amber-300">Only one Slice fits the current free resources; a sweep needs at least two Slice counts.</p> : <SliceSpanRange from={sweepFrom} to={Math.max(sweepTo, sweepFrom + 1)} max={sweepMax} onChange={setSweepRange} />}
                        <div className="flex flex-wrap gap-1.5">
                            {sweep.counts.map(count => <span key={count} className="rounded-md border border-emerald-500/50 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-theme-text">
                                {[`${count} Slice${count === 1 ? '' : 's'}`, perSliceAccelerators != null ? `${perSliceAccelerators * count} accelerators` : null, measuredCounts.includes(count) ? 'measured before' : null].filter(Boolean).join(' · ')}
                            </span>)}
                        </div>
                        <p className="text-[11px] text-theme-muted">{`${sweep.counts.length} configuration${sweep.counts.length === 1 ? '' : 's'}, deployed and benchmarked one after another.`}</p>
                    </div>}
                </SliceRow>}
            </div>

            {(recommendation?.history || []).length > 0 && <details className="border-t border-theme-border px-4 py-3 text-[11px]">
                <summary className="cursor-pointer text-xs text-theme-muted">{`Evaluation evidence (${recommendation.history.length})`}</summary>
                <div data-history-recommendations className="mt-2 overflow-x-auto">
                    <table className="w-full text-left">
                        <thead><tr>{['Date', 'Slices', 'P×TP / D×TP', 'Accel.', 'Workload · SLO', 'SLO req/s', 'tok/s', 'Match', ''].map(label => <th key={label} className="p-1 font-medium text-theme-muted">{label}</th>)}</tr></thead>
                        <tbody>
                            {recommendation.history.map((entry, index) => {
                                const matches = advice.matched.includes(entry);
                                return <tr key={entry.caseId || index} className={cn('border-t border-theme-border', advice.entry === entry && 'bg-emerald-500/5')}>
                                    <td className="p-1">{entry.finishedAt ? String(entry.finishedAt).slice(0, 10) : '—'}</td>
                                    <td className="p-1" title={entry.placementPolicy ? policyLabel(entry.placementPolicy) : undefined}>{entry.slices ?? '—'}</td>
                                    <td className="p-1 font-mono">{`${entry.prefillReplicas ?? '—'}×${entry.prefillTensorParallelSize ?? '—'} / ${entry.decodeReplicas ?? '—'}×${entry.decodeTensorParallelSize ?? '—'}`}</td>
                                    <td className="p-1">{entry.accelerators ?? '—'}</td>
                                    <td className="min-w-40 p-1">{entry.workloadLabel ? `${entry.workloadLabel} · ${sloTargetsLabel(entry.slaTargets)}` : '—'}</td>
                                    <td className="p-1">{entry.maximumStableQps ?? '—'}</td>
                                    <td className="p-1">{entry.throughputTps ?? '—'}</td>
                                    <td className="p-1"><Badge tone={matches ? 'success' : 'neutral'} size="xs">{matches ? 'Same shape' : 'Reference'}</Badge></td>
                                    <td className="p-1 text-right"><Button size="xs" variant="outline" onClick={() => onApplyHistory?.(entry)}>Apply</Button></td>
                                </tr>;
                            })}
                        </tbody>
                    </table>
                </div>
            </details>}
            {workloadSummary && <p className="border-t border-theme-border px-4 py-2 text-[11px] text-theme-muted">{`Generated manifest: ${workloadSummary.podCount} Pods in total.`}</p>}
        </fieldset>
    </section>;
}

export default function OptimizationConfiguration({ onNavigate, onCancel, onPublished, sharedContext, initialGuide, initialArtifact, initialOptimizationSelection, editorResources, onBusyChange, singleConfiguration = false, deployOnPublish = false, embedded = false }) {
    const hardwareProfiles = useHardwareProfiles(getHardwareProfiles);
    const [sourceCapabilities, setSourceCapabilities] = useState(null);
    const [sourcePreparation, setSourcePreparation] = useState({ status: 'idle', error: '' });
    const [sourceRetry, setSourceRetry] = useState(0);
    const [recommendation, setRecommendation] = useState(null);
    const [modelMarketDraft] = useState(() => {
        if (embedded) return null;
        try {
            const draft = JSON.parse(sessionStorage.getItem(MODEL_MARKET_DRAFT_KEY) || 'null');
            sessionStorage.removeItem(MODEL_MARKET_DRAFT_KEY);
            return draft;
        } catch {
            sessionStorage.removeItem(MODEL_MARKET_DRAFT_KEY);
            return null;
        }
    });
    const [clusters, setClusters] = useState([]);
    const [clustersLoading, setClustersLoading] = useState(true);
    const [clusterSessionLoading, setClusterSessionLoading] = useState(false);
    const [clusterError, setClusterError] = useState('');
    const [clusterReloadToken, setClusterReloadToken] = useState(0);
    const [selectedClusterId, setSelectedClusterId] = useState(
        () => sharedContext?.cluster?.id || sessionStorage.getItem('prism_cluster_server_id') || '',
    );
    const [localConnectedCluster, setConnectedCluster] = useState(null);
    const sharedCluster = sharedContext?.cluster;
    const connectedCluster = useMemo(() => sharedCluster ? (sharedCluster.session_id ? {
        sessionId: sharedCluster.session_id, serverId: sharedCluster.id,
        name: sharedCluster.name, vllmImage: sharedCluster.vllmImage || null,
        transport: sharedCluster.transport,
    } : null) : localConnectedCluster, [sharedCluster, localConnectedCluster]);
    const [localClusterHardware, setClusterHardware] = useState(null);
    const clusterHardware = sharedContext?.clusterHardware ?? localClusterHardware;
    const [resourceBasis, setResourceBasis] = useState(initialArtifact?.deployable_configuration?.content?.runtime?.resourceBasis || 'available');
    const budget = recommendationBudget(clusterHardware, resourceBasis);
    const [selectedOptimizations, setOptimizationSelection] = useState(initialOptimizationSelection || ['full']);
    const optimizationSelection = deployOnPublish ? ['full'] : selectedOptimizations;
    const [clusterHardwareLoading, setClusterHardwareLoading] = useState(false);

    // Shared model context.
    const [localModel, setModel] = useState('Qwen/Qwen3-0.6B');
    const model = sharedContext?.model ?? localModel;
    const modelSource = 'auto-cache';
    const [localModelPath, setModelPath] = useState('/mnt/data/huggingface-cache');
    const modelPath = sharedContext?.modelPath ?? localModelPath;
    const [localDeploymentName, setDeploymentName] = useState(() => defaultDeploymentName(model));
    const deploymentName = sharedContext?.deploymentName ?? localDeploymentName;
    // "auto-cache" no longer accepts a free-typed path: it must come from a
    // registered Model Cache storage volume so the model's presence there can
    // actually be verified before allowing Generate/Deploy. Model Cache
    // serving Pods mount the volume inline (hostPath or NFS) from
    // `runtime.storageVolumeId`; `local-disk` volumes also patch their raw
    // hostPath into the previewed Guide manifest.
    const [localModelCacheVolumeId, setModelCacheVolumeId] = useState('');
    const modelCacheVolumeId = sharedContext?.storageVolumeId ?? localModelCacheVolumeId;
    const [modelCacheVolumes, setModelCacheVolumes] = useState([]);
    const [modelCacheVolumesLoading, setModelCacheVolumesLoading] = useState(false);
    const [modelCacheVolumesError, setModelCacheVolumesError] = useState('');
    const [modelCacheEntries, setModelCacheEntries] = useState([]);
    const [modelCacheEntriesLoading, setModelCacheEntriesLoading] = useState(false);
    const [modelCacheEntriesError, setModelCacheEntriesError] = useState('');

    // Guide-based state.
    const [catalog, setCatalog] = useState(null);
    const [catalogLoading, setCatalogLoading] = useState(true);
    const [catalogError, setCatalogError] = useState('');
    const [selection, setSelection] = useState({ guide: '', accelerator: '', modelServer: '' });
    const [guideSourceMode, setGuideSourceMode] = useState('official');
    const [localGuidePath, setLocalGuidePath] = useState('');
    const [remoteGuideRepository, setRemoteGuideRepository] = useState('llm-d/llm-d');
    const [remoteGuideRef, setRemoteGuideRef] = useState('main');
    const [remoteGuidePath, setRemoteGuidePath] = useState('');
    const editorRef = useRef(null);
    const generatedYamlEndRef = useRef(null);
    const [validationSubmitted, setValidationSubmitted] = useState(false);
    const [serverFieldErrors, setServerFieldErrors] = useState([]);
    const [replicaVariants, setReplicaVariants] = useState(() => String(sharedContext?.replicas || 1));
    const [tensorParallelVariants, setTensorParallelVariants] = useState(() => String(sharedContext?.tensorParallelSize || 1));
    const [pdSweep, setPdSweep] = useState(() => topologySweepFromConfiguration({
        prefillReplicaCount: sharedContext?.prefillReplicas || 1,
        prefillTpCount: sharedContext?.prefillTensorParallelSize || 1,
        replicaCount: sharedContext?.replicas || 1,
        tpCount: sharedContext?.tensorParallelSize || 1,
    }));
    const isPd = selection.guide === 'pd-disaggregation';
    const pdSweepResult = useMemo(() => analyzeConfigurationSweep(pdSweep, singleConfiguration ? 1 : MAX_EVALUATION_CONFIGURATIONS), [pdSweep, singleConfiguration]);
    const firstPdTopology = pdSweepResult.variants[0] || {};
    const replicas = isPd ? (firstPdTopology.replicaCount || 1) : Number(replicaVariants.split(',')[0]);
    const tensorParallelSize = isPd ? (firstPdTopology.tpCount || 1) : Number(tensorParallelVariants.split(',')[0]);
    const prefillReplicas = (firstPdTopology.prefillReplicaCount || 1);
    const prefillTensorParallelSize = (firstPdTopology.prefillTpCount || 1);
    const setReplicas = value => setReplicaVariants(String(value));
    const setTensorParallelSize = value => setTensorParallelVariants(String(value));
    const [guideVariant, setGuideVariant] = useState('vllm');
    const explicitGuideVariant = useRef(initialArtifact?.deployable_configuration?.provider_ref || null);
    const [customRows, setCustomRows] = useState([]);
    const [guideSettings, setGuideSettings] = useState({});
    const [guideComposition, setGuideComposition] = useState(() => {
        const saved = initialArtifact?.deployable_configuration?.content?.guideComposition || {};
        return {
            precisePrefixRouting: Boolean(saved.precisePrefixRouting),
            nativeCpuCacheEnabled: saved.nativeCpuCacheGiB != null,
            nativeCpuCacheGiB: saved.nativeCpuCacheGiB != null ? String(saved.nativeCpuCacheGiB) : '16',
        };
    });
    const [disaggregatedSet, setDisaggregatedSet] = useState({});
    const [sliceSweep, setSliceSweep] = useState({ enabled: false, counts: [] });
    const [preparedSourceCommit, setPreparedSourceCommit] = useState(null);
    const [placementReplicas, setPlacementReplicas] = useState(() => initialArtifact?.deployable_configuration?.provenance?.placement?.replicas || 'prefer-same-node');
    const [placementNodeLabel, setPlacementNodeLabel] = useState(() => {
        const label = initialArtifact?.deployable_configuration?.provenance?.placement?.nodeLabel;
        return label ? JSON.stringify(label) : '';
    });
    const [nodeLabels, setNodeLabels] = useState([]);
    const [nodeLabelError, setNodeLabelError] = useState('');
    const customParametersText = JSON.stringify(customRows);
    const [maxModelLen, setMaxModelLen] = useState(() => sharedContext?.maxModelLen ?? '');
    const [maxNumSeqs, setMaxNumSeqs] = useState('');
    const [gpuMemoryUtilization, setGpuMemoryUtilization] = useState('');
    const [blockSize, setBlockSize] = useState('');
    const [maxNumBatchedTokens, setMaxNumBatchedTokens] = useState('');
    const [pendingIntent] = useState(() => {
        try {
            return JSON.parse(sessionStorage.getItem(INTENT_KEY) || 'null');
        } catch {
            return null;
        }
    });
    const [localImageMode, setImageMode] = useState(() => sharedContext?.imageMode || 'use-upstream-image');
    const imageMode = localImageMode;
    const initialArtifactImage = initialArtifact?.deployable_configuration?.content?.runtime?.image || '';
    const initialArtifactClusterId = initialArtifact?.deployable_configuration?.provenance?.cluster_ref?.id || '';
    const initialIntentImage = (!embedded && (pendingIntent?.runtime?.image || pendingIntent?.runtime?.build_image_name)) || '';
    const [localImage, setImage] = useState(() => initialArtifactImage || initialIntentImage || sharedContext?.image || DEFAULT_RUNTIME_IMAGE);
    const [imageTouched, setImageTouched] = useState(() => Boolean(
        initialArtifactImage
        || (initialIntentImage && (pendingIntent?.runtime?.image_override ?? true))
        || (embedded && sharedContext?.imageTouched),
    ));
    const selectedClusterRecord = clusters.find((item) => item.id === selectedClusterId) || null;
    const clusterVllmImage = (connectedCluster?.serverId === selectedClusterId ? connectedCluster?.vllmImage : null)
        || (sharedCluster?.id === selectedClusterId ? sharedCluster?.vllmImage : null)
        || selectedClusterRecord?.vllmImage
        || null;
    const hardwareVariant = acceleratorVariantForHardware(clusterHardware);
    const effectiveDefaultImage = clusterVllmImage
        || (hardwareVariant ? DEFAULT_RUNTIME_IMAGES[hardwareVariant] || '' : '')
        || DEFAULT_RUNTIME_IMAGES[selection.accelerator]
        || DEFAULT_RUNTIME_IMAGE;
    const image = imageTouched ? localImage : (localImage || sharedContext?.image || effectiveDefaultImage);
    const runtimeImageOverride = Boolean(imageTouched && image.trim() && image.trim() !== effectiveDefaultImage);
    const [localBuildSourceUrl, setBuildSourceUrl] = useState('');
    const buildSourceUrl = sharedContext?.buildSourceUrl ?? localBuildSourceUrl;
    const [planning, setPlanning] = useState(false);
    const [planResult, setPlanResult] = useState(null);
    const [editedManifest, setEditedManifest] = useState(null);
    useEffect(() => {
        if (!embedded || !planResult) return undefined;
        const frame = window.requestAnimationFrame(() => {
            generatedYamlEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
        });
        return () => window.cancelAnimationFrame(frame);
    }, [embedded, planResult]);
    const [planError, setPlanError] = useState('');
    const [uploadingConfiguration, setUploadingConfiguration] = useState(false);
    const [uploadError, setUploadError] = useState('');

    // AIC state.
    const [aicBackend] = useState('vllm');
    const [aicLoading, setAicLoading] = useState(false);
    const [aicError, setAicError] = useState('');
    const [aicCandidates, setAicCandidates] = useState(null);
    const [pdRecommendation, setPdRecommendation] = useState(false);
    const [publishing, setPublishing] = useState(false);
    const [publishError, setPublishError] = useState('');
    const [estimateState, setEstimateState] = useState(() => ({
        selection: initialArtifact?.deployable_configuration?.content?.estimateSelection || { tools: ['blis'], runtime_profiles: {} },
        configuration: initialArtifact?.deployable_configuration?.content?.estimateConfiguration || null,
        error: '',
    }));
    const [planInSession] = useState(() => createPlanningSession(planGuideDeployment));
    const [progress, setProgress] = useState('');
    const [elapsedSeconds, setElapsedSeconds] = useState(0);
    const operationBusy = planning || publishing || uploadingConfiguration;
    useEffect(() => {
        onBusyChange?.(operationBusy);
        return () => onBusyChange?.(false);
    }, [operationBusy, onBusyChange]);
    useEffect(() => {
        if (!operationBusy) return undefined;
        const started = Date.now();
        setElapsedSeconds(0);
        const timer = window.setInterval(() => setElapsedSeconds(Math.floor((Date.now() - started) / 1000)), 1000);
        return () => window.clearInterval(timer);
    }, [operationBusy]);
    const [initialTarget] = useState(() => ({
        guide: initialGuide || pendingIntent?.workloads?.[0]?.guide,
        variant: initialArtifact?.deployable_configuration?.content?.guideVariant || initialArtifact?.deployable_configuration?.content?.guide_variant,
        modelServer: sharedContext?.modelServer || pendingIntent?.runtime?.model_server,
    }));
    const [baselineTypes, setBaselineTypes] = useState(
        () => pendingIntent?.baseline_types || (pendingIntent?.baseline_type ? [pendingIntent.baseline_type] : []),
    );
    const returnFromConfiguration = () => {
        if (onCancel) onCancel();
        else onNavigate(pendingIntent?.return_target || 'optimization-evaluate');
    };

    useEffect(() => {
        if (sharedContext?.cluster?.id) setSelectedClusterId(sharedContext.cluster.id);
        setPlanResult(null);
    }, [sharedContext?.cluster?.id, model, modelSource, modelPath, modelCacheVolumeId, imageMode, image, buildSourceUrl, deploymentName]);

    useEffect(() => {
        const content = initialArtifact?.deployable_configuration?.content;
        if (!content) return;
        const placement = initialArtifact.deployable_configuration.provenance?.placement;
        setPlacementReplicas(placement?.replicas || 'prefer-same-node');
        setPlacementNodeLabel(placement?.nodeLabel ? JSON.stringify(placement.nodeLabel) : '');
        const editorSource = initialArtifact.deployable_configuration.provenance?.editor_source;
        if (editorSource) {
            setGuideSourceMode(editorSource.guideSourceMode || 'official');
            setLocalGuidePath(editorSource.localGuidePath || '');
            setRemoteGuideRepository(editorSource.remoteGuideRepository || '');
            setRemoteGuideRef(editorSource.remoteGuideRef || 'main');
            setRemoteGuidePath(editorSource.remoteGuidePath || '');
        }
        const decode = content.decode || content.serving || {};
        const prefill = content.prefill || {};
        const replicas = decode.replicaCount ?? decode.replicas ?? 1;
        const tp = decode.tensorParallelSize ?? decode.tensor_parallel_size ?? 1;
        const prefillReplicas = prefill.replicaCount ?? prefill.replicas ?? 1;
        const prefillTp = prefill.tensorParallelSize ?? prefill.tensor_parallel_size ?? 1;
        setReplicaVariants(String(replicas));
        setTensorParallelVariants(String(tp));
        setPdSweep(topologySweepFromConfiguration({ replicaCount: replicas, tpCount: tp, prefillReplicaCount: prefillReplicas, prefillTpCount: prefillTp }));
        setGuideVariant(content.guideVariant || content.guide_variant || 'vllm');
        const values = configurationRuntimeValues(content);
        setMaxModelLen(values.maxModelLen);
        setMaxNumSeqs(values.maxNumSeqs);
        setGpuMemoryUtilization(values.gpuMemoryUtilization);
        setBlockSize(values.blockSize);
        setMaxNumBatchedTokens(values.maxNumBatchedTokens);
        setCustomRows(configurationCustomRows(content));
        setGuideSettings(content.guideSettings || {});
        const savedComp = content.guideComposition || {};
        setGuideComposition({
            precisePrefixRouting: Boolean(savedComp.precisePrefixRouting),
            nativeCpuCacheEnabled: savedComp.nativeCpuCacheGiB != null,
            nativeCpuCacheGiB: savedComp.nativeCpuCacheGiB != null ? String(savedComp.nativeCpuCacheGiB) : '16',
        });
        setDisaggregatedSet(content.disaggregatedSet || {});
        if (content.runtime?.image) {
            setImage(content.runtime.image);
            setImageTouched(true);
        }
    }, [initialArtifact]);

    useEffect(() => {
        if (placementReplicas !== 'same-node' || !selectedClusterId) return undefined;
        const controller = new AbortController();
        listDeploymentNodeLabels(selectedClusterId, controller.signal).then((items) => {
            setNodeLabels(items);
            setNodeLabelError('');
        }).catch((error) => {
            if (!controller.signal.aborted) { setNodeLabels([]); setNodeLabelError(error.message); }
        });
        return () => controller.abort();
    }, [placementReplicas, selectedClusterId]);

    useEffect(() => {
        if (!modelMarketDraft) return;
        const parsedReplicas = Number(modelMarketDraft.replicas);
        const parsedTp = Number(modelMarketDraft.tp);
        setModel(modelMarketDraft.model || 'Qwen/Qwen3-0.6B');
        setDeploymentName(modelMarketDraft.deployName || '');
        setModelPath('/mnt/data/huggingface-cache');
        setSelectedClusterId(modelMarketDraft.cluster || '');
        // Carry over the storage volume chosen on Model Market's one-click
        // deployment form -- the volumes list for this cluster hasn't loaded
        // yet, but the effect below re-selects it once fetched as long as it
        // still exists and is ready (same fallback logic as manual picking).
        if (modelMarketDraft.storageVolumeId) setModelCacheVolumeId(modelMarketDraft.storageVolumeId);
        if (Number.isInteger(parsedReplicas) && parsedReplicas > 0) {
            setReplicas(parsedReplicas);
            setReplicaVariants(String(parsedReplicas));
        }
        if (Number.isInteger(parsedTp) && parsedTp > 0) {
            setTensorParallelSize(parsedTp);
            setTensorParallelVariants(String(parsedTp));
        }
        setMaxModelLen(modelMarketDraft.model?.includes('deepseek') ? 8192 : 4096);
    }, [modelMarketDraft]);
    useEffect(() => {
        if (embedded) { setClustersLoading(false); return undefined; }
        let active = true;
        setClustersLoading(true);
        loadClusters()
            .then((payload) => {
                if (!active) return;
                const items = Array.isArray(payload?.items) ? payload.items : [];
                setClusters(items);
                setSelectedClusterId((current) => {
                    if (items.some((cluster) => cluster.id === current && cluster.ready)) return current;
                    return items.find((cluster) => cluster.ready)?.id || '';
                });
                setClusterError('');
            })
            .catch((error) => {
                if (!active) return;
                setClusters([]);
                setSelectedClusterId('');
                setConnectedCluster(null);
                persistClusterSession(null);
                setClusterError(error.message || 'Could not load created clusters');
            })
            .finally(() => active && setClustersLoading(false));
        return () => { active = false; };
    }, [clusterReloadToken, embedded]);

    useEffect(() => {
        if (embedded) return undefined;
        if (!selectedClusterId) {
            setConnectedCluster(null);
            setClusterHardware(null);
            persistClusterSession(null);
            return undefined;
        }
        let active = true;
        setConnectedCluster(null);
        setClusterHardware(null);
        setClusterSessionLoading(true);
        setClusterHardwareLoading(true);
        setClusterError('');
        const controller = new AbortController();
        loadClusterOverviewWithHardware(selectedClusterId, { signal: controller.signal })
            .then((overview) => active && setClusterHardware(overview?.kubernetes?.hardware ? { ...overview.kubernetes.hardware, nodeSummaries: overview.kubernetes.nodes || [] } : null))
            .catch(() => active && setClusterHardware(null))
            .finally(() => active && setClusterHardwareLoading(false));
        resolveClusterSession(selectedClusterId)
            .then((cluster) => {
                if (!active) return;
                persistClusterSession(cluster);
                setConnectedCluster(cluster);
            })
            .catch((error) => {
                if (!active) return;
                controller.abort();
                persistClusterSession(null);
                setClusterHardware(null);
                setClusterHardwareLoading(false);
                setClusterError(error.message || 'Could not activate the selected cluster');
            })
            .finally(() => {
                if (!active) return;
                setClusterSessionLoading(false);
            });
        return () => { active = false; controller.abort(); };
    }, [selectedClusterId, embedded]);

    // Model Cache storage volumes registered for the selected cluster --
    // "auto-cache" mode must pick one of these instead of typing a raw path,
    // so the model's actual presence can be verified (see effect below).
    // Serving Pods mount the volume inline from `storageVolumeId`; the picker
    // below only derives the hostPath for `local-disk` volumes.
    useEffect(() => {
        if (embedded) return undefined;
        if (modelSource !== 'auto-cache' || !selectedClusterId) {
            setModelCacheVolumes([]);
            setModelCacheVolumesError('');
            return undefined;
        }
        let active = true;
        setModelCacheVolumesLoading(true);
        setModelCacheVolumesError('');
        // Fetch every status (not just "ready") so the picker can show
        // non-ready volumes as visible-but-unselectable instead of hiding
        // them entirely.
        listStorageVolumes({ clusterId: selectedClusterId, purpose: 'model-cache' })
            .then((items) => {
                if (!active) return;
                setModelCacheVolumes(items);
                setModelCacheVolumeId((current) => {
                    if (items.some((item) => item.id === current && item.status === 'ready')) return current;
                    return items.find((item) => item.status === 'ready')?.id || '';
                });
            })
            .catch((error) => {
                if (!active) return;
                setModelCacheVolumes([]);
                setModelCacheVolumesError(error.message || 'Could not load Model Cache storage volumes');
            })
            .finally(() => active && setModelCacheVolumesLoading(false));
        return () => { active = false; };
    }, [modelSource, selectedClusterId, embedded]);

    // Derive the hostPath (local-disk) from the selected Model Cache volume --
    // sent as `modelPath`/`mountPath` exactly as before, just no longer
    // hand-typed by the user. Other volume kinds have no hostPath; serving
    // Pods mount them inline via `storageVolumeId` (planningRequest and
    // candidateConfig.runtime below).
    useEffect(() => {
        if (modelSource !== 'auto-cache') return;
        const volume = modelCacheVolumes.find((item) => item.id === modelCacheVolumeId);
        setModelPath(volume?.localDisk?.hostPath || '');
    }, [modelSource, modelCacheVolumeId, modelCacheVolumes]);


    // Verify the requested model is actually downloaded (status "ready") onto
    // the selected storage volume -- if not, the volume cannot be used to
    // complete this configuration until an admin downloads it via the Model
    // Cache page (see generation and publishing validation below).
    useEffect(() => {
        if (embedded) return undefined;
        if (modelSource !== 'auto-cache' || !modelCacheVolumeId) {
            setModelCacheEntries([]);
            setModelCacheEntriesError('');
            return undefined;
        }
        let active = true;
        setModelCacheEntriesLoading(true);
        setModelCacheEntriesError('');
        listModelCacheEntries({ clusterId: selectedClusterId, storageVolumeId: modelCacheVolumeId })
            .then((items) => {
                if (!active) return;
                setModelCacheEntries(items);
            })
            .catch((error) => {
                if (!active) return;
                setModelCacheEntries([]);
                setModelCacheEntriesError(error.message || 'Could not check Model Cache entries for this storage volume');
            })
            .finally(() => active && setModelCacheEntriesLoading(false));
        return () => { active = false; };
    }, [modelSource, modelCacheVolumeId, selectedClusterId, embedded]);

    useEffect(() => {
        const requested = pendingIntent?.workloads?.[0];
        if (!requested || embedded) return;
        setModel(requested.model || 'Qwen/Qwen3-0.6B');
        setReplicas(requested.decode_replicas || requested.replicas || 1);
        setTensorParallelSize(requested.decode_tensor_parallel_size || requested.tensor_parallel_size || 1);
        setReplicaVariants(String(requested.decode_replicas || requested.replicas || 1));
        setTensorParallelVariants(String(requested.decode_tensor_parallel_size || requested.tensor_parallel_size || 1));
        setPdSweep(topologySweepFromConfiguration({ replicaCount: requested.decode_replicas || requested.replicas || 1,
            tpCount: requested.decode_tensor_parallel_size || requested.tensor_parallel_size || 1,
            prefillReplicaCount: requested.prefill_replicas || 1,
            prefillTpCount: requested.prefill_tensor_parallel_size || 1,
        }));
        setImageMode(pendingIntent?.runtime?.image_mode || 'use-upstream-image');
        const intentImage = pendingIntent?.runtime?.image || pendingIntent?.runtime?.build_image_name || '';
        if (intentImage) {
            setImage(intentImage);
            setImageTouched(Boolean(pendingIntent?.runtime?.image_override ?? true));
        }
        setBuildSourceUrl(pendingIntent?.runtime?.build_source_url || '');
        const requestedPath = pendingIntent?.runtime?.mount_path || requested.mount_path || '';
        setModelPath(requestedPath);
        setModelCacheVolumeId(pendingIntent?.runtime?.storage_volume_id || '');
        if (pendingIntent?.deployment_name) setDeploymentName(pendingIntent.deployment_name);
    }, [pendingIntent, embedded]);

    useEffect(() => {
        let active = true;
        setCatalogLoading(true);
        setCatalog(null);
        setCatalogError('');
        (editorResources ? Promise.resolve([editorResources.catalog, editorResources.capabilities]) : Promise.all([loadGuideCatalog({ clusterId: selectedClusterId }), loadConfigurationCapabilities()]))
            .then(([payload, capabilityPayload]) => {
                if (!active) return;
                const supported = new Map((capabilityPayload.providers || []).map((item) => [item.id, item]));
                const annotated = {
                    ...payload,
                    guides: (payload.guides || []).map((guide) => {
                        const deploymentCapability = supported.get(guide.id) || null;
                        const allowedAccelerators = new Set(deploymentCapability?.accelerators || []);
                        return {
                            ...guide,
                            deploymentCapability,
                            accelerators: deploymentCapability ? (guide.accelerators || [])
                                .filter((accelerator) => allowedAccelerators.has(accelerator.id))
                                .map((accelerator) => ({
                                    ...accelerator,
                                    modelServers: (accelerator.modelServers || []),
                                }))
                                .filter((accelerator) => accelerator.modelServers.length) : guide.accelerators,
                        };
                    }),
                };
                setCatalog(annotated);
                const requestedGuide = initialTarget.guide;
                const guide = annotated.guides.find((item) => item.id === requestedGuide && item.deploymentCapability)
                    || annotated.guides.find((item) => item.id === 'optimized-baseline' && item.deploymentCapability)
                    || annotated.guides.find((item) => item.deploymentCapability);
                const accelerator = guide?.accelerators?.[0];
                const modelServer = accelerator?.modelServers?.find((item) => item.id.toLowerCase() === String(initialTarget.modelServer).toLowerCase()) || accelerator?.modelServers?.[0];
                setSelection({
                    guide: guide?.id || '',
                    accelerator: accelerator?.id || '',
                    modelServer: initialTarget.modelServer?.toLowerCase() || modelServer?.id || '',
                });
                // Pick a variant valid for the selected cluster's accelerator, so
                // an NVIDIA cluster never keeps the Intel XPU `vllm`/`vllm-rdma`.
                const requestedVariant = initialTarget.variant;
                let defaultVariant = requestedVariant || '';
                const discoveredVariants = guideVariantOptions(accelerator?.modelServers, modelServer?.id).map(option => option.value);
                defaultVariant = requestedVariant && discoveredVariants.includes(requestedVariant)
                    ? requestedVariant : (discoveredVariants.includes('base') ? 'base' : discoveredVariants[0] || '');
                setGuideVariant(current => explicitGuideVariant.current === guide?.id && discoveredVariants.includes(current) ? current : defaultVariant);
                if (!pendingIntent?.baseline_types && !pendingIntent?.baseline_type) {
                    setBaselineTypes(guide?.id === 'precise-prefix-cache-routing' ? ['kubernetes-service'] : []);
                }
            })
            .catch((error) => active && setCatalogError(error.message || 'Could not load guide catalog'))
            .finally(() => active && setCatalogLoading(false));
        return () => { active = false; };
    }, [pendingIntent, initialTarget, editorResources, selectedClusterId]);

    // Evaluation/Benchmark runs need a fixed, comparable configuration: workload
    // autoscaling changes replica counts mid-run and would invalidate the numbers.
    const guides = (catalog?.guides || []).filter((guide) => guide.id !== 'workload-autoscaling' && !guide.id.startsWith('workload-autoscaling/'));
    const selectedGuide = guides.find((item) => item.id === selection.guide);
    const accelerators = useMemo(() => selectedGuide?.accelerators || [], [selectedGuide]);
    const selectedAccelerator = accelerators.find((item) => item.id === selection.accelerator);
    const modelServers = useMemo(() => selectedAccelerator?.modelServers || [], [selectedAccelerator]);
    const selectedModelServer = modelServers.find((item) => item.id === selection.modelServer);
    // Keep the Guide variant aligned with the selected cluster's hardware so a
    // GPU cluster never stays on the Intel XPU variant (and vice versa).
    useEffect(() => {
        const preferred = acceleratorVariantForHardware(clusterHardware);
        if (!preferred) return;
        const match = accelerators.find((item) => item.id === preferred);
        if (!match) return;
        if (selection.accelerator !== preferred) {
            setSelection((current) => ({
                ...current,
                accelerator: preferred,
                modelServer: current.modelServer || match.modelServers?.[0]?.id || '',
            }));
        }

    }, [clusterHardware, selection.accelerator, selection.guide, selection.modelServer, selectedGuide, accelerators, guideVariant, hardwareProfiles]);
    // Track explicit user/artifact edits so hardware discovery/polling never
    // overwrites them, while cluster switches reset to the new cluster's
    // `vllmImage` or hardware-profile default.
    const prevClusterIdRef = useRef(selectedClusterId);
    const seededClusterIdRef = useRef(
        initialArtifactImage
            ? (initialArtifactClusterId || selectedClusterId || '')
            : (!embedded && initialIntentImage)
                ? (pendingIntent?.cluster_id || selectedClusterId || '')
                : (embedded && sharedContext?.imageTouched)
                    ? (sharedContext?.cluster?.id || selectedClusterId || '')
                    : null,
    );
    useEffect(() => {
        const previousClusterId = prevClusterIdRef.current;
        if (previousClusterId !== selectedClusterId) {
            prevClusterIdRef.current = selectedClusterId;
            const seededClusterId = seededClusterIdRef.current;
            if (
                seededClusterId !== null
                && (
                    seededClusterId === selectedClusterId
                    || (previousClusterId === '' && seededClusterId === '')
                )
            ) {
                seededClusterIdRef.current = null;
                return;
            }
            seededClusterIdRef.current = null;
            setImageTouched(false);
            setImage(clusterVllmImage || '');
            return;
        }
        if (imageTouched) return;
        const nextDefault = clusterVllmImage
            || (hardwareVariant ? DEFAULT_RUNTIME_IMAGES[hardwareVariant] || '' : '')
            || (embedded ? sharedContext?.image || '' : '');
        if (!nextDefault) return;
        setImage((current) => (current === nextDefault ? current : nextDefault));
    }, [imageTouched, clusterVllmImage, hardwareVariant, hardwareProfiles, selectedClusterId, embedded, sharedContext?.image]);
    // Guide variants available for the selected cluster hardware. PD's variant
    // set depends on the accelerator (NVIDIA GPU: the vLLM infra-provider
    // overlay such as `base`; Intel XPU: `vllm` / `vllm-rdma`).
    const variantOptions = useMemo(() => guideVariantOptions(modelServers, selection.modelServer), [modelServers, selection.modelServer]);
    const guideVariants = variantOptions.map(option => option.value);
    const variantLabel = value => variantOptions.find(option => option.value === value)?.label || value;
    useEffect(() => {
        setGuideVariant(current => selectedGuideVariant(variantOptions, current, {
            preferRdma: explicitGuideVariant.current !== selection.guide && selection.guide === 'pd-disaggregation'
                && (catalog?.rdmaAccelerators || []).includes(selection.accelerator),
        }));
    }, [variantOptions, catalog, selection.guide, selection.accelerator]);
    const unavailableGuideVariants = useMemo(
        () => (selection.guide === 'pd-disaggregation'
            ? selectedGuide?.deploymentCapability?.unavailable_variants_by_accelerator?.[selection.accelerator] || []
            : []),
        [selection.guide, selectedGuide, selection.accelerator],
    );
    useEffect(() => { setOptimizationSelection(selection.guide === initialTarget.guide ? initialOptimizationSelection || ['full'] : ['full']); }, [selection.guide, initialTarget.guide, initialOptimizationSelection]);
    const effectiveBaselineTypes = baselineTypes.filter((baseline) => (
        baseline === 'direct-vllm'
        || (baseline === 'optimized-baseline' && ['pd-disaggregation', 'tiered-prefix-cache'].includes(selection.guide))
        || (baseline === 'kubernetes-service' && selection.guide === 'precise-prefix-cache-routing')
        || (baseline === 'router-neutral' && selection.guide === 'optimized-baseline' && Number(replicas) >= 2)
    ));
    const launchBaselineTypes = selection.guide === 'precise-prefix-cache-routing'
        ? ['kubernetes-service', ...effectiveBaselineTypes.filter((item) => item !== 'kubernetes-service')]
        : effectiveBaselineTypes;
    const liveModelAdvice = useMemo(
        () => estimateModelResources(
            model,
            budget,
        ),
        [model, budget],
    );
    const topologyInputs = isPd ? { guide: selection.guide, sweep: pdSweep, maxConfigurations: singleConfiguration ? 1 : MAX_EVALUATION_CONFIGURATIONS } : {
        guide: selection.guide,
        replicaVariants: singleConfiguration ? String(replicas) : replicaVariants,
        tensorParallelVariants: singleConfiguration ? String(tensorParallelSize) : tensorParallelVariants,
    };
    const supportsDisaggregatedSet = Boolean(sourceCapabilities?.disaggregatedSet || planResult?.workloadSummary?.disaggregatedSet || Object.keys(disaggregatedSet).length > 0);
    const canPrepareSource = guideSourceMode === 'official' && Boolean(selection.guide && selection.accelerator && selection.modelServer);
    // Accelerator totals in the topology fields are per Slice; a DisaggregatedSet multiplies them.
    const sweepAvailable = supportsDisaggregatedSet && !singleConfiguration && !deployOnPublish;
    const sweepCounts = sweepAvailable && sliceSweep.enabled ? sliceSweep.counts : [];
    const sliceMultiplier = supportsDisaggregatedSet ? (sweepCounts.length ? Math.max(...sweepCounts) : disaggregatedSet.slices ?? recommendation?.guideDefault?.slices ?? 1) : 1;
    const guideSourceSummary = guideSourceMode === 'local'
        ? localGuidePath.trim() || 'Local guide path not set'
        : guideSourceMode === 'remote'
            ? `${remoteGuideRepository.trim() || 'Repository not set'}@${remoteGuideRef.trim() || 'ref not set'} / ${remoteGuidePath.trim() || 'guide path not set'}`
            : `${catalog?.repository || 'llm-d/llm-d'}@${catalog?.ref || 'main'} / guides / ${selection.guide} / ${selection.accelerator} / ${selection.modelServer}`;
    // Model Cache validation for "auto-cache" mode: the selected storage
    // volume can only be used once the requested model is actually present
    // and "ready" in that volume's Model Cache entries.
    const modelCacheValidation = useMemo(() => {
        if (modelSource !== 'auto-cache') return { state: 'not-applicable' };
        if (sharedContext?.cacheValidation) return sharedContext.cacheValidation;
        if (modelCacheVolumesLoading || modelCacheEntriesLoading) return { state: 'loading' };
        if (modelCacheVolumesError) return { state: 'error', message: modelCacheVolumesError };
        if (!modelCacheVolumeId) return { state: 'no-volume', message: 'Select a Model Cache storage volume registered for this cluster.' };
        if (modelCacheEntriesError) return { state: 'error', message: modelCacheEntriesError };
        const trimmed = model.trim();
        if (!trimmed) return { state: 'no-model' };
        const expected = normalizeModelRepository(trimmed);
        const ready = modelCacheEntries.some((entry) => (
            entry.status === 'ready' && normalizeModelRepository(sourceRepository(entry)) === expected
        ));
        if (!ready) {
            return {
                state: 'missing',
                message: `"${trimmed}" is not cached (ready) on this storage volume. Ask an admin to download it on the Model Cache page before using this volume.`,
            };
        }
        return { state: 'ready' };
    }, [modelSource, modelCacheVolumesLoading, modelCacheEntriesLoading, modelCacheVolumesError, modelCacheVolumeId, modelCacheEntriesError, model, modelCacheEntries, sharedContext?.cacheValidation]);

    const canComposeGuides = guideSourceMode === 'official' && selection.modelServer === 'vllm';
    const supportsPreciseComposition = canComposeGuides
        && ['optimized-baseline', 'pd-disaggregation', 'tiered-prefix-cache'].includes(selection.guide);
    const supportsCpuCacheComposition = canComposeGuides
        && ['optimized-baseline', 'precise-prefix-cache-routing', 'predicted-latency-routing', 'pd-disaggregation'].includes(selection.guide);
    const pdTarget = isPd ? 'optimized-baseline' : 'pd-disaggregation';
    const pdAccelerator = guides.find(guide => guide.id === pdTarget && guide.deploymentCapability)?.accelerators?.find(accelerator => accelerator.id === selection.accelerator && accelerator.modelServers.some(server => server.id === selection.modelServer));
    const supportsPdComposition = supportsCpuCacheComposition && selection.guide !== 'predicted-latency-routing' && Boolean(pdAccelerator);
    const baselineGuide = guides.find(guide => guide.id === 'optimized-baseline' && guide.deploymentCapability);
    const selectedGuideIds = new Set([selection.guide !== 'optimized-baseline' && selection.guide,
        supportsPreciseComposition && guideComposition.precisePrefixRouting && 'precise-prefix-cache-routing',
        supportsCpuCacheComposition && guideComposition.nativeCpuCacheEnabled && 'tiered-prefix-cache',
    ].filter(Boolean));
    const guideRestriction = guide => {
        if (!guide.deploymentCapability) return 'No deployment provider is available.';
        if (!guide.accelerators?.length) return 'No supported accelerator and runtime are available.';
        if (!selectedGuideIds.size || selectedGuideIds.has(guide.id)) {
            return guide.id === selection.guide && selectedGuideIds.size > 1 && !(isPd && supportsPdComposition)
                ? 'Remove the additional guides first, or reset the selection.' : '';
        }
        if (!canComposeGuides) return 'Combining guides requires the official source and vLLM. Reset the selection to change guides.';
        if (!guide.accelerators?.some(item => item.id === selection.accelerator && item.modelServers.some(server => server.id === selection.modelServer))) return 'Unavailable for the selected accelerator and runtime.';
        if ((guide.id === 'pd-disaggregation' && supportsPdComposition)
            || (guide.id === 'precise-prefix-cache-routing' && supportsPreciseComposition)
            || (guide.id === 'tiered-prefix-cache' && supportsCpuCacheComposition)) return '';
        return 'Incompatible with the selected Guide. Reset the selection to use this Guide separately.';
    };
    const configurationInputErrors = validateConfigurationInputs({
        ...topologyInputs, modelServer: selection.modelServer, guideVariant, guideVariants, guideSettings, customRows,
        runtime: { image, maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens },
        availableAccelerators: clusterHardware?.usableGpuCount ?? clusterHardware?.availableGpuCount,
    });
    const cacheCapacity = Number(guideComposition.nativeCpuCacheGiB);
    if (supportsCpuCacheComposition && guideComposition.nativeCpuCacheEnabled && !(cacheCapacity > 0 && cacheCapacity <= 1024)) {
        configurationInputErrors.push({ field: 'guideComposition', message: 'Enter a positive CPU cache capacity of at most 1024 GiB per replica.' });
    }
    if (isPd && !pdSweepResult.errors.length) {
        try { expandSliceVariants(pdSweepResult.variants, sweepCounts, singleConfiguration ? 1 : MAX_EVALUATION_CONFIGURATIONS); }
        catch (error) { configurationInputErrors.push({ field: 'topologies', message: error.message }); }
    }
    if (embedded && onPublished && !singleConfiguration && !deployOnPublish) {
        try { selectedOptimizationPlan(selection.guide, optimizationSelection); }
        catch (error) { configurationInputErrors.push({ field: 'optimizationSelection', message: error.message }); }
        if (!optimizationSelection.includes('full') && ((supportsPreciseComposition && guideComposition.precisePrefixRouting) || (supportsCpuCacheComposition && guideComposition.nativeCpuCacheEnabled))) {
            configurationInputErrors.push({ field: 'optimizationSelection', message: 'Select Full Guide to evaluate the combined deployment. Reference scenarios run separately.' });
        }
    }
    if (!model.trim()) configurationInputErrors.push({ field: embedded ? 'setup' : 'model', message: 'Select a model in Setup.' });
    if (!connectedCluster?.sessionId) configurationInputErrors.push({ field: embedded ? 'setup' : 'cluster', message: 'Select a ready cluster.' });
    if (!selectedModelServer) configurationInputErrors.push({ field: 'modelServer', message: 'This Guide does not support the selected runtime. Choose another Guide or edit Setup.' });
    if (modelSource === 'auto-cache' && modelCacheValidation.state !== 'ready') configurationInputErrors.push({ field: embedded ? 'setup' : 'modelCacheVolumeId', message: modelCacheValidation.message || 'Select a ready model cache in Setup.' });
    if (modelSource === 'shared-path' && (!modelPath.startsWith('/') || modelPath.split('/').includes('..'))) configurationInputErrors.push({ field: embedded ? 'setup' : 'modelPath', message: 'Enter an absolute model path without .. segments.' });
    if (guideSourceMode === 'local' && !localGuidePath.trim()) configurationInputErrors.push({ field: 'localGuidePath', message: 'Enter a local YAML or Kustomize path.' });
    if (guideSourceMode === 'remote') {
        for (const [field, value] of Object.entries({ remoteGuideRepository, remoteGuideRef, remoteGuidePath })) {
            if (!value.trim()) configurationInputErrors.push({ field, message: 'Complete this reference source field.' });
        }
    }
    const fieldErrors = [...configurationInputErrors, ...serverFieldErrors];

    useEffect(() => {
        if (!sharedContext?.modelServer) return;
        setSelection((current) => ({ ...current, modelServer: sharedContext.modelServer.toLowerCase() }));
        setPlanResult(null);
    }, [sharedContext?.modelServer]);

    const selectGuide = (guide, preferredAccelerator) => {
        setGuideSettings({});
        setGuideComposition((current) => ({
            ...current,
            precisePrefixRouting: guide === 'precise-prefix-cache-routing' ? false : current.precisePrefixRouting,
            nativeCpuCacheEnabled: guide === 'tiered-prefix-cache' ? false : current.nativeCpuCacheEnabled,
        }));
        setDisaggregatedSet({});
        setSliceSweep({ enabled: false, counts: [] });
        const next = guides.find((item) => item.id === guide);
        const accelerator = preferredAccelerator || next?.accelerators?.[0];
        setSelection({
            guide,
            accelerator: accelerator?.id || '',
            modelServer: sharedContext?.modelServer?.toLowerCase() || accelerator?.modelServers?.[0]?.id || '',
        });
        setGuideVariant('');
        setBaselineTypes(guide === 'precise-prefix-cache-routing' ? ['kubernetes-service'] : []);
    };
    const selectAccelerator = (accelerator) => {
        const next = accelerators.find((item) => item.id === accelerator);
        setSelection((current) => ({ ...current, accelerator, modelServer: sharedContext?.modelServer?.toLowerCase() || next?.modelServers?.[0]?.id || '' }));
    };

    const toggleGuide = id => {
        if (!id || (id === selection.guide && selectedGuideIds.size === 1)) {
            selectGuide(baselineGuide?.id || '', baselineGuide?.accelerators?.find(item => item.id === selection.accelerator));
            setGuideComposition(current => ({ ...current, precisePrefixRouting: false, nativeCpuCacheEnabled: false }));
        } else if (!selectedGuideIds.size) {
            selectGuide(id);
        } else if (id === 'pd-disaggregation') {
            selectGuide(pdTarget, pdAccelerator);
            if (selection.guide === 'precise-prefix-cache-routing') setGuideComposition(current => ({ ...current, precisePrefixRouting: true }));
        } else {
            const key = id === 'precise-prefix-cache-routing' ? 'precisePrefixRouting' : 'nativeCpuCacheEnabled';
            setGuideComposition(current => ({ ...current, [key]: !current[key] }));
        }
    };

    // The volume object backing modelCacheVolumeId, when in "auto-cache" mode.
    const selectedModelCacheVolume = useMemo(
        () => (modelSource === 'auto-cache' ? sharedContext?.storageVolume || modelCacheVolumes.find((item) => item.id === modelCacheVolumeId) || null : null),
        [modelSource, modelCacheVolumes, modelCacheVolumeId, sharedContext?.storageVolume],
    );

    const requireSelectedCluster = async () => {
        if (embedded && connectedCluster?.sessionId) return connectedCluster;
        if (!selectedClusterId) throw new Error('Select an available cluster before generating a configuration');
        try {
            const current = await resolveClusterSession(selectedClusterId);
            persistClusterSession(current);
            setConnectedCluster(current);
            return current;
        } catch (error) {
            setConnectedCluster(null);
            throw error;
        }
    };

    const effectiveGuideComposition = useMemo(() => {
        const next = {};
        if (supportsPreciseComposition && guideComposition.precisePrefixRouting) {
            next.precisePrefixRouting = true;
        }
        if (supportsCpuCacheComposition && guideComposition.nativeCpuCacheEnabled) {
            const parsed = Number(guideComposition.nativeCpuCacheGiB);
            if (Number.isFinite(parsed) && parsed > 0) next.nativeCpuCacheGiB = parsed;
        }
        return Object.keys(next).length ? next : null;
    }, [supportsPreciseComposition, supportsCpuCacheComposition, guideComposition]);

    const planningRequest = (current, replicaCount, tpCount, prefillReplicaCount = Number(prefillReplicas), prefillTpCount = Number(prefillTensorParallelSize), guideSelection = selection, dsSettings = disaggregatedSet) => ({
        ...guideSelection,
        resourceBasis,
        recommendationGpuCount: budget,
        guideSettings: normalizeGuideSettings(guideSelection.guide, guideVariant, guideSettings),
        ...(effectiveGuideComposition ? { guideComposition: effectiveGuideComposition } : {}),
        ...(supportsDisaggregatedSet ? { disaggregatedSet: { ...dsSettings, sliceRouting: dsSettings.sliceRouting === 'filter' ? 'filter' : 'prefer' } } : {}),
        ...(guideSourceMode === 'official' && preparedSourceCommit ? { expectedSourceCommit: preparedSourceCommit } : {}),
        source: guideSourceMode === 'local'
            ? { mode: 'local', path: localGuidePath.trim() }
            : guideSourceMode === 'remote'
                ? { mode: 'remote', repository: remoteGuideRepository.trim(), ref: remoteGuideRef.trim(), path: remoteGuidePath.trim() }
                : { mode: 'official' },
        model: model.trim(),
        modelSource,
        modelPath: modelSource === 'huggingface' ? '' : modelPath.trim(),
        // `local-disk` Model Cache volumes also patch a raw hostPath (modelPath
        // above); other volume kinds mount inline from `storageVolumeId`.
        modelStorageKind: modelSource === 'auto-cache' ? (selectedModelCacheVolume?.kind || '') : '',
        storageVolumeId: modelSource === 'auto-cache' ? modelCacheVolumeId : '',
        replicas: replicaCount,
        tensorParallelSize: tpCount,
        prefillReplicas: guideSelection.guide === 'pd-disaggregation' ? prefillReplicaCount : 0,
        prefillTensorParallelSize: guideSelection.guide === 'pd-disaggregation' ? prefillTpCount : 0,
        decodeReplicas: replicaCount,
        decodeTensorParallelSize: tpCount,
        maxModelLen: (selection.modelServer === 'vllm' && maxModelLen !== '' ? Number(maxModelLen) : undefined),
        maxNumSeqs: (selection.modelServer === 'vllm' && maxNumSeqs !== '' ? Number(maxNumSeqs) : undefined),
        blockSize: (selection.modelServer === 'vllm' && blockSize !== '' ? Number(blockSize) : undefined), maxNumBatchedTokens: (selection.modelServer === 'vllm' && maxNumBatchedTokens !== '' ? Number(maxNumBatchedTokens) : undefined),
        customParameters: customRows,
        gpuMemoryUtilization: (selection.modelServer === 'vllm' && gpuMemoryUtilization !== '' ? Number(gpuMemoryUtilization) : undefined),
        runtimeImage: image.trim(),
        ...(runtimeImageOverride ? { runtimeImageOverride: true } : {}),
        guideVariant: guideVariant,
        clusterSessionId: current.sessionId,
        environment: { mode: 'current', kubernetesMode: 'required' },
    });

    let topologyPreviewVariants = [];
    try {
        topologyPreviewVariants = expandConfigurationTopologies(topologyInputs)
            .map((row, index) => ({ ...row, id: index + 1, prefill: row.prefillReplicaCount, prefillTp: row.prefillTpCount, decode: row.replicaCount, decodeTp: row.tpCount }));
    } catch { /* Field validation displays topology errors. */ }

    const updateCustomRows = (rows) => setCustomRows(rows);

    const requiredAccelerators = topologyPreviewVariants.length ? Math.max(...topologyPreviewVariants.map(row => row.gpuCount)) * sliceMultiplier : null;
    const applyHistoryEntry = (entry) => {
        setDisaggregatedSet(current => ({
            ...current,
            ...(entry.slices ? { slices: entry.slices } : {}),
            ...(entry.placementPolicy ? { placementPolicy: entry.placementPolicy } : {}),
        }));
        setPdSweep(topologySweepFromConfiguration({ prefillReplicaCount: entry.prefillReplicas || 1,
            prefillTpCount: entry.prefillTensorParallelSize || 1,
            replicaCount: entry.decodeReplicas || 1, tpCount: entry.decodeTensorParallelSize || 1,
        }));
        if (entry.decodeReplicas) setReplicaVariants(String(entry.decodeReplicas));
        if (entry.decodeTensorParallelSize) setTensorParallelVariants(String(entry.decodeTensorParallelSize));
        setPlanResult(null);
    };
    const previewInputs = JSON.stringify({ selection, model, modelSource, modelPath, image, guideSourceMode, localGuidePath, remoteGuideRepository, remoteGuideRef, remoteGuidePath, replicas, tensorParallelSize, prefillReplicas, prefillTensorParallelSize, replicaVariants, tensorParallelVariants, pdSweep, guideVariant, guideSettings, effectiveGuideComposition, disaggregatedSet, maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens, customParametersText });
    useEffect(() => { setPlanResult(null); setEditedManifest(null); setServerFieldErrors([]); }, [previewInputs]);

    useEffect(() => {
        setSourceCapabilities(null);
        setPreparedSourceCommit(null);
        setRecommendation(null);
        setSourcePreparation({ status: canPrepareSource ? 'checking' : 'idle', error: '' });
        if (!canPrepareSource) return undefined;
        let active = true;
        const timer = window.setTimeout(() => {
            prepareGuideSource({ ...selection, guideVariant, clusterId: selectedClusterId, model })
                .then(result => {
                    if (!active) return;
                    setSourceCapabilities(result.capabilities || null);
                    setPreparedSourceCommit(result.commit || null);
                    setSourcePreparation({ status: 'ready', error: '' });
                    setRecommendation(result.recommendation || null);
                })
                .catch(error => { if (active) { setSourceCapabilities(null); setSourcePreparation({ status: 'failed', error: error.message || 'Guide Slice support could not be checked.' }); } });
        }, 250);
        return () => { active = false; window.clearTimeout(timer); };
    }, [canPrepareSource, selection, guideVariant, selectedClusterId, model, sourceRetry]);

    const showServerErrors = (messages) => {
        const mapped = configurationServerErrors(messages, { customRows, sweepEnabled: !singleConfiguration, topologyRows: isPd, embedded });
        setServerFieldErrors(mapped);
        setValidationSubmitted(true);
        if (mapped.length) window.requestAnimationFrame(() => focusConfigurationError(editorRef.current, mapped));
        return messages.filter(message => !mapped.some(error => error.message === message));
    };

    const refreshHardwareSnapshot = async () => {
        if (sharedContext?.refreshClusterHardware) return sharedContext.refreshClusterHardware();
        if (!selectedClusterId) return clusterHardware;
        setClusterHardwareLoading(true);
        try {
            const overview = await loadClusterOverviewWithHardware(selectedClusterId);
            const hardware = overview?.kubernetes?.hardware ? { ...overview.kubernetes.hardware, nodeSummaries: overview.kubernetes.nodes || [] } : null;
            setClusterHardware(hardware);
            return hardware;
        } finally {
            setClusterHardwareLoading(false);
        }
    };

    const generate = async (requestedBasis = resourceBasis) => {
        setResourceBasis(requestedBasis);
        if (requestedBasis !== resourceBasis) {
            setAicCandidates(null);
            setPlanResult(null);
        }
        setValidationSubmitted(true);
        setServerFieldErrors([]);
        if (configurationInputErrors.length) {
            window.requestAnimationFrame(() => focusConfigurationError(editorRef.current, configurationInputErrors));
            return;
        }
        let currentHardware;
        try {
            currentHardware = await refreshHardwareSnapshot();
        } catch (error) {
            setPlanResult(null);
            setPlanError(error.message || 'Could not refresh cluster capacity before generating YAML.');
            return;
        }
        const requiredCards = Math.max(1, requiredAccelerators ?? 1);
        const selectedBudget = recommendationBudget(currentHardware, requestedBasis);
        if (selectedBudget < requiredCards) {
            setPlanResult(null);
            setPlanError(`Insufficient resources: this configuration requires ${requiredCards} cards; the selected budget is ${selectedBudget}. Reduce replicas / TP or select a sufficient budget.`);
            return;
        }
        setPlanning(true);
        setPlanError('');
        setPlanResult(null);
        setEditedManifest(null);
        setProgress('Preparing YAML and checking cluster capacity…');
        try {
            if (modelSource === 'auto-cache' && modelCacheValidation.state !== 'ready') {
                throw new Error(modelCacheValidation.message || 'Select a Model Cache storage volume that has this model ready before generating a configuration');
            }
            if (configurationInputErrors.length) throw new Error(configurationInputErrors.map(error => error.message).join(' '));
            const current = await requireSelectedCluster();
            const result = await planInSession(withRecommendationBudget(planningRequest(current, topologyPreviewVariants[0].replicaCount, topologyPreviewVariants[0].tpCount, topologyPreviewVariants[0].prefillReplicaCount, topologyPreviewVariants[0].prefillTpCount), currentHardware, requestedBasis));
            setPlanResult(result.validation?.errors?.length ? null : result);
            const globalErrors = showServerErrors(result.validation?.errors || []);
            if (globalErrors.length) setPlanError(globalErrors.join(' '));
        } catch (error) {
            const globalErrors = showServerErrors([error.message || 'Guide planning failed']);
            setPlanError(globalErrors.join(' '));
        } finally {
            setPlanning(false);
        }
    };

    const publishWorkload = async (workload, sourceName, advance = false) => {
        setValidationSubmitted(true);
        if (configurationInputErrors.length) {
            window.requestAnimationFrame(() => focusConfigurationError(editorRef.current, configurationInputErrors));
            return;
        }
        setPublishing(true);
        setPublishError('');
        setProgress('Preparing configuration…');
        try {
            if (estimateState.error) throw new Error(estimateState.error);
            if (modelSource === 'shared-path' && (!modelPath.startsWith('/') || modelPath.split('/').includes('..'))) {
                throw new Error('Shared model path must be an absolute path available on every selected worker node');
            }
            if (modelSource === 'auto-cache' && modelCacheValidation.state !== 'ready') {
                throw new Error(modelCacheValidation.message || 'Select a Model Cache storage volume that has this model ready before deploying');
            }
            const isPd = workload.guide === 'pd-disaggregation';
            const targetCluster = await requireSelectedCluster();
            if (configurationInputErrors.length) throw new Error(configurationInputErrors.map(error => error.message).join(' '));
            if (sweepAvailable && sliceSweep.enabled && sliceSweep.counts.length < 2) throw new Error('A Slice sweep needs at least two Slice counts; widen the range or disable the sweep.');
            const variants = expandSliceVariants(expandConfigurationTopologies({ ...topologyInputs, guide: workload.guide }), sweepCounts, isPd ? MAX_EVALUATION_CONFIGURATIONS : 16);
            if (editedManifest !== null) {
                validateImportManifest(editedManifest);
                if (variants.length !== 1) throw new Error('Save YAML edits for one topology at a time. Select a single replica / TP / Slice combination.');
            }
            const sweepGroup = sweepCounts.length ? `slice-sweep-${shortUuid()}` : null;
            const customParameters = customRows;
            const savedArtifacts = [];
            const plans = [];
            for (const [index, variant] of variants.entries()) {
                setProgress(`Preparing YAML · configuration ${index + 1} of ${variants.length}`);
                const variantPlan = await planInSession(planningRequest(targetCluster, variant.replicaCount, variant.tpCount, variant.prefillReplicaCount, variant.prefillTpCount, selection, variant.slices ? { ...disaggregatedSet, slices: variant.slices } : disaggregatedSet));
                setPlanResult(variantPlan);
                if (!variantPlan.plannedDeployment?.content) throw new Error('The Guide returned an empty configuration. Retry preparing it.');
                if (variantPlan.validation?.status === 'invalid' || variantPlan.validation?.errors?.length) {
                    throw new Error(`R${variant.replicaCount} × TP${variant.tpCount}: ${(variantPlan.validation.errors || []).join('; ')}`);
                }
                const candidateConfig = {
                    schema_version: '1.0',
                    estimate_selection: estimateState.selection,
                    estimate_configuration: estimateState.configuration,
                    type: isPd ? 'pd' : 'baseline',
                    guide_settings: normalizeGuideSettings(workload.guide, guideVariant, guideSettings),
                    ...(effectiveGuideComposition ? { guide_composition: effectiveGuideComposition } : {}),
                    disaggregated_set: variantPlan.disaggregatedSet,
                    candidate_source: { name: sourceName },
                    target: { model: workload.model, cluster_id: targetCluster.serverId, cluster_name: targetCluster.name },
                    serving: { replicas: variant.replicaCount, tensor_parallel_size: variant.tpCount, max_model_len: (selection.modelServer === 'vllm' && maxModelLen !== '' ? Number(maxModelLen) : undefined) },
                    prefill: isPd ? { replicas: variant.prefillReplicaCount, tensor_parallel_size: variant.prefillTpCount } : null,
                    decode: { replicas: variant.replicaCount, tensor_parallel_size: variant.tpCount, max_model_len: (selection.modelServer === 'vllm' && maxModelLen !== '' ? Number(maxModelLen) : undefined), max_num_seqs: (selection.modelServer === 'vllm' && maxNumSeqs !== '' ? Number(maxNumSeqs) : undefined) },
                    custom_parameters: [
                        ...runtimeControlOverrides({ maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens }, selection.modelServer),
                        ...customParameters,
                    ],
                    guide_variant: guideVariant,
                    runtime: {
                        image, ...(runtimeImageOverride ? { imageOverride: true } : {}), imageMode, buildSourceUrl, modelServer: selection.modelServer, resourceBasis,
                        modelSource,
                        mountPath: modelSource === 'huggingface' ? '' : modelPath.trim(),
                        // Deploy providers resolve this into an inline NFS/hostPath
                        // mount (any storage kind) via storage_mount.py::resolve_mount(),
                        // taking priority over the hostPath-only mountPath above.
                        storageVolumeId: modelSource === 'auto-cache' ? modelCacheVolumeId : '',
                    },
                };
                if (['pd-disaggregation', 'tiered-prefix-cache'].includes(workload.guide)) candidateConfig.guide_variant = guideVariant;
                setProgress(`Rendering artifact · configuration ${index + 1} of ${variants.length}`);
                const rendered = await renderConfiguration(candidateConfig, {
                    guide_ref: workload.guide,
                    template_ref: variantPlan.source?.files?.[0],
                    guide_source: variantPlan.source,
                    rendered_manifest: editedManifest ?? variantPlan.plannedDeployment?.content,
                    ...(editedManifest !== null ? { reference_manifest: variantPlan.plannedDeployment?.content } : {}),
                    deployment_bundle: variantPlan.deploymentBundle,
                    cluster_ref: {
                        id: targetCluster.serverId,
                        name: targetCluster.name,
                        session_id: targetCluster.sessionId,
                        connection: targetCluster.transport,
                    },
                    deployment: variantPlan.deployment,
                    deploymentName: deploymentName.trim() || defaultDeploymentName(model),
                    modelSecret: {
                        mode: 'none',
                    },
                });
                setProgress(`Saving configuration ${index + 1} of ${variants.length}`);
                const saved = await saveConfiguration(
                    { ...rendered.deployable_configuration, provenance: {
                        ...rendered.deployable_configuration.provenance,
                        editor_source: { guideSourceMode, localGuidePath, remoteGuideRepository, remoteGuideRef, remoteGuidePath },
                        placement: { replicas: placementReplicas, ...(placementReplicas === 'same-node' && placementNodeLabel ? { nodeLabel: JSON.parse(placementNodeLabel) } : {}) },
                        configuration_validation: variantPlan.validation,
                        ...(sweepGroup ? { slice_sweep: { group: sweepGroup, slices: variant.slices } } : {}),
                    } },
                    `${slug(workload.guide)}-${isPd ? `p${variant.prefillReplicaCount}d${variant.replicaCount}-ptp${variant.prefillTpCount}-dtp${variant.tpCount}` : `r${variant.replicaCount}-tp${variant.tpCount}`}${variant.slices ? `-s${variant.slices}` : ''}-${Date.now().toString(36)}.yaml`,
                );
                savedArtifacts.push(saved.artifact);
                plans.push({
                    id: `${slug(workload.guide)}-${isPd ? `p${variant.prefillReplicaCount}d${variant.replicaCount}-ptp${variant.prefillTpCount}-dtp${variant.tpCount}` : `r${variant.replicaCount}-tp${variant.tpCount}`}-${index + 1}`,
                    configuration_artifact_id: saved.artifact.artifact_id,
                    include_baseline: launchBaselineTypes.length > 0,
                    baseline_type: launchBaselineTypes[0] || 'direct-vllm',
                    baseline_types: launchBaselineTypes,
                    preserve_deployment: false,
                    benchmark: workload.benchmark,
                });
            }
            if (onPublished) await onPublished({ artifacts: savedArtifacts, advance, optimizationSelection });
            else sendWorkloadsToEvaluate(plans, savedArtifacts[0], onNavigate);
        } catch (error) {
            const globalErrors = showServerErrors([error.message || 'Could not publish configuration']);
            setPublishError(globalErrors.join(' '));
        } finally {
            setPublishing(false);
        }
    };

    const uploadConfiguration = async (event) => {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (!file) return;
        setUploadingConfiguration(true);
        setUploadError('');
        setProgress('Importing configuration YAML…');
        try {
            if (estimateState.error) throw new Error(estimateState.error);
            const renderedManifest = await file.text();
            validateImportManifest(renderedManifest);
            if (configurationInputErrors.length) throw new Error(configurationInputErrors.map(error => error.message).join(' '));
            const variants = expandConfigurationTopologies(topologyInputs);
            if (variants.length !== 1) throw new Error('Select exactly one topology before importing annotated YAML.');
            const variant = variants[0];
            if (modelSource === 'auto-cache' && modelCacheValidation.state !== 'ready') {
                throw new Error(modelCacheValidation.message || 'Select a Model Cache storage volume that has this model ready before uploading a configuration');
            }
            const targetCluster = await requireSelectedCluster();
            const isPd = selection.guide === 'pd-disaggregation';
            const uploadPlan = await planGuideDeployment(
                planningRequest(targetCluster, variant.replicaCount, variant.tpCount, variant.prefillReplicaCount, variant.prefillTpCount),
            );
            if (uploadPlan.validation?.status === 'invalid' || uploadPlan.validation?.errors?.length) {
                throw new Error((uploadPlan.validation.errors || []).join('; '));
            }
            const candidateConfig = {
                schema_version: '1.0',
                estimate_selection: estimateState.selection,
                estimate_configuration: estimateState.configuration,
                type: isPd ? 'pd' : 'baseline',
                guide_settings: normalizeGuideSettings(selection.guide, guideVariant, guideSettings),
                disaggregated_set: uploadPlan.disaggregatedSet,
                candidate_source: { name: 'manual' },
                guide_variant: guideVariant,
                custom_parameters: [
                    ...runtimeControlOverrides({ maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens }, selection.modelServer),
                    ...customRows,
                ],
                target: { model: model.trim(), cluster_id: targetCluster.serverId, cluster_name: targetCluster.name },
                serving: { replicas: variant.replicaCount, tensor_parallel_size: variant.tpCount, max_model_len: (selection.modelServer === 'vllm' && maxModelLen !== '' ? Number(maxModelLen) : undefined) },
                prefill: isPd ? { replicas: variant.prefillReplicaCount, tensor_parallel_size: variant.prefillTpCount } : null,
                decode: { replicas: variant.replicaCount, tensor_parallel_size: variant.tpCount, max_model_len: (selection.modelServer === 'vllm' && maxModelLen !== '' ? Number(maxModelLen) : undefined), max_num_seqs: (selection.modelServer === 'vllm' && maxNumSeqs !== '' ? Number(maxNumSeqs) : undefined) },
                runtime: {
                    image, ...(runtimeImageOverride ? { imageOverride: true } : {}), imageMode, buildSourceUrl, modelSource, modelServer: selection.modelServer,
                    mountPath: modelSource === 'huggingface' ? '' : modelPath.trim(),
                    storageVolumeId: modelSource === 'auto-cache' ? modelCacheVolumeId : '',
                },
            };
            const rendered = await renderConfiguration(candidateConfig, {
                guide_ref: selection.guide,
                template_ref: `upload/${file.name}`,
                guide_source: { ...uploadPlan.source, files: [file.name] },
                rendered_manifest: renderedManifest,
                deployment_bundle: uploadPlan.deploymentBundle,
                reference_manifest: uploadPlan.plannedDeployment.content,
                cluster_ref: { id: targetCluster.serverId, name: targetCluster.name, session_id: targetCluster.sessionId, connection: targetCluster.transport },
                deployment: uploadPlan.deployment,
                modelSecret: { mode: 'none' },
            });
            const saved = await saveConfiguration({ ...rendered.deployable_configuration, provenance: {
                ...rendered.deployable_configuration.provenance,
                editor_source: { guideSourceMode, localGuidePath, remoteGuideRepository, remoteGuideRef, remoteGuidePath },
                configuration_validation: uploadPlan.validation,
            } }, file.name);
            const plans = [{
                id: `${slug(selection.guide)}-uploaded`,
                configuration_artifact_id: saved.artifact.artifact_id,
                include_baseline: launchBaselineTypes.length > 0,
                baseline_type: launchBaselineTypes[0] || 'direct-vllm',
                baseline_types: launchBaselineTypes,
                preserve_deployment: false,
                benchmark: defaultBenchmark(selection.guide),
            }];
            if (onPublished) await onPublished({ artifacts: [saved.artifact], optimizationSelection });
            else sendWorkloadsToEvaluate(plans, saved.artifact, onNavigate);
        } catch (error) {
            setUploadError(error.message || 'Could not import the configuration YAML');
        } finally {
            setUploadingConfiguration(false);
        }
    };

    const sendGuideToEvaluate = (advance = false) => {
        const isPd = selection.guide === 'pd-disaggregation';
        const reps = Number(replicas);
        const tp = Number(tensorParallelSize);
        const workload = {
            id: `${slug(selection.guide)}-${Date.now().toString(36)}`,
            guide: selection.guide,
            guide_variant: guideVariant,
            model: model.trim(),
            mount_path: '',
            replicas: reps,
            tensor_parallel_size: tp,
            prefill_replicas: isPd ? Number(prefillReplicas) : null,
            prefill_tensor_parallel_size: isPd ? Number(prefillTensorParallelSize) : null,
            decode_replicas: isPd ? reps : null,
            decode_tensor_parallel_size: isPd ? tp : null,
            include_baseline: true,
            custom_parameters: customRows,
            benchmark: defaultBenchmark(selection.guide),
        };
        publishWorkload(workload, 'manual', advance);
    };

    const runAic = async (pdOnly = false) => {
        const availableGpus = budget;
        const aicSystem = aicSystemNameForHardware(clusterHardware);
        if (!connectedCluster || clusterHardwareLoading) {
            setAicError('Wait for the selected cluster capacity check to finish.');
            return;
        }
        if (!aicSystem) {
            setAicError('AISimulate has no system mapping for the selected cluster hardware. Add it to the hardware profile.');
            return;
        }
        if (availableGpus < 1) {
            setAicError('The selected cluster has no available XPU cards for a new topology.');
            return;
        }
        setAicLoading(true);
        setAicError('');
        setAicCandidates(null);
        const workload = { model: model.trim(), isl: 1024, osl: 256 };
        const searchConfig = {
            aicSystemName: aicSystem,
            aicBackendName: aicBackend,
            aicDatabaseMode: 'SILICON',
            totalGpus: availableGpus,
        };
        try {
            const support = await checkAicSupport(workload, searchConfig);
            if ((pdOnly || pdRecommendation || selection.guide === 'pd-disaggregation') && support.disagg_supported === false) {
                throw new Error(support.reason || `AISimulate does not support P/D serving for ${model.trim()} on ${aicSystem}.`);
            }
            const candidates = await searchAicCandidates(workload, ['aic'], searchConfig, null);
            const requirePd = pdOnly || pdRecommendation || selection.guide === 'pd-disaggregation';
            const matchingCandidates = requirePd ? candidates.filter((candidate) => candidate.topologyMode === 'disagg') : candidates;
            if (requirePd && candidates.length && !matchingCandidates.length) {
                const minimum = liveModelAdvice?.recommendedTp ? liveModelAdvice.recommendedTp * 2 : null;
                throw new Error(`AISimulate found only aggregated topologies within the ${availableGpus}-accelerator budget.${minimum ? ` This model needs at least approximately ${minimum} accelerators for one prefill and one decode replica at TP ${liveModelAdvice.recommendedTp}.` : ''}`);
            }
            setAicCandidates(matchingCandidates);
        } catch (error) {
            setAicError(error.message || 'AISimulate recommendation failed');
        } finally {
            setAicLoading(false);
        }
    };

    const applyAicCandidate = (candidate) => {
        const isPd = candidate.topologyMode === 'disagg' || Boolean(candidate.prefillTp || candidate.prefillReplicas);
        const guideId = isPd ? 'pd-disaggregation' : 'optimized-baseline';
        const guide = guides.find((item) => item.id === guideId && item.deploymentCapability);
        const preferredAccelerator = acceleratorVariantForHardware(clusterHardware) || selection.accelerator;
        const accelerator = guide?.accelerators?.find((item) => item.id === preferredAccelerator) || guide?.accelerators?.[0];
        const modelServer = accelerator?.modelServers?.find((item) => item.id === aicBackend) || accelerator?.modelServers?.[0];
        if (!guide || !accelerator || !modelServer) {
            setAicError(`No deployable official ${guideId} Guide matches ${preferredAccelerator}/${aicBackend}`);
            return;
        }
        setSelection({ guide: guide.id, accelerator: accelerator.id, modelServer: sharedContext?.modelServer?.toLowerCase() || modelServer.id });
        setPdSweep(topologySweepFromConfiguration({ prefillReplicaCount: candidate.prefillReplicas || 1,
            prefillTpCount: candidate.prefillTp || 1,
            replicaCount: candidate.decodeReplicas || 1, tpCount: candidate.decodeTp || 1,
        }));
        setReplicaVariants(String(candidate.decodeReplicas || 1));
        setTensorParallelVariants(String(candidate.decodeTp || 1));
        setAicCandidates(null);
        setPlanResult(null);
        setPlanError(null);
    };

    const summary = planResult?.summary || {};
    const validation = planResult?.validation || {};

    return (
        <ConfigurationValidationContext.Provider value={{ errors: fieldErrors, submitted: validationSubmitted }}>
        <section ref={editorRef} className={`configuration-editor mx-auto flex max-w-[1500px] flex-col gap-4 text-slate-100 ${embedded ? 'py-2' : 'px-5 py-7'}`}>
            {embedded && validationSubmitted && fieldErrors.some(error => error.field === 'setup') && <div data-configuration-field="setup" tabIndex={-1}>
                {validationSubmitted && fieldErrors.filter(error => error.field === 'setup').map(error => <p key={error.message} className="text-xs text-rose-300">{error.message}</p>)}
            </div>}
            <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800 pb-5">
                <div>
                    <p className="text-xs font-semibold uppercase text-emerald-400">Optimization</p>
                    <h1 className="mt-1 text-2xl font-semibold">{embedded ? "Configuration editor" : "Configuration"}</h1>
                    <p className="mt-2 text-sm text-slate-400">
                        Build a deployable configuration from an llm-d guide template, or let AISimulate predict a topology,{' '}
                        {embedded ? 'then save it to this task.' : 'then send the parameters to Evaluate.'}
                    </p>
                </div>
                 {modelMarketDraft ? <button type="button" onClick={() => { sessionStorage.setItem(MODEL_MARKET_DRAFT_KEY, JSON.stringify(modelMarketDraft)); sessionStorage.setItem('prism_model_market_return_draft', JSON.stringify({ model: modelMarketDraft.model })); sessionStorage.setItem('prism_model_market_return_draft_values', JSON.stringify(modelMarketDraft)); onNavigate('model-market'); }} className="inline-flex items-center gap-2 border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:border-slate-500 hover:text-white"><ArrowLeft className="h-3.5 w-3.5" />Back to Model Cards</button> : <button type="button" disabled={operationBusy} onClick={returnFromConfiguration} aria-label="Close configuration" title="Close" className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 text-slate-400 hover:border-slate-500 hover:bg-slate-800 hover:text-white">
                     <X className="h-4 w-4" />
                 </button>}
            </header>

            {publishError && (
                <div className="flex items-center gap-2 border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200">
                    <AlertTriangle className="h-4 w-4" /> {publishError}
                </div>
            )}

            {!singleConfiguration && <section data-configuration-field="cluster" tabIndex={-1} id="configuration-cluster" className="border border-slate-800 bg-slate-950/40 p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                        <h2 className="text-sm font-semibold">Target cluster</h2>
                        <p className="mt-1 text-[11px] text-slate-500">Created clusters are loaded from the Cluster API. Selecting one activates its deployment session.</p>
                    </div>
                    <div className="flex gap-2">
                        <button type="button" onClick={() => setClusterReloadToken((value) => value + 1)} disabled={clustersLoading} className="border border-slate-700 px-3 py-1.5 text-xs text-slate-300 disabled:opacity-50">Refresh</button>
                        <button type="button" onClick={() => onNavigate('clusters')} className="border border-slate-700 px-3 py-1.5 text-xs text-slate-300">Manage clusters</button>
                    </div>
                </div>
                {clustersLoading ? (
                    <div className="mt-3 flex items-center gap-2 border border-slate-800 p-3 text-xs text-slate-400">
                        <Loader2 className="h-4 w-4 animate-spin" /> Loading created clusters…
                    </div>
                ) : (
                    <label className="mt-3 block">
                        <span className={labelClass}>Created cluster</span>
                        <select
                            className={inputClass}
                            value={selectedClusterId}
                            onChange={(event) => {
                                setSelectedClusterId(event.target.value);
                                setPlanResult(null);
                                setPlanError('');
                            }}
                        >
                            <option value="">Select a ready cluster</option>
                            {clusters.map((cluster) => (
                                <option key={cluster.id} value={cluster.id} disabled={!cluster.ready}>
                                    {cluster.name} ({cluster.id}){cluster.ready ? '' : ' — unavailable'}
                                </option>
                            ))}
                        </select>
                    </label>
                )}
                {clusterError && (
                    <div className="mt-3 border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">{clusterError}</div>
                )}
                {!clustersLoading && !clusterError && clusters.length === 0 && (
                    <div className="mt-3 border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-100">No created clusters are available. Create one in Cluster first.</div>
                )}
                {clusterSessionLoading && (
                    <div className="mt-3 flex items-center gap-2 border border-cyan-500/20 bg-cyan-500/5 p-3 text-xs text-cyan-200">
                        <Loader2 className="h-4 w-4 animate-spin" /> Activating cluster session…
                    </div>
                )}
                {connectedCluster && !clusterSessionLoading && (
                    <div className="mt-3 border border-emerald-500/30 bg-emerald-500/10 p-3">
                        <p className="text-xs font-semibold text-emerald-200">{connectedCluster.name} ready</p>
                        <p className="mt-1 font-mono text-[10px] text-emerald-300/80">{connectedCluster.serverId} · session {connectedCluster.sessionId}</p>
                    </div>
                )}
            </section>}

            {!singleConfiguration && <div id="configuration-model" className="grid gap-3 border border-slate-800 bg-slate-950/40 p-4 sm:grid-cols-2">
                <div className="sm:col-span-2">
                    <span className={labelClass}>Model source</span>
                    <input className={inputClass} value="Model Cache" readOnly />
                </div>
                <ConfigurationField field="model" className="sm:col-span-2">
                    <span className={labelClass}>{modelSource === 'shared-path' ? 'Served model name' : 'Model ID'}</span>
                    <input className={inputClass} value={model} placeholder="Organization/model-name"
                        onChange={(event) => setModel(event.target.value)} />
                </ConfigurationField>
                <div className="sm:col-span-2">
                    <span className={labelClass}>Deployment name</span>
                    <input className={inputClass} value={deploymentName} placeholder="e.g. qwen3-8b-1a2b3c4d"
                        onChange={(event) => setDeploymentName(event.target.value)} />
                </div>
                {modelSource === 'auto-cache' && <div className="sm:col-span-2">
                    <span data-configuration-field="modelCacheVolumeId" tabIndex={-1} className={labelClass}>Model cache storage</span>
                    <StorageVolumeSelect
                        className="mt-1"
                        value={modelCacheVolumeId}
                        onChange={setModelCacheVolumeId}
                        volumes={modelCacheVolumes}
                        loading={modelCacheVolumesLoading}
                        disabled={!modelCacheVolumes.length}
                        placeholder="Select Model Cache storage"
                        emptyLabel={modelCacheVolumesLoading ? 'Loading storage volumes...' : 'No Model Cache storage volume registered for this cluster'}
                        optionDetail={(volume) => `${volume.kind}: ${volume.localDisk?.hostPath || (volume.nfs ? `${volume.nfs.server}:${volume.nfs.path}` : volume.dynamicPvc ? volume.dynamicPvc.storageClass : volume.id)}`}
                    />
                    {modelCacheVolumesError && <p className="mt-1 text-[10px] text-rose-400">{modelCacheVolumesError}</p>}
                    {modelCacheEntriesError && <p className="mt-1 text-[10px] text-rose-400">{modelCacheEntriesError}</p>}
                    {modelCacheValidation.state === 'loading' && (
                        <p className="mt-1 text-[10px] text-slate-500">Checking whether this model is cached…</p>
                    )}
                    {modelCacheValidation.state === 'missing' && (
                        <p className="mt-1 text-[10px] text-rose-400">
                            {modelCacheValidation.message} <button type="button" className="underline" onClick={() => onNavigate?.('model-cache')}>Open Model Cache</button>
                        </p>
                    )}
                    {modelCacheValidation.state === 'no-volume' && !modelCacheVolumesLoading && (
                        <p className="mt-1 text-[10px] text-rose-400">{modelCacheValidation.message}</p>
                    )}
                </div>}
                <div>
                    <span className={labelClass}>Image mode</span>
                    <select className={inputClass} value={imageMode} onChange={(event) => setImageMode(event.target.value)}>
                        <option value="use-upstream-image">Use image</option>
                        <option value="build-from-source">Build source</option>
                    </select>
                </div>
                <div>
                    <span className={labelClass}>{imageMode === 'build-from-source' ? 'Build image name' : 'Runtime image'}</span>
                    <input className={inputClass} value={image} onChange={(event) => { setImageTouched(true); setImage(event.target.value); }} />
                </div>
                {imageMode === 'build-from-source' && <div className="sm:col-span-2">
                    <span className={labelClass}>Build source URL</span>
                    <input className={inputClass} value={buildSourceUrl} onChange={(event) => setBuildSourceUrl(event.target.value)} />
                </div>}
            </div>}

            <div className="space-y-4">
                    <section className="configuration-source rounded-xl border border-slate-800 bg-white p-5 dark:bg-slate-950/40">
                        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                            <div><h2 className="text-sm font-semibold">Configuration source</h2><p className="mt-1 text-[10px] text-slate-500">Choose a Guide or import YAML.</p></div>
                            <label className={`inline-flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition ${uploadingConfiguration ? 'pointer-events-none border-slate-700 text-slate-500' : 'benchmark-blue-button border-[#037ffc] bg-[#037ffc] text-white hover:border-[#037ffc] hover:bg-[#037ffc] dark:border-cyan-500/40 dark:bg-cyan-500/10 dark:text-cyan-200 dark:hover:border-cyan-400 dark:hover:bg-cyan-500/15'}`}>
                                {uploadingConfiguration ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}{uploadingConfiguration ? 'Importing…' : 'Import YAML'}
                                <input type="file" accept=".yaml,.yml,text/yaml,application/yaml" className="hidden" onChange={uploadConfiguration} disabled={operationBusy} />
                            </label>
                        </div>
                        {uploadError && <div role="alert" className="mb-3 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200"><AlertTriangle className="h-4 w-4 shrink-0" />{uploadError}</div>}
                        <fieldset disabled={operationBusy} className="min-w-0 border-0 p-0">
                        {singleConfiguration && <div className="mb-5 border-b border-slate-800 pb-5">
                            <section>
                                <div className="mb-4 border-l-2 border-emerald-400/70 bg-emerald-500/5 px-3 py-2">
                                    <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">Basic settings</h3>
                                </div>
                                <div className="grid gap-3 md:grid-cols-3">
                                    <ConfigurationField field="model"><span className={labelClass}>Model</span><input className={inputClass} value={model} disabled /></ConfigurationField>
                                    <ConfigurationField field="cluster"><span className={labelClass}>Cluster</span><input className={inputClass} value={connectedCluster?.name || connectedCluster?.serverId || ''} disabled /></ConfigurationField>
                                    <ConfigurationField field="modelServer"><span className={labelClass}>Runtime</span><input className={inputClass} value={selection.modelServer} disabled /></ConfigurationField>
                                </div>
                                <div className="mt-3 grid gap-3 md:grid-cols-3">
                                    <ConfigurationField field="image"><span className={labelClass}>Runtime image</span><input className={inputClass} list="runtime-image-suggestions" value={image} onChange={(event) => { setImageTouched(true); setImage(event.target.value); }} /><datalist id="runtime-image-suggestions">{[...new Set([effectiveDefaultImage, ...(sharedContext?.cachedRuntimeImages || [])].filter(Boolean))].map((cachedImage) => <option key={cachedImage} value={cachedImage} />)}</datalist></ConfigurationField>
                                    {!isPd && <><ConfigurationField field="replicaVariants"><span className={labelClass}>Replicas</span><input type="number" min="1" step="1" className={inputClass} value={replicas} onChange={(event) => setReplicas(event.target.value)} /></ConfigurationField>
                                    <ConfigurationField field="tensorParallelVariants"><span className={labelClass}>TP</span><input type="number" min="1" step="1" className={inputClass} value={tensorParallelSize} onChange={(event) => setTensorParallelSize(event.target.value)} /></ConfigurationField></>}

                                </div>
                                <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                                    <span>Accelerators: {requiredAccelerators ?? '—'} / {budget}</span>
                                    {liveModelAdvice ? <><span className={topologyPreviewVariants.some(row => row.tpCount < liveModelAdvice.recommendedTp || (selection.guide === 'pd-disaggregation' && row.prefillTpCount < liveModelAdvice.recommendedTp)) ? 'text-amber-300' : ''}>Estimated TP ≥ {liveModelAdvice.recommendedTp}</span><FieldHelp>{liveModelAdvice.parametersBillions}B model ≈ {liveModelAdvice.estimatedWeightMemoryGiB} GiB including a 20% margin, assuming BF16/FP16 and {liveModelAdvice.acceleratorMemoryGiB} GiB per card. This is an estimate from the model name. Generate checks the Guide and cluster.</FieldHelp></> : <span>Model capacity estimate unavailable</span>}
                                </div>
                            </section>
                        </div>}
                        <div className="guide-template-bar mb-4 border-l-2 border-emerald-400/70 bg-emerald-500/5 px-3 py-2">
                            <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">Guide template</h3>
                        </div>
                        {catalogError && (
                            <div className="mb-3 flex items-center gap-2 border border-red-500/30 bg-red-500/10 p-2 text-xs text-red-200">
                                <AlertTriangle className="h-4 w-4" /> {catalogError}
                            </div>
                        )}
                        {catalogLoading ? (
                            <div className="flex items-center gap-2 text-xs text-slate-400">
                                <Loader2 className="h-4 w-4 animate-spin" /> Loading guide catalog…
                            </div>
                        ) : (
                            <div className={`grid gap-3 ${singleConfiguration ? 'md:grid-cols-2' : 'md:grid-cols-3'}`}>
                                <ConfigurationField field="guide">
                                    <span className={labelClass}>Guide</span>
                                    <MultiSelectDropdown variant="field" label="Guide" options={guides.filter(guide => guide.id !== 'optimized-baseline').map(guide => guide.id)} selected={selectedGuideIds} onChange={toggleGuide}
                                        formatLabel={id => guides.find(guide => guide.id === id)?.label || id} emptyLabel={baselineGuide?.label || baselineGuide?.id || 'Select guides'} clearLabel={baselineGuide ? 'Reset to baseline' : 'Clear selection'}
                                        disabledOptions={new Set(guides.filter(guideRestriction).map(guide => guide.id))}
                                        optionDescription={id => guideRestriction(guides.find(guide => guide.id === id)) || ({
                                            'tiered-prefix-cache': supportsCpuCacheComposition ? 'Native CPU KV cache offload' : '',
                                            'pd-disaggregation': 'Separate prefill and decode pools instead of a single pool.',
                                        })[id]} />
                                    {selectedGuide && !selectedGuide.deploymentCapability && <p className="mt-1 text-[10px] text-amber-300">No end-to-end Deploy provider is registered.</p>}
                                </ConfigurationField>
                                <ConfigurationField field="accelerator">
                                    <span className={labelClass}>Accelerator</span>
                                    <select className={inputClass} value={selection.accelerator} onChange={(event) => selectAccelerator(event.target.value)}>
                                        {accelerators.map((accelerator) => <option key={accelerator.id} value={accelerator.id}>{accelerator.id}</option>)}
                                    </select>
                                </ConfigurationField>
                                {!singleConfiguration && <ConfigurationField field="modelServer">
                                    <span className={labelClass}>{singleConfiguration ? 'Runtime' : 'Model server'}</span>
                                    <select disabled={Boolean(sharedContext)} className={inputClass} value={selection.modelServer} onChange={(event) => setSelection((current) => ({ ...current, modelServer: event.target.value }))}>
                                        {modelServers.map((server) => <option key={server.id} value={server.id}>{server.id}</option>)}
                                    </select>
                                </ConfigurationField>}
                            </div>
                        )}
                        {selection.guide === 'predicted-latency-routing' && <ConfigurationField field="predictedLatencyMode">
                            <span className={labelClass}>Latency routing mode</span>
                            <select aria-label="Latency routing mode" className={inputClass} value={guideSettings.predictedLatencyMode || 'routing-only'} onChange={event => setGuideSettings(current => ({ ...current, predictedLatencyMode: event.target.value }))}>
                                <option value="routing-only">Routing only</option>
                                <option value="slo-aware">SLO-aware (allow admission rejection)</option>
                            </select>
                        </ConfigurationField>}
                        {selection.guide === 'pd-disaggregation' && <div className="mt-3 grid gap-3 md:grid-cols-2">
                                <ConfigurationField field="guideVariant"><span className={labelClass}>P/D Guide variant</span><select className={inputClass} value={guideVariant} onChange={(event) => { explicitGuideVariant.current = selection.guide; setGuideVariant(event.target.value); setGuideSettings(current => ({ routerValues: current.routerValues || '' })); }}>{guideVariants.map((variant) => <option key={variant} value={variant}>{variantLabel(variant)}</option>)}{unavailableGuideVariants.map((item) => <option key={item.id} value={item.id} disabled>{`${item.label} (unavailable)`}</option>)}</select><FieldHelp>RDMA is selected by default when the cluster advertises the profile’s RDMA device class. Set NIC count in Cache & network. Network selectors and alignment constraints come from the selected Guide.</FieldHelp></ConfigurationField>
                            </div>}
                        {selection.guide === 'tiered-prefix-cache' && <div className="mt-3 grid gap-3 md:grid-cols-2">
                                <ConfigurationField field="guideVariant"><span className={labelClass}>Tiered-prefix-cache variant</span><select className={inputClass} value={guideVariant} onChange={(event) => { explicitGuideVariant.current = selection.guide; setGuideVariant(event.target.value); setGuideSettings(current => ({ routerValues: current.routerValues || '' })); }}>{guideVariants.map((variant) => <option key={variant} value={variant}>{variantLabel(variant)}</option>)}</select><FieldHelp>Create separate base and offload artifacts, then select both in one Evaluation for a direct pairwise comparison.</FieldHelp></ConfigurationField>

                            </div>}
                        {!['pd-disaggregation', 'tiered-prefix-cache'].includes(selection.guide) && guideVariants.length > 1 && <div className="mt-3 grid gap-3 md:grid-cols-2">
                                <ConfigurationField field="guideVariant"><span className={labelClass}>Guide variant</span><select className={inputClass} value={guideVariant} onChange={event => setGuideVariant(event.target.value)}>{guideVariants.map(variant => <option key={variant} value={variant}>{variantLabel(variant)}</option>)}</select></ConfigurationField>
                            </div>}
                        {supportsCpuCacheComposition && guideComposition.nativeCpuCacheEnabled && <label className="mt-3 block max-w-xs">
                            <span className={labelClass}>CPU cache per replica (GiB)</span>
                            <input type="number" min="0.5" max="1024" step="0.5" aria-label="Composed CPU cache per replica (GiB)" className={inputClass}
                                value={guideComposition.nativeCpuCacheGiB} onChange={event => setGuideComposition(current => ({ ...current, nativeCpuCacheGiB: event.target.value }))} />
                        </label>}
                        <div className="mt-3 grid gap-3 md:grid-cols-3">
                            <ConfigurationField field="guideSourceMode">
                                <span className={labelClass}>Reference source</span>
                                <select className={inputClass} value={guideSourceMode} onChange={(event) => { setGuideSourceMode(event.target.value); setPlanResult(null); }}>
                                    <option value="official">Official llm-d repository</option>
                                    <option value="remote">Remote GitHub repository</option>
                                    <option value="local">Local YAML / Kustomize path</option>
                                </select>
                            </ConfigurationField>
                            {guideSourceMode === 'local' && <ConfigurationField field="localGuidePath" className="md:col-span-2">
                                <span className={labelClass}>Local YAML or Kustomize path</span>
                                <input className={inputClass} value={localGuidePath} placeholder="/path/to/llm-d/guides/.../kustomization.yaml"
                                    onChange={(event) => { setLocalGuidePath(event.target.value); setPlanResult(null); }} />
                                <p className="mt-1 text-[10px] text-slate-500">The server only accepts paths under configured allowlisted roots.</p>
                            </ConfigurationField>}
                            {guideSourceMode === 'remote' && <>
                                <ConfigurationField field="remoteGuideRepository">
                                    <span className={labelClass}>GitHub repository</span>
                                    <input className={inputClass} value={remoteGuideRepository} placeholder="owner/repository"
                                        onChange={(event) => { setRemoteGuideRepository(event.target.value); setPlanResult(null); }} />
                                </ConfigurationField>
                                <ConfigurationField field="remoteGuideRef">
                                    <span className={labelClass}>Branch / tag / commit</span>
                                    <input className={inputClass} value={remoteGuideRef} placeholder="main"
                                        onChange={(event) => { setRemoteGuideRef(event.target.value); setPlanResult(null); }} />
                                </ConfigurationField>
                                <ConfigurationField field="remoteGuidePath" className="md:col-span-3">
                                    <span className={labelClass}>YAML or Kustomization path in repository</span>
                                    <input className={inputClass} value={remoteGuidePath} placeholder="Path to the selected Guide YAML or Kustomization"
                                        onChange={(event) => { setRemoteGuidePath(event.target.value); setPlanResult(null); }} />
                                </ConfigurationField>
                            </>}
                        </div>
                        <p className="mt-3 break-all border-t border-slate-800 pt-3 font-mono text-xs leading-5 text-slate-500">Source: {guideSourceSummary}</p>

                        {!singleConfiguration && <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                            <span>Accelerators: {requiredAccelerators ?? '—'} / {budget}{topologyPreviewVariants.length > 1 ? ' max per configuration' : ''}{sliceMultiplier > 1 ? ` (${sliceMultiplier} Slices)` : ''}</span>
                            {liveModelAdvice ? <>
                                <span className={topologyPreviewVariants.some(row => row.tpCount < liveModelAdvice.recommendedTp || (selection.guide === 'pd-disaggregation' && row.prefillTpCount < liveModelAdvice.recommendedTp)) ? 'text-amber-300' : ''}>Estimated TP ≥ {liveModelAdvice.recommendedTp}</span>
                                <FieldHelp>{liveModelAdvice.parametersBillions}B model ≈ {liveModelAdvice.estimatedWeightMemoryGiB} GiB including a 20% margin, assuming BF16/FP16 and {liveModelAdvice.acceleratorMemoryGiB} GiB per card. This is an estimate from the model name. Generate checks the Guide and cluster.</FieldHelp>

                            </> : <span>Model capacity estimate unavailable</span>}
                        </div>}
                        {selection.guide === 'pd-disaggregation' && <section className="aic-recommendation-box mt-4 rounded-lg border border-slate-800 p-3"><h3 className="mb-3 text-sm font-medium text-violet-200">Recommended topology</h3>
                            <div className="flex items-center justify-between gap-3"><div><p className="text-xs text-violet-200">AISimulate P/D recommendation</p><p className="mt-1 text-[10px] text-violet-300">{clusterHardwareLoading ? 'Checking cluster XPU capacity…' : clusterHardware ? `${clusterHardware.usableGpuCount ?? clusterHardware.availableGpuCount} currently available · ${clusterHardware.configuredGpuLimit != null ? `${clusterHardware.configuredGpuLimit} in configured scope` : 'no device limit configured'} · ${clusterHardware.gpuCount} physical total` : 'Select a ready cluster to check XPU capacity.'}</p></div><button type="button" disabled={aicLoading || clusterHardwareLoading || !connectedCluster || budget < 1 || !model.trim()} onClick={() => { setPdRecommendation(true); runAic(true); }} className="benchmark-blue-button shadow-none inline-flex items-center justify-center gap-2 border border-[#037ffc] bg-[#037ffc] px-3 py-2 text-center text-xs text-white disabled:opacity-40 dark:border-violet-500 dark:bg-transparent dark:text-violet-200">{aicLoading || clusterHardwareLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <WandSparkles className="h-4 w-4" />}Use AISimulate for PD</button></div>
                            {aicError && <div className="aic-error mt-3 border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">{aicError}</div>}
                            {aicCandidates && <div className="mt-3 space-y-2">
                                {aicCandidates.length === 0 && <p className="text-xs text-slate-500">AISimulate returned no deployable P/D candidates.</p>}
                                {aicCandidates.map((candidate) => <div key={candidate.id} className="flex flex-wrap items-center gap-3 border border-slate-800 bg-slate-950/60 p-3 text-xs">
                                    <span className="font-mono text-slate-200">{candidate.name || candidate.id}</span>
                                    <span className="font-mono text-slate-400">P {candidate.prefillTp || 1}×{candidate.prefillReplicas || 1}</span>
                                    <span className="font-mono text-slate-400">D {candidate.decodeTp || 1}×{candidate.decodeReplicas || 1}</span>
                                    {candidate.predicted && <span className="text-slate-500">TTFT {candidate.predicted.ttftMs}ms · {candidate.predicted.throughputTps} tok/s</span>}
                                    <button type="button" disabled={candidate.deployable === false} onClick={() => applyAicCandidate(candidate)} className="ml-auto border border-cyan-500 px-2 py-1.5 text-cyan-200 disabled:opacity-40">Use this topology</button>
                                </div>)}
                            </div>}
                        </section>}
                        {isPd ? <TopologyPreview variants={pdSweepResult.variants} sweep={pdSweep} analysis={pdSweepResult} isPd onChange={setPdSweep} maxConfigurations={singleConfiguration ? 1 : MAX_EVALUATION_CONFIGURATIONS} perSlice={supportsDisaggregatedSet}
                            suggestion={liveModelAdvice && topologyPreviewVariants.some(row => row.tpCount < liveModelAdvice.recommendedTp || row.prefillTpCount < liveModelAdvice.recommendedTp) && <Button type="button" variant="link" size="sm" onClick={() => setPdSweep(current => ({ ...current, prefillTensorParallelVariants: String(liveModelAdvice.recommendedTp), tensorParallelVariants: String(liveModelAdvice.recommendedTp) }))}>Apply suggested TP ({liveModelAdvice.recommendedTp}) to all configurations</Button>} /> : !singleConfiguration && <>
                            <fieldset className="configuration-comparison mt-3 min-w-0 rounded-lg border border-slate-800 p-4">
                                <p className="text-xs text-slate-400">Enter one value, or comma-separated values to compare up to 16 configurations.</p>
                                <div className="mt-3 grid gap-3 md:grid-cols-2">
                                    <ConfigurationField field="replicaVariants"><span className={labelClass}>Replicas</span><input className={inputClass} value={replicaVariants} placeholder="1,2,3" onChange={event => setReplicaVariants(event.target.value)} /><span className="mt-2 flex items-center gap-2"><span className="text-[10px] text-theme-muted">Quick select</span>{['1', '1,2', '1,2,3'].map(value => <Button key={value} type="button" variant={replicaVariants === value ? 'secondary' : 'ghost'} size="xs" aria-pressed={replicaVariants === value} onClick={() => setReplicaVariants(value)}>{value}</Button>)}</span></ConfigurationField>
                                    <ConfigurationField field="tensorParallelVariants" suggestion={liveModelAdvice && String(tensorParallelVariants).split(',').some(value => Number(value) < liveModelAdvice.recommendedTp) && <Button type="button" variant="link" size="sm" onClick={() => setTensorParallelVariants(String(liveModelAdvice.recommendedTp))}>Apply suggested TP ({liveModelAdvice.recommendedTp})</Button>}><span className={labelClass}>Tensor parallel size</span><input className={inputClass} value={tensorParallelVariants} placeholder="1,2,4" onChange={event => setTensorParallelVariants(event.target.value)} /><span className="mt-2 flex items-center gap-2"><span className="text-[10px] text-theme-muted">Quick select</span>{['1', '1,2', '1,2,4'].map(value => <Button key={value} type="button" variant={tensorParallelVariants === value ? 'secondary' : 'ghost'} size="xs" aria-pressed={tensorParallelVariants === value} onClick={() => setTensorParallelVariants(value)}>{value}</Button>)}</span></ConfigurationField>
                                </div>
                            </fieldset>
                            <TopologyPreview variants={topologyPreviewVariants} />
                        </>}
                        {(selection.guide === 'pd-disaggregation' || supportsDisaggregatedSet) && <DisaggregatedSetSettings
                            available={supportsDisaggregatedSet} preparation={sourcePreparation} canRetry={canPrepareSource}
                            onRetry={() => setSourceRetry(current => current + 1)} disaggregatedSet={disaggregatedSet}
                            setDisaggregatedSet={setDisaggregatedSet} workloadSummary={planResult?.workloadSummary}
                            recommendation={recommendation}
                            capacity={planResult?.sliceCapacity || recommendation?.capacity || null}
                            capacityBasis={planResult?.sliceCapacity ? 'plan' : 'guide'}
                            perSlice={selection.guide === 'pd-disaggregation' && topologyPreviewVariants.length ? { prefillReplicas: topologyPreviewVariants[0].prefillReplicaCount, prefillTp: topologyPreviewVariants[0].prefillTpCount, decodeReplicas: topologyPreviewVariants[0].replicaCount, decodeTp: topologyPreviewVariants[0].tpCount } : null}
                            accelerator={selection.accelerator} guideCommit={preparedSourceCommit}
                            onApplyHistory={applyHistoryEntry}
                            sweep={sweepAvailable ? sliceSweep : null} onSweepChange={setSliceSweep}
                        />}
                        <details className="configuration-disclosure group/advanced mt-4 overflow-hidden rounded-xl border border-cyan-500/40">
                            <summary className="cursor-pointer list-none px-5 py-4 text-sm font-semibold text-cyan-100 [&::-webkit-details-marker]:hidden"><ChevronRight aria-hidden="true" className="float-right mt-1 h-4 w-4 text-cyan-300 transition-transform group-open/advanced:rotate-90" />Advanced settings <span className="ml-2 text-xs text-slate-500">{customRows.length + Object.values({ maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens, ...guideSettings }).filter(value => value != null && String(value).trim()).length} overrides</span><span className="mt-1 block text-xs font-normal leading-5 text-slate-400">Optional runtime tuning, environment variables, cache, and routing. Leave blank to use Guide defaults.</span></summary>
                            <div className="space-y-6 border-t border-slate-700/70 p-5">
                            <section><h3 className="text-xs font-semibold uppercase tracking-wide text-emerald-300">Pod placement</h3><div className="mt-3 grid gap-4 md:grid-cols-2">
                                <label className="block"><span className={labelClass}>Replica placement</span><select className={inputClass} value={placementReplicas} onChange={(event) => { setPlacementReplicas(event.target.value); setPlacementNodeLabel(''); }}>
                                    <option value="prefer-same-node">Prefer one node (default)</option>
                                    <option value="same-node">Require one node</option>
                                    <option value="balanced">Distribute evenly across nodes</option>
                                    <option value="spread">Require separate nodes</option>
                                </select></label>
                                {placementReplicas === 'spread' && <p className="text-xs text-amber-300 md:col-span-2">Requires one eligible node per replica. Extra replicas stay Pending if there are not enough nodes.</p>}
                                {placementReplicas === 'same-node' && <label className="block"><span className={labelClass}>Node label (optional)</span><select className={inputClass} value={placementNodeLabel} onChange={(event) => setPlacementNodeLabel(event.target.value)}><option value="">Any eligible node</option>{nodeLabels.map((label) => <option key={JSON.stringify(label)} value={JSON.stringify(label)}>{label.key}={label.value}</option>)}</select>{nodeLabelError && <span role="alert" className="mt-1 block text-xs text-red-300">Unable to load node labels: {nodeLabelError}</span>}</label>}
                            </div></section>
                            {selection.modelServer === 'vllm' && <>
                                <section><h3 className="text-xs font-semibold uppercase tracking-wide text-violet-300">Runtime batching</h3><p className="mt-2 text-xs text-slate-400">Batching controls for the generated model-server YAML. Leave blank to use Guide defaults.</p><div className="mt-4 grid gap-4 md:grid-cols-2"><ConfigurationField field="blockSize"><span className={labelClass}>Block size (tokens)</span><input type="number" min="1" className={inputClass} value={blockSize} placeholder="Guide default" onChange={(event) => setBlockSize(event.target.value)} /><FieldHelp>vLLM --block-size. Use a value supported by the selected runtime image and accelerator.</FieldHelp></ConfigurationField>
<ConfigurationField field="maxNumBatchedTokens"><span className={labelClass}>Max batched tokens</span><input type="number" min="1" className={inputClass} value={maxNumBatchedTokens} placeholder="Guide default" onChange={(event) => setMaxNumBatchedTokens(event.target.value)} /><FieldHelp>vLLM --max-num-batched-tokens. Leave blank to keep the Guide batching configuration.</FieldHelp></ConfigurationField></div></section>
                                <section className="border-t border-slate-700/60 pt-5"><h3 className="text-xs font-semibold uppercase tracking-wide text-emerald-300">vLLM tuning</h3><p className="mt-2 text-xs text-slate-400">Memory capacity and concurrency. Values apply to both P/D roles.</p><div className="mt-4 grid gap-4 md:grid-cols-3"><ConfigurationField field="maxModelLen"><span className={labelClass}>Max context (tokens)</span><input type="number" min="1" className={inputClass} value={maxModelLen} placeholder="Guide default" onChange={(event) => setMaxModelLen(event.target.value)} /><FieldHelp>Maximum request context. Keep benchmark input plus output within this limit.</FieldHelp></ConfigurationField>
<ConfigurationField field="maxNumSeqs"><span className={labelClass}>Max sequences</span><input type="number" min="1" className={inputClass} value={maxNumSeqs} placeholder="Guide default" onChange={(event) => setMaxNumSeqs(event.target.value)} /><FieldHelp>Higher values can improve throughput but consume more memory.</FieldHelp></ConfigurationField>
<ConfigurationField field="gpuMemoryUtilization"><span className={labelClass}>GPU/XPU memory utilization</span><input type="number" min="0.1" max="1" step="0.01" className={inputClass} value={gpuMemoryUtilization} placeholder="Guide default" onChange={(event) => setGpuMemoryUtilization(event.target.value)} /><FieldHelp>Fraction of device memory vLLM may use.</FieldHelp></ConfigurationField>
</div></section>
                            </>}
                            <section className="border-t border-slate-800 pt-4"><h3 className="text-sm font-medium text-slate-200">Custom runtime overrides <span className="text-xs text-slate-500">({customRows.length})</span></h3>
                            <div className="mt-2">

                                <p className="text-xs leading-5 text-slate-400">Add environment variables or command-line arguments for the model server.</p>
                                <FieldHelp>Overrides affect model servers. Set model and TP above. For per-role values, clear the shared control first. Argument names omit --; leave Value blank for a flag. Environment values may also be empty. Hugging Face variables (HF_*, TRANSFORMERS_*, HUGGING*_*) are managed by the platform administrator and cannot be overridden here.</FieldHelp>
                                <div className="mt-3 space-y-3">
                                    {customRows.map((row, index) => (
                                        <div key={index} className="configuration-override flex items-start gap-2 rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                                            <div className="grid min-w-0 flex-1 gap-2 sm:grid-cols-2 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,0.9fr)_minmax(0,1.2fr)_minmax(0,1.5fr)]">
                                                <ConfigurationField field={`custom.${index}.target`} className="min-w-0"><span className="text-[10px] text-slate-400">Target</span><select className={inputClass} value={row.target} onChange={(event) => updateCustomRows(customRows.map((item, i) => i === index ? { ...item, target: event.target.value } : item))}>{selection.guide === 'pd-disaggregation' ? <><option value="both">Both roles</option><option value="prefill">Prefill</option><option value="decode">Decode</option></> : <><option value="both">Model server</option>{row.target !== 'both' && <option value={row.target}>{row.target === 'decode' ? 'Model server' : 'Prefill (unsupported)'}</option>}</>}</select></ConfigurationField>
                                                <ConfigurationField field={`custom.${index}.kind`} className="min-w-0"><span className="text-[10px] text-slate-400">Type</span><select className={inputClass} value={row.kind} onChange={(event) => updateCustomRows(customRows.map((item, i) => i === index ? { ...item, kind: event.target.value } : item))}><option value="environment">Environment</option><option value="argument">Argument</option></select></ConfigurationField>
                                                <ConfigurationField field={`custom.${index}.name`} className="min-w-0"><span className="text-[10px] text-slate-400">Name</span><input className={inputClass} placeholder={row.kind === 'argument' ? 'max-model-len' : 'VLLM_LOGGING_LEVEL'} value={row.name} onChange={(event) => updateCustomRows(customRows.map((item, i) => i === index ? { ...item, name: event.target.value } : item))} /></ConfigurationField>
                                                <ConfigurationField field={`custom.${index}.value`} className="min-w-0"><span className="text-[10px] text-slate-400">Value</span><input className={inputClass} placeholder={row.kind === 'argument' ? 'Value or empty for flag' : 'Environment value'} value={row.value} onChange={(event) => updateCustomRows(customRows.map((item, i) => i === index ? { ...item, value: event.target.value } : item))} /></ConfigurationField>
                                            </div>
                                            <button type="button" title="Remove override" aria-label={`Remove override ${index + 1}${row.name ? `: ${row.name}` : ''}`} className="mb-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-slate-500 transition hover:bg-rose-500/10 hover:text-rose-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-400" onClick={() => updateCustomRows(customRows.filter((_, i) => i !== index))}><Trash2 className="h-4 w-4" aria-hidden="true" /></button>
                                        </div>
                                    ))}
                                </div>
                                <button type="button" className="mt-3 rounded-md border border-cyan-500/40 bg-cyan-500/5 px-3 py-1.5 text-[10px] font-semibold text-cyan-200 transition hover:bg-cyan-500/10" onClick={() => { setValidationSubmitted(false); updateCustomRows([...customRows, { target: 'both', kind: 'environment', name: '', value: '' }]); }}>+ Add override</button>
                            </div>

                            </section>
                            {(sourceCapabilities?.cacheCpuGiB || sourceCapabilities?.rdmaNicCount || guideSettings.cacheCpuGiB || guideSettings.rdmaNicCount) && <section className="border-t border-slate-800 pt-4"><h3 className="text-sm font-medium text-slate-200">Cache &amp; network</h3><div className="mt-3 grid gap-3 md:grid-cols-2">
                                {(sourceCapabilities?.cacheCpuGiB || guideSettings.cacheCpuGiB) && <ConfigurationField field="cacheCpuGiB" className="block"><span className={labelClass}>CPU cache capacity per pod (GiB)</span><input type="number" min="0.1" step="0.1" className={inputClass} value={guideSettings.cacheCpuGiB ?? ''} placeholder="Guide default" onChange={event => setGuideSettings(current => ({ ...current, cacheCpuGiB: event.target.value }))} /></ConfigurationField>}
                                {(sourceCapabilities?.rdmaNicCount || guideSettings.rdmaNicCount) && <ConfigurationField field="rdmaNicCount" className="block"><span className={labelClass}>RDMA NICs per pod</span><input type="number" min="1" step="1" className={inputClass} value={guideSettings.rdmaNicCount ?? ''} placeholder="Guide default" onChange={event => setGuideSettings(current => ({ ...current, rdmaNicCount: event.target.value }))} /><FieldHelp>Independent of TP. The Guide's NIC selectors and alignment constraints are preserved.</FieldHelp></ConfigurationField>}
                            </div></section>}
                            <section className="border-t border-slate-800 pt-4"><h3 className="text-sm font-medium text-slate-200">Router configuration <span className="text-xs text-slate-500">{guideSettings.routerValues?.trim() ? 'Customized' : 'Guide default'}</span></h3><div className="mt-3"><ConfigurationField field="routerValues" className="block"><span className={labelClass}>Router values (YAML overrides)</span><textarea aria-label="Router values" rows={4} className="mt-1 w-full rounded border border-slate-700 bg-slate-950 p-2 font-mono text-xs text-slate-200" value={guideSettings.routerValues ?? ''} placeholder={'router:\n  epp:\n    replicas: 1'} onChange={event => setGuideSettings(current => ({ ...current, routerValues: event.target.value }))} /><FieldHelp>Merged over this Guide's router values and saved with the configuration. Precise routing keeps tokenizer identity and index block size aligned with the model server.</FieldHelp></ConfigurationField></div></section>
                            </div>
                        </details>
                        {embedded && modelSource === 'auto-cache' && modelCacheValidation.state !== 'ready' && <p className="mt-3 text-xs text-amber-300">{modelCacheValidation.state === 'loading' ? 'Checking model cache…' : modelCacheValidation.message || 'Select a ready model cache in Evaluation Setup.'}</p>}
                        {embedded && !catalogLoading && !selectedModelServer && <p className="mt-3 text-xs text-amber-300">This Guide does not support the runtime selected in Setup. Choose another Guide or edit Setup.</p>}
                        {!embedded && validationSubmitted && fieldErrors.length > 0 && <div role="alert" className="mt-3 flex items-center justify-between gap-3 text-xs text-rose-300"><span>{new Set(fieldErrors.map(error => error.field)).size} fields need attention</span><button type="button" className="underline" onClick={() => focusConfigurationError(editorRef.current, fieldErrors, true)}>Next error</button></div>}
                        {!embedded && <div className="mt-4 flex justify-end">
                            <ResourceBasisControl value={resourceBasis} hardware={clusterHardware} requiredCards={Math.max(1, requiredAccelerators ?? 1)} disabled={operationBusy || catalogLoading} loading={planning} onGenerate={generate} label="Generate YAML" />
                        </div>}
                        </fieldset>
                    </section>

                    {planError && (
                        <div className="flex items-center gap-2 border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200">
                            <AlertTriangle className="h-4 w-4" /> {planError}
                        </div>
                    )}

                    <EstimateTools key={initialArtifact?.artifact_id || 'new-configuration'}
                        clusterHardware={clusterHardware} hardwareProfiles={hardwareProfiles}
                        context={editorEstimateContext({
                            model, engine: selection.modelServer,
                            roles: selection.guide === 'pd-disaggregation'
                                ? [{ role: 'prefill', tp: prefillTensorParallelSize, replicas: prefillReplicas }, { role: 'decode', tp: tensorParallelSize, replicas }]
                                : [{ role: 'colocated', tp: tensorParallelSize, replicas }],
                            overrides: [...runtimeControlOverrides({ maxModelLen, maxNumSeqs, gpuMemoryUtilization, blockSize, maxNumBatchedTokens }, selection.modelServer), ...customRows],
                            routerValues: guideSettings.routerValues || '',
                        })}
                        initialSelection={initialArtifact?.deployable_configuration?.content?.estimateSelection}
                        initialConfiguration={initialArtifact?.deployable_configuration?.content?.estimateConfiguration}
                        onChange={setEstimateState} disabled={operationBusy} />

                    {!embedded && planResult && (
                        <section className="border border-slate-800 bg-slate-950/40 p-4">
                            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                                <h2 className="text-sm font-semibold">Generated deployable configuration</h2>
                                <span className={`border px-2 py-0.5 text-[10px] ${validation.status === 'invalid' ? 'border-red-500/40 text-red-300' : validation.status === 'warnings' ? 'border-amber-500/40 text-amber-300' : 'border-emerald-500/40 text-emerald-300'}`}>
                                    {planResult.status || validation.status || 'planned'}
                                </span>
                            </div>
                            <div className="mb-3 grid grid-cols-2 gap-2 text-xs md:grid-cols-3 lg:grid-cols-6">
                                <div><span className="block text-slate-600">Selected accelerator</span><span className="text-slate-300">{String(planResult.source?.accelerator || selection.accelerator).toUpperCase()} · {summary.availableAccelerators ?? planResult.machineProfile?.accelerator?.count ?? 0} available{planResult.machineProfile?.accelerator?.model ? ` · ${planResult.machineProfile.accelerator.model}` : ''}</span></div>
                                <div><span className="block text-slate-600">Replicas</span><span className="text-slate-300">{selection.guide === 'pd-disaggregation' ? `P ${summary.plannedReplicasByRole?.prefill ?? prefillReplicas} · D ${summary.plannedReplicasByRole?.decode ?? replicas}` : `${summary.guideReplicas ?? '—'} → ${summary.plannedReplicas ?? '—'}${summary.maxRecommendedReplicas != null ? ` · max ${summary.maxRecommendedReplicas}` : ''}`}</span></div>
                                <div><span className="block text-slate-600">Tensor parallel</span><span className="text-slate-300">{selection.guide === 'pd-disaggregation' ? `P TP ${summary.tensorParallelSizeByRole?.prefill ?? prefillTensorParallelSize} · D TP ${summary.tensorParallelSizeByRole?.decode ?? tensorParallelSize}` : `TP ${summary.tensorParallelSize ?? tensorParallelSize}`}</span></div>
                                <div><span className="block text-slate-600">Recommended TP</span><span className={summary.recommendedTensorParallelSize > Number(tensorParallelSize) ? 'text-red-300' : 'text-emerald-300'}>{summary.recommendedTensorParallelSize ? `TP ≥ ${summary.recommendedTensorParallelSize}` : 'Unknown'}</span></div>
                                <div><span className="block text-slate-600">Estimated model footprint</span><span className="text-slate-300">{summary.modelEstimate?.estimatedWeightMemoryGiB ? `${summary.modelEstimate.estimatedWeightMemoryGiB} GiB` : 'Unknown'}</span></div>
                                <div><span className="block text-slate-600">Requested accelerators</span><span className={summary.requestedAccelerators > summary.availableAccelerators ? 'text-red-300' : 'text-slate-300'}>{summary.requestedAccelerators ?? '—'} / {summary.availableAccelerators ?? '—'}</span></div>
                            </div>
                            {(validation.errors || []).filter(error => !serverFieldErrors.some(item => item.message === error) && !String(planError || '').includes(error)).map((error) => <p key={error} className="mb-1 text-xs text-red-300">Error: {error}</p>)}
                            {(validation.warnings || []).map((warning) => <p key={warning} className="mb-1 text-xs text-amber-300">Warning: {warning}</p>)}
                            {summary.recommendedTensorParallelSize && (summary.recommendedTensorParallelSize > Number(tensorParallelSize) || (selection.guide === 'pd-disaggregation' && summary.recommendedTensorParallelSize > Number(prefillTensorParallelSize))) && <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border border-cyan-500/30 bg-cyan-500/5 p-3"><p className="text-xs text-cyan-100">Recommended topology for this model and selected card budget: {selection.guide === 'pd-disaggregation' ? `P TP ${summary.recommendedTensorParallelSize} · D TP ${summary.recommendedTensorParallelSize}` : `${Math.max(1, Math.min(Number(replicas), summary.maxRecommendedReplicas || 1))} replica × TP ${summary.recommendedTensorParallelSize}`}.</p><button type="button" onClick={() => { const nextReplicas = Math.max(1, Math.min(Number(replicas), summary.maxRecommendedReplicas || 1)); setReplicas(nextReplicas); setReplicaVariants(String(nextReplicas)); setTensorParallelSize(summary.recommendedTensorParallelSize); setTensorParallelVariants(String(summary.recommendedTensorParallelSize)); if (isPd) setPdSweep(current => ({ ...current, prefillTensorParallelVariants: String(summary.recommendedTensorParallelSize), tensorParallelVariants: String(summary.recommendedTensorParallelSize) })); setPlanResult(null); }} className="border border-cyan-500 px-3 py-1.5 text-[10px] font-semibold text-cyan-200">Apply recommendation</button></div>}
                            <div className="mt-3">
                                <div className="mb-1 flex items-center gap-2 text-[11px] text-slate-400">
                                    <FileCode className="h-3.5 w-3.5" /> Deployment configuration preview (published artifact is the deployment source)
                                </div>
                                <YamlPreview content={editedManifest ?? planResult.plannedDeployment?.content ?? ''} onChange={setEditedManifest} disabled={operationBusy} prominent />
                <p className="mt-2 text-xs text-theme-muted">Edit YAML before saving. Formatting and resource annotations are supported; use the configuration fields for model, topology, runtime and storage changes. Edits are validated when you continue.</p>
                            </div>
                            <div className="mt-4 flex flex-wrap items-center justify-end gap-3">
                                <button type="button" disabled={validation.status === 'invalid' || publishing} onClick={() => sendGuideToEvaluate()}
                                    className="inline-flex h-9 items-center gap-2 border border-emerald-500 bg-emerald-500/10 px-3 text-xs text-emerald-200 disabled:opacity-40">
                                    {publishing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />} {embedded ? 'Save configuration' : 'Publish and return to Evaluate'}
                                </button>
                            </div>
                        </section>
                    )}
                </div>

            {embedded && onPublished && !singleConfiguration && !deployOnPublish && <div id="optimizationSelection"><OptimizationComparisonTree guide={selection.guide} selected={optimizationSelection} onChange={setOptimizationSelection} disabled={operationBusy} /></div>}

            {embedded && <footer className="flex flex-wrap items-center justify-between gap-3 py-2">
                <div className="min-w-0 flex-1" role="status" aria-live="polite">
                    {!operationBusy && validationSubmitted && fieldErrors.length > 0 && <button type="button" className="text-xs text-rose-300 underline" onClick={() => focusConfigurationError(editorRef.current, fieldErrors, true)}>{new Set(fieldErrors.map(error => error.field)).size} fields need attention · Next error</button>}
                    {operationBusy && <><p className="flex items-center gap-2 text-xs text-cyan-200"><Loader2 className="h-3.5 w-3.5 animate-spin" />{progress || 'Generating deployable YAML…'} <span className="text-slate-500">{elapsedSeconds}s</span></p>{elapsedSeconds >= 15 && <p className="mt-1 text-[10px] text-slate-400">Still working. The Guide source and cluster checks may take a moment.</p>}</>}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                    <ResourceBasisControl value={resourceBasis} hardware={clusterHardware} requiredCards={Math.max(1, requiredAccelerators ?? 1)} disabled={operationBusy || catalogLoading} loading={planning} onGenerate={generate} />


                </div>
            </footer>}
            {embedded && planResult && <section className="min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/70 pb-3">
                    <h3 className="text-sm font-medium text-slate-200">YAML preview · {optimizationSelection.includes('full') || singleConfiguration ? 'Full Guide scenario' : 'Source template'}</h3>
                    <span className="text-sm text-cyan-200">{planResult.summary?.plannedReplicasByRole?.prefill ? `Prefill ${planResult.summary.plannedReplicasByRole.prefill}R × TP${planResult.summary.tensorParallelSizeByRole?.prefill} · Decode ${planResult.summary.plannedReplicasByRole.decode}R × TP${planResult.summary.tensorParallelSizeByRole?.decode}` : `${planResult.summary?.plannedReplicas ?? '—'} replicas × TP${planResult.summary?.tensorParallelSize ?? '—'}`}</span>
                </div>
                {onPublished && !singleConfiguration && !deployOnPublish && <p className="mt-3 text-xs text-slate-400">Source template{topologyPreviewVariants.length > 1 ? ' · one topology from this sweep' : ''}. Your {optimizationSelection.length} selected scenario{optimizationSelection.length === 1 ? '' : 's'} use separate deployment variants at execution.</p>}
                {(validation.errors || []).filter(error => !serverFieldErrors.some(item => item.message === error) && !String(planError || '').includes(error)).map((error) => <p key={error} className="mt-2 text-xs text-rose-300">{error}</p>)}
                {(validation.warnings || []).map((warning) => <p key={warning} className="mt-2 text-xs text-amber-300">{warning}</p>)}
                {planResult.deploymentBundle && <div className="mt-3">
                    <div className="flex items-center gap-2 text-xs text-slate-400"><span>Router and auxiliary deployment files</span><span className="ml-auto text-[10px]">{(planResult.deploymentBundle.helm?.values?.length || 0) + (planResult.deploymentBundle.resources?.length || 0)} files</span></div>
                    <p className="mt-1 text-[10px] text-slate-500">Source {planResult.deploymentBundle.sourceCommit} · Router {planResult.deploymentBundle.helm?.version}. These inputs are saved and reused during deployment.</p>
                    {[...(planResult.deploymentBundle.helm?.values || []), ...(planResult.deploymentBundle.resources || [])].map(file => <YamlPreview key={file.name} title={file.name} content={file.content} defaultOpen={false} />)}
                </div>}
                <YamlPreview content={editedManifest ?? planResult.plannedDeployment?.content ?? ''} onChange={setEditedManifest} disabled={operationBusy} prominent />
                <p className="mt-2 text-xs text-theme-muted">Edit YAML before saving. Formatting and resource annotations are supported; use the configuration fields for model, topology, runtime and storage changes. Edits are validated when you continue.</p>
            </section>}
            {embedded && planResult?.plannedDeployment?.content && <div className="flex justify-end gap-2">
                {!deployOnPublish && <button type="button" disabled={validation.status === 'invalid' || publishing} onClick={() => sendGuideToEvaluate('another')} className="inline-flex h-9 items-center rounded-lg border border-slate-700 px-4 text-xs text-slate-200 hover:border-cyan-500/50 disabled:opacity-40">Save &amp; add another</button>}
                <button type="button" disabled={validation.status === 'invalid' || publishing} onClick={() => sendGuideToEvaluate(true)} className="benchmark-deploy-button inline-flex h-9 items-center gap-1 rounded-lg bg-cyan-400 px-4 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40">
                    {publishing ? <Loader2 className="h-4 w-4 animate-spin" /> : null}{deployOnPublish ? 'Deploy' : 'Next'}<ChevronRight className="h-3.5 w-3.5" />
                </button>
            </div>}

            <div className="flex justify-end border border-slate-800 bg-slate-900/40 px-4 py-3 text-xs text-slate-500">
                <button onClick={() => onNavigate('optimization-evaluate')} className="inline-flex items-center gap-1 text-slate-400 hover:text-slate-200">
                    Open Evaluate <ChevronRight className="h-3 w-3" />
                </button>
            </div>
            {embedded && planResult && <div ref={generatedYamlEndRef} />}
        </section>
        </ConfigurationValidationContext.Provider>
    );
}
