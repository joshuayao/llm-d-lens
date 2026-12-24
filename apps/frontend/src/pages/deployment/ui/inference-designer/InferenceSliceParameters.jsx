import { useEffect, useState } from 'react';
import { Badge, Button, Input, Select } from '../../../../shared/ui/index';
import { FormError } from '../../../../shared/ui/FormError';
import { cn } from '../../../../shared/lib/cn';
import { listDeploymentNodeLabels } from '../../../optimization/ui/OptimizationWorkspace/remoteDeployBackend';
import { automaticSliceSizing, jointSliceLayouts, matchesSliceRecommendation, podPlacementConflict, sliceTopologyKeys } from '../../model/inference-designer/sliceLayout';

const TYPES = [
    ['None', 'None: scheduler decides'],
    ['ExclusiveSlice', 'ExclusiveSlice: co-locate each slice, spread slices'],
    ['ExclusiveTopology', 'ExclusiveTopology: one slice per domain, no sharing'],
];
const FIELDS = [
    ['slices', 'Slices', 'Copies of the whole prefill + decode topology.'],
    ['prefillReplicas', 'Prefill replicas / slice', ''],
    ['prefillTp', 'Prefill TP', ''],
    ['replicas', 'Decode replicas / slice', ''],
    ['tp', 'Decode TP', ''],
];
const TP_FIELDS = new Set(['prefillTp', 'tp']);

/** P/D slice sizing and placement; omitted values are recommended from current cluster topology. */
export function InferenceSliceParameters({ draft, jointCandidate, change, reviewedLayout, disabled, tpErrors = {}, tpChecking = false }) {
    const runtime = draft.runtimeConfiguration || {};
    const recommendation = reviewedLayout?.recommended || draft.sliceRecommendation;
    const layouts = jointCandidate ? jointSliceLayouts(jointCandidate, runtime, reviewedLayout) : null;
    const [keys, setKeys] = useState([]), [error, setError] = useState('');
    const [draftInputs, setDraftInputs] = useState({});
    useEffect(() => {
        const controller = new AbortController();
        listDeploymentNodeLabels(draft.clusterId, controller.signal)
            .then(items => { setKeys(sliceTopologyKeys(items)); setError(''); })
            .catch(reason => { if (!controller.signal.aborted) setError(reason.message); });
        return () => controller.abort();
    }, [draft.clusterId]);
    const policy = runtime.placementPolicy || { type: 'None' };
    const selectPolicy = type => {
        if (type === 'auto') update({ placementPolicy: undefined });
        else if (type === 'None') update({ placementPolicy: { type } });
        else update({ placementPolicy: { type, topology: policy.topology || recommendation?.placementPolicy?.topology || firstKey || 'kubernetes.io/hostname' } });
    };
    const update = values => change({ runtimeConfiguration: { ...runtime, ...values } });
    const clearDraftInput = key => setDraftInputs(current => {
        if (!(key in current)) return current;
        const next = { ...current };
        delete next[key];
        return next;
    });
    const handleNumberChange = (key, raw) => {
        if (key === 'slices' && raw.trim() === '') {
            clearDraftInput(key);
            setError('');
            if (runtime.slices !== undefined) update(automaticSliceSizing(runtime));
            return;
        }
        const value = Number(raw);
        if (raw.trim() !== '' && Number.isSafeInteger(value) && value >= 1 && (key !== 'slices' || value <= 64)) {
            clearDraftInput(key);
            setError('');
            if (value !== runtime[key]) update({ [key]: value });
            return;
        }
        setDraftInputs(current => ({ ...current, [key]: raw }));
    };
    const handleNumberBlur = (key, raw) => {
        clearDraftInput(key);
        if (key === 'slices' && raw.trim() === '') {
            setError('');
            if (runtime.slices !== undefined) update(automaticSliceSizing(runtime));
            return;
        }
        const value = Number(raw);
        if (raw.trim() === '' || !Number.isSafeInteger(value) || value < 1 || (key === 'slices' && value > 64)) {
            setError(`${key} must be a whole number${key === 'slices' ? ' from 1 to 64' : ' of at least 1'}; kept ${runtime[key] ?? 'Auto'}.`);
            return;
        }
        setError('');
        if (value !== runtime[key]) update({ [key]: value });
    };
    const devices = (runtime.slices || 1) * ((runtime.prefillReplicas || 0) * (runtime.prefillTp || 1) + (runtime.replicas || 1) * (runtime.tp || 1));
    const matches = matchesSliceRecommendation(runtime, recommendation);
    const auto = runtime.slices === undefined && !runtime.placementPolicy;
    const conflict = podPlacementConflict(runtime.podPlacement, runtime.slices || 1, policy);
    const hostnameBlocked = podPlacementConflict(runtime.podPlacement, runtime.slices || 1, { type: 'ExclusiveSlice', topology: 'kubernetes.io/hostname' });
    const firstKey = keys.find(key => !(hostnameBlocked && key === 'kubernetes.io/hostname'));
    return <section aria-label="P/D slice settings" className="space-y-3 pb-3 border-b border-theme-border">
        <div className="flex flex-wrap items-center justify-between gap-2"><h4 className="text-sm font-semibold">P/D slices and placement</h4><Badge tone={matches || auto ? 'success' : 'neutral'} size="xs">{auto ? 'Auto' : matches ? 'Recommended' : 'Custom'}</Badge></div>
        {layouts && <p className="text-xs text-theme-muted">Joint recommendation keeps {jointCandidate.prefill_replicas} Prefill and {jointCandidate.replicas} Decode replicas in total. Choose a slice count to split both roles evenly. Generate a new plan to change totals or TP.</p>}
        {recommendation && <div className="space-y-2 text-xs text-theme-muted">
            <p>Recommended: {recommendation.slices} slice{recommendation.slices > 1 ? 's' : ''} × {recommendation.prefillReplicas}P/{recommendation.replicas}D · {recommendation.placementPolicy?.type}{recommendation.placementPolicy?.topology ? ` on ${recommendation.placementPolicy.topology}` : ''}. {recommendation.reason}</p>
            {!matches && <Button size="xs" variant="secondary" disabled={disabled} onClick={() => { setDraftInputs({}); update({ slices: recommendation.slices, prefillReplicas: recommendation.prefillReplicas, replicas: recommendation.replicas, placementPolicy: recommendation.placementPolicy }); }}>Use recommendation</Button>}
        </div>}
        <div className="grid gap-3 sm:grid-cols-2">
            {FIELDS.map(([key, label, hint]) => {
                if (layouts && key === 'slices') {
                    return <label key={key} className="block sm:col-span-2">{label}
                        <Select className="mt-1" aria-label="Slices" value={runtime.slices ?? ''} disabled={disabled}
                            onChange={event => update(layouts.find(layout => String(layout.slices ?? '') === event.target.value))}>
                            {layouts.map(layout => <option key={layout.slices ?? 'auto'} value={layout.slices ?? ''}>
                                {layout.slices ? `${layout.slices} × ${layout.prefillReplicas}P / ${layout.replicas}D` : 'Auto (recommended on apply)'}
                            </option>)}
                        </Select>
                    </label>;
                }
                const fieldError = TP_FIELDS.has(key) ? tpErrors[key] : '';
                const value = key in draftInputs ? draftInputs[key] : (runtime[key] == null ? '' : String(runtime[key]));
                return <label key={key} className={cn('block text-sm', key === 'slices' && 'sm:col-span-2')}>{label}
                    <Input className={cn('mt-1', fieldError && 'border-rose-500 focus:border-rose-500 focus:ring-rose-500/30 dark:border-rose-500 dark:focus:border-rose-500 dark:focus:ring-rose-500/30')} type="number" min="1" max={key === 'slices' ? 64 : undefined} placeholder={key === 'slices' ? 'Auto (recommended on apply)' : undefined} disabled={disabled || Boolean(layouts)} aria-invalid={Boolean(fieldError) || undefined} value={value} onChange={event => handleNumberChange(key, event.target.value)} onBlur={event => handleNumberBlur(key, event.target.value)} />
                    {hint && <span className="mt-1 block text-xs text-theme-muted">{hint}</span>}
                    {TP_FIELDS.has(key) && tpChecking && !fieldError && <span className="mt-1 block text-xs text-theme-muted">Checking accelerator memory…</span>}
                    {fieldError && <div className="mt-1.5"><FormError message={fieldError} /></div>}
                </label>;
            })}
            <label className="block text-sm">Slice placement policy
                <Select className="mt-1" aria-label="Slice placement policy" disabled={disabled} value={layouts && !runtime.placementPolicy ? 'auto' : policy.type} onChange={event => selectPolicy(event.target.value)}>
                    {layouts && <option value="auto">Auto (recommended on apply)</option>}
                    {TYPES.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                </Select>
            </label>
            {policy.type !== 'None' && <label className="block text-sm">Topology key
                <Select className="mt-1" aria-label="Slice topology key" disabled={disabled} value={policy.topology || ''} onChange={event => update({ placementPolicy: { ...policy, topology: event.target.value } })}>
                    {[...new Set([policy.topology, ...keys].filter(Boolean))].map(key => <option key={key} value={key} disabled={Boolean(hostnameBlocked) && key === 'kubernetes.io/hostname'}>{key}{hostnameBlocked && key === 'kubernetes.io/hostname' ? ' (conflicts with Pod placement)' : ''}</option>)}
                </Select>
            </label>}
        </div>
        <p className="text-xs text-theme-muted">Total: {devices} accelerators. Non-None placement is a hard scheduling rule; Pods stay Pending if no domain can hold a whole slice. Apply changes to re-check resources.</p>
        <p className="text-xs text-theme-muted">Pod placement (chosen at setup): {runtime.podPlacement || 'prefer-same-node'}.{hostnameBlocked ? ' Node-scoped slice placement is unavailable with this choice.' : ''}</p>
        {conflict && <p role="alert" className="text-xs">{conflict}</p>}
        {error && <p role="alert" className="text-xs">{error}</p>}
    </section>;
}
