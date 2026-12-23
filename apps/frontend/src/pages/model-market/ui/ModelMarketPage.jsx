import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Box, CheckCircle2, ChevronDown, Copy, Database, Download, HardDrive, Layers, Network, Pencil, RefreshCw, Rocket, Search, Server, SlidersHorizontal, Sparkles, Tag, Wrench } from 'lucide-react';
import { MODELS, CONTEXT_BUCKETS, PARAMETER_BUCKETS, TOKEN_LIMIT_BUCKETS, INPUT_MODALITIES, OUTPUT_MODALITIES, defaultServing, filterCatalogModels, formatParameterCount, formatTokenCount, modalityLabel, normalizePrecision, publisherFacets, taskLabel } from '@repo/shared/catalog';
import { useModelCatalog } from '../../../shared/lib/useModelCatalog';
import CatalogModelEditor from './CatalogModelEditor';
import ModelParametersForm from './ModelParametersForm';
import { requestJson } from '../../../shared/api/httpClient';
import { usePolling } from '../../../shared/lib/usePolling';
import { Badge, Button, Checkbox, EmptyState, Input, Modal, ModuleHeader, ModulePage, MultiSelectDropdown, Panel, Select, Spinner, StorageVolumeSelect, Textarea, ToggleGroup } from '../../../shared/ui';
import { cn } from '../../../shared/lib/cn';
import { PickerSelect } from '../../../shared/ui/FormControls';
import { FormError } from '../../../shared/ui/FormError';
import { listStorageVolumes } from '../../storage';
import { listModelCacheEntries, modelCacheActionKind, modelCacheCardState, modelCacheStatusTone, modelCacheSyncEntry, orderCachedFirst, resolveModelCacheVolume } from '../../model-cache';
import { AgenticDeploymentWorkspace, AutoscalingControl, autoscalingRequested, HIGHLIGHT_DEPLOYMENT_KEY, ManualDeploymentWorkspace, OptimizationChecklist, previewOptimizations, requirementsFromRun, servingArguments } from '../../deployment';
import { useAuth } from '../../auth';
import { listAIProviders } from '../../ai-providers';
import { consumePendingModelMarketCluster } from '../model/transfer';
import { standardRecommendation } from '../model/standardRecommendation';
import PodPlacementControl from '../../../shared/ui/PodPlacementControl';
import { listDeploymentNodeLabels } from '../../optimization/ui/OptimizationWorkspace/remoteDeployBackend';

function SetupField({ icon, label, children }) {
    return <div className="deployment-setup-field"><span className="deployment-section-label">{icon}{label}</span>{children}</div>;
}

function WorkloadGroup({ title, hint, children }) {
    return <div className="deployment-workload-group space-y-3">
        <div><p className="text-sm font-medium text-theme-text">{title}</p>{hint && <p className="mt-0.5 text-xs text-theme-muted">{hint}</p>}</div>
        {children}
    </div>;
}

function OptionSummary({ icon, title, detail }) {
    return <summary>
        <span className="deployment-workload-icon">{icon}</span>
        <span className="min-w-0 flex-1"><span className="block text-sm font-medium text-theme-text">{title}</span><span className="block truncate text-xs text-theme-muted">{detail}</span></span>
        <span className="text-xs font-medium text-[var(--brand-accent)]">Customize</span><ChevronDown size={15} className="deployment-workload-chevron" aria-hidden="true" />
    </summary>;
}

const OBJECTIVES = [{ value: 'balanced', label: 'Balanced' }, { value: 'latency', label: 'Low latency' }, { value: 'throughput', label: 'High throughput' }];
const OBJECTIVE_HINTS = {
    balanced: 'Uses the fewest accelerators that fit the model.',
    latency: 'Prefers wider tensor parallelism and may use every free accelerator within the limit.',
    throughput: 'Prefers more serving replicas; a concurrency target sizes the replica count.',
};

function deploymentName(model) {
    const suffix = crypto.randomUUID().slice(0, 8);
    return `${String(model.id || 'model').slice(0, 54)}-${suffix}`;
}

function emptyFilters() {
    return {
        inputTypes: [], outputTypes: [], precision: '',
        contextWindow: [0, CONTEXT_BUCKETS.length - 1],
        tokenLimits: [0, TOKEN_LIMIT_BUCKETS.length - 1],
        parameters: [0, PARAMETER_BUCKETS.length - 1],
    };
}

function isRangeRestricted(range, length) {
    return Array.isArray(range) && range.length === 2
        && Number.isFinite(range[0]) && Number.isFinite(range[1])
        && (range[0] > 0 || range[1] < length - 1);
}

function advancedFilterCount(filters) {
    let count = 0;
    if ((filters.inputTypes || []).length > 0) count += 1;
    if ((filters.outputTypes || []).length > 0) count += 1;
    if (String(filters.precision || '').trim()) count += 1;
    if (isRangeRestricted(filters.contextWindow, CONTEXT_BUCKETS.length)) count += 1;
    if (isRangeRestricted(filters.tokenLimits, TOKEN_LIMIT_BUCKETS.length)) count += 1;
    if (isRangeRestricted(filters.parameters, PARAMETER_BUCKETS.length)) count += 1;
    return count;
}

function FilterGroup({ title, children }) {
    return <fieldset className="space-y-2">
        <legend className="text-xs font-semibold uppercase tracking-wider text-theme-muted">{title}</legend>
        {children}
    </fieldset>;
}

function BucketRangeSlider({ label, buckets, value, onChange }) {
    const last = buckets.length - 1;
    const numeric = Array.isArray(value) && value.length === 2 && Number.isFinite(value[0]) && Number.isFinite(value[1]);
    let min = numeric ? Math.min(Math.max(Math.trunc(value[0]), 0), last) : 0;
    let max = numeric ? Math.min(Math.max(Math.trunc(value[1]), 0), last) : last;
    if (min > max) min = max;
    const percent = index => (last > 0 ? (index / last) * 100 : 0);
    const inRange = index => index >= min && index <= max;
    const minOnTop = min === max && min * 2 >= last;
    return <div className="space-y-1">
        <div className="relative h-5">
            <div className="absolute inset-x-2 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-slate-200 dark:bg-slate-700/70">
                <div className="absolute inset-y-0 rounded-full bg-[var(--brand-accent)]" style={{ left: `${percent(min)}%`, right: `${100 - percent(max)}%` }} />
            </div>
            <input type="range" min="0" max={last} step="1" value={min} aria-label={`Minimum ${label}`} aria-valuetext={buckets[min].label}
                onChange={event => onChange([Math.min(Number(event.target.value), max), max])}
                className={cn('slice-span-range absolute inset-0 w-full focus:z-30', minOnTop ? 'z-20' : 'z-10')} />
            <input type="range" min="0" max={last} step="1" value={max} aria-label={`Maximum ${label}`} aria-valuetext={buckets[max].label}
                onChange={event => onChange([min, Math.max(Number(event.target.value), min)])}
                className={cn('slice-span-range absolute inset-0 w-full focus:z-30', minOnTop ? 'z-10' : 'z-20')} />
        </div>
        <div aria-hidden="true">
            <div className="relative mx-2 h-1">
                {buckets.map((bucket, index) => (
                    <span key={bucket.id}
                        className={cn('absolute top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full',
                            inRange(index) ? 'bg-[var(--brand-accent)]' : 'bg-slate-300 dark:bg-slate-600')}
                        style={{ left: `${percent(index)}%` }} />
                ))}
            </div>
            <div className="relative mx-2 mt-0.5 h-3 text-[10px] leading-[12px] text-theme-muted max-[359px]:hidden">
                {buckets.map((bucket, index) => (
                    <span key={bucket.id}
                        className={cn('absolute top-0 -translate-x-1/2 whitespace-nowrap',
                            inRange(index) ? 'text-theme-text' : 'text-theme-muted')}
                        style={{ left: `${percent(index)}%` }}>
                        {bucket.tick || bucket.label}
                    </span>
                ))}
            </div>
        </div>
    </div>;
}

export function AllFiltersPanel({ value, onChange, models = [], sort, onSortChange, onClearAll, resultCount }) {
    const update = patch => onChange({ ...value, ...patch });
    const toggleMulti = (key, item) => {
        if (item === '') { update({ [key]: [] }); return; }
        const current = value[key] || [];
        update({ [key]: current.includes(item) ? current.filter(entry => entry !== item) : [...current, item] });
    };
    const precisions = [...new Set(models.map(model => normalizePrecision(model.precision || model.dtype)).filter(Boolean))].sort();
    const currentPrecision = normalizePrecision(value.precision || '');
    if (currentPrecision && !precisions.includes(currentPrecision)) precisions.push(currentPrecision);
    precisions.sort();
    const shownCount = resultCount ?? 0;
    return <div className="space-y-5">
        <p role="status" className="text-xs text-theme-muted">{shownCount} model{shownCount === 1 ? '' : 's'}</p>
        <FilterGroup title="Input type">
            <MultiSelectDropdown variant="field" label="Input type" options={INPUT_MODALITIES} selected={new Set(value.inputTypes || [])} formatLabel={modalityLabel} emptyLabel="All input types" clearLabel="All input types" onChange={item => toggleMulti('inputTypes', item)} />
        </FilterGroup>
        <FilterGroup title="Output type">
            <MultiSelectDropdown variant="field" label="Output type" options={OUTPUT_MODALITIES} selected={new Set(value.outputTypes || [])} formatLabel={modalityLabel} emptyLabel="All output types" clearLabel="All output types" onChange={item => toggleMulti('outputTypes', item)} />
        </FilterGroup>
        <FilterGroup title="Context window">
            <BucketRangeSlider label="context window" buckets={CONTEXT_BUCKETS} value={value.contextWindow} onChange={contextWindow => update({ contextWindow })} />
        </FilterGroup>
        <FilterGroup title="Token limits">
            <BucketRangeSlider label="token limits" buckets={TOKEN_LIMIT_BUCKETS} value={value.tokenLimits} onChange={tokenLimits => update({ tokenLimits })} />
        </FilterGroup>
        <FilterGroup title="Precision">
            <div className="space-y-2">
                <Select aria-label="Filter by precision" value={currentPrecision} onChange={event => update({ precision: event.target.value })}>
                    <option value="">All precisions</option>
                    {precisions.map(precision => <option key={precision} value={precision}>{precision}</option>)}
                </Select>
                {!precisions.length && <p className="text-xs text-theme-muted">No precision values listed.</p>}
            </div>
        </FilterGroup>
        <FilterGroup title="Parameters">
            <BucketRangeSlider label="parameters" buckets={PARAMETER_BUCKETS} value={value.parameters} onChange={parameters => update({ parameters })} />
        </FilterGroup>
        <FilterGroup title="Sort">
            <Select aria-label="Sort models" value={sort} onChange={event => onSortChange(event.target.value)}>
                <option value="newest">Release date: newest first</option>
                <option value="oldest">Release date: oldest first</option>
                <option value="name">Name: A–Z</option>
            </Select>
        </FilterGroup>
        <Button type="button" variant="secondary" size="sm" onClick={onClearAll}>Clear all</Button>
    </div>;
}

export function PublisherFilter({ value = '', onChange, options = [], placeholder = 'publishers', defaultOpen = false, className }) {
    const [open, setOpen] = useState(Boolean(defaultOpen));
    const rootRef = useRef(null);
    const triggerRef = useRef(null);
    const listRef = useRef(null);
    const selected = options.find(option => option.value === value);
    const label = value ? selected?.label ?? value : placeholder;
    const choose = nextValue => {
        onChange?.(nextValue);
        setOpen(false);
        triggerRef.current?.focus();
    };
    useEffect(() => {
        if (!open) return undefined;
        const items = [...(listRef.current?.querySelectorAll('[role="option"]:not(:disabled)') || [])];
        (items.find(item => item.getAttribute('aria-selected') === 'true') || items[0])?.focus();
        const onPointerDown = event => { if (!rootRef.current?.contains(event.target)) setOpen(false); };
        const onKeyDown = event => { if (event.key === 'Escape') { setOpen(false); triggerRef.current?.focus(); } };
        document.addEventListener('pointerdown', onPointerDown);
        document.addEventListener('keydown', onKeyDown);
        return () => {
            document.removeEventListener('pointerdown', onPointerDown);
            document.removeEventListener('keydown', onKeyDown);
        };
    }, [open]);
    const onListKeyDown = event => {
        const items = [...(listRef.current?.querySelectorAll('[role="option"]:not(:disabled)') || [])];
        const index = items.indexOf(document.activeElement);
        const target = { ArrowDown: items[Math.min(index + 1, items.length - 1)], ArrowUp: items[Math.max(index - 1, 0)], Home: items[0], End: items.at(-1) }[event.key];
        if (target) { event.preventDefault(); target.focus(); } else if (event.key === 'Tab') setOpen(false);
    };
    const optionClass = active => cn('flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs transition-colors', active ? 'bg-theme-bg font-medium text-theme-text' : 'text-theme-text hover:bg-theme-bg');
    return (
        <div ref={rootRef} className={cn('relative min-w-0 w-48 shrink', className)}>
            <Button ref={triggerRef} type="button" variant="secondary" size="sm" aria-label="Filter by publisher" aria-haspopup="listbox" aria-expanded={open}
                onClick={() => setOpen(current => !current)}
                onKeyDown={event => { if (!open && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) { event.preventDefault(); setOpen(true); } }}
                className="h-9 w-full min-w-0 justify-between gap-2 bg-white py-0 font-sans text-sm font-normal hover:bg-white dark:bg-slate-900 dark:hover:bg-slate-900">
                <span className="truncate">{label}</span>
                <ChevronDown size={14} className={cn('shrink-0 transition', open && 'rotate-180')} aria-hidden="true" />
            </Button>
            {open && (
                <div ref={listRef} role="listbox" aria-label="Publishers" onKeyDown={onListKeyDown}
                    className="absolute left-0 z-30 mt-1 max-h-64 w-max min-w-full max-w-[min(24rem,calc(100vw-2rem))] overflow-auto rounded-lg border border-theme-border bg-theme-card py-1 shadow-lg">
                    <button type="button" role="option" aria-selected={value === ''} onClick={() => choose('')} className={optionClass(value === '')}>
                        <span className="min-w-0 flex-1 truncate">{placeholder}</span>
                    </button>
                    {options.map(option => (
                        <button key={option.value} type="button" role="option" aria-selected={option.value === value} onClick={() => choose(option.value)} className={optionClass(option.value === value)}>
                            <span className="min-w-0 flex-1 truncate">{option.label}</span>
                            <span className="ml-auto inline-flex min-w-6 shrink-0 items-center justify-center rounded-md border border-theme-border bg-theme-bg px-1.5 py-0.5 text-[11px] font-medium text-theme-muted">{option.count}</span>
                        </button>
                    ))}
                </div>
            )}
        </div>
    );
}

const MODEL_CARD_ACTION_HINT_MS = 4200; // matches 1.4s × 3 in index.css

export function ModelCard({ model, onSelect, onEdit, action, cacheStatus, cacheDisabled = false, cacheLabel = '' }) {
    const [hint, setHint] = useState({ active: false, nonce: 0 });
    const inputTypes = (model.inputTypes || []).map(modalityLabel).join(', ') || 'Not listed';
    const outputTypes = (model.outputTypes || []).map(modalityLabel).join(', ') || 'Not listed';
    const tokenLimits = typeof model.maxOutputTokens === 'number' && model.maxOutputTokens > 0
        ? `${formatTokenCount(model.maxOutputTokens)} output`
        : 'Not listed';
    const custom = model.source === 'custom';
    const actionLabel = custom ? 'Edit defaults' : 'Copy & customize';
    const EditIcon = custom ? Pencil : Copy;
    const actionPresentation = action?.kind === 'sync'
        ? { Icon: RefreshCw, verb: 'Sync' }
        : action?.kind === 'download'
            ? { Icon: Download, verb: 'Download' }
            : undefined;
    const CardActionIcon = actionPresentation?.Icon;
    const headerPadding = (onEdit || actionPresentation) ? 'pr-12' : undefined;
    const hasAction = Boolean(actionPresentation);
    const showCache = Boolean(cacheStatus);
    useEffect(() => {
        if (!hasAction) {
            // Reset the one-shot hint when the action disappears so it cannot replay when the action returns.
            // eslint-disable-next-line react-hooks/set-state-in-effect
            setHint(current => (current.active || current.nonce ? { active: false, nonce: 0 } : current));
        }
    }, [hasAction]);
    useEffect(() => {
        if (!hint.active) return undefined;
        const nonce = hint.nonce;
        const timer = setTimeout(() => {
            setHint(current => (current.active && current.nonce === nonce ? { ...current, active: false } : current));
        }, MODEL_CARD_ACTION_HINT_MS);
        return () => clearTimeout(timer);
    }, [hint.active, hint.nonce]);
    return (
        <div className="relative flex flex-col">
            <Button type="button" variant="catalogCard" aria-disabled={cacheDisabled ? 'true' : undefined}
                title={cacheDisabled ? cacheLabel : undefined}
                onClick={() => {
                    if (cacheDisabled) {
                        if (actionPresentation) setHint(current => ({ active: true, nonce: current.nonce + 1 }));
                        return;
                    }
                    onSelect(model);
                }}
                className={cn('group flex h-auto min-h-52 flex-col items-stretch justify-start gap-0 whitespace-normal rounded-lg p-5 text-left font-normal', cacheDisabled && 'aria-disabled:cursor-not-allowed aria-disabled:opacity-60')}>
                <div className={cn('flex items-start gap-3', headerPadding)}>
                    <img src={model.publisherIcon} alt={model.publisherName} title={model.publisherName} width={40} height={40} className="h-10 w-10 shrink-0 rounded-lg" />
                    <div className="min-w-0 flex-1">
                        <h2 className="truncate text-lg font-semibold text-slate-900 dark:text-white" title={model.name}>{model.name}</h2>
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{model.taskLabel || taskLabel(model.modelType)}</p>
                    </div>
                </div>
                <dl className="mt-5 grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-xs">
                    <dt className="font-semibold text-slate-500">Input type</dt><dd className="text-slate-700 dark:text-slate-200">{inputTypes}</dd>
                    <dt className="font-semibold text-slate-500">Output type</dt><dd className="text-slate-700 dark:text-slate-200">{outputTypes}</dd>
                    <dt className="font-semibold text-slate-500">Context window</dt><dd className="text-slate-700 dark:text-slate-200">{formatTokenCount(model.contextLength)}</dd>
                    <dt className="font-semibold text-slate-500">Token limits</dt><dd className="text-slate-700 dark:text-slate-200">{tokenLimits}</dd>
                    <dt className="font-semibold text-slate-500">Precision</dt><dd className="text-slate-700 dark:text-slate-200">{normalizePrecision(model.precision || model.dtype) || 'Not listed'}</dd>
                    <dt className="font-semibold text-slate-500">Parameters</dt><dd className="text-slate-700 dark:text-slate-200">{formatParameterCount(model.parametersB)}</dd>
                </dl>
                <span className={cn('mt-auto flex items-center gap-2 pt-3', showCache ? 'justify-between' : 'justify-end')}>
                    {showCache && (
                        <Badge tone={modelCacheStatusTone(cacheStatus)} size="sm" className="min-w-0">
                            <span className="min-w-0 truncate">{cacheLabel}</span>
                        </Badge>
                    )}
                    <Badge tone="neutral" size="sm" className="shrink-0">{custom ? 'Custom' : 'Built-in'}</Badge>
                </span>
            </Button>
            {(onEdit || actionPresentation) && (
                <div className="absolute right-3 top-4 z-10 flex flex-col items-center gap-0">
                    {onEdit && (
                        <Button type="button" size="icon" variant="ghost" aria-label={actionLabel} title={actionLabel} onClick={onEdit}
                            className="mt-0.5 h-8 w-8">
                            <EditIcon size={14} aria-hidden="true" />
                        </Button>
                    )}
                    {actionPresentation && (
                        <Button key={hint.nonce} type="button" size="icon" variant="ghost"
                            className={cn('h-8 w-8', hint.active && 'model-card-action-hint')}
                            aria-label={`${actionPresentation.verb} ${model.name}`}
                            title={`${actionPresentation.verb} ${model.name}`}
                            onClick={action.onClick}
                            onAnimationEnd={() => setHint(current => (current.active ? { ...current, active: false } : current))}>
                            <CardActionIcon size={15} aria-hidden="true" />
                        </Button>
                    )}
                </div>
            )}
        </div>
    );
}

export default function ModelMarketPage({ onNavigate, isActive = true }) {
    const { can } = useAuth();
    const catalog = useModelCatalog(isActive);
    const [editingModel, setEditingModel] = useState(undefined);
    const [selected, setSelected] = useState(() => {
        const saved = sessionStorage.getItem('prism_model_market_return_draft');
        if (!saved) return null;
        try { return MODELS.find(model => model.repository === JSON.parse(saved)?.model) || null; }
        catch { return null; }
    });
    const [search, setSearch] = useState(''), [publisher, setPublisher] = useState('');
    const [task, setTask] = useState(''), [sort, setSort] = useState('newest');
    const [filters, setFilters] = useState(emptyFilters), [filtersOpen, setFiltersOpen] = useState(false);
    const [name, setName] = useState(''), [description, setDescription] = useState('');
    const [cluster, setCluster] = useState(''), [clusters, setClusters] = useState([]);
    const [loadingClusters, setLoadingClusters] = useState(true);
    const [storage, setStorage] = useState(''), [volumes, setVolumes] = useState([]);
    const [volumesCluster, setVolumesCluster] = useState(''), [loadingStorage, setLoadingStorage] = useState(false);
    const [entriesState, setEntriesState] = useState({ target: '', status: 'idle', entries: [] });
    const [loadErrors, setLoadErrors] = useState({});
    const [formError, setFormError] = useState('');
    const clearLoadError = useCallback(source => setLoadErrors(current => (current[source] ? { ...current, [source]: '' } : current)), []);
    const recordLoadError = useCallback((source, message) => setLoadErrors(current => ({ ...current, [source]: message })), []);
    const loadError = ['clusters', 'providers', 'overview', 'volumes', 'entries'].map(key => loadErrors[key]).filter(Boolean).join('; ');
    const [mode, setMode] = useState('manual'), [draft, setDraft] = useState(null);
    const [objective, setObjective] = useState('balanced');
    const [placement, setPlacement] = useState('prefer-same-node'), [placementNode, setPlacementNode] = useState('');
    const [workload, setWorkload] = useState({ contextLength: '', maxAccelerators: '', concurrency: '', requestRate: '', inputTokens: '', outputTokens: '', ttftMs: '', tpotMs: '', sharedPrefixPercent: '', requestTtftMs: '', requestTpotMs: '' });
    const [allowAdmission, setAllowAdmission] = useState(false);
    const [loadTarget, setLoadTarget] = useState('concurrency');
    const [serving, setServing] = useState(() => defaultServing(selected));
    const [planner, setPlanner] = useState({ provider: '', prompt: '' }), [providers, setProviders] = useState([]);
    const [forbidden, setForbidden] = useState([]), [choices, setChoices] = useState([]);
    const [autoscaling, setAutoscaling] = useState(false);
    const [workloadInitiallyOpen, setWorkloadInitiallyOpen] = useState(false);
    const [previousPlans, setPreviousPlans] = useState([]);
    const [pendingCluster] = useState(() => consumePendingModelMarketCluster());
    const [hardware, setHardware] = useState(null);
    const cacheRequest = useRef(0);
    useEffect(() => {
        if (!selected) return;
        const saved = sessionStorage.getItem('prism_model_market_return_draft_values');
        sessionStorage.removeItem('prism_model_market_return_draft');
        sessionStorage.removeItem('prism_model_market_return_draft_values');
        if (!saved) { setName(deploymentName(selected)); return; }
        try {
            const values = JSON.parse(saved);
            setName(values.deployName || deploymentName(selected));
            setDescription(values.description || '');
            setCluster(values.cluster || '');
        } catch { setFormError('The saved model draft could not be restored. Choose deployment requirements again.'); }
    }, [selected]);
    const loadClusters = useCallback(async () => {
        try {
            const payload = await requestJson('/api/cluster/clusters');
            const items = payload.items || [];
            setClusters(items);
            clearLoadError('clusters');
            setCluster(current => current || (items.some(item => item.id === pendingCluster) ? pendingCluster : items.find(item => item.ready)?.id) || '');
        } catch (failure) { recordLoadError('clusters', failure.message); }
        finally { setLoadingClusters(false); }
    }, [pendingCluster, clearLoadError, recordLoadError]);
    useEffect(() => { if (isActive) loadClusters(); }, [loadClusters, isActive]);
    useEffect(() => {
        if (!isActive) return undefined;
        let active = true;
        listAIProviders().then(items => {
            if (!active) return;
            setProviders(items);
            clearLoadError('providers');
            setPlanner(current => (current.provider || !items.length ? current : { ...current, provider: items[0].id }));
        }).catch(failure => { if (active) recordLoadError('providers', `Unable to load AI providers: ${failure.message}`); });
        return () => { active = false; };
    }, [isActive, clearLoadError, recordLoadError]);
    useEffect(() => {
        if (!isActive || !selected || mode !== 'manual') return undefined;
        let active = true;
        const timer = setTimeout(() => {
            previewOptimizations({
                model: selected.repository, objective, maxAccelerators: workload.maxAccelerators,
                inputTokens: workload.inputTokens, outputTokens: workload.outputTokens,
                requiredFeatures: autoscaling ? ['autoscaling'] : [],
                forbiddenFeatures: autoscaling ? [...new Set([...forbidden, 'pd_disaggregation'])] : forbidden,
                availableAccelerators: hardware?.usableGpuCount,
            }).then(items => { if (active) setChoices(items); }).catch(() => { if (active) setChoices([]); });
        }, 300);
        return () => { active = false; clearTimeout(timer); };
    }, [isActive, selected, mode, objective, workload.maxAccelerators, workload.inputTokens, workload.outputTokens, autoscaling, forbidden, hardware?.usableGpuCount]);
    usePolling(loadClusters, { enabled: isActive });
    useEffect(() => {
        setHardware(null); setVolumes([]); setStorage(''); setPlacementNode(''); setVolumesCluster('');
    }, [cluster]);
    useEffect(() => {
        if (!cluster || !isActive) return undefined;
        let active = true;
        setLoadingStorage(true);
        requestJson(`/api/cluster/overview?clusterId=${encodeURIComponent(cluster)}`)
            .then(overview => {
                if (!active) return;
                setHardware(overview.kubernetes?.hardware || null);
                clearLoadError('overview');
            })
            .catch(failure => { if (active) recordLoadError('overview', failure.message); });
        listStorageVolumes({ clusterId: cluster, purpose: 'model-cache' }).then(items => {
            if (!active) return;
            setVolumes(items);
            setVolumesCluster(cluster);
            clearLoadError('volumes');
            setStorage(current => resolveModelCacheVolume(items, current));
        }).catch(failure => {
            if (!active) return;
            setVolumes([]); setVolumesCluster(''); setStorage('');
            recordLoadError('volumes', failure.message);
        }).finally(() => { if (active) setLoadingStorage(false); });
        return () => { active = false; };
    }, [cluster, isActive, clearLoadError, recordLoadError]);
    const cacheTarget = cluster && storage && volumesCluster === cluster ? `${cluster}\u0000${storage}` : '';
    const fetchCacheEntries = useCallback(async () => {
        if (!cacheTarget) return;
        const request = ++cacheRequest.current;
        try {
            const entries = await listModelCacheEntries({ clusterId: cluster, storageVolumeId: storage });
            if (request !== cacheRequest.current) return;
            setEntriesState({ target: cacheTarget, status: 'ready', entries });
            clearLoadError('entries');
        } catch (failure) {
            if (request !== cacheRequest.current) return;
            setEntriesState(previous => {
                if (previous.target === cacheTarget && ['ready', 'stale'].includes(previous.status)) {
                    return { target: cacheTarget, status: 'stale', entries: previous.entries || [] };
                }
                return { target: cacheTarget, status: 'error', entries: [] };
            });
            recordLoadError('entries', failure.message);
        }
    }, [cacheTarget, cluster, storage, clearLoadError, recordLoadError]);
    useEffect(() => {
        if (!isActive || !cacheTarget) {
            if (!cacheTarget) {
                setEntriesState({ target: '', status: 'idle', entries: [] });
                clearLoadError('entries');
            }
            return undefined;
        }
        clearLoadError('entries');
        setEntriesState({ target: cacheTarget, status: 'loading', entries: [] });
        fetchCacheEntries();
        return () => { cacheRequest.current += 1; };
    }, [isActive, cacheTarget, fetchCacheEntries, clearLoadError]);
    usePolling(fetchCacheEntries, { enabled: isActive && Boolean(cacheTarget), intervalMs: 10000 });
    const selectedCardState = selected ? modelCacheCardState({ cacheTarget, entriesState, model: selected }) : null;
    const cacheReady = selectedCardState?.status === 'ready';
    const checkingCache = selectedCardState?.status === 'checking';
    const choose = model => { setFormError(''); setSelected(model); setDescription(''); setDraft(null); setMode('manual'); setPreviousPlans([]); setServing(defaultServing(model)); setForbidden([]); setAllowAdmission(false); setAutoscaling(false); setWorkloadInitiallyOpen(false); };
    const syncSetupFromRun = run => {
        if (!run?.request) return;
        const restored = requirementsFromRun(run);
        const nextAutoscaling = autoscalingRequested(restored) || Boolean(run.configuration_plan?.source_draft?.autoscalingEnabled);
        const defaultMaxLen = standardRecommendation(selected, hardware).maxModelLen;
        const nextWorkload = {
            contextLength: run.request.max_model_len != null && run.request.max_model_len !== defaultMaxLen ? String(run.request.max_model_len) : '',
            maxAccelerators: restored.maxAccelerators,
            concurrency: restored.concurrency,
            requestRate: restored.requestRate,
            inputTokens: restored.inputTokens,
            outputTokens: restored.outputTokens,
            sharedPrefixPercent: restored.sharedPrefixPercent || '',
            ttftMs: restored.ttftMs,
            tpotMs: restored.tpotMs,
            requestTtftMs: restored.requestTtftMs || '',
            requestTpotMs: restored.requestTpotMs || '',
        };
        const nextAllowAdmission = !nextAutoscaling && Boolean(restored.allowStreamingAdmission);
        setAutoscaling(nextAutoscaling);
        setAllowAdmission(nextAllowAdmission);
        setWorkload(nextWorkload);
        if (restored.requestRate) setLoadTarget('requestRate');
        else if (restored.concurrency) setLoadTarget('concurrency');
        if (OBJECTIVES.some(item => item.value === restored.objective)) setObjective(restored.objective);
        setForbidden(restored.forbiddenFeatures || []);
        if (run.request.ai_provider_id || restored.plannerPrompt) {
            setPlanner(current => ({
                provider: run.request.ai_provider_id || current.provider,
                prompt: restored.plannerPrompt,
            }));
        }
        setWorkloadInitiallyOpen(nextAutoscaling || nextAllowAdmission || Object.values(nextWorkload).some(Boolean));
    };
    const begin = event => {
        event.preventDefault(); setFormError('');
        if (!cacheReady) { setFormError('The selected model must be ready in the selected model cache.'); return; }
        const invalid = Object.entries(workload).find(([key, value]) => {
            if (value === '' || (key === 'sharedPrefixPercent' && mode !== 'manual')) return false;
            if (key === 'requestRate') return !(Number(value) > 0);
            if (!/^[1-9]\d*$/.test(String(value))) return true;
            return key === 'sharedPrefixPercent' && Number(value) > 99;
        });
        if (invalid) { setFormError(invalid[0] === 'sharedPrefixPercent' ? 'sharedPrefixPercent must be a whole number between 1 and 99.' : `${invalid[0]} must be a positive ${invalid[0] === 'requestRate' ? '' : 'whole '}number.`); return; }
        if (!autoscaling && allowAdmission && !(workload.requestTtftMs && workload.requestTpotMs)) { setFormError('SLO-aware admission needs both the TTFT and TPOT request budgets.'); return; }
        if (mode === 'agentic' && !planner.provider) { setFormError('Agentic planning requires an AI provider. Add one under AI Providers, or use Manual.'); return; }
        const plannerPrompt = mode === 'agentic' ? planner.prompt.trim() : '';
        let vllmArguments;
        try { vllmArguments = servingArguments(serving, selected.vllmArguments || []); }
        catch (failure) { setFormError(failure.message); return; }
        const defaults = standardRecommendation(selected, hardware);
        const { contextLength, sharedPrefixPercent, requestTtftMs, requestTpotMs, ...limits } = workload;
        setDraft({
            planningAttemptId: crypto.randomUUID(),
            modelCatalogId: selected.id, modelCatalogVersion: selected.version, modelRevision: selected.revision, servingOverrides: { ...serving },
            model: selected.repository, modelTitle: selected.name, modelWeightGiB: selected.weightGiB || selected.sizeGiB,
            deploymentName: name, description, initialObjective: objective, clusterId: cluster, clusterName: clusters.find(item => item.id === cluster)?.name, storageVolumeId: storage, storageVolumeName: volumes.find(item => item.id === storage)?.name,
            contextLength: contextLength ? Number(contextLength) : defaults.maxModelLen, gpuMemoryUtilization: 0.9,
            maxNumSeqs: 256, maxNumBatchedTokens: 8192, vllmArguments,
            placementReplicas: placement, placementNodeLabel: placement === 'same-node' && placementNode ? { key: 'kubernetes.io/hostname', value: placementNode } : null,
            initialProvider: mode === 'agentic' ? planner.provider : '',
            initialRequirements: {
                ...Object.fromEntries(Object.entries(limits).filter(([, value]) => value !== '')),
                requiredFeatures: autoscaling ? ['autoscaling'] : [],
                ...(!autoscaling && allowAdmission ? { allowStreamingAdmission: true, requestTtftMs, requestTpotMs } : {}),
                ...(mode === 'agentic' ? { plannerPrompt } : { forbiddenFeatures: forbidden, sharedPrefixPercent }),
            },
        });
    };
    const activeAdvancedCount = advancedFilterCount(filters);
    const { options: publisherOptions } = publisherFacets(catalog.models, { search, task, sort, ...filters }, publisher);
    const taskValues = [...new Set(catalog.models.map(model => model.modelType).filter(Boolean))].sort((a, b) => taskLabel(a).localeCompare(taskLabel(b)));
    const filteredModels = filterCatalogModels(catalog.models, { search, publisher, task, sort, ...filters });
    const cardStates = new Map(filteredModels.map(model => [model.id, modelCacheCardState({ cacheTarget, entriesState, model })]));
    const models = orderCachedFirst(filteredModels, model => cardStates.get(model.id)?.status === 'ready');
    const totalModels = catalog.models.length;
    const hasAnyFilter = Boolean(search.trim() || publisher || task || activeAdvancedCount);
    const modelCountLabel = hasAnyFilter
        ? `${models.length} of ${totalModels} model${totalModels === 1 ? '' : 's'}`
        : `${totalModels} model${totalModels === 1 ? '' : 's'}`;
    const clearAllFilters = () => { setSearch(''); setPublisher(''); setTask(''); setFilters(emptyFilters()); };
    const canDownload = can('model-cache:entry:create') && can('model-cache:entry:read');
    const canSync = can('model-cache:entry:sync') && can('model-cache:entry:read');
    const canAddCustomModel = can('model-catalog:entry:create');
    const downloadModel = model => onNavigate('model-cache', { downloadModel: { clusterId: cluster, repoId: model.repository, revision: model.revision || 'main', storageVolumeId: storage } });
    const syncModelEntry = entry => onNavigate('model-cache', {
        clusterId: entry.clusterId || cluster,
        entryId: entry.id,
        syncModelCacheEntry: { entryId: entry.id },
    });
    const targetControls = (
        <div className="flex w-full min-w-0 flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-theme-border bg-theme-card px-3 py-2">
            <div role="group" aria-labelledby="model-market-cluster-label" className="flex min-w-0 flex-1 items-center gap-2 sm:flex-none">
                <Network size={14} aria-hidden="true" className="shrink-0 text-theme-muted" />
                <span id="model-market-cluster-label" className="shrink-0 text-xs font-medium text-theme-muted">Cluster</span>
                <PickerSelect aria-label="Cluster" className="min-w-0 flex-1 sm:w-44 sm:flex-none" value={cluster} onChange={setCluster}
                    placeholder={loadingClusters ? 'Loading clusters…' : clusters.length ? 'Select cluster' : 'No cluster connected'}
                    options={clusters.map(item => ({ value: item.id, label: item.name, detail: item.ready ? undefined : 'Not ready', disabled: !item.ready }))} />
            </div>
            <div role="group" aria-labelledby="model-market-storage-label" className="flex min-w-0 flex-1 items-center gap-2 sm:flex-none">
                <HardDrive size={14} aria-hidden="true" className="shrink-0 text-theme-muted" />
                <span id="model-market-storage-label" className="shrink-0 text-xs font-medium text-theme-muted">Model cache</span>
                {cluster
                    ? <StorageVolumeSelect aria-label="Model cache" className="min-w-0 flex-1 sm:w-52 sm:flex-none" value={storage} onChange={setStorage} volumes={volumes} loading={loadingStorage} placeholder="Select model cache" emptyLabel="No ready model-cache storage" />
                    : <p className="flex h-10 min-w-0 flex-1 items-center rounded-lg border border-dashed border-theme-border px-3 text-sm text-theme-muted sm:w-52 sm:flex-none">Select a cluster first</p>}
            </div>
            {canAddCustomModel && (
                <Button type="button" size="md" onClick={() => setEditingModel(null)} className="ml-auto h-10 shrink-0 py-0">Add custom model</Button>
            )}
        </div>
    );
    if (!selected) return <ModulePage contentClassName="flex flex-col gap-4 py-4 lg:py-5">
        <ModuleHeader icon={Database} title="Model Catalog" />
        {targetControls}
        <FormError message={catalog.error} />
        <FormError message={loadError} />
        {editingModel !== undefined && <CatalogModelEditor model={editingModel} canDelete={can('model-catalog:entry:delete')} onClose={() => setEditingModel(undefined)} onSaved={() => { setEditingModel(undefined); catalog.reload(); }} />}
        <div className="flex flex-nowrap items-center gap-2">
            <div className="flex min-w-0 items-center gap-2">
                <div className="w-72 min-w-0 shrink">
                    <Input className="h-9 min-w-0 py-0 font-sans text-sm font-normal" type="search" icon={Search} aria-label="Search models" value={search} onChange={event => setSearch(event.target.value)} placeholder="search" />
                </div>
                <PublisherFilter value={publisher} onChange={setPublisher} options={publisherOptions} />
                <div className="w-44 min-w-0 shrink">
                    <Select className="h-9 w-full min-w-0 py-0 font-sans text-sm font-normal" aria-label="Filter by task" value={task} onChange={event => setTask(event.target.value)}>
                        <option value="">tasks</option>
                        {taskValues.map(value => <option key={value} value={value}>{taskLabel(value)}</option>)}
                    </Select>
                </div>
                <Button type="button" variant="secondary" size="sm" className="h-9 shrink-0 py-0" onClick={() => setFiltersOpen(true)}>
                    <SlidersHorizontal size={14} aria-hidden="true" />
                    {activeAdvancedCount > 0 ? `All filters (${activeAdvancedCount})` : 'All filters'}
                </Button>
            </div>
            <div className="ml-auto flex shrink-0 items-center gap-2 whitespace-nowrap">
                <span role="status" className="text-sm text-theme-muted">{modelCountLabel}</span>
            </div>
        </div>
        <section className="grid gap-4 grid-cols-[repeat(auto-fill,minmax(min(100%,18rem),1fr))]">{models.map(model => {
            const canEdit = model.source === 'custom' ? can('model-catalog:entry:update') : can('model-catalog:entry:create');
            const cardState = cardStates.get(model.id);
            const actionKind = modelCacheActionKind(cardState.status);
            let action;
            if (actionKind === 'sync') {
                const entry = modelCacheSyncEntry(entriesState.entries, model);
                if (canSync && entry) action = { kind: 'sync', onClick: () => syncModelEntry(entry) };
            } else if (actionKind === 'download' && canDownload) {
                action = { kind: 'download', onClick: () => downloadModel(model) };
            }
            return <ModelCard key={model.id} model={model} onSelect={choose} onEdit={canEdit ? () => setEditingModel(model) : undefined}
                action={action}
                cacheStatus={cardState.status === 'unchecked' ? undefined : cardState.status}
                cacheDisabled={cardState.disabled} cacheLabel={cardState.label} />;
        })}{!models.length && <EmptyState className="col-span-full" icon={<Search size={22} aria-hidden="true" />} title="No matching models" message="Try changing the search, publisher, task, or filters." />}</section>
        {filtersOpen && <Modal isOpen={filtersOpen} onClose={() => setFiltersOpen(false)} title="All filters" variant="drawer" size="md"
            footer={<Button type="button" onClick={() => setFiltersOpen(false)}>Done</Button>}>
            <AllFiltersPanel value={filters} onChange={setFilters} models={catalog.models} sort={sort} onSortChange={setSort} onClearAll={clearAllFilters} resultCount={models.length} />
        </Modal>}
    </ModulePage>;
    const allowed = can('deployment:run:create');
    // Swap with the current plan so users can move back and forth without losing either.
    const restorePlan = run => {
        const previous = previousPlans.at(-1);
        if (!previous) return;
        setPreviousPlans(current => [...current.slice(0, -1), ...(draft && run?.id ? [{ mode, draft: { ...draft, resumeRunId: run.id } }] : [])]);
        setMode(previous.mode); setDraft(previous.draft);
    };
    const workloadField = (key, label, placeholder, max) => <label key={key} className="block text-xs font-medium text-theme-text">{label}<Input className="mt-1.5" type="number" min={key === 'requestRate' ? '0.01' : '1'} step={key === 'requestRate' ? 'any' : '1'} max={max} value={workload[key]} placeholder={placeholder} onChange={event => setWorkload(current => ({ ...current, [key]: event.target.value }))} /></label>;
    const customCount = Object.entries(workload).filter(([key, value]) => Boolean(value) && (mode === 'manual' || key !== 'sharedPrefixPercent')).length;
    const workloadDetail = [
        autoscaling && 'Automatic scaling on',
        customCount > 0 && `${customCount} custom value${customCount === 1 ? '' : 's'}`,
    ].filter(Boolean).join(' · ') || 'Using model and cluster defaults';
    let toolSummary = 'Check model parameters';
    try {
        const effective = new Map(servingArguments(serving).map(item => [item.name, item.value]));
        toolSummary = effective.get('enable-auto-tool-choice') === 'true' ? `Tool calling on · ${effective.get('tool-call-parser')}` : 'Tool calling off';
    } catch { /* Invalid settings are reported when the user generates a plan. */ }
    const restoreLabel = previousPlans.length ? `Back to ${previousPlans.at(-1).mode === 'manual' ? 'Manual' : 'Agentic'} plan` : '';
    const Workspace = mode === 'manual' ? ManualDeploymentWorkspace : AgenticDeploymentWorkspace;
    return <ModulePage contentClassName="mx-auto flex max-w-7xl flex-col gap-5">
        {!draft && <ModuleHeader icon={Rocket} title="Create deployment" />}
        {!draft && <Button className="self-start" variant="ghost" onClick={() => { setFormError(''); setSelected(null); setDraft(null); setPreviousPlans([]); }}><ArrowLeft size={15} />Model Catalog</Button>}
        {!allowed ? <EmptyState title="Your role cannot create deployments" message="Use an existing deployment or request deployment-create permission." action={<Button onClick={() => onNavigate('optimization-deployments')}>Open Deployments</Button>} /> : draft ? <>
            <Workspace key={`${mode}:${draft.clusterId}:${draft.model}:${draft.deploymentName}:${draft.planningAttemptId || 'initial'}`} mode={mode} embedded draft={draft} onBack={run => {
                if (run) syncSetupFromRun(run);
                if (run?.id) setPreviousPlans(current => [...current.filter(item => item.draft?.resumeRunId !== run.id), { mode, draft: { ...draft, resumeRunId: run.id } }]);
                setDraft(null);
            }}
                onSwitchToManual={mode === 'agentic' ? () => { setMode('manual'); setDraft({ ...draft, initialProvider: '', resumeRunId: undefined, planningAttemptId: crypto.randomUUID() }); } : undefined}
                onRestorePlan={previousPlans.length ? restorePlan : undefined} restoreLabel={restoreLabel} onDeploymentStarted={run => { sessionStorage.setItem(HIGHLIGHT_DEPLOYMENT_KEY, run?.request?.deployment_name || draft.deploymentName); onNavigate('optimization-deployments'); }} />
        </> : <form onSubmit={begin} onInvalid={event => event.target.closest('details')?.setAttribute('open', '')} className="space-y-5">
            {previousPlans.length > 0 && <Panel padding="sm" tone="soft" className="flex flex-wrap items-center justify-between gap-3 shadow-none"><span className="text-sm text-theme-muted">Your {previousPlans.at(-1).mode === 'manual' ? 'Manual' : 'Agentic'} plan is saved.</span><Button type="button" size="sm" variant="secondary" onClick={() => restorePlan()}><ArrowLeft size={14} />{restoreLabel}</Button></Panel>}
            <Panel id="deployment-target" padding="none" tone="soft">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-theme-border px-5 py-4">
                    <div className="flex min-w-0 items-center gap-3"><span className="deployment-mode-icon"><Box size={20} /></span><div className="min-w-0"><p className="text-xs font-semibold uppercase tracking-wider text-theme-muted">{[selected.family, selected.dtype, selected.weightGiB && `${selected.weightGiB} GiB`].filter(Boolean).join(' · ')}</p><h2 className="truncate text-xl font-semibold tracking-tight">{selected.name}</h2></div></div>
                    <span role="status">{!cluster ? null : loadingStorage || (checkingCache && !cacheReady) ? <Badge tone="info" size="md"><Spinner size="sm" />Checking model cache</Badge>
                        : cacheReady ? <Badge tone="success" size="md"><CheckCircle2 size={13} />Model cache ready</Badge>
                        : selectedCardState?.status === 'unavailable' ? <Badge tone="warning" size="md">Model cache unavailable</Badge>
                        : <Badge tone="warning" size="md">Model cache not ready</Badge>}</span>
                </div>
                <div className="grid gap-4 p-5 sm:grid-cols-2 xl:grid-cols-4">
                    <SetupField icon={<Server size={13} aria-hidden="true" />} label="Cluster"><PickerSelect aria-label="Cluster" value={cluster} onChange={setCluster} placeholder={clusters.length ? 'Select cluster' : 'No cluster connected'} options={clusters.map(item => ({ value: item.id, label: item.name, detail: item.ready ? undefined : 'Not ready', disabled: !item.ready }))} /></SetupField>
                    <SetupField icon={<Tag size={13} aria-hidden="true" />} label="Deployment name"><Input aria-label="Deployment name" required value={name} onChange={event => setName(event.target.value)} /></SetupField>
                    <SetupField icon={<HardDrive size={13} aria-hidden="true" />} label="Model cache">{cluster ? <StorageVolumeSelect aria-label="Model cache" value={storage} onChange={setStorage} volumes={volumes} loading={loadingStorage} placeholder="Select model cache" /> : <p className="deployment-setup-value text-theme-muted">Select a cluster first</p>}</SetupField>
                    <SetupField icon={<Network size={13} aria-hidden="true" />} label="Pod placement"><PodPlacementControl inline value={placement} onChange={setPlacement} clusterId={cluster} nodeName={placementNode} onNodeChange={setPlacementNode} listNodeLabels={listDeploymentNodeLabels} /></SetupField>
                </div>
                {!clusters.length && <div className="flex flex-wrap items-center justify-between gap-3 border-t border-theme-border px-5 py-3 text-sm"><span className="text-theme-muted">Connect a cluster to deploy.</span><Button type="button" size="sm" variant="secondary" onClick={() => onNavigate('clusters')}>Connect cluster<ArrowRight size={14} /></Button></div>}
                {cluster && !cacheReady && !loadingStorage && !checkingCache && <div className="flex flex-wrap items-center justify-between gap-3 border-t border-theme-border px-5 py-3 text-sm"><span className="text-theme-muted">Download {selected.repository} into this model cache before building a plan.</span>{canDownload && <Button type="button" size="sm" variant="secondary" onClick={() => downloadModel(selected)}>Prepare model cache<ArrowRight size={14} /></Button>}</div>}
            </Panel>
            <Panel id="deployment-mode" padding="none" aria-label="Planning mode">
                <div className="space-y-6 p-5 sm:p-6">
                    <section>
                    <p className="deployment-section-label">Planning mode</p>
                    <div className="mt-3 grid gap-3 md:grid-cols-2">
                        {[
                            ['manual', 'Manual', 'Rule-based plan, core optimizations on', <SlidersHorizontal key="manual" size={18} />,
                                <p key="body" className="text-sm text-theme-muted">Turns on the checked llm-d optimizations when compatible; P/D separation is Auto. Edit any setting before deploying.</p>],
                            ['agentic', 'Agentic', 'AI recommends a plan for your goal', <Sparkles key="agentic" size={18} />,
                                providers.length ? <p key="body" className="text-sm text-theme-muted">Chooses optimizations and topology for your goal and workload.</p>
                                    : <div key="body" className="space-y-2"><p className="text-sm text-theme-text">Requires an AI provider. Add an OpenAI-compatible provider in External providers, then return here.</p><Button type="button" size="sm" variant="secondary" onClick={event => { event.stopPropagation(); onNavigate('ai-providers'); }}>Add AI provider<ArrowRight size={14} /></Button></div>],
                        ].map(([id, label, hint, icon, body]) => {
                            const unavailable = id === 'agentic' && !providers.length;
                            return <div key={id} className={cn('deployment-mode-option', unavailable ? 'is-unavailable' : 'cursor-pointer', mode === id && 'is-selected')} onClick={() => { if (!unavailable) setMode(id); }}>
                                <Button type="button" variant="ghost" className="deployment-mode-head" aria-pressed={mode === id} disabled={unavailable} title={unavailable ? 'Add an AI provider to use Agentic planning.' : undefined} onClick={() => setMode(id)}>
                                    <span className="deployment-mode-radio" aria-hidden="true" />
                                    <span className="deployment-mode-icon">{icon}</span>
                                    <span className="min-w-0"><span className="block text-base font-semibold text-theme-text">{label}</span><span className="block text-xs font-normal text-theme-muted">{hint}</span></span>
                                </Button>
                                <div className="deployment-mode-body">{body}</div>
                            </div>;
                        })}
                    </div>
                    </section>
                    <section id="deployment-objective" className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-t border-theme-border pt-5">
                        <div className="min-w-0">
                            <p className="deployment-section-label">Optimize for</p>
                            <p className="mt-1 text-sm text-theme-muted">{OBJECTIVE_HINTS[objective]}</p>
                        </div>
                        <ToggleGroup value={objective} onChange={setObjective} options={OBJECTIVES} />
                    </section>
                    {mode === 'agentic' && <section id="deployment-planner" className="border-t border-theme-border pt-5">
                        <p className="deployment-section-label"><Sparkles size={13} aria-hidden="true" />AI planner</p>
                        <div className="mt-3 grid gap-4 md:grid-cols-[minmax(0,16rem)_minmax(0,1fr)]">
                            <div>
                                <label className="block text-xs font-medium text-theme-text">AI provider<Select className="mt-1.5" aria-label="AI provider" required value={planner.provider} onChange={event => setPlanner(current => ({ ...current, provider: event.target.value }))}>
                                    <option value="" disabled>Select an AI provider</option>
                                    {providers.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
                                </Select></label>
                                <button type="button" className="mt-1.5 text-xs text-orange-500 underline underline-offset-2 hover:text-orange-600" onClick={() => onNavigate('ai-providers')}>Open External providers</button>
                            </div>
                            <label className="block text-xs font-medium text-theme-text">Goal (optional)<Textarea className="mt-1.5" rows={3} maxLength={1800} value={planner.prompt} placeholder="For example: serve document analysis with long inputs and short responses." onChange={event => setPlanner(current => ({ ...current, prompt: event.target.value }))} /></label>
                        </div>
                    </section>}
                    <section className="border-t border-theme-border pt-5">
                    <p className="deployment-section-label">Optional settings</p>
                    <div className="deployment-options mt-3">
                    <details id="deployment-workload" className="deployment-workload" open={workloadInitiallyOpen || undefined}
                        onToggle={event => setWorkloadInitiallyOpen(event.currentTarget.open)}>
                        <OptionSummary icon={<SlidersHorizontal size={15} aria-hidden="true" />} title="Workload & limits"
                            detail={workloadDetail} />
                        <div className="deployment-workload-body space-y-4">
                            <WorkloadGroup title="Automatic scaling" hint="Dynamically adjust serving replicas based on live request load.">
                                <AutoscalingControl checked={autoscaling} onChange={setAutoscaling} />
                            </WorkloadGroup>
                            <WorkloadGroup title="Limits" hint="Concurrency sizes serving replicas from per-replica KV capacity; QPS is the AIC load target.">
                                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                                    {workloadField('contextLength', 'Context length (tokens)', `${(selected.contextLength ?? 4096).toLocaleString()} (model max)`)}
                                    {workloadField('maxAccelerators', 'Accelerator limit', hardware?.usableGpuCount != null ? `All ${hardware.usableGpuCount} free` : 'All free')}
                                    <div className="text-xs font-medium text-theme-text">
                                        <div className="flex flex-wrap items-center justify-between gap-2"><span>Load target</span><ToggleGroup size="xs" value={loadTarget} options={[{ value: 'concurrency', label: 'Concurrency' }, { value: 'requestRate', label: 'QPS' }]} onChange={target => { setLoadTarget(target); setWorkload(current => ({ ...current, concurrency: '', requestRate: '' })); }} /></div>
                                        <Input className="mt-1.5" type="number" aria-label={loadTarget === 'concurrency' ? 'Concurrent requests' : 'Request rate (QPS)'} min={loadTarget === 'requestRate' ? '0.01' : '1'} step={loadTarget === 'requestRate' ? 'any' : '1'} value={workload[loadTarget]} placeholder="Not set" onChange={event => setWorkload(current => ({ ...current, [loadTarget]: event.target.value }))} />
                                    </div>
                                </div>
                            </WorkloadGroup>
                            <WorkloadGroup title="Request shape" hint={mode === 'manual' ? 'With mean input and output tokens, AIC compares P/D with combined serving.' : 'The AI infers prefix reuse and prefill-heavy traffic from your goal and these token counts.'}>
                                <div className="grid gap-4 sm:grid-cols-2">
                                    {workloadField('inputTokens', 'Mean input tokens', 'Full context')}
                                    {workloadField('outputTokens', 'Mean output tokens', 'Full context')}
                                    {mode === 'manual' && <div>
                                        {workloadField('sharedPrefixPercent', 'Shared input prefix (%)', 'Automatic', 99)}
                                        <p className="mt-1 text-xs text-theme-muted">Optional: enter 1–99 to set the shared-prefix ratio for joint search. Blank workload fields use synthetic defaults. Simulated latency is not a deployment SLA.</p>
                                    </div>}
                                </div>
                            </WorkloadGroup>
                            <WorkloadGroup title="SLA targets" hint={mode === 'manual' ? 'AIC checks each candidate topology against the TTFT and TPOT targets; the plan shows whether the selected one meets them.' : 'Requirements, not predicted results. Blank targets stay unspecified.'}>
                                <div className="grid gap-4 sm:grid-cols-2">
                                    {workloadField('ttftMs', 'P95 TTFT target (ms)', 'No target')}
                                    {workloadField('tpotMs', 'P95 TPOT target (ms)', 'No target')}
                                </div>
                                <Checkbox className="mt-3" label="Allow SLO-aware admission for streaming clients" checked={!autoscaling && allowAdmission} disabled={autoscaling} onChange={event => setAllowAdmission(event.target.checked)} />
                                <p className="mt-1 text-xs text-theme-muted">{autoscaling ? 'Off while automatic scaling is on; in-flight scaling uses the baseline router.' : 'Lets predicted latency routing reject sheddable requests it cannot serve within the request budgets. This is permission, not a target, and does not enable autoscaling.'}</p>
                                {!autoscaling && allowAdmission && <div className="mt-3 grid gap-4 sm:grid-cols-2">
                                    {workloadField('requestTtftMs', 'Request TTFT budget (ms)', 'Required')}
                                    {workloadField('requestTpotMs', 'Request TPOT budget (ms)', 'Required')}
                                </div>}
                            </WorkloadGroup>
                            {(customCount > 0 || autoscaling || allowAdmission) && <Button type="button" size="xs" variant="ghost" onClick={() => { setWorkload(Object.fromEntries(Object.keys(workload).map(key => [key, '']))); setAutoscaling(false); setAllowAdmission(false); }}>Reset to defaults</Button>}
                        </div>
                    </details>
                    {mode === 'manual' && <details id="deployment-optimizations" className="deployment-workload">
                        <OptionSummary icon={<Layers size={15} aria-hidden="true" />} title="Optimizations"
                            detail={forbidden.length ? `${forbidden.length} turned off` : 'Core llm-d optimizations on'} />
                        <div className="deployment-workload-body space-y-3">
                            <p className="text-xs text-theme-muted">CPU KV offload and prefix-aware routing start selected as automatic optimizations for combined or split serving, not as requirements. Source and resource checks determine whether they are applied. Other checked optimizations follow the same compatibility checks; unchecked optimizations are excluded.</p>
                            <OptimizationChecklist choices={choices} forbidden={forbidden} onChange={setForbidden} locked={autoscaling ? ['pd_disaggregation'] : []} />
                        </div>
                    </details>}
                    <details id="deployment-serving" className="deployment-workload">
                        <OptionSummary icon={<Wrench size={15} aria-hidden="true" />} title="Model parameters"
                            detail={`${toolSummary} · ${JSON.stringify(serving) === JSON.stringify(defaultServing(selected)) ? 'Model defaults' : 'Deployment overrides'}`} />
                        <div className="deployment-workload-body space-y-4">
                            <ModelParametersForm value={serving} onChange={setServing} />
                            <p className="text-xs text-theme-muted">Changes apply only to this deployment. Catalog defaults stay unchanged.</p>
                            <Button type="button" size="xs" variant="ghost" onClick={() => setServing(defaultServing(selected))}>Restore model defaults</Button>
                        </div>
                    </details>
                    </div>
                    </section>
                </div>
                <div id="deployment-continue" className="flex flex-wrap items-center justify-between gap-3 border-t border-theme-border px-5 py-4">
                    <p className="text-sm text-theme-muted">Nothing is deployed until you confirm the reviewed plan.</p>
                    <Button type="submit" size="md" disabled={!cluster || !name || !cacheReady || checkingCache || !selected.vllmSupported || (mode === 'agentic' && !planner.provider)}>{mode === 'manual' ? 'Generate plan' : 'Generate plan with AI'}<ArrowRight size={15} /></Button>
                </div>
            </Panel>
            <FormError message={loadError} />
            <FormError message={formError} />
            {!selected.vllmSupported && <p role="alert">This model requires a runtime not supported by this workflow.</p>}
        </form>}
    </ModulePage>;
}
