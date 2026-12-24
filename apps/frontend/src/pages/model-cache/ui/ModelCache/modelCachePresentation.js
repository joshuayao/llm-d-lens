// Presentation mapping for model cache entries returned by
// GET /api/v1/model-cache/entries. Kept free of JSX and network code so the
// same rules can be reused by the table, the download modal and the stat cards.

export const MODEL_CACHE_STATUS_OPTIONS = ['pending', 'downloading', 'ready', 'failed', 'deleting'];

const STATUS_TONES = {
    ready: 'border-emerald-400/30 bg-emerald-400/10 text-emerald-200',
    pending: 'border-amber-400/30 bg-amber-400/10 text-amber-200',
    downloading: 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200',
    failed: 'border-rose-400/30 bg-rose-400/10 text-rose-200',
    deleting: 'border-slate-400/30 bg-slate-400/10 text-slate-300',
    // Pseudo-status used only for display: a "ready" entry on a hostPath
    // volume where new cluster nodes were detected without this model's
    // content yet (see `hasPendingSync`/`effectiveModelCacheStatus`).
    attention: 'border-orange-400/30 bg-orange-400/10 text-orange-200',
};

const STATUS_DOT_CLASSES = {
    ready: 'bg-emerald-400',
    pending: 'bg-amber-400',
    downloading: 'bg-cyan-400',
    failed: 'bg-red-400',
    deleting: 'bg-slate-500',
    attention: 'bg-orange-400',
};

export function statusLabel(status) {
    if (!status) return 'UNKNOWN';
    return String(status).toUpperCase();
}

export function statusTone(status) {
    return STATUS_TONES[status] || STATUS_TONES.deleting;
}

export function statusDotClass(status) {
    return STATUS_DOT_CLASSES[status] || STATUS_DOT_CLASSES.deleting;
}

export function shortId(id) {
    return String(id || '').slice(-8);
}

// Human-readable name for the model source, e.g. "org/model@main".
export function sourceDisplayName(item) {
    if (!item?.source) return '—';
    if (item.source.kind === 'huggingface' && item.source.huggingface) {
        const { repoId, revision } = item.source.huggingface;
        return revision && revision !== 'main' ? `${repoId}@${revision}` : repoId;
    }
    if (item.source.kind === 'model-catalog' && item.source.modelCatalog) {
        return item.source.modelCatalog.catalogEntryId;
    }
    return '—';
}

// Repository/catalog identifier for a cached model source, used to look the
// entry up in the (frontend-only) Model Market catalog.
export function sourceRepository(item) {
    if (!item?.source) return '';
    if (item.source.kind === 'huggingface' && item.source.huggingface) {
        return item.source.huggingface.repoId || '';
    }
    if (item.source.kind === 'model-catalog' && item.source.modelCatalog) {
        return item.source.modelCatalog.catalogEntryId || '';
    }
    return '';
}

export function sourceKindLabel(kind) {
    if (kind === 'huggingface') return 'HuggingFace';
    if (kind === 'model-catalog') return 'Model catalog';
    return kind || '—';
}

// Aggregated node progress, e.g. "2/3 ready" for local-disk entries.
export function nodeProgressSummary(item) {
    const nodes = item?.nodeProgress || [];
    if (!nodes.length) return '—';
    const ready = nodes.filter((node) => node.status === 'ready').length;
    return `${ready}/${nodes.length} node${nodes.length === 1 ? '' : 's'} ready`;
}

// True when a hostPath-backed entry's `pendingSyncNodes` (computed at
// read-time from `node_progress` vs the cluster's current node list) is
// non-empty — i.e. new cluster nodes joined after this model became ready
// and never got a download job. See `compute_pending_sync` in
// llm_d_lens/model_cache/service.py.
export function hasPendingSync(item) {
    return Array.isArray(item?.pendingSyncNodes) && item.pendingSyncNodes.length > 0;
}

export function pendingSyncMessage(item) {
    const nodes = item?.pendingSyncNodes || [];
    if (!nodes.length) return '';
    const list = nodes.join(', ');
    return `${nodes.length} new node${nodes.length === 1 ? '' : 's'} joined the cluster and ${nodes.length === 1 ? "hasn't" : "haven't"} `
        + `downloaded this model yet: ${list}. Use Sync to download it onto ${nodes.length === 1 ? 'that node' : 'those nodes'}.`;
}

// Folds `pendingSyncNodes` drift into the entry's own status field so the
// status dot reflects that the model is not fully replicated across the
// cluster, mirroring `effectiveStorageStatus` on the Storage page.
export function effectiveModelCacheStatus(item) {
    if (!item) return 'deleting';
    if (item.status === 'ready' && hasPendingSync(item)) return 'attention';
    return item.status;
}

export function summarizeStatuses(items) {
    const summary = { total: items.length, ready: 0, pending: 0, downloading: 0, failed: 0, deleting: 0 };
    for (const item of items) {
        const status = item?.status;
        if (status && Object.prototype.hasOwnProperty.call(summary, status)) summary[status] += 1;
    }
    return summary;
}

export function clusterOptions(items) {
    return [...new Set(items.map((item) => item?.clusterId).filter(Boolean))].sort();
}

export function storageVolumeOptions(items) {
    return [...new Set(items.map((item) => item?.storageVolumeId).filter(Boolean))].sort();
}

// True when a model cache entry (already scoped to one storage volume) refers
// to the same Hugging Face repository revision as a Model Market entry.
export function matchesModelCacheModel(entry, model) {
    if (entry?.source?.kind !== 'huggingface') return false;
    const entryRepo = String(entry.source.huggingface?.repoId || '').trim().toLowerCase();
    const modelRepo = String(model?.repository || '').trim().toLowerCase();
    if (entryRepo !== modelRepo) return false;
    return (entry.source.huggingface?.revision || 'main') === (model?.revision || 'main');
}

function modelCacheEntryPriority(entry) {
    if (entry.status === 'ready') return hasPendingSync(entry) ? 1 : 0;
    if (entry.status === 'pending' || entry.status === 'downloading') return 2;
    if (entry.status === 'failed') return 3;
    if (entry.status === 'deleting') return 4;
    return null;
}

const MODEL_CACHE_AVAILABILITY = {
    0: { status: 'ready', label: 'In model cache' },
    1: { status: 'syncPending', label: 'Needs sync to new nodes' },
    2: { status: 'downloading', label: 'Downloading…' },
    3: { status: 'failed', label: 'Download failed' },
    4: { status: 'deleting', label: 'Removing from model cache' },
};

// Availability of a Model Market model within the currently selected model
// cache storage volume, given its loaded entries.
export function modelCacheAvailability(entries, model) {
    let bestPriority = null;
    for (const entry of entries || []) {
        if (!matchesModelCacheModel(entry, model)) continue;
        const priority = modelCacheEntryPriority(entry);
        if (priority === null) continue;
        if (bestPriority === null || priority < bestPriority) bestPriority = priority;
    }
    if (bestPriority === null) return { status: 'missing', label: 'Not in model cache' };
    return { ...MODEL_CACHE_AVAILABILITY[bestPriority] };
}

// Card-level state for a Model Market model's model cache badge/action. Both
// `ready` and `stale` snapshots compute availability from retained entries.
export function modelCacheCardState({ cacheTarget, entriesState, model, targetLoading = false }) {
    if (!cacheTarget) {
        return targetLoading
            ? { status: 'checking', label: 'Checking model cache…', disabled: true }
            : { status: 'unavailable', label: 'Model cache unavailable', disabled: true };
    }
    if (
        !entriesState
        || entriesState.target !== cacheTarget
        || entriesState.status === 'loading'
        || entriesState.status === 'idle'
    ) {
        return { status: 'checking', label: 'Checking model cache…', disabled: true };
    }
    if (entriesState.status === 'error') {
        return { status: 'unavailable', label: 'Model cache unavailable', disabled: true };
    }
    const { status, label } = modelCacheAvailability(entriesState.entries || [], model);
    return { status, label, disabled: status !== 'ready' };
}

// Resolves the selectable storage volume for a model cache target: keep the
// current one when it is ready, otherwise fall back to the first ready volume.
export function resolveModelCacheVolume(volumes, current) {
    if (!Array.isArray(volumes)) return '';
    const isReadyCurrent = volumes.some((volume) => volume?.id === current && volume?.status === 'ready');
    if (isReadyCurrent) return current;
    const firstReady = volumes.find((volume) => volume?.status === 'ready');
    return firstReady ? firstReady.id : '';
}

// Badge tone for a Model Market card's model cache availability state.
export function modelCacheStatusTone(status) {
    if (status === 'ready') return 'success';
    if (status === 'syncPending' || status === 'unavailable') return 'warning';
    if (status === 'downloading') return 'info';
    if (status === 'failed') return 'danger';
    return 'neutral';
}

// Which secondary card action the cache state offers: download, sync, or none.
export function modelCacheActionKind(status) {
    if (status === 'syncPending') return 'sync';
    if (['checking', 'ready', 'downloading'].includes(status || '')) return null;
    return 'download';
}

// Entry whose pending node sync the Model Catalog card's Sync action targets.
export function modelCacheSyncEntry(entries, model) {
    for (const entry of entries || []) {
        if (entry?.status === 'ready' && hasPendingSync(entry) && matchesModelCacheModel(entry, model)) return entry;
    }
    return null;
}

// Stable partition: cached models first, preserving the catalog order within
// each group and never mutating the input.
export function orderCachedFirst(models, isCached) {
    const cached = [];
    const others = [];
    for (const model of models || []) {
        if (isCached(model)) cached.push(model);
        else others.push(model);
    }
    return [...cached, ...others];
}

export { errorMessage } from '../../../../shared/lib/errorMessage';
