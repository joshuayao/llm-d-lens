// API client for the Storage module (GET/POST/DELETE /api/v1/storage/...).
// Mirrors the fetch/error-handling conventions used by remoteDeployBackend.js.

import {
    executionHeaders,
    executionToken,
    postJson,
    requestJson,
    requestJsonWithMeta,
} from '../../../../shared/api/httpClient';
import { modelScanNotice } from './storagePresentation';

export async function listStorageVolumes({ clusterId, kind, status, purpose, query, signal } = {}) {
    const params = new URLSearchParams();
    if (clusterId) params.set('cluster_id', clusterId);
    if (kind) params.set('kind', kind);
    if (status) params.set('status', status);
    if (purpose) params.set('purpose', purpose);
    if (query) params.set('query', query);
    const suffix = params.size ? `?${params.toString()}` : '';
    const payload = await requestJson(`/api/v1/storage/volumes${suffix}`, { signal });
    if (!Array.isArray(payload.items)) throw new Error('Storage volume list response is invalid');
    return payload.items;
}

export async function getStorageVolume(volumeId, { signal } = {}) {
    const payload = await requestJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}`, { signal });
    return payload;
}

export async function getStorageResourceStatuses(volumeIds, { signal } = {}) {
    const params = new URLSearchParams();
    for (const volumeId of volumeIds) params.append('volume_id', volumeId);
    if (!params.size) return {};
    const payload = await requestJson(`/api/v1/storage/volume-resource-status?${params.toString()}`, { signal });
    if (!payload.items || typeof payload.items !== 'object' || Array.isArray(payload.items)) {
        throw new Error('Storage resource status response is invalid');
    }
    return payload.items;
}

export async function createStorageVolume(payload, execution) {
    const url = '/api/v1/storage/volumes';
    const request = {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    };
    if (execution === undefined) return requestJson(url, request);
    const { body, response } = await requestJsonWithMeta(url, {
        ...request,
        headers: executionHeaders(execution, request.headers),
    });
    return { body, token: executionToken(response) };
}

export async function deleteStorageVolume(volumeId, { keepModelFiles = false, keepKubernetesObjects = false } = {}) {
    const params = new URLSearchParams({
        keep_model_files: String(!!keepModelFiles),
        keep_kubernetes_objects: String(!!keepKubernetesObjects),
    });
    const payload = await requestJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}?${params.toString()}`, {
        method: 'DELETE',
    });
    // 202: deletion started, volume now `status: "deleting"` while Model Cache
    // entries/files are cascaded and the underlying PV/PVC are torn down in
    // the background. 204 is kept for backwards compatibility with older
    // deployments still running the previous synchronous-delete API.
    return payload;
}

// Rebaselines a `local-disk` volume's node-drift baseline to the cluster's
// current nodes, clearing the "new node detected" warning after an operator
// has manually confirmed/replicated the hostPath content onto it.
export async function acknowledgeStorageVolumeNodes(volumeId) {
    const payload = await requestJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}/acknowledge-nodes`, {
        method: 'POST',
    });
    return payload;
}

// Starts a ready model-cache volume scan for `hub/models--*` directories. The
// request returns 202 with the current scan state; poll the status endpoint for
// the final per-node outcomes.
export async function scanStorageVolumeModels(volumeId, { signal } = {}) {
    return requestJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}/scan-models`, {
        method: 'POST',
        signal,
    });
}

export async function getStorageVolumeModelScanStatus(volumeId, { signal } = {}) {
    return requestJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}/scan-models/status`, { signal });
}

export const MODEL_SCAN_POLL_MS = 2000;
export const MODEL_SCAN_MAX_FAILURES = 5;

// Polls a running scan until it reaches a terminal state. Follows the same
// bounded-retry shape as clusterPermissionBackend.waitForOperationProgress:
// 4xx (except an expired 404) stops immediately, transient failures back off
// and give up after MODEL_SCAN_MAX_FAILURES.
export async function waitForStorageModelScan(
    volumeId,
    initial,
    {
        poll,
        signal,
        sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
        isActive = () => !signal?.aborted,
        onProgress = () => {},
    } = {},
) {
    const pollStatus = poll || (() => getStorageVolumeModelScanStatus(volumeId, { signal }));
    let state = initial;
    let failures = 0;
    while (isActive() && state?.status === 'running') {
        await sleep(MODEL_SCAN_POLL_MS);
        if (!isActive()) return null;
        try {
            state = await pollStatus();
            failures = 0;
        } catch (error) {
            if (error?.name === 'AbortError' || !isActive()) return null;
            const status = Number(error?.status);
            if (Number.isFinite(status) && status >= 400 && status < 500) {
                // A 404 means the short-lived result expired; stop quietly.
                if (status === 404) return { ...(state || {}), status: 'expired' };
                throw error;
            }
            failures += 1;
            if (failures >= MODEL_SCAN_MAX_FAILURES) {
                const failure = new Error('Lost contact while waiting for the model scan.');
                failure.cause = error;
                throw failure;
            }
            await sleep(MODEL_SCAN_POLL_MS * failures);
            if (!isActive()) return null;
            continue;
        }
        if (!isActive()) return null;
        onProgress(state);
    }
    return state;
}

// Starts a scan, waits for it, and turns the result into one concise notice.
// Exposed separately so the page handler stays small and testable.
export async function performStorageModelScan(
    item,
    { start = scanStorageVolumeModels, wait = waitForStorageModelScan, signal, onProgress = () => {} } = {},
) {
    const initial = await start(item.id, { signal });
    const final = initial?.status === 'running'
        ? await wait(item.id, initial, { signal, isActive: () => !signal?.aborted, onProgress })
        : initial;
    if (!final) return null;
    return modelScanNotice(final, item.name);
}

export async function listStorageClasses({ clusterId, signal } = {}) {
    const params = new URLSearchParams({ cluster_id: clusterId || '' });
    const payload = await requestJson(`/api/v1/storage/storage-classes?${params.toString()}`, { signal });
    if (!Array.isArray(payload.items)) throw new Error('Storage class list response is invalid');
    return payload.items;
}

export async function listStorageNodes({ clusterId, signal } = {}) {
    const params = new URLSearchParams({ cluster_id: clusterId || '' });
    const payload = await requestJson(`/api/v1/storage/nodes?${params.toString()}`, { signal });
    if (!Array.isArray(payload.items)) throw new Error('Storage node list response is invalid');
    return payload.items;
}

export function preflightStorageVolumeCreate(payload) {
    return postJson('/api/v1/storage/volumes/preflight', payload);
}

export function verifyStorageVolumeCreate(payload) {
    return postJson('/api/v1/storage/volumes/verify-create', payload);
}

export function preflightStorageVolumeDelete(
    volumeId,
    { keepModelFiles = false, keepKubernetesObjects = false } = {},
) {
    return postJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}/delete-preflight`, {
        keepModelFiles: Boolean(keepModelFiles),
        keepKubernetesObjects: Boolean(keepKubernetesObjects),
    });
}

export function verifyStorageVolumeDelete(
    volumeId,
    { keepModelFiles = true, keepKubernetesObjects = false, confirmCleanup = false } = {},
) {
    return postJson(`/api/v1/storage/volumes/${encodeURIComponent(volumeId)}/verify-delete`, {
        keepModelFiles: Boolean(keepModelFiles),
        keepKubernetesObjects: Boolean(keepKubernetesObjects),
        confirmCleanup: Boolean(confirmCleanup),
    });
}
