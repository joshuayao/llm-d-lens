import assert from 'node:assert/strict';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

import { AuthContext } from '../../../auth/AuthContext';
import { StorageVolumeTable } from './StorageVolumeTable';
import {
    MODEL_SCAN_MAX_FAILURES,
    getStorageVolumeModelScanStatus,
    performStorageModelScan,
    scanStorageVolumeModels,
    waitForStorageModelScan,
} from './storageManagementBackend';
import { modelScanNotice } from './storagePresentation';

const VOLUME = {
    id: 'storage-1',
    clusterId: 'cluster-1',
    name: 'a100-model-cache',
    kind: 'local-disk',
    status: 'ready',
    capacity: '100Gi',
    readOnly: false,
    purposes: ['model-cache'],
    localDisk: { hostPath: '/mnt/disk5/HF_CACHE' },
};

const RUNNING = { status: 'running', imported: 0, nodes: [], startedAt: '2026-01-01T00:00:00Z', finishedAt: null };

function renderTable({ permissions = ['storage:volume:scan', 'storage:volume:delete'], status = 'ready' } = {}) {
    return renderToStaticMarkup(
        React.createElement(
            AuthContext.Provider,
            {
                value: {
                    principal: { userId: 'user-1' },
                    can: (permission) => permissions.includes(permission),
                },
            },
            React.createElement(StorageVolumeTable, {
                items: [{ ...VOLUME, status }],
                clusterNameById: { 'cluster-1': 'Cluster 1' },
                onDelete: () => {},
                onScan: () => {},
            }),
        ),
    );
}

test('model-cache volumes show a scan action when the user has storage:volume:scan', () => {
    const html = renderTable();
    assert.match(html, /aria-label="Scan a100-model-cache for models"/);
    assert.match(html, /title="Scan for models"/);
});

test('the scan action is hidden without storage:volume:scan', () => {
    const html = renderTable({ permissions: ['storage:volume:delete'] });
    assert.doesNotMatch(html, /aria-label="Scan a100-model-cache for models"/);
    assert.match(html, /aria-label="Delete a100-model-cache"/);
});

test('the scan action is disabled until the volume is ready', () => {
    const html = renderTable({ status: 'pending' });
    assert.match(html, /aria-label="Scan a100-model-cache for models"[^>]*disabled/);
    assert.match(html, /Scan available when the volume is ready/);
});

test('scanStorageVolumeModels POSTs the scan endpoint and returns the running state', async () => {
    const calls = [];
    const previousFetch = globalThis.fetch;
    globalThis.fetch = async (url, options) => {
        calls.push({ url: String(url), options });
        return new Response(JSON.stringify(RUNNING), { headers: { 'Content-Type': 'application/json' } });
    };
    try {
        const result = await scanStorageVolumeModels('storage-1');
        assert.equal(calls.length, 1);
        assert.equal(calls[0].url, '/api/v1/storage/volumes/storage-1/scan-models');
        assert.equal(calls[0].options.method, 'POST');
        assert.deepEqual(result, RUNNING);
    } finally {
        globalThis.fetch = previousFetch;
    }
});

test('getStorageVolumeModelScanStatus GETs the status endpoint', async () => {
    const calls = [];
    const previousFetch = globalThis.fetch;
    globalThis.fetch = async (url, options) => {
        calls.push({ url: String(url), options });
        return new Response(JSON.stringify({ ...RUNNING, status: 'completed' }), {
            headers: { 'Content-Type': 'application/json' },
        });
    };
    try {
        const result = await getStorageVolumeModelScanStatus('storage-1');
        assert.equal(calls.length, 1);
        assert.equal(calls[0].url, '/api/v1/storage/volumes/storage-1/scan-models/status');
        assert.equal(result.status, 'completed');
    } finally {
        globalThis.fetch = previousFetch;
    }
});

test('waitForStorageModelScan polls until the scan reaches a terminal state', async () => {
    const completed = {
        status: 'completed',
        imported: 1,
        nodes: [{ node: 'node-a', status: 'ready' }],
        startedAt: RUNNING.startedAt,
        finishedAt: '2026-01-01T00:01:00Z',
    };
    let calls = 0;
    const progress = [];

    const final = await waitForStorageModelScan('storage-1', RUNNING, {
        poll: async () => {
            calls += 1;
            return completed;
        },
        sleep: async () => {},
        onProgress: (state) => progress.push(state.status),
    });

    assert.equal(calls, 1);
    assert.equal(final.status, 'completed');
    assert.equal(final.imported, 1);
    assert.deepEqual(progress, ['completed']);
});

test('waitForStorageModelScan retries transient failures and then succeeds', async () => {
    let calls = 0;
    const final = await waitForStorageModelScan('storage-1', RUNNING, {
        poll: async () => {
            calls += 1;
            if (calls < 3) {
                const error = new Error('temporarily unavailable');
                error.status = 503;
                throw error;
            }
            return { ...RUNNING, status: 'completed', imported: 1 };
        },
        sleep: async () => {},
    });

    assert.equal(calls, 3);
    assert.equal(final.status, 'completed');
});

test('waitForStorageModelScan stops after bounded transient failures', async () => {
    let calls = 0;
    await assert.rejects(
        waitForStorageModelScan('storage-1', RUNNING, {
            poll: async () => {
                calls += 1;
                const error = new Error('unavailable');
                error.status = 503;
                throw error;
            },
            sleep: async () => {},
        }),
        /Lost contact while waiting for the model scan/,
    );
    assert.equal(calls, MODEL_SCAN_MAX_FAILURES);
});

test('waitForStorageModelScan stops quietly when the short-lived result expires', async () => {
    const final = await waitForStorageModelScan('storage-1', RUNNING, {
        poll: async () => {
            const error = new Error('gone');
            error.status = 404;
            throw error;
        },
        sleep: async () => {},
    });

    assert.equal(final.status, 'expired');
});

test('aborting the scan, as on unmount, stops polling', async () => {
    const controller = new AbortController();
    let calls = 0;

    const final = await waitForStorageModelScan('storage-1', RUNNING, {
        signal: controller.signal,
        poll: async () => {
            calls += 1;
            return { ...RUNNING, status: 'running' };
        },
        sleep: async () => {
            controller.abort();
        },
    });

    assert.equal(final, null);
    assert.equal(calls, 0);
});

test('performStorageModelScan starts the scan, waits for the outcome, and keeps the imported count on partial results', async () => {
    const started = [];
    const start = async (volumeId) => {
        started.push(volumeId);
        return RUNNING;
    };
    const wait = async (volumeId, initial, options) => {
        assert.equal(volumeId, 'storage-1');
        assert.equal(initial.status, 'running');
        options.onProgress({ ...RUNNING, status: 'running' });
        return {
            status: 'partial',
            imported: 3,
            nodes: [{ node: 'skyocean', status: 'timeout' }],
        };
    };

    const notice = await performStorageModelScan(
        { id: 'storage-1', name: 'a100-model-cache' },
        { start, wait, onProgress: () => {} },
    );

    assert.deepEqual(started, ['storage-1']);
    assert.equal(notice, 'Imported 3 models; scan timed out on skyocean');
});

test('performStorageModelScan returns null when the scan is aborted on unmount', async () => {
    const controller = new AbortController();

    const notice = await performStorageModelScan(
        { id: 'storage-1', name: 'a100-model-cache' },
        {
            signal: controller.signal,
            start: async () => RUNNING,
            wait: async () => {
                controller.abort();
                return null;
            },
        },
    );

    assert.equal(notice, null);
});

test('model scan results become concise imported, timeout, and partial messages', () => {
    assert.equal(
        modelScanNotice({ imported: 2, nodes: [{ node: 'node-a', status: 'ready' }] }),
        'Imported 2 models',
    );
    assert.equal(
        modelScanNotice({ imported: 1, nodes: [{ node: 'node-a', status: 'ready' }] }),
        'Imported 1 model',
    );
    assert.equal(
        modelScanNotice({ imported: 0, nodes: [{ node: 'skyocean', status: 'timeout' }] }),
        'Scan timed out on skyocean',
    );
    assert.equal(
        modelScanNotice({ imported: 2, nodes: [{ node: 'node-a', status: 'ready' }, { node: 'skyocean', status: 'timeout' }] }),
        'Imported 2 models; scan timed out on skyocean',
    );
    assert.equal(
        modelScanNotice({ imported: 0, nodes: [{ node: '*', status: 'failed' }] }, 'a100-model-cache'),
        'Scan failed on a100-model-cache',
    );
});
