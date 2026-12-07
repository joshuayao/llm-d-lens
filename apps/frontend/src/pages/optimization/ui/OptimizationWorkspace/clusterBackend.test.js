import assert from 'node:assert/strict';
import test from 'node:test';
import { loadClusterOverviewWithHardware, resetRestrictedClusterCache, waitForSoftwareDownloads } from './clusterBackend.js';

test('download polling reports intermediate and terminal states', async (t) => {
    const pending = {llmD:{state:'downloading'}};
    const ready = {llmD:{state:'ready'},llmDBenchmark:{state:'failed'}};
    let calls=0;
    t.mock.method(globalThis,'fetch',async url => { assert.match(url,/a%2Fb\/software-downloads$/); return Response.json(calls++ ? ready : pending); });
    const updates=[];
    assert.deepEqual(await waitForSoftwareDownloads('a/b',{intervalMs:0,onUpdate:s=>updates.push(s)}),ready);
    assert.deepEqual(updates,[pending,ready]);
});

test('download polling rejects timeout instead of retrying forever', async (t) => {
    t.mock.method(globalThis,'fetch',async () => Response.json({llmD:{state:'downloading'}}));
    await assert.rejects(waitForSoftwareDownloads('a',{timeoutMs:-1,intervalMs:0}),/Timed out/);
});

test('cluster lookup forwards caller cancellation', async (t) => {
    const { loadClusters } = await import('./clusterBackend.js');
    const controller = new AbortController();
    t.mock.method(globalThis, 'fetch', async (_url, options) => {
        assert.equal(options.signal, controller.signal);
        return Response.json({ items: [] });
    });
    assert.deepEqual(await loadClusters({ signal: controller.signal }), { items: [] });
});

test('software workflow starts once, reports progress and preserves unreturned paths', async t => {
    const { downloadClusterSoftware } = await import('./clusterBackend.js');
    const cluster = { id: 'a/b', llmDRepoPath: 'old-d', llmDBenchmarkRepoPath: 'old-b', name: 'cluster' };
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push({ url, options });
        return Response.json(options.method === 'POST' ? {} : { llmD: { state: 'ready', path: 'new-d' }, llmDBenchmark: { state: 'idle' } });
    });
    const updates = [];
    const result = await downloadClusterSoftware(cluster, { onUpdate: s => updates.push(s) });
    assert.deepEqual(result, { ...cluster, llmDRepoPath: 'new-d' });
    assert.equal(cluster.llmDRepoPath, 'old-d');
    assert.equal(calls.length, 2);
    assert.match(calls[0].url, /a%2Fb/);
    // The backend downloads the profile-pinned revisions; the body is empty.
    assert.deepEqual(JSON.parse(calls[0].options.body), {});
    assert.equal(updates.length, 1);
});

test('software workflow aggregates repository failures and stops on POST failure', async t => {
    const { downloadClusterSoftware } = await import('./clusterBackend.js');
    t.mock.method(globalThis, 'fetch', async (_url, options) => Response.json(options.method === 'POST' ? {} : {
        llmD: { state: 'failed', error: 'invalid ref' }, llmDBenchmark: { state: 'failed', error: 'unavailable' },
    }));
    await assert.rejects(downloadClusterSoftware({ id: 'a' }, {}), /llm-d download failed: invalid ref; llm-d-benchmark download failed: unavailable/);
    let calls = 0;
    t.mock.method(globalThis, 'fetch', async () => { calls++; return Response.json({ detail: 'Denied' }, { status: 403 }); });
    await assert.rejects(downloadClusterSoftware({ id: 'a' }, {}), /Denied/);
    assert.equal(calls, 1);
});

test('restricted node access reloads the overview with telemetry for hardware', async () => {
    resetRestrictedClusterCache();
    const calls = [];
    const loadOverview = async (clusterId, options = {}) => {
        calls.push([clusterId, options.includeTelemetry]);
        return options.includeTelemetry
            ? { kubernetes: { restrictedResources: ['nodes'], hardware: { gpuCount: 32 } } }
            : { kubernetes: { restrictedResources: ['nodes'], hardware: {} } };
    };
    const overview = await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.equal(overview.kubernetes.hardware.gpuCount, 32);
    assert.deepEqual(calls, [['cluster', undefined], ['cluster', true]]);
});

test('clusters that can list nodes keep the single fast overview request', async () => {
    resetRestrictedClusterCache();
    let calls = 0;
    const loadOverview = async () => {
        calls += 1;
        return { kubernetes: { restrictedResources: [], hardware: { accelerators: [] } } };
    };
    const overview = await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(overview.kubernetes.hardware.accelerators, []);
    assert.equal(calls, 1);
});

test('a preloaded restricted overview only performs the telemetry reload', async () => {
    resetRestrictedClusterCache();
    const calls = [];
    const loadOverview = async (clusterId, options = {}) => {
        calls.push([clusterId, options.includeTelemetry]);
        return { kubernetes: { restrictedResources: ['nodes'], hardware: { gpuCount: 2 } } };
    };
    const overview = await loadClusterOverviewWithHardware('cluster', {
        overview: { kubernetes: { restrictedResources: ['nodes'] } }, loadOverview,
    });
    assert.equal(overview.kubernetes.hardware.gpuCount, 2);
    assert.deepEqual(calls, [['cluster', true]]);
});

test('the restricted hardware fallback forwards the caller signal', async () => {
    resetRestrictedClusterCache();
    const controller = new AbortController();
    const signals = [];
    const loadOverview = async (_clusterId, options = {}) => {
        signals.push(options.signal);
        return { kubernetes: { restrictedResources: ['nodes'] } };
    };
    await loadClusterOverviewWithHardware('cluster', { signal: controller.signal, loadOverview });
    assert.deepEqual(signals, [controller.signal, controller.signal]);
});

test('a known-restricted cluster requests telemetry directly on later calls', async () => {
    resetRestrictedClusterCache();
    const calls = [];
    const telemetry = { kubernetes: { restrictedResources: ['nodes'], hardware: { gpuCount: 32 } } };
    const loadOverview = async (_clusterId, options = {}) => {
        calls.push(options.includeTelemetry);
        return options.includeTelemetry ? telemetry : { kubernetes: { restrictedResources: ['nodes'], hardware: {} } };
    };
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(calls, [undefined, true]);
    calls.length = 0;
    const overview = await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.equal(overview, telemetry);
    assert.deepEqual(calls, [true]);
});

test('the restricted memo self-heals when the cluster can list nodes again', async () => {
    resetRestrictedClusterCache();
    let restricted = true;
    const calls = [];
    const loadOverview = async (_clusterId, options = {}) => {
        calls.push(options.includeTelemetry);
        return restricted
            ? { kubernetes: { restrictedResources: ['nodes'], hardware: {} } }
            : { kubernetes: { restrictedResources: [], hardware: {} } };
    };
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(calls, [undefined, true]);
    restricted = false;
    calls.length = 0;
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(calls, [true]);
    calls.length = 0;
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(calls, [undefined]);
});

test('restricted knowledge is isolated per cluster', async () => {
    resetRestrictedClusterCache();
    const calls = [];
    const loadOverview = async (clusterId, options = {}) => {
        calls.push([clusterId, options.includeTelemetry]);
        return clusterId === 'a'
            ? { kubernetes: { restrictedResources: ['nodes'], hardware: {} } }
            : { kubernetes: { restrictedResources: [], hardware: {} } };
    };
    await loadClusterOverviewWithHardware('a', { loadOverview });
    calls.length = 0;
    await loadClusterOverviewWithHardware('b', { loadOverview });
    assert.deepEqual(calls, [['b', undefined]]);
    calls.length = 0;
    await loadClusterOverviewWithHardware('a', { loadOverview });
    assert.deepEqual(calls, [['a', true]]);
});

test('reset clears the restricted-cluster memo', async () => {
    resetRestrictedClusterCache();
    const calls = [];
    const loadOverview = async (_clusterId, options = {}) => {
        calls.push(options.includeTelemetry);
        return { kubernetes: { restrictedResources: ['nodes'], hardware: {} } };
    };
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    resetRestrictedClusterCache();
    calls.length = 0;
    await loadClusterOverviewWithHardware('cluster', { loadOverview });
    assert.deepEqual(calls, [undefined, true]);
});
