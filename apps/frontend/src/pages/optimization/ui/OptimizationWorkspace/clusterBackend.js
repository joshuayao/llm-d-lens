// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

import { requestJson as clusterRequest } from '../../../../shared/api/httpClient';

// Guarded execution calls return `{ body, token }` when the caller supplies
// `{ planHash, token }`; without those options they keep returning the plain
// body so existing callers are unchanged.
export function loadClusters({ signal } = {}) {
    return clusterRequest('/api/cluster/clusters', { signal });
}

export async function loadCluster(clusterId) {
    const payload = await loadClusters();
    const cluster = (payload?.items || []).find((item) => item.id === clusterId);
    if (!cluster) throw new Error(`Cluster ${clusterId} was not found`);
    return cluster;
}

export async function listLensHosts() {
    const payload = await clusterRequest('/api/cluster/lens-hosts');
    return Array.isArray(payload?.items) ? payload.items : [];
}

export function selectCluster(clusterId) {
    const query = new URLSearchParams({ clusterId });
    return clusterRequest(`/api/cluster/session?${query.toString()}`);
}

export function loadClusterOverview(clusterId, { signal, includeTelemetry = false } = {}) {
    const query = new URLSearchParams({ clusterId, includeTelemetry: String(includeTelemetry) });
    return clusterRequest(`/api/cluster/overview?${query.toString()}`, { signal });
}

// A restricted kubeconfig cannot list cluster-wide nodes, so the fast overview
// skips telemetry and reports no hardware. Remember which clusters are known to
// be restricted so later calls ask for telemetry directly: the fast request
// would evict the backend's restricted-cluster cache and repeat its kubectl
// probes before the telemetry request. Responses update the memo, so a cluster
// whose kubeconfig gains node access self-heals back to the fast path.
const restrictedNodeClusters = new Map();

/** Clear the restricted-cluster memo between tests. */
export function resetRestrictedClusterCache() {
    restrictedNodeClusters.clear();
}

function rememberNodeAccess(clusterId, overview) {
    if ((overview?.kubernetes?.restrictedResources || []).includes('nodes')) restrictedNodeClusters.set(clusterId, true);
    else restrictedNodeClusters.delete(clusterId);
    return restrictedNodeClusters.has(clusterId);
}

export async function loadClusterOverviewWithHardware(clusterId, { signal, overview, loadOverview = loadClusterOverview } = {}) {
    if (!overview && restrictedNodeClusters.has(clusterId)) {
        const telemetry = await loadOverview(clusterId, { signal, includeTelemetry: true });
        rememberNodeAccess(clusterId, telemetry);
        return telemetry;
    }
    const primary = overview ?? await loadOverview(clusterId, { signal });
    if (!rememberNodeAccess(clusterId, primary)) return primary;
    const telemetry = await loadOverview(clusterId, { signal, includeTelemetry: true });
    rememberNodeAccess(clusterId, telemetry);
    return telemetry;
}

export function loadModelSecrets(clusterId) {
    const query = new URLSearchParams({ clusterId });
    return clusterRequest(`/api/cluster/model-secrets?${query.toString()}`);
}

export async function openClusterSession(clusterId) {
    const payload = await selectCluster(clusterId);
    const sessionId = payload.sessionId || payload.session_id;
    if (!sessionId) throw new Error('The selected cluster did not return an active session');
    return sessionId;
}

export async function waitForSoftwareDownloads(clusterId, { onUpdate, timeoutMs = 300000, intervalMs = 2000 } = {}) {
    const deadline = Date.now() + timeoutMs;
    for (;;) {
        const status = await clusterRequest(`/api/cluster/clusters/${encodeURIComponent(clusterId)}/software-downloads`);
        onUpdate?.(status);
        const pending = ['llmD', 'llmDBenchmark'].some((key) => status[key]?.state === 'downloading');
        if (!pending) return status;
        if (Date.now() > deadline) {
            throw new Error('Timed out waiting for llm-d / llm-d-benchmark downloads to finish');
        }
        await new Promise((resolve) => setTimeout(resolve, intervalMs));
    }
}

export function loadStackVersions() {
    return clusterRequest('/api/v1/versions');
}

export function loadClusterKubernetesVersion(clusterId) {
    return clusterRequest(`/api/cluster/clusters/${encodeURIComponent(clusterId)}/kubernetes-version`);
}

export function loadClusterCrds(clusterId) {
    return clusterRequest(`/api/cluster/clusters/${encodeURIComponent(clusterId)}/crds`);
}

export function loadClusterLws(clusterId) {
    return clusterRequest(`/api/cluster/clusters/${encodeURIComponent(clusterId)}/lws`);
}

export async function downloadClusterSoftware(cluster, options = {}) {
    // The backend downloads the revisions pinned by the Lens stack profile; the
    // request body is intentionally empty.
    await clusterRequest(`/api/cluster/clusters/${encodeURIComponent(cluster.id)}/software-downloads`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
    });
    const status = await waitForSoftwareDownloads(cluster.id, options);
    const failed = ['llmD', 'llmDBenchmark'].filter((key) => status[key]?.state === 'failed');
    if (failed.length) {
        throw new Error(failed.map((key) => `${key === 'llmD' ? 'llm-d' : 'llm-d-benchmark'} download failed: ${status[key].error}`).join('; '));
    }
    return {
        ...cluster,
        llmDRepoPath: status.llmD?.path ?? cluster.llmDRepoPath,
        llmDBenchmarkRepoPath: status.llmDBenchmark?.path ?? cluster.llmDBenchmarkRepoPath,
    };
}
