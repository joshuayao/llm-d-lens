import { createBlueprint, blueprintClusterProfiles } from './blueprint';
import { compositionDefaults, compositionRequest, resolveCompositionDraft, compositionResult } from './compositionPolicy';
import { autoscalingPatch } from './deploymentSelection';
import { recommendOptimizations, DEFAULT_DEPLOYMENT_INTENT } from './optimizationPolicy';
import { generateSourceBundle, loadSourceCatalog } from '../../ui/inference-designer/sourceCompositionBackend';
import { rebaseFinalConfiguration } from './sourceParameters';
import { getHardwareProfiles } from '../../../clusters/ui/ClusterMonitoringStack/hardwareProfilesBackend';
import { loadClusterOverviewWithHardware } from '../../../optimization/ui/OptimizationWorkspace/clusterBackend';
import { listModelCacheEntries } from '../../../model-cache/ui/ModelCache/modelCacheBackend';
import { hasPendingSync, sourceRepository } from '../../../model-cache/ui/ModelCache/modelCachePresentation';
import { listStorageVolumes } from '../../../storage/ui/StorageManagement/storageManagementBackend';
import { postJson } from '../../../../shared/api/httpClient';
import { JOINT_SEARCH_EVIDENCE_ID } from '../../lib/agenticPresentation';

export const catalogCapability = id => ({
    prefix_cache: 'prefix', chunked_prefill: 'chunked', pd_disaggregation: 'transfer',
    prefix_routing: 'affinity', predicted_latency_routing: 'latency', external_kv_cache: 'cache',
    autoscaling: 'scaling', speculative_decoding: 'speculation',
}[id] || id);

/** Inverse of catalogCapability for the user-selectable optimizations only. */
export const requirementCapability = id => ({
    prefix: 'prefix_cache', chunked: 'chunked_prefill', transfer: 'pd_disaggregation', affinity: 'prefix_routing', cache: 'external_kv_cache',
    // The P/D KV transport exists only with Prefill / Decode separation.
    'kv-transport': 'pd_disaggregation',
    // The offload connector is a detail of KV cache offload, not an independent choice.
    'cache-implementation': 'external_kv_cache',
}[id]);

/** Joint candidates must be re-planned before a P/D toggle can change their serving topology. */
export function designerRequirement(id, draft, capabilities, jointCandidate) {
    if (id === 'cache') return undefined;
    if (id === 'transfer' && !jointCandidate && draft.capabilityOverrides?.transfer !== false
        && capabilities.some(item => item.id === 'index' && item.enabled)) return undefined;
    return requirementCapability(id);
}

// Bump the version whenever the backend composition adapter starts accepting new transports.
const UNSUPPORTED_KEY = 'lens-unsupported-source-combinations:v3';
// Rejections fixed by the pinned source transport, not by cluster state.
const SOURCE_FIXED_REJECTIONS = [/Adding CPU KV cache to P\/D is not supported for the/];

export function combinationKey(commit, accelerator, candidate) {
    if (!candidate.native_cpu_cache_gib || candidate.provider_ref !== 'pd-disaggregation') return null;
    return [commit, accelerator, candidate.provider_ref, candidate.guide_variant || '', 'cpu-cache'].join(':');
}

function knownUnsupported() {
    try { return JSON.parse(localStorage.getItem(UNSUPPORTED_KEY) || '{}'); } catch { return {}; }
}

function rememberUnsupported(result, candidates, commit, accelerator) {
    const known = knownUnsupported();
    for (const item of result.configuration_plan?.validation?.coverage?.rejected || []) {
        const candidate = candidates.find(entry => entry.id === item.candidate_id);
        const key = candidate && combinationKey(commit, accelerator, candidate);
        if (key && SOURCE_FIXED_REJECTIONS.some(pattern => pattern.test(item.reason))) known[key] = item.reason;
    }
    try { localStorage.setItem(UNSUPPORTED_KEY, JSON.stringify(known)); } catch { /* Skipping is an optimization only. */ }
}

const BARE_FLAGS = new Set(['enable-auto-tool-choice', 'enable-prefix-caching', 'enforce-eager']);

export function candidateCompositionDraft(run, candidate, catalog, profile, entry, volume, { strictTopology = false } = {}) {
    const requirements = run.request.requirements;
    const overrides = {};
    // Autoscaling is a Guide add-on applied below, not a capability switch.
    const autoscaling = requirements.required_features.includes('autoscaling');
    for (const id of requirements.required_features) if (id !== 'autoscaling') overrides[catalogCapability(id)] = true;
    for (const id of requirements.forbidden_features) overrides[catalogCapability(id)] = false;
    const guide = candidate.provider_ref === 'baseline-vllm' ? 'optimized-baseline' : candidate.provider_ref;
    // CPU cache is a donor component, not a second complete serving Guide.
    const selectedGuides = [guide === 'tiered-prefix-cache' ? 'optimized-baseline' : guide];
    const userChoices = new Set(Object.keys(overrides));
    const manual = run.request.planning_mode === 'manual';
    const joint = manual && candidate.evidence_ids?.includes(JOINT_SEARCH_EVIDENCE_ID);
    if (candidate.prefix_routing != null && overrides.affinity === undefined && (joint || !manual || candidate.prefix_routing)) {
        overrides.affinity = candidate.prefix_routing;
    }
    if (joint) {
        if (candidate.prefix_routing != null) overrides.index ??= candidate.prefix_routing;
        if (!candidate.native_cpu_cache_gib) overrides.cache ??= false;
        strictTopology = true;
    }
    if (candidate.native_cpu_cache_gib) {
        if (overrides.prefix === false || overrides.cache === false) throw new Error('CPU KV cache conflicts with a forbidden cache capability.');
        overrides.prefix = true;
        delete overrides.cache;
    }
    let draft = {
        ...createBlueprint(), sourceMode: true, sourceValidate: false,
        clusterId: requirements.cluster_id, model: run.request.model,
        modelCacheEntryId: entry.id, storageVolumeId: volume.id,
        profileId: profile.id, accelerator: profile.upstream_variant, image: '',
        sourceCommit: catalog.commit, sourceNamespace: volume.namespace || volume.dynamicPvc?.namespace || volume.localDisk?.namespace || volume.nfs?.namespace || 'lens-system',
        sourceVariables: compositionDefaults(catalog), selectedGuides, capabilityOverrides: overrides, guideChoices: {},
        candidateCapabilities: Object.keys(overrides).filter(id => !userChoices.has(id)),
        planningMode: 'manual',
        nativeCpuCacheGiB: candidate.native_cpu_cache_gib ?? undefined,
        deploymentIntent: { ...DEFAULT_DEPLOYMENT_INTENT, objective: requirements.objective,
            scenario: requirements.workload.prefillHeavy ? 'agent' : 'chat',
            contextLength: String(run.request.max_model_len), concurrency: String(run.request.max_num_seqs),
            maxDevices: requirements.hard_constraints.maxAccelerators == null ? '' : String(requirements.hard_constraints.maxAccelerators) },
        runtimeConfiguration: {
            profileId: profile.id, tp: candidate.tensor_parallel_size, replicas: candidate.replicas,
            prefillTp: candidate.prefill_tensor_parallel_size, prefillReplicas: candidate.prefill_replicas,
            maxModelLen: run.request.max_model_len, maxNumSeqs: run.request.max_num_seqs,
            maxNumBatchedTokens: run.request.max_num_batched_tokens, gpuMemoryUtilization: run.request.gpu_memory_utilization,
            podPlacement: run.request.placement_replicas || 'prefer-same-node',
            nodeLabel: run.request.placement_node_label || undefined,
            // Source overrides render an empty value as a bare flag; the legacy path spells it "true".
            customParameters: run.request.vllm_arguments.map(item => ({ ...item, name: BARE_FLAGS.has(item.name) && item.value === 'false' ? `no-${item.name}` : item.name, value: BARE_FLAGS.has(item.name) && ['true', 'false'].includes(item.value) ? '' : item.value, target: 'both', kind: 'argument' })),
        },
    };
    if (autoscaling) draft = { ...draft, ...autoscalingPatch(draft, true) };
    if (guide === 'predicted-latency-routing') {
        draft.sourceVariables[guide] = { ...draft.sourceVariables[guide], SLO_AWARE: candidate.streaming_admission ? 'true' : 'false' };
    }
    if (candidate.guide_variant) draft.sourceVariables[guide] = {
        ...draft.sourceVariables[guide], MODEL_SERVER: 'vllm', VARIANT: candidate.guide_variant,
    };
    draft = { ...draft, ...recommendOptimizations(catalog, draft, profile, { strictTopology }) };
    return resolveCompositionDraft(catalog, draft);
}

/** Choose the message for an empty accelerator list from the overview's access flags. */
export function acceleratorProfileError(overview) {
    const kubernetes = overview?.kubernetes || {};
    const restriction = kubernetes.restrictedResources || [];
    if (restriction.includes('nodes') && (kubernetes.telemetrySource === 'unavailable' || kubernetes.prometheusReachable === false)) {
        return "This kubeconfig cannot list nodes and Prometheus is unreachable, so Lens cannot detect accelerators. Check the cluster's monitoring, then retry.";
    }
    return 'Select a supported accelerator profile for this cluster, then retry resource generation.';
}

export async function renderDeploymentPlan(run, { compare = false, editedDraft, profileId, onProgress } = {}) {
    const clusterId = run.request.requirements.cluster_id;
    onProgress?.('Loading the pinned Guide catalog, hardware profiles and model cache.');
    const [catalog, hardware, overview, entries, volumes] = await Promise.all([
        loadSourceCatalog(clusterId), getHardwareProfiles(), loadClusterOverviewWithHardware(clusterId),
        listModelCacheEntries({ clusterId, storageVolumeId: run.request.storage_volume_id }),
        listStorageVolumes({ clusterId }),
    ]);
    const profiles = blueprintClusterProfiles(overview, hardware.profiles || []);
    const selectedProfile = editedDraft?.profileId || profileId || run.configuration_plan?.source_draft?.profileId;
    const profile = profiles.find(item => item.id === selectedProfile) || (!selectedProfile && profiles.length === 1 ? profiles[0] : null);
    if (!profile?.upstream_variant) throw Object.assign(new Error(acceleratorProfileError(overview)), { profiles });
    const entry = entries.find(item => item.status === 'ready' && !hasPendingSync(item)
        && sourceRepository(item).toLowerCase() === run.request.model.toLowerCase()
        && (!run.request.model_revision || (item.source?.huggingface?.revision || 'main') === run.request.model_revision) && item.storageVolumeId === run.request.storage_volume_id);
    const volume = volumes.find(item => item.id === entry?.storageVolumeId && item.status === 'ready');
    if (!entry || !volume) throw new Error('The selected cached model is no longer ready and synchronized.');
    const candidates = compare ? run.candidates : run.candidates.filter(item => item.id === run.selected_candidate.id);
    let retriableGenerated = false;
    const known = knownUnsupported();
    const proposalsFor = strictTopology => Promise.all(candidates.map(async candidate => {
        try {
            const savedDraft = editedDraft || run.configuration_plan?.source_candidates?.[candidate.id]?.draft
                || (candidate.id === run.selected_candidate.id ? run.configuration_plan?.source_draft : null);
            const skipped = !savedDraft && known[combinationKey(catalog.commit, profile.upstream_variant, candidate)];
            if (skipped) return { candidate_id: candidate.id, error: skipped };
            if (!savedDraft && !(run.request.planning_mode === 'manual' && candidate.evidence_ids?.includes(JOINT_SEARCH_EVIDENCE_ID))) {
                retriableGenerated = true;
            }
            let draft = savedDraft ? resolveCompositionDraft(catalog, savedDraft)
                : candidateCompositionDraft(run, candidate, catalog, profile, entry, volume, { strictTopology });
            if (draft.sourceCommit !== catalog.commit) throw new Error('The source revision changed. Rebuild the plan before editing.');
            if (draft.finalConfiguration) {
                const base = await generateSourceBundle({ ...draft, finalConfiguration: undefined, sourceValidate: false });
                draft = { ...draft, finalConfiguration: rebaseFinalConfiguration(draft.finalConfiguration, base) };
            }
            return { candidate_id: candidate.id, draft, composition: compositionRequest(draft, run.request.cluster_session_id) };
        } catch (error) {
            return { candidate_id: candidate.id, error: error.message };
        }
    }));
    const submit = async strictTopology => {
        const result = await postJson(`/api/agentic-deployments/${encodeURIComponent(run.id)}/composition`, {
            revision: run.revision, compare, candidates: await proposalsFor(strictTopology),
        });
        rememberUnsupported(result, candidates, catalog.commit, profile.upstream_variant);
        return result;
    };
    try {
        onProgress?.(`Rendering ${candidates.length} candidate configuration${candidates.length === 1 ? '' : 's'} with Helm/Kustomize on the server and checking cluster resources.`);
        return await submit(false);
    } catch (error) {
        // A replaced serving recipe may fail source checks; retry once with the sized recipe kept.
        if (!retriableGenerated) throw error;
        onProgress?.('A Guide recipe failed its checks; retrying with the sized serving recipe kept.');
        return submit(true);
    }
}

export function deploymentPlanManifest(plan) {
    if (plan?.source_bundle) return plan.source_bundle.files?.find(item => item.name === 'deployment.yaml')?.content || '';
    return plan?.configuration?.content?.officialGuide?.renderedManifest || '';
}

export function deploymentEditorSnapshot(run) {
    const plan = run.configuration_plan;
    if (!plan?.source_bundle || !plan.source_draft) throw new Error('Generate the current source composition before editing.');
    const candidate = run.selected_candidate;
    const jointCandidate = candidate?.evidence?.includes(JOINT_SEARCH_EVIDENCE_ID) ? candidate : undefined;
    return { draft: plan.source_draft, result: compositionResult(plan.source_bundle, plan.source_draft), jointCandidate };
}
