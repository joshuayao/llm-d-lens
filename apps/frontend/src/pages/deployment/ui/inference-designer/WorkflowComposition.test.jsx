import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { DeploymentSummary } from '../AgenticDeploymentWorkspace';
import { MeasuredOptimizationControls } from '../MeasuredOptimizationControls';
import { InferenceGuidePresets } from './InferenceGuidePresets';
import { InferenceSourceComposer } from './InferenceSourceComposer';
import { InferenceSliceParameters } from './InferenceSliceParameters';
import { InferenceParameterField, ParameterGroups } from './InferenceParameterField';
import { InferenceParameterInput } from './InferenceParameterInput';
import { createBlueprint } from '../../model/inference-designer/blueprint';
import { deploymentCapacityContext, formatTpCapacityIssue } from '../../model/inference-designer/sliceLayout';

const endpoint = { value: 'models/inference:8000' };
const run = {
    status: 'awaiting_approval', request: { requirements: {}, execution_policy: { allow_trials: true } },
    selected_candidate: { id: 'a', replicas: 1, tensor_parallel_size: 1 },
    candidates: [{ id: 'a', deployable: true, required_gpus: 1, provider_ref: 'legacy-seed' }],
    configuration_plan: {
        source_bundle: { files: [{ name: 'deployment.yaml', content: 'manifest' }] }, source_candidates: { a: { endpoints: [endpoint] } }, endpoints: [endpoint],
        validation: { status: 'resources_checked' }, resource_estimate: { accelerators: 1 },
        configuration: { checksum: 'checked', content: { officialGuide: { renderedManifest: 'manifest' } } },
    },
};

test('source confirmation requires an explicitly selected reviewed inference Service', () => {
    const render = props => renderToStaticMarkup(<DeploymentSummary run={run} draft={{ clusterName: 'Fixture', storageVolumeId: 'cache' }} {...props} />);
    assert.match(render({}), /Inference Service/);
    assert.match(render({}), /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
    assert.doesNotMatch(render({ endpoint: endpoint.value }), /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
    assert.match(render({ endpoint: endpoint.value, editing: true }), /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
});

test('source benchmark controls do not create hidden cache variants or use seed identities', () => {
    const html = renderToStaticMarkup(<MeasuredOptimizationControls run={run} />);
    assert.match(html, /Check all source candidates/);
    assert.match(html, /Source configuration 1/);
    assert.doesNotMatch(html, /legacy-seed|Optional CPU cache composition/);
    assert.match(html, /no hidden cache variant is added/);
});

test('source benchmark candidate without a reviewed endpoint is blocked', () => {
    const saved = { ...run, optimization: { request: { candidate_ids: ['a'] } } };
    const html = renderToStaticMarkup(<MeasuredOptimizationControls run={saved} />);
    assert.match(html, /Check every selected source candidate and choose its inference Service/);
    assert.match(html, /<button[^>]*disabled=""[^>]*>Start deployment and benchmark tests<\/button>/);
});

test('all Guide options are initially visible, with unsupported reasons and editable selected choices', () => {
    const guides = [
        { id: 'optimized-baseline', title: 'Baseline', variables: {} },
        { id: 'fixture-addon', title: 'Fixture addon', variables: { MODE: { values: ['safe', 'fast'], default: 'safe' } } },
        { id: 'fixture-external', title: 'External tool', variables: {}, disposition: { kind: 'external', reason: 'An external operator is required.' } },
    ];
    const catalog = { commit: 'a'.repeat(40), guides, officialGuides: guides, assets: [] };
    const draft = { ...createBlueprint(), selectedGuides: ['fixture-addon'], capabilityOverrides: {}, guideChoices: {} };
    const plan = { guides: ['fixture-addon'], choices: [{ guide: 'fixture-addon', key: 'MODE', label: 'Mode', value: 'safe', options: [{ value: 'safe', label: 'Safe' }, { value: 'fast', label: 'Fast' }] }] };
    const html = renderToStaticMarkup(<InferenceGuidePresets catalog={catalog} draft={draft} plan={plan} includedGuides={['fixture-addon']} change={() => {}} />);
    assert.match(html, /aria-label="Guides options"/);
    assert.match(html, /External tool/);
    assert.match(html, /external operator is required/);
    assert.match(html, /aria-label="fixture-addon MODE"/);
    assert.match(html, /value="fast"/);
});

test('optimization drawer keeps Guide variants, hardware filtering and explicit plan choices together', () => {
    const guide = { id: 'pd-disaggregation', variables: {
        INFRA_PROVIDER: { values: ['base', 'cks-mooncake', 'rdma'] },
        MODEL_SERVER: { values: ['vllm', 'sglang'] },
        TPU_SLICE_TOPOLOGY: { values: ['2x2x1', '2x2x2'] },
    }, support: { accelerators: {
        gpu: { providers: [{ name: 'base' }, { name: 'cks-mooncake' }] },
        xpu: { providers: [{ name: 'base' }, { name: 'rdma' }] },
    } } };
    const render = (accelerator, guides, choices = []) => renderToStaticMarkup(<InferenceSourceComposer
        draft={{ ...createBlueprint(), accelerator, sourcePlan: { guides, choices } }}
        catalog={{ guides: [guide], assets: [] }} entity={{ id: 'transfer', guide: guide.id }} controlsOnly />);
    const gpu = render('gpu', [guide.id], [{ guide: guide.id, key: 'MODEL_SERVER', label: 'MODEL SERVER', value: 'vllm', options: [{ value: 'vllm', label: 'vllm' }] }]);
    assert.match(gpu, /value="cks-mooncake"/);
    assert.doesNotMatch(gpu, /value="rdma"|TPU SLICE TOPOLOGY/);
    assert.equal(gpu.match(/aria-label="MODEL SERVER"/g)?.length, 1);
    const xpu = render('xpu', []);
    assert.match(xpu, /value="rdma"/);
    assert.match(xpu, /aria-label="MODEL SERVER"/);
    assert.doesNotMatch(xpu, /value="cks-mooncake"/);
    assert.match(render('tpu/v5p', [guide.id]), /aria-label="TPU SLICE TOPOLOGY"/);
});

test('deploymentCapacityContext extracts VRAM and model weights from resource_estimate or memory diagnostics', () => {
    const direct = deploymentCapacityContext({
        request: { model: 'Qwen/Qwen3-8B', max_model_len: 40960, gpu_memory_utilization: 0.9 },
        configuration_plan: { resource_estimate: { vram_per_gpu_gib: 24, model_weight_gib: 16.4, available_accelerators: 4 } },
    });
    assert.deepEqual(direct, {
        model: 'Qwen/Qwen3-8B', gpuMemoryGib: 24, modelWeightGib: 16.4,
        maxModelLen: 40960, gpuMemoryUtilization: 0.9, availableAccelerators: 4,
    });

    const fallback = deploymentCapacityContext({
        request: { model: 'Qwen/Qwen3-8B', max_model_len: 40960, gpu_memory_utilization: 0.9, planning_facts: { vram_per_gpu_gib: 1 } },
        configuration_plan: {
            resource_estimate: {
                memory: [{
                    memory_breakdown: { model_weights_gib: 16.0 },
                    messages: ['INFO: 23.90625 GiB per GPU x 0.9 (utilization) = 21.5 GiB available per card.'],
                }],
            },
        },
    });
    assert.equal(fallback.gpuMemoryGib, 23.90625);
    assert.equal(fallback.modelWeightGib, 16);
});

test('formatTpCapacityIssue explains KV cache, OOM, and invalid TP in plain language', () => {
    assert.equal(formatTpCapacityIssue({ is_deployable: true }, { tp: 2, maxModelLen: 40960, gpuMemoryGib: 24 }), '');

    const kvMsg = formatTpCapacityIssue(
        { is_deployable: false, allocatable_kv_cache_gib: 4.05, per_request_kv_cache_gib: 10.0, possible_tps: [] },
        { tp: 1, maxModelLen: 40960, gpuMemoryGib: 24 },
    );
    assert.match(kvMsg, /Not enough KV cache memory for TP=1/);
    assert.match(kvMsg, /4\.05 GiB/);
    assert.match(kvMsg, /10\.00 GiB/);
    assert.match(kvMsg, /Increase TP \(for example, to 2\) or reduce max_model_len/);

    const oomMsg = formatTpCapacityIssue(
        { is_deployable: false, allocatable_kv_cache_gib: -2.5, per_request_kv_cache_gib: 1.0, memory_breakdown: { model_weights_gib: 16.0 }, possible_tps: [] },
        { tp: 1, maxModelLen: 4096, gpuMemoryGib: 16 },
    );
    assert.match(oomMsg, /Not enough accelerator memory for TP=1/);
    assert.match(oomMsg, /2\.50 GiB/);

    const headMsg = formatTpCapacityIssue(
        { is_deployable: false, possible_tps: [1, 2, 4, 8] },
        { tp: 3, maxModelLen: 4096, gpuMemoryGib: 80 },
    );
    assert.match(headMsg, /TP=3 is not supported by this model&#x27;s attention heads|TP=3 is not supported by this model's attention heads/);
    assert.match(headMsg, /1, 2, 4, 8/);
});

test('joint P/D restricts slicing to whole replicas and leaves ordinary layouts editable', () => {
    const draft = { clusterId: 'c1', runtimeConfiguration: { slices: 2, prefillReplicas: 2, prefillTp: 2, replicas: 1, tp: 2 } };
    const render = jointCandidate => renderToStaticMarkup(<InferenceSliceParameters draft={draft} jointCandidate={jointCandidate} change={() => {}} />);
    const html = render({ prefill_replicas: 4, replicas: 2 });
    assert.match(html, /1 × 4P \/ 2D/);
    assert.match(html, /2 × 2P \/ 1D/);
    assert.match(html, /Total: 12 accelerators/);
    assert.equal((html.match(/<input[^>]*disabled=""/g) || []).length, 4);
    const ordinary = render();
    assert.equal((ordinary.match(/<input/g) || []).length, 5);
    assert.doesNotMatch(ordinary, /disabled=""|Joint recommendation/);
});

test('InferenceSliceParameters renders inline TP validation errors under TP inputs', () => {
    const html = renderToStaticMarkup(
        <InferenceSliceParameters
            draft={{ clusterId: 'c1', runtimeConfiguration: { slices: 1, prefillReplicas: 2, prefillTp: 1, replicas: 2, tp: 1 } }}
            change={() => {}}
            tpErrors={{
                prefillTp: 'Not enough KV cache memory for TP=1 (24 GiB per accelerator).',
                tp: 'Not enough KV cache memory for TP=1 (24 GiB per accelerator).',
            }}
        />,
    );
    assert.equal((html.match(/Not enough KV cache memory for TP=1/g) || []).length, 2);
    assert.equal((html.match(/aria-invalid="true"/g) || []).length, 2);
});

test('ParameterGroups renders role tabs, switch controls, structured JSON editors, and add-parameter actions', () => {
    const fields = [
        { key: '1', title: 'Prefill Prefix caching', section: 'Core settings', role: 'prefill', sourceKey: '--enable-prefix-caching', inputType: 'boolean', value: true, removable: true },
        { key: '2', title: 'Decode KV transfer configuration', section: 'Core settings', role: 'decode', sourceKey: '--kv-transfer-config', inputType: 'json', value: '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}', jsonFields: [{ key: 'kv_connector', label: 'KV connector', inputType: 'select', options: ['NixlConnector', 'MooncakeConnector'] }] },
    ];
    const html = renderToStaticMarkup(
        <ParameterGroups
            fields={fields}
            allowRoleSplit
            suggestions={{ targets: [{ id: '0', label: 'Prefill / modelserver', role: 'prefill' }], flags: [{ flag: '--block-size', label: 'KV block size', defaultValue: '64' }], envs: [{ name: 'UCX_TLS', label: 'UCX transports', defaultValue: 'rc,sm' }] }}
            onAddArg={() => {}}
            onAddEnv={() => {}}
            render={field => (
                <InferenceParameterField key={field.key} field={field} onRemove={() => {}}>
                    <InferenceParameterInput leaf={field} onCommit={() => {}} />
                </InferenceParameterField>
            )}
        />,
    );
    assert.match(html, /All roles/);
    assert.match(html, /role="switch"/);
    assert.match(html, /NixlConnector/);
    assert.match(html, /Add parameter/);
    assert.match(html, /Add env var/);

    const withoutRoleSplit = renderToStaticMarkup(
        <ParameterGroups
            fields={fields}
            suggestions={{ targets: [{ id: '0', label: 'Prefill / modelserver', role: 'prefill' }], flags: [{ flag: '--block-size', label: 'KV block size', defaultValue: '64' }], envs: [] }}
            onAddArg={() => {}}
            onAddEnv={() => {}}
            render={field => (
                <InferenceParameterField key={field.key} field={field}>
                    <InferenceParameterInput leaf={field} onCommit={() => {}} />
                </InferenceParameterField>
            )}
        />,
    );
    assert.doesNotMatch(withoutRoleSplit, /All roles/);
    assert.doesNotMatch(withoutRoleSplit, /Add env var/);
});

test('InferenceSourceComposer exposes INFRA_PROVIDER variants, free-text inputs, read-only singletons, and isolates switch nodes', () => {
    const catalog = {
        commit: 'b'.repeat(40),
        guides: [
            {
                id: 'pd-disaggregation',
                title: 'P/D disaggregation',
                variables: {
                    INFRA_PROVIDER: { default: 'base', values: ['base', 'gke', 'rdma'] },
                    MODEL_SERVER: { default: 'vllm', values: ['vllm'] },
                },
                support: {
                    accelerators: {
                        xpu: {
                            providers: [
                                { name: 'base', label: 'Kubernetes (base)' },
                                { name: 'rdma', label: 'RDMA' },
                            ],
                        },
                    },
                },
            },
            {
                id: 'tiered-prefix-cache',
                title: 'Tiered prefix cache',
                variables: {
                    CONNECTOR: { default: 'native', values: ['native', 'lmcache-connector'] },
                    STORAGE_CLASS: { default: '', comment: 'StorageClass for disk KV tier.' },
                    MONITORING_VALUES: { default: '' },
                    REPO_ROOT: '$(pwd)',
                },
            },
        ],
        assets: [],
    };
    const draft = {
        ...createBlueprint(),
        accelerator: 'xpu',
        sourcePlan: { guides: ['pd-disaggregation'], choices: [], variables: { 'pd-disaggregation': { INFRA_PROVIDER: 'rdma' } } },
        sourceRouter: { values: [] },
        sourceUnits: [],
    };
    const pdHtml = renderToStaticMarkup(
        <InferenceSourceComposer
            draft={draft}
            change={() => {}}
            catalog={catalog}
            entity={{ id: 'transfer', guide: 'pd-disaggregation', label: 'P/D disaggregation' }}
            controlsOnly
        />,
    );
    assert.match(pdHtml, /aria-label="INFRA PROVIDER"/);
    assert.match(pdHtml, /value="base"/);
    assert.match(pdHtml, /value="rdma"/);
    assert.match(pdHtml, /RDMA \(rdma\)/);
    assert.doesNotMatch(pdHtml, /value="gke"/);
    // Single-option MODEL_SERVER renders as a read-only badge rather than a <select>
    assert.match(pdHtml, /aria-label="MODEL SERVER"/);
    assert.doesNotMatch(pdHtml, /<select[^>]*aria-label="MODEL SERVER"/);

    const diskHtml = renderToStaticMarkup(
        <InferenceSourceComposer
            draft={draft}
            change={() => {}}
            catalog={catalog}
            entity={{ id: 'disk-cache', guide: 'tiered-prefix-cache', label: 'Filesystem cache offloading' }}
            controlsOnly
        />,
    );
    assert.match(diskHtml, /<input[^>]*aria-label="STORAGE CLASS"/);
    assert.match(diskHtml, /StorageClass for disk KV tier\./);
    assert.doesNotMatch(diskHtml, /MONITORING VALUES|REPO ROOT/);

    // Pure switch nodes must not leak unrelated Guide dropdowns or inputs
    const prefixHtml = renderToStaticMarkup(
        <InferenceSourceComposer
            draft={draft}
            change={() => {}}
            catalog={catalog}
            entity={{ id: 'prefix', guide: 'tiered-prefix-cache', label: 'Prefix caching' }}
            controlsOnly
        />,
    );
    assert.match(prefixHtml, /aria-label="Prefix caching"/);
    assert.doesNotMatch(prefixHtml, /CONNECTOR|STORAGE CLASS/);
});
