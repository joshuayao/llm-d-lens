import test from 'node:test';
import assert from 'node:assert/strict';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { renderToStaticMarkup } from 'react-dom/server';
import { AuthContext } from '../../auth/AuthContext.js';
import { DeploymentPermissionHandoff, DeploymentPlanReview } from './DeploymentPlanReview.jsx';
import { DeploymentSummary, DeploymentWorkflow, ManualPlanEstimates, manualPlanEstimateContext } from './AgenticDeploymentWorkspace.jsx';
test('manual plan restores independent AISimulate and BLIS estimates before deployment', () => {
    const run = {
        id: 'manual-plan', request: { model: 'test/model', max_model_len: 4096 },
        selected_candidate: { replicas: 1, tensor_parallel_size: 2, prefill_replicas: 1, prefill_tensor_parallel_size: 1 },
    };
    const html = renderToStaticMarkup(<ManualPlanEstimates run={run} clusterId="cluster-a" />);
    assert.match(html, /^<section aria-label="Manual plan estimates">/);
    assert.match(html, /Estimate configuration/);
    assert.doesNotMatch(html, /Exact estimates/);
    assert.match(html, /aria-label="Simulator"[^>]*>.*?Simulator:.*?BLIS \(llm-d-supported\)/);
    assert.match(html, /BLIS/);
    assert.match(html, /aria-label="blis estimate result"/);
    assert.doesNotMatch(html, /aria-label="aisimulate estimate result"/);
    const context = manualPlanEstimateContext(run);
    assert.equal(context.model.name, 'test/model');
    assert.equal(context.configuration.mode, 'disagg');
    assert.deepEqual(context.configuration.roles, [
        { role: 'prefill', tp: 1, replicas: 1 }, { role: 'decode', tp: 2, replicas: 1 },
    ]);
    assert.equal(context.configuration.engine_settings.max_model_len, 4096);
    const comparison = manualPlanEstimateContext({ ...run, configuration_plan: { source_draft: {
        maxModelLen: 8192,
        runtimeConfiguration: { blockSize: '32', maxNumSeqs: 48, customParameters: [
            { kind: 'argument', target: 'both', name: '--no-enable-prefix-caching', value: '' },
            { kind: 'argument', target: 'decode', name: 'max-model-len', value: '16384' },
        ] },
    } } });
    assert.deepEqual(comparison.comparisonEngineSettings, {
        max_model_len: 8192, max_num_seqs: 48, block_size: 32, enable_prefix_caching: false,
    });
    assert.equal(comparison.configuration.engine_settings.max_model_len, 4096);
    assert.equal(context.configuration.offload, null);
    const cached = manualPlanEstimateContext({ ...run, selected_candidate: { ...run.selected_candidate, native_cpu_cache_gib: 8 } });
    const aggregatedCache = manualPlanEstimateContext({ ...run, selected_candidate: { replicas: 1, tensor_parallel_size: 2, native_cpu_cache_gib: 8 } });
    assert.deepEqual(aggregatedCache.configuration.offload, {
        tiers: [{ tier: 'cpu_dram', bytes: 8589934592 }],
        connector: 'OffloadingConnector', spec: 'CPUOffloadingSpec', eviction_policy: 'lru',
    });
    assert.deepEqual(cached.configuration.offload, aggregatedCache.configuration.offload);
    assert.equal(manualPlanEstimateContext({ ...run, selected_candidate: { replicas: 2, tensor_parallel_size: 4, native_cpu_cache_gib: 0.5 } }).configuration.offload.tiers[0].bytes, 536870912);
    assert.equal(manualPlanEstimateContext({ ...run, selected_candidate: { replicas: 2, tensor_parallel_size: 4, native_cpu_cache_gib: 8 } }).configuration.offload.tiers[0].bytes, 8589934592);
    assert.equal(manualPlanEstimateContext({ ...run, selected_candidate: { ...run.selected_candidate, native_cpu_cache_gib: null } }).configuration.offload, null);
    assert.equal(run.selected_candidate.native_cpu_cache_gib, undefined);
    assert.equal(context.configuration.pod_placement, 'prefer-same-node');
    assert.equal(manualPlanEstimateContext({ ...run, request: { ...run.request, placement_replicas: 'spread' } }).configuration.pod_placement, 'spread');
    assert.equal(manualPlanEstimateContext({ ...run, request: { ...run.request, placement_replicas: 'spread' }, configuration_plan: { source_draft: { runtimeConfiguration: { podPlacement: 'same-node' } } } }).configuration.pod_placement, 'same-node');
    assert.equal(context.hardware, undefined);
    assert.equal(context.configuration.router_settings, undefined);
    assert.equal(manualPlanEstimateContext({ ...run, selected_candidate: { replicas: 2, tensor_parallel_size: 4 } }).configuration.mode, 'agg');
    assert.equal(renderToStaticMarkup(<ManualPlanEstimates run={{ ...run, deployment_run_id: 'submitted' }} />), '');
});
test('default review keeps 2D editing and restores the 3D explorer', () => {
    const html = renderToStaticMarkup(<DeploymentPlanReview content={'apiVersion: v1\nkind: Service\nmetadata:\n  name: endpoint'} />);
    assert.match(html, /3D explorer/);
    assert.match(html, /2D overview/);
    assert.match(html, /aria-label="Deployment settings"/);
    assert.doesNotMatch(html, /Component inspector|Inspect component/);
    assert.match(html, /Service: Service endpoint/);
});
test('agentic review labels candidate evidence before rendering', () => {
    const html = renderToStaticMarkup(<DeploymentPlanReview mode="agentic" model="test/model" candidate={{ provider_ref: 'optimized-baseline', replicas: 1, tensor_parallel_size: 2 }} />);
    assert.match(html, /Checks pending/);
    assert.match(html, /Aggregated/);
    assert.doesNotMatch(html, /optimized-baseline/);
    assert.doesNotMatch(html, /aria-label="Generated YAML"/);
});

test('excluded source combinations show their configuration and rejection reason', async t => {
    await withWorkflowDom(t, async () => jsonResponse({}), async ({ root, doc, clickButton }) => {
        await act(async () => root.render(<DeploymentPlanReview validation={{
            coverage: {
                rejected: [{
                    candidate_id: 'pd-tp2',
                    candidate: {
                        provider_ref: 'pd-disaggregation',
                        prefill_replicas: 1,
                        prefill_tensor_parallel_size: 2,
                        replicas: 1,
                        tensor_parallel_size: 2,
                        required_gpus: 4,
                        prefix_routing: false,
                        max_model_len: 40960,
                    },
                    reason: 'Rendered resources exceed the available accelerator budget.',
                }],
            },
        }} />));
        await clickButton(/Checks/);
        assert.match(doc.body.textContent, /Prefill: 1 replica, tensor parallelism 2; Decode: 1 replica, tensor parallelism 2/);
        assert.match(doc.body.textContent, /Rendered resources exceed the available accelerator budget/);
    });
});

const summaryRun = (checked = true) => ({
    status: 'awaiting_approval',
    selected_candidate: { replicas: 2, tensor_parallel_size: 2, prefill_replicas: 1, prefill_tensor_parallel_size: 2, native_cpu_cache_gib: 4 },
    configuration_plan: {
        configuration: { content: { officialGuide: { renderedManifest: checked ? 'manifest' : '' } } },
        resource_estimate: { available_accelerators: 8 },
        validation: { status: checked ? 'resources_checked' : 'pending', warnings: ['Check storage access on each node.'] },
    },
});
const summaryDraft = { clusterId: 'cluster-a', clusterName: 'Research cluster', storageVolumeId: 'cache-a' };

test('deployment summary distinguishes checked resources from startup and performance', () => {
    const html = renderToStaticMarkup(<DeploymentSummary run={summaryRun()} draft={summaryDraft} />);
    assert.doesNotMatch(html, /Ready for your confirmation/);
    assert.match(html, /Accelerators<\/p><p[^>]*>6 \/ 8<\/p><p[^>]*>required \/ available/);
    assert.match(html, /CPU KV cache 4 GiB/);
    assert.doesNotMatch(html, /CPU KV cache 4 GiB \/ replica/);
    assert.match(html, /Cluster admission and startup happen after confirmation/);
    assert.match(html, /Readiness does not verify workload performance/);
    assert.match(html, />Deploy<\/button>/);
    assert.match(html, /1 configuration warning</);
});

test('summary cannot submit unchecked, editing, busy or locked plans', () => {
    const pending = renderToStaticMarkup(<DeploymentSummary run={summaryRun(false)} draft={summaryDraft} />);
    assert.match(pending, /Resource checks required/);
    assert.match(pending, />Retry checks<\/button>/);
    assert.doesNotMatch(pending, />Deploy<\/button>/);
    for (const props of [{ editing: true }, { busy: true }, { locked: true }, { locked: true, cleanupRequired: true }]) {
        const html = renderToStaticMarkup(<DeploymentSummary run={summaryRun()} draft={summaryDraft} {...props} />);
        assert.match(html, /<button[^>]*disabled=""[^>]*>(?:<svg[\s\S]*?<\/svg>)?Deploy<\/button>/);
    }
});

test('source-backed summary uses the reviewed bundle and still requires an inference endpoint', () => {
    const run = summaryRun();
    run.configuration_plan.configuration = { checksum: 'reviewed-source' };
    run.configuration_plan.source_bundle = { files: [{ name: 'deployment.yaml', content: 'reviewed manifest' }] };
    run.configuration_plan.endpoints = [{ value: 'inference:80' }];
    run.configuration_plan.decisions = [{ capability_id: 'prefix_cache', label: 'Engine prefix cache', status: 'enabled', reason: 'Configured' }];
    const pending = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} />);
    assert.match(pending, /Enabled in this YAML \(1\)[\s\S]*Engine prefix cache/);
    assert.match(pending, /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
    const selected = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} endpoint="inference:80" />);
    assert.match(selected, /Configuration and resource checks passed/);
    assert.doesNotMatch(selected, /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
    run.configuration_plan.source_bundle.files = [];
    assert.match(renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} endpoint="inference:80" />), /Resource checks required/);
});

test('capacity summary distinguishes a recorded snapshot from missing history', () => {
    const run = summaryRun();
    run.configuration_plan.resource_estimate = { accelerators: 1, available_accelerators: 0, checked_at: '2026-11-16T08:00:00Z' };
    const recorded = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} />);
    assert.match(recorded, />1 \/ 0<\/p><p[^>]*>required \/ available/);
    assert.match(recorded, /checked /);
    assert.match(recorded, /Recheck resources/);
    delete run.configuration_plan.resource_estimate.available_accelerators;
    delete run.configuration_plan.resource_estimate.checked_at;
    const missing = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} />);
    assert.match(missing, />1<\/p><p[^>]*>required</);
    assert.match(missing, /capacity re-checked on deploy/);
});

test('summary reports actual execution readiness rather than the planning status', () => {
    const run = { ...summaryRun(), status: 'deploying', deployment_run_id: 'deploy-a' };
    for (const [execution, title] of [
        [null, 'Deployment submitted'],
        [{ status: 'running', cases: [{ status: 'deploying' }] }, 'Deployment submitted'],
        [{ status: 'failed', cases: [{ status: 'failed' }] }, 'Review deployment status'],
        [{ status: 'succeeded', cases: [] }, 'Deployment submitted'],
        [{ status: 'succeeded', cases: [{ status: 'ready' }] }, 'Deployment ready'],
    ]) {
        const html = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} deploymentRun={execution} onOpen={() => {}} />);
        assert.match(html, new RegExp(title));
        assert.match(html, />Open deployment<\/button>/);
        assert.doesNotMatch(html, />Deploy<\/button>|>Retry checks<\/button>|>Workload and limits<\/button>/);
    }
});

test('review exposes reasons and preserves technical views without making them the main actions', () => {
    const html = renderToStaticMarkup(<DeploymentPlanReview rationale="Fits the available capacity." evidence="Not benchmarked." />);
    assert.match(html, /Why this plan\?/);
    assert.match(html, /Fits the available capacity/);
    assert.match(html, /aria-label="Technical view"/);
    assert.match(html, /<option value="3d">3D explorer<\/option>/);
    assert.match(html, /Edit plan/);
    assert.doesNotMatch(html, /<button[^>]*>3D explorer<\/button>/);
});

test('switching planners keeps structured inputs and only sends AI settings in Agentic', async t => {
    const { DeploymentRequirementsForm } = await import('./DeploymentRequirementsForm.jsx');
    let items = [];
    let loads = 0;
    await withWorkflowDom(t, async url => {
        assert.equal(url, '/api/v1/ai-providers');
        loads++;
        return jsonResponse({ items });
    }, async ({ root, doc, win, findButton }) => {
        const submits = [];
        await act(async () => root.render(<AuthContext.Provider value={{ canView: () => true }}>
            <DeploymentRequirementsForm initialValue={{ objective: 'latency', maxAccelerators: '4', ttftMs: '200', inputTokens: '1024' }} onSubmit={(...args) => submits.push(args)} />
        </AuthContext.Provider>));
        const find = predicate => findElements(doc.body, predicate)[0];
        const toggle = checked => act(async () => reactProps(find(el => el.getAttribute('role') === 'switch')).onChange({ target: { checked } }));
        const submit = () => act(async () => reactProps(find(el => el.tagName === 'FORM')).onSubmit({ preventDefault() {} }));
        assert.equal(loads, 0);
        assert.equal(find(el => el.tagName === 'TEXTAREA'), undefined);
        await toggle(true);
        assert.equal(loads, 1);
        assert.ok(find(el => el.getAttribute('href') === '?view=ai-providers'));
        assert.equal(reactProps(findButton(/^Generate plan$/)).disabled, true);
        await submit();
        assert.equal(submits.length, 0);
        items = [{ id: 'p', name: 'Provider' }];
        await act(async () => win.dispatch({ type: 'focus' }));
        assert.equal(reactProps(findButton(/^Generate plan$/)).disabled, false);
        await act(async () => reactProps(find(el => el.tagName === 'TEXTAREA')).onChange({ target: { value: 'Prefer stable serving' } }));
        await submit();
        await toggle(false);
        await submit();
        assert.deepEqual(submits[0].slice(1), ['agentic', 'p']);
        assert.deepEqual(submits[1].slice(1), ['manual', '']);
        assert.equal(submits[0][0].plannerPrompt, 'Prefer stable serving');
        assert.deepEqual(submits[1][0], { ...submits[0][0], plannerPrompt: '' });
        await toggle(true);
        assert.equal(reactProps(find(el => el.tagName === 'TEXTAREA')).value, 'Prefer stable serving');
    });
});
test('creation asks for business needs and lists default-on optimizations', async () => {
    const { DeploymentRequirementsForm } = await import('./DeploymentRequirementsForm.jsx');
    const html = renderToStaticMarkup(<DeploymentRequirementsForm />);
    assert.match(html, /Manual setup/);
    assert.match(html, /Manual starts with CPU KV offload and prefix-aware routing selected as automatic optimizations, not requirements/);
    assert.match(html, /SLA targets/);
    assert.doesNotMatch(html, /P95 E2E|Shared prompts|Long inputs with short answers/);
    assert.match(html, /resource limit constrains the topology/);
    assert.match(html, /Optimizations <span[^>]*>\/ all on/);
    const items = html.split('</li>');
    assert.match(items.find(item => item.includes('KV cache offload')), /On/);
    assert.match(items.find(item => item.includes('Prefix-aware routing')), /On/);
    assert.doesNotMatch(items.find(item => item.includes('KV cache offload')), /Required/);
    assert.doesNotMatch(items.find(item => item.includes('Prefix-aware routing')), /Required/);
    assert.match(items.find(item => item.includes('Disaggregated')), /Automatic/);
    assert.equal((html.match(/type="checkbox"[^>]*checked=""/g) || []).length, 5);
    assert.doesNotMatch(html, /placeholder="Unknown"/);
    assert.doesNotMatch(html, /Deployment method|Optimize for|General chat|1024|256/);
});

test('optimization workflow includes all decisions and direct edit/disable actions', () => {
    const html = renderToStaticMarkup(<DeploymentPlanReview
        candidate={{ replicas: 1, tensor_parallel_size: 1 }} onRequirementsChange={() => {}}
        decisions={[
            { capability_id: 'prefix_cache', label: 'Engine prefix cache', status: 'enabled', reason: 'Configured' },
            { capability_id: 'external_kv_cache', label: 'CPU KV cache', status: 'user_disabled', reason: 'Disabled' },
            { capability_id: 'autoscaling', label: 'Automatic scaling', status: 'unsupported', reason: 'No adapter' },
        ]}
    />);
    assert.match(html, /Inference flow/);
    assert.match(html, /Engine prefix cache/);
    assert.match(html, /CPU KV cache/);
    assert.match(html, /Automatic scaling/);
    assert.match(html, /aria-label="Edit Engine prefix cache"/);
    assert.match(html, /aria-label="Disable Engine prefix cache"/);
    assert.match(html, /aria-label="Enable CPU KV cache"/);
    assert.doesNotMatch(html, />(Edit|Disable|Enable)<\/button>/);
    assert.doesNotMatch(html, /Needs information/);
    const pd = renderToStaticMarkup(<DeploymentPlanReview
        candidate={{ replicas: 1, tensor_parallel_size: 1, prefill_replicas: 1, native_cpu_cache_gib: 8 }}
        onRequirementsChange={() => {}}
        decisions={[{ capability_id: 'external_kv_cache', label: 'CPU KV cache', status: 'enabled', reason: 'Legacy cache' }]}
    />);
    const cacheButtons = pd.match(/<button[^>]*aria-label="(?:Enable|Disable|Edit) CPU KV cache"[^>]*>/g) || [];
    assert.ok(cacheButtons.length > 0);
    assert.ok(cacheButtons.every(button => !button.includes('disabled=""')));
    assert.doesNotMatch(pd, /automatically disabled for P\/D deployments/);
});

test('P/D deployment settings allow CPU KV offload and show rejected source reasons', async (t) => {
    await withWorkflowDom(t, async () => { throw new Error('Unexpected fetch'); }, async ({ root, doc, clickButton }) => {
        await act(async () => {
            root.render(
                <DeploymentPlanReview
                    candidate={{ provider_ref: 'pd-disaggregation', replicas: 1, tensor_parallel_size: 1, prefill_replicas: 1, prefill_tensor_parallel_size: 1, native_cpu_cache_gib: 8 }}
                    requirements={{ requiredFeatures: [], forbiddenFeatures: [] }}
                    onRequirementsChange={async () => true}
                    onEdit={async () => {}}
                    validation={{ status: 'resources_checked', coverage: { rejected: [{ candidate_id: 'pd-cache-variant', reason: 'Decode requires a supported NixlConnector.' }] } }}
                />,
            );
        });

        await clickButton(/^Edit plan$/);
        let cachePreference = findElements(doc.body, (el) => el.tagName === 'SELECT' && el.parentNode?.textContent.includes('KV cache offload'))[0];
        assert.ok(cachePreference, 'Expected a CPU KV offload preference');
        assert.equal(reactProps(cachePreference).value, 'auto');
        assert.equal(Boolean(reactProps(cachePreference).disabled), false);
        await act(async () => { reactProps(cachePreference).onChange({ target: { value: 'required' } }); });
        cachePreference = findElements(doc.body, (el) => el.tagName === 'SELECT' && el.parentNode?.textContent.includes('KV cache offload'))[0];
        assert.equal(reactProps(cachePreference).value, 'required');
        await clickButton(/^Cancel$/);

        await clickButton(/^Edit plan$/);
        await clickButton(/^Components$/);
        const cacheCapacity = findElements(doc.body, (el) => el.tagName === 'INPUT' && el.parentNode?.textContent.includes('CPU KV cache'))[0];
        assert.ok(cacheCapacity, 'Expected editable P/D CPU KV cache capacity');
        assert.equal(Boolean(reactProps(cacheCapacity).disabled), false);
        await clickButton(/^Cancel$/);

        await clickButton(/^Checks$/);
        assert.match(doc.body.textContent, /pd-cache-variant: Decode requires a supported NixlConnector\./);
    });
});

test('Edit plan exposes a direct automatic scaling toggle that survives apply', async (t) => {
    const prevAct = globalThis.IS_REACT_ACT_ENVIRONMENT;
    const prevDoc = globalThis.document;
    const prevWin = globalThis.window;
    const prevHtml = globalThis.HTMLElement;
    const prevSvg = globalThis.SVGElement;
    const { doc, win } = createTestDom();
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    globalThis.document = doc;
    globalThis.window = win;
    globalThis.HTMLElement = win.HTMLElement;
    globalThis.SVGElement = win.SVGElement;
    const container = doc.createElement('div');
    doc.body.appendChild(container);
    const root = createRoot(container);
    t.after(async () => {
        await act(async () => { root.unmount(); });
        globalThis.IS_REACT_ACT_ENVIRONMENT = prevAct;
        if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
        if (prevWin === undefined) delete globalThis.window; else globalThis.window = prevWin;
        if (prevHtml === undefined) delete globalThis.HTMLElement; else globalThis.HTMLElement = prevHtml;
        if (prevSvg === undefined) delete globalThis.SVGElement; else globalThis.SVGElement = prevSvg;
    });
    let applied = null;
    const requirements = { objective: 'balanced', requiredFeatures: [], forbiddenFeatures: [] };
    await act(async () => {
        root.render(<DeploymentPlanReview
            candidate={{ replicas: 1, tensor_parallel_size: 1 }}
            requirements={requirements}
            onRequirementsChange={async (next) => { applied = next; return true; }}
        />);
    });
    const findButton = (labelPattern) => findElements(doc.body, (el) => el.tagName === 'BUTTON' && labelPattern.test(el.textContent.trim()))[0] || null;
    await act(async () => { await reactProps(findButton(/Edit plan/)).onClick?.({ preventDefault() {} }); });
    const checkbox = findElements(doc.body, (el) => el.tagName === 'INPUT'
        && el.parentNode?.textContent?.includes('Automatic scaling (in-flight signal)'))[0];
    assert.ok(checkbox, 'Expected the Automatic scaling checkbox inside Edit plan');
    assert.equal(reactProps(checkbox).checked, false);
    await act(async () => { await reactProps(checkbox).onChange?.({ target: { checked: true } }); });
    await act(async () => { await reactProps(findButton(/Apply and check/)).onClick?.(); });
    assert.deepEqual(applied?.requiredFeatures, ['autoscaling']);
});

test('workload overrides display actual context and capacity without inventing traffic', async () => {
    const { DeploymentRequirementsForm } = await import('./DeploymentRequirementsForm.jsx');
    const html = renderToStaticMarkup(<DeploymentRequirementsForm runtime={{ max_model_len: 8192 }} resourceEstimate={{ available_accelerators: 4 }} initialValue={{ concurrency: '12' }} />);
    assert.match(html, /Context 8,192 tokens/);
    assert.match(html, /4 accelerators available/);
    assert.match(html, /value="12"/);
    assert.match(html, /Rebuild plan/);
    assert.match(html, /Mean input tokens<input[^>]*value=""/);
});

test('measured optimization exposes resource budgets and an explicit deployment action', async () => {
    const { MeasuredOptimizationControls } = await import('./MeasuredOptimizationControls.jsx');
    const html = renderToStaticMarkup(<MeasuredOptimizationControls run={{ id: 'plan', status: 'awaiting_approval', candidates: [] }} onUpdate={() => {}} onReview={() => {}} />);
    assert.match(html, /Maximum accelerators/);
    assert.match(html, /Maximum minutes/);
    assert.match(html, /Repetitions per candidate/);
    assert.match(html, /Start deployment and benchmark tests/);
    assert.match(html, /best tested candidate/);
});


test('trial settings restore recorded workload and prevent restarting deployed or unclean plans', async () => {
    const { MeasuredOptimizationControls } = await import('./MeasuredOptimizationControls.jsx');
    for (const [status, optimizationStatus] of [['deploying', 'completed'], ['awaiting_approval', 'cleanup_failed']]) {
        const run = { id: 'plan', status, candidates: [], optimization: { status: optimizationStatus, request: {
            candidate_ids: ['candidate-a'], max_gpu_count: 3, repetitions: 2,
            benchmark: { matrix: [{ isl: 1024, osl: 64 }], concurrency_stages: [{ concurrency: 8, num_requests: 200 }] },
        } } };
        const html = renderToStaticMarkup(<MeasuredOptimizationControls run={run} />);
        assert.match(html, /<fieldset disabled=""/);
        assert.match(html, /Input tokens<input[^>]*value="1024"/);
        assert.match(html, /Concurrent requests<input[^>]*value="8"/);
        if (optimizationStatus === 'cleanup_failed') assert.match(html, /Clean up interrupted tests/);
    }
});

test('measured trials inherit latency and snapshot capacity and expose confirmation evidence', async () => {
    const { MeasuredOptimizationControls } = await import('./MeasuredOptimizationControls.jsx');
    const run = { id: 'plan', status: 'awaiting_approval', candidates: [], request: { requirements: { objective: 'latency' } }, configuration_plan: { resource_estimate: { available_accelerators: 6 } }, optimization: { status: 'completed', samples: [], confirmation: { status: 'failed', candidate_id: 'candidate-a', samples: [{ candidate_id: 'candidate-a', status: 'failed', benchmark_id: 'confirmation-id', error: 'warm-up failed' }] } } };
    const html = renderToStaticMarkup(<MeasuredOptimizationControls run={run} />);
    assert.match(html, /Maximum accelerators<input[^>]*value="6"/);
    assert.match(html, /Maximum benchmark runs<input[^>]*value="5"/);
    assert.match(html, /Winner confirmation repetitions<input[^>]*value="1"/);
    assert.match(html, /value="latency" selected=""/);
    assert.match(html, /Benchmark: confirmation-id/);
    assert.match(html, /warm-up failed/);
});

test('DeploymentPermissionHandoff renders bootstrap setup, collapsible details, and optional subject override', () => {
    const html = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="bootstrap"
            namespace="lens-deploy-16"
            report={{
                status: 'admin_required',
                sufficient: false,
                namespace: 'lens-deploy-16',
                identity: { kind: 'unknown', overrideRequired: true },
                adminOperations: [{ id: 'ns.create', title: 'Create namespace and RBAC' }],
                userOperations: [{ id: 'deploy.apply', title: 'Apply deployment manifests' }],
                missing: [{ operationId: 'ns.create', verb: 'create', resource: 'namespaces' }],
                warnings: ['EPP metrics require ClusterRoleBinding'],
                marker: { namespace: 'lens-deploy-16', name: 'lens-deployment-bootstrap', status: 'missing' },
            }}
            script={'#!/usr/bin/env bash\nkubectl apply -f -'}
            filename="lens-deploy-17.sh"
            onGenerateScript={() => {}}
            onPrimaryAction={() => {}}
            primaryActionLabel="Re-check &amp; Deploy"
        />,
    );
    assert.match(html, /Orchestration administrator namespace setup/);
    assert.match(html, /lens-deploy-16/);
    assert.match(html, /Awaiting Orchestration administrator/);
    assert.match(html, /Kubernetes identity override/);
    assert.match(html, /placeholder="team-namespace"/);
    assert.doesNotMatch(html, /placeholder="lens-edit"/);
    assert.match(html, /Download \.sh/);
    assert.match(html, /Copy script/);
    assert.match(html, /Re-check &amp; Deploy/);
    assert.match(html, /View operation details/);
    assert.match(html, /data-permission-handoff=""/);
    assert.match(html, /<details class="group\/details[^"]*" open="">/);
    assert.match(html, /<details class="group\/handoff-op">/);
    assert.match(html, /group-open\/handoff-op:rotate-90/);
    assert.doesNotMatch(html, /<details class="group"/);
    assert.doesNotMatch(html, /<details class="group\/handoff-op"[^>]*open/);
    assert.match(html, /Create namespace and RBAC/);
    assert.match(html, /Apply deployment manifests/);
    assert.match(html, /create namespaces/);
    assert.match(html, /lens-deployment-bootstrap/);
    assert.doesNotMatch(html, /\(s\)/);
});

test('DeploymentPermissionHandoff hides subject override when identity is detected and renders cleanup fallback only when unconfirmable', () => {
    const detectedBootstrap = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="bootstrap"
            namespace="lens-deploy-16"
            identity={{ kind: 'ServiceAccount', name: 'lens-sa', namespace: 'lens-edit', overrideRequired: false }}
            script="#!/usr/bin/env bash"
            onPrimaryAction={() => {}}
        />,
    );
    assert.doesNotMatch(detectedBootstrap, /Kubernetes identity override/);
    assert.match(detectedBootstrap, /<details class="group\/details[^"]*" open="">/);

    const verifiableCleanup = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="cleanup"
            namespace="lens-deploy-16"
            handoff={{
                canVerifyMarker: true,
                confirmRequired: false,
                script: '#!/usr/bin/env bash\nkubectl delete ns lens-deploy-16',
                operations: [{ id: 'delete-ns', kind: 'Namespace', name: 'lens-deploy-16' }],
                completedOperations: ['Deployment/qwen'],
                marker: { namespace: 'lens-edit', name: 'lens-deploy-cleanup-1', status: 'missing' },
            }}
            onPrimaryAction={() => {}}
            onConfirmDelete={() => {}}
        />,
    );
    assert.match(verifiableCleanup, /Orchestration administrator namespace cleanup/);
    assert.match(verifiableCleanup, /Re-check &amp; Delete/);
    assert.doesNotMatch(verifiableCleanup, /Confirm &amp; Delete Record/);
    assert.match(verifiableCleanup, /<details class="group\/details[^"]*" open="">/);
    assert.match(verifiableCleanup, /<details class="group\/handoff-op">/);
    assert.doesNotMatch(verifiableCleanup, /<details class="group"/);
    assert.doesNotMatch(verifiableCleanup, /<details class="group\/handoff-op"[^>]*open/);

    const unconfirmableCleanup = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="cleanup"
            namespace="lens-deploy-16"
            handoff={{
                canVerifyMarker: false,
                confirmRequired: true,
                script: '#!/usr/bin/env bash\nkubectl delete ns lens-deploy-16',
                operations: ['delete-namespace'],
            }}
            onPrimaryAction={() => {}}
            onConfirmDelete={() => {}}
        />,
    );
    assert.match(unconfirmableCleanup, /Unconfirmed/);
    assert.match(unconfirmableCleanup, /Confirm &amp; Delete Record/);
    assert.match(unconfirmableCleanup, /<details class="group\/details[^"]*" open="">/);
    assert.match(unconfirmableCleanup, /<details class="group\/handoff-op">/);
    assert.doesNotMatch(unconfirmableCleanup, /<details class="group"/);
    assert.doesNotMatch(unconfirmableCleanup, /<details class="group\/handoff-op"[^>]*open/);
    assert.doesNotMatch(unconfirmableCleanup, /\(s\)/);
});

test('DeploymentPermissionHandoff rows avoid generic details.group hijacking and index.css scopes disclosure gradients by theme', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const cssPath = path.resolve(import.meta.dirname, '../../../app/styles/index.css');
    const css = fs.readFileSync(cssPath, 'utf8');
    assert.doesNotMatch(css, /^main\s+details\.group/m);
    assert.doesNotMatch(css, /^\[data-evaluation-configuration-editor\]\s+details\.group/m);
    assert.match(css, /\.dark\s+\[data-evaluation-configuration-editor\]\s+details\.group/);
    assert.match(css, /html:not\(\.dark\)\s+\[data-evaluation-configuration-editor\]\s+details\.group/);
    assert.match(css, /html:not\(\.dark\)\s+\[data-permission-handoff\]/);
    assert.match(css, /html:not\(\.dark\)\s+\.benchmark-task-page\s+\[data-permission-handoff\]/);
    assert.match(css, /\[class~="border-rose-300"\]/);
    assert.doesNotMatch(css, /\[data-permission-handoff\]\s+\[class\*=/);
});

test('DeploymentPermissionHandoff collapses operation details when verified in bootstrap and cleanup modes', () => {
    const verifiedBootstrap = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="bootstrap"
            namespace="lens-deploy-16"
            report={{
                status: 'verified',
                sufficient: true,
                adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                userOperations: [{ id: 'deploy.apply', title: 'Apply manifests' }],
            }}
            handoff={{
                verified: true,
                status: 'verified',
                script: '#!/usr/bin/env bash',
            }}
            onPrimaryAction={() => {}}
        />,
    );
    assert.match(verifiedBootstrap, /<details class="group\/details/);
    assert.doesNotMatch(verifiedBootstrap, /<details[^>]*open/);

    const sufficientBootstrap = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="bootstrap"
            namespace="lens-deploy-16"
            report={{
                sufficient: true,
                adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
            }}
            onPrimaryAction={() => {}}
        />,
    );
    assert.match(sufficientBootstrap, /<details class="group\/details/);
    assert.doesNotMatch(sufficientBootstrap, /<details[^>]*open/);

    const verifiedCleanup = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="cleanup"
            namespace="lens-deploy-16"
            handoff={{
                verified: true,
                status: 'verified',
                operations: [{ id: 'delete-ns', kind: 'Namespace', name: 'lens-deploy-16' }],
            }}
            onPrimaryAction={() => {}}
        />,
    );
    assert.match(verifiedCleanup, /<details class="group\/details/);
    assert.doesNotMatch(verifiedCleanup, /<details[^>]*open/);

    const deletedCleanup = renderToStaticMarkup(
        <DeploymentPermissionHandoff
            mode="cleanup"
            namespace="lens-deploy-16"
            handoff={{
                status: 'deleted',
                operations: [{ id: 'delete-ns', kind: 'Namespace', name: 'lens-deploy-16' }],
            }}
            onPrimaryAction={() => {}}
        />,
    );
    assert.match(deletedCleanup, /<details class="group\/details/);
    assert.doesNotMatch(deletedCleanup, /<details[^>]*open/);
});

test('DeploymentSummary renders Orchestration administrator namespace setup when adminHandoff is active and disables Deploy button', () => {
    const html = renderToStaticMarkup(
        <DeploymentSummary
            run={summaryRun()}
            draft={summaryDraft}
            adminHandoff={{
                namespace: 'lens-deploy-18',
                report: { status: 'admin_required', adminOperations: [{ id: 'ns.create', title: 'Create namespace' }] },
                script: '#!/usr/bin/env bash',
                identity: { kind: 'ServiceAccount', overrideRequired: false },
            }}
            onVerifyBootstrapAndDeploy={() => {}}
        />,
    );
    assert.match(html, /Orchestration administrator namespace setup/);
    assert.match(html, /Re-check &amp; Deploy/);
    assert.match(html, /<button[^>]*disabled=""[^>]*>Deploy<\/button>/);
});

test('DeploymentSummary renders error prominently via FormError alert', () => {
    const html = renderToStaticMarkup(
        <DeploymentSummary
            run={summaryRun()}
            draft={summaryDraft}
            confirmLabel="Confirm deployment"
            error="Insufficient free accelerators on cluster."
        />,
    );
    assert.match(html, /<p role="alert"[^>]*>Insufficient free accelerators on cluster\.<\/p>/);
    assert.match(html, /Confirm deployment/);
});

function createTestDom() {
    const makeNode = (tag, doc) => ({
        nodeType: tag === '#text' ? 3 : tag === '#comment' ? 8 : 1,
        nodeName: tag.toUpperCase(),
        tagName: tag.toUpperCase(),
        namespaceURI: 'http://www.w3.org/1999/xhtml',
        ownerDocument: doc,
        parentNode: null,
        childNodes: [],
        attributes: {},
        style: {},
        dataset: {},
        nodeValue: '',
        get textContent() {
            if (this.nodeType === 3) return this.nodeValue || '';
            if (this.nodeType === 8) return '';
            return this.childNodes.map((child) => child.textContent).join('');
        },
        set textContent(value) {
            const text = String(value);
            if (this.nodeType === 3) {
                this.nodeValue = text;
                return;
            }
            this.childNodes = text ? [doc.createTextNode(text)] : [];
            for (const child of this.childNodes) child.parentNode = this;
        },
        addEventListener() {},
        removeEventListener() {},
        setAttribute(key, value) { this.attributes[key] = String(value); },
        removeAttribute(key) { delete this.attributes[key]; },
        getAttribute(key) { return key in this.attributes ? this.attributes[key] : null; },
        hasAttribute(key) { return key in this.attributes; },
        appendChild(child) {
            if (child.parentNode) child.parentNode.removeChild(child);
            child.parentNode = this;
            this.childNodes.push(child);
            return child;
        },
        insertBefore(child, reference) {
            if (child.parentNode) child.parentNode.removeChild(child);
            child.parentNode = this;
            const index = reference ? this.childNodes.indexOf(reference) : -1;
            if (index === -1) this.childNodes.push(child);
            else this.childNodes.splice(index, 0, child);
            return child;
        },
        removeChild(child) {
            const index = this.childNodes.indexOf(child);
            if (index !== -1) {
                this.childNodes.splice(index, 1);
                child.parentNode = null;
            }
            return child;
        },
        get firstChild() { return this.childNodes[0] || null; },
        get options() { return findElements(this, (el) => el.tagName === 'OPTION'); },
        get nextSibling() {
            if (!this.parentNode) return null;
            const index = this.parentNode.childNodes.indexOf(this);
            return index >= 0 ? this.parentNode.childNodes[index + 1] || null : null;
        },
        focus() {},
        blur() {},
    });
    const listeners = new Map();
    const win = {
        addEventListener(type, handler) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(handler);
        },
        removeEventListener(type, handler) {
            listeners.get(type)?.delete(handler);
        },
        dispatch(event) {
            for (const handler of listeners.get(event.type) || []) handler(event);
        },
        setInterval,
        clearInterval,
        requestAnimationFrame: (callback) => setTimeout(callback, 0),
        cancelAnimationFrame: clearTimeout,
        HTMLIFrameElement: function HTMLIFrameElement() {},
        HTMLElement: function HTMLElement() {},
        SVGElement: function SVGElement() {},
        Node: function Node() {},
    };
    const doc = {
        nodeType: 9,
        hidden: true,
        cookie: '',
        defaultView: win,
        documentElement: null,
        body: null,
        activeElement: null,
        createElement(tag) { return makeNode(tag, doc); },
        createElementNS(ns, tag) {
            const node = makeNode(tag, doc);
            node.namespaceURI = ns;
            return node;
        },
        createTextNode(text) {
            const node = makeNode('#text', doc);
            node.nodeValue = String(text);
            return node;
        },
        createComment(text) {
            const node = makeNode('#comment', doc);
            node.nodeValue = String(text);
            return node;
        },
        addEventListener() {},
        removeEventListener() {},
        getElementById() { return null; },
    };
    win.document = doc;
    doc.documentElement = makeNode('html', doc);
    doc.body = makeNode('body', doc);
    doc.documentElement.appendChild(doc.body);
    return { doc, win };
}

function findElements(root, predicate, acc = []) {
    if (!root || root.nodeType !== 1) return acc;
    if (predicate(root)) acc.push(root);
    for (const child of root.childNodes) findElements(child, predicate, acc);
    return acc;
}

function reactProps(element) {
    const key = Object.keys(element).find((name) => name.startsWith('__reactProps$'));
    return key ? element[key] : {};
}

async function withWorkflowDom(t, fetchHandler, runScenario) {
    const prevAct = globalThis.IS_REACT_ACT_ENVIRONMENT;
    const prevDoc = globalThis.document;
    const prevWin = globalThis.window;
    const prevHtml = globalThis.HTMLElement;
    const prevSvg = globalThis.SVGElement;
    const prevIframe = globalThis.HTMLIFrameElement;
    const prevFetch = globalThis.fetch;
    const prevStorage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    const store = new Map();
    const { doc, win } = createTestDom();
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    globalThis.document = doc;
    globalThis.window = win;
    globalThis.HTMLElement = win.HTMLElement;
    globalThis.SVGElement = win.SVGElement;
    globalThis.HTMLIFrameElement = win.HTMLIFrameElement;
    // The workflow locks a deployment pool namespace while it is open.
    globalThis.fetch = async (url, options = {}) => {
        if (fetchHandler.handlesNamespaceClaims) return fetchHandler(url, options);
        if (String(url) === '/api/v1/deployments/namespace-claims') {
            return jsonResponse({ claimId: 'claim-1', clusterId: 'cluster-a', namespace: 'lens-deploy-03', state: 'locked', warnings: [] });
        }
        if (String(url).startsWith('/api/v1/deployments/namespace-claims/')) return jsonResponse({ released: true });
        return fetchHandler(url, options);
    };
    Object.defineProperty(globalThis, 'sessionStorage', {
        configurable: true,
        value: {
            getItem: (key) => (store.has(key) ? store.get(key) : null),
            setItem: (key, val) => { store.set(key, String(val)); },
            removeItem: (key) => { store.delete(key); },
        },
    });
    const container = doc.createElement('div');
    doc.body.appendChild(container);
    const root = createRoot(container);
    t.after(async () => {
        await act(async () => { root.unmount(); });
        globalThis.IS_REACT_ACT_ENVIRONMENT = prevAct;
        if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
        if (prevWin === undefined) delete globalThis.window; else globalThis.window = prevWin;
        if (prevHtml === undefined) delete globalThis.HTMLElement; else globalThis.HTMLElement = prevHtml;
        if (prevSvg === undefined) delete globalThis.SVGElement; else globalThis.SVGElement = prevSvg;
        if (prevIframe === undefined) delete globalThis.HTMLIFrameElement; else globalThis.HTMLIFrameElement = prevIframe;
        globalThis.fetch = prevFetch;
        if (prevStorage) Object.defineProperty(globalThis, 'sessionStorage', prevStorage);
        else delete globalThis.sessionStorage;
    });
    const findButton = (labelPattern) => findElements(
        doc.body,
        (el) => el.tagName === 'BUTTON' && labelPattern.test(el.textContent.trim()),
    )[0] || null;
    const clickButton = async (labelPattern) => {
        const button = findButton(labelPattern);
        assert.ok(button, `Expected button matching ${labelPattern}`);
        const props = reactProps(button);
        assert.equal(Boolean(props.disabled), false, `Expected button ${labelPattern} to be enabled`);
        await act(async () => {
            await props.onClick?.({ preventDefault() {}, stopPropagation() {} });
        });
    };
    const alerts = () => findElements(
        doc.body,
        (el) => el.getAttribute('role') === 'alert',
    ).map((el) => el.textContent.trim());
    await runScenario({ root, doc, win, findButton, clickButton, alerts });
}

function makeRestoredPlanRun() {
    return {
        id: 'run-plan-1',
        revision: 1,
        status: 'awaiting_approval',
        request: {
            deployment_name: 'qwen-serving',
            ai_provider_id: 'prov-1',
            execution_policy: { allow_trials: false },
            requirements: {
                objective: 'balanced',
                workload: {},
                hard_constraints: {},
                performance_targets: {},
                required_features: [],
                forbidden_features: [],
            },
        },
        selected_candidate: { id: 'cand-1', replicas: 1, tensor_parallel_size: 1, provider_ref: 'optimized-baseline' },
        candidates: [{ id: 'cand-1', replicas: 1, tensor_parallel_size: 1, required_gpus: 1, provider_ref: 'optimized-baseline' }],
        configuration_plan: {
            configuration: {
                checksum: 'checksum-1',
                content: { officialGuide: { renderedManifest: 'apiVersion: v1\nkind: Service\nmetadata:\n  name: inference-gateway' } },
            },
            source_bundle: {
                files: [{ name: 'deployment.yaml', content: 'apiVersion: v1\nkind: Service\nmetadata:\n  name: inference-gateway' }],
            },
            endpoints: [{ value: 'inference-gateway:80', serviceName: 'inference-gateway', port: 80 }],
            resource_estimate: { accelerators: 1, available_accelerators: 4 },
            validation: { status: 'resources_checked', warnings: [] },
        },
    };
}

const workflowDraft = {
    clusterId: 'cluster-a',
    clusterName: 'Cluster A',
    model: 'Qwen/Qwen3-8B',
    deploymentName: 'qwen-serving',
    storageVolumeId: 'vol-1',
    resumeRunId: 'run-plan-1',
};

function jsonResponse(body, status = 200) {
    return new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
    });
}

test('DeploymentWorkflow verifyBootstrapAndDeploy forwards verified namespace and initialized endpoint to approve', async (t) => {
    const planRun = makeRestoredPlanRun();
    const approvePayloads = [];
    const startedRuns = [];
    await withWorkflowDom(
        t,
        async (url, options = {}) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: false,
                    status: 'admin_required',
                    namespace: 'lens-deploy-14',
                    identity: { kind: 'ServiceAccount', name: 'deployer', namespace: 'team-ns', overrideRequired: false },
                    adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                });
            }
            if (url === '/api/v1/deployments/permission-remediation') {
                return jsonResponse({
                    script: '#!/usr/bin/env bash\nkubectl apply -f -',
                    namespace: 'lens-deploy-10',
                    bootstrapDigest: 'digest-1',
                });
            }
            if (url === '/api/v1/deployments/admin-handoff/verify') {
                return jsonResponse({
                    verified: true,
                    status: 'verified',
                    namespace: 'lens-deploy-10',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                approvePayloads.push(JSON.parse(options.body));
                return jsonResponse({ ...planRun, status: 'deploying', deployment_run_id: 'exec-run-1' }, 202);
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, clickButton }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow
                            draft={workflowDraft}
                            mode="manual"
                            embedded
                            onDeploymentStarted={(result) => startedRuns.push(result)}
                        />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);
            await clickButton(/Re-check & Deploy/);

            assert.equal(approvePayloads.length, 1);
            assert.deepEqual(approvePayloads[0], {
                configuration_checksum: 'checksum-1',
                endpoint: 'inference-gateway:80',
                namespace: 'lens-deploy-10',
            });
            assert.equal(startedRuns.length, 1);
            assert.equal(startedRuns[0].deployment_run_id, 'exec-run-1');
        },
    );
});

test('DeploymentWorkflow verifyBootstrapAndDeploy surfaces 409 approve conflict prominently and re-enables Confirm deployment', async (t) => {
    const planRun = makeRestoredPlanRun();
    let approveCalls = 0;
    await withWorkflowDom(
        t,
        async (url) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: false,
                    status: 'admin_required',
                    namespace: 'lens-deploy-10',
                    identity: { kind: 'ServiceAccount', name: 'deployer', namespace: 'team-ns', overrideRequired: false },
                    adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                });
            }
            if (url === '/api/v1/deployments/permission-remediation') {
                return jsonResponse({
                    script: '#!/usr/bin/env bash\nkubectl apply -f -',
                    namespace: 'lens-deploy-10',
                });
            }
            if (url === '/api/v1/deployments/admin-handoff/verify') {
                return jsonResponse({
                    verified: true,
                    status: 'verified',
                    namespace: 'lens-deploy-10',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                approveCalls += 1;
                return jsonResponse({ detail: 'Model cache PVC is not bound in target namespace.' }, 409);
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, findButton, clickButton, alerts }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);
            assert.equal(Boolean( reactProps(findButton(/^Confirm deployment$/)).disabled ), true);

            await clickButton(/Re-check & Deploy/);
            assert.equal(approveCalls, 1);
            assert.ok(
                alerts().some((text) => text.includes('Model cache PVC is not bound in target namespace.')),
                `Expected conflict detail in alerts, got: ${JSON.stringify(alerts())}`,
            );
            const confirmBtn = findButton(/^Confirm deployment$/);
            assert.ok(confirmBtn);
            assert.equal(Boolean(reactProps(confirmBtn).disabled), false);
        },
    );
});

test('DeploymentWorkflow deploy passes checked namespace to approve and opens adminHandoff on 409 deployment_admin_setup_required', async (t) => {
    const planRun = makeRestoredPlanRun();
    const approvePayloads = [];
    await withWorkflowDom(
        t,
        async (url, options = {}) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: true,
                    status: 'sufficient',
                    namespace: 'lens-deploy-10',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                approvePayloads.push(JSON.parse(options.body));
                return jsonResponse({
                    code: 'deployment_admin_setup_required',
                    detail: 'Namespace setup is required before deploying.',
                    namespace: 'lens-deploy-10',
                    identity: { kind: 'ServiceAccount', name: 'deployer', namespace: 'team-ns', overrideRequired: false },
                    adminOperations: [{ id: 'ns.create', title: 'Create namespace and RBAC' }],
                    script: '#!/usr/bin/env bash\nkubectl apply -f -',
                }, 409);
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, doc, findButton, clickButton }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);

            assert.equal(approvePayloads.length, 1);
            assert.equal(approvePayloads[0].namespace, 'lens-deploy-10');
            assert.match(doc.body.textContent, /Orchestration administrator namespace setup/);
            assert.ok(findButton(/Re-check & Deploy/), 'Expected adminHandoff Re-check & Deploy button to render');
            assert.equal(Boolean(reactProps(findButton(/^Confirm deployment$/)).disabled), true);
        },
    );
});

test('DeploymentWorkflow requires gap acknowledgment and auto-confirms only after preflight passes', async (t) => {
    const planRun = { ...makeRestoredPlanRun(), performance_gaps: ['P95 TTFT is not verified.'] };
    const approvePayloads = [];
    const startedRuns = [];
    await withWorkflowDom(
        t,
        async (url, options = {}) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: true,
                    status: 'sufficient',
                    namespace: 'lens-deploy-13',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                const payload = JSON.parse(options.body);
                approvePayloads.push(payload);
                if (!payload.prepared_plan_id) {
                    return jsonResponse({
                        ...planRun,
                        configuration_plan: {
                            ...planRun.configuration_plan,
                            validation: {
                                ...planRun.configuration_plan.validation,
                                preparedDeployment: {
                                    id: 'prep-pass-1',
                                    digest: 'sha256:prep-pass-1',
                                    preflight: { status: 'pass', errors: [], unmodeled: [] },
                                    cases: [{ namespace: 'lens-deploy-13' }],
                                },
                            },
                        },
                    });
                }
                return jsonResponse({ ...planRun, status: 'deploying', deployment_run_id: 'exec-pass-1' }, 202);
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, doc, findButton, clickButton }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow
                            draft={workflowDraft}
                            mode="manual"
                            embedded
                            onDeploymentStarted={(result) => startedRuns.push(result)}
                        />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            assert.equal(reactProps(findButton(/^Confirm deployment$/)).disabled, true);
            assert.equal(approvePayloads.length, 0);
            const checkbox = findElements(doc.body, element => element.tagName === 'INPUT'
                && element.parentNode?.textContent.includes('I acknowledge these performance gaps'))[0];
            assert.ok(checkbox);
            await act(async () => reactProps(checkbox).onChange({ target: { checked: true } }));
            await clickButton(/^Confirm deployment$/);

            assert.equal(approvePayloads.length, 2);
            assert.deepEqual(approvePayloads[0], {
                configuration_checksum: 'checksum-1',
                acknowledge_performance_gap: true,
                endpoint: 'inference-gateway:80',
                namespace: 'lens-deploy-13',
            });
            assert.deepEqual(approvePayloads[1], {
                configuration_checksum: 'checksum-1',
                acknowledge_performance_gap: true,
                endpoint: 'inference-gateway:80',
                namespace: 'lens-deploy-13',
                prepared_plan_id: 'prep-pass-1',
                expected_plan_digest: 'sha256:prep-pass-1',
                acknowledge_unknown: false,
            });
            assert.equal(startedRuns.length, 1);
            assert.equal(startedRuns[0].deployment_run_id, 'exec-pass-1');
        },
    );
});

test('DeploymentWorkflow Non-Admin Re-check & Deploy clears adminHandoff on unknown preflight and completes step 2 with frozen namespace', async (t) => {
    const planRun = makeRestoredPlanRun();
    const permissionCheckPayloads = [];
    const approvePayloads = [];
    const startedRuns = [];
    await withWorkflowDom(
        t,
        async (url, options = {}) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                const payload = JSON.parse(options.body);
                permissionCheckPayloads.push(payload);
                if (payload.prepared_plan_id === 'prep-unk-1') {
                    return jsonResponse({
                        sufficient: true,
                        status: 'sufficient',
                        namespace: 'lens-deploy-11',
                    });
                }
                return jsonResponse({
                    sufficient: false,
                    status: 'admin_required',
                    namespace: 'lens-deploy-10',
                    identity: { kind: 'ServiceAccount', name: 'deployer', namespace: 'team-ns', overrideRequired: false },
                    adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                });
            }
            if (url === '/api/v1/deployments/permission-remediation') {
                return jsonResponse({
                    script: '#!/usr/bin/env bash\nkubectl apply -f -',
                    namespace: 'lens-deploy-10',
                    bootstrapDigest: 'digest-unk-1',
                });
            }
            if (url === '/api/v1/deployments/admin-handoff/verify') {
                return jsonResponse({
                    verified: true,
                    status: 'verified',
                    namespace: 'lens-deploy-10',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                const payload = JSON.parse(options.body);
                approvePayloads.push(payload);
                if (!payload.prepared_plan_id) {
                    return jsonResponse({
                        ...planRun,
                        configuration_plan: {
                            ...planRun.configuration_plan,
                            validation: {
                                ...planRun.configuration_plan.validation,
                                preparedDeployment: {
                                    id: 'prep-unk-1',
                                    digest: 'sha256:prep-unk-1',
                                    preflight: {
                                        status: 'unknown',
                                        errors: [],
                                        unmodeled: ['RuntimeClass inspection is restricted (403)'],
                                    },
                                    cases: [{ namespace: 'lens-deploy-11' }],
                                },
                            },
                        },
                    });
                }
                return jsonResponse({ ...planRun, status: 'deploying', deployment_run_id: 'exec-unk-1' }, 202);
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, findButton, clickButton }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow
                            draft={workflowDraft}
                            mode="manual"
                            embedded
                            onDeploymentStarted={(result) => startedRuns.push(result)}
                        />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);
            await clickButton(/Re-check & Deploy/);

            assert.equal(findButton(/Re-check & Deploy/), null, 'Expected adminHandoff to clear after unknown prepared plan returns');
            const acceptBtn = findButton(/^Accept risks and deploy$/);
            const backBtn = findButton(/Back to edit/);
            assert.ok(acceptBtn);
            assert.ok(backBtn);
            assert.equal(Boolean(reactProps(acceptBtn).disabled), false);
            assert.equal(Boolean(reactProps(backBtn).disabled), false);

            await clickButton(/^Accept risks and deploy$/);

            assert.equal(permissionCheckPayloads.length, 2);
            assert.equal(permissionCheckPayloads[1].prepared_plan_id, 'prep-unk-1');
            assert.equal(permissionCheckPayloads[1].namespace, 'lens-deploy-11');
            assert.equal(approvePayloads.length, 2);
            assert.deepEqual(approvePayloads[1], {
                configuration_checksum: 'checksum-1',
                endpoint: 'inference-gateway:80',
                namespace: 'lens-deploy-11',
                prepared_plan_id: 'prep-unk-1',
                expected_plan_digest: 'sha256:prep-unk-1',
                acknowledge_unknown: true,
            });
            assert.equal(startedRuns.length, 1);
            assert.equal(startedRuns[0].deployment_run_id, 'exec-unk-1');
        },
    );
});

test('DeploymentWorkflow clears adminHandoff and blocks confirm when prepared plan preflight fails', async (t) => {
    const planRun = makeRestoredPlanRun();
    await withWorkflowDom(
        t,
        async (url) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: false,
                    status: 'admin_required',
                    namespace: 'lens-deploy-10',
                    identity: { kind: 'ServiceAccount', name: 'deployer', namespace: 'team-ns', overrideRequired: false },
                    adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                });
            }
            if (url === '/api/v1/deployments/permission-remediation') {
                return jsonResponse({ script: '#!/usr/bin/env bash', namespace: 'lens-deploy-10' });
            }
            if (url === '/api/v1/deployments/admin-handoff/verify') {
                return jsonResponse({ verified: true, status: 'verified', namespace: 'lens-deploy-10' });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                return jsonResponse({
                    ...planRun,
                    configuration_plan: {
                        ...planRun.configuration_plan,
                        validation: {
                            ...planRun.configuration_plan.validation,
                            preparedDeployment: {
                                id: 'prep-fail-1',
                                digest: 'sha256:prep-fail-1',
                                preflight: {
                                    status: 'fail',
                                    errors: [{ code: 'REQUIRED_CRD_UNAVAILABLE', message: 'DisaggregatedSet CRD is not installed' }],
                                    unmodeled: [],
                                },
                                cases: [{ namespace: 'lens-deploy-10' }],
                            },
                        },
                    },
                });
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, findButton, clickButton, alerts }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);
            await clickButton(/Re-check & Deploy/);

            assert.equal(findButton(/Re-check & Deploy/), null);
            assert.equal(Boolean(reactProps(findButton(/^Confirm deployment$/)).disabled), true);
            assert.equal(Boolean(reactProps(findButton(/Back to edit/)).disabled), false);
            assert.ok(alerts().some((text) => text.includes('DisaggregatedSet CRD is not installed')));
        },
    );
});

test('DeploymentPermissionHandoff renders optional Dismiss button only when onDismiss is provided', () => {
    const withoutDismiss = renderToStaticMarkup(
        <DeploymentPermissionHandoff mode="bootstrap" namespace="lens-deploy-18" onPrimaryAction={() => {}} />,
    );
    assert.doesNotMatch(withoutDismiss, />Dismiss<\/button>/);

    const withDismiss = renderToStaticMarkup(
        <DeploymentPermissionHandoff mode="bootstrap" namespace="lens-deploy-18" onPrimaryAction={() => {}} onDismiss={() => {}} />,
    );
    assert.match(withDismiss, />Dismiss<\/button>/);
});

test('DeploymentWorkflow step-2 auto-confirm forwards frozenNamespace and preserves preparedPlanId on 403 deployment_admin_setup_required', async (t) => {
    const planRun = makeRestoredPlanRun();
    const approvePayloads = [];
    const remediationPayloads = [];
    const verifyPayloads = [];
    const startedRuns = [];
    let step2Attempts = 0;
    await withWorkflowDom(
        t,
        async (url, options = {}) => {
            if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
            if (url === '/api/v1/deployments/permission-check') {
                return jsonResponse({
                    sufficient: true,
                    status: 'sufficient',
                    namespace: 'lens-deploy-15',
                });
            }
            if (url === '/api/agentic-deployments/run-plan-1/approve') {
                const payload = JSON.parse(options.body);
                approvePayloads.push(payload);
                if (!payload.prepared_plan_id) {
                    return jsonResponse({
                        ...planRun,
                        configuration_plan: {
                            ...planRun.configuration_plan,
                            validation: {
                                ...planRun.configuration_plan.validation,
                                preparedDeployment: {
                                    id: 'prep-frozen-pass',
                                    digest: 'sha256:prep-frozen-pass',
                                    preflight: { status: 'pass', errors: [], unmodeled: [] },
                                    cases: [{ namespace: 'lens-deploy-12' }],
                                },
                            },
                        },
                    });
                }
                step2Attempts += 1;
                if (step2Attempts === 1) {
                    return jsonResponse({
                        code: 'deployment_admin_setup_required',
                        detail: 'Orchestration administrator setup required.',
                        identity: { kind: 'ServiceAccount', name: 'lens-edit', namespace: 'lens-edit', overrideRequired: false },
                        adminOperations: [{ id: 'ns.create', title: 'Create namespace' }],
                    }, 403);
                }
                return jsonResponse({ ...planRun, status: 'deploying', deployment_run_id: 'exec-frozen-pass' }, 202);
            }
            if (url === '/api/v1/deployments/permission-remediation') {
                remediationPayloads.push(JSON.parse(options.body));
                return jsonResponse({
                    script: '#!/usr/bin/env bash\nkubectl apply -f -',
                    namespace: 'lens-deploy-12',
                    bootstrapDigest: 'digest-frozen-pass',
                });
            }
            if (url === '/api/v1/deployments/admin-handoff/verify') {
                verifyPayloads.push(JSON.parse(options.body));
                return jsonResponse({
                    verified: true,
                    status: 'verified',
                    namespace: 'lens-deploy-12',
                });
            }
            throw new Error(`Unexpected fetch: ${url}`);
        },
        async ({ root, findButton, clickButton }) => {
            await act(async () => {
                root.render(
                    <AuthContext.Provider value={{ can: () => true }}>
                        <DeploymentWorkflow
                            draft={workflowDraft}
                            mode="manual"
                            embedded
                            onDeploymentStarted={(result) => startedRuns.push(result)}
                        />
                    </AuthContext.Provider>,
                );
            });
            await clickButton(/Review & deploy/);
            await clickButton(/^Confirm deployment$/);

            assert.equal(approvePayloads.length, 2);
            assert.equal(approvePayloads[1].namespace, 'lens-deploy-12');
            assert.equal(approvePayloads[1].prepared_plan_id, 'prep-frozen-pass');
            assert.equal(remediationPayloads.length, 1);
            assert.equal(remediationPayloads[0].prepared_plan_id, 'prep-frozen-pass');
            assert.equal(remediationPayloads[0].namespace, 'lens-deploy-12');
            assert.ok(findButton(/Re-check & Deploy/));

            await clickButton(/Re-check & Deploy/);

            assert.equal(verifyPayloads.length, 1);
            assert.equal(verifyPayloads[0].prepared_plan_id, 'prep-frozen-pass');
            assert.equal(verifyPayloads[0].namespace, 'lens-deploy-12');
            assert.equal(approvePayloads.length, 3);
            assert.equal(approvePayloads[2].prepared_plan_id, 'prep-frozen-pass');
            assert.equal(startedRuns.length, 1);
            assert.equal(startedRuns[0].deployment_run_id, 'exec-frozen-pass');
        },
    );
});

test('DeploymentSummary disables Recheck resources while adminHandoff is generating or verifying', () => {
    for (const flag of [{ generating: true }, { verifying: true }]) {
        const html = renderToStaticMarkup(
            <DeploymentSummary
                run={summaryRun()}
                draft={summaryDraft}
                adminHandoff={{
                    namespace: 'lens-deploy-18',
                    report: { status: 'admin_required', adminOperations: [{ id: 'ns.create', title: 'Create namespace' }] },
                    ...flag,
                }}
            />,
        );
        assert.match(html, /<button[^>]*disabled=""[^>]*>Recheck resources<\/button>/);
    }
});

test('DeploymentSummary renders collapsed preflight scope notes without configuration warning alert when warnings are empty', () => {
    const notes = [
        'Node capacity derived from Prometheus metrics (cluster-wide Kubernetes read restricted).',
        'Admission, quota, competing scheduling and rollout surge are not reserved or simulated',
    ];
    for (const planPatch of [
        { validation: { status: 'resources_checked', warnings: [], unmodeled: [...notes, notes[0]] } },
        { validation: { status: 'resources_checked', warnings: [], hardware: { unmodeled: notes } } },
        {
            validation: { status: 'resources_checked', warnings: [] },
            source_bundle: { files: [{ name: 'deployment.yaml', content: 'manifest' }], validation: { unmodeled: notes } },
        },
        {
            validation: { status: 'resources_checked', warnings: [] },
            source_bundle: { files: [{ name: 'deployment.yaml', content: 'manifest' }], validation: { hardware: { unmodeled: notes } } },
        },
    ]) {
        const run = {
            ...summaryRun(),
            configuration_plan: {
                ...summaryRun().configuration_plan,
                ...planPatch,
            },
        };
        const html = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} endpoint="inference:80" />);
        assert.doesNotMatch(html, /configuration warning/);
        assert.match(html, /<details class="deployment-check deployment-tone-neutral flex-col"><summary[^>]*>.*?Preflight scope notes \(2\)<\/summary>/);
        assert.doesNotMatch(html, /<details class="deployment-check deployment-tone-neutral flex-col"[^>]*open/);
        for (const note of notes) {
            assert.match(html, new RegExp(note.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
        }
    }
});

test('DeploymentSummary sanitizes malformed unmodeled entries and merges distinct notes across locations', () => {
    const run = {
        ...summaryRun(),
        configuration_plan: {
            ...summaryRun().configuration_plan,
            validation: {
                status: 'resources_checked',
                warnings: [],
                unmodeled: [null, '', '   ', '\t', { bad: true }, '  Note from validation  '],
                hardware: { unmodeled: ['Note from validation', 'Note from validation hardware'] },
            },
            source_bundle: {
                files: [{ name: 'deployment.yaml', content: 'manifest' }],
                validation: {
                    unmodeled: ['  Note from bundle  ', 'Note from validation hardware'],
                    hardware: { unmodeled: ['Note from bundle hardware', 42] },
                },
            },
        },
    };
    const html = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} endpoint="inference:80" />);
    assert.doesNotMatch(html, /configuration warning/);
    assert.match(html, /Preflight scope notes \(4\)/);
    assert.match(html, /<li>Note from validation<\/li>/);
    assert.match(html, /<li>Note from validation hardware<\/li>/);
    assert.match(html, /<li>Note from bundle<\/li>/);
    assert.match(html, /<li>Note from bundle hardware<\/li>/);

    const dirtyOnlyRun = {
        ...summaryRun(),
        configuration_plan: {
            ...summaryRun().configuration_plan,
            validation: {
                status: 'resources_checked',
                warnings: [],
                unmodeled: 'not-an-array',
                hardware: { unmodeled: [null, '', '   ', '\t', { bad: true }] },
            },
            source_bundle: {
                files: [{ name: 'deployment.yaml', content: 'manifest' }],
                validation: { unmodeled: 123 },
            },
        },
    };
    const dirtyHtml = renderToStaticMarkup(<DeploymentSummary run={dirtyOnlyRun} draft={summaryDraft} endpoint="inference:80" />);
    assert.doesNotMatch(dirtyHtml, /Preflight scope notes/);
});

test('DeploymentSummary renders N configuration warning(s) alongside preflight scope notes when warnings are non-empty', () => {
    const run = summaryRun();
    run.configuration_plan.validation = {
        status: 'resources_checked',
        warnings: ['Could not verify external PVC/weights (403 Forbidden).', 'Check storage access on each node.'],
        unmodeled: ['Admission, quota, competing scheduling and rollout surge are not reserved or simulated'],
    };
    const html = renderToStaticMarkup(<DeploymentSummary run={run} draft={summaryDraft} />);
    assert.match(html, /2 configuration warnings/);
    assert.match(html, /Could not verify external PVC\/weights \(403 Forbidden\)\./);
    assert.match(html, /Check storage access on each node\./);
    assert.match(html, /<details class="deployment-check deployment-tone-neutral flex-col"><summary[^>]*>.*?Preflight scope notes \(1\)<\/summary>/);
    assert.doesNotMatch(html, /<details class="deployment-check deployment-tone-neutral flex-col"[^>]*open/);
});

test('DeploymentPlanReview Checks tab falls back and merges sanitized preflight scope notes across validation and hardware', async (t) => {
    await withWorkflowDom(
        t,
        async () => {
            throw new Error('Unexpected fetch');
        },
        async ({ root, doc, clickButton }) => {
            await act(async () => {
                root.render(
                    <DeploymentPlanReview
                        content={'apiVersion: v1\nkind: Service\nmetadata:\n  name: endpoint'}
                        validation={{
                            status: 'resources_checked',
                            warnings: [],
                            unmodeled: [null, '   ', { bad: true }],
                            hardware: {
                                unmodeled: [
                                    '  Admission, quota, competing scheduling and rollout surge are not reserved or simulated  ',
                                    'Admission, quota, competing scheduling and rollout surge are not reserved or simulated',
                                ],
                            },
                        }}
                    />,
                );
            });
            await clickButton(/^Checks$/);
            const detailsList = findElements(doc.body, (el) => el.tagName === 'DETAILS');
            const scopeDetails = detailsList.find((el) => /Preflight scope notes \(1\)/.test(el.textContent));
            assert.ok(scopeDetails, 'Expected collapsed Preflight scope notes details element in Checks tab');
            assert.equal(scopeDetails.hasAttribute('open'), false);
            assert.match(scopeDetails.textContent, /Admission, quota, competing scheduling and rollout surge are not reserved or simulated/);
            assert.equal(detailsList.some((el) => /warnings/.test(el.textContent)), false);

            await act(async () => {
                root.render(
                    <DeploymentPlanReview
                        content={'apiVersion: v1\nkind: Service\nmetadata:\n  name: endpoint'}
                        validation={{
                            status: 'resources_checked',
                            warnings: [],
                            unmodeled: ['Top-level scope note'],
                            hardware: { unmodeled: ['Top-level scope note', 'Hardware scope note'] },
                        }}
                    />,
                );
            });
            const updatedDetails = findElements(doc.body, (el) => el.tagName === 'DETAILS');
            const mergedScope = updatedDetails.find((el) => /Preflight scope notes \(2\)/.test(el.textContent));
            assert.ok(mergedScope, 'Expected merged Preflight scope notes (2) in Checks tab');
            assert.match(mergedScope.textContent, /Top-level scope note/);
            assert.match(mergedScope.textContent, /Hardware scope note/);
        },
    );
});

test('DeploymentWorkflow locks a pool namespace while open, shows it and releases it on cancel', async (t) => {
    const planRun = makeRestoredPlanRun();
    const calls = [];
    const handler = async (url, options = {}) => {
        calls.push([url, options.body ? JSON.parse(options.body) : null]);
        if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
        if (url === '/api/v1/deployments/namespace-claims') {
            return jsonResponse({ claimId: 'claim-9', clusterId: 'cluster-a', namespace: 'lens-deploy-07', state: 'locked', warnings: ['Only 2 deployment namespace(s) are available (warning threshold 3).'] });
        }
        if (url === '/api/v1/deployments/namespace-claims/claim-9/release') return jsonResponse({ released: true });
        throw new Error(`Unexpected fetch: ${url}`);
    };
    handler.handlesNamespaceClaims = true;
    await withWorkflowDom(t, handler, async ({ root, doc, findButton }) => {
        await act(async () => {
            root.render(
                <AuthContext.Provider value={{ can: () => true }}>
                    <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                </AuthContext.Provider>,
            );
        });
        await act(async () => {});
        assert.deepEqual(calls.find(([url]) => url === '/api/v1/deployments/namespace-claims')?.[1], { cluster_id: 'cluster-a' });
        assert.match(doc.body.textContent, /lens-deploy-07/);
        assert.match(doc.body.textContent, /Only 2 deployment namespace/);
        assert.ok(findButton(/^Expand pool$/));
        await act(async () => { root.render(<div />); });
        assert.ok(calls.some(([url]) => url === '/api/v1/deployments/namespace-claims/claim-9/release'));
    });
});

test('DeploymentWorkflow releases a claim that arrives after unmount', async t => {
    const releases = [];
    let resolveClaim;
    const handler = async url => {
        if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(makeRestoredPlanRun());
        if (url === '/api/v1/deployments/namespace-claims') return new Promise(resolve => { resolveClaim = resolve; });
        releases.push(url);
        return jsonResponse({ released: true });
    };
    handler.handlesNamespaceClaims = true;
    await withWorkflowDom(t, handler, async ({ root }) => {
        await act(async () => { root.render(<AuthContext.Provider value={{ can: () => true }}>
            <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
        </AuthContext.Provider>); });
        assert.equal(typeof resolveClaim, 'function');
        await act(async () => { root.render(null); });
        await act(async () => { resolveClaim(jsonResponse({ claimId: 'late', namespace: 'lens-deploy-01' })); });
        assert.ok(releases.includes('/api/v1/deployments/namespace-claims/late/release'));
    });
});

test('DeploymentWorkflow shows the pool administrator script when no namespace is available', async (t) => {
    const planRun = makeRestoredPlanRun();
    const handler = async (url) => {
        if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(planRun);
        if (url === '/api/v1/deployments/namespace-claims') {
            return jsonResponse({
                code: 'namespace_pool_exhausted',
                detail: 'No deployment namespace is available.',
                pool: { warnings: [] },
                adminScript: { script: '#!/usr/bin/env bash\nkubectl apply -f -', scriptFilename: 'lens-deploy-pool-cluster-a.sh', namespaces: ['lens-deploy-21', 'lens-deploy-22'], identity: { kind: 'User', name: 'dev', overrideRequired: false } },
            }, 409);
        }
        if (url.startsWith('/api/v1/deployments/namespace-claims/')) return jsonResponse({ released: false });
        throw new Error(`Unexpected fetch: ${url}`);
    };
    handler.handlesNamespaceClaims = true;
    await withWorkflowDom(t, handler, async ({ root, doc, findButton }) => {
        await act(async () => {
            root.render(
                <AuthContext.Provider value={{ can: () => true }}>
                    <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                </AuthContext.Provider>,
            );
        });
        await act(async () => {});
        assert.match(doc.body.textContent, /lens-deploy-21, lens-deploy-22/);
        assert.ok(findButton(/Verify pool & continue/));
    });
});

test('DeploymentWorkflow releases on pagehide and reclaims after a bfcache restore', async (t) => {
    let claimCount = 0;
    const releases = [];
    const handler = async (url) => {
        if (url === '/api/agentic-deployments/run-plan-1') return jsonResponse(makeRestoredPlanRun());
        if (url === '/api/v1/deployments/namespace-claims') {
            claimCount += 1;
            return jsonResponse({
                claimId: `claim-${claimCount}`,
                clusterId: 'cluster-a',
                namespace: `lens-deploy-0${claimCount}`,
                state: 'locked',
                warnings: [],
            });
        }
        if (url.includes('/release')) {
            releases.push(url);
            return jsonResponse({ released: true });
        }
        throw new Error(`Unexpected fetch: ${url}`);
    };
    handler.handlesNamespaceClaims = true;
    await withWorkflowDom(t, handler, async ({ root, doc, win }) => {
        await act(async () => {
            root.render(
                <AuthContext.Provider value={{ can: () => true }}>
                    <DeploymentWorkflow draft={workflowDraft} mode="manual" embedded />
                </AuthContext.Provider>,
            );
        });
        await act(async () => {});
        assert.equal(claimCount, 1);
        assert.match(doc.body.textContent, /lens-deploy-01/);

        await act(async () => { win.dispatch({ type: 'pagehide' }); });

        assert.ok(releases.includes('/api/v1/deployments/namespace-claims/claim-1/release'));
        assert.doesNotMatch(doc.body.textContent, /lens-deploy-01/);

        await act(async () => { win.dispatch({ type: 'pageshow', persisted: true }); });
        await act(async () => {});

        assert.equal(claimCount, 2);
        assert.match(doc.body.textContent, /lens-deploy-02/);
        assert.doesNotMatch(doc.body.textContent, /Could not renew the deployment namespace lock/);
    });
});

test('InferenceDesigner preserves keda-epp when autoscalingEnabled is on and Reset to baseline keeps it', async (t) => {
    const { registerHooks } = await import('node:module');
    const hook = registerHooks({
        load(url, context, nextLoad) {
            if (url.endsWith('.css')) return { format: 'module', shortCircuit: true, source: '' };
            return nextLoad(url, context);
        },
    });
    t.after(() => hook.deregister?.());
    const { InferenceDesigner } = await import('./inference-designer/InferenceDesigner.jsx');
    const { InferenceGuidePresets } = await import('./inference-designer/InferenceGuidePresets.jsx');
    const catalog = {
        commit: 'a'.repeat(40),
        environment: { ROUTER_STANDALONE_CHART: 'oci://example.test/llm-d-router-standalone', ROUTER_CHART_VERSION: '1.0.0' },
        officialGuides: [
            { id: 'optimized-baseline', title: 'Optimized baseline' },
            { id: 'runtime-inventory', title: 'Runtime inventory' },
            { id: 'workload-autoscaling/keda-epp', title: 'KEDA EPP' },
        ],
        guides: [
            {
                id: 'optimized-baseline',
                title: 'Optimized baseline',
                variables: { GUIDE_NAME: 'optimized-baseline', ACCELERATOR_TYPE: { default: 'gpu' }, MODEL_SERVER: { default: 'vllm' }, INFRA_PROVIDER: { default: 'base' } },
                steps: { deploy: {
                    values: [{ run: 'export VALUES="${REPO_ROOT}/guides/${GUIDE_NAME}/router/values.yaml"' }],
                    standalone: [{ run: 'helm install ${GUIDE_NAME} ${ROUTER_STANDALONE_CHART} -f ${REPO_ROOT}/guides/recipes/router/base.values.yaml -f ${VALUES}' }],
                    modelserver: [{ run: 'kubectl apply -k ${REPO_ROOT}/guides/${GUIDE_NAME}/modelserver/${ACCELERATOR_TYPE}/${MODEL_SERVER}/${INFRA_PROVIDER}' }],
                } },
            },
            { id: 'runtime-inventory', title: 'Runtime inventory', steps: { deploy: {} } },
            {
                id: 'workload-autoscaling/keda-epp',
                title: 'KEDA EPP',
                variables: { SIGNAL: { default: 'inflight', values: ['inflight', 'queue'] } },
                steps: { deploy: { inflight: [{ when: { SIGNAL: ['inflight'] }, run: 'kubectl apply -k SOURCE/guides/workload-autoscaling/keda-epp/inflight' }] } },
            },
        ],
        assets: [
            { path: 'guides/optimized-baseline/modelserver/gpu/vllm/base', guide: 'optimized-baseline', kind: 'kustomize' },
            { path: 'guides/optimized-baseline/router/values.yaml', guide: 'optimized-baseline', kind: 'values', content: '{}' },
            { path: 'guides/recipes/router/base.values.yaml', guide: 'recipes', kind: 'values', content: '{}' },
            { path: 'guides/runtime-inventory/chart', guide: 'runtime-inventory', kind: 'chart', version: '0.1.0' },
            { path: 'guides/workload-autoscaling/keda-epp/inflight', guide: 'workload-autoscaling/keda-epp', kind: 'kustomize' },
        ],
    };
    const initialDraft = {
        clusterId: 'cluster-a',
        model: 'test/model',
        accelerator: 'gpu',
        sourceNamespace: 'lens-deploy-01',
        sourceCommit: catalog.commit,
        autoscalingEnabled: true,
        selectedGuides: ['optimized-baseline', 'runtime-inventory', 'workload-autoscaling/keda-epp'],
        capabilityOverrides: {},
        guideChoices: {},
        sourceVariables: {},
        sourceUnits: [],
        sourceRouter: { mode: 'standalone', values: [] },
    };
    await withWorkflowDom(t, async (url) => {
        if (String(url).includes('/api/guide-planning/source-catalog')) return jsonResponse(catalog);
        if (String(url).includes('/api/cluster/session')) return jsonResponse({ sessionId: 'session-1' });
        if (String(url).includes('/api/guide-planning/source-preview')) return jsonResponse({ files: [] });
        throw new Error(`Unexpected fetch: ${url}`);
    }, async ({ root, doc, clickButton }) => {
        await act(async () => {
            root.render(
                <AuthContext.Provider value={{ can: () => true }}>
                    <InferenceDesigner
                        initialDraft={initialDraft}
                        clusterName="Fixture"
                        review={{ open: true, tab: 'parameters', onTab: () => {}, onClose: () => {} }}
                    />
                </AuthContext.Provider>,
            );
        });
        await act(async () => {});
        assert.match(doc.body.textContent, /KEDA EPP/);
        assert.doesNotMatch(doc.body.textContent, /Enable automatic scaling before adding workload-autoscaling\/keda-epp/);

        let latestPatch = null;
        await act(async () => {
            root.render(
                <InferenceGuidePresets
                    catalog={catalog}
                    draft={initialDraft}
                    includedGuides={initialDraft.selectedGuides}
                    change={(patch) => { latestPatch = patch; }}
                />,
            );
        });
        await clickButton(/Reset to baseline/);
        assert.deepEqual(latestPatch?.selectedGuides, ['workload-autoscaling/keda-epp']);
    });
});

test('DeploymentSummary displays automatic scaling status only when enabled on the plan', () => {
    const base = summaryRun();
    base.selected_candidate = { replicas: 2, tensor_parallel_size: 2 };
    base.configuration_plan.source_draft = { autoscalingEnabled: false };
    const withoutScaling = renderToStaticMarkup(<DeploymentSummary run={base} draft={summaryDraft} />);
    assert.doesNotMatch(withoutScaling, /Auto-scaling|KEDA · in-flight/);

    const scaled = summaryRun();
    scaled.selected_candidate = { replicas: 2, tensor_parallel_size: 2 };
    scaled.configuration_plan.source_draft = { autoscalingEnabled: true };
    const withScaling = renderToStaticMarkup(<DeploymentSummary run={scaled} draft={summaryDraft} />);
    assert.match(withScaling, /2 × TP2 · Auto-scaling/);
    assert.match(withScaling, /KEDA · in-flight signal/);
    assert.match(withScaling, /aria-label="Automatic scaling status"[\s\S]*KEDA · in-flight/);
});

test('ModelMarketPage syncs automatic scaling on return from plan and regenerates from current form instead of stale sessionStorage', async (t) => {
    const { registerHooks } = await import('node:module');
    const hook = registerHooks({
        load(url, context, nextLoad) {
            if (url.endsWith('.css')) return { format: 'module', shortCircuit: true, source: '' };
            return nextLoad(url, context);
        },
    });
    t.after(() => hook.deregister?.());
    const { MODELS } = await import('@repo/shared/catalog');
    const { default: ModelMarketPage } = await import('../../model-market/ui/ModelMarketPage.jsx');
    const targetModel = MODELS[0];
    const streamPayloads = [];
    const runs = new Map();
    const sseResponse = (run) => new Response(
        `event: complete\ndata: ${JSON.stringify(run)}\n\n`,
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
    );

    await withWorkflowDom(t, async (url, options = {}) => {
        const path = String(url);
        if (path.startsWith('/api/v1/model-catalog')) return jsonResponse({ items: [targetModel] });
        if (path === '/api/cluster/clusters') return jsonResponse({ items: [{ id: 'cluster-a', name: 'Cluster A', ready: true }] });
        if (path.startsWith('/api/cluster/overview')) return jsonResponse({ kubernetes: { hardware: { usableGpuCount: 4 }, nodes: [] } });
        if (path.startsWith('/api/v1/storage/volumes') || path.startsWith('/api/storage/volumes')) {
            return jsonResponse({ items: [{ id: 'vol-1', name: 'Cache Volume', status: 'ready', purpose: 'model-cache', namespace: 'lens-system' }] });
        }
        if (path.startsWith('/api/v1/model-cache') || path.startsWith('/api/model-cache')) {
            return jsonResponse({ items: [{ id: 'entry-1', status: 'ready', source: { kind: 'huggingface', huggingface: { repoId: targetModel.repository, revision: targetModel.revision || 'main' } } }] });
        }
        if (path.includes('ai-providers')) return jsonResponse({ items: [] });
        if (path.startsWith('/api/v1/hardware/capabilities') || path.startsWith('/api/hardware')) return jsonResponse({ profiles: [] });
        if (path.includes('node-labels')) return jsonResponse({ items: [] });
        if (path === '/api/agentic-deployments/optimizations/preview') return jsonResponse({ items: [] });
        if (path.startsWith('/api/cluster/session')) return jsonResponse({ sessionId: 'session-1' });
        if (path.startsWith('/api/guide-planning/source-catalog')) {
            throw new Error('Skip source catalog in unit test');
        }
        if (path === '/api/agentic-deployments/stream') {
            const payload = JSON.parse(options.body || '{}');
            streamPayloads.push(payload);
            const runId = `run-${streamPayloads.length}`;
            const isFirst = streamPayloads.length === 1;
            // Simulate user switching the first generated plan to automatic scaling before returning to Create deployment.
            const effectiveRequirements = isFirst
                ? { ...payload.requirements, required_features: ['autoscaling'], forbidden_features: ['pd_disaggregation'], pd_before_autoscaling: { pinned: false, feature: 'auto' } }
                : payload.requirements;
            const run = {
                ...makeRestoredPlanRun(),
                id: runId,
                request: {
                    ...payload,
                    requirements: effectiveRequirements,
                },
                configuration_plan: {
                    ...makeRestoredPlanRun().configuration_plan,
                    source_bundle: null,
                    source_draft: { autoscalingEnabled: effectiveRequirements.required_features.includes('autoscaling') },
                },
            };
            runs.set(runId, run);
            return sseResponse(run);
        }
        const runMatch = /^\/api\/agentic-deployments\/([^/]+)$/.exec(path);
        if (runMatch && runs.has(decodeURIComponent(runMatch[1]))) {
            return jsonResponse(runs.get(decodeURIComponent(runMatch[1])));
        }
        throw new Error(`Unexpected fetch: ${path}`);
    }, async ({ root, doc, findButton, clickButton }) => {
        globalThis.sessionStorage.setItem('prism_model_market_return_draft', JSON.stringify({ model: targetModel.repository }));
        await act(async () => {
            root.render(
                <AuthContext.Provider value={{ can: () => true }}>
                    <ModelMarketPage onNavigate={() => {}} />
                </AuthContext.Provider>,
            );
        });
        // Flush async cluster / storage / model-cache readiness effects.
        for (let i = 0; i < 6; i++) await act(async () => {});

        const findScalingCheckbox = () => findElements(
            doc.body,
            (el) => el.tagName === 'INPUT' && el.type === 'checkbox'
                && el.parentNode?.textContent?.includes('Automatic scaling (in-flight signal)'),
        )[0] || null;

        const initialCheckbox = findScalingCheckbox();
        assert.ok(initialCheckbox, 'Expected Automatic scaling checkbox inside Workload & limits');
        assert.equal(reactProps(initialCheckbox).checked, false);

        const form = findElements(doc.body, (el) => el.tagName === 'FORM')[0];
        assert.ok(form, 'Expected Create deployment form');
        await act(async () => {
            await reactProps(form).onSubmit?.({ preventDefault() {} });
        });
        for (let i = 0; i < 6; i++) await act(async () => {});
        assert.equal(streamPayloads.length, 1);
        assert.deepEqual(streamPayloads[0].requirements.required_features, []);

        // Return to Create deployment via "Change setup" after the plan switched to automatic scaling.
        const backBtn = findElements(doc.body, (el) => el.tagName === 'BUTTON' && el.getAttribute('aria-label') === 'Change setup')[0];
        assert.ok(backBtn, 'Expected Change setup back button');
        await act(async () => {
            await reactProps(backBtn).onClick?.({ preventDefault() {}, stopPropagation() {} });
        });
        await act(async () => {});

        const syncedCheckbox = findScalingCheckbox();
        assert.ok(syncedCheckbox, 'Expected Automatic scaling checkbox after returning to Create deployment');
        assert.equal(reactProps(syncedCheckbox).checked, true, 'Returning from an auto-scaling plan must show Automatic scaling as checked');
        assert.match(doc.body.textContent, /Automatic scaling on/);

        // Uncheck Automatic scaling on Create deployment and click Generate plan: must generate a fresh non-autoscaling plan.
        await act(async () => {
            await reactProps(syncedCheckbox).onChange?.({ target: { checked: false } });
        });
        assert.equal(reactProps(findScalingCheckbox()).checked, false);

        const updatedForm = findElements(doc.body, (el) => el.tagName === 'FORM')[0];
        await act(async () => {
            await reactProps(updatedForm).onSubmit?.({ preventDefault() {} });
        });
        for (let i = 0; i < 6; i++) await act(async () => {});
        assert.equal(streamPayloads.length, 2, 'Generate plan must start a new planning run instead of reusing stale sessionStorage');
        assert.deepEqual(streamPayloads[1].requirements.required_features, []);
        assert.ok(!streamPayloads[1].requirements.forbidden_features.includes('pd_disaggregation'));
        void findButton;
        void clickButton;
    });
});

test('DeploymentWorkflow replaces Benchmark tests tab with Estimate tab and pre-fills plan values', async t => {
    const run = {
        id: 'plan-estimate-tab',
        status: 'awaiting_approval',
        revision: 1,
        request: {
            cluster_id: 'cluster-a',
            deployment_name: 'demo',
            model: 'test/model',
            max_model_len: 4096,
            execution_policy: { allow_trials: false },
            requirements: { objective: 'balanced' },
        },
        selected_candidate: {
            id: 'cand-1',
            provider_ref: 'optimized-baseline',
            replicas: 2,
            tensor_parallel_size: 2,
            native_cpu_cache_gib: 8,
        },
        candidates: [],
        configuration_plan: {
            configuration: { checksum: 'chk-1', manifest: 'apiVersion: v1' },
            decisions: [],
            resource_estimate: { accelerators: 4, available_accelerators: 8 },
            validation: { status: 'resources_checked' },
            source_bundle: { files: [] },
        },
    };
    await withWorkflowDom(t, async (url) => {
        const path = new URL(url, 'http://localhost').pathname;
        if (path === `/api/agentic-deployments/${run.id}`) return jsonResponse(run);
        if (path === '/api/v1/clusters/cluster-a/overview') return jsonResponse({ kubernetes: { nodes: [] } });
        if (path === '/api/v1/hardware-profiles') return jsonResponse([]);
        if (path === '/api/v1/namespaces/pool/claim') return jsonResponse({ namespace: 'ns-a', warnings: [] });
        if (path === '/api/v1/namespaces/pool/release') return jsonResponse({});
        return jsonResponse({});
    }, async ({ root, doc, findButton, clickButton }) => {
        await act(async () => root.render(
            <AuthContext.Provider value={{ can: () => true }}>
                <DeploymentWorkflow
                    mode="agentic"
                    draft={{ clusterId: 'cluster-a', clusterName: 'Cluster A', deploymentName: 'demo', model: 'test/model', resumeRunId: run.id }}
                    autoGenerate={false}
                />
            </AuthContext.Provider>,
        ));
        for (let i = 0; i < 6; i++) await act(async () => {});

        assert.equal(findButton(/Benchmark tests/), null, 'Benchmark tests tab should be removed');
        assert.ok(findButton(/^Estimate$/), 'Estimate tab should be shown in workspace navigation');
        assert.equal(findElements(doc.body, el => el.getAttribute('aria-label') === 'Manual plan estimates').length, 0, 'Estimate panel should not render under Plan tab');

        await clickButton(/^Estimate$/);
        for (let i = 0; i < 4; i++) await act(async () => {});

        const estimateSection = findElements(doc.body, el => el.getAttribute('aria-label') === 'Manual plan estimates')[0];
        assert.ok(estimateSection, 'Estimate panel should render when Estimate tab is selected');
        assert.match(estimateSection.textContent, /Estimate configuration/);
        assert.match(estimateSection.textContent, /colocated · TP 2 · replicas 2/);
        const inputs = findElements(estimateSection, el => el.tagName === 'INPUT');
        assert.ok(inputs.some(el => reactProps(el).checked === true), 'Expected pre-filled CPU KV offload checkbox to be checked');
        assert.ok(inputs.some(el => String(reactProps(el).value ?? '') === '8'), 'Expected pre-filled CPU KV cache (GiB) value 8');
    });
});

test('DeploymentWorkflow Alternatives view removes bottom Review buttons and uses top header checkboxes', async t => {
    const selectedCand = {
        id: 'cand-1',
        provider_ref: 'optimized-baseline',
        replicas: 2,
        tensor_parallel_size: 2,
        required_gpus: 4,
        native_cpu_cache_gib: 8,
    };
    const altCand = {
        id: 'cand-2',
        provider_ref: 'optimized-baseline',
        replicas: 1,
        tensor_parallel_size: 4,
        required_gpus: 4,
        native_cpu_cache_gib: null,
    };
    const run = {
        id: 'plan-alternatives-checkbox',
        status: 'awaiting_approval',
        revision: 1,
        request: {
            cluster_id: 'cluster-a',
            deployment_name: 'demo',
            model: 'test/model',
            max_model_len: 4096,
            execution_policy: { allow_trials: false },
            requirements: { objective: 'balanced' },
        },
        selected_candidate: selectedCand,
        candidates: [selectedCand, altCand],
        decision: { candidate_id: selectedCand.id, fallback_candidate_ids: [altCand.id] },
        configuration_plan: {
            configuration: { checksum: 'chk-1', manifest: 'apiVersion: v1' },
            decisions: [],
            resource_estimate: { accelerators: 4, available_accelerators: 8 },
            validation: { status: 'resources_checked' },
            source_bundle: { files: [] },
        },
    };
    const selectPayloads = [];
    await withWorkflowDom(t, async (url, options) => {
        const path = new URL(url, 'http://localhost').pathname;
        if (path === `/api/agentic-deployments/${run.id}`) return jsonResponse(run);
        if (path === `/api/agentic-deployments/${run.id}/select`) {
            const payload = JSON.parse(options?.body || '{}');
            selectPayloads.push(payload);
            return jsonResponse({ ...run, selected_candidate: altCand, revision: 2 });
        }
        if (path === '/api/v1/clusters/cluster-a/overview') return jsonResponse({ kubernetes: { nodes: [] } });
        if (path === '/api/v1/hardware-profiles') return jsonResponse([]);
        if (path === '/api/v1/namespaces/pool/claim') return jsonResponse({ namespace: 'ns-a', warnings: [] });
        if (path === '/api/v1/namespaces/pool/release') return jsonResponse({});
        return jsonResponse({});
    }, async ({ root, doc, findButton, clickButton }) => {
        await act(async () => root.render(
            <AuthContext.Provider value={{ can: () => true }}>
                <DeploymentWorkflow
                    mode="agentic"
                    draft={{ clusterId: 'cluster-a', clusterName: 'Cluster A', deploymentName: 'demo', model: 'test/model', resumeRunId: run.id }}
                    autoGenerate={false}
                />
            </AuthContext.Provider>,
        ));
        for (let i = 0; i < 6; i++) await act(async () => {});

        await clickButton(/^Alternatives \(2\)$/);
        for (let i = 0; i < 4; i++) await act(async () => {});

        assert.equal(findButton(/Review selected configuration/), null);
        assert.equal(findButton(/Review plan/), null);

        const plan1Checkbox = findElements(doc.body, el => el.tagName === 'INPUT' && el.getAttribute('aria-label') === 'Plan 1 selected')[0];
        const plan2Checkbox = findElements(doc.body, el => el.tagName === 'INPUT' && el.getAttribute('aria-label') === 'Select plan 2')[0];
        assert.ok(plan1Checkbox);
        assert.ok(plan2Checkbox);
        assert.equal(reactProps(plan1Checkbox).checked, true);
        assert.equal(reactProps(plan1Checkbox).disabled, true);
        assert.equal(reactProps(plan2Checkbox).checked, false);
        assert.equal(reactProps(plan2Checkbox).disabled, false);

        await act(async () => {
            await reactProps(plan2Checkbox).onChange?.({ target: { checked: true } });
        });
        for (let i = 0; i < 4; i++) await act(async () => {});

        assert.equal(selectPayloads.length, 1);
        assert.equal(selectPayloads[0].candidate_id, 'cand-2');
    });
});
