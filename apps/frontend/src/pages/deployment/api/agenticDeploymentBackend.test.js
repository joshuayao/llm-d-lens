import assert from 'node:assert/strict';
import test from 'node:test';
import {
    candidateEvidence,
    candidateConfigurationSummary,
    candidateLabel,
    candidateOptimizations,
    candidateTopologySummary,
    displayedPlanCandidates,
    checkDeploymentPermissions,
    defaultRequirements,
    DEFAULT_REQUIREMENTS,
    deploymentPermissionPayload,
    deploymentPlanningRequest,
    formatHandoffNamespace,
    generateDeploymentBootstrapScript,
    isDeploymentAdminSetupError,
    isDeploymentCleanupHandoffError,
    isNamespaceClaimLostError,
    isNamespacePoolExhaustedError,
    namespacePoolHandoff,
    mergeBootstrapRemediationTargets,
    parseDeploymentAdminSetupError,
    parseDeploymentCleanupHandoff,
    requirementsFromRun,
    streamAgenticRecommendation,
    verifiedTargetNamespacesMap,
    verifyDeploymentBootstrap,
    verifyDeploymentCleanup,
    withAutoscaling,
} from './agenticDeploymentBackend.js';

const draft = { model: 'test/model', clusterId: 'cluster-a', deploymentName: 'test', storageVolumeId: 'cache-a', contextLength: 40960 };

test('excluded candidate summaries describe the topology and optimization combination', () => {
    const candidate = {
        provider_ref: 'pd-disaggregation',
        prefill_replicas: 1,
        prefill_tensor_parallel_size: 2,
        replicas: 1,
        tensor_parallel_size: 2,
        required_gpus: 4,
        prefix_routing: true,
        native_cpu_cache_gib: 8,
        max_model_len: 40960,
    };
    assert.equal(candidateLabel(candidate), 'Disaggregated');
    assert.equal(candidateTopologySummary(candidate), 'Prefill: 1 replica, tensor parallelism 2; Decode: 1 replica, tensor parallelism 2 (4 GPUs total)');
    assert.deepEqual(candidateOptimizations(candidate).map(({ label, value }) => [label, value]), [
        ['CPU KV cache offload', '8 GiB per replica'],
        ['Prefix-aware routing', 'Enabled'],
    ]);
    assert.equal(candidateConfigurationSummary(candidate),
        'Disaggregated · Prefill: 1 replica, tensor parallelism 2; Decode: 1 replica, tensor parallelism 2 (4 GPUs total) · CPU KV cache offload: 8 GiB per replica · Prefix-aware routing: Enabled · Context: 40960 tokens');
});

test('displayed plans keep the selected candidate and never exceed three', () => {
    const candidates = Array.from({ length: 5 }, (_, index) => ({ id: `plan-${index + 1}` }));
    assert.deepEqual(
        displayedPlanCandidates(candidates, 'plan-5').map(candidate => candidate.id),
        ['plan-5', 'plan-1', 'plan-2'],
    );
});

test('disabling autoscaling restores P/D preferences after reloading the plan', () => {
    for (const preferences of [{}, { forbiddenFeatures: ['pd_disaggregation'] },
        { requiredFeatures: ['pd_disaggregation'], providerRef: 'pd-disaggregation' }]) {
        const original = { ...defaultRequirements(), ...preferences };
        const enabled = withAutoscaling(withAutoscaling(original, true), true);
        const request = deploymentPlanningRequest(draft, enabled, 'session-a', 'agentic', 'provider-a');
        assert.deepEqual(request.requirements.forbidden_features, ['pd_disaggregation']);
        assert.deepEqual(request.requirements.required_features, ['autoscaling']);
        assert.equal(request.requirements.hard_constraints.providerRef, undefined);
        const disabled = withAutoscaling(requirementsFromRun({ request }), false);
        assert.deepEqual(disabled, original);
        assert.deepEqual(deploymentPlanningRequest(draft, disabled, 'session-a', 'agentic', 'provider-a'),
            deploymentPlanningRequest(draft, original, 'session-a', 'agentic', 'provider-a'));
    }
});

test('restoring a saved plan preserves requirements, unknowns and trial limits', () => {
    for (const values of [
        DEFAULT_REQUIREMENTS,
        { ...DEFAULT_REQUIREMENTS, objective: 'latency', maxAccelerators: '8', ttftMs: '200', tpotMs: '40',
            inputTokens: '1024', outputTokens: '256', requestRate: '0.5', prefixReuse: 'no',
            useCase: 'summarization', requiredFeatures: ['pd_disaggregation'],
            forbiddenFeatures: ['external_kv_cache'], maxCandidates: '5', maxDuration: '20', allowTrial: true },
    ]) {
        const request = deploymentPlanningRequest(draft, values, 'session-a', 'agentic', 'provider-a');
        assert.deepEqual(requirementsFromRun({ request }), values);
    }
});

test('Manual scaling keeps the joint search requirements but rules out P/D and streaming admission', () => {
    const manual = { ...defaultRequirements(), sharedPrefixPercent: '60',
        allowStreamingAdmission: true, requestTtftMs: '500', requestTpotMs: '50' };
    const off = deploymentPlanningRequest(draft, manual, 'session-a', 'manual');
    const on = deploymentPlanningRequest(draft, withAutoscaling(manual, true), 'session-a', 'manual');
    assert.deepEqual(off.planning_facts.streaming_admission, { ttft_ms: 500, tpot_ms: 50 });
    assert.equal(on.planning_facts.streaming_admission, undefined);
    assert.deepEqual(on.requirements.required_features, ['autoscaling']);
    assert.deepEqual(on.requirements.forbidden_features, ['pd_disaggregation']);
    assert.equal(on.requirements.workload.sharedPrefixPercent, 60);
});

test('streaming admission permission survives saving and changing requirements, and is never inferred', () => {
    const allowed = { ...DEFAULT_REQUIREMENTS, ttftMs: '200', allowStreamingAdmission: true, requestTtftMs: '1375', requestTpotMs: '73' };
    const request = deploymentPlanningRequest(draft, allowed, 'session-a', 'agentic', 'provider-a');
    assert.deepEqual(request.planning_facts.streaming_admission, { ttft_ms: 1375, tpot_ms: 73 });
    assert.deepEqual(requirementsFromRun({ request }), allowed);
    // A P95 target alone never grants admission.
    const target = deploymentPlanningRequest(draft, { ...DEFAULT_REQUIREMENTS, ttftMs: '200', tpotMs: '40' }, 'session-a', 'agentic', 'provider-a');
    assert.equal(target.planning_facts.streaming_admission, undefined);
    assert.equal(requirementsFromRun({ request: target }).allowStreamingAdmission, undefined);
    // Automatic scaling suppresses streaming admission and incompatible pinned latency routing.
    const scaled = deploymentPlanningRequest(draft, withAutoscaling({ ...allowed, providerRef: 'predicted-latency-routing' }, true), 'session-a', 'agentic', 'provider-a');
    assert.equal(scaled.planning_facts.streaming_admission, undefined);
    assert.equal(scaled.requirements.hard_constraints.providerRef, undefined);
    for (const requestTtftMs of ['', '0', '1.5', '2147483648']) {
        assert.throws(() => deploymentPlanningRequest(draft, { ...allowed, requestTtftMs }, 'session-a', 'agentic', 'provider-a'), /budgets|positive/);
    }
});

test('both modes leave workload traits unspecified by default', () => {
    for (const mode of ['manual', 'agentic']) {
        const request = deploymentPlanningRequest(draft, defaultRequirements(mode), 'session-a', mode, 'provider');
        assert.equal(request.planning_mode, mode);
        assert.equal(request.max_model_len, 40960);
        assert.equal(request.planning_facts.workload_profile.mean_input_tokens, null);
        assert.equal(request.planning_facts.workload_profile.mean_output_tokens, null);
        assert.equal(request.planning_facts.workload_profile.shared_prefix_ratio, null);
        assert.equal(request.planning_facts.ttft_slo_ms, null);
        assert.equal(request.requirements.workload.prefixReuse, null);
        assert.equal(request.requirements.workload.prefillHeavy, null);
        assert.equal(request.requirements.objective, 'balanced');
        assert.equal(request.requirements.workload.concurrency, null);
        assert.equal(request.ai_provider_id, mode === 'manual' ? null : 'provider');
        assert.equal(request.execution_policy.mode, 'approval_required');
        assert.equal(request.planning_facts.max_candidates, mode === 'manual' ? 10 : 3);
    }
});

test('both modes leave core optimizations automatic rather than required by default', () => {
    for (const mode of ['manual', 'agentic']) {
        const values = defaultRequirements();
        const { requirements } = deploymentPlanningRequest(draft, values, 'session-a', mode, mode === 'agentic' ? 'provider' : '');
        assert.deepEqual(requirements.required_features, []);
        assert.deepEqual(requirements.forbidden_features, []);
        assert.deepEqual(values.requiredFeatures, []);
    }
});

test('both modes preserve shared-prefix inputs and Manual joint search enforces latency targets for cost objectives', () => {
    const values = { ...DEFAULT_REQUIREMENTS, sharedPrefixPercent: '60', inputTokens: '1024', outputTokens: '16', requestRate: '2', ttftMs: '250' };
    const request = deploymentPlanningRequest(draft, values, 'session-a', 'manual');
    assert.equal(request.requirements.workload.sharedPrefixPercent, 60);
    assert.equal(requirementsFromRun({ request }).sharedPrefixPercent, '60');
    assert.equal(deploymentPlanningRequest(draft, values, 'session-a', 'agentic', 'provider').requirements.workload.sharedPrefixPercent, 60);
    assert.equal(deploymentPlanningRequest(draft, { ...values, requestRate: '' }, 'session-a', 'manual').requirements.workload.requestRate, null);
    const costWithoutRate = deploymentPlanningRequest(draft, {
        ...values, objective: 'cost', concurrency: '', requestRate: '',
    }, 'session-a', 'manual');
    assert.equal(costWithoutRate.requirements.workload.requestRate, null);
    const costWithoutSla = deploymentPlanningRequest(draft, {
        ...values, objective: 'cost', requestRate: '', ttftMs: '',
    }, 'session-a', 'agentic', 'provider');
    assert.equal(costWithoutSla.requirements.performance_targets.ttftMs, null);
    const defaultWorkloadValues = defaultRequirements();
    const defaultWorkloadRequest = deploymentPlanningRequest(draft, defaultWorkloadValues, 'session-a', 'manual');
    assert.equal(defaultWorkloadRequest.requirements.workload.inputTokens, null);
    assert.equal(defaultWorkloadRequest.requirements.workload.outputTokens, null);
    assert.equal(defaultWorkloadRequest.requirements.workload.sharedPrefixPercent, undefined);
    assert.deepEqual(defaultWorkloadRequest.requirements.required_features, []);
    assert.throws(
        () => deploymentPlanningRequest(draft, { ...defaultWorkloadValues, objective: 'cost' }, 'session-a', 'manual'),
        /TTFT or TPOT target/,
    );
    assert.throws(
        () => deploymentPlanningRequest(
            draft,
            { ...defaultWorkloadValues, objective: 'cost', requiredFeatures: ['external_kv_cache', 'prefix_routing'] },
            'session-a',
            'manual',
        ),
        /TTFT or TPOT target/,
    );
    for (const feature of ['external_kv_cache', 'cache', 'prefix_routing', 'affinity', 'index']) {
        assert.throws(
            () => deploymentPlanningRequest(
                draft,
                { ...defaultWorkloadValues, objective: 'cost', forbiddenFeatures: [feature] },
                'session-a',
                'manual',
            ),
            /TTFT or TPOT target/,
        );
    }
    for (const forbiddenFeatures of [['external_kv_cache', 'prefix_routing'], ['cache', 'affinity'], ['cache', 'index'], ['prefix_cache'], ['prefix']]) {
        assert.doesNotThrow(() => deploymentPlanningRequest(
            draft, { ...defaultWorkloadValues, objective: 'cost', forbiddenFeatures }, 'session-a', 'manual',
        ));
    }
    for (const objective of ['balanced', 'latency', 'throughput']) {
        const requestWithoutSla = deploymentPlanningRequest(draft, { ...values, objective, ttftMs: '' }, 'session-a', 'manual');
        assert.equal(requestWithoutSla.requirements.workload.sharedPrefixPercent, 60);
        assert.equal(requestWithoutSla.requirements.objective, objective);
        assert.equal(requestWithoutSla.requirements.performance_targets.ttftMs, null);
    }
});

test('Manual and Agentic send the same workload, request shape and SLA fields', () => {
    const values = { ...DEFAULT_REQUIREMENTS, objective: 'throughput', concurrency: '64', inputTokens: '2048', outputTokens: '128', requestRate: '2', ttftMs: '300', useCase: 'long-inputs', prefixReuse: 'yes' };
    const requests = ['manual', 'agentic'].map(mode => deploymentPlanningRequest(draft, { ...values, requestRate: '' }, 'session-a', mode, 'provider'));
    for (const request of requests) {
        assert.equal(request.requirements.objective, 'throughput');
        assert.equal(request.requirements.workload.concurrency, 64);
        assert.equal(request.requirements.workload.inputTokens, 2048);
        assert.equal(request.requirements.workload.outputTokens, 128);
        assert.equal(request.requirements.workload.prefillHeavy, true);
        assert.equal(request.requirements.workload.prefixReuse, true);
        assert.equal(request.requirements.performance_targets.ttftMs, 300);
    }
    assert.deepEqual(requests[0].requirements.workload, requests[1].requirements.workload);
    assert.equal(deploymentPlanningRequest(draft, { ...values, concurrency: '' }, 'session-a', 'manual').requirements.workload.requestRate, 2);
    assert.throws(() => deploymentPlanningRequest(draft, values, 'session-a', 'manual'), /concurrency or request rate/);
});

test('Agentic planning requires an AI provider', () => {
    assert.throws(() => deploymentPlanningRequest(draft, DEFAULT_REQUIREMENTS, 'session-a', 'agentic'), /requires an AI provider/);
});

test('model context is not mistaken for observed request length', () => {
    for (const context of [256, 512, 1024, 1280, 40960]) {
        const values = defaultRequirements();
        assert.equal(values.inputTokens, '');
        assert.equal(values.outputTokens, '');
        const request = deploymentPlanningRequest({ ...draft, contextLength: context }, values, 'session-a', 'manual');
        assert.equal(request.max_model_len, context);
    }
    assert.deepEqual(defaultRequirements(), DEFAULT_REQUIREMENTS);
});

test('notes do not become intent and natural language requires an AI provider', () => {
    const target = { ...draft, description: 'Keep for next month' };
    assert.equal(deploymentPlanningRequest(target, DEFAULT_REQUIREMENTS, 'session-a', 'manual').planner_prompt, null);
    const values = { ...DEFAULT_REQUIREMENTS, plannerPrompt: 'Long documents with short answers' };
    assert.throws(() => deploymentPlanningRequest(target, values, 'session-a', 'agentic'), /Select an AI provider/);
    const request = deploymentPlanningRequest(target, values, 'session-a', 'agentic', 'ai');
    assert.equal(request.planner_prompt, values.plannerPrompt);
    const manual = deploymentPlanningRequest(target, values, 'session-a', 'manual', 'ai');
    assert.equal(manual.planning_mode, 'manual');
    assert.equal(manual.ai_provider_id, null);
    assert.equal(manual.planner_prompt, null);
    const noPreference = deploymentPlanningRequest(target, DEFAULT_REQUIREMENTS, 'session-a', 'agentic', 'ai');
    assert.equal(noPreference.planning_mode, 'agentic');
    assert.equal(noPreference.ai_provider_id, 'ai');
    assert.equal(noPreference.planner_prompt, null);
    assert.deepEqual(manual.requirements, request.requirements);
    assert.equal(requirementsFromRun({ request }).plannerPrompt, values.plannerPrompt);
    assert.equal(requirementsFromRun({ request: { ...request, planner_prompt: 'balanced priority.' } }).plannerPrompt, '');
});

test('cleared values and unspecified traits remain unspecified', () => {
    const values = { ...DEFAULT_REQUIREMENTS, inputTokens: '', outputTokens: '', useCase: 'unknown', prefixReuse: 'unknown' };
    const request = deploymentPlanningRequest(draft, values, 'session-a', 'manual');
    assert.equal(request.requirements.workload.inputTokens, null);
    assert.equal(request.requirements.workload.prefixReuse, null);
    assert.equal(request.requirements.workload.prefillHeavy, null);
    assert.deepEqual(requirementsFromRun({ request }), { ...values, maxCandidates: '10' });
});

test('legacy plans without structured requirements restore editable defaults', () => {
    assert.deepEqual(requirementsFromRun({ request: {
        planner_prompt: 'latency priority. Prefer stable serving.',
        planning_facts: { max_candidates: 5 },
        execution_policy: { max_total_duration_minutes: 30, allow_trials: true },
    } }), {
        ...DEFAULT_REQUIREMENTS,
        plannerPrompt: 'Prefer stable serving.',
        maxCandidates: '5',
        maxDuration: '30',
        allowTrial: true,
        requiredFeatures: [],
        forbiddenFeatures: [],
    });
});
test('request mapping rejects invalid budgets instead of applying silent defaults', () => {
    for (const values of [
        { maxAccelerators: '0' }, { maxAccelerators: '1.5' }, { maxAccelerators: 'Infinity' },
        { concurrency: '-4' }, { maxCandidates: '11' },
    ]) assert.throws(() => deploymentPlanningRequest(draft, { ...DEFAULT_REQUIREMENTS, ...values }, 'session-a', 'manual'));
    for (const values of [{ inputTokens: '-4' }, { concurrency: '4', requestRate: '2' }]) {
        assert.throws(() => deploymentPlanningRequest(draft, { ...DEFAULT_REQUIREMENTS, ...values }, 'session-a', 'agentic', 'ai'));
    }
    const request = deploymentPlanningRequest(draft, { ...DEFAULT_REQUIREMENTS, maxAccelerators: '2', forbiddenFeatures: ['pd_disaggregation'] }, 'session-a', 'agentic', 'ai');
    assert.equal(request.requirements.hard_constraints.maxAccelerators, 2);
    assert.deepEqual(request.requirements.forbidden_features, ['pd_disaggregation']);
});

test('only the measured winner is labelled best, not every ranked candidate', () => {
    const run = { selected_candidate: { id: 'a' }, candidates: [], optimization: {
        status: 'completed', best_candidate_id: 'b', ranking: [{ candidate_id: 'a' }, { candidate_id: 'b' }],
    } };
    assert.match(candidateEvidence(run), /not the verified winner/);
    run.selected_candidate.id = 'b';
    assert.match(candidateEvidence(run), /Best verified candidate/);
    run.selected_candidate.id = 'c';
    assert.match(candidateEvidence(run), /performance not verified/);
});

test('agentic recommendation stream preserves events across response chunks', async (t) => {
    const signal = new AbortController().signal;
    const encoder = new TextEncoder();
    const previousDocument = globalThis.document;
    globalThis.document = { cookie: 'prism_csrf=csrf-value-123' };
    t.after(() => { globalThis.document = previousDocument; });
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        assert.equal(url, '/api/agentic-deployments/stream');
        assert.equal(options.signal, signal);
        assert.equal(options.headers['X-Prism-CSRF'], 'csrf-value-123');
        assert.deepEqual(JSON.parse(options.body), { model: 'Qwen/test' });
        return new Response(new ReadableStream({
            start(controller) {
                controller.enqueue(encoder.encode('event: progress\ndata: {"phase":"ai","message":"Wait'));
                controller.enqueue(encoder.encode('ing"}\n\nevent: complete\ndata: {"id":"run-1"}\n\n'));
                controller.close();
            },
        }));
    });
    const events = [];

    await streamAgenticRecommendation(
        { model: 'Qwen/test' }, (...event) => events.push(event), signal,
    );

    assert.deepEqual(events, [
        ['progress', { phase: 'ai', message: 'Waiting' }],
        ['complete', { id: 'run-1' }],
    ]);
});

test('explicit method and SLOs survive planning and restoration', () => {
    const values = { ...DEFAULT_REQUIREMENTS, providerRef: 'optimized-baseline', tpotMs: '40',
        plannerPrompt: 'Prefer simpler operations.' };
    const request = deploymentPlanningRequest(draft, values, 'session-a', 'agentic', 'ai');
    assert.equal(request.requirements.hard_constraints.providerRef, 'optimized-baseline');
    assert.equal(request.planning_facts.workload_profile.mean_input_tokens, null);
    assert.equal(request.planning_facts.tpot_slo_ms, 40);
    assert.deepEqual(requirementsFromRun({ request }), values);
    for (const invalid of [{ tpotMs: '0' }, { plannerPrompt: 'x'.repeat(1801) }]) {
        assert.throws(() => deploymentPlanningRequest(draft, { ...values, ...invalid }, 'session-a', 'agentic'));
    }
});

test('deploymentPermissionPayload builds expected preflight and verify request fields', () => {
    const payload = deploymentPermissionPayload({
        clusterId: 'cluster-1',
        manifest: 'apiVersion: apps/v1\nkind: Deployment',
        namespaceLabels: { 'aibom.k8saibom.dev/enabled': 'true' },
        agenticDeploymentRunId: 'run-42',
        preparedPlanId: 'plan-99',
        deploymentName: 'qwen-prod',
        providerRef: 'optimized-baseline',
        storageVolumeId: 'vol-1',
        usesStorage: true,
        subjectOverride: { kind: 'ServiceAccount', name: 'lens-edit', namespace: 'lens-edit' },
        expectedDigest: 'abc123',
    });
    assert.deepEqual(payload, {
        cluster_id: 'cluster-1',
        manifest: 'apiVersion: apps/v1\nkind: Deployment',
        namespace_labels: { 'aibom.k8saibom.dev/enabled': 'true' },
        agentic_deployment_run_id: 'run-42',
        prepared_plan_id: 'plan-99',
        deployment_name: 'qwen-prod',
        provider_ref: 'optimized-baseline',
        storage_volume_id: 'vol-1',
        uses_storage: true,
        subject_override: { kind: 'ServiceAccount', name: 'lens-edit', namespace: 'lens-edit' },
        expected_digest: 'abc123',
    });
    assert.equal('prepared_plan_id' in deploymentPermissionPayload({ clusterId: 'cluster-1' }), false);
});

test('deployment permission and cleanup endpoints POST with CSRF and JSON bodies', async (t) => {
    const previousDocument = globalThis.document;
    globalThis.document = { cookie: 'prism_csrf=csrf-token-9' };
    t.after(() => { globalThis.document = previousDocument; });
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push({ url, method: options.method, headers: Object.fromEntries(new Headers(options.headers).entries()), body: JSON.parse(options.body) });
        return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });

    await checkDeploymentPermissions({ cluster_id: 'c1', uses_storage: true });
    await generateDeploymentBootstrapScript({ cluster_id: 'c1', namespace: 'llmd-demo' });
    await verifyDeploymentBootstrap({ cluster_id: 'c1', expected_digest: 'd1' });
    await verifyDeploymentCleanup('exec/1', { cleanupDigest: 'd2', deleteRecordOnVerify: true, forceDeleteRecord: false });

    assert.deepEqual(calls.map((c) => [c.method, c.url]), [
        ['POST', '/api/v1/deployments/permission-check'],
        ['POST', '/api/v1/deployments/permission-remediation'],
        ['POST', '/api/v1/deployments/admin-handoff/verify'],
        ['POST', '/api/v1/deployments/executions/exec%2F1/cleanup-verify'],
    ]);
    for (const call of calls) {
        assert.equal(call.headers['x-prism-csrf'], 'csrf-token-9');
    }
    assert.deepEqual(calls[3].body, { cleanupDigest: 'd2', deleteRecordOnVerify: true, forceDeleteRecord: false });
});

test('parseDeploymentCleanupHandoff and setup error helpers match exact 403/409 codes', () => {
    const cleanupErr = Object.assign(new Error('Orchestration administrator cleanup required'), {
        status: 409,
        code: 'deployment_cleanup_permission_denied',
        body: {
            status: 409,
            code: 'deployment_cleanup_permission_denied',
            executionId: 'exec-1',
            clusterId: 'c1',
            namespace: 'llmd-qwen',
            phase1Completed: true,
            deletedInNamespace: ['Deployment/qwen'],
            adminCleanup: {
                cleanupDigest: 'digest-123',
                operations: [{ id: 'delete-namespace', kind: 'Namespace', name: 'llmd-qwen' }],
                completedOperations: ['Deployment/qwen'],
                script: '#!/usr/bin/env bash\nkubectl delete ns llmd-qwen',
                scriptFilename: 'cleanup-llmd-qwen.sh',
                instructions: 'Run as an Orchestration administrator.',
                marker: { namespace: 'lens-edit', name: 'lens-deploy-cleanup-1', status: 'missing', verified: false },
                canVerifyMarker: true,
                confirmRequired: false,
                warnings: ['CRB remains'],
                detail: 'Namespace deletion requires Orchestration administrator privileges.',
            },
        },
    });
    assert.equal(isDeploymentCleanupHandoffError(cleanupErr), true);
    const parsed = parseDeploymentCleanupHandoff(cleanupErr);
    assert.equal(parsed.executionId, 'exec-1');
    assert.equal(parsed.namespace, 'llmd-qwen');
    assert.equal(parsed.cleanupDigest, 'digest-123');
    assert.equal(parsed.canVerifyMarker, true);
    assert.equal(parsed.confirmRequired, false);
    assert.equal(parsed.scriptFilename, 'cleanup-llmd-qwen.sh');
    assert.equal(parsed.operations.length, 1);
    assert.deepEqual(parsed.completedOperations, ['Deployment/qwen']);
    assert.equal(parsed.status, 'pending_admin_cleanup');

    assert.equal(isDeploymentCleanupHandoffError({ status: 409, code: 'busy' }), false);
    assert.equal(parseDeploymentCleanupHandoff({ status: 500, code: 'deployment_cleanup_permission_denied' }), null);
    assert.equal(isDeploymentAdminSetupError({ status: 403, code: 'deployment_admin_setup_required' }), true);
    assert.equal(isDeploymentAdminSetupError({ status: 409, body: { code: 'deployment_admin_setup_required' } }), true);
    assert.equal(isDeploymentAdminSetupError({ status: 403, body: { detail: { code: 'deployment_admin_setup_required' } } }), true);
    assert.equal(isDeploymentAdminSetupError({ status: 403, code: 'forbidden' }), false);
});

test('catalog deployments send a version and overrides for server resolution', () => {
    const servingOverrides = { toolCalling: false, toolParser: 'hermes', extra: '' };
    const request = deploymentPlanningRequest({ ...draft, modelCatalogId: 'custom-1', modelCatalogVersion: 2, servingOverrides, vllmArguments: [{ name: 'tool-call-parser', value: 'old' }] }, DEFAULT_REQUIREMENTS, 'session-a', 'manual');
    assert.equal(request.model_catalog_id, 'custom-1');
    assert.equal(request.model_catalog_version, 2);
    assert.deepEqual(request.serving_overrides, servingOverrides);
    assert.deepEqual(request.vllm_arguments, []);
});

test('multi-target deploymentPermissionPayload, verify, remediation, and parsing preserve per-target digests and namespaces', async (t) => {
    const payload = deploymentPermissionPayload({
        clusterId: 'c1',
        expectedDigest: 'combined-should-be-omitted',
        targets: [
            {
                key: 'setup-1:guide',
                namespace: 'llmd-eval-1',
                deploymentName: 'eval-a',
                providerRef: 'optimized-baseline',
                storageVolumeId: 'vol-1',
                usesRouter: true,
                eppServiceAccounts: ['eval-a-epp'],
                expectedDigest: 'digest-1',
            },
            {
                key: 'setup-1:baseline:direct-vllm',
                namespace: 'llmd-eval-2',
                deployment_name: 'eval-b',
                provider_ref: 'baseline-vllm',
                uses_storage: false,
                uses_router: false,
                expected_digest: 'digest-2',
            },
        ],
    });
    assert.equal('expected_digest' in payload, false);
    assert.deepEqual(payload.targets, [
        {
            key: 'setup-1:guide',
            namespace: 'llmd-eval-1',
            deployment_name: 'eval-a',
            provider_ref: 'optimized-baseline',
            storage_volume_id: 'vol-1',
            uses_storage: true,
            uses_router: true,
            epp_service_accounts: ['eval-a-epp'],
            expected_digest: 'digest-1',
        },
        {
            key: 'setup-1:baseline:direct-vllm',
            namespace: 'llmd-eval-2',
            deployment_name: 'eval-b',
            provider_ref: 'baseline-vllm',
            uses_storage: false,
            uses_router: false,
            expected_digest: 'digest-2',
        },
    ]);

    const calls = [];
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push({ url, body: JSON.parse(options.body) });
        return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });

    await generateDeploymentBootstrapScript({
        cluster_id: 'c1',
        targets: [
            { key: 'setup-1:guide', namespace: 'llmd-eval-1', usesRouter: true },
            { key: 'setup-2:guide', namespace: 'llmd-eval-2', usesRouter: false },
        ],
    });
    await verifyDeploymentBootstrap({
        cluster_id: 'c1',
        expected_digest: 'combined-digest',
        targets: [
            { key: 'setup-1:guide', namespace: 'llmd-eval-1', bootstrapDigest: 'digest-1', alreadySufficient: false },
            { key: 'setup-2:guide', namespace: 'llmd-eval-2', bootstrapDigest: null, expectedDigest: 'old-digest', alreadySufficient: true },
        ],
    });

    assert.equal(calls[0].url, '/api/v1/deployments/permission-remediation');
    assert.equal(calls[0].body.targets.length, 2);
    assert.equal(calls[1].url, '/api/v1/deployments/admin-handoff/verify');
    assert.equal('expected_digest' in calls[1].body, false);
    assert.equal(calls[1].body.targets[0].expected_digest, 'digest-1');
    assert.equal('expected_digest' in calls[1].body.targets[1], false);

    const parsed = parseDeploymentAdminSetupError({
        status: 409,
        body: {
            code: 'deployment_admin_setup_required',
            detail: 'Setup needed',
            clusterId: 'c1',
            namespace: 'llmd-eval-1',
            namespaces: ['llmd-eval-1', 'llmd-eval-2'],
            targets: [
                { key: 'setup-1:guide', namespace: 'llmd-eval-1', sufficient: false },
                { key: 'setup-2:guide', namespace: 'llmd-eval-2', sufficient: false, expected_digest: 'stale-digest' },
            ],
        },
    });
    assert.equal(parsed.namespace, 'llmd-eval-1');
    assert.deepEqual(parsed.namespaces, ['llmd-eval-1', 'llmd-eval-2']);
    assert.deepEqual(parsed.targetNamespaces, {
        'setup-1:guide': 'llmd-eval-1',
        'setup-2:guide': 'llmd-eval-2',
    });
    assert.equal(formatHandoffNamespace(parsed), 'llmd-eval-1 (+1 more)');
    assert.equal(formatHandoffNamespace({ namespace: 'llmd-single' }), 'llmd-single');
    assert.equal(formatHandoffNamespace(null), '');

    const merged = mergeBootstrapRemediationTargets(parsed.targets, [
        { key: 'setup-1:guide', namespace: 'llmd-eval-1', bootstrapDigest: 'd1', alreadySufficient: false },
        { key: 'setup-2:guide', namespace: 'llmd-eval-2', bootstrapDigest: null, alreadySufficient: true },
    ]);
    assert.equal(merged[0].bootstrapDigest, 'd1');
    assert.equal(merged[1].bootstrapDigest, null);
    assert.equal('expected_digest' in merged[1], false);
    assert.deepEqual(verifiedTargetNamespacesMap({ targets: merged }), {
        'setup-1:guide': 'llmd-eval-1',
        'setup-2:guide': 'llmd-eval-2',
    });
});

test('namespace pool errors are recognized and shaped for the administrator handoff', () => {
    const failure = { status: 409, code: 'namespace_pool_exhausted', body: {
        code: 'namespace_pool_exhausted', detail: 'No deployment namespace is available.', clusterId: 'cluster-a',
        pool: { warnings: ['low'] },
        adminScript: { script: '#!/usr/bin/env bash', scriptFilename: 'lens-deploy-pool-cluster-a.sh', namespaces: ['lens-deploy-21'], subjectRequired: false },
    } };
    assert.equal(isNamespacePoolExhaustedError(failure), true);
    assert.equal(isNamespaceClaimLostError(failure), false);
    assert.equal(isNamespaceClaimLostError({ body: { code: 'namespace_claim_lost' } }), true);
    const handoff = namespacePoolHandoff(failure);
    assert.equal(handoff.clusterId, 'cluster-a');
    assert.equal(handoff.filename, 'lens-deploy-pool-cluster-a.sh');
    assert.deepEqual(handoff.namespaces, ['lens-deploy-21']);
    assert.deepEqual(handoff.warnings, ['low']);
    assert.equal(handoff.message, 'No deployment namespace is available.');
});
