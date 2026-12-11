import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import EstimateTools, { buildEstimateRequest, buildEstimateRequests, clusterEstimateHardware, editorEstimateContext, estimateCardCapacities, estimateCardSelection, estimateCardTopology, estimateHardwareOptions, estimateSemanticProblems, EstimateOutcome, prefillEstimateHardware, prefillEstimateSettings, selectedEstimateTools } from './EstimateTools.jsx';
import { checkEstimateSupport, estimateConfiguration, loadEstimateTools } from './OptimizationWorkspace/configurationBackend.js';
import { loadClusterOverview } from './OptimizationWorkspace/clusterBackend.js';
import { canRunEstimate, EstimateMetricComparison } from './EstimateTools.jsx';

const context = { model: { name: 'test/model' }, hardware: { profile_id: 'test', model: 'device', nodes: 2, devices_per_node: 4 }, configuration: { mode: 'agg', engine: 'vllm', roles: [{ role: 'colocated', tp: 4, pp: 2, replicas: 1 }] } };
const draft = { engineSettings: '{}', distribution: 'constant', inputTokens: '128', outputTokens: '32', prefixTokens: 0, includesPrefix: true, loadMode: 'rate', load: '2', seed: '42', numRequests: '8', horizon: '60', deadline: '30', timeout: '120' };

test('matched BLIS without prior execution evidence can run only when native exact is enabled', () => {
    const outcome = { tool: 'blis', status: 'unknown', available: true, matching: 'matched', capabilities: [{ operation: 'native_exact', enabled: true }] };
    assert.equal(canRunEstimate(outcome), true);
    for (const denied of [{ available: false }, { matching: 'unsupported' }, { capabilities: [] }, { tool: 'aisimulate' }]) {
        assert.equal(Boolean(canRunEstimate({ ...outcome, ...denied })), false);
    }
    assert.equal(canRunEstimate({ status: 'supported' }), true);
    const html = renderToStaticMarkup(createElement(EstimateOutcome, {
        tool: 'blis', result: { status: 'succeeded' },
        support: { ...outcome, reason: { code: 'execution_not_verified', message: 'Static check only' } },
    }));
    assert.match(html, /succeeded/);
    assert.doesNotMatch(html, /execution_not_verified/);
});

test('estimate tools check the same model declarations without requiring a catalog variant in the form', () => {
    const model = { name: 'Example/Family', precision: 'bf16', quantization: 'int8_wo' };
    const effective = { ...context, model };
    const discovery = [{ tool: 'blis', available: true, model_variants: [
        { family: 'family', model_id: 'block-variant', source: model.name, precision: 'fp8', quantization: 'fp8_block' },
    ] }];
    for (const tools of [['aisimulate', 'blis'], ['blis'], ['aisimulate']]) {
        const requests = buildEstimateRequests(effective, { tools }, draft, null, discovery);
        for (const tool of tools) assert.deepEqual(requests[tool].model, model);
        const form = renderToStaticMarkup(createElement(EstimateTools, { context: effective, initialSelection: { tools } }));
        for (const field of ['precision', 'quantization']) {
            assert.match(form, new RegExp(`<select[^>]*id="[^"]+-${field}"`));
        }
        assert.doesNotMatch(form, /BLIS model family|BLIS precision and quantization/);
    }
    const reason = { code: 'model_variant_unsupported', message: 'No locked BLIS model variant matches the requested precision and quantization' };
    const support = { tool: 'blis', status: 'unsupported', reason };
    const checked = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', support }));
    assert.ok(checked.includes(`${reason.code}: ${reason.message}`));
    assert.equal(canRunEstimate(support), false);
    const html = renderToStaticMarkup(createElement(EstimateOutcome, {
        tool: 'blis', result: { status: 'succeeded', coefficient_provenance: { catalog_model: 'block-variant' } },
    }));
    assert.match(html, /BLIS model ID: <code>block-variant<\/code>/);
});

test('selection preserves independent tools and removes deselected profiles', () => {
    const selection = { tools: ['aisimulate', 'blis'], runtime_profiles: { blis: 'locked' } };
    assert.deepEqual(selectedEstimateTools(selection, 'aisimulate', false), { tools: ['blis'], runtime_profiles: { blis: 'locked' } });
    assert.deepEqual(selectedEstimateTools(selection, 'blis', false), { tools: ['aisimulate'], runtime_profiles: {} });
    const last = { tools: ['blis'] };
    assert.equal(selectedEstimateTools(last, 'blis', false), last);
});

test('request retains explicit workload, topology, run and selected tools', () => {
    const request = buildEstimateRequest(context, { tools: ['blis'], runtime_profiles: {} }, draft);
    assert.deepEqual(request.tools, ['blis']);
    assert.equal(request.configuration.roles[0].pp, 2);
    assert.equal(request.workload.distribution, 'constant');
    assert.equal(request.workload.request_rate, 2);
    assert.equal(request.workload.concurrency, null);
    assert.equal(request.run.seed, 42);
    assert.throws(() => buildEstimateRequest(context, { tools: ['blis'] }, { ...draft, engineSettings: '[]' }), /JSON object/);
});

test('replay preserves shared prefixes and runtime settings while projecting BLIS-only run controls', () => {
    const deployment = { ...context, model: { name: 'test/model', precision: 'fp16', quantization: 'nvfp4' }, configuration: {
        ...context.configuration, engine_version: '1.0', engine_settings: { max_model_len: 4096 }, router_settings: { policy: 'custom' }, pod_placement: 'spread',
        offload: { tiers: [{ tier: 'cpu_dram', bytes: 1073741824 }], connector: 'OffloadingConnector', spec: 'CPUOffloadingSpec', eviction_policy: 'lru' },
        roles: [{ role: 'colocated', tp: 4, pp: 2, dp: 2, replicas: 1, expert_parallel: true }],
    } };
    const original = JSON.stringify(deployment);
    const { aisimulate: request, blis } = buildEstimateRequests(deployment, { tools: ['aisimulate', 'blis'] }, { ...draft, prefixTokens: 16, includesPrefix: false }, {
        engineSettings: '{"max_model_len":4096}',
    });
    assert.deepEqual(request.model, deployment.model);
    assert.equal(request.configuration.engine_version, null);
    assert.equal(blis.configuration.engine_version, null);
    assert.deepEqual(request.configuration.engine_settings, { max_model_len: 4096 });
    assert.deepEqual(request.configuration.router_settings, {});
    assert.equal(request.configuration.pod_placement, undefined);
    assert.equal(request.configuration.offload, undefined);
    assert.deepEqual(blis.configuration.offload, deployment.configuration.offload);
    assert.equal(deployment.configuration.pod_placement, 'spread');
    assert.deepEqual(request.configuration.roles, deployment.configuration.roles);
    assert.equal(request.workload.input_tokens, 128);
    assert.equal(request.workload.distribution, 'constant');
    assert.equal(request.workload.request_rate, 2);
    assert.equal(request.workload.prefix_tokens, 16);
    assert.equal(request.workload.input_includes_prefix, false);
    assert.deepEqual(request.workload, blis.workload);
    assert.deepEqual(request.run, { seed: 42, num_requests: 8, horizon_s: 60, request_deadline_s: null, wall_timeout_s: null });
    assert.equal(JSON.stringify(deployment), original);
    assert.throws(() => buildEstimateRequests(deployment, { tools: ['aisimulate'] }, { ...draft, engineSettings: 'not JSON', timeout: 'invalid' }));
    const strict = buildEstimateRequest(deployment, { tools: ['aisimulate'] }, draft);
    assert.equal(strict.configuration.engine_version, '1.0');
    assert.equal(strict.configuration.roles[0].pp, 2);
    assert.throws(() => buildEstimateRequest(deployment, { tools: ['aisimulate', 'blis'] }, draft, 'native_defaults'), /AISimulate-only/);
    const html = renderToStaticMarkup(createElement(EstimateTools, { context: deployment, initialSelection: { tools: ['aisimulate'] } }));
    assert.doesNotMatch(html, /AISimulate options|AISimulate estimation mode|Native defaults: .* excluded/);
    assert.doesNotMatch(html, /Runtime capabilities and confirmed configurations|Native-default estimate, not verification|No additional deployment overrides/);
    assert.doesNotMatch(html, /AISimulate semantic incompatibility/);
    const replayHtml = renderToStaticMarkup(createElement(EstimateTools, { context: deployment, initialSelection: { tools: ['aisimulate'] } }));
    assert.match(replayHtml, /<select[^>]*id="[^"]+-precision"[^>]*><option value="">Default \(no override\)<\/option><option value="fp16" selected="">fp16 \(current\)<\/option><option value="bf16">bf16<\/option>/);
    assert.match(replayHtml, /<select[^>]*id="[^"]+-quantization"[^>]*>[^]*?<option value="nvfp4" selected="">nvfp4<\/option>/);
});

test('estimate tools default to vLLM and share the engine without a version input', () => {
    const selection = { tools: ['aisimulate', 'blis'] };
    const undeclared = { ...context, configuration: { ...context.configuration, engine: 'unknown' } };
    const defaults = buildEstimateRequests(undeclared, selection, draft);
    assert.equal(defaults.aisimulate.configuration.engine, 'vllm');
    assert.equal(defaults.blis.configuration.engine, 'vllm');
    const declared = { ...context, configuration: { ...context.configuration, engine: 'sglang', engine_version: '0.5.0' } };
    const requests = buildEstimateRequests(declared, selection, draft);
    for (const request of Object.values(requests)) {
        assert.equal(request.configuration.engine, 'sglang');
        assert.equal(request.configuration.engine_version, null);
    }
    const html = renderToStaticMarkup(createElement(EstimateTools, { context: undeclared, initialSelection: selection }));
    assert.match(html, /<select[^>]*aria-label="Engine"[^>]*><option value="vllm" selected="">vLLM<\/option><option value="sglang">SGLang<\/option>/);
    assert.doesNotMatch(html, /Engine version/);
});

test('randomized lengths are submitted only for an AISimulate estimate', () => {
    const randomized = { ...draft, distribution: 'native_random', randomRangeRatio: '0.75' };
    const { aisimulate } = buildEstimateRequests(context, { tools: ['aisimulate'] }, randomized);
    assert.equal(aisimulate.workload.distribution, 'native_random');
    assert.equal(aisimulate.workload.random_range_ratio, 0.75);
    const dual = buildEstimateRequests(context, { tools: ['aisimulate', 'blis'] }, randomized);
    assert.equal(dual.aisimulate.workload.distribution, 'constant');
    assert.deepEqual(dual.aisimulate.workload, dual.blis.workload);
    assert.equal(dual.aisimulate.workload.random_range_ratio, undefined);
    assert.throws(() => buildEstimateRequests(context, { tools: ['aisimulate'] }, { ...randomized, randomRangeRatio: 1 }), /between 0 and 1/);
});

test('both tools receive the shared duration without a hardware system override', () => {
    const selection = { tools: ['aisimulate', 'blis'] };
    const saved = { ...context, hardware: { ...context.hardware, aisimulate_system: 'h100_sxm' } };
    const { aisimulate, blis } = buildEstimateRequests(saved, selection, {
        ...draft, horizon: '0.125', aisimulateSystem: 'h100_sxm',
    });
    assert.equal(aisimulate.run.horizon_s, 0.125);
    assert.equal(aisimulate.hardware.aisimulate_system, undefined);
    assert.equal(aisimulate.hardware.model, context.hardware.model);
    assert.equal(blis.run.horizon_s, 0.125);
    assert.equal(blis.hardware.aisimulate_system, undefined);
});

test('replay sends legacy batch settings for explicit refusal without offering batch inputs', () => {
    const settings = { max_num_seqs: 256 };
    const nativeSettings = { batch_size: 8, prefill_batch_size: 2, decode_batch_size: 4 };
    const pd = { ...context, configuration: { mode: 'disagg', engine: 'vllm', roles: [{ role: 'prefill', tp: 1 }, { role: 'decode', tp: 1 }] } };
    const requests = buildEstimateRequests(pd, { tools: ['aisimulate', 'blis'] }, { ...draft, engineSettings: JSON.stringify(settings) }, { ...draft, engineSettings: JSON.stringify(nativeSettings) });
    assert.deepEqual(requests.aisimulate.configuration.engine_settings, nativeSettings);
    assert.deepEqual(requests.blis.configuration.engine_settings, settings);
    assert.deepEqual(buildEstimateRequests(context, { tools: ['aisimulate'] }, { ...draft, engineSettings: JSON.stringify(nativeSettings) }).aisimulate.configuration.engine_settings, nativeSettings);
    assert.deepEqual(buildEstimateRequests(pd, { tools: ['aisimulate'] }, draft).aisimulate.configuration.engine_settings, {});
    const html = renderToStaticMarkup(createElement(EstimateTools, { context: { ...pd, configuration: { ...pd.configuration, engine_settings: nativeSettings } }, initialSelection: { tools: ['aisimulate'] } }));
    assert.match(html, /does not support explicit batch sizes/);
    assert.match(html, /Clear batch sizes/);
    assert.doesNotMatch(html, /aria-label="(Prefill|Decode) batch size"/);
    assert.doesNotMatch(html, /BLIS runtime declarations/);
});

test('BLIS P/D sends an explicit managed router independently of AISimulate', () => {
    const deployment = { ...context, configuration: { ...context.configuration, mode: 'disagg', roles: [{ role: 'prefill', tp: 1 }, { role: 'decode', tp: 1 }] } };
    const selection = { tools: ['aisimulate', 'blis'] };
    const router = { endpoint_picker_config: 'router/epp.yaml' };
    const requests = buildEstimateRequests(deployment, selection, { ...draft, blisRouterSettings: JSON.stringify(router) });
    assert.deepEqual(requests.blis.configuration.router_settings, router);
    assert.deepEqual(requests.aisimulate.configuration.router_settings, {});
    assert.equal(deployment.configuration.router_settings, undefined);
    assert.throws(() => buildEstimateRequests(deployment, selection, { ...draft, blisRouterSettings: '[]' }), /non-empty JSON object/);
    const html = renderToStaticMarkup(createElement(EstimateTools, { context: deployment, initialSelection: selection }));
    assert.match(html, /BLIS advanced workload controls<\/summary>(?:(?!<\/details>)[\s\S])*aria-label="BLIS managed router settings \(JSON\)"(?:(?!<\/details>)[\s\S])*always-disagg-pd-decider/);
    for (const role of ['prefill', 'decode']) {
        assert.match(html, new RegExp(`<legend[^>]*>${role} [^<]*<\\/legend>(?:(?!<\\/fieldset>)[\\s\\S])*${role} expert parallel`));
    }
    const saved = { ...deployment, configuration: { ...deployment.configuration, router_settings: router } };
    const savedHtml = renderToStaticMarkup(createElement(EstimateTools, { context: deployment, initialConfiguration: saved, initialSelection: selection }));
    assert.match(savedHtml, /router\/epp\.yaml/);
    assert.doesNotMatch(savedHtml, /always-disagg-pd-decider/);
});

test('editor mapping retains explicit overrides instead of silently dropping unsupported semantics', () => {
    const effective = editorEstimateContext({ model: 'test', engine: 'vllm', roles: [{ role: 'colocated', tp: 8, replicas: 1 }], overrides: [
        { kind: 'argument', target: 'both', name: 'pipeline-parallel-size', value: '2' },
        { kind: 'argument', target: 'both', name: 'quantization', value: 'nvfp4' },
        { kind: 'argument', target: 'both', name: 'max-num-seqs', value: '64' },
        { kind: 'environment', target: 'both', name: 'CUSTOM', value: '1' },
    ] });
    assert.equal(effective.configuration.roles[0].pp, 2);
    assert.equal(effective.model.quantization, 'nvfp4');
    assert.equal(effective.configuration.engine_settings.max_num_seqs, 64);
    assert.equal(effective.configuration.engine_settings.explicit_overrides[0].name, 'CUSTOM');
    assert.throws(() => buildEstimateRequest(context, { tools: ['blis'] }, { ...draft, timeout: 'invalid' }), /finite/);
});

test('panel restores selection and has independent result slots and no synthetic progress', () => {
    const html = renderToStaticMarkup(createElement(EstimateTools, { context, initialConfiguration: context, initialSelection: { tools: ['blis'] } }));
    assert.match(html, /aria-label="blis estimate result"/);
    assert.doesNotMatch(html, /aria-label="aisimulate estimate result"/);
    assert.match(html, /Check support/);
    assert.doesNotMatch(html, /Save declared simulation inputs/);
    assert.doesNotMatch(html, />[^<>]*(?:[0-9]+%|winner|ranking)[^<>]*</i);
});

test('BLIS defaults include required controls while deadlines and execution timeout remain optional', () => {
    const html = renderToStaticMarkup(createElement(EstimateTools, { context }));
    assert.match(html, /BLIS[\s\S]*AISimulate/);
    assert.match(html, /aria-label="blis estimate result"/);
    assert.doesNotMatch(html, /aria-label="aisimulate estimate result"/);
    assert.match(html, /<select[^>]*aria-label="Accelerator"[^>]*>.*<option[^>]*selected="">device<\/option>/);
    assert.doesNotMatch(html, /aria-label="Device model"|Unspecified model/);
    assert.match(html, /<option value="rate" selected="">Requests \/ second<\/option>/);
    for (const [label, value] of [['Requests', '100'], ['Simulation duration \\(s\\)', '300'], ['Requests / second', '1']]) {
        assert.match(html, new RegExp(`aria-label="${label}"[^>]*value="${value}"`));
    }
    for (const label of ['Request deadline \\(s\\)', 'Wall timeout \\(s\\)']) {
        assert.match(html, new RegExp(`aria-label="${label}"[^>]*value=""`));
    }
    assert.match(html, /<legend[^>]*>Workload<\/legend>(?:(?!Runtime declarations)[\s\S])*aria-label="Simulation duration \(s\)"/);
    assert.doesNotMatch(html, /BLIS run controls/);
    assert.match(html, /role="tooltip"/);
    assert.match(html, /Blank disables request deadlines/);
    assert.match(html, /Simulated time limit, not real elapsed time/);
    assert.match(html, /Server default: 120/);
    assert.doesNotMatch(html, /aria-label="Seed"|Horizon \(s\)/);
    assert.doesNotMatch(html.split('Runtime declarations')[1], /<pre/);
});

test('AISimulate-only exposes the shared workload without a duplicate topology or BLIS controls', () => {
    const html = renderToStaticMarkup(createElement(EstimateTools, { context, initialSelection: { tools: ['aisimulate'] } }));
    for (const label of ['Distribution', 'Wall timeout (s)', 'Random seed', 'Seed', 'Hardware profile ID']) {
        assert.ok(!html.includes(`aria-label="${label}"`), label);
    }
    assert.doesNotMatch(html, /aria-label="Batch size"/);
    assert.doesNotMatch(html, /aria-label="BLIS engine (?:version|settings \(JSON\))"/);
    for (const label of ['Input tokens', 'Output tokens', 'Load target', 'Requests / second', 'Requests', 'Prefix tokens', 'Simulation duration (s)']) {
        assert.ok(html.includes(`aria-label="${label}"`), label);
    }
    assert.doesNotMatch(html, /Mean (input|output) tokens|Effective model and topology|BLIS advanced workload controls|BLIS runtime declarations/);
    assert.match(html, /Workload<\/legend>(?:(?!<\/fieldset>)[\s\S])*Randomize token lengths/);
    assert.doesNotMatch(html, /AISimulate advanced workload controls<\/summary>(?:(?!<\/details>)[\s\S])*Randomize token lengths/);
    assert.doesNotMatch(html, /aria-label="Minimum length ratio"/);
});

const profiles = [{ id: 'vendor', display_name: 'Readable accelerator', accelerator_keys: ['device-key'], planning: { aic_system_models: [{ pattern: '\\bchip\\b', system: 'chip_pcie' }] } }];
const clusterHardware = { accelerators: [{ id: 'vendor', models: ['Chip PCIe'], gpuCount: 8 }], gpuNodes: 1 };

test('cluster prefilling maps hardware identity and observed node capacity without guessing heterogeneity', () => {
    assert.deepEqual(clusterEstimateHardware(clusterHardware, profiles), { profile_id: 'vendor', model: 'chip pcie', nodes: 1, devices_per_node: 8 });
    const multiNode = { ...clusterHardware, gpuNodes: 2, nodeSummaries: [{ gpuByProfile: { vendor: 4 } }, { gpuByProfile: { vendor: 4 } }] };
    assert.equal(clusterEstimateHardware(multiNode, profiles).devices_per_node, 4);
    assert.equal(clusterEstimateHardware(multiNode, profiles).nodes, 2);
    multiNode.nodeSummaries[1].gpuByProfile.vendor = 8;
    assert.equal(clusterEstimateHardware(multiNode, profiles).devices_per_node, undefined);
    assert.equal(clusterEstimateHardware({ ...clusterHardware, accelerators: [...clusterHardware.accelerators, { id: 'another' }] }, profiles).profile_id, undefined);
    assert.equal(clusterEstimateHardware({ ...clusterHardware, accelerators: [{ id: 'vendor', models: ['Chip', 'Another chip'] }] }, profiles).model, undefined);
    assert.deepEqual(clusterEstimateHardware(clusterHardware, []), {});
});

test('prefilling preserves manual and saved declarations across refresh and clears stale automatic identity', () => {
    const current = { profile_id: 'custom', model: 'My chip', nodes: 3, devices_per_node: 2, fabric: 'manual' };
    const discovered = clusterEstimateHardware(clusterHardware, profiles);
    assert.deepEqual(prefillEstimateHardware(current, discovered, new Set(Object.keys(current))), current);
    const updated = prefillEstimateHardware(current, discovered, new Set(['model', 'nodes', 'fabric']));
    assert.equal(updated.model, 'My chip');
    assert.equal(updated.nodes, 3);
    assert.equal(updated.devices_per_node, 8);
    assert.equal(prefillEstimateHardware(updated, {}, new Set(['model'])).profile_id, '');
});

test('only BLIS receives the version of its unique or selected managed profile', () => {
    const saved = { ...context, configuration: { ...context.configuration, engine_version: '0.31.0' } };
    const profile = { tool: 'blis', available: true, runtime_profile: 'managed', approved_inputs: [{ configuration: { engine: 'vllm', engine_version: '0.32.0' } }] };
    const other = { ...profile, runtime_profile: 'other', approved_inputs: [{ configuration: { engine: 'vllm', engine_version: '0.31.0' } }] };
    const requests = (discovery, runtime_profiles) => buildEstimateRequests(saved, { tools: ['aisimulate', 'blis'], runtime_profiles }, draft, undefined, discovery);
    const unique = requests([profile]);
    assert.equal(unique.blis.configuration.engine_version, '0.32.0');
    assert.equal(unique.aisimulate.configuration.engine_version, null);
    assert.equal(requests([profile, other], { blis: 'managed' }).blis.configuration.engine_version, '0.32.0');
    assert.equal(requests([profile, other], { blis: 'other' }).blis.configuration.engine_version, '0.31.0');
    assert.equal(requests([profile, other]).blis.configuration.engine_version, null);
    assert.equal(requests([profile], { blis: 'missing' }).blis.configuration.engine_version, null);
    assert.equal(requests([{ ...profile, available: false }]).blis.configuration.engine_version, null);
    assert.equal(saved.configuration.engine_version, '0.31.0');
});

test('cluster prefilling distinguishes a device model from architecture labels', () => {
    const hardware = { ...clusterHardware, accelerators: [{ id: 'vendor', models: ['Chip PCIe', 'architecture'], gpuCount: 8 }] };
    assert.equal(clusterEstimateHardware(hardware, profiles).model, 'chip pcie');
    const html = renderToStaticMarkup(createElement(EstimateTools, {
        context: { ...context, hardware: { profile_id: '', model: '', nodes: '', devices_per_node: '' } },
        clusterHardware: hardware, hardwareProfiles: profiles,
    }));
    assert.match(html, /<option[^>]*selected=""[^>]*>Readable accelerator \/ chip pcie<\/option>/);
    assert.match(html, /aria-label="Card count"[^>]*value="8"/);
    assert.doesNotMatch(html, /aria-label="Nodes"|aria-label="Devices per node"/);
});

test('BLIS prefills only required confirmed engine settings and preserves declarations', () => {
    const required = { block_size: 16, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9 };
    const configuration = { ...context.configuration, engine_version: '0.32.0' };
    const profile = { tool: 'blis', available: true, runtime_profile: 'managed', approved_inputs: [{ configuration: {
        ...configuration, engine_settings: { ...required, moe_backend: 'marlin', max_model_len: 262144 },
    } }] };
    const settings = { gpu_memory_utilization: 0.8 };
    const prefilled = prefillEstimateSettings(settings, configuration, [profile], 'managed');
    assert.deepEqual(prefilled, { ...required, gpu_memory_utilization: 0.8 });
    assert.deepEqual(settings, { gpu_memory_utilization: 0.8 });
    assert.equal(prefillEstimateSettings(prefilled, configuration, [profile]), prefilled);
    assert.equal(prefillEstimateSettings(settings, configuration, [profile], 'managed', true), settings);
    assert.equal(prefillEstimateSettings(settings, configuration, [], 'managed'), settings);
    assert.equal(prefillEstimateSettings(settings, configuration, [profile], 'other'), settings);
    assert.equal(prefillEstimateSettings(settings, configuration, [profile, profile]), settings);
    assert.equal(prefillEstimateSettings(settings, configuration, [{ ...profile, available: false }]), settings);
    assert.equal(prefillEstimateSettings(settings, { ...configuration, engine_version: 'other' }, [profile]), settings);
    assert.equal(prefillEstimateSettings(settings, { ...configuration, engine: 'other' }, [profile]), settings);
    assert.equal(prefillEstimateSettings({}, configuration, [profile], 'managed', false, draft).max_model_len, 160);
    assert.equal(prefillEstimateSettings({}, configuration, [profile], 'managed', false, { ...draft, prefixTokens: 32, includesPrefix: false }).max_model_len, 192);
    assert.equal(prefillEstimateSettings({ max_model_len: 4096 }, configuration, [profile], 'managed', false, draft).max_model_len, 4096);
    for (const value of [64, 0, null]) {
        assert.equal(prefillEstimateSettings({ block_size: value }, configuration, [profile]).block_size, value);
    }
    const requests = buildEstimateRequests(context, { tools: ['aisimulate', 'blis'] }, { ...draft, engineSettings: JSON.stringify(prefilled) });
    assert.deepEqual(requests.blis.configuration.engine_settings, prefilled);
    assert.deepEqual(requests.aisimulate.configuration.engine_settings, {});
});

test('hardware options are profile-driven, canonicalized, and deduplicated across sources and casing', () => {
    const options = estimateHardwareOptions(profiles, {
        accelerators: [{ id: 'vendor', models: ['Chip PCIe', 'CHIP PCIE', 'ExtraChip', 'extrachip'] }],
    }, { profile_id: 'vendor', model: 'Custom model' });
    assert.deepEqual(
        options.filter(item => item.model.toLowerCase() === 'chip pcie'),
        [{ profile_id: 'vendor', model: 'chip pcie', label: 'Readable accelerator / chip pcie' }],
    );
    assert.deepEqual(
        options.filter(item => item.model.toLowerCase() === 'extrachip'),
        [{ profile_id: 'vendor', model: 'ExtraChip', label: 'Readable accelerator / ExtraChip' }],
    );
    assert.ok(options.some(item => item.model === 'Custom model'));
    assert.deepEqual(estimateHardwareOptions([], clusterHardware), []);
});

test('native BLIS length distributions are projected only for a BLIS-only estimate', () => {
    const input = { type: 'gaussian', params: { mean: 128, std_dev: 12, min: 96, max: 160 } };
    const output = { type: 'empirical', params: { 8: 1, 32: 3 } };
    const nativeDraft = {
        ...draft, inputLengthType: 'gaussian', inputLengthParams: { ...input.params, mean: '128' },
        outputLengthType: 'empirical', outputLengthParams: { bins: [{ tokens: '8', weight: 1 }, { tokens: 32, weight: '3' }] },
    };
    const blisWorkload = values => buildEstimateRequests(context, { tools: ['blis'] }, values).blis.workload;
    const single = blisWorkload(nativeDraft);
    assert.equal(single.distribution, 'blis_native');
    assert.deepEqual(single.blis_input_distribution, input);
    assert.deepEqual(single.blis_output_distribution, output);
    assert.equal(single.prefix_tokens, 0);
    const mixed = blisWorkload({ ...nativeDraft, outputLengthType: 'constant' });
    assert.deepEqual(mixed.blis_output_distribution, { type: 'constant', params: { value: Number(draft.outputTokens) } });
    assert.deepEqual(blisWorkload({ ...nativeDraft, inputLengthType: 'exponential', inputLengthParams: { mean: '128', min: '', max: '' } }).blis_input_distribution,
        { type: 'exponential', params: { mean: 128 } });
    assert.throws(() => blisWorkload({ ...nativeDraft, outputLengthParams: { bins: [{ tokens: 8, weight: 1 }, { tokens: '8', weight: 2 }] } }), /distinct positive whole token counts/);
    const dual = buildEstimateRequests(context, { tools: ['aisimulate', 'blis'] }, nativeDraft);
    assert.equal(dual.blis.workload.distribution, 'constant');
    assert.deepEqual(dual.blis.workload, dual.aisimulate.workload);
    const html = renderToStaticMarkup(createElement(EstimateTools, { context, initialSelection: { tools: ['blis'] } }));
    for (const side of ['Input', 'Output']) {
        assert.match(html, new RegExp(`aria-label="${side} length distribution"[^>]*><option value="constant" selected="">Fixed`));
        assert.match(html, new RegExp(`aria-label="${side} tokens"`));
    }
    assert.match(html, /<option value="gaussian">Gaussian<\/option>/);
    assert.doesNotMatch(html, /length distribution \(JSON\)|Randomize token lengths/);
});

test('dual selection uses native AISimulate inputs and preserves BLIS declarations', () => {
    const selection = { tools: ['aisimulate', 'blis'] };
    const problems = estimateSemanticProblems(context, selection, draft);
    assert.ok(problems.every(problem => !problem.includes('parallel topology')));
    assert.ok(problems.every(problem => !problem.includes('request-rate or concurrency')));
    const request = buildEstimateRequest(context, selection, draft);
    assert.equal(request.workload.distribution, 'constant');
    assert.equal(request.run.seed, 42);
    const requests = buildEstimateRequests(context, selection, draft);
    assert.deepEqual(requests.aisimulate.tools, ['aisimulate']);
    assert.deepEqual(requests.aisimulate.workload, requests.blis.workload);
    assert.equal(requests.aisimulate.run.num_requests, requests.blis.run.num_requests);
    assert.equal(requests.aisimulate.run.seed, 42);
    assert.equal(requests.aisimulate.configuration.roles[0].pp, 2);
    assert.deepEqual(requests.blis.tools, ['blis']);
    assert.equal(requests.blis.workload.distribution, 'constant');
    assert.equal(requests.blis.run.seed, 42);
    assert.equal(requests.blis.configuration.roles[0].pp, 2);
    assert.throws(() => buildEstimateRequests(context, { tools: [] }, draft), /at least one/);
    const html = renderToStaticMarkup(createElement(EstimateTools, { context, initialSelection: selection }));
    assert.match(html, /Common inputs/);
    assert.match(html, /BLIS advanced workload controls/);
    assert.match(html, /AISimulate advanced workload controls/);
    assert.equal(html.match(/aria-label="Simulation duration \(s\)"/g)?.length, 1);
    assert.doesNotMatch(html, /aria-label="(?:Virtual time limit \(s\)|Random seed)"/);
    assert.doesNotMatch(html, /AISimulate hardware system ID/);
    assert.doesNotMatch(html, /Randomize token lengths|aria-label="(?:Minimum length ratio|(?:Input|Output) length distribution)"/);
    assert.match(html, /aria-live="polite"[^>]*><div[^>]*lg:grid-cols-2/);
    for (const label of ['Input tokens', 'Output tokens', 'Load target', 'Requests']) {
        assert.equal(html.split(`aria-label="${label}"`).length - 1, 1, label);
    }
    assert.doesNotMatch(html, /AISimulate runtime declarations/);
    assert.doesNotMatch(html, /AISimulate routing policy/);
    assert.match(html, /Runtime declarations/);
    for (const tool of ['BLIS', 'AISimulate']) {
        assert.ok(html.includes(`aria-label="${tool} engine settings (JSON)"`));
    }
    assert.doesNotMatch(html, /AISimulate semantic incompatibility|AISimulate estimation mode|Native defaults:|aria-label="Seed"/);
    assert.match(html, /aria-label="aisimulate estimate result"/);
    assert.match(html, /aria-label="blis estimate result"/);
    assert.deepEqual(estimateSemanticProblems(context, { tools: ['blis'] }, draft), []);
});

test('cards use model-specific capacity and never guess missing availability or uniform layouts', () => {
    const selected = { profile_id: 'vendor', model: 'Chip' };
    const node = (count, available, model = 'Chip') => ({ gpuByProfile: { vendor: count }, availableGpuByProfile: { vendor: available }, gpuModelsByProfile: { vendor: [model] } });
    const hardware = { nodeSummaries: [node(4, 2), node(4, 1), node(8, 8, 'Other')] };
    assert.deepEqual(estimateCardCapacities(hardware, selected), { all: [4, 4], available: [2, 1] });
    assert.deepEqual(estimateCardTopology(8, [4, 4]), { nodes: 2, devices_per_node: 4 });
    assert.deepEqual(estimateCardTopology(6, [4, 4]), { nodes: 2, devices_per_node: 3 });
    assert.deepEqual(estimateCardTopology(8, [8, 8], { nodes: 2, devices_per_node: 4 }), { nodes: 2, devices_per_node: 4 });
    assert.throws(() => estimateCardTopology(5, [4, 4]), /uniform/);
    assert.throws(() => estimateCardTopology(3, [2, 1]), /uniform/);
    assert.throws(() => estimateCardTopology(0, [4, 4]), /positive/);
    assert.throws(() => estimateCardTopology(2.5, [4, 4]), /whole number/);
    assert.throws(() => estimateCardTopology(9, [4, 4]), /cannot fit/);
    assert.equal(estimateCardCapacities({ nodeSummaries: [node(4, null)] }, selected).available, null);
    assert.deepEqual(estimateCardCapacities(hardware, { ...selected, model: 'Unknown' }), { all: null, available: null });
    assert.deepEqual(estimateCardCapacities(clusterHardware, { profile_id: 'other', model: 'Chip PCIe' }, profiles), { all: null, available: null });
});

test('card capacity matches canonical system identifiers to observed hardware without mixing PCIe and SXM', () => {
    const hardwareProfiles = [{ id: 'nvidia', planning: { aic_system_models: [
        { pattern: '\\bh100\\b(?=.*pcie)', system: 'h100_pcie' },
        { pattern: '\\bh100\\b(?!.*pcie)', system: 'h100_sxm' },
    ] } }];
    const hardware = { accelerators: [{ id: 'nvidia', models: ['NVIDIA H100 PCIe'], gpuCount: 8 }], gpuNodes: 1, nodeSummaries: [{
        gpuByProfile: { nvidia: 8 }, availableGpuByProfile: { nvidia: 4 }, gpuModelsByProfile: { nvidia: ['NVIDIA H100 PCIe'] },
    }] };
    for (const model of ['h100_pcie', 'h100 pcie', 'NVIDIA H100 PCIe']) {
        assert.deepEqual(estimateCardCapacities(hardware, { profile_id: 'nvidia', model }, hardwareProfiles), { all: [8], available: [4] });
    }
    assert.deepEqual(estimateCardCapacities(hardware, { profile_id: 'nvidia', model: 'h100_sxm' }, hardwareProfiles), { all: null, available: null });
    assert.deepEqual(estimateCardCapacities(hardware, { profile_id: 'nvidia', model: 'NVIDIA H100 PCIe 80GB' }, hardwareProfiles), { all: null, available: null });
    const canonicalHardware = { ...hardware, nodeSummaries: [{ ...hardware.nodeSummaries[0], gpuModelsByProfile: { nvidia: ['h100_pcie'] } }] };
    assert.deepEqual(estimateCardCapacities(canonicalHardware, { profile_id: 'nvidia', model: 'NVIDIA H100 PCIe' }, hardwareProfiles), { all: [8], available: [4] });
});

test('switching accelerators preserves card counts when cluster capacity is unavailable', () => {
    const unknown = { all: null, available: null };
    for (const mode of ['all', 'available']) {
        assert.deepEqual(estimateCardSelection({ mode, count: 8 }, unknown), { mode: 'custom', count: 8 });
    }
    const custom = { mode: 'custom', count: 3 };
    assert.deepEqual(estimateCardSelection(custom, { all: [8], available: [4] }), custom);
    assert.deepEqual(estimateCardSelection({ mode: 'available', count: 4 }, { all: [8], available: null }), { mode: 'all', count: 8 });
    assert.deepEqual(estimateCardSelection({ mode: 'available', count: 0 }, { all: [8], available: [0] }), { mode: 'available', count: 0 });
    assert.deepEqual(estimateCardSelection({ mode: 'all', count: 8 }, { all: [4], available: [2] }), { mode: 'all', count: 8 });
});

test('all tool selections keep Cancel visible and checked tool controls enabled', () => {
    for (const tools of [['aisimulate'], ['blis'], ['aisimulate', 'blis']]) {
        const html = renderToStaticMarkup(createElement(EstimateTools, { context, initialSelection: { tools } }));
        assert.match(html, /<button[^>]*disabled=""[^>]*>.*?Cancel<\/button>/);
        assert.doesNotMatch(html, /type="checkbox"[^>]*disabled=""[^>]*\/><span>(?:AISimulate|BLIS)<\/span>/);
        assert.doesNotMatch(html, /Constraints: unknown/);
    }
});

test('support statuses have success and danger tones and satisfied constraints are hidden', () => {
    for (const [status, color] of [['supported', 'emerald'], ['unsupported', 'red']]) {
        const html = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'aisimulate', support: { status } }));
        assert.match(html, new RegExp(color));
        assert.ok(html.includes(status));
        assert.doesNotMatch(html, /Constraints:/);
    }
    const html = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', result: { status: 'succeeded', constraint_assessment: 'satisfied' } }));
    assert.doesNotMatch(html, /Constraints:/);
    const unsatisfied = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', result: { status: 'succeeded', constraint_assessment: 'not_satisfied' } }));
    assert.match(unsatisfied, /Constraints: not_satisfied/);
    const failed = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', support: { status: 'failed' } }));
    assert.match(failed, /The support check did not return a reason for this status/);
});

test('both tools receive the same concurrency and request count, with BLIS controls projected separately', () => {
    const nativeContext = { ...context, configuration: { ...context.configuration, roles: [{ role: 'colocated', tp: 4, replicas: 1 }] } };
    const selection = { tools: ['aisimulate', 'blis'] };
    const scenario = { ...draft, loadMode: 'concurrency', load: '3', numRequests: '9' };
    const { aisimulate, blis } = buildEstimateRequests(nativeContext, selection, scenario, { ...draft, load: '7', numRequests: '30' });
    assert.deepEqual(aisimulate.workload, blis.workload);
    assert.equal(aisimulate.workload.request_rate, null);
    assert.equal(aisimulate.workload.concurrency, 3);
    assert.equal(aisimulate.run.num_requests, 9);
    assert.equal(blis.run.num_requests, 9);
    assert.equal(aisimulate.run.horizon_s, 60);
    assert.equal(blis.run.horizon_s, 60);
    for (const [tool, request] of Object.entries({ aisimulate, blis })) {
        const html = renderToStaticMarkup(createElement(EstimateOutcome, { tool, request }));
        assert.match(html, /Submitted scenario/);
        assert.match(html, /&quot;num_requests&quot;: 9/);
        assert.match(html, /&quot;horizon_s&quot;: 60/);
    }
    assert.throws(() => buildEstimateRequests(nativeContext, selection, { ...scenario, load: '' }), /request rate or.*concurrency/);
    assert.throws(() => buildEstimateRequests(nativeContext, selection, { ...scenario, numRequests: '' }), /Requests must be/);
    assert.throws(() => buildEstimateRequests(nativeContext, selection, { ...scenario, numRequests: '100001' }), /at most 100,000/);
    assert.throws(() => buildEstimateRequests(nativeContext, selection, { ...scenario, horizon: '' }), /Simulation duration must be greater than zero/);
});

test('missing BLIS runtime prompts setup for support and estimates', () => {
    const reason = { code: 'runtime_not_configured', message: 'No managed BLIS runtime is configured' };
    for (const outcome of [{ support: { reason } }, { result: { status: 'unavailable', error: reason } }]) {
        const html = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', ...outcome }));
        assert.match(html, /install the managed runtime or configure a self-built runtime/);
        assert.doesNotMatch(html, /restart the backend/);
        assert.match(html, /Selecting vLLM does not install BLIS/);
        assert.match(html, /runtime_not_configured/);
        assert.doesNotMatch(html, /BLIS setup method/);
    }
    const checked = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'blis', support: { reason }, explicitSupportCheck: true }));
    assert.match(checked, /Install a Lens-managed BLIS runtime/);
    assert.match(checked, /Configure a self-built BLIS v4 runtime/);
    const radioNames = [...checked.matchAll(/<input[^>]*type="radio"[^>]*name="([^"]+)"/g)].map(([, name]) => name);
    assert.equal(radioNames.length, 2);
    assert.equal(radioNames[0], radioNames[1]);
    assert.doesNotMatch(checked, /BLIS executable path/);
    for (const props of [{ tool: 'aisimulate', support: { reason } }, { tool: 'blis', support: { reason: { code: 'hardware_mapping_missing', message: 'Unsupported hardware' } } }]) {
        const html = renderToStaticMarkup(createElement(EstimateOutcome, { ...props, explicitSupportCheck: true }));
        assert.doesNotMatch(html, /install the managed runtime or configure a self-built runtime/);
        assert.doesNotMatch(html, /BLIS setup method/);
    }
});

test('unsupported AISimulate combination identifies the submitted model, hardware, engine and mode', () => {
    const request = buildEstimateRequest(context, { tools: ['aisimulate'] }, draft, 'native_defaults');
    const html = renderToStaticMarkup(createElement(EstimateOutcome, {
        tool: 'aisimulate', request, support: { reason: { code: 'model_backend_unsupported', message: 'Unsupported combination' } },
    }));
    for (const value of ['Model: test/model', 'Accelerator: device', 'Engine: vllm', 'Serving mode: agg']) assert.ok(html.includes(value), value);
    const supported = renderToStaticMarkup(createElement(EstimateOutcome, { tool: 'aisimulate', request, support: { status: 'supported' } }));
    assert.doesNotMatch(supported, /Serving mode:/);
});

test('results hide runtime labels and unknown constraints but keep metrics and provenance', () => {
    for (const [tool, strategy, runtime_profile, evidence_maturity] of [
        ['aisimulate', 'engine_replay', 'aisimulate-engine-replay-v1', 'unknown'],
        ['blis', 'exact', 'blis-762f1605-full-catalog-b5550f75-experimental-pd-placement-local', 'experimental'],
    ]) {
        const html = renderToStaticMarkup(createElement(EstimateOutcome, { tool, result: {
            status: 'succeeded', constraint_assessment: 'unknown', strategy, runtime_profile, evidence_maturity,
            metrics: [{ name: 'ttft', value: 12, unit: 'ms', statistic: 'mean', formula: 'first - arrival', population: 'completed', window: 'simulation' }],
            revisions: { runtime: 'locked' }, request_accounting: { completed: 8 }, configuration_fingerprint: 'fingerprint',
        } }));
        for (const value of ['succeeded', '12', 'ms', 'mean', 'first - arrival', 'completed', 'simulation', 'locked', 'fingerprint']) assert.ok(html.includes(value), value);
        for (const value of ['Constraints:', strategy, runtime_profile, evidence_maturity]) assert.ok(!html.includes(value), value);
    }
});

test('dual metric comparison aligns aliases and keeps TPOT distinct from token gaps', () => {
    const metric = (name, value, formula, statistic = 'mean', unit = 'ms') => ({ name, value, statistic, unit, formula, population: 'sample', window: 'window' });
    const html = renderToStaticMarkup(createElement(EstimateMetricComparison, {
        tools: ['aisimulate', 'blis'],
        results: [
            { tool: 'aisimulate', metrics: [metric('ttft_ms', 12, 'mean_ttft_ms'), metric('itl_p95_ms', 8, 'p95_itl_ms', 'p95'), metric('tpot_p95_ms', 9, 'p95_tpot_ms', 'p95')] },
            { tool: 'blis', metrics: [metric('ttft_mean_ms', 14, 'ttft'), metric('itl_p95_ms', 10, 'itl', 'p95')] },
        ],
    }));
    const rows = html.split('</tr>');
    assert.match(rows[0], /AISimulate.*BLIS/);
    assert.match(rows.find(row => row.includes('>ttft_mean_ms<')), /12 ms.*14 ms/);
    assert.match(rows.find(row => row.includes('>itl_p95_ms<')), /8 ms.*10 ms/);
    assert.match(rows.find(row => row.includes('>tpot_p95_ms<')), /9 ms.*Not reported/);
});

test('dual comparison shows BLIS Result v1 per-request legacy ITL under TPOT', () => {
    const metric = { name: 'itl_p90_ms', value: 10, unit: 'ms', statistic: 'p90', formula: 'tpot_excl_first', population: 'per_request', window: 'window' };
    const html = renderToStaticMarkup(createElement(EstimateMetricComparison, {
        tools: ['aisimulate', 'blis'],
        results: [
            { tool: 'aisimulate', metrics: [{ ...metric, name: 'tpot_p90_ms', value: 9 }] },
            { tool: 'blis', metrics: [metric, { ...metric, value: 6, population: 'per_token_gap' }] },
        ],
    }));
    const rows = html.split('</tr>');
    assert.match(rows.find(row => row.includes('>tpot_p90_ms<')), /9 ms.*10 ms.*itl_p90_ms/);
    assert.match(rows.find(row => row.includes('>itl_p90_ms<')), /Not reported.*6 ms/);
});

test('planning overview skips telemetry and preserves cancellation', async (testContext) => {
    const calls = [];
    testContext.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push({ url, options });
        return Response.json({ kubernetes: { hardware: {} } });
    });
    const controller = new AbortController();
    await loadClusterOverview('cluster/id', { signal: controller.signal });
    await loadClusterOverview('cluster/id', { includeTelemetry: true });
    assert.equal(calls[0].url, '/api/cluster/overview?clusterId=cluster%2Fid&includeTelemetry=false');
    assert.equal(calls[0].options.signal, controller.signal);
    assert.equal(calls[0].options.credentials, 'include');
    assert.match(calls[1].url, /includeTelemetry=true$/);
});

test('transport preserves abort signal, selected tools and saved artifact identity', async (testContext) => {
    const calls = [];
    testContext.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push({ url, options });
        return Response.json(url.endsWith('support') || options.method !== 'POST' ? [] : { evaluations: [] });
    });
    const controller = new AbortController();
    await loadEstimateTools({ signal: controller.signal });
    const request = buildEstimateRequest(context, { tools: ['blis'] }, draft);
    await checkEstimateSupport(request, { signal: controller.signal });
    await estimateConfiguration(request, { signal: controller.signal, artifactId: 'saved/id' });
    assert.ok(calls.every(call => call.options.signal === controller.signal && call.options.credentials === 'include'));
    assert.deepEqual(JSON.parse(calls[1].options.body).tools, ['blis']);
    assert.equal(calls[2].url, '/api/v1/estimate-tools/configurations/saved%2Fid/estimate');
    assert.equal(calls.length, 3);
});
