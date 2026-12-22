import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
    CONTEXT_BUCKETS,
    MODELS,
    PARAMETER_BUCKETS,
    PUBLISHER_BRANDS,
    TASK_MODALITIES,
    TOKEN_LIMIT_BUCKETS,
    bucketIndexForValue,
    catalogModel,
    defaultServing,
    filterCatalogModels,
    formatParameterCount,
    formatTokenCount,
    normalizePrecision,
    publisherFacets,
    publisherIconDataUri,
    taskLabel,
} from '@repo/shared/catalog';
import ModelParametersForm from './ModelParametersForm.jsx';
import { AuthContext } from '../../auth/AuthContext.js';
import AgenticDeploymentWorkspace from '../../deployment/ui/AgenticDeploymentWorkspace.jsx';
import ManualDeploymentWorkspace from '../../deployment/ui/ManualDeploymentWorkspace.jsx';
import { DeploymentRequirementsForm } from '../../deployment/ui/DeploymentRequirementsForm.jsx';
import { DeploymentPlanReview } from '../../deployment/ui/DeploymentPlanReview.jsx';
import ModelMarketPage, { AllFiltersPanel, ModelCard, PublisherFilter } from './ModelMarketPage.jsx';
import { editorPayload, editorValues } from './CatalogModelEditor.jsx';
import { ModelPickerContent } from '../../model-cache/ui/ModelCache/ModelMarketPickerModal.jsx';
import { servingArguments } from '../../deployment/api/agenticDeploymentBackend.js';
import { standardRecommendation } from '../model/standardRecommendation.js';

const authenticated = child => createElement(AuthContext.Provider, { value: { can: () => true } }, child);

test('model cards render publisher icon, task subtitle and two-column metadata', () => {
    const model = MODELS[0];
    const html = renderToStaticMarkup(createElement(ModelCard, { model, onSelect() {} }));
    assert.match(html, /type="button"/);
    assert.match(html, /\bh-auto\b/);
    assert.doesNotMatch(html, /\bh-8\b/);
    assert.match(html, /\bwhitespace-normal\b/);
    assert.match(html, /dark:bg-slate-900/);
    assert.match(html, /dark:hover:border-cyan-400\/60/);
    assert.match(html, /<img src="data:image\/svg\+xml;base64,/);
    assert.ok(html.includes(`alt="${model.publisherName}"`));
    assert.ok(html.includes(`title="${model.publisherName}"`));
    assert.ok(html.includes(`>${model.name}</h2>`));
    const nameHeading = html.match(/<h2[^>]*>[\s\S]*?<\/h2>/)?.[0] || '';
    assert.match(nameHeading, /\btruncate\b/);
    assert.ok(nameHeading.includes(`title="${model.name}"`));
    assert.doesNotMatch(nameHeading, /\bwhitespace-normal\b/);
    const cardButton = html.match(/<button[^>]*>/)?.[0] || '';
    assert.match(cardButton, /\bwhitespace-normal\b/);
    assert.ok(html.includes(`>${model.taskLabel || taskLabel(model.modelType)}</p>`));
    assert.match(html, /<dl[^>]*class="[^"]*grid-cols-\[auto_1fr\][^"]*"/);
    for (const label of ['Input type', 'Output type', 'Context window', 'Token limits', 'Precision', 'Parameters']) {
        assert.match(html, new RegExp(`<dt[^>]*>${label}</dt><dd[^>]*>`));
        assert.match(html, new RegExp(`<dt[^>]*class="[^"]*\\bfont-semibold\\b[^"]*"[^>]*>${label}</dt>`));
        assert.match(html, new RegExp(`<dt[^>]*>${label}</dt><dd[^>]*class="(?![^"]*\\bfont-semibold\\b)[^"]*"`));
    }
    assert.doesNotMatch(html, new RegExp(`>${model.family}<`));
});

test('model cards place the source badge inside the card and the edit action as a top-right icon button', () => {
    const builtIn = MODELS[0];
    const builtInView = renderToStaticMarkup(createElement(ModelCard, { model: builtIn, onSelect() {}, onEdit() {} }));
    assert.match(builtInView, /^<div class="relative[^"]*">/);
    assert.equal((builtInView.match(/<button\b/g) || []).length, 2);
    const cardButtonStart = builtInView.indexOf('<button');
    assert.ok(cardButtonStart > 0);
    const cardButtonEnd = builtInView.indexOf('</button>');
    assert.ok(cardButtonEnd > cardButtonStart);
    const cardInner = builtInView.slice(builtInView.indexOf('>', cardButtonStart) + 1, cardButtonEnd);
    assert.doesNotMatch(cardInner, /<button\b/);
    assert.match(cardInner, /class="flex items-start gap-3 pr-10"/);
    assert.match(cardInner, /<span class="mt-auto flex justify-end pt-3"><span class="[^"]*bg-slate-200\/70[^"]*">Built-in<\/span><\/span>$/);
    const actionButton = builtInView.slice(cardButtonEnd + '</button>'.length).match(/<button[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(actionButton, /type="button"/);
    assert.match(actionButton, /aria-label="Copy &amp; customize"/);
    assert.match(actionButton, /title="Copy &amp; customize"/);
    assert.match(actionButton, /\babsolute\b/);
    assert.match(actionButton, /\bright-3\b/);
    assert.match(actionButton, /\btop-3\b/);
    assert.match(actionButton, /\bz-10\b/);
    assert.match(actionButton, /<svg/);
    assert.doesNotMatch(actionButton.replace(/aria-label="[^"]*"|title="[^"]*"/g, ''), /Copy/);

    const customModel = catalogModel({ id: 'custom-card', repository: 'team/custom', modelType: 'text-generation', source: 'custom' });
    const customView = renderToStaticMarkup(createElement(ModelCard, { model: customModel, onSelect() {}, onEdit() {} }));
    assert.match(customView, /<span class="[^"]*bg-slate-200\/70[^"]*">Custom<\/span>/);
    const customAction = customView.slice(customView.indexOf('</button>') + '</button>'.length).match(/<button[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(customAction, /aria-label="Edit defaults"/);
    assert.match(customAction, /title="Edit defaults"/);
    assert.match(customAction, /<svg/);
    assert.doesNotMatch(customAction.replace(/aria-label="[^"]*"|title="[^"]*"/g, ''), /Edit defaults/);

    const readOnlyView = renderToStaticMarkup(createElement(ModelCard, { model: builtIn, onSelect() {} }));
    assert.equal((readOnlyView.match(/<button\b/g) || []).length, 1);
    assert.match(readOnlyView, />Built-in<\/span>/);
});

test('deployment context uses the exact model card metadata for every listed context', () => {
    for (const model of MODELS.filter((model) => model.contextLength != null)) {
        assert.equal(standardRecommendation(model, null).maxModelLen, model.contextLength, model.repository);
    }
    const qwen = MODELS.find((model) => model.repository === 'Qwen/Qwen3-0.6B');
    assert.equal(standardRecommendation(qwen, null).maxModelLen, 40960);
});

test('deployment context keeps the default only when model card context is missing', () => {
    for (const contextLength of [null, undefined]) {
        assert.equal(standardRecommendation({ contextLength, sizeGiB: 1 }, null).maxModelLen, 4096);
    }
});

test('both deployment modes identify the model and cluster without redundant numbered stages', () => {
    for (const Workspace of [ManualDeploymentWorkspace, AgenticDeploymentWorkspace]) {
        const html = renderToStaticMarkup(authenticated(createElement(Workspace, { draft: { model: 'fixture/model', modelTitle: 'Fixture Model', clusterName: 'Research cluster', deploymentName: 'long-generated-name' }, embedded: true })));
        assert.match(html, /<h2[^>]*>Fixture Model<\/h2>/);
        assert.match(html, /(?:Manual|Agentic)(?:<!-- -->)? plan/);
        assert.equal((html.match(/Fixture Model/g) || []).length, 1);
        assert.match(html, /Research cluster/);
        assert.doesNotMatch(html, /Deployment target details|Planning mode<\/dt>/);
        assert.doesNotMatch(html, /aria-label="Deployment workflow"|<h2[^>]*>long-generated-name/);
        assert.doesNotMatch(html, /Custom vLLM parameters|GPU capacity for planning|Template-based deployment/);
    }
});

test('workload inputs are optional hints, not assumed traffic or compatibility gates', () => {
    for (const mode of ['manual', 'agentic']) {
        const html = renderToStaticMarkup(createElement(DeploymentRequirementsForm, { mode }));
        assert.match(html, /aria-label="Concurrent requests"[^>]*value=""/);
        assert.match(html, /Load target/);
        assert.match(html, /sizes serving replicas/);
        assert.match(html, /Mean input tokens<input[^>]*value=""/);
        assert.match(html, /Mean output tokens<input[^>]*value=""/);
        assert.match(html, /<details[^>]*><summary[^>]*>Request shape/);
        assert.match(html, /P95 TTFT/);
        assert.match(html, /QPS requires AIC prediction support/);
        assert.doesNotMatch(html, /P95 E2E|P95 input tokens|not both/);
        assert.doesNotMatch(html, /Long inputs with short answers|Shared prompts or documents/);
        if (mode === 'manual') assert.match(html, /AIC compares P\/D with combined serving/);
        assert.doesNotMatch(html, />Unknown</);
        assert.match(html, /No live deployment is changed/);
        assert.match(html, /resource limit constrains the topology/);
        assert.doesNotMatch(html, /<details[^>]* open[^>]*><summary[^>]*>(?:Resource limit and workload|Request shape|SLA targets|Describe a goal)|aria-label="Requirement steps"|>Continue</);
        const visible = html.replace(/<details[\s\S]*?<\/details>/g, '');
        assert.doesNotMatch(visible, /<input|<textarea|<select/);
        assert.match(html, /No required parameters/);
        assert.match(visible, />Balanced<|>Low latency<|>High throughput</);
        assert.doesNotMatch(html, /Tensor parallel|gpu-memory-utilization/);
    }
});

test('serving arguments add tool calling and reject plan-managed engine fields', () => {
    assert.deepEqual(servingArguments({ toolCalling: true, toolParser: 'hermes', extra: '--kv-cache-dtype=fp8\nreasoning-parser qwen3' }, [{ name: 'dtype', value: 'auto' }]), [
        { name: 'dtype', value: 'auto' },
        { name: 'enable-auto-tool-choice', value: 'true' }, { name: 'tool-call-parser', value: 'hermes' },
        { name: 'kv-cache-dtype', value: 'fp8' }, { name: 'reasoning-parser', value: 'qwen3' },
    ]);
    assert.deepEqual(servingArguments({ toolCalling: false, toolParser: '', extra: 'dtype=bfloat16' }, [{ name: 'dtype', value: 'auto' }]), [{ name: 'dtype', value: 'bfloat16' }, { name: 'enable-auto-tool-choice', value: 'false' }]);
    assert.throws(() => servingArguments({ toolCalling: false, toolParser: '', extra: 'max-model-len=8192' }), /managed by the plan/);
    assert.throws(() => servingArguments({ toolCalling: false, toolParser: '', extra: '--enforce-eager' }), /name=value/);
    assert.throws(() => servingArguments({ toolCalling: true, toolParser: 'bad parser', extra: '' }), /parser/);
    assert.deepEqual(servingArguments({ toolCalling: true, toolParser: 'hermes', extra: 'tool-call-parser=qwen3_coder' }),
        [{ name: 'enable-auto-tool-choice', value: 'true' }, { name: 'tool-call-parser', value: 'qwen3_coder' }]);
});

test('Manual review restores 3D topology and allows component editing', () => {
    const html = renderToStaticMarkup(createElement(DeploymentPlanReview, {
        candidate: { id: 'a', replicas: 1, tensor_parallel_size: 1, provider_ref: 'optimized-baseline' },
        model: 'test/model',
        onEdit() {},
        decisions: [
            { capability_id: 'prefix_cache', label: 'Prefix caching', status: 'dependency', reason: 'Required by the cache connector.' },
            { capability_id: 'autoscaling', label: 'Autoscaling', status: 'unknown', reason: 'Missing source support.' },
        ],
    }));
    assert.match(html, /Prefix caching/);
    assert.match(html, /2D overview/);
    assert.match(html, /Inference flow/);
    assert.match(html, /Verify/);
    assert.match(html, /3D explorer/);
    assert.doesNotMatch(html, /Needs information/);
});

test('model catalog preserves search and removes legacy pre-generation runtime controls', t => {
    let hasReturnDraft = false;
    const original = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    Object.defineProperty(globalThis, 'sessionStorage', {
        configurable: true,
        value: {
            getItem: key => hasReturnDraft && key === 'prism_model_market_return_draft' ? JSON.stringify({ model: MODELS[0].repository }) : null,
            removeItem() {},
        },
    });
    t.after(() => { if (original) Object.defineProperty(globalThis, 'sessionStorage', original); else delete globalThis.sessionStorage; });
    const renderPage = canDeploy => renderToStaticMarkup(createElement(AuthContext.Provider, { value: { can: () => canDeploy } }, createElement(ModelMarketPage, { onNavigate() {} })));
    const catalog = renderPage(true);
    const totalModels = MODELS.length;
    const taskTypes = [...new Set(MODELS.map(model => model.modelType).filter(Boolean))];
    assert.doesNotMatch(catalog, /aria-label="Model categories"|role="tablist"|role="tab"/);
    assert.match(catalog, /aria-label="Search models"/);
    assert.match(catalog, /aria-label="Filter by publisher"/);
    assert.match(catalog, /aria-label="Filter by task"/);
    assert.doesNotMatch(catalog, /<select[^>]*aria-label="Filter by publisher"/);
    const publisherTrigger = catalog.match(/<button[^>]*aria-label="Filter by publisher"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    const taskSelect = catalog.match(/<select[^>]*aria-label="Filter by task"[^>]*>/)?.[0] || '';
    assert.match(publisherTrigger, /aria-haspopup="listbox"/);
    assert.match(publisherTrigger, /aria-expanded="false"/);
    assert.match(publisherTrigger, /\bw-full\b/);
    assert.match(publisherTrigger, /\bmin-w-0\b/);
    assert.match(publisherTrigger, /publishers/);
    assert.match(taskSelect, /\bw-full\b/);
    assert.match(taskSelect, /\bmin-w-0\b/);
    assert.match(catalog, />All filters<\/button>/);
    assert.match(catalog, /placeholder="search"/);
    assert.match(catalog, /<option value=""[^>]*>tasks<\/option>/);
    for (const modelType of taskTypes) {
        assert.ok(catalog.includes(`value="${modelType}">${taskLabel(modelType)}</option>`), modelType);
    }
    const toolbarStart = catalog.indexOf('class="flex flex-nowrap items-center gap-2"');
    const toolbarEnd = catalog.indexOf('<section', toolbarStart);
    const toolbar = toolbarStart >= 0 && toolbarEnd > toolbarStart ? catalog.slice(toolbarStart, toolbarEnd) : '';
    assert.notEqual(toolbar, '');
    assert.ok(toolbar.includes('flex flex-nowrap items-center gap-2'));
    assert.ok(toolbar.includes('flex min-w-0 items-center gap-2'));
    assert.doesNotMatch(toolbar, /flex min-w-0 flex-1 items-center gap-2/);
    assert.ok(toolbar.includes('ml-auto flex shrink-0 items-center gap-2 whitespace-nowrap'));
    assert.ok(toolbar.includes('class="w-56 min-w-0 shrink"'));
    assert.ok(toolbar.includes('class="relative min-w-0 w-48 shrink"'));
    assert.ok(toolbar.includes('class="w-44 min-w-0 shrink"'));
    assert.doesNotMatch(toolbar, /class="min-w-0 flex-1"/);
    assert.doesNotMatch(toolbar, /class="relative min-w-0 flex-1"/);
    assert.doesNotMatch(toolbar, /\bw-52\b|\bw-64\b|\bflex-1\b/);
    const allFiltersButton = [...catalog.matchAll(/<button[^>]*>[\s\S]*?<\/button>/g)]
        .map(match => match[0])
        .find(button => button.includes('All filters')) || '';
    const toolbarControls = [
        ['search', catalog.match(/<input[^>]*aria-label="Search models"[^>]*>/)?.[0] || ''],
        ['publisher', publisherTrigger.match(/^<button[^>]*>/)?.[0] || ''],
        ['tasks', taskSelect],
        ['all filters', allFiltersButton.match(/^<button[^>]*>/)?.[0] || ''],
    ];
    for (const [name, control] of toolbarControls) {
        const classAttr = control.match(/\bclass="([^"]*)"/)?.[1] || '';
        assert.match(classAttr, /\bh-9\b/, `${name} height`);
        assert.match(classAttr, /\bpy-0\b/, `${name} vertical padding`);
        assert.doesNotMatch(classAttr, /\bh-8\b/, `${name} conflicting height`);
    }
    for (const [name, control] of toolbarControls.slice(0, 3)) {
        const classAttr = control.match(/\bclass="([^"]*)"/)?.[1] || '';
        assert.match(classAttr, /\bfont-sans\b/, `${name} font family`);
        assert.match(classAttr, /\btext-sm\b/, `${name} font size`);
        assert.match(classAttr, /\bfont-normal\b/, `${name} font weight`);
        assert.doesNotMatch(classAttr, /\btext-xs\b/, `${name} conflicting font size`);
    }
    assert.doesNotMatch(catalog, /\(1 models\)<\/option>/);
    assert.match(catalog, new RegExp(`role="status"[^>]*>${totalModels} model${totalModels === 1 ? '' : 's'}<`));
    assert.ok(catalog.includes('grid-cols-[repeat(auto-fill,minmax(min(100%,18rem),1fr))]'));
    assert.doesNotMatch(catalog, /xl:grid-cols-3/);
    assert.match(catalog, /aria-label="Copy &amp; customize"/);
    assert.match(catalog, /title="Copy &amp; customize"/);
    assert.doesNotMatch(catalog, />Copy &amp; customize<\/button>/);
    assert.doesNotMatch(catalog, /<\/button><div class="flex items-center justify-between gap-2">/);
    const toolbarPositions = [
        catalog.indexOf('aria-label="Search models"'),
        catalog.indexOf('aria-label="Filter by publisher"'),
        catalog.indexOf('aria-label="Filter by task"'),
        catalog.indexOf('>All filters</button>'),
        catalog.indexOf('role="status"'),
    ];
    assert.ok(toolbarPositions.every(index => index >= 0));
    assert.deepEqual([...toolbarPositions].sort((left, right) => left - right), toolbarPositions);
    hasReturnDraft = true;
    const html = renderPage(true);
    assert.match(html, />Model Catalog<\/button>/);
    assert.match(html, />Manual</);
    assert.match(html, />Agentic</);
    assert.match(html, /Rule-based plan, core optimizations on/);
    assert.match(html, /AI recommends a plan for your goal/);
    assert.match(html, /Requires an AI provider/);
    assert.match(html, /<button[^>]*disabled=""[^>]*title="Add an AI provider to use Agentic planning."/);
    assert.match(html, /Planning mode/);
    assert.match(html, /Workload &amp; limits/);
    assert.match(html, /id="deployment-optimizations"[\s\S]*Core llm-d optimizations on/);
    assert.match(html, /CPU KV offload and prefix-aware routing start selected as automatic optimizations for combined or split serving, not as requirements/);
    assert.match(html, /id="deployment-workload"[\s\S]*Automatic scaling \(in-flight signal\)[\s\S]*id="deployment-optimizations"/);
    assert.doesNotMatch(html.slice(0, html.indexOf('id="deployment-workload"')), /Automatic scaling/);
    assert.match(html, /id="deployment-objective"[\s\S]*Optimize for[\s\S]*>Low latency<[\s\S]*>High throughput</);
    assert.match(html, /Model parameters/);
    assert.match(html, /Enable tool calling/);
    assert.match(html, /Restore model defaults/);
    assert.match(html, /Load target[\s\S]*aria-label="Concurrent requests"/);
    assert.doesNotMatch(html, /P95 E2E|P95 input tokens/);
    assert.match(html, /Mean input tokens/);
    assert.match(html, /P95 TTFT/);
    assert.match(html, /aria-label="Cluster"/);
    assert.match(html, /aria-label="Deployment name"/);
    assert.match(html, /aria-label="Pod placement"/);
    assert.doesNotMatch(html, /Change setup|Choose how to build your plan/);
    assert.equal((html.match(/type="submit"/g) || []).length, 1);
    assert.ok(html.indexOf('id="deployment-target"') < html.indexOf('id="deployment-mode"'));
    assert.doesNotMatch(html, /Walkthrough|mock/i);
    assert.match(html, /Connect a cluster to deploy/);
    assert.doesNotMatch(html, /Current setup|Change target|Prepare model files|No storage volumes available/);
    assert.doesNotMatch(html, /aria-current="step"|1\. Target|2\. Deployment plan/);
    assert.match(html, />Generate plan</);
    assert.doesNotMatch(html, /Build Manual plan|Build Agentic plan/);
    assert.doesNotMatch(html, /Name and notes|Notes<textarea|Complete the workload picture/);
    assert.doesNotMatch(html, />Replicas<|>Tensor parallelism<|Custom vLLM parameters|Template-based deployment/);
    assert.match(renderPage(false), /Your role cannot create deployments/);
});

test('saved constraints remain visible and unchanged when the simplified form is reopened', () => {
    const html = renderToStaticMarkup(createElement(DeploymentRequirementsForm, {
        mode: 'agentic', initialValue: { objective: 'reliability', maxAccelerators: '8', ttftMs: '500', tpotMs: '20', inputTokens: '4096', forbiddenFeatures: ['external_kv_cache'] },
    }));
    assert.match(html, /aria-pressed="true"[^>]*>Reliability/);
    assert.match(html, /value="500"/);
    assert.match(html, /value="20"/);
    assert.match(html, /value="4096"/);
    assert.match(html, /<details open="">/);
    assert.doesNotMatch(html, /Predicted TTFT|GPU rental/);
});


test('tool enable override preserves parser and explicit disable removes it', () => {
    const settings = { toolCalling: true, toolParser: 'hermes', extra: 'enable-auto-tool-choice=true' };
    assert.deepEqual(servingArguments(settings), [{ name: 'enable-auto-tool-choice', value: 'true' }, { name: 'tool-call-parser', value: 'hermes' }]);
    assert.deepEqual(servingArguments({ ...settings, extra: 'enable-auto-tool-choice=false' }), [{ name: 'enable-auto-tool-choice', value: 'false' }]);
    assert.throws(() => servingArguments({ ...settings, extra: 'enable-auto-tool-choice=maybe' }), /true or false/);
});

test('custom models preserve identity and defaults without modifying the catalog', () => {
    const model = catalogModel({ id: 'custom-1', name: 'Custom', repository: 'team/model', revision: 'release', source: 'custom', version: 3, modelType: 'text-generation', servingDefaults: { toolCalling: true, toolParser: 'hermes' } });
    const settings = defaultServing(model);
    settings.toolCalling = false;
    assert.equal(model.servingDefaults.toolCalling, true);
    assert.equal(model.revision, 'release');
    assert.equal(model.id, 'custom-1');
    const html = renderToStaticMarkup(createElement(ModelParametersForm, { value: defaultServing(model), onChange() {} }));
    assert.match(html, /Enable tool calling/);
    assert.match(html, /value="hermes"/);
    assert.match(html, /checked=""/);
});


test('catalog combines task, facet, publisher and search filters with stable sorting', () => {
    const models = [
        { name: 'Old 8B', repository: 'a/old', family: 'a', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], contextLength: 8192, maxOutputTokens: 2048, dtype: 'BF16', parametersB: 8, releaseDate: '2024-01-01' },
        { name: 'New 8B', repository: 'a/new', family: 'a', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], contextLength: 32768, maxOutputTokens: 8192, dtype: 'int4', parametersB: 3, releaseDate: '2026-01-01' },
        { name: 'Other', repository: 'b/model', family: 'b', modelType: 'image-text-to-text', inputTypes: ['text', 'image'], outputTypes: ['text'], contextLength: 131072, maxOutputTokens: 4096, precision: 'FP8', parametersB: 70, releaseDate: '2025-01-01' },
        { name: 'Vision', repository: 'a/vision', family: 'a', modelType: 'image-to-text', inputTypes: ['image'], outputTypes: ['text'], contextLength: 4096, maxOutputTokens: 1024, dtype: 'INT8', parametersB: null, releaseDate: '2025-01-01' },
        { name: 'Ranker', repository: 'b/ranker', family: 'b', modelType: 'text-ranking', inputTypes: ['text'], outputTypes: ['score'], contextLength: 8192, maxOutputTokens: 512, dtype: 'BF16', parametersB: 0.1, releaseDate: '2025-03-01' },
        { name: 'Audio', repository: 'c/audio', family: 'c', modelType: 'automatic-speech-recognition', inputTypes: ['audio'], outputTypes: ['text'], contextLength: 4096, maxOutputTokens: 1024, dtype: 'INT4', parametersB: 0.3, releaseDate: '2025-06-01' },
        { name: 'Undated', repository: 'a/unknown', family: 'a', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], dtype: 'BF16', parametersB: 0.5 },
        { name: 'Embedder', repository: 'd/embed', family: 'd', modelType: 'feature-extraction', inputTypes: ['text'], outputTypes: ['embedding'], contextLength: 16384, maxOutputTokens: 4096, dtype: 'FP16', parametersB: 0.6, releaseDate: '2025-04-01' },
    ];
    const names = (filters = {}) => filterCatalogModels(models, { sort: 'name', ...filters }).map(model => model.name);
    const allNames = ['Audio', 'Embedder', 'New 8B', 'Old 8B', 'Other', 'Ranker', 'Undated', 'Vision'];
    assert.deepEqual(names({ task: 'image-text-to-text' }), ['Other']);
    assert.deepEqual(names({ task: 'text-generation' }), ['New 8B', 'Old 8B', 'Undated']);
    assert.deepEqual(names({ inputTypes: ['image', 'audio'] }), ['Audio', 'Other', 'Vision']);
    assert.deepEqual(names({ outputTypes: ['embedding', 'score'] }), ['Embedder', 'Ranker']);
    assert.deepEqual(names({ inputTypes: ['text'], outputTypes: ['embedding', 'score'] }), ['Embedder', 'Ranker']);
    assert.deepEqual(names({ inputTypes: ['image'], outputTypes: ['text'] }), ['Other', 'Vision']);
    assert.deepEqual(names({ inputTypes: ['text'], outputTypes: ['text'] }), ['New 8B', 'Old 8B', 'Other', 'Undated']);
    assert.deepEqual(names({ contextWindow: ['<8K'] }), ['Audio', 'Vision']);
    assert.deepEqual(names({ contextWindow: ['8K–32K'] }), ['Embedder', 'Old 8B', 'Ranker']);
    assert.deepEqual(names({ contextWindow: ['32K–128K'] }), ['New 8B']);
    assert.deepEqual(names({ contextWindow: ['128K–256K'] }), ['Other']);
    assert.deepEqual(names({ contextWindow: ['<8K', '128K–256K'] }), ['Audio', 'Other', 'Vision']);
    assert.deepEqual(names({ tokenLimits: ['<4K'] }), ['Audio', 'Old 8B', 'Ranker', 'Vision']);
    assert.deepEqual(names({ tokenLimits: ['4K–16K'] }), ['Embedder', 'New 8B', 'Other']);
    assert.deepEqual(names({ tokenLimits: ['<4K', '4K–16K'] }), ['Audio', 'Embedder', 'New 8B', 'Old 8B', 'Other', 'Ranker', 'Vision']);
    assert.deepEqual(names({ precision: ['INT4'] }), ['Audio', 'New 8B']);
    assert.deepEqual(names({ precision: ['Int4'] }), ['Audio', 'New 8B']);
    assert.deepEqual(names({ precision: [' Int4 '] }), ['Audio', 'New 8B']);
    assert.deepEqual(names({ precision: ['BF16'] }), ['Old 8B', 'Ranker', 'Undated']);
    assert.deepEqual(names({ contextWindow: [0, 0] }), ['Audio', 'Vision']);
    assert.deepEqual(names({ contextWindow: [2, 2] }), ['New 8B']);
    assert.deepEqual(names({ contextWindow: [0, 4] }), allNames);
    assert.deepEqual(names({ tokenLimits: [1, 1] }), ['Embedder', 'New 8B', 'Other']);
    assert.deepEqual(names({ tokenLimits: [0, 4] }), allNames);
    assert.deepEqual(names({ precision: 'INT4' }), ['Audio', 'New 8B']);
    assert.deepEqual(names({ precision: '' }), allNames);
    const lastParameterIndex = PARAMETER_BUCKETS.length - 1;
    assert.deepEqual(names({ parameters: [0, lastParameterIndex] }), ['Audio', 'Embedder', 'New 8B', 'Old 8B', 'Other', 'Ranker', 'Undated', 'Vision']);
    assert.deepEqual(names({ parameters: [0, 1] }), ['Audio', 'Embedder', 'New 8B', 'Ranker', 'Undated']);
    assert.deepEqual(names({ parameters: [1, 2] }), ['New 8B', 'Old 8B']);
    assert.deepEqual(names({ parameters: [2, 2] }), ['Old 8B']);
    assert.deepEqual(names({ parameters: [2, 4] }), ['Old 8B', 'Other']);
    assert.deepEqual(names({ parameters: [4, 4] }), ['Other']);
    assert.deepEqual(filterCatalogModels(models, { task: 'text-generation', publisher: 'a', search: '8b a/' }).map(model => model.name), ['New 8B', 'Old 8B']);
    assert.deepEqual(filterCatalogModels(models, { task: 'text-generation', publisher: 'a', sort: 'oldest' }).map(model => model.name), ['Old 8B', 'New 8B', 'Undated']);
    assert.deepEqual(filterCatalogModels(models, { task: 'text-generation', publisher: 'a', sort: 'name' }).map(model => model.name), ['New 8B', 'Old 8B', 'Undated']);
    const newest = filterCatalogModels(models, { sort: 'newest' }).map(model => model.name);
    assert.deepEqual(newest, ['New 8B', 'Audio', 'Embedder', 'Ranker', 'Other', 'Vision', 'Old 8B', 'Undated']);
    assert.deepEqual(filterCatalogModels([...models].reverse(), { sort: 'newest' }).map(model => model.name), newest);
    assert.equal(models[0].name, 'Old 8B');
});

test('DeploymentRequirementsForm excludes autoscaling from Optimizations required summary', () => {
    const html = renderToStaticMarkup(createElement(DeploymentRequirementsForm, {
        mode: 'manual',
        initialValue: {
            objective: 'balanced',
            requiredFeatures: ['autoscaling'],
            forbiddenFeatures: ['pd_disaggregation'],
        },
    }));
    assert.match(html, /Optimizations[\s\S]*1 turned off/);
    assert.doesNotMatch(html, /1 required/);
});

test('publisher facets count filtered models, keep the selected publisher and include custom entries', () => {
    const models = [
        { name: 'Alpha 1', repository: 'acme/alpha-1', family: 'acme', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], contextLength: 8192, maxOutputTokens: 2048, precision: 'BF16', parametersB: 7, releaseDate: '2025-01-01' },
        { name: 'Alpha 2', repository: 'acme/alpha-2', family: 'acme', modelType: 'image-to-text', inputTypes: ['image'], outputTypes: ['text'], contextLength: 32768, maxOutputTokens: 8192, precision: 'INT4', parametersB: 2, releaseDate: '2025-02-01' },
        { name: 'Beta 1', repository: 'beta/beta-1', family: 'beta', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], contextLength: 8192, maxOutputTokens: 2048, precision: 'BF16', parametersB: 7, releaseDate: '2024-01-01' },
        { name: 'Custom', repository: 'team/custom', family: 'team', modelType: 'feature-extraction', inputTypes: ['text'], outputTypes: ['embedding'], precision: 'FP8', parametersB: null, source: 'custom' },
    ];
    const pick = (options, family) => options.find(option => option.value === family);
    const all = publisherFacets(models);
    assert.equal(all.total, 4);
    assert.deepEqual(all.options, [
        { value: 'acme', label: 'Acme', count: 2 },
        { value: 'beta', label: 'Beta', count: 1 },
        { value: 'team', label: 'Team', count: 1 },
    ]);
    const labels = all.options.map(option => option.label);
    assert.deepEqual(labels, [...labels].sort((left, right) => left.localeCompare(right, undefined, { numeric: true })));
    const ignoringPublisher = publisherFacets(models, { publisher: 'beta' }, 'beta');
    assert.equal(ignoringPublisher.total, 4);
    assert.equal(pick(ignoringPublisher.options, 'acme').count, 2);
    assert.equal(pick(ignoringPublisher.options, 'beta').count, 1);
    assert.equal(pick(ignoringPublisher.options, 'team').count, 1);
    const byTask = publisherFacets(models, { task: 'text-generation' });
    assert.equal(byTask.total, 2);
    assert.deepEqual(byTask.options, [
        { value: 'acme', label: 'Acme', count: 1 },
        { value: 'beta', label: 'Beta', count: 1 },
    ]);
    assert.equal(pick(byTask.options, 'team'), undefined);
    const bySearch = publisherFacets(models, { search: 'custom' });
    assert.equal(bySearch.total, 1);
    assert.deepEqual(bySearch.options, [{ value: 'team', label: 'Team', count: 1 }]);
    const byInput = publisherFacets(models, { inputTypes: ['image'] });
    assert.equal(byInput.total, 1);
    assert.deepEqual(byInput.options, [{ value: 'acme', label: 'Acme', count: 1 }]);
    const byPrecision = publisherFacets(models, { precision: ['Int4'] });
    assert.equal(byPrecision.total, 1);
    assert.deepEqual(byPrecision.options, [{ value: 'acme', label: 'Acme', count: 1 }]);
    const withSelectedZero = publisherFacets(models, { task: 'feature-extraction' }, 'beta');
    assert.equal(withSelectedZero.total, 1);
    assert.deepEqual(withSelectedZero.options, [
        { value: 'beta', label: 'Beta', count: 0 },
        { value: 'team', label: 'Team', count: 1 },
    ]);
    const custom = { name: 'Widget', repository: 'acme-labs/widget', family: 'acme-labs', modelType: 'text-generation', inputTypes: ['text'], outputTypes: ['text'], source: 'custom' };
    const full = publisherFacets([...MODELS, custom]);
    assert.equal(full.total, MODELS.length + 1);
    assert.deepEqual(pick(full.options, 'acme-labs'), { value: 'acme-labs', label: 'Acme Labs', count: 1 });
    assert.equal(pick(full.options, 'Qwen').count, MODELS.filter(model => model.family === 'Qwen').length);
});

test('catalog filter buckets use half-open boundaries', () => {
    assert.equal(PARAMETER_BUCKETS[0].label, '<1B');
    assert.equal(PARAMETER_BUCKETS.at(-1).label, '>500B');
    const parameterCases = [[0.99, 0], [1, 1], [7.99, 1], [8, 2], [31.99, 2], [32, 3], [69.99, 3], [70, 4], [199.99, 4], [200, 5], [499.99, 5], [500, 6], [null, -1], [-1, -1]];
    for (const [value, expected] of parameterCases) {
        assert.equal(bucketIndexForValue(PARAMETER_BUCKETS, value), expected, `parameter bucket for ${value}`);
    }
    const contextCases = [[0, 0], [8191.99, 0], [8192, 1], [32767.99, 1], [32768, 2], [131071.99, 2], [131072, 3], [262143.99, 3], [262144, 4], [null, -1]];
    for (const [value, expected] of contextCases) {
        assert.equal(bucketIndexForValue(CONTEXT_BUCKETS, value), expected, `context bucket for ${value}`);
    }
    const tokenCases = [[0, 0], [4095.99, 0], [4096, 1], [16383.99, 1], [16384, 2], [65535.99, 2], [65536, 3], [131071.99, 3], [131072, 4], [null, -1]];
    for (const [value, expected] of tokenCases) {
        assert.equal(bucketIndexForValue(TOKEN_LIMIT_BUCKETS, value), expected, `token limit bucket for ${value}`);
    }
});

test('catalog publisher icons are self-contained branded SVG data URIs', () => {
    for (const model of MODELS) {
        assert.ok(model.publisherIcon.startsWith('data:image/svg+xml;base64,'), model.repository);
        assert.doesNotMatch(model.publisherIcon, /https?:\/\//);
        const svg = Buffer.from(model.publisherIcon.split(',')[1], 'base64').toString('utf8');
        assert.ok(svg.includes('xmlns'), model.repository);
        assert.ok(svg.includes('viewBox'), model.repository);
        assert.ok(svg.includes('width="128"'), model.repository);
        assert.ok(svg.includes('height="128"'), model.repository);
        assert.ok(svg.includes('rx="30"'), model.repository);
    }
    for (const family of new Set(MODELS.map(model => model.family))) {
        assert.ok(Object.prototype.hasOwnProperty.call(PUBLISHER_BRANDS, family), family);
    }
    const hfLogoFamilies = [
        'google', 'facebook', 'baidu', 'RedHatAI', 'sarvamai', 'ATH-MaaS',
        'stepfun-ai', 'IQuestLab', 'PerceptronAI', 'arcee-ai', 'tencent',
        'lightonai', 'PaddlePaddle', 'ibm-granite', 'inclusionAI', 'Kwai-Keye',
        'OpenGVLab', 'internlm', 'LiquidAI', 'YannQi', 'kakaocorp', 'openbmb',
        'mispeech', 'ByteDance-Seed', 'XiaomiMiMo', 'naver-hyperclovax',
        'Skywork', 'fixie-ai',
    ];
    assert.equal(hfLogoFamilies.length, 28);
    const decodedHfLogos = new Set();
    for (const family of hfLogoFamilies) {
        const uri = publisherIconDataUri(family);
        assert.ok(uri.startsWith('data:image/svg+xml;base64,'), family);
        assert.doesNotMatch(uri, /https?:\/\//, family);
        assert.equal(publisherIconDataUri(family.toLowerCase()), uri, `${family} case-insensitive lookup`);
        const svg = Buffer.from(uri.split(',')[1], 'base64').toString('utf8');
        assert.ok(svg.includes('xmlns'), family);
        assert.ok(svg.includes('viewBox="0 0 128 128"'), family);
        assert.ok(svg.includes('width="128"'), family);
        assert.ok(svg.includes('height="128"'), family);
        assert.ok(svg.includes('rx="30"'), family);
        assert.ok(svg.includes('data:image/webp;base64,'), family);
        assert.ok(svg.includes('<svg x="12" y="12" width="104" height="104"'), family);
        assert.ok(svg.includes('<clipPath id="pubAvatar"><rect width="104" height="104" rx="18"/></clipPath>'), family);
        assert.doesNotMatch(svg.replace(/xmlns(?::xlink)?="[^"]*"/g, ''), /https?:\/\//, family);
        decodedHfLogos.add(svg);
    }
    assert.equal(decodedHfLogos.size, hfLogoFamilies.length);
    for (const family of ['FreedomIntelligence', 'acme-labs', 'Ωmega']) {
        const fallback = publisherIconDataUri(family);
        assert.ok(fallback.startsWith('data:image/svg+xml;base64,'), family);
        assert.doesNotMatch(fallback, /https?:\/\//, family);
    }
    const fallback = publisherIconDataUri('acme-labs');
    assert.equal(publisherIconDataUri('acme-labs'), fallback);
    const fallbackSvg = Buffer.from(fallback.split(',')[1], 'base64').toString('utf8');
    assert.match(fallbackSvg, /width="128"/);
    assert.match(fallbackSvg, />AL<\/text>/);
    const freedomSvg = Buffer.from(publisherIconDataUri('FreedomIntelligence').split(',')[1], 'base64').toString('utf8');
    assert.match(freedomSvg, /<text x="64"/);
    assert.doesNotMatch(freedomSvg, /<image\b/);
    const nonAsciiModel = catalogModel({ repository: 'Ωmega/model', modelType: 'text-generation' });
    assert.ok(nonAsciiModel.publisherIcon.startsWith('data:image/svg+xml;base64,'));
    assert.doesNotMatch(nonAsciiModel.publisherIcon, /https?:\/\//);
    const nonAsciiSvg = Buffer.from(nonAsciiModel.publisherIcon.split(',')[1], 'base64').toString('utf8');
    assert.match(nonAsciiSvg, />M<\/text>/);
    assert.ok(Array.from(nonAsciiSvg).every(character => character.codePointAt(0) <= 0x7f));
    assert.equal(publisherIconDataUri('Ωmega'), nonAsciiModel.publisherIcon);
    const fallbackFills = new Set();
    for (const family of ['FreedomIntelligence', 'acme-labs', 'Ωmega']) {
        const svg = Buffer.from(publisherIconDataUri(family).split(',')[1], 'base64').toString('utf8');
        const rect = svg.match(/<rect width="128" height="128" rx="30" fill="([^"]+)"\/>/);
        assert.ok(rect, family);
        fallbackFills.add(rect[1]);
        assert.doesNotMatch(svg, /prefers-color-scheme|currentColor/, family);
    }
    assert.equal(fallbackFills.size, 1);
    assert.equal([...fallbackFills][0].toUpperCase(), '#64748B');
});

test('catalog formatting helpers follow the pinned display contract', () => {
    const tokenCases = [
        [128000, '125K'], [131072, '128K'], [40960, '40K'], [202752, '198K'], [36864, '36K'],
        [1048576, '1M'], [8192, '8K'], [4096, '4K'], [1024, '1K'], [2048, '2K'], [null, 'Not listed'], [500, '500'],
    ];
    for (const [value, expected] of tokenCases) assert.equal(formatTokenCount(value), expected, `token count ${value}`);
    const parameterCases = [
        [0.2, '0.2B'], [0.3, '0.3B'], [0.6, '0.6B'], [0.35, '0.35B'],
        [6, '6B'], [70, '70B'], [120, '120B'], [1000, '1T'], [null, 'Not listed'],
    ];
    for (const [value, expected] of parameterCases) assert.equal(formatParameterCount(value), expected, `parameter count ${value}`);
    assert.equal(normalizePrecision('INT4'), 'INT4');
    assert.equal(normalizePrecision('Int4'), 'INT4');
    assert.equal(normalizePrecision(' int4 '), 'INT4');
    assert.equal(normalizePrecision(''), '');
    assert.equal(normalizePrecision(null), '');
});

test('catalog models derive modalities, precision and metadata fallbacks', () => {
    const imageText = catalogModel({ repository: 'acme/vision-fixture', modelType: 'image-text-to-text', contextLength: 12345 });
    assert.deepEqual(imageText.inputTypes, ['text', 'image']);
    assert.deepEqual(imageText.outputTypes, ['text']);
    assert.equal(imageText.parametersB, null);
    assert.equal(imageText.contextLength, 12345);
    assert.equal(imageText.maxOutputTokens, null);
    assert.equal(imageText.publisherName, 'Acme');
    assert.ok(imageText.publisherIcon.startsWith('data:image/svg+xml;base64,'));
    assert.equal(imageText.taskLabel, 'Image + text to text');
    const embedding = catalogModel({ repository: 'acme/embed-fixture', modelType: 'feature-extraction', dtype: 'int4' });
    assert.deepEqual(embedding.inputTypes, ['text']);
    assert.deepEqual(embedding.outputTypes, ['embedding']);
    assert.equal(embedding.precision, 'INT4');
    const anyToAny = catalogModel({ repository: 'acme/any-fixture', modelType: 'any-to-any' });
    assert.deepEqual(anyToAny.inputTypes, ['text', 'image']);
    assert.deepEqual(anyToAny.outputTypes, ['text', 'image']);
    for (const model of MODELS.filter(candidate => candidate.modelType === 'any-to-any')) {
        assert.ok(Array.isArray(model.inputTypes) && model.inputTypes.length > 0, model.repository);
        assert.ok(Array.isArray(model.outputTypes) && model.outputTypes.length > 0, model.repository);
    }
    const builtIn = MODELS.find(model => model.parametersB != null && model.maxOutputTokens != null && model.contextLength != null && model.maxOutputTokens !== model.contextLength);
    assert.ok(builtIn, 'expected a built-in model with output limits distinct from context');
    const customCopy = catalogModel({
        id: 'custom-copy',
        repository: `${builtIn.repository.toUpperCase()}@release`,
        source: 'custom',
        modelType: builtIn.modelType,
        weightGiB: 999,
        contextLength: 4096,
        dtype: 'Int4',
    });
    const taskModalities = TASK_MODALITIES[builtIn.modelType] || {};
    assert.equal(customCopy.parametersB, null);
    assert.deepEqual(customCopy.inputTypes, taskModalities.inputTypes || []);
    assert.deepEqual(customCopy.outputTypes, taskModalities.outputTypes || []);
    assert.equal(customCopy.maxOutputTokens, null);
    assert.equal(customCopy.weightGiB, 999);
    assert.equal(customCopy.sizeGiB, 999);
    assert.equal(customCopy.contextLength, 4096);
    assert.equal(customCopy.precision, 'INT4');
    assert.equal(customCopy.publisherName, builtIn.publisherName);
    assert.equal(customCopy.publisherIcon, builtIn.publisherIcon);
    assert.equal(customCopy.inputTypesExplicit, null);
    assert.equal(customCopy.outputTypesExplicit, null);
    assert.equal(builtIn.inputTypesExplicit, null);
    assert.equal(builtIn.outputTypesExplicit, null);
    const explicitCustom = catalogModel({
        id: 'custom-explicit',
        repository: builtIn.repository,
        source: 'custom',
        modelType: 'image-to-text',
        inputTypes: ['text', 'image'],
        outputTypes: ['text'],
        parametersB: 12.5,
        maxOutputTokens: 2048,
    });
    assert.deepEqual(explicitCustom.inputTypes, ['text', 'image']);
    assert.deepEqual(explicitCustom.outputTypes, ['text']);
    assert.deepEqual(explicitCustom.inputTypesExplicit, ['text', 'image']);
    assert.deepEqual(explicitCustom.outputTypesExplicit, ['text']);
    assert.equal(explicitCustom.parametersB, 12.5);
    assert.equal(explicitCustom.maxOutputTokens, 2048);
    const clearedCustom = catalogModel({
        id: 'custom-cleared',
        repository: builtIn.repository,
        source: 'custom',
        modelType: 'text-generation',
        inputTypes: null,
        outputTypes: null,
        parametersB: null,
        maxOutputTokens: null,
    });
    assert.equal(clearedCustom.parametersB, null);
    assert.equal(clearedCustom.maxOutputTokens, null);
    assert.deepEqual(clearedCustom.inputTypes, TASK_MODALITIES['text-generation'].inputTypes);
    assert.deepEqual(clearedCustom.outputTypes, TASK_MODALITIES['text-generation'].outputTypes);
    assert.equal(clearedCustom.inputTypesExplicit, null);
    assert.equal(clearedCustom.outputTypesExplicit, null);
    const explicitOutput = catalogModel({ repository: 'acme/explicit-output', modelType: 'text-generation', contextLength: 4096, maxOutputTokens: 512 });
    assert.equal(explicitOutput.maxOutputTokens, 512);
    const noContext = catalogModel({ repository: 'acme/no-context', modelType: 'text-generation' });
    assert.equal(noContext.maxOutputTokens, null);
    const generativeOutputs = new Set(['text', 'image', 'audio', 'video']);
    for (const model of MODELS) {
        if (model.maxOutputTokens == null) continue;
        assert.ok((model.outputTypes || []).some(type => generativeOutputs.has(type)), `${model.repository} must have a generative output type`);
        if (model.contextLength != null) assert.ok(model.maxOutputTokens <= model.contextLength, `${model.repository} maxOutputTokens exceeds contextLength`);
    }
    for (const model of MODELS.filter(model => ['feature-extraction', 'text-ranking'].includes(model.modelType))) {
        assert.equal(model.maxOutputTokens, null, model.repository);
    }
});

test('publisher filter renders accessible trigger and count badges in a custom dropdown', () => {
    const options = [
        { value: 'Qwen', label: 'Qwen', count: 17 },
        { value: 'Meta', label: 'Meta', count: 1 },
        { value: 'Zero', label: 'Zero', count: 0 },
    ];
    const closed = renderToStaticMarkup(createElement(PublisherFilter, { value: '', onChange() {}, options }));
    const trigger = closed.match(/<button[^>]*aria-label="Filter by publisher"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(trigger, /aria-haspopup="listbox"/);
    assert.match(trigger, /aria-expanded="false"/);
    assert.match(trigger, /\bw-full\b/);
    assert.match(trigger, /\bmin-w-0\b/);
    assert.match(trigger, /publishers/);
    assert.match(closed, /class="[^"]*\bmin-w-0\b[^"]*\bw-48\b[^"]*\bshrink\b"/);
    assert.doesNotMatch(closed, /role="listbox"/);
    assert.doesNotMatch(closed, /\bw-64\b|\bflex-1\b/);

    const open = renderToStaticMarkup(createElement(PublisherFilter, { value: '', onChange() {}, options, defaultOpen: true }));
    assert.match(open, /role="listbox"/);
    assert.match(open, /aria-expanded="true"/);
    const optionRows = [...open.matchAll(/<button[^>]*role="option"[^>]*>([\s\S]*?)<\/button>/g)];
    assert.equal(optionRows.length, options.length + 1);
    assert.match(optionRows[0][0], /aria-selected="true"/);
    assert.match(optionRows[0][1], />publishers</);
    assert.doesNotMatch(optionRows[0][1], /\bml-auto\b/);
    assert.match(optionRows[1][0], /aria-selected="false"/);
    assert.match(optionRows[1][1], />Qwen</);
    const badges = optionRows.slice(1).map(row => row[1].match(/<span[^>]*class="[^"]*\bml-auto\b[^"]*\brounded-[^"]*"[^>]*>(\d+)<\/span>/));
    assert.deepEqual(badges.map(match => match?.[1]), options.map(option => String(option.count)));
    assert.doesNotMatch(open, /\(\d+ models?\)/);

    const selected = renderToStaticMarkup(createElement(PublisherFilter, { value: 'Zero', onChange() {}, options, defaultOpen: true }));
    const selectedTrigger = selected.match(/<button[^>]*aria-label="Filter by publisher"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(selectedTrigger, />Zero</);
    const selectedOption = [...selected.matchAll(/<button[^>]*role="option"[^>]*>([\s\S]*?)<\/button>/g)].find(row => />Zero</.test(row[1]));
    assert.match(selectedOption?.[0] || '', /aria-selected="true"/);
    assert.match(selectedOption?.[1] || '', />0</);
});

test('catalog picker filters by task and search without category tabs', () => {
    const models = [
        catalogModel({ repository: 'acme/alpha-text', name: 'Alpha Text', modelType: 'text-generation' }),
        catalogModel({ repository: 'acme/beta-vision', name: 'Beta Vision', modelType: 'image-text-to-text' }),
        catalogModel({ repository: 'acme/alpha-vision', name: 'Alpha Vision', modelType: 'image-text-to-text' }),
        catalogModel({ repository: 'acme/alpha-embed', name: 'Alpha Embed', modelType: 'feature-extraction' }),
    ];
    const render = (props = {}) => renderToStaticMarkup(createElement(ModelPickerContent, {
        models,
        search: '',
        task: '',
        onSearchChange() {},
        onTaskChange() {},
        onSelect() {},
        ...props,
    }));
    const all = render();
    assert.doesNotMatch(all, /role="tablist"|role="tab"/);
    const select = all.match(/<select[^>]*aria-label="Filter by task"[^>]*>[\s\S]*?<\/select>/)?.[0] || '';
    assert.notEqual(select, '');
    const expectedTasks = [...new Set(models.map(model => model.modelType))]
        .sort((left, right) => taskLabel(left).localeCompare(taskLabel(right)));
    assert.deepEqual(
        [...select.matchAll(/<option value="([^"]*)"[^>]*>([^<]*)<\/option>/g)].map(match => [match[1], match[2]]),
        [['', 'tasks'], ...expectedTasks.map(type => [type, taskLabel(type)])],
    );
    assert.match(all, /4 models/);
    const combined = render({ search: 'alpha', task: 'image-text-to-text' });
    assert.match(combined, />Alpha Vision<\/h2>/);
    assert.doesNotMatch(combined, />Alpha Text<\/h2>/);
    assert.doesNotMatch(combined, />Alpha Embed<\/h2>/);
    assert.doesNotMatch(combined, />Beta Vision<\/h2>/);
    assert.match(combined, /1 models/);
    const taskAndSearch = render({ search: 'zeta', task: 'image-text-to-text' });
    assert.match(taskAndSearch, /No models found for Image \+ text to text and/);
    assert.match(taskAndSearch, /zeta/);
    const searchOnly = render({ search: 'zeta' });
    assert.match(searchOnly, /No models found matching/);
    assert.match(searchOnly, /zeta/);
    const noFilters = render({ models: [] });
    assert.match(noFilters, />No models found\.<\/p>/);
    assert.match(render({ models: [], search: '   ' }), />No models found\.<\/p>/);
});

test('all filters panel renders controlled facet controls and parameter sliders', () => {
    const html = renderToStaticMarkup(createElement(AllFiltersPanel, {
        value: { inputTypes: ['text', 'image'], outputTypes: ['text'], contextWindow: [1, 3], tokenLimits: [0, 4], precision: 'INT4', parameters: [1, 4] },
        onChange() {},
        models: [{ dtype: 'Int4' }, { dtype: 'BF16' }, { precision: 'FP8', dtype: 'INT4' }],
        sort: 'newest',
        onSortChange() {},
        onClearAll() {},
        resultCount: 7,
    }));
    for (const title of ['Input type', 'Output type', 'Context window', 'Token limits', 'Precision', 'Parameters', 'Sort']) {
        assert.match(html, new RegExp(`<legend[^>]*>${title}</legend>`));
    }
    assert.doesNotMatch(html, /<input[^>]*type="checkbox"/);
    const inputTrigger = html.match(/<button[^>]*aria-label="Input type"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    const outputTrigger = html.match(/<button[^>]*aria-label="Output type"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(inputTrigger, /data-variant="field"/);
    assert.match(inputTrigger, /data-has-selection="true"/);
    assert.match(inputTrigger, /title="Input type: Text, Image"/);
    assert.match(inputTrigger, />Text</);
    assert.match(inputTrigger, />\+1</);
    assert.match(outputTrigger, /data-variant="field"/);
    assert.match(outputTrigger, /data-has-selection="true"/);
    assert.match(outputTrigger, /title="Output type: Text"/);
    assert.match(outputTrigger, />Text</);
    const precisionSelect = html.match(/<select[^>]*aria-label="Filter by precision"[^>]*>[\s\S]*?<\/select>/)?.[0] || '';
    assert.notEqual(precisionSelect, '');
    assert.match(precisionSelect, /<option value=""[^>]*>All precisions<\/option>/);
    for (const precision of ['BF16', 'INT4', 'FP8']) {
        assert.match(precisionSelect, new RegExp(`<option value="${precision}"`));
    }
    assert.match(precisionSelect, /<option value="INT4" selected="">INT4<\/option>/);
    const rangeInputs = [...html.matchAll(/<input[^>]*type="range"[^>]*>/g)].map(match => match[0]);
    assert.equal(rangeInputs.length, 6);
    for (const [label, value, valueText] of [
        ['Minimum parameters', '1', '1–8B'],
        ['Maximum parameters', '4', '70–200B'],
        ['Minimum context window', '1', '8K–32K'],
        ['Maximum context window', '3', '128K–256K'],
        ['Minimum token limits', '0', '<4K'],
        ['Maximum token limits', '4', '≥128K'],
    ]) {
        const input = rangeInputs.find(range => range.includes(`aria-label="${label}"`)) || '';
        assert.notEqual(input, '', label);
        assert.match(input, new RegExp(`value="${value}"`), label);
        assert.match(input, new RegExp(`aria-valuetext="${valueText.replace('<', '(?:<|&lt;)')}"`), label);
    }
    assert.doesNotMatch(html, /8K–32K – 128K–256K/);
    assert.match(html, /&lt;1B/);
    assert.match(html, /&gt;500B/);
    assert.doesNotMatch(html, /flex flex-wrap gap-x-3 gap-y-1/);
    const parameterPanel = html.match(/<fieldset[^>]*><legend[^>]*>Parameters<\/legend>[\s\S]*?<\/fieldset>/)?.[0] || '';
    assert.notEqual(parameterPanel, '');
    assert.doesNotMatch(parameterPanel, /flex-wrap/);
    const escapeHtml = value => value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const tickDots = [...parameterPanel.matchAll(/<span class="([^"]*\bh-1 w-1\b[^"]*)" style="left:([^"]*)"/g)]
        .map(match => ({ className: match[1], left: match[2] }));
    assert.equal(tickDots.length, PARAMETER_BUCKETS.length);
    const tickLabels = [...parameterPanel.matchAll(/<span class="([^"]*whitespace-nowrap[^"]*)" style="left:([^"]*)">([^<]*)<\/span>/g)]
        .map(match => ({ className: match[1], left: match[2], text: match[3] }));
    assert.equal(tickLabels.length, PARAMETER_BUCKETS.length);
    assert.deepEqual(tickLabels.map(label => label.text), PARAMETER_BUCKETS.map(bucket => escapeHtml(bucket.tick)));
    assert.deepEqual(tickLabels.map(label => label.text), ['&lt;1B', '1B', '8B', '32B', '70B', '200B', '&gt;500B']);
    assert.deepEqual(tickLabels.map(label => label.left), tickDots.map(dot => dot.left));
    assert.ok(tickDots.some(dot => dot.left === '0%'));
    assert.ok(tickDots.some(dot => dot.left === '100%'));
    assert.ok(tickLabels.some(label => label.left === '0%'));
    assert.ok(tickLabels.some(label => label.left === '100%'));
    assert.equal(tickDots.filter(dot => dot.className.includes('bg-[var(--brand-accent)]')).length, 4);
    assert.ok(tickLabels[0].className.includes('text-theme-muted'));
    assert.ok(tickLabels[1].className.includes('text-theme-text'));
    assert.ok(tickLabels[6].className.includes('text-theme-muted'));
    assert.match(parameterPanel, /absolute inset-x-2 top-1\/2 h-1\.5/);
    assert.match(parameterPanel, /class="relative mx-2 h-1"/);
    assert.match(parameterPanel, /class="relative mx-2 mt-0\.5 h-3/);
    const trackPosition = parameterPanel.indexOf('inset-x-2 top-1/2');
    const dotsPosition = parameterPanel.indexOf('relative mx-2 h-1');
    const labelsPosition = parameterPanel.indexOf('relative mx-2 mt-0.5');
    assert.ok(trackPosition < dotsPosition && dotsPosition < labelsPosition);
    assert.doesNotMatch(parameterPanel, /class="text-xs text-theme-text"/);
    for (const [title, expectedTicks] of [
        ['Context window', ['&lt;8K', '8K', '32K', '128K', '≥256K']],
        ['Token limits', ['&lt;4K', '4K', '16K', '64K', '≥128K']],
    ]) {
        const panel = html.match(new RegExp(`<fieldset[^>]*><legend[^>]*>${title}</legend>[\\s\\S]*?</fieldset>`))?.[0] || '';
        assert.notEqual(panel, '', title);
        const ticks = [...panel.matchAll(/<span class="([^"]*whitespace-nowrap[^"]*)" style="left:([^"]*)">([^<]*)<\/span>/g)]
            .map(match => match[3]);
        assert.deepEqual(ticks, expectedTicks, title);
    }
    assert.match(html, /aria-label="Sort models"/);
    assert.match(html, /Release date: newest first/);
    assert.match(html, /Release date: oldest first/);
    assert.match(html, /Name: A–Z/);
    assert.match(html, />Clear all<\/button>/);
    assert.match(html, /role="status"[^>]*>7 models</);
});

test('all filters panel defaults to unfiltered multi-selects and full bucket ranges', () => {
    const html = renderToStaticMarkup(createElement(AllFiltersPanel, {
        value: {
            inputTypes: [],
            outputTypes: [],
            contextWindow: [0, CONTEXT_BUCKETS.length - 1],
            tokenLimits: [0, TOKEN_LIMIT_BUCKETS.length - 1],
            precision: '',
            parameters: [0, PARAMETER_BUCKETS.length - 1],
        },
        onChange() {},
        sort: 'newest',
        onSortChange() {},
        onClearAll() {},
        resultCount: 0,
    }));
    const inputTrigger = html.match(/<button[^>]*aria-label="Input type"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    const outputTrigger = html.match(/<button[^>]*aria-label="Output type"[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    assert.match(inputTrigger, /data-has-selection="false"/);
    assert.match(inputTrigger, />All input types</);
    assert.match(outputTrigger, /data-has-selection="false"/);
    assert.match(outputTrigger, />All output types</);
    assert.match(html, /<option value=""[^>]*>All precisions<\/option>/);
    assert.match(html, /No precision values listed\./);
    const rangeInputs = [...html.matchAll(/<input[^>]*type="range"[^>]*>/g)].map(match => match[0]);
    assert.equal(rangeInputs.length, 6);
    for (const [label, value] of [
        ['Minimum parameters', '0'],
        ['Maximum parameters', String(PARAMETER_BUCKETS.length - 1)],
        ['Minimum context window', '0'],
        ['Maximum context window', String(CONTEXT_BUCKETS.length - 1)],
        ['Minimum token limits', '0'],
        ['Maximum token limits', String(TOKEN_LIMIT_BUCKETS.length - 1)],
    ]) {
        const input = rangeInputs.find(range => range.includes(`aria-label="${label}"`)) || '';
        assert.notEqual(input, '', label);
        assert.match(input, new RegExp(`value="${value}"`), label);
    }
});

test('model editor initializes and serializes capability fields', () => {
    const added = editorValues(null);
    assert.equal(added.name, '');
    assert.equal(added.repository, '');
    assert.equal(added.revision, 'main');
    assert.equal(added.modelType, 'text-generation');
    assert.equal(added.dtype, 'BF16');
    assert.deepEqual(added.inputTypes, []);
    assert.deepEqual(added.outputTypes, []);
    assert.equal(added.maxOutputTokens, '');
    assert.equal(added.parametersB, '');
    assert.equal(added.weightGiB, '');
    assert.equal(added.contextLength, '');

    const builtIn = MODELS.find(model => model.inputTypes?.length && model.outputTypes?.length && model.parametersB != null && model.maxOutputTokens != null);
    assert.ok(builtIn, 'expected a built-in model with capability metadata');
    const copy = editorValues(builtIn);
    assert.equal(copy.name, `${builtIn.name} (custom)`);
    assert.deepEqual(copy.inputTypes, builtIn.inputTypes);
    assert.deepEqual(copy.outputTypes, builtIn.outputTypes);
    assert.equal(copy.maxOutputTokens, builtIn.maxOutputTokens);
    assert.equal(copy.parametersB, builtIn.parametersB);
    assert.equal(copy.weightGiB, builtIn.weightGiB);
    assert.equal(copy.contextLength, builtIn.contextLength);

    const customModel = catalogModel({
        id: 'custom-edit', name: 'Custom', repository: 'team/custom', source: 'custom', modelType: 'image-to-text',
        dtype: 'BF16', weightGiB: 4, contextLength: 4096, inputTypes: ['image'], outputTypes: ['text'],
        maxOutputTokens: 512, parametersB: 3,
    });
    const edit = editorValues(customModel);
    assert.equal(edit.name, 'Custom');
    assert.deepEqual(edit.inputTypes, ['image']);
    assert.deepEqual(edit.outputTypes, ['text']);
    assert.equal(edit.maxOutputTokens, 512);
    assert.equal(edit.parametersB, 3);
    const payload = editorPayload({
        ...edit, inputTypes: ['text', 'image'], outputTypes: ['text'], maxOutputTokens: '2048', parametersB: '7.5',
        servingDefaults: { toolCalling: false },
    });
    assert.deepEqual(payload, {
        name: 'Custom', repository: 'team/custom', revision: 'main', modelType: 'image-to-text', dtype: 'BF16',
        weightGiB: 4, contextLength: 4096, inputTypes: ['text', 'image'], outputTypes: ['text'],
        maxOutputTokens: 2048, parametersB: 7.5, servingDefaults: { toolCalling: false },
    });

    const derivedModel = catalogModel({
        id: 'custom-derived', name: 'Derived', repository: 'team/derived', source: 'custom', modelType: 'text-generation',
        inputTypes: null, outputTypes: null,
    });
    const derivedEdit = editorValues(derivedModel);
    assert.deepEqual(derivedEdit.inputTypes, []);
    assert.deepEqual(derivedEdit.outputTypes, []);
    const derivedPayload = editorPayload({ ...derivedEdit, servingDefaults: {} });
    assert.equal(derivedPayload.inputTypes, null);
    assert.equal(derivedPayload.outputTypes, null);
    const changedTypePayload = editorPayload({ ...derivedEdit, modelType: 'image-text-to-text', servingDefaults: {} });
    assert.equal(changedTypePayload.inputTypes, null);
    assert.equal(changedTypePayload.outputTypes, null);

    const empty = editorPayload({ ...added, name: 'Blank', repository: 'team/blank', servingDefaults: {} });
    assert.equal(empty.inputTypes, null);
    assert.equal(empty.outputTypes, null);
    assert.equal(empty.maxOutputTokens, null);
    assert.equal(empty.parametersB, null);
    assert.equal(empty.weightGiB, null);
    assert.equal(empty.contextLength, null);
    assert.equal(empty.revision, 'main');
    assert.equal(empty.modelType, 'text-generation');
    assert.equal(empty.dtype, 'BF16');
    assert.deepEqual(empty.servingDefaults, {});
});
