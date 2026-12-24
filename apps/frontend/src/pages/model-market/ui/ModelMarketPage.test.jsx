import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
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
import CatalogModelEditor, { editorPayload, editorValues } from './CatalogModelEditor.jsx';
import { ModelPickerContent } from '../../model-cache/ui/ModelCache/ModelMarketPickerModal.jsx';
import { ModelCachePage } from '../../model-cache/ui/ModelCache/ModelCachePage.jsx';
import {
    matchesModelCacheModel,
    modelCacheActionKind,
    modelCacheAvailability,
    modelCacheCardState,
    modelCacheStatusTone,
    modelCacheSyncEntry,
    orderCachedFirst,
    resolveModelCacheVolume,
} from '../../model-cache/ui/ModelCache/modelCachePresentation.js';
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
    assert.match(cardInner, /class="flex items-start gap-3 pr-12"/);
    assert.match(cardInner, /<span class="mt-auto flex items-center gap-2 pt-3 justify-end"><span class="[^"]*bg-slate-200\/70[^"]*">Built-in<\/span><\/span>$/);
    const actions = builtInView.slice(cardButtonEnd + '</button>'.length);
    assert.match(actions, /^<div class="absolute right-3 top-4 z-10 flex flex-col items-center gap-0">/);
    const actionButton = actions.match(/<button[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    const actionButtonTag = actionButton.match(/^<button[^>]*>/)?.[0] || '';
    assert.match(actionButtonTag, /\bmt-0\.5\b/);
    assert.match(actionButtonTag, /\bh-8\b/);
    assert.match(actionButtonTag, /\bw-8\b/);
    assert.match(actionButton, /type="button"/);
    assert.match(actionButton, /aria-label="Copy &amp; customize"/);
    assert.match(actionButton, /title="Copy &amp; customize"/);
    assert.doesNotMatch(actionButton, /\babsolute\b/);
    assert.match(actionButton, /<svg/);
    assert.doesNotMatch(actionButton.replace(/aria-label="[^"]*"|title="[^"]*"/g, ''), /Copy/);

    const customModel = catalogModel({ id: 'custom-card', repository: 'team/custom', modelType: 'text-generation', source: 'custom' });
    const customView = renderToStaticMarkup(createElement(ModelCard, { model: customModel, onSelect() {}, onEdit() {} }));
    assert.match(customView, /<span class="[^"]*bg-slate-200\/70[^"]*">Custom<\/span>/);
    const customAction = customView.slice(customView.indexOf('</button>') + '</button>'.length).match(/<button[^>]*>[\s\S]*?<\/button>/)?.[0] || '';
    const customActionTag = customAction.match(/^<button[^>]*>/)?.[0] || '';
    assert.match(customActionTag, /\bmt-0\.5\b/);
    assert.match(customActionTag, /\bh-8\b/);
    assert.match(customActionTag, /\bw-8\b/);
    assert.match(customAction, /aria-label="Edit defaults"/);
    assert.match(customAction, /title="Edit defaults"/);
    assert.match(customAction, /<svg/);
    assert.doesNotMatch(customAction.replace(/aria-label="[^"]*"|title="[^"]*"/g, ''), /Edit defaults/);

    const readOnlyView = renderToStaticMarkup(createElement(ModelCard, { model: builtIn, onSelect() {} }));
    assert.equal((readOnlyView.match(/<button\b/g) || []).length, 1);
    assert.match(readOnlyView, /class="flex items-start gap-3"/);
    assert.doesNotMatch(readOnlyView, /\bpr-12\b/);
    assert.match(readOnlyView, />Built-in<\/span>/);
});

test('model cards keep download and edit actions as siblings with matching header padding', () => {
    const model = catalogModel({ id: 'fixture', name: 'Fixture Model', repository: 'acme/fixture', modelType: 'text-generation' });
    const both = renderToStaticMarkup(createElement(ModelCard, {
        model, onSelect() {}, onEdit() {}, action: { kind: 'download', onClick() {} },
    }));
    assert.equal((both.match(/<button\b/g) || []).length, 3);
    const cardButtonStart = both.indexOf('<button');
    const cardButtonEnd = both.indexOf('</button>');
    const cardInner = both.slice(both.indexOf('>', cardButtonStart) + 1, cardButtonEnd);
    assert.doesNotMatch(cardInner, /<button\b/);
    assert.match(cardInner, /class="flex items-start gap-3 pr-12"/);
    const actions = both.slice(cardButtonEnd + '</button>'.length);
    assert.match(actions, /^<div class="absolute right-3 top-4 z-10 flex flex-col items-center gap-0">/);
    const buttons = [...actions.matchAll(/<button[^>]*>[\s\S]*?<\/button>/g)].map(match => match[0]);
    assert.equal(buttons.length, 2);
    const editButtonTag = buttons[0].match(/^<button[^>]*>/)?.[0] || '';
    assert.match(editButtonTag, /\bmt-0\.5\b/);
    assert.match(editButtonTag, /\bh-8\b/);
    assert.match(editButtonTag, /\bw-8\b/);
    const downloadButtonTag = buttons[1].match(/^<button[^>]*>/)?.[0] || '';
    assert.match(downloadButtonTag, /\bh-8\b/);
    assert.match(downloadButtonTag, /\bw-8\b/);
    assert.doesNotMatch(downloadButtonTag, /\bmt-0\.5\b/);
    assert.match(buttons[0], /^<button[^>]*aria-label="Copy &amp; customize"[^>]*>/);
    assert.match(buttons[0], /title="Copy &amp; customize"/);
    assert.match(buttons[0], /<svg/);
    assert.match(buttons[1], /aria-label="Download Fixture Model"/);
    assert.match(buttons[1], /title="Download Fixture Model"/);
    assert.match(buttons[1], /<svg/);
    for (const button of buttons) assert.doesNotMatch(button, /\babsolute\b/);
    assert.doesNotMatch(actions, /model-card-action-hint/);

    const downloadOnly = renderToStaticMarkup(createElement(ModelCard, {
        model, onSelect() {}, action: { kind: 'download', onClick() {} },
    }));
    assert.equal((downloadOnly.match(/<button\b/g) || []).length, 2);
    assert.match(downloadOnly, /class="flex items-start gap-3 pr-12"/);
    const downloadActions = downloadOnly.slice(downloadOnly.indexOf('</button>') + '</button>'.length);
    assert.match(downloadActions, /^<div class="absolute right-3 top-4 z-10 flex flex-col items-center gap-0">/);
    const downloadOnlyTag = downloadActions.match(/<button[^>]*>/)?.[0] || '';
    assert.match(downloadOnlyTag, /\bh-8\b/);
    assert.match(downloadOnlyTag, /\bw-8\b/);
    assert.doesNotMatch(downloadOnlyTag, /\bmt-0\.5\b/);
    assert.match(downloadActions, /aria-label="Download Fixture Model"/);
    assert.doesNotMatch(downloadActions, /aria-label="Copy &amp; customize"/);
    assert.doesNotMatch(downloadActions, /model-card-action-hint/);
});

test('model cards render a Sync action for entries pending node sync', () => {
    const model = catalogModel({ id: 'fixture', name: 'Fixture Model', repository: 'acme/fixture', modelType: 'text-generation' });
    const html = renderToStaticMarkup(createElement(ModelCard, {
        model, onSelect() {}, onEdit: undefined, action: { kind: 'sync', onClick() {} },
        cacheStatus: 'syncPending', cacheDisabled: true, cacheLabel: 'Needs sync to new nodes',
    }));
    assert.equal((html.match(/<button\b/g) || []).length, 2);
    const cardStart = html.indexOf('<button');
    const cardEnd = html.indexOf('</button>');
    const cardInner = html.slice(html.indexOf('>', cardStart) + 1, cardEnd);
    assert.doesNotMatch(cardInner, /<button\b/);
    assert.match(cardInner, /class="flex items-start gap-3 pr-12"/);
    assert.match(cardInner, /<span class="mt-auto flex items-center gap-2 pt-3 justify-between">/);
    assert.match(cardInner, /<span class="[^"]*min-w-0[^"]*"><span class="min-w-0 truncate">Needs sync to new nodes<\/span><\/span>/);
    assert.ok(cardInner.indexOf('>Needs sync to new nodes<') < cardInner.indexOf('>Built-in<'));
    const cardButton = html.match(/<button[^>]*>/)?.[0] || '';
    assert.match(cardButton, /aria-disabled="true"/);
    assert.match(cardButton, /title="Needs sync to new nodes"/);
    const actions = html.slice(cardEnd + '</button>'.length);
    assert.match(actions, /^<div class="absolute right-3 top-4 z-10 flex flex-col items-center gap-0">/);
    const buttons = [...actions.matchAll(/<button[^>]*>[\s\S]*?<\/button>/g)].map(match => match[0]);
    assert.equal(buttons.length, 1);
    const syncButtonTag = buttons[0].match(/^<button[^>]*>/)?.[0] || '';
    assert.match(syncButtonTag, /\bh-8\b/);
    assert.match(syncButtonTag, /\bw-8\b/);
    assert.doesNotMatch(syncButtonTag, /\bmt-0\.5\b/);
    assert.match(buttons[0], /aria-label="Sync Fixture Model"/);
    assert.match(buttons[0], /title="Sync Fixture Model"/);
    assert.match(buttons[0], /<svg/);
    assert.doesNotMatch(actions, /Model-card-action-hint|model-card-action-hint|Download/);
    assert.doesNotMatch(buttons[0], /aria-disabled="true"|\bdisabled=""/);
});

test('model cards expose cache state without disabling the sibling download action', () => {
    const model = catalogModel({ id: 'fixture', name: 'Fixture Model', repository: 'acme/fixture', modelType: 'text-generation' });
    const missing = renderToStaticMarkup(createElement(ModelCard, {
        model, onSelect() {}, action: { kind: 'download', onClick() {} },
        cacheStatus: 'missing', cacheDisabled: true, cacheLabel: 'Not in model cache',
    }));
    const missingSelect = missing.match(/<button[^>]*>/)?.[0] || '';
    assert.match(missingSelect, /aria-disabled="true"/);
    assert.match(missingSelect, /title="Not in model cache"/);
    assert.doesNotMatch(missingSelect, /\bdisabled=""/);
    assert.match(missingSelect, /aria-disabled:cursor-not-allowed/);
    assert.match(missing, /<span class="mt-auto flex items-center gap-2 pt-3 justify-between">/);
    const missingStatus = missing.match(/<span class="([^"]*)"><span class="min-w-0 truncate">Not in model cache<\/span><\/span>/);
    assert.ok(missingStatus);
    assert.match(missingStatus[1], /bg-slate-200\/70/);
    assert.match(missingStatus[1], /\bmin-w-0\b/);
    const missingBuiltIn = missing.indexOf('>Built-in<');
    assert.ok(missing.indexOf('>Not in model cache<') < missingBuiltIn);
    const download = [...missing.matchAll(/<button[^>]*>[\s\S]*?<\/button>/g)]
        .map(match => match[0])
        .find(button => button.includes('aria-label="Download Fixture Model"'));
    assert.ok(download);
    assert.doesNotMatch(download.match(/<button[^>]*>/)?.[0] || '', /\bdisabled=""|aria-disabled="true"/);

    const ready = renderToStaticMarkup(createElement(ModelCard, {
        model, onSelect() {}, cacheStatus: 'ready', cacheDisabled: false, cacheLabel: 'In model cache',
    }));
    const readySelect = ready.match(/<button[^>]*>/)?.[0] || '';
    assert.doesNotMatch(readySelect, /aria-disabled="true"/);
    assert.doesNotMatch(readySelect, /title="In model cache"/);
    assert.match(ready, /<span class="mt-auto flex items-center gap-2 pt-3 justify-between">/);
    const readyStatus = ready.match(/<span class="([^"]*)"><span class="min-w-0 truncate">In model cache<\/span><\/span>/);
    assert.ok(readyStatus);
    assert.match(readyStatus[1], /bg-emerald-500\/10/);
    assert.match(readyStatus[1], /\bmin-w-0\b/);
    assert.ok(ready.indexOf('>In model cache<') < ready.indexOf('>Built-in<'));

    const unchecked = renderToStaticMarkup(createElement(ModelCard, { model, onSelect() {}, cacheStatus: undefined }));
    assert.doesNotMatch(unchecked, /Not in model cache|In model cache|Checking model cache/);
    assert.equal((unchecked.match(/<button\b/g) || []).length, 1);
    assert.match(unchecked, /<span class="mt-auto flex items-center gap-2 pt-3 justify-end">/);
});

test('model card cache badges use the shared status tone per cache state', () => {
    const model = catalogModel({ id: 'fixture', name: 'Fixture Model', repository: 'acme/fixture', modelType: 'text-generation' });
    const cases = [
        ['ready', 'In model cache', 'bg-emerald-500/10'],
        ['syncPending', 'Needs sync to new nodes', 'bg-amber-500/10'],
        ['downloading', 'Downloading…', 'bg-sky-500/10'],
        ['failed', 'Download failed', 'bg-red-500/10'],
        ['unavailable', 'Model cache unavailable', 'bg-amber-500/10'],
        ['deleting', 'Removing from model cache', 'bg-slate-200/70'],
        ['missing', 'Not in model cache', 'bg-slate-200/70'],
        ['checking', 'Checking model cache…', 'bg-slate-200/70'],
    ];
    for (const [status, label, toneClass] of cases) {
        const html = renderToStaticMarkup(createElement(ModelCard, {
            model, onSelect() {}, cacheStatus: status, cacheLabel: label, cacheDisabled: status !== 'ready',
        }));
        const cardStart = html.indexOf('<button');
        const cardEnd = html.indexOf('</button>');
        const cardInner = html.slice(html.indexOf('>', cardStart) + 1, cardEnd);
        assert.doesNotMatch(cardInner, /<button\b/, status);
        assert.match(cardInner, /class="mt-auto flex items-center gap-2 pt-3 justify-between"/, status);
        const escapedLabel = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const badge = cardInner.match(new RegExp(`<span class="([^"]*)"><span class="min-w-0 truncate">${escapedLabel}</span></span>`));
        assert.ok(badge, `${status} badge`);
        assert.ok(badge[1].includes(toneClass), `${status} tone`);
        assert.match(badge[1], /px-2 py-0\.5 text-\[10px\] font-bold uppercase tracking-wider/, `${status} size`);
        assert.match(badge[1], /\bmin-w-0\b/, `${status} badge shrink`);
        const builtIn = cardInner.match(/<span class="([^"]*)">Built-in<\/span>/);
        assert.ok(builtIn, `${status} source badge`);
        assert.match(builtIn[1], /px-2 py-0\.5 text-\[10px\] font-bold uppercase tracking-wider/, `${status} source badge size`);
        assert.match(builtIn[1], /\bshrink-0\b/, `${status} source badge shrink`);
        assert.ok(cardInner.indexOf(`>${label}<`) < cardInner.indexOf('>Built-in<'), `${status} order`);
    }
});

test('model cache helpers match repositories case-insensitively and require the same revision', () => {
    const model = { repository: 'Qwen/Qwen3-0.6B', revision: 'main' };
    const entry = (overrides = {}) => ({
        source: { kind: 'huggingface', huggingface: { repoId: 'Qwen/Qwen3-0.6B', revision: 'main', ...overrides } },
    });
    assert.equal(matchesModelCacheModel(entry(), model), true);
    assert.equal(matchesModelCacheModel({ source: { kind: 'huggingface', huggingface: { repoId: ' qwen/qwen3-0.6b ' } } }, { repository: ' QWEN/Qwen3-0.6B ' }), true);
    assert.equal(matchesModelCacheModel(entry({ revision: 'release' }), model), false);
    assert.equal(matchesModelCacheModel(entry({ revision: 'release' }), { ...model, revision: 'release' }), true);
    assert.equal(matchesModelCacheModel(entry({ revision: '' }), { ...model, revision: undefined }), true);
    assert.equal(matchesModelCacheModel({ source: { kind: 'model-catalog', modelCatalog: { catalogEntryId: 'qwen' } } }, model), false);
    assert.equal(matchesModelCacheModel({}, model), false);
});

test('model cache availability prioritizes ready entries and reports pending sync', () => {
    const model = { repository: 'Qwen/Qwen3-0.6B', revision: 'main' };
    const entry = (status, extra = {}) => ({
        status,
        source: { kind: 'huggingface', huggingface: { repoId: 'Qwen/Qwen3-0.6B', revision: 'main' } },
        ...extra,
    });
    assert.deepEqual(modelCacheAvailability([], model), { status: 'missing', label: 'Not in model cache' });
    assert.deepEqual(modelCacheAvailability([entry('ready')], model), { status: 'ready', label: 'In model cache' });
    assert.deepEqual(modelCacheAvailability([entry('ready', { pendingSyncNodes: ['node-b'] })], model), { status: 'syncPending', label: 'Needs sync to new nodes' });
    assert.deepEqual(modelCacheAvailability([entry('pending')], model), { status: 'downloading', label: 'Downloading…' });
    assert.deepEqual(modelCacheAvailability([entry('downloading')], model), { status: 'downloading', label: 'Downloading…' });
    assert.deepEqual(modelCacheAvailability([entry('failed')], model), { status: 'failed', label: 'Download failed' });
    assert.deepEqual(modelCacheAvailability([entry('deleting')], model), { status: 'deleting', label: 'Removing from model cache' });
    assert.deepEqual(modelCacheAvailability([entry('ready'), entry('failed')], model), { status: 'ready', label: 'In model cache' });
    assert.deepEqual(modelCacheAvailability([entry('ready', { pendingSyncNodes: ['node-b'] }), entry('failed')], model), { status: 'syncPending', label: 'Needs sync to new nodes' });
    assert.deepEqual(modelCacheAvailability([entry('ready', { pendingSyncNodes: ['node-b'] }), entry('ready')], model), { status: 'ready', label: 'In model cache' });
    assert.deepEqual(modelCacheAvailability([entry('failed'), entry('downloading')], model), { status: 'downloading', label: 'Downloading…' });
    const other = { status: 'ready', source: { kind: 'huggingface', huggingface: { repoId: 'other/model', revision: 'main' } } };
    assert.deepEqual(modelCacheAvailability([other], model), { status: 'missing', label: 'Not in model cache' });
});

test('model cache card state distinguishes checking, unavailable and disabled states', () => {
    const model = { repository: 'Qwen/Qwen3-0.6B', revision: 'main' };
    const target = 'cluster-a\u0000vol-a';
    const readyEntry = { status: 'ready', source: { kind: 'huggingface', huggingface: { repoId: 'Qwen/Qwen3-0.6B', revision: 'main' } } };
    assert.deepEqual(modelCacheCardState({ cacheTarget: '', entriesState: { target: '', status: 'idle', entries: [] }, model }), { status: 'unavailable', label: 'Model cache unavailable', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: '', entriesState: { target: '', status: 'idle', entries: [] }, model, targetLoading: true }), { status: 'checking', label: 'Checking model cache…', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target: 'other', status: 'ready', entries: [readyEntry] }, model }), { status: 'checking', label: 'Checking model cache…', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'loading', entries: [] }, model }), { status: 'checking', label: 'Checking model cache…', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'error', entries: [] }, model }), { status: 'unavailable', label: 'Model cache unavailable', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'ready', entries: [readyEntry] }, model }), { status: 'ready', label: 'In model cache', disabled: false });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'ready', entries: [] }, model }), { status: 'missing', label: 'Not in model cache', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'stale', entries: [readyEntry] }, model }), { status: 'ready', label: 'In model cache', disabled: false });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target, status: 'stale', entries: [] }, model }), { status: 'missing', label: 'Not in model cache', disabled: true });
    assert.deepEqual(modelCacheCardState({ cacheTarget: target, entriesState: { target: 'other', status: 'stale', entries: [readyEntry] }, model }), { status: 'checking', label: 'Checking model cache…', disabled: true });
});

test('model cache volume resolution preserves ready selections and falls back to the first ready volume', () => {
    const volumes = [
        { id: 'pending', status: 'pending' },
        { id: 'ready-a', status: 'ready' },
        { id: 'ready-b', status: 'ready' },
    ];
    assert.equal(resolveModelCacheVolume(volumes, 'ready-b'), 'ready-b');
    assert.equal(resolveModelCacheVolume(volumes, 'pending'), 'ready-a');
    assert.equal(resolveModelCacheVolume(volumes, ''), 'ready-a');
    assert.equal(resolveModelCacheVolume([{ id: 'pending', status: 'pending' }], 'pending'), '');
    assert.equal(resolveModelCacheVolume([], 'ready-a'), '');
    assert.equal(resolveModelCacheVolume(null, 'ready-a'), '');
});

test('model cache status tones and action kinds follow the shared mapping', () => {
    const tones = {
        ready: 'success',
        syncPending: 'warning',
        unavailable: 'warning',
        downloading: 'info',
        failed: 'danger',
        deleting: 'neutral',
        missing: 'neutral',
        checking: 'neutral',
    };
    for (const [status, tone] of Object.entries(tones)) assert.equal(modelCacheStatusTone(status), tone, status);
    assert.equal(modelCacheStatusTone('unknown'), 'neutral');

    assert.equal(modelCacheActionKind('syncPending'), 'sync');
    for (const status of ['checking', 'ready', 'downloading']) assert.equal(modelCacheActionKind(status), null, status);
    for (const status of ['missing', 'failed', 'deleting', 'unavailable']) {
        assert.equal(modelCacheActionKind(status), 'download', status);
    }
    assert.equal(modelCacheActionKind(undefined), 'download');
});

test('modelCacheSyncEntry selects the matching ready entry with pending node sync', () => {
    const model = { repository: 'Qwen/Qwen3-0.6B', revision: 'main' };
    const entry = (overrides = {}) => ({
        id: 'entry-1',
        status: 'ready',
        pendingSyncNodes: ['node-b'],
        source: { kind: 'huggingface', huggingface: { repoId: 'Qwen/Qwen3-0.6B', revision: 'main' } },
        ...overrides,
    });
    const matching = entry();
    assert.equal(modelCacheSyncEntry([matching], model), matching);
    assert.equal(modelCacheSyncEntry([entry({ source: { kind: 'huggingface', huggingface: { repoId: 'other/model', revision: 'main' } } }), matching], model), matching);
    assert.equal(modelCacheSyncEntry([matching, entry({ source: { kind: 'huggingface', huggingface: { repoId: 'Qwen/Qwen3-0.6B', revision: 'release' } } })], model), matching);
    assert.equal(modelCacheSyncEntry([entry({ pendingSyncNodes: [] })], model), null);
    assert.equal(modelCacheSyncEntry([entry({ status: 'failed' })], model), null);
    assert.equal(modelCacheSyncEntry([entry({ status: 'pending' })], model), null);
    assert.equal(modelCacheSyncEntry([entry({ status: 'downloading' })], model), null);
    assert.equal(modelCacheSyncEntry([], model), null);
    assert.equal(modelCacheSyncEntry(null, model), null);
});

test('orderCachedFirst partitions ready models first while preserving order without mutating input', () => {
    const models = [{ id: 'a' }, { id: 'b' }, { id: 'c' }, { id: 'd' }];
    const snapshot = models.map(model => model.id);
    assert.deepEqual(orderCachedFirst(models, model => model.id === 'c' || model.id === 'b').map(model => model.id), ['b', 'c', 'a', 'd']);
    assert.deepEqual(orderCachedFirst(models, model => model.id === 'd').map(model => model.id), ['d', 'a', 'b', 'c']);
    assert.deepEqual(orderCachedFirst(models, () => false).map(model => model.id), snapshot);
    assert.deepEqual(orderCachedFirst(models, () => true).map(model => model.id), snapshot);
    assert.deepEqual(orderCachedFirst([], () => true), []);
    assert.deepEqual(orderCachedFirst(null, () => true), []);
    assert.deepEqual(models.map(model => model.id), snapshot);
});

test('index.css defines a three-iteration action hint that respects reduced motion', () => {
    const cssPath = path.resolve(import.meta.dirname, '../../../app/styles/index.css');
    const css = fs.readFileSync(cssPath, 'utf8');
    const hintBlock = css.match(/\.model-card-action-hint\s*\{[^}]*\}/)?.[0] || '';
    assert.match(hintBlock, /animation:\s*model-card-action-hint\s+[\d.]+s\s+[^;]*\b3;/);
    assert.doesNotMatch(hintBlock, /\binfinite\b/);
    const reducedMotion = css.match(/@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{\s*\.model-card-action-hint\s*\{[^}]*\}\s*\}/)?.[0] || '';
    assert.match(reducedMotion, /animation:\s*none;/);
    assert.match(reducedMotion, /box-shadow:[^;]*var\(--brand-accent\)/);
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
        assert.match(html, /Deployment plan/);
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
        assert.match(html, /Shared input prefix/);
        assert.match(html, /synthetic defaults/);
        assert.doesNotMatch(html, />Unknown</);
        assert.match(html, /No live deployment is changed/);
        assert.match(html, /resource limit constrains the topology/);
        assert.ok(html.indexOf('id="deployment-planner"') < html.indexOf('id="deployment-generate"'));
        assert.match(html, /role="switch"/);
        assert.match(html, /Try Agentic/);
        assert.doesNotMatch(html, /<details[^>]* open[^>]*><summary[^>]*>(?:Resource limit and workload|Request shape|SLA targets|Describe a goal)|aria-label="Requirement steps"|>Continue</);
        const visible = html.replace(/<details[\s\S]*?<\/details>/g, '');
        assert.match(visible, /role="switch"/);
        if (mode === 'agentic') {
            assert.match(visible, /AI provider[\s\S]*User preference/);
        } else {
            assert.doesNotMatch(visible, /<textarea|<select/);
        }
        assert.match(html, /Workload details optional/);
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
    assert.match(publisherTrigger, /\bbg-white\b/);
    assert.match(publisherTrigger, /\bdark:bg-slate-900\b/);
    assert.match(publisherTrigger, /\bhover:bg-white\b/);
    assert.match(publisherTrigger, /\bdark:hover:bg-slate-900\b/);
    assert.doesNotMatch(publisherTrigger, /bg-\[#f3f4f6\]|dark:bg-slate-800|hover:bg-\[#e5e7eb\]|dark:hover:bg-slate-700/);
    assert.match(taskSelect, /\bw-full\b/);
    assert.match(taskSelect, /\bmin-w-0\b/);
    const publisherClass = publisherTrigger.match(/\bclass="([^"]*)"/)?.[1] || '';
    const taskClass = taskSelect.match(/\bclass="([^"]*)"/)?.[1] || '';
    for (const background of ['bg-white', 'dark:bg-slate-900']) {
        assert.match(publisherClass, new RegExp(`(?:^|\\s)${background}(?:\\s|$)`), `publisher ${background}`);
        assert.match(taskClass, new RegExp(`(?:^|\\s)${background}(?:\\s|$)`), `tasks ${background}`);
    }
    assert.match(catalog, />All filters<\/button>/);
    assert.match(catalog, /placeholder="search"/);
    assert.match(catalog, /<option value=""[^>]*>tasks<\/option>/);
    for (const modelType of taskTypes) {
        assert.ok(catalog.includes(`value="${modelType}">${taskLabel(modelType)}</option>`), modelType);
    }
    const toolbarStart = catalog.indexOf('class="flex flex-wrap items-center gap-2"');
    const toolbarEnd = catalog.indexOf('<section', toolbarStart);
    const toolbar = toolbarStart >= 0 && toolbarEnd > toolbarStart ? catalog.slice(toolbarStart, toolbarEnd) : '';
    assert.notEqual(toolbar, '');
    assert.ok(toolbar.includes('flex flex-wrap items-center gap-2'));
    assert.ok(toolbar.includes('flex min-w-0 flex-wrap items-center gap-2'));
    assert.doesNotMatch(toolbar, /flex-nowrap/);
    assert.doesNotMatch(toolbar, /flex min-w-0 flex-1 items-center gap-2/);
    assert.ok(toolbar.includes('ml-auto flex shrink-0 items-center gap-2 whitespace-nowrap'));
    assert.ok(toolbar.includes('class="w-72 min-w-0 shrink"'));
    assert.ok(toolbar.includes('class="relative min-w-0 w-48 shrink"'));
    assert.ok(toolbar.includes('class="w-44 min-w-0 shrink"'));
    assert.doesNotMatch(toolbar, /class="min-w-0 flex-1"/);
    assert.doesNotMatch(toolbar, /class="relative min-w-0 flex-1"/);
    assert.doesNotMatch(toolbar, /\bw-52\b|\bw-64\b|\bflex-1\b/);
    const leftFilterGroupStart = toolbar.indexOf('class="flex min-w-0 flex-wrap items-center gap-2"');
    const countGroupStart = toolbar.indexOf('class="ml-auto flex shrink-0 items-center gap-2 whitespace-nowrap"');
    assert.ok(leftFilterGroupStart >= 0);
    assert.ok(countGroupStart > leftFilterGroupStart);
    const leftFilterGroup = toolbar.slice(leftFilterGroupStart, countGroupStart);
    assert.ok(leftFilterGroup.includes('>All filters</button>'), 'Expected All filters in the left filter group');
    assert.ok(leftFilterGroup.indexOf('aria-label="Filter by task"') < leftFilterGroup.indexOf('>All filters</button>'));
    assert.doesNotMatch(toolbar.slice(countGroupStart), />All filters<\/button>/);
    assert.match(toolbar.slice(countGroupStart), /<span role="status" class="text-sm text-theme-muted">/);
    assert.doesNotMatch(toolbar, /<span role="status" class="text-xs/);
    const headerStart = catalog.indexOf('<header');
    const headerEnd = catalog.indexOf('</header>', headerStart);
    const pageHeader = headerStart >= 0 && headerEnd > headerStart ? catalog.slice(headerStart, headerEnd) : '';
    assert.notEqual(pageHeader, '');
    assert.doesNotMatch(pageHeader, /model-market-cluster-label|model-market-storage-label|>Add custom model<|model-market/);
    const controlsStart = catalog.indexOf('class="flex w-full min-w-0 flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-theme-border bg-theme-card px-3 py-2"');
    assert.ok(controlsStart > headerEnd, 'Expected the full-width controls panel below the page header');
    const controlsPanel = catalog.slice(controlsStart, catalog.indexOf('<div class="flex min-w-0 flex-wrap items-center gap-2"', controlsStart));
    assert.notEqual(controlsPanel, '');
    const clusterGroupIndex = controlsPanel.indexOf('role="group" aria-labelledby="model-market-cluster-label"');
    const storageGroupIndex = controlsPanel.indexOf('role="group" aria-labelledby="model-market-storage-label"');
    const addModelIndex = controlsPanel.indexOf('>Add custom model<');
    assert.ok(clusterGroupIndex >= 0, 'Expected the cluster group inside the controls panel');
    assert.ok(storageGroupIndex > clusterGroupIndex, 'Expected the model cache group after the cluster group');
    assert.ok(addModelIndex > storageGroupIndex, 'Expected the add model action after the target controls');
    const clusterGroup = controlsPanel.slice(clusterGroupIndex, storageGroupIndex);
    const storageGroup = controlsPanel.slice(storageGroupIndex, addModelIndex);
    assert.match(clusterGroup, /class="flex min-w-0 flex-1 items-center gap-2 sm:flex-none"/);
    assert.match(clusterGroup, /class="lucide lucide-network[^"]*shrink-0 text-theme-muted"/);
    assert.match(clusterGroup, /<span id="model-market-cluster-label" class="shrink-0 text-xs font-medium text-theme-muted">Cluster<\/span>[\s\S]*Loading clusters…/);
    assert.match(storageGroup, /class="flex min-w-0 flex-1 items-center gap-2 sm:flex-none"/);
    assert.match(storageGroup, /<span id="model-market-storage-label" class="shrink-0 text-xs font-medium text-theme-muted">Model cache<\/span>[\s\S]*>Select a cluster first<\/p>/);
    assert.match(controlsPanel, /role="group" aria-labelledby="model-market-cluster-label"/);
    assert.match(controlsPanel, /role="group" aria-labelledby="model-market-storage-label"/);
    assert.match(controlsPanel, /<button[^>]*class="[^"]*\bml-auto h-10 shrink-0 py-0\b[^"]*"[^>]*>Add custom model<\/button>/);
    const panelTag = catalog.slice(catalog.lastIndexOf('<div', controlsStart), catalog.indexOf('>', controlsStart) + 1);
    assert.doesNotMatch(panelTag, /shadow-sm/);
    assert.match(catalog, />Loading clusters…<\/span>/);
    assert.match(catalog, />Select a cluster first<\/p>/);
    assert.match(catalog, /aria-label="Cluster"/);
    assert.match(catalog, /<span id="model-market-storage-label"[^>]*>Model cache<\/span>/);
    assert.doesNotMatch(catalog, /aria-label="Deployment name"/);
    assert.match(catalog, /Checking model cache…/);
    assert.match(catalog, /aria-disabled="true"/);
    assert.match(catalog, /title="Checking model cache…"/);
    assert.doesNotMatch(catalog, /aria-label="Download /);
    assert.doesNotMatch(catalog, /Model cache unavailable/);
    assert.doesNotMatch(catalog, /Choose a model to deploy\./);
    const gridStart = catalog.indexOf('<section class="grid gap-4');
    const gridEnd = catalog.indexOf('</section>', gridStart);
    const grid = gridStart >= 0 && gridEnd > gridStart ? catalog.slice(gridStart, gridEnd) : '';
    assert.notEqual(grid, '');
    const renderedNames = [...grid.matchAll(/<h2[^>]*>([^<]*)<\/h2>/g)].map(match => match[1]);
    assert.deepEqual(renderedNames, filterCatalogModels(MODELS, { sort: 'newest' }).map(model => model.name));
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
    assert.match(html, /id="deployment-planner"[\s\S]*>Manual<[\s\S]*role="switch"[\s\S]*Try Agentic/);
    assert.doesNotMatch(html, />Agentic<|User preference \(optional\)|Configure AI providers/);
    assert.ok(html.indexOf('id="deployment-target"') < html.indexOf('id="deployment-planner"'));
    assert.ok(html.indexOf('id="deployment-planner"') < html.indexOf('id="deployment-continue"'));
    assert.match(html, /Workload &amp; limits/);
    assert.match(html, /id="deployment-optimizations"[\s\S]*Core llm-d optimizations on/);
    assert.match(html, /CPU KV offload and prefix-aware routing start selected as automatic optimizations for aggregated or disaggregated serving, not as requirements/);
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

test('catalog download actions require both model-cache create and read permissions', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    let permissions = new Set(['model-cache:entry:create', 'model-cache:entry:read', 'model-catalog:entry:create']);
    const handler = modelMarketFetchHandler({ clusters, volumes: [] });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const assertUnavailableCard = () => {
            const card = modelMarketCardButton(doc, MODELS[0]);
            assert.ok(card);
            assert.equal(card.getAttribute('aria-disabled'), 'true');
            assert.equal(card.getAttribute('title'), 'Model cache unavailable');
            assert.match(card.textContent, /Model cache unavailable/);
        };
        assertUnavailableCard();
        assert.ok(modelMarketDownloadButton(doc, MODELS[0]));
        const allPermissions = ['model-cache:entry:create', 'model-cache:entry:read', 'model-catalog:entry:create'];
        for (const missing of ['model-cache:entry:create', 'model-cache:entry:read']) {
            permissions = new Set(allPermissions.filter(permission => permission !== missing));
            await renderPage();
            assertUnavailableCard();
            assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null, `without ${missing}`);
        }
        permissions = new Set(['model-catalog:entry:create']);
        await renderPage();
        assertUnavailableCard();
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        assert.deepEqual(modelMarketActionButtons(doc), []);
    }, {
        auth: {
            can: permission => (permission.startsWith('model-catalog:')
                ? permissions.has('model-catalog:entry:create')
                : permissions.has(permission)),
        },
    });
});

test('controls panel renders without Add custom model when the create permission is missing', t => {
    const original = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    Object.defineProperty(globalThis, 'sessionStorage', {
        configurable: true,
        value: { getItem: () => null, setItem() {}, removeItem() {} },
    });
    t.after(() => { if (original) Object.defineProperty(globalThis, 'sessionStorage', original); else delete globalThis.sessionStorage; });
    const html = renderToStaticMarkup(createElement(AuthContext.Provider, {
        value: { can: permission => permission === 'model-cache:entry:read' },
    }, createElement(ModelMarketPage, { onNavigate() {} })));
    assert.doesNotMatch(html, />Add custom model</);
    assert.match(html, /class="flex w-full min-w-0 flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-theme-border bg-theme-card px-3 py-2"/);
    assert.match(html, /role="group" aria-labelledby="model-market-cluster-label"/);
    assert.match(html, /role="group" aria-labelledby="model-market-storage-label"/);
    assert.match(html, />Loading clusters…<\/span>/);
    assert.match(html, />Select a cluster first<\/p>/);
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
    assert.deepEqual(names({ parameters: [0, 0] }), ['Audio', 'Embedder', 'Ranker', 'Undated']);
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
        [6, '6B'], [70, '70B'], [120, '120B'], [1000, '1T'], [0, 'Not listed'], [-1, 'Not listed'], [null, 'Not listed'],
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
    for (const value of [0, -1, '0', '-1']) {
        const nonPositive = catalogModel({ repository: 'acme/nonpositive', modelType: 'text-generation', parametersB: value, maxOutputTokens: value });
        assert.equal(nonPositive.parametersB, null, `parametersB ${value}`);
        assert.equal(nonPositive.maxOutputTokens, null, `maxOutputTokens ${value}`);
    }
    const zeroParameters = catalogModel({ repository: 'acme/zero-parameters', modelType: 'text-generation', parametersB: 0 });
    const negativeParameters = catalogModel({ repository: 'acme/negative-parameters', modelType: 'text-generation', parametersB: -1 });
    const positiveSubBillion = catalogModel({ repository: 'acme/positive-sub-billion', modelType: 'text-generation', parametersB: 0.5 });
    assert.equal(zeroParameters.parametersB, null);
    assert.equal(negativeParameters.parametersB, null);
    assert.equal(positiveSubBillion.parametersB, 0.5);
    assert.deepEqual(
        filterCatalogModels([zeroParameters, negativeParameters, positiveSubBillion], { parameters: [0, 0], sort: 'name' }).map(model => model.repository),
        ['acme/positive-sub-billion'],
    );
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

test('model editor bounds token and parameter inputs', async (t) => {
    const handler = modelMarketFetchHandler();
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ model: null, onClose() {}, onSaved() {} });
        await flush(2);
        const inputs = findModelMarketElements(doc.body, (element) => element.tagName === 'INPUT');
        const inputForLabel = label => inputs.find(input => input.parentNode?.textContent.includes(label)) || null;
        const outputInput = inputForLabel('Maximum output tokens');
        assert.ok(outputInput, 'Expected the maximum output tokens input');
        assert.equal(String(modelMarketReactProps(outputInput).max ?? outputInput.getAttribute('max')), '1048576');
        const parametersInput = inputForLabel('Parameters (B)');
        assert.ok(parametersInput, 'Expected the parameters input');
        assert.equal(String(modelMarketReactProps(parametersInput).max ?? parametersInput.getAttribute('max')), '100000');
    }, { component: CatalogModelEditor });
});

function createModelMarketTestDom() {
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
        get options() { return findModelMarketElements(this, (element) => element.tagName === 'OPTION'); },
        querySelectorAll(selector) {
            if (!selector.includes('[role="option"]')) return [];
            const enabledOnly = selector.includes(':not(:disabled)');
            return findModelMarketElements(this, (element) => element.getAttribute('role') === 'option'
                && (!enabledOnly || (!element.disabled && !element.hasAttribute('disabled'))));
        },
        get nextSibling() {
            if (!this.parentNode) return null;
            const index = this.parentNode.childNodes.indexOf(this);
            return index >= 0 ? this.parentNode.childNodes[index + 1] || null : null;
        },
        focus() {},
        blur() {},
        remove() { this.parentNode?.removeChild(this); },
    });
    const win = {
        addEventListener() {},
        removeEventListener() {},
        setTimeout,
        clearTimeout,
        setInterval: () => 0,
        clearInterval() {},
        requestAnimationFrame: callback => setTimeout(callback, 0),
        cancelAnimationFrame: clearTimeout,
        HTMLIFrameElement: function HTMLIFrameElement() {},
        HTMLElement: function HTMLElement() {},
        SVGElement: function SVGElement() {},
        Node: function Node() {},
    };
    const documentListeners = new Map();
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
        addEventListener(type, listener) {
            if (!documentListeners.has(type)) documentListeners.set(type, new Set());
            documentListeners.get(type).add(listener);
        },
        removeEventListener(type, listener) { documentListeners.get(type)?.delete(listener); },
        dispatchEvent(event) {
            for (const listener of [...(documentListeners.get(event.type) || [])]) listener(event);
            return true;
        },
        getElementById() { return null; },
    };
    win.document = doc;
    doc.documentElement = makeNode('html', doc);
    doc.body = makeNode('body', doc);
    doc.documentElement.appendChild(doc.body);
    return { doc, win };
}

function findModelMarketElements(root, predicate, acc = []) {
    if (!root || root.nodeType !== 1) return acc;
    if (predicate(root)) acc.push(root);
    for (const child of root.childNodes) findModelMarketElements(child, predicate, acc);
    return acc;
}

function modelMarketReactProps(element) {
    const key = Object.keys(element || {}).find((name) => name.startsWith('__reactProps$'));
    return key ? element[key] : {};
}

const modelMarketAuth = { can: permission => permission.startsWith('model-cache:') || permission.startsWith('model-catalog:') || permission === 'deployment:run:create' };

function modelMarketCardButton(doc, model) {
    const heading = findModelMarketElements(doc.body, (element) => element.tagName === 'H2' && element.textContent === model.name)[0];
    let node = heading?.parentNode;
    while (node && node.tagName !== 'BUTTON') node = node.parentNode;
    return node || null;
}

function modelMarketDownloadButton(doc, model) {
    return findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === `Download ${model.name}`)[0] || null;
}

function modelMarketSyncButton(doc, model) {
    return findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === `Sync ${model.name}`)[0] || null;
}

function modelMarketActionButtons(doc) {
    return findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON'
        && /^(?:Download|Sync) /.test(element.getAttribute('aria-label') || ''));
}

async function pollModelMarketEntries(doc, flush) {
    await act(async () => {
        doc.hidden = false;
        doc.dispatchEvent({ type: 'visibilitychange' });
    });
    await flush(6);
}

function modelMarketCardNames(doc) {
    return findModelMarketElements(doc.body, (element) => element.tagName === 'H2').map(element => element.textContent);
}

async function selectModelMarketStorage(doc, volumeName) {
    const group = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-storage-label')[0];
    assert.ok(group, 'Expected the catalog model cache group');
    const trigger = findModelMarketElements(group, (element) => element.tagName === 'BUTTON')[0];
    assert.ok(trigger, 'Expected the model cache picker trigger');
    await act(async () => { modelMarketReactProps(trigger).onClick?.({}); });
    const option = findModelMarketElements(group, (element) => element.tagName === 'BUTTON' && element !== trigger && element.textContent.includes(volumeName))[0];
    assert.ok(option, `Expected model cache option ${volumeName}`);
    await act(async () => { modelMarketReactProps(option).onClick?.({}); });
}

async function selectModelMarketCluster(doc, clusterName) {
    const group = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
    assert.ok(group, 'Expected the catalog cluster group');
    const trigger = findModelMarketElements(group, (element) => element.tagName === 'BUTTON')[0];
    assert.ok(trigger, 'Expected the cluster picker trigger');
    await act(async () => { modelMarketReactProps(trigger).onClick?.({}); });
    const option = findModelMarketElements(group, (element) => element.tagName === 'BUTTON' && element !== trigger && element.textContent.includes(clusterName))[0];
    assert.ok(option, `Expected cluster option ${clusterName}`);
    await act(async () => { modelMarketReactProps(option).onClick?.({}); });
}

async function withModelMarketDom(t, fetchHandler, run, { auth = modelMarketAuth, component = ModelMarketPage, sessionStorage: sessionStorageSeed = {} } = {}) {
    const prevAct = globalThis.IS_REACT_ACT_ENVIRONMENT;
    const prevDoc = globalThis.document;
    const prevWin = globalThis.window;
    const prevHtml = globalThis.HTMLElement;
    const prevSvg = globalThis.SVGElement;
    const prevFetch = globalThis.fetch;
    const prevStorage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    const { doc, win } = createModelMarketTestDom();
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    globalThis.document = doc;
    globalThis.window = win;
    globalThis.HTMLElement = win.HTMLElement;
    globalThis.SVGElement = win.SVGElement;
    globalThis.fetch = fetchHandler;
    const storageValues = new Map(Object.entries(sessionStorageSeed || {}));
    Object.defineProperty(globalThis, 'sessionStorage', {
        configurable: true,
        value: {
            getItem: key => (storageValues.has(key) ? storageValues.get(key) : null),
            setItem(key, value) { storageValues.set(key, String(value)); },
            removeItem(key) { storageValues.delete(key); },
        },
    });
    const container = doc.createElement('div');
    doc.body.appendChild(container);
    const root = createRoot(container);
    const flush = async (rounds = 5) => {
        for (let index = 0; index < rounds; index += 1) {
            await act(async () => {
                await new Promise(resolve => setTimeout(resolve, 0));
            });
        }
    };
    const renderPage = async (props = {}) => {
        const pageProps = component === ModelMarketPage ? { onNavigate() {}, ...props } : props;
        await act(async () => {
            root.render(createElement(AuthContext.Provider, { value: auth }, createElement(component, pageProps)));
        });
    };
    t.after(async () => {
        await act(async () => { root.unmount(); });
        globalThis.IS_REACT_ACT_ENVIRONMENT = prevAct;
        if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
        if (prevWin === undefined) delete globalThis.window; else globalThis.window = prevWin;
        if (prevHtml === undefined) delete globalThis.HTMLElement; else globalThis.HTMLElement = prevHtml;
        if (prevSvg === undefined) delete globalThis.SVGElement; else globalThis.SVGElement = prevSvg;
        globalThis.fetch = prevFetch;
        if (prevStorage) Object.defineProperty(globalThis, 'sessionStorage', prevStorage);
        else delete globalThis.sessionStorage;
    });
    await run({ root, doc, flush, renderPage });
}

function modelMarketFetchHandler({
    clusters = [], volumes = [], entries = () => ({ items: [] }), catalog = MODELS, clusterFailure = false, entriesFailure = false, onEntries,
} = {}) {
    return async (url) => {
        const target = String(url);
        if (target === '/api/cluster/clusters') {
            if (clusterFailure) return Response.json({ detail: 'Cluster discovery failed' }, { status: 503 });
            return Response.json({ items: clusters });
        }
        if (target.startsWith('/api/cluster/overview')) return Response.json({ kubernetes: { hardware: {} } });
        if (target.startsWith('/api/v1/storage/volumes')) return Response.json({ items: volumes });
        if (target.startsWith('/api/v1/model-cache/entries')) {
            onEntries?.(target);
            if (entriesFailure) return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
            return Response.json(typeof entries === 'function' ? entries(target) : entries);
        }
        if (target === '/api/v1/model-catalog') return Response.json({ items: catalog });
        if (target === '/api/v1/ai-providers') return Response.json({ items: [] });
        return Response.json({ items: [] });
    };
}

const readyCatalogEntry = (model = MODELS[0]) => ({
    id: `entry-${model.repository}`,
    status: 'ready',
    source: { kind: 'huggingface', huggingface: { repoId: model.repository, revision: model.revision || 'main' } },
});

function pendingCacheEntry(overrides = {}) {
    return {
        id: 'entry-sync',
        clusterId: 'cluster-a',
        storageVolumeId: 'vol-a',
        status: 'ready',
        pendingSyncNodes: ['node-b'],
        nodeProgress: [{ node: 'node-a', status: 'ready' }],
        source: { kind: 'huggingface', huggingface: { repoId: 'acme/fixture', revision: 'main' } },
        ...overrides,
    };
}

function modelCachePageSyncHandler({
    clusters = [{ id: 'cluster-a', name: 'Cluster A' }],
    volumes = [{ id: 'vol-a', name: 'Cache One', clusterId: 'cluster-a', status: 'ready', kind: 'local-disk' }],
    entries = () => ({ items: [] }),
    entriesFailure = false,
    syncFailure = false,
    onEntries,
} = {}) {
    const calls = { entries: [], sync: [] };
    const entriesPayload = () => (typeof entries === 'function' ? entries('/api/v1/model-cache/entries') : entries);
    const handler = async (url, options = {}) => {
        const target = String(url);
        const method = String(options.method || 'GET').toUpperCase();
        const syncMatch = target.match(/^\/api\/v1\/model-cache\/entries\/([^/]+)\/sync-nodes$/);
        if (syncMatch && method === 'POST') {
            const entryId = decodeURIComponent(syncMatch[1]);
            calls.sync.push(entryId);
            if (syncFailure) return Response.json({ detail: 'Failed to sync new nodes' }, { status: 503 });
            const current = (entriesPayload().items || []).find((entry) => entry.id === entryId) || { id: entryId };
            return Response.json({ ...current, status: current.status || 'ready', pendingSyncNodes: [] });
        }
        if (target.startsWith('/api/v1/model-cache/entries') && method === 'GET') {
            calls.entries.push(target);
            onEntries?.(target);
            if (entriesFailure) return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
            return Response.json(entriesPayload());
        }
        if (target === '/api/cluster/clusters') return Response.json({ items: clusters });
        if (target === '/api/v1/model-catalog') return Response.json({ items: MODELS });
        if (target.startsWith('/api/v1/storage/volumes')) return Response.json({ items: volumes });
        return Response.json({ items: [] });
    };
    return { handler, calls };
}

test('catalog selects the first ready cluster and volume and fetches model cache entries once', async (t) => {
    const entriesUrls = [];
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: false },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
        { id: 'cluster-c', name: 'Cluster C', ready: true },
    ];
    const volumes = [
        { id: 'vol-pending', name: 'Pending Cache', status: 'pending', kind: 'local-disk' },
        { id: 'vol-ready', name: 'Ready Cache', status: 'ready', kind: 'local-disk' },
        { id: 'vol-ready-b', name: 'Second Cache', status: 'ready', kind: 'nfs' },
    ];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry()] }),
        onEntries: url => entriesUrls.push(url),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(entriesUrls, ['/api/v1/model-cache/entries?cluster_id=cluster-b&storage_volume_id=vol-ready']);
        const clusterGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
        assert.ok(clusterGroup, 'Expected the catalog cluster group');
        const clusterTrigger = findModelMarketElements(clusterGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the catalog cluster trigger');
        assert.match(clusterTrigger.textContent, /Cluster B/);
        const storageGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-storage-label')[0];
        assert.ok(storageGroup, 'Expected the catalog storage group');
        const storageTrigger = findModelMarketElements(storageGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Model cache')[0];
        assert.ok(storageTrigger, 'Expected the catalog model cache trigger');
        assert.match(storageTrigger.textContent, /Ready Cache/);
        const readyCard = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(readyCard);
        assert.match(readyCard.textContent, /In model cache/);
        const missingCard = modelMarketCardButton(doc, MODELS[1]);
        assert.ok(missingCard);
        assert.match(missingCard.textContent, /Not in model cache/);
    });
});

test('catalog preselects an explicit initial cluster and uses it for storage and entries', async (t) => {
    const requests = [];
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumes = [{ id: 'vol-ready', name: 'Ready Cache', status: 'ready', kind: 'local-disk' }];
    const base = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry()] }),
    });
    const handler = (url, options) => {
        requests.push(String(url));
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ initialClusterId: 'cluster-b' });
        await flush(8);
        const clusterGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
        assert.ok(clusterGroup, 'Expected the catalog cluster group');
        const clusterTrigger = findModelMarketElements(clusterGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the catalog cluster trigger');
        assert.match(clusterTrigger.textContent, /Cluster B/);
        assert.ok(requests.some(url => url.startsWith('/api/v1/storage/volumes') && url.includes('cluster_id=cluster-b')), 'Expected the storage request for the preselected cluster');
        assert.ok(requests.some(url => url.startsWith('/api/v1/model-cache/entries') && url.includes('cluster_id=cluster-b')), 'Expected the entries request for the preselected cluster');
        assert.equal(requests.some(url => url.includes('cluster_id=cluster-a')), false);
        const readyCard = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(readyCard);
        await act(async () => { modelMarketReactProps(readyCard).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        await flush(4);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(form, 'Expected the deployment setup form');
        const setupClusterTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(setupClusterTrigger, 'Expected the setup cluster picker');
        assert.match(setupClusterTrigger.textContent, /Cluster B/);
    });
});

test('catalog explicit initial cluster beats a saved draft cluster', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumes = [{ id: 'vol-ready', name: 'Ready Cache', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry()] }),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ initialClusterId: 'cluster-b' });
        await flush(8);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(form, 'Expected the restored draft setup form');
        const setupClusterTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(setupClusterTrigger, 'Expected the setup cluster picker');
        assert.match(setupClusterTrigger.textContent, /Cluster B/);
        const nameInput = findModelMarketElements(form, (element) => element.tagName === 'INPUT' && element.getAttribute('aria-label') === 'Deployment name')[0];
        assert.ok(nameInput, 'Expected the restored deployment name input');
        assert.equal(modelMarketReactProps(nameInput).value, 'Saved deployment');
    }, {
        sessionStorage: {
            prism_model_market_return_draft: JSON.stringify({ model: MODELS[0].repository }),
            prism_model_market_return_draft_values: JSON.stringify({
                deployName: 'Saved deployment',
                description: 'Saved description',
                cluster: 'cluster-a',
            }),
        },
    });
});

test('catalog keeps a restored draft cluster when no initial cluster is given', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumes = [{ id: 'vol-ready', name: 'Ready Cache', status: 'ready', kind: 'local-disk' }];
    const requests = [];
    const base = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry()] }),
    });
    const handler = (url, options) => {
        requests.push(String(url));
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(form, 'Expected the restored draft setup form');
        const setupClusterTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(setupClusterTrigger, 'Expected the setup cluster picker');
        assert.match(setupClusterTrigger.textContent, /Cluster B/);
        assert.ok(requests.some(url => url.startsWith('/api/v1/storage/volumes') && url.includes('cluster_id=cluster-b')), 'Expected the storage request for the restored draft cluster');
        assert.ok(requests.some(url => url.startsWith('/api/v1/model-cache/entries') && url.includes('cluster_id=cluster-b')), 'Expected the entries request for the restored draft cluster');
    }, {
        sessionStorage: {
            prism_model_market_return_draft: JSON.stringify({ model: MODELS[0].repository }),
            prism_model_market_return_draft_values: JSON.stringify({
                deployName: 'Saved deployment',
                description: 'Saved description',
                cluster: 'cluster-b',
            }),
        },
    });
});

test('catalog falls back to the first ready cluster when the explicit initial cluster is not ready', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: false },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
        { id: 'cluster-c', name: 'Cluster C', ready: true },
    ];
    const volumes = [{ id: 'vol-ready', name: 'Ready Cache', status: 'ready', kind: 'local-disk' }];
    const entriesUrls = [];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry()] }),
        onEntries: url => entriesUrls.push(url),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ initialClusterId: 'cluster-a' });
        await flush(8);
        const clusterGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
        assert.ok(clusterGroup, 'Expected the catalog cluster group');
        const clusterTrigger = findModelMarketElements(clusterGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the catalog cluster trigger');
        assert.match(clusterTrigger.textContent, /Cluster B/);
        assert.deepEqual(entriesUrls, ['/api/v1/model-cache/entries?cluster_id=cluster-b&storage_volume_id=vol-ready']);
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.equal(form, undefined);
    });
});

test('changing the model cache volume loads the new entries without showing stale state', async (t) => {
    const entriesUrls = [];
    let resolveSecondEntries;
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [
        { id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' },
        { id: 'vol-b', name: 'Cache Two', status: 'ready', kind: 'local-disk' },
    ];
    const handler = async (url) => {
        const target = String(url);
        if (target.startsWith('/api/v1/model-cache/entries')) {
            entriesUrls.push(target);
            if (target.includes('storage_volume_id=vol-b')) {
                return new Promise((resolve) => {
                    resolveSecondEntries = () => resolve(Response.json({ items: [] }));
                });
            }
            return Response.json({ items: [readyCatalogEntry()] });
        }
        return modelMarketFetchHandler({ clusters, volumes })(url);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.equal(entriesUrls.length, 1);
        assert.match(doc.body.textContent, /In model cache/);
        await selectModelMarketStorage(doc, 'Cache Two');
        await flush(4);
        assert.ok(entriesUrls.some(url => url.includes('storage_volume_id=vol-b')));
        assert.equal(typeof resolveSecondEntries, 'function');
        assert.doesNotMatch(doc.body.textContent, /In model cache/);
        assert.match(doc.body.textContent, /Checking model cache…/);
        await act(async () => { resolveSecondEntries(); });
        await flush(5);
        assert.equal(entriesUrls.length, 2);
        assert.match(entriesUrls[1], /storage_volume_id=vol-b/);
        assert.match(doc.body.textContent, /Not in model cache/);
        assert.doesNotMatch(doc.body.textContent, /Checking model cache…/);
    });
});

test('returning to the catalog keeps the chosen storage and refetches its entries', async (t) => {
    const entriesUrls = [];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [
        { id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' },
        { id: 'vol-b', name: 'Cache Two', status: 'ready', kind: 'local-disk' },
    ];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [] }),
        onEntries: url => entriesUrls.push(url),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        await selectModelMarketStorage(doc, 'Cache Two');
        await flush(6);
        assert.equal(entriesUrls.filter(url => url.includes('storage_volume_id=vol-b')).length, 1);
        const storageGroup = () => findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-storage-label')[0];
        assert.match(findModelMarketElements(storageGroup(), (element) => element.tagName === 'BUTTON')[0].textContent, /Cache Two/);
        await renderPage({ isActive: false });
        await flush(3);
        const requestsWhileInactive = entriesUrls.length;
        await renderPage({ isActive: true });
        await flush(8);
        assert.match(findModelMarketElements(storageGroup(), (element) => element.tagName === 'BUTTON')[0].textContent, /Cache Two/);
        assert.equal(entriesUrls.length, requestsWhileInactive + 1);
        assert.match(entriesUrls.at(-1), /storage_volume_id=vol-b/);
    });
});

test('missing cache models disable selection while keeping the download action enabled', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const missing = MODELS[1];
        const cardButton = modelMarketCardButton(doc, missing);
        assert.ok(cardButton);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        assert.equal(cardButton.getAttribute('title'), 'Not in model cache');
        assert.match(cardButton.textContent, /Not in model cache/);
        const downloadButton = modelMarketDownloadButton(doc, missing);
        assert.ok(downloadButton);
        assert.equal(Boolean(modelMarketReactProps(downloadButton).disabled), false);
        assert.equal(downloadButton.getAttribute('aria-disabled'), null);
        await act(async () => { modelMarketReactProps(cardButton).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.ok(modelMarketCardButton(doc, MODELS[0]));
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
    });
});

test('entry request failures mark every card unavailable instead of missing', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entriesFailure: true });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.match(doc.body.textContent, /Model cache unavailable/);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.doesNotMatch(doc.body.textContent, /Not in model cache/);
        const cardButton = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(cardButton);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        assert.equal(cardButton.getAttribute('title'), 'Model cache unavailable');
    });
});

test('cluster discovery failures mark cards unavailable and disabled while keeping download available', async (t) => {
    const entriesUrls = [];
    const navigations = [];
    const handler = modelMarketFetchHandler({ clusterFailure: true, onEntries: url => entriesUrls.push(url) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        assert.match(doc.body.textContent, /Cluster discovery failed/);
        assert.match(doc.body.textContent, /No cluster connected/);
        assert.deepEqual(entriesUrls, []);
        const cardButton = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(cardButton);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        assert.equal(cardButton.getAttribute('title'), 'Model cache unavailable');
        assert.match(cardButton.textContent, /Model cache unavailable/);
        assert.doesNotMatch(cardButton.textContent, /Checking model cache…|Not in model cache|In model cache/);
        assert.ok(modelMarketDownloadButton(doc, MODELS[0]));
        assert.ok(modelMarketCardButton(doc, MODELS[1]));
        await act(async () => { modelMarketReactProps(cardButton).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.equal(findModelMarketElements(doc.body, (element) => element.tagName === 'FORM').length, 0);
    });
});

test('catalog download navigates to model cache with the selected cluster, storage and model revision', async (t) => {
    const cluster = { id: 'cluster-a', name: 'Cluster A', ready: true };
    const volume = { id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' };
    const handler = modelMarketFetchHandler({
        clusters: [cluster],
        volumes: [volume],
        catalog: [{ id: 'fixture-model', name: 'Fixture Model', repository: 'acme/fixture', revision: 'release-1', modelType: 'text-generation' }],
        entries: () => ({ items: [] }),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        const navigations = [];
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        const download = modelMarketDownloadButton(doc, { name: 'Fixture Model' });
        assert.ok(download);
        await act(async () => { modelMarketReactProps(download).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: 'cluster-a', repoId: 'acme/fixture', revision: 'release-1', storageVolumeId: 'vol-a' } },
        ]]);
    });
});

test('catalog download keeps the main revision default and empty storage when no model cache is ready', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const handler = modelMarketFetchHandler({ clusters, volumes: [], catalog: [{ id: 'fixture-model', name: 'Fixture Model', repository: 'acme/fixture', modelType: 'text-generation' }] });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        const navigations = [];
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        assert.match(doc.body.textContent, /No ready model-cache storage/);
        const card = modelMarketCardButton(doc, { name: 'Fixture Model' });
        assert.ok(card);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(card.getAttribute('title'), 'Model cache unavailable');
        assert.match(card.textContent, /Model cache unavailable/);
        const download = modelMarketDownloadButton(doc, { name: 'Fixture Model' });
        assert.ok(download);
        await act(async () => { modelMarketReactProps(download).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: 'cluster-a', repoId: 'acme/fixture', revision: 'main', storageVolumeId: '' } },
        ]]);
    });
});

test('ready card selection opens setup with the target preselected and carries it into the planning request', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const planningPayloads = [];
    let failEntries = false;
    const base = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry()] }) });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/model-cache/entries') && failEntries) {
            return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
        }
        if (target.startsWith('/api/cluster/session')) return Response.json({ sessionId: 'session-1' });
        if (target === '/api/agentic-deployments/stream') {
            planningPayloads.push(JSON.parse(options.body));
            return Response.json({ detail: 'planning stub' }, { status: 503 });
        }
        if (target === '/api/v1/deployments/namespace-claims') return Response.json({ claimId: 'claim-1', namespace: 'default' });
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.equal(card.getAttribute('aria-disabled'), null);
        await act(async () => { modelMarketReactProps(card).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        await flush(4);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(form, 'Expected the deployment setup form');
        const clusterTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger);
        assert.match(clusterTrigger.textContent, /Cluster A/);
        const storageTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Model cache')[0];
        assert.ok(storageTrigger, 'Expected the setup model cache picker to show the selected storage');
        assert.match(storageTrigger.textContent, /Cache One/);
        failEntries = true;
        await pollModelMarketEntries(doc, flush);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.match(doc.body.textContent, /Model cache ready/);
        assert.doesNotMatch(doc.body.textContent, /Model cache unavailable/);
        const submit = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('type') === 'submit')[0];
        assert.ok(submit, 'Expected the Generate plan submit button');
        assert.equal(Boolean(modelMarketReactProps(submit).disabled), false);
        await act(async () => { modelMarketReactProps(form).onSubmit?.({ preventDefault() {} }); });
        for (let index = 0; index < 20 && !planningPayloads.length; index += 1) await flush(1);
        assert.equal(planningPayloads.length, 1);
        const payload = planningPayloads[0];
        assert.equal(payload.cluster_session_id, 'session-1');
        assert.equal(payload.storage_type, 'model-cache');
        assert.equal(payload.storage_volume_id, 'vol-a');
        assert.equal(payload.requirements.cluster_id, 'cluster-a');
        assert.equal(payload.model, MODELS[0].repository);
    });
});

test('recovered cache entry loading clears its error without masking another loader failure', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    let failEntries = true;
    const base = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry()] }) });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/cluster/overview')) return Response.json({ detail: 'Overview unavailable' }, { status: 503 });
        if (target.startsWith('/api/v1/model-cache/entries') && failEntries) {
            return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.match(doc.body.textContent, /Overview unavailable/);
        failEntries = false;
        await renderPage({ isActive: false });
        await flush(2);
        await renderPage({ isActive: true });
        await flush(8);
        assert.doesNotMatch(doc.body.textContent, /Model cache entries unavailable/);
        assert.match(doc.body.textContent, /Overview unavailable/);
        assert.match(doc.body.textContent, /In model cache/);
    });
});

test('recovered cluster discovery clears its error banner and keeps the preferred initial cluster', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const requests = [];
    let failClusters = true;
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        requests.push(String(url));
        if (String(url) === '/api/cluster/clusters' && failClusters) {
            return Response.json({ detail: 'Cluster discovery failed' }, { status: 503 });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ initialClusterId: 'cluster-b' });
        await flush(8);
        assert.match(doc.body.textContent, /Cluster discovery failed/);
        assert.equal(requests.some(url => url.includes('cluster_id=cluster-b')), false);
        failClusters = false;
        await renderPage({ isActive: false });
        await flush(2);
        await renderPage({ isActive: true });
        await flush(8);
        assert.doesNotMatch(doc.body.textContent, /Cluster discovery failed/);
        const clusterGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
        assert.ok(clusterGroup, 'Expected the catalog cluster group');
        const clusterTrigger = findModelMarketElements(clusterGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the catalog cluster trigger');
        assert.match(clusterTrigger.textContent, /Cluster B/);
        assert.match(doc.body.textContent, /Cache One/);
        assert.ok(requests.some(url => url.startsWith('/api/v1/storage/volumes') && url.includes('cluster_id=cluster-b')), 'Expected the storage request for the preferred cluster after retry');
        assert.ok(requests.some(url => url.startsWith('/api/v1/model-cache/entries') && url.includes('cluster_id=cluster-b')), 'Expected the entries request for the preferred cluster after retry');
        assert.equal(requests.some(url => url.includes('cluster_id=cluster-a')), false);
    });
});

test('entries error banner clears when changing to a cluster with no ready model cache', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    let entriesRequests = 0;
    const base = modelMarketFetchHandler({ clusters });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/cluster/overview')) return Response.json({ kubernetes: { hardware: {} } });
        if (target.startsWith('/api/v1/storage/volumes')) {
            return Response.json({ items: target.includes('cluster-b') ? [] : [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }] });
        }
        if (target.startsWith('/api/v1/model-cache/entries')) {
            entriesRequests += 1;
            return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.match(doc.body.textContent, /Model cache unavailable/);
        await selectModelMarketCluster(doc, 'Cluster B');
        await flush(8);
        assert.doesNotMatch(doc.body.textContent, /Model cache entries unavailable/);
        assert.match(doc.body.textContent, /No ready model-cache storage/);
        assert.equal(entriesRequests, 1);
        const cardButton = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(cardButton);
        assert.match(cardButton.textContent, /Model cache unavailable/);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        assert.equal(cardButton.getAttribute('title'), 'Model cache unavailable');
        assert.doesNotMatch(cardButton.textContent, /Checking model cache…|Not in model cache|In model cache/);
    });
});

test('model cache cards wait for cluster discovery and storage volumes before resolving', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const entriesUrls = [];
    const base = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }),
        onEntries: url => entriesUrls.push(url),
    });
    let resolveClusters;
    let resolveVolumes;
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target === '/api/cluster/clusters') {
            return new Promise((resolve) => { resolveClusters = () => resolve(Response.json({ items: clusters })); });
        }
        if (target.startsWith('/api/v1/storage/volumes')) {
            return new Promise((resolve) => { resolveVolumes = () => resolve(Response.json({ items: volumes })); });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(4);
        assert.equal(typeof resolveClusters, 'function');
        assert.equal(typeof resolveVolumes, 'undefined');
        let card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.match(card.textContent, /Checking model cache…/);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(card.getAttribute('title'), 'Checking model cache…');
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        assert.doesNotMatch(doc.body.textContent, /Model cache unavailable/);
        assert.deepEqual(entriesUrls, []);

        await act(async () => { resolveClusters(); });
        await flush(6);
        assert.equal(typeof resolveVolumes, 'function');
        assert.deepEqual(entriesUrls, []);
        const clusterGroup = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'group' && element.getAttribute('aria-labelledby') === 'model-market-cluster-label')[0];
        assert.ok(clusterGroup, 'Expected the catalog cluster group');
        const clusterTrigger = findModelMarketElements(clusterGroup, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the catalog cluster trigger');
        assert.match(clusterTrigger.textContent, /Cluster A/);
        card = modelMarketCardButton(doc, MODELS[0]);
        assert.match(card.textContent, /Checking model cache…/);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        assert.doesNotMatch(doc.body.textContent, /Model cache unavailable/);

        await act(async () => { resolveVolumes(); });
        await flush(8);
        assert.deepEqual(entriesUrls, ['/api/v1/model-cache/entries?cluster_id=cluster-a&storage_volume_id=vol-a']);
        card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.match(card.textContent, /In model cache/);
        assert.equal(card.getAttribute('aria-disabled'), null);
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        assert.doesNotMatch(doc.body.textContent, /Checking model cache…|Model cache unavailable/);
    });
});

test('catalog blocks card selection when no cluster is ready and hints the download action', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: false }];
    const navigations = [];
    const handler = modelMarketFetchHandler({ clusters });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        assert.match(doc.body.textContent, /Select cluster/);
        assert.doesNotMatch(doc.body.textContent, /No cluster connected/);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(card.getAttribute('title'), 'Model cache unavailable');
        assert.match(card.textContent, /Model cache unavailable/);
        assert.doesNotMatch(doc.body.textContent, /Checking model cache…|Not in model cache|In model cache/);
        const initialDownload = modelMarketDownloadButton(doc, MODELS[0]);
        assert.ok(initialDownload);
        assert.doesNotMatch(initialDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(card).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.equal(findModelMarketElements(doc.body, (element) => element.tagName === 'FORM').length, 0);
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
        const hinted = modelMarketDownloadButton(doc, MODELS[0]);
        assert.ok(hinted);
        assert.notEqual(hinted, initialDownload);
        assert.match(hinted.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(hinted).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: '', repoId: MODELS[0].repository, revision: MODELS[0].revision || 'main', storageVolumeId: '' } },
        ]]);
    });
});

test('catalog blocks card selection when no ready storage volume exists and hints the download action', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const navigations = [];
    const handler = modelMarketFetchHandler({ clusters, volumes: [] });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        assert.match(doc.body.textContent, /No ready model-cache storage/);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(card.getAttribute('title'), 'Model cache unavailable');
        assert.match(card.textContent, /Model cache unavailable/);
        assert.doesNotMatch(doc.body.textContent, /Checking model cache…|Not in model cache|In model cache/);
        const initialDownload = modelMarketDownloadButton(doc, MODELS[0]);
        assert.ok(initialDownload);
        assert.doesNotMatch(initialDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(card).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.equal(findModelMarketElements(doc.body, (element) => element.tagName === 'FORM').length, 0);
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
        const hinted = modelMarketDownloadButton(doc, MODELS[0]);
        assert.ok(hinted);
        assert.notEqual(hinted, initialDownload);
        assert.match(hinted.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(hinted).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: 'cluster-a', repoId: MODELS[0].repository, revision: MODELS[0].revision || 'main', storageVolumeId: '' } },
        ]]);
    });
});

test('storage volume failures mark cards unavailable without requesting entries', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const entriesUrls = [];
    const navigations = [];
    const base = modelMarketFetchHandler({ clusters, onEntries: url => entriesUrls.push(url) });
    const handler = async (url, options = {}) => {
        if (String(url).startsWith('/api/v1/storage/volumes')) {
            return Response.json({ detail: 'Storage volumes unavailable' }, { status: 503 });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        assert.match(doc.body.textContent, /Storage volumes unavailable/);
        assert.match(doc.body.textContent, /No ready model-cache storage/);
        assert.deepEqual(entriesUrls, []);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.equal(card.getAttribute('title'), 'Model cache unavailable');
        assert.match(card.textContent, /Model cache unavailable/);
        assert.doesNotMatch(doc.body.textContent, /Checking model cache…/);
        const download = modelMarketDownloadButton(doc, MODELS[0]);
        assert.ok(download);
        await act(async () => { modelMarketReactProps(download).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: 'cluster-a', repoId: MODELS[0].repository, revision: MODELS[0].revision || 'main', storageVolumeId: '' } },
        ]]);
    });
});

test('switching clusters after a volume failure shows checking instead of the previous error', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumesB = [{ id: 'vol-b', name: 'Cache B', status: 'ready', kind: 'local-disk' }];
    const entriesUrls = [];
    const base = modelMarketFetchHandler({ clusters, entries: () => ({ items: [] }), onEntries: url => entriesUrls.push(url) });
    let resolveBVolumes;
    let bSnapshot = null;
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/storage/volumes')) {
            if (target.includes('cluster_id=cluster-a')) {
                return Response.json({ detail: 'Storage volumes unavailable' }, { status: 503 });
            }
            if (target.includes('cluster_id=cluster-b')) {
                const documentRef = globalThis.document;
                const card = modelMarketCardButton(documentRef, MODELS[0]);
                bSnapshot = {
                    text: card?.textContent || '',
                    title: card?.getAttribute('title') ?? null,
                    ariaDisabled: card?.getAttribute('aria-disabled') ?? null,
                    bodyText: documentRef.body.textContent,
                };
                return new Promise((resolve) => { resolveBVolumes = () => resolve(Response.json({ items: volumesB })); });
            }
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.match(doc.body.textContent, /Storage volumes unavailable/);
        await selectModelMarketCluster(doc, 'Cluster B');
        await flush(2);
        assert.ok(bSnapshot, 'Expected the cluster B volume request snapshot');
        assert.match(bSnapshot.text, /Checking model cache…/);
        assert.equal(bSnapshot.title, 'Checking model cache…');
        assert.equal(bSnapshot.ariaDisabled, 'true');
        assert.doesNotMatch(bSnapshot.text, /Model cache unavailable/);
        assert.doesNotMatch(bSnapshot.bodyText, /Storage volumes unavailable/);
        assert.equal(typeof resolveBVolumes, 'function');
        await act(async () => { resolveBVolumes(); });
        await flush(8);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.match(card.textContent, /Not in model cache/);
        assert.equal(card.getAttribute('title'), 'Not in model cache');
        assert.doesNotMatch(doc.body.textContent, /Storage volumes unavailable|Checking model cache…/);
        assert.deepEqual(entriesUrls, ['/api/v1/model-cache/entries?cluster_id=cluster-b&storage_volume_id=vol-b']);
    });
});

test('reactivating after a volume failure shows checking without the stale error before settling', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumeRequests = [];
    const base = modelMarketFetchHandler({ clusters });
    let resolveSecondVolumes;
    let reactivationSnapshot = null;
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/storage/volumes')) {
            volumeRequests.push(target);
            if (volumeRequests.length === 1) {
                return Response.json({ detail: 'Storage volumes unavailable' }, { status: 503 });
            }
            if (volumeRequests.length === 2) {
                const documentRef = globalThis.document;
                const card = modelMarketCardButton(documentRef, MODELS[0]);
                reactivationSnapshot = {
                    text: card?.textContent || '',
                    title: card?.getAttribute('title') ?? null,
                    ariaDisabled: card?.getAttribute('aria-disabled') ?? null,
                    bodyText: documentRef.body.textContent,
                };
                return new Promise((resolve) => { resolveSecondVolumes = () => resolve(Response.json({ items: [] })); });
            }
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ isActive: true });
        await flush(8);
        assert.equal(volumeRequests.length, 1);
        assert.match(doc.body.textContent, /Storage volumes unavailable/);
        assert.equal(modelMarketCardButton(doc, MODELS[0]).getAttribute('title'), 'Model cache unavailable');
        await renderPage({ isActive: false });
        await flush(3);
        assert.doesNotMatch(doc.body.textContent, /Storage volumes unavailable/);
        await renderPage({ isActive: true });
        await flush(2);
        assert.equal(volumeRequests.length, 2);
        assert.ok(reactivationSnapshot, 'Expected the reactivation volume request snapshot');
        assert.match(reactivationSnapshot.text, /Checking model cache…/);
        assert.equal(reactivationSnapshot.title, 'Checking model cache…');
        assert.equal(reactivationSnapshot.ariaDisabled, 'true');
        assert.doesNotMatch(reactivationSnapshot.text, /Model cache unavailable/);
        assert.doesNotMatch(reactivationSnapshot.bodyText, /Storage volumes unavailable/);
        assert.equal(typeof resolveSecondVolumes, 'function');
        await act(async () => { resolveSecondVolumes(); });
        await flush(8);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.match(card.textContent, /Model cache unavailable/);
        assert.equal(card.getAttribute('title'), 'Model cache unavailable');
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.doesNotMatch(doc.body.textContent, /Storage volumes unavailable|Checking model cache…/);
        assert.equal(volumeRequests.length, 2);
    });
});

test('setup keeps the selected model and disables planning when its model cache target disappears', async (t) => {
    const clusters = [
        { id: 'cluster-a', name: 'Cluster A', ready: true },
        { id: 'cluster-b', name: 'Cluster B', ready: true },
    ];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const base = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }) });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/storage/volumes')) {
            return Response.json({ items: target.includes('cluster_id=cluster-b') ? [] : volumes });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(card);
        assert.match(card.textContent, /In model cache/);
        await act(async () => { modelMarketReactProps(card).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        await flush(4);
        const form = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(form, 'Expected the deployment setup form');
        assert.match(form.textContent, /Model cache ready/);
        const submit = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('type') === 'submit')[0];
        assert.ok(submit);
        assert.equal(Boolean(modelMarketReactProps(submit).disabled), false);
        const clusterTrigger = findModelMarketElements(form, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.ok(clusterTrigger, 'Expected the setup cluster picker');
        assert.match(clusterTrigger.textContent, /Cluster A/);
        await act(async () => { modelMarketReactProps(clusterTrigger).onClick?.({}); });
        const openForm = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        const clusterB = findModelMarketElements(openForm, (element) => element.tagName === 'BUTTON' && element !== clusterTrigger && element.textContent.includes('Cluster B'))[0];
        assert.ok(clusterB, 'Expected the Cluster B option');
        await act(async () => { modelMarketReactProps(clusterB).onClick?.({}); });
        await flush(8);
        const keptForm = findModelMarketElements(doc.body, (element) => element.tagName === 'FORM')[0];
        assert.ok(keptForm, 'Expected the setup form to remain open');
        assert.match(keptForm.textContent, /Model cache unavailable/);
        assert.doesNotMatch(keptForm.textContent, /Model cache ready|Checking model cache/);
        assert.match(keptForm.textContent, /Prepare model cache/);
        assert.ok(keptForm.textContent.includes(`Download ${MODELS[0].repository} into this model cache before building a plan.`));
        const keptSubmit = findModelMarketElements(keptForm, (element) => element.tagName === 'BUTTON' && element.getAttribute('type') === 'submit')[0];
        assert.ok(keptSubmit);
        assert.equal(Boolean(modelMarketReactProps(keptSubmit).disabled), true);
        const setupClusterTrigger = findModelMarketElements(keptForm, (element) => element.tagName === 'BUTTON' && element.getAttribute('aria-label') === 'Cluster')[0];
        assert.match(setupClusterTrigger.textContent, /Cluster B/);
    });
});

test('catalog hides download for cached models while keeping it for missing models', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const readyCard = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(readyCard);
        assert.match(readyCard.textContent, /In model cache/);
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        assert.equal(modelMarketSyncButton(doc, MODELS[0]), null);
        const missingCard = modelMarketCardButton(doc, MODELS[1]);
        assert.ok(missingCard);
        assert.match(missingCard.textContent, /Not in model cache/);
        assert.ok(modelMarketDownloadButton(doc, MODELS[1]));
    });
});

test('catalog hides download actions when model cache permissions are missing', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const missingCard = modelMarketCardButton(doc, MODELS[1]);
        assert.ok(missingCard);
        assert.match(missingCard.textContent, /Not in model cache/);
        const downloadButtons = findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON'
            && (element.getAttribute('aria-label') || '').startsWith('Download '));
        assert.deepEqual(downloadButtons, []);
    }, { auth: { can: (permission) => permission.startsWith('model-catalog:') } });
});

test('clicking a blocked card flashes its action hint and clears it on animation end', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const navigations = [];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(MODELS[0])] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        const missing = MODELS[1];
        const cardButton = modelMarketCardButton(doc, missing);
        assert.ok(cardButton);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        const initialDownload = modelMarketDownloadButton(doc, missing);
        assert.ok(initialDownload);
        assert.doesNotMatch(initialDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(cardButton).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.ok(modelMarketCardButton(doc, MODELS[0]));
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
        const hintedDownload = modelMarketDownloadButton(doc, missing);
        assert.ok(hintedDownload);
        assert.notEqual(hintedDownload, initialDownload);
        assert.match(hintedDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(hintedDownload).onAnimationEnd?.(); });
        const clearedDownload = modelMarketDownloadButton(doc, missing);
        assert.equal(clearedDownload, hintedDownload);
        assert.doesNotMatch(clearedDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(clearedDownload).onAnimationEnd?.(); });
        assert.equal(modelMarketDownloadButton(doc, missing), clearedDownload);
        const cardAgain = modelMarketCardButton(doc, missing);
        assert.ok(cardAgain);
        await act(async () => { modelMarketReactProps(cardAgain).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        const rehintedDownload = modelMarketDownloadButton(doc, missing);
        assert.ok(rehintedDownload);
        assert.notEqual(rehintedDownload, hintedDownload);
        assert.match(rehintedDownload.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
    });
});

test('blocked action hint does not replay after the action disappears and returns', async (t) => {
    const missing = MODELS[1];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [
        { id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' },
        { id: 'vol-b', name: 'Cache Two', status: 'ready', kind: 'local-disk' },
    ];
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/model-cache/entries')) {
            return Response.json({ items: target.includes('storage_volume_id=vol-b') ? [readyCatalogEntry(missing)] : [] });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.match(modelMarketCardButton(doc, missing).textContent, /Not in model cache/);
        await act(async () => {
            modelMarketReactProps(modelMarketCardButton(doc, missing)).onClick?.({ preventDefault() {}, stopPropagation() {} });
        });
        assert.match(modelMarketDownloadButton(doc, missing).getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await selectModelMarketStorage(doc, 'Cache Two');
        await flush(8);
        assert.match(modelMarketCardButton(doc, missing).textContent, /In model cache/);
        assert.equal(modelMarketDownloadButton(doc, missing), null);
        await selectModelMarketStorage(doc, 'Cache One');
        await flush(8);
        assert.match(modelMarketCardButton(doc, missing).textContent, /Not in model cache/);
        const restored = modelMarketDownloadButton(doc, missing);
        assert.ok(restored);
        assert.doesNotMatch(restored.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
    });
});

test('blocked action hint clears after the timeout fallback without animation end', async (t) => {
    const missing = MODELS[1];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const cardButton = modelMarketCardButton(doc, missing);
        assert.ok(cardButton);
        t.mock.timers.enable({ apis: ['setTimeout'] });
        try {
            await act(async () => {
                modelMarketReactProps(cardButton).onClick?.({ preventDefault() {}, stopPropagation() {} });
            });
            const hinted = modelMarketDownloadButton(doc, missing);
            assert.ok(hinted);
            assert.match(hinted.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
            await act(async () => { t.mock.timers.tick(4199); });
            assert.match((modelMarketDownloadButton(doc, missing)?.getAttribute('class')) || '', /\bmodel-card-action-hint\b/);
            await act(async () => { t.mock.timers.tick(1); });
            const cleared = modelMarketDownloadButton(doc, missing);
            assert.ok(cleared);
            assert.doesNotMatch(cleared.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        } finally {
            t.mock.timers.reset();
        }
    });
});

test('clicking a checking card is ignored while its action is hidden', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    let resolveEntries;
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        if (String(url).startsWith('/api/v1/model-cache/entries')) {
            return new Promise((resolve) => {
                resolveEntries = () => resolve(Response.json({ items: [] }));
            });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.equal(typeof resolveEntries, 'function');
        const cardButton = modelMarketCardButton(doc, MODELS[0]);
        assert.ok(cardButton);
        assert.match(cardButton.textContent, /Checking model cache…/);
        assert.equal(cardButton.getAttribute('aria-disabled'), 'true');
        assert.equal(modelMarketDownloadButton(doc, MODELS[0]), null);
        await act(async () => { modelMarketReactProps(cardButton).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.ok(modelMarketCardButton(doc, MODELS[1]));
        assert.doesNotMatch(doc.body.textContent, /Create deployment/);
        const hinted = findModelMarketElements(doc.body, (element) => (element.getAttribute('class') || '').includes('model-card-action-hint'));
        assert.deepEqual(hinted, []);
        await act(async () => { resolveEntries(); });
        await flush(4);
        assert.match(doc.body.textContent, /Not in model cache/);
    });
});

test('catalog syncs pending cache entries and blocks selection until sync', async (t) => {
    const pending = MODELS[0];
    const ready = MODELS[1];
    const pendingEntry = { ...readyCatalogEntry(pending), id: 'entry-pending', pendingSyncNodes: ['node-b'] };
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const navigations = [];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [pendingEntry, readyCatalogEntry(ready)] }),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        const pendingCard = modelMarketCardButton(doc, pending);
        assert.ok(pendingCard);
        assert.match(pendingCard.textContent, /Needs sync to new nodes/);
        assert.equal(pendingCard.getAttribute('aria-disabled'), 'true');
        assert.equal(pendingCard.getAttribute('title'), 'Needs sync to new nodes');
        const syncButton = modelMarketSyncButton(doc, pending);
        assert.ok(syncButton);
        assert.equal(modelMarketDownloadButton(doc, pending), null);
        assert.equal(syncButton.getAttribute('aria-disabled'), null);
        assert.match(modelMarketCardButton(doc, ready).textContent, /In model cache/);
        assert.equal(modelMarketSyncButton(doc, ready), null);
        assert.equal(modelMarketDownloadButton(doc, ready), null);
        await act(async () => { modelMarketReactProps(pendingCard).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.ok(modelMarketCardButton(doc, ready));
        const hintedSync = modelMarketSyncButton(doc, pending);
        assert.ok(hintedSync);
        assert.notEqual(hintedSync, syncButton);
        assert.match(hintedSync.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        const pendingAgain = modelMarketCardButton(doc, pending);
        await act(async () => { modelMarketReactProps(pendingAgain).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        const rehintedSync = modelMarketSyncButton(doc, pending);
        assert.ok(rehintedSync);
        assert.notEqual(rehintedSync, hintedSync);
        assert.match(rehintedSync.getAttribute('class') || '', /\bmodel-card-action-hint\b/);
        await act(async () => { modelMarketReactProps(rehintedSync).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { clusterId: 'cluster-a', entryId: 'entry-pending', syncModelCacheEntry: { entryId: 'entry-pending' } },
        ]]);
    });
});

test('sync actions require both model-cache sync and read permissions', async (t) => {
    const pending = MODELS[0];
    const missing = MODELS[1];
    const pendingEntry = { ...readyCatalogEntry(pending), id: 'entry-pending', pendingSyncNodes: ['node-b'] };
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [pendingEntry] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        const pendingCard = modelMarketCardButton(doc, pending);
        assert.match(pendingCard.textContent, /Needs sync to new nodes/);
        assert.equal(modelMarketSyncButton(doc, pending), null);
        assert.equal(modelMarketDownloadButton(doc, pending), null);
        assert.deepEqual(modelMarketActionButtons(doc), []);
        await act(async () => { modelMarketReactProps(pendingCard).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(findModelMarketElements(doc.body, (element) => (element.getAttribute('class') || '').includes('model-card-action-hint')), []);
        assert.ok(modelMarketCardButton(doc, missing));
    }, { auth: { can: permission => permission === 'model-cache:entry:sync' || permission.startsWith('model-catalog:') } });
});

test('download actions remain available without the sync permission', async (t) => {
    const pending = MODELS[0];
    const missing = MODELS[1];
    const pendingEntry = { ...readyCatalogEntry(pending), id: 'entry-pending', pendingSyncNodes: ['node-b'] };
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [pendingEntry] }) });
    const navigations = [];
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ onNavigate: (page, params) => navigations.push([page, params]) });
        await flush(8);
        const pendingCard = modelMarketCardButton(doc, pending);
        assert.match(pendingCard.textContent, /Needs sync to new nodes/);
        assert.equal(modelMarketSyncButton(doc, pending), null);
        assert.equal(modelMarketDownloadButton(doc, pending), null);
        await act(async () => { modelMarketReactProps(pendingCard).onClick?.({ preventDefault() {}, stopPropagation() {} }); });
        assert.deepEqual(navigations, []);
        assert.deepEqual(findModelMarketElements(doc.body, (element) => (element.getAttribute('class') || '').includes('model-card-action-hint')), []);
        const download = modelMarketDownloadButton(doc, missing);
        assert.ok(download);
        await act(async () => { modelMarketReactProps(download).onClick?.({}); });
        assert.deepEqual(navigations, [[
            'model-cache',
            { downloadModel: { clusterId: 'cluster-a', repoId: missing.repository, revision: missing.revision || 'main', storageVolumeId: 'vol-a' } },
        ]]);
    }, {
        auth: {
            can: permission => permission === 'model-cache:entry:read'
                || permission === 'model-cache:entry:create'
                || permission.startsWith('model-catalog:'),
        },
    });
});

test('poll failure keeps the last ready snapshot and cached-first order until recovery', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const promoted = sorted[2];
    const nextReady = sorted[0];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    let entriesCalls = 0;
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/model-cache/entries')) {
            entriesCalls += 1;
            if (entriesCalls === 2) return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
            return Response.json({ items: [readyCatalogEntry(entriesCalls === 1 ? promoted : nextReady)] });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), [
            promoted.name,
            ...sorted.filter(model => model.id !== promoted.id).map(model => model.name),
        ]);
        assert.match(modelMarketCardButton(doc, promoted).textContent, /In model cache/);
        assert.equal(modelMarketCardButton(doc, promoted).getAttribute('aria-disabled'), null);
        assert.equal(modelMarketDownloadButton(doc, promoted), null);
        assert.match(modelMarketCardButton(doc, nextReady).textContent, /Not in model cache/);
        assert.ok(modelMarketDownloadButton(doc, nextReady));

        await pollModelMarketEntries(doc, flush);
        assert.equal(entriesCalls, 2);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.deepEqual(modelMarketCardNames(doc), [
            promoted.name,
            ...sorted.filter(model => model.id !== promoted.id).map(model => model.name),
        ]);
        const stalePromoted = modelMarketCardButton(doc, promoted);
        assert.match(stalePromoted.textContent, /In model cache/);
        assert.doesNotMatch(stalePromoted.textContent, /Model cache unavailable/);
        assert.equal(stalePromoted.getAttribute('aria-disabled'), null);
        assert.equal(stalePromoted.getAttribute('title'), null);
        assert.equal(modelMarketDownloadButton(doc, promoted), null);
        const staleMissing = modelMarketCardButton(doc, nextReady);
        assert.match(staleMissing.textContent, /Not in model cache/);
        assert.equal(staleMissing.getAttribute('title'), 'Not in model cache');
        assert.ok(modelMarketDownloadButton(doc, nextReady));
        assert.doesNotMatch(doc.body.textContent, /Model cache unavailable/);

        await pollModelMarketEntries(doc, flush);
        assert.equal(entriesCalls, 3);
        assert.doesNotMatch(doc.body.textContent, /Model cache entries unavailable/);
        assert.deepEqual(modelMarketCardNames(doc), [
            nextReady.name,
            ...sorted.filter(model => model.id !== nextReady.id).map(model => model.name),
        ]);
        assert.match(modelMarketCardButton(doc, nextReady).textContent, /In model cache/);
        assert.equal(modelMarketDownloadButton(doc, nextReady), null);
        assert.match(modelMarketCardButton(doc, promoted).textContent, /Not in model cache/);
        assert.ok(modelMarketDownloadButton(doc, promoted));
    });
});

test('poll failure preserves an empty snapshot instead of marking cards unavailable', async (t) => {
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    let entriesCalls = 0;
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        if (String(url).startsWith('/api/v1/model-cache/entries')) {
            entriesCalls += 1;
            if (entriesCalls === 2) return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
            return Response.json({ items: [] });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.equal(entriesCalls, 1);
        assert.match(modelMarketCardButton(doc, MODELS[0]).textContent, /Not in model cache/);
        assert.ok(modelMarketDownloadButton(doc, MODELS[0]));

        await pollModelMarketEntries(doc, flush);
        assert.equal(entriesCalls, 2);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        const card = modelMarketCardButton(doc, MODELS[0]);
        assert.match(card.textContent, /Not in model cache/);
        assert.doesNotMatch(card.textContent, /Model cache unavailable/);
        assert.equal(card.getAttribute('title'), 'Not in model cache');
        assert.equal(card.getAttribute('aria-disabled'), 'true');
        assert.ok(modelMarketDownloadButton(doc, MODELS[0]));
        assert.doesNotMatch(doc.body.textContent, /Model cache unavailable/);
    });
});

test('catalog promotes the ready model first while keeping the remaining order stable', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const promoted = sorted[2];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: [readyCatalogEntry(promoted)] }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), [
            promoted.name,
            ...sorted.filter(model => model.id !== promoted.id).map(model => model.name),
        ]);
        assert.match(modelMarketCardButton(doc, promoted).textContent, /In model cache/);
        assert.match(modelMarketCardButton(doc, sorted[0]).textContent, /Not in model cache/);
    });
});

test('catalog keeps multiple ready models ordered by the catalog sort', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const earlier = sorted[1];
    const later = sorted[3];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const handler = modelMarketFetchHandler({
        clusters,
        volumes,
        entries: () => ({ items: [readyCatalogEntry(later), readyCatalogEntry(earlier)] }),
    });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), [
            earlier.name,
            later.name,
            ...sorted.filter(model => model.id !== earlier.id && model.id !== later.id).map(model => model.name),
        ]);
    });
});

test('catalog restores the default order when a different storage has no matching entries', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const promoted = sorted[2];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [
        { id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' },
        { id: 'vol-b', name: 'Cache Two', status: 'ready', kind: 'local-disk' },
    ];
    const base = modelMarketFetchHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        const target = String(url);
        if (target.startsWith('/api/v1/model-cache/entries')) {
            return Response.json({ items: target.includes('storage_volume_id=vol-a') ? [readyCatalogEntry(promoted)] : [] });
        }
        return base(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.equal(modelMarketCardNames(doc)[0], promoted.name);
        await selectModelMarketStorage(doc, 'Cache Two');
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), sorted.map(model => model.name));
    });
});

test('catalog keeps the default order when entries fail', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const failureHandler = modelMarketFetchHandler({ clusters, volumes, entriesFailure: true });
    await withModelMarketDom(t, failureHandler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), sorted.map(model => model.name));
        assert.match(doc.body.textContent, /Model cache unavailable/);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.equal(modelMarketCardButton(doc, sorted[0]).getAttribute('title'), 'Model cache unavailable');
    });
});

test('catalog does not promote sync pending or downloading models', async (t) => {
    const sorted = filterCatalogModels(MODELS, { sort: 'newest' });
    const pendingSync = sorted[2];
    const downloading = sorted[3];
    const clusters = [{ id: 'cluster-a', name: 'Cluster A', ready: true }];
    const volumes = [{ id: 'vol-a', name: 'Cache One', status: 'ready', kind: 'local-disk' }];
    const entries = [
        { ...readyCatalogEntry(pendingSync), pendingSyncNodes: ['node-b'] },
        { ...readyCatalogEntry(downloading), status: 'downloading' },
    ];
    const handler = modelMarketFetchHandler({ clusters, volumes, entries: () => ({ items: entries }) });
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage();
        await flush(8);
        assert.deepEqual(modelMarketCardNames(doc), sorted.map(model => model.name));
        const syncCard = modelMarketCardButton(doc, pendingSync);
        assert.match(syncCard.textContent, /Needs sync to new nodes/);
        assert.ok(modelMarketSyncButton(doc, pendingSync));
        assert.equal(modelMarketDownloadButton(doc, pendingSync), null);
        const downloadingCard = modelMarketCardButton(doc, downloading);
        assert.match(downloadingCard.textContent, /Downloading…/);
        assert.equal(modelMarketDownloadButton(doc, downloading), null);
        assert.equal(modelMarketSyncButton(doc, downloading), null);
    });
});

const modelCacheSyncAuth = { can: permission => permission === 'model-cache:entry:sync' || permission === 'model-cache:entry:read' };

test('model cache page runs an initial pending sync once and shows the success notice', async (t) => {
    const entry = pendingCacheEntry({ id: 'entry-sync' });
    const { handler, calls } = modelCachePageSyncHandler({ entries: () => ({ items: [entry] }) });
    let handled = 0;
    const props = {
        initialClusterId: 'cluster-a',
        initialEntryId: entry.id,
        initialSync: { entryId: entry.id },
        onSyncHandled: () => { handled += 1; },
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage(props);
        await flush(10);
        assert.equal(calls.entries.length, 1);
        assert.match(calls.entries[0], /\/api\/v1\/model-cache\/entries\?cluster_id=cluster-a/);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.match(doc.body.textContent, /acme\/fixture/);
        assert.match(doc.body.textContent, /Sync started for new nodes/);
        assert.doesNotMatch(doc.body.textContent, /Failed to sync new nodes/);

        await renderPage({ ...props, onSyncHandled: () => { handled += 1; } });
        await flush(6);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);

        await renderPage({ ...props, initialSync: undefined });
        await flush(6);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Sync started for new nodes/);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page clears an initial sync request when the entry is missing', async (t) => {
    const other = pendingCacheEntry({ id: 'entry-other' });
    const { handler, calls } = modelCachePageSyncHandler({ entries: () => ({ items: [other] }) });
    let handled = 0;
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({
            initialClusterId: 'cluster-a',
            initialEntryId: 'entry-missing',
            initialSync: { entryId: 'entry-missing' },
            onSyncHandled: () => { handled += 1; },
        });
        await flush(10);
        assert.deepEqual(calls.sync, []);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.doesNotMatch(doc.body.textContent, /Sync started for new nodes/);

        await renderPage({
            initialClusterId: 'cluster-a',
            initialEntryId: 'entry-missing',
            initialSync: { entryId: 'entry-missing' },
            onSyncHandled: () => { handled += 1; },
        });
        await flush(6);
        assert.deepEqual(calls.sync, []);
        assert.equal(handled, 1);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page does not sync a ready entry without pending nodes', async (t) => {
    const entry = pendingCacheEntry({ id: 'entry-ready' });
    delete entry.pendingSyncNodes;
    const { handler, calls } = modelCachePageSyncHandler({ entries: () => ({ items: [entry] }) });
    let handled = 0;
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({
            initialClusterId: 'cluster-a',
            initialEntryId: entry.id,
            initialSync: { entryId: entry.id },
            onSyncHandled: () => { handled += 1; },
        });
        await flush(10);
        assert.deepEqual(calls.sync, []);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.doesNotMatch(doc.body.textContent, /Sync started for new nodes/);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page shows the sync error and clears the request when POST fails', async (t) => {
    const entry = pendingCacheEntry({ id: 'entry-sync-fail' });
    const { handler, calls } = modelCachePageSyncHandler({
        entries: () => ({ items: [entry] }),
        syncFailure: true,
    });
    let handled = 0;
    const props = {
        initialClusterId: 'cluster-a',
        initialEntryId: entry.id,
        initialSync: { entryId: entry.id },
        onSyncHandled: () => { handled += 1; },
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage(props);
        await flush(10);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.match(doc.body.textContent, /acme\/fixture/);
        const actionAlert = findModelMarketElements(doc.body, (element) => element.getAttribute('role') === 'alert' && element.textContent.includes('Failed to sync new nodes'))[0];
        assert.ok(actionAlert, 'Expected the sync failure banner above the grid');
        assert.match(doc.body.textContent, /Failed to sync new nodes/);
        assert.doesNotMatch(doc.body.textContent, /Could not load model cache entries/);
        assert.doesNotMatch(doc.body.textContent, /Sync started for new nodes/);

        await renderPage(props);
        await flush(6);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page keeps the initial sync request when entries fail to load and runs it after retry', async (t) => {
    const entry = pendingCacheEntry({ id: 'entry-load-fail' });
    let failEntries = true;
    const base = modelCachePageSyncHandler({ entries: () => ({ items: [entry] }) });
    const { calls } = base;
    const handler = async (url, options = {}) => {
        const target = String(url);
        const method = String(options.method || 'GET').toUpperCase();
        if (target.startsWith('/api/v1/model-cache/entries') && method === 'GET' && failEntries) {
            return Response.json({ detail: 'Model cache entries unavailable' }, { status: 503 });
        }
        return base.handler(url, options);
    };
    let handled = 0;
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({
            initialClusterId: 'cluster-a',
            initialEntryId: entry.id,
            initialSync: { entryId: entry.id },
            onSyncHandled: () => { handled += 1; },
        });
        await flush(10);
        assert.deepEqual(calls.sync, []);
        assert.equal(handled, 0);
        assert.match(doc.body.textContent, /Could not load model cache entries/);
        assert.match(doc.body.textContent, /Model cache entries unavailable/);
        assert.doesNotMatch(doc.body.textContent, /Sync started for new nodes/);

        const retry = findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON' && element.textContent.trim() === 'Try again')[0];
        assert.ok(retry, 'Expected the model cache retry button');
        failEntries = false;
        await act(async () => { modelMarketReactProps(retry).onClick?.({}); });
        await flush(10);
        assert.deepEqual(calls.sync, [entry.id]);
        assert.equal(handled, 1);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.match(doc.body.textContent, /Sync started for new nodes/);
        assert.doesNotMatch(doc.body.textContent, /Could not load model cache entries/);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page loads normally without an initial sync request', async (t) => {
    const entry = pendingCacheEntry({ id: 'entry-normal' });
    const { handler, calls } = modelCachePageSyncHandler({ entries: () => ({ items: [entry] }) });
    let handled = 0;
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({
            initialClusterId: 'cluster-a',
            initialEntryId: entry.id,
            onSyncHandled: () => { handled += 1; },
        });
        await flush(10);
        assert.deepEqual(calls.sync, []);
        assert.equal(handled, 0);
        assert.match(doc.body.textContent, /Cached models \(1\)/);
        assert.doesNotMatch(doc.body.textContent, /Sync started for new nodes/);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});

test('model cache page focuses an initial entry using the filtered list page', async (t) => {
    const target = pendingCacheEntry({
        id: 'entry-b-25',
        storageVolumeId: 'vol-b',
        pendingSyncNodes: [],
        nodeProgress: [],
        source: { kind: 'huggingface', huggingface: { repoId: 'acme/model-25', revision: 'main' } },
    });
    const excluded = Array.from({ length: 20 }, (_, index) => pendingCacheEntry({
        id: `entry-a-${String(index).padStart(2, '0')}`,
        storageVolumeId: 'vol-a',
        pendingSyncNodes: [],
        nodeProgress: [],
        source: { kind: 'huggingface', huggingface: { repoId: `acme/excluded-${String(index).padStart(2, '0')}`, revision: 'main' } },
    }));
    const visible = Array.from({ length: 45 }, (_, index) => {
        if (index === 25) return target;
        return pendingCacheEntry({
            id: `entry-b-${String(index).padStart(2, '0')}`,
            storageVolumeId: 'vol-b',
            pendingSyncNodes: [],
            nodeProgress: [],
            source: { kind: 'huggingface', huggingface: { repoId: `acme/model-${String(index).padStart(2, '0')}`, revision: 'main' } },
        });
    });
    const clusters = [{ id: 'cluster-a', name: 'Cluster A' }];
    const volumes = [
        { id: 'vol-a', name: 'Cache A', clusterId: 'cluster-a', status: 'ready', kind: 'local-disk' },
        { id: 'vol-b', name: 'Cache B', clusterId: 'cluster-a', status: 'ready', kind: 'local-disk' },
    ];
    let resolveEntries;
    const base = modelCachePageSyncHandler({ clusters, volumes });
    const handler = async (url, options = {}) => {
        const targetUrl = String(url);
        const method = String(options.method || 'GET').toUpperCase();
        if (targetUrl.startsWith('/api/v1/model-cache/entries') && method === 'GET') {
            return new Promise((resolve) => {
                resolveEntries = () => resolve(Response.json({ items: [...excluded, ...visible] }));
            });
        }
        return base.handler(url, options);
    };
    await withModelMarketDom(t, handler, async ({ doc, flush, renderPage }) => {
        await renderPage({ initialClusterId: 'cluster-a', initialEntryId: target.id });
        await flush(6);
        assert.equal(typeof resolveEntries, 'function');
        const storageButton = findModelMarketElements(doc.body, (element) => element.tagName === 'BUTTON' && element.textContent.includes('Cache B'))[0];
        assert.ok(storageButton, 'Expected the model cache storage volume in the left panel');
        await act(async () => {
            modelMarketReactProps(storageButton).onClick?.({ preventDefault() {}, stopPropagation() {} });
        });
        resolveEntries();
        await flush(10);
        assert.match(doc.body.textContent, /Cached models \(45\)/);
        assert.match(doc.body.textContent, /Showing 21–40 of 45 cached models/);
        assert.match(doc.body.textContent, /Page 2 of 3/);
        assert.match(doc.body.textContent, /acme\/model-25/);
        assert.doesNotMatch(doc.body.textContent, /acme\/model-00/);
        assert.doesNotMatch(doc.body.textContent, /acme\/model-44/);
    }, { component: ModelCachePage, auth: modelCacheSyncAuth });
});
